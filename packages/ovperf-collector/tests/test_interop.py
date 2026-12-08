# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""C++ and Python in one process must share one sampler and one time series.

This is the claim that makes the C ABI worth having, so it is tested by
actually doing it: a small C++ shared library is compiled against the public
header, loaded into this interpreter, and its metrics are then read back
through the Python API. If the two languages ever grow separate state, the
counter written by C++ stops appearing in Python's summary and this fails.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import ovperf_collector
import pytest

REPO = Path(__file__).resolve().parents[1]
CXX = shutil.which(os.environ.get("CXX", "")) or shutil.which("g++") or shutil.which("clang++")

pytestmark = pytest.mark.skipif(CXX is None, reason="no C++ compiler on this host")

SOURCE = """
#include <ovperf_collector/ovperf_collector.hpp>

#ifdef _WIN32
#define INTEROP_EXPORT extern "C" __declspec(dllexport)
#else
#define INTEROP_EXPORT extern "C"
#endif

INTEROP_EXPORT void cpp_side_work()
{
    // Exactly what an ovrtx or ovstage call site would do.
    static ovpc::Counter objects{"interop.cpp_counter", "count"};
    objects.set(1234.0);
    {
        ovpc::Scope s{"interop_cpp_scope"};
    }
    ovpc::frame_tick("interop_cpp_frame");
    ovpc::frame_tick("interop_cpp_frame");
}

INTEROP_EXPORT int cpp_side_is_running()
{
    return ovpc::is_running() ? 1 : 0;
}

INTEROP_EXPORT int cpp_side_is_initialized()
{
    return ovpc::is_initialized() ? 1 : 0;
}

INTEROP_EXPORT double cpp_side_reads(const char* name)
{
    // Reads a slot Python registered, through the same table.
    return ovpc_last(ovpc_metric(name, ""));
}

INTEROP_EXPORT int cpp_side_init_selected()
{
    ovpc::Config cfg;
    cfg.component = "cpp-selection";
    cfg.collect_gpu = false;
    cfg.metrics = {{"*", false}, {"process.memory.rss_bytes", true}};
    return ovpc::init(cfg);
}

INTEROP_EXPORT int cpp_side_init_rates()
{
    ovpc::Config cfg;
    cfg.component = "cpp-rates";
    cfg.collect_gpu = false;
    cfg.sample_hz = 3;
    cfg.metrics = {
        {"*", false},
        ovpc::MetricRule::at_hz("process.*", 2),
        {"process.memory.rss_bytes", true, 20},
        ovpc::MetricRule::at_hz("cpu.frequency_mhz.per_core", 5),
    };
    return ovpc::init(cfg);
}
"""


@pytest.fixture(scope="module")
def cpp_library(tmp_path_factory):
    build = tmp_path_factory.mktemp("interop")
    src = build / "consumer.cpp"
    src.write_text(SOURCE)
    windows = sys.platform == "win32"
    out = build / ("consumer.dll" if windows else "libconsumer.so")
    lib = Path(ovperf_collector.library_path())
    cmd = [
        CXX,
        "-std=c++17",
        "-O1",
        "-shared",
        f"-I{REPO / 'cpp' / 'include'}",
        f"-I{REPO / 'c' / 'include'}",
        str(src),
        "-o",
        str(out),
    ]
    # Only the C++ runtime is static on Windows. The collector itself stays
    # shared, so all interoperability assertions still exercise one C core.
    cmd += ["-static-libstdc++", "-static-libgcc"] if windows else ["-fPIC"]
    if lib.is_file():
        # Link against the very library this interpreter already loaded, so
        # the test cannot accidentally pass by loading a second copy.
        cmd += [str(lib)]
        if not windows:
            cmd += [f"-Wl,-rpath,{lib.parent}"]
    else:
        cmd += ["-lovperf_collector"]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def load_consumer(path):
    if sys.platform == "win32":
        with os.add_dll_directory(str(Path(ovperf_collector.library_path()).resolve().parent)):
            return ctypes.CDLL(str(path))
    return ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)


def test_cpp_sees_the_sampler_python_started(collector, cpp_library):
    consumer = load_consumer(cpp_library)
    assert consumer.cpp_side_is_running() == 1


def test_cpp_metrics_land_in_the_python_series(collector, cpp_library):
    consumer = load_consumer(cpp_library)
    consumer.cpp_side_work()

    summary = collector.summary()
    assert summary["interop.cpp_counter"]["max"] == 1234.0
    assert "scope.interop_cpp_scope.duration_ms" in summary
    assert "rate.interop_cpp_frame.interval_ms" in summary


def test_python_metrics_are_visible_from_cpp(collector, cpp_library):
    consumer = load_consumer(cpp_library)
    consumer.cpp_side_reads.restype = ctypes.c_double
    consumer.cpp_side_reads.argtypes = [ctypes.c_char_p]

    collector.counter("interop.python_counter").set(99.0)
    assert consumer.cpp_side_reads(b"interop.python_counter") == 99.0


def test_one_export_contains_both_languages(collector, cpp_library, tmp_path):
    consumer = load_consumer(cpp_library)
    with collector.session("mixed") as window:
        consumer.cpp_side_work()
        collector.counter("interop.python_counter").set(7.0)
        time.sleep(0.05)

    scoped = collector.summary(window.id)
    assert "interop.cpp_counter" in scoped
    assert "interop.python_counter" in scoped

    path = tmp_path / "mixed.json"
    assert collector.export(str(path), window.id) == ovperf_collector.OK


def test_config_struct_matches_the_c_layout():
    """The C core fills struct_size with sizeof(ovpc_config).

    That is the field the header uses for versioning, so it is also the cheapest
    way to catch the ctypes mirror in _binding.py drifting from the real struct.
    A silent drift makes ovpc_init() read a misaligned config rather than fail.
    """
    import ctypes

    from ovperf_collector import _binding

    cfg = _binding.lib.ovpc_config_default()
    assert cfg.struct_size == ctypes.sizeof(_binding._Config)


def test_cpp_config_forwards_ordered_metric_rules(cpp_library):
    ovperf_collector.shutdown()
    consumer = load_consumer(cpp_library)
    assert consumer.cpp_side_init_selected() == ovperf_collector.OK
    try:
        assert consumer.cpp_side_is_initialized() == 1
        assert consumer.cpp_side_is_running() == 0
        assert ovperf_collector.run()["sampling"]["metrics"] == [
            "process.memory.rss_bytes"
        ]
    finally:
        ovperf_collector.shutdown()


def test_cpp_config_forwards_independent_enabled_and_rate_fields(cpp_library):
    ovperf_collector.shutdown()
    consumer = load_consumer(cpp_library)
    assert consumer.cpp_side_init_rates() == ovperf_collector.OK
    try:
        assert consumer.cpp_side_is_initialized() == 1
        assert consumer.cpp_side_is_running() == 0
        sampling = ovperf_collector.run()["sampling"]
        resolved = {entry["name"]: entry for entry in sampling["metric_config"]}
        assert sampling["metrics"] == ["process.memory.rss_bytes"]
        assert resolved["process.memory.rss_bytes"]["hz"] == 20
        assert resolved["process.memory.rss_anon_bytes"]["hz"] == 2
        assert resolved["cpu.frequency_mhz.per_core"]["hz"] == 5
    finally:
        ovperf_collector.shutdown()
