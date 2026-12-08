# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Importing and using the collector on a platform it does not support.

The native collector supports Linux, Windows and macOS. A harness
that runs on other platforms should still be able to `import ovperf_collector`
and leave the calls in place, so every entry point becomes a no-op there rather
than an exception.

The distinction that matters, and what these tests pin down: an unsupported
platform is a fact and is silent; a missing library on a supported platform is
a bug and still raises. Swallowing the second would turn a broken install into
a silently empty report.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

import ovperf_collector
from ovperf_collector import _binding


@pytest.fixture
def unsupported(monkeypatch):
    """Pretend this is an unsupported platform, and put the binding back afterwards."""
    native = _binding._ensure()
    was_initialized = native.ovpc_is_initialized()
    saved_lib, saved_path = _binding._lib, _binding._path
    monkeypatch.setattr(_binding, "SUPPORTED", False)
    _binding._lib, _binding._path = None, None
    try:
        yield
    finally:
        _binding._lib, _binding._path = saved_lib, saved_path
        # Inert init/shutdown must not leave a reference in the loaded CDLL.
        assert native.ovpc_is_initialized() == was_initialized


def test_this_host_is_supported():
    assert ovperf_collector.SUPPORTED == (
        sys.platform.startswith("linux") or sys.platform == "win32" or
        (sys.platform == "darwin" and os.uname().machine == "arm64")
    )


def test_an_intel_mac_or_a_rosetta_python_is_an_unsupported_platform(monkeypatch):
    # Kernel times are converted with the process's own Mach timebase, which a
    # translated x86_64 process does not share with the kernel.
    import importlib

    def ours(name: str) -> bool:
        return name == "ovperf_collector" or name.startswith("ovperf_collector.")

    saved = {name: mod for name, mod in sys.modules.items() if ours(name)}
    for name in saved:
        del sys.modules[name]
    monkeypatch.setattr(sys, "platform", "darwin")
    # Windows has no os.uname; the binding asks only on macOS.
    monkeypatch.setattr(os, "uname", lambda: SimpleNamespace(machine="x86_64"), raising=False)
    try:
        fresh = importlib.import_module("ovperf_collector")
        assert fresh.SUPPORTED is False
        assert fresh.init("intel") == fresh.OK and not fresh.is_initialized()
        assert fresh.hardware_info() == {}
        # The check itself must not cost a supported process an import.
        assert "import platform" not in open(fresh._binding.__file__).read()
    finally:
        for name in [name for name in sys.modules if ours(name)]:
            del sys.modules[name]
        sys.modules.update(saved)


@pytest.mark.parametrize("platform", ["freebsd14", "sunos5"])
def test_import_itself_succeeds_off_linux(monkeypatch, platform):
    """The import is the first entry point, and the one the other tests cannot
    reach: they patch SUPPORTED after the package is already in. A harness on
    an unsupported platform that leaves the calls in place never gets to the no-op path if
    `import ovperf_collector` raises, so import the package fresh as an unsupported platform."""
    import importlib
    import sys

    def ours(name: str) -> bool:
        return name == "ovperf_collector" or name.startswith("ovperf_collector.")

    saved = {name: mod for name, mod in sys.modules.items() if ours(name)}
    for name in saved:
        del sys.modules[name]
    monkeypatch.setattr(sys, "platform", platform)
    try:
        fresh = importlib.import_module("ovperf_collector")
        assert fresh.SUPPORTED is False
        assert fresh.init("win") == fresh.OK
        assert not fresh.is_initialized() and not fresh.is_collecting()
        assert fresh.start_collection() == fresh.API_ERROR_NOT_RUNNING
        assert fresh.summary() == {}
        assert fresh.hardware_info() == {}
        for mode in ("latest", "fresh"):
            point = fresh.snapshot(mode=mode)
            assert point["schema"] == "ovperf_collector.snapshot.v1"
            assert point["mode"] == mode
            assert point["metrics"] == {}
            assert point["available"] is False
            assert "platform" in point["reason"]
        rate = fresh.FrameRate.from_durations([0.01, 0.03])
        assert rate.fps == 50.0
        assert fresh.shutdown() == fresh.OK
    finally:
        for name in [name for name in sys.modules if ours(name)]:
            del sys.modules[name]
        sys.modules.update(saved)


def test_legacy_entry_points_are_noops_and_collection_is_unavailable(unsupported):
    assert ovperf_collector.init("win", sample_hz=10.0) == ovperf_collector.OK
    # The explicit native lifecycle cannot claim a working sampler here.
    assert ovperf_collector.start_collection() == ovperf_collector.API_ERROR_NOT_RUNNING
    assert not ovperf_collector.is_initialized() and not ovperf_collector.is_running()

    with ovperf_collector.scope("work"):
        pass
    with ovperf_collector.session("phase"):
        pass
    ovperf_collector.annotate("note", "text")
    ovperf_collector.counter("c", "count").set(1.0)
    ovperf_collector.frame_tick("f")

    domain = ovperf_collector.domain("gpu", color="teal")
    domain.mark("m")
    with domain.range("r"):
        pass

    assert ovperf_collector.stop_collection() == ovperf_collector.API_ERROR_NOT_RUNNING
    assert ovperf_collector.shutdown() == ovperf_collector.OK


def test_reads_come_back_empty_rather_than_raising(unsupported):
    ovperf_collector.init("win")
    assert ovperf_collector.summary() == {}
    assert ovperf_collector.run() == {}
    assert ovperf_collector.hardware_info() == {}
    assert ovperf_collector.nvtx_enabled() is False
    assert ovperf_collector.get_last_error() == ""
    assert ovperf_collector.snapshot()["metrics"] == {}
    ovperf_collector.shutdown()


def test_invalid_snapshot_mode_is_rejected_on_unsupported_platform(unsupported):
    # Preserve the original initialized inert state and preceding query calls.
    ovperf_collector.init("win")
    ovperf_collector.summary()
    ovperf_collector.run()
    ovperf_collector.hardware_info()
    ovperf_collector.nvtx_enabled()
    ovperf_collector.get_last_error()
    ovperf_collector.snapshot()
    with pytest.raises(ValueError, match="snapshot mode"):
        ovperf_collector.snapshot(mode="invalid")
    ovperf_collector.shutdown()


@pytest.mark.parametrize("method,args", [
    ("set_metadata", ("benchmark", "portable")),
    ("set_metrics_enabled", (True,)),
    ("set_metrics_filter", ("scope.",)),
])
def test_native_configuration_is_inert_off_linux(unsupported, method, args):
    assert getattr(ovperf_collector, method)(*args) == ovperf_collector.OK


def test_exports_report_success_and_write_nothing(unsupported, tmp_path):
    ovperf_collector.init("win")
    for call, name in (
        (ovperf_collector.export, "run.json"),
        (ovperf_collector.export_csv, "series.csv"),
        (ovperf_collector.export_summary_csv, "summary.csv"),
    ):
        assert call(str(tmp_path / name)) == ovperf_collector.OK
    ovperf_collector.shutdown()


def test_a_session_exports_like_the_other_calls(unsupported, tmp_path):
    """Session.export() is the same no-op as export(): success and no file,
    although a session cannot begin here."""
    ovperf_collector.init("win")
    with ovperf_collector.session("phase") as window:
        pass
    assert window.id == 0
    target = tmp_path / "window.json"
    assert window.export(target) == ovperf_collector.OK
    assert not target.exists()
    assert window.summary() == {} and window.run() == {}
    ovperf_collector.shutdown()


def test_a_missing_library_on_linux_still_raises(monkeypatch):
    """The other half of the contract. A broken install must not look like
    an unsupported platform, or a real failure becomes an empty report nobody questions."""
    monkeypatch.setattr(_binding, "SUPPORTED", True)
    monkeypatch.setattr(_binding, "_candidates",
                        lambda: [("/nonexistent/libovperf_collector.so.0", _binding.ctypes.RTLD_GLOBAL)])
    saved = _binding._lib
    _binding._lib = None
    try:
        with pytest.raises(ImportError, match="could not be loaded"):
            _binding._ensure()
    finally:
        _binding._lib = saved
