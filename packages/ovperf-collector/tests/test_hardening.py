# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The failure modes a single-threaded happy-path test never reaches.

Each of these guards a defect that a happy-path run does not show: a race, a
setting that did not take, a name that silently merged two series, an id that
answered the wrong question.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

import ovperf_collector


def test_a_sample_rate_that_cannot_be_met_is_refused():
    """1e12 Hz used to be accepted, and then spun a core at 100% forever.

    A tick is tens of microseconds of /proc reads. Above a few kHz the sampler
    is not sampling faster, it is only failing to sleep.
    """
    ovperf_collector.shutdown()
    assert ovperf_collector.init("pytest", sample_hz=1e12) != ovperf_collector.OK
    assert not ovperf_collector.is_initialized()


def test_a_metric_name_that_does_not_fit_is_refused_not_truncated():
    """Two names differing only past the limit must not become one series.

    Truncating gave two slots the same stored name, so an export carried the
    same key twice and whichever the consumer read last won.
    """
    ovperf_collector.shutdown()
    assert ovperf_collector.init("pytest") == ovperf_collector.OK
    try:
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        base = "x" * 200
        first = ovperf_collector.metric(base + ".alpha", "n")
        second = ovperf_collector.metric(base + ".beta", "n")
        assert first < 0 and second < 0, "an over-long name is an error"

        ovperf_collector.record(first, 1.0)
        ovperf_collector.record(second, 2.0)
        assert not [n for n in ovperf_collector.summary() if n.startswith("xxxx")]
    finally:
        ovperf_collector.shutdown()


def test_a_session_id_that_names_nothing_is_not_the_whole_run(collector):
    """Answering an unknown id with every sample looks like a valid window."""
    darwin = sys.platform == "darwin"
    marker = collector.counter("hardening.window", "count") if darwin else None
    real = collector.session_begin("real")
    if darwin:
        # A sample inside the window that does not depend on when macOS timer
        # coalescing lets the 50 Hz sampler wake.
        marker.set(1.0)
    time.sleep(0.05)
    collector.session_end(real)

    assert collector.summary(real), "a real session still answers"
    assert collector.summary(real + 9999) == {}, "an unknown id answers nothing"


def test_gpu_disabled_stays_disabled_in_the_hardware_document():
    """`gpu=False` used to still open NVML on every hardware_info() call.

    A NULL device handle meant both "no sampler" and "sampler without a GPU",
    so the second case took the first case's path: NVML opened, GPUs reported,
    and seconds of latency per call on a machine with a large GPU.
    """
    ovperf_collector.shutdown()
    assert ovperf_collector.init("pytest", gpu=False) == ovperf_collector.OK
    try:
        started = time.perf_counter()
        hardware = ovperf_collector.hardware_info()
        elapsed = time.perf_counter() - started

        assert hardware["capability"]["nvml"] is False
        assert hardware["capability"]["gpu_utilization_source"] == "none"
        assert hardware["gpus"] == []
        assert elapsed < 0.5, f"opening NVML behind the caller's back took {elapsed:.3f}s"
    finally:
        ovperf_collector.shutdown()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_does_not_inherit_a_phantom_sampler():
    """Only the forking thread survives, so the child's sampler does not exist.

    The child used to report is_running() true with a sample count frozen at
    whatever the parent had reached, which is the worst of both answers.
    """
    ovperf_collector.shutdown()
    assert ovperf_collector.init("pytest", sample_hz=50.0) == ovperf_collector.OK
    try:
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        time.sleep(0.1)
        read_fd, write_fd = os.pipe()
        pid = os.fork()
        if pid == 0:  # child
            os.close(read_fd)
            try:
                answer = b"running" if ovperf_collector.is_running() else b"stopped"
                os.write(write_fd, answer)
            finally:
                os._exit(0)

        os.close(write_fd)
        answer = os.read(read_fd, 16)
        os.close(read_fd)
        os.waitpid(pid, 0)
        assert answer == b"stopped"
        assert ovperf_collector.is_running(), "the parent keeps its sampler"
    finally:
        ovperf_collector.shutdown()


@pytest.mark.parametrize("collector", [{'metrics': {'process.memory.rss_anon_bytes': True}}], indirect=True)
def test_the_memory_breakdown_is_readable_while_the_run_is_alive(collector):
    """These four used to be written once, by shutdown, into a registry that
    shutdown then freed -- so no caller could ever read them."""
    time.sleep(1.2)
    names = collector.summary()
    metrics = ["process.memory.peak_rss_bytes"]
    if sys.platform in ("win32", "darwin"):
        # Neither Windows nor macOS has a Linux-style RSS split source.
        assert "process.memory.rss_anon_bytes" not in names
    else:
        metrics.append("process.memory.rss_anon_bytes")
    for metric in metrics:
        assert metric in names, sorted(n for n in names if "memory" in n)
        assert names[metric]["n"] >= 1


@pytest.mark.parametrize("sample_hz", [10.0, 50.0, 100.0])
def test_the_run_document_serialises_at_every_sample_rate(sample_hz):
    """The retry margin used to be a constant 4 KiB.

    A document that grows faster than that between the sizing call and the
    writing call never converges, so run() raised at 50 and 100 Hz while
    passing at 10 -- a failure that only appeared once the series were large.
    """
    ovperf_collector.shutdown()
    assert ovperf_collector.init("pytest", sample_hz=sample_hz, per_core_freq=True) \
        == ovperf_collector.OK
    try:
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        time.sleep(1.5)
        document = ovperf_collector.run()
        assert document["series"]
        assert ovperf_collector.summary()
    finally:
        ovperf_collector.shutdown()


@pytest.mark.parametrize(("arguments", "error"), [
    ({"max_samples": -1}, ValueError),
    ({"max_samples": 2**32}, ValueError),
    ({"max_samples": 0.5}, TypeError),
    ({"flush_path": "run.json", "flush_seconds": -1}, ValueError),
    ({"flush_path": "run.json", "flush_seconds": 2**64}, ValueError),
    ({"flush_path": "run\0.json"}, ValueError),
    ({"flush_path": 42}, TypeError),
])
def test_init_refuses_values_that_would_wrap_before_taking_a_reference(arguments, error):
    """2**32 retention wrapped to 0 (keep everything), -1 seconds to an
    interval no run outlives; a NUL cut the flush path short."""
    ovperf_collector.shutdown()
    with pytest.raises(error):
        ovperf_collector.init("hardening", gpu=False, **arguments)
    assert not ovperf_collector.is_initialized()


def test_init_takes_integral_retention_and_path_objects(tmp_path):
    ovperf_collector.shutdown()
    status = ovperf_collector.init("hardening", gpu=False, max_samples=1e5,
                                   flush_path=tmp_path / "run.json", flush_seconds=3600)
    assert status == ovperf_collector.OK
    try:
        assert ovperf_collector.auto_flush_seconds() == 3600
        assert ovperf_collector.flush_now() == ovperf_collector.OK
        assert (tmp_path / "run.json").exists()
    finally:
        ovperf_collector.shutdown()


def test_init_reports_a_failed_flush_setup_and_keeps_no_reference(tmp_path):
    """A run must not go on without the checkpoints its caller asked for."""
    ovperf_collector.shutdown()
    status = ovperf_collector.init("hardening", gpu=False, flush_path=str(tmp_path / ("x" * 600)))
    assert status == ovperf_collector.API_ERROR_INVALID_ARGUMENT
    assert not ovperf_collector.is_initialized()


def test_a_session_without_a_window_is_not_the_whole_run(collector, tmp_path):
    """ID zero selects the whole run, so a session that never began, or could
    not begin, must not answer with every sample under its own name."""
    never = collector.session("never")
    assert never.summary() == {} and never.run() == {}
    target = tmp_path / "never.json"
    assert never.export(target) == -3
    assert not target.exists()
    # Sessions are bounded per recording; the next begin fails.
    for index in range(256):
        collector.session_end(collector.session_begin(f"phase{index}"))
    late = collector.session("late")
    assert late.begin() == 0
    assert late.summary() == {} and late.run() == {}
    assert late.export(target) == -3 and not target.exists()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the Linux loader search")
def test_a_copy_on_the_library_path_does_not_replace_the_package_copy(tmp_path):
    # A stale build of the same major and minor version passes the version
    # check, so it must not be what a plain import loads.
    import ovperf_collector

    # Decided from the environment, not from library_path(): that is the
    # loader's choice under test, and a wrong choice must fail, not skip.
    if os.environ.get("OVPC_LIBRARY"):
        # publish-collector.yml drives a source tree this way.
        pytest.skip("OVPC_LIBRARY selects the library explicitly")
    package = Path(ovperf_collector.__file__).resolve().parent
    bundled = sorted(package.glob("libovperf_collector*.so*"))
    if not bundled:
        # A source tree with no built library: a system copy is the fallback.
        pytest.skip("the package has no library of its own")
    packaged = bundled[0]
    stale = tmp_path / "stale"
    stale.mkdir()
    shutil.copyfile(packaged, stale / "libovperf_collector.so.0")
    environment = {key: value for key, value in os.environ.items() if key != "OVPC_LIBRARY"}
    environment["LD_LIBRARY_PATH"] = str(stale)
    probe = ("import ovperf_collector, os; ovperf_collector.get_version(); "
             "maps = open('/proc/self/maps').read(); "
             "print(ovperf_collector.library_path()); "
             f"print({str(stale)!r} in maps)")
    result = subprocess.run([sys.executable, "-c", probe], cwd=tmp_path, env=environment,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    path, stale_mapped = result.stdout.split()
    assert Path(path).resolve() == packaged.resolve()
    assert stale_mapped == "False"

    # A host application that already loaded a copy still shares it with
    # Python, whichever folder it came from.
    host = ("import ctypes; ctypes.CDLL(" + repr(str(stale / "libovperf_collector.so.0"))
            + ", mode=ctypes.RTLD_GLOBAL); " + probe)
    result = subprocess.run([sys.executable, "-c", host], cwd=tmp_path, env=environment,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["libovperf_collector.so.0", "True"]
