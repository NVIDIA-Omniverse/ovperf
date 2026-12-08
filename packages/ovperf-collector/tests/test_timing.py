# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Caller-owned timing works without the collector or its native platform.

Native parity checks need the built native library. Clock
replacement makes lifecycle tests deterministic, without sleeps or throughput
assertions that depend on machine speed.
"""

from __future__ import annotations

import ctypes
import importlib
import math
import shutil
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

import ovperf_collector as collector


def timing_api():
    for name in ("Timer", "Statistics", "FrameRate", "StatisticsSnapshot", "FrameRateSnapshot"):
        assert hasattr(collector, name), f"missing standalone timing API: {name}"
    return importlib.import_module("ovperf_collector._timing")


def test_timer_checkpoints_stop_and_restart(monkeypatch):
    timing = timing_api()
    now = [1_000_000_000]
    monkeypatch.setattr(timing.time, "monotonic_ns", lambda: now[0])
    timer = collector.Timer()
    assert timer.elapsed_seconds is None
    assert timer.stop() is None
    assert not timer.running
    assert timer.start() is timer
    assert timer.running
    now[0] += 10_000_000
    assert timer.elapsed_seconds == pytest.approx(0.01)
    assert timer.running
    now[0] += 30_000_000
    assert timer.stop() == pytest.approx(0.04)
    now[0] += 100_000_000
    assert timer.stop() == pytest.approx(0.04)
    assert timer.elapsed_seconds == pytest.approx(0.04)
    assert not timer.running
    timer.start()
    assert timer.stop() == 0.0  # A measured zero is not unavailable.


def test_timer_context_stops_on_exception_and_rejects_nested_reuse(monkeypatch):
    timing = timing_api()
    now = [0]
    monkeypatch.setattr(timing.time, "monotonic_ns", lambda: now[0])
    timer = collector.Timer()
    with pytest.raises(LookupError, match="body"):
        with timer as entered:
            assert entered is timer
            with pytest.raises(RuntimeError, match="running"):
                timer.start()
            now[0] = 5_000_000
            raise LookupError("body")
    assert timer.stop() == pytest.approx(0.005)


def test_timer_backward_clock_does_not_freeze_invalid_result(monkeypatch):
    timing = timing_api()
    now = [100]
    monkeypatch.setattr(timing.time, "monotonic_ns", lambda: now[0])
    timer = collector.Timer().start()
    now[0] = 99
    assert timer.elapsed_seconds is None
    assert timer.stop() is None
    assert timer.running
    now[0] = 110
    assert timer.stop() == pytest.approx(1e-8)


def test_statistics_observed_zero_negative_values_and_reset():
    timing_api()
    stats = collector.Statistics()
    empty = stats.snapshot()
    assert (empty.count, empty.sum) == (0, 0.0)
    assert empty.mean is empty.min is empty.max is empty.last is None
    for value in (-4, 0, 8):
        stats.add(value)
    snapshot = stats.snapshot(reset=True)
    assert snapshot.count == 3
    assert snapshot.sum == 4.0
    assert snapshot.mean == pytest.approx(4 / 3)
    assert (snapshot.min, snapshot.max, snapshot.last) == (-4.0, 8.0, 8.0)
    assert stats.snapshot() == empty
    stats.add(0)
    assert (stats.count, stats.mean, stats.min, stats.max, stats.last) == (1, 0, 0, 0, 0)


def test_statistics_snapshot_rejects_mutation():
    timing_api()
    stats = collector.Statistics()
    stats.snapshot()
    for value in (-4, 0, 8):
        stats.add(value)
    snapshot = stats.snapshot(reset=True)
    stats.snapshot()
    with pytest.raises(FrozenInstanceError):
        snapshot.count = 9


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_statistics_rejects_nonfinite_without_mutation(value):
    timing_api()
    stats = collector.Statistics()
    stats.add(2.0)
    before = stats.snapshot()
    with pytest.raises(ValueError):
        stats.add(value)
    assert stats.snapshot() == before


def test_statistics_rejects_sum_overflow_without_mutation():
    timing_api()
    stats = collector.Statistics()
    stats.add(sys.float_info.max)
    before = stats.snapshot()
    with pytest.raises(ValueError):
        stats.add(sys.float_info.max)
    assert stats.snapshot() == before


@pytest.mark.parametrize(
    ("durations", "counts", "frames", "seconds", "fps"),
    [
        ([0.01, 0.03], [1, 1], 2, 0.04, 50.0),
        ([0.04], [2], 2, 0.04, 50.0),
        ([0.0, 0.04], [1, 1], 2, 0.04, 50.0),
        ([0.0], [1], 1, 0.0, None),
    ],
)
def test_frame_rate_uses_count_over_summed_durations(durations, counts, frames, seconds, fps):
    timing_api()
    rate = collector.FrameRate()
    assert rate.fps is None
    for duration, count in zip(durations, counts):
        rate.add(duration, frames=count)
    assert (rate.frames, rate.total_seconds) == (frames, seconds)
    if fps is None:
        assert rate.fps is None
    else:
        assert rate.fps == pytest.approx(fps)


def test_frame_rate_tick_window_preserves_anchor_and_independent_instances(monkeypatch):
    timing = timing_api()
    monkeypatch.setattr(timing.time, "monotonic_ns", lambda: 0)
    rate, other = collector.FrameRate(), collector.FrameRate()
    assert rate.tick() is False
    assert rate.frames == 0
    assert rate.tick_at(0.01) is True
    assert rate.tick_at(0.04) is True
    window = rate.snapshot(reset=True)
    assert (window.frames, window.total_seconds) == (2, 0.04)
    assert window.fps == pytest.approx(50)
    assert rate.fps is None
    assert rate.tick_at(0.06) is True
    assert rate.frames == 1
    assert rate.fps == pytest.approx(50)
    assert other.frames == 0 and other.fps is None
    rate.reset()
    assert rate.tick_at(1) is False
    assert rate.frames == 0


def test_first_batch_tick_and_equal_timestamp_are_explicit():
    timing_api()
    rate = collector.FrameRate()
    assert rate.tick_at(0, frames=8) is False
    assert rate.frames == 0
    assert rate.tick_at(0, frames=2) is True
    assert rate.frames == 2 and rate.fps is None
    rate.tick_at(0.04, frames=2)
    assert rate.fps == pytest.approx(100)


@pytest.mark.parametrize("value", [-1.0, math.nan, math.inf, -math.inf])
def test_frame_rate_invalid_duration_and_timestamp_preserve_state(value):
    timing_api()
    rate = collector.FrameRate()
    rate.tick_at(0)
    rate.tick_at(1)
    before = rate.snapshot()
    with pytest.raises(ValueError):
        rate.add(value)
    with pytest.raises(ValueError):
        rate.tick_at(value)
    assert rate.snapshot() == before
    rate.tick_at(2)
    assert rate.total_seconds == 2  # Invalid tick did not advance the anchor.


@pytest.mark.parametrize("count", [0, -1, True, 1.5, 2**64])
def test_frame_rate_invalid_count_never_wraps_or_primes(count):
    timing_api()
    rate = collector.FrameRate()
    with pytest.raises((TypeError, ValueError)):
        rate.tick_at(0, frames=count)
    assert rate.tick_at(1) is False
    with pytest.raises((TypeError, ValueError)):
        rate.add(1, frames=count)
    assert rate.frames == 0 and rate.total_seconds == 0


def test_frame_rate_overflow_does_not_advance_tick_baseline():
    timing_api()
    rate = collector.FrameRate()
    rate.tick_at(0)
    rate.add(1, frames=2**64 - 1)
    before = rate.snapshot()
    with pytest.raises(ValueError):
        rate.tick_at(1)
    assert rate.snapshot() == before
    rate.reset(keep_tick=True)
    rate.tick_at(2)
    assert rate.total_seconds == 2


def test_frame_rate_tiny_denominator_has_unavailable_fps():
    timing_api()
    rate = collector.FrameRate()
    rate.add(float.fromhex("0x0.0000000000001p-1022"))
    assert rate.frames == 1 and rate.fps is None


def test_frame_rate_sum_overflow_preserves_state():
    timing_api()
    rate = collector.FrameRate()
    rate.add(float.fromhex("0x0.0000000000001p-1022"))
    rate.reset()
    rate.add(sys.float_info.max)
    before = rate.snapshot()
    with pytest.raises(ValueError):
        rate.add(sys.float_info.max)
    assert rate.snapshot() == before


def test_from_durations_consumes_selected_durations_once():
    timing_api()
    selected = (duration for duration in (0.01, 0.03))
    rate = collector.FrameRate.from_durations(selected)
    assert rate.frames == 2 and rate.fps == pytest.approx(50)
    assert list(selected) == []


def test_portable_utilities_never_load_native_library(monkeypatch):
    timing = timing_api()
    from ovperf_collector import _binding

    def forbidden():
        raise AssertionError("standalone utility loaded the native collector")

    monkeypatch.setattr(_binding, "SUPPORTED", False)
    monkeypatch.setattr(_binding, "_ensure", forbidden)
    now = [0]
    monkeypatch.setattr(timing.time, "monotonic_ns", lambda: now[0])
    with collector.Timer() as timer:
        now[0] = 40_000_000
    stats = collector.Statistics()
    stats.add(timer.elapsed_seconds)
    rate = collector.FrameRate()
    rate.add(stats.mean, frames=2)
    assert rate.fps == pytest.approx(50)


class NativeStatistics(ctypes.Structure):
    _fields_ = [("count", ctypes.c_uint64)] + [
        (name, ctypes.c_double) for name in ("sum", "min", "max", "last")
    ]


class NativeFrameRate(ctypes.Structure):
    _fields_ = [
        ("frames", ctypes.c_uint64),
        ("total_seconds", ctypes.c_double),
        ("last_tick_seconds", ctypes.c_double),
        ("has_tick", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


@pytest.mark.skipif(not collector.SUPPORTED, reason="native collector unavailable")
def test_native_python_statistics_golden_parity():
    timing_api()
    native = ctypes.CDLL(collector.library_path())
    for name in ("ovpc_statistics_add", "ovpc_frame_rate_tick_at", "ovpc_frame_rate_fps"):
        assert hasattr(native, name), f"missing native timing API: {name}"
    native.ovpc_statistics_add.argtypes = [ctypes.POINTER(NativeStatistics), ctypes.c_double]
    native.ovpc_statistics_add.restype = ctypes.c_int
    native.ovpc_frame_rate_tick_at.argtypes = [ctypes.POINTER(NativeFrameRate), ctypes.c_double, ctypes.c_uint64]
    native.ovpc_frame_rate_tick_at.restype = ctypes.c_int
    native.ovpc_frame_rate_fps.argtypes = [ctypes.POINTER(NativeFrameRate)]
    native.ovpc_frame_rate_fps.restype = ctypes.c_double
    c_stats, py_stats = NativeStatistics(), collector.Statistics()
    for value in (-4.0, 0.0, 8.0):
        assert native.ovpc_statistics_add(ctypes.byref(c_stats), value) > 0
        py_stats.add(value)
    assert (c_stats.count, c_stats.sum, c_stats.min, c_stats.max, c_stats.last) == (
        py_stats.count, py_stats.sum, py_stats.min, py_stats.max, py_stats.last
    )


@pytest.mark.skipif(not collector.SUPPORTED, reason="native collector unavailable")
def test_native_python_frame_rate_golden_parity():
    timing_api()
    native = ctypes.CDLL(collector.library_path())
    native.ovpc_statistics_add.argtypes = [ctypes.POINTER(NativeStatistics), ctypes.c_double]
    native.ovpc_statistics_add.restype = ctypes.c_int
    native.ovpc_frame_rate_tick_at.argtypes = [ctypes.POINTER(NativeFrameRate), ctypes.c_double, ctypes.c_uint64]
    native.ovpc_frame_rate_tick_at.restype = ctypes.c_int
    native.ovpc_frame_rate_fps.argtypes = [ctypes.POINTER(NativeFrameRate)]
    native.ovpc_frame_rate_fps.restype = ctypes.c_double
    c_rate, py_rate = NativeFrameRate(), collector.FrameRate()
    for timestamp, count in ((0.0, 1), (0.01, 1), (0.04, 1), (0.04, 2)):
        assert native.ovpc_frame_rate_tick_at(ctypes.byref(c_rate), timestamp, count) == int(
            py_rate.tick_at(timestamp, frames=count)
        )
    assert (c_rate.frames, c_rate.total_seconds) == (py_rate.frames, py_rate.total_seconds)
    assert native.ovpc_frame_rate_fps(ctypes.byref(c_rate)) == pytest.approx(py_rate.fps)
    before = bytes(c_rate)
    assert native.ovpc_frame_rate_tick_at(ctypes.byref(c_rate), math.nan, 1) < 0
    assert bytes(c_rate) == before


@pytest.fixture(scope="module")
def cpp_timing_library(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("timing-parity")
    timing_api()
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("no C++ compiler on this host")
    repo = Path(__file__).resolve().parents[1]
    assert (repo / "cpp/include/ovperf_collector/timing.hpp").is_file(), "missing C++ timing API"
    source = tmp_path / "timing.cpp"
    source.write_text(
        """#include <ovperf_collector/timing.hpp>
#include <cmath>
extern "C" double frame_rate_golden() {
    ovpc::FrameRate fps;
    if (fps.tick_at(0.0) || !fps.tick_at(0.01) || !fps.tick_at(0.04)) return -1;
    auto first = fps.snapshot(true);
    if (first.frames != 2 || !first.fps() || !fps.tick_at(0.06)) return -2;
    return fps.fps().value_or(-7);
}
extern "C" int statistics_golden() {
    ovpc::Statistics stats;
    if (!stats.add(-4) || !stats.add(0) || !stats.add(8)) return -3;
    auto summary = stats.snapshot(true);
    if (summary.count != 3 || summary.sum != 4 || stats.count() != 0) return -4;
    return 0;
}
extern "C" int timer_golden() {
    ovpc::Timer timer;
    if (!std::isnan(timer.stop()) || !timer.start()) return -5;
    if (timer.start() || timer.elapsed_seconds() < 0 || timer.stop() < 0) return -6;
    return 0;
}
""",
        encoding="utf-8",
    )
    library = Path(collector.library_path())
    out = tmp_path / "timing.so"
    subprocess.run(
        [compiler, "-std=c++17", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
         f"-I{repo / 'cpp/include'}", f"-I{repo / 'c/include'}", str(source),
         str(library), f"-Wl,-rpath,{library.parent}", "-o", str(out)],
        check=True, capture_output=True, text=True,
    )
    compiled = ctypes.CDLL(str(out))
    compiled.frame_rate_golden.restype = ctypes.c_double
    compiled.statistics_golden.restype = ctypes.c_int
    compiled.timer_golden.restype = ctypes.c_int
    return compiled


@pytest.mark.skipif(not (sys.platform.startswith("linux") or sys.platform == "darwin"),
                    reason="POSIX shared-library build of the native collector")
def test_cpp_header_frame_rate_golden_parity(cpp_timing_library):
    assert cpp_timing_library.frame_rate_golden() == pytest.approx(50.0)


@pytest.mark.skipif(not (sys.platform.startswith("linux") or sys.platform == "darwin"),
                    reason="POSIX shared-library build of the native collector")
def test_cpp_header_statistics_golden_parity(cpp_timing_library):
    assert cpp_timing_library.statistics_golden() == 0


@pytest.mark.skipif(not (sys.platform.startswith("linux") or sys.platform == "darwin"),
                    reason="POSIX shared-library build of the native collector")
def test_cpp_header_timer_golden_parity(cpp_timing_library):
    assert cpp_timing_library.timer_golden() == 0
