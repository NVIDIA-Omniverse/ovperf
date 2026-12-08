# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native macOS contracts; run on macOS (Apple silicon), which has no NVIDIA GPU."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

import ovperf_collector as ovpc

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS native backend")

SONAME = "libovperf_collector.0.dylib"


def _wall_lead() -> float:
    """The wall clock minus Darwin's CLOCK_MONOTONIC_RAW, which counts sleep and is never adjusted."""
    return time.time() - time.clock_gettime(time.CLOCK_MONOTONIC_RAW)


_WALL_LEAD_AT_COLLECTION = _wall_lead() if sys.platform == "darwin" else 0.0


def test_macos_native_support():
    assert ovpc.SUPPORTED, "macOS must load the native collector, not inert stubs"
    assert Path(ovpc.library_path()).name.endswith(".dylib")


def test_macos_hardware_record():
    hw = ovpc.hardware_info()
    assert hw["os"]["id"] == "macos"
    assert hw["os"]["kernel"].startswith("Darwin ")
    assert len(hw["os"]["boot_id"]) == 36
    memory = hw["memory"]
    assert memory["free_bytes"] is not None and memory["free_bytes"] <= memory["available_bytes"]
    # Dynamic swap has no capacity, and Darwin has no hugepage pool.
    assert memory["swap_total_bytes"] is None
    assert memory["hugepages_total"] is None
    assert hw["container"]["in_container"] is False
    assert hw["cpu"]["governor"] is None
    cap = hw["capability"]
    # The Apple GPU is read through IOKit; NVML itself never exists here.
    assert cap["nvml"] is False
    assert cap["nvml_error"] == "NVML is not available on macOS"
    assert cap["gpm"] is False
    # IOReport performance states on Apple silicon; a VM has no power manager.
    assert cap["cpu_frequency_source"] in ("ioreport", "none")
    assert cap["cpu_frequency"] is (cap["cpu_frequency_source"] == "ioreport")
    assert cap["gpu_discovery"] in ("ready", "empty")
    # GPU utilization is the active residency of its IOReport performance
    # states; a VM's paravirtual GPU publishes none.
    assert cap["gpu_utilization_source"] in ("ioreport", "none")
    if not hw["gpus"]:
        assert cap["gpu_utilization_source"] == "none"
    assert hw["software"]["driver"] is None and hw["software"]["nvml"] is None
    for gpu in hw["gpus"]:
        assert gpu["name"] and gpu["utilization_source"] == cap["gpu_utilization_source"]
        # No PCI location, UUID, dedicated memory or NVIDIA capabilities.
        for field in ("pci_bus_id", "uuid", "total_memory_bytes", "compute_capability", "pcie_gen",
                      "pcie_width", "persistence_mode", "accounting_mode", "gpm_supported",
                      "nvml_utilization_status", "nvml_utilization_error", "driver_model"):
            assert gpu[field] is None, field
        assert "gpu_telemetry" not in gpu
    devices = hw["gpu_devices"]["devices"]
    assert [device["series_prefix"] for device in devices] == [f"gpu.{gpu['index']}" for gpu in hw["gpus"]]


def test_macos_gpu_series_come_from_ioreport_and_the_ioregistry():
    ovpc.shutdown()
    assert ovpc.init("gpu", sample_hz=10.0) == ovpc.OK
    try:
        gpus = ovpc.hardware_info()["gpus"]
        assert ovpc.start_collection() == ovpc.OK
        time.sleep(1.4)
        series = {entry["name"]: entry for entry in ovpc.run()["series"]}
    finally:
        ovpc.shutdown()
    gpu_series = {name for name in series if name.startswith("gpu.")}
    if not gpus:
        assert not gpu_series
        return
    # A paravirtual GPU in a VM publishes in-use memory but no performance
    # states; a missing source stays absent.
    published = [name for name in ("gpu.0.utilization_ratio", "gpu.0.memory.used_bytes") if name in series]
    assert published, sorted(gpu_series)
    if "gpu.0.utilization_ratio" in series:
        # The share of each interval the GPU spent powered, once a second.
        utilization = series["gpu.0.utilization_ratio"]["v"]
        assert utilization and all(0.0 <= value <= 1.0 for value in utilization)
    if "gpu.0.memory.used_bytes" in series:
        # A level, sampled at its own rate.
        memory = series["gpu.0.memory.used_bytes"]["v"]
        assert len(memory) >= 5 and min(memory) > 0
    # Only this process's GPU memory is known: a partial roster, NVML process
    # entry points absent, and no attributed or residual memory.
    assert set(series["gpu.0.process.query_status_code"]["v"]) == {2}
    assert set(series["gpu.0.process.compute_status_code"]["v"]) == {-1}
    own = f"gpu.0.process.pid{os.getpid()}.memory_bytes"
    assert own in series and series[own]["v"]
    # The clock is the mean of the same performance states while powered, so
    # an interval the GPU spent off has a utilization of zero and no clock.
    if "gpu.0.clock_sm_mhz" in series:
        assert all(50 <= value <= 10000 for value in series["gpu.0.clock_sm_mhz"]["v"])
    # NVML-only series stay absent rather than zero.
    for absent in ("gpu.0.memory.reserved_bytes", "gpu.0.memory_utilization_ratio",
                   "gpu.0.temperature_c", "gpu.0.memory.attributed_bytes",
                   "gpu.0.memory.residual_bytes", "gpu.0.nvml_utilization_ratio"):
        assert absent not in series, absent
    assert not [name for name in gpu_series if "nvml_status_code" in name]


def test_macos_gpu_utilization_is_an_interval_mean_closed_at_stop():
    # Utilization and the clock are means over the interval since the
    # sampler's previous read of the GPU's IOReport states. Each read costs
    # about 2 ms of CPU time, and a mean loses nothing by being read less
    # often, so a faster selection records one value a second. Stopping
    # closes the open interval, so even a short recording has its value.
    ovpc.shutdown()
    selection = {"*": False, "gpu.utilization_ratio": {"enabled": True, "hz": 50},
                 "gpu.clock_sm_mhz": {"enabled": True, "hz": 50}}
    assert ovpc.init("gpu-interval", metrics=selection) == ovpc.OK
    try:
        available = ovpc.hardware_info()["capability"]["gpu_utilization_source"] == "ioreport"
        recordings = []
        for seconds in (0.3, 2.4):
            # A scheduled read opens the interval that stopping closes, a few
            # milliseconds after the start. On a machine too busy to run the
            # sampler before the recording ends there is none to close, so a
            # recording without a value is made again, twice at most. That
            # one made right after another starts its interval is held by the
            # scripted readings of c/tests/macos_ioreport_readings.c.
            for _ in range(3):
                assert ovpc.start_collection() == ovpc.OK
                started = time.monotonic()
                time.sleep(seconds)
                assert ovpc.stop_collection() == ovpc.OK
                elapsed = time.monotonic() - started
                series = {entry["name"]: entry for entry in ovpc.run()["series"]}
                if series or not available:
                    break
            recordings.append((elapsed, series))
    finally:
        ovpc.shutdown()
    for elapsed, series in recordings:
        utilization = series.get("gpu.0.utilization_ratio")
        if not available:
            # A VM's paravirtual GPU publishes no performance states.
            assert utilization is None and "gpu.0.clock_sm_mhz" not in series
            continue
        assert utilization is not None, sorted(series)
        times, values = utilization["t"], utilization["v"]
        assert 1 <= len(times) <= int(elapsed) + 1, (elapsed, times)
        assert all(0.0 <= value <= 1.0 for value in values)
        # Scheduled reads are about a second apart; the closing one comes
        # sooner, but never within a few milliseconds of the last.
        assert all(later - earlier >= 0.94 for earlier, later in zip(times[:-1], times[1:-1]))
        assert all(later - earlier >= 0.045 for earlier, later in zip(times, times[1:]))
        clock = series.get("gpu.0.clock_sm_mhz")
        if clock is not None:
            assert set(clock["t"]) <= set(times)
            assert all(50 <= value <= 10000 for value in clock["v"])
        if all(value > 0 for value in values):
            assert clock is not None and clock["t"] == times


def test_macos_gpu_clock_and_utilization_take_every_read_at_any_rates():
    # One read closes the interval of both series. Selected at different
    # rates, each still takes the value of every read: a value left out would
    # not be measured again. A one-hertz selection is read every second, not
    # every other one when its tick lands a few milliseconds early.
    ovpc.shutdown()
    recordings = {}
    try:
        for label, rates in (("clock-slower", {"gpu.utilization_ratio": 10, "gpu.clock_sm_mhz": 1}),
                             ("both-one-hertz", {"gpu.utilization_ratio": 1, "gpu.clock_sm_mhz": 1})):
            assert ovpc.init(label, metrics={"*": False, **{name: {"enabled": True, "hz": hz}
                                                            for name, hz in rates.items()}}) == ovpc.OK
            available = ovpc.hardware_info()["capability"]["gpu_utilization_source"] == "ioreport"
            assert ovpc.start_collection() == ovpc.OK
            time.sleep(5.3)
            assert ovpc.stop_collection() == ovpc.OK
            recordings[label] = {entry["name"]: entry for entry in ovpc.run()["series"]}
            ovpc.shutdown()
    finally:
        ovpc.shutdown()
    if not available:
        return
    for label, series in recordings.items():
        utilization = series["gpu.0.utilization_ratio"]
        times = utilization["t"]
        gaps = [later - earlier for earlier, later in zip(times, times[1:])]
        # Five scheduled reads and the one at stop, none skipped.
        assert 5 <= len(times) <= 7, (label, times)
        assert all(0.94 <= gap <= 1.3 for gap in gaps[:-1]), (label, gaps)
        clock = series.get("gpu.0.clock_sm_mhz", {"t": []})["t"]
        # The clock has a value wherever the GPU was powered at all.
        powered = [stamp for stamp, value in zip(times, utilization["v"]) if value > 0]
        assert set(powered) <= set(clock) <= set(times), (label, times, clock)


def test_macos_gpu_memory_is_a_level_sampled_at_its_own_rate():
    ovpc.shutdown()
    assert ovpc.init("gpu-memory", metrics={"*": False, "gpu.memory.used_bytes": {"enabled": True, "hz": 20}}) == ovpc.OK
    try:
        if not ovpc.hardware_info()["gpus"]:
            return
        first = ovpc.snapshot(mode="fresh")["metrics"]
        again = ovpc.snapshot(mode="fresh")["metrics"]
        assert ovpc.start_collection() == ovpc.OK
        time.sleep(1.0)
        series = {entry["name"]: entry for entry in ovpc.run()["series"]}
    finally:
        ovpc.shutdown()
    if "gpu.0.memory.used_bytes" not in first:
        return
    # Readable at once and back to back, without a recording.
    for snapshot in (first, again):
        assert snapshot["gpu.0.memory.used_bytes"]["available"] and snapshot["gpu.0.memory.used_bytes"]["fresh"]
    # Background timer coalescing can stretch a 50 ms period to 150 ms or more.
    assert len(series["gpu.0.memory.used_bytes"]["v"]) >= 3


def test_macos_cpu_frequency_comes_from_ioreport():
    # Each value is the mean hardware clock of the core's cluster while the
    # cluster was active since the previous read: the cores of a cluster share
    # one clock. A cluster idle for a whole interval has no value then, so the
    # aggregates cover the cores of the clusters that ran.
    ovpc.shutdown()
    assert ovpc.init("freq", gpu=False, metrics={
        "*": False, **{name: {"enabled": True, "hz": 10} for name in (
            "cpu.frequency_mhz.min", "cpu.frequency_mhz.mean", "cpu.frequency_mhz.max",
            "cpu.frequency_mhz.per_core")}}) == ovpc.OK
    try:
        source = ovpc.hardware_info()["capability"]["cpu_frequency_source"]
        assert ovpc.start_collection() == ovpc.OK
        busy_until = time.monotonic() + 1.2
        while time.monotonic() < busy_until:
            pass
        assert ovpc.stop_collection() == ovpc.OK
        series = {entry["name"]: entry for entry in ovpc.run()["series"]}
    finally:
        ovpc.shutdown()
    frequency = {name: entry for name, entry in series.items() if name.startswith("cpu.frequency_mhz.")}
    if source == "none":
        assert not frequency
        return
    assert source == "ioreport"
    low, mean, high = (series[f"cpu.frequency_mhz.{name}"] for name in ("min", "mean", "max"))
    # The busy interpreter keeps a cluster running, so every interval after
    # the baseline has a value.
    assert len(mean["v"]) >= 5
    assert low["t"] == mean["t"] == high["t"]
    # Stopping closes the open interval, unless the last read just did.
    assert mean["t"][-1] - mean["t"][-2] >= 0.044, mean["t"]
    for values in zip(low["v"], mean["v"], high["v"]):
        assert 50 <= values[0] <= values[1] <= values[2] <= 10000, values
    cores = [name for name in frequency if name.startswith("cpu.frequency_mhz.core")]
    assert cores and len(cores) <= os.cpu_count()
    for name in cores:
        assert all(min(low["v"]) <= value <= max(high["v"]) for value in series[name]["v"]), name


_CLOCKS = ("cpu.frequency_mhz.min", "cpu.frequency_mhz.mean", "cpu.frequency_mhz.max")


def _window_means(opened, stamps, values, begin=float("-inf"), end=float("inf")):
    # What the summary of interval means holds for a window, from the samples:
    # each value read in the window weighs the part of its interval inside
    # it, an interval being the time since the previous read, or since
    # `opened` for the first. Beside it, the mean the same values would have
    # as readings at an instant.
    area = span = 0.0
    inside = []
    for start, stamp, value in zip([opened, *stamps], stamps, values):
        if begin <= stamp <= end:
            length = stamp - max(start, begin)
            area += value * length
            span += length
            inside.append((stamp, value))
    between = sum((early[1] + late[1]) / 2 * (late[0] - early[0]) for early, late in zip(inside, inside[1:]))
    readings = between / (inside[-1][0] - inside[0][0]) if len(inside) > 1 else inside[0][1]
    return area / span, readings


def _is_the_mean_over_intervals(mean, expected, readings):
    # Holds the summary to the mean over the intervals. True where the mean
    # of readings is far enough from it to fail the same check: only such a
    # recording tells the two apart.
    assert mean == pytest.approx(expected, rel=0.002)
    return abs(expected - readings) > 0.006 * expected


def _spin(seconds):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        pass


def _interval_recordings():
    # Two recordings of one initialization, the first begun some time after
    # it and the second some time after the first: neither wait is part of an
    # interval. The first read of each comes a tenth of a second after its
    # start and the next a second later.
    ovpc.shutdown()
    assert ovpc.init("interval-mean", metrics={
        "*": False, **dict.fromkeys(_CLOCKS, True), "gpu.utilization_ratio": True,
        "process.memory.rss_bytes": True}) == ovpc.OK
    runs = []
    try:
        for _ in range(2):
            time.sleep(0.4)
            assert ovpc.start_collection() == ovpc.OK
            _spin(0.1)
            time.sleep(1.25)
            assert ovpc.stop_collection() == ovpc.OK
            runs.append(ovpc.run())
    finally:
        ovpc.shutdown()
    return runs


def _session_recording():
    # Ten values a second, and a session that is idle but for its last
    # interval.
    ovpc.shutdown()
    assert ovpc.init("interval-window", gpu=False, sample_hz=10.0, metrics={
        "*": False, **dict.fromkeys(_CLOCKS, {"enabled": True, "hz": 10}),
        "process.memory.rss_bytes": {"enabled": True, "hz": 10}}) == ovpc.OK
    try:
        assert ovpc.start_collection() == ovpc.OK
        _spin(0.25)
        with ovpc.session("window"):
            time.sleep(0.7)
            _spin(0.12)
        time.sleep(0.3)
        assert ovpc.stop_collection() == ovpc.OK
        return ovpc.run()
    finally:
        ovpc.shutdown()


def test_macos_interval_means_are_averaged_over_their_intervals():
    # A CPU clock value is the mean of the interval its read closed, and the
    # first read of a recording comes sooner than the ones after it. The
    # summary weighs each value by the length of its interval, so the mean
    # does not depend on how the reads are spaced. The same values taken as
    # readings give another mean; a recording in which the two are close
    # tells nothing and is taken again.
    told = False
    for _ in range(3):
        for run in _interval_recordings():
            series = {entry["name"]: entry for entry in run["series"]}
            if run["hardware"]["capability"]["cpu_frequency_source"] == "none":
                assert not set(_CLOCKS) & set(series)
                return
            # The sweep at the start reads the memory; the first interval opens there.
            opened = series["process.memory.rss_bytes"]["t"][0]
            for name in _CLOCKS:
                clock = series[name]
                assert len(clock["t"]) >= 2 and opened < clock["t"][0] < opened + 0.3, (opened, clock["t"])
                expected, readings = _window_means(opened, clock["t"], clock["v"])
                told |= _is_the_mean_over_intervals(run["summary"][name]["mean"], expected, readings)
            for name, entry in series.items():
                if name.startswith("gpu.") and name.endswith(".utilization_ratio"):
                    # The GPU's first interval opens at that sweep as well.
                    expected, _ = _window_means(opened, entry["t"], entry["v"])
                    assert run["summary"][name]["mean"] == pytest.approx(expected, abs=0.01)
        if told:
            break
    if not told:
        pytest.skip("no clock of the first interval differed from that of the others")


def test_macos_interval_means_of_a_session_cover_the_part_of_each_interval_inside_it():
    # A session's mean holds the values read inside it, the first over the
    # part of its interval that lies in the session.
    told = False
    for _ in range(3):
        run = _session_recording()
        series = {entry["name"]: entry for entry in run["series"]}
        if run["hardware"]["capability"]["cpu_frequency_source"] == "none":
            assert not set(_CLOCKS) & set(series)
            return
        window = run["sessions"][0]
        opened = series["process.memory.rss_bytes"]["t"][0]
        for name in _CLOCKS:
            clock = series[name]
            expected, readings = _window_means(opened, clock["t"], clock["v"], window["t_begin"], window["t_end"])
            summary = window["summary"][name]
            assert summary["n"] >= 5
            told |= _is_the_mean_over_intervals(summary["mean"], expected, readings)
        if told:
            break
    if not told:
        pytest.skip("no clock changed inside the session")


@pytest.mark.parametrize("hz", [25, 30, 100])
def test_macos_cpu_frequency_never_reports_an_interval_shorter_than_the_minimum(hz):
    # A mean over a millisecond is the one or two states a cluster passed
    # through. The first read of a recording waits for the minimum interval,
    # and any faster selection records twenty times a second. The last value
    # stays readable between reads.
    ovpc.shutdown()
    assert ovpc.init("freq-min", gpu=False, sample_hz=100.0, metrics={
        "*": False, "cpu.frequency_mhz.max": {"enabled": True, "hz": hz}}) == ovpc.OK
    try:
        source = ovpc.hardware_info()["capability"]["cpu_frequency_source"]
        started = time.monotonic()
        assert ovpc.start_collection() == ovpc.OK
        latest = []
        busy_until = time.monotonic() + 0.6
        while time.monotonic() < busy_until:
            if time.monotonic() - started > 0.15:
                latest.append(ovpc.snapshot(mode="latest")["metrics"]["cpu.frequency_mhz.max"]["available"])
        assert ovpc.stop_collection() == ovpc.OK
        run = ovpc.run()
    finally:
        ovpc.shutdown()
    series = {entry["name"]: entry for entry in run["series"]}
    if source == "none":
        assert "cpu.frequency_mhz.max" not in series
        return
    stamps = series["cpu.frequency_mhz.max"]["t"]
    # Series timestamps count from initialization, on Python's monotonic clock.
    origin = next(entry["monotonic"] for entry in run["anchors"] if entry["label"] == "init")
    assert stamps[0] + origin - started >= 0.044, (stamps[0] + origin - started)
    assert stamps[0] + origin - started < 0.3
    gaps = [later - earlier for earlier, later in zip(stamps, stamps[1:])]
    assert min(gaps) >= 0.044, sorted(gaps)[:3]
    # 0.6 s at intervals of 50 ms.
    assert 10 <= len(stamps) <= 14, len(stamps)
    assert len(latest) > 100 and all(latest), (len(latest), sum(latest))


_FORK_DURING_HARDWARE_RECORD = """
import os, sys, threading, time
import ovperf_collector as ovpc

assert ovpc.init("parent", gpu=False, metrics={"*": False}) == ovpc.OK
record = threading.Thread(target=ovpc.hardware_info)
record.start()
time.sleep(float(sys.argv[1]))
child = os.fork()
if child == 0:
    usable = (ovpc.init("child", gpu=False, metrics={"*": False}) == ovpc.OK
              and "capability" in ovpc.hardware_info())
    os._exit(0 if usable else 1)
_, status = os.waitpid(child, 0)
record.join()
ovpc.shutdown()
print(status)
"""


@pytest.mark.parametrize("delay", [0.0005, 0.002])
def test_macos_fork_during_the_first_hardware_record_leaves_the_child_usable(delay):
    # The record names the CPU clock source, which takes a probe that runs once
    # per process. Initialization runs it under the lock a fork waits for; a
    # fork that caught another thread inside it left the child a once that
    # aborts when used.
    environment = {**os.environ, "PYTHONWARNINGS": "ignore"}
    result = subprocess.run([sys.executable, "-c", _FORK_DURING_HARDWARE_RECORD, str(delay)],
                            capture_output=True, text=True, timeout=60, env=environment)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0", result.stdout


_FORK_DURING_FIRST_INITIALIZATION = """
import os, sys, threading, time
import ovperf_collector as ovpc

first = threading.Thread(target=ovpc.init, args=("parent",), kwargs={"gpu": False, "metrics": {"*": False}})
first.start()
time.sleep(float(sys.argv[1]))
child = os.fork()
if child == 0:
    os._exit(0)
_, status = os.waitpid(child, 0)
first.join()
ovpc.shutdown()
print(status)
"""


@pytest.mark.parametrize("delay", [0.0, 0.0001, 0.0002, 0.0004, 0.0008])
def test_macos_fork_during_the_first_initialization_does_not_stop_the_parent(delay):
    # A fork takes the loader's lock before the collector's. The first
    # initialization of a process opens the IOReport library; done under the
    # collector's lock, a fork from another thread at that moment left both
    # threads waiting for each other.
    environment = {**os.environ, "PYTHONWARNINGS": "ignore"}
    result = subprocess.run([sys.executable, "-c", _FORK_DURING_FIRST_INITIALIZATION, str(delay)],
                            capture_output=True, text=True, timeout=20, env=environment)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0", result.stdout


# The GPU's clock is not among them: a GPU that stayed off for a whole
# interval has no clock, and a fresh snapshot then reports it unavailable.
_INTERVAL_METRICS = ("cpu.frequency_mhz.mean", "gpu.0.utilization_ratio")


def test_macos_fresh_snapshots_measure_their_own_interval():
    # The IOReport clocks and the GPU's utilization are means over an
    # interval. Their counters are cumulative, so a fresh snapshot measures
    # from the previous fresh snapshot on its own baseline: it is fresh while
    # recording too, and it leaves the sampler's interval whole. A snapshot
    # sooner than 50 ms after the previous one keeps that one's value.
    ovpc.shutdown()
    rates = {"cpu.frequency_mhz.mean": 1, "gpu.clock_sm_mhz": 10, "gpu.utilization_ratio": 10,
             "gpu.memory.used_bytes": 10}
    assert ovpc.init("snapshots", metrics={"*": False, **{name: {"enabled": True, "hz": hz}
                                                          for name, hz in rates.items()}}) == ovpc.OK
    try:
        capability = ovpc.hardware_info()["capability"]
        time.sleep(0.08)
        idle = ovpc.snapshot(mode="fresh")["metrics"]
        assert ovpc.start_collection() == ovpc.OK
        started = time.monotonic()
        time.sleep(1.2)
        spaced, hurried, latest = [], [], []
        for _ in range(12):
            time.sleep(0.08)
            spaced.append(ovpc.snapshot(mode="fresh")["metrics"])
            hurried.append(ovpc.snapshot(mode="fresh")["metrics"])
            latest.append(ovpc.snapshot(mode="latest")["metrics"])
        assert ovpc.stop_collection() == ovpc.OK
        elapsed = time.monotonic() - started
        series = {entry["name"]: entry for entry in ovpc.run()["series"]}
    finally:
        ovpc.shutdown()
    expected = []
    if capability["cpu_frequency_source"] == "ioreport":
        expected.append("cpu.frequency_mhz.mean")
        # Without a recording a fresh snapshot reads them the same way.
        assert idle["cpu.frequency_mhz.mean"]["available"] and idle["cpu.frequency_mhz.mean"]["fresh"]
    if capability["gpu_utilization_source"] == "ioreport":
        expected.append("gpu.0.utilization_ratio")
        assert idle["gpu.0.utilization_ratio"]["available"] and idle["gpu.0.utilization_ratio"]["fresh"]
    for name in expected:
        fresh = [snapshot[name]["available"] and snapshot[name]["fresh"] for snapshot in spaced]
        assert sum(fresh) >= len(fresh) - 2, (name, fresh)
        # Back to back there is no interval to close: the value stands, not
        # fresh. A thread held up between the two calls can miss that.
        assert all(snapshot[name]["available"] for snapshot in hurried), name
        stale = [snapshot[name]["fresh"] is False for snapshot in hurried]
        assert sum(stale) >= len(stale) - 2, (name, stale)
    for name in _INTERVAL_METRICS:
        seen = [snapshot[name]["available"] for snapshot in latest if name in snapshot]
        if any(seen):
            assert sum(seen) >= 0.9 * len(seen), (name, sum(seen), len(seen))
    # Two dozen queries did not add to, or split, what the sampler recorded.
    if "gpu.0.utilization_ratio" in series:
        times = series["gpu.0.utilization_ratio"]["t"]
        assert 1 <= len(times) <= int(elapsed) + 1, (elapsed, times)
        assert all(later - earlier >= 0.99 for earlier, later in zip(times[:-1], times[1:-1]))
    if "cpu.frequency_mhz.mean" in series:
        assert len(series["cpu.frequency_mhz.mean"]["t"]) <= int(elapsed) + 2


def test_macos_timestamps_share_python_monotonic_clock():
    # Darwin's CLOCK_MONOTONIC includes sleep; time.monotonic() does not.
    ovpc.shutdown()
    assert ovpc.init("clock", gpu=False, metrics={"*": False}) == ovpc.OK
    try:
        before = time.monotonic()
        stamp = ovpc.snapshot(mode="fresh")["timestamp"]
        after = time.monotonic()
    finally:
        ovpc.shutdown()
    assert before - 0.01 <= stamp <= after + 0.01


def test_macos_process_start_anchor_uses_sampler_clock():
    # Darwin's CLOCK_MONOTONIC_RAW, like its CLOCK_MONOTONIC, counts sleep;
    # the process-start anchor comes from mach_absolute_time. Launch-to-init
    # must agree across every exported clock, with no sleep-since-boot offset.
    ovpc.shutdown()
    assert ovpc.init("anchors", gpu=False, metrics={"*": False}) == ovpc.OK
    try:
        anchors = {entry["label"]: entry for entry in ovpc.run()["anchors"]}
        start, initialized = anchors["process_start"], anchors["init"]
        wall_age = initialized["realtime"] - start["realtime"]
        ages = {clock: initialized[clock] - start[clock] for clock in ("monotonic", "monotonic_raw")}
        assert abs(ages["monotonic"] - ages["monotonic_raw"]) < 0.05, ages
        # The wall clock can be stepped or slewed while the process runs. What
        # it gained or lost since the tests were collected is in the wall age
        # and in no sampler clock, so it is taken out; an earlier step is why
        # the bound stays loose. A sleep-since-boot offset is hours.
        stepped = _wall_lead() - _WALL_LEAD_AT_COLLECTION
        for clock, measured_age in ages.items():
            assert abs(measured_age - (wall_age - stepped)) < 1.0, (clock, measured_age, wall_age, stepped)
    finally:
        ovpc.shutdown()


_PROBE = """
import ctypes, json, os
from ovperf_collector import _binding

class Info(ctypes.Structure):
    _fields_ = [("fname", ctypes.c_char_p), ("fbase", ctypes.c_void_p),
                ("sname", ctypes.c_char_p), ("saddr", ctypes.c_void_p)]

preload = os.environ.pop("PROBE_PRELOAD", "")
if preload:
    ctypes.CDLL(preload, mode=ctypes.RTLD_GLOBAL)
try:
    lib = _binding._ensure()
except ImportError:
    print(json.dumps({"path": None, "image": None}))
else:
    libsystem = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    libsystem.dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(Info)]
    info = Info()
    assert libsystem.dladdr(ctypes.cast(lib.ovpc_get_version, ctypes.c_void_p), ctypes.byref(info))
    print(json.dumps({"path": _binding._path, "image": os.path.realpath(info.fname.decode())}))
"""


def _load_in_fresh_process(cwd: Path, explicit: str | None = None, preload: str | None = None) -> dict:
    """The loader's chosen candidate and the image dyld actually loaded."""
    package = Path(__file__).resolve().parents[1] / "src"
    environment = {key: value for key, value in os.environ.items() if key != "OVPC_LIBRARY"}
    environment["PYTHONPATH"] = str(package)
    if explicit:
        environment["OVPC_LIBRARY"] = explicit
    if preload:
        environment["PROBE_PRELOAD"] = preload
    result = subprocess.run([sys.executable, "-c", _PROBE], cwd=cwd, env=environment,
                            text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout)


def test_libraries_in_the_working_directory_are_not_loaded_implicitly(tmp_path):
    # dyld resolves a bare name against the working directory and
    # find_library accepts a bare name found there; neither stale copy may be
    # what gets loaded without an explicit request.
    built = Path(ovpc.library_path()).read_bytes()
    for name in (SONAME, "libovperf_collector.dylib"):
        (tmp_path / name).write_bytes(built)
    loaded = _load_in_fresh_process(tmp_path)
    if loaded["image"] is not None:
        assert Path(loaded["image"]).parent != tmp_path.resolve(), loaded


def test_explicit_bare_name_override_is_loaded_as_given(tmp_path):
    copy = tmp_path / SONAME
    copy.write_bytes(Path(ovpc.library_path()).read_bytes())
    loaded = _load_in_fresh_process(tmp_path, explicit=SONAME)
    assert loaded == {"path": SONAME, "image": str(copy.resolve())}


def test_bare_name_shares_an_already_loaded_library(tmp_path):
    # A C++ host that already loaded the library shares it with Python.
    built = str(Path(ovpc.library_path()).resolve())
    loaded = _load_in_fresh_process(tmp_path, preload=built)
    assert loaded == {"path": SONAME, "image": built}


def test_thread_names_keep_the_longest_utf8_prefix_macos_allows():
    # macOS keeps 63 bytes; a three-byte character that would end at byte 64
    # is dropped whole. Linux keeps 15 and Windows the full name.
    import ctypes

    system = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    system.pthread_self.restype = ctypes.c_void_p
    system.pthread_getname_np.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]

    def current():
        buffer = ctypes.create_string_buffer(64)
        assert system.pthread_getname_np(system.pthread_self(), buffer, len(buffer)) == 0
        return buffer.value.decode()

    original = current()
    try:
        assert ovpc.set_thread_name("a" * 61 + "€-tail") == ovpc.API_SUCCESS
        assert current() == "a" * 61
        assert ovpc.set_thread_name("b" * 63) == ovpc.API_SUCCESS
        assert current() == "b" * 63
    finally:
        if original:
            ovpc.set_thread_name(original)
