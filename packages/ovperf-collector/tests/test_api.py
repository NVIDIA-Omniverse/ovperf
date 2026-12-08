# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lifecycle, metrics and the run document."""

from __future__ import annotations

import json
import sys
import time

import ovperf_collector
import pytest


def test_import_does_not_require_init():
    assert ovperf_collector.__version__
    assert ovperf_collector.library_path()


def test_init_is_reference_counted():
    """Two OV libraries in one process share one sampler and one lifetime.

    The second init shares resources with the explicitly started sampler,
    and -- the part that matters -- the first shutdown does NOT stop
    it while the second holder is still using it.
    """
    ovperf_collector.shutdown()
    assert ovperf_collector.init("first") == ovperf_collector.OK
    try:
        assert ovperf_collector.is_initialized()
        assert not ovperf_collector.is_running()
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        assert ovperf_collector.init("second") == ovperf_collector.API_ERROR_ALREADY_RUNNING
        assert ovperf_collector.is_running()

        assert ovperf_collector.shutdown() == ovperf_collector.OK
        assert ovperf_collector.is_running(), "the second holder still needs it"
    finally:
        ovperf_collector.shutdown()
    assert not ovperf_collector.is_running()
    assert not ovperf_collector.is_initialized()


def test_shutdown_without_a_reference_is_reported():
    ovperf_collector.shutdown()
    assert ovperf_collector.shutdown() == ovperf_collector.API_ERROR_NOT_RUNNING
    assert ovperf_collector.get_last_error()


def test_now_advances(collector):
    first = collector.now()
    time.sleep(0.02)
    assert collector.now() > first


def test_counter_records_and_accumulates(collector):
    c = collector.counter("test.counter", "count")
    c.set(10.0)
    assert c.last == 10.0
    c.add(5.0)
    assert c.last == 15.0
    assert collector.summary()["test.counter"]["max"] == 15.0


def test_same_metric_name_returns_one_slot(collector):
    assert collector.metric("test.shared", "B") == collector.metric("test.shared", "B")


def test_scope_records_duration(collector):
    with collector.scope("sleeper"):
        time.sleep(0.05)
    s = collector.summary()["scope.sleeper.duration_ms"]
    assert s["n"] == 1
    # Sleep is a floor, not a promise of precision, so only the floor is asserted.
    assert s["max"] >= 45.0


def test_explicit_scope_pair(collector):
    handle = collector.scope_begin("explicit")
    assert handle
    time.sleep(0.01)
    collector.scope_end(handle)
    assert "scope.explicit.duration_ms" in collector.summary()


def test_nested_scopes_both_recorded(collector):
    with collector.scope("outer"), collector.scope("inner"):
        time.sleep(0.01)
    summary = collector.summary()
    assert "scope.outer.duration_ms" in summary
    assert "scope.inner.duration_ms" in summary


def test_frame_tick_needs_two_calls(collector):
    collector.frame_tick("solo")
    assert "rate.solo.interval_ms" not in collector.summary()
    time.sleep(0.01)
    collector.frame_tick("solo")
    assert collector.summary()["rate.solo.interval_ms"]["n"] == 1


def test_frame_tick_count_records_one_sample_per_frame(collector):
    """A presenter polled once per UI frame may learn of several arrivals at
    once; `count` keeps n an honest frame count and the rate exact."""
    started = time.monotonic()
    collector.frame_tick("burst")
    time.sleep(0.02)
    collector.frame_tick("burst", count=3)
    elapsed = time.monotonic() - started
    entry = collector.summary()["rate.burst.interval_ms"]
    assert entry["n"] == 3
    assert entry["min"] == entry["max"]  # the interval split evenly
    # hz is frames over the summed intervals: 3 frames in ~20 ms, ~150 Hz.
    assert abs(entry["hz"] - 3 * 1000.0 / (3 * entry["mean"])) < 1e-6
    # macOS coalesces a background process's timers, so the sleep can run
    # well past 20 ms there; the measured gap bounds the rate instead.
    slowest = 3.0 / (elapsed + 0.02) if sys.platform == "darwin" else 50.0
    assert slowest < entry["hz"] < 400.0


def test_scope_duration_has_no_rate(collector):
    # A scope duration does not tile the clock, so it carries no rate.
    with collector.scope("no_rate"):
        pass
    assert "hz" not in collector.summary()["scope.no_rate.duration_ms"]


def test_host_metrics_are_collected(collector):
    # Several sampler periods at 50 Hz, with slack for a loaded CI runner.
    time.sleep(0.3)
    summary = collector.summary()
    assert summary["process.memory.rss_bytes"]["n"] > 0
    assert summary["cpu.process.utilization_ratio"]["n"] > 0
    assert summary["cpu.system.utilization_ratio"]["n"] > 0


@pytest.mark.parametrize("collector", [{'metrics': {'system.memory.available_bytes': True}}], indirect=True)
def test_thread_count_is_sampled(collector):
    """The 1 Hz slow tick also runs when collection starts."""
    time.sleep(0.3)
    threads = collector.summary()["process.threads_count"]
    # This interpreter plus the sampler thread at the very least.
    assert threads["n"] > 0 and threads["min"] >= 2, threads


@pytest.mark.parametrize("collector", [{'metrics': {'system.memory.available_bytes': True}}], indirect=True)
def test_host_headroom_is_sampled(collector):
    """The 1 Hz slow tick also runs when collection starts."""
    time.sleep(0.3)
    available = collector.summary()["system.memory.available_bytes"]
    total = ovperf_collector.hardware_info()["memory"]["total_bytes"]
    assert available["n"] > 0
    assert 0 < available["min"] <= available["max"] <= total, (available, total)


def test_non_finite_samples_are_dropped_not_accumulated(collector):
    """One NaN accumulated into the running mean makes every later statistic
    NaN, exported as JSON null, and a consumer summing means trips over it.
    NVML's GPM path can return one. A non-number is not a sample."""
    import math

    c = collector.counter("probe.nan_bytes", "B")
    c.set(10.0)
    c.set(float("nan"))
    c.set(float("inf"))
    c.set(float("-inf"))
    c.set(30.0)
    entry = collector.summary()["probe.nan_bytes"]
    assert entry["n"] == 2
    assert entry["min"] == 10.0 and entry["max"] == 30.0
    for key in ("mean", "min", "max", "p50", "p95", "p99"):
        assert entry[key] is not None and math.isfinite(entry[key]), key


@pytest.mark.parametrize("collector", [{'metrics': {'process.tree.*': True}}], indirect=True)
def test_process_tree_rss_counts_a_worker_process(collector):
    """A worker's memory belongs to the measurement.

    A harness may render in subprocesses, so a sampler has to sum the whole
    process tree. A collector that read /proc/self only would report the
    parent's few MiB and miss the renderer. The child touches every page of a
    96 MiB buffer so the pages are resident, not merely reserved.
    """
    import subprocess
    import sys
    import time

    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, time\n"
            "b = bytearray(96 * 1024 * 1024)\n"
            "b[::4096] = b'x' * len(b[::4096])\n"
            "sys.stdout.write('ready\\n'); sys.stdout.flush()\n"
            "time.sleep(10)\n",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout.readline().strip() == "ready"
        # A session boundary re-discovers descendants at once, so the window
        # does not wait for the 1 Hz sweep.
        with collector.session("worker"):
            time.sleep(0.3)
        summary = collector.summary()
    finally:
        child.kill()
        child.wait()

    assert summary["process.tree.process_count"]["max"] >= 2
    own = summary["process.memory.rss_bytes"]["max"]
    tree = summary["process.tree.rss_bytes"]["max"]
    assert tree - own >= 64 * 1024 * 1024, f"tree {tree} vs own {own}"
    assert collector.hardware_info()["capability"]["process_tree"] is True


@pytest.mark.parametrize("collector", [{'metrics': {'process.tree.*': True}}], indirect=True)
def test_process_tree_rss_never_reads_below_the_process_itself(collector):
    """Without children the two series describe the same pages."""
    import time

    time.sleep(0.25)
    summary = collector.summary()
    assert summary["process.tree.process_count"]["min"] >= 1
    assert summary["process.tree.rss_bytes"]["max"] >= summary["process.memory.rss_bytes"]["min"]


def test_cpu_utilisation_is_a_ratio_of_the_allowance(collector):
    time.sleep(0.3)
    s = collector.summary()["cpu.process.utilization_ratio"]
    # Against its own allowance a process cannot exceed 1.0 by more than
    # sampling jitter. A host-core denominator inside a container would report
    # a fraction of the truth instead, and report it silently.
    assert s["min"] >= 0.0
    assert s["max"] <= 1.5


def test_run_document_shape(collector):
    collector.counter("test.shape").set(1.0)
    doc = collector.run()
    assert doc["schema"] == "ovperf_collector.run.v1"
    assert doc["component"] == "pytest"
    assert doc["pid"] > 0
    assert "hardware" in doc
    assert any(s["name"] == "test.shape" for s in doc["series"])
    assert "test.shape" in doc["summary"]


def test_export_writes_parseable_json(collector, tmp_path):
    collector.counter("test.export").set(3.0)
    path = tmp_path / "run.json"
    assert collector.export(str(path)) == ovperf_collector.OK
    doc = json.loads(path.read_text())
    assert doc["schema"] == "ovperf_collector.run.v1"
    # The hardware record travels inside the export, not beside it.
    assert doc["hardware"]["os"]["kernel"]
    assert doc["hardware"]["memory"]["available_bytes"] is not None


def test_export_is_valid_utf8_when_a_label_is_cut_inside_a_character(collector, tmp_path):
    # Metadata values keep 255 bytes: this one is cut after the first byte of
    # its last character. The file must still decode as strict UTF-8.
    assert collector.set_metadata("place", "a" * 254 + "\u00e9") == ovperf_collector.OK
    assert collector.annotate("\u00e9" * 200) == ovperf_collector.OK
    path = tmp_path / "run.json"
    assert collector.export(str(path)) == ovperf_collector.OK
    doc = json.loads(path.read_bytes().decode("utf-8", errors="strict"))
    assert doc["metadata"]["place"] == "a" * 254 + "\ufffd"
    # Annotation names keep 159 bytes: 79 two-byte characters and the lead
    # byte of the next one, which becomes U+FFFD.
    names = [a["name"] for a in doc["annotations"]]
    assert names == ["\u00e9" * 79 + "\ufffd"]


def test_summary_percentiles_present(collector):
    c = collector.counter("test.percentiles")
    for i in range(100):
        c.set(float(i))
    s = collector.summary()["test.percentiles"]
    assert s["n"] == 100
    assert s["p50"] <= s["p95"] <= s["p99"] <= s["max"]


def test_metric_kind_travels_with_the_series(collector):
    """A consumer used to infer "counter" from the name suffix. The kind is now
    stated on every summary entry and series, so the export says how to read
    it rather than leaving the reader to guess from the spelling."""
    import time

    collector.counter("kind.gauge").set(1.0)
    collector.counter("kind.total", "bytes", kind=collector.METRIC_COUNTER).set(10.0)
    with collector.scope("kind_scope"):
        pass
    time.sleep(0.3)  # a few sampler ticks, so the built-in counters have samples

    doc = collector.run()
    kinds = {s["name"]: s["kind"] for s in doc["series"]}
    assert kinds["kind.gauge"] == "gauge"
    assert kinds["kind.total"] == "counter"
    assert kinds["scope.kind_scope.duration_ms"] == "duration"
    assert kinds["cpu.process.user_s"] == "counter"
    assert kinds["cpu.process.utilization_ratio"] == "gauge"
    assert doc["summary"]["kind.total"]["kind"] == "counter"


def test_metric_kind_stays_with_first_registration(collector):
    collector.counter("kind.total", "bytes", kind=collector.METRIC_COUNTER).set(10.0)
    # A name keeps the kind it was first registered with, and the handle is
    # the same one.
    first = collector.metric("kind.total", "bytes")
    assert collector.metric("kind.total", "bytes", collector.METRIC_GAUGE) == first
    assert collector.summary()["kind.total"]["kind"] == "counter"


def test_metric_kind_rejects_out_of_range(collector):
    # Out of range is refused, not clamped to something.
    assert collector.metric("kind.bad", "", 99) < 0


def test_calls_before_init_do_not_raise():
    ovperf_collector.shutdown()
    assert not ovperf_collector.is_initialized()
    assert not ovperf_collector.is_running()
    assert ovperf_collector.now() == 0.0
    assert ovperf_collector.summary() == {}
    assert ovperf_collector.metric("test.early", "") < 0
    ovperf_collector.frame_tick("nobody")
    ovperf_collector.mark("nobody")


def test_slot_handles_survive_a_restart():
    # A static Counter inside an OV library outlives any number of harness
    # runs. Before slot handles carried a generation, the second run wrote
    # 1234 into whichever metric happened to inherit the old index.
    ovperf_collector.shutdown()
    assert ovperf_collector.init("first-run") == ovperf_collector.OK
    assert ovperf_collector.start_collection() == ovperf_collector.OK
    survivor = ovperf_collector.counter("restart.survivor", "count")
    survivor.set(1.0)
    ovperf_collector.shutdown()

    assert ovperf_collector.init("second-run") == ovperf_collector.OK
    try:
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        decoy = ovperf_collector.counter("restart.decoy", "count")
        decoy.set(11.0)
        survivor.set(1234.0)
        summary = ovperf_collector.summary()
        assert summary["restart.survivor"]["max"] == 1234.0
        assert summary["restart.decoy"]["max"] == 11.0
    finally:
        ovperf_collector.shutdown()


def test_stale_handle_from_raw_c_is_ignored():
    ovperf_collector.shutdown()
    assert ovperf_collector.init("gen-a") == ovperf_collector.OK
    stale = ovperf_collector.metric("stale.metric", "count")
    generation = ovperf_collector._binding.lib.ovpc_generation()
    ovperf_collector.shutdown()

    assert ovperf_collector.init("gen-b") == ovperf_collector.OK
    try:
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        assert ovperf_collector._binding.lib.ovpc_generation() != generation
        fresh = ovperf_collector.metric("fresh.metric", "count")
        ovperf_collector.record(stale, 999.0)
        ovperf_collector.record(fresh, 5.0)
        summary = ovperf_collector.summary()
        assert "stale.metric" not in summary
        assert summary["fresh.metric"]["max"] == 5.0
    finally:
        ovperf_collector.shutdown()


def test_every_metric_name_follows_the_convention(collector):
    """docs/naming.md is normative, so it is enforced rather than trusted.

    The rule that actually catches mistakes is the unit suffix: a name without
    one forces every consumer to guess whether a number is bytes or MiB, and
    that guess is made silently and separately in each of them.
    """
    import time

    with collector.scope("probe"):
        pass
    collector.frame_tick("probe")
    time.sleep(0.02)
    collector.frame_tick("probe")
    collector.counter("probe.widget_count").set(1)
    time.sleep(0.2)

    units = ("_bytes", "_ratio", "_ms", "_us", "_s", "_mhz", "_count", "_c", "_mask", "_code")
    aggregates = (".min", ".mean", ".max")
    offenders = [name for name in collector.summary() if not name.endswith(units + aggregates)]
    assert offenders == [], f"names without a unit suffix: {offenders}"


def test_ratios_are_zero_to_one_not_percent(collector):
    """0..100 in a series named _ratio is the mistake this catches."""
    import time

    time.sleep(0.3)
    for name, stats in collector.summary().items():
        if not name.endswith("_ratio") or not stats["n"]:
            continue
        assert stats["max"] <= 1.5, f"{name} looks like a percentage: max={stats['max']}"


# ------------------------------------------------------------------ csv export
def test_csv_export_is_long_format(collector, tmp_path):
    """One row per sample, not a column per metric.

    Sources run at different rates, so a wide table would be mostly empty and
    would need an alignment pass that invents values nobody sampled.
    """
    import csv
    import time

    collector.counter("csv.probe", "count").set(3.0)
    time.sleep(0.15)

    out = tmp_path / "series.csv"
    assert collector.export_csv(str(out)) == collector.OK

    rows = list(csv.DictReader(out.open()))
    assert rows
    assert set(rows[0]) == {"metric", "unit", "kind", "t", "value"}
    probe = [r for r in rows if r["metric"] == "csv.probe"]
    assert probe and float(probe[-1]["value"]) == 3.0
    assert probe[0]["unit"] == "count"
    assert probe[0]["kind"] == "gauge"
    # Timestamps travel with every sample, which is what makes mixed rates work.
    assert all(float(r["t"]) >= 0 for r in rows)


def test_summary_csv_is_one_row_per_metric(collector, tmp_path):
    import csv
    import time

    with collector.scope("csv_scope"):
        time.sleep(0.01)
    time.sleep(0.15)

    out = tmp_path / "summary.csv"
    assert collector.export_summary_csv(str(out)) == collector.OK

    rows = {r["metric"]: r for r in csv.DictReader(out.open())}
    assert "scope.csv_scope.duration_ms" in rows
    row = rows["scope.csv_scope.duration_ms"]
    assert set(row) == {
        "metric", "n", "mean", "min", "max", "p50", "p95", "p99", "unit", "kind",
    }
    assert row["unit"] == "ms"
    assert row["kind"] == "duration"
    assert float(row["max"]) >= 9.0


def test_csv_export_narrows_with_a_window(collector, tmp_path):
    import csv
    import time

    collector.counter("csv.before", "count").set(1.0)
    with collector.session("phase") as window:
        collector.counter("csv.inside", "count").set(1.0)
        time.sleep(0.05)

    out = tmp_path / "scoped.csv"
    assert collector.export_csv(str(out), window.id) == collector.OK
    names = {r["metric"] for r in csv.DictReader(out.open())}
    assert "csv.inside" in names
    assert "csv.before" not in names
