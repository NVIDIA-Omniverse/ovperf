# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measurement windows: a session must bound what an export contains."""

from __future__ import annotations

import json
import sys
import time

import pytest


def test_window_excludes_what_happened_outside(collector, tmp_path):
    collector.counter("window.before").set(1.0)

    with collector.session("measured") as window:
        collector.counter("window.inside").set(2.0)
        time.sleep(0.05)

    collector.counter("window.after").set(3.0)

    scoped = collector.summary(window.id)
    assert "window.inside" in scoped
    assert "window.before" not in scoped
    assert "window.after" not in scoped

    whole = collector.summary()
    assert {"window.before", "window.inside", "window.after"} <= set(whole)

    path = tmp_path / "window.json"
    assert collector.export(str(path), window.id) == 0
    doc = json.loads(path.read_text())
    names = {s["name"] for s in doc["series"]}
    assert "window.inside" in names
    assert "window.after" not in names


def test_sessions_may_nest(collector):
    with collector.session("outer") as outer:
        collector.counter("nest.outer").set(1.0)
        time.sleep(0.02)
        with collector.session("inner") as inner:
            collector.counter("nest.inner").set(2.0)
            time.sleep(0.02)
        collector.counter("nest.tail").set(3.0)

    assert "nest.inner" in collector.summary(inner.id)
    assert "nest.tail" not in collector.summary(inner.id)
    assert {"nest.outer", "nest.inner", "nest.tail"} <= set(collector.summary(outer.id))


def test_window_summary_handles_different_sample_counts(collector):
    empty = collector.counter("scratch.empty")
    one = collector.counter("scratch.one")
    many = collector.counter("scratch.many")
    fewer = collector.counter("scratch.fewer")
    with collector.session("scratch sizes") as window:
        one.set(7.0)
        for value in (1.0, 3.0, 5.0, 7.0):
            many.set(value)
        fewer.set(11.0)
        fewer.set(13.0)
    time.sleep(0.005)
    empty.set(99.0)
    many.set(999.0)

    scoped = collector.summary(window.id)
    assert "scratch.empty" not in scoped
    assert scoped["scratch.one"]["n"] == 1
    for field in ("mean", "min", "max", "p50", "p95", "p99"):
        assert scoped["scratch.one"][field] == 7.0
    assert scoped["scratch.many"]["n"] == 4
    assert scoped["scratch.many"]["min"] == 1.0
    assert scoped["scratch.many"]["max"] == 7.0
    assert scoped["scratch.many"]["p50"] == 3.0
    assert scoped["scratch.many"]["p95"] == 7.0
    assert scoped["scratch.fewer"]["n"] == 2
    assert scoped["scratch.fewer"]["min"] == 11.0
    assert scoped["scratch.fewer"]["max"] == 13.0
    assert collector.summary()["scratch.many"]["n"] == 5


def test_explicit_begin_end(collector):
    handle = collector.session_begin("explicit")
    assert handle
    collector.counter("explicit.metric").set(1.0)
    collector.session_end(handle)
    assert "explicit.metric" in collector.summary(handle)


def test_session_listed_in_run_document(collector):
    with collector.session("listed") as window:
        time.sleep(0.02)
    entry = next(s for s in collector.run()["sessions"] if s["id"] == window.id)
    assert entry["name"] == "listed"
    assert entry["t_end"] > entry["t_begin"]
    # Each session carries the summary of its own window, so a reader of the
    # file alone gets the steady state without recomputing it from the series.
    # Same figures as the API's scoped summary: same window, same code path.
    assert entry["summary"] == collector.summary(window.id)
    whole = collector.summary()
    for name, stats in entry["summary"].items():
        assert stats["n"] <= whole[name]["n"], name


def test_open_session_has_no_end_yet(collector):
    window = collector.session_begin("dangling")
    entry = next(s for s in collector.run()["sessions"] if s["id"] == window)
    # Still open: JSON has no spelling for infinity, so it serialises as null.
    assert entry["t_end"] is None


def test_scoped_run_clips_every_session_summary(collector, tmp_path):
    with collector.session("owner") as owner:
        with collector.session("previous") as previous:
            collector.counter("scope.probe").set(987654.0)
        time.sleep(0.002)
        with collector.session("current") as current, collector.session("measured") as measured:
            collector.counter("scope.probe").set(2.0)
        path = tmp_path / "scoped.json"
        assert collector.export(str(path), current.id) == collector.OK
        doc = json.loads(path.read_text())
        sessions = {s["id"]: s for s in doc["sessions"]}
        assert set(sessions) == {owner.id, current.id, measured.id}
        assert "987654" not in json.dumps(doc)
        for s in sessions.values():
            assert s["summary"]["scope.probe"]["max"] == 2.0
            assert s["t_begin"] >= sessions[current.id]["t_begin"]
            assert s["t_end"] <= sessions[current.id]["t_end"]
        whole = collector.run(0)
        assert previous.id in {s["id"] for s in whole["sessions"]}
        assert whole["summary"]["scope.probe"]["max"] == 987654.0


def test_unknown_run_window_does_not_export_lifetime(collector, tmp_path):
    collector.counter("private.to.owner").set(42.0)
    assert collector.run(999999) == {}
    path = tmp_path / "keep.json"
    path.write_text("keep existing output")
    assert collector.export(str(path), 999999) != collector.OK
    assert path.read_text() == "keep existing output"
    missing = tmp_path / "missing.json"
    assert collector.export(str(missing), 999999) != collector.OK
    assert not missing.exists()


# ---------------------------------------------------------------- annotations
def test_annotation_records_an_instant(collector):
    """A session marks a span; an annotation marks a point in time."""
    assert collector.annotate("cache_dropped", "echo 3 > drop_caches") == collector.OK
    assert collector.annotate("first_frame") == collector.OK

    notes = collector.run()["annotations"]
    by_name = {a["name"]: a for a in notes}
    assert by_name["cache_dropped"]["text"] == "echo 3 > drop_caches"
    assert by_name["first_frame"]["text"] == ""
    # Ordered in time, and stamped on the same clock as the series.
    assert by_name["cache_dropped"]["t"] <= by_name["first_frame"]["t"]


def test_annotations_are_scoped_by_the_window(collector):
    """The point of a window is that everything in the document narrows with
    it -- an annotation from before the phase must not appear inside it."""
    collector.annotate("before")
    with collector.session("phase") as window:
        collector.annotate("inside")
    collector.annotate("after")

    scoped = {a["name"] for a in collector.run(window.id)["annotations"]}
    assert scoped == {"inside"}
    whole = {a["name"] for a in collector.run()["annotations"]}
    assert {"before", "inside", "after"} <= whole


# ------------------------------------------------------------------ metadata
def test_metadata_names_the_run_in_the_document(collector):
    """The machine record says where a run happened; metadata says what it was."""
    assert collector.set_metadata("benchmark", "example_benchmark.scene_a") == collector.OK
    assert collector.set_metadata("scene", "warehouse") == collector.OK
    # A key set twice keeps the last value, and replacing needs no room.
    assert collector.set_metadata("scene", "warehouse_a.usda") == collector.OK
    assert collector.set_metadata("") == collector.API_ERROR_INVALID_ARGUMENT
    assert collector.run()["metadata"] == {
        "benchmark": "example_benchmark.scene_a",
        "scene": "warehouse_a.usda",
    }


def test_metadata_has_a_limit_and_reports_it(collector):
    for i in range(32):
        assert collector.set_metadata(f"k{i}", "v") == collector.OK
    assert collector.set_metadata("k32", "v") == collector.API_ERROR_FULL
    assert collector.set_metadata("k0", "again") == collector.OK
    assert collector.run()["metadata"]["k0"] == "again"


def test_process_start_anchor_precedes_init(collector):
    """Launch-to-first-frame can be measured inside the process: the run
    document knows when the process was born, not only when init() ran.

    On many-core hosts btime can be beyond 16 KiB in /proc/stat; the native
    reader must agree with the streaming Python reader there too.
    """
    anchors = {a["label"]: a for a in collector.run()["anchors"]}
    assert "process_start" in anchors and "init" in anchors
    start, init = anchors["process_start"], anchors["init"]
    assert 0.0 <= init["realtime"] - start["realtime"] < 3600.0
    assert start["monotonic"] > 0.0
    if sys.platform == "darwin":
        # No Python reader on macOS: the anchor, read by the library, is the record.
        assert collector.process_start_time() is None
    else:
        # The Python helper reads the same kernel record, to the clock tick.
        assert abs(collector.process_start_time() - start["realtime"]) < 0.02


def test_annotation_needs_a_name(collector):
    assert collector.annotate("") == collector.API_ERROR_INVALID_ARGUMENT
    assert collector.get_last_error()


# ----------------------------------------------------------------- auto flush
def test_auto_flush_writes_without_being_asked(collector, tmp_path):
    """Durability: a run that dies still leaves everything up to the last
    flush on disk. The sampler thread does the writing."""
    import json
    import time

    target = tmp_path / "auto.json"
    assert collector.set_auto_flush(str(target), 1) == collector.OK
    assert collector.auto_flush_seconds() == 1

    collector.counter("flush.probe", "count").set(7.0)
    deadline = time.time() + 6
    while time.time() < deadline and not target.exists():
        time.sleep(0.1)

    assert target.exists(), "the sampler never flushed"
    doc = json.loads(target.read_text())
    assert doc["summary"]["flush.probe"]["max"] == 7.0
    # No leftover temporary: the write renames over the target.
    assert not (tmp_path / "auto.json.tmp").exists()


def test_flush_now_does_not_wait_for_the_interval(collector, tmp_path):
    import json

    target = tmp_path / "now.json"
    collector.set_auto_flush(str(target), 3600)  # far away
    collector.counter("flush.immediate", "count").set(1.0)
    assert collector.flush_now() == collector.OK
    assert json.loads(target.read_text())["summary"]["flush.immediate"]["max"] == 1.0


def test_flush_needs_a_path(collector):
    assert collector.set_auto_flush(None, 60) == collector.API_ERROR_INVALID_ARGUMENT
    assert collector.get_last_error()
    assert collector.flush_now() == collector.API_ERROR_INVALID_ARGUMENT


def test_file_apis_accept_path_objects(collector, tmp_path):
    """Path objects work wherever a file is written, as export_csv() takes them."""
    import json
    from pathlib import Path

    with collector.session("window") as window:
        collector.counter("paths.probe", "count").set(1.0)
    assert collector.export(tmp_path / "run.json") == collector.OK
    assert window.export(tmp_path / "window.json") == collector.OK
    assert collector.export(bytes(tmp_path / "bytes.json")) == collector.OK
    assert collector.set_auto_flush(tmp_path / "flush.json", 3600) == collector.OK
    assert collector.flush_now() == collector.OK
    for name in ("run.json", "window.json", "bytes.json", "flush.json"):
        assert json.loads((tmp_path / name).read_text())["schema"] == "ovperf_collector.run.v1"
    assert collector.set_auto_flush(None, 0) == collector.OK
    assert collector.auto_flush_seconds() == 0
    # The CSV context sidecar follows the path as given.
    assert collector.export_csv(Path(tmp_path / "run.csv"), include_context=True) == collector.OK
    assert (tmp_path / "run.csv.metadata.json").exists()


def test_a_path_with_a_nul_names_no_other_file(collector, tmp_path):
    """The native writers stop at a NUL, so the prefix would be written instead."""
    import pytest

    target = str(tmp_path / "run.json")
    with pytest.raises(ValueError):
        collector.export(target + "\0.bak")
    with pytest.raises(ValueError):
        collector.set_auto_flush(target + "\0.bak", 60)
    assert not (tmp_path / "run.json").exists()


@pytest.mark.parametrize("seconds", [-1, 2**64])
def test_a_flush_interval_that_would_wrap_is_refused(collector, tmp_path, seconds):
    """-1 wrapped to an interval no run outlives, 2**64 to 0 (flushing off)."""
    import pytest

    assert collector.set_auto_flush(str(tmp_path / "kept.json"), 5) == collector.OK
    with pytest.raises(ValueError):
        collector.set_auto_flush(str(tmp_path / "flush.json"), seconds)
    assert collector.auto_flush_seconds() == 5


def test_a_flush_path_that_does_not_fit_is_refused(collector, tmp_path):
    assert collector.set_auto_flush(str(tmp_path / ("x" * 600)), 60) == collector.API_ERROR_INVALID_ARGUMENT
    assert "511" in collector.get_last_error()
