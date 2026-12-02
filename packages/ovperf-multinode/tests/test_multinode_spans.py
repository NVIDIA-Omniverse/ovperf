# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from ovperf.multinode.measurements import to_node, to_reference
from ovperf.multinode import relink, spans



def write_logs(root: Path):
    (root / "app").mkdir(parents=True)
    (root / "compute").mkdir(parents=True)
    (root / "app/app.stderr.log").write_text(
        "[app-op] name=ControlTick sim_time_ns=0 mono_start_ns=10000000000 100.000 ms\n"
        "[app-op] name=ControlTick sim_time_ns=20000000 mono_start_ns=10100000000 100.000 ms\n"
        "noise\n[app-op] name=Late sim_time_ns=0 mono_start_ns=99000000000 1.000 ms\n")
    # The compute host's clock reads 5 s ahead of the app host.
    (root / "compute/solver.stderr.log").write_text(
        "[solver-op] name=Solve sim_time_ns=0 mono_start_ns=15020000000 2.000 ms\n")


def clock(domain, reference, offset_ns=0, uncertainty_ns=0):
    """A measured clock row (``ovperf.multinode.measurements.clock_model``): ``reference = local + offset_ns``."""
    return {"domain": domain, "reference": reference, "offset_ns": offset_ns, "uncertainty_ns": uncertainty_ns, "drift": 0.0,
            "origin_ns": 0, "basis": "test", "kind": "shared" if domain == reference else "estimated"}


ALIGNMENT = {"app": clock("app", "app"), "compute": clock("compute", "app", -5_000_000_000, 300_000)}
PLACEMENT = {"app": ["app"], "compute": ["solver"]}


class Recorder:
    def __init__(self, root):
        self.report_dir, self.artifact_dir, self.artifacts = root, root, {}

    def record_artifact(self, name, *, filename, content, mime_type):
        self.artifacts[name] = content


def test_lanes_share_the_reference_clock_and_keep_only_the_window(tmp_path):
    write_logs(tmp_path)
    doc = spans.span_lanes(tmp_path, PLACEMENT, ALIGNMENT, 10.0, 10.2)
    assert [lane["id"] for lane in doc["lanes"]] == ["app/app/app", "compute/solver/solver"]
    assert doc["lanes"][1]["uncertainty_s"] == .0003
    named = [(doc["names"][s[1]], s[2], s[3]) for s in doc["spans"]]
    assert named == [("ControlTick", 0.0, .1), ("Solve", .02, .002), ("ControlTick", .1, .1)]  # "Late" is outside the window
    assert "links" not in doc  # Without YATP links nothing is linked: no timing inference.


def test_unavailable_clock_omits_the_unaligned_host_lanes(tmp_path):
    write_logs(tmp_path)
    doc = spans.span_lanes(tmp_path, PLACEMENT, ALIGNMENT, 10.0, 10.2)
    named = [(doc["names"][s[1]], s[2], s[3]) for s in doc["spans"]]
    assert spans.span_lanes(tmp_path, PLACEMENT, {**ALIGNMENT, "compute": {"kind": "unavailable"}}, 10.0, 10.2)["lanes"][-1]["host"] == "app"


def test_missing_component_has_no_span_lanes(tmp_path):
    write_logs(tmp_path)
    doc = spans.span_lanes(tmp_path, PLACEMENT, ALIGNMENT, 10.0, 10.2)
    named = [(doc["names"][s[1]], s[2], s[3]) for s in doc["spans"]]
    spans.span_lanes(tmp_path, PLACEMENT, {**ALIGNMENT, "compute": {"kind": "unavailable"}}, 10.0, 10.2)
    assert spans.span_lanes(tmp_path, {"app": ["missing"]}, ALIGNMENT, 10.0, 10.2) is None


def test_a_span_window_keeps_its_spans_timed_from_the_measured_windows_start(tmp_path):
    write_logs(tmp_path)
    # Only [10.01, 10.2] of a window starting at 10.0: the first tick is left out, the rest keep their times.
    doc = spans.span_lanes(tmp_path, PLACEMENT, ALIGNMENT, 10.01, 10.2, origin_s=10.0)
    assert [(doc["names"][s[1]], s[2]) for s in doc["spans"]] == [("Solve", .02), ("ControlTick", .1)]


def test_named_spans_read_existing_yatp_records_and_ignore_other_output():
    log = "\n".join([
        "2026-09-30T10:00:00Z [app-op] name=ControlTick sim_time_ns=0 mono_start_ns=1000000 12.345 ms",
        "[app-op] name=ReadPoses sim_time_ns=0 mono_start_ns=1000100 0.200 ms",
        "[renderer-op] name=ControlTick sim_time_ns=0 mono_start_ns=1000200 1.000 ms",
        "[app-op] name=ControlTick sim_time_ns=20000000 mono_start_ns=bad 1.0 ms",
        "completed 2 control ticks",
        "[app-op] name=ControlTick sim_time_ns=20000000 mono_start_ns=14000000 7 ms",
    ])
    assert spans.named_spans(log, "app", "ControlTick") == [
        {"sim_time_ns": 0, "start_ns": 1_000_000, "end_ns": 13_345_000},
        {"sim_time_ns": 20_000_000, "start_ns": 14_000_000, "end_ns": 21_000_000}]
    assert spans.named_spans(log, "app", "Missing") == []


def test_yatp_spans_keep_every_producer_and_operation():
    log = "x [client-op] name=SyncState sim_time_ns=-1 mono_start_ns=5 0.5 ms\n[solver-op] name=Solve sim_time_ns=0 mono_start_ns=9 2 ms\nnoise"
    assert spans.yatp_spans(log) == [
        {"producer": "client", "name": "SyncState", "sim_time_ns": -1, "start_ns": 5, "end_ns": 500_005},
        {"producer": "solver", "name": "Solve", "sim_time_ns": 0, "start_ns": 9, "end_ns": 2_000_009}]


def test_spans_with_trailing_fields_are_kept_with_their_thread_and_cpu():
    lines = ["[client-op] name=RenderPermitWait sim_time_ns=5000000 mono_start_ns=100 0.001 ms status=ok",
             "[client-op] name=Build sim_time_ns=0 mono_start_ns=200 0.030 ms sensors=1 tid=42 thread_cpu_ns=25000",
             "[client-op] name=Odd sim_time_ns=0 mono_start_ns=300 0.010 ms tid=x thread_cpu_ns=-5",
             "[role.p7.t9-op] name=Plain sim_time_ns=0 mono_start_ns=400 0.010 ms key.call=3"]
    parsed = spans.yatp_spans(lines)
    assert [s["name"] for s in parsed] == ["RenderPermitWait", "Build", "Odd", "Plain"]  # None dropped.
    assert parsed[1]["tid"] == 42 and parsed[1]["cpu_ns"] == 25_000
    assert "tid" not in parsed[2] and "cpu_ns" not in parsed[2]  # Malformed values are ignored, not trusted.
    assert (parsed[3]["producer"], parsed[3]["tid"]) == ("role", 9)  # A producer per thread is one lane per role.


def test_unicode_digits_are_not_kept_as_thread_fields():
    parsed = spans.yatp_spans(["[client-op] name=A sim_time_ns=0 mono_start_ns=1 0.010 ms tid=² thread_cpu_ns=١٢",
                               "[client-op] name=B sim_time_ns=0 mono_start_ns=2 0.010 ms tid=7"])
    assert "tid" not in parsed[0] and "cpu_ns" not in parsed[0] and parsed[1]["tid"] == 7


@pytest.mark.parametrize("details, expected", [
    ("tid=3 tid=7 thread_cpu_ns=11", {"tid": 7, "cpu_ns": 11}),
    ("tid=3=4 thread_cpu_ns", {}),
    ("tid=3 tid thread_cpu_ns=4=5", {}),
])
def test_record_details_keep_partition_and_duplicate_field_semantics(details, expected):
    span = SimpleNamespace(name="Op", sim_time_ns=0, mono_start_ns=1, mono_end_ns=2, details=details)
    record = spans._record(span, "app", None)
    assert {key: record[key] for key in ("tid", "cpu_ns") if key in record} == expected


def test_large_logs_are_streamed_and_lanes_stay_inside_the_dashboard_limit(tmp_path, monkeypatch):
    (tmp_path / "app").mkdir()
    lines = [f"[app-op] name=Tick sim_time_ns={i} mono_start_ns={10_000_000_000 + i * 1000} 0.001 ms\n" for i in range(50)]
    (tmp_path / "app/app.stderr.log").write_text("noise " * 1000 + "\n" + "".join(lines))
    monkeypatch.setattr(Path, "read_text", lambda *a, **k: (_ for _ in ()).throw(AssertionError("whole log read")))
    monkeypatch.setattr(spans, "MAX_LANE_SPANS", 20)
    records = spans.component_records(tmp_path, {"app": ["app"]})
    lanes = spans.span_lanes(tmp_path, {"app": ["app"]}, ALIGNMENT, 10.0, 11.0, records=records)
    assert len(lanes["spans"]) == 20 and lanes["truncated"] == 30
    assert lanes["spans"][0][2] == 0.0  # The earliest spans are the ones kept.


def test_records_are_limited_to_the_window_and_capped_per_component(tmp_path, monkeypatch):
    (tmp_path / "app").mkdir()
    lines = [f"[app-op] name=Tick sim_time_ns={i} mono_start_ns={9_000_000_000 + i * 100_000_000} 1.000 ms\n" for i in range(40)]
    (tmp_path / "app/app.stderr.log").write_text("".join(lines))  # 9.0 s .. 12.9 s on the reference clock
    monkeypatch.setattr(spans, "MAX_LANE_SPANS", 5)
    records = spans.component_records(tmp_path, {"app": ["app"]}, alignment={"app": ALIGNMENT["app"]}, start_s=10.0, end_s=11.0,
                                      extra={("app", "app"): [{"producer": "app", "name": "Extra", "sim_time_ns": 0,
                                                               "start_ns": 10_050_000_000, "end_ns": 10_060_000_000}]})
    kept = records[("app", "app")]
    # The earliest in the window by start time, wherever they came from: the extra record is among them.
    assert [r["start_ns"] for r in kept] == [10_000_000_000, 10_050_000_000, 10_100_000_000, 10_200_000_000, 10_300_000_000]
    assert records.dropped == {("app", "app"): 7}  # 11 in-window log spans and one extra, five kept.
    lanes = spans.span_lanes(tmp_path, {"app": ["app"]}, ALIGNMENT, 10.0, 11.0, records=records)
    assert lanes["truncated"] == 7


def test_earliest_record_cap_keeps_source_order_for_equal_start_times(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "app/app.stderr.log").write_text(
        "[app-op] name=Late sim_time_ns=0 mono_start_ns=10200000000 1 ms\n"
        "[app-op] name=First sim_time_ns=0 mono_start_ns=10000000000 1 ms\n"
        "[app-op] name=Second sim_time_ns=0 mono_start_ns=10000000000 1 ms\n")
    (tmp_path / "app/app.stdout.log").write_text("[app-op] name=Third sim_time_ns=0 mono_start_ns=10000000000 1 ms\n")
    extra = [{"producer": "app", "name": name, "start_ns": start, "end_ns": start + 1}
             for name, start in (("Early", 9_900_000_000), ("Fourth", 10_000_000_000))]
    records = spans.component_records(tmp_path, {"app": ["app"]}, alignment=ALIGNMENT, start_s=9, end_s=11,
                                      extra={("app", "app"): extra}, limit=3)
    assert [record["name"] for record in records[("app", "app")]] == ["Early", "First", "Second"]
    assert records.dropped == {("app", "app"): 3}


def test_records_without_alignment_are_empty(tmp_path, monkeypatch):
    (tmp_path / "app").mkdir()
    lines = [f"[app-op] name=Tick sim_time_ns={i} mono_start_ns={9_000_000_000 + i * 100_000_000} 1.000 ms\n" for i in range(40)]
    (tmp_path / "app/app.stderr.log").write_text("".join(lines))  # 9.0 s .. 12.9 s on the reference clock
    monkeypatch.setattr(spans, "MAX_LANE_SPANS", 5)
    records = spans.component_records(tmp_path, {"app": ["app"]}, alignment={"app": ALIGNMENT["app"]}, start_s=10.0, end_s=11.0,
                                      extra={("app", "app"): [{"producer": "app", "name": "Extra", "sim_time_ns": 0,
                                                               "start_ns": 10_050_000_000, "end_ns": 10_060_000_000}]})
    kept = records[("app", "app")]
    # The earliest in the window by start time, wherever they came from: the extra record is among them.
    lanes = spans.span_lanes(tmp_path, {"app": ["app"]}, ALIGNMENT, 10.0, 11.0, records=records)
    unaligned = spans.component_records(tmp_path, {"app": ["app"]}, alignment={}, start_s=10.0, end_s=11.0)
    assert unaligned == {}


@pytest.mark.parametrize("has_spans", [True, False])
def test_record_spans_surfaces_clock_warnings(tmp_path, has_spans):
    write_logs(tmp_path)
    telemetry = {"window": {"start_s": 10.0, "end_s": 10.2}, "hosts": [
        {"id": "app", "alignment": ALIGNMENT["app"]},
        {"id": "compute", "alignment": {**ALIGNMENT["compute"], "warning": "no clock sample reached the measured end"}}]}
    evidence = {"clock_preflight": {"hosts": {"app": {"round_trip_ms": .2, "loose": False},
                                              "compute": {"round_trip_ms": 7.5, "loose": True}}}}
    placement = PLACEMENT if has_spans else {"app": ["missing"]}
    lanes, warnings = spans.record_spans(Recorder(tmp_path), "demo", 1, tmp_path, placement, telemetry, evidence)
    if has_spans:
        assert [lane["id"] for lane in lanes["lanes"]] == ["app/app/app", "compute/solver/solver"]
        assert not {"links", "phases", "waterfall", "capture_check"} & set(lanes)  # No definition: lanes only.
    else:
        assert lanes is None
    assert warnings == ["compute: no clock sample reached the measured end",
                        "compute: clock round trip 7.5 ms before the run; its spans are placed only to about half of that."]


def test_a_whole_document_cut_is_a_warning(tmp_path, monkeypatch):
    # Each component stays under its own limit; together they pass the document limit.
    for host, component in (("app", "app"), ("compute", "solver")):
        (tmp_path / host).mkdir()
        producer, name, base = ("app", "Call", 10_000_000_000) if host == "app" else ("solver", "Work", 15_001_000_000)
        (tmp_path / host / f"{component}.stderr.log").write_text("".join(
            f"[{producer}-op] name={name} sim_time_ns={i} mono_start_ns={base + i * 10_000_000} 1.000 ms\n" for i in range(8)))
    monkeypatch.setattr(spans, "MAX_CHUNKED_SPANS", 10)
    telemetry = {"window": {"start_s": 10.0, "end_s": 11.0}, "hosts": [{"id": h, "alignment": ALIGNMENT[h]} for h in ("app", "compute")]}
    lanes, warnings = spans.record_spans(Recorder(tmp_path), "demo", 1, tmp_path, PLACEMENT, telemetry, {})
    assert len(lanes["spans"]) == 10 and lanes["truncated"] == 6 and lanes["cut_at_s"] == .05
    assert any("6 spans after 0.1 s" in w for w in warnings)


def test_lanes_declared_asynchronous_are_marked(tmp_path):
    write_logs(tmp_path)
    doc = spans.span_lanes(tmp_path, PLACEMENT, ALIGNMENT, 10.0, 10.2, asynchronous=[("solver", "sol")])
    assert {lane["id"]: lane.get("async", False) for lane in doc["lanes"]} == {"app/app/app": False, "compute/solver/solver": True}


def test_large_documents_split_into_step_aligned_chunks_with_local_links():
    # Ten spans over five 0.2 s steps; chunks of about three spans break at the next step start.
    doc = {"schema_version": 1, "names": ["Op"], "lanes": [{"id": "a/a/a", "host": "a", "component": "a", "producer": "a", "uncertainty_s": 0}],
           "spans": [[0, 0, round(i * .1, 1), .05] for i in range(10)], "phases": {"steps": {}},
           "links": {"evidence": ["observed: rule"], "spans": [[0, 1, 0], [4, 5, 0], [3, 4, 0]]},
           "tid": list(range(10)), "cpu_s": [.01] * 10}
    index, chunks = spans.chunk_spans(doc, [0.0, .2, .4, .6, .8], size=3)
    assert [c["start_s"] for c in chunks] == [0.0, .4, .8] and sum(len(c["spans"]) for c in chunks) == 10
    assert [e["spans"] for e in index["chunks"]] == [4, 4, 2] and index["spans"] == [] and index["phases"] == {"steps": {}}
    # Links are re-indexed inside their chunk; one whose ends sit in two chunks is dropped and counted.
    assert chunks[0]["links"]["spans"] == [[0, 1, 0]] and chunks[1]["links"]["spans"] == [[0, 1, 0]]
    assert index["cross_chunk_links"] == 1 and index["links"] == {"evidence": ["observed: rule"], "spans": []}
    assert chunks[1]["tid"] == [4, 5, 6, 7] and len(chunks[2]["cpu_s"]) == 2 and "tid" not in index
    # Each chunk names its lanes, so a span row's lane index reads without the timeline.
    assert all(chunk["lanes"] == doc["lanes"] for chunk in chunks) and index["lanes"] == doc["lanes"]


def test_chunked_runs_keep_more_than_the_inline_limit_per_component(tmp_path, monkeypatch):
    # A component's lanes share one (host, component): a chunked document keeps them up to its own limit.
    (tmp_path / "app").mkdir()
    (tmp_path / "app/app.stderr.log").write_text("".join(
        f"[app-op] name=Tick sim_time_ns={i} mono_start_ns={10_000_000_000 + i * 1000} 0.001 ms\n" for i in range(30)))
    monkeypatch.setattr(spans, "MAX_LANE_SPANS", 10)
    window = {"alignment": {"app": ALIGNMENT["app"]}, "start_s": 10.0, "end_s": 11.0}
    assert len(spans.component_records(tmp_path, {"app": ["app"]}, **window)[("app", "app")]) == 10
    records = spans.component_records(tmp_path, {"app": ["app"]}, **window, limit=25)
    assert len(records[("app", "app")]) == 25 and records.dropped == {("app", "app"): 5}
    monkeypatch.setattr(spans, "MAX_CHUNKED_SPANS", 30)
    telemetry = {"window": {"start_s": 10.0, "end_s": 11.0}, "hosts": [{"id": "app", "alignment": ALIGNMENT["app"]}]}
    lanes, warnings = spans.record_spans(Recorder(tmp_path), "demo", 1, tmp_path, {"app": ["app"]}, telemetry, {})
    assert len(lanes["spans"]) == 30 and "truncated" not in lanes and warnings == []


def test_chunks_without_step_starts_are_cut_at_their_size():
    doc = {"schema_version": 1, "names": ["Op"], "lanes": [], "spans": [[0, 0, i * .1, .05] for i in range(10)]}
    index, chunks = spans.chunk_spans(doc, [], size=3)
    assert [len(c["spans"]) for c in chunks] == [3, 3, 4] and [e["spans"] for e in index["chunks"]] == [3, 3, 4]
    # One step far longer than a chunk is cut too; a step start near the size is still preferred.
    _, chunks = spans.chunk_spans(doc, [0.0, .4], size=2)
    assert [len(c["spans"]) for c in chunks] == [4, 2, 4]  # The last chunk takes a remainder up to twice the size.


def test_a_stored_clock_model_becomes_the_exact_inverse_row():
    """Runs recorded before clocks were YATP rows kept ``node = reference + offset_s + drift * (reference - origin_s)``."""
    model = {"kind": "estimated", "offset_s": -2420.86, "drift": 2.5e-8, "origin_s": 1458902.78, "uncertainty_s": 7.4e-5,
             "samples": 6, "model": "linear drift", "warning": "w"}
    row = relink.stored_clock(model, "h0", "h2")
    assert {k: row[k] for k in ("domain", "reference", "uncertainty_ns", "kind", "samples", "warning", "basis")} == {
        "domain": "h0", "reference": "h2", "uncertainty_ns": 74_000, "kind": "estimated", "samples": 6, "warning": "w",
        "basis": "ovperf clock samples (6, linear drift)"}
    reference = 1_458_950.123456789  # An h2 time, s; the old model put it on h0 at:
    local = reference + model["offset_s"] + model["drift"] * (reference - model["origin_s"])
    assert abs(to_reference(local, row) - reference) < 2e-9 and abs(to_node(reference, row) - local) < 2e-9
    assert relink.stored_clock(row, "h0", "h2") is row and relink.stored_clock({"kind": "unavailable"}, "h1", "h2") == {"kind": "unavailable"}
    shared = relink.stored_clock({"kind": "shared", "offset_s": 0, "uncertainty_s": 0}, "h2", "h2")
    assert (shared["offset_ns"], shared["uncertainty_ns"], shared["basis"]) == (0, 0, "reference host")


# A two-host capture: the world steps on host a with one barrier phase over regions r1 (host a) and r2
# (host b, whose clock reads 5 s ahead), then calls r1 once. Every relationship is a recorded key.
LOGS = {
    "world": "[yatp-process] instance=a-1-1 service=world host=a pid=1\n"
             "[world-op] name=Step sim_time_ns=0 mono_start_ns=10000000000 100.000 ms\n"
             "[world-op] name=Phase1 sim_time_ns=0 mono_start_ns=10010000000 50.000 ms key.phase=s0\n"
             "[world-op] name=Wait1 sim_time_ns=0 mono_start_ns=10010000000 30.000 ms key.ack=s0r1\n"
             "[world-op] name=Wait1 sim_time_ns=0 mono_start_ns=10010000000 48.000 ms key.ack=s0r2\n"
             "[world-op] name=Call sim_time_ns=0 mono_start_ns=10070000000 10.000 ms key.call=c1\n",
    "r1": "[yatp-process] instance=a-2-1 service=r1 host=a pid=2\n"
          "[region-op] name=Branch1 sim_time_ns=0 mono_start_ns=10012000000 26.000 ms key.phase=s0 key.ack=s0r1\n"
          "[region-op] name=Serve sim_time_ns=0 mono_start_ns=10072000000 5.000 ms key.call=c1\n"
          "[region-op] name=Housekeeping sim_time_ns=0 mono_start_ns=10200000000 1.000 ms\n",
    "r2": "[yatp-process] instance=b-3-1 service=r2 host=b pid=3\n"
          "[region-op] name=Branch1 sim_time_ns=0 mono_start_ns=15015000000 40.000 ms key.phase=s0 key.ack=s0r2\n",
}
DEFINITION = {"schema": "yatp-definition-v1", "step": {"anchor": "Step"},
              "match_rules": [{"from": "Call", "to": "Serve", "key": "call", "from_endpoint": "start", "to_endpoint": "start"}],
              "barrier": {"phase": "Phase{n}", "branch": "Branch{n}", "wait": "Wait{n}", "dispatch_key": "phase", "ack_key": "ack"},
              "breakdown": True}
HOSTS = [{"id": "a", "alignment": clock("a", "a")}, {"id": "b", "alignment": clock("b", "a", -5_000_000_000, 200_000)}]
TELEMETRY = {"window": {"start_s": 10.0, "end_s": 10.15}, "hosts": HOSTS, "steps": [{"index": 1, "tick": 7, "start_s": 0.0, "event": "world:2"}]}


def linked_capture(tmp_path, definition=DEFINITION, logs=LOGS):
    paths = {}
    for source, text in logs.items():
        paths[source] = tmp_path / f"{source}.log"
        paths[source].write_text(text)
    capture = spans.read_capture(paths)
    records = spans.capture_records(capture, lambda source, process: (process["host"], process["service"]))
    return records, spans.link_capture(capture, definition, HOSTS)


def document(tmp_path, records, linked, **opted):
    return spans.span_document(tmp_path, {"a": ["world", "r1"], "b": ["r2"]}, TELEMETRY, {}, prefix="demo", repetition=1,
                               write_chunk=None, extra=records, linked=linked, **opted)


def test_recorded_keys_become_links_with_the_rule_as_evidence(tmp_path):
    records, linked = linked_capture(tmp_path)
    assert linked[1]["passed"], linked[1]["problems"]
    lanes, warnings = document(tmp_path, records, linked)
    assert warnings == []
    span_name = lambda i: (lanes["lanes"][lanes["spans"][i][0]]["component"], lanes["names"][lanes["spans"][i][1]])
    named = sorted((span_name(call), span_name(work), lanes["links"]["evidence"][kind], lanes["links"]["endpoints"][kind])
                   for call, work, kind in lanes["links"]["spans"])
    # One caller per span: the phase dispatches both branches; each branch's acknowledgement repeats that pair.
    assert named == [
        (("world", "Call"), ("r1", "Serve"), "observed: Rule 0: Call -> Serve; key.call", "start-start"),
        (("world", "Phase1"), ("r1", "Branch1"), "observed: Rule 1: Phase{n} -> Branch{n}; key.phase", "start-start"),
        (("world", "Phase1"), ("r2", "Branch1"), "observed: Rule 1: Phase{n} -> Branch{n}; key.phase", "start-start")]
    # r2's spans are placed by its measured clock: 5 s behind its own timestamps.
    assert [s[2] for s in lanes["spans"] if lanes["lanes"][s[0]]["host"] == "b"] == [.015]
    # "Housekeeping" starts after the window: it is neither a lane span nor a link end.
    assert "Housekeeping" not in lanes["names"]


def test_links_inside_one_log_are_sequence_and_spans_not_kept_drop_their_links():
    enrichment = {"links": [
        {"from": "w:2", "to": "w:3", "from_endpoint": "end", "to_endpoint": "start", "kind": "observed", "evidence": "Rule 0: A -> B; unique key.k=1"},
        {"from": "w:4", "to": "r:2", "from_endpoint": "start", "to_endpoint": "start", "kind": "observed", "evidence": "Rule 1: C -> D; unique key.k=7"},
        {"from": "r:2", "to": "w:5", "from_endpoint": "end", "to_endpoint": "end", "kind": "observed", "evidence": "Rule 2: D -> W; unique key.a=7"},
        {"from": "w:6", "to": "r:9", "from_endpoint": "start", "to_endpoint": "start", "kind": "observed", "evidence": "Rule 1: C -> D; unique key.k=8"}]}
    links = spans.enrichment_links(enrichment, ["w:2", "w:3", "w:4", "r:2", "w:5", "w:6"])
    # The wait (end-end) names the work it ended only when no request already caused it; r:9 is not kept.
    assert links["spans"] == [[2, 3, 0]] and links["evidence"] == ["observed: Rule 1: C -> D; key.k"]
    assert links["endpoints"] == ["start-start"]
    assert spans.enrichment_links(enrichment, ["w:2", "w:3"]) is None


def test_breakdowns_become_the_per_step_waterfall_on_the_timeline_axis(tmp_path):
    records, linked = linked_capture(tmp_path)
    # By default the rows [start_s, end_s, kind, where, operation, label] older readers take; packed on request.
    plain = document(tmp_path, records, linked)[0]["waterfall"]
    assert "encoding" not in plain and all(len(row) == 6 for row in plain["steps"]["1"])
    lanes, _ = document(tmp_path, records, linked, large_runs=True)
    waterfall = lanes["waterfall"]
    assert waterfall["encoding"] == spans.WATERFALL_ENCODING and list(waterfall["steps"]) == ["1"]
    rows = spans.unpack_waterfall(waterfall)["1"]
    assert rows == plain["steps"]["1"]
    assert [row[2:5] for row in rows] == [
        ["local", "a · world", "Step"], ["wait", "", "dispatch: Phase1"], ["remote", "b · r2", "Branch1"],
        ["wait", "", "acknowledgement"], ["local", "a · world", "Step"], ["local", "a · world", "Call"],
        ["remote", "a · r1", "Serve"], ["local", "a · world", "Call"], ["local", "a · world", "Step"]]
    # Consecutive segments tile the whole step on the reference clock.
    assert rows[0][0] == 0.0 and rows[-1][1] == .1 and all(a[1] == b[0] for a, b in zip(rows, rows[1:]))
    assert rows[2][:2] == [.015, .055]  # r2's branch, moved onto the reference clock.


def test_a_waterfall_is_stored_packed_and_reads_back_as_rows():
    steps = {"1": [[.5, .5001, "local", "a · world", "Step", "world Step"], [.5001, .52, "wait", "", "dispatch", "dispatch"],
                   [.52, .5250004, "local", "a · world", "Step", "world Step"]],
             "2": [[None, None, "gap", "", "", "nothing recorded"]]}
    packed = spans.pack_waterfall(steps)
    # Each distinct part once; times in whole microseconds from the step's first segment.
    assert packed["parts"] == [["local", "a · world", "Step", "world Step"], ["wait", "", "dispatch", "dispatch"],
                               ["gap", "", "", "nothing recorded"]]
    assert packed["steps"] == {"1": [.5, [[0, 100, 0], [100, 20000, 1], [20000, 25000, 0]]], "2": [None, [[None, None, 2]]]}
    unpacked = spans.unpack_waterfall(packed)
    assert unpacked["1"] == [[.5, .5001, *steps["1"][0][2:]], [.5001, .52, *steps["1"][1][2:]], [.52, .525, *steps["1"][2][2:]]]
    assert unpacked["2"] == steps["2"]
    # A timeline linked before the packed encoding stored the rows themselves.
    assert spans.unpack_waterfall({"source": "old", "steps": steps}) is steps


def test_a_long_waterfall_is_split_into_chunks_of_whole_steps():
    rows = lambda at, n: [[at + i / 1000, at + (i + 1) / 1000, "local", "a · world", f"Op{i % 2}", f"world Op{i % 2}"] for i in range(n)]
    packed = {"source": "test", **spans.pack_waterfall({"1": rows(0, 3), "2": rows(.1, 3), "3": [[.2, .201, "wait", "", "w", "w"]]})}
    index, chunks = spans.chunk_waterfall(packed, size=4)
    assert index == {"source": "test", "encoding": spans.WATERFALL_ENCODING, "chunks": [
        {"start_s": 0, "end_s": .103, "first_step": "1", "last_step": "2", "steps": 2},
        {"start_s": .2, "end_s": .201, "first_step": "3", "last_step": "3", "steps": 1}]}
    # A chunk carries the parts its rows use, so it reads on its own.
    assert [len(chunk["parts"]) for chunk in chunks] == [2, 1] and chunks[1]["steps"]["3"] == [.2, [[0, 1000, 0]]]
    files = {f"c{n}": chunk for n, chunk in enumerate(chunks)}
    index["chunks"] = [{**entry, "artifact": f"c{n}"} for n, entry in enumerate(index["chunks"])]
    assert spans.stored_waterfall(index, files.__getitem__) == spans.unpack_waterfall(packed)


def test_a_waterfall_beyond_the_inline_limit_goes_to_chunk_artifacts(tmp_path, monkeypatch):
    records, linked = linked_capture(tmp_path)
    inline, _ = document(tmp_path, records, linked, large_runs=True)
    written = {}

    def write_chunk(filename, content):
        written[filename] = json.loads(content)
        return f"artifacts/{filename}"

    monkeypatch.setattr(spans, "INLINE_WATERFALL_ROWS", 1)
    lanes, _ = spans.span_document(tmp_path, {"a": ["world", "r1"], "b": ["r2"]}, TELEMETRY, {}, prefix="demo", repetition=1,
                                   write_chunk=write_chunk, extra=records, linked=linked)
    assert not written and "steps" in lanes["waterfall"]  # Only a large_runs document is chunked.
    lanes, _ = spans.span_document(tmp_path, {"a": ["world", "r1"], "b": ["r2"]}, TELEMETRY, {}, prefix="demo", repetition=1,
                                   write_chunk=write_chunk, extra=records, linked=linked, large_runs=True)
    assert list(written) == ["demo-waterfall-1-1.json"] and "steps" not in lanes["waterfall"]
    assert lanes["waterfall"]["chunks"][0]["artifact"] == "artifacts/demo-waterfall-1-1.json"
    assert lanes["waterfall"]["source"] == inline["waterfall"]["source"]
    read = lambda artifact: written[artifact.removeprefix("artifacts/")]
    assert spans.stored_waterfall(lanes["waterfall"], read) == spans.unpack_waterfall(inline["waterfall"])


def test_barrier_anchors_become_the_phase_view(tmp_path):
    records, linked = linked_capture(tmp_path)
    lanes, _ = document(tmp_path, records, linked)
    phases = lanes["phases"]
    assert set(phases) == {"source", "latest_rule", "steps"} and list(phases["steps"]) == ["1"]
    step = phases["steps"]["1"]
    assert step["tick"] == 7
    [phase] = step["phases"]
    assert {k: phase[k] for k in ("phase", "start_s", "end_s", "latest", "possible_latest")} == {
        "phase": 1, "start_s": .01, "end_s": .06, "latest": "r2", "possible_latest": ["r2"]}
    assert sorted((b["region"], b["host"], b["start_s"], b["end_s"], b["duration_s"], b["uncertainty_s"], b["operation"])
                  for b in phase["branches"]) == [("r1", "a", .012, .038, .026, 0, "Branch1"), ("r2", "b", .015, .055, .04, .0002, "Branch1")]
    assert phase["chain"] == [[.01, .015, "dispatch", "dispatch: Phase1"], [.015, .055, "peer", "r2 Branch1"],
                              [.055, .06, "ack", "acknowledgement"]]


def test_phase_numbers_use_decimal_suffixes_without_backtracking(monkeypatch):
    search = re.search

    def safe_search(pattern, *args, **kwargs):
        assert pattern != r"(\d+)\Z", "phase suffixes must not use a backtracking search"
        return search(pattern, *args, **kwargs)

    monkeypatch.setattr(re, "search", safe_search)
    names = ["Phase0007", "Phase١٢", "Phase²", "Phase1²", "Phase²١", "Phase" + "9" * 100_000 + "x", "Phase"]
    phases = [{"step": "root", "name": name, "start_ns": i, "end_ns": i + 1, "branches": [], "segments": []}
              for i, name in enumerate(names)]
    result = spans.enrichment_phases({"phases": phases}, {}, lambda ns: ns, [({"index": 4}, {"id": "root"})])
    assert [phase["phase"] for phase in result["steps"]["4"]["phases"]] == [7, 12, 3, 4, 1, 6, 7]
    assert [phase["start_s"] for phase in result["steps"]["4"]["phases"]] == list(range(len(names)))


def test_a_step_joins_its_anchor_by_event_never_by_time(tmp_path):
    records, linked = linked_capture(tmp_path)
    # Starts exactly where the anchor does, but names no event: no breakdown or phases are attached to it.
    unnamed = {**TELEMETRY, "steps": [{"index": 1, "tick": 7, "start_s": 0.0}]}
    lanes, _ = spans.span_document(tmp_path, {"a": ["world", "r1"], "b": ["r2"]}, unnamed, {}, prefix="demo", repetition=1,
                                   write_chunk=None, extra=records, linked=linked)
    assert "links" in lanes and "waterfall" not in lanes and "phases" not in lanes


def test_the_capture_check_is_yatps_verdict(tmp_path):
    records, linked = linked_capture(tmp_path)
    lanes, _ = document(tmp_path, records, linked)
    check = lanes["capture_check"]
    assert (check["passed"], check["problems"], check["steps"], check["barrier_phases"], check["breakdowns"]) == (True, [], 1, 1, 1)
    assert check["links"]["rule_links"] == 5 and [r["matched"] for r in check["links"]["rules"]] == [1, 2, 2]
    # A rule the producers never recorded keys for fails the check, and the timeline says so.
    missing = {**DEFINITION, "match_rules": [*DEFINITION["match_rules"],
                                             {"from": "Push", "to": "Pull", "key": "q", "from_endpoint": "end", "to_endpoint": "start"}]}
    records, linked = linked_capture(tmp_path, missing)
    lanes, warnings = document(tmp_path, records, linked)
    assert lanes["capture_check"]["passed"] is False and "links" in lanes
    assert warnings == ["YATP capture check failed: rule Push -> Pull by key.q matched nothing"]


def test_without_a_barrier_or_breakdown_there_are_links_only(tmp_path):
    records, linked = linked_capture(tmp_path, {"schema": "yatp-definition-v1", "match_rules": DEFINITION["match_rules"]})
    lanes, _ = document(tmp_path, records, linked)
    assert "links" in lanes and "phases" not in lanes and "waterfall" not in lanes and lanes["capture_check"]["passed"]


def test_without_recorded_keys_there_are_no_breakdowns(tmp_path):
    keyless = {source: re.sub(r" key\.\w+=\S+", "", text) for source, text in LOGS.items()}
    records, linked = linked_capture(tmp_path, logs=keyless)
    lanes, _ = document(tmp_path, records, linked)
    assert "links" not in lanes and "waterfall" not in lanes and "phases" not in lanes and not lanes["capture_check"]["passed"]


def test_a_rule_that_links_only_some_keys_warns(tmp_path):
    partial = {**LOGS, "world": LOGS["world"] + "[world-op] name=Call sim_time_ns=0 mono_start_ns=10080000000 1.000 ms key.call=c2\n"}
    records, linked = linked_capture(tmp_path, logs=partial)
    lanes, warnings = document(tmp_path, records, linked)
    assert lanes["capture_check"]["passed"]  # YATP passes the rule: it linked c1.
    assert warnings == ["YATP rule Call -> Serve by key.call left 1 key values unmatched and 0 spans without a single key: "
                        "those links are missing."]


def test_a_definition_yatp_rejects_raises_before_any_lane(tmp_path):
    with pytest.raises(ValueError, match="unsupported definition schema"):
        linked_capture(tmp_path, {"schema": "something-else"})


def test_steps_timed_on_the_recipes_own_clock_join_the_yatp_step_that_starts_inside_them(tmp_path):
    records, linked = linked_capture(tmp_path)
    telemetry = {**TELEMETRY, "steps": [{"index": 1, "tick": 7, "start_s": -.001, "end_s": .1}, {"index": 2, "start_s": .1, "end_s": .2}]}
    lanes, _ = spans.span_document(tmp_path, {"a": ["world", "r1"], "b": ["r2"]}, telemetry, {}, prefix="demo", repetition=1,
                                   write_chunk=None, extra=records, linked=linked)
    assert list(lanes["waterfall"]["steps"]) == ["1"]  # The second step holds no YATP step.
    assert lanes["waterfall"]["source"].endswith("joined to the measured steps by start time (the steps carry no YATP event)")
    assert lanes["waterfall"]["steps"]["1"] == document(tmp_path, records, linked)[0]["waterfall"]["steps"]["1"]
    assert list(lanes["phases"]["steps"]) == ["1"]


def test_a_log_span_the_extra_records_already_hold_is_kept_once(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "app/app.stderr.log").write_text("[app-op] name=Tick sim_time_ns=0 mono_start_ns=10000000000 1.000 ms\n"
                                                  "[app-op] name=Tick sim_time_ns=1 mono_start_ns=10100000000 1.000 ms\n")
    given = {"producer": "app", "name": "Tick", "sim_time_ns": 0, "start_ns": 10_000_000_000, "end_ns": 10_001_000_000, "id": "app:1"}
    records = spans.component_records(tmp_path, {"app": ["app"]}, extra={("app", "app"): [given]})
    assert [(r["start_ns"], r.get("id")) for r in records[("app", "app")]] == [(10_000_000_000, "app:1"), (10_100_000_000, None)]


def test_the_linker_names_yatps_commit_and_any_locally_changed_module(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    files = {}
    for name in ("links.py", "breakdown.py"):
        content = f"# {name}\n".encode()
        (tmp_path / name).write_bytes(content)
        files[name] = hashlib.sha256(content).hexdigest()
    (tmp_path / "VENDOR.json").write_text(json.dumps({
        "version": "9.9", "commit": "0123456789abcdef", "files": files,
    }))
    monkeypatch.setattr(spans, "_yatp", lambda name: SimpleNamespace(__file__=str(tmp_path / "links.py")))
    assert spans.yatp_linker() == "yatp 9.9 @0123456789ab (vendored)"
    # Patches retain the upstream version/commit but must remain visible in run provenance.
    (tmp_path / "breakdown.py").write_text("# process_wide=True\n")
    assert spans.yatp_linker() == "yatp 9.9 @0123456789ab (vendored) with local changes to breakdown.py"
    (tmp_path / "links.py").unlink()
    assert spans.yatp_linker().endswith("with local changes to breakdown.py, links.py")


# A Runtime that records its process and keys calls a renderer whose image records neither: the recipe declares the
# renderer's process and derives its key from each span's recorded simulation time.
RUNTIME_LOG = ("[yatp-process] instance=a-1-1 service=actions role=step-owner host=a pid=1\n"
               "[runtime-op] name=Tick sim_time_ns=0 mono_start_ns=10000000000 20.000 ms pid=1 tid=1\n"
               "[runtime-op] name=Write sim_time_ns=0 mono_start_ns=10001000000 5.000 ms pid=1 tid=1 key.rtx=rtx-0:100\n"
               "[runtime-op] name=Tick sim_time_ns=16 mono_start_ns=10020000000 20.000 ms pid=1 tid=1\n"
               "[runtime-op] name=Write sim_time_ns=16 mono_start_ns=10021000000 5.000 ms pid=1 tid=1 key.rtx=rtx-0:116\n")
RENDERER_LOG = ("SRTX listening on 127.0.0.1:50052\n"
                "[ovrtx-op] name=WriteRpc sim_time_ns=100 mono_start_ns=10002000000 3.000 ms pid=7 tid=8\n"
                "[ovrtx-op] name=Render sim_time_ns=100 mono_start_ns=10002500000 2.000 ms pid=7 tid=9\n"
                "[ovrtx-op] name=WriteRpc sim_time_ns=116 mono_start_ns=10022000000 3.000 ms pid=7 tid=8\n"
                "[ovrtx-op] name=Read sim_time_ns=116 mono_start_ns=10030000000 1.000 ms pid=7 tid=8\n"
                "[ovrtx-op] name=Read sim_time_ns=116 mono_start_ns=10031000000 1.000 ms pid=7 tid=8\n"
                "[ovrtx-op] name=Read sim_time_ns=-1 mono_start_ns=10032000000 1.000 ms pid=7 tid=8\n")
RENDERER = {"process": {"service": "rtx-0", "role": "renderer", "host": "a"}, "fields": {"component": "rtx-0"},
            "derived": {"WriteRpc": {"rtx": "{component}:{sim_time_ns}"}, "Read": {"read": "{component}:{sim_time_ns}"}}}


def test_a_log_without_records_gets_the_recipes_process_and_keys_from_its_recorded_fields():
    text, report = spans.declared_log(RENDERER_LOG, **RENDERER)
    lines = text.splitlines()
    # Every original line keeps its number (YATP's event ids); the declared process comes last.
    assert lines[:7] == [line + suffix for line, suffix in zip(RENDERER_LOG.splitlines(),
                                                               ["", " key.rtx=rtx-0:100", "", " key.rtx=rtx-0:116", "", "", ""])]
    assert lines[7:] == ["[yatp-process] instance=a-7-declared service=rtx-0 role=renderer host=a pid=7 declared_by=recipe"]
    # A value the log records twice joins no single call, and an unknown simulation time makes no key: neither is keyed.
    assert report == {"processes": ["7"], "keys": [
        {"operation": "WriteRpc", "key": "rtx", "template": "{component}:{sim_time_ns}", "keyed": 2, "unknown_time": 0, "repeated": 0},
        {"operation": "Read", "key": "read", "template": "{component}:{sim_time_ns}", "keyed": 0, "unknown_time": 1, "repeated": 2}]}


def test_a_log_keeps_its_own_process_records_and_recorded_keys():
    own = "[yatp-process] instance=h-7-1 service=r role=x host=h pid=7\n[ovrtx-op] name=WriteRpc sim_time_ns=5 mono_start_ns=1 1.000 ms pid=7 tid=8 key.rtx=mine\n"
    text, report = spans.declared_log(own, **RENDERER)
    assert text == own and report["processes"] == [] and report["keys"][0]["keyed"] == 0
    with pytest.raises(ValueError, match="whitespace-free"):
        spans.declared_log(RENDERER_LOG, **{**RENDERER, "fields": {"component": "rtx 0"}})


def test_derived_keys_link_a_keyed_call_to_a_component_that_records_none_and_say_so(tmp_path):
    (tmp_path / "runtime.log").write_text(RUNTIME_LOG)
    (tmp_path / "rtx-0.log").write_text(RENDERER_LOG)
    definition = {"schema": "yatp-definition-v1", "step": {"anchor": "Tick", "service": "actions"}, "breakdown": True,
                  "match_rules": [{"from": "Write", "to": "WriteRpc", "key": "rtx", "from_endpoint": "start", "to_endpoint": "start"}]}
    logs = {"actions": tmp_path / "runtime.log", "rtx-0": tmp_path / "rtx-0.log"}
    hosts = [{"id": "a", "alignment": clock("a", "a")}]
    # Undeclared, the renderer's operations belong to no process and the rule matches nothing.
    plain = spans.link_capture(spans.read_capture(logs), definition, hosts)[1]
    assert not plain["passed"] and "rule Write -> WriteRpc by key.rtx matched nothing" in plain["problems"]
    capture = spans.read_capture(logs, {"rtx-0": RENDERER})
    enrichment, check = spans.link_capture(capture, definition, hosts)
    assert check["passed"], check["problems"]
    assert [link["evidence"] for link in enrichment["links"]] == [
        "Rule 0: Write -> WriteRpc; unique key.rtx=rtx-0:100", "Rule 0: Write -> WriteRpc; unique key.rtx=rtx-0:116"]
    # The renderer's span keeps its own log line as its event id.
    assert sorted(link["to"] for link in enrichment["links"]) == ["rtx-0:2", "rtx-0:4"]
    records = spans.capture_records(capture, lambda source, process: ("a", process["service"]))
    telemetry = {"window": {"start_s": 10.0, "end_s": 10.1}, "hosts": hosts,
                 "steps": [{"index": 1, "start_s": 0.0, "event": "actions:2"}]}
    lanes, warnings = spans.span_document(tmp_path, {"a": ["actions", "rtx-0"]}, telemetry, {}, prefix="demo", repetition=1,
                                          write_chunk=None, extra=records, linked=(enrichment, check), declared=capture.declared)
    assert warnings == []
    assert lanes["links"]["evidence"] == ["observed: Rule 0: Write -> WriteRpc; key.rtx" + spans.DERIVED_EVIDENCE]
    assert lanes["declared"]["derived_keys"] == ["rtx"] and lanes["declared"]["logs"]["rtx-0"]["processes"] == ["7"]
    # The step's breakdown follows the call into the renderer's work (its helper thread too: same simulation time).
    rows = spans.unpack_waterfall(lanes["waterfall"])["1"]
    assert ["remote", "a · rtx-0", "WriteRpc"] in [row[2:5] for row in rows]
    assert ["remote", "a · rtx-0", "Render"] in [row[2:5] for row in rows]


def test_the_capture_check_names_the_logs_that_declare_no_process():
    from ovperf.multinode.spans import name_undeclared
    check = {"passed": False, "problems": ["7 operations in 2 logs belong to no declared process", "rule x matched nothing"]}
    named = name_undeclared(check, {"/run/app/rtx-4-ssh.stderr.log": 2, "/run/app/rtx-5-ssh.stderr.log": 5})
    assert named["problems"] == ["7 operations in 2 logs belong to no declared process: rtx-5-ssh.stderr.log (5), "
                                 "rtx-4-ssh.stderr.log (2)", "rule x matched nothing"]
    assert check["problems"][0].endswith("process") and name_undeclared(check, {}) is check


def test_the_span_limit_and_window_come_from_the_environment():
    import pytest as _pytest
    from ovperf.multinode.spans import MAX_CHUNKED_SPANS, span_settings, span_spec
    assert span_settings(100.0, {}) == (MAX_CHUNKED_SPANS, None)
    assert span_settings(100.0, {"OVPERF_SPAN_LIMIT": "500000", "OVPERF_SPAN_WINDOW": "middle:30"}) == (500000, (35.0, 65.0))
    assert span_settings(100.0, {"OVPERF_SPAN_WINDOW": "20:500"}) == (MAX_CHUNKED_SPANS, (20.0, 100.0))
    assert span_settings(10.0, {"OVPERF_SPAN_WINDOW": "middle:60"}) == (MAX_CHUNKED_SPANS, (0.0, 10.0))
    for bad in ({"OVPERF_SPAN_LIMIT": "0"}, {"OVPERF_SPAN_LIMIT": "-5"}, {"OVPERF_SPAN_LIMIT": "lots"},
                {"OVPERF_SPAN_WINDOW": "middle"}, {"OVPERF_SPAN_WINDOW": "1-2"},
                {"OVPERF_SPAN_WINDOW": "middle:0"}, {"OVPERF_SPAN_WINDOW": "5:4"},
                {"OVPERF_SPAN_WINDOW": "5:5"}):
        with _pytest.raises(ValueError):
            span_spec(bad)
    with _pytest.raises(ValueError, match="leaves nothing"):
        span_settings(10.0, {"OVPERF_SPAN_WINDOW": "50:60"})
