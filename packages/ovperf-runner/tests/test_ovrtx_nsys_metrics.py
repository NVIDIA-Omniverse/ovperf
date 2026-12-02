# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for deriving ovrtx GPU metrics from an nsys capture.

Built on a synthetic SQLite database with the same shape nsys exports, so they
run without a GPU, without nsys, and in milliseconds. The numbers were chosen to
make each rule visible on its own.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from ovperf.ovrtx_nsys_metrics import (
    Interval,
    NsysSchemaError,
    TestGpuMetrics,
    derive_metrics,
    has_ovrtx_frames,
    merge_into_report,
    report_metrics,
    union_duration_ns,
)
from ovperf.report import DEFAULT_REPORT_DIR, write_report_copies

MS = 1_000_000  # ns per ms, matching nsys timestamps
# Enum ids as a real export numbers them (ENUM_NSYS_EVENT_TYPE, ENUM_CUDA_MEMCPY_OPER).
_PUSH_POP, _DOMAIN_CREATE = 59, 75
_HTOD, _DTOD = 1, 8

NODE_BASE = "tests/perf/ovlibs/ovrtx/test_x.py::test_x[base]"
NODE_ISP = "tests/perf/ovlibs/ovrtx/test_x.py::test_x[isp]"


def _build(tmp_path: Path, *, nvtx_rows, kernels=(), memcpy=(), workloads=(),
           strings=None, domain_name="ovperf", inline_names=False) -> Path:
    """Write a minimal database with the columns and enum ids a real export has.

    ``memcpy`` rows are (start, bytes) or (start, bytes, copyKind); the default
    kind is device-to-device.
    """
    db = tmp_path / "capture.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("create table StringIds (id integer primary key, value text)")
    conn.execute(
        "create table NVTX_EVENTS "
        "(start int, end int, eventType int, text text, textId int, domainId int)"
    )
    conn.execute("create table ENUM_NSYS_EVENT_TYPE (id integer, name text)")
    conn.executemany(
        "insert into ENUM_NSYS_EVENT_TYPE values (?,?)",
        [(_PUSH_POP, "NvtxPushPopRange"), (_DOMAIN_CREATE, "NvtxDomainCreate")],
    )
    conn.execute(
        "create table CUPTI_ACTIVITY_KIND_KERNEL (start int, end int, demangledName int)"
    )
    conn.execute("create table CUPTI_ACTIVITY_KIND_MEMCPY (start int, bytes int, copyKind int)")
    conn.execute("create table ENUM_CUDA_MEMCPY_OPER (id integer, name text)")
    conn.executemany(
        "insert into ENUM_CUDA_MEMCPY_OPER values (?,?)",
        [(_HTOD, "CUDA_MEMCPY_KIND_HTOD"), (_DTOD, "CUDA_MEMCPY_KIND_DTOD")],
    )
    conn.execute("create table VULKAN_WORKLOAD (start int, end int, textId int)")

    table = dict(strings or {})
    def sid(value):
        for k, v in table.items():
            if v == value:
                return k
        key = len(table) + 1
        table[key] = value
        return key

    # domain registration row: this is how the ovperf domain is identified
    conn.execute(
        "insert into NVTX_EVENTS (start, end, eventType, text, textId, domainId) "
        "values (?,?,?,?,?,?)",
        (0, None, _DOMAIN_CREATE, domain_name, None, 1),
    )
    for start, end, name, domain in nvtx_rows:
        text, text_id = (name, None) if inline_names else (None, sid(name))
        conn.execute(
            "insert into NVTX_EVENTS (start, end, eventType, text, textId, domainId) "
            "values (?,?,?,?,?,?)",
            (start, end, _PUSH_POP, text, text_id, domain),
        )
    for start, end, name in kernels:
        conn.execute(
            "insert into CUPTI_ACTIVITY_KIND_KERNEL values (?,?,?)", (start, end, sid(name))
        )
    for row in memcpy:
        start, nbytes, kind = (*row, _DTOD) if len(row) == 2 else row
        conn.execute("insert into CUPTI_ACTIVITY_KIND_MEMCPY values (?,?,?)", (start, nbytes, kind))
    for start, end, name in workloads:
        conn.execute(
            "insert into VULKAN_WORKLOAD values (?,?,?)",
            (start, end, None if name is None else sid(name)),
        )
    for key, value in table.items():
        conn.execute("insert into StringIds values (?,?)", (key, value))
    conn.commit()
    conn.close()
    return db


def test_union_counts_overlap_once():
    # Kernels on different streams overlap; summing them over-reports GPU time.
    nested = [Interval(0, 100), Interval(10, 40), Interval(50, 90)]
    assert union_duration_ns(nested) == 100
    assert sum(i.end - i.start for i in nested) == 170
    assert union_duration_ns([Interval(0, 10), Interval(20, 30)]) == 20  # disjoint
    assert union_duration_ns([Interval(0, 10), Interval(10, 30)]) == 30  # touching
    assert union_duration_ns([]) == 0


def test_cold_first_frame_is_excluded(tmp_path):
    # The whole point: first_frame carries the shader-compilation cost, which on
    # the real benchmark is ~86% of all GPU work.
    db = _build(
        tmp_path,
        nvtx_rows=[
            (0, 1000 * MS, NODE_ISP, 1),
            (0, 900 * MS, "first_frame", 1),
            (900 * MS, 950 * MS, "fps_frame", 1),
        ],
        kernels=[
            (10 * MS, 800 * MS, "coldCompileKernel"),   # inside first_frame
            (910 * MS, 930 * MS, "steadyKernel"),       # inside fps_frame
        ],
    )
    [metrics] = derive_metrics(db).values()

    assert metrics.frames == 1
    assert metrics.cuda_kernel_launches == 1
    assert metrics.cuda_kernel_time_ms == pytest.approx(20.0)  # coldCompileKernel excluded


def test_range_names_stored_inline_are_read(tmp_path):
    # Some nsys versions put every NVTX name in NVTX_EVENTS.text instead of
    # StringIds. Reading only StringIds found no frames on such a capture, so a
    # whole run published no GPU metrics without any error.
    db = _build(
        tmp_path,
        inline_names=True,
        nvtx_rows=[
            (0, 1000 * MS, NODE_ISP, 1),
            (0, 900 * MS, "first_frame", 1),
            (900 * MS, 950 * MS, "fps_frame", 1),
        ],
        kernels=[(910 * MS, 930 * MS, "steadyKernel")],
    )
    [metrics] = derive_metrics(db).values()

    assert metrics.nodeid == NODE_ISP
    assert metrics.frames == 1
    assert metrics.cuda_kernel_time_ms == pytest.approx(20.0)


def test_work_is_attributed_to_the_right_test(tmp_path):
    # One capture covers every selected test; the nodeid range is what splits them.
    db = _build(
        tmp_path,
        nvtx_rows=[
            (0, 500 * MS, NODE_BASE, 1),
            (100 * MS, 200 * MS, "fps_frame", 1),
            (500 * MS, 1000 * MS, NODE_ISP, 1),
            (600 * MS, 700 * MS, "fps_frame", 1),
        ],
        kernels=[
            (110 * MS, 120 * MS, "baseKernel"),
            (610 * MS, 640 * MS, "ispKernel"),
        ],
    )
    result = derive_metrics(db)

    assert set(result) == {NODE_BASE, NODE_ISP}
    assert result[NODE_BASE].cuda_kernel_time_ms == pytest.approx(10.0)
    assert result[NODE_ISP].cuda_kernel_time_ms == pytest.approx(30.0)


def test_kernel_outliving_its_frame_is_still_counted(tmp_path):
    # GPU work launched inside a frame can finish after the CPU range closes.
    # Dropping it would under-count precisely the longest kernels.
    db = _build(
        tmp_path,
        nvtx_rows=[
            (0, 1000 * MS, NODE_ISP, 1),
            (100 * MS, 150 * MS, "fps_frame", 1),
        ],
        kernels=[(140 * MS, 400 * MS, "longKernel")],
    )
    [metrics] = derive_metrics(db).values()

    assert metrics.cuda_kernel_launches == 1
    assert metrics.cuda_kernel_time_ms == pytest.approx(260.0)


def test_kernels_are_attributed_to_the_innermost_stage(tmp_path):
    # Labelled regions nest, so a kernel inside ispSmodel is also inside the
    # enclosing render label; only the tightest one names the stage. Only the
    # CUDA inside a label is reported, never the label's own (longer) span.
    db = _build(
        tmp_path,
        nvtx_rows=[
            (0, 1000 * MS, NODE_ISP, 1),
            (0, 500 * MS, "fps_frame", 1),
        ],
        workloads=[
            (10 * MS, 110 * MS, "RTX Rendering"),   # parent
            (20 * MS, 60 * MS, "ispSmodel"),        # child, inside the parent
        ],
        kernels=[
            (30 * MS, 34 * MS, "AP_DMX"),           # inside both -> ispSmodel
            (70 * MS, 71 * MS, "somethingElse"),    # only inside the parent
            (200 * MS, 202 * MS, "orphan"),         # inside no label
        ],
    )
    [metrics] = derive_metrics(db).values()

    assert metrics.cuda_stage_time_ms == {
        "ispSmodel": pytest.approx(4.0),
        "RTX Rendering": pytest.approx(1.0),
    }


    # An unlabelled kernel belongs to no stage but still counts in the totals.
    assert metrics.cuda_kernel_launches == 3
    assert metrics.cuda_kernel_time_ms == pytest.approx(7.0)


def test_returns_nothing_when_the_ovperf_domain_is_absent(tmp_path, caplog):
    # ovrtx pushes its own NVTX; without ovperf's domain there is no way to tell
    # a warm frame from a cold one, so report nothing rather than guess. The
    # domain is found by its registration event, so a range that merely carries
    # the text "ovperf" in ovrtx's own domain must not stand in for it.
    db = _build(
        tmp_path,
        domain_name="ovrtx",
        nvtx_rows=[(0, 100 * MS, "ovperf", 2), (0, 100 * MS, "fps_frame", 2)],
        kernels=[(10 * MS, 20 * MS, "someKernel")],
    )
    with caplog.at_level("WARNING"):
        assert derive_metrics(db) == {}
    assert "NVTX domain" in caplog.text


def test_returns_nothing_when_no_steady_state_frames_were_recorded(tmp_path, caplog):
    db = _build(
        tmp_path,
        nvtx_rows=[(0, 1000 * MS, NODE_ISP, 1), (0, 900 * MS, "first_frame", 1)],
        kernels=[(10 * MS, 20 * MS, "coldKernel")],
    )
    with caplog.at_level("WARNING"):
        assert derive_metrics(db) == {}
    assert "fps_frame" in caplog.text


def _report(tmp_path, nodeid, *, history=None):
    payload = {
        "schema_version": 2,
        "tests": [
            {"nodeid": nodeid, "outcome": "passed", "metrics": [
                {"name": "frame_time_ms", "value": 1.0, "source": "test"},
            ]},
            {"nodeid": "other::test", "outcome": "passed", "metrics": []},
        ],
    }
    if history is not None:
        payload["created_at"] = "2026-11-20T00:00:00Z"
        payload["history_path"] = history.as_posix()
    path = tmp_path / "ovperf-report.json"
    write_report_copies(path, payload, history)
    return path


def _metrics(nodeid="t.py::test_isp"):
    return TestGpuMetrics(
        nodeid=nodeid,
        frames=4,
        cuda_kernel_launches=40,
        cuda_kernel_time_ms=8.0,
        cuda_memcpy_bytes=400,
        cuda_stage_time_ms={"ispSmodel": 6.0, "Update GPU SceneDb": 2.0},
    )


def test_report_metrics_are_per_frame():
    # The exact published set: every name becomes a database column on each run
    # record, so nothing is added unnoticed -- no per-kernel series (kernel names
    # belong to the ISP smodel and move with it), and every stage rather than a
    # rank-based cut. Stage labels with spaces become underscore series keys.
    by_name = {m["name"]: m["value"] for m in report_metrics(_metrics())}
    assert by_name == {
        "nsys.cuda.kernel_launches_per_frame": 10.0,
        "nsys.cuda.kernel_time_per_frame_ms": 2.0,
        "nsys.cuda.device_to_device_copy_bytes_per_frame": 100.0,
        "nsys.cuda.stage_time_per_frame_ms.ispSmodel": 1.5,
        "nsys.cuda.stage_time_per_frame_ms.Update_GPU_SceneDb": 0.5,
    }


def test_merge_only_touches_matching_tests(tmp_path):
    report = _report(tmp_path, "t.py::test_isp")
    assert merge_into_report(report, {"t.py::test_isp": _metrics()}) == 1
    tests = json.loads(report.read_text(encoding="utf-8"))["tests"]
    names = [m["name"] for m in tests[0]["metrics"]]
    assert "frame_time_ms" in names  # test-reported metrics survive
    assert "nsys.cuda.kernel_time_per_frame_ms" in names
    assert tests[1]["metrics"] == []


def test_merge_is_idempotent(tmp_path):
    report = _report(tmp_path, "t.py::test_isp")
    merge_into_report(report, {"t.py::test_isp": _metrics()})
    merge_into_report(report, {"t.py::test_isp": _metrics()})
    metrics = json.loads(report.read_text(encoding="utf-8"))["tests"][0]["metrics"]
    assert len([m for m in metrics if m["name"] == "nsys.cuda.kernel_time_per_frame_ms"]) == 1


def test_merge_updates_the_history_copy(tmp_path):
    history = tmp_path / "history" / "run.json"
    report = _report(tmp_path, "t.py::test_isp", history=history)
    merge_into_report(report, {"t.py::test_isp": _metrics()}, history_dir=history.parent)
    stored = json.loads(history.read_text(encoding="utf-8"))["tests"][0]["metrics"]
    assert any(m["name"] == "nsys.cuda.kernel_time_per_frame_ms" for m in stored)


def test_copy_traffic_is_on_device_and_steady_state_only(tmp_path):
    # Every host transfer in these benchmarks is the harness reading its own
    # output back once a frame, so counting it would measure the measurement.
    # Copies in the cold first frame are excluded like everything else there.
    db = _build(
        tmp_path,
        nvtx_rows=[
            (0, 1000 * MS, NODE_ISP, 1),
            (0, 100 * MS, "first_frame", 1),
            (100 * MS, 200 * MS, "fps_frame", 1),
        ],
        memcpy=[
            (50 * MS, 4096, _DTOD),     # cold frame
            (150 * MS, 1024, _DTOD),    # counted
            (150 * MS, 999999, _HTOD),  # readback
        ],
    )
    [metrics] = derive_metrics(db).values()
    assert metrics.cuda_memcpy_bytes == 1024


def test_has_ovrtx_frames_follows_the_render_loop_metric(tmp_path):
    # The runner skips the export for any capture without ovrtx's render loop.
    ovrtx = tmp_path / "ovrtx.json"
    ovrtx.write_text(json.dumps({"tests": [{"nodeid": NODE_ISP, "metrics": [
        {"name": "ovrtx.render.frame_time.average_steady_state", "value": 20.0}
    ]}]}), encoding="utf-8")
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"tests": [{"nodeid": "t", "metrics": []}]}), encoding="utf-8")

    assert has_ovrtx_frames(ovrtx) is True
    assert has_ovrtx_frames(other) is False
    assert has_ovrtx_frames(tmp_path / "missing.json") is False


@pytest.mark.parametrize(
    "table, column",
    [
        ("CUPTI_ACTIVITY_KIND_KERNEL", "end"),
        ("CUPTI_ACTIVITY_KIND_MEMCPY", "copyKind"),
        ("NVTX_EVENTS", "domainId"),
        ("VULKAN_WORKLOAD", "textId"),
    ],
)
def test_a_renamed_column_fails_rather_than_reading_as_zero(tmp_path, table, column):
    # A future nsys renaming a column must not turn into "no kernels" and a
    # published 0 ms, which would look like a large improvement.
    db = _build(
        tmp_path,
        nvtx_rows=[(0, 1000 * MS, NODE_ISP, 1), (0, 500 * MS, "fps_frame", 1)],
        kernels=[(MS, 2 * MS, "k")],
    )
    conn = sqlite3.connect(db)
    conn.execute(f"alter table {table} rename column {column} to {column}_renamed")
    conn.commit()
    conn.close()
    with pytest.raises(NsysSchemaError, match=f"{table} lacks {column}"):
        derive_metrics(db)


def test_a_copy_table_without_its_kind_enum_fails(tmp_path):
    # Without the enum, host readback cannot be told from on-device traffic;
    # counting everything would change what the metric means without a signal.
    db = _build(tmp_path, nvtx_rows=[(0, 1000 * MS, NODE_ISP, 1)])
    conn = sqlite3.connect(db)
    conn.execute("drop table ENUM_CUDA_MEMCPY_OPER")
    conn.commit()
    conn.close()
    with pytest.raises(NsysSchemaError, match="without ENUM_CUDA_MEMCPY_OPER"):
        derive_metrics(db)


def test_merge_writes_nothing_when_no_test_matches(tmp_path) -> None:
    report = tmp_path / "ovperf-report.json"
    report.write_text(json.dumps({"tests": [{"nodeid": "other::test", "metrics": []}]}), encoding="utf-8")
    before = report.read_bytes()

    assert merge_into_report(report, {"t.py::test_isp": _metrics()}) == 0
    assert report.read_bytes() == before


def test_merge_rewrites_only_the_reports_own_history_copy(tmp_path) -> None:
    unrelated = tmp_path / "unrelated.txt"
    unrelated.write_text("keep me", encoding="utf-8")
    report = tmp_path / "ovperf-report.json"
    payload = {"created_at": "2026-11-20T00:00:00Z", "history_path": str(unrelated),
               "tests": [{"nodeid": "t.py::test_isp", "metrics": []}]}
    report.write_text(json.dumps(payload), encoding="utf-8")

    assert merge_into_report(report, {"t.py::test_isp": _metrics()}, history_dir=tmp_path) == 1
    assert unrelated.read_text(encoding="utf-8") == "keep me"

    history = tmp_path / "history.json"
    payload["history_path"] = str(history)
    history.write_text(json.dumps(payload), encoding="utf-8")
    report.write_text(json.dumps(payload), encoding="utf-8")

    before = history.read_bytes()
    assert merge_into_report(report, {"t.py::test_isp": _metrics()}, history_dir=tmp_path) == 1
    assert history.read_bytes() == before
    assert json.loads(report.read_bytes())["tests"][0]["metrics"]


def test_forged_report_cannot_overwrite_another_runs_history(tmp_path):
    shared = tmp_path / "history"
    own, victim = shared / "first.json", shared / "second.json"
    report = _report(tmp_path / "first", "t.py::test_isp", history=own)
    _report(tmp_path / "second", "t.py::test_isp", history=victim)
    original, forged = own.read_bytes(), victim.read_bytes()
    report.write_bytes(forged)  # Exact victim path, timestamp and test contents.

    assert merge_into_report(report, {"t.py::test_isp": _metrics()}, history_dir=shared) == 1
    assert victim.read_bytes() == forged
    assert own.read_bytes() == original
    assert any(m["source"] == "nsys" for m in json.loads(report.read_bytes())["tests"][0]["metrics"])


@pytest.mark.parametrize("directory", [DEFAULT_REPORT_DIR, Path("custom/history"), None])
def test_capture_merge_uses_configured_history_for_each_report(tmp_path, monkeypatch, directory):
    from ovperf import capture, runner
    from ovperf.plugin import OvPerfPlugin

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(capture.COORDINATED_RUN_ENV, "worker-1")
    monkeypatch.setattr(runner, "_derive_nsys_metrics", lambda *a, **kw: {"t.py::test_isp": _metrics()})
    # Even a preexisting valid receipt cannot authorize a write when this
    # invocation disables history.
    root = directory or Path("previous-history")
    reports = []
    for suffix in (Path(), Path("nsys")):
        plugin = OvPerfPlugin(Path("results") / suffix, history_dir=root / suffix)
        plugin.results = [{"nodeid": "t.py::test_isp", "outcome": "passed", "metrics": [
            {"name": "ovrtx.render.frame_time.average_steady_state", "source": "test", "value": 1},
        ]}]
        plugin._write_report(0)
        primary = plugin.report_file
        history = Path(json.loads(primary.read_bytes())["history_path"])
        reports.append((primary, history, history.read_bytes()))

    for _ in range(2):  # A legitimate repeat must retain the updated binding.
        runner._merge_nsys_metrics(Path("capture.nsys-rep"), reports[1][0], nsys="nsys", history_dir=directory)
        for primary, history, original in reports:
            main = primary.read_bytes()
            assert any(m["source"] == "nsys" for m in json.loads(main)["tests"][0]["metrics"])
            assert history.read_bytes() == (original if directory is None else main)


@pytest.mark.parametrize("replacement", ["regular", "symlink"])
def test_merge_skips_a_replaced_history_file(tmp_path, replacement):
    history = tmp_path / "history" / "run.json"
    report = _report(tmp_path, "t.py::test_isp", history=history)
    other = tmp_path / "other.json"
    other.write_bytes(history.read_bytes())
    if replacement == "regular":
        other.replace(history)
    else:
        history.unlink()
        history.symlink_to(other)
    original = history.read_bytes()

    assert merge_into_report(report, {"t.py::test_isp": _metrics()}, history_dir=history.parent) == 1
    assert history.read_bytes() == original
    assert history.is_symlink() == (replacement == "symlink")
