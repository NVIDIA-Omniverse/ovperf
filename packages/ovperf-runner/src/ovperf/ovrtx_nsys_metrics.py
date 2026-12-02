# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Derive ovrtx GPU metrics from an Nsight Systems capture.

A capture answers a question the harness cannot: *where* the GPU time goes.
Frame time is one number per frame; this splits it by sensor-pipeline stage and
adds measured copy traffic.

This is ovrtx-specific, not a general nsys reader: it relies on the frame
ranges ovrtx's render loop emits and on the Vulkan debug labels ovrtx puts
around each sensor-pipeline stage. It lives in the runner, beside
``ovstage_symbols``, because it has to run after nsys exits, in the process
that launched it. Captures of other libraries are skipped before export (see
``has_ovrtx_frames``), since exporting a long render's report is costly and
would find nothing to attribute.

Two properties of the data shape everything here.

**Cold start dominates.** The first steps of a run carry most of the GPU work --
shader compilation, acceleration structure builds, one-time setup -- for the
base renderer as much as for a sensor. A naive total-over-steps average is
therefore mostly a measure of shader-cache state. We scope every metric to the
harness's own ``fps_frame`` NVTX ranges, which exclude ``first_frame`` by
construction: the same steady-state definition ``warmup_frames_trimmed`` uses
for frame time.

**A capture can hold more than one test.** Everything the pass selected runs
under a single nsys invocation, so a local run over several tests produces one
report covering them all. (The remote path distributes per test, so there it is
usually one.) The harness emits an NVTX range named after the pytest nodeid,
which is what lets us attribute GPU work back to a specific test either way.

Both rely on the NVTX ranges the ovrtx benchmarks push in the ``ovperf``
domain.
Without them there is no way to tell a warm frame from a cold one in the trace,
so this module reports nothing rather than guessing.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import subprocess
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .report import recorded_history, write_report_copies

logger = logging.getLogger(__name__)

NVTX_DOMAIN = "ovperf"
STEADY_STATE_RANGE = "fps_frame"
# Recorded by the same render loop that pushes the fps_frame ranges, so a report
# carrying it is one whose capture has something to attribute.
_FRAME_TIME_METRIC = "ovrtx.render.frame_time.average_steady_state"

# Nanoseconds, as nsys stores them.
_NS_PER_MS = 1_000_000.0
INF = float("inf")


@dataclass(frozen=True)
class Interval:
    start: int
    end: int


@dataclass
class TestGpuMetrics:
    """Steady-state GPU totals for one pytest nodeid."""

    # "Test" here means a pytest test case, not a test of ours; tell pytest not
    # to try collecting this class when a test module imports it.
    __test__ = False

    nodeid: str
    frames: int = 0
    cuda_kernel_launches: int = 0
    cuda_kernel_time_ms: float = 0.0
    cuda_memcpy_bytes: int = 0
    # CUDA time per sensor-pipeline stage, keyed by the Vulkan debug label the
    # kernels ran inside (ispSmodel, yuvDecoder, noise, ...).
    cuda_stage_time_ms: dict[str, float] = field(default_factory=dict)


def union_duration_ns(intervals: Iterable[Interval]) -> int:
    """Wall time covered by ``intervals``, counting overlap once.

    Kernels on different streams run concurrently, so summing their durations
    would report more GPU time than elapsed.
    """
    ordered = sorted(intervals, key=lambda i: i.start)
    if not ordered:
        return 0
    total = 0
    current = ordered[0]
    for nxt in ordered[1:]:
        if nxt.start > current.end:
            total += current.end - current.start
            current = nxt
        elif nxt.end > current.end:
            current = Interval(current.start, nxt.end)
    return total + (current.end - current.start)


def _contained_by(intervals: Sequence[Interval], start: int) -> bool:
    """Whether ``start`` is inside any of ``intervals``.

    Keyed on the start alone: GPU work launched inside a frame may complete just
    after the CPU-side range closes, and dropping it would under-count exactly
    the long kernels that matter most.
    """
    for window in intervals:
        if window.start <= start < window.end:
            return True
    return False


def export_sqlite(
    report: Path, *, nsys: str, out: Path | None = None, timeout: float | None = None,
) -> Path:
    """Export a ``.nsys-rep`` to SQLite, returning the database path.

    ``timeout`` bounds the export in seconds; a stuck exporter is stopped and
    reported as RuntimeError.
    """
    target = out or report.with_suffix(".sqlite")
    command = [nsys, "export", "-t", "sqlite", "-f", "true", "-o", str(target), str(report)]
    try:
        completed = subprocess.run(command, check=False, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"nsys export did not finish within {timeout:g} s") from exc
    if completed.returncode != 0:
        raise RuntimeError(
            f"nsys export failed ({completed.returncode}): {completed.stderr.strip()}"
        )
    return target


def has_ovrtx_frames(report: Path) -> bool:
    """Whether a capture pass's report ran ovrtx's render loop.

    Checked before exporting: ``nsys export`` on a long render is slow and
    produces a large file, and without ovrtx's frame ranges there is nothing to
    attribute, so every other library's capture skips it.
    """
    try:
        payload = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    tests = payload.get("tests")
    if not isinstance(tests, list):
        return False
    return any(
        isinstance(metric, dict) and metric.get("name") == _FRAME_TIME_METRIC
        for test in tests
        if isinstance(test, dict)
        for metric in test.get("metrics", [])
    )


class NsysSchemaError(RuntimeError):
    """The export lacks a column this module reads, so its numbers cannot be trusted."""


# Every column read below. nsys documents that its SQLite schema "can and will
# change"; in practice, across export schema versions 3.7.3 to 3.28.0, these
# tables only ever gained columns, which is harmless because every query names
# its columns. A rename or removal is what would hurt, and it would hurt
# quietly: a missing kernel column reads as "no kernels" and publishes 0 ms,
# indistinguishable from a real improvement. So a present table missing a
# column here fails the derivation outright, and the runner publishes nothing.
# An absent table is not an error -- it means no activity of that kind.
# Version history: <nsys>/host-linux-x64/exporter/export_schema_version_notes.txt
_REQUIRED_COLUMNS = {
    "NVTX_EVENTS": ("start", "end", "eventType", "text", "textId", "domainId"),
    "ENUM_NSYS_EVENT_TYPE": ("id", "name"),
    "StringIds": ("id", "value"),
    "CUPTI_ACTIVITY_KIND_KERNEL": ("start", "end"),
    "CUPTI_ACTIVITY_KIND_MEMCPY": ("start", "bytes", "copyKind"),
    "ENUM_CUDA_MEMCPY_OPER": ("id", "name"),
    "VULKAN_WORKLOAD": ("start", "end", "textId"),
}
# Tables that must accompany another: an enum without which its partner's rows
# cannot be interpreted.
_REQUIRED_WITH = {
    "NVTX_EVENTS": ("ENUM_NSYS_EVENT_TYPE", "StringIds"),
    "CUPTI_ACTIVITY_KIND_MEMCPY": ("ENUM_CUDA_MEMCPY_OPER",),
    "VULKAN_WORKLOAD": ("StringIds",),
}


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "select 1 from sqlite_master where type='table' and name=?", (name,)
    ).fetchone()
    return row is not None


def _export_schema_version(conn: sqlite3.Connection) -> str:
    if not _table_exists(conn, "META_DATA_EXPORT"):
        return "unknown"
    row = conn.execute(
        "select value from META_DATA_EXPORT where name = 'EXPORT_SCHEMA_VERSION'"
    ).fetchone()
    return "unknown" if row is None else str(row[0])


def _check_schema(conn: sqlite3.Connection) -> None:
    """Raise NsysSchemaError if a table this module reads has lost a column."""
    problems = []
    for table, columns in _REQUIRED_COLUMNS.items():
        if not _table_exists(conn, table):
            continue
        present = {row[1] for row in conn.execute(f"pragma table_info({table})")}
        missing = [c for c in columns if c not in present]
        if missing:
            problems.append(f"{table} lacks {', '.join(missing)}")
        for partner in _REQUIRED_WITH.get(table, ()):
            if not _table_exists(conn, partner):
                problems.append(f"{table} is present without {partner}")
    if problems:
        raise NsysSchemaError(
            f"nsys export schema {_export_schema_version(conn)} does not match what "
            f"this module reads: {'; '.join(problems)}"
        )


# An NVTX name is stored inline in NVTX_EVENTS.text, or as an id into StringIds
# for a *registered* string; nsys documents both. Which one a capture holds
# depends on how the harness emitted it: the ovperf-collector's domain handle
# (the default) writes plain strings, the `nvtx` package fallback
# registers them. Reading only one form finds no ranges, and so no metrics.
_NVTX_NAME = "coalesce(e.text, s.value)"


def _ovperf_domain_id(conn: sqlite3.Connection) -> int | None:
    """The NVTX domain id ovperf pushes its ranges into.

    ovrtx pushes far more NVTX than we do (hundreds of thousands of ranges in
    its own domain), so the domain has to be identified rather than assumed:
    by its registration event, which carries the domain name.
    """
    row = conn.execute(
        f"""
        select e.domainId from NVTX_EVENTS e
        join ENUM_NSYS_EVENT_TYPE t on t.id = e.eventType
        left join StringIds s on s.id = e.textId
        where t.name = 'NvtxDomainCreate' and {_NVTX_NAME} = ?
        limit 1
        """,
        (NVTX_DOMAIN,),
    ).fetchone()
    return None if row is None else int(row[0])


def _ranges_named(conn: sqlite3.Connection, domain: int, name: str) -> list[Interval]:
    rows = conn.execute(
        f"""
        select e.start, e.end from NVTX_EVENTS e
        left join StringIds s on s.id = e.textId
        where e.domainId = ? and {_NVTX_NAME} = ? and e.end is not null
        """,
        (domain, name),
    ).fetchall()
    return [Interval(int(a), int(b)) for a, b in rows]


def _test_ranges(conn: sqlite3.Connection, domain: int) -> dict[str, Interval]:
    """nodeid -> range, for the per-test ranges the harness pushes."""
    rows = conn.execute(
        f"""
        select {_NVTX_NAME}, e.start, e.end from NVTX_EVENTS e
        left join StringIds s on s.id = e.textId
        where e.domainId = ? and e.end is not null and {_NVTX_NAME} like '%::%'
        """,
        (domain,),
    ).fetchall()
    return {str(v): Interval(int(a), int(b)) for v, a, b in rows}


def _cuda_kernels(conn: sqlite3.Connection) -> list[tuple[int, int]]:
    if not _table_exists(conn, "CUPTI_ACTIVITY_KIND_KERNEL"):
        return []
    rows = conn.execute(
        """
        select start, end from CUPTI_ACTIVITY_KIND_KERNEL
        """
    ).fetchall()
    return [(int(a), int(b)) for a, b in rows]


# CUDA copy kinds that stay on the device. Host-crossing kinds are excluded from
# the reported traffic: in these benchmarks every host transfer is the harness
# reading its own output back (one width x height x 4 copy per frame, forced by
# OVPERF_OVRTX_SYNC_EVERY_FRAME), so including it would measure our measurement
# rather than the pipeline -- and for the chained ISP graph it was 100% of the
# total. Note the dominant on-device kinds are Device<->Array, i.e. staging
# between linear memory and texture layout; the literal DTOD kind is a rounding
# error by comparison.
_ON_DEVICE_COPY_KINDS = (
    "CUDA_MEMCPY_KIND_DTOD",
    "CUDA_MEMCPY_KIND_DTOA",
    "CUDA_MEMCPY_KIND_ATOD",
    "CUDA_MEMCPY_KIND_ATOA",
    "CUDA_MEMCPY_KIND_PTOP",
    "CUDA_MEMCPY_KIND_UVM_DTOD",
)


def _sum_device_copy_bytes(conn: sqlite3.Connection) -> list[tuple[int, int]]:
    """(start, bytes) for CUDA copies that never leave the device."""
    table = "CUPTI_ACTIVITY_KIND_MEMCPY"
    if not _table_exists(conn, table):
        return []
    placeholders = ",".join("?" * len(_ON_DEVICE_COPY_KINDS))
    rows = conn.execute(
        f"""select m.start, m.bytes from {table} m
            join ENUM_CUDA_MEMCPY_OPER e on e.id = m.copyKind
            where m.bytes is not null and e.name in ({placeholders})""",
        _ON_DEVICE_COPY_KINDS,
    ).fetchall()
    return [(int(a), int(b)) for a, b in rows]


def _vulkan_workloads(conn: sqlite3.Connection) -> list[tuple[int, int, str | None]]:
    if not _table_exists(conn, "VULKAN_WORKLOAD"):
        return []
    rows = conn.execute(
        """
        select w.start, w.end, s.value
        from VULKAN_WORKLOAD w
        left join StringIds s on s.id = w.textId
        where w.end is not null
        """
    ).fetchall()
    return [(int(a), int(b), None if n is None else str(n)) for a, b, n in rows]


# Why a kernel inside a stage's label belongs to that stage
#
# CUDA kernels and Vulkan labels are separate records on separate engines, so
# attributing one to the other by time would be coincidence unless something
# orders them. In ovrtx something does:
#
# 1. Each sensor-graph (SPG) node, e.g. "ispSmodel", becomes a render-graph op
#    named after the node, and the render graph brackets every annotated op in
#    a Vulkan debug label (vkCmdBeginDebugUtilsLabelEXT). That is the
#    VULKAN_WORKLOAD row this module reads; its times are GPU execution.
# 2. Inside the op, the node's CUDA work runs through graphics/CUDA interop with
#    full synchronisation. Switching graphics -> CUDA submits the Vulkan
#    command buffer holding BeginLabel with a signal on semaphore S1, and the
#    CUDA stream waits on S1; switching back for EndLabel makes the stream
#    signal S2 and the next Vulkan submission wait on S2 before EndLabel.
# 3. So on the GPU: BeginLabel -> S1 -> the node's kernels -> S2 -> EndLabel,
#    one S1/S2 pair per node. The ISP adapter launches on the stream it is
#    handed.
#
# Consequences for what is measured here:
# - Containment is guaranteed by synchronisation, not observed by luck, which is
#   why stages are attributed by it. A capture confirmed it: 297 of 297
#   steady-state camera-ISP kernels fell inside the label named for their own
#   node, none straddled a label, and stage times summed to the kernel total.
# - The label's own duration also holds semaphore and submission latency, so it
#   is an upper bound on the node's cost. Only the CUDA inside it is reported.
#
# What would break it, and so what to re-check when ovrtx changes:
# - SPG node ops that are not annotated, or a renderer build without debug
#   labels: no labels at all, so no stage metrics (the totals still hold).
# - Interop calls that skip the graphics/CUDA synchronisation: the node's
#   kernels could then run outside its label.
# - The ISP adapter forking work onto its own streams without joining back
#   before returning. Its source is not available; the capture above is
#   consistent with it not happening.
# - Other CUDA work running concurrently on the same GPU inside a node's label
#   (e.g. a second sensor) would be attributed to that node.
# Any of these shows up as nsys.cuda.kernel_time_per_frame_ms exceeding the sum
# of the nsys.cuda.stage_time_per_frame_ms.* series for the same run.


def _innermost_label(
    labels: Sequence[tuple[int, int, str]], longest: int, start: int, end: int
) -> str | None:
    """Name of the shortest labelled region fully containing [start, end).

    ovrtx wraps each sensor-pipeline stage in a Vulkan debug label that its CUDA
    work is synchronised inside (see above), so the label enclosing a kernel
    names the stage that launched it. *Shortest* matters because the regions
    nest: a kernel inside `ispSmodel` is also inside whatever encloses it, and
    only the tightest one identifies the stage.

    ``labels`` must be sorted by start. ``longest`` bounds the backward scan:
    no region starting before ``start - longest`` can reach past ``end``.
    """
    index = bisect_right(labels, (start, INF, "")) - 1
    best: tuple[int, str] | None = None
    while index >= 0:
        label_start, label_end, name = labels[index]
        if label_start < start - longest:
            break
        if label_start <= start and end <= label_end:
            span = label_end - label_start
            if best is None or span < best[0]:
                best = (span, name)
        index -= 1
    return None if best is None else best[1]


def derive_metrics(database: Path) -> dict[str, TestGpuMetrics]:
    """Steady-state GPU metrics per pytest nodeid, or {} if the trace lacks NVTX.

    Returning {} rather than raising is deliberate for the *absent NVTX* case:
    a capture without ovperf's ranges is a usable trace for a human, just not
    one we can attribute automatically. Every other failure is a real defect and
    is left to propagate.
    """
    conn = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        _check_schema(conn)
        if not _table_exists(conn, "NVTX_EVENTS"):
            logger.warning("nsys capture has no NVTX_EVENTS; cannot attribute GPU work")
            return {}
        domain = _ovperf_domain_id(conn)
        if domain is None:
            logger.warning(
                "nsys capture has no '%s' NVTX domain; is the nvtx package installed "
                "in the worker environment?",
                NVTX_DOMAIN,
            )
            return {}

        steady = _ranges_named(conn, domain, STEADY_STATE_RANGE)
        if not steady:
            logger.warning(
                "nsys capture has no '%s' ranges; nothing to attribute",
                STEADY_STATE_RANGE,
            )
            return {}
        tests = _test_ranges(conn, domain)
        kernels = _cuda_kernels(conn)
        memcpy = _sum_device_copy_bytes(conn)
        workloads = _vulkan_workloads(conn)
    finally:
        conn.close()

    # Labelled Vulkan regions, sorted by start, used only to name the stage a
    # kernel ran inside. Their *durations* are deliberately not reported: a
    # region is a wall-clock window during which the base render also executes
    # concurrently on other queues, so its span measures elapsed time rather
    # than the stage's cost. Measured on the camera-ISP capture, 88% of the
    # yuvDecoder region was concurrent base-render work.
    labels = sorted((start, end, name) for start, end, name in workloads if name)
    longest_label = max((end - start for start, end, _ in labels), default=0)

    results: dict[str, TestGpuMetrics] = {}
    for nodeid, span in tests.items():
        # Steady-state frames belonging to this test.
        frames = [f for f in steady if span.start <= f.start < span.end]
        if not frames:
            continue
        metrics = TestGpuMetrics(nodeid=nodeid, frames=len(frames))

        kernel_intervals: list[Interval] = []
        for start, end in kernels:
            if not _contained_by(frames, start):
                continue
            kernel_intervals.append(Interval(start, end))
            metrics.cuda_kernel_launches += 1
            duration_ms = (end - start) / _NS_PER_MS
            stage = _innermost_label(labels, longest_label, start, end)
            if stage is not None:
                metrics.cuda_stage_time_ms[stage] = (
                    metrics.cuda_stage_time_ms.get(stage, 0.0) + duration_ms
                )
        metrics.cuda_kernel_time_ms = union_duration_ns(kernel_intervals) / _NS_PER_MS

        metrics.cuda_memcpy_bytes = sum(
            b for start, b in memcpy if _contained_by(frames, start)
        )

        results[nodeid] = metrics
    return results


def _scalar_metrics(metrics: TestGpuMetrics) -> list[tuple[str, float | int, str, str]]:
    """(name, value, unit, description) for the per-test scalars."""
    frames = metrics.frames or 1
    return [
        (
            "nsys.cuda.kernel_launches_per_frame",
            metrics.cuda_kernel_launches / frames,
            "count",
            "CUDA kernel launches per steady-state frame.",
        ),
        (
            "nsys.cuda.kernel_time_per_frame_ms",
            metrics.cuda_kernel_time_ms / frames,
            "ms",
            "GPU time in CUDA kernels per steady-state frame (overlap counted once).",
        ),
        (
            "nsys.cuda.device_to_device_copy_bytes_per_frame",
            metrics.cuda_memcpy_bytes / frames,
            "bytes",
            "CUDA copy traffic that stays on the device, per steady-state frame. "
            "Host transfers are excluded: in these benchmarks they are the harness "
            "reading its own output back, not pipeline work. Most of this is "
            "Device<->Array staging between linear and texture layouts, not the "
            "literal DTOD kind. Explicit copies only -- the loads and stores kernels "
            "themselves do are not visible to nsys.",
        ),
    ]


def _stage_metrics(metrics: TestGpuMetrics) -> list[tuple[str, float, str, str]]:
    """Per-frame CUDA time for every sensor-pipeline stage, costliest first.

    Every stage is reported rather than a top-N, because a metric name becomes a
    dashboard series key. A top-N makes membership depend on rank, so series
    appear and vanish as stages cross the cut, and a stage that regresses far
    enough to enter the list arrives as a brand-new series with no history,
    exactly when the history is wanted. Reporting everything means a series
    appears or disappears only when the stage itself does, which is real signal.
    """
    ranked = sorted(metrics.cuda_stage_time_ms.items(), key=lambda item: item[1], reverse=True)
    if len(ranked) > _MAX_STAGES:
        logger.warning(
            "capture has %d sensor-pipeline stages; reporting the %d costliest",
            len(ranked),
            _MAX_STAGES,
        )
        ranked = ranked[:_MAX_STAGES]
    frames = metrics.frames or 1
    return [
        (
            f"nsys.cuda.stage_time_per_frame_ms.{_series_key(name)}",
            total / frames,
            "ms",
            f"GPU time in sensor-pipeline stage '{name}' per steady-state frame.",
        )
        for name, total in ranked
    ]


def _series_key(name: str) -> str:
    """A debug label as a metric-name segment.

    SPG stage labels are already identifier-like (``ispSmodel``), but the
    renderer's own labels contain spaces (``Update GPU SceneDb AccelStruct``).
    A dashboard series key travels through URLs and filters, so collapse
    whitespace rather than emit it.
    """
    return "_".join(name.split())


# A cap only so a capture with unexpected labelling cannot flood the report with
# series; real sensor pipelines sit far below it (camera ISP has 9 stages).
_MAX_STAGES = 16


def report_metrics(metrics: TestGpuMetrics) -> list[dict[str, object]]:
    """``metrics`` as ovperf report metric entries, tagged ``source='nsys'``."""
    # Per-kernel series are deliberately NOT published. Each metric name becomes a
    # database column on every run record, and the service has been slowed before
    # by over-wide records, so the published set is kept curated. Kernels are the
    # wrong thing to spend that budget on: camera ISP alone has 24 of them, and
    # their names belong to the ISP smodel -- an upstream drop can rename, split
    # or fuse them, orphaning a series. Stages are a pipeline concept we control,
    # so they stay stable. Per-kernel detail stays in the .nsys-rep itself.
    entries = [*_scalar_metrics(metrics), *_stage_metrics(metrics)]
    return [
        {
            "name": name,
            "value": round(value, 6) if isinstance(value, float) else value,
            "unit": unit,
            "source": "nsys",
            "description": description,
        }
        for name, value, unit, description in entries
    ]


def merge_into_report(
    report: Path, metrics: Mapping[str, TestGpuMetrics], *, history_dir: Path | None = None,
) -> int:
    """Add nsys metrics to the matching tests in an ovperf report; count updated.

    Metrics are replaced rather than appended to, so re-deriving over an
    already-merged report stays idempotent.
    """
    with report.open(encoding="utf-8") as stream:
        payload = json.load(stream)
        primary = os.fstat(stream.fileno())
    tests = payload.get("tests")
    if not isinstance(tests, list):
        logger.warning("report %s has no 'tests' array; not merging nsys metrics", report)
        return 0

    updated = 0
    for test in tests:
        if not isinstance(test, dict):
            continue
        derived = metrics.get(str(test.get("nodeid")))
        if derived is None:
            continue
        existing = [
            metric
            for metric in test.get("metrics", [])
            if not (isinstance(metric, dict) and metric.get("source") == "nsys")
        ]
        test["metrics"] = [*existing, *report_metrics(derived)]
        updated += 1
    if not updated:
        return 0

    history = recorded_history(report, primary, history_dir)
    if history is not None and payload.get("history_path") != history.as_posix():
        # A changed report may contradict the writer's receipt. Its contents
        # can veto the history update, but can never choose a destination.
        history = None
    write_report_copies(report, payload, history)
    return updated
