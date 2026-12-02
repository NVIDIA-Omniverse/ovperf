# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""YATP span lanes on one clock, with the links, barrier phases and step waterfall YATP resolves.

YATP is how samples time their own operations: each completed span is one
``[<producer>-op] ...`` line in the component's log. Every component's spans
get one lane per host, component and producer. Each host's timestamps are
mapped onto the reference host's clock by its measured offset and drift, so
spans from different machines share one axis, each lane keeping its clock
uncertainty.

Parsing and linking use the bundled ``yatp`` library. Links come
only from keys the producers recorded on both ends of a call, joined by the
rules of the sample's capture definition (``yatp-definition-v1``) with the
measured clocks (already YATP alignment rows); nothing is inferred from timing.
"""
from __future__ import annotations

import bisect
import hashlib
import heapq
import importlib.util
import itertools
import json
import os
from pathlib import Path
import re

from ovperf.multinode.measurements import SAME_KERNEL, to_reference

YATP_MISSING = "Bundled YATP is missing: reinstall ovperf-multinode."


def yatp_linker() -> str:
    """Identify the bundled source and any local changes, including in editable installs."""
    root = Path(_yatp("links").__file__).parent
    vendor = json.loads((root / "VENDOR.json").read_text(encoding="utf-8"))
    edited = []
    for name, expected in vendor["files"].items():
        try:
            digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
        except OSError:
            digest = None
        if digest != expected:
            edited.append(name)
    return (f"yatp {vendor['version']} @{vendor['commit'][:12]} (vendored)"
            + (f" with local changes to {', '.join(sorted(edited))}" if edited else ""))


def yatp_available() -> bool:
    return importlib.util.find_spec("ovperf.multinode._vendor.yatp") is not None


def require_yatp():
    """Fail early, before any host is touched, when a sample measures its steps from YATP spans and YATP is missing."""
    _yatp("report")


def _yatp(module: str):
    """A bundled ``yatp`` module, imported on first use."""
    try:
        return importlib.import_module(f"ovperf.multinode._vendor.yatp.{module}")
    except ImportError as exc:
        raise ImportError(YATP_MISSING) from exc


def _record(span, producer: str, thread: str | None) -> dict:
    """One ``yatp.report.Span`` of ``producer`` as a span record; its thread (``tid``) and ``thread_cpu_ns`` (as ``cpu_ns``) are kept when recorded."""
    record = {"producer": producer, "name": span.name, "sim_time_ns": span.sim_time_ns,
              "start_ns": span.mono_start_ns, "end_ns": span.mono_end_ns}
    fields = {key: value for key, _, value in (token.partition("=") for token in span.details.split())}
    for key, value in (("tid", thread if thread and thread.isdigit() else fields.get("tid")),
                       ("cpu_ns", fields.get("thread_cpu_ns"))):
        if value and value.isascii() and value.isdigit():  # Not "²" or other Unicode digits.
            record[key] = int(value)
    return record


def yatp_spans(lines) -> list[dict]:
    """Every completed YATP span in ``lines`` (text, or any iterable of lines), parsed by ``yatp.report``.

    Streamed line by line, not read as a ``Capture``: a producer named after its
    thread (``<role>.p<pid>.t<tid>``) is one lane per role, by YATP's own pattern.
    """
    parse, producer_thread = _yatp("report").parse_log, _yatp("links").producer_thread
    spans = []
    for line in lines.splitlines() if isinstance(lines, str) else lines:
        if "-op] name=" in line:  # Cheap filter: component logs can be gigabytes of other output.
            for span in parse(line):
                producer, thread = producer_thread(span.lane)
                spans.append(_record(span, producer, span.tid or thread))
    return spans


def named_spans(text: str, producer: str, name: str) -> list[dict]:
    """One operation's spans from one producer, as printed by ``yatp_spans``."""
    return [{key: span[key] for key in ("sim_time_ns", "start_ns", "end_ns")}
            for span in yatp_spans(text) if span["producer"] == producer and span["name"] == name]


# The dashboard reads a timeline (resource series included) up to 16 MiB; one span is
# about 30 bytes, so this keeps the whole document well inside that.
MAX_LANE_SPANS = 300_000
# A run with more spans than an inline timeline holds is split into chunk artifacts at
# step boundaries, so the dashboard loads only the steps it shows. The whole run is
# then bounded by MAX_CHUNKED_SPANS instead of the inline limit.
CHUNK_SPANS = 50_000
INLINE_SPANS = 100_000
MAX_CHUNKED_SPANS = 2_000_000
# A large run's earliest spans can be its start-up only: OVPERF_SPAN_LIMIT sets how many spans a repetition keeps
# (MAX_CHUNKED_SPANS by default) and OVPERF_SPAN_WINDOW which part of the measured window they come from
# (``A:B`` seconds from its start, or ``middle:S`` seconds centred in it; unset: all of it).
SPAN_LIMIT_ENV, SPAN_WINDOW_ENV = "OVPERF_SPAN_LIMIT", "OVPERF_SPAN_WINDOW"
# The two window forms, ``middle:S`` and ``A:B``, matched apart to keep each pattern simple.
_SPAN_MIDDLE = re.compile(r"middle:(?P<width>\d+(?:\.\d+)?)")
_SPAN_RANGE = re.compile(r"(?P<start>\d+(?:\.\d+)?):(?P<end>\d+(?:\.\d+)?)")


def span_spec(environ=None) -> tuple[int, re.Match | None]:
    """The span limit and the parsed window setting (``SPAN_LIMIT_ENV``, ``SPAN_WINDOW_ENV``); ValueError when
    malformed, so a run can refuse a bad setting before its workload starts."""
    environ = os.environ if environ is None else environ
    raw = environ.get(SPAN_LIMIT_ENV, "").strip()
    if raw.isdigit():
        limit = int(raw)
    elif not raw:
        limit = MAX_CHUNKED_SPANS
    else:
        limit = 0
    if limit < 1:
        raise ValueError(f"{SPAN_LIMIT_ENV} must be a positive integer, not {raw!r}")
    text = environ.get(SPAN_WINDOW_ENV, "").strip()
    window = (_SPAN_MIDDLE.fullmatch(text) or _SPAN_RANGE.fullmatch(text)) if text else None
    if text and window is None:
        raise ValueError(f"{SPAN_WINDOW_ENV} must be A:B (seconds from the measured window's start) or middle:S, not {text!r}")
    if window is not None:
        positive = (float(window["width"]) > 0 if window.re is _SPAN_MIDDLE
                    else float(window["end"]) > float(window["start"]))
        if not positive:
            raise ValueError(f"{SPAN_WINDOW_ENV} must select a positive duration, not {text!r}")
    return limit, window


def span_settings(duration_s: float, environ=None) -> tuple[int, tuple[float, float] | None]:
    """The span limit and the ``(start, end)`` seconds of a ``duration_s`` measured window whose spans are kept
    (``None``: the whole window)."""
    limit, window = span_spec(environ)
    if window is None:
        return limit, None
    if window.re is _SPAN_MIDDLE:
        half = float(window["width"]) / 2
        part = (max(0.0, duration_s / 2 - half), min(duration_s, duration_s / 2 + half))
    else:
        part = (float(window["start"]), min(duration_s, float(window["end"])))
    if part[0] >= part[1]:
        raise ValueError(f"{SPAN_WINDOW_ENV}={window.group(0)} leaves nothing of a {duration_s:.1f} s measured window")
    return limit, part
# A step's breakdown is stored packed (``WATERFALL_ENCODING``). Beyond INLINE_WATERFALL_ROWS rows the per-step
# waterfall moves to chunk artifacts of whole steps, about WATERFALL_CHUNK_ROWS rows each, so a long run's timeline
# stays small whatever its step count.
INLINE_WATERFALL_ROWS = 20_000
WATERFALL_CHUNK_ROWS = 50_000
WATERFALL_ENCODING = ("steps: {step index: [at_s, rows]}, at_s on the timeline axis; a row is [start_us, end_us, part]: "
                      "whole microseconds from at_s, part indexing parts, each [kind, where, operation, label]")


class Records(dict):
    """Records per ``(host, component)``; ``dropped`` counts in-window records beyond the cap."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dropped: dict[tuple[str, str], int] = {}


def _log_records(root: Path, host: str, component: str):
    for name in (f"{component}.stderr.log", f"{component}.stdout.log"):
        path = root / host / name
        if path.is_file():
            with path.open(errors="replace") as stream:  # Streamed: never the whole log in memory.
                yield from yatp_spans(stream)


def _earliest_records(source, cap: int, windowed: bool, clock: dict | None,
                      start_s: float | None, end_s: float | None):
    # A bounded max-heap on start time keeps the earliest records in memory-bounded space.
    heap, dropped, order = [], 0, 0
    for record in source:
        if windowed and not start_s <= to_reference(record["start_ns"] / 1e9, clock) <= end_s:
            continue
        order += 1
        entry = (-record["start_ns"], -order, record)
        if len(heap) < cap:
            heapq.heappush(heap, entry)
        else:
            dropped += 1
            if entry > heap[0]:  # Earlier than the latest kept record.
                heapq.heapreplace(heap, entry)
    return [record for _, _, record in sorted(heap, reverse=True)], dropped


def component_records(root: Path, placement: dict[str, list[str]], *, alignment: dict[str, dict] | None = None,
                      start_s: float | None = None, end_s: float | None = None,
                      extra: dict[tuple[str, str], list[dict]] | None = None, limit: int | None = None) -> Records:
    """Every component's YATP records from its collected logs (``<root>/<host>/<component>.std{err,out}.log``).

    With ``alignment`` and ``[start_s, end_s]`` (reference clock), only records
    starting in that window are kept, at most ``limit`` (``MAX_LANE_SPANS`` by
    default; a chunked document passes its own limit) per component (the
    earliest by start time, whichever log they came from); the rest are
    counted in ``dropped``. Hosts without a usable clock model then contribute
    nothing. ``extra`` adds records read elsewhere (a capture's own logs, say);
    a log record it already holds (same name, start and end) is kept once, as
    the extra one, which may carry the YATP event id links need.
    """
    windowed = alignment is not None and start_s is not None and end_s is not None
    cap = MAX_LANE_SPANS if limit is None else limit
    records = Records()
    for host, components in placement.items():
        clock = (alignment or {}).get(host)
        if windowed and (clock is None or clock.get("kind") == "unavailable"):
            continue
        for component in components:
            # A capture's own records (with their YATP event ids) win over the same spans read again from the logs.
            given = (extra or {}).get((host, component), [])
            held = {(r.get("name"), r.get("start_ns"), r.get("end_ns")) for r in given}
            logged = (r for r in _log_records(root, host, component)
                      if (r.get("name"), r.get("start_ns"), r.get("end_ns")) not in held)
            records[(host, component)], dropped = _earliest_records(itertools.chain(logged, given), cap, windowed,
                                                                    clock, start_s, end_s)
            if dropped:
                records.dropped[(host, component)] = dropped
    return records


def _aligned_records(placement: dict, records: dict, alignment: dict, start_s: float, end_s: float):
    for host, components in placement.items():
        clock = alignment.get(host)
        if clock is None or clock.get("kind") == "unavailable":
            continue
        for component in components:
            for record in records.get((host, component), []):
                start = to_reference(record["start_ns"] / 1e9, clock)
                if start_s <= start <= end_s:
                    yield host, component, clock, record, start


def _lane(host: str, component: str, record: dict, clock: dict, asynchronous) -> dict:
    return {"id": f"{host}/{component}/{record['producer']}", "host": host, "component": component,
            "producer": record["producer"], "uncertainty_s": clock["uncertainty_ns"] / 1e9,
            **({"async": True} if any(component == c and record["producer"].startswith(p) for c, p in asynchronous) else {})}


def _optional_span_columns(threads: list, cpus: list) -> dict:
    # Only when producers record them: each span's thread, and its thread CPU time in seconds.
    return {**({"tid": threads} if any(t is not None for t in threads) else {}),
            **({"cpu_s": cpus} if any(c is not None for c in cpus) else {})}


def span_lanes(root: Path, placement: dict[str, list[str]], alignment: dict[str, dict], start_s: float, end_s: float,
               *, records: dict[tuple[str, str], list[dict]] | None = None, asynchronous: list[tuple[str, str]] = (),
               max_spans: int | None = None, enrichment: dict | None = None, origin_s: float | None = None) -> dict | None:
    """Spans starting inside ``[start_s, end_s]`` of the reference clock, relative to ``origin_s`` (``start_s`` by
    default; the measured window's start when only a part of it is kept).

    ``placement`` maps each host to its components; ``alignment`` maps each host
    to its clock row (``ovperf.multinode.measurements.clock_model``); ``records`` are
    ``component_records`` when already read. Beyond ``MAX_LANE_SPANS`` (or
    ``max_spans``; ``chunk_spans`` splits a larger document) the earliest spans
    are kept: ``truncated`` counts every span not shown and ``cut_at_s`` is
    where the lanes stop. ``asynchronous`` lists ``(component, producer
    prefix)`` lanes whose work never gates a step (a renderer's pipeline, say);
    they are marked ``"async": true``. ``enrichment`` (YATP's, for records
    carrying their event ``id``) adds the ``links`` among the spans kept.
    Returns ``None`` when no component printed YATP spans.
    """
    limit = MAX_LANE_SPANS if max_spans is None else max_spans
    origin = start_s if origin_s is None else origin_s
    records = component_records(root, placement) if records is None else records
    names, lanes, spans, threads, cpus, ids, lane_index, name_index = [], [], [], [], [], [], {}, {}
    for host, component, clock, record, start in _aligned_records(placement, records, alignment, start_s, end_s):
        lane_id = f"{host}/{component}/{record['producer']}"
        if lane_id not in lane_index:
            lane_index[lane_id] = len(lanes)
            lanes.append(_lane(host, component, record, clock, asynchronous))
        if record["name"] not in name_index:
            name_index[record["name"]] = len(names)
            names.append(record["name"])
        spans.append([lane_index[lane_id], name_index[record["name"]], round(start - origin, 6),
                      round((record["end_ns"] - record["start_ns"]) / 1e9, 6)])
        threads.append(record.get("tid"))
        cpus.append(round(record["cpu_ns"] / 1e9, 9) if "cpu_ns" in record else None)
        ids.append(record.get("id"))
    if not spans:
        return None
    order = sorted(range(len(spans)), key=lambda i: (spans[i][2], spans[i][0]))
    spans, ids = [spans[i] for i in order], [ids[i] for i in order][:limit]
    threads, cpus = [threads[i] for i in order][:limit], [cpus[i] for i in order][:limit]
    cut = len(spans) > limit
    truncated = max(0, len(spans) - limit) + sum(getattr(records, "dropped", {}).values())
    links = enrichment_links(enrichment, ids) if enrichment else None
    return {"schema_version": 1, "names": names, "lanes": lanes, "spans": spans[:limit],
            "encoding": "[lane, name, start_s, duration_s]; start_s relative to the measured window on the reference clock",
            **({"truncated": truncated} if truncated else {}), **({"cut_at_s": spans[limit][2]} if cut else {}),
            **({"links": links} if links else {}),
            **_optional_span_columns(threads, cpus)}


def _chunk_edges(spans: list, step_starts: list[float], size: int) -> list[int]:
    starts, span_starts = sorted(step_starts), [s[2] for s in spans]
    # Greedy: each chunk takes about ``size`` spans, then ends at the next step start
    # unless that is more than ``2 * size`` spans in: then it is cut mid-step.
    edges, lo = [0], 0
    while lo + size < len(spans):
        at = bisect.bisect_left(starts, span_starts[lo + size])
        hi = bisect.bisect_left(span_starts, starts[at]) if at < len(starts) else len(spans)
        if not lo < hi <= lo + 2 * size:
            hi = lo + size
        if hi >= len(spans):
            break
        edges.append(hi)
        lo = hi
    edges.append(len(spans))
    return edges


def _chunk_links(links: dict, chunks: list[dict], owner: list[int], edges: list[int]) -> int:
    shared = {key: value for key, value in links.items() if key != "spans"}
    for chunk in chunks:
        chunk["links"] = {**shared, "spans": []}
    crossing = 0
    for call, work, kind in links["spans"]:
        if owner[call] != owner[work]:
            crossing += 1
            continue
        base = edges[owner[call]]
        chunks[owner[call]]["links"]["spans"].append([call - base, work - base, kind])
    return crossing


def chunk_spans(lanes: dict, step_starts: list[float], size: int = CHUNK_SPANS) -> tuple[dict, list[dict]]:
    """Split a span document into an index and chunks of about ``size`` spans each.

    Chunks break at the first step start after every ``size`` spans, so a step's
    spans normally share one chunk; with no step start within ``2 * size`` spans
    (no steps, or one very long step) a chunk is cut after ``size`` spans
    instead. Each chunk holds its spans and, re-indexed
    locally, the links, threads and CPU times among them; a link whose ends fall
    in different chunks is dropped and counted in the index (``cross_chunk_links``).
    A chunk also repeats the lanes (a span row's ``lane`` indexes them: host,
    component, producer) and the row encoding, so it reads on its own.
    The index keeps names, lanes and link evidence, with ``spans`` empty
    and ``chunks`` giving each chunk's time range and span count.
    """
    spans = lanes["spans"]
    edges = _chunk_edges(spans, step_starts, size)
    owner = [0] * len(spans)
    chunks = []
    for c, (lo, hi) in enumerate(zip(edges, edges[1:])):
        for i in range(lo, hi):
            owner[i] = c
        chunk = {"schema_version": 1, "lanes": lanes["lanes"], **({"encoding": lanes["encoding"]} if "encoding" in lanes else {}),
                 "spans": spans[lo:hi], "start_s": spans[lo][2], "end_s": max(s[2] + s[3] for s in spans[lo:hi])}
        for key in ("tid", "cpu_s"):
            if key in lanes:
                chunk[key] = lanes[key][lo:hi]
        chunks.append(chunk)
    crossing = 0
    if lanes.get("links"):
        crossing = _chunk_links(lanes["links"], chunks, owner, edges)
    index = {key: value for key, value in lanes.items() if key not in ("spans", "links", "tid", "cpu_s")}
    index["spans"] = []
    if lanes.get("links"):
        index["links"] = {key: value for key, value in lanes["links"].items() if key != "spans"} | {"spans": []}
    index["chunks"] = [{"start_s": c["start_s"], "end_s": c["end_s"], "spans": len(c["spans"])} for c in chunks]
    if crossing:
        index["cross_chunk_links"] = crossing
    return index, chunks


def read_capture(logs: dict[str, Path], declared: dict[str, dict] | None = None):
    """A ``yatp.links.Capture`` of ``logs`` (source id -> path): their spans and declared processes.

    ``declared`` (source id -> ``declared_log`` options: ``process``,
    ``derived``, ``fields``) adds, for a log whose component records neither
    (an image the benchmark may not change), its process and keys derived from
    its recorded fields. What was added per source is kept in the capture's
    ``declared`` (``declared_log``'s report; ``declared_labels`` for the timeline).
    """
    capture = _yatp("links").Capture()
    capture.declared = {}
    for source, path in logs.items():
        if source in (declared or {}):
            with path.open(errors="replace") as stream:
                text, capture.declared[source] = declared_log(stream, **declared[source])
            capture.read(source, path, text)
        else:
            capture.read(source, path)
    return capture


# A derived key's template may name these recorded fields of the span, beside the recipe's ``fields``.
DERIVED_FIELDS = ("sim_time_ns", "name", "producer", "pid", "tid")


def _derived_marks(span, pid: str, templates: dict[str, str], fields: dict, producer_thread, values: dict) -> list:
    """``(operation, key, value)`` per derived key of one span (``value`` ``None``: unknown simulation time),
    counting each value in ``values``; a key the span already records is left out."""
    marks = []
    for key, template in templates.items():
        if f"key.{key}=" in span.details:
            continue
        if span.sim_time_ns < 0:
            marks.append((span.name, key, None))
            continue
        recorded = {"sim_time_ns": span.sim_time_ns, "name": span.name,
                    "producer": producer_thread(span.lane)[0], "pid": pid, "tid": span.tid or ""}
        value = template.format(**fields, **recorded)
        if not value or any(c.isspace() for c in value):
            raise ValueError(f"derived key {key} of {span.name}: {value!r} is not a whitespace-free token")
        values[(span.name, key, value)] = values.get((span.name, key, value), 0) + 1
        marks.append((span.name, key, value))
    return marks


def _scan_declared(lines, derived: dict, fields: dict) -> tuple[list, bool, list, dict]:
    """``(rows, owned, pids, values)``: each line with its derived-key marks, whether the log has its own
    ``[yatp-process]`` record, the ``pid``\\ s its spans record and how often each derived value occurs."""
    parse, producer_thread = _yatp("report").parse_log, _yatp("links").producer_thread
    rows, owned, pids, values = [], False, [], {}
    for line in lines.splitlines() if isinstance(lines, str) else lines:
        line, marks = line.rstrip("\n"), []
        if "[yatp-process]" in line:
            owned = True
        elif "-op] name=" in line and (parsed := parse(line)):
            span = parsed[0]
            pid = span.pid or "0"
            if pid not in pids:
                pids.append(pid)
            marks = _derived_marks(span, pid, derived.get(span.name, {}), fields, producer_thread, values)
        rows.append((line, marks))
    return rows, owned, pids, values


def _keyed_lines(rows: list, values: dict, counts: dict) -> list[str]:
    """The lines with each derived key appended where its value is unique for the operation, tallied in ``counts``."""
    out = []
    for line, marks in rows:
        for mark in marks:
            name, key, value = mark
            if value is None:
                counts[(name, key)]["unknown_time"] += 1
            elif values[mark] == 1:
                line += f" key.{key}={value}"
                counts[(name, key)]["keyed"] += 1
            else:
                counts[(name, key)]["repeated"] += 1
        out.append(line)
    return out


def declared_log(lines, *, process: dict | None = None, derived: dict[str, dict[str, str]] | None = None,
                 fields: dict | None = None) -> tuple[str, dict]:
    """A log's text as YATP reads it, with what the recipe declares for a component that records neither, and a report.

    ``process`` (``service``, ``role``, ``host``, as the recipe placed the
    component) declares one process per ``pid`` its spans record when the log
    has no ``[yatp-process]`` record of its own (spans without ``pid``: one
    process, ``pid=0``). The records are appended after the last line, so every
    span keeps its line and so its YATP event id; they carry
    ``declared_by=recipe``.

    ``derived`` maps an operation name to ``{key name: template}``: each span of
    that operation gets ``key.<name>=<template>``, formatted with its recorded
    ``DERIVED_FIELDS`` and the recipe's ``fields`` (``{"component": "worker-0"}``,
    say), e.g. ``"{component}:{sim_time_ns}"``. Only exact recorded values make
    a key, never timing: a span with an unknown simulation time (``-1``) gets
    none, nor does a value the log records more than once for that operation
    (it could not join one call to one span), and a key the span already
    records is kept as recorded.

    The report: ``processes`` (the declared ``pid``\\ s; empty when the log has
    records of its own) and ``keys``, one entry per derived key: ``operation``,
    ``key``, ``template``, the spans ``keyed`` and those left without it
    (``unknown_time``, ``repeated``).
    """
    derived, fields = derived or {}, fields or {}
    rows, owned, pids, values = _scan_declared(lines, derived, fields)
    counts = {(name, key): {"operation": name, "key": key, "template": template, "keyed": 0, "unknown_time": 0, "repeated": 0}
              for name, keys in derived.items() for key, template in keys.items()}
    out = _keyed_lines(rows, values, counts)
    report = {"processes": [] if owned or process is None else pids, "keys": list(counts.values())}
    for pid in report["processes"]:
        out.append(f"[yatp-process] instance={process['host']}-{pid}-declared service={process['service']} "
                   f"role={process['role']} host={process['host']} pid={pid} declared_by=recipe")
    return "\n".join(out) + "\n", report


# Appended to the evidence of a link whose key one end did not record: the recipe derived it from that span's fields.
DERIVED_EVIDENCE = " (one end's key derived by the recipe from its recorded fields)"


def declared_labels(declared: dict[str, dict]) -> dict:
    """What a recipe added to a capture (``capture.declared``) as the timeline records it: per log its declared
    processes and derived keys with their counts, and the key names derived (``derived_keys``)."""
    return {"source": "declared by the benchmark recipe for logs whose components record no [yatp-process] record or "
                      "keys: processes from the recipe's placement, keys from each span's recorded fields (exact "
                      "values, never timing)",
            "logs": declared,
            "derived_keys": sorted({entry["key"] for report in declared.values()
                                    for entry in report["keys"] if entry["keyed"]})}


def capture_records(capture, where) -> dict[tuple[str, str], list[dict]]:
    """Every span of a capture per ``(host, component)``, with its YATP event id as ``id``.

    ``where(source, process)`` places a span from its log's source id and its
    declared process (the ``[yatp-process]`` fields, or ``None``).
    """
    found: dict[tuple[str, str], list[dict]] = {}
    for span in capture.spans:
        event = capture.events[span.event_id]
        record = _record(span, event["producer"], event["thread"])
        record["id"] = span.event_id
        found.setdefault(where(span.source, event["process"]), []).append(record)
    return found


def link_capture(capture, definition: dict, hosts: list[dict]) -> tuple[dict, dict]:
    """YATP's ``(enrichment, check)``: the definition's rules over the recorded keys, on the measured clocks of ``hosts``.

    Each host's ``alignment`` is already a YATP alignment row (``clock_model``);
    every measured one but the reference host's own is passed as is. Raises
    ``ValueError`` for a definition YATP rejects.
    """
    # The reference's own row is the identity; another host on its kernel (``shared``, basis ``same kernel``) keeps
    # its exact row, so YATP places that clock domain too.
    rows = [host["alignment"] for host in hosts if host["alignment"].get("kind") != "unavailable"
            and host["alignment"].get("domain", host.get("id")) != host["alignment"].get("reference")]
    enrichment, check = _yatp("links").resolve(capture, definition, rows)
    return enrichment, name_undeclared(check, getattr(capture, "without_process", None))


def name_undeclared(check: dict, without_process: dict | None) -> dict:
    """YATP counts the operations of logs that declare no process; name those logs (the most first) so the recipe
    knows which process to declare."""
    if not without_process:
        return check
    logs = sorted(without_process.items(), key=lambda item: (-item[1], str(item[0])))
    named = ", ".join(f"{Path(str(log)).name} ({count})" for log, count in logs[:8]) + (", …" if len(logs) > 8 else "")
    problems = [f"{p}: {named}" if p.endswith("belong to no declared process") else p for p in check.get("problems", [])]
    return {**check, "problems": problems}


_ENDS = {("start", "start"): 0, ("end", "start"): 1, ("end", "end"): 2}
# YATP names each link's key value; the evidence is the rule, once.
_KEY_VALUE = re.compile(r"\bunique key\.([\w.-]+)=\S+")


def enrichment_links(enrichment: dict, ids: list) -> dict | None:
    """An enrichment's links between processes as span indices into ``ids`` (the kept spans' event ids): one caller per span.

    A start-to-start link is a call and the work it caused, end-to-start a
    hand-off, end-to-end the work a wait ended (the wait is then the caller).
    Links inside one log are sequence, not calls, and are left out; requests
    win over hand-offs over waits. A link to a span not kept is dropped.
    """
    log = lambda event: event.rpartition(":")[0]
    evidence, endpoints, index, caller = [], [], {}, {}
    for link in sorted(enrichment.get("links", []), key=lambda l: _ENDS.get((l["from_endpoint"], l["to_endpoint"]), 3)):
        ends = (link["from_endpoint"], link["to_endpoint"])
        if ends not in _ENDS or log(link["from"]) == log(link["to"]):
            continue
        call, work = (link["to"], link["from"]) if ends == ("end", "end") else (link["from"], link["to"])
        if work in caller or caller.get(call, (None,))[0] == work:
            continue
        text = f"{link['kind']}: " + _KEY_VALUE.sub(r'key.\1', link['evidence'])
        if text not in index:
            index[text] = len(evidence)
            evidence.append(text)
            endpoints.append("-".join(ends))
        caller[work] = (call, index[text])
    position = {value: i for i, value in enumerate(ids) if value is not None}
    found = sorted([position[call], position[work], kind] for work, (call, kind) in caller.items()
                   if call in position and work in position)
    if not found:
        return None
    return {"encoding": "[call span, remote span, evidence]; span indices, evidence index",
            "evidence": evidence, "endpoints": endpoints, "spans": found}


def _anchored_steps(enrichment: dict, records: dict, steps: list[dict], alignment: dict[str, dict], origin_s: float):
    """``(events, placed, [(step, root anchor)])``: each measured step and the step root anchor of its ``event``.

    A step carries ``event``, the YATP event id of the span it was measured
    from (``yatp.links.step_anchors``). When no step carries one (a recipe that
    times steps on its own clock), each step is joined to the root anchor that
    starts inside it, at most one anchor per step.

    ``events`` maps record ids to ``(host, component, record)``; ``placed(ns)``
    puts a time on YATP's reference clock (the enrichment's ``reference`` host,
    the step owner's, on which its breakdowns and phases are given) on the
    timeline's axis (``None`` without a clock for that host).
    """
    events = {record["id"]: (host, component, record)
              for (host, component), rows in records.items() for record in rows if "id" in record}
    roots = {anchor["event"]: anchor for anchor in enrichment.get("anchors", [])
             if not anchor.get("parent") and anchor.get("event") in events}
    # YATP names the reference host as its processes record it (a hostname); the timeline's clocks are by node, and
    # the reference is the step owner's: the node of a step root's event.
    owner = next((events[event][0] for event in roots), None)
    clock = alignment.get(enrichment.get("reference")) or alignment.get(owner)

    def placed(ns):
        return None if clock is None or clock.get("kind") == "unavailable" else round(to_reference(ns / 1e9, clock) - origin_s, 9)

    if any("event" in step for step in steps):
        return events, placed, [(step, roots[step["event"]]) for step in steps if step.get("event") in roots]
    starts = sorted((at, event) for event in roots if (at := placed(events[event][2]["start_ns"])) is not None)
    anchored, cursor = [], 0
    for step in sorted((s for s in steps if "start_s" in s and "end_s" in s), key=lambda s: s["start_s"]):
        while cursor < len(starts) and starts[cursor][0] < step["start_s"]:
            cursor += 1
        if cursor < len(starts) and starts[cursor][0] < step["end_s"]:
            anchored.append((step, roots[starts[cursor][1]]))
            cursor += 1
    return events, placed, anchored


def pack_waterfall(steps: dict[str, list]) -> dict:
    """Breakdown rows ``[start_s, end_s, kind, where, operation, label]`` per step in the stored encoding.

    Each distinct ``[kind, where, operation, label]`` is listed once in
    ``parts``; a step is ``[at_s, rows]``, ``at_s`` its first segment's start
    on the timeline axis and each row ``[start_us, end_us, part]`` in whole
    microseconds from it (``WATERFALL_ENCODING``). A time ``None`` (a host
    without a clock) stays ``None``.
    """
    parts, index, packed = [], {}, {}
    for key, rows in steps.items():
        at = next((row[0] for row in rows if row[0] is not None), None)
        found = []
        for start, end, *part in rows:
            if tuple(part) not in index:
                index[tuple(part)] = len(parts)
                parts.append(part)
            found.append([_micros(start, at), _micros(end, at), index[tuple(part)]])
        packed[key] = [at, found]
    return {"encoding": WATERFALL_ENCODING, "parts": parts, "steps": packed}


def _micros(seconds: float | None, at: float | None) -> int | None:
    return None if seconds is None or at is None else round((seconds - at) * 1e6)


def unpack_waterfall(waterfall: dict) -> dict[str, list]:
    """A stored waterfall's (or chunk's) steps as rows ``[start_s, end_s, kind, where, operation, label]``.

    Timelines linked before the packed encoding stored the rows that way: they
    are returned as they are.
    """
    if "parts" not in waterfall:
        return waterfall.get("steps") or {}
    parts = waterfall["parts"]
    return {key: [[None if start is None else round(at + start / 1e6, 9), None if end is None else round(at + end / 1e6, 9),
                   *parts[part]] for start, end, part in rows]
            for key, (at, rows) in waterfall["steps"].items()}


def stored_waterfall(waterfall: dict | None, read) -> dict[str, list]:
    """Every step's breakdown rows of a timeline's ``waterfall``: inline, or in chunks ``read(artifact)`` returns."""
    if not waterfall:
        return {}
    if "chunks" not in waterfall:
        return unpack_waterfall(waterfall)
    steps = {}
    for chunk in waterfall["chunks"]:
        steps |= unpack_waterfall(read(chunk["artifact"]))
    return steps


def chunk_waterfall(waterfall: dict, size: int = WATERFALL_CHUNK_ROWS) -> tuple[dict, list[dict]]:
    """Split a packed waterfall into an index and chunks of whole steps, in step order, about ``size`` rows each.

    A chunk holds its steps with the ``parts`` and ``encoding`` they need, so
    it reads on its own, and its time range on the timeline axis. The index
    keeps the waterfall's ``source`` and ``encoding``, with ``chunks`` giving
    each chunk's time range, its first and last step and its step count.
    """
    groups, rows = [[]], 0
    for key, step in waterfall["steps"].items():
        if rows >= size:
            groups.append([])
            rows = 0
        groups[-1].append(key)
        rows += len(step[1])
    index = {key: value for key, value in waterfall.items() if key not in ("parts", "steps")}
    index["chunks"], chunks = [], []
    for keys in groups:
        steps = {key: waterfall["steps"][key] for key in keys}
        used = sorted({part for _, found in steps.values() for _, _, part in found})
        local = {part: i for i, part in enumerate(used)}
        steps = {key: [at, [[start, end, local[part]] for start, end, part in found]] for key, (at, found) in steps.items()}
        starts = [at for at, _ in steps.values() if at is not None]
        ends = [at + end / 1e6 for at, found in steps.values() for _, end, _ in found if at is not None and end is not None]
        chunk = {"schema_version": 1, "encoding": waterfall["encoding"], "parts": [waterfall["parts"][part] for part in used],
                 "steps": steps, "start_s": min(starts, default=None),
                 "end_s": round(max(ends), 9) if ends else None}
        chunks.append(chunk)
        index["chunks"].append({"start_s": chunk["start_s"], "end_s": chunk["end_s"], "first_step": keys[0],
                                "last_step": keys[-1], "steps": len(keys)})
    return index, chunks


def enrichment_waterfall(enrichment: dict, events: dict, placed, anchored: list, packed: bool = False) -> dict | None:
    """Each step's YATP breakdown as the timeline's waterfall, packed (``pack_waterfall``).

    A step's rows are ``[start_s, end_s, kind, where, operation, label]``:
    segments tile the step on the reference clock; YATP names their kind
    (``local``, ``remote``, ``wait`` or ``gap``) and operation.
    """
    segments = {b["anchor"]: b["segments"] for b in enrichment.get("breakdowns", [])}
    found = {}
    for step, anchor in anchored:
        if anchor["id"] not in segments:
            continue
        rows = []
        for segment in segments[anchor["id"]]:
            named = events.get(segment.get("event"))
            where, operation = "", ""
            if named:
                where, operation = f"{named[0]} · {named[1]}", named[2]["name"]
            elif segment["kind"] == "wait":
                operation = segment["label"]
            rows.append([placed(segment["start_ns"]), placed(segment["end_ns"]), segment["kind"], where,
                         operation, segment["label"]])
        found[str(step["index"])] = rows
    if not found:
        return None
    # Packed (``pack_waterfall``) only for a run that asked for it (``large_runs``): older readers take the rows.
    return {"source": "yatp-enrichment-v1 breakdowns of each step's root anchor",
            **(pack_waterfall(found) if packed else {"steps": found})}


def _phase_number(name: str, fallback: int) -> int:
    end = len(name)
    start = end
    while start and name[start - 1].isdecimal():
        start -= 1
    return int(name[start:]) if start < end else fallback


def _phase_segment(segment: dict, placed) -> list:
    if segment["role"] in ("dispatch", "ack"):
        kind = segment["role"]
    elif segment["kind"] == "remote":
        kind = "peer"
    else:
        kind = "own"
    return [placed(segment["start_ns"]), placed(segment["end_ns"]), kind, segment["label"]]


def _phase_row(phase: dict, number: int, events: dict, placed) -> dict:
    branches, latest, possible = [], None, []
    for branch in phase["branches"]:
        if branch["start_ns"] is None or branch["event"] not in events:
            continue
        _, region, event = events[branch["event"]]
        branches.append({"region": region, "host": branch["host"], "start_s": placed(branch["start_ns"]),
                         "end_s": placed(branch["end_ns"]),
                         "duration_s": round((event["end_ns"] - event["start_ns"]) / 1e9, 9),
                         "uncertainty_s": branch["uncertainty_ns"] / 1e9, "operation": event["name"]})
        if branch["latest"]:
            latest = region
        if branch["possibly_latest"]:
            possible.append(region)
    return {"phase": _phase_number(phase["name"], number), "start_s": placed(phase["start_ns"]),
            "end_s": placed(phase["end_ns"]), "branches": branches, "latest": latest,
            "possible_latest": possible, "chain": [_phase_segment(segment, placed) for segment in phase["segments"]]}


def enrichment_phases(enrichment: dict, events: dict, placed, anchored: list) -> dict | None:
    """Each step's barrier phases (step -> phase -> branches) as the timeline's phase view, from YATP's ``phases``.

    A phase lists every branch on an aligned host (its component as
    ``region``, its span's name as ``operation``), YATP's latest branch and
    those possibly latest within clock uncertainty, and its ``chain``: YATP's
    breakdown segments inside the phase as ``[start_s, end_s, kind, label]``,
    kind ``dispatch`` or ``ack`` (waits before and after the branch), ``peer``
    (remote work) or ``own``.
    """
    by_step: dict[str, list] = {}
    for phase in enrichment.get("phases", []):
        by_step.setdefault(phase["step"], []).append(phase)
    found = {}
    for step, root in anchored:
        rows = [_phase_row(phase, number, events, placed) for number, phase in enumerate(by_step.get(root["id"], []), 1)]
        if rows:
            found[str(step["index"])] = {"tick": int(step.get("tick", step["index"])), "phases": rows}
    if not found:
        return None
    return {"source": "yatp-enrichment-v1 barrier anchors and step breakdowns",
            "latest_rule": "the branch whose wait ended last on the phase owner's clock (yatp links)", "steps": found}


def capture_check(check: dict) -> dict:
    """YATP's verdict on a capture as the timeline shows it: whether it passed, its problems and each rule's links."""
    return {"passed": check["passed"], "problems": list(check["problems"]),
            "links": {"rule_links": check["links"], "rules": check["rules"]},
            **{key: check[key] for key in ("steps", "barrier_phases", "breakdowns") if key in check}}


def _add_breakdowns(lanes: dict, enrichment: dict, records: dict, telemetry: dict, alignment: dict, packed: bool) -> None:
    steps = telemetry.get("steps", [])
    events, placed, anchored = _anchored_steps(enrichment, records, steps, alignment, telemetry["window"]["start_s"])
    for key, value in (("waterfall", enrichment_waterfall(enrichment, events, placed, anchored, packed)),
                       ("phases", enrichment_phases(enrichment, events, placed, anchored))):
        if not value:
            continue
        if not any("event" in step for step in steps):
            value["source"] += ", joined to the measured steps by start time (the steps carry no YATP event)"
        lanes[key] = value


def _add_declared(lanes: dict, declared: dict[str, dict]) -> None:
    lanes["declared"] = declared_labels(declared)
    derived = set(lanes["declared"]["derived_keys"])
    if lanes.get("links"):
        lanes["links"]["evidence"] = [
            text + DERIVED_EVIDENCE if (key := re.search(r"key\.([\w.-]+)\Z", text)) and key[1] in derived else text
            for text in lanes["links"]["evidence"]]


def _add_capture_enrichment(lanes: dict, enrichment: dict, check: dict, records: dict, telemetry: dict,
                            alignment: dict, warnings: list[str], declared: dict[str, dict] | None = None,
                            packed: bool = False) -> None:
    if lanes.get("links"):  # Breakdowns follow recorded keys: without links there are none to show.
        _add_breakdowns(lanes, enrichment, records, telemetry, alignment, packed)
    lanes["capture_check"] = capture_check(check)
    # Which YATP linked the run: a relink with another (or locally changed) YATP may break the steps down differently.
    lanes["linker"] = yatp_linker()
    if declared:
        _add_declared(lanes, declared)
    if not check["passed"]:
        warnings.append("YATP capture check failed: " + "; ".join(check["problems"]))
    # YATP passes a rule that links some keys; the others (a call cut off, a key not recorded) are links missing.
    for rule in check["rules"]:
        if rule["unmatched"] or rule["missing_key"]:
            warnings.append(f"YATP rule {rule['rule']} left {rule['unmatched']} key values unmatched and "
                            f"{rule['missing_key']} spans without a single key: those links are missing.")


def span_document(root: Path, placement: dict[str, list[str]], telemetry: dict, clock_evidence: dict, *,
                  prefix: str, repetition: int, write_chunk, extra: dict[tuple[str, str], list[dict]] | None = None,
                  asynchronous: list[tuple[str, str]] = (), linked: tuple[dict, dict] | None = None,
                  declared: dict[str, dict] | None = None, large_runs: bool = False) -> tuple[dict | None, list[str]]:
    """One repetition's span document as a live run records it, and its warnings.

    ``large_runs`` (opt-in, for readers of the packed encoding) stores the
    waterfall packed (``pack_waterfall``) and, beyond ``INLINE_WATERFALL_ROWS``
    rows, in chunks; without it the waterfall is rows, as before.

    Records (up to ``MAX_CHUNKED_SPANS`` per component), lanes, the cut warning
    and, beyond ``INLINE_SPANS``, chunks: each is handed to
    ``write_chunk(filename, content)``, which stores it and returns its path
    relative to the report directory. ``linked`` is YATP's ``(enrichment,
    check)`` (``link_capture``) for records carrying their event ids: it adds
    the ``links``, ``waterfall``, ``phases`` and ``capture_check``; a
    waterfall beyond ``INLINE_WATERFALL_ROWS`` rows goes to chunks the same
    way (``<prefix>-waterfall-<repetition>-<n>.json``). ``declared`` is what
    the recipe declared for logs without records or keys (``capture.declared``
    of ``read_capture``): recorded as the document's ``declared``
    (``declared_labels``), and the evidence of each link joined by a derived
    key says so. Shared by ``record_spans`` and the relink tool, so a rebuilt
    timeline matches a live one. Without YATP installed there are no lanes,
    only a warning.
    """
    if not yatp_available():
        return None, [YATP_MISSING]
    alignment = {host["id"]: host["alignment"] for host in telemetry["hosts"]}
    window = telemetry["window"]
    limit, part = span_settings(window["end_s"] - window["start_s"])
    start, end = (window["start_s"] + part[0], window["start_s"] + part[1]) if part else (window["start_s"], window["end_s"])
    records = component_records(root, placement, alignment=alignment, start_s=start, end_s=end, extra=extra, limit=limit)
    warnings = _record_warnings(records, alignment, clock_evidence)
    enrichment, check = linked or (None, None)
    lanes = span_lanes(root, placement, alignment, start, end, records=records, asynchronous=asynchronous,
                       max_spans=limit, enrichment=enrichment, origin_s=window["start_s"])
    if not lanes:
        return lanes, warnings
    if part:
        lanes["window_s"] = [round(part[0], 6), round(part[1], 6)]
        warnings.append(f"Spans are recorded for {part[0]:.1f}–{part[1]:.1f} s of the measured window only ({SPAN_WINDOW_ENV}).")
    if linked:
        _add_capture_enrichment(lanes, enrichment, check, records, telemetry, alignment, warnings, declared, large_runs)
    if "cut_at_s" in lanes:
        hidden = lanes["truncated"] - sum(records.dropped.values())
        warnings.append(f"{hidden} spans after {lanes['cut_at_s']:.1f} s of the measured window are not shown "
                        f"(at most {limit} spans are kept; {SPAN_LIMIT_ENV} raises the limit and {SPAN_WINDOW_ENV} "
                        "picks the part of the run they come from, e.g. middle:30).")
    if len(lanes["spans"]) > INLINE_SPANS:
        # Too many for one timeline: chunk artifacts the dashboard loads per step range.
        lanes, chunks = chunk_spans(lanes, [step["start_s"] for step in telemetry.get("steps", []) if "start_s" in step], CHUNK_SPANS)
        _write_chunks(lanes["chunks"], chunks, f"{prefix}-spans-{repetition}", write_chunk)
    if large_runs and sum(len(step[1]) for step in lanes.get("waterfall", {}).get("steps", {}).values()) > INLINE_WATERFALL_ROWS:
        # A breakdown per step of a long run: chunk artifacts the dashboard loads for the steps it shows.
        lanes["waterfall"], chunks = chunk_waterfall(lanes["waterfall"])
        _write_chunks(lanes["waterfall"]["chunks"], chunks, f"{prefix}-waterfall-{repetition}", write_chunk)
    return lanes, warnings


def _record_warnings(records: Records, alignment: dict[str, dict], clock_evidence: dict) -> list[str]:
    """Spans dropped beyond the per-component limit, each clock model's warning and loose clock preflights."""
    warnings = [f"{host}/{component}: {count} spans beyond the per-component limit are not shown."
                for (host, component), count in records.dropped.items()]
    for host, model in alignment.items():
        if model.get("warning"):
            warnings.append(f"{host}: {model['warning']}")
    for host, check in clock_evidence.get("clock_preflight", {}).get("hosts", {}).items():
        if check.get("loose") and alignment.get(host, {}).get("basis") != SAME_KERNEL:  # One kernel: one clock, exact.
            warnings.append(f"{host}: clock round trip {check['round_trip_ms']:.1f} ms before the run; "
                            "its spans are placed only to about half of that.")
    return warnings


def _write_chunks(entries: list[dict], chunks: list[dict], stem: str, write_chunk) -> None:
    """Each chunk handed to ``write_chunk`` as ``<stem>-<n>.json``, its index entry naming the artifact."""
    for number, (entry, chunk) in enumerate(zip(entries, chunks), start=1):
        entry["artifact"] = write_chunk(f"{stem}-{number}.json", json.dumps(chunk, allow_nan=False))


def record_spans(recorder, prefix: str, repetition: int, root: Path, placement: dict[str, list[str]],
                 telemetry: dict, clock_evidence: dict, *, extra: dict[tuple[str, str], list[dict]] | None = None,
                 asynchronous: list[tuple[str, str]] = (), linked: tuple[dict, dict] | None = None,
                 declared: dict[str, dict] | None = None, large_runs: bool = False) -> tuple[dict | None, list[str]]:
    """Span lanes and their warnings for one repetition, chunks registered as artifacts (see ``span_document``).

    ``telemetry`` is the recipe's reduced telemetry (its ``hosts`` carry each
    clock model, its ``window`` the measured interval); ``clock_evidence`` is
    the attempt's own clock telemetry (``clock_preflight``).
    """
    def write_chunk(filename: str, content: str) -> str:
        recorder.record_artifact(filename.removesuffix(".json"), filename=filename, content=content, mime_type="application/json")
        return (recorder.artifact_dir / filename).relative_to(recorder.report_dir).as_posix()

    return span_document(root, placement, telemetry, clock_evidence, prefix=prefix, repetition=repetition,
                         write_chunk=write_chunk, extra=extra, asynchronous=asynchronous, linked=linked,
                         declared=declared, large_runs=large_runs)
