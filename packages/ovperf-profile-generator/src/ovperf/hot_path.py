# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a static per-frame hot-path view from an Nsight Systems report."""

from __future__ import annotations
from types import SimpleNamespace

import argparse
import bisect
import hashlib
import html
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from collections import defaultdict
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Iterable

from .profile_common import (
    _ByteCache,
    DEFAULT_MAX_MEMORY_BYTES,
    DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_MAX_SECONDS,
    DEFAULT_MAX_TEMP_BYTES,
    GENERATOR_VERSION,
    _bundle_lock,
    _clean_interrupted_output,
    _process_tree_rss,
    _safe_process_selector,
    _terminate_process_tree,
    _validate_boundary_selector as _validate_boundary_request,
    analysis_request,
    _capture_progress_path,
)


_UNKNOWN_MODULE = '[Unknown module]'
_UNKNOWN_LEAF = '[Unknown leaf]'
_SQL_AND = ' AND '
_SQL_GLOBAL_TID = '"globalTid"'
_SQL_START_BEFORE = '"start"<?'
_TOTAL_SUFFIX = '.total'
_ITERATION_SUFFIX = '.iteration'
_WINDOW_END = 'window end'
_WINDOW_START = 'window start'
_VIEWER_SCRIPT = 'hot-path.js'
_VIEWER_STYLE = 'hot-path.css'
_COMPLETE_FILE = 'complete.json'

SCHEMA = "ovperf-hot-path-v1"
BUNDLE_SCHEMA = "ovperf-hot-path-v2"
WINDOW_INDEX_SCHEMA = "ovperf-hot-path-window-index-v2"
WINDOW_PAGE_SCHEMA = "ovperf-hot-path-window-page-v2"
WINDOW_IDENTITY_SCHEMA = "ovperf-hot-path-window-identities-v2"
_GLOBAL_ID_SHIFT = 24
_GLOBAL_ID_BUCKET = 1 << _GLOBAL_ID_SHIFT
_NVTX_START_END_RANGE = 59
_NVTX_PUSH_POP_RANGE = 60
_NVTX_DOMAIN_CREATE = 75
_MAX_SUPPORT_NS = 1_000_000
_DEFAULT_MAX_WINDOWS = 2_000
_MAX_DIAGNOSTICS = 10_000
_WINDOW_PART_MAX_BYTES = 8 * 1024 * 1024
_WINDOW_INDEX_MAX_BYTES = 8 * 1024 * 1024
_ZONE_BATCH_MAX_WINDOWS = 64
_WINDOW_CALLBACK = "globalThis.OVPERF_HOT_PATH_WINDOW"
_WINDOW_PART_CALLBACK = "globalThis.OVPERF_HOT_PATH_WINDOW_PART"
_WINDOW_INDEX_CALLBACK = "globalThis.OVPERF_HOT_PATH_INDEX"
_WINDOW_PAGE_CALLBACK = "globalThis.OVPERF_HOT_PATH_PAGE"
_WINDOW_IDENTITY_CALLBACK = "globalThis.OVPERF_HOT_PATH_IDENTITIES"
_WINDOW_TIME_BUCKETS = 32
_WINDOW_OVERVIEW_BINS = 64
_QUOTED_HOST_PATH = re.compile(
    r"(?P<quote>['\"])(?:file:(?://[^/\s'\"]*)?/|[A-Za-z]:[\\/]|[\\/])"
    r".*?(?P=quote)",
    re.IGNORECASE | re.DOTALL,
)
_HOST_PATH = re.compile(
    r"(?P<web>https?://[^\s'\"\r\n]+)|"
    r"(?P<path>(?<![\w./\\])(?:file:(?://[^/\s'\"]*)?/|[A-Za-z]:[\\/]|[\\/])"
    r"(?=\S)[^\r\n]*?"
    r"(?=$|[\r\n]|[.!?](?=\s|$)|[,;](?=\s|$)|[\)\]\}](?=$|[\s,;.!?])))",
    re.IGNORECASE,
)
# User information ends at the last "@" before the path, query, fragment,
# whitespace or a double quote; none of those can appear in it unencoded.
_URL_CREDENTIALS = re.compile(r"(?P<scheme>https?://)[^/?#\s\"]*@", re.IGNORECASE)
_URL_QUERY = re.compile(r"(?P<head>https?://[^?#\s\"]*[?#])(?P<rest>[^\s\"]*)", re.IGNORECASE)
_URL_TRAILING = "'.,;:!?)]}"
_JOINT_CONTROL_MARKER = re.compile(
    r"ovphysx\.joint_control\.(?:ovstage|direct)\."
    r"(?:tiles1x1000|tiles300x1000)\.r[1-3]\.(?:warmup|measured)\."
    r"i(?:0|[1-9][0-9]*)\.(?P<kind>iteration|total)"
)


class HotPathError(RuntimeError):
    """A report cannot be converted into a trustworthy hot-path bundle."""


def _check_window_limit(count: int, max_windows: int) -> None:
    if count > max_windows:
        raise HotPathError(
            f"window limit exceeded (more than {max_windows}); "
            "narrow the scope or raise --max-windows"
        )


def _integer(value: Any, *, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise HotPathError(f"invalid {name}: {value!r}") from exc


def _validate_boundary_selector(
    start_ns: int | None,
    end_ns: int | None,
    boundary_domain: str | None,
    boundary_range: str | None,
) -> None:
    try:
        _validate_boundary_request(
            start_ns, end_ns, boundary_domain, boundary_range
        )
    except ValueError as exc:
        raise HotPathError(str(exc)) from exc


def _event_times(event: dict[str, Any]) -> tuple[int, int]:
    return (
        _integer(event.get("start", event.get("start_ns")), name="event start"),
        _integer(event.get("end", event.get("end_ns")), name="event end"),
    )


def _sample_time(sample: dict[str, Any]) -> int:
    return _integer(
        sample.get("timestamp", sample.get("timestamp_ns")),
        name="sample timestamp",
    )


def _source_order(value: Any) -> tuple[int, int | str]:
    text = str(value)
    try:
        return (0, int(text))
    except ValueError:
        return (1, text)


def _clean_module(value: str | None) -> str | None:
    if value and value.startswith("<local-path:") and value.endswith(">"):
        return value[12:-1]
    return value


def _module_basename(value: str | None) -> str:
    if not value or value in {"[Unknown]", "Unknown"}:
        return _UNKNOWN_MODULE
    return re.split(r"[/\\]+", value.rstrip("/\\"))[-1] or _UNKNOWN_MODULE


def _redact_url_query(match: re.Match) -> str:
    rest = match.group("rest")
    secret = rest.rstrip(_URL_TRAILING)
    if not secret:
        return match.group(0)
    return match.group("head") + "<redacted>" + rest[len(secret):]


def _redact_urls(text: str) -> str:
    """Hide web URLs' credentials, queries and fragments, which can carry secrets.

    This does not depend on where a URL token ends: user information may hold
    an apostrophe, and a query or fragment runs to the next whitespace or
    double quote, keeping a closing quote or sentence punctuation.
    """
    text = _URL_CREDENTIALS.sub(r"\g<scheme><credentials>@", text)
    return _URL_QUERY.sub(_redact_url_query, text)


def _hide_local_paths(text: str) -> str:
    """Replace host paths with placeholders; web URLs are left as they are."""
    text = _QUOTED_HOST_PATH.sub(
        lambda match: f'{match.group("quote")}<local-path>{match.group("quote")}',
        text,
    )
    return _HOST_PATH.sub(
        lambda match: match.group(0) if match.group("web") else "<local-path>",
        text,
    )


def _safe_diagnostic_text(value: Any) -> str:
    return _hide_local_paths(_redact_urls(str(value)))


def format_stack_frame(frame: dict[str, Any]) -> str:
    """Return the stable, human-readable label for a sampled stack frame."""

    symbol = frame.get("symbol")
    if frame.get("language") == "python":
        return f"{symbol or '[Unknown Python function]'} · {frame.get('file') or '[Unknown file]'}"
    if frame.get("special") and symbol:
        return str(symbol)
    if symbol and symbol != "?" and not frame.get("unresolved"):
        return str(symbol)
    ip = str(frame.get("ip") or "0x0")
    return f"{_module_basename(_clean_module(frame.get('module')))} · {ip}"


def _summarize_stack(frames, functions, modules):
    seen_functions: set[str] = set()
    seen_modules: set[str] = set()
    for frame in frames:
        identity = str(frame.get("identity") or format_stack_frame(frame))
        if identity not in seen_functions:
            row = functions.setdefault(
                identity,
                {
                    "identity": identity,
                    "label": frame.get("label") or format_stack_frame(frame),
                    "symbol": frame.get("symbol"),
                    "module": frame.get("module"),
                    "module_identity": frame.get("module_identity")
                    or frame.get("module"),
                    "ip": frame.get("ip"),
                    "inclusive": 0,
                    "self": 0,
                },
            )
            row["inclusive"] += 1
            seen_functions.add(identity)

        module_identity = str(
            frame.get("module_identity") or frame.get("module") or "[unknown]"
        )
        if module_identity not in seen_modules:
            row = modules.setdefault(
                module_identity,
                {
                    "identity": module_identity,
                    "label": _module_basename(_clean_module(frame.get("module"))),
                    "inclusive": 0,
                    "self": 0,
                },
            )
            row["inclusive"] += 1
            seen_modules.add(module_identity)

    leaf = frames[-1]
    leaf_identity = str(leaf.get("identity") or format_stack_frame(leaf))
    functions[leaf_identity]["self"] += 1
    module_identity = str(
        leaf.get("module_identity") or leaf.get("module") or "[unknown]"
    )
    modules[module_identity]["self"] += 1


def summarize_samples(samples: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Summarize periodic execution samples without changing their denominator."""

    samples = list(samples)
    functions: dict[str, dict[str, Any]] = {}
    modules: dict[str, dict[str, Any]] = {}
    unknown = 0
    for sample in samples:
        frames = sample.get("frames") or []
        if not frames:
            unknown += 1
            continue

        _summarize_stack(frames, functions, modules)

    if unknown:
        functions[_UNKNOWN_LEAF] = {
            "identity": _UNKNOWN_LEAF,
            "label": _UNKNOWN_LEAF,
            "symbol": None,
            "module": None,
            "module_identity": None,
            "ip": None,
            "inclusive": unknown,
            "self": unknown,
        }
        modules[_UNKNOWN_MODULE] = {
            "identity": _UNKNOWN_MODULE,
            "label": _UNKNOWN_MODULE,
            "inclusive": unknown,
            "self": unknown,
        }

    def ordered(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(
            rows,
            key=lambda row: (-row["inclusive"], str(row["label"]), row["identity"]),
        )

    return {
        "eligible_samples": len(samples),
        "unknown_leaf_samples": unknown,
        "functions": ordered(functions.values()),
        "modules": ordered(modules.values()),
    }


def _sample_frame_bands(frames, sample, global_tid, kind, left, right):
    prefix: list[str] = []
    prefix_complete = True
    for depth, frame in enumerate(frames):
        prefix.append(str(frame.get("identity") or format_stack_frame(frame)))
        prefix_complete = prefix_complete and bool(frame.get("complete", True))
        band = {
            "start_ns": left,
            "end_ns": right,
            "depth": depth,
            "global_tid": global_tid,
            "kind": kind,
            "prefix": list(prefix),
            "prefix_complete": prefix_complete,
            "frame": frame,
            "sample_ids": [str(sample.get("id", sample.get("source_id", "")))],
        }
        yield band


def _thread_support_bands(thread_samples, global_tid, kind, start_ns, end_ns):
    for index, sample in enumerate(thread_samples):
        frames = sample.get("frames") or []
        if not frames:
            continue
        timestamp = _sample_time(sample)
        previous = (
            _sample_time(thread_samples[index - 1]) if index else None
        )
        following = (
            _sample_time(thread_samples[index + 1])
            if index + 1 < len(thread_samples)
            else None
        )
        left = max(
            start_ns,
            timestamp - _MAX_SUPPORT_NS,
            (previous + timestamp) // 2 if previous is not None else start_ns,
        )
        right = min(
            end_ns,
            timestamp + _MAX_SUPPORT_NS,
            (timestamp + following) // 2 if following is not None else end_ns,
        )
        if left >= right:
            continue
        yield from _sample_frame_bands(frames, sample, global_tid, kind, left, right)


def _merge_support_bands(raw_bands):
    merged: list[dict[str, Any]] = []
    for band in sorted(
        raw_bands,
        key=lambda row: (
            row["global_tid"],
            row["kind"],
            row["depth"],
            row["start_ns"],
            row["end_ns"],
        ),
    ):
        previous = merged[-1] if merged else None
        if (
            previous
            and band["prefix_complete"]
            and previous["prefix_complete"]
            and previous["end_ns"] == band["start_ns"]
            and previous["depth"] == band["depth"]
            and previous["global_tid"] == band["global_tid"]
            and previous["kind"] == band["kind"]
            and previous["prefix"] == band["prefix"]
        ):
            previous["end_ns"] = band["end_ns"]
            previous["sample_ids"].extend(band["sample_ids"])
        else:
            merged.append(band)
    return merged


def sample_support_bands(
    samples: Iterable[dict[str, Any]], start_ns: int, end_ns: int
) -> list[dict[str, Any]]:
    """Create capped midpoint support cells without bridging sampling gaps."""

    if start_ns >= end_ns:
        return []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        timestamp = _sample_time(sample)
        if start_ns <= timestamp < end_ns:
            grouped[(str(sample.get("global_tid", "")), sample.get("kind", "periodic-cpu"))].append(sample)

    raw_bands: list[dict[str, Any]] = []
    for (global_tid, kind), thread_samples in sorted(grouped.items()):
        thread_samples.sort(key=lambda row: (_sample_time(row), str(row.get("id", ""))))
        raw_bands.extend(_thread_support_bands(thread_samples, global_tid, kind, start_ns, end_ns))

    return _merge_support_bands(raw_bands)


def _interval_union(intervals: Iterable[tuple[int, int]]) -> int:
    merged: list[list[int]] = []
    for start, end in sorted(intervals):
        if start >= end:
            continue
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return sum(end - start for start, end in merged)


def _clipped_ranges(events, start_ns, end_ns):
    analyzed: list[dict[str, Any]] = []
    for source in events:
        start, end = _event_times(source)
        clipped_start, clipped_end = max(start, start_ns), min(end, end_ns)
        if clipped_start >= clipped_end:
            continue
        event = dict(source)
        event["start"] = clipped_start
        event["end"] = clipped_end
        event.setdefault("original_start_ns", str(start))
        event.setdefault("original_end_ns", str(end))
        event["start_ns"] = str(clipped_start)
        event["end_ns"] = str(clipped_end)
        event["clipped"] = clipped_start != start or clipped_end != end
        event["inclusive_ns"] = clipped_end - clipped_start
        analyzed.append(event)
    return analyzed


def _set_range_self_times(analyzed, children):
    for event in analyzed:
        immediate = children.get(str(event["id"]), [])
        if (
            event.get("nesting") in {"ambiguous", "async", "unknown"}
            or event.get("self_uncertain")
            or any(
                child.get("nesting") in {"ambiguous", "async", "unknown"}
                for child in immediate
            )
        ):
            event["self_ns"] = None
            continue
        intervals = [
            (child["start"], child["end"])
            for child in immediate
            if child.get("nesting") not in {"ambiguous", "async", "unknown"}
        ]
        event["self_ns"] = max(0, event["inclusive_ns"] - _interval_union(intervals))


def _range_hot_branch(current, children, rank):
    hot_path = [str(current["id"])]
    while True:
        valid_children = [
            child
            for child in children.get(str(current["id"]), [])
            if child.get("nesting") not in {"ambiguous", "async", "unknown"}
        ]
        if not valid_children:
            break
        largest = min(valid_children, key=rank)
        residual = current.get("self_ns")
        if residual is not None and residual >= largest["inclusive_ns"]:
            hot_path.append(f"unattributed:{current['id']}")
            break
        current = largest
        hot_path.append(str(current["id"]))
    return hot_path


def _range_rank(event: dict[str, Any]) -> tuple[Any, ...]:
    return (
        -event["inclusive_ns"],
        event["start"],
        _source_order(event.get("source_id", event["id"])),
        str(event["id"]),
    )

def _valid_ranges(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row.get("nesting") not in {"ambiguous", "async", "unknown"}
    ]

def _root_ranges(analyzed, by_id):
    return _valid_ranges(
        event for event in analyzed
        if event.get("parent_id") is None or str(event.get("parent_id")) not in by_id
    )


def analyze_ranges(
    events: Iterable[dict[str, Any]],
    start_ns: int,
    end_ns: int,
    *,
    boundary_id: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Clip nested ranges, compute self time, and select the recorded hot branch."""

    analyzed = _clipped_ranges(events, start_ns, end_ns)

    by_id = {str(event["id"]): event for event in analyzed}
    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in analyzed:
        parent_id = event.get("parent_id")
        if parent_id is not None and str(parent_id) in by_id:
            children[str(parent_id)].append(event)

    _set_range_self_times(analyzed, children)

    boundary = by_id.get(str(boundary_id)) if boundary_id is not None else None
    if boundary_id is None:
        candidates = _root_ranges(analyzed, by_id)
        residual: int | None = None
    elif boundary is not None:
        candidates = _valid_ranges(children.get(str(boundary["id"]), []))
        residual = boundary.get("self_ns")
        if residual is None:
            return analyzed, [f"unattributed:{boundary_id}"]
    else:
        candidates = _root_ranges(analyzed, by_id)
        residual = (end_ns - start_ns) - _interval_union(
            (event["start"], event["end"]) for event in candidates
        )

    if not candidates:
        return analyzed, ([f"unattributed:{boundary_id}"] if boundary_id else [])
    current = min(candidates, key=_range_rank)
    if residual is not None and residual >= current["inclusive_ns"]:
        return analyzed, [f"unattributed:{boundary_id}"]
    hot_path = _range_hot_branch(current, children, _range_rank)
    return analyzed, hot_path


def _table_map(db: sqlite3.Connection) -> dict[str, str]:
    return {
        str(row[0]).lower(): str(row[0])
        for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }


def _columns(db: sqlite3.Connection, table: str) -> set[str]:
    escaped = table.replace('"', '""')
    return {str(row[1]) for row in db.execute(f'PRAGMA table_info("{escaped}")')}


def _global_pid(global_tid: int | None) -> int | None:
    if global_tid is None:
        return None
    return global_tid - global_tid % _GLOBAL_ID_BUCKET


def _selected_processes(
    db: sqlite3.Connection, tables: dict[str, str], process: str | int | None
) -> tuple[list[dict[str, str]], set[int] | None]:
    table = tables.get("processes")
    rows: list[dict[str, str]] = []
    raw_names: dict[str, str] = {}
    if table and {"globalPid", "pid", "name"} <= _columns(db, table):
        escaped = table.replace('"', '""')
        for global_pid, pid, name in db.execute(
            f'SELECT globalPid, pid, name FROM "{escaped}"'
        ):
            global_pid_text = str(global_pid)
            raw_name = str(name or "")
            raw_names[global_pid_text] = raw_name
            rows.append(
                {
                    "global_pid": global_pid_text,
                    "pid": str(pid),
                    "name": _module_basename(raw_name) if raw_name else "",
                }
            )
    if process is None:
        return rows, None
    needle = str(process)
    matches = {
        int(row["global_pid"])
        for row in rows
        if needle in {row["global_pid"], row["pid"], row["name"]}
    } or {
        int(row["global_pid"])
        for row in rows
        if needle in raw_names[row["global_pid"]]
    }
    if not matches:
        raise HotPathError(f"process not found: {_safe_process_selector(process)}")
    if len(matches) > 1:
        raise HotPathError(
            "process selector is ambiguous: "
            f"{_safe_process_selector(process)}; use an exact PID or global PID"
        )
    return rows, matches


def _metadata(db: sqlite3.Connection, tables: dict[str, str], name: str) -> dict[str, str]:
    table = tables.get(name.lower())
    if not table or not {"name", "value"} <= _columns(db, table):
        return {}
    escaped = table.replace('"', '""')
    return {
        str(key): str(value)
        for key, value in db.execute(f'SELECT name, value FROM "{escaped}"')
    }


def _safe_capture_metadata(metadata: dict[str, str]) -> dict[str, str]:
    sensitive = (
        "ARGUMENT",
        "USER_NAME",
        "WORKING_DIR",
        "ENVIRONMENT",
        "PASSWORD",
        "TOKEN",
        "SECRET",
        "CREDENTIAL",
    )
    safe: dict[str, str] = {}
    for key, value in metadata.items():
        normalized_key = key.upper()
        if any(marker in normalized_key for marker in sensitive):
            continue
        safe[key] = (
            _module_basename(value)
            if normalized_key.endswith(":COMMAND")
            else value
        )
    return safe


def _capture_bounds(
    db: sqlite3.Connection, tables: dict[str, str]
) -> dict[str, str] | None:
    bounds: list[int] = []
    nvtx = tables.get("nvtx_events")
    if nvtx and {"start", "end", "eventType"} <= _columns(db, nvtx):
        escaped = nvtx.replace('"', '""')
        lower, upper = db.execute(
            f'SELECT min(start), max("end") FROM "{escaped}" '
            'WHERE eventType IN (?,?) AND "end">start',
            (_NVTX_START_END_RANGE, _NVTX_PUSH_POP_RANGE),
        ).fetchone()
        if lower is not None and upper is not None:
            bounds.extend([int(lower), int(upper)])
    samples = tables.get("composite_events")
    if samples and "start" in _columns(db, samples):
        escaped = samples.replace('"', '""')
        lower, upper = db.execute(
            f'SELECT min(start), max(start) FROM "{escaped}"'
        ).fetchone()
        if lower is not None and upper is not None:
            bounds.extend([int(lower), int(upper) + 1])
    if not bounds:
        return None
    return {"start_ns": str(min(bounds)), "end_ns": str(max(bounds))}


def _hex_ip(value: Any) -> str:
    if value is None:
        return "0x0"
    number = int(value)
    if number < 0:
        number &= (1 << 64) - 1
    return hex(number)


def _process_clause(column: str, global_pids: set[int] | None) -> tuple[str, list[int]]:
    if global_pids is None:
        return "", []
    values = sorted(global_pids)
    placeholders = ",".join("?" for _ in values)
    return (
        f' AND ({column} - ({column} % ?)) IN ({placeholders})',
        [_GLOBAL_ID_BUCKET, *values],
    )


def _has_periodic_samples(
    db: sqlite3.Connection, tables: dict[str, str]
) -> bool:
    table = tables.get("composite_events")
    if not table or "cpuCycles" not in _columns(db, table):
        return False
    escaped = table.replace('"', '""')
    return db.execute(
        f'SELECT 1 FROM "{escaped}" WHERE cpuCycles=1 LIMIT 1'
    ).fetchone() is not None


def _thread_names(
    db: sqlite3.Connection, tables: dict[str, str]
) -> dict[int, str]:
    thread_table = tables.get("threadnames")
    string_table = tables.get("stringids")
    if not thread_table or not string_table:
        return {}
    if not {"globalTid", "nameId"} <= _columns(db, thread_table):
        return {}
    if not {"id", "value"} <= _columns(db, string_table):
        return {}
    escaped_threads = thread_table.replace('"', '""')
    escaped_strings = string_table.replace('"', '""')
    names: dict[int, str] = {}
    for global_tid, value in db.execute(
        f'SELECT threads.globalTid, strings.value FROM "{escaped_threads}" AS threads '
        f'JOIN "{escaped_strings}" AS strings ON strings.id=threads.nameId '
        "ORDER BY threads.rowid DESC"
    ):
        if global_tid is not None and value:
            names.setdefault(int(global_tid), str(value))
    return names


def _native_sample_frame(db, row, unwind_methods, source_attribution):
    sample_id, symbol_text, module_text, unresolved, special, ip, unwind_method, depth = row
    sample_id = int(sample_id)
    symbol = str(symbol_text) if symbol_text is not None else None
    raw_module = str(module_text) if module_text is not None else None
    module = _clean_module(raw_module)
    unresolved_bool = bool(unresolved)
    special_bool = bool(special)
    ip_text = _hex_ip(ip)
    if special_bool:
        identity = f"special:{symbol or ip_text}"
    elif symbol and symbol != "?" and not unresolved_bool:
        identity = f"symbol:{raw_module or ''}\0{symbol}"
    else:
        identity = f"ip:{raw_module or ''}\0{ip_text}"
    frame = {
        "identity": identity,
        "symbol": symbol,
        "module": module,
        "module_identity": raw_module,
        "ip": ip_text,
        "unresolved": unresolved_bool,
        "special": special_bool,
        "complete": not special_bool,
        "unwind_method_id": str(unwind_method)
        if unwind_method is not None
        else None,
        "unwind_method": unwind_methods.get(int(unwind_method))
        if unwind_method is not None
        else None,
    }
    if source_attribution is not None:
        source_attribution.attach(db, sample_id, depth, frame)
    frame["label"] = format_stack_frame(frame)
    return sample_id, frame


def _native_unwind_methods(db, tables):
    unwind_methods: dict[int, str] = {}
    unwind_table = tables.get("enum_stack_unwind_method")
    if unwind_table and {"id", "name"} <= _columns(db, unwind_table):
        escaped_unwind = unwind_table.replace('"', '""')
        unwind_columns = _columns(db, unwind_table)
        label_column = '"label"' if "label" in unwind_columns else "NULL"
        unwind_methods = {
            int(method_id): str(label or name)
            for method_id, name, label in db.execute(
                f'SELECT id, name, {label_column} FROM "{escaped_unwind}"'
            )
        }
    return unwind_methods


def _callchain_source_columns(db, tables):
    string_table = tables.get("stringids")
    has_strings = bool(
        string_table and {"id", "value"} <= _columns(db, string_table)
    )
    if has_strings:
        escaped_strings = str(string_table).replace('"', '""')
        string_joins = (
            f' LEFT JOIN "{escaped_strings}" AS symbol_strings '
            "ON symbol_strings.id=callchain.symbol"
            f' LEFT JOIN "{escaped_strings}" AS module_strings '
            "ON module_strings.id=callchain.module"
        )
        symbol_expression = "symbol_strings.value"
        module_expression = "module_strings.value"
    else:
        string_joins = ""
        symbol_expression = "NULL"
        module_expression = "NULL"
    return string_joins, symbol_expression, module_expression


def _native_sample_frames(db, tables, wanted, source_attribution):
    callchain_table = tables.get("sampling_callchains")
    frames: dict[int, list[dict[str, Any]]] = defaultdict(list)
    columns = _columns(db, callchain_table) if callchain_table else set()
    if callchain_table and wanted and {"id", "symbol", "module", "stackDepth"} <= columns:
        unwind_methods = _native_unwind_methods(db, tables)
        escaped = callchain_table.replace('"', '""')
        optional = {
            name: (
                f'callchain."{name}"'
                if name in columns
                else f'NULL AS "{name}"'
            )
            for name in ("unresolved", "specialEntry", "originalIP", "unwindMethod")
        }
        string_joins, symbol_expression, module_expression = _callchain_source_columns(db, tables)
        selected = sorted(wanted)
        for offset in range(0, len(selected), 500):
            chunk = selected[offset : offset + 500]
            placeholders = ",".join("?" for _ in chunk)
            query = (
                f'SELECT callchain.id, {symbol_expression}, {module_expression}, '
                f'{optional["unresolved"]}, '
                f'{optional["specialEntry"]}, {optional["originalIP"]}, '
                f'{optional["unwindMethod"]}, callchain.stackDepth '
                f'FROM "{escaped}" AS callchain{string_joins} '
                f'WHERE callchain.id IN ({placeholders}) '
                "ORDER BY callchain.id, callchain.stackDepth DESC"
            )
            for (
                sample_id,
                symbol_text,
                module_text,
                unresolved,
                special,
                ip,
                unwind_method,
                depth,
            ) in db.execute(query, chunk):
                sample_id, frame = _native_sample_frame(
                    db, (sample_id, symbol_text, module_text, unresolved, special, ip, unwind_method, depth),
                    unwind_methods, source_attribution)
                frames[sample_id].append(frame)

    return frames


def _load_samples(
    db: sqlite3.Connection,
    tables: dict[str, str],
    selected_global_pids: set[int] | None,
    start_ns: int | None,
    end_ns: int | None,
    max_samples: int,
    thread_names: dict[int, str],
    source_attribution=None,
) -> tuple[list[dict[str, Any]], int]:
    event_table = tables.get("composite_events")
    if not event_table:
        return [], 0
    required = {"id", "start", "globalTid", "cpuCycles"}
    if not required <= _columns(db, event_table):
        return [], 0
    escaped = event_table.replace('"', '""')
    clauses: list[str] = []
    params: list[int] = []
    if start_ns is not None:
        clauses.append("start>=?")
        params.append(start_ns)
    if end_ns is not None:
        clauses.append("start<?")
        params.append(end_ns)
    process_sql, process_params = _process_clause("globalTid", selected_global_pids)
    scope_sql = (_SQL_AND + _SQL_AND.join(clauses)) if clauses else ""
    scope_sql += process_sql
    params.extend(process_params)
    scheduling_excluded = int(
        db.execute(
            f'SELECT count(*) FROM "{escaped}" WHERE cpuCycles!=1{scope_sql}',
            params,
        ).fetchone()[0]
    )
    periodic = [
        (int(sample_id), int(timestamp), int(global_tid) if global_tid is not None else None)
        for sample_id, timestamp, global_tid in db.execute(
            f'SELECT id, start, globalTid FROM "{escaped}" '
            f'WHERE cpuCycles=1{scope_sql} ORDER BY start, id LIMIT ?',
            [*params, max_samples + 1],
        )
    ]
    if len(periodic) > max_samples:
        raise HotPathError(
            f"sample limit exceeded (more than {max_samples}); narrow the scope or raise --max-samples"
        )

    frames = _native_sample_frames(db, tables, {sample_id for sample_id, _, _ in periodic}, source_attribution)

    samples = [
        {
            "id": f"sample:{sample_id}",
            "source_id": str(sample_id),
            "timestamp": timestamp,
            "timestamp_ns": str(timestamp),
            "global_tid": str(global_tid) if global_tid is not None else None,
            "thread_name": thread_names.get(global_tid),
            "kind": "periodic-cpu",
            "frames": frames.get(sample_id, []),
        }
        for sample_id, timestamp, global_tid in periodic
    ]
    return samples, scheduling_excluded


def _python_frame(source_frame, frame_cache, text):
    if not isinstance(source_frame, dict):
        raise ValueError("invalid Python frame")
    function_id, file_id = source_frame.get("Function"), source_frame.get("File")
    function_id = function_id if type(function_id) is int else None
    file_id = file_id if type(file_id) is int else None
    line = source_frame.get("Line")
    line = line if type(line) is int and line > 0 else None
    key = (function_id, file_id, line)
    cached = frame_cache.get(key)
    if cached is None:
        symbol, file = text(function_id), text(file_id)
        frame = {
            "identity": f"python:{file or ''}\0{symbol or ''}",
            "language": "python", "symbol": symbol, "file": file, "line": line,
            "module": file, "unresolved": symbol is None,
            "complete": symbol is not None and file is not None and line is not None,
        }
        frame["label"] = format_stack_frame(frame)
        width = len(json.dumps(frame, ensure_ascii=False).encode("utf-8"))
        frame_cache.put(key, (frame, width), size=width*4+512)
    else:
        frame, width = cached
    return frame, width


def _python_stack(raw, frame_cache, text):
    if raw and len(raw) > 4 * 1024**2:
        raise HotPathError("single Python sample stack record limit exceeded (4 MiB payload)")
    frames, problem = [], None
    try:
        payload = json.loads(raw or "{}")["Python Periodic Sampling"]
        source_frames = payload["Frames"]
        if not isinstance(source_frames, list):
            raise ValueError("invalid frame list")
        if payload.get("Frames count") != len(source_frames):
            problem = "Incomplete Python stack: recorded frame count differs from the available frames."
        frame_bytes = 0
        for source_frame in reversed(source_frames):
            frame, width = _python_frame(source_frame, frame_cache, text)
            # Each sample owns its frame; incomplete-stack annotations cannot
            # modify a later sample that reuses the same source frame.
            frame = dict(frame)
            frame_bytes += width
            if frame_bytes > 4 * 1024**2:
                raise HotPathError("single Python sample stack record limit exceeded (4 MiB decoded frames)")
            frames.append(frame)
        if problem and frames:
            frames[0]["complete"] = False
    except (ValueError, KeyError, TypeError):
        frames = []
        problem = "Python payload missing or unsupported; re-export with --include-json=true using a supported Nsight release."
    return frames, problem


def _python_sample_text(db, strings, identity):
    if type(identity) is not int or strings is None:
        return None
    row = db.execute(f'SELECT value FROM {strings} WHERE id=?', (identity,)).fetchone()
    return html.unescape(str(row[0])) if row and row[0] is not None else None


def _python_sample_domains(db, quoted, columns, text):
    domain_text = "textId" if "textId" in columns else "NULL"
    domains = {(_global_pid(int(tid)), domain)
               for tid, domain, label, label_id in db.execute(
                   f'SELECT globalTid,domainId,text,{domain_text} FROM {quoted} WHERE eventType=75')
               if tid is not None and (label or text(label_id)) == 'Python Periodic Sampling'}
    return domains


def _python_sample_query(quoted, columns, clauses, process_sql):
    payload_column = "jsonText" if "jsonText" in columns else "NULL"
    payload_id = "jsonTextId" if "jsonTextId" in columns else "NULL"
    query = (f'SELECT eventId,start,globalTid,domainId,{payload_column},{payload_id} FROM {quoted} '
             f'WHERE {_SQL_AND.join(clauses)}{process_sql} ORDER BY start,eventId')
    return query


def _iter_python_samples(
    db: sqlite3.Connection, tables: dict[str, str], selected_global_pids: set[int] | None,
    start_ns: int | None, end_ns: int | None, thread_names: dict[int, str],
) -> Iterable[dict[str, Any]]:
    """2026.5 Python sampling: NVTX payload JSON, frames ordered leaf first.

    Domain IDs are process-local. Only the profiler's sampling domain qualifies;
    native CPython symbols and unrelated NVTX payloads are never Python samples.
    """
    table = tables.get("nvtx_events")
    if not table:
        return
    columns = _columns(db, table)
    if not {"eventId", "start", "globalTid", "domainId", "eventType", "text"} <= columns:
        return
    quoted = '"' + table.replace('"', '""') + '"'
    strings = tables.get("stringids")
    strings = '"' + strings.replace('"', '""') + '"' if strings else None

    @lru_cache(maxsize=8192)
    def text(identity: Any) -> str | None:
        return _python_sample_text(db, strings, identity)

    domains = _python_sample_domains(db, quoted, columns, text)
    if not domains:
        return
    frame_cache = _ByteCache()
    clauses, params = ["eventType=34"], []
    for value, operator in ((start_ns, ">="), (end_ns, "<")):
        if value is not None:
            clauses.append(f"start{operator}?")
            params.append(value)
    process_sql, process_params = _process_clause("globalTid", selected_global_pids)
    query = _python_sample_query(quoted, columns, clauses, process_sql)
    for sid, timestamp, tid, domain, raw, raw_id in db.execute(query, [*params, *process_params]):
        if tid is None or (_global_pid(int(tid)), domain) not in domains:
            continue
        frames, problem = _python_stack(raw or text(raw_id), frame_cache, text)
        yield {
            "id": f"python-sample:{sid}", "source_id": f"python-sample:{sid}",
            "source_event_id": str(sid), "source_table": table,
            "timestamp": int(timestamp), "timestamp_ns": str(timestamp),
            "global_tid": str(tid), "thread_name": thread_names.get(tid),
            "kind": "periodic-python", "frames": frames,
            **({"stack_diagnostic": problem} if problem else {}),
        }


def _sample_source_counts(
    samples: Iterable[dict[str, Any]],
    counts: dict[str, dict[str, int]] | None = None,
) -> dict[str, dict[str, int]]:
    if counts is None:
        counts = {kind: {"eligible_samples": 0, "missing_stacks": 0, "unresolved_stacks": 0}
                  for kind in ("periodic-cpu", "periodic-python")}
    for sample in samples:
        source = counts[sample.get("kind", "periodic-cpu")]
        source["eligible_samples"] += 1
        frames = sample.get("frames") or []
        source["missing_stacks"] += not frames
        source["unresolved_stacks"] += not frames or any(
            frame.get("unresolved") or not frame.get("complete", True) for frame in frames
        )
    return counts


def _discard_crossing_ranges(active, event, by_id):
    while active and active[-1]["end"] < event["end"]:
        crossing = active[-1]
        crossing["nesting"] = event["nesting"] = "ambiguous"
        if crossing.get("parent_id"):
            parent = by_id.get(crossing["parent_id"])
            if parent is not None:
                parent["self_uncertain"] = True
        active.pop()


def _infer_track_nesting(track):
    track.sort(key=lambda row: (row["start"], -row["end"], _source_order(row["source_id"])))
    by_id = {row["id"]: row for row in track}
    active: list[dict[str, Any]] = []
    for event in track:
        while active and active[-1]["end"] <= event["start"]:
            active.pop()
        _discard_crossing_ranges(active, event, by_id)
        if active:
            parent = active[-1]
            if (parent["start"], parent["end"]) == (
                event["start"],
                event["end"],
            ):
                parent["nesting"] = event["nesting"] = "ambiguous"
                parent["self_uncertain"] = True
            else:
                event["parent_id"] = parent["id"]
        active.append(event)


def _infer_nesting(events: list[dict[str, Any]]) -> None:
    tracks: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        if event["nesting"] in {"recorded", "inferred"}:
            tracks[(event["global_tid"], event["domain_identity"])].append(event)

    for track in tracks.values():
        _infer_track_nesting(track)


def _present_process_allowed(global_tid: Any, *, selected_global_pids) -> bool:
    return selected_global_pids is None or _global_pid(
        int(global_tid) if global_tid is not None else None
    ) in selected_global_pids


def _present_group_key(global_tid, stream):
    return (str(global_tid) if global_tid is not None else "",
            str(stream) if stream is not None else "thread-default")


def _append_present_intervals(source: str, rows: Iterable[tuple[Any, Any, Any]], prefix: str, *, selected_global_pids, frames) -> None:
    grouped: dict[tuple[str, str], list[int]] = defaultdict(list)
    for timestamp, global_tid, stream in rows:
        if _present_process_allowed(global_tid, selected_global_pids=selected_global_pids):
            grouped[_present_group_key(global_tid, stream)].append(int(timestamp))
    for (global_tid, stream), timestamps in sorted(grouped.items()):
        for left, right in zip(timestamps, timestamps[1:], strict=False):
            if left >= right:
                continue
            frames.append(
                {
                    "id": f"{prefix}:{global_tid}:{stream}:{left}",
                    "start": left,
                    "end": right,
                    "global_tid": global_tid or None,
                    "presentation_stream": stream,
                    "source": source,
                }
            )


class _PresentRows(SimpleNamespace):

    def read(self, table: str, columns: set[str], stream_name: str, predicates: list[str], params: list[Any]) -> list[tuple[Any, Any, Any]]:
        escaped = table.replace('"', '""')
        tid_column = _SQL_GLOBAL_TID if 'globalTid' in columns else 'NULL'
        scoped_predicates = list(predicates)
        scoped_params = list(params)
        if self.start_ns is not None:
            scoped_predicates.append('"start">=?')
            scoped_params.append(self.start_ns)
        if self.end_ns is not None:
            scoped_predicates.append(_SQL_START_BEFORE)
            scoped_params.append(self.end_ns)
        if 'globalTid' in columns:
            (process_sql, process_params) = _process_clause(_SQL_GLOBAL_TID, self.selected_global_pids)
            if process_sql:
                scoped_predicates.append(process_sql.removeprefix(_SQL_AND))
                scoped_params.extend(process_params)
        where = _SQL_AND.join((f'({predicate})' for predicate in scoped_predicates))
        rows = list(self.db.execute(f'SELECT "start", {tid_column}, "{stream_name}" FROM "{escaped}" WHERE {where} ORDER BY "start" LIMIT ?', [*scoped_params, self.row_limit + 1]))
        if len(rows) > self.row_limit:
            raise HotPathError(f'present event limit exceeded (more than {self.row_limit}); narrow the scope or raise --max-windows')
        return rows


def _append_etw_present_frames(db, tables, frames, selected_global_pids, start_ns, end_ns, row_limit):
    table = tables.get('etw_events_deprecated_table')
    if table:
        columns = _columns(db, table)
        if {'start', 'taskName'} <= columns:
            stream_name = next((name for name in ('swapChain', 'swapchain', 'swapChainAddress', 'presentId', 'context') if name in columns), None)
            if stream_name:
                string_table = tables.get('stringids')
                if string_table and {'id', 'value'} <= _columns(db, string_table):
                    escaped_strings = string_table.replace('"', '""')
                    predicate = f'CAST("taskName" AS TEXT)=? OR "taskName" IN (SELECT id FROM "{escaped_strings}" WHERE value=?)'
                    params: list[Any] = ['Present', 'Present']
                else:
                    predicate = 'CAST("taskName" AS TEXT)=?'
                    params = ['Present']
                rows = _PresentRows(start_ns=start_ns, end_ns=end_ns, selected_global_pids=selected_global_pids, db=db, row_limit=row_limit).read(table, columns, stream_name, [predicate], params)
                _append_present_intervals(table, rows, 'present-etw', selected_global_pids=selected_global_pids, frames=frames)



def _append_wddm_present_frames(db, tables, frames, selected_global_pids, start_ns, end_ns, row_limit):
    table = tables.get('wddm_queue_packet_start_events')
    if table and {'start', 'globalTid', 'present'} <= _columns(db, table):
        columns = _columns(db, table)
        stream_name = next((name for name in ('swapChain', 'swapchain', 'swapChainAddress', 'presentId', 'context', 'queue') if name in columns), None)
        if stream_name:
            _append_present_intervals(table, _PresentRows(start_ns=start_ns, end_ns=end_ns, selected_global_pids=selected_global_pids, db=db, row_limit=row_limit).read(table, columns, stream_name, ['"present"=1'], []), 'present-wddm', selected_global_pids=selected_global_pids, frames=frames)


def _load_present_frames(
    db: sqlite3.Connection,
    tables: dict[str, str],
    selected_global_pids: set[int] | None,
    start_ns: int | None,
    end_ns: int | None,
    max_windows: int,
) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    row_limit = max_windows * 2 + 2

    _append_etw_present_frames(db, tables, frames, selected_global_pids, start_ns, end_ns, row_limit)

    if not frames:
        _append_wddm_present_frames(db, tables, frames, selected_global_pids, start_ns, end_ns, row_limit)

    return [
        frame
        for frame in frames
        if (start_ns is None or frame["end"] > start_ns)
        and (end_ns is None or frame["start"] < end_ns)
    ]


def _cohort_for(event: dict[str, Any], events: list[dict[str, Any]]) -> tuple[str, bool]:
    cohorts = ("setup", "binding", "warmup", "measured", "teardown")
    enclosing = []
    for candidate in events:
        label = candidate["label"].lower()
        cohort = next(
            (name for name in cohorts if label == name or label.endswith(f".{name}")),
            None,
        )
        if (
            cohort
            and candidate.get("global_tid") == event.get("global_tid")
            and candidate.get("domain_identity") == event.get("domain_identity")
            and candidate["start"] <= event["start"]
            and candidate["end"] >= event["end"]
        ):
            enclosing.append((candidate["end"] - candidate["start"], cohort))
    if enclosing:
        return min(enclosing)[1], False
    return "unclassified", True


def _window_group_id(window: dict[str, Any], *, source_identity) -> str:
    identity = {
        "capture": source_identity,
        "invocation": window.get("invocation"),
        "test": window.get("test"),
        "workload": window.get("workload"),
        "worker": window.get("worker"),
        "process": window.get("process"),
        "global_tid": window.get("global_tid"),
        "domain": window.get("domain"),
        "domain_identity": window.get("domain_identity"),
        "presentation_stream": window.get("presentation_stream"),
        "kind": window.get("kind"),
        "mode": window.get("mode"),
        "boundary_identity": window.get("boundary_identity"),
        "cache_pass": window.get("cache_pass"),
        "cohort": window.get("cohort"),
        "cohort_inferred": bool(window.get("cohort_inferred")),
    }
    encoded = json.dumps(
        identity, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return f"group:{hashlib.sha256(encoded).hexdigest()}"


def _window_process_id(global_tid: Any) -> str | None:
    return (
        str(_global_pid(int(global_tid)))
        if global_tid not in (None, "")
        else None
    )


def _enclosing_window_event(event: dict[str, Any], predicate: Any, *, events) -> dict[str, Any] | None:
    candidates = [
        candidate
        for candidate in events
        if candidate["id"] != event["id"]
        and candidate.get("global_tid") == event.get("global_tid")
        and candidate["start"] <= event["start"]
        and candidate["end"] >= event["end"]
        and predicate(candidate)
    ]
    return min(candidates, key=lambda row: (row["end"] - row["start"], row["id"])) if candidates else None


def _render_window_context(event: dict[str, Any], *, events, context) -> tuple[str | None, str | None, str]:
    worker_range = _enclosing_window_event(
        event,
        lambda candidate: re.match(r"^worker\[([^]]+)\](?:\s|$)", candidate["label"], re.IGNORECASE),
     events=events)
    worker = None
    ownership = "unknown"
    if worker_range is not None:
        match = re.match(r"^worker\[([^]]+)\]", worker_range["label"], re.IGNORECASE)
        worker = match.group(1).lower() if match else None
        ownership = "worker-range"
    elif context["worker"] is not None:
        worker = context["worker"]
        ownership = "source-context"
    pass_range = _enclosing_window_event(
        event,
        lambda candidate: candidate["label"].lower() in {"cold_pass", "warm_pass"},
     events=events)
    cache_pass = pass_range["label"].lower().removesuffix("_pass") if pass_range else None
    if cache_pass is None and worker in {"cold", "warm"}:
        cache_pass = worker
    if cache_pass is None:
        cache_pass = context["cache_pass"]
    return worker, cache_pass, ownership






def _contains_joint_total(iteration: dict[str, Any], total: dict[str, Any]) -> bool:
    return (
        iteration.get("global_tid") == total.get("global_tid")
        and iteration.get("domain_identity") == total.get("domain_identity")
        and iteration["label"].removesuffix(_ITERATION_SUFFIX)
        == total["label"].removesuffix(_TOTAL_SUFFIX)
        and iteration["start"] <= total["start"]
        and iteration["end"] >= total["end"]
    )


class _WindowDiscovery(SimpleNamespace):

    def _process_time_windows(self, span, *, label: str, source: str, warnings: list[str], explicit: bool, processes: Iterable[str | None] | None=None, boundary_rule: str) -> list[dict[str, Any]]:
        (lower, upper) = span
        selected_processes = list(processes) if processes is not None else sorted(self.evidence_processes) or [None]
        _check_window_limit(len(selected_processes), self.max_windows)
        windows: list[dict[str, Any]] = []
        for selected_process in selected_processes:
            bounds = self.process_bounds.get(selected_process or '')
            if explicit or not bounds:
                (window_start, window_end) = (lower, upper)
            else:
                (window_start, window_end) = (min(bounds), max(bounds))
            if window_start >= window_end:
                continue
            window = {'id': self._next_id(), 'label': label + (f' · process {selected_process}' if len(selected_processes) > 1 and selected_process is not None else ''), 'kind': 'interval', 'mode': 'time-window', 'cohort': 'unclassified', 'cohort_inferred': True, 'start_ns': str(window_start), 'end_ns': str(window_end), 'process': selected_process, 'global_tid': None, 'boundary_source': source, 'boundary_identity': boundary_rule, 'boundary_rule': boundary_rule, 'warnings': list(warnings), 'subwindows': []}
            windows.append(self._normalize(window, occurrence_id=f"interval:{selected_process or 'unknown'}:{window_start}:{window_end}"))
        return windows

    def _recorded_window(self, event: dict[str, Any], mode: str, *, kind: str, boundary_rule: str, overrides: dict[str, Any] | None=None) -> dict[str, Any]:
        (cohort, inferred) = _cohort_for(event, self.events)
        boundary_label = event['label']
        if boundary_rule == 'joint-control-marker':
            boundary_label = re.sub('\\.i(?:0|[1-9](?a:\\d)*)\\.(?=iteration$|total$)', '.i*.', boundary_label)
        window = {'id': self._next_id(), 'label': event['label'], 'kind': kind, 'mode': mode, 'cohort': cohort, 'cohort_inferred': inferred, 'start_ns': str(event['start']), 'end_ns': str(event['end']), 'process': _window_process_id(event.get('global_tid')), 'global_tid': event.get('global_tid'), 'domain': event.get('domain'), 'domain_identity': event.get('domain_identity'), 'boundary_source': event['id'], 'boundary_identity': f"nvtx:{event.get('domain_identity')}:{boundary_label}", 'boundary_rule': boundary_rule, 'warnings': [], 'subwindows': []}
        return self._normalize(window, occurrence_id=event['id'], overrides=overrides)

    def _normalize(self, window: dict[str, Any], *, occurrence_id: str, overrides: dict[str, Any] | None=None) -> dict[str, Any]:
        normalized = dict(window)
        normalized.update(self.context)
        if overrides:
            normalized.update(overrides)
        normalized.setdefault('cache_pass', self.context['cache_pass'])
        normalized.setdefault('ownership_source', 'source-context' if any((normalized.get(name) for name in ('invocation', 'test', 'workload', 'worker'))) else 'unknown')
        normalized['occurrence_id'] = occurrence_id
        normalized['group_id'] = _window_group_id(normalized, source_identity=self.source_identity)
        return normalized

    def _next_id(self) -> str:
        self.sequence += 1
        return f'window-{self.sequence}'

    def _delmia_marker(self, event: dict[str, Any], suffix: str) -> bool:
        label = event['label'].lower()
        return label.startswith('ovphysx.delmia.') and label.endswith(suffix)

    def _joint_control_marker(self, event: dict[str, Any], kind: str) -> bool:
        match = _JOINT_CONTROL_MARKER.fullmatch(event['label'])
        return match is not None and match.group('kind') == kind

    def _unique(self, field: str) -> str | None:
        values = {str(item[field]) for item in self.references if item.get(field) is not None}
        return next(iter(values)) if len(values) == 1 else None

    def _render_context_fields(self):
        for self.field in ('render_first_firing_step_index', 'render_warmup_frames'):
            self.value = self.source_context.get(self.field)
            if isinstance(self.value, int) and (not isinstance(self.value, bool)) and (self.value >= 0):
                self.context[self.field] = self.value

    def _context_aliases(self):
        self.aliases = {'invocation': ('invocation', 'invocation_id'), 'test': ('test', 'test_id', 'nodeid'), 'workload': ('workload', 'workload_id'), 'worker': ('worker', 'worker_id', 'worker_run_name'), 'cache_pass': ('cache_pass',)}
        for (self.field, self.names) in self.aliases.items():
            self.value = next((self.source_context[name] for name in self.names if self.source_context.get(name) is not None), None)
            self.context[self.field] = str(self.value) if self.value is not None else None

    def _source_context(self):
        self.context = {'invocation': None, 'test': None, 'workload': None, 'worker': None, 'cache_pass': None, 'render_first_firing_step_index': None, 'render_warmup_frames': None}
        if isinstance(self.source_context, dict):
            self._context_aliases()
            self.references = [item for item in self.source_context.get('references') or [] if isinstance(item, dict)]
            self.context['test'] = self.context['test'] or self._unique('nodeid')
            self.context['worker'] = self.context['worker'] or self._unique('worker_run_name')
            self.context['invocation'] = self.context['invocation'] or self.context['worker']
            if self.context['cache_pass'] is None:
                self.passes = {str(item['artifact_name']).removeprefix('nsys-report-') for item in self.references if item.get('artifact_name') in {'nsys-report-cold', 'nsys-report-warm'}}
                self.context['cache_pass'] = next(iter(self.passes)) if len(self.passes) == 1 else None
            self._render_context_fields()

    def _process_bounds(self):
        self.evidence_processes = {value for value in (*(_window_process_id(event.get('global_tid')) for event in self.events), *(_window_process_id(sample.get('global_tid')) for sample in self.samples), *(_window_process_id(frame.get('global_tid')) for frame in self.present_frames)) if value is not None}
        self.process_bounds: dict[str, list[int]] = defaultdict(list)
        for self.item in [*self.events, *self.present_frames]:
            self.process = _window_process_id(self.item.get('global_tid'))
            if self.process is not None:
                self.interval = (int(self.item['start']), int(self.item['end']))
                self.process_bounds[self.process].extend(self.interval)
        for self.sample in self.samples:
            self.process = _window_process_id(self.sample.get('global_tid'))
            if self.process is not None:
                self.timestamp = _sample_time(self.sample)
                self.process_bounds[self.process].extend([self.timestamp, self.timestamp + 1])

    def _process_evidence_intervals(self):
        self.evidence = [(int(event['start']), int(event['end'])) for event in self.events if _window_process_id(event.get('global_tid')) == self.selected_process and str(event['id']) not in self.boundary_context]
        self.sample_times = sorted((_sample_time(sample) for sample in self.samples if _window_process_id(sample.get('global_tid')) == self.selected_process))
        for (self.gap_start, self.gap_end) in self.gaps:
            self.first = bisect.bisect_left(self.sample_times, self.gap_start)
            self.stop = bisect.bisect_left(self.sample_times, self.gap_end)
            if self.first < self.stop:
                self.evidence.append((self.sample_times[self.first], self.sample_times[self.stop - 1] + 1))
        self.uncovered = sorted(((max(gap_start, left), min(gap_end, right)) for (gap_start, gap_end) in self.gaps for (left, right) in self.evidence if max(gap_start, left) < min(gap_end, right)))
        self.fragments: list[tuple[int, int]] = []
        for (self.left, self.right) in self.uncovered:
            if self.fragments and self.left <= self.fragments[-1][1]:
                self.fragments[-1] = (self.fragments[-1][0], max(self.fragments[-1][1], self.right))
            else:
                self.fragments.append((self.left, self.right))
        for (self.gap_start, self.gap_end) in self.fragments:
            self.windows.extend(self._process_time_windows((self.gap_start, self.gap_end), label='Observed process interval', source='observed', warnings=[], explicit=True, processes=[self.selected_process], boundary_rule='process-interval-fallback'))

    def _process_uncovered_gaps(self):
        self.bounds = self.process_bounds[self.selected_process]
        (self.lower, self.upper) = (min(self.bounds), max(self.bounds))
        self.covered = sorted(((int(window['start_ns']), int(window['end_ns'])) for window in self.windows if window.get('process') == self.selected_process))
        self.merged: list[tuple[int, int]] = []
        for (self.left, self.right) in self.covered:
            if self.merged and self.left <= self.merged[-1][1]:
                self.merged[-1] = (self.merged[-1][0], max(self.merged[-1][1], self.right))
            else:
                self.merged.append((self.left, self.right))
        self.gaps: list[tuple[int, int]] = []
        self.cursor = self.lower
        for (self.left, self.right) in self.merged:
            if self.cursor < self.left:
                self.gaps.append((self.cursor, min(self.left, self.upper)))
            self.cursor = max(self.cursor, self.right)
        if self.cursor < self.upper:
            self.gaps.append((self.cursor, self.upper))

    def _observed_intervals(self):
        for self.selected_process in sorted(self.evidence_processes):
            self._process_uncovered_gaps()
            self._process_evidence_intervals()

    def _boundary_context(self):
        self.events_by_id = {str(event['id']): event for event in self.events}
        self.boundary_context: set[str] = set()
        for self.window in self.windows:
            self.source = str(self.window.get('boundary_source') or '')
            while self.source in self.events_by_id and self.source not in self.boundary_context:
                self.boundary_context.add(self.source)
                self.source = str(self.events_by_id[self.source].get('parent_id') or '')

    def _present_windows(self):
        for self.frame in sorted(self.present_frames, key=lambda row: (row['start'], row['end'])):
            self.window = {'id': self._next_id(), 'label': 'Present', 'kind': 'frame', 'mode': 'render-present', 'cohort': 'unclassified', 'cohort_inferred': True, 'start_ns': str(self.frame['start']), 'end_ns': str(self.frame['end']), 'process': _window_process_id(self.frame.get('global_tid')), 'global_tid': self.frame.get('global_tid'), 'boundary_source': self.frame['source'], 'boundary_identity': f"present:{self.frame['source']}:{self.frame.get('presentation_stream')}", 'boundary_rule': 'present-interval', 'presentation_stream': self.frame.get('presentation_stream'), 'warnings': ['Present-to-Present is a CPU presentation interval, not measured GPU execution time.'], 'subwindows': []}
            self.windows.append(self._normalize(self.window, occurrence_id=self.frame['id']))

    def _test_windows(self):
        for self.event in sorted(self.tests, key=lambda row: (row['start'], row['end'])):
            self.windows.append(self._recorded_window(self.event, 'test-range', kind='test', boundary_rule='pytest-nodeid', overrides={'test': self.event['label'], 'ownership_source': 'test-range'}))

    def _render_windows(self):
        for self.event in sorted(self.render, key=lambda row: (row['start'], row['end'])):
            (self.worker, self.cache_pass, self.ownership, self.cohort, self.cohort_inferred) = self.render_attribution[self.event['id']]
            self.windows.append(self._recorded_window(self.event, 'render-nvtx', kind='frame', boundary_rule='render-marker', overrides={'worker': self.worker, 'cache_pass': self.cache_pass, 'ownership_source': self.ownership, 'cohort': self.cohort, 'cohort_inferred': self.cohort_inferred}))

    def _joint_totals(self):
        for self.total in sorted(self.joint_totals, key=lambda row: (row['start'], row['end'])):
            self.contained = any((_contains_joint_total(iteration, self.total) for iteration in self.joint_iterations))
            self.windows.append(self._recorded_window(self.total, 'joint-control-total' if self.contained else 'joint-control-total-fallback', kind='iteration', boundary_rule='joint-control-marker'))

    def _joint_iterations(self):
        for self.iteration in sorted(self.joint_iterations, key=lambda row: (row['start'], row['end'])):
            self.window = self._recorded_window(self.iteration, 'joint-control-iteration', kind='iteration', boundary_rule='joint-control-marker')
            for self.total in self.joint_totals:
                if _contains_joint_total(self.iteration, self.total):
                    self.window['subwindows'].append({'id': f"{self.window['id']}-total-{self.total['source_id']}", 'label': self.total['label'], 'mode': 'joint-control-total', 'start_ns': str(self.total['start']), 'end_ns': str(self.total['end']), 'domain': self.total.get('domain'), 'domain_identity': self.total.get('domain_identity'), 'boundary_source': self.total['id'], 'boundary_rule': 'joint-control-marker'})
            self.windows.append(self.window)

    def _total_windows(self):
        for self.total in sorted(self.totals, key=lambda row: (row['start'], row['end'])):
            self.contained = any((iteration.get('global_tid') == self.total.get('global_tid') and iteration.get('domain_identity') == self.total.get('domain_identity') and (iteration['start'] <= self.total['start']) and (iteration['end'] >= self.total['end']) for iteration in self.iterations))
            self.windows.append(self._recorded_window(self.total, 'delmia-total' if self.contained else 'delmia-total-fallback', kind='iteration', boundary_rule='delmia-total-alternate' if self.contained else 'delmia-total-fallback'))

    def _iteration_windows(self):
        for self.iteration in sorted(self.iterations, key=lambda row: (row['start'], row['end'])):
            self.window = self._recorded_window(self.iteration, 'delmia-iteration', kind='iteration', boundary_rule='delmia-marker')
            for self.total in self.totals:
                if self.iteration.get('global_tid') == self.total.get('global_tid') and self.iteration.get('domain_identity') == self.total.get('domain_identity') and (self.iteration['start'] <= self.total['start']) and (self.iteration['end'] >= self.total['end']):
                    self.window['subwindows'].append({'id': f"{self.window['id']}-total-{self.total['source_id']}", 'label': self.total['label'], 'mode': 'delmia-total', 'start_ns': str(self.total['start']), 'end_ns': str(self.total['end']), 'domain': self.total.get('domain'), 'domain_identity': self.total.get('domain_identity'), 'boundary_source': self.total['id']})
            self.windows.append(self.window)

    def _tag_render_frames(self):
        for (self.index, self.event) in enumerate(self.frames):
            if self.index < self.measured_start:
                continue
            (self.worker, self.cache_pass, self.ownership, self._, self._) = self.render_attribution[self.event['id']]
            self.render_attribution[self.event['id']] = (self.worker, self.cache_pass, self.ownership, 'warmup' if self.index < self.measured_start + self.warmup_frames else 'measured', False)

    def _classify_render_partitions(self):
        if len(self.partitions) == 1:
            [self.frames] = self.partitions.values()
            self.first_firing = self.context['render_first_firing_step_index']
            self.measured_start = self.first_firing if isinstance(self.first_firing, int) else 0
            if self.measured_start + self.warmup_frames <= len(self.frames) and all((self.render_attribution[event['id']][4] for event in self.frames)):
                self._tag_render_frames()

    def _partition_render_frames(self):
        self.partitions: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for self.event in sorted(self.render, key=lambda row: (row['start'], row['end'], row['id'])):
            (self.worker, self.cache_pass, self._, self._, self._) = self.render_attribution[self.event['id']]
            if self.event['label'].lower().split('.')[-1] == 'fps_frame' and self.cache_pass == 'cold':
                self.partitions[_window_process_id(self.event.get('global_tid')), self.event.get('global_tid'), self.event.get('domain_identity'), self.worker, self.cache_pass].append(self.event)

    def _render_context(self):
        self.render_attribution = {event['id']: (*_render_window_context(event, events=self.events, context=self.context), *_cohort_for(event, self.events)) for event in self.render}
        self.warmup_frames = self.context['render_warmup_frames']
        if isinstance(self.warmup_frames, int):
            self._partition_render_frames()
            self._classify_render_partitions()

    def _marker_populations(self):
        self.iterations = [event for event in self.events if self._delmia_marker(event, _ITERATION_SUFFIX) and event.get('nesting') in self.valid_nesting]
        self.totals = [event for event in self.events if self._delmia_marker(event, _TOTAL_SUFFIX) and event.get('nesting') in self.valid_nesting]
        self.joint_iterations = [event for event in self.events if self._joint_control_marker(event, 'iteration') and event.get('nesting') in self.valid_nesting]
        self.joint_totals = [event for event in self.events if self._joint_control_marker(event, 'total') and event.get('nesting') in self.valid_nesting]
        self.render = [event for event in self.events if event['label'].lower().split('.')[-1] in {'first_frame', 'fps_frame'} and event.get('nesting') in self.valid_nesting]
        self.tests = [event for event in self.events if event.get('nesting') in self.valid_nesting and re.search('(?:^|[/\\\\])[^/\\\\]+\\.py::', event['label'])]
        _check_window_limit(len(self.iterations) + len(self.totals) + len(self.joint_iterations) + len(self.joint_totals) + len(self.render) + len(self.tests) + len(self.present_frames), self.max_windows)
        self.windows: list[dict[str, Any]] = []

    def _explicit_ranges(self):
        self.selected = [event for event in self.events if event.get('domain') == self.boundary_domain and event.get('label') == self.boundary_range and (event.get('nesting') in self.valid_nesting)]
        self.windows: list[dict[str, Any]] = []
        for self.event in sorted(self.selected, key=lambda row: (row['start'], row['end'], row['id'])):
            self.label = self.event['label'].lower()
            if self.label.endswith((_ITERATION_SUFFIX, _TOTAL_SUFFIX)):
                self.kind = 'iteration'
            elif self.label.split('.')[-1] in {'first_frame', 'fps_frame'}:
                self.kind = 'frame'
            elif re.search('(?:^|[/\\\\])[^/\\\\]+\\.py::', self.event['label']):
                self.kind = 'test'
            else:
                self.kind = 'interval'
            (self.cohort, self.inferred) = _cohort_for(self.event, self.events)
            self.window = {'id': self._next_id(), 'label': self.event['label'], 'kind': self.kind, 'mode': 'explicit-range', 'cohort': self.cohort, 'cohort_inferred': self.inferred, 'start_ns': str(self.event['start']), 'end_ns': str(self.event['end']), 'process': _window_process_id(self.event.get('global_tid')), 'global_tid': self.event.get('global_tid'), 'domain': self.event.get('domain'), 'domain_identity': self.event.get('domain_identity'), 'boundary_source': self.event['id'], 'boundary_identity': f"nvtx:{self.event.get('domain_identity')}:{self.event['label']}", 'boundary_rule': 'explicit-domain-range', 'warnings': [], 'subwindows': []}
            self.overrides = {'test': self.event['label']} if self.kind == 'test' else None
            self.windows.append(self._normalize(self.window, occurrence_id=self.event['id'], overrides=self.overrides))
        _check_window_limit(len(self.windows), self.max_windows)
        return self.windows

    def _explicit_time(self):
        self.lower = self.start_ns
        if self.lower is None and self.observed_starts:
            self.lower = min(self.observed_starts)
        self.upper = self.end_ns
        if self.upper is None and self.observed_ends:
            self.upper = max(self.observed_ends)
        if self.lower is None or self.upper is None or self.lower >= self.upper:
            raise HotPathError('explicit time window does not contain analyzable evidence')
        return self._process_time_windows((self.lower, self.upper), label='Requested time window (subset)', source='explicit', warnings=['This viewer contains an explicitly requested subset.'], explicit=True, boundary_rule='explicit-time')

    def _observed_bounds(self):
        self.observed_starts = [event['start'] for event in self.events]
        self.observed_ends = [event['end'] for event in self.events]
        self.observed_starts.extend((frame['start'] for frame in self.present_frames))
        self.observed_ends.extend((frame['end'] for frame in self.present_frames))
        self.observed_starts.extend((_sample_time(sample) for sample in self.samples))
        self.observed_ends.extend((_sample_time(sample) + 1 for sample in self.samples))

    def run(self):
        self._source_context()
        self._process_bounds()
        self.sequence = 0
        self._observed_bounds()
        if self.start_ns is not None or self.end_ns is not None:
            return self._explicit_time()
        self.valid_nesting = {'recorded', 'inferred'}
        if self.boundary_domain is not None and self.boundary_range is not None:
            return self._explicit_ranges()
        self._marker_populations()
        self._render_context()
        self._iteration_windows()
        self._total_windows()
        self._joint_iterations()
        self._joint_totals()
        self._render_windows()
        self._test_windows()
        self._present_windows()
        self._boundary_context()
        self._observed_intervals()
        _check_window_limit(len(self.windows), self.max_windows)
        self.windows.sort(key=lambda row: (int(row['start_ns']), int(row['end_ns']), row['id']))
        return self.windows


def _discover_windows(events: list[dict[str, Any]], samples: list[dict[str, Any]], present_frames: list[dict[str, Any]], start_ns: int | None, end_ns: int | None, max_windows: int, *, boundary_domain: str | None=None, boundary_range: str | None=None, source_identity: str='', source_context: dict[str, Any] | None=None) -> list[dict[str, Any]]:
    return _WindowDiscovery(**locals()).run()


class _SQLiteExtractor(SimpleNamespace):

    def _sampling_metadata(self):
        self.period = next((value for (key, value) in self.capture_metadata.items() if key.lower() == 'cpusamplingperiod' or key.lower().endswith(':sampling_period')), None)
        self.unit = next((value for (key, value) in self.capture_metadata.items() if key.lower() == 'cpusamplingperiodunit'), None)
        if self.unit is None and any((key.lower().endswith(':sampling_period') for key in self.capture_metadata)):
            self.unit = 'cycles'
        self.periodic_available = _has_periodic_samples(self.db, self.tables)

    def _result(self):
        self.python_samples = [s for s in self.samples if s['kind'] == 'periodic-python']
        if any((s.get('stack_diagnostic') for s in self.python_samples)):
            self.diagnostics.append({'severity': 2, 'text': 'Python source stacks are unavailable or incomplete in this scope. Capture with --python-sampling=true and export with --include-json=true on a supported Nsight/CPython release; native frames cannot recover Python stacks.'})
        self._sampling_metadata()
        self.scope = {'process': _safe_process_selector(self.process), 'start_ns': str(self.start_ns) if self.start_ns is not None else None, 'end_ns': str(self.end_ns) if self.end_ns is not None else None, 'max_events': self.max_events, 'max_samples': self.max_samples, 'max_windows': self.max_windows}
        if self.boundary_domain is not None:
            self.scope['boundary_domain'] = self.boundary_domain
            self.scope['boundary_range'] = self.boundary_range
        self.data = {'schema': SCHEMA, 'source': self.result_source, 'capabilities': {'nvtx': self.event_table is not None, 'cpu_sampling': self.periodic_available, 'python_sampling': bool(self.python_samples), 'sample_sources': _sample_source_counts(self.samples), 'collector_metrics': self.collector_diagnostics, 'cpu_stacks': bool(self.periodic_available and self.tables.get('sampling_callchains')), 'present': bool(self.present_frames)}, 'diagnostics': self.diagnostics, 'sampling': {'period': self.period, 'unit': self.unit}, 'scope': self.scope, 'processes': self.processes, 'events': self.events, 'samples': self.samples, 'collector_metrics': self.collector_metrics, 'sample_summary': summarize_samples((s for s in self.samples if s['kind'] == 'periodic-cpu')), 'exclusions': {'invalid_nvtx_events': self.invalid, 'incomplete_nvtx_events': self.incomplete, 'scheduling_events': self.scheduling_excluded}}
        if self.source_attribution is not None:
            self.data['source_modules'] = self.source_attribution.source_modules
            self.diagnostics.extend(self.source_attribution.diagnostics)
        self.data['windows'] = _discover_windows(self.events, self.samples, self.present_frames, self.start_ns, self.end_ns, self.max_windows, boundary_domain=self.boundary_domain, boundary_range=self.boundary_range, source_identity=f"{self.source.get('capture') or ''}:{self.source.get('sha256') or ''}", source_context=self.source.get('context') if isinstance(self.source, dict) else None)
        if self.boundary_domain is not None and (not self.data['windows']):
            # Selector names such as USD prim paths are not host paths; only web URLs are redacted.
            self.diagnostics.append({'timestamp_ns': None, 'severity': 2, 'text': _redact_urls(f'explicit boundary selector matched no usable range: domain={self.boundary_domain!r}, range={self.boundary_range!r}')})
        return self.data

    def _diagnostics(self):
        self.diagnostics: list[dict[str, Any]] = []
        self.diagnostic_table = self.tables.get('diagnostic_event')
        if self.diagnostic_table and {'timestamp', 'severity', 'text'} <= _columns(self.db, self.diagnostic_table):
            self.escaped = self.diagnostic_table.replace('"', '""')
            self.diagnostic_rows = list(self.db.execute(f'SELECT timestamp, severity, text FROM "{self.escaped}" ORDER BY timestamp LIMIT ?', (_MAX_DIAGNOSTICS + 1,)))
            if len(self.diagnostic_rows) > _MAX_DIAGNOSTICS:
                raise HotPathError(f'diagnostic limit exceeded (more than {_MAX_DIAGNOSTICS}); capture cannot be represented safely')
            for (self.timestamp, self.severity, self.text) in self.diagnostic_rows:
                self.diagnostics.append({'timestamp_ns': str(self.timestamp), 'severity': int(self.severity), 'text': _safe_diagnostic_text(self.text)})

    def _evidence(self):
        (self.samples, self.scheduling_excluded) = _load_samples(self.db, self.tables, self.selected_global_pids, self.start_ns, self.end_ns, self.max_samples, self.thread_names, self.source_attribution)
        for self.sample in _iter_python_samples(self.db, self.tables, self.selected_global_pids, self.start_ns, self.end_ns, self.thread_names):
            if len(self.samples) >= self.max_samples:
                raise HotPathError(f'sample limit exceeded (more than {self.max_samples}); narrow the scope or raise --max-samples')
            self.samples.append(self.sample)
        from .hot_path_collector import iter_collector
        self.iter_collector = iter_collector
        from .profile_common import collector_readers_ready
        self.collector_readers_ready = collector_readers_ready
        self.collector_diagnostics = {'schema': 'collector-metrics-v1', 'state': 'disabled', 'count': 0, 'rejected': 0, 'reason': 'Collector output is left out of version 2 bundles unless OVPERF_HOT_PATH_COLLECTOR_READERS acknowledges the hosted readers; version 3 bundles include it.'}
        self.collector_diagnostics['extraction_scope'] = {'selected_global_pids': None if self.selected_global_pids is None else [str(pid) for pid in sorted(self.selected_global_pids)], 'start_ns': str(self.start_ns) if self.start_ns is not None else None, 'end_ns': str(self.end_ns) if self.end_ns is not None else None}
        self.collector_metrics = list(self.iter_collector(self.db, self.result_source.get('sha256'), self.collector_diagnostics, selected_global_pids=self.selected_global_pids, start_ns=self.start_ns, end_ns=self.end_ns)) if self.collector_readers_ready() else []
        self.present_frames = _load_present_frames(self.db, self.tables, self.selected_global_pids, self.start_ns, self.end_ns, self.max_windows)

    def _append_nvtx_record(self):
        (self.raw_start, self.raw_end, self.event_type, self.global_tid, self.event_id, self.range_id, self.end_global_tid, self.domain_id, self.text, self.text_value) = self.row
        self.event_type = int(self.event_type)
        (self.start, self.end) = (int(self.raw_start), int(self.raw_end))
        self.global_tid = int(self.global_tid) if self.global_tid is not None else None
        self.source_id = self.event_id if self.event_id is not None else self.row_number
        self.label = self.text or self.text_value
        self.label = str(self.label or '[Unnamed NVTX range]')
        self.domain_identity = str(self.domain_id) if self.domain_id is not None else 'unknown'
        self.asynchronous = self.end_global_tid is not None and self.global_tid is not None and (int(self.end_global_tid) != self.global_tid)
        self.nesting = 'inferred'
        if self.asynchronous:
            self.nesting = 'async'
        elif self.domain_id is None:
            self.nesting = 'unknown'
        self.events.append({'id': f'nvtx:{self.source_id}', 'source_id': str(self.source_id), 'label': self.label, 'domain': self.domains.get(int(self.domain_id)) if self.domain_id is not None else None, 'domain_identity': self.domain_identity, 'global_tid': str(self.global_tid) if self.global_tid is not None else None, 'thread_name': self.thread_names.get(self.global_tid), 'start': self.start, 'end': self.end, 'start_ns': str(self.start), 'end_ns': str(self.end), 'original_start_ns': str(self.start), 'original_end_ns': str(self.end), 'parent_id': None, 'nesting': self.nesting, 'event_type': self.event_type, 'range_id': str(self.range_id) if self.range_id is not None else None, 'end_global_tid': str(self.end_global_tid) if self.end_global_tid is not None else None})

    def _append_nvtx_rows(self):
        for (self.row_number, self.row) in enumerate(self.rows):
            if self.max_events is not None and self.row_number >= self.max_events:
                raise HotPathError(f'event limit exceeded (more than {self.max_events}); narrow the scope or raise --max-events')
            self._append_nvtx_record()

    def _nvtx_range_query(self):
        self.valid_scope: list[str] = []
        self.valid_params: list[int] = [_NVTX_START_END_RANGE, _NVTX_PUSH_POP_RANGE]
        if self.start_ns is not None:
            self.valid_scope.append('"end">?')
            self.valid_params.append(self.start_ns)
        if self.end_ns is not None:
            self.valid_scope.append(_SQL_START_BEFORE)
            self.valid_params.append(self.end_ns)
        self.valid_where = (_SQL_AND + _SQL_AND.join(self.valid_scope) if self.valid_scope else '') + self.process_sql
        self.valid_params.extend(self.process_params)
        self.query = f'''SELECT events.start, events."end", events.eventType, events.globalTid, {self.optional['eventId']}, {self.optional['rangeId']}, {self.optional['endGlobalTid']}, {self.optional['domainId']}, {self.optional['text']}, {self.resolved_text} FROM "{self.escaped}" AS events{self.string_join} WHERE events.eventType IN (?,?) AND events."end" IS NOT NULL AND "end">"start"{self.valid_where} ORDER BY start, {self.order_id} LIMIT ?'''
        self.rows = self.db.execute(self.query, [*self.valid_params, self.event_row_limit])

    def _nvtx_invalid_counts(self):
        (self.process_sql, self.process_params) = _process_clause(_SQL_GLOBAL_TID, self.selected_global_pids)
        self.start_scope: list[str] = []
        self.start_params: list[int] = []
        if self.start_ns is not None:
            self.start_scope.append('"start">=?')
            self.start_params.append(self.start_ns)
        if self.end_ns is not None:
            self.start_scope.append(_SQL_START_BEFORE)
            self.start_params.append(self.end_ns)
        self.invalid_scope = (_SQL_AND + _SQL_AND.join(self.start_scope) if self.start_scope else '') + self.process_sql
        self.base_params = [_NVTX_START_END_RANGE, _NVTX_PUSH_POP_RANGE, *self.start_params, *self.process_params]
        self.incomplete = int(self.db.execute(f'SELECT count(*) FROM "{self.escaped}" WHERE eventType IN (?,?) AND "end" IS NULL{self.invalid_scope}', self.base_params).fetchone()[0])
        self.malformed = int(self.db.execute(f'SELECT count(*) FROM "{self.escaped}" WHERE eventType IN (?,?) AND "end" IS NOT NULL AND "end"<="start"{self.invalid_scope}', self.base_params).fetchone()[0])
        self.invalid = self.incomplete + self.malformed

    def _nvtx_domains(self):
        self.domain_rows = list(self.db.execute(f'''SELECT {self.optional['domainId']}, {self.optional['text']}, {self.resolved_text} FROM "{self.escaped}" AS events{self.string_join} WHERE events.eventType=? ORDER BY {self.order_id} LIMIT ?''', (_NVTX_DOMAIN_CREATE, self.event_row_limit)))
        if self.max_events is not None and len(self.domain_rows) > self.max_events:
            raise HotPathError(f'event limit exceeded (more than {self.max_events}); narrow the scope or raise --max-events')
        for (self.domain_id, self.text, self.text_value) in self.domain_rows:
            if self.domain_id is not None:
                self.label = self.text or self.text_value
                if self.label:
                    self.domains[int(self.domain_id)] = str(self.label)

    def _nvtx_schema(self):
        self.columns = _columns(self.db, self.event_table)
        self.required = {'start', 'end', 'eventType', 'globalTid', 'textId'}
        if not self.required.issubset(self.columns):
            raise HotPathError('unsupported NVTX_EVENTS schema')
        self.escaped = self.event_table.replace('"', '""')
        self.optional = {name: f'events."{name}"' if name in self.columns else f'NULL AS "{name}"' for name in ('eventId', 'rangeId', 'endGlobalTid', 'domainId', 'text')}
        self.string_table = self.tables.get('stringids')
        if self.string_table and {'id', 'value'} <= _columns(self.db, self.string_table):
            self.escaped_strings = self.string_table.replace('"', '""')
            self.string_join = f' LEFT JOIN "{self.escaped_strings}" AS event_strings ON event_strings.id=events.textId'
            self.resolved_text = 'event_strings.value'
        else:
            self.string_join = ''
            self.resolved_text = 'NULL'
        self.order_id = 'events."eventId"' if 'eventId' in self.columns else 'events.rowid'
        self.event_row_limit = self.max_events + 1 if self.max_events is not None else -1

    def _nvtx_events(self):
        self.domains: dict[int, str] = {}
        self.events: list[dict[str, Any]] = []
        self.invalid = 0
        self.incomplete = 0
        self.event_table = self.tables.get('nvtx_events')
        if self.event_table:
            self._nvtx_schema()
            self._nvtx_domains()
            self._nvtx_invalid_counts()
            self._nvtx_range_query()
            self._append_nvtx_rows()
        _infer_nesting(self.events)

    def _metadata(self):
        self.tables = _table_map(self.db)
        self.thread_names = _thread_names(self.db, self.tables)
        (self.processes, self.selected_global_pids) = _selected_processes(self.db, self.tables, self.process)
        self.export_metadata = _metadata(self.db, self.tables, 'meta_data_export')
        self.capture_metadata = _metadata(self.db, self.tables, 'meta_data_capture')
        self.result_source = dict(self.source)
        self.result_source['export_schema'] = self.export_metadata.get('EXPORT_SCHEMA_VERSION')
        self.result_source['export_product'] = self.export_metadata.get('EXPORT_PRODUCT_VERSION')
        self.result_source['capture_settings'] = _safe_capture_metadata(self.capture_metadata)
        self.result_source['capture_bounds'] = _capture_bounds(self.db, self.tables)

    def run(self):
        """Extract lossless hot-path evidence from an ``nsys export`` SQLite file."""
        if self.start_ns is not None:
            self.start_ns = _integer(self.start_ns, name='start')
        if self.end_ns is not None:
            self.end_ns = _integer(self.end_ns, name='end')
        if self.start_ns is not None and self.end_ns is not None and (self.start_ns >= self.end_ns):
            raise HotPathError('start must be less than end')
        _validate_boundary_selector(self.start_ns, self.end_ns, self.boundary_domain, self.boundary_range)
        if self.max_events is not None and self.max_events < 1 or self.max_samples < 1 or self.max_windows < 1:
            raise HotPathError('event, sample, and window limits must be positive')
        self.uri = Path(self.sqlite_path).resolve().as_uri() + '?mode=ro'
        try:
            self.db = sqlite3.connect(self.uri, uri=True)
        except sqlite3.Error as exc:
            raise HotPathError(f'cannot open SQLite export: {exc}') from exc
        try:
            self._metadata()
            self._nvtx_events()
            self._evidence()
            self._diagnostics()
            return self._result()
        except sqlite3.Error as exc:
            raise HotPathError(f'cannot read SQLite export: {exc}') from exc
        finally:
            self.db.close()


def extract_sqlite(sqlite_path: str | os.PathLike[str], *, source: dict[str, Any], process: str | int | None=None, start_ns: int | None=None, end_ns: int | None=None, boundary_domain: str | None=None, boundary_range: str | None=None, max_events: int | None=None, max_samples: int=250000, max_windows: int=_DEFAULT_MAX_WINDOWS, source_attribution=None) -> dict[str, Any]:
    """Extract lossless hot-path evidence from an ``nsys export`` SQLite file."""
    return _SQLiteExtractor(**locals()).run()


def _safe_json(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _jsonp_script(callback: str, value: Any) -> str:
    return f"{callback}({_safe_json(value)});\n"


def _window_group_key(window: dict[str, Any]) -> tuple[Any, ...]:
    """Match the viewer's exact workload/cohort grouping contract."""

    if window.get("group_id"):
        return ("group_id", str(window["group_id"]))
    return ("attributes", (
        window.get("label") or "",
        window.get("mode") or "",
        window.get("cohort") or "unclassified",
        bool(window.get("cohort_inferred")),
        str(window.get("process") if window.get("process") is not None else ""),
        str(window.get("global_tid") if window.get("global_tid") is not None else ""),
        window.get("domain"),
        window.get("domain_identity"),
    ))


def _representative_window_ids(windows: list[dict[str, Any]]) -> set[str]:
    """Keep one recorded occurrence nearest the duration median per group."""

    groups: dict[tuple[Any, ...], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for index, window in enumerate(windows):
        groups[_window_group_key(window)].append((index, window))

    representatives: set[str] = set()
    for entries in groups.values():
        durations = sorted(
            _integer(window["end_ns"], name=_WINDOW_END)
            - _integer(window["start_ns"], name=_WINDOW_START)
            for _, window in entries
        )
        middle = len(durations) // 2
        median_twice = durations[middle] + durations[(len(durations) - 1) // 2]
        _, representative = min(
            entries,
            key=lambda entry, median_twice=median_twice: (
                abs(
                    2
                    * (
                        _integer(entry[1]["end_ns"], name=_WINDOW_END)
                        - _integer(entry[1]["start_ns"], name=_WINDOW_START)
                    )
                    - median_twice
                ),
                _integer(entry[1]["start_ns"], name=_WINDOW_START),
                entry[0],
            ),
        )
        representatives.add(str(representative["id"]))
    return representatives


def _without_record_arrays(
    value: dict[str, Any], path: tuple[str, ...] = ()
) -> tuple[dict[str, Any], list[tuple[tuple[str, ...], list[Any]]]]:
    base: dict[str, Any] = {}
    arrays: list[tuple[tuple[str, ...], list[Any]]] = []
    for key, item in value.items():
        item_path = (*path, str(key))
        if isinstance(item, list):
            base[key] = []
            if item:
                arrays.append((item_path, item))
        elif isinstance(item, dict):
            nested, nested_arrays = _without_record_arrays(item, item_path)
            base[key] = nested
            arrays.extend(nested_arrays)
        else:
            base[key] = item
    return base, arrays


def _window_array_parts(window_id, path, records, placeholder_count):
    empty = {
        "id": window_id,
        "part_index": placeholder_count,
        "part_count": placeholder_count,
        "path": list(path),
        "records": [],
    }
    fixed_size = len(
        _jsonp_script(_WINDOW_PART_CALLBACK, empty).encode("utf-8")
    )
    chunk: list[Any] = []
    chunk_size = fixed_size
    for record in records:
        record_size = len(_safe_json(record).encode("utf-8"))
        added_size = record_size + (1 if chunk else 0)
        if chunk and chunk_size + added_size > _WINDOW_PART_MAX_BYTES:
            yield {**empty, "records": chunk}
            chunk = []
            chunk_size = fixed_size
            added_size = record_size
        if chunk_size + added_size > _WINDOW_PART_MAX_BYTES:
            raise HotPathError(
                f"window {window_id} record in {'.'.join(path)} exceeds "
                f"the {_WINDOW_PART_MAX_BYTES}-byte sidecar part limit"
            )
        chunk.append(record)
        chunk_size += added_size
    if chunk:
        yield {**empty, "records": chunk}


def _window_payload_parts(payload: dict[str, Any]) -> list[dict[str, Any]]:
    window_id = str(payload["id"])
    base, arrays = _without_record_arrays(payload)
    placeholder_count = 9_999_999_999
    parts: list[dict[str, Any]] = [
        {
            "id": window_id,
            "part_index": 0,
            "part_count": placeholder_count,
            "detail": base,
        }
    ]
    for path, records in arrays:
        parts.extend(_window_array_parts(window_id, path, records, placeholder_count))

    part_count = len(parts)
    for part_index, part in enumerate(parts):
        part["part_index"] = part_index
        part["part_count"] = part_count
        if (
            len(_jsonp_script(_WINDOW_PART_CALLBACK, part).encode("utf-8"))
            > _WINDOW_PART_MAX_BYTES
        ):
            raise HotPathError(
                f"window {window_id} metadata exceeds the "
                f"{_WINDOW_PART_MAX_BYTES}-byte sidecar part limit"
            )
    return parts


def _serialized_event(event: dict[str, Any]) -> dict[str, Any]:
    result = {key: value for key, value in event.items() if key not in {"start", "end"}}
    for key in ("inclusive_ns", "self_ns"):
        if key in result and result[key] is not None:
            result[key] = str(result[key])
    return result


def _serialized_band(band: dict[str, Any]) -> dict[str, Any]:
    result = dict(band)
    result["start_ns"] = str(result["start_ns"])
    result["end_ns"] = str(result["end_ns"])
    return result


def _lane_id(record: dict[str, Any]) -> str:
    start = str(record.get("global_tid") or "unknown")
    end = str(record.get("end_global_tid") or start)
    if record.get("nesting") == "async" and end != start:
        domain = str(
            record.get("domain_identity") or record.get("domain") or "unknown"
        )
        identity = str(
            record.get("range_id")
            or record.get("source_id")
            or record.get("id")
            or "unknown"
        )
        return f"async:{domain}:{identity}:{start}→{end}"
    return start


def _event_depths(events: list[dict[str, Any]]) -> dict[str, int]:
    by_id = {str(event["id"]): event for event in events}
    depths: dict[str, int] = {}

    def depth(event: dict[str, Any]) -> int:
        event_id = str(event["id"])
        if event_id in depths:
            return depths[event_id]
        parent_id = event.get("parent_id")
        seen = {event_id}
        value = 0
        while parent_id is not None and str(parent_id) in by_id:
            key = str(parent_id)
            if key in seen:
                break
            seen.add(key)
            value += 1
            parent_id = by_id[key].get("parent_id")
        depths[event_id] = value
        return value

    for event in events:
        depth(event)
    return depths


def _lane_overview(
    events: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    start_ns: int,
    end_ns: int,
) -> dict[str, Any]:
    span = max(1, end_ns - start_ns)
    bin_count = min(_WINDOW_OVERVIEW_BINS, span)
    event_counts = [0] * bin_count
    sample_counts = [0] * bin_count
    sample_counts_by_source = {kind: [0] * bin_count for kind in ('periodic-cpu', 'periodic-python')}
    intervals: list[list[tuple[int, int]]] = [[] for _ in range(bin_count)]

    for event in events:
        event_start, event_end = _event_times(event)
        event_start = max(start_ns, event_start)
        event_end = min(end_ns, event_end)
        if event_start >= event_end:
            continue
        first = min(bin_count - 1, (event_start - start_ns) * bin_count // span)
        last = min(bin_count - 1, (event_end - 1 - start_ns) * bin_count // span)
        for index in range(first, last + 1):
            bin_start = start_ns + span * index // bin_count
            bin_end = start_ns + span * (index + 1) // bin_count
            event_counts[index] += 1
            intervals[index].append((max(event_start, bin_start), min(event_end, bin_end)))

    for sample in samples:
        timestamp = _sample_time(sample)
        if start_ns <= timestamp < end_ns:
            index = min(bin_count - 1, (timestamp - start_ns) * bin_count // span)
            sample_counts[index] += 1
            sample_counts_by_source[sample.get('kind', 'periodic-cpu')][index] += 1

    return {
        "start_ns": str(start_ns),
        "end_ns": str(end_ns),
        "bin_count": bin_count,
        "event_counts": event_counts,
        "sample_counts": sample_counts,
        "sample_counts_by_source": sample_counts_by_source,
        "event_coverage_ns": [str(_interval_union(bucket)) for bucket in intervals],
    }


def _identity_hash(value: str) -> str:
    """Return the browser-compatible FNV-1a shard key for an exact identity."""

    result = 2_166_136_261
    for byte in value.encode("utf-8"):
        result = ((result ^ byte) * 16_777_619) & 0xFFFFFFFF
    return f"{result:08x}"


class _WindowIndexBuilder:

    def __init__(self, detail: dict[str, Any], stem: str):
        self.detail = detail
        self.stem = stem

    def _emit_page(self, lane: str, entries: list[tuple[str, int, int, dict[str, Any]]]) -> None:
        self.page_number += 1
        page_id = f'{self.window_id}:page:{self.page_number:06d}'
        path = f'windows/{self.stem}-page-{self.page_number:06d}.js'
        page: dict[str, Any] = {'schema': WINDOW_PAGE_SCHEMA, 'id': page_id, 'window_id': self.window_id, 'lane_id': lane, 'start_ns': str(min((entry[1] for entry in entries))), 'end_ns': str(max((entry[2] for entry in entries))), 'events': [], 'samples': [], 'support_bands': [], 'collector_metrics': []}
        for kind, _record_start, _record_end, record in entries:
            serialized = {**record, 'page_id': page_id}
            if kind == 'events' and record.get('parent_id') is not None:
                serialized['parent_page_id'] = page_id
            page[kind].append(serialized)
        script = _jsonp_script(_WINDOW_PAGE_CALLBACK, page)
        size_bytes = len(script.encode('utf-8'))
        if size_bytes > _WINDOW_PART_MAX_BYTES:
            if len(entries) == 1:
                raise HotPathError(f'window {self.window_id} record exceeds the {_WINDOW_PART_MAX_BYTES}-byte detail page limit')
            midpoint = len(entries) // 2
            self._emit_page(lane, entries[:midpoint])
            self._emit_page(lane, entries[midpoint:])
            return
        descriptor = {'id': page_id, 'lane_id': lane, 'start_ns': page['start_ns'], 'end_ns': page['end_ns'], 'record_count': sum((len(page[key]) for key in ('events', 'samples', 'support_bands', 'collector_metrics'))), 'event_count': len(page['events']), 'sample_count': len(page['samples']), 'support_band_count': len(page['support_bands']), 'collector_metric_count': len(page['collector_metrics']), 'size_bytes': size_bytes, 'data_path': path}
        self.page_descriptors.append(descriptor)
        self.page_files.append((path, page, script))

    def _bucket_order(self, value: tuple[str, str]) -> tuple[Any, ...]:
        lane, bucket = value
        return (_source_order(lane), 1 if bucket.startswith('long:') else 0, _source_order(bucket))

    def _load_sources(self):
        self.window_id = str(self.detail['id'])
        self.start_ns = _integer(self.detail['start_ns'], name=_WINDOW_START)
        self.end_ns = _integer(self.detail['end_ns'], name=_WINDOW_END)
        span = max(1, self.end_ns - self.start_ns)
        self.bucket_span = max(1, (span + _WINDOW_TIME_BUCKETS - 1) // _WINDOW_TIME_BUCKETS)
        self.source_events = list(self.detail.get('events') or [])
        self.source_samples = list(self.detail.get('samples') or [])
        self.source_bands = list(self.detail.get('support_bands') or [])
        self.source_collector = list(self.detail.get('collector_metrics') or [])
        self.depths = _event_depths(self.source_events)
        self.lanes: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {'events': [], 'samples': [], 'support_bands': [], 'collector_metrics': []})
        self.records: list[tuple[str, str, int, int, dict[str, Any]]] = []

    def _load_records(self):
        for event in self.source_events:
            serialized = _serialized_event(event)
            serialized['depth'] = self.depths[str(event['id'])]
            lane = _lane_id(event)
            self.lanes[lane]['events'].append(event)
            event_start, event_end = _event_times(event)
            self.records.append((lane, 'events', event_start, event_end, serialized))
        for sample in self.source_samples:
            serialized = {key: value for key, value in sample.items() if key != 'timestamp'}
            lane = _lane_id(sample)
            self.lanes[lane]['samples'].append(sample)
            timestamp = _sample_time(sample)
            self.records.append((lane, 'samples', timestamp, min(self.end_ns, timestamp + 1), serialized))
        for band in self.source_bands:
            serialized = _serialized_band(band)
            lane = _lane_id(band)
            self.lanes[lane]['support_bands'].append(band)
            band_start, band_end = _event_times(band)
            self.records.append((lane, 'support_bands', band_start, band_end, serialized))
        from .hot_path_collector import series_descriptor
        self.collector_series = {}
        for metric in self.source_collector:
            lane = metric['lane_id']
            timestamp = int(metric['timestamp_ns'])
            self.lanes[lane]['collector_metrics'].append(metric)
            self.records.append((lane, 'collector_metrics', timestamp, timestamp + 1, metric))
            self.collector_series.setdefault(metric['series_id'], series_descriptor(metric))

    def _append_lane(self, lane, order):
        lane_records = self.lanes[lane]
        async_lane = lane.startswith('async:')
        thread_label = 'Boundary thread' if lane == self.boundary_lane else 'Thread'
        label = f'Async range {lane[6:]}' if async_lane else next((str(item['thread_name']) for kind in ('events', 'samples') for item in lane_records[kind] if item.get('thread_name')), f'{thread_label} {lane}')
        self.lane_descriptors.append({'id': lane, 'label': label, 'order': order, 'kind': 'async' if async_lane else 'thread', 'process': str(_global_pid(int(lane))) if not async_lane and lane != 'unknown' and lane.isdigit() else None, 'global_tid': None if async_lane else lane, 'event_count': len(lane_records['events']), 'sample_count': len(lane_records['samples']), 'expanded': lane == self.boundary_lane, 'overview': _lane_overview(lane_records['events'], lane_records['samples'], self.start_ns, self.end_ns)})
        if lane_records['collector_metrics']:
            metric = lane_records['collector_metrics'][0]
            self.lane_descriptors[-1].update(kind='collector_metrics', label=metric['label'], process=metric.get('global_pid'), global_tid=None, expanded=False, collector_metric_count=len(lane_records['collector_metrics']))

    def _prepare_lanes(self):
        self.boundary_lane = str(self.detail.get('global_tid') or '')
        boundary_source = str(self.detail.get('boundary_source') or '')
        boundary = next((event for event in self.source_events if str(event.get('id')) == boundary_source), None)
        if boundary is not None:
            self.boundary_lane = _lane_id(boundary)
        lane_ids = sorted(self.lanes, key=_source_order)
        if self.boundary_lane not in self.lanes and lane_ids:
            self.boundary_lane = lane_ids[0]
        self.lane_descriptors = []
        for order, lane in enumerate(lane_ids):
            self._append_lane(lane, order)

    def _group_records(self):
        self.grouped: dict[tuple[str, str], list[tuple[str, int, int, dict[str, Any]]]] = defaultdict(list)
        for lane, kind, record_start, record_end, record in self.records:
            duration = max(1, record_end - record_start)
            if duration > self.bucket_span:
                bucket = f'long:{kind}'
            else:
                bucket = str(max(0, min(_WINDOW_TIME_BUCKETS - 1, (record_start - self.start_ns) // self.bucket_span)))
            self.grouped[lane, bucket].append((kind, record_start, record_end, record))

    def _emit_pages(self):
        self.page_files: list[tuple[str, dict[str, Any], str]] = []
        self.page_descriptors: list[dict[str, Any]] = []
        self.page_number = 0
        kind_order = {'events': 0, 'samples': 1, 'support_bands': 2, 'collector_metrics': 3}
        for lane, bucket in sorted(self.grouped, key=self._bucket_order):
            entries = sorted(self.grouped[lane, bucket], key=lambda entry: (entry[1], entry[2], kind_order[entry[0]], _source_order(entry[3].get('source_id', entry[3].get('id', '')))))
            self._emit_page(lane, entries)

    def _index_page_identities(self, page):
        page_id = str(page['id'])
        for kind in ('events', 'samples', 'collector_metrics'):
            singular = kind.removesuffix('s')
            for record in page[kind]:
                if record.get('id') is not None:
                    self.record_pages[str(record['id'])] = page_id
                identity = record.get('source_id', record.get('id'))
                if identity is not None:
                    identity = str(identity)
                    identity_key = (singular, identity)
                    if identity_key in self.seen_identities:
                        raise HotPathError(f'window {self.window_id} has duplicate {singular} source identity {identity!r}')
                    self.seen_identities.add(identity_key)
                    self.identity_entries[_identity_hash(identity)[:2]].add((identity, page_id, singular))

    def _index_identities(self):
        self.record_pages: dict[str, str] = {}
        self.identity_entries: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
        self.seen_identities: set[tuple[str, str]] = set()
        for _path, page, _script in self.page_files:
            self._index_page_identities(page)

    def _finalize_ancestry(self):
        descriptor_by_id = {str(descriptor['id']): descriptor for descriptor in self.page_descriptors}
        (finalized_files): list[tuple[str, dict[str, Any], str]] = []
        for path, page, _script in self.page_files:
            for event in page['events']:
                if event.get('parent_id') is not None:
                    event['parent_page_id'] = self.record_pages.get(str(event['parent_id']))
            script = _jsonp_script(_WINDOW_PAGE_CALLBACK, page)
            size_bytes = len(script.encode('utf-8'))
            if size_bytes > _WINDOW_PART_MAX_BYTES:
                raise HotPathError(f'window {self.window_id} ancestry metadata exceeds the {_WINDOW_PART_MAX_BYTES}-byte detail page limit')
            descriptor_by_id[str(page['id'])]['size_bytes'] = size_bytes
            finalized_files.append((path, page, script))
        self.page_files = finalized_files

    def _emit_identity_shards(self):
        self.identity_descriptors: list[dict[str, Any]] = []
        for prefix, entries in sorted(self.identity_entries.items()):
            identity_id = f'{self.window_id}:identities:{prefix}'
            path = f'windows/{self.stem}-identities-{prefix}.js'
            payload = {'schema': WINDOW_IDENTITY_SCHEMA, 'id': identity_id, 'window_id': self.window_id, 'prefix': prefix, 'entries': [list(entry) for entry in sorted(entries)]}
            script = _jsonp_script(_WINDOW_IDENTITY_CALLBACK, payload)
            size_bytes = len(script.encode('utf-8'))
            if size_bytes > _WINDOW_PART_MAX_BYTES:
                raise HotPathError(f'window {self.window_id} identity shard {prefix} exceeds the {_WINDOW_PART_MAX_BYTES}-byte detail page limit')
            self.identity_descriptors.append({'id': identity_id, 'prefix': prefix, 'entry_count': len(entries), 'size_bytes': size_bytes, 'data_path': path})
            self.page_files.append((path, payload, script))

    def run(self):
        """Build the v2 lane/time index and bounded JSONP detail pages."""
        self._load_sources()
        self._load_records()
        self._prepare_lanes()
        self._group_records()
        self._emit_pages()
        self._index_identities()
        self._finalize_ancestry()
        self._emit_identity_shards()
        header = dict(self.detail)
        header['events'] = []
        header['samples'] = []
        header['support_bands'] = []
        header['collector_metrics'] = []
        index = {'schema': WINDOW_INDEX_SCHEMA, 'window_id': self.window_id, 'start_ns': str(self.start_ns), 'end_ns': str(self.end_ns), 'header': header, 'lanes': self.lane_descriptors, 'collector_series': [self.collector_series[key] for key in sorted(self.collector_series)], 'pages': self.page_descriptors, 'identity_shards': self.identity_descriptors, 'record_count': len(self.source_events) + len(self.source_samples) + len(self.source_collector), 'coverage': 'retained'}
        return (index, self.page_files)


def _window_index_pages(detail: dict[str, Any], stem: str) -> tuple[dict[str, Any], list[tuple[str, dict[str, Any], str]]]:
    """Build the v2 lane/time index and bounded JSONP detail pages."""
    return _WindowIndexBuilder(detail, stem).run()


def _phase_budget(
    events: list[dict[str, Any]], start_ns: int, end_ns: int, boundary_id: str
) -> dict[str, Any]:
    by_id = {str(event["id"]): event for event in events}
    boundary = by_id.get(str(boundary_id))
    if boundary is not None:
        phases = [
            event
            for event in events
            if str(event.get("parent_id")) == str(boundary["id"])
            and event.get("nesting") not in {"ambiguous", "async", "unknown"}
        ]
        duration = boundary["inclusive_ns"]
    else:
        phases = [
            event
            for event in events
            if (
                event.get("parent_id") is None
                or str(event.get("parent_id")) not in by_id
            )
            and event.get("nesting") not in {"ambiguous", "async", "unknown"}
        ]
        duration = end_ns - start_ns
    union = _interval_union((event["start"], event["end"]) for event in phases)
    return {
        "boundary_ns": str(duration),
        "recorded_union_ns": str(union),
        "uncovered_ns": str(max(0, duration - union)),
        "phases": [
            {
                "id": str(event["id"]),
                "label": event.get("label"),
                "inclusive_ns": str(event["inclusive_ns"]),
            }
            for event in sorted(
                phases,
                key=lambda row: (
                    row["start"],
                    _source_order(row.get("source_id", row["id"])),
                ),
            )
        ],
    }


def _zone_summary(
    events: list[dict[str, Any]], phase_budget: dict[str, Any]
) -> list[dict[str, Any]]:
    """Sum recorded occurrences per exact zone identity within one window."""
    phases = {str(phase["id"]) for phase in phase_budget["phases"]}
    for wrapper in events:
        if str(wrapper["id"]) not in phases or not str(
            wrapper.get("label", "")
        ).endswith(_TOTAL_SUFFIX):
            continue
        children = [
            event
            for event in events
            if event.get("parent_id") is not None
            and str(event["parent_id"]) == str(wrapper["id"])
            and event.get("nesting") in {"recorded", "inferred"}
            and all(
                event.get(field) == wrapper.get(field)
                for field in ("domain_identity", "domain", "global_tid")
            )
        ]
        if children:
            phases.remove(str(wrapper["id"]))
            phases.update(str(event["id"]) for event in children)

    fields = (
        "label", "domain", "domain_identity", "global_tid", "end_global_tid",
        "event_type", "nesting",
    )
    zones: dict[str, dict[str, Any]] = {}
    for event in events:
        key = _safe_json([event.get(field) for field in fields])
        row = zones.setdefault(
            key,
            {
                "key": key,
                **{field: event.get(field) for field in fields},
                "inclusive_ns": 0,
                "self_ns": 0,
                "count": 0,
                "clipped_count": 0,
                "phase": False,
            },
        )
        row["inclusive_ns"] += event["inclusive_ns"]
        if row["self_ns"] is not None:
            own_time = event.get("self_ns")
            row["self_ns"] = None if own_time is None else row["self_ns"] + own_time
        row["count"] += 1
        row["clipped_count"] += bool(event.get("clipped"))
        row["phase"] |= str(event["id"]) in phases
    return [_serialized_event(row) for row in zones.values()]


def _directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


# Metadata that desktop file managers add when a folder is browsed.
_DESKTOP_METADATA = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})
# Top-level files a profile bundle of any version contains.
_BUNDLE_FILE_NAMES = frozenset({
    "index.html", _VIEWER_SCRIPT, _VIEWER_STYLE, "manifest.js", "manifest.json",
    _COMPLETE_FILE, "local-registration.json",
})
# Folders of a bundle's data scripts.
_BUNDLE_DATA_FOLDERS = frozenset({"windows", "pages"})
_BUNDLE_SCHEMA_PREFIX = "ovperf-hot-path-v"
_BUNDLE_VIEWER_MARKER = b"OVPERF_HOT_PATH_MANIFEST"
_BUNDLE_MARKER_MAX_BYTES = 64 * 1024 * 1024


def _plain_entry(entry: os.DirEntry, *, folder: bool) -> bool:
    """Return whether ``entry`` is a real folder or file, not a link or junction."""
    if getattr(entry, "is_junction", lambda: False)():
        return False
    return entry.is_dir(follow_symlinks=False) if folder else entry.is_file(follow_symlinks=False)


def _bundle_data_folder(path: Path) -> bool:
    """Return whether ``path`` holds only data scripts, without subfolders."""
    with os.scandir(path) as entries:
        return all(
            _plain_entry(entry, folder=False)
            and (entry.name.endswith(".js") or entry.name in _DESKTOP_METADATA)
            for entry in entries
        )


def _bundle_entry(entry: os.DirEntry) -> bool:
    if entry.name in _BUNDLE_DATA_FOLDERS:
        return _plain_entry(entry, folder=True) and _bundle_data_folder(Path(entry.path))
    return (entry.name in _BUNDLE_FILE_NAMES or entry.name in _DESKTOP_METADATA) and _plain_entry(entry, folder=False)


def _bundle_marker(output: Path) -> bool:
    """Return whether ``output`` shows that a profile bundle wrote it.

    The evidence is a ``complete.json`` or ``manifest.json`` holding a JSON
    object with a hot-path bundle schema, or the bundle's own viewer script.
    """
    for name in (_COMPLETE_FILE, "manifest.json", _VIEWER_SCRIPT):
        path = output / name
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > _BUNDLE_MARKER_MAX_BYTES:
                continue
            content = path.read_bytes()
        except OSError:
            continue
        if name == _VIEWER_SCRIPT:
            if _BUNDLE_VIEWER_MARKER in content:
                return True
            continue
        try:
            document = json.loads(content)
        except ValueError:
            continue
        if isinstance(document, dict) and str(document.get("schema", "")).startswith(_BUNDLE_SCHEMA_PREFIX):
            return True
    return False


def _replaceable_output(output: Path) -> bool:
    """Return whether publishing may replace ``output``.

    Only a missing or empty folder, or the folder of an earlier (possibly
    damaged) bundle, is replaced. Such a folder holds only bundle files at the
    top, only data scripts in ``windows/`` and ``pages/``, no links, and a
    bundle marker (see ``_bundle_marker``). Desktop file-manager metadata is
    ignored. Any other existing folder keeps its files.
    """
    try:
        if not output.exists():
            return True
        with os.scandir(output) as scanned:
            entries = list(scanned)
        if not all(_bundle_entry(entry) for entry in entries):
            return False
        return all(entry.name in _DESKTOP_METADATA for entry in entries) or _bundle_marker(output)
    except OSError:
        return False


def _require_replaceable_output(output: Path) -> None:
    if not _replaceable_output(output):
        raise HotPathError(
            "output folder already exists and is not a profile bundle; "
            f"choose a new or empty folder: {output}"
        )


def _replace_output_directory(stage, output, backup):
    had_output = output.exists()
    if had_output:
        os.replace(output, backup)
    try:
        os.replace(stage, output)
    except BaseException:
        if had_output and backup.exists():
            os.replace(backup, output)
        raise


def _atomic_directory(
    output: Path,
    build: Any,
    *,
    max_output_bytes: int | None = None,
    max_temp_bytes: int | None = None,
    before_commit: Any = None,
) -> None:
    if output.is_symlink():
        raise HotPathError(f"output directory must not be a symlink: {output}")
    if output.exists() and not output.is_dir():
        raise HotPathError(f"output must be a directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    backup = output.parent / f".{output.name}.backup-{uuid.uuid4().hex}"
    try:
        build(stage)
        output_bytes = _directory_size(stage)
        if max_output_bytes is not None and output_bytes > max_output_bytes:
            raise HotPathError(
                "output-size limit exceeded "
                f"({output_bytes} bytes > {max_output_bytes} bytes)"
            )
        if max_temp_bytes is not None and output_bytes > max_temp_bytes:
            raise HotPathError(
                "temporary-disk limit exceeded "
                f"({output_bytes} bytes > {max_temp_bytes} bytes remaining)"
            )
        if before_commit is not None:
            before_commit()
        if output.is_symlink():
            raise HotPathError(f"output directory must not be a symlink: {output}")
        if output.exists() and not output.is_dir():
            raise HotPathError(f"output must be a directory: {output}")
        _replace_output_directory(stage, output, backup)
        if backup.exists():
            shutil.rmtree(backup)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
        if backup.exists() and output.exists():
            shutil.rmtree(backup)


class _BundleContents(SimpleNamespace):

    def _write_text(self, path: Path, text: str) -> None:
        content = text.encode('utf-8')
        next_size = self.staged_bytes + len(content)
        if self.owner.max_output_bytes is not None and next_size > self.owner.max_output_bytes:
            raise HotPathError(f'output-size limit exceeded ({next_size} bytes > {self.owner.max_output_bytes} bytes)')
        if self.owner.max_temp_bytes is not None and next_size > self.owner.max_temp_bytes:
            raise HotPathError(f'temporary-disk limit exceeded ({next_size} bytes > {self.owner.max_temp_bytes} bytes remaining)')
        path.write_bytes(content)
        self.staged_bytes = next_size

    def _write_sidecar(self, stem: str, detail: dict[str, Any], descriptor: dict[str, Any]) -> None:
        filename = f'windows/{stem}.js'
        script = _jsonp_script(_WINDOW_CALLBACK, detail)
        if len(script.encode('utf-8')) <= _WINDOW_PART_MAX_BYTES:
            self._write_text(self.stage / filename, script)
            self.window_resources.append(filename)
            descriptor['data_path'] = filename
            return
        parts = _window_payload_parts(detail)
        width = max(4, len(str(len(parts))))
        paths = [f'windows/{stem}-part-{part_index:0{width}d}.js' for part_index in range(len(parts))]
        for (path, part) in zip(paths, parts, strict=True):
            self._write_text(self.stage / path, _jsonp_script(_WINDOW_PART_CALLBACK, part))
        self.window_resources.extend(paths)
        descriptor['data_path'] = paths[0]
        descriptor['data_paths'] = paths
        descriptor['part_count'] = len(paths)

    def _write_indexed_detail(self, stem: str, detail: dict[str, Any], descriptor: dict[str, Any]) -> None:
        (index, pages) = _window_index_pages(detail, stem)
        for (path, _page, script) in pages:
            self._write_text(self.stage / path, script)
            self.window_resources.append(path)
        index_path = f'windows/{stem}-index.js'
        index_script = _jsonp_script(_WINDOW_INDEX_CALLBACK, index)
        if len(index_script.encode('utf-8')) > _WINDOW_INDEX_MAX_BYTES:
            raise HotPathError(f"window {detail['id']} index exceeds the {_WINDOW_INDEX_MAX_BYTES}-byte sidecar limit")
        self._write_text(self.stage / index_path, index_script)
        self.window_resources.append(index_path)
        descriptor['detail_index'] = {'id': str(detail['id']), 'data_path': index_path, 'page_count': len(index['pages']), 'lane_count': len(index['lanes']), 'identity_shard_count': len(index['identity_shards']), 'record_count': index['record_count']}

    def _next_batch_identity(self) -> tuple[int, str]:
        candidate_index = self.batch_index + 1
        while (candidate_id := f'zones:batch-{candidate_index:04d}') in self.reserved_payload_ids:
            candidate_index += 1
        return (candidate_index, candidate_id)

    def _batch_detail(self, entries: list[tuple[int, dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        (_, batch_id) = self._next_batch_identity()
        return {'id': batch_id, 'summaries': [entry[2] for entry in entries]}

    def _emit_batch(self, entries: list[tuple[int, dict[str, Any], dict[str, Any]]]) -> None:
        (self.batch_index, batch_id) = self._next_batch_identity()
        self.reserved_payload_ids.add(batch_id)
        detail = {'id': batch_id, 'summaries': [entry[2] for entry in entries]}
        descriptor = {'id': detail['id']}
        self._write_sidecar(f'zones-batch-{self.batch_index:04d}', detail, descriptor)
        for (_, summary, _) in entries:
            summary['zone_data'] = dict(descriptor)

    def _in_process(self, row: dict[str, Any]) -> bool:
        if self.process_id is None:
            return True
        global_tid = row.get('global_tid')
        return global_tid is not None and _global_pid(int(global_tid)) == self.process_id

    def _completion(self):
        self.complete = {'schema': BUNDLE_SCHEMA, 'generator_version': GENERATOR_VERSION, 'analysis_request': self.owner.data.get('analysis_request') or {}, 'source': {'sha256': (self.owner.data.get('source') or {}).get('sha256')}, 'manifest_sha256': hashlib.sha256(self.manifest_text.encode('utf-8')).hexdigest(), 'resources': self.resource_names}
        self.complete['resource_integrity'] = {relative: {'size_bytes': (self.stage / relative).stat().st_size, 'sha256': _sha256(self.stage / relative)} for relative in self.resource_names if relative != _COMPLETE_FILE}
        self.complete_text = json.dumps(self.complete, indent=2, sort_keys=True) + '\n'
        self._write_text(self.stage / _COMPLETE_FILE, self.complete_text)
        self.registration = _local_registration(self.owner.data.get('source') or {}, self.manifest_text.encode(), self.complete_text.encode())
        if self.registration is not None:
            from .profile_validation_v2 import _validate_hot_path_v2_bundle
            self._validate_hot_path_v2_bundle = _validate_hot_path_v2_bundle
            if self.owner.before_commit is not None:
                self.owner.before_commit()
            if not self._validate_hot_path_v2_bundle(self.stage, self.manifest):
                raise HotPathError('generated v2 bundle failed completion validation')
            self._write_text(self.stage / 'local-registration.json', _safe_json(self.registration) + '\n')

    def _manifest(self):
        self.resource_names = ['index.html', _VIEWER_STYLE, _VIEWER_SCRIPT, 'manifest.json', 'manifest.js', *self.window_resources, _COMPLETE_FILE]
        self.manifest = {'schema': BUNDLE_SCHEMA, 'collector_readers_ready': self.owner.collector_enabled, 'generator_version': GENERATOR_VERSION, 'analysis_request': self.owner.data.get('analysis_request') or {}, 'source': self.owner.data.get('source') or {}, 'capabilities': self.owner.data.get('capabilities') or {}, 'diagnostics': self.owner.data.get('diagnostics') or [], 'sampling': self.owner.data.get('sampling') or {}, 'scope': self.owner.data.get('scope') or {}, 'exclusions': self.owner.data.get('exclusions') or {}, 'processes': self.owner.data.get('processes') or [], 'windows': self.summaries, 'resources': self.resource_names}
        if self.owner.data.get('source_modules'):
            self.manifest['source_modules'] = self.owner.data['source_modules']
        if 'sample_sources' in self.manifest['capabilities']:
            self.manifest['capabilities'] = {**self.manifest['capabilities'], 'sample_sources': {kind: {**counts, 'retained_samples': len(self.retained_samples[kind])} for (kind, counts) in self.manifest['capabilities']['sample_sources'].items()}}
        if self.owner.ai_analyzer is not None:
            self.manifest['ai_analysis'] = self.owner.ai_analyzer(self.manifest, (({**summary, 'ai_samples': self.ai_samples.get(summary['id'], (None, None))[1]}, zones['zones']) for (_, summary, zones) in self.zone_entries))
        self.manifest_text = json.dumps(self.manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\n'
        self._write_text(self.stage / 'manifest.json', self.manifest_text)
        self._write_text(self.stage / 'manifest.js', 'globalThis.OVPERF_HOT_PATH_MANIFEST=' + _safe_json(self.manifest) + ';\nglobalThis.OVPERF_HOT_PATH_EXPORT_ASSETS=' + _safe_json({'css': self.asset_text[_VIEWER_STYLE], 'js': self.asset_text[_VIEWER_SCRIPT]}) + ';\n')

    def _zone_batches(self):
        self.zone_groups: dict[tuple[Any, ...], list[tuple[int, dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        for self.entry in self.zone_entries:
            self.zone_groups[_window_group_key(self.entry[1])].append(self.entry)
        self.batch_index = 0
        for self.entries in self.zone_groups.values():
            self.entries.sort(key=lambda entry: (_integer(entry[1]['start_ns'], name=_WINDOW_START), str(entry[1]['id'])))
            self.pending: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
            for self.entry in self.entries:
                self.candidate = [*self.pending, self.entry]
                if self.pending and (len(self.candidate) > _ZONE_BATCH_MAX_WINDOWS or len(_jsonp_script(_WINDOW_CALLBACK, self._batch_detail(self.candidate)).encode('utf-8')) > _WINDOW_PART_MAX_BYTES):
                    self._emit_batch(self.pending)
                    self.pending = []
                    self.candidate = [self.entry]
                if len(_jsonp_script(_WINDOW_CALLBACK, self._batch_detail(self.candidate)).encode('utf-8')) > _WINDOW_PART_MAX_BYTES:
                    self.descriptor = {'id': self.entry[2]['id']}
                    self._write_sidecar(f'zones-{self.entry[0]}', self.entry[2], self.descriptor)
                    self.entry[1]['zone_data'] = self.descriptor
                else:
                    self.pending = self.candidate
            if self.pending:
                self._emit_batch(self.pending)

    def _window_summary(self):
        self.summary = dict(self.window)
        self.summary['detail_available'] = str(self.window['id']) in self.representative_window_ids
        self.zone_id = f"zones:{self.window['id']}"
        self.suffix = 1
        while self.zone_id in self.reserved_payload_ids:
            self.zone_id = f'zones:window-{self.index:04d}-{self.suffix:04d}'
            self.suffix += 1
        self.reserved_payload_ids.add(self.zone_id)
        self.zone_payload = {'id': self.zone_id, 'window_id': self.window['id'], 'zones': _zone_summary(self.analyzed, self.payload['phase_budget'])}
        self.summary['zone_count'] = len(self.zone_payload['zones'])
        self.summary['sample_count'] = len(self.window_samples)
        if self.summary['detail_available']:
            from .profile_common import collector_coverage
            self.collector_coverage = collector_coverage
            self.summary['collector_coverage'] = self.payload['collector_coverage'] = self.collector_coverage(str(self.window['id']), len(self.payload['collector_metrics']), self.payload['collector_metrics'])
            if self.owner.ai_analyzer is not None:
                from .profile_ai_contract import window_priority
                self.window_priority = window_priority
                self.ai_samples[self.summary['id']] = ({**self.summary, 'ai_samples': self.payload['sample_summary']}, self.payload['sample_summary'])
                if len(self.ai_samples) > 12:
                    del self.ai_samples[min(self.ai_samples, key=lambda key, window_priority=self.window_priority: window_priority(self.ai_samples[key][0]))]
            for self.sample in self.window_samples:
                self.retained_samples[self.sample.get('kind', 'periodic-cpu')].add(self.sample['id'])
            self._write_indexed_detail(f'window-{self.index}', self.payload, self.summary)
        self.zone_entries.append((self.index, self.summary, self.zone_payload))
        self.summaries.append(self.summary)

    def _window_evidence(self):
        self.window_samples = [sample for sample in self.all_samples[bisect.bisect_left(self.sample_times, self.start):bisect.bisect_left(self.sample_times, self.end)] if self._in_process(sample)]
        self.payload = dict(self.window)
        self.payload['events'] = [_serialized_event(event) for event in self.analyzed]
        self.payload['hot_path'] = self.hot_path
        self.payload['phase_budget'] = _phase_budget(self.analyzed, self.start, self.end, self.boundary_id)
        self.payload['aggregate_only'] = [{**row, 'placement': None, 'self_ns': None, 'scope': row.get('scope') or self.window['id']} for row in self.owner.data.get('aggregate_summaries') or [] if row.get('window_id') in (None, self.window['id']) and row.get('process') in (None, self.window.get('process'))]
        self.payload['samples'] = [{**{key: value for (key, value) in sample.items() if key != 'timestamp'}, 'timestamp_ns': str(_sample_time(sample))} for sample in self.window_samples]
        self.payload['collector_metrics'] = [metric for metric in self.all_collector[bisect.bisect_left(self.collector_times, self.start):bisect.bisect_left(self.collector_times, self.end)] if self.process_id is None or metric.get('global_pid') is None or int(metric['global_pid']) == self.process_id]
        self.payload['sample_summary'] = summarize_samples((s for s in self.window_samples if s.get('kind', 'periodic-cpu') == 'periodic-cpu'))
        self.payload['support_bands'] = [_serialized_band(band) for band in sample_support_bands(self.window_samples, self.start, self.end)]

    def _window_events(self):
        self.start = _integer(self.window['start_ns'], name=_WINDOW_START)
        self.end = _integer(self.window['end_ns'], name=_WINDOW_END)
        self.process_id = _integer(self.window['process'], name='window process') if self.window.get('process') is not None else None
        self.window_events = [event for event in self.all_events[:bisect.bisect_left(self.event_starts, self.end)] if _event_times(event)[1] > self.start and self._in_process(event)]
        self.known_ids = {str(event['id']) for event in self.window_events}
        self.boundary_source = self.window.get('boundary_source')
        self.boundary_id = str(self.window['id'] if self.boundary_source is None else self.boundary_source)
        if self.boundary_id not in self.known_ids:
            self.boundary_id = f"window:{self.window['id']}"
        (self.analyzed, self.hot_path) = analyze_ranges(self.window_events, self.start, self.end, boundary_id=self.boundary_id)

    def _windows(self):
        for (self.index, self.window) in enumerate(self.source_windows, 1):
            self._window_events()
            self._window_evidence()
            self._window_summary()

    def _window_inputs(self):
        self.windows_dir = self.stage / 'windows'
        self.windows_dir.mkdir()
        self.summaries: list[dict[str, Any]] = []
        self.ai_samples = {}
        self.retained_samples: dict[str, set[str]] = defaultdict(set)
        self.window_resources: list[str] = []
        self.zone_entries: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
        self.all_events = sorted(self.owner.data.get('events') or [], key=lambda row: (_event_times(row)[0], _source_order(row.get('source_id', row['id']))))
        self.event_starts = [_event_times(row)[0] for row in self.all_events]
        self.all_samples = sorted(self.owner.data.get('samples') or [], key=lambda row: (_sample_time(row), _source_order(row.get('source_id', row['id']))))
        self.sample_times = [_sample_time(row) for row in self.all_samples]
        self.all_collector = sorted(self.owner.data.get('collector_metrics') or [], key=lambda row: int(row['timestamp_ns']))
        self.collector_times = [int(row['timestamp_ns']) for row in self.all_collector]
        self.source_windows = self.owner.data.get('windows') or []
        self.representative_window_ids = _representative_window_ids(self.source_windows)
        self.reserved_payload_ids = {str(window['id']) for window in self.source_windows}

    def _assets(self):
        self.staged_bytes = 0
        self.pages = resources.files('ovperf').joinpath('static').joinpath('pages')
        self.asset_text: dict[str, str] = {}
        for self.filename in ('hot-path.html', _VIEWER_STYLE, _VIEWER_SCRIPT):
            self.source = self.pages.joinpath(self.filename)
            if not self.source.is_file():
                raise HotPathError(f'missing static viewer asset: {self.filename}')
            self.target_name = 'index.html' if self.filename.endswith('.html') else self.filename
            self.asset_text[self.filename] = self.source.read_text(encoding='utf-8')
            self._write_text(self.stage / self.target_name, self.asset_text[self.filename])

    def run(self):
        self._assets()
        self._window_inputs()
        self._windows()
        self._zone_batches()
        self._manifest()
        self._completion()


def _build_bundle_contents(owner, stage):
    return _BundleContents(**locals()).run()


class _BundleWriter(SimpleNamespace):

    def _build(self,stage):
        return _build_bundle_contents(self,stage)

    def run(self):
        """Write a self-contained, lazy static viewer bundle atomically."""
        if self.data.get('schema') != SCHEMA:
            raise HotPathError(f"unsupported hot-path schema: {self.data.get('schema')!r}")
        from .profile_common import collector_readers_ready
        self.collector_readers_ready = collector_readers_ready
        self.collector_enabled = self.collector_readers_ready()
        if not self.collector_enabled:
            self.capabilities = dict(self.data.get('capabilities') or {})
            if 'collector_metrics' in self.capabilities:
                self.capabilities['collector_metrics'] = {**self.capabilities['collector_metrics'], 'state': 'disabled', 'count': 0, 'rejected': 0, 'reason': 'Collector output is left out of version 2 bundles unless OVPERF_HOT_PATH_COLLECTOR_READERS acknowledges the hosted readers; version 3 bundles include it.'}
            self.data = {**self.data, 'collector_metrics': [], 'capabilities': self.capabilities}
        self.scope = self.data.get('scope') or {}
        self.max_windows = _integer(self.scope.get('max_windows', _DEFAULT_MAX_WINDOWS), name='window limit')
        if self.max_windows < 1:
            raise HotPathError('window limit must be positive')
        _check_window_limit(len(self.data.get('windows') or []), self.max_windows)
        self.destination = Path(self.output)
        _atomic_directory(self.destination, self._build, max_output_bytes=self.max_output_bytes, max_temp_bytes=self.max_temp_bytes, before_commit=self.before_commit)
        return self.destination


def write_bundle(data: dict[str, Any], output: str | os.PathLike[str], *, max_output_bytes: int | None=None, max_temp_bytes: int | None=None, before_commit: Any=None, ai_analyzer: Any=None) -> Path:
    """Write a self-contained, lazy static viewer bundle atomically."""
    return _BundleWriter(**locals()).run()


def _local_registration(source, manifest_bytes, complete_bytes):
    """Bind trusted generator completion to a cheap local source stat check."""
    fingerprint = {key: source.get(key) for key in ("capture", "sha256", "size_bytes", "mtime_ns")}
    if (not isinstance(fingerprint["capture"], str) or not isinstance(fingerprint["sha256"], str)
        or type(fingerprint["size_bytes"]) is not int or type(fingerprint["mtime_ns"]) is not int):
        return None
    return {"schema": "ovperf-hot-path-local-registration-v1",
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "complete_sha256": hashlib.sha256(complete_bytes).hexdigest(), "source": fingerprint}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_export_output(process, command, output, deadline, timeout, max_memory_bytes, progress):
    while True:
        if max_memory_bytes is not None:
            rss_bytes = _process_tree_rss(os.getpid())
            if rss_bytes > max_memory_bytes:
                raise HotPathError(
                    "resident-memory limit exceeded "
                    f"({rss_bytes} bytes > {max_memory_bytes} bytes)"
                )
        if progress is not None:
            progress({'phase':'export','elapsed_seconds':time.monotonic()-(deadline-timeout),
                      'rss_bytes':_process_tree_rss(os.getpid()),
                      'temp_bytes':output.stat().st_size if output.is_file() else 0})
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command, timeout)
        try:
            export_output, _ = process.communicate(timeout=min(0.1, remaining))
            return export_output
        except subprocess.TimeoutExpired:
            continue


def _check_export_result(process, output, export_output, max_temp_bytes):
    if process.returncode or not output.is_file():
        if (
            max_temp_bytes is not None
            and process.returncode == -getattr(signal, "SIGXFSZ", 25)
        ):
            raise HotPathError(
                f"temporary-disk limit exceeded ({max_temp_bytes} bytes)"
            )
        detail = export_output.strip()[-1000:]
        raise HotPathError(
            f"nsys export failed with status {process.returncode}"
            + (f": {detail}" if detail else "")
        )
    if max_temp_bytes is not None and output.stat().st_size >= max_temp_bytes:
        raise HotPathError(
            f"temporary-disk limit exceeded ({max_temp_bytes} bytes)"
        )


def _export_sqlite(
    report: Path,
    output: Path,
    nsys: str | os.PathLike[str],
    *,
    timeout: float = 900,
    max_memory_bytes: int | None = None,
    max_temp_bytes: int | None = None,
    progress=None,
) -> None:
    command = [
        str(nsys),
        "export",
        "--type",
        "sqlite",
        "--output",
        str(output),
        "--force-overwrite=true",
        "--quiet=true",
        "--include-json=true",
        str(report),
    ]
    popen_kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
    }
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True
    if max_temp_bytes is not None and os.name != "nt":
        # The exporter writes the SQLite file. Limit that child rather than the
        # service process, which still needs to persist a small status record.
        def limit_file_size() -> None:
            import resource

            resource.setrlimit(resource.RLIMIT_FSIZE, (max_temp_bytes, max_temp_bytes))

        popen_kwargs["preexec_fn"] = limit_file_size
    deadline = time.monotonic() + timeout
    for include_json in (True, False):
        try:
            process = subprocess.Popen(command, **popen_kwargs)
        except OSError as exc:
            raise HotPathError(f"nsys export failed: {exc}") from exc
        try:
            export_output = _collect_export_output(process, command, output, deadline, timeout, max_memory_bytes, progress)
        except subprocess.TimeoutExpired as exc:
            _terminate_process_tree(process)
            process.communicate()
            raise HotPathError(f"nsys export failed: {exc}") from exc
        except BaseException:
            _terminate_process_tree(process)
            process.communicate()
            raise
        rejected = re.search(
            r"\b(?:unrecogni[sz]ed|unknown|unsupported)\s+(?:option|argument)\s*:?\s*"
            r"['\"]?--include-json(?:=true)?(?=['\"\s]|$)",
            export_output, re.IGNORECASE,
        )
        if include_json and process.returncode > 0 and rejected:
            command.remove("--include-json=true")
            continue
        _check_export_result(process, output, export_output, max_temp_bytes)
        return


def _check_generation_budgets(
    *,
    started: float,
    max_seconds: int,
    max_memory_bytes: int,
) -> None:
    if time.monotonic() - started > max_seconds:
        raise HotPathError(
            f"processing-time limit exceeded ({max_seconds} seconds)"
        )
    if os.name != "nt":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_bytes = peak if sys.platform == "darwin" else peak * 1024
        if peak_bytes > max_memory_bytes:
            raise HotPathError(
                "memory limit exceeded "
                f"({peak_bytes} bytes > {max_memory_bytes} bytes)"
            )


def _verified_sqlite_export(database, provenance, source_hash):
    """Validate caller-owned export provenance without trusting a path alone."""
    database,provenance=Path(database),Path(provenance)
    if database.is_symlink() or not database.is_file() or provenance.is_symlink() or not provenance.is_file():
        raise HotPathError("SQLite export and provenance must be regular files")
    if provenance.stat().st_size>16384:
        raise HotPathError("SQLite export provenance exceeds size limit")
    try:
        metadata=json.loads(provenance.read_text())
    except (ValueError,OSError) as exc:
        raise HotPathError("Invalid SQLite export provenance") from exc
    if (not isinstance(metadata,dict) or metadata.get('schema')!='ovperf-nsys-sqlite-export-v1'
            or metadata.get('source_sha256')!=source_hash or metadata.get('include_json') is not True):
        raise HotPathError("SQLite export provenance does not match capture or JSON export")
    if metadata.get('sqlite_sha256')!=_sha256(database):
        raise HotPathError("SQLite export hash does not match provenance")
    return database.resolve(),metadata['sqlite_sha256']


def _diagnostics_redacted(bundle: Path) -> bool:
    """Return whether web URL redaction leaves every diagnostic of a bundle unchanged.

    A bundle written before URL redaction can hold credentials in its
    diagnostics; it is generated again instead of being reused. Every
    diagnostic the generator writes is unchanged by URL redaction, so a
    current bundle is always reused.
    """
    try:
        manifest = json.loads((bundle / "manifest.json").read_bytes())
    except (OSError, ValueError):
        return False
    diagnostics = manifest.get("diagnostics", []) if isinstance(manifest, dict) else None
    if not isinstance(diagnostics, list):
        return False
    return all(
        not isinstance(item, dict) or not isinstance(item.get("text"), str)
        or _redact_urls(item["text"]) == item["text"]
        for item in diagnostics
    )


class _BundleGenerator(SimpleNamespace):

    def _check_budget(self):
        _check_generation_budgets(started=self.started, max_seconds=min(self.deadline - self.started, self.generation_seconds + self.ai_elapsed), max_memory_bytes=self.max_memory_bytes)

    def _check_output(self):
        _require_replaceable_output(self.destination)

    def _before_commit(self):
        self._verify_attribution()
        self._check_budget()
        self._check_output()

    def _verify_attribution(self):
        if self.reused_export is not None and _sha256(self.reused_export[0]) != self.reused_export[1]:
            raise ValueError('SQLite export changed during generation')
        if _sha256(self.report_path) != self.source_hash:
            raise ValueError('source attribution capture changed during generation' if self.attribution else 'native capture changed during generation')
        self.load_attribution(self.source_attribution, self.source_hash, expected=self.context['source_attribution_sha256'], max_bytes=self.max_temp_bytes)

    def _reusable(self):
        return self.completed_bundle_matches(self.report_path, self.destination, self.request, check=self._check_budget, max_seconds=max(0, self.deadline - time.monotonic()), max_memory_bytes=self.max_memory_bytes, max_temp_bytes=self.max_temp_bytes) and _diagnostics_redacted(self.destination) and (not self.ai_enabled or self.policy_matches(self.destination, self.ai_policy)) and (not (self.retry_ai and self.retry_needed(self.destination)))

    def _ai_analyzer(self, manifest, windows):
        analyze = self.analyzer
        now = time.monotonic()
        reserve = max(5, min(60, self.generation_seconds / 10))
        allowance = min(self.AI_SECONDS, self.deadline - now - reserve)
        reason = self.reduction_reason
        if now - self.started > self.generation_seconds - reserve:
            allowance = 0
            reason = 'generation_deadline'
        try:
            return analyze(manifest, windows, scratch=self.temporary, max_seconds=max(0, allowance), reduction_reason=reason, max_memory_bytes=int(self.max_memory_bytes * 0.8), max_temp_bytes=min(8 * 1024 ** 2, max(0, (self.generation_temp_bytes - self.sqlite_path.stat().st_size) // 2)), progress=self.report_progress, native_report=self.report_path, sqlite_export=self.sqlite_path, nsys=self.nsys_path)
        finally:
            self.ai_elapsed += time.monotonic() - now

    def _produce(self):
        with _bundle_lock(self.destination), self.progress_context as self.report_progress, tempfile.TemporaryDirectory(prefix=f'.{self.destination.name}.export-', dir=self.destination.parent) as self.temporary:
            if self._reusable():
                return self.destination
            if self.reused_export is not None:
                self.sqlite_path = self.reused_export[0]
            else:
                self.sqlite_path = Path(self.temporary) / 'capture.sqlite'
                # The generator command may spend its whole limit on the export;
                # a caller that supplies an analyzer keeps the 15-minute cap.
                export_cap = self.generation_seconds if self.analyzer is None else 900
                _export_sqlite(self.report_path, self.sqlite_path, self.nsys_path, timeout=max(0, min(export_cap, self.generation_seconds, self.deadline - time.monotonic())), max_memory_bytes=self.max_memory_bytes, max_temp_bytes=self.generation_temp_bytes, **{'progress': self.report_progress} if self.report_progress is not None else {})
            if self.sqlite_path.stat().st_size > self.generation_temp_bytes:
                raise HotPathError(f'temporary-disk limit exceeded ({self.sqlite_path.stat().st_size} bytes > {self.generation_temp_bytes} bytes after source evidence)')
            self._check_budget()
            if self.bundle_version == 3:
                from .hot_path_v3 import build_sqlite
                self.build_sqlite = build_sqlite
                return self.build_sqlite(self.sqlite_path, self.destination, source={'capture': self.capture_identity, 'sha256': _sha256(self.report_path), 'size_bytes': self.report_path.stat().st_size, 'mtime_ns': self.report_path.stat().st_mtime_ns, 'context': self.request['context']}, process=self.process, start_ns=self.start_ns, end_ns=self.end_ns, boundary_domain=self.boundary_domain, boundary_range=self.boundary_range, max_events=self.max_events, max_samples=self.max_samples, max_windows=self.max_windows, max_seconds=self.deadline - time.monotonic(), max_generation_seconds=self.generation_seconds - (time.monotonic() - self.started), max_memory_bytes=self.max_memory_bytes, max_output_bytes=self.max_output_bytes, max_temp_bytes=self.generation_temp_bytes, analysis_request=self.request, progress=self.report_progress, window_retention=self.window_retention, source_attribution=self.attribution, before_commit=self._before_commit, ai_analyzer=self._ai_analyzer if self.ai_enabled else None)
            self.data = extract_sqlite(self.sqlite_path, source={'capture': self.capture_identity, 'sha256': _sha256(self.report_path), 'size_bytes': self.report_path.stat().st_size, 'mtime_ns': self.report_path.stat().st_mtime_ns, 'context': self.request['context']}, process=self.process, start_ns=self.start_ns, end_ns=self.end_ns, max_events=self.max_events, max_samples=self.max_samples, max_windows=self.max_windows, boundary_domain=self.boundary_domain, boundary_range=self.boundary_range, source_attribution=self.attribution)
            self.data['analysis_request'] = self.request
            self._check_budget()
            self.remaining_temp_bytes = self.generation_temp_bytes - self.sqlite_path.stat().st_size
            if self.remaining_temp_bytes < 1:
                raise HotPathError(f'temporary-disk limit exceeded ({self.max_temp_bytes} bytes)')
            return write_bundle(self.data, self.destination, max_output_bytes=self.max_output_bytes, max_temp_bytes=self.remaining_temp_bytes, before_commit=self._before_commit, ai_analyzer=self._ai_analyzer if self.ai_enabled else None)

    def _local_setup(self):
        self.nsys_path = str(self.nsys or shutil.which('nsys') or 'nsys')
        self.generation_temp_bytes = self.max_temp_bytes - (self.attribution.size_bytes if self.attribution else 0)
        if self.generation_temp_bytes < 1:
            raise HotPathError('source attribution exhausts the temporary-disk limit')
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        _clean_interrupted_output(self.destination)
        from .hot_path_v3 import progress_status
        self.progress_status = progress_status
        # Progress lives under the service's report root, keyed by capture, or
        # beside the output, which must be writable anyway, keyed by the output
        # folder, since captures in different folders can share a name. The
        # capture's folder may be read-only.
        if self.report_root:
            progress_path = _capture_progress_path(Path(self.report_root), self.capture_identity)
        else:
            progress_path = _capture_progress_path(self.destination.parent, self.destination.name)
        self.progress_context = self.progress_status(progress_path, self.capture_identity, self.request['scope'], {'max_seconds': self.max_seconds, 'max_memory_bytes': self.max_memory_bytes, 'max_output_bytes': self.max_output_bytes, 'max_temp_bytes': self.max_temp_bytes})

    def _remote(self):
        """Return a bundle produced elsewhere, or None to generate on this host."""
        return None

    def _request(self):
        self.context = self.context or {}
        from .hot_path_source import load as load_attribution
        self.load_attribution = load_attribution
        self.source_hash = _sha256(self.report_path)
        self.reused_export = None
        if self.sqlite_export is not None:
            if Path(self.sqlite_export).stat().st_size > self.max_temp_bytes:
                raise HotPathError('temporary-disk limit exceeded by supplied SQLite export')
            self.reused_export = _verified_sqlite_export(self.sqlite_export, self.sqlite_export_provenance, self.source_hash)
            if self.reused_export[0] == self.report_resolved or self.reused_export[0].is_relative_to(self.destination_resolved):
                raise HotPathError('SQLite export must not alias the report or output directory')
        self.attribution = self.load_attribution(self.source_attribution, self.source_hash, expected=self.context.get('source_attribution_sha256'), max_bytes=self.max_temp_bytes)
        self.context = {**self.context, 'source_attribution_sha256': self.attribution.digest if self.attribution else None}
        self.request = analysis_request({**self.context, 'path': self.capture_identity, 'references': self.context.get('references') or []}, process=self.process, start_ns=self.start_ns, end_ns=self.end_ns, max_events=self.max_events, max_samples=self.max_samples, max_windows=self.max_windows, bundle_version=self.bundle_version, boundary_domain=self.boundary_domain, boundary_range=self.boundary_range, ai_policy=self.ai_policy, window_retention=self.window_retention, representation_policy=self.representation_policy)
        from .profile_ai_contract import retry_needed, policy_matches
        self.retry_needed = retry_needed
        self.policy_matches = policy_matches
        from .profile_common import completed_bundle_matches
        self.completed_bundle_matches = completed_bundle_matches

    def _paths(self):
        _validate_boundary_selector(self.start_ns, self.end_ns, self.boundary_domain, self.boundary_range)
        self.report_path = Path(self.report)
        if self.report_path.is_symlink():
            raise HotPathError(f'report must be a regular file, not a symbolic link: {self.report_path}')
        if not self.report_path.is_file():
            raise HotPathError(f'report not found: {self.report_path}')
        self.destination = Path(self.output) if self.output is not None else self.report_path.with_name(self.report_path.name + '.hot-path')
        self.report_resolved = self.report_path.resolve()
        self.destination_resolved = self.destination.resolve(strict=False)
        if self.destination_resolved == self.report_resolved or self.destination_resolved in self.report_resolved.parents:
            raise HotPathError(f'output must not replace the source report or one of its parent directories: {self.destination}')
        if self.destination.is_symlink():
            raise HotPathError(f'output directory must not be a symlink: {self.destination}')
        if self.destination.exists() and (not self.destination.is_dir()):
            raise HotPathError(f'output must be a directory: {self.destination}')
        self._check_output()
        if self.report_root is None:
            self.capture_identity = self.report_path.name
        else:
            self.root = Path(self.report_root)
            try:
                self.capture_identity = self.report_resolved.relative_to(self.root.resolve(strict=True)).as_posix()
            except (OSError, ValueError) as exc:
                raise HotPathError(f'capture must be a regular file inside the report root: {self.report_path}') from exc

    def _budgets(self):
        self.started = time.monotonic()
        from .profile_ai_contract import MAX_SECONDS as AI_SECONDS, TOTAL_SECONDS, enclosing_deadline, recorded_policy
        self.AI_SECONDS = AI_SECONDS
        self.TOTAL_SECONDS = TOTAL_SECONDS
        self.enclosing_deadline = enclosing_deadline
        self.ai_enabled = self.analyzer is not None
        # A policy is the caller's: recorded only when passed, and required by a
        # caller's analyzer, whose saved analysis is reused under it.
        if self.ai_policy is not None:
            self.ai_policy = recorded_policy(self.ai_policy)
        elif self.ai_enabled:
            raise HotPathError("AI analysis needs the caller's analysis policy")
        if self.max_seconds is None:
            self.max_seconds = self.TOTAL_SECONDS if self.ai_enabled else DEFAULT_MAX_SECONDS
        if min(self.max_seconds, self.max_memory_bytes, self.max_output_bytes, self.max_temp_bytes) < 1:
            raise HotPathError('generation resource limits must be positive')
        self.generation_seconds = self.max_seconds if not self.ai_enabled else min(self.max_seconds, max(self.AI_SECONDS, self.max_seconds - self.AI_SECONDS))
        self.deadline = self.started + self.max_seconds
        self.outer = self.enclosing_deadline() if self.ai_enabled else None
        self.reduction_reason = 'capture_deadline'
        if self.outer is not None and self.outer - time.time() < self.max_seconds:
            self.deadline = self.started + max(0, self.outer - time.time())
            self.reduction_reason = 'enclosing_deadline'
        self.ai_elapsed = 0

    def _configuration(self):
        if self.retry_ai and self.analyzer is None:
            raise HotPathError('AI analysis retries are not available in local generation')
        if (self.sqlite_export is None) != (self.sqlite_export_provenance is None):
            raise HotPathError('SQLite export and provenance must be supplied together')
        from .profile_common import generation_caps, validate_window_retention
        self.generation_caps = generation_caps
        self.validate_window_retention = validate_window_retention
        self.validate_window_retention(self.window_retention, self.bundle_version)
        (self.max_samples, self.max_windows) = self.generation_caps(self.bundle_version, self.max_samples, self.max_windows)
        if self.bundle_version == 3:
            self._check_readers()

    def _check_readers(self):
        from .hot_path_v3 import check_representation_policy
        check_representation_policy(self.representation_policy)

    def run(self):
        """Export one native report and atomically publish its static hot-path view."""
        self._configuration()
        self._budgets()
        self._paths()
        self._request()
        remote = self._remote()
        if remote is not None:
            return remote
        self._local_setup()
        return self._produce()


def generate_hot_path_bundle(report: str | os.PathLike[str], output: str | os.PathLike[str] | None=None, *, nsys: str | os.PathLike[str] | None=None, process: str | int | None=None, start_ns: int | None=None, end_ns: int | None=None, max_events: int | None=None, max_samples: int | None=None, max_windows: int | None=None, bundle_version: int=3, boundary_domain: str | None=None, boundary_range: str | None=None, context: dict[str, Any] | None=None, source_attribution: str | os.PathLike[str] | None=None, report_root: str | os.PathLike[str] | None=None, max_seconds: int | None=None, max_memory_bytes: int=DEFAULT_MAX_MEMORY_BYTES, max_output_bytes: int=DEFAULT_MAX_OUTPUT_BYTES, max_temp_bytes: int=DEFAULT_MAX_TEMP_BYTES, retry_ai: bool=False, analyzer: Any=None, ai_policy: dict | None=None, sqlite_export: str | os.PathLike[str] | None=None, sqlite_export_provenance: str | os.PathLike[str] | None=None, window_retention: str='legacy', representation_policy: str='auto') -> Path:  # NOSONAR(S107) public keyword parameters, defaults and introspection must stay compatible.
    """Export one native report and atomically publish its static hot-path view."""
    return _BundleGenerator(**locals()).run()


_LOCAL_OUTPUT_RULE = ". It must be new, empty or an earlier bundle, which is replaced."


def _argument_parser(analyzer=None, *, program=None, output_rule=_LOCAL_OUTPUT_RULE, sqlite_export=True):
    """Build the command line of the generator, or of a command that extends it.

    The analyzer command passes its entry point; a command that wraps this one
    names itself, states its own rule for an existing output folder and says
    whether it accepts a supplied SQLite export.
    """
    parser = argparse.ArgumentParser(
        prog=program or ("ovperf analyze" if analyzer else "ovperf-profile-generator"),
        description="Build an offline per-frame hot-path view from an .nsys-rep capture.",
    )
    parser.add_argument("report", type=Path, nargs="?", help="Nsight Systems capture (.nsys-rep) to convert.")
    parser.set_defaults(retry_ai=False, ai_policy_json=None)
    output_help = "Bundle folder to write" + (" (default: <capture>.hot-path beside the capture)" if analyzer is None else "")
    parser.add_argument("--output", type=Path, required=analyzer is not None, help=output_help + output_rule)
    if analyzer is not None:
        parser.add_argument("--model", help="AI analysis model identifier.")
        parser.add_argument("--retry-ai", action="store_true", help="Retry a saved unavailable AI analysis.")
        parser.add_argument("--ai-policy-json", help=argparse.SUPPRESS)
    parser.add_argument("--nsys", type=Path, help="Nsight Systems CLI used for the SQLite export (default: nsys on PATH).")
    if sqlite_export:
        parser.add_argument("--sqlite-export",type=Path,help="Reuse a verified read-only Nsight SQLite export.")
        parser.add_argument("--sqlite-export-provenance",type=Path,help="Capture/export hash provenance with include_json=true.")
    else:
        parser.set_defaults(sqlite_export=None,sqlite_export_provenance=None)
    parser.add_argument("--source-attribution", type=Path,
                        help="Source-attribution evidence file (ovperf-source-attribution-v1); "
                             "this release verifies it but adds no source links.")
    parser.add_argument("--process", help="PID, global PID, or process-name filter")
    parser.add_argument("--start-ns", type=int, help="Start of the time window, in capture nanoseconds (use with --end-ns).")
    parser.add_argument("--end-ns", type=int, help="End of the time window, in capture nanoseconds (exclusive).")
    parser.add_argument("--max-events", type=int, help="Maximum NVTX events to read (default: no limit).")
    parser.add_argument("--max-samples", type=int, help="Maximum CPU samples (default: no limit for version 3, 250,000 for version 2).")
    parser.add_argument("--max-windows", type=int, help="Maximum analysis windows (default: no limit for version 3, 2,000 for version 2).")
    parser.add_argument("--bundle-version", type=int, choices=(2, 3), default=3,
                        help="Bundle format: 3 (default) or the legacy 2.")
    from .profile_common import WINDOW_RETENTION_POLICIES
    parser.add_argument("--window-retention", choices=WINDOW_RETENTION_POLICIES, default='legacy',
                        help="Occurrences kept per group: legacy (default) or median-neighbors-v1 (version 3 only).")
    parser.add_argument("--boundary-domain", help="NVTX domain of the ranges that delimit windows (use with --boundary-range).")
    parser.add_argument("--boundary-range", help="NVTX range name that delimits windows (use with --boundary-domain).")
    from .profile_ai_contract import TOTAL_SECONDS
    parser.add_argument("--max-seconds", type=int, default=TOTAL_SECONDS if analyzer else DEFAULT_MAX_SECONDS,
                        help="Time limit for the whole generation, in seconds (default: %(default)s).")
    parser.add_argument("--max-memory-bytes", type=int, default=DEFAULT_MAX_MEMORY_BYTES,
                        help="Resident-memory limit of the export and generation processes, in bytes (default: %(default)s).")
    parser.add_argument("--max-output-bytes", type=int, default=DEFAULT_MAX_OUTPUT_BYTES,
                        help="Size limit of the written bundle, in bytes (default: %(default)s).")
    parser.add_argument("--max-temp-bytes", type=int, default=DEFAULT_MAX_TEMP_BYTES,
                        help="Limit of temporary disk use (SQLite export and scratch), in bytes (default: %(default)s).")
    parser.add_argument("--report-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--context-json", help=argparse.SUPPRESS)
    parser.add_argument("--representation-policy", default="auto", help=argparse.SUPPRESS)
    return parser


def _capture_context(context_json):
    try:
        context = json.loads(context_json) if context_json else {}
    except json.JSONDecodeError as exc:
        raise HotPathError(f"invalid capture context: {exc}") from exc
    if not isinstance(context, dict):
        raise HotPathError("capture context must be a JSON object")
    return context


def _check_local_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Report option values that generation would refuse as usage errors (status 2).

    These are the generator's own checks, run before any work starts; failures
    found while working are reported with status 1.
    """
    from .profile_common import _validate_count_limits, validate_window_retention
    try:
        _validate_boundary_request(args.start_ns, args.end_ns, args.boundary_domain, args.boundary_range)
        validate_window_retention(args.window_retention, args.bundle_version)
        _validate_count_limits(args.max_events, args.max_samples, args.max_windows)
    except ValueError as exc:
        parser.error(str(exc))
    if args.start_ns is not None and args.end_ns is not None and args.start_ns >= args.end_ns:
        parser.error("--start-ns must be less than --end-ns")
    if (args.sqlite_export is None) != (args.sqlite_export_provenance is None):
        parser.error("--sqlite-export and --sqlite-export-provenance must be given together")
    if min(args.max_seconds, args.max_memory_bytes, args.max_output_bytes, args.max_temp_bytes) < 1:
        parser.error("time, memory, output and temporary-disk limits must be positive")


def _runtime_error(parser: argparse.ArgumentParser, message: str) -> int:
    """Report a failure after the arguments were accepted: one line, status 1."""
    print(f"{parser.prog}: error: {' '.join(message.split())}", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None, *, analyzer=None) -> int:
    parser = _argument_parser(analyzer)
    args = parser.parse_args(argv)
    if args.report is None:
        parser.error("the capture (.nsys-rep) argument is required")
    # One-line errors with status 1 are the ovperf-profile-generator command's
    # contract; the analyzer keeps its usage errors.
    one_line_errors = analyzer is None
    if one_line_errors:
        _check_local_arguments(parser, args)
    try:
        context = _capture_context(args.context_json)
        output = (analyzer or generate_hot_path_bundle)(
            args.report,
            args.output,
            **({"model": args.model} if analyzer else {}),
            sqlite_export=args.sqlite_export,
            sqlite_export_provenance=args.sqlite_export_provenance,
            nsys=args.nsys,
            process=args.process,
            start_ns=args.start_ns,
            end_ns=args.end_ns,
            max_events=args.max_events,
            max_samples=args.max_samples,
            max_windows=args.max_windows,
            bundle_version=args.bundle_version,
            window_retention=args.window_retention,
            representation_policy=args.representation_policy,
            boundary_domain=args.boundary_domain,
            boundary_range=args.boundary_range,
            context=context,
            ai_policy=json.loads(args.ai_policy_json) if args.ai_policy_json else None,
            source_attribution=args.source_attribution,
            report_root=args.report_root,
            retry_ai=args.retry_ai,
            max_seconds=args.max_seconds,
            max_memory_bytes=args.max_memory_bytes,
            max_output_bytes=args.max_output_bytes,
            max_temp_bytes=args.max_temp_bytes,
        )
    except MemoryError:
        message = f"memory limit exceeded ({args.max_memory_bytes} bytes)"
        if one_line_errors:
            return _runtime_error(parser, message)
        parser.error(message)
    except (OSError, ValueError, RuntimeError, ImportError, sqlite3.Error) as exc:
        if one_line_errors:
            return _runtime_error(parser, str(exc) or type(exc).__name__)
        if not isinstance(exc, (ValueError, RuntimeError, ImportError)):
            raise
        parser.error(str(exc))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
