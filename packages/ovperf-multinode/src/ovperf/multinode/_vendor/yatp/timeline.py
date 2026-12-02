# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compact, row-indexed spans for the standalone canvas viewer."""

from array import array
import base64
from collections import defaultdict
import heapq
import os
from pathlib import Path
import sys
import tempfile

from .capture import write_json


def _encoded(values):
    if sys.byteorder != "little":
        values.byteswap()
    return base64.b64encode(values.tobytes()).decode("ascii")


def write_store(path, data):
    """Write immutable columns for bounded server-side range queries."""
    binary = path.with_suffix(".timeline.bin")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            for key in data["columns"]:
                output.write(base64.b64decode(data["columns"][key]))
            if "thread_index" in data:
                output.write(base64.b64decode(data["thread_index"]))
            output.flush()
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, binary)
    metadata = {key: value for key, value in data.items() if key not in ("columns", "thread_index", "enrichment")}
    write_json(path.with_suffix(".timeline.json"), metadata)


def _lanes(events):
    """Pack (span, value-index) pairs into nonoverlapping display rows."""
    active, free, lanes = [], [], []
    for span, index in sorted(events, key=lambda event: (event[0].mono_start_ns, -event[0].mono_end_ns)):
        while active and active[0][0] <= span.mono_start_ns:
            _, row = heapq.heappop(active)
            heapq.heappush(free, row)
        if free:
            row = heapq.heappop(free)
        else:
            row = len(lanes)
            lanes.append([])
        lanes[row].append((span, index))
        # Equal-time instant events need separate hit targets as well.
        heapq.heappush(active, (max(span.mono_end_ns, span.mono_start_ns + 1), row))
    return lanes


def timeline_data(spans, ticks, anchor_name, metrics=()):
    """Store each record once; frame membership is derived only on selection.

    Each row contains nonoverlapping intervals sorted by start. This permits
    binary-search culling and pixel-sized jumps in either layout.
    Timestamps use a relative origin before conversion to browser numbers.
    """
    origin = min((span.mono_start_ns for span in spans), default=0)
    groups = defaultdict(list)
    for span in spans:
        groups[(span.source, span.lane, span.pid or "")].append((span, None))
    names, threads = {}, {}
    columns = {"start": array("d"), "duration": array("d"),
               "sim": array("q"), "name": array("I"), "thread": array("I")}
    rows, thread_rows = [], []
    thread_groups = defaultdict(list)
    thread_index = array("I")
    for (source, producer, pid), events in sorted(groups.items()):
        label = " · ".join(filter(None, (source, producer, pid)))
        for lane in _lanes(events):
            rows.append(dict(label=label, producer=producer, source=source,
                             pid=pid, offset=len(columns["start"]), count=len(lane)))
            for span, _ in lane:
                tid = "" if span.tid is None else str(span.tid)
                thread_groups[(source, producer, pid, tid)].append((span, len(columns["start"])))
                columns["start"].append((span.mono_start_ns - origin) / 1e6)
                columns["duration"].append(span.duration_ms)
                columns["sim"].append(span.sim_time_ns)
                columns["name"].append(names.setdefault(span.name, len(names)))
                columns["thread"].append(threads.setdefault(tid, len(threads)))
    for (source, producer, pid, tid), events in sorted(thread_groups.items()):
        label = " · ".join(filter(None, (source, producer, pid, "thread " + (tid or "unknown"))))
        for lane in _lanes(events):
            thread_rows.append(dict(label=label, producer=producer, source=source,
                                    pid=pid, thread=threads[tid],
                                    offset=len(thread_index), count=len(lane)))
            thread_index.extend(index for _, index in lane)
    extent = [0, max((span.mono_end_ns - origin for span in spans), default=0) / 1e6]
    return dict(
        total=len(spans), extent=extent,
        origin=str(origin), names=list(names), threads=list(threads), rows=rows, anchor=anchor_name,
        thread_rows=thread_rows, thread_index=_encoded(thread_index),
        columns={name: _encoded(values) for name, values in columns.items()},
        frames=[[tick.index, (tick.control.mono_start_ns - origin) / 1e6,
                 tick.duration_ms, str(tick.sim_time_ns_start),
                 (tick.control.mono_end_ns - origin) / 1e6] for tick in ticks],
        metrics=[[(metric.mono_time_ns - origin) / 1e6, metric.producer,
                  metric.kind, metric.name, metric.value, metric.unit,
                  str(metric.sim_time_ns)] for metric in metrics if metric.kind != "value"],
    )
