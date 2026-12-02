# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded viewport reads from immutable columnar timeline stores."""

import base64
import json
import math
import mmap
import struct


def query_timeline(metadata_path, binary_path, query):
    """Return HTTP status and JSON data without loading the span store."""
    required = {"start", "end", "row_start", "row_end", "pixels"}
    if set(query) - required - {"detail", "layout"} or not required <= set(query) or any(len(v) != 1 for v in query.values()):
        return 400, {"error": "Provide start, end, row_start, row_end and pixels once; optional detail=1 and layout=collapsed or thread."}
    try:
        start, end = float(query["start"][0]), float(query["end"][0])
        first, stop, pixels = (int(query[key][0]) for key in ("row_start", "row_end", "pixels"))
        detail = query.get("detail", ["0"])[0]
        layout = query.get("layout", ["collapsed"])[0]
        if layout not in ("collapsed", "thread"):
            raise ValueError("Require layout=collapsed or thread")
        if not math.isfinite(start) or not math.isfinite(end) or not math.isfinite(end - start) or end < start or (end == start and detail != "1"):
            raise ValueError("Require finite start < end; detail=1 also permits an empty interval")
        if first < 0 or stop < first or not 1 <= pixels <= 2000 or detail not in ("0", "1"):
            raise ValueError("Require 0 <= row_start <= row_end, pixels 1..2000, and detail=0 or 1")
        if detail == "0" and stop - first > 256:
            raise ValueError("Viewport requests support at most 256 rows")
    except (ValueError, OverflowError) as error:
        return 400, {"error": str(error)}
    try:
        metadata = json.loads(metadata_path.read_text())
        indexed = layout == "thread"
        has_index = "thread_rows" in metadata
        if indexed and not has_index:
            return 400, {"error": "Thread layout is unavailable; regenerate the report"}
        rows, total = metadata["thread_rows" if indexed else "rows"], metadata["total"]
        # Older reports kept thread identity on rows instead of individual spans.
        has_threads = "threads" in metadata
        if stop > len(rows):
            return 400, {"error": "row_end exceeds the timeline row count"}
        with binary_path.open("rb") as stream:
            column_bytes = (32 if has_threads else 28) * total
            if stream.seek(0, 2) != column_bytes + (4 * total if has_index else 0):
                return 503, {"error": "Timeline store is incomplete; regenerate the report"}
            if total == 0:
                status, payload = 200, {"rows": rows, "columns": {key: "" for key in ("start", "duration", "sim", "name")}, "total": 0, "sampled": False}
            else:
                with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
                    status, payload = _query(data, rows, total, start, end, first, stop, pixels, detail == "1", has_threads, column_bytes if indexed else None)
            if detail == "1" and status == 200:
                payload["metrics"] = [metric for metric in metadata.get("metrics", []) if start <= metric[0] < end]
            return status, payload
    except (OSError, ValueError, KeyError, TypeError, struct.error):
        return 503, {"error": "Timeline store is unavailable; regenerate the report"}


def _query(data, rows, total, start, end, first, stop, pixels, detail, has_threads=False, index_offset=None):
    def value_index(index):
        if index_offset is None:
            return index
        value = struct.unpack_from("<I", data, index_offset + index * 4)[0]
        if value >= total:
            raise ValueError("Invalid thread index")
        return value

    def stamp(index):
        return struct.unpack_from("<d", data, value_index(index) * 8)[0]

    def lower_bound(lo, hi, value):
        while lo < hi:
            mid = (lo + hi) // 2
            if stamp(mid) < value:
                lo = mid + 1
            else:
                hi = mid
        return lo

    ranges, matched = {}, 0
    for row_index in range(first, stop):
        row = rows[row_index]
        begin, limit = row["offset"], row["offset"] + row["count"]
        if not 0 <= begin <= limit <= total:
            raise ValueError("Invalid row extent")
        lo, hi = lower_bound(begin, limit, start), lower_bound(begin, limit, end)
        if end > start and lo > begin:
            predecessor = lo - 1
            duration = struct.unpack_from("<d", data, total * 8 + value_index(predecessor) * 8)[0]
            if stamp(predecessor) + duration > start:
                lo = predecessor
        matched += hi - lo
        ranges[row_index] = (lo, hi)
    if detail and matched > 100_000:
        return 413, {"error": "Frame details exceed 100000 spans; select fewer frames"}

    offsets = {"start": (0, 8), "duration": (total * 8, 8),
               "sim": (total * 16, 8), "name": (total * 24, 4)}
    if has_threads:
        offsets["thread"] = (total * 28, 4)
    columns = {key: bytearray() for key in offsets}
    result_rows, retained = [], 0
    for row_index, row in enumerate(rows):
        result = {**row, "offset": retained, "count": 0}
        if row_index in ranges:
            lo, hi = ranges[row_index]
            indices = []
            if detail or hi - lo <= pixels * 2:
                indices = range(lo, hi)
            else:
                while lo < hi:
                    indices.append(lo)
                    # Jump across starts sharing a pixel, preserving both ends.
                    bucket = max(0, math.floor((stamp(lo) - start) / (end - start) * pixels))
                    boundary = start + (bucket + 1) / pixels * (end - start)
                    next_index = max(lo + 1, lower_bound(lo + 1, hi, boundary))
                    if next_index > lo + 1:
                        indices.append(next_index - 1)
                    lo = next_index
            for index in indices:
                index = value_index(index)
                for key, (offset, size) in offsets.items():
                    position = offset + index * size
                    columns[key].extend(data[position:position + size])
            result["count"] = len(indices)
            retained += len(indices)
        result_rows.append(result)
    return 200, {"rows": result_rows,
                 "columns": {key: base64.b64encode(value).decode("ascii") for key, value in columns.items()},
                 "total": matched, "sampled": retained < matched}
