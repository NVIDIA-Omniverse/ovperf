# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resource series of a long run: an inline overview plus full-resolution chunk artifacts.

A timeline's host series (CPU, RAM, GPU, VRAM per component and node) sampled every
0.1 s over a long multi-host run outgrow what the dashboard reads in one artifact
(16 MiB). Beyond ``INLINE_SERIES_POINTS`` points, every series keeps an inline
overview: per bin of ``factor`` sample periods, its lowest and highest sample (at
their own times) and the first missing sample, so peaks and gaps survive. Its full
points move to chunk artifacts of consecutive time windows of about
``SERIES_CHUNK_POINTS`` points, which the dashboard reads for the window it shows.

An overview series records ``overview``: its ``bin_s``, the sampling ``period_s`` of
the full points and their count; its own ``period_s`` is two bins, the most an
overview point can follow the previous one without a missing sample between them.
The timeline's ``series_chunks`` lists each chunk's window, point count and artifact;
a new chunk holds, per host, every series' full points in ``[start_s, end_s)`` (the
last chunk includes its end). After a stored clock correction, bounds describe the
inclusive extent of its retained points and may overlap adjacent chunks; artifact
and per-series point order are preserved.

``python -m ovperf.multinode.series RUN_DIR`` splits the series of stored timelines
under ``RUN_DIR`` the same way, registering the chunks in their run report.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import stat
import sys

INLINE_SERIES_POINTS = 200_000
SERIES_CHUNK_POINTS = 200_000


def _period(series: dict) -> float:
    points = series["points"]
    if series.get("period_s"):
        return series["period_s"]
    if len(points) < 2:
        return 1.0
    return (points[-1][0] - points[0][0]) / max(1, len(points) - 1) or 1.0


def envelope(points: list[list], bin_s: float) -> list[list]:
    """Per bin of ``bin_s``: the first missing sample, the lowest and the highest sample, in time order."""
    out: list[list] = []
    current, picked = None, {}

    def flush():
        out.extend(sorted({id(p): p for p in picked.values()}.values(), key=lambda p: p[0]))

    for point in points:
        index = math.floor(point[0] / bin_s)
        if index != current:
            flush()
            current, picked = index, {}
        if point[1] is None:
            picked.setdefault("missing", point)
            continue
        if "low" not in picked or point[1] < picked["low"][1]:
            picked["low"] = point
        if "high" not in picked or point[1] > picked["high"][1]:
            picked["high"] = point
    flush()
    return out


def _overview(series: dict, factor: int) -> dict:
    """A series' overview: its envelope per bin of ``factor`` sample periods."""
    points, period = series["points"], _period(series)
    bin_s = period * factor
    return {**series, "period_s": 2 * bin_s, "points": envelope(points, bin_s),
            "overview": {"bin_s": bin_s, "period_s": series.get("period_s"), "points": len(points)}}


def _cut(points: list[list], duration_s: float, count: int) -> list[list[list]]:
    """``points`` per chunk of ``count`` equal windows of ``duration_s`` (outliers to the first or last)."""
    cut = [[] for _ in range(count)]
    for point in points:
        cut[min(count - 1, max(0, int(point[0] / duration_s * count)) if duration_s > 0 else 0)].append(point)
    return cut


def split_series(hosts: list[dict], duration_s: float, *, inline: int = INLINE_SERIES_POINTS,
                 chunk: int = SERIES_CHUNK_POINTS) -> tuple[list[dict], list[dict] | None, list[dict]]:
    """``(hosts, index, chunks)``: the hosts unchanged with ``None`` and no chunks when their series hold at most
    ``inline`` points; else copies with overview series, the chunk index (``artifact`` left to the caller) and the
    chunk documents."""
    total = sum(len(series["points"]) for host in hosts for series in host.get("series", []))
    if total <= inline:
        return hosts, None, []
    factor = math.ceil(2 * total / inline)  # An overview keeps at most two points (plus a missing one) per bin.
    count = math.ceil(total / chunk)
    edges = [duration_s * i / count for i in range(count + 1)]
    chunks = [{"schema_version": 1, "start_s": edges[i], "end_s": edges[i + 1], "hosts": []} for i in range(count)]
    overview_hosts = []
    for host in hosts:
        rows = [{"id": host["id"], "series": []} for _ in chunks]
        series_out = []
        for series in host.get("series", []):
            series_out.append(_overview(series, factor))
            for row, part in zip(rows, _cut(series["points"], duration_s, count)):
                row["series"].append({"id": series["id"], "points": part})
        overview_hosts.append({**host, "series": series_out})
        for document, row in zip(chunks, rows):
            document["hosts"].append(row)
    index = [{"start_s": c["start_s"], "end_s": c["end_s"],
              "points": sum(len(s["points"]) for h in c["hosts"] for s in h["series"])} for c in chunks]
    return overview_hosts, index, chunks


def split_stored(timeline_path: Path) -> int:
    """Split one stored timeline's series in place (chunks beside it, registered in the run report); returns the
    number of chunks written, 0 when the timeline is small enough or already split."""
    from ovperf.multinode.relink import _write, register, split

    timeline = json.loads(timeline_path.read_text())
    if timeline.get("series_chunks"):
        return 0
    hosts, index, chunks = split_series(timeline["hosts"], timeline["duration_s"])
    if not index:
        return 0
    prefix, repetition = split(timeline_path)
    base, written = timeline_path.parent, {}
    for number, (entry, document) in enumerate(zip(index, chunks), start=1):
        name = f"{prefix}-series-{repetition}-{number}.json"
        written[name] = json.dumps(document, allow_nan=False)
        entry["artifact"] = f"{base.parent.name}/{base.name}/{name}"  # The recorder's <report>/artifacts/<test>/ layout.
    mode = stat.S_IMODE(timeline_path.stat().st_mode)  # The chunks are readable by whoever reads the timeline.
    for name, content in written.items():  # Chunks first, then the timeline naming them, then the report.
        _write(base / name, content, mode=mode)
    _write(timeline_path, json.dumps({**timeline, "hosts": hosts, "series_chunks": index}, allow_nan=False))
    register(base, re.compile(rf"{re.escape(prefix)}-series-{re.escape(repetition)}-\d+\.json"), written)
    return len(written)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m ovperf.multinode.series",
                                     description="Split the resource series of a run's long stored timelines into an "
                                                 "inline overview and chunk artifacts registered in its report.")
    parser.add_argument("run", type=Path, help="a stored run directory (its timelines are found below it)")
    args = parser.parse_args(argv)
    if not args.run.is_dir():
        print(f"{parser.prog}: {args.run}: no such run directory", file=sys.stderr)
        return 2
    from ovperf.multinode.relink import OutsideRun, run_report

    try:  # Before anything of the run is read or written: its report must be a regular file inside it.
        run_report(args.run)
    except FileNotFoundError:
        print(f"{parser.prog}: {args.run}: not a stored run (no ovperf-report.json)", file=sys.stderr)
        return 2
    except (OSError, OutsideRun) as error:
        detail = error.strerror if isinstance(error, OSError) and error.strerror else str(error)
        print(f"{parser.prog}: {args.run}: {detail}", file=sys.stderr)
        return 2
    for timeline, resolved in _timelines(args.run):
        try:
            count = split_stored(resolved)
        except (OSError, ValueError) as error:  # An unwritable run or an unreadable timeline: one line, named by it.
            detail = error.strerror if isinstance(error, OSError) and error.strerror else str(error)
            print(f"{parser.prog}: {timeline}: {detail}", file=sys.stderr)
            return 2
        print(f"{timeline}: {count} series chunk(s)" if count else f"{timeline}: unchanged")
    return 0


def _timelines(run_dir: Path) -> list[tuple[Path, Path]]:
    """Each stored timeline under ``run_dir`` as found and as resolved, the run directory resolved once: a timeline
    (or a symlink to one) resolving outside it is skipped, so only files inside the given run are rewritten."""
    root = run_dir.resolve()
    found = []
    for timeline in sorted(run_dir.rglob("*-timeline-*.json")):
        resolved = timeline.resolve()
        if not resolved.is_relative_to(root):
            print(f"{timeline}: skipped, outside {run_dir}", file=sys.stderr)
            continue
        found.append((timeline, resolved))
    return found


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
