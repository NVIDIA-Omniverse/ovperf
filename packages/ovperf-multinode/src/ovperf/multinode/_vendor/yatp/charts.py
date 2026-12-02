# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Application-neutral series and lazy canvas charts aligned to selected frames."""

from dataclasses import dataclass
from bisect import bisect_left
import html
import json
from typing import Literal

from .metrics import _number


@dataclass(frozen=True)
class Point:
    frame: float
    value: float
    description: str


@dataclass(frozen=True)
class Series:
    title: str
    unit: str
    style: Literal["line", "points", "bars"]
    points: list[Point]
    source: str = ""


def frame_series(ticks):
    durations, rates, ratios = [], [], []
    for tick in ticks:
        description = f"Frame {tick.index} · sim_time_ns={tick.sim_time_ns_start}"
        durations.append(Point(tick.index, tick.duration_ms, description))
    for first, last in zip(ticks, ticks[1:]):
        wall_s = (last.control.mono_start_ns - first.control.mono_start_ns) / 1e9
        if wall_s <= 0:
            continue
        description = f"Frame {first.index} → {last.index} · wall interval {_number(wall_s)} s"
        rates.append(Point(first.index, 1 / wall_s, description))
        if 0 <= first.sim_time_ns_start <= last.sim_time_ns_start:
            ratios.append(Point(first.index,
                                (last.sim_time_ns_start - first.sim_time_ns_start) / 1e9 / wall_s,
                                description))
    return [Series("Frame duration", "ms", "line", durations),
            Series("Frames/s", "frames/s", "line", rates),
            Series("Simulation-to-real", "×", "line", ratios)]


def metric_series(metrics, ticks):
    streams = {}
    for metric in metrics:
        if metric.kind == "value":
            continue
        key = (metric.producer, metric.name, metric.kind, metric.unit)
        streams.setdefault(key, []).append(metric)
    series = []
    for (producer, name, kind, unit), samples in sorted(streams.items()):
        samples.sort(key=lambda m: m.mono_time_ns)
        times = [m.mono_time_ns for m in samples]
        throughput = kind == "counter" and unit in ("outputs", "bytes")
        points = []
        for index, tick in enumerate(ticks):
            start, end = tick.control.mono_start_ns, tick.control.mono_end_ns
            if throughput:
                if index + 1 == len(ticks):
                    continue
                end = ticks[index + 1].control.mono_start_ns
            selected = samples[bisect_left(times, start):bisect_left(times, end)]
            if kind == "counter" and selected:
                total = sum(m.value for m in selected)
                if throughput:
                    wall_s = (end - start) / 1e9
                    factor = 8 / 1e9 if unit == "bytes" else 1
                    points.append(Point(tick.index, total * factor / wall_s,
                                        f"Frame {tick.index} → {ticks[index + 1].index} · "
                                        f"{_number(total)} {unit} / {_number(wall_s)} s"))
                else:
                    points.append(Point(tick.index + .5, total,
                                        f"Frame {tick.index} · {len(selected)} recorded increments"))
            elif kind == "gauge":
                for metric in selected:
                    points.append(Point(tick.index + (metric.mono_time_ns - start) / (end - start),
                                        metric.value,
                                        f"Frame {tick.index} · mono_time_ns={metric.mono_time_ns} · "
                                        f"sim_time_ns={metric.sim_time_ns}"))
        if points:
            if throughput:
                title, rate_unit = (("Payload throughput", "Gbps") if unit == "bytes"
                                    else ("Output throughput", "outputs/s"))
                series.append(Series(title, rate_unit, "line", points, f"{producer} · {name}"))
            else:
                series.append(Series(f"{producer} · {name} · {kind}", unit,
                                     "bars" if kind == "counter" else "points", points))
    return series


def series_html(series, frame_count):
    points = series.points
    if not points:
        return ""
    if len(points) == 1:
        return '<p class="series-value">' + " · ".join(
            f'<span title="{html.escape(point.description)}"><strong>{_number(point.value)}</strong> '
            f'{html.escape(series.unit)}</span>' for point in points
        ) + " <small>(single frame or timestamp; no chart)</small></p>"

    payload = json.dumps({"unit": series.unit, "style": series.style,
                          "frames": frame_count,
                          "points": [[point.frame, point.value, point.description] for point in points]},
                         separators=(",", ":")).replace("<", "\\u003c")
    return (f'<div class="series-chart" aria-label="{html.escape(series.title)}">'
            f'<script type="application/json">{payload}</script>'
            '<noscript>Enable JavaScript to view the chart.</noscript></div>')


def charts_html(metrics, ticks):
    if not ticks:
        return ""
    duration, *derived = frame_series(ticks)
    charts = ['<section id="charts" class="panel"><h2>Frame duration</h2>',
              series_html(duration, len(ticks)),
              '<p class="section-note">Frame-aligned charts show when activity happened, not which frame caused it. '
              'Throughput uses recorded output or byte totals between adjacent frame starts, divided by elapsed wall time. '
              'Gbps measures payload, not network wire traffic. The final frame has no rate interval. '
              'Gauges show recorded points; other counters show per-frame totals. '
              'Missing samples stay blank. Hover for values; raw records remain in frame details.</p>']
    for series in [*derived, *metric_series(metrics, ticks)]:
        if series.points:
            source = f'<small class="chart-source">{html.escape(series.source)}</small>' if series.source else ""
            charts.append(f'<details class="metric-chart"><summary>{html.escape(series.title)} '
                          f'({html.escape(series.unit)}){source}</summary>{series_html(series, len(ticks))}</details>')
    return "".join(charts) + "</section>"
