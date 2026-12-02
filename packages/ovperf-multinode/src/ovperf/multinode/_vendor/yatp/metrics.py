# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Metric records and summaries over the selected frame interval."""

from dataclasses import dataclass
import html
import math
import re


RE_METRIC = re.compile(
    r"\[(?P<producer>\S+)-metric\] kind=(?P<kind>counter|gauge|value) "
    r"name=(?P<name>\S+) sim_time_ns=(?P<sim>-?\d+) "
    r"mono_time_ns=(?P<mono>\d+) "
    r"value=(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?) "
    r"unit=(?P<unit>\S+)"
)


@dataclass(frozen=True)
class Metric:
    producer: str
    kind: str
    name: str
    sim_time_ns: int
    mono_time_ns: int
    value: float
    unit: str


def parse_metrics(text: str) -> list[Metric]:
    metrics = []
    for line in text.splitlines():
        match = RE_METRIC.search(line)
        if not match:
            continue
        try:
            value = float(match["value"])
            if not math.isfinite(value) or (match["kind"] == "counter" and value < 0):
                continue
            metrics.append(Metric(match["producer"], match["kind"], match["name"],
                                  int(match["sim"]), int(match["mono"]), value, match["unit"]))
        except ValueError:
            continue
    return metrics


def summarize_metrics(metrics, ticks):
    """Keep capture values separate from selected start-to-start aggregates."""
    values = {}
    for metric in metrics:
        if metric.kind == "value":
            key = (metric.producer, metric.name, metric.unit)
            if key not in values or metric.mono_time_ns >= values[key].mono_time_ns:
                values[key] = metric
    summary = {"wall_s": None, "sim_to_real": None, "anchors_per_s": None,
               "outputs_per_s": None, "gbps": None, "streams": [], "gauges": [],
               "values": [values[key] for key in sorted(values)]}
    if len(ticks) < 2:
        return summary
    first, last = ticks[0].control, ticks[-1].control
    wall_s = (last.mono_start_ns - first.mono_start_ns) / 1e9
    if wall_s <= 0:
        return summary
    summary["wall_s"] = wall_s
    summary["anchors_per_s"] = (len(ticks) - 1) / wall_s
    if first.sim_time_ns >= 0 and last.sim_time_ns >= first.sim_time_ns:
        summary["sim_to_real"] = (last.sim_time_ns - first.sim_time_ns) / 1e9 / wall_s
    streams = {}
    gauges = {}
    for metric in metrics:
        if not first.mono_start_ns <= metric.mono_time_ns < last.mono_start_ns:
            continue
        if metric.kind == "counter" and metric.unit in ("outputs", "bytes"):
            stream = streams.setdefault((metric.producer, metric.name), {})
            stream[metric.unit] = stream.get(metric.unit, 0) + metric.value
        elif metric.kind == "gauge":
            gauges.setdefault((metric.producer, metric.name, metric.unit), []).append(metric.value)
    for (producer, name), totals in sorted(streams.items()):
        summary["streams"].append({
            "producer": producer, "name": name, **totals,
            "outputs_per_s": totals["outputs"] / wall_s if "outputs" in totals else None,
            "gbps": totals["bytes"] * 8 / wall_s / 1e9 if "bytes" in totals else None,
        })
    for (producer, name, unit), values in sorted(gauges.items()):
        summary["gauges"].append({"producer": producer, "name": name, "unit": unit,
                                  "count": len(values), "mean": sum(values) / len(values),
                                  "min": min(values), "max": max(values)})
    for rate in ("outputs_per_s", "gbps"):
        values = [stream[rate] for stream in summary["streams"] if stream[rate] is not None]
        if values:
            summary[rate] = sum(values)
    return summary


def _number(value):
    return "unavailable" if value is None else f"{value:.6g}"


def headline_metrics(summary):
    """Project capture-level values without recomputing report aggregates."""
    metrics = [
        {"label": label, "value": summary[key], "unit": unit}
        for key, label, unit in (
            ("sim_to_real", "Simulation-to-real", "×"),
            ("outputs_per_s", "Outputs/s", ""),
            ("gbps", "Payload Gbps", ""),
        )
        if summary[key] is not None
    ]
    for metric in summary["values"]:
        metrics.append({"label": f"{metric.producer} · {metric.name}",
                        "value": metric.value, "unit": metric.unit})
    return metrics


def metrics_html(summary):
    values = "".join(
        f'<div class="metric-row"><dt>{html.escape(metric.producer)} · {html.escape(metric.name)}</dt>'
        f'<dd><strong>{_number(metric.value)}</strong>'
        f'<span class="metric-unit">{html.escape(metric.unit)}</span></dd></div>'
        for metric in summary["values"]
    )
    summary_rows = "".join(
        f'<div class="metric-row"><dt>{label}</dt><dd><strong>{_number(value)}</strong>'
        f'<span class="metric-unit">{unit if value is not None else ""}</span></dd></div>'
        for label, value, unit in (
            ("Simulation-to-real", summary["sim_to_real"], "×"),
            ("Frames/s", summary["anchors_per_s"], ""),
            ("Total outputs/s", summary["outputs_per_s"], ""),
            ("Total Gbps", summary["gbps"], ""),
            ("Rate window", summary["wall_s"], "s"),
        )
    )
    rows = []
    for stream in summary["streams"]:
        rows.append("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in (
            stream["producer"], stream["name"], _number(stream.get("outputs")),
            _number(stream.get("bytes")), _number(stream["outputs_per_s"]), _number(stream["gbps"]))) + "</tr>")
    gauge_rows = []
    for gauge in summary["gauges"]:
        gauge_rows.append("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in (
            gauge["producer"], gauge["name"], gauge["unit"], gauge["count"],
            _number(gauge["mean"]), _number(gauge["min"]), _number(gauge["max"]))) + "</tr>")
    return f"""<section id="metrics" class="panel">
<h2>Capture metrics</h2>
<div class="metric-layout">
<dl class="metric-list">{summary_rows}{values}</dl>
<div class="metric-breakdown">
<table class="spans"><thead><tr><th>producer</th><th>stream</th><th>outputs</th>
<th>bytes</th><th>outputs/s</th><th>Gbps</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<h3>Gauge samples</h3>
<table class="spans"><thead><tr><th>producer</th><th>name</th><th>unit</th>
<th>count</th><th>mean</th><th>min</th><th>max</th></tr></thead><tbody>{''.join(gauge_rows)}</tbody></table>
</div>
</div>
<p class="section-note">Capture values are supplied by their producers, independently of frame selection.
Rates and gauges use the interval from the first selected anchor start up to
the last selected anchor start. Fewer than two anchors makes rates unavailable.</p>
</section>"""
