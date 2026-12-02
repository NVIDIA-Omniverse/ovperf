#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build a cross-service HTML timeline from named span logs.

Parses named span records emitted by local processes:

  [<producer>-op] name=<operation> sim_time_ns=<watermark> mono_start_ns=<start> <duration> ms

All producers use CLOCK_MONOTONIC (steady_clock / time.monotonic_ns), which
Docker containers share with the host, so one timeline aligns every lane.

Run ``yatp report --log capture.log --frame-anchor Step --out report.html``.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
import html
import gzip
import json
import os
import re
import sys
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from urllib.parse import quote

from .metrics import headline_metrics, metrics_html, parse_metrics, summarize_metrics
from .charts import charts_html
from .capture import declared_artifact, write_json
from .media import VIDEO_SCRIPT
from .timeline import timeline_data, write_store


RE_NAMED = re.compile(
    r"\[(?P<prefix>\S+)-op\] name=(?P<name>\S+) "
    r"sim_time_ns=(?P<sim>-?\d+) mono_start_ns=(?P<mono>\d+) "
    r"(?P<ms>\d+(?:\.\d+)?) ms"
    r"(?: pid=(?P<pid>\d+) tid=(?P<tid>\d+))?"
)


@dataclass(frozen=True, slots=True)
class Span:
    lane: str
    name: str
    sim_time_ns: int
    mono_start_ns: int
    duration_ms: float
    pid: str | None = None
    tid: str | None = None
    source: str = ""
    line: int = 0
    details: str = ""
    duration_ns: int | None = None
    identity: str | None = None

    @property
    def event_id(self) -> str:
        return self.identity or f"{self.source}:{self.line}"

    @property
    def mono_end_ns(self) -> int:
        return self.mono_start_ns + (self.duration_ns if self.duration_ns is not None else int(self.duration_ms * 1e6))


@dataclass
class Tick:
    index: int
    sim_time_ns_start: int
    control: Span
    spans: list[Span]

    @property
    def duration_ms(self) -> float:
        return self.control.duration_ms


def parse_log(text: str, *, source: str = "", first_line: int = 1) -> list[Span]:
    spans: list[Span] = []
    for number, line in enumerate(text.splitlines(), first_line):
        m = RE_NAMED.search(line)
        if m:
            spans.append(
                Span(
                    lane=sys.intern(m.group("prefix")),
                    name=sys.intern(m.group("name")),
                    sim_time_ns=int(m.group("sim")),
                    mono_start_ns=int(m.group("mono")),
                    duration_ms=float(m.group("ms")),
                    pid=sys.intern(m.group("pid")) if m.group("pid") else None,
                    tid=sys.intern(m.group("tid")) if m.group("tid") else None,
                    source=source,
                    line=number,
                    details=line[m.end():].strip(),
                    duration_ns=int(Decimal(m.group("ms")) * 1000000),
                )
            )
            continue
    return spans


def resolve_log_paths(paths: list[Path]) -> list[tuple[Path, Path]]:
    """Resolve distinct regular-file inputs in command-line order."""
    resolved_paths: list[tuple[Path, Path]] = []
    seen: set[Path] = set()
    for path in paths:
        try:
            resolved = path.resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"cannot resolve --log {path}: {exc}") from exc
        if not resolved.is_file():
            raise ValueError(f"--log {path} is not a regular file")
        if resolved in seen:
            raise ValueError(f"duplicate --log path: {path}")
        seen.add(resolved)
        resolved_paths.append((path, resolved))
    return resolved_paths


def group_ticks(spans: list[Span], *, anchor_name: str, controls=None) -> list[Tick]:
    ordered = sorted(spans, key=lambda s: s.mono_start_ns)
    starts = [s.mono_start_ns for s in ordered]
    if controls is None:
        controls = sorted(
            (s for s in spans if s.name == anchor_name),
            key=lambda s: s.mono_start_ns,
        )
    ticks: list[Tick] = []
    for index, control in enumerate(controls):
        window = ordered[bisect_left(starts, control.mono_start_ns):
                         bisect_left(starts, control.mono_end_ns)]
        ticks.append(
            Tick(
                index=index,
                sim_time_ns_start=control.sim_time_ns,
                control=control,
                spans=sorted(window, key=lambda s: (s.lane, s.mono_start_ns)),
            )
        )
    return ticks


def summarize(ticks: list[Tick]) -> dict[str, float | int]:
    if not ticks:
        return {"ticks": 0}
    durations = [t.duration_ms for t in ticks]
    return {
        "ticks": len(ticks),
        "mean_tick_ms": sum(durations) / len(durations),
        "min_tick_ms": min(durations),
        "max_tick_ms": max(durations),
    }


def _rollup_table(ticks: list[Tick], *, anchor_name: str) -> str:
    """Per-span-name totals across all ticks, sorted by total time."""
    agg: dict[tuple[str, str], list[float]] = {}
    for tick in ticks:
        for span in tick.spans:
            if span.name == anchor_name:
                continue
            agg.setdefault((span.lane, span.name), []).append(span.duration_ms)
    tick_count = max(len(ticks), 1)
    rows = [
        "<tr><th>lane</th><th>name</th><th>count</th><th>total ms</th>"
        "<th>mean ms</th><th>max ms</th><th>ms / tick</th></tr>"
    ]
    for (lane, name), values in sorted(
        agg.items(), key=lambda kv: sum(kv[1]), reverse=True
    ):
        total = sum(values)
        rows.append(
            "<tr>"
            f"<td>{html.escape(lane)}</td>"
            f"<td>{html.escape(name)}</td>"
            f"<td>{len(values)}</td>"
            f"<td>{total:.1f}</td>"
            f"<td>{total / len(values):.3f}</td>"
            f"<td>{max(values):.3f}</td>"
            f"<td>{total / tick_count:.1f}</td>"
            "</tr>"
        )
    return (
        '<table class="spans"><thead>'
        + rows[0]
        + "</thead><tbody>"
        + "".join(rows[1:])
        + "</tbody></table>"
    )


def write_html(
    path: Path,
    ticks: list[Tick],
    *,
    anchor_name: str,
    title: str,
    sources: list[tuple[str, str]],
    metrics=(),
    capture=None,
    capture_dir: Path | None = None,
    spans: list[Span] | None = None,
    standalone: bool = True,
    enrichment=None,
) -> None:
    summary = summarize(ticks)
    metric_summary = summarize_metrics(metrics, ticks)
    if spans is None:
        # Compatibility for Python callers supplying grouped frames.
        spans = list({id(span): span for tick in ticks for span in tick.spans}.values())
    timeline_spans = spans
    if enrichment is not None:
        domains = {source["id"]: source.get("clock_domain", "host") for source in enrichment["sources"]}
        timeline_spans = [span for span in spans
                          if domains.get(span.source, "host") == enrichment["anchor_clock_domain"]]
    payload = timeline_data(timeline_spans, ticks, anchor_name, metrics)
    if enrichment is not None:
        payload["enrichment"] = enrichment
    data = json.dumps(payload,
                      separators=(",", ":")).replace("<", "\\u003c")
    assets = Path(__file__).parent
    charts = charts_html(metrics, ticks) + f'<script>{(assets / "charts.js").read_text()}</script>'

    source_rows = "".join(
        f"<li><code>{html.escape(k)}</code>: <code>{html.escape(v)}</code></li>"
        for k, v in sources
    )
    match_html = ""
    diagnostics = enrichment.get("match_diagnostics", []) if enrichment else []
    if diagnostics:
        match_html = (f'<details><summary>Correlation diagnostics ({len(diagnostics)})</summary>'
                      + '<pre>' + html.escape(json.dumps(diagnostics, indent=2)) + '</pre></details>')
    clock_note = "The timeline uses one capture-relative monotonic clock."
    if enrichment is not None:
        clock_note = ("The continuous timeline and frame metrics use the anchor clock domain "
                      + html.escape(enrichment["anchor_clock_domain"])
                      + ". Related independent-clock events remain available in the enriched panels.")
    capture_html = ""
    video_html = ""
    if capture:
        fields = (("title", "Title"), ("id", "Capture ID"),
                  ("started_at", "Started (UTC)"), ("completed_at", "Completed (UTC)"),
                  ("elapsed_s", "Elapsed seconds"), ("latest_anchor", "Latest frame"),
                  ("latest_sim_time_ns", "Simulation watermark (ns)"), ("error", "Error"))
        state = html.escape(str(capture.get("state", "")))
        capture_html = (
            '<section id="capture" class="panel"><div class="section-heading"><h2>Capture</h2>'
            f'<span class="status" data-state="{state}">{state}</span></div>'
            '<dl class="capture-fields">' + "".join(
                f'<div><dt>{label}</dt><dd>{html.escape(str(capture[field]))}</dd></div>'
                for field, label in fields if capture.get(field) is not None
            ) + "</dl></section>"
        )
        capture_dir = capture_dir or path.parent
        videos = [
            {**artifact, "url": "./" + quote(Path(os.path.relpath(capture_dir / artifact["path"], path.parent)).as_posix())}
            for artifact in capture.get("artifacts", [])
            if declared_artifact(capture_dir, artifact)
            and str(artifact.get("media_type", "")).startswith("video/")
        ]
        if videos:
            video_data = json.dumps({"videos": videos, "title": capture.get("title") or title}).replace("<", "\\u003c")
            video_html = (
                '<section id="capture-video" class="panel"><h2>Capture video</h2>'
                '<div class="media"></div>'
                '<p class="section-note">Playback requires the recorded video files alongside the report.</p></section>'
                f'<script>{VIDEO_SCRIPT}\nconst captureVideo = {video_data};\n'
                'appendCaptureVideo(document.querySelector("#capture-video .media"), '
                'captureVideo.videos, captureVideo.title, artifact => artifact.url);</script>'
            )
    body = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{
    margin: 0; padding: 24px 28px 64px;
    font-family: ui-sans-serif, system-ui, sans-serif;
    background: #0b0d10; color: #e8ecf4;
  }}
  h1 {{ font-size: 22px; margin: 0 0 8px; }}
  h2 {{ font-size: 16px; margin: 0 0 12px; color: #cfd5e3; }}
  .meta, .summary {{ color: #8b93a7; font-size: 13px; margin-bottom: 18px; }}
  .summary strong {{ color: #e8ecf4; }}
  .panel {{
    margin: 18px 0; padding: 20px;
    background: #12151c; border: 1px solid #222833; border-radius: 10px;
  }}
  .section-heading {{ display: flex; align-items: center; gap: 12px; margin-bottom: 16px; }}
  .section-heading h2 {{ margin: 0; }}
  .status {{
    padding: 3px 10px; border-radius: 999px; background: #232b38;
    color: #cfd5e3; font-size: 12px; font-weight: 600; text-transform: capitalize;
  }}
  .status[data-state="completed"] {{ background: #18382d; color: #9bdda2; }}
  .status[data-state="running"] {{ background: #1b304b; color: #a6ccff; }}
  .status[data-state="failed"] {{ background: #42262c; color: #ffaaaa; }}
  .capture-fields {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr));
    gap: 16px 28px; margin: 0;
  }}
  .capture-fields dt {{ color: #9aa3b5; font-size: 12px; margin-bottom: 4px; }}
  .capture-fields dd {{ margin: 0; font-size: 14px; overflow-wrap: anywhere; }}
  #capture-video .media {{ max-width: 800px; }}
  #capture-video video {{ display: block; width: 100%; aspect-ratio: 16 / 9; object-fit: contain; background: #090909; border-radius: 6px; }}
  #capture-video select {{ width: 100%; margin-top: 12px; padding: 8px; font: inherit; color: #e8ecf4; background: #232b38; border: 1px solid #444; border-radius: 5px; }}
  #capture-video .media-label {{ display: block; margin-top: 12px; color: #9aa3b5; overflow-wrap: anywhere; }}
  .metric-list {{ margin: 0; }}
  .metric-layout {{ display: grid; grid-template-columns: minmax(260px, 1fr) minmax(0, 2fr); gap: 32px; }}
  .metric-breakdown {{ overflow-x: auto; }}
  .metric-breakdown h3 {{ font-size: 14px; margin: 24px 0 8px; }}
  @media (max-width: 1000px) {{
    .metric-layout {{ grid-template-columns: minmax(0, 1fr); gap: 16px; }}
  }}
  .metric-row {{
    display: flex; justify-content: space-between; align-items: baseline; gap: 20px;
    padding: 10px 0; border-bottom: 1px solid #222833;
  }}
  .metric-row dt {{ color: #b3bdcf; font-size: 14px; }}
  .metric-row dd {{ margin: 0; text-align: right; font-variant-numeric: tabular-nums; }}
  .metric-row strong {{ font-size: 20px; font-weight: 600; }}
  .metric-unit {{ margin-left: 6px; color: #9aa3b5; font-size: 13px; }}
  .section-note {{ color: #9aa3b5; font-size: 12px; line-height: 1.6; }}
  .tick {{
    margin: 28px 0; padding: 16px 16px 8px;
    background: #12151c; border: 1px solid #222833; border-radius: 10px;
  }}
  details {{ margin: 12px 0 4px; }}
  summary {{ cursor: pointer; color: #9aa3b5; }}
  table.spans {{
    width: 100%; border-collapse: collapse; margin-top: 10px;
    font-family: ui-monospace, Menlo, monospace; font-size: 12px;
  }}
  table.spans th, table.spans td {{
    text-align: left; padding: 4px 8px; border-bottom: 1px solid #222833;
  }}
  table.spans th {{ color: #8b93a7; font-weight: 600; }}
  code {{ color: #c6dbef; }}
  ul {{ padding-left: 18px; }}
  #sources li {{ margin: 6px 0; overflow-wrap: anywhere; }}
  .series-chart {{ display: block; width: 100%; height: auto; margin: 12px 0; }}
  .metric-chart {{ padding-top: 10px; border-top: 1px solid #222833; }}
  .metric-chart summary {{ overflow-wrap: anywhere; }}
  .chart-source {{ display: block; margin: 4px 0 0 18px; font-size: 12px; }}
  .series-value {{ font-size: 14px; }}
  .series-value small {{ color: #9aa3b5; }}
{(assets / "timeline.css").read_text()}
</style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <div class="summary">
    ticks=<strong>{summary.get("ticks", 0)}</strong>
    · mean=<strong>{summary.get("mean_tick_ms", 0):.1f} ms</strong>
    · min=<strong>{summary.get("min_tick_ms", 0):.1f} ms</strong>
    · max=<strong>{summary.get("max_tick_ms", 0):.1f} ms</strong>
  </div>
  {capture_html}
  {video_html}
  {match_html}
  {metrics_html(metric_summary)}
  {charts}
  <div id="timeline"></div>
  <script id="timeline-data" type="application/json">{data}</script>
  <script>{(assets / "timeline.js").read_text()}</script>
  <details id="sources" class="meta">
    <summary>Sources</summary>
    <ul>{source_rows}</ul>
    <div>{clock_note} Frame details
    use the selected anchor start. Overlap rows do not imply call ancestry.</div>
  </details>
  <details id="rollup">
    <summary>Where the time goes (all ticks, by span name)</summary>
    {_rollup_table(ticks, anchor_name=anchor_name)}
  </details>
</body>
</html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not standalone:
        write_store(path, payload)
        path.with_suffix(".standalone.html").write_text(body, encoding="utf-8")
        style = body[body.index("<style>"):body.index("</style>") + len("</style>")]
        path.with_suffix(".charts.html").write_text(
            '<!DOCTYPE html><html><head><meta charset="utf-8">' + style
            + '</head><body>' + charts + '</body></html>', encoding="utf-8")
        boot = {key: value for key, value in payload.items() if key not in ("columns", "metrics", "thread_index")}
        boot["columns"] = {key: "" for key in payload["columns"]}
        boot["metrics"] = []
        boot["remote"] = dict(url="./" + quote(path.with_suffix(".timeline").name),
                              total=payload["total"], extent=payload["extent"])
        body = body.replace(data, json.dumps(boot, separators=(",", ":")).replace("<", "\\u003c"), 1)
        export_url = html.escape("./" + quote(path.with_suffix(".standalone.html").name), quote=True)
        body = body.replace(charts,
            charts +
            f'<p><a href="{export_url}" download>Download full standalone timeline</a> (all spans)</p>', 1)
        path.with_suffix(path.suffix + ".gz").write_bytes(gzip.compress(body.encode("utf-8"), mtime=0))
    else:
        path.with_suffix(path.suffix + ".gz").unlink(missing_ok=True)
    path.write_text(body, encoding="utf-8")
    write_json(path.with_suffix(".summary.json"), {
        "schema": "yatp-summary-v1", "metrics": headline_metrics(metric_summary),
    })


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", type=Path, action="append", default=[])
    ap.add_argument("--enrichment", type=Path, help="Optional yatp-enrichment-v1 relationships and imported events")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--capture", type=Path, help="Optional capture.json metadata to embed")
    ap.add_argument("--standalone", action="store_true", help="Embed all spans for offline viewing instead of server-side range loading")
    ap.add_argument(
        "--frame-anchor",
        default=None,
        help="Named operation that frames the report",
    )
    ap.add_argument("--title", default="Cross-service frame timeline")
    ap.add_argument(
        "--skip-first",
        type=int,
        default=0,
        help="Drop the first N selected frame anchors",
    )
    args = ap.parse_args(argv)

    enrichment = None
    if args.enrichment:
        from .enrichment import Enrichment
        try:
            enrichment = Enrichment(json.loads(args.enrichment.read_text()), args.enrichment.parent)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            ap.error(f"invalid enrichment: {exc}")
    elif not args.log or not args.frame_anchor:
        ap.error("--log and --frame-anchor are required without --enrichment")

    try:
        log_paths = resolve_log_paths(args.log)
    except ValueError as exc:
        ap.error(str(exc))

    all_spans: list[Span] = []
    all_metrics = []
    metric_sources = []
    sources: list[tuple[str, str]] = []
    for supplied_path, resolved_path in log_paths:
        source = enrichment.source(supplied_path, resolved_path) if enrichment else str(supplied_path)
        with resolved_path.open(errors="ignore") as log:
            for number, line in enumerate(log, 1):
                if "-op]" in line:
                    all_spans.extend(parse_log(line, source=source, first_line=number))
                elif "-metric]" in line:
                    parsed = parse_metrics(line)
                    all_metrics.extend(parsed)
                    metric_sources.extend(source for _ in parsed)
        sources.append((supplied_path.stem, str(supplied_path)))

    if enrichment:
        try:
            all_spans.extend(enrichment.imported_spans())
        except (ValueError, KeyError, TypeError) as exc:
            ap.error(f"invalid enrichment: {exc}")

    anchor_lanes = {s.lane for s in all_spans if s.name == args.frame_anchor}
    if len(anchor_lanes) > 1:
        ap.error(
            f"frame anchor {args.frame_anchor!r} occurs in multiple producer lanes: "
            f"{', '.join(sorted(anchor_lanes))}"
        )

    excluded_metrics = []
    if enrichment:
        try:
            controls = enrichment.controls(all_spans, args.frame_anchor)
            anchor_domains = {enrichment.domain(s.source) for s in controls}
            if len(anchor_domains) > 1:
                raise ValueError("frame roots must share one raw clock domain")
            domain = next(iter(anchor_domains), "host")
            ticks = group_ticks([span for span in all_spans if enrichment.domain(span.source) == domain],
                                anchor_name=args.frame_anchor, controls=controls)
            kept_metrics = []
            for metric, source in zip(all_metrics, metric_sources):
                if enrichment.domain(source) == domain:
                    kept_metrics.append(metric)
                else:
                    excluded_metrics.append(dict(source=source, clock_domain=enrichment.domain(source),
                        producer=metric.producer, kind=metric.kind, name=metric.name,
                        mono_time_ns=str(metric.mono_time_ns), sim_time_ns=str(metric.sim_time_ns),
                        value=metric.value, unit=metric.unit))
            all_metrics = kept_metrics
        except (ValueError, KeyError, TypeError) as exc:
            ap.error(f"invalid enrichment: {exc}")
    else:
        ticks = group_ticks(all_spans, anchor_name=args.frame_anchor)
    if args.skip_first:
        ticks = ticks[args.skip_first :]
        for i, tick in enumerate(ticks):
            tick.index = i

    if not ticks:
        raise SystemExit(f"no {args.frame_anchor!r} spans found in --log inputs")

    normalized = None
    if enrichment:
        try:
            normalized = enrichment.normalize(all_spans, ticks, excluded_metrics)
        except (ValueError, KeyError, TypeError) as exc:
            ap.error(f"invalid enrichment: {exc}")

    write_html(
        args.out,
        ticks,
        anchor_name=args.frame_anchor or ticks[0].control.name,
        title=args.title,
        sources=sources,
        metrics=all_metrics,
        capture=json.loads(args.capture.read_text()) if args.capture else None,
        capture_dir=args.capture.parent if args.capture else None,
        spans=all_spans,
        standalone=args.standalone,
        enrichment=normalized,
    )
    summary = summarize(ticks)
    print(
        f"wrote {args.out}  ticks={summary['ticks']}  "
        f"mean={summary['mean_tick_ms']:.1f} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
