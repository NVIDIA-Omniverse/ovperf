# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read-only capture browser on loopback, suitable for SSH port forwarding."""

import argparse
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path, PurePosixPath
import re
import threading
from urllib.parse import parse_qs, unquote, urlsplit

from .live import live_response

from .media import VIDEO_SCRIPT
from .capture import declared_artifact
from .trace_store import query_timeline


INDEX_HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Profile Captures</title>
<style>
:root { color-scheme: dark; --green: #76b900; --muted: #a4a4a4; }
* { box-sizing: border-box; }
body { margin: 0; background: #101010; color: #eee; font: 14px/1.5 system-ui, sans-serif; }
body::before { content: ''; display: block; height: 4px; background: var(--green); }
.shell { max-width: 1200px; margin: auto; padding: 40px 28px; }
.eyebrow { color: var(--green); font-size: 12px; font-weight: 750; letter-spacing: .16em; }
h1 { margin: 6px 0; font-size: clamp(28px, 4vw, 38px); letter-spacing: -.04em; }
#connection { color: var(--muted); margin: 6px 0; }
header { margin-bottom: 28px; }
#connection { margin: 24px 0 16px; font-size: 12px; }
article { display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 3fr);
  border: 1px solid #343434; border-radius: 12px; background: #1b1b1b; margin-bottom: 20px; overflow: hidden; }
.media { padding: 20px; background: #161616; border-right: 1px solid #303030; min-width: 0; }
iframe.live-view { width: 100%; height: 390px; border: 0; background: #090909; }
video, .no-video { width: 100%; aspect-ratio: 16 / 9; border-radius: 6px; background: #090909; }
video { display: block; object-fit: contain; }
.no-video { display: flex; align-items: center; justify-content: center; color: var(--muted); }
.media-label { display: block; margin-top: 12px; color: var(--muted); font-size: 12px; overflow-wrap: anywhere; }
select { width: 100%; margin-top: 12px; padding: 8px; color: #ddd; background: #222;
  border: 1px solid #444; border-radius: 5px; font: inherit; }
.content { padding: 22px 24px; min-width: 0; }
.heading { display: flex; gap: 12px; align-items: flex-start; justify-content: space-between; }
h2 { margin: 0; font-size: 19px; line-height: 1.35; overflow-wrap: anywhere; }
.state { flex-shrink: 0; border: 1px solid #555; border-radius: 20px; padding: 3px 10px;
  font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em; }
.state.completed { color: #a4d65e; background: #263219; border-color: #425d20; }
.state.running { color: #e9cd82; background: #362d17; border-color: #6b5624; }
.state.failed { color: #f5a0a0; background: #3b2020; border-color: #6e3838; }
.started { color: var(--muted); font-size: 12px; margin: 7px 0 18px; }
.stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin: 0 0 20px; }
dt { color: var(--muted); font-size: 12px; }
dd { margin: 2px 0 0; overflow-wrap: anywhere; }
.stats dd { font-size: 20px; font-weight: 600; font-variant-numeric: tabular-nums; }
.highlights { grid-template-columns: repeat(2, minmax(0, 1fr)); padding-top: 16px;
  border-top: 1px solid #343434; }
.highlights:empty { display: none; }
.highlights dd { color: #b9df7d; }
.actions { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }
a { color: #c2d99d; text-underline-offset: 3px; }
a:hover { color: #fff; }
.primary { background: var(--green); color: #101600; font-weight: 750; padding: 10px 16px;
  border-radius: 5px; text-decoration: none; }
.primary:hover { background: #8bd000; color: #101600; }
:focus-visible { outline: 2px solid #b9eb65; outline-offset: 4px; }
.pending { color: var(--muted); }
.error { margin: 0 0 16px; padding: 10px 12px; border-left: 3px solid #da7777;
  background: #302020; color: #ffc1c1; overflow-wrap: anywhere; }
.error:empty { display: none; }
details { border-top: 1px solid #343434; margin-top: 20px; padding-top: 12px; }
summary { cursor: pointer; color: var(--muted); font-size: 12px; }
.metadata { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 6px 16px; }
.metadata dd { margin: 0; font-size: 12px; }
.files { display: flex; flex-wrap: wrap; gap: 8px 16px; padding: 0; margin-bottom: 0; list-style: none; font-size: 12px; }
#empty { padding: 48px 20px; text-align: center; border: 1px dashed #444; border-radius: 12px; color: var(--muted); }
@media (max-width: 700px) {
  .shell { padding: 24px 16px; } article { grid-template-columns: 1fr; }
  .media { border-right: 0; border-bottom: 1px solid #303030; padding: 16px; }
  .content { padding: 20px 16px; } .heading { flex-wrap: wrap; } .stats dd { font-size: 18px; }
}
</style>
<div class="shell">
<header><div class="eyebrow">YATP</div><h1>Profile Captures</h1></header>
<p id="connection" role="status">Loading captures…</p>
<p id="empty" hidden>No captures yet. Captures appear here when their manifests are published.</p>
<main id="captures"></main></div>
<script>
""" + VIDEO_SCRIPT + """
function artifactURL(capture, artifact) {
  return '/captures/' + encodeURIComponent(capture.directory) + '/' + artifact.path.split('/').map(encodeURIComponent).join('/');
}
function artifactLink(capture, artifact, label = artifact.label) {
  const link = element('a', label || artifact.path);
  link.href = artifactURL(capture, artifact);
  link.target = '_blank'; link.rel = 'noopener';
  return link;
}
function timestamp(value) {
  return value ? new Date(value).toLocaleString('en-GB', {timeZone: 'UTC', dateStyle: 'medium', timeStyle: 'short'}) + ' UTC' : 'Start time unavailable';
}
function elapsed(value) {
  if (value == null) return '—';
  if (value < 60) return value.toFixed(1) + ' s';
  const seconds = Math.floor(value);
  return Math.floor(seconds / 60) + 'm ' + String(seconds % 60).padStart(2, '0') + 's';
}
function updateProgress(article, capture) {
  const state = article.querySelector('.state');
  state.textContent = capture.state; state.className = 'state ' + capture.state;
  const stats = article.querySelector('.stats'); stats.replaceChildren();
  for (const [label, value] of [
    ['Frames', capture.latest_anchor == null ? '—' : capture.latest_anchor.toLocaleString()],
    ['Elapsed', elapsed(capture.elapsed_s)],
    ['Simulation time', capture.latest_sim_time_ns == null || capture.latest_sim_time_ns < 0 ? '—' : (capture.latest_sim_time_ns / 1e9).toFixed(2) + ' s']]) {
    const stat = document.createElement('div');
    stat.append(element('dt', label), element('dd', value)); stats.append(stat);
  }
}
function captureCard(capture) {
  const article = document.createElement('article');
  article.innerHTML = '<div class="media"></div><div class="content">'
    + '<div class="heading"><h2></h2><span class="state"></span></div><p class="started"></p>'
    + '<dl class="stats"></dl><dl class="stats highlights"></dl><p class="error"></p><div class="actions"></div>'
    + '<details><summary>Capture details &amp; files</summary><dl class="metadata"></dl><ul class="files"></ul></details></div>';
  article.querySelector('h2').textContent = capture.title || capture.id;
  article.querySelector('.started').textContent = timestamp(capture.started_at);
  updateProgress(article, capture);
  article.querySelector('.error').textContent = capture.error || '';
  const metadata = article.querySelector('.metadata');
  for (const [label, value] of [['Capture ID', capture.id], ['Directory', capture.directory],
    ['Finished', capture.completed_at ? timestamp(capture.completed_at) : null]]) {
    if (value != null) metadata.append(element('dt', label), element('dd', value));
  }
  const artifacts = capture.artifacts || [];
  const report = artifacts.find(a => a.path.split('/').pop() === 'timeline.html')
    || artifacts.find(a => a.media_type === 'text/html');
  const highlights = article.querySelector('.highlights');
  const metrics = report?.summary?.metrics;
  for (const metric of Array.isArray(metrics) ? metrics : []) {
    if (!Number.isFinite(metric.value)) continue;
    const item = document.createElement('div');
    const value = metric.value.toLocaleString(undefined, {maximumSignificantDigits: 4});
    item.append(element('dt', metric.label), element('dd', value + (metric.unit ? ' ' + metric.unit : '')));
    highlights.append(item);
  }
  const actions = article.querySelector('.actions');
  if (report) {
    const open = artifactLink(capture, report, 'Open ' + report.path.split('/').pop() + ' ↗');
    open.className = 'primary';
    const download = artifactLink(capture, report, 'Download HTML');
    download.download = report.path.split('/').pop(); download.removeAttribute('target');
    actions.append(open, download);
  } else {
    const pending = element('span', capture.state === 'running' ? 'Timeline available after capture' : 'No timeline available');
    pending.className = 'pending'; actions.append(pending);
  }
  const files = article.querySelector('.files');
  for (const artifact of artifacts.filter(a => a !== report)) {
    const item = document.createElement('li'); item.append(artifactLink(capture, artifact)); files.append(item);
  }
  const videos = artifacts.filter(a => (a.media_type || '').startsWith('video/'));
  let media = article.querySelector('.media');
  if (capture.live_view_available) {
    const live = document.createElement('div'); live.className = 'live-container';
    if (capture.state === 'running') {
      const frame = document.createElement('iframe'); frame.className = 'live-view';
      frame.title = (capture.title || capture.id) + ' live view';
      frame.src = '/live/' + encodeURIComponent(capture.directory) + '/'; live.append(frame);
    } else live.append(element('p', 'Live viewing ended'));
    media.append(live);
    if (videos.length && capture.state === 'running') {
      const recorded = document.createElement('details');
      recorded.append(element('summary', 'Recorded videos')); media.append(recorded); media = recorded;
    } else if (!videos.length) return article;
  }
  if (videos.length) {
    appendCaptureVideo(media, videos, capture.title || capture.id, artifact => artifactURL(capture, artifact));
  } else {
    const placeholder = element('div', capture.state === 'running' ? 'Video available after refresh' : 'No recorded video');
    placeholder.className = 'no-video'; media.append(placeholder);
  }
  return article;
}
const cards = new Map();
async function loadCaptures() {
  try {
    const response = await fetch('/api/captures', {cache: 'no-store'});
    if (!response.ok) throw new Error('HTTP ' + response.status);
    const captures = await response.json();
    const main = document.getElementById('captures');
    for (const capture of captures) {
      let article = cards.get(capture.directory);
      if (!article) {
        article = captureCard(capture); cards.set(capture.directory, article); main.append(article);
      } else {
        const previous = article.querySelector('.state').textContent;
        const live = article.querySelector('.live-container');
        const reconnecting = live && !live.querySelector('iframe') && capture.state === 'running';
        const finished = previous === 'running' && capture.state !== 'running';
        if (reconnecting || finished) {
          const replacement = captureCard(capture); article.replaceWith(replacement);
          cards.set(capture.directory, replacement);
        } else updateProgress(article, capture);
      }
    }
    document.getElementById('empty').hidden = captures.length !== 0;
    document.getElementById('connection').hidden = true;
    if (captures.some(capture => capture.state === 'running')) setTimeout(loadCaptures, 2000);
  } catch (error) {
    const connection = document.getElementById('connection'); connection.hidden = false;
    connection.textContent = 'Disconnected: ' + error.message + '. Retrying…';
    for (const article of cards.values()) {
      if (article.querySelector('.state').textContent !== 'running') continue;
      const live = article.querySelector('.live-container');
      if (live) live.replaceChildren(element('p', 'Disconnected'));
    }
    setTimeout(loadCaptures, 2000);
  }
}
loadCaptures();
</script></html>
"""


def read_capture(directory: Path):
    try:
        manifest = json.loads((directory / "capture.json").read_text())
    except (OSError, ValueError):
        return None
    return manifest if isinstance(manifest, dict) else None


def list_captures(root: Path):
    captures = []
    for directory in root.iterdir():
        if not directory.is_dir():
            continue
        manifest = read_capture(directory)
        if manifest is None:
            continue
        declared = manifest.get("artifacts", [])
        manifest["artifacts"] = [artifact for artifact in declared if declared_artifact(directory, artifact)] if isinstance(declared, list) else []
        for artifact in manifest["artifacts"]:
            if artifact.get("media_type") != "text/html":
                continue
            summary_path = str(PurePosixPath(artifact["path"]).with_suffix(".summary.json"))
            summary_file = declared_artifact(directory, {"path": summary_path})
            if summary_file is None:
                continue
            try:
                summary = json.loads(summary_file.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(summary, dict) and summary.get("schema") == "yatp-summary-v1":
                artifact["summary"] = summary
        captures.append({**manifest, "directory": directory.name,
                         "live_view_available": manifest.get("live_view") is not None})
    return sorted(captures, key=lambda capture: str(capture.get("started_at", "")), reverse=True)


class CaptureHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, root: Path, **kwargs):
        self.root = root
        super().__init__(*args, **kwargs)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        if path == "/":
            self.send_content(INDEX_HTML.encode(), "text/html; charset=utf-8")
            return
        if path.startswith("/live/"):
            self.send_live(path)
            return
        if path.startswith("/captures/") and path.endswith(".timeline"):
            self.send_timeline(path)
            return
        captures = list_captures(self.root)
        if path == "/api/captures":
            self.send_content(json.dumps(captures).encode(), "application/json")
            return
        parts = path.split("/", 3)
        if len(parts) == 4 and parts[1] == "captures":
            for capture in captures:
                if capture["directory"] != parts[2]:
                    continue
                for artifact in capture["artifacts"]:
                    requested = parts[3]
                    original = requested
                    for suffix in (".charts.html", ".standalone.html"):
                        if requested.endswith(suffix):
                            original = requested[:-len(suffix)] + ".html"
                    if artifact["path"] not in (requested, original):
                        continue
                    directory = self.root / capture["directory"]
                    file = declared_artifact(directory, {"path": requested})
                    if file:
                        media = "text/html" if requested != original else artifact.get("media_type")
                        if not isinstance(media, str) or "\r" in media or "\n" in media:
                            media = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
                        accepts_gzip = any(token.strip() == "gzip" for token in self.headers.get("Accept-Encoding", "").split(","))
                        compressed = declared_artifact(directory, {"path": requested + ".gz"}) if media == "text/html" and accepts_gzip else None
                        if compressed:
                            self.send_file(compressed, media, encoding="gzip")
                            return
                        self.send_file(file, media)
                        return
        self.send_error(404, "Unknown capture or undeclared artifact")

    def send_timeline(self, path):
        parts = path.split("/", 3)
        if len(parts) != 4 or parts[2] in ("", ".", "..") or "\\" in path or "\x00" in path:
            self.send_error(404, "Unknown timeline")
            return
        directory = self.root / parts[2]
        manifest = read_capture(directory)
        report = str(PurePosixPath(parts[3]).with_suffix(".html"))
        artifacts = manifest.get("artifacts", []) if manifest else []
        if not isinstance(artifacts, list) or not any(
            isinstance(artifact, dict) and artifact.get("path") == report
            and declared_artifact(directory, artifact) for artifact in artifacts
        ):
            self.send_error(404, "Unknown capture or undeclared report")
            return
        metadata = declared_artifact(directory, {"path": parts[3] + ".json"})
        binary = declared_artifact(directory, {"path": parts[3] + ".bin"})
        if metadata is None or binary is None:
            self.send_error(404, "Timeline store unavailable")
            return
        status, payload = query_timeline(metadata, binary, parse_qs(urlsplit(self.path).query, keep_blank_values=True))
        self.send_content(json.dumps(payload, separators=(",", ":")).encode(), "application/json", status=status)

    def send_live(self, path):
        parts = path.split("/")[2:]
        if parts and parts[-1] == "":
            parts.pop()
        if not parts or any(part in ("", ".", "..") or "\\" in part or "\x00" in part for part in parts):
            self.send_error(404, "Unknown live route")
            return
        if not self.server.live_slots.acquire(blocking=False):
            self.send_error(503, "Live view busy")
            return
        previous_timeout = self.connection.gettimeout()
        try:
            self.connection.settimeout(5)
            directory = self.root / parts[0]
            if not directory.is_dir():
                self.send_error(404, "Live view unavailable")
                return
            directory = directory.resolve()
            capture = read_capture(directory)
            if capture is None or capture.get("live_view") is None:
                self.send_error(404, "Live view unavailable")
                return
            status, media_type, data = live_response(
                directory, capture, tuple(parts[1:]),
                parse_qs(urlsplit(self.path).query, keep_blank_values=True))
            self.send_content(data, media_type, status=status)
        except (TimeoutError, BrokenPipeError, ConnectionResetError):
            pass
        finally:
            self.connection.settimeout(previous_timeout)
            self.server.live_slots.release()

    def send_file(self, path, media_type, *, encoding=None):
        try:
            stream = path.open("rb")
        except OSError:
            self.send_error(404, "Artifact unavailable")
            return
        with stream:
            size = stream.seek(0, 2)
            start, end = 0, size - 1
            # Browsers request byte ranges to load video metadata and seek.
            requested = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            partial = encoding is None and requested is not None and any(requested.groups())
            if partial:
                first, last = requested.groups()
                if first:
                    start = int(first)
                    end = min(int(last), end) if last else end
                else:
                    start = max(0, size - int(last))
                if start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            length = end - start + 1
            self.send_response(206 if partial else 200)
            if encoding:
                self.send_header("Content-Encoding", encoding)
                self.send_header("Vary", "Accept-Encoding")
            self.send_header("Accept-Ranges", "bytes")
            if partial:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_content_headers(media_type, length)
            if self.command != "HEAD":
                stream.seek(start)
                while length:
                    chunk = stream.read(min(length, 64 * 1024))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    length -= len(chunk)

    def send_content(self, data, media_type, *, status=200):
        self.send_response(status)
        self.send_content_headers(media_type, len(data))
        if self.command != "HEAD":
            self.wfile.write(data)

    def send_content_headers(self, media_type, length):
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()


def make_server(root: Path, port: int = 8790):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    server = ThreadingHTTPServer(("127.0.0.1", port), partial(CaptureHandler, root=root))
    server.live_slots = threading.BoundedSemaphore(2)
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8790)
    args = parser.parse_args(argv)
    with make_server(args.root, args.port) as server:
        print(f"YATP captures: http://127.0.0.1:{server.server_port} · {args.root.resolve()}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
