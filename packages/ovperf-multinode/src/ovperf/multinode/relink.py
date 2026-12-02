# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rebuild the span lanes of a finished multi-node run from its collected logs.

A stored run can be brought up to date without rerunning it: each
repetition's timeline gets its ``spans`` block and span warnings recomputed
exactly as a live run would (``ovperf.multinode.spans.span_document``: the
same span limit, chunking and YATP links), from the component logs, clock
models (an older run's converted by ``stored_clock``), clock evidence and
measured window the run already stored. Spans or step breakdowns beyond the
inline limits are written as chunk files beside the timeline and registered in the run
report's artifact list (the dashboard reads only registered artifacts); that
repetition's stale chunks are removed from both, after the new timeline is in
place. Timelines of samples without a relink recipe are skipped, and so are timelines
linked without a stored capture definition (by a tool before YATP) unless one is given.
Nothing else in the report changes.
Spans are read with bundled YATP: if the installation is damaged, relink
refuses instead of dropping the lanes a run stored.

Samples pass their recipes by timeline prefix. A recipe provides optionally
``ASYNC_LANES``, ``SPAN_WARNINGS`` (a pattern for the span warnings it adds,
replaced on relink) and ``relink_spans(root, placement, telemetry, evidence,
definition)`` returning ``(options, warnings)``: ``span_document`` arguments
it derives from stored evidence (``extra`` records, YATP's ``linked`` result,
its own ``placement``) and their warnings. ``definition`` is the capture
definition (``yatp-definition-v1``) given on the command line, else the
``yatp-capture.json`` the run stored beside its logs, else ``None``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import secrets
import stat
import sys

from .measurements import SAME_KERNEL, clock_model, to_node
from .spans import YATP_MISSING, _yatp, require_yatp, span_document, yatp_available

# Timeline warnings the span pipeline wrote; replaced by the recomputed ones.
_SPAN_WARNING = re.compile(r"spans beyond the per-component limit|spans after .* of the measured window are not shown"
                           r"|clock round trip .* before the run|^Span lanes need YATP|^YATP capture check failed|^YATP rule .* left")
# The basis of the reference host's own clock row.
_REFERENCE_HOST = "reference host"


def _artifact_mode(path: Path) -> int:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise OSError(f"{path}: artifact destination is not a regular file")
    return stat.S_IMODE(info.st_mode)


class OutsideRun(ValueError):
    """A path a stored run names (in its report or a timeline) that leaves the run."""


def inside(root: Path, relative) -> Path:
    """``root / relative`` resolved, for a path a stored run names; ``OutsideRun`` when it is not a relative path or
    resolves (symlinks followed) outside ``root``. Stored runs come from other machines and people: a report or
    timeline must never direct a read or a rewrite to a file of the user's outside the run."""
    if not isinstance(relative, str) or not relative or "\0" in relative:
        raise OutsideRun(f"{relative!r}: not a path inside the run")
    path = Path(relative)
    if path.is_absolute():
        raise OutsideRun(f"{relative}: an absolute path in a stored run is refused")
    base = Path(root).resolve()
    resolved = (base / path).resolve()
    if not resolved.is_relative_to(base):
        raise OutsideRun(f"{relative}: resolves outside the run {root}")
    return resolved


def run_report(run: Path) -> Path:
    """``run``'s ``ovperf-report.json``, refused (``OutsideRun``) unless it is a regular file of the run itself. A link
    there would take the reads, and then the rewrites of the run's own files, to whatever it names: check it before
    anything of the run is read or written. A missing report raises ``FileNotFoundError``."""
    path = Path(run) / "ovperf-report.json"
    if not stat.S_ISREG(path.lstat().st_mode):
        raise OutsideRun(f"{path.name} is not a regular file inside the run")
    return path


def _partial(path: Path, mode: int) -> tuple[int, Path]:
    """A new temporary file beside ``path``, created exclusively (never through a link) with ``mode``, which the
    process umask narrows as for any new file."""
    for _ in range(100):
        partial = path.with_name(f".{path.name}.{secrets.token_hex(6)}.partial")
        try:
            return os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), mode), partial
        except FileExistsError:
            continue
    raise FileExistsError(f"{path}: no free temporary name beside it")


def _write(path: Path, content: str, *, mode: int | None = None):
    """Write ``content`` atomically: a reader sees the old file or the new one, never a partial one.

    An existing file keeps its mode. A new one gets ``mode`` when it is given (a chunk takes its timeline's), else
    the mode a plain new file would get: read-write for everyone the process umask allows."""
    try:
        publication_mode = _artifact_mode(path)
    except FileNotFoundError:
        publication_mode = mode
    descriptor, partial = _partial(path, 0o600 if publication_mode is not None else 0o666)
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(content)
            stream.flush()
        if publication_mode is not None:
            os.chmod(partial, publication_mode)  # After closing: os.fchmod is missing on Windows before Python 3.13.
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def stored_clock(model: dict, domain: str, reference: str | None) -> dict:
    """A stored host clock as the YATP alignment row ``clock_model`` records now.

    Runs recorded before kept ovperf's own model, the other way round
    (``node = reference + offset_s + drift * (reference - origin_s)``); it is
    converted exactly. A row, or an unavailable clock, is returned unchanged.
    """
    if "offset_ns" in model or model.get("kind") == "unavailable":
        return model
    offset, drift, origin = model.get("offset_s", 0), model.get("drift", 0.0), model.get("origin_s", 0.0)
    basis = (_REFERENCE_HOST if model["kind"] == "shared"
             else f"ovperf clock samples ({model.get('samples', 0)}, {model.get('model', 'offset')})")
    return {"domain": domain, "reference": reference, "offset_ns": round(-offset * 1e9),
            "uncertainty_ns": round(model["uncertainty_s"] * 1e9), "drift": -drift / (1 + drift),
            "origin_ns": round((origin + offset) * 1e9), "basis": basis, "kind": model["kind"],
            **{key: model[key] for key in ("samples", "warning") if key in model}}


class KeptLinks(ValueError):
    """A timeline left as it is: relinking without a capture definition would drop the links it has."""


def _reference_host(hosts: list[dict]) -> str | None:
    """The timeline host whose clock is the reference: a shared clock on the reference host's own basis."""
    return next((h["id"] for h in hosts if h["alignment"].get("kind") == "shared"
                 and h["alignment"].get("basis", _REFERENCE_HOST) == _REFERENCE_HOST), None)


def _move_series(series_list: list[dict], old: dict, start: float, duration: float):
    for series in series_list:  # Each point back to its own (the shared) clock.
        moved = ([round(to_node(t + start, old) - start, 9), v] for t, v in series["points"])
        series["points"] = [p for p in moved if 0 <= p[0] <= duration]


def _share_hosts(document: dict | None, reference: str, kernels: dict[str, str], start: float | None,
                 duration: float) -> dict[str, dict | None]:
    """Give each of ``document``'s hosts on the reference's kernel the exact row; per host changed, its old clock
    when its series were moved off it (``None`` otherwise)."""
    changed = {}
    for host in (document or {}).get("hosts", []):
        if host["id"] == reference or kernels.get(host["id"]) != kernels[reference]:
            continue
        old = stored_clock(host["alignment"], host["id"], reference)
        if old.get("basis") == SAME_KERNEL:
            continue
        row = clock_model([], host["id"], reference, kernels=kernels)
        moved = start is not None and old.get("kind") != "unavailable"
        if moved:
            _move_series(host.get("series", []), old, start, duration)
        host["alignment"] = row
        host["warnings"] = [w for w in host.get("warnings", []) if "Clock-bound uncertainty" not in w]
        changed[host["id"]] = old if moved else None
    return changed


def _move_series_chunks(report_dir: Path, entries: list[dict], moved_clocks: dict[str, dict], start: float,
                        duration: float):
    """Rewrite a long run's full-resolution series chunks (``ovperf.multinode.series``) with their overview. Every
    chunk path must stay inside the run (``inside``), checked before any chunk is rewritten."""
    paths = [inside(report_dir, entry.get("artifact")) for entry in entries]
    for entry, path in zip(entries, paths):
        chunk = json.loads(path.read_text())
        for host in chunk["hosts"]:
            if host["id"] in moved_clocks:
                _move_series(host["series"], moved_clocks[host["id"]], start, duration)
        rows = [series for host in chunk["hosts"] for series in host["series"]]
        entry["points"] = sum(len(series["points"]) for series in rows)
        if entry["points"]:
            # Clock correction can move points into an adjacent lookup window.
            # Keep the index and chunk bounds truthful for range-based readers.
            chunk["start_s"] = min(p[0] for series in rows for p in series["points"])
            chunk["end_s"] = max(p[0] for series in rows for p in series["points"])
            entry.update(start_s=chunk["start_s"], end_s=chunk["end_s"])
        _write(path, json.dumps(chunk, allow_nan=False))


def _require_window_start(documents: list, reference: str, kernels: dict[str, str], start: float | None) -> None:
    if start is not None:
        return
    if any(
        host["id"] != reference and kernels.get(host["id"]) == kernels[reference]
        and stored_clock(host["alignment"], host["id"], reference).get("basis") != SAME_KERNEL
        for document in documents for host in (document or {}).get("hosts", [])
    ):
        raise ValueError("Cannot share clocks without the recorded measured-window start")


def share_clocks(timeline_path: Path, kernels: dict[str, str]) -> list[str]:
    """Make exact the clocks of a stored timeline's hosts that ran on its reference host's kernel (pods of one node,
    ``kernels``: host -> kernel identity, ``RunSession.kernels``): each gets the row ``clock_model`` gives such a host
    now (offset, drift and uncertainty zero, basis ``same kernel``), and its resource series are moved off the
    estimated offset back onto the shared clock. Rewrites the timeline and its telemetry artifact
    (``<prefix>-telemetry-<repetition>.json``) in place; returns the hosts changed. Relink afterwards: the span lanes
    and links are placed with these rows. Idempotent."""
    prefix, repetition = split(timeline_path)
    paths = [timeline_path, timeline_path.with_name(f"{prefix}-telemetry-{repetition}.json")]
    documents = [json.loads(p.read_text()) if p.is_file() else None for p in paths]
    timeline, telemetry = documents
    window = (telemetry or {}).get("window") or {}
    start, duration = window.get("start_s"), timeline.get("duration_s", window.get("end_s", 0) - window.get("start_s", 0))
    reference = _reference_host(timeline["hosts"])
    if reference is None or not kernels.get(reference):
        return []
    _require_window_start(documents, reference, kernels, start)
    changed, moved_clocks = set(), {}
    for document in documents:
        olds = _share_hosts(document, reference, kernels, start, duration)
        changed.update(olds)
        if document is timeline:
            moved_clocks = {host: old for host, old in olds.items() if old is not None}
    # A long run's full-resolution series (ovperf.multinode.series) move with their overview.
    if moved_clocks:
        _move_series_chunks(timeline_path.parent.parent.parent, timeline.get("series_chunks", []), moved_clocks,
                            start, duration)
    for path, document in zip(paths, documents):
        if document is not None and changed:
            _write(path, json.dumps(document, allow_nan=False))
    return sorted(changed)


def split(timeline_path: Path) -> tuple[str, str]:
    """A timeline's ``(prefix, repetition)``."""
    prefix, repetition = timeline_path.stem.rsplit("-timeline-", 1)
    return prefix, repetition


def relink(timeline_path: Path, recipes: dict, definition: Path | None = None) -> dict | None:
    """Recompute one timeline's spans block and span warnings in place; returns the new block.

    ``recipes`` maps each timeline prefix to its recipe and ``definition``
    overrides the run's stored capture definition (see the module docstring).
    """
    prefix, repetition = split(timeline_path)
    recipe = recipes.get(prefix)
    if recipe is None:
        raise ValueError(f"{timeline_path.name}: no relink recipe named {prefix!r}")
    require_yatp()  # Without YATP there would be no lanes: leave the stored ones (and their chunks) alone.
    base = timeline_path.parent
    timeline = json.loads(timeline_path.read_text())
    root = base / f"{prefix}-rep-{repetition}"
    stored = root / "yatp-capture.json"
    definition = definition or (stored if stored.is_file() else None)
    if definition is None and (timeline.get("spans") or {}).get("links"):
        # Linked by a tool before YATP (no stored definition): relinking would drop links it cannot make again.
        raise KeptLinks(f"{timeline_path}: skipped, its links were made without a stored capture definition; "
                        "give one to relink it")
    telemetry = json.loads((base / f"{prefix}-telemetry-{repetition}.json").read_text())
    topology = json.loads((base / "benchmark-setup.json").read_text())["topology"]
    evidence = json.loads((root / "telemetry.json").read_text()) if (root / "telemetry.json").is_file() else {}
    placement: dict[str, list[str]] = {}
    for component in topology["components"]:
        placement.setdefault(component["host"], []).append(component["id"])
    reference = _reference_host(timeline["hosts"])
    telemetry = {**telemetry, "hosts": [{**host, "alignment": stored_clock(host["alignment"], host["id"], reference)}
                                        for host in timeline["hosts"]]}
    options, warnings = {}, []
    if hasattr(recipe, "relink_spans"):
        options, warnings = recipe.relink_spans(root, placement, telemetry, evidence,
                                                json.loads(definition.read_text()) if definition else None)
    chunks: dict[str, str] = {}

    def write_chunk(filename: str, content: str) -> str:
        chunks[filename] = content  # Written once everything is computed.
        return f"{base.parent.name}/{base.name}/{filename}"  # The recorder's <report>/artifacts/<test>/ layout.

    options.setdefault("large_runs", _large_runs(timeline))
    lanes, span_warnings = span_document(root, options.pop("placement", placement), telemetry, evidence, prefix=prefix,
                                         repetition=int(repetition), write_chunk=write_chunk,
                                         asynchronous=getattr(recipe, "ASYNC_LANES", ()), **options)
    warnings += span_warnings
    timeline["warnings"] = _kept_warnings(timeline.get("warnings", []), warnings, recipe) + warnings
    if lanes is None:
        timeline.pop("spans", None)
    else:
        timeline["spans"] = lanes
    _publish(timeline_path, prefix, repetition, timeline, chunks)
    return lanes


def _large_runs(timeline: dict) -> bool:
    # A timeline keeps its encoding: packed (and chunked) only if it was recorded so (``large_runs``).
    waterfall = (timeline.get("spans") or {}).get("waterfall") or {}
    return "parts" in waterfall or "chunks" in waterfall or bool(timeline.get("series_chunks"))


def _kept_warnings(stored: list[str], warnings: list[str], recipe) -> list[str]:
    """The stored warnings the span pipeline (or the recipe's ``SPAN_WARNINGS``) did not write: the rest are recomputed."""
    own = re.compile(getattr(recipe, "SPAN_WARNINGS", r"(?!)"))
    return [w for w in stored if w not in warnings and not _SPAN_WARNING.search(w) and not own.search(w)]


def _publish(timeline_path: Path, prefix: str, repetition: str, timeline: dict, chunks: dict[str, str]):
    # New chunks, then the timeline naming them, then the report; stale chunks go last.
    base = timeline_path.parent
    mode = _artifact_mode(timeline_path)
    for filename, content in chunks.items():
        _write(base / filename, content, mode=mode)
    _write(timeline_path, json.dumps(timeline, allow_nan=False))
    stale = re.compile(rf"{re.escape(prefix)}-(spans|waterfall)-{re.escape(repetition)}-\d+\.json")
    register(base, stale, chunks)
    for path in base.glob(f"{prefix}-*-{repetition}-*.json"):
        if stale.fullmatch(path.name) and path.name not in chunks:
            path.unlink()


def register(base: Path, stale: re.Pattern, chunks: dict[str, str]):
    """List the chunks in the run report's artifacts (``<report>/artifacts/<test>/``), dropping stale ones."""
    report_path = base.parent.parent / "ovperf-report.json"
    if not report_path.is_file():
        if chunks:
            print(f"{report_path}: missing; the dashboard cannot read the new chunks", file=sys.stderr)
        return
    report, folder = json.loads(report_path.read_text()), f"{base.parent.name}/{base.name}/"
    changed = False
    for test in report.get("tests", []):
        artifacts = test.get("artifacts") or []
        if not any(str(a.get("path", "")).startswith(folder) for a in artifacts if isinstance(a, dict)):
            continue
        kept = [a for a in artifacts if not (isinstance(a, dict) and str(a.get("path", "")).startswith(folder)
                                             and stale.fullmatch(Path(str(a["path"])).name))]
        test["artifacts"] = kept + [{"mime_type": "application/json", "name": Path(name).stem, "path": folder + name, "source": "test"}
                                    for name in chunks]
        changed = True
    if changed:
        _write(report_path, json.dumps(report, indent=2))


def main(argv: list[str], recipes: dict, usage: str) -> int:
    """Relink every timeline under ``argv[0]`` whose prefix has a recipe, with the capture definition ``argv[1]``
    when given; ``usage`` is printed on bad arguments."""
    if len(argv) not in (1, 2):
        print(usage, file=sys.stderr)
        return 2
    if not yatp_available():
        print(YATP_MISSING, file=sys.stderr)
        return 1
    definition = Path(argv[1]) if len(argv) == 2 else None
    if definition is not None:
        try:  # Before any timeline is rewritten.
            _yatp("links").load_definition(definition)
        except ValueError as exc:
            print(f"{definition}: {exc}", file=sys.stderr)
            return 2
    paths = sorted(Path(argv[0]).rglob("*-timeline-*.json"))
    if not paths:
        print(f"No timelines under {argv[0]}", file=sys.stderr)
        return 1
    for path in paths:
        if split(path)[0] not in recipes:
            print(f"{path}: skipped, no relink recipe for {split(path)[0]!r}", file=sys.stderr)
            continue
        if definition and not hasattr(recipes[split(path)[0]], "relink_spans"):
            print(f"{path}: {definition} ignored, this recipe does not link spans", file=sys.stderr)
        _relink_path(path, recipes, definition)
    return 0


def _relink_path(path: Path, recipes: dict, definition: Path | None):
    try:
        lanes = relink(path, recipes, definition) or {}
    except KeptLinks as exc:
        print(exc, file=sys.stderr)
        return
    if "chunks" in lanes:
        line = f"{path}: {sum(c['spans'] for c in lanes['chunks'])} spans in {len(lanes['chunks'])} chunks"
    else:
        line = f"{path}: {len(lanes.get('spans', []))} spans, {len((lanes.get('links') or {}).get('spans', []))} links"
    if "chunks" in lanes.get("waterfall", {}):
        chunks = lanes["waterfall"]["chunks"]
        line += f", {sum(c['steps'] for c in chunks)} step breakdowns in {len(chunks)} chunks"
    print(line)

