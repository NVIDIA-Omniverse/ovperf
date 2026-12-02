# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Topology connections derived from a run's YATP links, so a recipe never declares process-to-process edges.

Each repetition's span document (``spans`` of its timeline, inline or in chunk
artifacts) stores YATP's links as ``[call span, remote span, evidence]``. Links
are grouped by the components of their two lanes, in the direction of the
rule (a wait's link, end-to-end, points from the work to the wait): per
component pair the link count, exchanges per measured step, the rule(s) that
joined them and the latency between the linked span edges (``latency_s`` per
endpoint kind), high median and p95. An edge one of whose keys the recipe derived
(``spans.DERIVED_EVIDENCE``) is marked ``derived``. Only links among the spans
the timeline kept are counted: spans beyond the span limit, and links whose
ends fell in different chunks (``cross_chunk_links``), are not.

Each repetition's values are test metrics ``<prefix>.rep<N>.link.<source>__<target>.<value>``
and the edges reference them with ``{rep}``, like every other per-repetition
metric of the setup. Recipe-declared connections win: link edges are added
only for component pairs the recipe did not declare. The one exception is a
declared edge drawn from a peer's interface bytes: where the traffic samplers
measured the pair's own bytes (TCP or UDP, ``ovperf.multinode.tcp``), the
measured edge replaces it, so a pair has one traffic edge and it is the exact
one; the declared edge stays where nothing was measured.

Measured traffic keeps one edge per pair and protocol: TCP (kind ``tcp``) is
folded into the pair's link edge, UDP flows (kind ``udp-flow``) never are, and a
measured UDP flow replaces the no-bytes ``udp`` channel edge of its pair. Each
measured edge says which tool counted its bytes (``measured_by``: ``ebpf``,
``sock_diag`` or ``ebpf+sock_diag``), and the setup records which tools
measured each host (``traffic_sources``, from the ``<prefix>-tcp-<N>.json``
reductions) for the topology's legend.

``backfill`` brings a stored run up to date;
``python -m ovperf.multinode.connections <reports dir>`` backfills every run
below a directory. Both are idempotent.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys

from .channels import channel_edges
from .flows import FALLBACK, SOURCE
from .relink import OutsideRun, _write, inside, run_report
from .spans import DERIVED_EVIDENCE
from .tcp import EXTERNAL, UDP_KIND, replace_declared, tcp_edges, traffic_sources_line

KIND = "yatp-link"
_RULE = re.compile(r"^(?:\w[\w ]*: )?(?:Rule \d+: )?(?P<rule>.+?)(?:; key\.[\w.-]+)?\Z")


def latency_s(endpoints: str, call: list, remote: list) -> float:
    """Seconds between two linked spans (``[lane, name, start_s, duration_s]`` rows) for their endpoint kind:
    a call (``start-start``) to its work's start, a hand-off (``end-start``) from the call's end to the work's
    start, a wait (``end-end``; the call is the wait) from the work's end to the wait's end."""
    if endpoints == "end-start":
        return remote[2] - (call[2] + call[3])
    if endpoints == "end-end":
        return (call[2] + call[3]) - (remote[2] + remote[3])
    return remote[2] - call[2]


def rule_name(evidence: str) -> str:
    """The rule of a link's evidence text (``observed: Rule 0: a -> b; key.k``): ``a -> b``."""
    return _RULE.match(evidence.removesuffix(DERIVED_EVIDENCE))["rule"]


def _percentile(ordered: list[float], fraction: float) -> float:
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def link_connections(document: dict | None, steps: list[dict], read=None) -> list[dict]:
    """Links of one span document per ``(source, target)`` component pair.

    ``document`` is a timeline's ``spans`` (an index with ``chunks``, each read
    by ``read(artifact)``, or one inline document); ``steps`` the timeline's
    measured steps: those starting before the spans were cut (``cut_at_s``)
    are the steps the links cover. Each pair has ``count``,
    ``exchanges_per_step``, ``latency_ms`` (``p50``, ``p95``), the ``rules``,
    their ``endpoints``, whether a ``derived`` key joined any of them,
    ``cross_host`` and ``clock_uncertainty_ms`` (both lanes' clock bounds: the
    latency between hosts is only known to about that).
    """
    if not document or not document.get("links"):
        return []
    lanes, links = document["lanes"], document["links"]
    evidence, endpoints = links.get("evidence", []), links.get("endpoints", [])
    parts = [read(chunk["artifact"]) for chunk in document.get("chunks", [])] if document.get("chunks") else [document]
    pairs: dict[tuple[str, str], dict] = {}
    for part in parts:
        rows = part["spans"]
        for call, remote, kind in (part.get("links") or {}).get("spans", []):
            _add_link(pairs, lanes, _endpoint(endpoints, kind), rows[call], rows[remote], kind)
    covered = _covered_steps(document, steps)
    return [_link_summary(source, target, pair, covered, evidence, endpoints)
            for (source, target), pair in sorted(pairs.items())]


def _endpoint(endpoints: list[str], kind: int) -> str:
    return endpoints[kind] if kind < len(endpoints) else "start-start"


def _add_link(pairs: dict, lanes: list[dict], ends: str, a: list, b: list, kind: int) -> None:
    """Add one link (call span ``a``, remote span ``b``) to its component pair, in the rule's direction."""
    first, second = (lanes[b[0]], lanes[a[0]]) if ends == "end-end" else (lanes[a[0]], lanes[b[0]])
    if first["component"] == second["component"]:
        return
    pair = pairs.setdefault((first["component"], second["component"]), {
        "latencies": [], "kinds": set(), "cross_host": False, "uncertainty_s": 0.0})
    pair["latencies"].append(latency_s(ends, a, b))
    pair["kinds"].add(kind)
    pair["cross_host"] |= first["host"] != second["host"]
    pair["uncertainty_s"] = max(pair["uncertainty_s"],
                                first.get("uncertainty_s", 0.0) + second.get("uncertainty_s", 0.0))


def _covered_steps(document: dict, steps: list[dict]) -> int:
    """The measured steps the links cover: in the spans' window and starting before they were cut."""
    cut, (low, high) = document.get("cut_at_s"), document.get("window_s") or (-math.inf, math.inf)
    return sum(1 for step in steps if low <= step.get("start_s", 0.0) < high and (cut is None or step.get("start_s", 0.0) < cut))


def _link_summary(source: str, target: str, pair: dict, covered: int, evidence: list[str], endpoints: list[str]) -> dict:
    ordered = sorted(pair["latencies"])
    texts = [evidence[k] if k < len(evidence) else str(k) for k in sorted(pair["kinds"])]
    return {
        "source": source, "target": target, "count": len(ordered),
        "exchanges_per_step": round(len(ordered) / covered, 6) if covered else None,
        "latency_ms": {"p50": round(_percentile(ordered, .5) * 1e3, 6), "p95": round(_percentile(ordered, .95) * 1e3, 6)},
        "rules": sorted({rule_name(text) for text in texts}),
        "endpoints": sorted({_endpoint(endpoints, k) for k in pair["kinds"]}),
        "derived": any(text.endswith(DERIVED_EVIDENCE) for text in texts),
        "cross_host": pair["cross_host"], "clock_uncertainty_ms": round(pair["uncertainty_s"] * 1e3, 6)}


def _key(pair: dict) -> str:
    return f"{pair['source']}__{pair['target']}"


def link_metrics(prefix: str, repetition: int, pairs: list[dict]) -> list[tuple[str, float, str, str]]:
    """``(name, value, unit, description)`` of each pair's per-repetition metrics."""
    found = []
    for pair in pairs:
        base, what = f"{prefix}.rep{repetition}.link.{_key(pair)}", f"YATP links {pair['source']} -> {pair['target']}"
        found += [(f"{base}.count", pair["count"], "count", f"{what} among the spans the timeline kept"),
                  (f"{base}.latency_ms.p50", pair["latency_ms"]["p50"], "ms", f"High median latency of {what} ({', '.join(pair['endpoints'])})"),
                  (f"{base}.latency_ms.p95", pair["latency_ms"]["p95"], "ms", f"95th percentile latency of {what}"),
                  (f"{base}.clock_uncertainty_ms", pair["clock_uncertainty_ms"], "ms",
                   f"Clock bound of both ends of {what}: latencies between hosts are known only to about this")]
        if pair["exchanges_per_step"] is not None:
            found.append((f"{base}.exchanges_per_step", pair["exchanges_per_step"], "count",
                          f"{what} per measured step covered by the spans"))
    return found


def link_edges(prefix: str, repetitions: dict[int, list[dict]]) -> list[dict]:
    """Topology connections for the pairs linked in any repetition, their values referenced with ``{rep}``."""
    merged: dict[tuple[str, str], dict] = {}
    for pairs in repetitions.values():
        for pair in pairs:
            edge = merged.setdefault((pair["source"], pair["target"]), {"rules": set(), "endpoints": set(),
                                                                        "derived": False, "cross_host": False})
            edge["rules"] |= set(pair["rules"])
            edge["endpoints"] |= set(pair["endpoints"])
            edge["derived"] |= pair["derived"]
            edge["cross_host"] |= pair["cross_host"]
    edges = []
    for (source, target), edge in sorted(merged.items()):
        base = f"{prefix}.rep{{rep}}.link.{source}__{target}"
        edges.append({"id": f"link:{source}->{target}", "source": source, "target": target, "kind": KIND,
                      "label": " · ".join(sorted(edge["rules"])), "rules": sorted(edge["rules"]),
                      "endpoints": sorted(edge["endpoints"]), "derived": edge["derived"], "cross_host": edge["cross_host"],
                      "metrics": {"link_count": f"{base}.count", "exchanges_per_step": f"{base}.exchanges_per_step",
                                  "latency_ms": f"{base}.latency_ms.p50", "latency_p95_ms": f"{base}.latency_ms.p95",
                                  "clock_uncertainty_ms": f"{base}.clock_uncertainty_ms"}})
    return edges


TCP_KIND, TCP_METRICS = "tcp", ("network_bytes", "network_MB_per_s", "network_bytes_per_step")
CHANNEL_KINDS = ("shm", "unix", "udp")  # ``ovperf.multinode.channels``: one edge per kind and pair, beside its traffic.
GENERATED = (KIND, TCP_KIND, UDP_KIND, *CHANNEL_KINDS)
# The id prefix of each generated kind that is not the kind itself. A measured UDP flow is ``udp:a->b`` like the
# pair's no-bytes UDP channel: the flow replaces that channel (``merge_connections``), so the two never coexist.
_ID_PREFIXES = {KIND: "link", UDP_KIND: "udp"}
_TRAFFIC = "traffic"  # The merge key of the pair's link edge and its measured TCP edge, which become one edge.
# ``traffic_source`` of a pair measured by both tools on different hosts, as the dashboard names it (``measured_by``).
_MIXED, _BOTH_TOOLS = "mixed", f"{SOURCE}+{FALLBACK}"
_LINKS_RANK = {"none": 0, FALLBACK: 1, SOURCE: 2}  # The weaker a host's links, the more a reader must know it.


def _generated(edge: dict) -> bool:
    """Recognize producer-owned ids; a recipe can declare connections of the same kind."""
    kind = edge.get("kind")
    prefix = _ID_PREFIXES.get(kind, kind)
    return kind in GENERATED and edge.get("id") == f"{prefix}:{edge.get('source')}->{edge.get('target')}"


def _with_tool(edge: dict) -> dict:
    """A measured edge naming the tool that counted its bytes as the dashboard reads it (``measured_by``): its
    ``traffic_source`` (``ebpf``, ``sock_diag``; ``mixed`` across hosts is ``ebpf+sock_diag``). The edge's
    ``source`` is its component, so the tool cannot be called that. Edges from before the flow tracer say nothing:
    their reader knows the TCP sampler was the only tool."""
    tool = edge.get("traffic_source")
    if edge.get("kind") not in (TCP_KIND, UDP_KIND) or not tool or edge.get("measured_by"):
        return edge
    return {**edge, "measured_by": _BOTH_TOOLS if tool == _MIXED else tool}


def _combine(edge: dict, other: dict) -> dict:
    """One edge for a pair with a link edge and a TCP edge: the link edge, carrying the TCP metrics and label too,
    and what measured its bytes (protocol and tool) when the TCP edge says."""
    link, tcp = (edge, other) if edge["kind"] == KIND else (other, edge)
    measured = {key: tcp[key] for key in ("protocol", "traffic_source", "measured_by") if key in tcp}
    return {**link, "cross_host": link.get("cross_host", False) or tcp.get("cross_host", False),
            "traffic": tcp["label"], **measured, "metrics": {**link["metrics"], **tcp["metrics"]}}


def measured_edges(connections: list[dict]) -> list[dict]:
    """The measured edges among stored connections, as their producers wrote them: TCP edges (alone, or merged
    into a link edge), UDP flow edges and the channel edges."""
    found = []
    for edge in connections or []:
        if not _generated(edge):
            continue
        if edge.get("kind") in (TCP_KIND, UDP_KIND, *CHANNEL_KINDS):
            found.append(edge)
        elif edge.get("kind") == KIND and edge.get("traffic"):
            found.append({"id": f"tcp:{edge['source']}->{edge['target']}", "source": edge["source"], "target": edge["target"],
                          "kind": TCP_KIND, "label": edge["traffic"], "cross_host": edge.get("cross_host", False),
                          **{key: edge[key] for key in ("protocol", "traffic_source", "measured_by") if key in edge},
                          "metrics": {k: v for k, v in edge.get("metrics", {}).items() if k in TCP_METRICS}})
    return found


def _merge_key(edge: dict) -> tuple[str, str, str]:
    """Per pair: one traffic edge (its link and its TCP bytes), one UDP flow edge (never folded into the link edge,
    whose traffic is TCP's) and one edge per channel kind."""
    kind = edge["kind"]
    return edge["source"], edge["target"], kind if kind in CHANNEL_KINDS or kind == UDP_KIND else _TRAFFIC


def merge_connections(declared: list[dict], edges: list[dict]) -> list[dict]:
    """The recipe's connections, then the generated edges (YATP links, measured TCP and UDP traffic, channels without
    byte counters) for pairs it did not declare: per pair one traffic edge (a link edge and a TCP edge of one pair
    become one edge with both), one UDP flow edge and one edge per channel kind. Earlier generated edges are
    replaced. IDs of the form ``link:source->target`` or ``kind:source->target`` for generated kinds (``udp:`` for a
    UDP flow) are reserved for these produced edges.

    Two kinds of edge give way to a measured one. A recipe's edge drawn from interface bytes for a pair the samplers
    measured (TCP or UDP, either direction; ``tcp.replace_declared``): a peer's interface counts all its traffic, the
    measured edge only the pair's, and two edges for one pair would count it twice. A declared edge of a generated
    kind (``tcp``, say) is the recipe's own claim about that traffic and stays. And the no-bytes UDP channel of a
    pair (either direction) whose UDP flow the eBPF tracer measured: one flow is never drawn both as measured and as
    not measured. Without a measured edge both stay, as before."""
    declared = declared or []
    replaceable = [edge for edge in declared if edge.get("kind") not in GENERATED]
    left = {id(edge) for edge in replace_declared(replaceable, edges)}
    kept = [edge for edge in declared if not _generated(edge)
            and (edge.get("kind") in GENERATED or id(edge) in left)]
    pairs, ids = {(edge.get("source"), edge.get("target")) for edge in kept}, {edge.get("id") for edge in kept}
    merged: dict[tuple[str, str, str], dict] = {}
    for edge in edges:
        if (edge["source"], edge["target"]) in pairs or edge["id"] in ids:
            continue
        edge, key = _with_tool(edge), _merge_key(edge)
        merged[key] = _combine(merged[key], edge) if key in merged and merged[key]["kind"] != edge["kind"] else edge
    flows = {frozenset(key[:2]) for key in merged if key[2] == UDP_KIND}
    return kept + [merged[key] for key in sorted(merged) if not (key[2] == "udp" and frozenset(key[:2]) in flows)]


def timeline_links(report_dir: Path, timeline: dict) -> list[dict]:
    """``link_connections`` of a stored timeline, its chunks read from the report directory (never outside it)."""
    return link_connections(timeline.get("spans"), timeline.get("steps") or [],
                            read=lambda artifact: json.loads(inside(report_dir, artifact).read_text()))


def _host_sources(found: list[tuple[int, dict]], count: int) -> dict:
    """One host's ``traffic_sources`` record over the repetitions that reduced it (``found``: repetition, record):
    the record when they agree, else the weakest one (eBPF, then the TCP sampler, then no links), its reason saying
    in which repetitions it held: the reader must know the weakest measurement the run's averages include."""
    records = [record for _, record in found]
    weakest = min(records, key=lambda record: _LINKS_RANK.get(record.get("links"), -1))
    if all(record == weakest for record in records):
        return weakest
    held = ", ".join(str(rep) for rep, record in found if record == weakest)
    return {**weakest, "reason": "; ".join(filter(None, (weakest.get("reason"), f"in repetition {held} of {count}")))}


def traffic_sources(reductions: dict[int, dict]) -> dict | None:
    """What measured each host's traffic in a run (``<prefix>-tcp-<N>.json`` reductions by repetition), for the
    setup's ``traffic_sources``: ``hosts`` (per host its ``links``, ``ebpf``, ``sock_diag`` or ``none``, with the
    ``reason`` for a fallback; ``ebpf``, ``on``, ``off`` or ``unavailable``, absent from runs before it; ``totals``, the interface counters; ``shared_memory``, ``on`` or ``off``) and the
    legend's ``line`` (``tcp.traffic_sources_line``). ``None`` when no reduction records it (runs from before the
    flow tracer, whose TCP sampler was the only tool)."""
    found: dict[str, list[tuple[int, dict]]] = {}
    for rep, reduced in sorted(reductions.items()):
        for host, record in (reduced.get("traffic_sources") or {}).items():
            if isinstance(record, dict) and record.get("links"):
                found.setdefault(host, []).append((rep, record))
    if not found:
        return None
    hosts = {host: _host_sources(records, len(reductions)) for host, records in sorted(found.items())}
    return {"hosts": hosts, "line": traffic_sources_line(hosts)}


def _reductions(directory: Path, prefix: str) -> dict[int, dict]:
    """The ``<prefix>-tcp-<N>.json`` reductions in ``directory`` by repetition; unreadable ones are left out."""
    found = {}
    for path in sorted(Path(directory).glob("*-tcp-*.json")) if Path(directory).is_dir() else ():
        match = _REPETITION_ARTIFACT.match(path.name)
        if not match or match["prefix"] != prefix or match["kind"] != "tcp":
            continue
        try:
            found[int(match["rep"])] = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
    return found


def record_traffic_sources(recorder, prefix: str, descriptor: dict) -> None:
    """Add what measured each host's traffic (``traffic_sources``) to ``descriptor`` from the repetitions'
    ``<prefix>-tcp-<N>.json`` reductions ``record_tcp`` wrote, so the topology's legend can say it. Nothing when no
    reduction records it; never fails a run's registration."""
    directory = getattr(recorder, "artifact_dir", None)
    sources = traffic_sources(_reductions(directory, prefix)) if directory is not None else None
    if sources:
        descriptor["traffic_sources"] = sources


def record_links(recorder, prefix: str, descriptor: dict, repetitions: list[int], *, extra: list[dict] = ()) -> None:
    """Record the link metrics of each repetition's timeline and add their edges (and ``extra`` generated edges, the
    measured TCP and UDP traffic) to ``descriptor``'s connections, with what measured that traffic
    (``record_traffic_sources``).

    A timeline not written (or unreadable) adds nothing: links never fail a run's registration.
    """
    record_traffic_sources(recorder, prefix, descriptor)
    found = {}
    for repetition in repetitions:
        path = recorder.artifact_dir / f"{prefix}-timeline-{repetition}.json"
        try:
            found[repetition] = timeline_links(Path(recorder.report_dir), json.loads(path.read_text()))
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue
        for name, value, unit, description in link_metrics(prefix, repetition, found[repetition]):
            recorder.record_metric(name, value, unit, description=description)
    edges = link_edges(prefix, found) + list(extra)
    if edges:
        descriptor["connections"] = merge_connections(descriptor.get("connections", []), edges)


_REPETITION_ARTIFACT = re.compile(r"(?P<prefix>.+)-(?P<kind>timeline|traffic|tcp|channels)-(?P<rep>\d+)\.json\Z")


def recover(run: Path, topology: dict, artifacts: list[dict]) -> None:
    """Complete a setup written without its timelines or measured edges (a repetition whose measure raised before
    the session registered them, in older runs) from the test's registered ``<prefix>-timeline-<N>``,
    ``-traffic-<N>``, ``-tcp-<N>`` and ``-channels-<N>`` artifacts, as the session would have."""
    found: dict[str, dict[tuple[str, int], str]] = {}
    for artifact in artifacts:
        match = _REPETITION_ARTIFACT.match(Path(str(artifact.get("path", ""))).name)
        if match and _stored(run, artifact["path"]) is not None:
            found.setdefault(match["kind"], {})[(match["prefix"], int(match["rep"]))] = artifact["path"]
    if not topology.get("traffic_sources") and found.get("tcp"):
        reductions = {}  # One setup's repetitions share one prefix.
        for (_, rep), path in sorted(found["tcp"].items()):
            try:
                reductions[rep] = json.loads(inside(run, path).read_text())
            except ValueError:
                continue
        sources = traffic_sources(reductions)
        if sources:
            topology["traffic_sources"] = sources
    if not topology.get("timelines") and found.get("timeline"):
        topology["timelines"] = [{"repetition": rep, "artifact": path,
                                  **({"traffic": found["traffic"][(prefix, rep)]} if (prefix, rep) in found.get("traffic", {}) else {})}
                                 for (prefix, rep), path in sorted(found["timeline"].items())]
    if measured_edges(topology.get("connections", [])):
        return
    measured = []
    for prefix in sorted({prefix for kind in ("tcp", "channels") for prefix, _ in found.get(kind, {})}):
        # Traffic to addresses outside the run has no component: the session drops it the same way. Each pair
        # keeps its protocol (``udp`` pairs become ``udp-flow`` edges) and the tool that measured it.
        tcp = {rep: [p for p in json.loads(inside(run, path).read_text())["pairs"] if EXTERNAL not in (p["source"], p["target"])]
               for (p, rep), path in found.get("tcp", {}).items() if p == prefix}
        channels = {rep: json.loads(inside(run, path).read_text()) for (p, rep), path in found.get("channels", {}).items() if p == prefix}
        measured += tcp_edges(prefix, tcp) + channel_edges(prefix, channels)
    if measured:
        topology["connections"] = merge_connections(topology.get("connections", []), measured)


def _stored(run: Path, relative) -> Path | None:
    """A file the run's report names, resolved inside the run; ``None`` (said on stderr) when the path leaves the run,
    or when there is no such file."""
    try:
        path = inside(run, relative)
    except OutsideRun as exc:
        print(f"{run}: skipped {exc}", file=sys.stderr)
        return None
    return path if path.is_file() else None


def backfill(run: Path) -> dict[str, list[dict]]:
    """Add link edges and metrics to a stored run (``ovperf-report.json`` and its ``benchmark-setup`` artifacts).

    Idempotent: earlier link metrics and edges are replaced. Returns each
    setup's link edges by its artifact path. A setup missing its timelines or
    measured edges gets them back from its registered artifacts (``recover``).
    Every file the report names is read and written only inside the run: a path that leaves it (absolute,
    ``..``, or through a symlink) is skipped with a message, never followed. A setup whose timeline, or a span
    chunk a timeline names, is missing, damaged or outside the run is left unchanged, with its test's link
    metrics, and named in one line on stderr; the other setups go on. Nothing is written before every setup of
    the run is computed: then the setups, and the report last. A run whose report is not a regular file inside it
    (a link, for one) is refused (``OutsideRun``) before anything of it is read or written.
    """
    report_path = run_report(run)
    report = json.loads(report_path.read_text())
    done, pending = {}, []
    for test in report.get("tests", []):
        artifacts = [a for a in test.get("artifacts") or [] if isinstance(a, dict)]
        setup = next((a["path"] for a in artifacts if a.get("name") == "benchmark-setup"), None)
        setup_path = _stored(run, setup) if setup is not None else None
        if setup_path is None:
            continue
        document = json.loads(setup_path.read_text())
        topology = document.get("topology", document)
        recover(run, topology, artifacts)
        found, prefixes, unread = {}, set(), None
        for entry in topology.get("timelines", []):
            prefix = Path(entry["artifact"]).stem.rsplit("-timeline-", 1)[0]
            timeline = _stored(run, entry["artifact"])
            if timeline is None:
                unread = f"its timeline {entry['artifact']} is missing or outside the run"
                break
            try:  # Its span chunks too: one outside the run (OutsideRun), missing or damaged.
                found[(prefix, entry["repetition"])] = timeline_links(run, json.loads(timeline.read_text()))
            except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
                unread = f"its timeline {entry['artifact']} could not be read: {_reason(error)}"
                break
            prefixes.add(prefix)
        if unread is not None:
            # Its links cannot be recomputed: the setup's stored link metrics and edges are kept as they are.
            print(f"{run}: {setup} left unchanged: {unread}", file=sys.stderr)
            continue
        stale = re.compile("|".join(rf"{re.escape(p)}\.rep\d+\.link\." for p in prefixes) or r"(?!)")
        metrics = [m for m in test.get("metrics") or [] if not stale.match(str(m.get("name", "")))]
        edges = []
        for prefix in sorted(prefixes):
            reps = {rep: pairs for (p, rep), pairs in found.items() if p == prefix}
            for rep, pairs in sorted(reps.items()):
                metrics += [{"name": name, "source": "test", "unit": unit, "value": value, "description": description}
                            for name, value, unit, description in link_metrics(prefix, rep, pairs)]
            edges += link_edges(prefix, reps)
        test["metrics"] = metrics
        # Measured TCP traffic is not in the timelines: its stored edges are kept, merged into the new link edges.
        stored = measured_edges(topology.get("connections", []))
        topology["connections"] = merge_connections(topology.get("connections", []), edges + stored)
        pending.append((setup_path, json.dumps(document, indent=2)))
        done[setup] = edges
    for path, content in pending:  # Every setup computed: a failure above has left the run as it was.
        _write(path, content)
    _write(report_path, json.dumps(report, indent=2))
    return done


def _reason(error: BaseException) -> str:
    """An expected failure in one line: the file and why, when the error names a file."""
    return f"{error.filename}: {error.strerror}" if isinstance(error, OSError) and error.filename else str(error)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m ovperf.multinode.connections",
                                     description="Backfill link edges and metrics into every stored run below a folder "
                                                 "(idempotent); files a run names outside itself are skipped, and a "
                                                 "setup that needs one is left unchanged.")
    parser.add_argument("reports", type=Path, help="a folder holding stored runs (each with an ovperf-report.json)")
    args = parser.parse_args(argv)
    if not args.reports.is_dir():
        print(f"{parser.prog}: {args.reports}: no such folder", file=sys.stderr)
        return 2
    reports = sorted(args.reports.rglob("ovperf-report.json"))
    if not reports:
        print(f"{parser.prog}: {args.reports}: no stored run (ovperf-report.json) below it", file=sys.stderr)
        return 1
    failed = False
    for report in reports:
        try:
            for setup, edges in backfill(report.parent).items():
                print(f"{report.parent}: {setup}: {len(edges)} link edges")
        except (OSError, OutsideRun, json.JSONDecodeError) as error:  # This run only (its report, a write): the others go on.
            print(f"{parser.prog}: {report.parent}: {_reason(error)}", file=sys.stderr)
            failed = True
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
