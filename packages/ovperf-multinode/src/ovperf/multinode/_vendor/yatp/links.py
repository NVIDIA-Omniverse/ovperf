# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve a capture's recorded relationships into yatp-enrichment-v1, without an application adapter.

Inputs (docs/contract.md, Recorded relationships):

- ``[yatp-process]`` records: which process wrote each operation;
- operation fields ``key.<name>``: identifiers both ends of a call record;
- an optional ``yatp-definition-v1``: the step anchor, phases, ``match_rules``
  (resolved by ``yatp.match``) and an optional barrier.

Outputs: links, step/phase/branch anchors, clock alignments, the reference
clock domain, a per-phase barrier summary and, on request, whole-step
breakdowns; plus a check listing what did not resolve.

Run ``yatp links --log a.log --log b.log --definition capture.json --out enrichment.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

from . import alignment as clocks
from .breakdown import Index, step_breakdowns
from .enrichment import SCHEMA, json_safe
from .match import check_rules, name_pattern, resolve as match_keys
from .report import RE_NAMED, parse_log, resolve_log_paths

DEFINITION = "yatp-definition-v1"
RE_PROCESS = re.compile(r"\[yatp-process\]((?:\s+[A-Za-z_][\w.]*=\S+)+)\s*$")
# A producer named after its emitting thread (``<role>.p<pid>.t<tid>`` or ``<role>.t<tid>``).
THREAD = re.compile(r"(?:\.p\d+)?\.t(\d+)\Z")
BARRIER_FIELDS = ("phase", "branch", "wait", "dispatch_key", "ack_key")


def producer_thread(lane: str) -> tuple[str, str | None]:
    """``(producer, thread)`` of a span's producer: a trailing ``.p<pid>.t<tid>`` or ``.t<tid>`` names its thread."""
    named = THREAD.search(lane)
    return (lane[:named.start()], named[1]) if named else (lane, None)


def _text(value) -> bool:
    return isinstance(value, str) and bool(value)


def load_definition(source) -> dict:
    """A validated ``yatp-definition-v1`` from a path or parsed dict; ``ValueError`` names what is malformed.

    Absent optional fields are filled: ``step`` and ``barrier`` ``None``,
    ``phases`` and ``match_rules`` ``[]``, ``breakdown`` ``False``.
    """
    if isinstance(source, (str, Path)):
        try:
            source = json.loads(Path(source).read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read capture definition {source}: {exc}") from None
    if not isinstance(source, dict):
        raise ValueError("capture definition must be a JSON object")
    if source.get("schema") != DEFINITION:
        raise ValueError(f"unsupported definition schema: {source.get('schema')!r}")
    found = dict(source, step=source.get("step") or None, phases=source.get("phases") or [],
                 match_rules=source.get("match_rules") or [], barrier=source.get("barrier") or None,
                 breakdown=source.get("breakdown") or False)
    step = found["step"]
    if step is not None and (not isinstance(step, dict) or not _text(step.get("anchor"))
                             or step.get("service") is not None and not _text(step["service"])):
        raise ValueError("step requires a string anchor and an optional string service")
    if not isinstance(found["phases"], list) or not all(_text(name) for name in found["phases"]):
        raise ValueError("phases must be a list of operation names")
    check_rules(found["match_rules"])
    barrier = found["barrier"]
    if barrier is not None:
        if not isinstance(barrier, dict):
            raise ValueError("barrier must be an object")
        for name in BARRIER_FIELDS:
            if not _text(barrier.get(name)):
                raise ValueError(f"barrier requires string {name}")
    if not isinstance(found["breakdown"], bool):
        raise ValueError("breakdown must be true or false")
    return found


def fields(text: str) -> list[tuple[str, str]]:
    """``key=value`` tokens in order; other tokens are ignored."""
    return [(key, value) for key, sep, value in (token.partition("=") for token in text.split()) if sep and key and value]


class Capture:
    """The operations of a set of logs, each with its declared process and thread."""

    def __init__(self):
        self.sources: list[dict] = []
        self.processes: dict[str, dict] = {}
        self.spans = []                       # yatp.report.Span, for yatp.match
        self.events: dict[str, dict] = {}     # by event id: timing, process, thread
        self.without_process: dict[str, int] = {}

    def read(self, source: str, path: Path, text: str | None = None) -> None:
        text = path.read_text(errors="ignore") if text is None else text
        local: dict[str, dict] = {}
        spans = []
        for number, line in enumerate(text.splitlines(), 1):
            if "[yatp-process]" in line:
                found = RE_PROCESS.search(line)
                record = dict(fields(found.group(1))) if found else {}
                if record.get("instance") and record.get("pid"):
                    local[record["pid"]] = self.processes.setdefault(record["instance"], dict(record, source=source))
            elif "-op]" in line and RE_NAMED.search(line):
                spans.extend(parse_log(line, source=source, first_line=number))
        self.sources.append(dict(id=source, path=str(path), processes=sorted(p["instance"] for p in local.values())))
        only = next(iter(local.values())) if len(local) == 1 else None
        for span in spans:
            process = local.get(span.pid) if span.pid else only
            if process is None:
                self.without_process[source] = self.without_process.get(source, 0) + 1
            producer, thread = producer_thread(span.lane)
            self.spans.append(span)
            self.events[span.event_id] = dict(
                id=span.event_id, source=source, name=span.name, start_ns=span.mono_start_ns,
                end_ns=span.mono_end_ns, sim_time_ns=span.sim_time_ns, process=process,
                thread=str(span.tid or thread or span.lane), producer=producer)


def domain_of(event: dict) -> str:
    """An operation's clock domain: its process's host (one monotonic clock per host)."""
    return (event["process"] or {}).get("host") or "host"


def barrier_rules(barrier: dict | None) -> list[dict]:
    """A barrier's two match rules: dispatch (phase -> each branch) and acknowledgement (branch end -> its wait end)."""
    if not barrier:
        return []
    return [{"from": barrier["phase"], "to": barrier["branch"], "key": barrier["dispatch_key"],
             "from_endpoint": "start", "to_endpoint": "start", "fan_out": True},
            {"from": barrier["branch"], "to": barrier["wait"], "key": barrier["ack_key"],
             "from_endpoint": "end", "to_endpoint": "end", "relationship": "completion"}]


def rule_reports(rules: list[dict], links: list[dict], diagnostics: list[dict]) -> list[dict]:
    """Per rule: links made, key values with several candidates (ambiguous) or one side only (unmatched)."""
    reports = [dict(rule=f"{r['from']} -> {r['to']} by key.{r['key']}", matched=0, ambiguous=0, unmatched=0,
                    missing_key=0, unscoped=0) for r in rules]
    for link in links:
        reports[int(link["id"].split(":")[1])]["matched"] += 1
    for item in diagnostics:
        report = reports[item["rule"]]
        if item["reason"] == "missing or repeated key":
            report["missing_key"] += 1
        elif item["reason"].startswith("no ") and item["reason"].endswith(" to scope the key"):
            report["unscoped"] += 1
        elif item["from_candidates"] and item["to_candidates"]:
            report["ambiguous"] += 1
        else:
            report["unmatched"] += 1
    return reports


def step_anchors(capture: Capture, definition: dict) -> list[dict]:
    """A root anchor per step operation and a child anchor per phase operation of the same log inside it."""
    step = definition.get("step")
    if not step:
        return []
    name, service = step["anchor"], step.get("service")
    roots = sorted((e for e in capture.events.values() if e["name"] == name
                    and (service is None or (e["process"] or {}).get("service") == service)),
                   key=lambda e: e["start_ns"])
    anchors = [dict(id=f"step-{i}", event=e["id"], label=f"{name} {i}") for i, e in enumerate(roots)]
    phases = [name_pattern(n) for n in definition.get("phases", [])]
    if definition.get("barrier"):
        phases.append(name_pattern(definition["barrier"]["phase"]))
    by_source: dict[str, list] = {}
    for event in capture.events.values():
        if any(pattern.match(event["name"]) for pattern in phases):
            by_source.setdefault(event["source"], []).append(event)
    for index, root in enumerate(roots):
        for event in by_source.get(root["source"], []):
            if root["start_ns"] <= event["start_ns"] < root["end_ns"]:
                anchors.append(dict(id=f"step-{index}:{event['id']}", event=event["id"], parent=f"step-{index}",
                                    label=event["name"]))
    return anchors


def barrier_branches(dispatched: list[dict], acknowledged: list[dict], events: dict) -> dict[str, list]:
    """Per phase operation, its branches as ``[branch, wait or None, latest, possibly latest]``."""
    wait_of = {link["from"]: events[link["to"]] for link in acknowledged}
    found: dict[str, list] = {}
    for link in dispatched:
        found.setdefault(link["from"], []).append([events[link["to"]], wait_of.get(link["to"]), False, False])
    return found


def mark_latest(branches: dict[str, list], to_reference, chosen: dict) -> dict[str, int]:
    """Mark each phase's latest branch; returns how many phases each basis decided.

    The latest branch ended last on the aligned clock; branches within the
    clocks' combined uncertainty of it are possibly latest. Without alignment
    for every branch, the wait that ended last decides, which is only right
    when the owner waits for its branches concurrently (an owner that receives
    acknowledgements in a fixed order always ends its last wait last).
    """
    basis = {"aligned branch end": 0, "wait end (unaligned)": 0}
    for rows in branches.values():
        ends = [(to_reference(domain_of(row[0]), row[0]["end_ns"]), row) for row in rows]
        if ends and all(end is not None for end, _ in ends):
            uncertainty = lambda row: chosen.get(domain_of(row[0]), {}).get("uncertainty_ns", 0)
            end, latest = max(ends, key=lambda pair: pair[0])
            latest[2] = True
            for other, row in ends:
                row[3] = other + uncertainty(row) >= end - uncertainty(latest)
            basis["aligned branch end"] += 1
        elif any(row[1] for row in rows):
            max((row for row in rows if row[1]), key=lambda row: row[1]["end_ns"])[2] = True
            basis["wait end (unaligned)"] += 1
    return basis


def branch_anchors(anchors: list[dict], branches: dict[str, list]) -> list[dict]:
    """Child anchors under each phase anchor: one per branch, with ``latest`` and ``possibly_latest``."""
    found = []
    for anchor in [a for a in anchors if a.get("parent")]:
        for branch, wait, latest, possible in branches.get(anchor["event"], []):
            service = (branch["process"] or {}).get("service", branch["source"])
            found.append(dict(id=f"{anchor['id']}/{branch['id']}", event=branch["id"], parent=anchor["id"],
                              label=f"{service} {branch['name']}", branch=True, latest=latest,
                              possibly_latest=possible or latest, **({"wait": wait["id"]} if wait else {})))
    return found


def phase_summaries(anchors: list[dict], breakdowns: list[dict], events: dict, to_reference, chosen: dict) -> list[dict]:
    """Per barrier phase of a step, in step then start order: its branches and its part of the step breakdown.

    Times are on the reference clock (``None`` for an unaligned host). Each
    segment gets a ``role``: ``dispatch`` and ``ack`` (waits before and after
    the latest branch), ``branch`` (inside it) or ``owner`` (the phase owner's
    own work, when no branch is latest).
    """
    children: dict[str, list] = {}
    for anchor in anchors:
        if anchor.get("parent"):
            children.setdefault(anchor["parent"], []).append(anchor)
    branches_of = {parent: [a for a in rows if a.get("branch")] for parent, rows in children.items()}
    segments_of = {b["anchor"]: b["segments"] for b in breakdowns}
    on_reference = lambda event, t: to_reference(domain_of(event), t)
    found = []
    for root in [a for a in anchors if "parent" not in a]:
        phases = sorted((a for a in children.get(root["id"], []) if branches_of.get(a["id"])),
                        key=lambda a: events[a["event"]]["start_ns"])
        owner = events[root["event"]]
        for phase in phases:
            event = events[phase["event"]]
            rows = []
            for anchor in branches_of[phase["id"]]:
                branch = events[anchor["event"]]
                host = domain_of(branch)
                aligned = to_reference(host, 0) is not None
                rows.append(dict(anchor=anchor["id"], event=branch["id"],
                                 service=(branch["process"] or {}).get("service", branch["source"]), host=host,
                                 start_ns=on_reference(branch, branch["start_ns"]),
                                 end_ns=on_reference(branch, branch["end_ns"]),
                                 uncertainty_ns=chosen.get(host, {}).get("uncertainty_ns", 0) if aligned else None,
                                 latest=anchor["latest"], possibly_latest=anchor["possibly_latest"],
                                 wait=anchor.get("wait")))
            latest = any(row["latest"] for row in rows)
            clipped, after = [], False
            for segment in segments_of.get(root["id"], []):
                start, end = max(segment["start_ns"], event["start_ns"]), min(segment["end_ns"], event["end_ns"])
                if end <= start:
                    continue
                if segment["kind"] == "wait":
                    role = "ack" if after else "dispatch"
                else:
                    after, role = True, "branch" if latest else "owner"
                clipped.append(dict(segment, start_ns=on_reference(owner, start), end_ns=on_reference(owner, end),
                                    role=role))
            found.append(dict(step=root["id"], anchor=phase["id"], name=event["name"],
                              start_ns=on_reference(event, event["start_ns"]), end_ns=on_reference(event, event["end_ns"]),
                              branches=rows, segments=clipped))
    return found


def sources(capture: Capture) -> list[dict]:
    """Enrichment sources: each log's clock domain (its host) and, for a single-process log, its identity."""
    rows = []
    for source in capture.sources:
        row = dict(id=source["id"], path=source["path"])
        processes = [capture.processes[i] for i in source["processes"]]
        hosts = {p.get("host") for p in processes if p.get("host")}
        if len(hosts) == 1:
            row["clock_domain"] = hosts.pop()
        if len(processes) == 1:
            row.update(process_instance=processes[0]["instance"],
                       **{k: processes[0][k] for k in ("service", "role", "host") if k in processes[0]})
        rows.append(row)
    return rows


def resolve(capture: Capture, definition: dict | None = None, alignment=None) -> tuple[dict, dict]:
    """``(enrichment, check)`` for a read capture, an optional definition and optional measured alignments.

    ``definition`` is a path or dict (see ``load_definition``); ``alignment`` is a list (or ``{"alignments": [...]}``) of measured clock
    alignments; without one for a host, bounds from cross-host links are used.
    """
    definition = load_definition(definition) if definition else {}
    events = capture.events
    declared = list(definition.get("match_rules", []))
    rules = declared + barrier_rules(definition.get("barrier"))
    links, diagnostics = match_keys(capture.spans, rules,
                                    lambda span, scope: (events[span.event_id]["process"] or {}).get(scope))
    reports = rule_reports(rules, links, diagnostics)

    anchors = step_anchors(capture, definition)
    roots = [a for a in anchors if "parent" not in a]
    branches = {}
    if definition.get("barrier"):
        by_rule = lambda i: [link for link in links if int(link["id"].split(":")[1]) == i]
        branches = barrier_branches(by_rule(len(declared)), by_rule(len(declared) + 1), events)

    hosts = {domain_of(e) for e in events.values() if e["process"] is not None}
    reference = domain_of(events[roots[0]["event"]]) if roots else (min(hosts) if hosts else "host")
    supplied = clocks.given(alignment) if alignment else []
    linked, link_notes = clocks.from_links(clocks.bounds(links, events, domain_of, reference), reference)
    chosen, alignment_problems = clocks.choose(hosts, reference, supplied, linked)
    to_reference = clocks.mapper(chosen, reference)
    latest_basis = mark_latest(branches, to_reference, chosen)
    anchors += branch_anchors(anchors, branches)

    breakdowns = []
    if definition.get("breakdown") and roots:
        root_of = {r["id"]: r["event"] for r in roots}
        phases_of: dict[str, list] = {}
        for anchor in anchors:
            if anchor.get("parent") in root_of:
                phases_of.setdefault(root_of[anchor["parent"]], []).append(events[anchor["event"]])
        breakdowns = step_breakdowns([dict(anchor=r["id"], event=events[r["event"]]) for r in roots], phases_of,
                                     branches, Index(list(events.values()), links), domain_of, to_reference)

    problems = []
    if capture.without_process and capture.processes:
        problems.append(f"{sum(capture.without_process.values())} operations in {len(capture.without_process)} "
                        "logs belong to no declared process")
    problems += [f"rule {r['rule']} matched nothing" for r in reports if not r["matched"]]
    problems += [f"rule {r['rule']} is ambiguous for {r['ambiguous']} key values" for r in reports if r["ambiguous"]]
    if definition.get("step") and not roots:
        problems.append(f"step anchor {definition['step'].get('anchor')!r} recorded no operation")
    problems += alignment_problems
    unaligned = sorted(hosts - set(chosen) - {reference})
    if unaligned and len(hosts) > 1:
        problems.append(f"no clock alignment for {', '.join(unaligned)}")
    if definition.get("breakdown") and len(breakdowns) < len(roots):
        problems.append(f"{len(roots) - len(breakdowns)} of {len(roots)} steps have no complete breakdown")

    check = dict(schema="yatp-links-check-v1", passed=not problems, problems=problems,
                 processes=len(capture.processes), operations=len(events),
                 operations_without_process=capture.without_process, rules=reports, links=len(links),
                 steps=len(roots),
                 barrier_phases=len(branches), latest_basis=latest_basis, breakdowns=len(breakdowns),
                 alignment=dict(reference=reference,
                                chosen={d: dict(basis=r["basis"], offset_ns=r["offset_ns"], uncertainty_ns=r["uncertainty_ns"])
                                        for d, r in chosen.items()},
                                link_bounds={d: dict(lower_ns=r["lower_ns"], upper_ns=r["upper_ns"]) for d, r in linked.items()},
                                notes=link_notes))
    enrichment = dict(schema=SCHEMA, reference=reference, sources=sources(capture), anchors=anchors, memberships=[],
                      links=links, breakdowns=breakdowns, alignments=clocks.published(chosen))
    if definition.get("barrier"):
        enrichment["phases"] = phase_summaries(anchors, breakdowns, events, to_reference, chosen)
    return enrichment, check


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", type=Path, action="append", default=[], required=True)
    parser.add_argument("--definition", type=Path, help=f"Optional {DEFINITION}: step, match_rules, barrier, breakdown")
    parser.add_argument("--out", type=Path, required=True, help="Enrichment document to write")
    parser.add_argument("--check", type=Path, help="Check document to write (default: <out stem>.check.json beside --out)")
    parser.add_argument("--alignment", type=Path, help="Optional measured clock alignments (list or {alignments: [...]})")
    parser.add_argument("--strict", action="store_true", help="Exit 1 when the check reports problems")
    args = parser.parse_args(argv)
    try:
        definition = load_definition(args.definition) if args.definition else None
        capture = Capture()
        stems: dict[str, int] = {}
        for supplied, resolved in resolve_log_paths(args.log):
            stems[supplied.stem] = stems.get(supplied.stem, 0) + 1
            count = stems[supplied.stem]
            capture.read(supplied.stem if count == 1 else f"{supplied.stem}-{count}", resolved)
        given = json.loads(args.alignment.read_text()) if args.alignment else None
        enrichment, check = resolve(capture, definition, given)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    args.out.write_text(json.dumps(json_safe(enrichment), indent=1) + "\n")
    (args.check or args.out.with_name(f"{args.out.stem}.check.json")).write_text(json.dumps(check, indent=1) + "\n")
    print(f"wrote {args.out}  links={len(enrichment['links'])}  steps={check['steps']}  breakdowns={check['breakdowns']}  "
          f"aligned={sorted(check['alignment']['chosen'])}  "
          f"check={'passed' if check['passed'] else 'problems: ' + '; '.join(check['problems'])}")
    return 1 if args.strict and not check["passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
