# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where each step's time went: a generic critical-path breakdown.

A step is its anchor operation. Its time is cut into consecutive segments that
add up exactly to the step, on the step owner's clock:

- outside barrier phases, the step owner's own work;
- in a barrier phase, the dispatch delay before its latest branch started, the
  latest branch itself, and the acknowledgement tail after it ended;
- inside a span being followed, at each moment the **innermost** operation
  active: nested spans on the same thread, and the remote work its observed
  links reached (aligned onto the step owner's clock), one hop deep at a time;
  in a reached process, spans on any thread with the request's simulation time
  count too (a handler waiting while a worker thread does the work).

Segments name their operation (``event``) and kind: ``local`` (the step owner's
service), ``remote`` (another service), ``wait`` (dispatch or acknowledgement)
or ``gap`` (nothing recorded). The result is the attribution this rule gives,
not a proven unique critical path: concurrent work is named by its innermost
operation, and a host without clock alignment is not entered.
"""

from __future__ import annotations

import bisect
import heapq

METHOD = "yatp critical path: latest barrier branch, innermost active operation, linked remote work"


class Index:
    """Operations by source and thread (for nesting) and cross-source links by caller."""

    def __init__(self, events: list[dict], links: list[dict]):
        self.by_thread: dict[tuple, list[dict]] = {}
        for event in events:
            self.by_thread.setdefault((event["source"], event["thread"]), []).append(event)
        self.starts = {}
        for key, rows in self.by_thread.items():
            rows.sort(key=lambda e: e["start_ns"])
            self.starts[key] = [e["start_ns"] for e in rows]
        self.by_source: dict[str, list[dict]] = {}
        for event in events:
            self.by_source.setdefault(event["source"], []).append(event)
        self.source_starts = {}
        for key, rows in self.by_source.items():
            rows.sort(key=lambda e: e["start_ns"])
            self.source_starts[key] = [e["start_ns"] for e in rows]
        self.events = {event["id"]: event for event in events}
        self.remote: dict[str, list[dict]] = {}
        for link in links:
            source, target = self.events.get(link["from"]), self.events.get(link["to"])
            if (source and target and source["source"] != target["source"] and link.get("kind") == "observed"
                    and link.get("from_endpoint", "start") == "start"):
                self.remote.setdefault(source["id"], []).append(target)

    def nested(self, span: dict, process_wide: bool = False) -> list[dict]:
        """Operations inside the span (itself included): on its own thread, or with ``process_wide``
        on any thread of its process that records the same simulation time (work done for the same request
        on a helper thread). A span without simulation time keeps to its thread."""
        if process_wide and span.get("sim_time_ns", -1) != -1:
            rows, starts = self.by_source.get(span["source"], []), self.source_starts.get(span["source"], [])
            window = rows[bisect.bisect_left(starts, span["start_ns"]):bisect.bisect_right(starts, span["end_ns"])]
            return [e for e in window if e["end_ns"] <= span["end_ns"]
                    and (e["thread"] == span["thread"] or e.get("sim_time_ns") == span["sim_time_ns"])]
        key = (span["source"], span["thread"])
        rows, starts = self.by_thread.get(key, []), self.starts.get(key, [])
        found = []
        for event in rows[bisect.bisect_left(starts, span["start_ns"]):bisect.bisect_right(starts, span["end_ns"])]:
            if event["end_ns"] <= span["end_ns"]:
                found.append(event)
        return found


def candidates(index: Index, span: dict, domain_of, to_reference, depth: int = 2) -> list[tuple]:
    """``(start, end, event)`` on the reference clock: the span, its nested work and linked remote work."""
    found, seen, frontier = [], set(), [span]
    for level in range(depth + 1):
        following = []
        for root in frontier:
            # Remote work a link reached may run on helper threads of its process.
            for event in index.nested(root, process_wide=level > 0):
                if event["id"] in seen:
                    continue
                seen.add(event["id"])
                domain = domain_of(event)
                start, end = to_reference(domain, event["start_ns"]), to_reference(domain, event["end_ns"])
                if start is None or end is None:
                    continue
                found.append((start, end, event))
                if level < depth:
                    following.extend(index.remote.get(event["id"], []))
        frontier = following
    return found


def innermost(window: tuple[int, int], spans: list[tuple]) -> list[tuple[int, int, dict | None]]:
    """Cut ``window`` into ``(start, end, event)`` naming the shortest active span; ``None`` where nothing is active."""
    lo, hi = window
    spans = [(max(a, lo), min(b, hi), e, b - a) for a, b, e in spans if b > lo and a < hi and b > a]
    cuts = sorted({lo, hi, *[t for a, b, _, _ in spans for t in (a, b)]})
    spans.sort(key=lambda s: s[0])
    active, rows, i = [], [], 0
    for a, b in zip(cuts, cuts[1:]):
        while i < len(spans) and spans[i][0] <= a:
            start, end, event, length = spans[i]
            heapq.heappush(active, (length, end, i, event))
            i += 1
        while active and active[0][1] <= a:
            heapq.heappop(active)
        event = active[0][3] if active else None
        if rows and rows[-1][2] is event and rows[-1][1] == a:
            rows[-1] = (rows[-1][0], b, event)
        else:
            rows.append((a, b, event))
    return rows


def step_breakdowns(steps: list[dict], phases_of: dict[str, list[dict]], branches: dict[str, list],
                    index: Index, domain_of, to_reference) -> list[dict]:
    """``yatp-enrichment-v1`` breakdowns for root anchors; ``steps`` are ``{"anchor": id, "event": event}``."""
    found = []
    for step in steps:
        root = step["event"]
        domain = domain_of(root)
        owner = (root["process"] or {}).get("service")
        to_raw = _inverse(to_reference, domain)
        segments = []

        def add(a, b, event, kind=None, label=None):
            if b <= a:
                return
            service = (event["process"] or {}).get("service") if event else None
            kind = kind or ("gap" if event is None else "local" if service == owner else "remote")
            label = label or (f"{service} {event['name']}" if event else "unprofiled")
            if segments and segments[-1]["event"] == (event["id"] if event else None) and segments[-1]["kind"] == kind \
                    and segments[-1]["end_ns"] == a:
                segments[-1]["end_ns"] = b
            else:
                segments.append(dict(start_ns=a, end_ns=b, kind=kind, label=label, event=event["id"] if event else None))

        def follow(window, span):
            for a, b, event in innermost(window, candidates(index, span, domain_of, to_reference)):
                add(to_raw(a), to_raw(b), event)

        cursor = root["start_ns"]
        for phase in sorted(phases_of.get(root["id"], []), key=lambda e: e["start_ns"]):
            if phase["start_ns"] > cursor:
                follow((to_reference(domain, cursor), to_reference(domain, phase["start_ns"])), root)
            latest = next((row for row in branches.get(phase["id"], []) if row[2]), None)
            if latest is None:
                follow((to_reference(domain, phase["start_ns"]), to_reference(domain, phase["end_ns"])), phase)
            else:
                branch = latest[0]
                b0 = to_reference(domain_of(branch), branch["start_ns"])
                b1 = to_reference(domain_of(branch), branch["end_ns"])
                if b0 is None:  # Unaligned host: the phase waited on it, without detail.
                    add(phase["start_ns"], latest[1]["end_ns"] if latest[1] else phase["end_ns"], branch,
                        kind="remote", label=f"{(branch['process'] or {}).get('service')} {branch['name']} (unaligned clock)")
                    add(latest[1]["end_ns"] if latest[1] else phase["end_ns"], phase["end_ns"], None, kind="wait",
                        label="acknowledgement")
                else:
                    start = max(to_raw(b0), phase["start_ns"])
                    end = min(max(to_raw(b1), start), phase["end_ns"])
                    add(phase["start_ns"], start, None, kind="wait", label=f"dispatch: {phase['name']}")
                    follow((to_reference(domain, start), to_reference(domain, end)), branch)
                    add(end, phase["end_ns"], None, kind="wait", label="acknowledgement")
            cursor = max(cursor, phase["end_ns"])
        if root["end_ns"] > cursor:
            follow((to_reference(domain, cursor), to_reference(domain, root["end_ns"])), root)
        total = sum(s["end_ns"] - s["start_ns"] for s in segments)
        if segments and total == root["end_ns"] - root["start_ns"]:
            found.append(dict(anchor=step["anchor"], method=METHOD, label="Whole step", segments=segments))
    return found


def _inverse(to_reference, domain):
    """Map reference times back onto ``domain``'s raw clock (exact for the reference domain itself)."""
    zero = to_reference(domain, 0)
    one = to_reference(domain, 1_000_000_000)
    rate = (one - zero) / 1_000_000_000
    return lambda t: round((t - zero) / rate)
