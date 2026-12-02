# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional application-supplied relationships, without capture admission."""

from pathlib import Path

from .match import resolve


SCHEMA = "yatp-enrichment-v1"


def json_safe(value, *, string_fields=(), _nanoseconds=False):
    """Preserve integer precision in arbitrary application details and reports."""
    if isinstance(value, dict):
        return {key: (str(item) if key in string_fields and isinstance(item, int)
                      else json_safe(item, string_fields=string_fields,
                                     _nanoseconds=_nanoseconds or key.endswith("_ns")))
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item, string_fields=string_fields, _nanoseconds=_nanoseconds) for item in value]
    if isinstance(value, int) and not isinstance(value, bool) and (_nanoseconds or abs(value) > 2**53 - 1):
        return str(value)
    return value


def exact_event(span, *, clock_domain="host"):
    """Serialize a parsed operation without losing integer time or identity."""
    return dict(id=span.event_id, source=span.source, line=span.line,
                producer=span.lane, name=span.name,
                start_ns=str(span.mono_start_ns), end_ns=str(span.mono_end_ns),
                sim_time_ns=str(span.sim_time_ns), pid=span.pid, tid=span.tid,
                details=span.details, clock_domain=clock_domain)


class Enrichment:
    """Resolve report references; applications remain responsible for evidence."""

    def __init__(self, document, directory=Path(".")):
        if document.get("schema") != SCHEMA:
            raise ValueError(f"unsupported enrichment schema: {document.get('schema')!r}")
        self.document = document
        self.imported = self._indexed(document.get("events", []), "event")
        self.sources = self._indexed(document.get("sources", []), "source")
        self.paths = {}
        for source in self.sources.values():
            if source.get("path"):
                path = (directory / source["path"]).resolve()
                if path in self.paths:
                    raise ValueError(f"duplicate enrichment source path: {path}")
                self.paths[path] = source["id"]
        self.anchors = self._indexed(document.get("anchors", []), "anchor")
        for anchor in self.anchors.values():
            seen = {anchor["id"]}
            parent = anchor.get("parent")
            while parent is not None:
                if parent not in self.anchors:
                    raise ValueError(f"unknown parent anchor: {parent}")
                if parent in seen:
                    raise ValueError(f"cyclic anchor parent: {parent}")
                seen.add(parent)
                parent = self.anchors[parent].get("parent")

    @staticmethod
    def _indexed(rows, kind):
        result = {}
        for row in rows:
            identity = row.get("id")
            if not isinstance(identity, str) or not identity:
                raise ValueError(f"{kind} requires a nonempty string id")
            if identity in result:
                raise ValueError(f"duplicate {kind} id: {identity}")
            result[identity] = dict(row)
        return result

    def source(self, supplied, resolved):
        identity = self.paths.get(resolved, str(supplied))
        self.sources.setdefault(identity, dict(id=identity))
        return identity

    def domain(self, source):
        return self.sources.get(source, {}).get("clock_domain", "host")

    def imported_spans(self):
        from .report import Span

        result = []
        for event in self.imported.values():
            source = event["source"]
            if source not in self.sources:
                raise ValueError(f"event {event['id']} has unknown source: {source}")
            start, end = int(event["start_ns"]), int(event["end_ns"])
            if end < start:
                raise ValueError(f"event {event['id']} ends before it starts")
            result.append(Span(event.get("producer", source), event["name"],
                               int(event["sim_time_ns"]) if event.get("sim_time_ns") is not None else -1, start,
                               (end - start) / 1e6,
                               str(event["pid"]) if event.get("pid") is not None else None,
                               str(event["tid"]) if event.get("tid") is not None else None,
                               source, int(event.get("line") or 0), event.get("details", ""),
                               end - start, event["id"]))
        return result

    def controls(self, spans, anchor_name):
        events = {span.event_id: span for span in spans}
        roots = [anchor for anchor in self.anchors.values() if not anchor.get("parent")]
        if roots:
            missing = [a["event"] for a in roots if a["event"] not in events]
            if missing:
                raise ValueError(f"root anchor events are missing: {missing}")
            return sorted((events[a["event"]] for a in roots), key=lambda s: s.mono_start_ns)
        return sorted((s for s in spans if s.name == anchor_name), key=lambda s: s.mono_start_ns)

    def normalize(self, spans, ticks, excluded_metrics=()):
        events = {}
        for span in spans:
            if span.event_id in events:
                raise ValueError(f"duplicate event id: {span.event_id}")
            row = exact_event(span, clock_domain=self.domain(span.source))
            original = self.imported.get(span.event_id)
            if original:
                row.update({k: v for k, v in original.items()
                            if k not in ("start_ns", "end_ns", "sim_time_ns", "clock_domain")})
            events[span.event_id] = row
        frame_indices = {t.control.event_id: t.index for t in ticks}
        anchors = []
        for anchor in self.anchors.values():
            row = dict(anchor)
            root = anchor
            while root.get("parent"):
                root = self.anchors[root["parent"]]
            row["frame_index"] = frame_indices.get(root["event"])
            row.setdefault("label", row["id"])
            row["resolved"] = row["event"] in events
            anchors.append(row)
        if not self.anchors:
            anchors = [dict(id=t.control.event_id, event=t.control.event_id,
                            label=t.control.name, frame_index=t.index, resolved=True) for t in ticks]
        matched, diagnostics = resolve(spans, self.document.get("match_rules", []))
        links = []
        for index, link in enumerate([*self.document.get("links", []), *matched]):
            row = dict(link)
            row.setdefault("id", f"link:{index}")
            row.setdefault("from_endpoint", "end")
            row.setdefault("to_endpoint", "start")
            row.setdefault("relationship", "communication")
            if row.get("kind") not in ("observed", "inferred") or not row.get("evidence"):
                raise ValueError(f"link {row['id']} requires kind and evidence")
            if any(row[k] not in ("start", "end") for k in ("from_endpoint", "to_endpoint")):
                raise ValueError(f"invalid endpoint in link {row['id']}")
            if not all(isinstance(row.get(k), str) for k in ("from", "to")):
                raise ValueError(f"invalid event reference in link {row['id']}")
            row["resolved"] = row["from"] in events and row["to"] in events
            links.append(row)
        self._indexed(links, "link")
        memberships = self.document.get("memberships", [])
        for member in memberships:
            if member.get("anchor") not in self.anchors or not isinstance(member.get("event"), str):
                raise ValueError(f"invalid membership: {member}")
        breakdowns = []
        for item in self.document.get("breakdowns", []):
            if item.get("anchor") not in self.anchors or not item.get("method"):
                raise ValueError("breakdown requires a known anchor and attribution method")
            row = dict(item)
            segments = []
            previous = None
            parent = events.get(self.anchors[item["anchor"]]["event"])
            for segment in sorted(item.get("segments", []), key=lambda s: int(s["start_ns"])):
                start, end = int(segment["start_ns"]), int(segment["end_ns"])
                if end < start or (previous is not None and start < previous):
                    raise ValueError("breakdown segments overlap or have negative duration")
                if parent and not int(parent["start_ns"]) <= start <= end <= int(parent["end_ns"]):
                    raise ValueError("breakdown segment lies outside its anchor interval")
                segments.append(dict(segment, start_ns=str(start), end_ns=str(end)))
                previous = end
            row["segments"] = segments
            breakdowns.append(row)
        alignments = []
        domains = {self.domain(source) for source in self.sources}
        aligned = set()
        for alignment in self.document.get("alignments", []):
            row = dict(alignment)
            if row.get("domain") not in domains or row.get("reference") not in domains:
                raise ValueError("alignment requires declared clock domains")
            if row["domain"] == row["reference"] or row["domain"] in aligned:
                raise ValueError("alignment requires distinct, unique domains")
            if not row.get("basis") or int(row["uncertainty_ns"]) < 0:
                raise ValueError("alignment requires basis and nonnegative uncertainty")
            row["offset_ns"], row["uncertainty_ns"] = str(int(row["offset_ns"])), str(int(row["uncertainty_ns"]))
            aligned.add(row["domain"])
            alignments.append(row)
        if any(row["reference"] in aligned for row in alignments):
            raise ValueError("chained clock alignments are unsupported")
        return json_safe(dict(schema=SCHEMA, sources=list(self.sources.values()), events=list(events.values()),
                    anchors=anchors, memberships=memberships, links=links,
                    match_diagnostics=diagnostics,
                    breakdowns=breakdowns, alignments=alignments,
                    anchor_clock_domain=self.domain(ticks[0].control.source) if ticks else None,
                    excluded_metrics=list(excluded_metrics)))
