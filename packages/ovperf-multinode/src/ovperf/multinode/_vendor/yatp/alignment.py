# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Clock alignment between hosts, from the best evidence a capture has.

Each host's monotonic clock counts from its own boot. An alignment maps a
domain's timestamps onto a reference domain's clock:

    reference = local + offset_ns + drift * (local - origin_ns)

``drift`` and ``origin_ns`` are optional (a constant offset when absent).
Two sources, in order of preference:

1. **given**: measured by whoever ran the capture (for example ovperf's clock
   samples), passed with ``yatp links --alignment``. Rows may refer to any
   domain; each is an exact affine map, so inverting and composing them
   carries every connected domain onto the reference (see ``derive``);
2. **links**: bounds from observed relationships between hosts. A cause
   cannot follow its effect, so every cross-host link bounds the offset;
   links in both directions close the interval.

A host with neither stays unaligned and is reported. Every alignment records
its ``basis`` and ``uncertainty_ns``.
"""

from __future__ import annotations

import heapq


def given(rows) -> list[dict]:
    """Supplied alignment rows, in order; a document may be a list or ``{"alignments": [...]}``."""
    rows = rows.get("alignments", []) if isinstance(rows, dict) else rows
    found = []
    for row in rows:
        for name in ("domain", "reference", "offset_ns", "uncertainty_ns"):
            if row.get(name) is None:
                raise ValueError(f"alignment requires {name}")
        if int(row["uncertainty_ns"]) < 0:
            raise ValueError("alignment uncertainty must be nonnegative")
        aligned = dict(domain=str(row["domain"]), reference=str(row["reference"]), offset_ns=int(row["offset_ns"]),
                       uncertainty_ns=int(row["uncertainty_ns"]), basis=row.get("basis") or "given")
        if row.get("drift") is not None:
            aligned.update(drift=float(row["drift"]), origin_ns=int(row.get("origin_ns", 0)))
        found.append(aligned)
    return found


def _shift(m, t):
    """``m(t) - t`` for a map ``(offset, drift, origin)`` (``None`` is the identity)."""
    if m is None:
        return 0
    offset, drift, origin = m
    return offset if not drift else offset + drift * (t - origin)


def _leg(row, inverted):
    """A row as a map ``(offset, drift, origin)`` from its domain's clock, or from its reference's when inverted.

    ``r = t + o + k (t - c)`` inverts exactly to ``t = r - o - k/(1+k) (r - (c + o))``: the inverse keeps
    the row's origin, carried onto the other clock.
    """
    o, k, c = row["offset_ns"], row.get("drift", 0.0), row.get("origin_ns")
    if not inverted:
        return (o, k, c)
    return (-o, -k / (1 + k), c + o) if k else (-o, 0.0, None)


def _compose(f, g):
    """``g(f(t))`` as one map. The origin is ``f``'s (the leg on the domain's own clock), or, when ``f`` has
    no drift, ``g``'s carried back through ``f``; drift composes exactly: ``(1+k1)(1+k2) - 1``."""
    if g is None:
        return f
    (o1, k1, c1), (o2, k2, c2) = f, g
    if not k1 and not k2:
        return (o1 + o2, 0.0, None)
    c = c1 if k1 else c2 - o1
    d1 = _shift(f, c)
    return (d1 + (o2 if not k2 else o2 + k2 * ((c - c2) + d1)), k1 + k2 + k1 * k2, c)


def derive(rows: list[dict], reference: str) -> tuple[dict[str, dict], list[str]]:
    """Every domain the rows connect to ``reference``, mapped onto it, and the problems found.

    A row is used as given or inverted; a domain's alignment follows the path of rows with the smallest
    summed ``uncertainty_ns`` (then fewest hops, then row order). A path of one forward row returns that
    row unchanged; a longer or inverted one names its intermediates (``via``) and inverted rows in
    ``basis``, and is exact up to rounding ``offset_ns`` to whole ns. A row mapping a clock onto itself is
    ignored, and a row off the chosen paths that disagrees with them by more than the uncertainties
    allow is reported.
    """
    problems, usable = [], []
    for i, row in enumerate(rows):
        if row["domain"] == row["reference"]:
            problems.append(f"{row['domain']}: given alignment maps its clock onto itself")
        else:
            usable.append((i, row))
    best = {reference: (0, 0, (), None)}   # domain: (uncertainty, hops, row path, map to reference)
    heap, done = [(0, 0, (), reference)], set()
    while heap:
        cost, hops, path, here = heapq.heappop(heap)
        if here in done:
            continue
        done.add(here)
        for i, row in usable:
            if here not in (row["domain"], row["reference"]):
                continue
            inverted = row["domain"] == here
            there = row["reference"] if inverted else row["domain"]
            key = (cost + row["uncertainty_ns"], hops + 1, path + (i,))
            if there not in done and (there not in best or key < best[there][:3]):
                best[there] = key + (_compose(_leg(row, inverted), best[here][3]),)
                heapq.heappush(heap, key + (there,))
    derived = {}
    for domain, (cost, hops, path, m) in best.items():
        if domain == reference:
            continue
        legs = [rows[i] for i in reversed(path)]   # from the domain towards the reference
        if hops == 1 and legs[0]["domain"] == domain:
            derived[domain] = dict(legs[0])
            continue
        nodes, inverted = [domain], []
        for leg in legs:
            forward = leg["domain"] == nodes[-1]
            nodes.append(leg["reference"] if forward else leg["domain"])
            if not forward:
                inverted.append(f"{leg['domain']}->{leg['reference']}")
        bases = list(dict.fromkeys(leg["basis"] for leg in legs))
        basis = " + ".join(bases) + (f" via {', '.join(nodes[1:-1])}" if len(nodes) > 2 else "")
        basis += f" inverting {', '.join(inverted)}" if inverted else ""
        row = dict(domain=domain, reference=reference, offset_ns=round(m[0]), uncertainty_ns=cost, basis=basis)
        if m[2] is not None:
            row.update(drift=m[1], origin_ns=m[2])
        derived[domain] = row
    used = {i for _, _, path, _ in best.values() for i in path}
    for i, row in usable:
        a, b = best.get(row["domain"]), best.get(row["reference"])
        if i in used or a is None or b is None:
            continue
        t = row.get("origin_ns", a[3][2] if a[3] and a[3][2] is not None else 0)
        step = _shift(_leg(row, False), t)
        gap = _shift(a[3], t) - (step + _shift(b[3], t + step))
        if abs(gap) > a[0] + b[0] + row["uncertainty_ns"]:
            problems.append(f"{row['domain']}: given alignment onto {row['reference']} disagrees with the other "
                            f"given alignments by {round(gap)} ns")
    return derived, problems


def bounds(links: list[dict], events: dict[str, dict], domain_of, reference: str) -> dict[str, list]:
    """Per domain, ``[lower, upper, count]`` on its offset to ``reference`` from cross-host links.

    A link's ``from`` endpoint happens no later than its ``to`` endpoint on a
    common clock. With ``o`` a domain's offset (reference = local + o) and the
    reference's offset 0, a link from the reference gives a lower bound on the
    other domain's offset, a link into the reference an upper bound.
    """
    found: dict[str, list] = {}
    for link in links:
        if link.get("kind") != "observed":
            continue
        source, target = events.get(link["from"]), events.get(link["to"])
        if source is None or target is None:
            continue
        a, b = domain_of(source), domain_of(target)
        if a == b or reference not in (a, b):
            continue
        t_from = source["start_ns" if link.get("from_endpoint", "end") == "start" else "end_ns"]
        t_to = target["start_ns" if link.get("to_endpoint", "start") == "start" else "end_ns"]
        if a == reference:  # t_from <= t_to + o_b
            row = found.setdefault(b, [None, None, 0])
            row[0] = t_from - t_to if row[0] is None else max(row[0], t_from - t_to)
        else:  # t_from + o_a <= t_to
            row = found.setdefault(a, [None, None, 0])
            row[1] = t_to - t_from if row[1] is None else min(row[1], t_to - t_from)
        row[2] += 1
    return found


def from_links(found: dict[str, list], reference: str) -> tuple[dict[str, dict], list[str]]:
    """Alignments from closed bounds, and the problems with the others (one-sided or contradictory)."""
    aligned, problems = {}, []
    for domain, (lower, upper, count) in sorted(found.items()):
        if lower is None or upper is None:
            problems.append(f"{domain}: links bound its clock on one side only")
        elif lower > upper:
            problems.append(f"{domain}: links contradict each other by {lower - upper} ns (drift or a wrong link)")
        else:
            aligned[domain] = dict(domain=domain, reference=reference, offset_ns=(lower + upper) // 2,
                                   uncertainty_ns=(upper - lower + 1) // 2,
                                   basis=f"bounds from {count} observed cross-host links (constant offset)",
                                   lower_ns=lower, upper_ns=upper)
    return aligned, problems


def choose(domains: set[str], reference: str, supplied: list, linked: dict) -> tuple[dict, list[str]]:
    """One alignment per domain, given (derived onto ``reference``) > links; a given one outside the link
    bounds, or given rows that disagree, are problems."""
    named = {row[k] for row in supplied for k in ("domain", "reference")}
    supplied, problems = derive(supplied, reference)
    chosen = {}
    for domain in sorted(domains - {reference}):
        if domain in named and domain not in supplied:
            problems.append(f"{domain}: given alignments do not connect it to {reference}")
        if domain in supplied:
            row = supplied[domain]
            check = linked.get(domain)
            if check and not check["lower_ns"] - row["uncertainty_ns"] <= row["offset_ns"] <= check["upper_ns"] + row["uncertainty_ns"]:
                problems.append(f"{domain}: given offset {row['offset_ns']} ns lies outside the bounds the links allow "
                                f"[{check['lower_ns']}, {check['upper_ns']}]")
            chosen[domain] = row
        elif domain in linked:
            chosen[domain] = linked[domain]
    return chosen, problems


def mapper(chosen: dict[str, dict], reference: str):
    """``to_reference(domain, t_ns)``: ``None`` for a domain without alignment."""
    def to_reference(domain, t):
        if domain == reference:
            return t
        row = chosen.get(domain)
        if row is None:
            return None
        return round(t + row["offset_ns"] + row.get("drift", 0.0) * (t - row.get("origin_ns", 0)))
    return to_reference


def published(chosen: dict[str, dict]) -> list[dict]:
    """The yatp-enrichment-v1 ``alignments`` rows (with drift when known)."""
    keys = ("domain", "reference", "offset_ns", "uncertainty_ns", "basis", "drift", "origin_ns")
    return [{k: row[k] for k in keys if k in row} for row in chosen.values()]
