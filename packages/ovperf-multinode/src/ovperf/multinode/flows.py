# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measured TCP and UDP traffic per flow from the eBPF flow tracer, read as the TCP sampler's sockets are.

The node's TCP sampler (``_coordination_node.sample_tcp`` with ``--flows``), running as root, attaches two
``cgroup_skb`` programs (ingress and egress) at the host's cgroup v2 root and reads their flow map on every read of
its loop into ``export/flows/flows.jsonl`` (collected as ``<host>/artifacts/flows/flows.jsonl``). Each flow is one
socket's traffic with one peer, TCP or UDP, short-lived ones included, attributed by the socket's cgroup: a
container's cgroup is its owner's whatever process in it made the socket, so ownership needs no descriptor reading.
Lines, one JSON object each, every timestamp CLOCK_MONOTONIC ns on that host:

- ``header``: ``schema_version``, ``source``, ``period_s``, ``kernel``, ``map``, ``cgroup_root``, ``owners``;
- ``flow_error``: ``stage`` (``sudo``, ``feature``, ``map_create``, ``prog_load``, ``attach`` or ``read``),
  ``errno``, ``message``, ``verifier_log``. Any stage but ``read`` means the tracer never measured; a ``read``
  error stops the reads mid-run, so a window past it is not bracketed;
- ``cgroup``: ``id``, ``owner`` (or ``null``), ``path``, ``exclusive``, ``netns``, optionally ``via`` (``pod``: an
  unlisted leaf under a known Pod), ``name`` (what an unowned remainder is called) and ``extra_pids``. A later
  line for the same id replaces the earlier one;
- ``flow``: ``id``, ``cgroup``, ``cookie``, ``protocol`` (``tcp``/``udp``), ``local``, ``peer``, and once a
  socket-cookie join refined it, ``owner`` and ``pid``. A later line for the same id adds to the earlier one;
- reads: ``start_ns``, ``end_ns``, ``f`` (each changed flow's cumulative ``[id, out_payload, in_payload, out_wire,
  in_wire, out_packets, in_packets, last_ns, first_ns]``), ``drops`` (cumulative ``map_full``, ``parse`` and
  ``lost_bytes``, or ``map_full_bytes`` as the tracer's read names it: packets, and their bytes, that neither the
  flow map nor its overflow map could hold),
  ``overflow`` and ``other`` (cumulative ``{cgroup: [bytes, packets]}``: flows kept per cgroup without ports when
  the flow map was full, and traffic that is neither TCP nor UDP) and ``evicted``;
- ``flow_cost``: what the reads cost.

``read_flows`` gives the same document shape ``ovperf.multinode.tcp.read_tcp`` does (``header``, ``sockets``,
``reads``), so the TCP reduction attributes flows exactly as it attributes sockets. A flow's owner is its
cgroup's when that cgroup is exclusive (every container's, and a Pod's unlisted leaves, ``via: pod``), else the
owner a socket-cookie join gave it, else none: an unowned flow is kept with its bytes (``unowned``), never
dropped and never an edge. Payload bytes are the counters: the TCP sampler's ``bytes_acked``/``bytes_received``
count payload too. Wire bytes and packets ride along for the comparison with the interface counters.

``window_checks`` and ``cross_check`` are the reduction's tests of a host's eBPF measurement: lost bytes and
attribution (whether the host falls back to the TCP sampler) and the agreement of both sources on every TCP
connection both saw on two reads (a warning, never a failure).
"""
from __future__ import annotations

import bisect
import json
from pathlib import Path
import re

SOURCE = "ebpf"
FALLBACK = "sock_diag"
UNOWNED = "unowned"
RELEASE = "release"  # Unowned traffic inside the release's Pods and containers (``unowned_scope``).
HOST = "host"  # Unowned traffic of the rest of the host.
LOST_SHARE = .01  # Bytes the maps could not hold above this share of a host's window bytes send it to the fallback.
EDGE_BYTES = 64 * 1024  # Unacked in-flight data at a window edge; also what "owned bytes" must exceed to count.
CROSS_CHECK_SHARE = .02  # eBPF and tcp_info may differ by this share of tcp_info's bytes (retransmits, duplicates).
_COUNTERS = 6  # out_payload, in_payload, out_wire, in_wire, out_packets, in_packets


def _normal(endpoint: str) -> str:
    """An IPv4-mapped IPv6 endpoint (``[::ffff:10.0.0.1]:80``) as IPv4 (``10.0.0.1:80``), as sock_diag's are written,
    so a dual-stack socket joins its IPv4 peer by tuple."""
    if not endpoint:
        return endpoint
    address, port = endpoint.rsplit(":", 1)
    bare = address.strip("[]")
    if bare.lower().startswith("::ffff:") and "." in bare:
        return f"{bare[7:]}:{port}"
    return endpoint


def unowned_name(cgroup_id, cgroup: dict | None) -> str:
    """What an unowned flow's bytes are reported as: ``unowned:<name>``, the cgroup's ``name`` (a container shared
    by two owners), else its owner, else its path, else its id. Never anonymous."""
    cgroup = cgroup or {}
    return f"{UNOWNED}:{cgroup.get('name') or cgroup.get('owner') or cgroup.get('path') or f'cgroup {cgroup_id}'}"


# A Pod's uid in a cgroup path, cgroupfs (``pod<uid>``) or systemd (``pod<uid with underscores>``), in any layout:
# K3s's flat ``kubepods-pod<uid>.slice:cri-containerd:<id>`` leaves name it as nested ones do.
_POD_UID = re.compile(r"pod([0-9a-f]{8})[-_]([0-9a-f]{4})[-_]([0-9a-f]{4})[-_]([0-9a-f]{4})[-_]([0-9a-f]{12})")
# A container's own cgroup: its last component ends with its 64-hex id (``docker-<id>.scope``, ``<id>``, ``…:<id>``).
_CONTAINER_ID = re.compile(r"(?:^|[^0-9a-f])[0-9a-f]{64}(?:\.scope)?$")


def _pod_uid(path: str | None) -> str | None:
    found = _POD_UID.search(path) if path else None
    return "-".join(found.groups()) if found else None


def _container(path: str | None) -> bool:
    return bool(path and _CONTAINER_ID.search(path.rstrip("/").rsplit("/", 1)[-1]))


def unowned_scope(document: dict):
    """How a document's unowned traffic is reported: a function of an unowned socket or flow giving ``RELEASE``
    (inside the release's Pods and containers, yet no owner's: a coverage gap, warned about) or ``HOST`` (the rest
    of the host: its services, a K3s server, other Pods, ovperf's own processes; information only).

    The release's are a TCP sampler's foreign sockets (it lists only the owners' network namespaces) and a flow
    whose cgroup an owner claims but shares (a cookie join missed it), is in a Pod one of the owners' cgroups is in
    (an unlisted container, an init container, an exec), or is a container in an owner's network namespace (a
    sidecar sharing its network) unless the host's own processes use that namespace too (host networking)."""
    cgroups = document.get("cgroups") or {}
    owned = [c for c in cgroups.values() if c.get("owner")]
    pods = {_pod_uid(c.get("path")) for c in owned} - {None}
    namespaces = {c.get("netns") for c in owned} | {s.get("netns") for s in document.get("sockets", {}).values()}
    hosts = {c.get("netns") for c in cgroups.values()
             if not c.get("owner") and c.get("path") and not _container(c["path"]) and _pod_uid(c["path"]) is None}
    namespaces -= hosts | {None}

    def scope(record: dict) -> str:
        if "cgroup" not in record:  # A TCP sampler's foreign socket.
            return RELEASE
        cgroup = cgroups.get(record["cgroup"]) or {}
        path = cgroup.get("path")
        if cgroup.get("owners") or _pod_uid(path) in pods or (
                _container(path) and cgroup.get("netns") in namespaces):
            return RELEASE
        return HOST
    return scope


def _owner(flow: dict, cgroup: dict | None) -> str | None:
    """A flow's owner: its exclusive cgroup's (every process in it is that owner's, whatever made the socket), else
    the cookie join's (``owner`` on its ``flow`` line), else none."""
    if cgroup and cgroup.get("owner") and cgroup.get("exclusive", True):
        return cgroup["owner"]
    return flow.get("owner")


def read_flows(path: Path) -> dict:
    """A flow tracer file as ``ovperf.multinode.tcp.read_tcp``'s document: ``header``, the owned flows as
    ``sockets`` by id (each ``owner``, ``local``, ``peer``, ``protocol``, ``cookie``, ``cgroup``, ``netns`` and, once
    joined, ``pid``), ``reads`` as ``(start_ns, end_ns, changes)`` with each changed flow's six cumulative counters
    (payload, wire and packets, out and in: ``tcp``'s code uses the first two as sent and received), ``times`` (per
    read, each changed flow's ``(first_ns, last_ns)``), ``extras`` (per read its ``drops``, ``overflow``, ``other``
    and ``evicted``), the ``unowned`` flows (each with the ``name`` its bytes are reported under), the ``cgroups``,
    ``error`` (the first ``flow_error`` that kept the tracer from measuring), ``errors`` (every one) and ``cost``.
    A flow is counted from the first read that saw it, whenever its cgroup or cookie join named its owner."""
    header, cgroups, flows, reads, times, extras, errors, cost = {}, {}, {}, [], [], [], [], None
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue  # A read cut short by the sampler's stop.
        if "header" in row:
            header = row["header"]
        elif "flow_error" in row:
            errors.append(row["flow_error"])
        elif "cgroup" in row:
            cgroups[row["cgroup"]["id"]] = row["cgroup"]
        elif "flow" in row:
            flows[row["flow"]["id"]] = {**flows.get(row["flow"]["id"], {}), **row["flow"]}
        elif "start_ns" in row:
            changes, seen = {}, {}
            for entry in row.get("f", []):
                values = [int(v or 0) for v in entry[1:1 + _COUNTERS]]
                changes[entry[0]] = tuple(values + [0] * (_COUNTERS - len(values)))
                last = entry[7] if len(entry) > 7 else None
                seen[entry[0]] = (entry[8] if len(entry) > 8 else None, last)
            reads.append((row["start_ns"], row["end_ns"], changes))
            times.append(seen)
            extras.append({"drops": row.get("drops") or {}, "overflow": row.get("overflow") or {},
                           "other": row.get("other") or {}, "evicted": row.get("evicted", 0)})
        elif "flow_cost" in row:
            cost = row["flow_cost"]
    sockets, unowned = {}, {}
    for ident, flow in flows.items():
        cgroup = cgroups.get(flow.get("cgroup"))
        record = {"id": ident, "owner": _owner(flow, cgroup), "local": _normal(flow.get("local", "")),
                  "peer": _normal(flow.get("peer", "")), "protocol": flow.get("protocol", "tcp"),
                  "cookie": flow.get("cookie"), "cgroup": flow.get("cgroup"),
                  **({"netns": cgroup["netns"]} if cgroup and cgroup.get("netns") is not None else {}),
                  **({"pid": flow["pid"]} if flow.get("pid") is not None else {})}
        if record["owner"] is None:
            unowned[ident] = {**record, "name": unowned_name(flow.get("cgroup"), cgroup)}
        else:
            sockets[ident] = record
    measuring = [error for error in errors if error.get("stage") != "read"]
    return {"source": SOURCE, "header": header, "sockets": sockets, "unowned": unowned, "reads": reads,
            "times": times, "extras": extras, "cgroups": cgroups, "error": measuring[0] if measuring else None,
            "errors": errors, "cost": cost}


def error_reason(error: dict) -> str:
    """Why the tracer never measured, in a few words: ``no passwordless sudo`` for the ``sudo`` stage, else the
    stage, the message and the errno."""
    stage, message, errno = error.get("stage", "?"), error.get("message") or "", error.get("errno")
    if stage == "sudo":
        return "no passwordless sudo" + (f" ({message})" if message else "")
    return f"{stage} failed" + (f": {message}" if message else "") + (f" (errno {errno})" if errno else "")


def _cumulative(extras: list[dict], index: int, field: str) -> dict:
    """The last value of a cumulative ``field`` of the reads up to ``index`` (included)."""
    for extra in reversed(extras[:index + 1]):
        if extra.get(field):
            return extra[field]
    return {}


def _lost_named(drops: dict) -> dict:
    """``drops`` with its lost bytes as ``lost_bytes``, which the tracer's read names ``map_full_bytes`` (wire bytes:
    a little more than their payload, so the 1 % rule errs towards the fallback)."""
    if "lost_bytes" not in drops and "map_full_bytes" in drops:
        return {**drops, "lost_bytes": drops["map_full_bytes"]}
    return drops


def extras_in_window(document: dict, window: dict) -> dict:
    """What a flow tracer's maps could not hold, and what is no flow, between the reads bracketing a window
    (``window``: ``ovperf.multinode.tcp.window_deltas`` with its ``first`` and ``last`` read indexes): ``map_full``
    and ``parse`` packets, ``lost_bytes``, ``overflow`` and ``other`` (``{cgroup: [bytes, packets]}``) and the
    flows ``evicted``. ``lost_known`` is whether the tracer counted the lost bytes at all."""
    extras, first, last = document.get("extras") or [], window["first"], window["last"]
    if not extras:
        return {"map_full": 0, "parse": 0, "lost_bytes": 0, "lost_known": True, "overflow": {}, "other": {}, "evicted": 0}
    was, now = (_lost_named(_cumulative(extras, index, "drops")) for index in (first, last))
    found = {key: max(0, int(now.get(key, 0)) - int(was.get(key, 0))) for key in ("map_full", "parse", "lost_bytes")}
    found["lost_known"] = "lost_bytes" in now or not found["map_full"]
    for field in ("overflow", "other"):
        before, after = _cumulative(extras, first, field), _cumulative(extras, last, field)
        moved = {}
        for cgroup, (size, packets) in after.items():
            old = before.get(cgroup, [0, 0])
            if size - old[0] > 0:
                moved[str(cgroup)] = [size - old[0], max(0, packets - old[1])]
        found[field] = moved
    found["evicted"] = sum(int(extra.get("evicted") or 0) for extra in extras[first + 1:last + 1])
    return found


def _cgroup(document: dict, key) -> dict | None:
    """A document's cgroup record by an id as a read's ``overflow`` or ``other`` keys it (a string)."""
    cgroups = document.get("cgroups", {})
    try:
        return cgroups.get(int(key), cgroups.get(key))
    except (TypeError, ValueError):
        return cgroups.get(key)


def overflow_by_name(document: dict, overflow: dict) -> dict[str, list[int]]:
    """A window's overflow (``extras_in_window``'s ``{cgroup: [bytes, packets]}``) per name: the cgroup's owner when
    one owner holds it, else its ``unowned_name``, as its flows' bytes would have been reported."""
    found: dict[str, list[int]] = {}
    for key, (size, packets) in overflow.items():
        cgroup = _cgroup(document, key)
        name = cgroup["owner"] if cgroup and cgroup.get("owner") and cgroup.get("exclusive", True) else (
            unowned_name(key, cgroup))
        total = found.setdefault(name, [0, 0])
        total[0], total[1] = total[0] + size, total[1] + packets
    return found


def owned_overflow(document: dict, overflow: dict) -> int:
    """The overflow bytes of cgroups an owner claims (``owner`` or ``owners``): owners' traffic the full flow map
    kept without ports, so in no pair."""
    return sum(size for key, (size, _) in overflow.items()
               if (cgroup := _cgroup(document, key)) and (cgroup.get("owner") or cgroup.get("owners")))


def window_checks(document: dict, window: dict, sock_diag_owned: int | None) -> str | None:
    """Why a host's eBPF window is not its measurement (the reduction then falls back to the TCP sampler), or None.

    - Bytes neither the flow map nor its overflow map could hold, plus the owners' bytes the overflow map kept
      without ports (in no pair, so as lost to the links), above ``LOST_SHARE`` of the window's bytes on that host.
      Map pressure from unrelated host traffic (every socket on the host is traced) must not throw the whole host's
      measurement away, so a few lost bytes are a warning only (``tcp``'s per-host issue line names them), and an
      unowned cgroup's overflow is no owner's loss. A tracer that counts full-map packets without their bytes is
      refused on any.
    - ``unattributed``: the owners hold no eBPF bytes in the window while the TCP sampler, on the same host, saw
      more than ``EDGE_BYTES`` of theirs (``sock_diag_owned``; None when it has no window). An eBPF that loads
      but attributes nothing (a cgroup v1 or hybrid host, cgroups that never resolve) is worse than the fallback.
    """
    extras = extras_in_window(document, window)
    total = sum(sum(counters[:2]) for counters in window["deltas"].values())
    total += sum(size for size, _ in extras["overflow"].values())
    if not extras["lost_known"]:
        return f"flow map full: {extras['map_full']} packet(s) lost, their bytes not counted"
    kept = owned_overflow(document, extras["overflow"])
    lost = extras["lost_bytes"] + kept
    if lost > LOST_SHARE * max(total, 1):
        return (f"flow map full: {lost} B lost" + (f" ({kept} B of the owners' kept without ports)" if kept else "")
                + f", {100 * lost / max(total, 1):.1f} % of the window's {total} B")
    owned = sum(sum(window["deltas"].get(ident, (0, 0))[:2]) for ident in document["sockets"])
    if not owned and sock_diag_owned is not None and sock_diag_owned > EDGE_BYTES:
        return (f"unattributed: no eBPF bytes are the owners' while the TCP sampler saw {sock_diag_owned} B of "
                "theirs (cgroups not resolved, or not cgroup v2)")
    return None


def exclusive_owners(document: dict, owners=None) -> bool:
    """Whether every owner of a flow document is attributed by an exclusive cgroup: their bytes are then complete
    without reading their process trees, so a process the TCP sampler could not read costs them nothing.

    Any cgroup an owner claims but does not hold alone (``owners`` on its record: a shared container, a session's
    cgroup with foreign processes; its ``owner`` is then None) makes it False, since its flows are placed by cookie
    joins through the very process trees the sampler could not read. So does an owner of ``owners`` (the TCP
    sampler's list, which grows as owners are added) that no exclusive cgroup places: whatever traffic it has is
    in no exclusive cgroup."""
    cgroups = list(document.get("cgroups", {}).values())
    if any(cgroup.get("owners") or (cgroup.get("owner") and not cgroup.get("exclusive", True)) for cgroup in cgroups):
        return False
    placed = {cgroup["owner"] for cgroup in cgroups if cgroup.get("owner") and cgroup.get("exclusive", True)}
    return bool(placed) and set(owners or ()) <= placed


def _group(route) -> tuple[str, str]:
    """The owner pair a connection's route counts it under, for the cross-check."""
    if route is None:
        return ("?", "?")
    category, owner, flows = route
    other = next((target for source, target, which, _ in flows if which == 0 and source == owner), None)
    return (owner, other or category)


def _verdict(ebpf: int, sock_diag: int, rate: float, boundary_s: float) -> tuple[str, float]:
    """``pass`` or ``fail`` for one pair and direction, and the tolerance. eBPF counts retransmitted payload on egress
    and duplicate segments on ingress, so it is one-sided: at least tcp_info's bytes, less only by the in-flight
    data at the interval's edges. Fewer bytes beyond that edge means bytes eBPF missed: a failure on its own. ``rate``
    is tcp_info's bytes per second over the compared intervals."""
    edge = EDGE_BYTES + rate * boundary_s
    tolerance = max(CROSS_CHECK_SHARE * sock_diag, edge)
    difference = ebpf - sock_diag
    return ("fail" if abs(difference) > tolerance or difference < -edge else "pass"), tolerance


def _histories(reads: list[tuple], idents: set, last: int) -> dict:
    """Each of ``idents``' cumulative counters per read up to ``last``: ``{ident: ([read index], [values])}``, the
    reads that changed it only (both files write changes only)."""
    found: dict = {}
    for index, (_, _, changes) in enumerate(reads[:last + 1]):
        for ident in idents.intersection(changes) if len(idents) < len(changes) else (
                ident for ident in changes if ident in idents):
            indexes, values = found.setdefault(ident, ([], []))
            indexes.append(index)
            values.append(changes[ident])
    return found


def _value_at(history, index: int) -> tuple:
    """A connection's cumulative counters as of read ``index`` (its last change at or before it), zeros before it."""
    if history is None:
        return (0, 0)
    at = bisect.bisect_right(history[0], index) - 1
    return history[1][at] if at >= 0 else (0, 0)


def cross_check(ebpf: dict, ebpf_window: dict, sock_diag: dict, sock_diag_window: dict, routes: dict, host: str,
                margin_s: float = 0.0) -> dict:
    """eBPF payload against tcp_info on one host, per owner pair and direction, for every TCP connection the sampler
    saw on at least two of the window's reads: ``out`` against ``bytes_acked``, ``in`` against ``bytes_received``.

    Each connection is compared over its own interval within the window: from the read bracketing the window's start
    (or, for one opened later, the first read that listed it) to the read bracketing its end (or, for one that closed
    or went idle earlier, the last read that changed it). Both sources subtract their value at the interval's first
    read, so neither counts what came before it: tcp_info's counters run from the connection's birth, eBPF's from its
    first packet after the tracer attached, and only differences between two reads are comparable. A window that
    opens before the workload (a Kubernetes install's opens when the samplers start, before any Pod) holds no
    connection from its start, yet every connection that lived on two reads is compared. The eBPF value at a
    sampler read is the tracer's read taken right after it in the same loop (the first starting at or after it): the
    edges differ by the dump's time only, covered with the window's ``boundary_uncertainty_s``.

    The comparison is driven from the sampler's side: each such owned connection with bytes in the window is looked
    up among every eBPF flow by its socket cookie, owned or unowned, and counts 0 when eBPF has no such flow or no
    bytes for it. A connection eBPF missed, or counted in no owner's name, is then a pair short of tcp_info: exactly
    the failure the check exists for. Pairs are grouped by the sampler socket's route (``routes``: ``socket_routes``
    of the TCP samplers' documents, by ``(host, socket id)``). A connection without a cookie (a sampler whose dump
    could not name it) cannot be compared and is counted (``no_cookie``).

    Returns ``verdict`` (``pass``, ``fail``, or ``inconclusive`` when no connection lived on two reads with bytes: a
    vacuous check is not a pass), ``compared`` (the connections compared), ``pairs`` (each ``source``, ``target``,
    ``direction``, ``ebpf``, ``sock_diag``, ``ratio``, ``tolerance``, ``verdict``, ``connections``, and for ``out``
    the ``retransmit_bytes``), ``only_ebpf`` (owned TCP flows with bytes the sampler never listed: short-lived ones),
    ``only_sock_diag`` (connections with bytes eBPF has no flow for) and ``no_cookie``."""
    flows_by_cookie: dict = {}
    for ident, flow in {**ebpf.get("unowned", {}), **ebpf["sockets"]}.items():
        if flow.get("protocol", "tcp") == "tcp" and flow.get("cookie") is not None:
            flows_by_cookie.setdefault(flow["cookie"], []).append(ident)
    cookies = {s.get("cookie") for s in sock_diag["sockets"].values() if s.get("cookie") is not None}
    only_ebpf = sum(1 for ident, counters in ebpf_window["deltas"].items()
                    if any(counters[:2]) and ident in ebpf["sockets"]
                    and ebpf["sockets"][ident].get("protocol", "tcp") == "tcp"
                    and ebpf["sockets"][ident].get("cookie") not in cookies)
    candidates: dict = {}
    only_sock_diag = no_cookie = 0
    for ident, counters in sock_diag_window["deltas"].items():
        socket = sock_diag["sockets"].get(ident)
        if socket is None or not any(counters[:2]):
            continue
        if socket.get("cookie") is None:
            no_cookie += 1
            continue
        twins = flows_by_cookie.get(socket["cookie"], [])
        only_sock_diag += not twins
        candidates[ident] = twins
    reads, first, last = sock_diag["reads"], sock_diag_window["first"], sock_diag_window["last"]
    tcp_history = _histories(reads, set(candidates), last)
    ebpf_reads = ebpf["reads"]
    ebpf_starts = [start for start, _, _ in ebpf_reads]
    ebpf_history = _histories(ebpf_reads, {twin for twins in candidates.values() for twin in twins},
                              len(ebpf_reads) - 1)

    def paired(index: int) -> int | None:
        """The tracer's read adjacent to the sampler's read ``index``: the first starting at or after it, before the
        sampler's next read."""
        at = bisect.bisect_left(ebpf_starts, reads[index][0])
        if at == len(ebpf_reads) or (index + 1 < len(reads) and ebpf_starts[at] >= reads[index + 1][0]):
            return None
        return at

    def middle(index: int) -> float:
        return (reads[index][0] + reads[index][1]) / 2e9

    sums: dict[tuple[str, str], list] = {}
    compared = 0
    for ident, twins in candidates.items():
        indexes = tcp_history.get(ident, ([], []))[0]
        if not indexes:
            continue
        begin, end = max(first, indexes[0]), indexes[-1]
        if end <= begin:
            continue  # Listed on one read of the window only: short-lived to the sampler, nothing to compare.
        low, high = paired(begin), paired(end)
        if low is None or high is None:
            continue
        before, after = _value_at(tcp_history.get(ident), begin), _value_at(tcp_history.get(ident), end)
        acked, received = max(0, after[0] - before[0]), max(0, after[1] - before[1])
        out = into = 0
        for twin in twins:
            was, now = _value_at(ebpf_history.get(twin), low), _value_at(ebpf_history.get(twin), high)
            out, into = out + max(0, now[0] - was[0]), into + max(0, now[1] - was[1])
        seconds = middle(end) - middle(begin)
        entry = sums.setdefault(_group(routes.get((host, ident))), [0, 0, 0, 0, 0.0, 0.0, 0])
        for slot, value in enumerate((out, into, acked, received, acked / seconds if seconds > 0 else 0.0,
                                      received / seconds if seconds > 0 else 0.0, 1)):
            entry[slot] += value
        compared += 1
    boundary_s = max(ebpf_window["boundary_s"], sock_diag_window["boundary_s"]) + margin_s
    pairs = []
    for (source, target), (out, into, acked, received, rate_out, rate_in, count) in sorted(sums.items()):
        for direction, measured, counted, rate in (("out", out, acked, rate_out), ("in", into, received, rate_in)):
            if not measured and not counted:
                continue
            verdict, tolerance = _verdict(measured, counted, rate, boundary_s)
            pairs.append({"source": source, "target": target, "direction": direction, "ebpf": measured,
                          "sock_diag": counted, "ratio": round(measured / counted, 6) if counted else None,
                          "tolerance": round(tolerance, 1), "verdict": verdict, "connections": count,
                          **({"retransmit_bytes": max(0, measured - counted)} if direction == "out" else {})})
    verdict = ("fail" if any(p["verdict"] == "fail" for p in pairs) else "pass") if pairs else "inconclusive"
    return {"verdict": verdict, "compared": compared, "pairs": pairs, "only_ebpf": only_ebpf,
            "only_sock_diag": only_sock_diag, "no_cookie": no_cookie}


def combined_verdict(verdicts: list[str]) -> str:
    """One verdict for several hosts' cross-checks: any failure fails, else any pass passes, else inconclusive."""
    if "fail" in verdicts:
        return "fail"
    return "pass" if "pass" in verdicts else "inconclusive"
