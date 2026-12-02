# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measured TCP traffic between a run's known processes, per connection, as topology edges.

Each host's node supervisor samples the kernel's per-connection byte counters
(``bytes_acked``, ``bytes_received`` of ``tcp_info``, from sock_diag netlink
dumps) of the sockets its owners' process trees hold (``tcp``, attributed
through ``/proc/<pid>/fd``; see ``_coordination_node.sample_tcp``). Loopback
connections are included: same-host gRPC is TCP over ``lo``. Data that never
touches a socket (CUDA IPC, shared memory) is not TCP traffic and is not here.
If an owned live process's descriptors cannot be read, the host's totals and
traffic series are omitted with a warning rather than reported as complete.
Exited processes do not cause this refusal. A process's current uid alone does
not establish the ownership of sockets it inherited or opened earlier.

``reduce_tcp`` brackets the measured window (the reference host's clock, mapped
onto each host's clock by its alignment) with the reads nearest its edges and
attributes every owned connection's bytes:

- both ends owned by known components (the peer socket matched by its 4-tuple,
  on the same host first, else, for a non-loopback address, on another host):
  ``source -> target`` counts the sender's ``bytes_acked``, each direction once;
- the peer socket is a *relay*'s (``relay:<component>``, e.g. an SSH tunnel's
  client): the bytes are the component's, both directions from the owned end;
  the tunnel's far end (the component's socket at the relay's ``target`` on its
  host, its peer not owned) carries the same bytes again and is only counted
  as ``relayed`` evidence;
- the peer socket is not owned, but its address is a known Pod's (its IP, or loopback in
  its network namespace, held by the owned sockets of that Pod's containers): the bytes
  are that Pod's, ``<component> -> <pod>`` and back, both directions from the owned end
  and listed in ``pod_unattributed``, or ``internal`` evidence when the component is in
  that Pod. A Service client and its server whose ports a Pod reuses for several
  connections are joined first where a translation learned from the run decides (``_Ends``);
- the peer is no known process: summed per component as ``<component>__external``
  (sent) and ``external__<component>`` (received), recorded but not drawn;
- both ends in one component: ``internal``, evidence only.

A recipe that runs several components in one sampled process tree (services under one container's init) splits
it with ``processes``, ``{host: {pid: component}}``: a socket held by a listed process is that component's, and
one held by an unlisted process of the tree is ``unattributed`` (summed per tree, evidence only), never an edge.

``record_tcp`` records ``<prefix>.rep<N>.tcp.<source>__<target>.bytes``,
``.MB_per_s`` and, when the recipe knows the window's steps (its spans give
the running window and their count), ``.bytes_per_step`` and the reduction as
an artifact; with steps it also records the traffic over time
(``traffic_series``: bytes per sample interval per pair, on the reference
clock, for the span timeline's traffic track). Without spans there is no
per-step value: the rate is over the whole run. (A sample that reports its
own step count could give one later; nothing derives it from the run's
duration.) ``tcp_edges`` turns the pairs with bytes into topology connections.
The channels the same sampler lists without byte counters (unix and UDP
sockets, shared memory, GPU devices) are ``ovperf.multinode.channels``.

Each host's links come from one of two sources, chosen per host (``select_hosts``):

- ``ebpf``, the primary: the flow tracer the same sampler runs as root
  (``ovperf.multinode.flows``), TCP and UDP per flow, short-lived ones included,
  attributed by cgroup. Its flows are routed exactly as sockets are, ``protocol``
  kept apart (TCP never joins UDP): UDP pairs are recorded as
  ``<prefix>.rep<N>.udp.<a>__<b>.*`` and drawn as kind ``udp-flow``;
- ``sock_diag``, the fallback, TCP only: when the tracer was not requested, could
  not start (no passwordless sudo, an old kernel, a verifier rejection), stopped
  before the window ended, lost more than 1 % of the host's bytes to a full map,
  or attributed nothing while the TCP sampler saw the owners' bytes
  (``unattributed``). The fallback is a warning naming why, and that UDP is not
  measured; with neither source the host has no links, also a warning. Traffic
  never fails a run.

The TCP sampler always runs too (it lists the channels), so on an eBPF host both
sources are compared on every TCP connection both saw on two reads (``flows.cross_check``):
a disagreement is a warning, a check with nothing to compare is
``inconclusive``. What measured what is recorded per host
(``traffic_sources``: ``links`` ``ebpf``, ``sock_diag`` or ``none`` with its
reason, ``totals`` from the interface counters, ``shared_memory`` on or off) and
said in one line (``traffic_sources_line``) for the topology's legend.

Traffic the samplers saw but no owner holds (a namespace-mode socket in an
owner's network namespace that no owner process holds, an eBPF flow in a shared
or unknown cgroup) is ``unowned``: its bytes are reported per network namespace
or cgroup, never dropped and never an edge. What is inside the release's Pods
and containers is a coverage gap, in the host's warning; the rest of the host
(its services, a K3s server, other Pods) is a note, information only. The counts
behind it (processes
whose ``stat`` or descriptors could not be read, root processes whose start
could not be verified, foreign sockets, network namespaces that vanished) are a
warning per host when they fall in the window (the reads inside it and the two
bracketing it); with the TCP sampler as the source an unreadable or unverified
owner still leaves the host out, as an incomplete process tree would draw a
wrong edge.
"""
from __future__ import annotations

import json
import math
import re
import warnings
from operator import itemgetter
from pathlib import Path

from . import flows as ebpf
from .measurements import clock_model, to_node, to_reference
from .telemetry import clock_samples

KIND = "tcp"
LABEL = "TCP bytes (per connection)"
UDP_KIND = "udp-flow"  # Measured UDP bytes; ``udp`` stays the channel without byte counters (``channels``).
UDP_LABEL = "UDP bytes (per flow)"
RELAY = "relay:"
EXTERNAL = "external"
UNATTRIBUTED = "unattributed"
UNOWNED = ebpf.UNOWNED
TCP_PATH = "artifacts/tcp/tcp.jsonl"
FLOWS_PATH = "artifacts/flows/flows.jsonl"
TOTALS = "interface counters"  # Every observed container's /proc/<pid>/net/dev, always read.
TURNED_OFF = "Measure(flows=False)"  # In the controller's reason when a run turned the tracer off (``session.FLOWS_OFF``).
NOT_REQUESTED = "not requested"  # A host's reason when its sampler was started without the tracer (or before it existed).
OFF = f"turned off ({TURNED_OFF})"  # A host's reason when the run turned the tracer off: one fixed text, not a failure's.
NETWORK_METRICS = ("network_bytes", "network_MB_per_s", "network_bytes_per_step")
_SENT = itemgetter(0)  # Evidence counts the sent bytes, a relayed connection both directions.
_BOTH = itemgetter(0, 1)
_ISSUES = ("unreadable_processes", "unreadable_stat", "foreign", "vanished_netns")


def split_owners(documents: dict[str, dict], processes: dict[str, dict[int, str]] | None) -> None:
    """Give each socket of a host in ``processes`` the component its process is listed as, or ``unattributed:<owner>``
    (its sampled tree's) when the process is not listed or not known (an eBPF flow neither a socket-cookie join nor
    its TCP sampler twin, ``borrow_pids``, gave a pid); relays keep their owner."""
    for host, document in documents.items():
        listed = (processes or {}).get(host)
        if listed is None:
            continue
        for socket in document["sockets"].values():
            if not socket["owner"].startswith(RELAY):
                pid = socket.get("pid")
                found = listed.get(int(pid)) if pid is not None else None
                socket["owner"] = found or f"{UNATTRIBUTED}:{socket['owner']}"


def borrow_pids(selected: dict[str, dict], processes: dict[str, dict[int, str]] | None) -> None:
    """Give each eBPF TCP flow of a host in ``processes`` the pid of its TCP sampler twin (the same socket cookie)
    when no socket-cookie join gave it one, so ``split_owners`` can name its process.

    A flow in an owner's exclusive cgroup (every container's) is that owner's without a join, so it carries no pid;
    split per process it would be ``unattributed`` (evidence only), and every edge between a container's services
    would vanish beside the TCP sampler's, whose sockets all carry their pid. The sampler runs on every eBPF host and
    writes each owned socket's cookie, so its long-lived connections lend theirs. A TCP flow the sampler never
    listed (a short-lived one) and every UDP flow stay without a pid: ``unattributed``, their bytes kept as
    evidence. ``selected`` is ``select_hosts``' (its ``source``, ``document`` and ``sock_diag``)."""
    for host in processes or {}:
        entry = selected.get(host) or {}
        if entry.get("source") != ebpf.SOURCE or entry.get("sock_diag") is None:
            continue
        pids = {s["cookie"]: s["pid"] for s in entry["sock_diag"]["sockets"].values()
                if s.get("cookie") is not None and s.get("pid") is not None}
        for flow in entry["document"]["sockets"].values():
            if flow.get("pid") is None and _protocol(flow) == "tcp" and flow.get("cookie") in pids:
                flow["pid"] = pids[flow["cookie"]]


def read_tcp(path: Path) -> dict:
    """A sampler file: its ``header`` (``owners``: every owner it was given, including those added while it ran),
    the attributed ``sockets`` by id, and ``reads`` as ``(start_ns, end_ns, changes)``. A connection is counted from
    the first read that saw it, attributed or not yet (its later ``socket`` line names its owner); one never
    attributed is no owner's and is not routed: one with both endpoints (a foreign socket in an owner's network
    namespace) is kept as ``unowned``, its bytes reported, the rest left out.

    ``unreadable`` lists the rescan reads whose ownership was incomplete, ``(start_ns, end_ns, count)``: processes
    whose descriptors or ``stat`` could not be read and root processes whose start could not be verified. ``issues``
    lists every rescan read's counts as ``(start_ns, end_ns, counts)`` (``unreadable_processes``, ``unreadable_stat``,
    ``foreign``, ``vanished_netns``, ``unverified_roots``), for the warnings."""
    header, sockets, reads, unreadable, issues = {}, {}, [], [], []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue  # A read cut short by the sampler's stop.
        if "header" in row:
            header = row["header"]
        elif "owners" in row:
            header = {**header, "owners": row["owners"]}
        elif "socket" in row:
            sockets[row["socket"]["id"]] = row["socket"]
        elif "start_ns" in row:
            # An unverified root is an owner whose process tree may be someone else's: as incomplete as an
            # unreadable process.
            count = row.get("unreadable_processes", 0) + len(row.get("unverified_roots") or [])
            if count:
                header["unreadable_processes"] = max(header.get("unreadable_processes", 0), count)
                unreadable.append((row["start_ns"], row["end_ns"], count))
            counts = {key: row[key] for key in _ISSUES if row.get(key)}
            if row.get("unverified_roots"):
                counts["unverified_roots"] = row["unverified_roots"]
            if counts:
                issues.append((row["start_ns"], row["end_ns"], counts))
            reads.append((row["start_ns"], row["end_ns"], {c[0]: (c[1], c[2]) for c in row.get("c", [])}))
    unowned = {ident: s for ident, s in sockets.items() if s.get("owner") is None and s.get("local") and s.get("peer")}
    sockets = {ident: s for ident, s in sockets.items() if s.get("owner") is not None}
    return {"source": ebpf.FALLBACK, "header": header, "sockets": sockets, "unowned": unowned, "reads": reads,
            "unreadable": unreadable, "issues": issues}


def _used(document: dict, start_ns: float, end_ns: float, entries: list[tuple]) -> list[tuple]:
    """The ``(start_ns, end_ns, value)`` entries of the reads ``window_deltas`` would use for ``[start_ns, end_ns]``:
    the reads inside it and the two bracketing it."""
    reads = document["reads"]
    before = [read for read in reads if read[1] <= start_ns]
    after = [read for read in reads if read[0] >= end_ns]
    low = before[-1][0] if before else -math.inf
    high = after[0][1] if after else math.inf
    return [entry for entry in entries if entry[1] >= low and entry[0] <= high]


def unreadable_in_window(document: dict, start_ns: float, end_ns: float) -> tuple[int, float | None]:
    """The most processes whose sockets could not be attributed on any read that ``window_deltas`` would use for
    ``[start_ns, end_ns]`` (that host's clock): the reads inside it and the two bracketing it. ``(0, None)`` when
    none; else that count and the start of the first such read. A read outside the window -- the start-up, or the
    teardown after the last connection closed -- measures nothing the window reports, so it costs nothing."""
    used = [(at, count) for at, _, count in _used(document, start_ns, end_ns, document.get("unreadable", []))]
    if not used:
        return 0, None
    return max(count for _, count in used), min(at for at, _ in used)


def issues_in_window(document: dict, start_ns: float, end_ns: float) -> dict:
    """The sampler's silent-drop counts on the reads ``window_deltas`` would use for ``[start_ns, end_ns]`` (the same
    rule as ``unreadable_in_window``): the most of each count on any of them, and every unverified root
    (``[owner, pid, "unreadable"|"mismatch"]``) once. Empty when none."""
    found: dict = {}
    for _, _, counts in _used(document, start_ns, end_ns, document.get("issues", [])):
        for key in _ISSUES:
            if counts.get(key):
                found[key] = max(found.get(key, 0), counts[key])
        for root in counts.get("unverified_roots") or []:
            if list(root) not in found.setdefault("unverified_roots", []):
                found["unverified_roots"].append(list(root))
    return found


def _delta(now: tuple, was: tuple | None) -> list[int]:
    """Each cumulative counter's growth since ``was`` (none: from zero), never negative."""
    return [max(0, value - (was[slot] if was else 0)) for slot, value in enumerate(now)]


def window_deltas(document: dict, start_ns: float, end_ns: float) -> dict:
    """Each owned connection's ``[bytes_acked, bytes_received]`` between the reads bracketing ``[start_ns, end_ns]``
    (that host's clock): the last read ending at or before the start and the first starting at or after the end.
    A connection first seen after the first read counts from zero (the sampler counts every connection of its user
    from the read that first sees it, so it opened after that read); one closed before the last keeps its last value.
    No such pair of reads is a refusal, never an estimate.

    A flow document (``flows.read_flows``) has six counters per flow, each delta as long, and its flows' first and
    last packet times (``times``): a flow first seen after the first read whose last packet came before
    ``start_ns``, or whose first came after ``end_ns``, carried nothing in the window (a short-lived connection
    between the bracketing read and the window's edge) and is left out. Without times (the TCP sampler) every such
    connection counts, as before.

    Also returns the bracketing reads' indexes (``first``, ``last``)."""
    reads = document["reads"]
    before = [i for i, (_, end, _) in enumerate(reads) if end <= start_ns]
    after = [i for i, (start, _, _) in enumerate(reads) if start >= end_ns]
    if not before or not after:
        raise ValueError("TCP reads do not bracket the measured window")
    first, last = before[-1], after[0]
    at_first, at_last = {}, {}
    for index, (_, _, changes) in enumerate(reads[:last + 1]):
        for ident, values in changes.items():
            if index <= first:
                at_first[ident] = values
            at_last[ident] = values
    outside = _outside(document.get("times"), at_first, last, start_ns, end_ns)
    deltas = {ident: _delta(values, at_first.get(ident)) for ident, values in at_last.items() if ident not in outside}
    return {"deltas": deltas, "start_ns": reads[first][0], "end_ns": reads[last][1],
            "seconds": (reads[last][0] + reads[last][1] - reads[first][0] - reads[first][1]) / 2e9,
            "boundary_s": max(start_ns - reads[first][0], reads[last][1] - end_ns) / 1e9,
            "first": first, "last": last}


def _outside(times: list[dict] | None, at_first: dict, last: int, start_ns: float, end_ns: float) -> set:
    """The flows new since the first bracketing read whose packets all fell outside ``[start_ns, end_ns]``."""
    if not times:
        return set()
    seen: dict = {}
    for read in times[:last + 1]:
        for ident, (first_ns, last_ns) in read.items():
            was = seen.get(ident, (None, None))
            seen[ident] = (was[0] if was[0] is not None else first_ns, last_ns if last_ns is not None else was[1])
    return {ident for ident, (first_ns, last_ns) in seen.items() if ident not in at_first
            and ((last_ns is not None and last_ns < start_ns) or (first_ns is not None and first_ns > end_ns))}


def _loopback(endpoint: str) -> bool:
    address = endpoint.rsplit(":", 1)[0]
    return address.startswith("127.") or address in ("::1", "[::1]")


def socket_routes(documents: dict[str, dict], relays: list[dict] | None = None) -> dict[tuple[str, int], tuple]:
    """Where each owned connection's bytes go, by ``(host, socket id)``: ``(category, owner, flows)``, ``flows``
    each ``(source, target, counter, cross_host)`` with ``counter`` 0 for ``bytes_acked`` (sent), 1 for
    ``bytes_received``. Categories as ``reduce_tcp`` describes them: ``attributed``, ``relayed`` (evidence only),
    ``internal`` (evidence only), ``unattributed`` (evidence only, ``split_owners``), ``pod`` (the far end is in a
    known Pod, no owned socket of it: ``_Pods``) and ``external``. A relay's own sockets have no route."""
    relay_targets = {(r["target_host"], r["target"]): r["component"] for r in relays or []}
    # Every owned socket by its host, protocol, loopback scope and (local, peer); peers are found by the reversed
    # pair of the same protocol (a TCP and a UDP socket can share both ports and never meet).
    owned = {(host, _protocol(s), _scope(s), s["local"], s["peer"]): s
             for host, document in documents.items() for s in document["sockets"].values()}
    by_ends: dict[tuple[str, str, str], list] = {}
    for (host, protocol, _, local, peer), s in owned.items():
        by_ends.setdefault((protocol, local, peer), []).append((host, s))
    ends, pods = _Ends(owned), _Pods(owned)
    routes = {}
    for host, document in documents.items():
        for ident, socket in document["sockets"].items():
            route = _socket_route(host, socket, owned, by_ends, relays, relay_targets, ends, pods)
            if route is not None:
                routes[(host, ident)] = route
    return routes


def _protocol(socket: dict) -> str:
    return socket.get("protocol") or "tcp"  # The TCP sampler's sockets are all TCP.


def _scope(socket: dict):
    """Where a socket's addresses are unique: a loopback address only within its network namespace (``netns``, which
    a sampler reading the owners' own namespaces writes), any other on the network."""
    return socket.get("netns") if _loopback(socket["local"]) else None


class _Ends:
    """Owned sockets joined through a destination NAT, where the two ends disagree on one address: a client of a
    Kubernetes Service (or any destination NAT) holds the Service's address as its peer, while the server it reached
    holds the client's own address as its. The client's address is the one both ends agree on.

    Only sockets without a 4-tuple twin take part. Per agreed address, the sockets holding it as their own and those
    holding it as their peer are joined when there is one of each. When there are more (Linux gives one ephemeral
    port to several connections with different destinations: a Pod's client port to two Services, its two servers
    each seeing it as their peer), a pair is joined only when the translation it implies (the client's peer address
    to the server's own) was already learned from a single-pair join, and it is the only such pair for both ends.
    Joins teach translations, so this repeats until nothing changes. Nothing is joined on a guess: a group no learned
    translation decides stays unjoined. A server's address is every one of its connections' and none of them a
    client's, so it joins nothing."""

    def __init__(self, owned: dict):
        ends = [(host, s) for (host, *_, scope, _local, _peer), s in owned.items() if scope is None]
        tuples = {(_protocol(s), s["local"], s["peer"]) for _, s in ends}
        by_local: dict[tuple[str, str], list] = {}
        by_peer: dict[tuple[str, str], list] = {}
        for host, s in ends:
            if (_protocol(s), s["peer"], s["local"]) not in tuples:  # A 4-tuple twin joins it directly.
                by_local.setdefault((_protocol(s), s["local"]), []).append((host, s))
                by_peer.setdefault((_protocol(s), s["peer"]), []).append((host, s))
        self.matches: dict[tuple, tuple[str, dict]] = {}
        learned: dict[tuple[str, str], set[str]] = {}
        addresses = sorted(set(by_local) & set(by_peer))
        changed = True
        while changed:
            changed = False
            for address in addresses:
                left = [(h, s) for h, s in by_local[address] if _end(h, s) not in self.matches]
                right = [(h, s) for h, s in by_peer[address] if _end(h, s) not in self.matches]
                for (lh, ls), (rh, rs) in self._pairs(address[0], left, right, learned):
                    self.matches[_end(lh, ls)], self.matches[_end(rh, rs)] = (rh, rs), (lh, ls)
                    learned.setdefault((address[0], ls["peer"]), set()).add(rs["local"])
                    changed = True

    @staticmethod
    def _pairs(protocol: str, left: list, right: list, learned: dict) -> list:
        """The pairs one agreed address joins: its single holder and single viewer, else each pair a learned
        translation alone fits."""
        if not left or not right:
            return []
        if len(left) == 1 and len(right) == 1:
            return [] if left[0][1] is right[0][1] else [(left[0], right[0])]
        fits = [(lend, rend) for lend in left for rend in right
                if lend[1] is not rend[1] and rend[1]["local"] in learned.get((protocol, lend[1]["peer"]), ())]
        return [(lend, rend) for lend, rend in fits
                if sum(1 for a, _ in fits if a is lend) == 1 and sum(1 for _, b in fits if b is rend) == 1]

    def translated(self, socket: dict, host: str | None = None) -> tuple[str, dict] | None:
        """The owned socket at the other end of ``socket`` (on ``host``, else on any host) through a destination
        NAT, or None."""
        if host is not None:
            return self.matches.get(_end(host, socket))
        return next((there for (_, *rest), there in self.matches.items() if tuple(rest) == _end(None, socket)[1:]),
                    None)


def _end(host: str, socket: dict) -> tuple:
    """A socket's join key, its host, protocol and 4-tuple: sockets with the same one (a flow seen in two cgroups,
    one tuple reused over time) are one end. (Not ``_key``: that name is the metrics' pair key below.)"""
    return (host, _protocol(socket), socket["local"], socket["peer"])


class _Pods:
    """The Pod an address belongs to, for a connection whose far end no owned socket holds: an address the owned
    sockets of one Pod hold as their own (its IP, or, in its network namespace, loopback) is that Pod's, whichever of
    its processes (an unlisted one, the sandbox) or containers the far end is. A Pod's owners are ``<component>``
    (its sandbox) and ``<component>.<container>``, as the flow tracer's ``via: pod`` leaves name them; owners that
    name no single such component (a Docker host's processes sharing its address) are no Pod."""

    def __init__(self, owned: dict):
        self.homes: dict[tuple, dict[str, set[str]]] = {}
        for (host, *_), s in owned.items():
            scope = _scope(s)
            if _loopback(s["local"]) and scope is None:
                continue  # A loopback address without its namespace is every namespace's.
            owner = s["owner"]
            if owner.startswith(RELAY):
                continue
            if owner.startswith(UNATTRIBUTED + ":"):
                owner = owner.split(":", 1)[1]
            key = (scope, _address(s["local"]))
            self.homes.setdefault(key, {}).setdefault(host, set()).add(owner)

    def home(self, host: str, socket: dict) -> tuple[str, str] | None:
        """``(pod, its host)`` of ``socket``'s peer address, else None: the owners on ``host`` holding it, else on the
        one other host that does."""
        if _loopback(socket["peer"]) and _scope(socket) is None:
            return None
        found = self.homes.get((_scope(socket), _address(socket["peer"])), {})
        there = host if host in found else (next(iter(found)) if len(found) == 1 else None)
        pod = _pod_of(found[there]) if there is not None else None
        return (pod, there) if pod is not None else None


def _address(endpoint: str) -> str:
    return endpoint.rsplit(":", 1)[0]


def _pod_of(owners: set[str]) -> str | None:
    """The Pod component ``owners`` are of: the one every other is a container of (``<pod>`` and ``<pod>.<c>``),
    else the one parent of containers only, else None."""
    for candidate in sorted(owners, key=len):
        if all(other == candidate or other.startswith(candidate + ".") for other in owners) and len(owners) > 1:
            return candidate
    parents = {owner.rsplit(".", 1)[0] for owner in owners}
    return parents.pop() if all("." in owner for owner in owners) and len(parents) == 1 else None


def _peer_socket(host: str, socket: dict, owned: dict, by_ends: dict, ends: _Ends | None = None) -> tuple[str, dict | None]:
    """The owned socket at the other end of ``socket`` and its host: on the same host first, else on another one, else
    through a destination NAT (``_Ends``)."""
    protocol = _protocol(socket)
    peer = owned.get((host, protocol, _scope(socket), socket["peer"], socket["local"]))
    if peer is not None or _loopback(socket["peer"]):  # A loopback peer is in this namespace or nowhere.
        return host, peer
    there = next(((h, s) for h, s in by_ends.get((protocol, socket["peer"], socket["local"]), ()) if h != host), None)
    if there is None and ends is not None:
        there = ends.translated(socket, host)
    return there or (host, None)


def _socket_route(host: str, socket: dict, owned: dict, by_ends: dict, relays: list[dict] | None,
                  relay_targets: dict, ends: _Ends | None = None, pods: _Pods | None = None) -> tuple | None:
    """``socket_routes``' route of one socket, ``None`` for a relay's own socket or one relaying its own component."""
    owner = socket["owner"]
    if owner.startswith(RELAY):
        return None
    if owner.startswith(UNATTRIBUTED + ":"):
        return ("unattributed", owner.split(":", 1)[1], [])
    there, peer = _peer_socket(host, socket, owned, by_ends, ends)
    if peer is not None:
        return _peer_route(host, owner, peer, there, relays)
    if relay_targets.get((host, socket["local"])) == owner:
        return ("relayed", owner, [])
    home = pods.home(host, socket) if pods is not None else None
    if home is not None:  # The far end is in a known Pod, though no socket of it is owned: the Pod's, never external.
        pod, there = home
        if owner == pod or owner.startswith(pod + "."):
            return ("internal", owner, [])
        cross = there != host
        return ("pod", owner, [(owner, pod, 0, cross), (pod, owner, 1, cross)])
    return ("external", owner, [(owner, EXTERNAL, 0, False), (EXTERNAL, owner, 1, False)])


def _peer_route(host: str, owner: str, peer: dict, there: str, relays: list[dict] | None) -> tuple | None:
    """The route of an ``owner``'s socket whose peer socket (on ``there``) is owned too."""
    if peer["owner"].startswith(RELAY):
        component = peer["owner"][len(RELAY):]
        if component == owner:
            return None
        relay_host = next((r["target_host"] for r in relays or [] if r["owner"] == peer["owner"]), there)
        cross = relay_host != host
        return ("attributed", owner, [(owner, component, 0, cross), (component, owner, 1, cross)])
    if peer["owner"].startswith(UNATTRIBUTED + ":"):
        return ("unattributed", peer["owner"].split(":", 1)[1], [])
    if peer["owner"] == owner:
        return ("internal", owner, [])
    return ("attributed", owner, [(owner, peer["owner"], 0, there != host)])


def _read(reader, path: Path):
    """``reader(path)``, or None and why when the file cannot be read."""
    try:
        return reader(path), None
    except OSError as exc:
        return None, exc.strerror or str(exc)


def ebpf_off(record: dict) -> bool:
    """Whether a host's ``traffic_sources`` record says eBPF was off by choice (never asked for, or turned off by the
    run) rather than a tracer that failed: said as "eBPF off", never "eBPF unavailable", and never a warning. Its
    ``ebpf`` field says so (``off``); a record written before that field existed is read by its reason's text."""
    if "ebpf" in record:
        return record["ebpf"] == "off"
    reason = record.get("reason")
    return reason == NOT_REQUESTED or TURNED_OFF in (reason or "")


def _owned_bytes(document: dict, window: dict) -> int:
    """Bytes sent and received by a document's owned connections over a window."""
    return sum(sum(window["deltas"].get(ident, (0, 0))[:2]) for ident in document["sockets"])


def _ebpf_reason(traced: dict | None, sock_diag: dict | None, sock_diag_window: dict | None, low: float, high: float,
                 problem: str | None, requested: bool) -> tuple[str | None, dict | None]:
    """Why a host's flow tracer is not its measurement of ``[low, high]`` (its clock), or None and its window."""
    if traced is None:
        return problem or ("flows.jsonl missing" if requested else NOT_REQUESTED), None
    if traced["error"]:
        return ebpf.error_reason(traced["error"]), None
    try:
        window = window_deltas(traced, low, high)
    except ValueError:
        stopped = next((error for error in traced["errors"] if error.get("stage") == "read"), None)
        return "eBPF reads do not bracket the measured window" + (
            f" ({ebpf.error_reason(stopped)})" if stopped else ""), None
    owned = _owned_bytes(sock_diag, sock_diag_window) if sock_diag is not None and sock_diag_window is not None else None
    reason = ebpf.window_checks(traced, window, owned)
    return reason, (None if reason else window)


def select_hosts(root: Path, hosts: list[str], clock: dict, reference: str, start: float, end: float, *,
                 path: str = TCP_PATH, flows_path: str = FLOWS_PATH,
                 flow_problems: dict[str, str] | None = None) -> tuple[dict[str, dict], list[str], list[str]]:
    """Each host's source of links over ``[start, end]`` of ``reference``'s clock, the failures and the warnings.

    Per host, in order: the flow tracer (``flows_path``) when it measured the whole window (no ``flow_error``, reads
    bracketing the window, ``flows.window_checks`` passed); else the TCP sampler (``path``), TCP only; else no links.
    The TCP sampler's ownership gate (``unreadable_in_window``) leaves a host out as before, except on an eBPF host
    whose owners all have exclusive cgroups and share none (``flows.exclusive_owners``, every owner the sampler lists
    placed): their bytes are complete without their process trees, and the gate is recorded as waived. ``flow_problems`` are the controller's reasons, per host, for not running the tracer at all
    (no passwordless sudo, say).

    Each entry: ``source`` (``ebpf`` or ``sock_diag``, the document used; None when the host has none), ``links``
    (``ebpf``, ``sock_diag`` or ``none``: what measured the window), ``reason`` (why not eBPF, or why no links),
    ``requested`` (the tracer was asked for), ``document``, ``window`` (None when the reads do not bracket the
    window), ``sock_diag`` and ``sock_diag_window`` (for the cross-check), ``gate_waived``, ``issues`` (the TCP
    sampler's in-window silent-drop counts), ``shared_memory`` (``on`` when the sampler listed channels),
    ``model`` and ``clock_margin_s``. A fallback the tracer was asked for is a warning; no links is a failure."""
    samples = clock_samples(clock)
    selected, failures, warnings = {}, [], []
    for host in hosts:
        model = clock_model(samples, host, reference, until_s=end, kernels=clock.get("kernels"))
        margin = model["uncertainty_ns"] / 1e9  # Widened by the clock bound, as interface counters are: boundary traffic included.
        low, high = (to_node(start, model) - margin) * 1e9, (to_node(end, model) + margin) * 1e9
        sock_diag, why = _read(read_tcp, root / host / path)
        traced, _ = _read(ebpf.read_flows, root / host / flows_path)
        problem = (flow_problems or {}).get(host)
        turned_off = bool(problem) and TURNED_OFF in problem  # A choice, not a problem: never a warning.
        sock_diag_window = gate = failure = None
        if sock_diag is None:
            failure = f"{host}: no TCP samples ({why})"
        else:
            # Ownership incomplete inside the window would draw a wrong edge, so the host is left out; outside it
            # costs nothing (``unreadable_in_window``).
            count, at_ns = unreadable_in_window(sock_diag, low, high)
            if count:
                gate = (f"{host}: TCP ownership incomplete at {to_reference(at_ns / 1e9, model) - start:.1f} s: "
                        f"{count} unreadable process(es)")
            try:
                sock_diag_window = window_deltas(sock_diag, low, high)
            except ValueError as exc:
                failure = f"{host}: {exc}"
        requested = not turned_off and (traced is not None or bool(problem)
                                        or bool((sock_diag or {}).get("header", {}).get("flows")))
        # Turned off is one fixed reason (``OFF``), whatever the controller wrote: the legend, the summary and verify
        # tell it apart from a tracer that failed by its ``ebpf`` field (``ebpf_off``).
        reason, window = (OFF, None) if turned_off else _ebpf_reason(traced, sock_diag, sock_diag_window, low, high,
                                                                      problem, requested)
        entry = {"model": model, "clock_margin_s": margin, "requested": requested, "reason": reason,
                 "sock_diag": sock_diag, "sock_diag_window": sock_diag_window, "gate_waived": None,
                 "issues": issues_in_window(sock_diag, low, high) if sock_diag is not None else {},
                 "shared_memory": "on" if (sock_diag or {}).get("header", {}).get("channel_period_s") else "off"}
        owners = (sock_diag or {}).get("header", {}).get("owners")
        if reason is None and gate and not ebpf.exclusive_owners(traced, owners):
            reason = "the owners' cgroups are shared, and the TCP sampler could not read every owner process"
        if reason is None:
            if gate:
                entry["gate_waived"] = gate.split(": ", 1)[1] + "; every owner's cgroup is exclusive, its bytes complete"
            entry.update(source=ebpf.SOURCE, links=ebpf.SOURCE, document=traced, window=window)
        elif sock_diag is not None and not gate:
            entry.update(source=ebpf.FALLBACK, links=ebpf.FALLBACK if sock_diag_window else "none",
                         document=sock_diag, window=sock_diag_window)
        else:
            entry.update(source=None, links="none", document=None, window=None)
        if entry["links"] == "none":
            failures.append(gate or failure)
            entry["failure"] = (gate or failure).split(": ", 1)[1]
        if requested and entry["links"] != ebpf.SOURCE:
            then = ("links from the TCP sampler (TCP only, UDP not measured)" if entry["links"] == ebpf.FALLBACK
                    else f"no traffic links ({entry['failure']})")
            warnings.append(f"{host}: eBPF unavailable ({reason}); {then}")
        selected[host] = entry
    return selected, failures, warnings


def _traffic_source(entry: dict) -> dict:
    """One host's ``traffic_sources`` record: what measured its links, its totals and its shared memory, and
    ``ebpf``: ``on`` (the tracer measured the links), ``off`` (never asked for, or turned off by the run: a choice)
    or ``unavailable`` (asked for, and it did not measure the window)."""
    links = entry["links"]
    if links == ebpf.SOURCE:
        reason = None
    elif links == ebpf.FALLBACK:
        reason = entry["reason"]  # Why not eBPF (``NOT_REQUESTED`` or ``OFF`` when it was not asked for).
    else:  # Neither source measured: why the sampler did not, and why the tracer did not when it was asked for.
        reason = f"eBPF: {entry['reason']}; TCP sampler: {entry['failure']}" if entry["requested"] else entry["failure"]
    state = "on" if links == ebpf.SOURCE else "unavailable" if entry["requested"] else "off"
    return {"links": links, "protocols": {ebpf.SOURCE: ["tcp", "udp"], ebpf.FALLBACK: ["tcp"]}.get(links, []),
            "ebpf": state, "reason": reason, "totals": TOTALS, "shared_memory": entry["shared_memory"]}


def reduce_tcp(root: Path, hosts: list[str], clock: dict, reference: str, start: float, end: float,
               relays: list[dict] | None = None, *, path: str = TCP_PATH, flows_path: str = FLOWS_PATH,
               processes: dict[str, dict[int, str]] | None = None, flow_problems: dict[str, str] | None = None) -> dict:
    """Bytes each known component sent to each other one over TCP (and, from the flow tracer, UDP) in
    ``[start, end]`` of ``reference``'s clock.

    ``hosts`` are the hosts whose ``<root>/<host>/<path>`` the sampler wrote (and ``<flows_path>``, its flow
    tracer); ``clock`` the attempt's clock evidence; ``relays`` each ``{"owner": "relay:<component>", "component",
    "host", "target_host", "target"}`` (``target`` the address the relay forwards to on ``target_host``);
    ``processes`` splits a sampled tree per process (``split_owners``); ``flow_problems`` the controller's reasons
    per host for not running the tracer (``select_hosts``).

    ``pairs`` each have a ``protocol`` and the ``traffic_source`` that measured them (``ebpf``, ``sock_diag`` or
    ``mixed`` across hosts); ``external`` lists the traffic with no known process at the far end per owner,
    protocol and peer address; ``pod_unattributed`` the traffic whose far end is a known Pod's address no owned
    socket holds (also a pair with the Pod), per owner, protocol, peer address and ``pod``; ``unowned`` the traffic no owner holds, each name's ``scope`` ``release`` (inside the release's Pods and
    containers: a coverage gap, in the host's warning) or ``host`` (the rest of the host, in its ``notes``);
    ``traffic_sources``, ``fallback`` and ``cross_check`` say what measured each host; ``warnings`` are what a run
    reports but never fails on, ``notes`` information only.
    """
    selected, failures, warnings = select_hosts(root, hosts, clock, reference, start, end, path=path,
                                                flows_path=flows_path, flow_problems=flow_problems)
    measured = {host: entry for host, entry in selected.items() if entry["window"] is not None}
    documents = {host: m["document"] for host, m in measured.items()}
    borrow_pids(measured, processes)
    split_owners(documents, processes)
    routes = socket_routes(documents, relays)
    pairs: dict[tuple[str, str, str], dict] = {}
    internal: dict[str, int] = {}
    relayed: dict[str, int] = {}
    unattributed: dict[str, int] = {}
    external: dict[tuple[str, str, str], dict] = {}
    in_pods: dict[tuple[str, str, str], dict] = {}
    connections = {"attributed": 0, "external": 0, "internal": 0, "pod": 0, "relayed": 0,
                   **({"unattributed": 0} if processes is not None else {})}
    # A relayed connection counts both directions; a flow's wire bytes and packets are not payload.
    evidence = {"internal": (internal, _SENT), "relayed": (relayed, lambda c: sum(_BOTH(c))),
                "unattributed": (unattributed, _SENT)}
    unowned: dict[str, dict] = {}
    for host, m in measured.items():
        _attribute_host(pairs, evidence, connections, host, m["window"], routes.get, m["document"], m["source"], external,
                        in_pods)
        _add_unowned(unowned, host, m["document"], m["window"])
    # The cross-check groups each TCP sampler connection by its own route: the samplers' documents routed among
    # themselves, split per process as the links are (an eBPF host's sampler document is its own object, not yet
    # split; a fallback host's is its links document, split above).
    split_owners({host: m["sock_diag"] for host, m in measured.items()
                  if m["source"] == ebpf.SOURCE and m["sock_diag"] is not None}, processes)
    sampled = socket_routes({host: m["sock_diag"] for host, m in measured.items() if m["sock_diag"] is not None}, relays)
    cross = {host: ebpf.cross_check(m["document"], m["window"], m["sock_diag"], m["sock_diag_window"], sampled, host,
                                    m["clock_margin_s"])
             for host, m in measured.items() if m["source"] == ebpf.SOURCE and m["sock_diag_window"] is not None}
    for host, check in sorted(cross.items()):
        if check["verdict"] == "fail":
            failed = [p for p in check["pairs"] if p["verdict"] == "fail"]
            warnings.append(f"{host}: eBPF and tcp_info disagree on {len(failed)} long-lived TCP pair direction(s): "
                            + ", ".join(f"{p['source']} -> {p['target']} {p['direction']} {p['ebpf']} B vs {p['sock_diag']} B"
                                        for p in failed[:4]))
    for host, entry in selected.items():
        line = _issue_line(host, entry, unowned)
        if line:
            warnings.append(line)
    notes = [note for note in (_host_note(host, unowned) for host in sorted(measured)) if note]
    seconds = end - start
    sources = {host: entry["links"] for host, entry in selected.items()}
    return {"pairs": [{"source": a, "target": b, "protocol": protocol, "bytes": p["bytes"], "MB_per_s": p["rate"] / 1e6,
                       "bytes_window": p["rate"] * seconds, "measured_on": sorted(p["hosts"]), "cross_host": p["cross_host"],
                       "traffic_source": _one(p["sources"])}
                      for (a, b, protocol), p in sorted(pairs.items())],
            "internal": dict(sorted(internal.items())), "relayed": dict(sorted(relayed.items())),
            **({"unattributed": dict(sorted(unattributed.items()))} if processes is not None else {}), "connections": connections,
            "external": [_external_row(key, row) for key, row in sorted(external.items())],
            "pod_unattributed": [{**_external_row(key[:3], row), "pod": key[3]} for key, row in sorted(in_pods.items())],
            "unowned": {name: {**entry, "protocols": sorted(entry["protocols"]), "hosts": sorted(entry["hosts"])}
                        for name, entry in sorted(unowned.items())},
            "window_s": seconds, "failures": failures, "warnings": warnings, "notes": notes,
            "hosts": {host: _host_record(m) for host, m in measured.items()},
            "traffic_sources": {host: _traffic_source(entry) for host, entry in selected.items()},
            "fallback": [{"host": host, "reason": entry["reason"]} for host, entry in selected.items()
                         if entry["requested"] and entry["links"] != ebpf.SOURCE],
            "cross_check": {"verdict": ebpf.combined_verdict([c["verdict"] for c in cross.values()]), "hosts": cross},
            "relays": relays or [],
            "source": _source_text(set(sources.values())),
            "external_note": "connections whose peer is no known process are summed as <component>__external (sent) "
                             "and external__<component> (received), listed in external per peer address; not drawn"}


def _host_record(m: dict) -> dict:
    record = {"bracket_s": m["window"]["seconds"], "boundary_uncertainty_s": m["window"]["boundary_s"] + m["clock_margin_s"],
              "sockets": len(m["document"]["sockets"]), "period_s": m["document"]["header"].get("period_s"),
              "source": m["source"], "fallback_reason": None if m["source"] == ebpf.SOURCE else m["reason"]}
    if m["gate_waived"]:
        record["gate_waived"] = m["gate_waived"]
    if m["source"] == ebpf.SOURCE:
        record["flows"] = {key: value for key, value in ebpf.extras_in_window(m["document"], m["window"]).items()
                           if key != "lost_known"}
        record["flow_cost"] = m["document"]["cost"]
    return record


def _one(values: set) -> str:
    return next(iter(values)) if len(values) == 1 else "mixed"


def _source_text(links: set) -> str:
    texts = {ebpf.SOURCE: "per-flow kernel packet counters (eBPF cgroup_skb, payload bytes), TCP and UDP, short-lived "
                          "connections included, attributed by cgroup; loopback included; reads bracketing the window",
             ebpf.FALLBACK: "per-connection kernel TCP counters (tcp_info bytes_acked/bytes_received via sock_diag) of "
                            "each component's process tree, loopback included; reads bracketing the window, no "
                            "interpolation"}
    found = [texts[link] for link in (ebpf.SOURCE, ebpf.FALLBACK) if link in links]
    return " / ".join(found) if found else texts[ebpf.FALLBACK]


def _attribute_host(pairs: dict, evidence: dict[str, tuple], connections: dict, host: str, window: dict, route_of,
                    document: dict | None = None, source: str = ebpf.FALLBACK, external: dict | None = None,
                    in_pods: dict | None = None) -> None:
    """Add one host's connection deltas to the ``pairs``, the evidence sums (``evidence``: per category its sums and
    what of the counters it counts), the ``connections`` counts, the ``external`` rows and the ``in_pods`` rows
    (connections to a known Pod's address no owned socket of it holds)."""
    sockets = (document or {}).get("sockets", {})
    for ident, counters in window["deltas"].items():
        route = route_of((host, ident))
        if route is None or not any(_BOTH(counters)):
            continue
        category, owner, flows = route
        connections[category] += 1
        socket = sockets.get(ident, {})
        protocol = _protocol(socket)
        if category in evidence:
            sums, counted = evidence[category]
            sums[owner] = sums.get(owner, 0) + counted(counters)
        if category == "external" and external is not None and socket:
            _add_external(external, owner, protocol, socket, counters)
        if category == "pod" and in_pods is not None and socket:
            _add_external(in_pods, owner, protocol, socket, counters, flows[0][1])
        for flow_source, target, which, cross in flows:
            _add_flow(pairs, flow_source, target, protocol, counters[which], host, cross, window["seconds"], source)


def _add_flow(pairs: dict, source: str, target: str, protocol: str, value: int, host: str, cross: bool, seconds: float,
              measured_by: str = ebpf.FALLBACK) -> None:
    if value <= 0:
        return
    pair = pairs.setdefault((source, target, protocol), {"bytes": 0, "rate": 0.0, "hosts": set(), "cross_host": False,
                                                         "sources": set()})
    pair["bytes"] += value
    pair["rate"] += value / seconds
    pair["hosts"].add(host)
    pair["cross_host"] |= cross
    pair["sources"].add(measured_by)


def _add_external(external: dict, owner: str, protocol: str, socket: dict, counters, pod: str | None = None) -> None:
    """One connection to no known process, summed per owner, protocol and peer address (and ``pod``, the Pod that
    address is of, when known): a kubelet probe's thousand ephemeral ports are one row, its ports listed by bytes."""
    address, peer_port = socket["peer"].rsplit(":", 1)
    local_port = socket["local"].rsplit(":", 1)[1]
    row = external.setdefault((owner, protocol, address) + ((pod,) if pod is not None else ()), {"sent": 0, "received": 0, "packets_sent": 0,
                                                           "packets_received": 0, "connections": 0,
                                                           "peer_ports": {}, "local_ports": {}})
    row["sent"] += counters[0]
    row["received"] += counters[1]
    if len(counters) >= 6:  # The flow tracer counts packets too.
        row["packets_sent"] += counters[4]
        row["packets_received"] += counters[5]
    row["connections"] += 1
    for ports, port in ((row["peer_ports"], peer_port), (row["local_ports"], local_port)):
        ports[port] = ports.get(port, 0) + counters[0] + counters[1]


def _external_row(key: tuple[str, str, str], row: dict) -> dict:
    owner, protocol, address = key

    def top(ports: dict) -> list[str]:
        return [port for port, _ in sorted(ports.items(), key=lambda item: (-item[1], item[0]))[:5]]

    return {"owner": owner, "protocol": protocol, "peer": address, "sent": row["sent"], "received": row["received"],
            "packets_sent": row["packets_sent"], "packets_received": row["packets_received"],
            "connections": row["connections"], "peer_ports": top(row["peer_ports"]), "local_ports": top(row["local_ports"])}


def _netns_owners(document: dict) -> dict:
    """Each network namespace's owners, from the owned sockets that name theirs."""
    found: dict = {}
    for socket in document["sockets"].values():
        if socket.get("netns") is not None:
            found.setdefault(socket["netns"], set()).add(socket["owner"])
    return found


def _add_unowned(unowned: dict, host: str, document: dict, window: dict) -> None:
    """Sum the bytes of the connections no owner holds, per name: an eBPF flow's (``flows.unowned_name``: its
    cgroup), a foreign socket's ``unowned:<owner>`` when its network namespace is one owner's (a Pod's), else
    ``unowned:netns <inode>``; ``by_host`` keeps each host's share and ``scope`` (``flows.unowned_scope``) whether it
    is inside the release's Pods and containers (``release``, if it is on any host) or the rest of the host
    (``host``)."""
    owners = _netns_owners(document)
    scope_of = ebpf.unowned_scope(document)
    for ident, counters in window["deltas"].items():
        socket = document.get("unowned", {}).get(ident)
        if socket is None or not any(_BOTH(counters)):
            continue
        name = socket.get("name")
        if name is None:
            netns, there = socket.get("netns"), owners.get(socket.get("netns"), set())
            name = f"{UNOWNED}:{next(iter(there))}" if len(there) == 1 else (
                f"{UNOWNED}:netns {netns}" if netns is not None else UNOWNED)
        entry = unowned.setdefault(name, {"bytes": 0, "connections": 0, "protocols": set(), "hosts": set(),
                                          "by_host": {}})
        entry["bytes"] += sum(_BOTH(counters))
        # A host-level cgroup's name (``/system.slice/kubelet.service``) is the same on every host: each host's
        # warning counts its own bytes.
        entry["by_host"][host] = entry["by_host"].get(host, 0) + sum(_BOTH(counters))
        entry["connections"] += 1
        entry["protocols"].add(_protocol(socket))
        entry["hosts"].add(host)
        if entry.get("scope") != ebpf.RELEASE:
            entry["scope"] = scope_of(socket)
        for key in ("netns", "cgroup"):
            if socket.get(key) is not None:
                entry[key] = socket[key]


def _megabytes(value: float) -> str:
    return f"{value / 1e6:.1f} MB"


def _issue_line(host: str, entry: dict, unowned: dict) -> str | None:
    """One warning per host with each non-zero silent-drop count in the window and the bytes they cover, e.g.
    ``host a: 3 processes unreadable (2 by stat), 1 root unverified (app: mismatch), 12 foreign sockets;
    4.1 MB in unowned``."""
    issues, parts = entry["issues"], []
    if issues.get("unreadable_processes"):
        stat = issues.get("unreadable_stat")
        parts.append(f"{issues['unreadable_processes']} processes unreadable" + (f" ({stat} by stat)" if stat else ""))
    roots = issues.get("unverified_roots") or []
    if roots:
        parts.append(f"{len(roots)} root(s) unverified (" + ", ".join(f"{owner}: {why}" for owner, _, why in roots) + ")")
    if issues.get("foreign"):
        parts.append(f"{issues['foreign']} foreign sockets")
    if issues.get("vanished_netns"):
        parts.append(f"{issues['vanished_netns']} network namespaces vanished")
    if entry["links"] == ebpf.SOURCE:
        extras = ebpf.extras_in_window(entry["document"], entry["window"])
        if extras["map_full"]:
            parts.append(f"{extras['map_full']} packets not counted (flow map full, {extras['lost_bytes']} B)")
        kept = ebpf.overflow_by_name(entry["document"], extras["overflow"])
        if kept:
            # Counted per cgroup only, so in no pair: said, never silent (owners' count towards the 1 % rule).
            parts.append(f"{_megabytes(sum(size for size, _ in kept.values()))} kept without ports (flow map full; "
                         "not in pairs: " + ", ".join(f"{name} {_megabytes(size)}" for name, (size, _)
                                                       in sorted(kept.items(), key=lambda item: -item[1][0])) + ")")
        if extras["parse"]:
            parts.append(f"{extras['parse']} packets unparsed")
    held = sum(e["by_host"].get(host, 0) for e in unowned.values() if e.get("scope") != ebpf.HOST)
    if not parts and not held:
        return None
    if entry["gate_waived"]:
        parts.append(f"ownership gate waived: {entry['gate_waived']}")
    return f"host {host}: " + ", ".join(parts or ["traffic no owner holds"]) + (
        f"; {_megabytes(held)} unattributed in the release's Pods and containers" if held else "")


def _short(name: str) -> str:
    """An unowned name's last cgroup component (above a nested runtime's ``container`` leaf), its 64-hex container
    ids cut to 12: ``kubelet.service``."""
    path = name.removeprefix(f"{UNOWNED}:").rstrip("/").removesuffix("/container")
    return re.sub(r"([0-9a-f]{12})[0-9a-f]{52}", r"\1", path.rsplit("/", 1)[-1])


def _host_note(host: str, unowned: dict) -> str | None:
    """The information line on a host's traffic outside the release (``scope`` ``host``): its bytes and its largest
    sources, e.g. ``host a: 16.4 MB of other host traffic, outside the release (kubelet.service 12.0 MB,
    containerd.service 3.1 MB, 3 more)``. Never a warning: it is not the release's."""
    sizes = sorted(((e["by_host"].get(host, 0), _short(name)) for name, e in unowned.items()
                    if e.get("scope") == ebpf.HOST and e["by_host"].get(host)), key=lambda item: (-item[0], item[1]))
    if not sizes:
        return None
    named = [f"{name} {_megabytes(size)}" for size, name in sizes[:3]] + (
        [f"{len(sizes) - 3} more"] if len(sizes) > 3 else [])
    return (f"host {host}: {_megabytes(sum(size for size, _ in sizes))} of other host traffic, outside the release "
            f"({', '.join(named)})")


def traffic_series(root: Path, hosts: list[str], clock: dict, reference: str, start: float, end: float,
                   relays: list[dict] | None = None, *, path: str = TCP_PATH, flows_path: str = FLOWS_PATH,
                   processes: dict[str, dict[int, str]] | None = None, flow_problems: dict[str, str] | None = None) -> dict:
    """Bytes each known component sent to each other one per sample interval over ``[start, end]`` of
    ``reference``'s clock: every read's change since the read before (a connection first seen after the first
    read counts from zero) attributed as ``reduce_tcp`` does and spread evenly over the time between the two
    reads' midpoints (mapped onto the reference clock), in bins of the samplers' longest period: reads that
    drift against the bins neither empty one nor double the next. Bytes outside the window are left out.
    Each host's source is ``reduce_tcp``'s (``select_hosts``). ``edges``: ``source``, ``target``, ``protocol``
    and ``bytes`` per bin; bin ``i`` covers ``[i * bin_s, (i + 1) * bin_s)`` seconds after ``start``."""
    selected, _, _ = select_hosts(root, hosts, clock, reference, start, end, path=path, flows_path=flows_path,
                                  flow_problems=flow_problems)
    usable = {host: entry for host, entry in selected.items() if entry["document"] is not None}
    documents = {host: entry["document"] for host, entry in usable.items()}
    duration = end - start
    bin_s = max([d["header"].get("period_s") or .5 for d in documents.values()] or [.5])
    count = max(1, math.ceil(duration / bin_s))
    borrow_pids(usable, processes)
    split_owners(documents, processes)
    routes = socket_routes(documents, relays)
    edges: dict[tuple[str, str, str], list[float]] = {}
    for host, document in documents.items():
        previous = None
        for read_start, read_end, moved in _read_moves(document["reads"]):
            at = to_reference((read_start + read_end) / 2e9, usable[host]["model"]) - start
            since, previous = previous, at
            if not moved or since is None or at <= max(0.0, since) or since >= duration:
                continue
            _place(edges, moved, routes, host, _bin_shares(since, at, bin_s, count, duration), count, document)
    edges = {key: [round(value, 1) for value in values] for key, values in edges.items()}
    links = {entry["source"] for entry in usable.values()}
    # The tool that counted the series, as the dashboard's track label names it (an edge's ``source`` is its
    # component, so the tool is ``measured_by``, as on the topology's edges).
    measured_by = "+".join(tool for tool in (ebpf.SOURCE, ebpf.FALLBACK) if tool in links) or None
    return {"schema_version": 1, "bin_s": bin_s, "bins": count, "duration_s": duration,
            "edges": [{"source": a, "target": b, "protocol": protocol, "bytes": values}
                      for (a, b, protocol), values in sorted(edges.items())],
            **({"measured_by": measured_by} if measured_by else {}),
            "source": ("per-flow kernel packet counters (eBPF), TCP and UDP" if links == {ebpf.SOURCE} else
                       "per-flow kernel packet counters (eBPF, TCP and UDP) and per-connection kernel TCP counters"
                       if ebpf.SOURCE in links else "per-connection kernel TCP counters")
                      + ", each read's change since the read before spread evenly between the two reads' midpoints "
                        "on the reference clock; connections to unknown processes are left out"}


def _read_moves(reads: list[tuple]):
    """Each read's ``(start_ns, end_ns, moved)``, ``moved`` each changed connection's counters since the read before.
    The first read is the baseline: what came before the sampler started is not placed."""
    values: dict[int, tuple] = {}
    for index, (read_start, read_end, changes) in enumerate(reads):
        moved = {}
        for ident, now in changes.items():
            was = values.get(ident)
            values[ident] = now
            if index:
                moved[ident] = tuple(_delta(now, was))
        yield read_start, read_end, moved


def _bin_shares(since: float, at: float, bin_s: float, count: int, duration: float) -> list[tuple[int, float]]:
    """The share of ``[since, at]`` each bin holds, clipped to the window."""
    shares = []
    for slot in range(max(0, int(since // bin_s)), min(count, int(at // bin_s) + 1)):
        overlap = min(at, (slot + 1) * bin_s, duration) - max(since, slot * bin_s, 0.0)
        if overlap > 0:
            shares.append((slot, overlap / (at - since)))
    return shares


def _place(edges: dict, moved: dict, routes: dict, host: str, shares: list[tuple[int, float]], count: int,
           document: dict | None = None) -> None:
    """Spread one read's moved bytes over the bins of the known pairs they flowed between."""
    sockets = (document or {}).get("sockets", {})
    for ident, counters in moved.items():
        route = routes.get((host, ident))
        flows = route[2] if route else ()
        for source, target, which, _ in flows:
            if EXTERNAL not in (source, target) and counters[which]:
                series = edges.setdefault((source, target, _protocol(sockets.get(ident, {}))), [0.0] * count)
                for slot, share in shares:
                    series[slot] += counters[which] * share


def _key(source: str, target: str) -> str:
    return f"{source}__{target}"


def _base(prefix: str, repetition, protocol: str, source: str, target: str) -> str:
    """A pair's metric base: TCP keeps ``.tcp.`` so its history continues; measured UDP is ``.udp.``."""
    return f"{prefix}.rep{repetition}.{'udp' if protocol == 'udp' else 'tcp'}.{_key(source, target)}"


def tcp_metrics(prefix: str, repetition: int, reduced: dict, steps: int | None) -> list[tuple[str, float, str, str]]:
    """``(name, value, unit, description)`` per measured pair: bytes over the bracketing reads, their rate, and
    bytes per measured step (the rate over the window's duration, per step)."""
    found = []
    for pair in reduced["pairs"]:
        protocol = pair.get("protocol", "tcp")
        base = _base(prefix, repetition, protocol, pair["source"], pair["target"])
        what = (f"UDP bytes {pair['source']} -> {pair['target']} (per-flow kernel packet counters, loopback included)"
                if protocol == "udp" else
                f"TCP bytes {pair['source']} -> {pair['target']} (per-connection kernel counters, loopback included)")
        found += [(f"{base}.bytes", pair["bytes"], "B", f"{what} between the reads bracketing the measured window"),
                  (f"{base}.MB_per_s", pair["MB_per_s"], "MB/s", f"{what} per second over the bracketing reads")]
        if steps:
            found.append((f"{base}.bytes_per_step", pair["bytes_window"] / steps, "B",
                          f"{what} per measured step: the rate times the window's duration, over its {steps} steps"))
    return found


def _flow_problems(attempt, hosts: list[str]) -> dict[str, str] | None:
    """The controller's reasons, per host, for not running the flow tracer (``attempt.flow_problems``, which
    ``observe_tcp`` keeps; a single ``flow_problem`` stands for every host)."""
    problems = getattr(attempt, "flow_problems", None) or getattr(attempt, "flow_problem", None)
    if not problems:
        return None
    return dict(problems) if isinstance(problems, dict) else {host: str(problems) for host in hosts}


def record_tcp(recorder, prefix: str, repetition: int, attempt, start: float, end: float, steps: int | None,
               reference: str, *, processes: dict[str, dict[int, str]] | None = None,
               window_basis: str | None = None) -> list[str]:
    """Reduce ``attempt``'s TCP samples over ``[start, end]`` (``reference``'s clock), record their metrics and the
    reduction (``<prefix>-tcp-<repetition>.json``), and keep the pairs on ``attempt.tcp_pairs`` for the setup's edges.
    ``steps`` is the window's step count when the recipe's spans give it, else ``None`` (no per-step value). With
    steps, the traffic over time is recorded too (``<prefix>-traffic-<repetition>.json``, its path on
    ``attempt.traffic_artifact``), and the channels the sampler listed are reduced
    (``ovperf.multinode.channels.record_channels``) either way. ``processes`` splits each sampled tree per process
    (``split_owners``). What measured each host is kept on ``attempt.traffic_sources``. ``window_basis`` says where
    the window came from when the caller had to find it (``session.traffic_window``), kept in the reduction. Returns
    problems
    (unreadable or non-bracketing samples, a fallback from eBPF, silent drops, a cross-check disagreement), each
    also a Python warning; traffic never fails a run."""
    from .channels import record_channels

    hosts = sorted(getattr(attempt, "tcp_owners", {}) or {})
    if not hosts:
        return []
    relays = getattr(attempt, "tcp_relays", [])
    flow_problems = _flow_problems(attempt, hosts)
    reduced = reduce_tcp(attempt.output, hosts, attempt.telemetry, reference, start, end, relays, processes=processes,
                         flow_problems=flow_problems)
    for name, value, unit, description in tcp_metrics(prefix, repetition, reduced, steps):
        recorder.record_metric(name, value, unit, description=description)
    recorder.record_artifact(f"{prefix}-tcp-{repetition}", filename=f"{prefix}-tcp-{repetition}.json",
                             content=json.dumps({**reduced, "steps": steps, "owners": attempt.tcp_owners,
                                                 **({"window_basis": window_basis} if window_basis else {})},
                                                allow_nan=False),
                             mime_type="application/json")
    attempt.tcp_pairs = [p for p in reduced["pairs"] if EXTERNAL not in (p["source"], p["target"])]
    attempt.traffic_sources = reduced["traffic_sources"]
    problems = [f"tcp: {failure}" for failure in reduced["failures"]]
    problems += [f"traffic: {warning}" for warning in reduced["warnings"]]
    for warning in reduced["warnings"]:
        warnings.warn(f"traffic: {warning}", stacklevel=2)
    if steps:
        series = traffic_series(attempt.output, hosts, attempt.telemetry, reference, start, end, relays,
                                processes=processes, flow_problems=flow_problems)
        name = f"{prefix}-traffic-{repetition}"
        recorder.record_artifact(name, filename=f"{name}.json", content=json.dumps(series, allow_nan=False),
                                 mime_type="application/json")
        attempt.traffic_artifact = (Path(recorder.artifact_dir) / f"{name}.json").relative_to(recorder.report_dir).as_posix()
    return problems + record_channels(recorder, prefix, repetition, attempt)


def tcp_edges(prefix: str, repetitions: dict[int, list[dict]]) -> list[dict]:
    """Topology connections for the component pairs that exchanged measured bytes in any repetition: kind ``tcp``
    (id ``tcp:a->b``) for TCP, kind ``udp-flow`` (id ``udp:a->b``) for UDP, one edge per pair and protocol. Each
    carries its ``protocol`` and ``traffic_source`` (``ebpf``, ``sock_diag``, ``mixed``; ``sock_diag`` for pairs
    recorded before the flow tracer)."""
    merged: dict[tuple[str, str, str], dict] = {}
    for pairs in repetitions.values():
        for pair in pairs:
            if pair["bytes"] > 0:
                key = (pair["source"], pair["target"], pair.get("protocol", "tcp"))
                edge = merged.setdefault(key, {"cross": False, "sources": set()})
                edge["cross"] |= pair["cross_host"]
                edge["sources"].add(pair.get("traffic_source", ebpf.FALLBACK))
    edges = []
    for (source, target, protocol), edge in sorted(merged.items()):
        udp = protocol == "udp"
        base = _base(prefix, "{rep}", protocol, source, target)
        edges.append({"id": f"{'udp' if udp else 'tcp'}:{source}->{target}", "source": source, "target": target,
                      "kind": UDP_KIND if udp else KIND, "label": UDP_LABEL if udp else LABEL,
                      "protocol": protocol, "traffic_source": _one(edge["sources"]), "cross_host": edge["cross"],
                      "metrics": {"network_bytes": f"{base}.bytes", "network_MB_per_s": f"{base}.MB_per_s",
                                  "network_bytes_per_step": f"{base}.bytes_per_step"}})
    return edges


def _measured_edge(edge: dict) -> bool:
    return edge.get("kind") in (KIND, UDP_KIND) and edge.get("id") in (
        f"tcp:{edge.get('source')}->{edge.get('target')}", f"udp:{edge.get('source')}->{edge.get('target')}")


def _interface_edge(edge: dict) -> bool:
    """A recipe's connection drawn from interface bytes: network metrics (or its label says so) and not a measured
    edge."""
    return not _measured_edge(edge) and (any(key in (edge.get("metrics") or {}) for key in NETWORK_METRICS)
                                         or "interface bytes" in str(edge.get("label", "")))


def replace_declared(declared: list[dict], measured: list[dict]) -> list[dict]:
    """A recipe's connections without the interface-byte ones for component pairs (either direction) a measured TCP
    or UDP edge (``tcp_edges``) joins: per pair one edge, and the measured one is the better one (a peer's interface
    bytes include its traffic with everything else). A declared edge stays where nothing was measured, and every
    declared edge that is not an interface-byte one stays."""
    joined = {frozenset((edge["source"], edge["target"])) for edge in measured if _measured_edge(edge)}
    return [edge for edge in declared or []
            if not (_interface_edge(edge) and frozenset((edge.get("source"), edge.get("target"))) in joined)]


_LINK_NAMES = {ebpf.SOURCE: "eBPF (TCP + UDP)", ebpf.FALLBACK: "TCP sampler (TCP only)", "none": "none"}


def _links_text(record: dict) -> str:
    text = _LINK_NAMES.get(record["links"], record["links"])
    return text if record["links"] != "none" or not record.get("reason") else f"{text} ({record['reason']})"


def _hosts_text(groups: dict[str, list[str]], several: bool) -> str:
    return "; ".join(f"{value} on {', '.join(hosts)}" if several else value for value, hosts in groups.items())


def traffic_sources_line(sources: dict[str, dict]) -> str:
    """What measured a run's traffic in one line, for the topology's legend: ``Links: eBPF (TCP + UDP) · Totals:
    interface counters · Shared memory: on``; a fallback names the hosts and why, ``Links: TCP sampler (TCP only) ·
    eBPF unavailable on node1: no passwordless sudo``, or ``eBPF off on node1`` when the tracer was turned off or
    never asked for (``ebpf_off``: a choice, not a failure); values that differ between hosts are given per host.
    The dashboard's ``trafficSourcesText`` says the same."""
    if not sources:
        return ""
    links: dict[str, list[str]] = {}
    unavailable: dict[str, list[str]] = {}
    off: list[str] = []
    totals: dict[str, list[str]] = {}
    memory: dict[str, list[str]] = {}
    for host, record in sorted(sources.items()):
        links.setdefault(_links_text(record), []).append(host)
        if record["links"] == ebpf.FALLBACK and ebpf_off(record):
            off.append(host)
        elif record["links"] == ebpf.FALLBACK and record.get("reason"):
            unavailable.setdefault(record["reason"], []).append(host)
        totals.setdefault(record.get("totals", TOTALS), []).append(host)
        memory.setdefault(record.get("shared_memory", "off"), []).append(host)
    parts = [f"Links: {_hosts_text(links, len(links) > 1)}"]
    parts += [f"eBPF off on {', '.join(off)}"] if off else []
    parts += [f"eBPF unavailable on {', '.join(hosts)}: {reason}" for reason, hosts in unavailable.items()]
    parts += [f"Totals: {_hosts_text(totals, len(totals) > 1)}", f"Shared memory: {_hosts_text(memory, len(memory) > 1)}"]
    return " · ".join(parts)
