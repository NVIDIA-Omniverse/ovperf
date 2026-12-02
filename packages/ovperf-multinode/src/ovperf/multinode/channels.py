# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Channels between a run's known processes that TCP counters cannot count, as topology edges.

The TCP sampler (``_coordination_node.sample_tcp`` with ``channels``) lists,
every couple of seconds, what its owners' process trees share on its host:

- connected unix-domain socket pairs between two owners (sock_diag unix_diag
  with each socket's peer): edge kind ``unix``, "unix socket · bytes not
  measured";
- UDP sockets, matched here by address (one owner's connected peer is the
  other's bound address, on the same host for loopback, else on any host):
  edge kind ``udp``, "UDP · bytes not measured";
- files two owners map shared, one of them writable (``/proc/<pid>/maps``:
  ``/dev/shm``, memfd, System V and other shared file mappings; device nodes,
  libraries, executable mappings and POSIX named semaphores are not channels):
  edge kind ``shm``, "shared memory · N MB mapped", a size and not a rate;
- the GPU device nodes each owner holds open (``/dev/nvidia<N>``, and under MIG
  the ``/dev/nvidia-caps`` instance it opened, named through the driver's
  ``mig-minors``), and NVML's compute processes when it names their pids.

Edges are undirected (``source`` before ``target``) and exist for a pair seen
in any repetition. The GPU devices are kept as evidence in the reduction only;
they make no edge.
"""
from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path

from .tcp import RELAY

KINDS = ("shm", "unix", "udp")
LABELS = {"shm": "shared memory", "unix": "unix socket · bytes not measured", "udp": "UDP · bytes not measured"}
_WILDCARD = ("0.0.0.0", "::", "[::]", "*")


def read_channels(path: Path) -> dict:
    """The sampler file's last ``channels`` union (``None`` when it listed none), its ``channel_cost`` and any
    ``channel_error``."""
    found = {"channels": None, "cost": None, "error": None}
    for line in path.read_text().splitlines():
        if '"channel' not in line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if "channels" in row:
            found["channels"] = row["channels"]
        elif "channel_cost" in row:
            found["cost"] = row["channel_cost"]
        elif "channel_error" in row:
            found["error"] = row["channel_error"]
    return found


def _known(owner: str) -> bool:
    return not owner.startswith(RELAY)


def _split(endpoint: str) -> tuple[str, str]:
    address, port = endpoint.rsplit(":", 1)
    return address.strip("[]"), port


def _loopback(address: str) -> bool:
    return address.startswith("127.") or address == "::1"


def gpu_instances(devices: list[str], mig: dict[str, str]) -> list[str]:
    """The GPUs a process holds open, from its device nodes: each MIG instance it opened (``gpu3/gi1``, from a
    ``/dev/nvidia-caps/nvidia-cap<minor>`` named in ``mig``), else each whole GPU (``gpu3``, ``/dev/nvidia3``)."""
    instances = set()
    for path in devices:
        name = path.rsplit("/", 1)[-1]
        if name.startswith("nvidia-cap") and mig.get(name[len("nvidia-cap"):]):
            instances.add("/".join(part for part in mig[name[len("nvidia-cap"):]].split("/") if not part.startswith("ci")))
    if not instances:
        instances = {f"gpu{path[len('/dev/nvidia'):]}" for path in devices if path[len("/dev/nvidia"):].isdigit()}
    return sorted(instances)


def _pair(pairs: dict, kind: str, a: str, b: str, host: str) -> dict:
    source, target = sorted((a, b))
    entry = pairs.setdefault((kind, source, target), {"kind": kind, "source": source, "target": target, "hosts": set()})
    entry["hosts"].add(host)
    return entry


def _add_unix(pairs: dict, document: dict, host: str) -> None:
    for a, b, count in document.get("unix", []):
        if _known(a) and _known(b):
            entry = _pair(pairs, "unix", a, b, host)
            entry["sockets"] = entry.get("sockets", 0) + count


def _add_shm(pairs: dict, document: dict, host: str) -> None:
    for mapping in document.get("shm", []):
        owners = {o: size for o, size in mapping["owners"].items() if _known(o)}
        for a, b in combinations(sorted(owners), 2):
            entry = _pair(pairs, "shm", a, b, host)
            entry["mapped_bytes"] = max(entry.get("mapped_bytes", 0), owners[a], owners[b])
            entry.setdefault("files", [])
            if mapping["path"] not in entry["files"]:
                entry["files"].append(mapping["path"])


def _gpu(document: dict) -> dict:
    return {"instances": {owner: gpu_instances(paths, document.get("mig", {}))
                          for owner, paths in document.get("gpu_devices", {}).items() if _known(owner)},
            "processes": document.get("gpu_processes")}


def _udp_reaches(host: str, address: str, port: str, there: str, bound: str) -> bool:
    """Whether a peer ``address:port`` seen on ``host`` is the socket bound to ``bound`` on ``there``."""
    at, at_port = _split(bound)
    if at_port != port:
        return False
    same = there == host
    return (at == address and (same or not _loopback(address))) or (at in _WILDCARD and same)


def _add_udp(pairs: dict, udp: list[tuple[str, str, str, str]]) -> None:
    # A connected socket's peer is another owner's bound address (or its wildcard bind, on the same host).
    for host, owner, _, peer in udp:
        address, port = _split(peer)
        if address in _WILDCARD or port == "0":
            continue
        for there, other, bound, _ in udp:
            if other != owner and _udp_reaches(host, address, port, there, bound):
                entry = _pair(pairs, "udp", owner, other, host)
                entry["hosts"].add(there)
                entry["sockets"] = entry.get("sockets", 0) + 1


def reduce_channels(root: Path, hosts: list[str], *, path: str = "artifacts/tcp/tcp.jsonl") -> dict:
    """The channels each host's sampler listed between known components (relays left out): ``pairs``, each
    ``kind``, ``source``, ``target``, ``hosts`` and ``cross_host``, with ``mapped_bytes`` and ``files`` for
    shared memory and ``sockets`` for unix and UDP; ``gpu`` per host (``instances`` each component holds open,
    ``processes``: NVML's list or why it has none); ``cost`` per host; ``listed``, the hosts that listed
    channels at all; ``failures``."""
    pairs: dict[tuple[str, str, str], dict] = {}
    gpu, cost, listed, failures, udp = {}, {}, [], [], []
    for host in hosts:
        try:
            found = read_channels(root / host / path)
        except OSError as exc:
            failures.append(f"{host}: no channel listing ({exc.strerror or exc})")
            continue
        if found["error"]:
            failures.append(f"{host}: channel listing stopped: {found['error']}")
        if found["cost"]:
            cost[host] = found["cost"]
        document = found["channels"]
        if document is None:
            continue
        listed.append(host)
        _add_unix(pairs, document, host)
        _add_shm(pairs, document, host)
        udp += [(host, owner, local, peer) for owner, local, peer in document.get("udp", []) if _known(owner)]
        gpu[host] = _gpu(document)
    _add_udp(pairs, udp)
    return {"pairs": [{**entry, "hosts": sorted(entry["hosts"]), "cross_host": len(entry["hosts"]) > 1}
                      for _, entry in sorted(pairs.items())],
            "gpu": gpu, "cost": cost, "listed": listed, "failures": failures,
            "source": "sock_diag unix_diag (peers) and UDP dumps, /proc/<pid>/maps shared file mappings and "
                      "/proc/<pid>/fd GPU device nodes of each component's process tree, listed every couple of "
                      "seconds; nothing here has byte counters"}


def _metric(prefix: str, repetition, pair: dict) -> str:
    return f"{prefix}.rep{repetition}.shm.{pair['source']}__{pair['target']}.mapped_bytes"


def record_channels(recorder, prefix: str, repetition: int, attempt) -> list[str]:
    """Reduce the channels ``attempt``'s TCP samplers listed, record each shared mapping's size
    (``<prefix>.rep<N>.shm.<a>__<b>.mapped_bytes``) and the reduction (``<prefix>-channels-<repetition>.json``),
    and keep it on ``attempt.channels`` for the setup's edges. Nothing is recorded when no sampler listed
    channels. Returns problems; channels never fail a run."""
    hosts = sorted(getattr(attempt, "tcp_owners", {}) or {})
    if not hosts:
        return []
    reduced = reduce_channels(attempt.output, hosts)
    if not reduced["listed"]:
        return [f"channels: {failure}" for failure in reduced["failures"] if "no channel listing" not in failure]
    for pair in reduced["pairs"]:
        if pair["kind"] == "shm":
            recorder.record_metric(_metric(prefix, repetition, pair), pair["mapped_bytes"], "B",
                                   description=f"Bytes of the files {pair['source']} and {pair['target']} both map shared "
                                               "(one of them writable): a size, not traffic")
    recorder.record_artifact(f"{prefix}-channels-{repetition}", filename=f"{prefix}-channels-{repetition}.json",
                             content=json.dumps(reduced, allow_nan=False), mime_type="application/json")
    attempt.channels = reduced
    return [f"channels: {failure}" for failure in reduced["failures"]]


def channel_edges(prefix: str, repetitions: dict[int, dict]) -> list[dict]:
    """Topology connections for the channels listed in any repetition: one per kind and component pair."""
    merged: dict[tuple[str, str, str], dict] = {}
    for reduced in repetitions.values():
        for pair in reduced.get("pairs", []):
            edge = merged.setdefault((pair["kind"], pair["source"], pair["target"]), {
                "id": f"{pair['kind']}:{pair['source']}->{pair['target']}", "source": pair["source"], "target": pair["target"],
                "kind": pair["kind"], "label": LABELS[pair["kind"]], "cross_host": False, "metrics": {}})
            edge["cross_host"] |= pair["cross_host"]
            if pair["kind"] == "shm":
                edge["files"] = sorted(set(edge.get("files", [])) | set(pair["files"]))[:8]
                edge["metrics"] = {"mapped_bytes": _metric(prefix, "{rep}", pair)}
            else:
                edge["sockets"] = max(edge.get("sockets", 0), pair.get("sockets", 0))
    return [merged[key] for key in sorted(merged)]
