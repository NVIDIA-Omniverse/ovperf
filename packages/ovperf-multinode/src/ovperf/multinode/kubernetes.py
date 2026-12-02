# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kubernetes Pods as the measured components of a multinode attempt.

A workload deployed with Kubernetes (Helm, kubectl) is not started by the session, so the session does not know its
processes the way it knows a ``Docker`` component's. ``PodAttempt`` is a ``MultiNodeAttempt`` without roles: it holds
no workload of its own and observes the Pods of a release that run on its hosts.

- ``pods_from`` reads ``kubectl get pods -o json`` into ``Pod``s, each named after the component the recipe maps it
  to (``component_of``: the recipe's knowledge of its release, nothing here knows any sample).
- ``PodAttempt.pod_roots`` finds a Pod's processes on its host: every process whose cgroup names the Pod's UID,
  readable from the host without privileges (a K3s node run in Docker shares the host's process table), and of
  those the ones whose parent is not the Pod's (each container's init and the sandbox), each with the container id
  its cgroup names.
- ``PodAttempt.observe_pods`` starts, per Pod, the network sampler the Docker path attaches to a container
  (``/proc/<pid>/net/dev`` of the Pod's sandbox: its interface bytes, ``artifacts/<component>/network.jsonl``), and
  adds each container to its host's TCP sampler as an owner of its own (``<component>.<container>``; the sandbox
  stays the Pod's), with the Docker path's collector watcher on its init process (its cgroup's CPU and its process
  tree's RSS, ``reduce_pod_resources``). The TCP sampler reads each Pod's own network namespace
  (``observe_tcp(namespaces=True)``), which needs passwordless ``sudo`` on the host: a Pod's sockets live in its
  namespace, not the host's, and are held by the Pod's users.
- ``PodWatch`` calls ``observe_pods`` as the release's Pods start, so a recipe can watch an install that blocks.

The samples reduce as every multinode run's do: ``ovperf.multinode.tcp.record_tcp`` (per-pair TCP bytes, the
traffic over time, the channels), ``record_pod_network`` (each Pod's interface bytes over the window) and
``reduce_pod_resources`` (each container's CPU and RAM, each Pod's their sum). Pods talk
through Services, whose address the client holds while the server holds the client's own;
``ovperf.multinode.tcp.socket_routes`` joins such ends by the client's address.
"""
from __future__ import annotations

from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import threading
import time
from typing import Callable

from .coordination import Measure, Process, RuntimeFailure, identifier, launcher_path, watcher_sources
from .measurements import (InvalidMeasurement, NetworkUnavailable, clock_model, counter_window, series_points, to_node,
                           to_reference)
from .session import FLOWS_OFF, MultiNodeAttempt
from .telemetry import clock_samples

# Run on a host with its Python: each wanted Pod UID's root processes, as
# {uid: [[pid, start ticks, container id, cgroup path], ...]}. The path is the cgroup line that names the Pod: the
# container is found in it by the ids the Pod's status lists (``container_of``), whatever layout the runtime gives it;
# the container id read from it here is what a layout this pattern knows yields, and only a hint.
# A cgroup path names the Pod as ``pod<uid>`` (cgroupfs driver) or ``pod<uid with underscores>`` (systemd driver), and
# the segment after it the container: its 64-hex id, bare (cgroupfs) or as ``cri-containerd-<id>.scope`` (systemd;
# ``containerd-``, ``docker-`` and ``crio-`` too), whatever precedes the Pod (a K3s node run in Docker nests it under
# the node container's own cgroup). A root whose cgroup names no container (the sandbox's, when its runtime keeps it in
# the Pod's own cgroup) has ``null``; the sandbox's id, when it has one, is no container's of the Pod's status.
# A process that exits while it is read is gone, not missed; one whose cgroup or stat cannot be read for another reason
# (a permission, a kernel error) might have been a Pod's root, so the processes skipped that way are counted, under
# ``"unreadable"`` beside the UIDs (only when there are any), never dropped silently.
# The process table is /proc unless an argument names another (a test's).
POD_ROOTS = r"""
import json, os, re, sys
wanted = set(json.loads(sys.stdin.read()))
proc = sys.argv[1] if len(sys.argv) > 1 else "/proc"
pattern = re.compile(r"pod([0-9a-f]{8}[-_][0-9a-f]{4}[-_][0-9a-f]{4}[-_][0-9a-f]{4}[-_][0-9a-f]{12})[^/]*"
                     r"(?:/(?:cri-containerd-|containerd-|docker-|crio-)?([0-9a-f]{64})(?:\.scope)?(?=/|$))?")
pods, parents, ticks, containers, unreadable = {}, {}, {}, {}, 0
for entry in os.listdir(proc):
    if not entry.isdigit():
        continue
    try:
        cgroup = open(f"{proc}/{entry}/cgroup").read()
        stat = open(f"{proc}/{entry}/stat").read().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        continue
    except OSError:
        unreadable += 1
        continue
    uid, cid, path = None, None, None
    for line in cgroup.splitlines():
        found = pattern.search(line)
        if found and uid in (None, found.group(1).replace("_", "-")):
            uid, cid, path = found.group(1).replace("_", "-"), cid or found.group(2), path or line.split(":", 2)[-1]
    if uid in wanted:
        pid = int(entry)
        pods[pid], parents[pid], ticks[pid], containers[pid] = uid, int(stat[1]), stat[19], [cid, path]
roots = {}
for pid, uid in pods.items():
    if pods.get(parents[pid]) != uid:
        roots.setdefault(uid, []).append([pid, ticks[pid], *containers[pid]])
found = {uid: sorted(found, key=lambda p: (int(p[1]), p[0])) for uid, found in roots.items()}
print(json.dumps({**found, **({"unreadable": unreadable} if unreadable else {})}))
"""

# Run on a host with its Python: what each container's cgroup used before its watcher attached, for each
# ``[pid, start ticks]`` of a container's init process read from stdin, as {pid: {"start_s", "attach_s", "cpu_s"}}: when
# the process started and now, both on the host's monotonic clock (start ticks count on the boot clock, moved onto it by
# the two clocks' offset read here), and the CPU seconds its cgroup has used since it was made (cgroup v2 ``cpu.stat``,
# else v1 ``cpuacct.usage``). A process whose start ticks differ (its pid reused) or whose cgroup gives no total is left
# out. The cgroup root is /sys/fs/cgroup and the process table /proc unless arguments name others (a test's).
CGROUP_CPU = r"""
import json, os, sys, time
cgroups = sys.argv[1] if len(sys.argv) > 1 else "/sys/fs/cgroup"
proc = sys.argv[2] if len(sys.argv) > 2 else "/proc"
hz, found = os.sysconf("SC_CLK_TCK"), {}
def used(lines):
    for line in lines:
        _, controllers, path = line.split(":", 2)
        try:
            if not controllers:
                for entry in open(f"{cgroups}{path}/cpu.stat"):
                    if entry.startswith("usage_usec "):
                        return int(entry.split()[1]) / 1e6
            elif "cpuacct" in controllers.split(","):
                return int(open(f"{cgroups}/{controllers}{path}/cpuacct.usage").read()) / 1e9
        except (OSError, ValueError):
            continue
    return None
for pid, ticks in json.loads(sys.stdin.read()):
    try:
        stat = open(f"{proc}/{pid}/stat").read().rsplit(")", 1)[1].split()
        lines = open(f"{proc}/{pid}/cgroup").read().splitlines()
    except OSError:
        continue
    cpu = used(lines) if stat[19] == str(ticks) else None
    if cpu is not None:
        now = time.monotonic()
        found[str(pid)] = {"start_s": int(ticks) / hz - (time.clock_gettime(time.CLOCK_BOOTTIME) - now),
                           "attach_s": now, "cpu_s": cpu}
print(json.dumps(found))
"""


@dataclass(frozen=True)
class Pod:
    """A running Pod of the observed release: its name, UID, Kubernetes node, IP, the component it is, and its
    containers by id (``pod_containers``)."""
    name: str
    uid: str
    node: str
    ip: str | None
    component: str
    containers: dict = field(default_factory=dict)


def container_of(root: list, containers: dict) -> str | None:
    """Which of a Pod's containers (``pod_containers``: ``{id: ...}``) a root process is: the id ``POD_ROOTS`` read
    from its cgroup, else the listed id its cgroup path contains -- found by the ids Kubernetes reports, not by the
    shape of the path, which differs between runtimes, cgroup drivers and versions. ``None``: the sandbox, or a
    container the status does not list yet."""
    hint = root[2] if len(root) > 2 else None
    if hint in containers:
        return hint
    path = root[3] if len(root) > 3 and root[3] else ""
    return next((cid for cid in containers if cid in path), None)


def pod_observation(evidence: dict) -> tuple[dict, list[str]]:
    """What the observation found of each Pod, for the run's artifacts: its containers (owner ids), how many roots it
    had and the cgroup path of each (``POD_ROOTS``), and the watcher's problem if any; with a warning for each Pod
    whose containers were not told apart, naming a root's path, so a cgroup layout this code does not read is visible
    in the results rather than only as Pod-level numbers.

    Also, per host, the processes the Pod listings could not read (``unreadable_roots``, counted by the listings
    between ``start_s`` and ``end_s``: a Pod root among them is not measured), and whether its sampler ran the eBPF
    flow tracer (``flows``, the collected file) or why not (``flow_problem``), each a warning when it costs
    measurement."""
    pods, warnings = {}, []
    for component, pod in sorted((evidence.get("pods") or {}).items()):
        containers = sorted((pod.get("containers") or {}).keys())
        cgroups = pod.get("cgroups") or {}
        pods[component] = {"pod": pod.get("pod"), "uid": pod.get("uid"), "host": pod.get("host"),
                           "containers": containers, "roots": len(pod.get("roots") or []), "cgroups": cgroups}
        for owner, info in sorted((pod.get("containers") or {}).items()):
            if len(info.get("pieces") or []) > 1:
                restarts = len(info["pieces"]) - 1
                pods[component].setdefault("restarts", {})[owner] = restarts
                warnings.append(f"{owner} restarted {restarts} time{'s' if restarts > 1 else ''}: each run was measured "
                                "by a watcher of its own, so its CPU and memory break at each restart.")
        if not containers:
            sample = next(iter(cgroups.values()), None)
            warnings.append(f"{component}: its containers were not told apart, so it is measured as one Pod"
                            + (f" (a root's cgroup: {sample})." if sample else " (no cgroup path was read)."))
    unreadable = {}
    start, end = evidence.get("start_s"), evidence.get("end_s")
    for host, listings in sorted((evidence.get("unreadable_roots") or {}).items()):
        inside = [count for at, count in listings
                  if (start is None or at >= start) and (end is None or at <= end)]
        if inside:
            unreadable[host] = {"listings": len(inside), "max_processes": max(inside)}
            warnings.append(f"{host}: up to {max(inside)} process{'es' if max(inside) > 1 else ''} could not be read "
                            f"when its Pods' processes were listed ({len(inside)} listing{'s' if len(inside) > 1 else ''}); "
                            "a Pod or container whose root was among them is not measured.")
    flow_problems = evidence.get("flow_problem") or {}
    for host, problem in sorted(flow_problems.items()):
        if problem != FLOWS_OFF:
            warnings.append(f"{host}: the eBPF flow tracer did not run ({problem}); its links are measured by the TCP "
                            "sampler, TCP only: UDP is not measured.")
    document = {"pods": pods, "watch_problem": evidence.get("watch_problem"), "problem": evidence.get("problem"),
                "unobserved_problem": evidence.get("unobserved_problem"), "flows": evidence.get("flows") or {},
                "flow_problem": flow_problems, "unreadable_roots": unreadable}
    if evidence.get("watch_problem"):
        warnings.append(f"Per-container CPU and memory were not measured: {evidence['watch_problem']}")
    if evidence.get("unobserved_problem"):
        warnings.append(f"Per-container CPU before each watcher attached: {evidence['unobserved_problem']}")
    return document, warnings


def pod_nodes(document: dict | None) -> dict[str, str]:
    """Each Pod of a ``kubectl get pods -o json`` document against the Kubernetes node it ran on (``spec.nodeName``):
    where it really was, which the deployment's own placement need not say -- a Pod with no GPU goes wherever the
    scheduler puts it."""
    return {item["metadata"]["name"]: item["spec"]["nodeName"] for item in (document or {}).get("items") or []
            if (item.get("metadata") or {}).get("name") and (item.get("spec") or {}).get("nodeName")}


def container_id(value: str | None) -> str | None:
    """A container status's ``containerID`` without its runtime's scheme (``containerd://<id>``)."""
    return (value or "").rpartition("://")[2] or None


def pod_containers(item: dict) -> dict[str, dict]:
    """A Pod's containers that have an id, from its status: ``{id: {"name", "init", "sidecar", "running"}}``. A
    sidecar is an init container that keeps running (``restartPolicy: Always``); ``init`` is an init container that is
    not one, which runs to completion before the others start."""
    spec, status = item.get("spec") or {}, item.get("status") or {}
    sidecars = {c.get("name") for c in spec.get("initContainers") or [] if c.get("restartPolicy") == "Always"}
    found = {}
    for statuses, init in ((status.get("initContainerStatuses"), True), (status.get("containerStatuses"), False)):
        for entry in statuses or []:
            cid = container_id(entry.get("containerID"))
            if cid:
                sidecar = init and entry.get("name") in sidecars
                found[cid] = {"name": entry["name"], "init": init and not sidecar, "sidecar": sidecar,
                              "running": "running" in (entry.get("state") or {})}
    return found


def pod_active(item: dict) -> bool:
    """Whether a Pod of a ``kubectl get pods -o json`` listing has anything to observe yet: it is placed on a node and
    either ``Running`` or still ``Pending`` with a container already running. A sidecar (an init container with
    ``restartPolicy: Always``) runs while the Pod's other init containers do, before the Pod is ``Running``: waiting
    for that phase would leave its start unwatched."""
    status = item.get("status") or {}
    if not (item.get("spec") or {}).get("nodeName"):
        return False
    if status.get("phase") == "Running":
        return True
    return status.get("phase") == "Pending" and any(
        "running" in (entry.get("state") or {})
        for entry in (status.get("initContainerStatuses") or []) + (status.get("containerStatuses") or []))


def pods_from(document: dict, component_of: Callable[[dict], str | None]) -> list[Pod]:
    """The Pods of a ``kubectl get pods -o json`` document that have something to observe (``pod_active``) and that
    ``component_of`` names (``None`` leaves a Pod out: a lifecycle Job, another release's). Component names must be
    unique: one Pod is one component."""
    pods, seen = [], set()
    for item in document.get("items") or []:
        status, metadata = item.get("status") or {}, item.get("metadata") or {}
        if not pod_active(item):
            continue
        component = component_of(item)
        if component is None:
            continue
        identifier(component)
        if component in seen:
            raise ValueError(f"Two Pods are component {component}")
        seen.add(component)
        pods.append(Pod(metadata["name"], metadata["uid"], item["spec"]["nodeName"], status.get("podIP"), component,
                        pod_containers(item)))
    return pods


def process_name(owner: str, suffix: str) -> str:
    """A session process name (``identifier``) for an owner whose id need not be one (``app-00.main``): unique per
    owner, with a digest when the id had to be changed or shortened."""
    base = re.sub(r"[^A-Za-z0-9_-]", "-", owner)
    if base != owner or len(base) + len(suffix) + 1 > 48:
        base = f"{base[:47 - len(suffix) - 9]}-{hashlib.sha256(owner.encode()).hexdigest()[:8]}"
    return identifier(f"{base}-{suffix}")


class PodAttempt(MultiNodeAttempt):
    """A multinode attempt that observes a Kubernetes release's Pods on its hosts instead of starting components.

    ``nodes`` are the hosts (``ovperf.multinode.config.parse_nodes``), ``host_of`` maps each Kubernetes node name to
    the host it runs on. It claims every host isolated, as any attempt does, and needs no ``Measure``: GPUs stay the
    recipe's to sample.

    Each container of a Pod is measured as a Docker component is (``RunSession._watch``): the collector watcher on its
    init process, from the host, at ``watch_hz`` (its container cgroup's CPU and its process tree's RSS, in
    ``artifacts/<pod component>.<container>/collector.json``). ``watch_hz=None`` measures none. The watcher is built on
    each host when the attempt starts (a C compiler; the sources of the installed ovperf-collector, 0.5.0 or newer,
    unless ``collector_source`` names another tree, as for ``Measure``); a build that fails leaves
    the containers unmeasured and says why on ``watch_problem``, the traffic measured all the same."""

    def __init__(self, nodes: dict, output: Path, *, deadlines, host_of: dict[str, str], watch_hz: float | None = 1.0,
                 collector_source: Path | None = None):
        unknown = sorted(set(host_of.values()) - set(nodes))
        if unknown:
            raise ValueError(f"host_of names hosts the attempt does not have: {', '.join(unknown)}")
        if watch_hz is not None and not 0 < watch_hz <= 1000:
            raise ValueError("watch_hz must be in (0, 1000]")
        self.host_of = dict(host_of)
        # component -> {"pod", "uid", "node", "ip", "host", "roots", "containers", "observed_cids"}; ``containers``
        # is {owner: {"name", "init", "sidecar", "cid"}}, each owner ``<component>.<container name>``.
        self.pods: dict[str, dict] = {}
        self.watch_hz, self.collector_source = watch_hz, collector_source
        self.watching, self.watch_problem, self.unobserved_problem = False, None, None
        # host -> [[controller monotonic s, processes], ...]: each listing of a host's Pod processes (``pod_roots``)
        # that could not read some, which may have been a Pod's root and then go unmeasured (``pod_observation``).
        self.unreadable_roots: dict[str, list[list]] = {}
        super().__init__(nodes, {}, output, deadlines=deadlines, measure=None)

    def __enter__(self):
        inputs = None
        if self.watch_hz is not None:
            # Read before any host is contacted: without the build inputs the containers go unmeasured, said once.
            try:
                inputs = watcher_sources(self.collector_source)
            except Exception as exc:  # noqa: BLE001 - the containers' load is evidence, never the attempt's outcome
                self.watch_problem = f"the collector watcher is unavailable: {exc}"
        super().__enter__()
        if inputs is not None:
            try:
                key, archive = inputs
                for agent in self.agents.values():
                    self._watcher(agent, key, archive)
                self.watching = True
            except Exception as exc:  # noqa: BLE001 - the containers' load is evidence, never the attempt's outcome
                self.watch_problem = f"the collector watcher is unavailable: {exc}"
        return self

    def pod_roots(self, host: str, uids: list[str]) -> dict[str, list]:
        """Each Pod UID's root processes on ``host`` (``[pid, start ticks, container id or None]``, oldest first: the
        sandbox). A listing that could not read some processes is kept, with when it ran, on ``unreadable_roots``."""
        agent = self.agents[host]
        found = json.loads(agent.command([agent.python, "-I", "-c", POD_ROOTS], input_text=json.dumps(sorted(uids)),
                                         timeout=self.remaining()).stdout)
        if found.get("unreadable"):
            unreadable = getattr(self, "unreadable_roots", None)
            if unreadable is None:
                unreadable = self.unreadable_roots = {}
            unreadable.setdefault(host, []).append([time.monotonic(), found["unreadable"]])
        return {uid: found[uid] for uid in uids if found.get(uid)}

    def start_tcp(self, *, channels: bool = True, flows: bool | None = None) -> None:
        """Start every host's TCP sampler before the release installs, reading the Pods' own namespaces; Pods join it
        as they start (``observe_pods``). ``flows`` is ``observe_tcp``'s: the eBPF flow tracer, off unless ``True``
        (the attempt has no ``Measure``, so ``None`` is the default ``Measure``'s, off)."""
        for host in self.agents:
            self.observe_tcp(host, {}, channels=channels, follow=True, namespaces=True, flows=flows)
        self.telemetry["epoch_offset_s"] = {host: self.epoch_offset(host) for host in self.agents}

    def epoch_offset(self, host: str) -> float | None:
        """``time.time() - time.monotonic()`` on ``host``: what places its monotonic readings (and, through the clock
        model, every host's) on the epoch its own ``date`` stamps. ``None`` when it does not answer."""
        agent = self.agents[host]
        try:
            return float(agent.command([agent.python, "-I", "-c", "import time; print(repr(time.time() - time.monotonic()))"],
                                       timeout=self.remaining()).stdout)
        except (RuntimeError, OSError, ValueError):
            return None

    def _waiting(self, pod: Pod) -> bool:
        """Whether a listed Pod has anything left to observe: itself, or a running container not observed yet."""
        observed = self.pods.get(pod.component)
        if observed is None:
            return True
        return any(info.get("running", True) and cid not in observed["observed_cids"]
                   for cid, info in pod.containers.items())

    def observe_pods(self, pods: list[Pod]) -> list[str]:
        """Observe what is new of the listed Pods (``start_tcp`` first): a network sampler on each new Pod's sandbox,
        and each container, as it starts, as an owner of its own (``<component>.<container name>``) in its host's TCP
        sampler, with the collector watcher on its init process (``watch_hz``). The sandbox's processes stay the Pod
        component's own owner. Returns the components it started observing; a Pod whose node is not one of the
        attempt's hosts, or whose processes are gone, is left for a later call, and a container whose status does not
        list it yet is added by the call that lists it."""
        if not self.tcp_owners_files:
            raise RuntimeFailure("start_tcp before observing Pods")
        by_host: dict[str, list[Pod]] = {}
        for pod in pods:
            if pod.node in self.host_of and self._waiting(pod):
                by_host.setdefault(self.host_of[pod.node], []).append(pod)
        started = []
        for host, waiting in sorted(by_host.items()):
            roots = self.pod_roots(host, [pod.uid for pod in waiting])
            owners: dict[str, list] = {}
            watch: list[tuple[str, list, dict, int]] = []
            for pod in waiting:
                found = roots.get(pod.uid)
                if not found:
                    continue
                observed = self.pods.get(pod.component)
                if observed is None:
                    self._sample_network(host, pod.component, found[0])
                    observed = self.pods[pod.component] = {
                        "pod": pod.name, "uid": pod.uid, "node": pod.node, "ip": pod.ip, "host": host, "roots": [],
                        "containers": {}, "observed_cids": []}
                    started.append(pod.component)
                    # Evidence of the layout: what each root's cgroup was, so a Pod left whole says why.
                    paths = {str(root[0]): root[3] for root in found if len(root) > 3 and root[3]}
                    if paths:
                        observed["cgroups"] = paths
                known = {tuple(root[:2]) for root in observed["roots"]}
                fresh = [root for root in found if tuple(root[:2]) not in known]
                matched = [container_of(root, pod.containers) for root in fresh]
                hinted = any(len(root) > 2 and root[2] for root in found)
                if fresh and not any(matched) and not hinted and not observed["observed_cids"]:
                    # Nothing tells the containers apart -- the status lists none, or no root's cgroup names one (a
                    # layout whose paths carry no container id): the Pod is one owner rather than none.
                    owners.setdefault(pod.component, []).extend(root[:3] for root in fresh)
                    observed["roots"] += fresh
                    continue
                if found[0] in fresh and not container_of(found[0], pod.containers):
                    owners.setdefault(pod.component, []).append(found[0][:3])  # The sandbox.
                    observed["roots"].append(found[0])
                    known.add(tuple(found[0][:2]))
                for root in found:
                    cid = container_of(root, pod.containers)
                    info = pod.containers.get(cid)
                    if info is None or tuple(root[:2]) in known:
                        continue  # The sandbox, or a container its status does not list yet.
                    root = [root[0], root[1], cid]
                    owner = f"{pod.component}.{info['name']}"
                    owners.setdefault(owner, []).append(root)
                    observed["roots"].append(root)
                    known.add(tuple(root[:2]))
                    if root[2] not in observed["observed_cids"]:
                        observed["observed_cids"].append(root[2])
                    entry = observed["containers"].setdefault(owner, {
                        "name": info["name"], "init": info["init"], "sidecar": info["sidecar"], "cid": root[2],
                        "pieces": []})
                    if all(piece["cid"] != root[2] for piece in entry["pieces"]):
                        # Each run of the container is a piece of its own: a restart is a new container id, a new
                        # cgroup and a new init process, which the earlier piece's watcher does not follow.
                        piece = {"cid": root[2], "pid": root[0], "ticks": root[1], "output": None}
                        entry["pieces"].append(piece)
                        if self.watching:
                            watch.append((owner, root, piece, len(entry["pieces"]) - 1))
            if owners:
                self.add_tcp_owners(host, owners)
            if watch:
                self._watch_containers(host, watch)
        return started

    def _sample_network(self, host: str, component: str, sandbox: list) -> None:
        """The Docker path's network sampler (``RunSession._watch``) on a Pod's sandbox, which holds its namespace."""
        agent = self.agents[host]
        agent.command(["mkdir", "-p", f"{agent.root}/export/{component}"])
        self.start(host, identifier(f"{component}-net"), Process((
            agent.python, "-I", agent.script, "network", f"{agent.root}/export/{component}/network.jsonl",
            "--pid", str(sandbox[0]), "--start-ticks", str(sandbox[1]),
            "--period", str(Measure().network_period_s), "--run-s", str(self.deadlines.run_s))))

    def _watch_containers(self, host: str, watch: list[tuple[str, list, dict, int]]) -> None:
        """The Docker path's collector watcher (``RunSession._watch``) on each new container's init process, started
        together (``max_concurrency`` at once): its cgroup's CPU and its process tree's RSS, in
        ``export/<owner>/collector.json`` (collected as ``artifacts/<owner>``), ``collector-<n>.json`` for the n-th
        restart. Right after each watcher starts, what its cgroup had used until then (``CGROUP_CPU``), on its piece as
        ``unobserved``: the start of the container its watcher could not see, which ends at that watcher's own attach --
        not at the last of the batch's, so the window never overlaps samples its watcher took."""
        agent = self.agents[host]
        agent.command(["mkdir", "-p", *sorted({f"{agent.root}/export/{owner}" for owner, *_ in watch})],
                      timeout=self.remaining())

        def start(item):
            owner, root, piece, number = item
            name = "collector.json" if number == 0 else f"collector-{number}.json"
            self.start(host, process_name(owner, "watch" if number == 0 else f"watch{number}"), Process((
                launcher_path(agent.root), "--target", str(root[0]), "--start-ticks", str(root[1]),
                "--output", f"{agent.root}/export/{owner}/{name}",
                "--hz", str(self.watch_hz), "--deadline", str(self.deadlines.run_s))))
            piece["output"] = name
            try:
                used = json.loads(agent.command([agent.python, "-I", "-c", CGROUP_CPU], timeout=self.remaining(),
                                                input_text=json.dumps([root[:2]])).stdout)
            except (RuntimeError, OSError, ValueError) as exc:
                self.unobserved_problem = f"what the containers used before their watchers attached is unknown: {exc}"
                return
            if str(root[0]) in used:
                piece["unobserved"] = used[str(root[0])]

        with ThreadPoolExecutor(max_workers=min(self.max_concurrency, len(watch)),
                                thread_name_prefix="ovperf-pod-watch") as pool:
            list(pool.map(start, watch))


class PodWatch:
    """Observe a release's Pods as they start, while the recipe waits on its install: it lists them (``list_pods``, the
    recipe's ``kubectl get pods -o json`` for its release, parsed by ``pods_from``) at once, then every ``fast_s`` for
    the first ``fast_for_s`` -- while most of them start, so each is measured within about a second of starting --
    and every ``period_s`` after, and has ``attempt`` observe the new ones. Stop it before the attempt closes; a failed
    listing is retried, a session failure ends the watch and is kept on ``error``."""

    def __init__(self, attempt: PodAttempt, list_pods: Callable[[], list[Pod]], *, period_s: float = 5,
                 fast_s: float = 1, fast_for_s: float = 300):
        self.attempt, self.list_pods = attempt, list_pods
        self.period_s, self.fast_s, self.fast_for_s = period_s, fast_s, fast_for_s
        self.error: BaseException | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="ovperf-pod-watch", daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        try:  # One last listing: Pods that started since the last one are still measured from now on.
            self.attempt.observe_pods(self.list_pods())
        except (OSError, ValueError, RuntimeError):
            pass

    def _run(self) -> None:
        began = time.monotonic()
        while not self._stop.is_set():
            try:
                self.attempt.observe_pods(self.list_pods())
            except RuntimeFailure as exc:
                self.error = exc
                return
            except (OSError, ValueError, RuntimeError):
                pass  # The API server may not answer yet, or a Pod ended between its listing and its processes' lookup.
            fast = time.monotonic() - began < self.fast_for_s
            self._stop.wait(self.fast_s if fast else self.period_s)


def reduce_pod_network(root: Path, pods: dict[str, dict], clock: dict, reference: str, start: float, end: float) -> dict:
    """Each observed Pod's interface bytes and rates over ``[start, end]`` (``reference``'s clock), from its sandbox's
    ``/proc/<pid>/net/dev``: every peer of the Pod together, loopback excluded.

    A Pod starts after the window opens (the install begins it) and may end before it closes, and its sampler can read
    it only while it lives. Its figures are therefore taken over the part of the window it was observed in: from its
    first read when that is later than the window's start, to its last read when that is earlier than the window's
    end. ``observed_s`` gives that span and ``clipped`` whether it is shorter than the window; its rates are over it.
    A Pod with fewer than two reads inside the window is a failure, not a value."""
    found, failures = {}, []
    samples = clock_samples(clock)
    for component, pod in sorted(pods.items()):
        try:
            model = clock_model(samples, pod["host"], reference, until_s=end, kernels=clock.get("kernels"))
            margin = model["uncertainty_ns"] / 1e9
            path = root / pod["host"] / "artifacts" / component / "network.jsonl"
            snapshots = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if len(snapshots) < 2:
                raise NetworkUnavailable(f"{len(snapshots)} network read(s) of the Pod")
            low, high = to_node(start, model) - margin, to_node(end, model) + margin
            first_end, last_start = snapshots[0]["end_ns"] / 1e9, snapshots[-1]["start_ns"] / 1e9
            clipped = first_end > low or last_start < high
            low, high = max(low, first_end), min(high, last_start)
            if high <= low:
                raise NetworkUnavailable("the Pod was not read inside the measured window")
            window = counter_window(snapshots, low, high)
        except (OSError, ValueError, KeyError, NetworkUnavailable) as exc:
            failures.append(f"{component}: {exc}")
            continue
        found[component] = {"host": pod["host"], "counters": window["counters"], "rates": window["rates"],
                            "observed_s": (window["end_ns"] - window["start_ns"]) / 1e9, "clipped": clipped,
                            "window_boundary_uncertainty_s": window["window_boundary_uncertainty_s"] + margin}
    return {"pods": found, "failures": failures, "source": "each Pod sandbox's /proc/<pid>/net/dev, read from its host",
            "layer": "interface bytes, loopback excluded; every peer of the Pod together"}


def record_pod_network(recorder, prefix: str, repetition: int, attempt: PodAttempt, start: float, end: float,
                       reference: str) -> list[str]:
    """Record each Pod's interface traffic over the window (``<prefix>.rep<N>.component.<c>.network_{rx,tx}_MB_per_s``
    and ``_bytes``) and the reduction (``<prefix>-pod-network-<N>.json``). Returns problems; traffic never fails a run."""
    if not attempt.pods:
        return []
    reduced = reduce_pod_network(attempt.output, attempt.pods, attempt.telemetry, reference, start, end)
    for component, pod in reduced["pods"].items():
        base = f"{prefix}.rep{repetition}.component.{component}"
        for direction, word in (("rx", "received"), ("tx", "sent")):
            what = f"Bytes {component}'s Pod {word} on its interfaces (every peer, loopback excluded)"
            recorder.record_metric(f"{base}.network_{direction}_bytes", pod["counters"][direction]["bytes"], "B",
                                   description=f"{what} over the part of the measured window the Pod was observed in")
            recorder.record_metric(f"{base}.network_{direction}_MB_per_s", pod["rates"][direction]["MB_per_s"],
                                   "MB/s", description=f"{what} per second over the part of the measured window the Pod was observed in")
    recorder.record_artifact(f"{prefix}-pod-network-{repetition}", filename=f"{prefix}-pod-network-{repetition}.json",
                             content=json.dumps({**reduced, "observed": attempt.pods}, allow_nan=False),
                             mime_type="application/json")
    return [f"pod network: {failure}" for failure in reduced["failures"]]


CONTAINER_CPU = "cpu.cgroup.utilization_ratio"  # of the container's allowance (``hardware.cpu.effective_cores``)
CONTAINER_RAM = "process.tree.rss_bytes"
CONTAINER_SCOPE = {"cpu": "container cgroup, observed from the host (ovperf-collector)",
                   "ram": "process tree rooted at the container's init process (RSS; shared mappings can count twice), "
                          "observed from the host (ovperf-collector)"}
POD_SCOPE = {"cpu": "the sum of the Pod's containers' cgroups, observed from the host (ovperf-collector); the sandbox "
                    "(pause) process is not counted, it is idle",
             "ram": "the sum of the Pod's containers' process-tree RSS, observed from the host (ovperf-collector); the "
                    "sandbox (pause) process is not counted"}


def _collector_points(document: dict, name: str, factor: float, model: dict) -> tuple[list[list[float]], float | None]:
    """A collector series as ``[reference seconds, value * factor]`` (failed reads left out), and its period."""
    origins = [float(v) for k, v in (document.get("metadata") or {}).items() if k == "runtime.monotonic_origin_s"]
    if len(origins) != 1:
        raise InvalidMeasurement("collector requires one known monotonic origin")
    points = [[to_reference(t, model), v * factor] for t, v in series_points(document, name, origin_s=origins[0])
              if v is not None]
    rates = {m.get("name"): m.get("hz") for m in (document.get("sampling") or {}).get("metric_config") or []
             if m.get("enabled", True)}
    hz = rates.get(name)
    return points, (1 / hz if isinstance(hz, (int, float)) and hz > 0 else None)


def sum_series(series: list[list[list[float]]], period: float) -> list[list[float]]:
    """The sum of several series (``[t, v]``, increasing ``t``) on a common grid of ``period``: each series counts at a
    grid time its last reading at or before it, while that reading is at most 1.5 periods old (a missed read) and the
    series has begun and not ended (half a period past its last reading); a series not begun or ended counts nothing (a
    container not started, or exited)."""
    series = [points for points in series if points]
    if not series or period <= 0:
        return []
    first, last = min(points[0][0] for points in series), max(points[-1][0] for points in series)
    times = [[point[0] for point in points] for points in series]
    total, steps = [], int(math.floor((last - first) / period + 1e-9))
    for step in range(steps + 1):
        moment, value, counted = first + step * period, 0.0, False
        for points, stamps in zip(series, times):
            at = bisect_right(stamps, moment + 1e-9) - 1
            if at >= 0 and moment - stamps[at] <= 1.5 * period and moment <= stamps[-1] + period / 2:
                value, counted = value + points[at][1], True
        if counted:
            total.append([round(moment, 6), value])
    return total


def _container_resources(directory: Path, info: dict, model: dict, failures: list[str], owner: str) -> dict | None:
    """One container's CPU and RAM from its watchers' documents in ``directory``, one per run of it (``pieces``; an
    observation without them had one, ``collector.json``), stitched in time: the series break where a restart left
    no reading. ``unobserved`` is each run's start its watcher did not see, as ``{"from_s", "to_s", "cpu_cores"}``: the
    run's start and its watcher's attach, and the mean CPU its cgroup used over them (``CGROUP_CPU``)."""
    pieces = info.get("pieces") or [{"output": "collector.json"}]
    cpu, ram, unobserved, cores, periods = [], [], [], None, []
    for piece in pieces:
        if not piece.get("output"):
            continue
        try:
            document = json.loads((directory / piece["output"]).read_text())
            allowance = ((document.get("hardware") or {}).get("cpu") or {}).get("effective_cores")
            if not isinstance(allowance, (int, float)) or allowance <= 0:
                raise InvalidMeasurement("the watcher recorded no CPU allowance (effective_cores)")
            used, cpu_period = _collector_points(document, CONTAINER_CPU, allowance, model)
            held, ram_period = _collector_points(document, CONTAINER_RAM, 1, model)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            name = owner if len(pieces) == 1 else f"{owner} ({piece['output']})"
            failures.append(f"{name}: {exc.strerror if isinstance(exc, OSError) and exc.strerror else exc}")
            continue
        cpu += used
        ram += held
        cores = allowance
        periods.append(cpu_period or ram_period or 1.0)
        before = piece.get("unobserved") or {}
        try:
            start, attach = to_reference(before["start_s"], model), to_reference(before["attach_s"], model)
            if attach > start:
                unobserved.append({"from_s": start, "to_s": attach, "cpu_cores": before["cpu_s"] / (attach - start)})
        except (KeyError, TypeError, ValueError):
            pass
    if not periods:
        return None
    return {"cpu_cores": sorted(cpu), "ram_bytes": sorted(ram), "effective_cores": cores, "period_s": max(periods),
            "unobserved": unobserved, "restarts": len(pieces) - 1}


def pod_unobserved(containers: list[dict]) -> list[dict]:
    """A Pod's start its containers' watchers did not see: from its first container's start to its last first
    watcher's attach, with the mean CPU its containers used over it -- their CPU seconds before attaching, over its
    length. None when no container's was read."""
    first = [entry["unobserved"][0] for entry in containers if entry.get("unobserved")]
    if not first:
        return []
    start, end = min(u["from_s"] for u in first), max(u["to_s"] for u in first)
    used = sum(u["cpu_cores"] * (u["to_s"] - u["from_s"]) for u in first)
    return [{"from_s": start, "to_s": end, "cpu_cores": used / (end - start)}] if end > start else []


def reduce_pod_resources(root: Path, pods: dict[str, dict], clock: dict, reference: str, *,
                         until_s: float | None = None) -> dict:
    """Each observed container's CPU and RAM, and each Pod's as the sum of its containers', on ``reference``'s clock,
    from the collector watcher ``PodAttempt`` ran on each container's init process
    (``<root>/<host>/artifacts/<component>.<container>/collector.json``).

    Returns ``containers`` (``{owner: {"pod", "host", "cpu_cores", "ram_bytes", "effective_cores", "period_s",
    "unobserved", "restarts"}}``; a restarted container's runs stitched, ``_container_resources``), ``pods``
    (``{component: {"cpu_cores", "ram_bytes", "period_s", "unobserved"}}``), each series ``[[reference seconds, value],
    ...]``, and ``failures``. A container's ``cpu_cores`` is its cgroup's utilization of its allowance times that
    allowance (``effective_cores``: its CPU limit, else the CPUs it may run on), as Docker mode's ``cpu_cores``."""
    containers, totals, failures = {}, {}, []
    samples = clock_samples(clock)
    for component, pod in sorted(pods.items()):
        if not pod.get("containers"):
            continue
        try:
            model = clock_model(samples, pod["host"], reference, until_s=until_s, kernels=clock.get("kernels"))
        except (ValueError, KeyError) as exc:
            failures.append(f"{component}: {exc}")
            continue
        found = []
        for owner, info in sorted(pod["containers"].items()):
            entry = _container_resources(root / pod["host"] / "artifacts" / owner, info, model, failures, owner)
            if entry is not None:
                containers[owner] = {"pod": component, "host": pod["host"], **entry}
                found.append(containers[owner])
        if found:
            period = max(entry["period_s"] for entry in found)
            totals[component] = {"cpu_cores": sum_series([entry["cpu_cores"] for entry in found], period),
                                 "ram_bytes": sum_series([entry["ram_bytes"] for entry in found], period),
                                 "period_s": period, "unobserved": pod_unobserved(found)}
    return {"containers": containers, "pods": totals, "failures": failures,
            "source": "the collector watcher on each container's init process, from its host", "scope": {
                "container": CONTAINER_SCOPE, "pod": POD_SCOPE}}


def epoch_resources(reduced: dict, offset_s: float) -> dict:
    """``reduce_pod_resources`` with every series moved from the reference's monotonic clock onto the epoch, by the
    reference host's ``time.time() - time.monotonic()`` (``PodAttempt.start_tcp`` reads it into
    ``telemetry["epoch_offset_s"]``): what a timeline stamped with ``date +%s.%N`` on that host is drawn against."""
    def moved(entry: dict) -> dict:
        return {**entry, **{key: [[t + offset_s, v] for t, v in entry[key]] for key in ("cpu_cores", "ram_bytes")},
                "unobserved": [{**u, "from_s": u["from_s"] + offset_s, "to_s": u["to_s"] + offset_s}
                               for u in entry.get("unobserved") or []]}
    return {**reduced, "containers": {k: moved(v) for k, v in reduced["containers"].items()},
            "pods": {k: moved(v) for k, v in reduced["pods"].items()}, "clock": "epoch"}


def pod_resources(evidence: dict) -> dict | None:
    """Each container's and Pod's CPU and RAM on the epoch, from what a ``PodAttempt`` left (its ``output``,
    ``telemetry``, ``pods`` and the window's ``reference`` and ``end_s``, as a recipe keeps them); ``None`` when no
    container was observed. Without the reference's epoch anchor the series stay on its monotonic clock
    (``clock: "monotonic"``) and a failure says so."""
    pods = evidence.get("pods") or {}
    if not any(pod.get("containers") for pod in pods.values()):
        return None
    telemetry, reference = evidence.get("telemetry") or {}, evidence["reference"]
    reduced = reduce_pod_resources(Path(evidence["output"]), pods, telemetry, reference, until_s=evidence.get("end_s"))
    offset = (telemetry.get("epoch_offset_s") or {}).get(reference)
    if offset is None:
        reduced["failures"].append(f"{reference}: no epoch anchor; the series are on its monotonic clock")
        return {**reduced, "clock": "monotonic"}
    return epoch_resources(reduced, offset)


def resource_means(reduced: dict | None) -> dict[str, dict[str, float]]:
    """Each container's and Pod's mean ``cpu_cores`` and ``ram_bytes`` over its readings (a Pod's: over its summed
    grid), by id; a series with no reading is left out."""
    means: dict[str, dict[str, float]] = {}
    for kind in ("containers", "pods"):
        for name, entry in sorted(((reduced or {}).get(kind) or {}).items()):
            for key in ("cpu_cores", "ram_bytes"):
                values = [v for _, v in entry[key]]
                if values:
                    means.setdefault(name, {})[key] = sum(values) / len(values)
    return means


def resource_series(reduced: dict | None, ids, origin: float) -> list[dict]:
    """Timeline series (``component.<id>.cpu|ram``) for those of ``ids`` that ``reduced`` has, Pods' and containers'
    alike, as seconds after ``origin`` on ``reduced``'s clock: CPU in cores used (``"unit": "cores"``; one core is one
    logical CPU fully busy), memory in gigabytes. Readings before ``origin`` are left out. ``unobserved`` marks the
    start the watchers did not see (``{"from", "to"}``, and on CPU the ``mean`` cores used over it); ``restarts``
    counts a container's restarts, where its series break."""
    series = []
    for name in ids:
        entry, scope = (reduced or {}).get("pods", {}).get(name), POD_SCOPE
        if entry is None:
            entry, scope = (reduced or {}).get("containers", {}).get(name), CONTAINER_SCOPE
        if entry is None:
            continue
        for metric, key, factor, label, unit in (("cpu", "cpu_cores", 1.0, "CPU", "cores"),
                                                 ("ram", "ram_bytes", 1e-9, "Memory", None)):
            points, previous = [], -math.inf
            for t, v in entry[key]:
                when = round(t - origin, 3)
                if when < 0 or when <= previous:
                    continue
                previous = when
                points.append([when, round(v * factor, 6)])
            # The start its watchers did not see: marked on both charts, with the mean CPU its cgroup used over it.
            unobserved = [{"from": round(max(0.0, u["from_s"] - origin), 3), "to": round(u["to_s"] - origin, 3),
                           **({"mean": round(u["cpu_cores"], 6)} if metric == "cpu" else {})}
                          for u in entry.get("unobserved") or [] if u["to_s"] > origin]
            if points:
                series.append({"id": f"component.{name}.{metric}", "label": f"{name} · {label}", "metric": metric,
                               "scope": scope[metric], "period_s": float(entry["period_s"]), "points": points,
                               **({"unit": unit} if unit else {}), **({"unobserved": unobserved} if unobserved else {}),
                               **({"restarts": entry["restarts"]} if entry.get("restarts") else {})})
    return series


def gpu_holders(channels: dict | None) -> set[str]:
    """The owners whose processes held a GPU open on any host (``ovperf.multinode.channels.reduce_channels``'s
    ``gpu`` instances)."""
    return {owner for host in ((channels or {}).get("gpu") or {}).values()
            for owner, instances in (host.get("instances") or {}).items() if instances}


CONTAINER_CPU_SCOPE = "container cgroup, observed from the host (ovperf-collector)"


def container_components(components: list[dict], pod_of: dict[str, str], *, document: dict | None = None,
                         observed: dict | None = None, gpu_owners=frozenset(),
                         metric_names: Callable[[str], dict] = lambda name: {},
                         cpu_scope: str = CONTAINER_CPU_SCOPE) -> list[dict]:
    """Add each Pod component's containers to ``components``: the Pod gains ``containers`` (their ids: sidecars and
    main containers in its spec's order, then plain init containers), and each container is a component of its own,
    ``<pod component>.<name>`` (``kind: "container"``, ``pod``, the Pod's ``host``, ``role``: its name without a
    trailing ``-<number>``, ``init``, ``gpu_ids``: the Pod's when ``gpu_owners`` saw its processes on a GPU, else none,
    ``cpu_scope``, ``metrics``: ``metric_names(id)``). Returns the added containers.

    The containers come from ``document`` (``kubectl get pods -o json``: every container its spec names, by Pod name,
    mapped by ``pod_of``) and ``observed`` (``PodAttempt.pods``: those it observed, by component); a Pod neither names
    (or one mapped to no component of ``components``) gets none."""
    by_id = {component["id"]: component for component in components}
    named: dict[str, list[tuple[str, bool]]] = {}  # Pod component -> [(container name, plain init)]
    for item in (document or {}).get("items") or []:
        component = pod_of.get((item.get("metadata") or {}).get("name"))
        spec = item.get("spec") or {}
        if component in by_id and component not in named:
            inits = spec.get("initContainers") or []
            named[component] = ([(c["name"], False) for c in inits if c.get("restartPolicy") == "Always"]
                                + [(c["name"], False) for c in spec.get("containers") or []]
                                + [(c["name"], True) for c in inits if c.get("restartPolicy") != "Always"])
    for component, pod in sorted((observed or {}).items()):
        if component not in by_id:
            continue
        listed = named.setdefault(component, [])
        known = {name for name, _ in listed}
        extra = sorted((info["init"], info["name"]) for info in (pod.get("containers") or {}).values()
                       if info["name"] not in known)
        listed += [(name, init) for init, name in extra]
        listed.sort(key=lambda entry: entry[1])  # Stable: plain init containers last, each group in its order.
    added = []
    for component, listed in named.items():
        pod = by_id[component]
        if pod.get("kind") == "container" or not listed:
            continue
        ids = [f"{component}.{name}" for name, _ in listed]
        pod["containers"] = ids
        for (name, init), cid in zip(listed, ids):
            added.append({"id": cid, "label": name, "pod": component, "host": pod.get("host"), "kind": "container",
                          "role": re.sub(r"-\d+$", "", name), "init": init,
                          "gpu_ids": list(pod.get("gpu_ids") or []) if cid in gpu_owners else [],
                          "cpu_scope": cpu_scope, "metrics": metric_names(cid)})
    components.extend(added)
    return added


# -- launching a release ---------------------------------------------------------------------------------------------
# What the Docker path's ``docker run`` is to a container, a Helm release is to Pods: installed from the ``helm install`` a
# sample prints (or a chart and its options), followed to its end, observed while it runs (``observe_release``) and
# collected and uninstalled after. A recipe keeps what is its sample's own: how it prepares the install, which Job ends
# it, what its Pods are as components and what it collects beyond the generic.

RELEASE_LABEL = "app.kubernetes.io/instance"


def printed_install(text: str, source: str = "the output") -> tuple[list[str], int | None]:
    """The first ``helm install`` printed in ``text`` (continued lines joined): its arguments after the release name,
    and its ``--timeout`` in seconds, or ``None`` when it has none (it then returns once the release is installed, and
    is followed by a Job, ``install_script``). Raises ``ValueError`` naming ``source`` when none is printed."""
    lines = text.splitlines()
    for start, line in enumerate(lines):
        if line.lstrip().startswith("helm install "):
            block = [line]
            while block[-1].rstrip().endswith("\\") and start + len(block) < len(lines):
                block.append(lines[start + len(block)])
            arguments = shlex.split(" ".join(part.rstrip().removesuffix("\\") for part in block))[3:]
            if "--timeout" not in arguments:
                if "--wait" in arguments or "--wait-for-jobs" in arguments:  # Helm would wait without a bound.
                    raise ValueError("the printed helm install waits with no --timeout")
                return arguments, None
            match = re.fullmatch(r"(\d+)([smh])", arguments[arguments.index("--timeout") + 1])
            if not match:
                raise ValueError("the printed helm install has an unreadable --timeout")
            return arguments, int(match[1]) * {"s": 1, "m": 60, "h": 3600}[match[2]]
    raise ValueError(f"{source} printed no helm install")


def chart_install(chart: str, *, values: list[str] = (), timeout_s: int | None = None) -> tuple[list[str], int | None]:
    """A chart's install arguments, as ``printed_install`` gives them: its values files and, with ``timeout_s``,
    Helm's own ``--wait --wait-for-jobs --timeout``."""
    arguments = [chart, *(part for path in values for part in ("-f", str(path)))]
    if timeout_s is not None:
        arguments += ["--wait", "--wait-for-jobs", "--timeout", f"{int(timeout_s)}s"]
    return arguments, timeout_s


def with_overrides(arguments: list[str], overrides, *, strings: re.Pattern | None = None) -> list[str]:
    """The install arguments plus ``(key, value)`` overrides, appended last so each wins its value; a key ``strings``
    matches goes as ``--set-string`` (``--set`` would type ``1`` as a number). Which keys a chart wants as strings is
    the chart's own layout, so the caller names them; with no ``strings`` every override goes as ``--set``.

    Each value is on helm's command line, which other users of the machine can read, and ``install_script``'s
    ``--debug`` prints it again into the release log the run keeps: pass secrets to a chart through a Kubernetes
    Secret or a values file, never as an override."""
    extended = list(arguments)
    for key, value in overrides:
        extended += ["--set-string" if strings is not None and strings.search(key) else "--set", f"{key}={value}"]
    return extended


def install_script(release: str, arguments: list[str], *, follow_job: str | None = None, tag: str = "ovperf",
                   poll_s: float = 15, debug: bool = True) -> str:
    """The shell script that installs ``release`` (with ``debug``, ``helm install … --debug``, Helm's most verbose
    output, which prints the chart's values and rendered manifests into the log ``run_release`` keeps; ``debug=False``
    leaves them out) and, with ``follow_job``, then follows that Job to its end: 0 when it completes, 1 when it fails.
    A failed install does not wait. It sets no time limit of its own: ``run_release`` stops it at the caller's."""
    install = (f"helm install {shlex.quote(release)} {' '.join(shlex.quote(a) for a in arguments)}"
               + (" --debug" if debug else ""))
    if follow_job is None:
        return install + "\n"
    job, short = shlex.quote(f"job/{follow_job}"), follow_job.removeprefix(f"{release}-")
    return f"""{install} || exit $?
echo "[{tag}] {release} is installed; following its {short} Job to its end"
while :; do
  conditions=$(kubectl get {job} -o jsonpath='{{range .status.conditions[*]}}{{.type}}={{.status}} {{end}}' 2>&1) || conditions="not there yet"
  case " $conditions " in
    *" Complete=True "*) echo "[{tag}] {release}: the {short} Job completed"; exit 0 ;;
    *" Failed=True "*) echo "[{tag}] {release}: the {short} Job failed: $conditions"; exit 1 ;;
  esac
  sleep {poll_s:g}
done
"""


def stale_releases_script(pattern: str, *, label: str = RELEASE_LABEL, wait_s: int = 600) -> str:
    """The script that removes every release whose name matches ``pattern`` (an extended regular expression) and waits
    out the Pods of every such release, installed or not: ``helm uninstall --wait`` returns once its Jobs are deleted,
    while their Pods may still hold GPUs, and an earlier uninstall can leave Pods of a release Helm no longer lists."""
    # The pattern and label are data: quoted for the shell, never read as shell source.
    pattern_word = shlex.quote(pattern)
    jsonpath = shlex.quote("{range .items[*]}{.metadata.labels." + label.replace(".", "\\.") + '}{"\\n"}{end}')
    return f"""for r in $(helm list -q); do
  echo "$r" | grep -Eq -- {pattern_word} && helm uninstall "$r" --wait
done
# collect uninstalls the release it ran, so its Pods can outlive any release helm still lists.
for r in $(kubectl get pods -o jsonpath={jsonpath} | sort -u); do
  echo "$r" | grep -Eq -- {pattern_word} || continue
  kubectl wait --for=delete pod -l {shlex.quote(label)}"=$r" --timeout={int(wait_s)}s
done
true
"""


def collect_script(release: str, *, label: str = RELEASE_LABEL, before_uninstall: str = "", after_uninstall: str = "") -> str:
    """The script, run in the attempt's directory, that keeps what a release leaves and then uninstalls it:
    ``pods.txt`` (every Pod, wide), ``pods.json`` (the release's Pods: container ids, names, init and sidecar),
    ``events.txt``, ``services.json`` (which Services back which Pods: who *can* be reached, not who spoke) and
    ``logs-<pod>.log`` (each container's log, init containers included, one at a time: ``--all-containers`` prints
    nothing for a Pod whose main container never started; ``--prefix --timestamps``, the kubelet's stamp being the only
    wall-clock anchor of a line). ``before_uninstall`` and ``after_uninstall`` are the caller's own steps."""
    selector = shlex.quote(f"{label}={release}")
    return f"""
kubectl get pods -o wide > pods.txt 2>&1
kubectl get pods -l {selector} -o json > pods.json 2>&1
kubectl get events --sort-by=.lastTimestamp > events.txt 2>&1
kubectl get services,endpoints -o json > services.json 2>&1
for p in $(kubectl get pods -o name -l {selector} 2>/dev/null); do
  for c in $(kubectl get "$p" -o jsonpath='{{.spec.initContainers[*].name}} {{.spec.containers[*].name}}'); do
    kubectl logs "$p" -c "$c" --prefix --timestamps
  done > "logs-${{p#pod/}}.log" 2>&1
done
{before_uninstall}
helm status {shlex.quote(release)} >/dev/null 2>&1 && helm uninstall {shlex.quote(release)} --wait > helm-uninstall.log 2>&1
{after_uninstall}
true
"""


def _kubectl(argv: list[str], env: dict | None) -> str:
    return subprocess.run(["kubectl", *argv], capture_output=True, text=True, env={**os.environ, **(env or {})},
                          timeout=60).stdout


def failed_containers(release: str, *, env: dict | None = None,
                      label: str = RELEASE_LABEL) -> list[tuple[str, str, int | None, str, str]]:
    """``(pod, container, exit code, reason, node and message)`` of the release's containers that exited non-zero or
    sit in a crash loop; a container that never started (``StartError``) carries the runtime's message."""
    try:
        pods = json.loads(_kubectl(["get", "pods", "-o", "json", "-l", f"{label}={release}"], env) or "{}").get("items", [])
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    found = []
    for pod in pods:
        status = pod.get("status", {})
        for container in (*status.get("initContainerStatuses", []), *status.get("containerStatuses", [])):
            state = container.get("state", {})
            last = container.get("lastState", {}).get("terminated") or {}
            ended = state.get("terminated") or last
            waiting = state.get("waiting", {}).get("reason", "")
            if (ended and ended.get("exitCode")) or waiting in ("CrashLoopBackOff", "Error"):
                message = (ended or state.get("waiting", {})).get("message", "")
                found.append((pod["metadata"]["name"], container["name"], ended.get("exitCode"), ended.get("reason") or waiting,
                              pod.get("spec", {}).get("nodeName", "") + (" " + message if message else "")))
    return found


def crash_report(release: str, failed: list[tuple[str, str, int | None, str, str]], *, env: dict | None = None,
                 tag: str = "ovperf", kinds: int = 6, lines: int = 20) -> str:
    """Why the Pods fail: for the first Pod of each kind (its name without the generated suffix and a trailing index,
    with its failure reason) and each failing container, the node, the runtime's message and its last log lines, the
    previous container's when it restarted. Each is a ``[<tag>] --- <pod>/<container>: exit <code> <reason> on …``
    line, then the lines."""
    seen: set[str] = set()
    report = [f"[{tag}] {release}: {len(failed)} failing container(s)"]
    for pod, container, code, reason, where in failed:
        kind = re.sub(r"-\d+$", "", pod.rsplit("-", 1)[0]) + f"/{reason}"
        if kind in seen or len(seen) >= kinds:
            continue
        seen.add(kind)
        report.append(f"[{tag}] --- {pod}/{container}: exit {code} {reason} on {where[:600]}")
        for extra in ([], ["--previous"]):
            try:
                logs = _kubectl(["logs", pod, "-c", container, f"--tail={lines}", *extra], env).strip()
            except (OSError, subprocess.SubprocessError):
                logs = ""
            if logs:
                report.append(logs)
                break
    return "\n".join(report)


def progress_line(release: str, *, env: dict | None = None, quoted: Callable[[str], bool] | None = None,
                  label: str = RELEASE_LABEL) -> str:
    """The release's Pod phases and, for the first Pod ``quoted`` selects by name, its last log line."""
    try:
        rows = _kubectl(["get", "pods", "--no-headers", "-l", f"{label}={release}"], env).splitlines()
        phases: dict[str, int] = {}
        for row in rows:
            fields = row.split()
            if len(fields) > 2:
                phases[fields[2]] = phases.get(fields[2], 0) + 1
        line = "pods " + (", ".join(f"{n} {phase}" for phase, n in sorted(phases.items())) or "none")
        pod = next((row.split()[0] for row in rows if quoted and quoted(row.split()[0])), None) if rows else None
        if pod:
            line += f"; {pod}: {_kubectl(['logs', pod, '--all-containers', '--tail=1'], env).strip()[:160]}"
        return line
    except (OSError, subprocess.SubprocessError) as exc:
        return f"no progress ({exc.__class__.__name__})"


def report_failing(release: str, out, *, env: dict | None = None, tag: str = "ovperf") -> None:
    """After an install that failed by itself: the failing containers and their last lines, printed and in ``out``."""
    crashed = failed_containers(release, env=env)
    if crashed:
        report = crash_report(release, crashed, env=env, tag=tag)
        print(report, flush=True)
        out.write(f"\n[{tag}] helm install failed\n{report}\n".encode())


TIMED_OUT_RC = 124  # ``run_release``'s exit when its time limit passed
CRASHED_RC = 126  # ``run_release``'s exit when it stopped the install because Pods kept failing


def run_release(argv: list[str], stdin: bytes, log: Path, *, release: str, timeout_s: float, cwd=None, env: dict | None = None,
                kubectl_env: dict | None = None, tag: str = "ovperf", limit: str = "its time limit",
                progress_s: float = 300, quoted: Callable[[str], bool] | None = None, crash_looks: int | None = 2,
                checks: tuple = (), done: Callable[[], int | None] | None = None, poll_s: float = 5) -> int:
    """Run an install (``argv`` fed ``stdin``: ``install_script``, or a wait of the caller's for a release installed by
    someone else) into ``log`` until it ends, and return its exit code:

    - after ``timeout_s`` it is stopped (its whole process group) with ``TIMED_OUT_RC``, ``limit`` naming that limit;
    - every ``progress_s`` a progress line is printed (``progress_line``), and once ``crash_looks`` such looks in a row
      found failing containers it is stopped with ``CRASHED_RC`` and their ``crash_report`` (``None``: never);
    - each ``(period_s, check)`` of ``checks`` is called with the open log every ``period_s``; a code it returns stops
      the install with that code (a sample's own watchdog);
    - with ``done``, a script that exits 0 is followed further: ``done()`` is polled until it returns an exit code;
    - an install that failed by itself has its failing containers reported (``report_failing``)."""
    print(f"[{tag}] helm-install", flush=True)
    with log.open("wb") as out:
        process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=out, stderr=subprocess.STDOUT, cwd=cwd, env=env,
                                   start_new_session=True)
        process.stdin.write(stdin)
        process.stdin.close()
        begun = time.time()
        deadline, last_report, looks = begun + timeout_s, begun, 0
        last_check = [0.0] * len(checks)  # Each check looks at the first poll, then every period.

        def stop(code: int) -> int:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            return code

        while True:
            code = process.poll()
            if code is not None and (code or done is None):
                break
            if code == 0 and (finished := done()) is not None:
                code = finished
                break
            time.sleep(poll_s)
            if time.time() > deadline:
                out.write(f"\n[{tag}] helm install stopped after {time.time() - begun:.0f} s ({limit})\n".encode())
                print(f"[{tag}] {release}: stopped after {(time.time() - begun) / 60:.0f} min", flush=True)
                return stop(TIMED_OUT_RC)
            if time.time() - last_report >= progress_s:
                last_report = time.time()
                print(f"[{tag}] {release} {(last_report - begun) / 60:.0f} min: "
                      f"{progress_line(release, env=kubectl_env, quoted=quoted)}", flush=True)
                if crash_looks:
                    crashed = failed_containers(release, env=kubectl_env)
                    looks = looks + 1 if crashed else 0
                    if looks >= crash_looks:
                        report = crash_report(release, crashed, env=kubectl_env, tag=tag)
                        print(report, flush=True)
                        out.write(f"\n[{tag}] pods are failing; stopping helm install\n{report}\n".encode())
                        return stop(CRASHED_RC)
            for index, (period, check) in enumerate(checks):
                if time.time() - last_check[index] > period:
                    last_check[index] = time.time()
                    found = check(out)
                    if found is not None:
                        return stop(found)
        if code:
            report_failing(release, out, env=kubectl_env, tag=tag)
        return code


def release_pods(release: str, components: Callable[[dict], dict[str, str]], *, env: dict | None = None,
                 label: str = RELEASE_LABEL) -> list[Pod]:
    """The release's running Pods that ``components`` (the listing, ``kubectl get pods -o json``, to ``{pod name:
    component}``: the recipe's knowledge of its release) names, as ``pods_from`` reads them: ``PodWatch``'s listing."""
    done = subprocess.run(["kubectl", "get", "pods", "-l", f"{label}={release}", "-o", "json"], capture_output=True,
                          text=True, timeout=60, env={**os.environ, **(env or {})})
    if done.returncode:
        raise OSError(done.stderr.strip()[-300:] or "kubectl get pods failed")
    document = json.loads(done.stdout)
    mapped = components(document)
    return pods_from(document, lambda item: mapped.get(item["metadata"]["name"]))


@contextlib.contextmanager
def observe_release(attempt: Callable[[], PodAttempt], list_pods: Callable[[], list[Pod]], evidence: Path, *,
                    reference: str, tag: str = "ovperf", flows: bool | None = None):
    """Observe a release's Pods while the block installs and runs it (or, observe-only, while someone else's runs):
    ``attempt()`` makes the ``PodAttempt``, whose clock is tracked against ``reference`` from before its TCP samplers
    start (``start_tcp``) to after the block, while a ``PodWatch`` over ``list_pods`` observes each Pod and container as
    it starts. What it measured is written to ``evidence`` (``output``, ``telemetry``, ``tcp_owners``, ``tcp_relays``,
    ``pods``, ``reference``, ``start_s``/``end_s`` on the reference's monotonic clock, ``problem``,
    ``watch_problem``, and per host ``flows``, the eBPF flow tracer's collected file or ``None``, ``flow_problem``, why
    it did not run, and ``unreadable_roots``, the Pod listings that could not read some processes):
    ``reduce_pod_network``, ``reduce_pod_resources``, ``pod_observation`` and ``ovperf.multinode.tcp.record_tcp`` read
    it back. ``flows`` is ``PodAttempt.start_tcp``'s. Measurement never fails the block: a session that cannot start,
    or fails, is a line saying so."""
    try:
        session = attempt()
        session.__enter__()
    except Exception as exc:  # noqa: BLE001 - measurement is evidence, never the run's outcome
        print(f"[{tag}] the Pods' traffic is not measured: {exc}", flush=True)
        yield
        return
    problem, start = None, None
    try:
        session.clock_edge("start", reference)
        session.start_tcp(flows=flows)
        start = time.monotonic()
    except Exception as exc:  # noqa: BLE001
        problem = f"the samplers did not start: {exc}"
    try:
        if problem is None:
            with PodWatch(session, list_pods) as watch:
                yield
            problem = watch.error and f"the Pod watch stopped: {watch.error}"
        else:
            yield
    finally:
        end = time.monotonic()
        try:
            if start is not None:
                session.clock_edge("end", reference)
        except Exception as exc:  # noqa: BLE001
            problem = problem or f"the clock's end edge failed: {exc}"
        try:
            session.__exit__(None, None, None)
        except Exception as exc:  # noqa: BLE001
            problem = problem or f"the session did not close cleanly: {exc}"
        watch_problem = getattr(session, "watch_problem", None)
        evidence.write_text(json.dumps({
            "output": str(session.output), "telemetry": session.telemetry, "tcp_owners": session.tcp_owners,
            "tcp_relays": session.tcp_relays, "pods": session.pods, "reference": reference, "start_s": start,
            "end_s": end, "problem": problem, "watch_problem": watch_problem,
            "unobserved_problem": getattr(session, "unobserved_problem", None),
            "flows": getattr(session, "flow_paths", None) or {}, "flow_problem": getattr(session, "flow_problems", None) or {},
            "unreadable_roots": getattr(session, "unreadable_roots", None) or {}}, indent=2, default=str))
        if problem:
            print(f"[{tag}] the Pods' traffic: {problem}", flush=True)
        if watch_problem:
            print(f"[{tag}] the containers' CPU and RAM: {watch_problem}", flush=True)
