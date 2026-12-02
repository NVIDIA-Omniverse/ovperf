# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared multi-host attempt: preflight, claims, staging, clocks and report registration.

Recipes declare roles and keep only what is specific to their sample: launches,
readiness and what a measured step is.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import logging
import shlex
from importlib import resources as package_resources
from pathlib import Path
import tarfile
import tempfile
import threading

from ovperf.multinode.coordination import (Cancelled, DeadlineExceeded, Deadlines, Host, Measure, PreflightFailure, Process,
                                           RuntimeFailure, RunSession)
from ovperf.remote import _probe_remote_hardware_fingerprint

from . import images
from .config import ConfigError, file_digest
from .channels import channel_edges
from .connections import merge_connections, record_links, record_traffic_sources
from .series import split_series
from .spans import span_spec
from .tcp import record_tcp, tcp_edges

_JSON_MIME = "application/json"
TCP_OWNERS_FILE = "tcp-owners.json"  # The owners a following TCP sampler reads (``observe_tcp``), in the node root.
# Where a sampler with its eBPF flow tracer writes the flows (``observe_tcp``), in the node root; ``export/`` is
# collected as ``artifacts/``, so the run keeps it as ``<host>/artifacts/flows/flows.jsonl``.
FLOWS_FILE = "export/flows/flows.jsonl"
COLLECTED_FLOWS_FILE = "artifacts/flows/flows.jsonl"
FLOWS_OFF = "the eBPF flow tracer was turned off (Measure(flows=False))"  # A choice, not a problem: never a warning.

# Run on a host with its Python: the agent's uid, and whether it may run commands as root without a password
# (``sudo -n``), as {"uid", "problem"}: ``problem`` is null when it may, else why not, in words a run's warning can
# quote. The flow tracer needs root, and the TCP sampler under it keeps counting the agent's own sockets by this uid.
SUDO_PROBE = r"""
import json, os, subprocess
try:
    done = subprocess.run(["sudo", "-n", "true"], capture_output=True, text=True, timeout=20)
    said = (done.stderr or "").strip().splitlines()
    problem = None if done.returncode == 0 else "no passwordless sudo" + (f" ({said[-1]})" if said else "")
except FileNotFoundError:
    problem = "sudo is not installed"
except subprocess.TimeoutExpired:
    problem = "sudo -n did not answer within 20 s"
print(json.dumps({"uid": os.getuid(), "problem": problem}))
"""

logger = logging.getLogger(__name__)



def _opted(attempt, name: str) -> bool:
    """Whether the run's ``Measure`` asks for an opt-in measurement (``node_cpu``, ``mig``)."""
    return bool(getattr(attempt, "measure", None) and getattr(attempt.measure, name, False))

class MultiNodeAttempt(RunSession):
    """One attempt over prepared hosts; ``roles`` maps names to ``ovperf.multinode.config.Role``."""

    _traffic_lock = threading.Lock()  # Containers may be watched from several threads; their owners file is one.

    def __init__(self, nodes: dict, roles: dict, output: Path, *, deadlines, measure):
        unresolved = sorted(name for name, role in roles.items() if not isinstance(role.image, str))
        if unresolved:
            # run_repetitions resolves and provisions images first; attempts never pull.
            raise ConfigError("Attempt roles need prepared images: " + ", ".join(unresolved))
        self.nodes, self.roles = nodes, roles
        self.hardware, self.devices, self.images, self.cpu_capacity = {}, {}, {}, {}
        self.telemetry = {"acknowledgements": {}}
        self.staging = {}
        # Per-connection TCP sampling (``observe_tcp``): host -> owner -> root processes, and the relays.
        self.tcp_owners: dict[str, dict[str, list]] = {}
        self.tcp_relays: list[dict] = []
        self.tcp_owners_files: dict[str, str] = {}  # host -> the owners file of a sampler started with ``follow``.
        # What each host's sampler was started with (``observe_tcp``): the flows file its eBPF tracer writes (collected,
        # relative to the host's directory) or ``None``, and why the tracer was not asked for when it was not.
        self.flow_paths: dict[str, str | None] = {}
        self.flow_problems: dict[str, str] = {}
        self._sudo_probes: dict[str, tuple[int | None, str | None]] = {}  # host -> (uid, problem), probed once.
        # ``Measure(traffic=True)``: the hosts whose sampler the session started by itself (``observe_traffic``), the
        # hosts it could not start one on and why, and the reference clock of the measured window (``clock_edge``).
        self.traffic_hosts: list[str] = []
        self.traffic_problems: dict[str, str] = {}
        self.clock_reference: str | None = None
        self.tcp_pairs: list[dict] | None = None  # Set by ``ovperf.multinode.tcp.record_tcp``.
        self.channels: dict | None = None  # Set by ``ovperf.multinode.channels.record_channels``.
        self.traffic_artifact: str | None = None  # The traffic over time, when ``record_tcp`` had the window's steps.
        super().__init__(tuple(Host(name, node.make_transport(), node.work_root) for name, node in nodes.items()),
                         output, deadlines=deadlines, measure=measure)

    def probe_cpu_capacity(self, agent) -> dict | None:
        """The host's CPU capacity (``ovperf.multinode.cpu_capacity``: a pod's quota, not the machine), read-only;
        ``None`` when the probe fails, which never fails preflight."""
        source = package_resources.files("ovperf.multinode").joinpath("cpu_capacity.py").read_text()
        try:
            found = json.loads(agent.command([agent.python, "-I", "-"], input_text=source, timeout=self.remaining()).stdout)
        except Exception:  # noqa: BLE001 - optional evidence
            return None
        return found if isinstance(found, dict) and found.get("capacity_cores") else None

    def run_workload(self):
        """Recipe hook, required by ``run_repetitions``: start the components, wait for their readiness and run the
        measured work, inside the attempt (``run_repetitions`` calls it as ``with attempt: attempt.run_workload()``)."""
        raise NotImplementedError(f"{type(self).__name__} must define run_workload()")

    def topology(self) -> dict:
        """Recipe hook, required by ``run_repetitions``: this setup's descriptor, written as ``benchmark-setup.json``'s
        ``topology`` and identical in every repetition. It holds ``sample`` and ``setup`` (each with its ``key``),
        ``mode``, ``diagnostic`` (each timeline records the same flag), ``hosts`` (``topology_hosts``) and
        ``components``, and optionally ``connections``, ``measurement``, ``workload``, ``evidence`` and ``waits``,
        which ``ovperf.multinode.summary`` and ``ovperf.multinode.verify`` read."""
        raise NotImplementedError(f"{type(self).__name__} must define topology()")

    def check_image(self, name: str, image: dict):
        """Recipe hook: reject a prepared image its launch cannot use."""

    def preflight(self):
        super().preflight()
        for alias, prepared in self.prepared.items():
            prepared.docker()
            self.devices[alias] = prepared.devices(required=any(r.node == alias and r.gpu for r in self.roles.values()))
            agent = self.agents[alias]
            # The probe hands its runner ``[python, "-"]``: run that Python isolated (``-I``), as every Python the
            # package starts, so a module planted in the working folder (a ``json.py``) is never imported.
            self.hardware[alias] = _probe_remote_hardware_fingerprint(None, None,
                run=lambda argv, text, a=agent: a.command([argv[0], "-I", *argv[1:]], input_text=text, timeout=self.remaining()),
                devices=self.devices[alias], python=agent.python)
            if not self.hardware[alias]:
                raise PreflightFailure(f"{alias}: participant hardware unavailable")
            if _opted(self, "node_cpu"):
                self.cpu_capacity[alias] = self.probe_cpu_capacity(agent)
        for name, role in self.roles.items():
            prepared = self.prepared[role.node]
            self.images[name] = prepared.image(role.image)
            self.check_image(name, self.images[name])
            if role.gpu:
                prepared.gpu(role.gpu)
            if role.endpoint:
                prepared.endpoints([(role.endpoint.host, role.endpoint.port)])

    def resource_claims(self):
        claims = {alias: ["host:isolated"] for alias in self.agents}
        for role in self.roles.values():
            if role.gpu:
                claims[role.node].append("gpu:" + self.prepared[role.node].gpu(role.gpu)["uuid"])
            if role.endpoint:
                claims[role.node].append("endpoint:" + role.endpoint.address)
        return claims

    def stage(self, files: dict[str, dict[str, Path]], digests: dict[str, str]):
        """Materialize ``files`` (host -> input name -> local path) under each host's ``inputs/``."""
        for alias, wanted in files.items():
            agent = self.agents[alias]
            want = {name: digests[name] for name in wanted}
            # The node's supervisor keeps a content-addressed cache shared by attempts and
            # verifies every cached file before use; only missing content is uploaded.
            missing = set(agent.request({"operation": "input_cache", "phase": "check", "want": want})["missing"])
            uploaded = 0
            if missing:
                # Built outside the report directory, whose whole tree is uploaded as
                # artifacts: private sample inputs must not ship with a failed attempt.
                with tempfile.TemporaryDirectory(prefix="ovperf-inputs-") as scratch:
                    archive = Path(scratch) / f"inputs-{alias}.tar.gz"
                    with tarfile.open(archive, "w:gz", compresslevel=1) as bundle:
                        for digest in sorted(missing):
                            path = next(wanted[name] for name, d in want.items() if d == digest)
                            if file_digest(path) != digest:
                                raise ConfigError("Input changed during staging")
                            bundle.add(path, arcname=digest.split(":", 1)[1], recursive=False)
                            uploaded += path.stat().st_size
                    agent.put(archive, "inputs.tar.gz")
                agent.request({"operation": "input_cache", "phase": "insert", "incoming": "inputs.tar.gz"})
            agent.request({"operation": "input_cache", "phase": "materialize", "want": want, "destination": "inputs"})
            self.staging[alias] = {"files": len(want), "uploaded_files": len(missing), "uploaded_bytes": uploaded}

    def address(self, alias: str) -> str:
        node = self.nodes[alias]
        return node.host if node.transport == "ssh" else "127.0.0.1"

    def clock_preflight(self, reference: str, *, loose_rtt_s: float = .005):
        """One exchange before any work: each host's reachability and fastest round trip.

        Hosts beyond ``loose_rtt_s`` stay usable but are flagged (a timeline warning):
        their spans can only be placed to about half that round trip.
        """
        markers = self.clock_markers(reference, {a: self.address(a) for a in self.agents})
        check = {}
        for alias, marker in markers.items():
            rtt = marker["controller_received_s"] - marker["controller_sent_s"]
            check[alias] = {"round_trip_ms": rtt * 1e3, "loose": alias != reference and rtt > loose_rtt_s}
        self.telemetry["clock_preflight"] = {"method": self.clock_method, "hosts": check}

    def observe_tcp(self, host: str, owners: dict[str, list], relays: list[dict] | None = None, *, channels: bool = True,
                    group: str | None = None, follow: bool = False, namespaces: bool = False, flows: bool | None = None):
        """Sample the per-connection TCP byte counters of ``owners``' process trees on ``host`` for the rest of the
        attempt (``ovperf.multinode.tcp``). ``owners`` maps each component (or ``relay:<component>``, a process
        forwarding that component's connections, such as an SSH tunnel's client) to its root processes, each a pid
        or ``[pid, start ticks]``; ``relays`` describe the relays (``ovperf.multinode.tcp.reduce_tcp``). With
        ``channels`` the same sampler lists the channels TCP cannot count (``ovperf.multinode.channels``). Samples
        go to ``export/tcp/tcp.jsonl``, collected as ``<host>/artifacts/tcp/tcp.jsonl``. Its period is ``measure``'s, or the default ``Measure``'s.
        Start one sampler per host per attempt; to add owners later, start with ``follow=True`` and use
        ``add_tcp_owners`` instead of calling ``observe_tcp`` again.

        It returns once the sampler has written its first read: a window that opens after this call has a read at or
        before its start by construction, and one that closes before the sampler is stopped (or, without
        ``follow``, before its owners have exited) has the final read the sampler takes then after its end. With
        ``follow`` the owners may be added later (``add_tcp_owners``; ``owners`` may be empty): start the sampler
        before the workload, so that its window opens after this call even when its components are known only once
        they run. Their connections are counted from the read that first saw them, whenever they are attributed.

        The sampler reads each owned process's descriptors, which the kernel allows only to a process of the same user
        and group: ``group`` runs it with that group (``sg <group>``) when the owners run with one other than the
        agent's, as a workload started under ``sg docker`` does.

        With ``namespaces`` the owners run in network namespaces of their own (Kubernetes Pods, containers the session
        did not start): the sampler reads each owner's namespace and every user's sockets in it, which needs root, so
        it runs under ``sudo -n`` (passwordless sudo on the host) and gives its output back to the agent's user.

        With ``flows`` (``None``: the run's ``Measure.flows``, off by default) the same sampler also runs the eBPF flow
        tracer: every TCP and UDP connection of the host, short-lived ones too, counted by the cgroup of its socket, in
        ``export/flows/flows.jsonl`` (collected as ``<host>/artifacts/flows/flows.jsonl``). The tracer needs root, so
        the sampler runs under ``sudo -n``, where root reads every process's descriptors and a ``group`` is not needed;
        ``--uid`` keeps it counting the agent's own sockets, not root's. One probe per host asks whether ``sudo -n``
        is allowed; when it is not, the sampler starts exactly as it would without ``flows`` (TCP only, sock_diag) and
        the reason is kept on ``flow_problems`` and in the attempt's host evidence (``traffic_sampler``), a warning and
        never a failure. A tracer that cannot load on the host says why in the flows file itself
        (``ovperf.multinode.tcp.record_tcp`` reads it)."""
        if namespaces and group is not None:
            raise ValueError("namespaces runs the sampler as root; a group does not apply")
        if (host, "tcp-sampler") in self.processes:
            raise ValueError("Process already launched in this attempt")
        agent = self.agents[host]
        roots = self._tcp_roots(host, owners)
        measure = self.measure or Measure()
        flows = getattr(measure, "flows", Measure.flows) if flows is None else flows
        uid, flow_problem = None, None
        if not flows:
            flow_problem = FLOWS_OFF
        elif not namespaces:  # Namespace mode runs as root already, which needs sudo whatever the tracer does.
            uid, flow_problem = self._sudo_probe(host)
            if flow_problem:
                logger.warning("%s: the eBPF flow tracer is unavailable (%s); its links are measured by the TCP sampler, "
                               "TCP only: UDP is not measured", host, flow_problem)
        traced = flows and flow_problem is None
        agent.command(["mkdir", "-p", f"{agent.root}/export/tcp", *((f"{agent.root}/export/flows",) if traced else ())])
        argv = (agent.python, "-I", agent.script, "tcp", f"{agent.root}/export/tcp/tcp.jsonl", "--owners", json.dumps(roots),
                "--period", str(measure.tcp_period_s), "--run-s", str(self.deadlines.run_s), *(("--channels",) if channels else ()),
                *(("--owner-namespaces",) if namespaces else ()))
        if traced:
            # In namespace mode the sampler counts every user's sockets of each owner's namespace: no uid applies.
            argv += ("--flows", f"{agent.root}/{FLOWS_FILE}", *(() if namespaces else ("--uid", str(uid))))
        if follow:
            path = f"{agent.root}/{TCP_OWNERS_FILE}"
            self._write_tcp_owners(host, path, roots)
            argv += ("--owners-file", path)
            self.tcp_owners_files = {**(getattr(self, "tcp_owners_files", None) or {}), host: path}
        if namespaces or traced:  # sudo relays the supervisor's stop signal to the sampler.
            argv = ("sudo", "-n", *argv)
        elif group is not None:  # exec: the supervisor's process is the sampler itself, which a stop signals.
            argv = ("sg", group, "-c", "exec " + shlex.join(argv))
        self._record_sampler(host, flows=COLLECTED_FLOWS_FILE if traced else None, flow_problem=flow_problem,
                             channels=channels, root=bool(namespaces or traced))
        self.start(host, "tcp-sampler", Process(argv))
        self.tcp_owners[host] = roots
        self.tcp_relays += list(relays or [])
        self.wait_tcp_read(host)

    def _sudo_probe(self, host: str) -> tuple[int | None, str | None]:
        """The agent's uid on ``host`` and why ``sudo -n`` is not allowed there (``None`` when it is), probed once per
        host (``SUDO_PROBE``). A probe that fails is a reason too: the tracer is a measurement, never the run's
        outcome, so only the attempt's own cancellation or deadline propagates."""
        probes = getattr(self, "_sudo_probes", None)
        if probes is None:
            probes = self._sudo_probes = {}
        if host not in probes:
            agent = self.agents[host]
            try:
                found = json.loads(agent.command([agent.python, "-I", "-c", SUDO_PROBE]).stdout)
                probes[host] = (int(found["uid"]), found.get("problem") or None)
            except (Cancelled, DeadlineExceeded):
                raise
            except Exception as exc:  # noqa: BLE001 - see the docstring
                probes[host] = (None, f"the sudo probe failed: {exc}")
        return probes[host]

    def _record_sampler(self, host: str, *, flows: str | None, flow_problem: str | None, channels: bool, root: bool):
        """Keep what ``host``'s sampler was started with, on the attempt and in its host evidence (``attempt.json``),
        where the run's traffic sources are read from: whether the eBPF tracer was asked for (``flows``, the collected
        file) and why not (``flow_problem``), whether shared memory channels are listed, and whether it runs as root."""
        self.flow_paths = {**(getattr(self, "flow_paths", None) or {}), host: flows}
        problems = {**(getattr(self, "flow_problems", None) or {})}
        problems.pop(host, None)
        self.flow_problems = {**problems, **({host: flow_problem} if flow_problem else {})}
        result = getattr(self, "result", None)
        if result is not None:
            result.hosts.setdefault(host, {})["traffic_sampler"] = {"flows": flows, "flow_problem": flow_problem,
                                                                   "channels": channels, "root": root}

    def add_tcp_owners(self, host: str, owners: dict[str, list]):
        """Add owners (as ``observe_tcp`` takes them) to ``host``'s sampler, started with ``follow``. It attributes
        their connections from its next read, each counted from the read that first saw it."""
        path = (getattr(self, "tcp_owners_files", None) or {}).get(host)
        if path is None:
            raise ValueError(f"{host}: the TCP sampler was not started with follow")
        roots = {owner: [list(p) for p in processes] for owner, processes in self.tcp_owners[host].items()}
        for owner, processes in self._tcp_roots(host, owners).items():
            roots.setdefault(owner, [])
            roots[owner] += [p for p in processes if p not in roots[owner]]
        self._write_tcp_owners(host, path, roots)
        self.tcp_owners[host] = roots

    def _tcp_roots(self, host: str, owners: dict[str, list]) -> dict[str, list]:
        """Each owner's roots as the sampler takes them, ``[pid, start ticks]``, plus a root's identity when it has
        one (a Kubernetes container id, ``observe_pods``): the node keeps it apart from the owners and places an
        owner whose root it cannot verify by it, in the flow tracer's cgroup attribution."""
        return {owner: [[int(p[0]), str(p[1]), *(p[2:3] if len(p) > 2 and isinstance(p[2], str) and p[2] else ())]
                        if isinstance(p, (list, tuple)) else [int(p), self.process_ticks(host, p)]
                        for p in processes] for owner, processes in owners.items()}

    def _write_tcp_owners(self, host: str, path: str, roots: dict[str, list]):
        """Replace the sampler's owners file whole (renamed into place): it never reads a partial one."""
        self.agents[host].command(["sh", "-c", 'cat > "$1.part" && mv -f -- "$1.part" "$1"', "sh", path],
                                  input_text=json.dumps(roots))

    def wait_tcp_read(self, host: str):
        """Wait for ``host``'s sampler to write its first read (``readiness_s``); a sampler that exits first fails."""
        agent = self.agents[host]

        def read():
            # Exit first: the sampler can write its read between a file read and a later status query.
            exited = self.process_status(host, "tcp-sampler")["returncode"] is not None
            if '"start_ns"' in agent.read("export/tcp/tcp.jsonl", optional=True, timeout=self.remaining()):
                return True
            if exited:
                raise RuntimeFailure(f"{host}/tcp-sampler exited before its first read")
            return None
        self.wait(read)

    def observe_components(self, *, channels: bool = True):
        """``observe_tcp`` on every host for the containers the session started and watched (``RunSession.container_roots``),
        each owning its init process's tree. Call it once every measured container has started."""
        for host, roots in self.container_roots.items():
            self.observe_tcp(host, {name: [root] for name, root in roots.items()}, channels=channels)

    def observe_traffic(self):
        """``Measure(traffic=True)``, on by default: ``observe_components`` without the recipe asking, with the shared
        memory channels, on every host whose watched containers no sampler covers yet. A recipe that started its own
        (``observe_tcp``, ``observe_components``) keeps it: that host is skipped, never sampled twice. It runs once,
        from the measured window's ``clock_edge("start")``, after readiness and before the window opens, so the
        window has a read at or before its start (``observe_tcp``). A host where the sampler cannot start is a warning
        (``traffic_problems``, and ``traffic_sampler`` in its host evidence), never a failure; only the attempt's own
        cancellation or deadline propagates. ``run_repetitions`` reduces what it sampled (``record_traffic``).

        Each sampler follows its owners (``follow``), and a container watched after this edge (a recipe that launches
        its main container once the window's clock runs) joins the run's traffic as it starts
        (``container_watched``): an owner of its host's sampler, or the first owner of a new one."""
        measure = getattr(self, "measure", None)
        if measure is None or not getattr(measure, "traffic", False) or getattr(self, "_traffic_observed", False):
            return
        self._traffic_observed = True
        self.traffic_hosts = list(getattr(self, "traffic_hosts", None) or [])
        self.traffic_problems = dict(getattr(self, "traffic_problems", None) or {})
        for host, roots in sorted((getattr(self, "container_roots", None) or {}).items()):
            if not roots or (host, "tcp-sampler") in self.processes:
                continue
            self._sample_traffic(host, roots)

    def _sample_traffic(self, host: str, roots: dict[str, list]) -> None:
        """Start ``host``'s following sampler for ``roots`` (owner -> root); a sampler that cannot start is a warning
        (``traffic_problems`` and the host's evidence), never the run's failure."""
        try:
            self.observe_tcp(host, {name: [root] for name, root in roots.items()}, channels=True, follow=True)
        except (Cancelled, DeadlineExceeded):
            raise
        except Exception as exc:  # noqa: BLE001 - traffic is evidence, never the run's outcome
            self._traffic_problem(host, f"the traffic sampler did not start: {exc}")
        else:
            self.traffic_hosts.append(host)

    def _traffic_problem(self, host: str, problem: str) -> None:
        self.traffic_problems[host] = problem
        logger.warning("%s: its containers' traffic is not measured: %s", host, problem)
        result = getattr(self, "result", None)
        if result is not None:
            result.hosts.setdefault(host, {}).setdefault("traffic_sampler", {})["problem"] = problem

    def container_watched(self, host: str, name: str, root: list) -> None:
        """A measured container started after the run's traffic sampling began (``observe_traffic``) joins it: an
        owner of its host's sampler from that sampler's next read, or, on a host the session samples nothing yet,
        the first owner of a new sampler. A host whose sampler the recipe started itself is left to the recipe. A
        container that cannot be added is a warning, never a failure."""
        if not getattr(self, "_traffic_observed", False):
            return  # Before the start edge: ``observe_traffic`` takes every container watched so far.
        with self._traffic_lock:
            if host in self.traffic_hosts:
                try:
                    self.add_tcp_owners(host, {name: [root]})
                except (Cancelled, DeadlineExceeded):
                    raise
                except Exception as exc:  # noqa: BLE001 - traffic is evidence, never the run's outcome
                    self._traffic_problem(host, f"{name} was not added to the traffic sampler: {exc}")
            elif (host, "tcp-sampler") not in self.processes:
                self._sample_traffic(host, {name: root})

    def process_ticks(self, host: str, pid) -> str:
        """A process's start time (clock ticks since boot), which tells it apart from a later one with its pid."""
        return self.agents[host].command(["cat", f"/proc/{pid}/stat"]).stdout.rsplit(")", 1)[1].split()[19]

    def clock_edge(self, edge: str, reference: str):
        """Start (``start``) or stop (``end``) drift tracking against ``reference`` over the measured run.

        Hosts sharing a kernel (``kernels``) read one clock: the evidence keeps their identities, and their
        alignment is exact (``ovperf.multinode.measurements.clock_model``). The start edge first starts the run's
        traffic sampling when the recipe did not (``observe_traffic``), and keeps ``reference`` as the clock the
        window is read on (``clock_reference``)."""
        if edge == "start":
            # The run's traffic, unless the recipe samples it itself (``Measure(traffic=True)``): before the window.
            self.clock_reference = reference
            self.observe_traffic()
            if getattr(self, "kernels", None):
                self.telemetry["kernels"] = dict(self.kernels)
            self.telemetry["acknowledgements"]["start"] = self.clock_track_start(reference, {a: self.address(a) for a in self.agents})
        else:
            samples = self.clock_track_stop()
            self.telemetry["acknowledgements"]["end"] = samples[-1]
            if self.clock_end_missing:  # The model widens its bound to the window end; say why here.
                self.telemetry["clock_end"] = ("final exchange failed; the end edge is the last periodic sample, "
                                               "or a controller acknowledgement if the stop reply was lost")
            self.telemetry["clock_samples"] = samples
        self.telemetry.setdefault("clock_method", {})[edge] = self.clock_method

    def topology_hosts(self, prefix: str, instrumented: bool) -> list[dict]:
        """Each host: the machine's CPU model, ``logical_cores`` and RAM. With ``Measure(node_cpu=True)``, also
        ``cpu_capacity_cores`` and its ``cpu_capacity_basis`` (and ``cpu_capacity_cgroup``) when preflight read them:
        what the host's tenants can use, a pod's CPU quota rather than the machine's cores; with a GPU observer,
        ``metrics.cpu_ratio``, the node's CPU over that capacity; ``node``, the machine (kernel) the host runs on, and
        ``colocated_with`` the other hosts on it (pods of one node): they share its CPUs, GPUs and clock."""
        hosts = []
        node_cpu = _opted(self, "node_cpu")
        capacities = (getattr(self, "cpu_capacity", {}) or {}) if node_cpu else {}
        kernels = (getattr(self, "kernels", {}) or {}) if node_cpu else {}
        colocated = self.colocated() if kernels else {}
        for alias, hardware in self.hardware.items():
            details = hardware.get("details", {})
            host = {"id": alias, "label": alias, "cpu_model": details.get("cpu", {}).get("model_name"),
                    "logical_cores": details.get("cpu", {}).get("logical_count"),
                    "physical_cores": details.get("cpu", {}).get("physical_count"),
                    **_capacity_fields(capacities.get(alias) or {}),
                    "ram_bytes": details.get("memory", {}).get("total_bytes"),
                    "gpus": [gpu for d in self.devices[alias] for gpu in self.topology_gpus(prefix, alias, d, instrumented)]}
            host.update(_node_fields(alias, kernels, colocated))
            if node_cpu and instrumented and self.devices[alias]:  # The host's GPU observer samples the node's CPU.
                host["metrics"] = {"cpu_ratio": f"{prefix}.rep{{rep}}.node.{alias}.cpu"}
            hosts.append(host)
        return hosts

    # Why a MIG slice's utilization has no series: what the dashboard says instead of "Not measured".
    MIG_UNMEASURED = {"utilization_ratio": "utilization not available per MIG slice"}

    def topology_gpus(self, prefix: str, alias: str, device: dict, instrumented: bool) -> list[dict]:
        """A physical GPU's topology entries: the GPU, or with ``Measure(mig=True)`` each of its MIG slices (``mig``:
        parent, profile, index), marked ``used`` when the recipe recorded which GPUs its workload ran on (``used_gpus``). A slice's sensors
        (temperature, clock) are its physical GPU's, its used memory its own; utilization is ``unmeasured`` with the
        reason."""
        used = getattr(self, "used_gpus", None)
        sensors = lambda keys: ({"metrics": {field: f"{prefix}.rep{{rep}}.device.{alias}.{device['uuid']}.{key}"
                                             for field, key in keys}} if instrumented else {})
        mib = lambda value: value * 1024**2 if value is not None else None
        if not (device.get("mig") and _opted(self, "mig")):
            return [{"id": device["uuid"], "name": device["name"], "driver": device.get("driver"),
                     "memory_bytes": mib(device["memory_total_mib"]),
                     **({"used": device["uuid"] in used.get(alias, ())} if used is not None else {}),
                     **sensors((("utilization_ratio", "active"), ("memory_bytes", "vram"),
                                ("temperature_c", "temperature"), ("clock_mhz", "clock")))}]
        return [{"id": mig["uuid"], "name": f"{device['name']} · MIG {mig['profile']}", "driver": device.get("driver"),
                 "memory_bytes": mib(mig["memory_total_mib"]),
                 "mig": {"parent": device["uuid"], "profile": mig["profile"], "index": mig["index"]},
                 **({"used": mig["uuid"] in used.get(alias, ())} if used is not None else {}),
                 "unmeasured": self.MIG_UNMEASURED,
                 **({"metrics": {**sensors((("temperature_c", "temperature"), ("clock_mhz", "clock")))["metrics"],
                                 "memory_bytes": f"{prefix}.rep{{rep}}.device.{alias}.{mig['uuid']}.vram"}} if instrumented else {})}
                for mig in device["mig"]]

    def gpu_ids(self, alias: str) -> list[str]:
        """The topology ids of a host's GPUs: each physical GPU, or with ``Measure(mig=True)`` its MIG slices."""
        mig = _opted(self, "mig")
        return [slice_["uuid"] for d in self.devices[alias] for slice_ in (mig and d.get("mig")) or [{"uuid": d["uuid"]}]]

    def watcher_sources(self) -> list[str]:
        """Collector watcher source versions built for this attempt; part of its environment."""
        return sorted({h["measurement"]["watcher_source"] for h in self.result.hosts.values() if "measurement" in h})

    def artifact_name(self, prefix: str, repetition: int, item: dict) -> str:
        return f"{prefix}-{repetition}-{item['name']}"

    def record_evidence(self, recorder, prefix: str, repetition: int):
        """Recipe hook: register recipe-owned evidence, whatever the outcome."""


def _capacity_fields(capacity: dict) -> dict:
    """A host's CPU capacity and memory limit as preflight read them, each only when known."""
    fields = {}
    if capacity.get("capacity_cores"):
        fields.update({"cpu_capacity_cores": capacity["capacity_cores"], "cpu_capacity_basis": capacity.get("basis"),
                       "cpu_capacity_cgroup": capacity.get("cgroup")})
    if capacity.get("memory_limit_bytes"):  # A pod's memory limit, which its runtime enforces by killing it.
        fields.update({"memory_limit_bytes": capacity["memory_limit_bytes"], "memory_limit_cgroup": capacity.get("memory_cgroup")})
    return fields


def _node_fields(alias: str, kernels: dict, colocated: dict) -> dict:
    """The machine the host runs on (its kernel), and the other hosts on it."""
    if alias not in kernels:
        return {}
    fields = {"node": hashlib.sha256(kernels[alias].encode()).hexdigest()[:12]}
    if colocated.get(alias):
        fields["colocated_with"] = colocated[alias]
    return fields


def register_evidence(recorder, attempt: MultiNodeAttempt, prefix: str, repetition: int):
    if not attempt.output.exists():
        return
    recorder.record_artifact(f"{prefix}-attempt-{repetition}", path=attempt.output / "attempt.json", mime_type=_JSON_MIME)
    if (attempt.output / "telemetry.json").is_file():
        recorder.record_artifact(f"{prefix}-clock-evidence-{repetition}", path=attempt.output / "telemetry.json",
                                 mime_type=_JSON_MIME)
    for item in attempt.result.artifacts:
        recorder.record_artifact(attempt.artifact_name(prefix, repetition, item), path=attempt.output / item["path"])
    attempt.record_evidence(recorder, prefix, repetition)


def timeline_artifact(recorder, prefix: str, repetition: int) -> str:
    return (recorder.artifact_dir / f"{prefix}-timeline-{repetition}.json").relative_to(recorder.report_dir).as_posix()


def record_timeline(recorder, prefix: str, repetition: int, descriptor: dict, telemetry: dict, duration_s: float,
                    warnings: list[str], *, spans: dict | None = None, large_runs: bool = False):
    """``spans`` adds clock-aligned span lanes. With ``large_runs`` (opt-in, for readers of series chunks), series
    too long for one timeline keep an inline overview and move their full points to chunk artifacts
    (``ovperf.multinode.series``); without it every point stays inline, as before. The measured window
    (``telemetry["window"]``'s ``start_s``/``end_s``, on the clock the start edge named) is kept beside the steps, so
    the session's own traffic is reduced over it when the recipe kept it nowhere else (``record_traffic``)."""
    hosts, chunks, documents = split_series(telemetry["hosts"], duration_s) if large_runs else (telemetry["hosts"], None, [])
    for number, (entry, document) in enumerate(zip(chunks or [], documents), start=1):
        name = f"{prefix}-series-{repetition}-{number}"
        recorder.record_artifact(name, filename=f"{name}.json", content=json.dumps(document, allow_nan=False),
                                 mime_type=_JSON_MIME)
        entry["artifact"] = (recorder.artifact_dir / f"{name}.json").relative_to(recorder.report_dir).as_posix()
    recorder.record_artifact(f"{prefix}-timeline-{repetition}", filename=f"{prefix}-timeline-{repetition}.json",
        mime_type=_JSON_MIME,
        content=json.dumps({"schema_version": 1, "repetition": repetition, "sample_key": descriptor["sample"]["key"],
            "setup_key": descriptor["setup"]["key"], "mode": descriptor["mode"],
            # The setup's own flag: verify and the dashboard reject a timeline whose flag differs from its setup's.
            "diagnostic": descriptor.get("diagnostic", False),
            "duration_s": duration_s, "steps": telemetry["steps"], "hosts": hosts, "warnings": warnings,
            **({"window": _window_edges(telemetry.get("window"))} if _window_edges(telemetry.get("window")) else {}),
            **({"series_chunks": chunks} if chunks else {}), **({"spans": spans} if spans else {})},
            allow_nan=False))


def _window_edges(window) -> dict | None:
    """A window's ``start_s`` and ``end_s`` when both are numbers and it is not empty, else None."""
    if not isinstance(window, dict):
        return None
    start, end = window.get("start_s"), window.get("end_s")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (start, end)) or end <= start:
        return None
    return {"start_s": start, "end_s": end}


def record_image_preparation(recorder, evidence: dict):
    """Where each role's image came from and what each host pulled, even when preparation failed."""
    recorder.record_artifact("image-preparation", filename="image-preparation.json", mime_type="application/json",
                             content=json.dumps({"schema_version": 1, **evidence}, allow_nan=False))


class _ImagePreparation(RunSession):
    def resource_claims(self):
        return {alias: ["host:isolated"] for alias in self.agents}


@contextmanager
def image_ownership(recorder, nodes):
    """Use the same host leases as measured attempts while images are pulled."""
    if not nodes:
        yield
        return
    output = recorder.artifact_dir / "image-preparation-session"
    preparation = _ImagePreparation(tuple(Host(name, node.make_transport(), node.work_root)
                                          for name, node in nodes.items()), output, deadlines=Deadlines(run_s=1800))
    try:
        with preparation:
            yield preparation
    finally:
        if (output / "attempt.json").is_file():
            recorder.record_artifact("image-preparation-session", path=output / "attempt.json", mime_type="application/json")


def run_repetitions(recorder, *, nodes: dict, roles: dict, prefix: str, repetitions: int, attempt, measure,
                    details_key: str, details, link_edges: bool = False):
    """Shared repetition loop. Before the first attempt it prepares every role's image
    (``images.prepare``); ``attempt(repetition, roles)`` then builds an attempt over those
    prepared roles. ``measure(attempt, repetition, descriptor)`` records a completed
    repetition's metrics and returns its telemetry failures (an empty list when complete
    or uninstrumented) and whether it recorded a timeline.

    The benchmark setup is registered even when a repetition fails, so the failed
    run stays visible in the benchmark explorer with its outcome and evidence; it
    includes where each role's image came from and what each host pulled, which the
    ``image-preparation`` artifact also records, even when preparation fails.
    With ``link_edges`` (opt-in), its ``connections`` gain an edge per
    component pair the timelines' YATP links join that the recipe did not
    declare, with their ``link.*`` metrics (``ovperf.multinode.connections``).
    They gain one per pair whose TCP bytes the repetition measured (``measure`` calling
    ``ovperf.multinode.tcp.record_tcp``), merged into the pair's link edge; an
    edge per channel without byte counters the TCP sampler listed
    (``ovperf.multinode.channels``). A timeline entry names its repetition's
    traffic over time (``traffic``) when one was recorded. A repetition whose
    traffic the session sampled by itself (``Measure(traffic=True)``,
    ``MultiNodeAttempt.observe_traffic``) and whose ``measure`` did not reduce
    it is reduced here (``record_traffic``), so a recipe needs no line of its own.
    """
    span_spec()  # A malformed span limit or window fails here, before images are pulled or the workload runs.
    try:
        roles, image_sources = images.prepare(nodes, roles, ownership=image_ownership(recorder, nodes))
    except images.PreparationFailed as failure:
        record_image_preparation(recorder, {"status": "failed", "error": str(failure), **failure.evidence})
        raise
    record_image_preparation(recorder, {"status": "passed", **image_sources})
    descriptor = setup_details = None
    timelines, tcp, channels, traffic = [], {}, {}, {}
    try:
        for repetition in range(1, repetitions + 1):
            current = attempt(repetition, roles)
            try:
                with current:
                    current.run_workload()
            finally:
                register_evidence(recorder, current, prefix, repetition)
                descriptor, setup_details = _observed_setup(current, descriptor, setup_details, details)
            timeline = None
            try:
                failures, timeline = measure(current, repetition, descriptor)
            finally:
                record_traffic(recorder, prefix, repetition, current)
                _keep_measured(recorder, prefix, repetition, current, timeline, timelines, tcp, channels, traffic)
            if failures:
                raise RuntimeError(f"Incomplete {prefix} telemetry: " + "; ".join(failures))
    finally:
        if descriptor is not None:
            record_setup(recorder, prefix, descriptor, details_key, setup_details, timelines, tcp, channels, traffic,
                         link_edges, image_sources)


def record_traffic(recorder, prefix: str, repetition: int, attempt) -> list[str]:
    """Reduce the traffic the session sampled by itself (``Measure(traffic=True)``, ``observe_traffic``) over the
    measured window (``traffic_window``) on the clock its start edge named (``clock_reference``), through
    ``ovperf.multinode.tcp.record_tcp``: per-pair bytes, the channels, and with the steps of the repetition's
    timeline, when it covers that window, the traffic over time. It does nothing when the session started no sampler
    of its own or the recipe reduced the traffic itself (``tcp_pairs`` set).

    Returns the problems, each also logged as a warning: traffic never fails a run, so neither does this. A
    reduction that could not run still leaves its ``<prefix>-tcp-<repetition>.json``, its problems as ``warnings``,
    so the run's verify and summary say why its traffic is missing instead of only a log line."""
    if not getattr(attempt, "traffic_hosts", None) or getattr(attempt, "tcp_pairs", None) is not None:
        return []
    window, basis = traffic_window(recorder, prefix, repetition, attempt)
    reference = getattr(attempt, "clock_reference", None)
    if reference is None or window is None:
        problems = ["traffic: sampled, but not reduced: no measured window (no telemetry window, timeline window or "
                    "clock edges)"]
    else:
        start, end = window["start_s"], window["end_s"]
        try:
            problems = record_tcp(recorder, prefix, repetition, attempt, start, end,
                                  _timeline_steps(recorder, prefix, repetition, end - start), reference,
                                  window_basis=basis)
        except Exception as exc:  # noqa: BLE001 - traffic is evidence, never the run's outcome
            problems = [f"traffic: not reduced: {exc}"]
    if getattr(attempt, "tcp_pairs", None) is None and problems:
        _record_unreduced(recorder, prefix, repetition, attempt, problems)
    if problems:
        # Only the count: the problems carry text read from hosts (paths, socket and exception details), which stays
        # out of the log; they are returned, and recorded in the -tcp-N.json's warnings.
        logger.warning("%s repetition %s: %d traffic problem(s); see the warnings of %s-tcp-%s.json",
                       prefix, repetition, len(problems), prefix, repetition)
    attempt.traffic_warnings = problems
    return problems


def traffic_window(recorder, prefix: str, repetition: int, attempt) -> tuple[dict | None, str | None]:
    """The window the session's own traffic is reduced over, and what it is: the recipe's measured window
    (``attempt.telemetry["window"]``, ``telemetry``), else the one its timeline kept (``record_timeline``,
    ``timeline``), else the reference host's clock at the run's two clock edges (``clock edges``: the whole
    instrumented run, start-up included, so wider than the steps and never divided per step). ``(None, None)``
    when there is none."""
    window = _window_edges((getattr(attempt, "telemetry", None) or {}).get("window"))
    if window:
        return window, "telemetry"
    try:
        timeline = json.loads((Path(recorder.artifact_dir) / f"{prefix}-timeline-{repetition}.json").read_text())
    except (OSError, ValueError, TypeError, AttributeError):
        timeline = None
    window = _window_edges(timeline.get("window")) if isinstance(timeline, dict) else None
    if window:
        return window, "timeline"
    samples = (getattr(attempt, "telemetry", None) or {}).get("clock_samples") or []
    reference = getattr(attempt, "clock_reference", None)
    try:
        window = _window_edges({"start_s": samples[0][reference]["node_s"], "end_s": samples[-1][reference]["node_s"]})
    except (IndexError, KeyError, TypeError):
        window = None
    return (window, "clock edges") if window else (None, None)


def _record_unreduced(recorder, prefix: str, repetition: int, attempt, problems: list[str]) -> None:
    """``<prefix>-tcp-<repetition>.json`` for sampled traffic that was not reduced: no pairs, its problems as the
    reduction's ``warnings`` (what verify and the summary read)."""
    try:
        recorder.record_artifact(f"{prefix}-tcp-{repetition}", filename=f"{prefix}-tcp-{repetition}.json",
                                 content=json.dumps({"pairs": [], "failures": [],
                                                     "warnings": [p.split(": ", 1)[1] if p.startswith("traffic: ") else p
                                                                  for p in problems],
                                                     "reduced": False,
                                                     "owners": getattr(attempt, "tcp_owners", None) or {}},
                                                    allow_nan=False, default=str),
                                 mime_type=_JSON_MIME)
    except Exception as exc:  # noqa: BLE001 - evidence of a missing reduction must not fail the run either
        logger.warning("%s repetition %s: the unreduced traffic was not recorded: %s", prefix, repetition, exc)


def _timeline_steps(recorder, prefix: str, repetition: int, duration_s: float) -> int | None:
    """How many steps the repetition's timeline has, when it covers the traffic's window (its duration within 1 %):
    per-step traffic over another span would be wrong, and none is then better."""
    try:
        timeline = json.loads((Path(recorder.artifact_dir) / f"{prefix}-timeline-{repetition}.json").read_text())
        steps, duration = timeline.get("steps"), float(timeline.get("duration_s"))
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    return len(steps) if isinstance(steps, list) and steps and abs(duration - duration_s) <= .01 * duration_s else None


def _keep_measured(recorder, prefix: str, repetition: int, current, timeline, timelines: list, tcp: dict,
                   channels: dict, traffic: dict):
    # A measure that records its evidence and then raises (a failed mission, say) keeps that evidence:
    # its timeline (known by its artifact, as a raise returns nothing), TCP pairs, channels and traffic.
    if timeline or (timeline is None and (Path(recorder.artifact_dir) / f"{prefix}-timeline-{repetition}.json").is_file()):
        timelines.append(repetition)
    if getattr(current, "tcp_pairs", None) is not None:
        tcp[repetition] = current.tcp_pairs
    if getattr(current, "channels", None) is not None:
        channels[repetition] = current.channels
    if getattr(current, "traffic_artifact", None):
        traffic[repetition] = current.traffic_artifact


def record_setup(recorder, prefix: str, descriptor: dict, details_key: str, setup_details, timelines: list, tcp: dict,
                 channels: dict, traffic: dict, link_edges: bool, image_sources: dict):
    """Register the benchmark setup (``benchmark-setup.json``) of repetitions a recipe ran: ``descriptor``, its
    topology, gains a timeline entry per repetition in ``timelines`` (with its traffic over time, ``traffic``:
    repetition -> artifact) and the connections measured in them -- ``tcp`` (repetition -> ``tcp_pairs``) and
    ``channels`` (repetition -> ``channels``), merged with the recipe's own, or with ``link_edges`` the YATP links
    too. ``run_repetitions`` calls it; a recipe that runs its repetitions its own way calls it the same."""
    # Pairs that exchanged TCP bytes (``ovperf.multinode.tcp``) and the channels without byte counters.
    measured = tcp_edges(prefix, tcp) + channel_edges(prefix, channels)
    if timelines:
        descriptor["timelines"] = [{"repetition": r, "artifact": timeline_artifact(recorder, prefix, r),
                                    **({"traffic": traffic[r]} if r in traffic else {})} for r in timelines]
    if timelines and link_edges:
        # Process-to-process edges come from the timelines' YATP links and the measured TCP traffic, one edge
        # per pair carrying both; the recipe's own connections win.
        record_links(recorder, prefix, descriptor, timelines, extra=measured)
    elif measured:
        descriptor["connections"] = merge_connections(descriptor.get("connections", []), measured)
    # What measured each host's traffic, for the topology's legend; ``record_links`` adds it too, this covers the
    # setups without link edges (idempotent).
    record_traffic_sources(recorder, prefix, descriptor)
    recorder.record_artifact("benchmark-setup", filename="benchmark-setup.json", mime_type=_JSON_MIME,
        content=json.dumps({"schema_version": 1, "topology": descriptor, details_key: setup_details,
                            "image_sources": image_sources}, allow_nan=False))


_record_setup = record_setup  # The name it had while private.


def _observed_setup(current, descriptor, setup_details, details):
    if current.hardware and current.images:
        observed = current.topology()
        if descriptor is None:
            return observed, details(current)
        if observed != descriptor:
            raise RuntimeError("Environment or setup changed between repetitions")
    return descriptor, setup_details
