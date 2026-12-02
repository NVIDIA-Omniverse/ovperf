# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run-owned Linux supervisor. Staged verbatim; requires only Python's stdlib.

The control socket is local and mode 0600. SSH carries JSON requests; no
deployment service, shell command interpolation, or host-wide cleanup. The only
network listener is the opt-in clock responder: one UDP socket on a requested
address that answers each datagram with this host's monotonic time, for the
attempt's lifetime. Measurement needs no prepared image: the collector watcher is
compiled here from uploaded source with a C compiler, and network bytes
are read from each measured process's /proc/<pid>/net/dev and, per TCP
connection, from sock_diag netlink dumps attributed through /proc/<pid>/fd.
Channels without byte counters (unix and UDP sockets, shared mappings, GPU
device nodes) are listed from sock_diag, /proc/<pid>/maps and /proc/<pid>/fd.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import functools
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import runpy
import shutil
import signal
import socket
import socketserver
import stat
import struct
import subprocess
import sys
import tarfile
import threading
import time

MAX_REQUEST = 1024 * 1024
PROTOCOL_VERSION = 1
CAPABILITIES = ("native-process", "docker", "leases", "heartbeat", "durable-cleanup",
                "clock-exchange", "clock-track", "input-cache", "container-state", "watcher-build")
OWNER_LABEL = "ovperf.run"
SHA256_PREFIX = "sha256:"
CONTROL_SOCKET = "control.sock"  # Its name before it moved beside the attempt folder (``control_socket``).
CONTAINER_STOP_GRACE_S = 7
# Collector watchers rewrite their whole recording on SIGTERM; long recordings
# need seconds, and a SIGKILL mid-write keeps only the last periodic flush.
PROCESS_STOP_GRACE_S = 10
INPUT_CACHE_BYTES = 8 << 30  # Least recently used inputs beyond this are evicted.


def control_socket(root: Path) -> Path:
    """The supervisor's control socket: beside the attempt folder ``root``, never inside it. A Docker component's
    workspace is that folder, mounted into its container, and nothing in a container may reach the supervisor that
    starts processes on the host."""
    return root.parent / f".{root.name}.sock"


def attempt_tools(root: Path) -> Path:
    """Where the attempt's copy of the collector watcher lives: beside the attempt folder ``root``, never inside it.
    The host runs it for every measured container, after the container started, and a container must not be able to
    replace it through its workspace (``root``, mounted into it)."""
    return root.parent / f".{root.name}.tools"


def process_start_ticks(pid: int) -> str | None:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except FileNotFoundError:
        return None


def private_directory(path: Path, *, create: bool = True) -> Path:
    """``path`` as a directory only this user can change, created 0700 if missing.

    Scripts, caches and leases kept here are trusted and executed on that basis, so
    anything another user could have planted or swapped is refused: the directory
    must be this user's, not a symlink, and writable by no one else, and each
    ancestor must be root's or this user's, and writable by others only if sticky
    (as /tmp is), so that no one else can rename or replace an entry in it.
    """
    uid = os.getuid()
    if not path.is_absolute():
        raise ValueError(f"{path} must be an absolute path")
    if create:
        for directory in (*reversed(path.parents), path):
            if not os.path.lexists(directory):
                try:
                    directory.mkdir(mode=0o700)
                except FileExistsError:
                    pass
    _check_private_ancestors(path, uid)
    info = os.lstat(path)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != uid or info.st_mode & 0o022:
        raise PermissionError(f"{path} must be a directory (not a symlink) owned by uid {uid} "
                              "and writable by no one else")
    return path


def _check_private_ancestors(path: Path, uid: int) -> None:
    real = Path(os.path.realpath(path.parent))
    for ancestor in (real, *real.parents):
        info = os.stat(ancestor)
        if info.st_uid not in (0, uid) or (info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX):
            raise PermissionError(f"{ancestor} can be changed by another user, so {path} cannot be trusted")


def prepare_work_root(template: str) -> str:
    """Resolve ``{uid}`` to this user's id, then create or check the work root."""
    return str(private_directory(Path(template.replace("{uid}", str(os.getuid())))))


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return SHA256_PREFIX + digest.hexdigest()


class LeaseConflict(RuntimeError):
    pass


class ResourceLeases:
    """Ordered nonblocking advisory locks; inode paths survive release.

    A lease left ``leased`` or ``quarantined`` belongs to a supervisor that died or
    could not confirm cleanup; its lock being free proves the supervisor is gone.
    ``remains(previous)`` lists what that run still left behind: with nothing
    left, the lease is taken over (recording what it recovered from); otherwise
    acquisition fails naming what to remove. Without it, such a lease always fails.
    """

    def __init__(self, directory: Path, resources: list[str], owner: dict | None = None, remains=None):
        self.directory = directory
        self.resources = sorted(set(resources))
        self.files: list = []
        self.owner = owner or {}
        self.remains = remains

    def acquire(self) -> None:
        private_directory(self.directory)  # Another user's directory could forge or block leases.
        try:
            for resource in self.resources:
                digest = hashlib.sha256(resource.encode()).hexdigest()
                stream = (self.directory / digest).open("a+")
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    stream.seek(0)
                    previous = stream.read()
                    record = self._record(resource, previous)
                    self._write(stream, record)
                except BaseException as exc:
                    stream.close()
                    if isinstance(exc, BlockingIOError):
                        raise LeaseConflict(f"Resource is already leased: {resource}") from exc
                    raise
                self.files.append(stream)
        except BaseException:
            self.release()
            raise

    def _record(self, resource: str, previous: str) -> dict:
        record = {"state": "leased", "resource": resource, **self.owner}
        if previous:
            try:
                prior = json.loads(previous)
            except ValueError:
                prior = {"state": "unreadable"}
            if prior.get("state") != "released":
                left = self.remains(prior) if self.remains else ["unverified previous owner"]
                if left:
                    raise LeaseConflict(f"Resource needs stale-owner cleanup: {resource}; remove "
                                        f"{'; '.join(left)}, then retry. Lease: {previous}")
                record["recovered_from"] = prior
        return record

    @staticmethod
    def _write(stream, value: dict) -> None:
        stream.seek(0)
        stream.truncate()
        json.dump(value, stream)
        stream.flush()
        os.fsync(stream.fileno())

    def release(self, *, clean: bool = True, retain: bool = False) -> None:
        for stream in reversed(self.files):
            self._write(stream, {"state": "released" if clean else "quarantined", **self.owner})
            if not retain:
                stream.close()
        if not retain:
            self.files.clear()


class Supervisor:
    def __init__(self, root: Path, run_id: str, resources: list[str], *, lease_s: float, run_s: float,
                 owner_label: str = OWNER_LABEL, container_prefix: str = "ovperf"):
        if not run_id or not all(c in "0123456789abcdef-" for c in run_id):
            raise ValueError("run_id must be a hexadecimal run identity")
        if not all(math.isfinite(v) and v > 0 for v in (lease_s, run_s)):
            raise ValueError("lease and run deadlines must be finite and positive")
        if not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", owner_label) or not re.fullmatch(r"[a-z][a-z0-9-]{0,31}", container_prefix):
            raise ValueError("Invalid ownership namespace")
        self.owner_label, self.container_prefix = owner_label, container_prefix
        self.root = root
        self.run_id = run_id
        self.lease_s = lease_s
        self.absolute_deadline = time.monotonic() + run_s
        self.lease_deadline = time.monotonic() + lease_s
        self.guard = threading.RLock()
        # Serializes quiesce and cleanup, which wait on containers and processes
        # outside the request lock. Never taken while holding the guard.
        self.stopping = threading.RLock()
        self.stopped = threading.Event()
        self.cleaned = threading.Event()
        self.quiescing = False
        self.quiesced = False
        self.processes: dict[str, subprocess.Popen] = {}
        self.process_start: dict[str, str | None] = {}
        self.containers: set[str] = set()
        self.logs: list = []
        self.cleanup_errors: list[str] = []
        self.cleanup_attempts: list[dict] = []
        self.reason: str | None = None
        self.clock_socket: socket.socket | None = None
        self.clock_track: dict | None = None
        self.materialized: list[Path] = []
        self.active_helpers: dict[threading.Event, str] = {}
        self.leases = ResourceLeases(Path(f"/tmp/ovperf-leases-{os.getuid()}"), resources,
                                     {"run_id": run_id, "root": str(root)}, remains=self._remains)

    def _remains(self, previous: dict) -> list[str]:
        """What the dead previous owner of a lease left running; empty when nothing is left."""
        run_id = previous.get("run_id")
        if not isinstance(run_id, str) or not run_id or not all(c in "0123456789abcdef-" for c in run_id):
            return ["an unidentified previous owner (inspect the lease file)"]
        left = []
        try:
            result = subprocess.run(["docker", "ps", "-a", "-q", "--no-trunc", "--filter", f"label={self.owner_label}={run_id}"],
                                    capture_output=True, text=True, timeout=10)
            if result.returncode:
                left.append(f"the containers of run {run_id} cannot be listed: {result.stderr.strip()}")
            elif result.stdout.split():
                left.append(f"containers labelled {self.owner_label}={run_id}: {' '.join(result.stdout.split())}")
        except FileNotFoundError:
            pass  # No Docker on this host: no containers either.
        except (OSError, subprocess.TimeoutExpired) as exc:
            left.append(f"the containers of run {run_id} cannot be listed: {exc}")
        ledger = Path(str(previous.get("root"))) / "state.json"
        try:
            for name, process in json.loads(ledger.read_text())["processes"].items():
                # A matching start time is the same process, not a reused PID.
                if process.get("host_start_ticks") and process_start_ticks(int(process["pid"])) == process["host_start_ticks"]:
                    left.append(f"process {name} (PID {process['pid']}) of run {run_id}")
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
            left.append(f"processes of run {run_id} unknown, its ledger {ledger} is unreadable ({exc})")
        return left

    def start(self) -> None:
        if len(os.fsencode(control_socket(self.root))) >= 108:
            raise ValueError("Run directory is too long for a Linux control socket")
        self.root.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.root.mkdir(exist_ok=False, mode=0o700)
        try:
            self.leases.acquire()
        except BaseException:
            self.root.rmdir()
            raise
        self._write_state()
        threading.Thread(target=self._watchdog, name="ovperf-ownership", daemon=True).start()

    def dispatch(self, request: dict) -> dict:
        with self.guard:
            operation = request.get("operation")
            if operation == "handshake":
                return bundle_info()
            if operation == "status":
                return self._state()
            if self.stopped.is_set():
                raise RuntimeError("Run ownership has expired or stopped")
            if time.monotonic() >= min(self.lease_deadline, self.absolute_deadline):
                raise RuntimeError("Run deadline expired")
            helper = self.helpers.get(operation)
            if helper is None and operation != "quiesce":
                return self._owned(operation, request)
            if helper is not None:
                done = threading.Event()
                self.active_helpers[done] = operation
        if operation == "quiesce":
            self.quiesce()
            with self.guard:
                # The controller waited on this call; give it a full lease to export.
                if not self.stopped.is_set():
                    self.lease_deadline = max(self.lease_deadline, time.monotonic() + self.lease_s)
                return self._state()
        # Host-local helpers can take seconds (input hashing); they run outside the
        # request lock so lease heartbeats are never delayed.
        try:
            return helper(self, request)
        finally:
            with self.guard:
                del self.active_helpers[done]
                done.set()

    def _owned(self, operation: str, request: dict) -> dict:
        if operation == "heartbeat":
            self.lease_deadline = time.monotonic() + self.lease_s
            return {"monotonic_s": time.monotonic(), "lease_remaining_s": self.lease_s}
        if operation == "start":
            if self.quiescing:
                raise RuntimeError("Workloads cannot start after quiescing")
            return self._spawn(request)
        if operation == "stop":
            # Cleanup runs outside the request lock in the watchdog.
            self.reason = "controller_stop"
            self.stopped.set()
            return {"stopping": True}
        raise ValueError(f"Unknown operation: {operation}")

    def _spawn(self, request: dict, *, cwd: Path | None = None) -> dict:
        name = request.get("name")
        if not isinstance(name, str) or not name or not all(c.isalnum() or c in "_-" for c in name):
            raise ValueError("Invalid process name")
        if name in self.processes:
            raise ValueError("Process name already belongs to this attempt")
        argv = request.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(x, str) and "\x00" not in x for x in argv):
            raise ValueError("argv must be a nonempty string array")
        container = request.get("container")
        if container is not None:
            prefix = f"{self.container_prefix}-{self.run_id}-"
            if not isinstance(container, str) or not container.startswith(prefix):
                raise ValueError("Container name must carry this run's identity")
            self.containers.add(container)
            self._write_state()  # Durable ownership before creating the resource.
        stdout = (self.root / f"{name}.stdout.log").open("wb")
        stderr = (self.root / f"{name}.stderr.log").open("wb")
        self.logs.extend((stdout, stderr))
        process = subprocess.Popen(
            argv, cwd=self.root if cwd is None else cwd, stdin=subprocess.DEVNULL, stdout=stdout,
            stderr=stderr, start_new_session=True,
        )
        self.processes[name] = process
        self.process_start[name] = process_start_ticks(process.pid)
        self._write_state()
        return {"pid": process.pid, "name": name, "monotonic_s": time.monotonic()}

    def _watchdog(self) -> None:
        while not self.stopped.wait(.05):
            with self.guard:
                now = time.monotonic()
                if now >= self.absolute_deadline:
                    self.reason = "absolute_deadline"
                    self.stopped.set()
                elif now >= self.lease_deadline:
                    self.reason = "controller_lease_expired"
                    self.stopped.set()
        self.cleanup()

    def _owned_containers(self) -> list[str]:
        owned = []
        for container in sorted(self.containers):
            try:
                result = subprocess.run(
                    ["docker", "inspect", "--format", '{{json .Config.Labels}}', container],
                    capture_output=True, text=True, timeout=5,
                )
                if result.returncode:
                    missing = result.stderr.lower()
                    if not any(f"no such {kind}: {container}" in missing for kind in ("object", "container")):
                        raise RuntimeError(result.stderr.strip())
                    continue
                labels = json.loads(result.stdout)
                if not isinstance(labels, dict) or labels.get(self.owner_label) != self.run_id:
                    raise RuntimeError("ownership label mismatch; refusing cleanup")
                owned.append(container)
            except (OSError, ValueError, subprocess.TimeoutExpired, RuntimeError) as exc:
                self._cleanup_error(container, exc)
        return owned

    def _containers(self, *, remove: bool) -> None:
        owned = self._owned_containers()
        if not owned:
            return
        # One call: Docker stops or removes them concurrently, so a host with many
        # containers waits one grace period rather than one per container.
        command = ["docker", "rm", "-f"] if remove else ["docker", "stop", "--time", str(CONTAINER_STOP_GRACE_S)]
        try:
            result = subprocess.run([*command, *owned], capture_output=True, text=True, timeout=self._docker_bound_s(remove))
            reason = result.stderr.strip()
            failed = ([c for c in owned if c in reason] or owned) if result.returncode else []
        except (OSError, subprocess.TimeoutExpired) as exc:
            reason, failed = str(exc), owned
        for container in failed:
            self._cleanup_error(container, reason)

    @staticmethod
    def _docker_bound_s(remove: bool) -> float:
        return 30 if remove else CONTAINER_STOP_GRACE_S + 30

    def _cleanup_error(self, container: str, error) -> None:
        message = f"{container}: {error}"
        if message not in self.cleanup_errors:
            self.cleanup_errors.append(message)

    def _signal_group(self, name: str, sig: int) -> None:
        process = self.processes[name]
        current = process_start_ticks(process.pid)
        if current is not None and current != self.process_start[name]:
            return  # PID was reused after the owned process group disappeared.
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass

    def quiesce(self) -> None:
        """Stop and flush workloads while retaining containers and leases for export.

        Stopping waits up to a grace period on containers and processes, so it runs
        outside the request lock: heartbeats and status keep answering meanwhile.
        """
        with self.stopping:
            with self.guard:
                if self.quiesced:
                    return
                self.quiescing = True  # No workload starts from here on.
                processes = dict(self.processes)
                for name in processes:
                    # Signal the owned group even if its original leader exited.
                    self._signal_group(name, signal.SIGTERM)
            self._containers(remove=False)
            grace = time.monotonic() + PROCESS_STOP_GRACE_S
            for name, process in processes.items():
                try:
                    process.wait(timeout=max(0, grace - time.monotonic()))
                except subprocess.TimeoutExpired:
                    pass
                self._signal_group(name, signal.SIGKILL)
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.cleanup_errors.append(f"{name}: process did not exit after SIGKILL")
            with self.guard:
                for stream in self.logs:
                    stream.close()
                self.logs.clear()
                self.quiesced = True
                self._write_state()

    def _quiesce_bound_s(self) -> float:
        return (5 * len(self.containers) + self._docker_bound_s(False)
                + PROCESS_STOP_GRACE_S + 2 * len(self.processes))

    def cleanup(self) -> None:
        with self.stopping:
            if self.cleaned.is_set():
                return
            with self.guard:
                self.stopped.set()  # Admission and its lifetime registration share this fence.
                helpers = dict(self.active_helpers)
            grace = time.monotonic() + PROCESS_STOP_GRACE_S
            self.quiesce()
            # Share the process grace period; hashing and copying never hold the request lock.
            pending = False
            for done, operation in helpers.items():
                if not done.wait(max(0, grace - time.monotonic())):
                    pending = True
                    self._cleanup_error(f"{operation} helper", "did not finish before shutdown deadline")
            # Removal is the authoritative proof for containers. A transient
            # stop/daemon failure may be repaired by exact-owner removal, but
            # preserve every failure in the durable attempt history.
            prior = list(self.cleanup_errors)
            persistent = [e for e in prior if not any(e.startswith(c + ":") for c in self.containers)]
            if prior:
                self.cleanup_attempts.append({"phase": "quiesce", "errors": prior})
            for attempt in range(2):
                self.cleanup_errors = list(persistent)
                self._containers(remove=True)
                self.cleanup_attempts.append({"phase": "remove", "attempt": attempt + 1, "errors": list(self.cleanup_errors)})
                if not self.cleanup_errors:
                    break
            # A live helper is invisible to stale-owner process checks. Keep its lock
            # until supervisor exit, when its Python threads can no longer write.
            self.leases.release(clean=not self.cleanup_errors, retain=pending)
            if not self.cleanup_errors:
                # Copies of cached inputs; no container can still mount them.
                for path in self.materialized:
                    shutil.rmtree(path, ignore_errors=True)
            if self.clock_socket is not None:
                self.clock_socket.close()
            with self.guard:
                self.cleaned.set()
                self._write_state()

    # -- host-local helpers (outside the request lock) ------------------------

    def _shared(self, name: str) -> Path:
        """A cache shared by this user's attempts, under the work root (<work_root>/<run>/<alias>)."""
        return private_directory(private_directory(self.root.parent.parent, create=False) / name)

    def _clock_listen(self, request: dict) -> dict:
        address = str(ipaddress.ip_address(request.get("address")))
        with self.guard:
            if self.clock_socket is None:
                sock = socket.socket(socket.AF_INET6 if ":" in address else socket.AF_INET, socket.SOCK_DGRAM)
                sock.bind((address, 0))
                sock.settimeout(.5)
                self.clock_socket = sock
                threading.Thread(target=self._clock_respond, args=(sock,), name="ovperf-clock", daemon=True).start()
            return {"port": self.clock_socket.getsockname()[1]}

    def _clock_respond(self, sock: socket.socket) -> None:
        while not self.stopped.is_set():
            try:
                data, peer = sock.recvfrom(64)
                sock.sendto(data + b" " + repr(time.monotonic()).encode(), peer)
            except socket.timeout:
                continue
            except OSError:
                return

    def _clock_exchange(self, request: dict) -> dict:
        """Keep each peer's fastest exchange; its round trip bounds that peer's offset."""
        count = request.get("count", 64)
        if type(count) is not int or not 1 <= count <= 1024:
            raise ValueError("count must be an integer in 1..1024")
        markers = {}
        for alias, (host, port) in request["peers"].items():
            markers[alias] = self._clock_peer(alias, host, port, count)
        sent = node = time.monotonic()
        received = time.monotonic()
        while received <= sent:
            received = time.monotonic()
        markers[request["reference"]] = {"controller_sent_s": sent, "node_s": node, "controller_received_s": received}
        return markers

    def _clock_peer(self, alias: str, host: str, port: int, count: int) -> dict | None:
        address = str(ipaddress.ip_address(host))
        best = None
        with socket.socket(socket.AF_INET6 if ":" in address else socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(.2)
            for index in range(count):
                token = f"{alias}:{index}".encode()
                sent = time.monotonic()
                sock.sendto(token, (address, int(port)))
                try:
                    while True:
                        data, _ = sock.recvfrom(128)
                        if data.split(b" ", 1)[0] == token:
                            break
                except socket.timeout:
                    continue
                received = time.monotonic()
                if best is None or received - sent < best[2] - best[0]:
                    best = (sent, float(data.split(b" ", 1)[1]), received)
        return best and {"controller_sent_s": best[0], "node_s": best[1], "controller_received_s": best[2]}

    def _clock_track(self, request: dict) -> dict:
        """Repeat the clock exchange every ``period_s`` until stopped; all samples bound drift.

        ``start`` takes one exchange immediately (the start edge) and keeps
        sampling in a thread; ``stop`` takes a final exchange (the end edge) and
        returns every sample, plus any exchange after the first that failed and
        any peer that did not answer (the run keeps the samples it has). The
        samples are also kept in ``artifacts/clock-track.json``, which the
        evidence archive collects even if the controller is lost.
        """
        phase = request.get("phase")
        if phase == "start":
            return self._clock_track_start(request)
        if phase == "stop":
            return self._clock_track_stop()
        raise ValueError("Unknown clock tracking phase")

    def _clock_track_start(self, request: dict) -> dict:
        period = request.get("period_s", 10)
        if not isinstance(period, (int, float)) or not 1 <= period <= 600:
            raise ValueError("period_s must be 1..600 seconds")
        exchange = {key: request[key] for key in ("peers", "reference", "count") if key in request}
        with self.guard:
            if self.clock_track is not None:
                raise ValueError("Clock tracking already started")
            track = self.clock_track = {"samples": [], "errors": [], "stop": threading.Event(), "stopped": False,
                                        "stopping": False, "done": threading.Event(),
                                        "ready": threading.Event(), "thread": None, "exchange": exchange}
        try:
            first = self._clock_sample(track)
        except Exception:
            with self.guard:  # Nothing started: a later start may try again.
                self.clock_track = None
            raise
        finally:
            track["ready"].set()

        with self.guard:
            if not track["stop"].is_set():  # A stop that arrived during the first exchange wins.
                track["thread"] = threading.Thread(target=self._clock_track_run, args=(track, period), name="ovperf-clock-track", daemon=True)
                track["thread"].start()
        return {"first": first}

    def _clock_track_run(self, track: dict, period: float) -> None:
        while not track["stop"].wait(period) and not self.stopped.is_set():
            try:
                self._clock_sample(track)
            except Exception as exc:  # One lost exchange must not end drift tracking.
                with self.guard:
                    if not track["stopped"]:
                        track["errors"].append(str(exc))

    def _clock_track_stop(self) -> dict:
        with self.guard:
            track = self.clock_track
            if track is None:
                raise ValueError("Clock tracking was not started")
            stopping = track["stopping"]
            if not stopping and not track["stopped"]:
                track["stopping"] = True  # Exactly one stop takes the end edge.
                track["stop"].set()
        if stopping or track["stopped"]:
            # A retried or concurrent stop waits for the one in progress (join and exchange are bounded).
            track["done"].wait(120)
            with self.guard:
                if not track["stopped"]:
                    raise ValueError("Clock tracking is still stopping")
                return {"samples": list(track["samples"]), "errors": list(track["errors"]), "final": track["final"]}
        # A start still taking its first exchange finishes first, so the end edge stays last.
        track["ready"].wait(30)
        with self.guard:
            thread = track["thread"]
        if thread is not None:
            thread.join(30)
        final = self._clock_track_final(track)
        with self.guard:
            track["stopped"], track["final"] = True, final  # A periodic exchange still in flight is discarded.
            self._save_clock_track(track)
            track["done"].set()
            return {"samples": list(track["samples"]), "errors": list(track["errors"]), "final": final}

    def _clock_track_final(self, track: dict) -> bool:
        try:
            markers = self._clock_sample(track, final=True)
            final = all(marker is not None for marker in markers.values())  # A silent peer is no end edge either.
        except Exception as exc:  # The samples taken so far still bound drift.
            final = False
            with self.guard:
                track["errors"].append(str(exc))
        return final

    def _clock_sample(self, track: dict, *, final: bool = False) -> dict:
        markers = self._clock_exchange(track["exchange"])
        with self.guard:
            # Cleanup drains the admitted final exchange; background samples need the stop fence.
            if track["stopped"] or (not final and (self.stopped.is_set() or (track["stop"].is_set() and track["samples"]))):
                return markers  # Late periodic result after stop: never after the end edge.
            track["samples"].append(markers)
            track["errors"].extend(f"{alias}: no answer to clock exchange {len(track['samples'])}"
                                   for alias, marker in markers.items() if marker is None)
            self._save_clock_track(track)
        return markers

    def _save_clock_track(self, track: dict) -> None:
        target = self.root / "artifacts" / "clock-track.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps({"samples": track["samples"], "errors": track["errors"]}))
        temporary.replace(target)

    def _input_cache(self, request: dict) -> dict:
        """Content-addressed inputs shared by attempts on this host, verified on every use.

        ``check`` lists missing digests (discarding corrupt entries), ``insert``
        verifies an uploaded archive of digest-named blobs, and ``materialize``
        copies cached files into a fresh directory of this attempt; cached files
        are never linked into, or modified by, an attempt. ``copy`` does the
        same from a directory already on this host, verifying every file; the
        source is only read. Both destinations are removed at cleanup.
        """
        cache = self._shared("input-cache")
        phase = request.get("phase")
        if phase == "check":
            return self._input_cache_check(request, cache)
        if phase == "insert":
            return self._input_cache_insert(request, cache)
        if phase == "materialize":
            return self._input_cache_materialize(request, cache)
        if phase == "copy":
            return self._input_cache_copy(request, cache)
        raise ValueError("Unknown input cache phase")

    @staticmethod
    def _cache_entry(cache: Path, value: str) -> Path:
        name = value.removeprefix(SHA256_PREFIX)
        if not value.startswith(SHA256_PREFIX) or not re.fullmatch(r"[0-9a-f]{64}", name):
            raise ValueError("Invalid input digest")
        return cache / name

    def _attempt_path(self, relative: str) -> Path:
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("Input path must stay inside this attempt")
        return self.root / path

    def _input_cache_check(self, request: dict, cache: Path) -> dict:
        missing, keep = [], set()
        for value in sorted(set(request["want"].values())):
            path = self._cache_entry(cache, value)
            keep.add(path.name)
            if path.is_file() and not path.is_symlink() and _file_digest(path) == value:
                os.utime(path)  # Marks the entry as recently used.
                continue
            if path.exists() or path.is_symlink():
                path.unlink()  # Corrupt or foreign entries are replaced, never used.
            missing.append(value)
        self._evict_inputs(cache, keep)
        return {"missing": missing}

    @staticmethod
    def _evict_inputs(cache: Path, keep: set[str]) -> None:
        # Evict least recently used entries beyond the bound, never this
        # attempt's inputs or another attempt's partial uploads.
        entries = sorted((e.stat().st_mtime, e.stat().st_size, e.path) for e in os.scandir(cache)
                         if e.is_file(follow_symlinks=False) and "." not in e.name)
        total = sum(size for _, size, _ in entries)
        for _, size, path in entries:
            if total <= INPUT_CACHE_BYTES:
                break
            if Path(path).name not in keep:
                Path(path).unlink(missing_ok=True)
                total -= size

    def _input_cache_insert(self, request: dict, cache: Path) -> dict:
        incoming = self._attempt_path(request["incoming"])
        with tarfile.open(incoming) as archive:
            for member in archive.getmembers():
                target = self._cache_entry(cache, SHA256_PREFIX + member.name)
                if not member.isfile():
                    raise ValueError("Unexpected archive member")
                partial = target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.partial")
                with archive.extractfile(member) as source, partial.open("wb") as out:
                    shutil.copyfileobj(source, out, 1 << 20)
                if _file_digest(partial) != SHA256_PREFIX + member.name:
                    partial.unlink()
                    raise ValueError("Uploaded input checksum mismatch")
                partial.replace(target)
        incoming.unlink()
        return {"inserted": True}

    def _input_cache_materialize(self, request: dict, cache: Path) -> dict:
        destination = self._attempt_path(request["destination"])
        destination.mkdir()  # Refuse any existing destination.
        self.materialized.append(destination)
        for name, value in sorted(request["want"].items()):
            target = destination / name
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Unsafe input path: " + name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self._cache_entry(cache, value), target)
        return {"materialized": len(request["want"])}

    def _input_cache_copy(self, request: dict, cache: Path) -> dict:
        source, destination = Path(request["source"]), self._attempt_path(request["destination"])
        if not source.is_absolute() or source.resolve(strict=True) != source or not source.is_dir():
            raise ValueError("Input source must be an absolute real directory")
        if destination == source or source in destination.parents or destination in source.parents:
            raise ValueError("Input source and destination must be separate directories")
        files = self._input_copy_files(source, request["want"], cache)
        destination.mkdir()  # Refuse any existing destination.
        self.materialized.append(destination)  # Partial copies are removed too.
        for name, path, value in files:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            self._copy_input(path, target, value, name)
        return {"copied": len(files)}

    @staticmethod
    def _copy_input(path: Path, target: Path, value: str, name: str) -> None:
        # Hash the stream that is copied, so a concurrent edit cannot slip in.
        digest = hashlib.sha256()
        with path.open("rb") as original, target.open("xb") as copied:
            for block in iter(lambda: original.read(1 << 20), b""):
                digest.update(block)
                copied.write(block)
        if SHA256_PREFIX + digest.hexdigest() != value:
            raise ValueError("Input checksum mismatch: " + name)
        if _file_digest(target) != value:
            raise ValueError("Copied input checksum mismatch: " + name)

    def _input_copy_files(self, source: Path, want: dict, cache: Path) -> list:
        files = []
        for name, value in sorted(want.items()):
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts or not relative.parts or str(relative) != name:
                raise ValueError("Unsafe input path: " + name)
            self._cache_entry(cache, value)  # Validates the digest's form.
            path = source / relative
            if path.resolve(strict=True) != path or not path.is_file():
                raise ValueError("Input is not a regular non-symlink file: " + name)
            files.append((name, path, value))
        return files

    def _container_state(self, request: dict) -> dict:
        """Run state, health and (optionally) whether an owned container listens on a port.

        Listening is read from the container's own sockets: Docker accepts on a
        published port before the process inside listens.
        """
        container = request.get("container")
        with self.guard:
            if container not in self.containers:
                raise ValueError("Container is not owned by this attempt")
        result = subprocess.run(["docker", "inspect", "--format",
                                 "{{.State.Pid}} {{.State.Running}} {{if .State.Health}}{{.State.Health.Status}}{{end}}", container],
                                capture_output=True, text=True, timeout=10)
        if result.returncode:
            return {"exists": False}
        fields = result.stdout.split()
        state = {"exists": True, "running": fields[1] == "true", "health": fields[2] if len(fields) > 2 else None}
        port = request.get("port")
        if port is not None and state["running"]:
            hexport = "%04X" % int(port)
            state["listening"] = False
            for table in ("tcp", "tcp6"):
                try:
                    rows = Path(f"/proc/{int(fields[0])}/net/{table}").read_text().splitlines()[1:]
                except OSError:
                    continue
                if any(row.split()[1].rsplit(":", 1)[1] == hexport and row.split()[3] == "0A" for row in rows):
                    state["listening"] = True
        return state

    def _watcher(self, request: dict) -> dict:
        """Copy the collector watcher for ``key`` into this attempt, building it once per host.

        The cache under ``<work_root>/watcher/<key>`` is shared by attempts; a
        missing build is reported until the caller uploads ``incoming`` sources.
        """
        key = request.get("key")
        if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
            raise ValueError("Invalid watcher key")
        built = self._shared("watcher") / key / "launcher"
        if not built.is_file() and request.get("incoming"):
            self._build_watcher(built, request["incoming"], key)
        if not built.is_file():
            return {"missing": True}
        # It is executed as this user: only a build this user made may be used.
        private_directory(built.parent, create=False)
        info = os.lstat(built)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise PermissionError(f"{built} is not a regular file owned by uid {os.getuid()} and writable only by it")
        target = attempt_tools(self.root) / "launcher"
        target.parent.mkdir(mode=0o700, exist_ok=True)
        shutil.copyfile(built, target)
        target.chmod(0o755)
        return {"sha256": _file_digest(target)}

    def _build_watcher(self, built: Path, incoming_name: str, key: str) -> None:
        if not hasattr(tarfile, "data_filter"):
            raise ValueError(
                "Safe watcher source extraction requires tarfile.data_filter; upgrade to "
                "Python 3.10.12+, 3.11.4+, 3.12+ or an interpreter with the equivalent security backport."
            )
        incoming = self.root / Path(incoming_name).name
        work = built.parent.with_name(f"{key}.{os.getpid()}.{threading.get_ident()}.build")
        self.materialized.append(work)  # Failed or interrupted builds belong to cleanup too.
        shutil.rmtree(work, ignore_errors=True)
        with tarfile.open(incoming) as archive:
            archive.extractall(work, filter="data")
        incoming.unlink()
        # The collector's Linux library is every C source except the Windows and macOS ones.
        sources = sorted(str(p.relative_to(work)) for p in (work / "collector/c/src").glob("*.c")
                         if not p.name.endswith(("_windows.c", "_macos.c")))
        header_options = []
        resolver = work / "collector/tools/nvml_header.py"
        if resolver.is_file():
            try:
                header = runpy.run_path(str(resolver))["include_dir"](work / "build")
            except (OSError, RuntimeError) as exc:
                raise RuntimeError(
                    "Cannot prepare the NVML build header: allow access to developer.download.nvidia.com "
                    f"or set OVPC_NVML_INCLUDE_DIR on this worker to the pinned header directory. {exc}"
                ) from exc
            header_options = ["-I", str(header)]
        try:
            with self.guard:
                if self.stopped.is_set() or self.quiescing:
                    raise RuntimeError("Watcher build cannot start after shutdown")
                name = f"watcher-build-{key}-{len(self.processes)}"
                self._spawn({"name": name, "argv": [
                    "cc", "-std=gnu11", "-O2", "-DNDEBUG", "-DOVPC_BUILDING", "-DOVPERF_METADATA_PREFIX=\"runtime\"",
                    "-I", "collector/c/include", "-I", "collector/c/src", "-I", "collector/third_party",
                    *header_options, "launcher.c", *sources, "-ldl", "-lpthread", "-lm", "-o", "launcher",
                ]}, cwd=work)
                process = self.processes[name]
        except FileNotFoundError as exc:
            raise RuntimeError(f"Building the collector watcher needs a C compiler (cc): {exc}") from exc
        try:
            process.wait(timeout=600)
        except subprocess.TimeoutExpired:
            self._signal_group(name, signal.SIGKILL)
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                with self.guard:
                    self._cleanup_error(name, "compiler did not exit after SIGKILL")
            raise
        if process.returncode:
            error = (self.root / f"{name}.stderr.log").read_text(errors="replace")[-2000:]
            raise RuntimeError(f"Collector watcher build failed: {error}")
        with self.guard:
            if self.stopped.is_set() or self.quiescing:
                raise RuntimeError("Watcher build cannot publish after shutdown")
            private_directory(built.parent)
            (work / "launcher").chmod(0o700)  # The compiler honours the umask, which may be group-writable.
            os.replace(work / "launcher", built)  # Atomic: concurrent builds of one key are identical.
        shutil.rmtree(work, ignore_errors=True)

    helpers = {"clock_listen": _clock_listen, "clock_exchange": _clock_exchange, "clock_track": _clock_track,
               "input_cache": _input_cache, "container_state": _container_state, "watcher": _watcher}

    def _state(self) -> dict:
        return {
            "schema_version": 1, "run_id": self.run_id, "pid": os.getpid(),
            "monotonic_s": time.monotonic(), "stopped": self.stopped.is_set(),
            "cleanup_complete": self.cleaned.is_set(),
            "quiesced": self.quiesced,
            "quiesce_bound_s": self._quiesce_bound_s(),
            "cleanup_bound_s": self._quiesce_bound_s() + 2 * (5 * len(self.containers) + self._docker_bound_s(True)),
            "reason": self.reason, "cleanup_errors": list(self.cleanup_errors),
            "cleanup_attempts": list(self.cleanup_attempts),
            "containers": sorted(self.containers),
            "processes": {name: {"pid": p.pid, "host_start_ticks": self.process_start.get(name), "returncode": p.poll()}
                          for name, p in self.processes.items()},
        }

    def _write_state(self) -> None:
        temporary = self.root / "state.json.tmp"
        temporary.write_text(json.dumps(self._state(), indent=2))
        temporary.replace(self.root / "state.json")


def rpc(root: Path, payload: dict, timeout: float = 10) -> dict:
    encoded = json.dumps(payload).encode() + b"\n"
    if len(encoded) > MAX_REQUEST:
        raise ValueError("Supervisor request too large")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        client.connect(str(control_socket(root)))
        client.sendall(encoded)
        stream = client.makefile("rb")
        response = json.loads(stream.readline(MAX_REQUEST + 1))
    if "error" in response:
        raise RuntimeError(response["error"])
    return response


def serve(root: Path, run_id: str, resources: list[str], lease_s: float, run_s: float, *, owner_label: str = OWNER_LABEL, container_prefix: str = "ovperf") -> None:
    supervisor = Supervisor(root, run_id, resources, lease_s=lease_s, run_s=run_s,
                            owner_label=owner_label, container_prefix=container_prefix)
    supervisor.start()

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(5)
            try:
                data = self.rfile.readline(MAX_REQUEST + 1)
                if len(data) > MAX_REQUEST:
                    raise ValueError("Supervisor request too large")
                value = json.loads(data)
                if not isinstance(value, dict):
                    raise ValueError("Request must be an object")
                response = supervisor.dispatch(value)
            except Exception as exc:
                response = {"error": f"{type(exc).__name__}: {exc}"}
            self.wfile.write(json.dumps(response).encode() + b"\n")

    class Server(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True

    try:
        server = Server(str(control_socket(root)), Handler)
    except BaseException:
        supervisor.cleanup()
        raise
    os.chmod(control_socket(root), 0o600)
    server.timeout = .1
    def interrupted(signum, frame):
        supervisor.reason = "supervisor_signal"
        supervisor.stopped.set()
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        while not supervisor.stopped.is_set():
            server.handle_request()
    finally:
        server.server_close()
        supervisor.cleanup()


def bundle_info() -> dict:
    return {"protocol_version": PROTOCOL_VERSION,
            "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "capabilities": list(CAPABILITIES)}


def _network_counters(lines: list[str]) -> dict:
    counters = {"rx": {"bytes": 0, "packets": 0}, "tx": {"bytes": 0, "packets": 0}}
    for line in lines:
        name, values = line.split(":", 1)
        if name.strip() != "lo":
            values = values.split()
            for direction, offset in (("rx", 0), ("tx", 8)):
                counters[direction]["bytes"] += int(values[offset])
                counters[direction]["packets"] += int(values[offset + 1])
    return counters
def sample_network(pid: int, output: Path, period: float, deadline: float, start_ticks: str | None = None) -> None:
    """Interface byte counters of ``pid``'s network namespace, read from the host until it exits.

    Readable without privileges; loopback is excluded. SIGTERM records a final read.
    ``start_ticks`` is the process's expected start time: another process that
    took over the PID is refused rather than measured.
    """
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    ticks = process_start_ticks(pid)
    if start_ticks is not None and ticks != start_ticks:
        sys.exit(f"Process {pid} is no longer the expected process")
    end_at = time.monotonic() + deadline
    with open_output(output) as out:
        while ticks is not None:
            start = time.monotonic_ns()
            try:
                lines = Path(f"/proc/{pid}/net/dev").read_text().splitlines()[2:]
            except OSError:
                return
            end = time.monotonic_ns()
            if process_start_ticks(pid) != ticks:
                return  # The process exited; its PID may already be reused.
            counters = _network_counters(lines)
            out.write(json.dumps({"start_ns": start, "end_ns": end, "pid": pid, "pid_start_ticks": ticks,
                                  "counters": counters}) + "\n")
            out.flush()
            if stop.is_set() or time.monotonic() >= end_at:
                return
            stop.wait(period)


NETLINK_SOCK_DIAG, SOCK_DIAG_BY_FAMILY, INET_DIAG_INFO, TCP_ESTABLISHED = 4, 20, 2, 1
TCP_RESCAN_S = 2.0  # Unknown sockets of this user trigger at most one ownership rescan per this many seconds.
CLONE_NEWNET = 0x40000000


def _setns(fd: int) -> None:
    """Move this thread into the network namespace ``fd`` refers to (``os.setns`` from Python 3.12, else libc's)."""
    if hasattr(os, "setns"):
        os.setns(fd, CLONE_NEWNET)
        return
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.setns(fd, CLONE_NEWNET) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


@contextlib.contextmanager
def network_namespace(path: str | None):
    """Run the block in the network namespace at ``path`` (``/proc/<pid>/ns/net``), then return to this one; ``None``
    stays here. Entering another namespace needs CAP_SYS_ADMIN. A netlink socket opened inside keeps dumping that
    namespace's sockets, so a dump is consumed inside the block."""
    if path is None:
        yield
        return
    home, target = os.open("/proc/self/ns/net", os.O_RDONLY), None
    try:
        target = os.open(path, os.O_RDONLY)
        _setns(target)
        try:
            yield
        finally:
            _setns(home)
    finally:
        os.close(home)
        if target is not None:
            os.close(target)


def owner_namespaces(owners: dict[str, list]) -> dict[int, str]:
    """The network namespaces of the owners' live root processes, by namespace inode, each to a ``/proc/<pid>/ns/net``
    path that enters it. A root that exited, or was replaced under its pid, has none."""
    found: dict[int, str] = {}
    for processes in owners.values():
        for pid, ticks in processes:
            path = f"/proc/{int(pid)}/ns/net"
            try:
                inode = os.stat(path).st_ino
            except OSError:
                continue
            if process_start_ticks(int(pid)) == str(ticks):
                found.setdefault(inode, path)
    return found


def _endpoint(family: int, raw: bytes, port: int) -> str:
    address = socket.inet_ntop(family, raw[:4] if family == socket.AF_INET else raw[:16])
    return f"{address.removeprefix('::ffff:') if '.' in address else address}:{port}"


def _diag_dump(request: bytes):
    """Each message of one sock_diag dump (``request``, after the netlink header) as ``(data, body, end)``: the
    buffer, the offset of the message's body and of its end."""
    with socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, NETLINK_SOCK_DIAG) as sock:
        sock.sendto(struct.pack("=IHHII", 16 + len(request), SOCK_DIAG_BY_FAMILY, 0x301, 1, 0) + request, (0, 0))
        while True:
            data, offset = sock.recv(1 << 17), 0
            while offset + 16 <= len(data):
                length, kind = struct.unpack_from("=IH", data, offset)
                if kind == 3:  # NLMSG_DONE
                    return
                if kind == 2:  # NLMSG_ERROR
                    error = -struct.unpack_from("=i", data, offset + 16)[0]
                    if error:
                        raise OSError(error, os.strerror(error))
                    return
                yield data, offset + 16, offset + length
                offset += (length + 3) & ~3


def _attributes(data: bytes, start: int, end: int):
    """``(kind, payload offset, payload size)`` of each netlink attribute in ``data[start:end]``."""
    while start + 4 <= end:
        size, kind = struct.unpack_from("=HH", data, start)
        if size < 4:
            return
        yield kind, start + 4, size - 4
        start += (size + 3) & ~3


INET_DIAG_NOCOOKIE = 0xFFFFFFFF  # Both halves of ``idiag_cookie`` when the kernel gives a socket none.


def _diag_cookie(data: bytes, body: int) -> int | None:
    """The socket's cookie from an ``inet_diag_msg`` at ``body``: ``idiag_cookie`` (bytes 40-47 of its
    ``inet_diag_sockid``, which starts 4 bytes in), two native-endian 32-bit halves, low first. It is the value
    ``bpf_get_socket_cookie`` returns for the same socket, so it joins a traced flow to the socket's inode, and
    through the inode to the process holding it. ``None`` when the kernel gave none."""
    low, high = struct.unpack_from("=II", data, body + 44)
    if low == high == INET_DIAG_NOCOOKIE:
        return None
    return low | high << 32


def _inet_diag(protocol: int, states: int, extensions: int, *, cookies: bool = False):
    """``(local, peer, inode, uid, data, attributes start, end)`` of every socket of ``protocol`` in ``states``, and
    with ``cookies`` each socket's cookie (``_diag_cookie``) after them: the dump carries it whatever is asked for.
    Off by default so that the TCP sampler's rows keep their shape."""
    for family in (socket.AF_INET, socket.AF_INET6):
        request = struct.pack("=BBBBI", family, protocol, extensions, 0, states) + bytes(48)
        for data, body, end in _diag_dump(request):
            sport, dport = struct.unpack_from(">HH", data, body + 4)
            uid, inode = struct.unpack_from("=II", data, body + 64)
            row = (_endpoint(family, data[body + 8:body + 24], sport),
                   _endpoint(family, data[body + 24:body + 40], dport), inode, uid, data, body + 72, end)
            yield (*row, _diag_cookie(data, body)) if cookies else row


def tcp_diag() -> list[tuple[str, str, int, int, int, int]]:
    """Every established TCP socket of this network namespace, as ``(local, peer, inode, uid, bytes_acked,
    bytes_received)``, from one sock_diag (inet_diag) netlink dump per family with each socket's ``tcp_info``.

    Unprivileged: the kernel reports every socket's counters (but not its owning process) to any user.
    IPv4-mapped IPv6 addresses are written as IPv4, so both ends of a dual-stack connection match.
    """
    found = []
    for local, peer, inode, uid, data, start, end in _inet_diag(socket.IPPROTO_TCP, 1 << TCP_ESTABLISHED, 1 << (INET_DIAG_INFO - 1)):
        for kind, at, size in _attributes(data, start, end):
            if kind == INET_DIAG_INFO and size >= 136:  # tcp_info: bytes_acked at 120, bytes_received at 128
                found.append((local, peer, inode, uid, *struct.unpack_from("=QQ", data, at + 120)))
                break
    return found


def udp_diag() -> list[tuple[str, str, int]]:
    """Every UDP socket of this network namespace as ``(local, peer, inode)``; an unconnected socket's peer is a
    wildcard (``0.0.0.0:0``). UDP keeps no byte counters per socket: only who holds which address is known."""
    return [(local, peer, inode) for local, peer, inode, *_ in _inet_diag(socket.IPPROTO_UDP, 0xFFFFFFFF, 0)]


UNIX_DIAG_PEER, UDIAG_SHOW_PEER = 2, 4


def unix_diag() -> list[tuple[int, int]]:
    """Every connected unix-domain socket of this network namespace as ``(inode, peer inode)`` (sock_diag
    unix_diag with ``UNIX_DIAG_PEER``). Unprivileged; no byte counters exist for them."""
    found = []
    for data, body, end in _diag_dump(struct.pack("=BBHIIIII", socket.AF_UNIX, 0, 0, 0xFFFFFFFF, 0, UDIAG_SHOW_PEER, 0, 0)):
        inode = struct.unpack_from("=I", data, body + 4)[0]
        for kind, at, size in _attributes(data, body + 16, end):
            if kind == UNIX_DIAG_PEER and size >= 4:
                peer = struct.unpack_from("=I", data, at)[0]
                if peer:
                    found.append((inode, peer))
    return found


# The eBPF flow tracer. Two cgroup_skb programs, assembled below by hand and loaded through the raw bpf() system call
# with ctypes (no compiler, no libbpf, nothing built or installed on the host), are linked at the cgroup v2 root, one
# per direction. Every packet of every local socket, TCP or UDP, connected or not and however short-lived, adds its
# bytes to a hash entry keyed by the socket's cgroup (``bpf_skb_cgroup_id``: its container), the socket's cookie and its
# tuple. The links are held only as file descriptors, never pinned, so the programs detach when this process dies,
# however it dies. Any failure is a ``FlowError`` naming its stage; the sock_diag sampler never depends on this.

BPF_SYSCALL = {"x86_64": 321, "aarch64": 280}  # __NR_bpf. GB200 and Grace hosts are aarch64; bpf_attr is the same on both.
(BPF_MAP_CREATE, BPF_MAP_LOOKUP_ELEM, BPF_MAP_UPDATE_ELEM, BPF_MAP_DELETE_ELEM, BPF_MAP_GET_NEXT_KEY,
 BPF_PROG_LOAD) = range(6)
BPF_PROG_GET_FD_BY_ID, BPF_OBJ_GET_INFO_BY_FD, BPF_MAP_LOOKUP_AND_DELETE_ELEM = 13, 15, 21
BPF_MAP_LOOKUP_BATCH, BPF_LINK_CREATE, BPF_ENABLE_STATS = 24, 28, 32
BPF_MAP_TYPE_HASH, BPF_MAP_TYPE_ARRAY, BPF_PROG_TYPE_CGROUP_SKB = 1, 2, 8
BPF_CGROUP_INET_INGRESS, BPF_CGROUP_INET_EGRESS = 0, 1
BPF_F_NO_PREALLOC, BPF_NOEXIST, BPF_STATS_RUN_TIME = 1, 1, 0
# The helpers the programs call (include/uapi/linux/bpf.h). Only skb-based ones: ``bpf_get_current_cgroup_id`` (80)
# is never used, because ingress runs in softirq and egress can run from a timer, where "current" is whatever task
# the packet interrupted; ``bpf_skb_cgroup_id`` and ``bpf_get_socket_cookie`` read the packet's own socket.
HELPER_MAP_LOOKUP, HELPER_MAP_UPDATE, HELPER_KTIME_GET_NS = 1, 2, 5
HELPER_SKB_LOAD_BYTES, HELPER_GET_SOCKET_COOKIE, HELPER_SKB_CGROUP_ID = 26, 46, 79
# Linux errno values, the same on every architecture the tracer runs on. ENOTSUPP is the kernel's own, which bpf()
# can return to user space.
EPERM, ENOENT, ENOSYS, EINVAL, ENOSPC, EOPNOTSUPP, ENOTSUPP = 1, 2, 38, 22, 28, 95, 524
UNSUPPORTED = (EINVAL, EOPNOTSUPP, ENOTSUPP)

CGROUP_ROOT = Path("/sys/fs/cgroup")
FLOW_MAX_ENTRIES = 131072  # Allocated as used (BPF_F_NO_PREALLOC): an idle host costs nothing.
FLOW_OVERFLOW_ENTRIES = 16384
FLOW_OTHER_ENTRIES = 4096
# A flow whose last packet is older than this is deleted from the map after a read, its totals kept here: without it,
# every DNS query, probe and short HTTP call on the host would stay keyed, and a 3-hour run would fill the map. Every
# read walks every live entry, so the idle time sets the map's size and the read's cost: most entries are short
# connections waiting it out (evictions per read x idle time / period). The kernel deletes and returns an entry in one
# call (5.14), so a packet racing the delete is still counted and the idle time can be short. Without that call a
# racing packet is lost, so there an entry waits ``FLOW_PLAIN_IDLE_S``, which only a long-idle flow can reach.
FLOW_IDLE_S = 5.0
FLOW_PLAIN_IDLE_S = 30.0
# At most this many idle entries are evicted per read, the longest idle first; the rest wait for the next reads. Each
# eviction is one system call, and a burst of short connections goes idle together: evicting tens of thousands at
# once would stall that read. A map more than half full evicts every idle entry at once instead.
FLOW_EVICT_PER_READ = 2048
VERIFIER_LOG_BYTES = 64 << 10
VERIFIER_LOG_TAIL = 4 << 10

# The flow key: u64 cgroup, u64 socket cookie, u8 family (4 or 6), u8 protocol, u8 direction (0 egress, 1 ingress),
# a pad byte, the local then remote port in network byte order, the local then remote address (IPv4 in the first 4
# bytes). The value: u64 payload bytes, wire bytes (from the IP header on), packets, first and last ``bpf_ktime_get_ns``
# (CLOCK_MONOTONIC, the read brackets' clock). The overflow key keeps the cgroup, family, protocol, direction and remote
# address: no ports, no cookie, so a few entries hold whatever a full flows map could not.
FLOW_KEY = struct.Struct("=QQBBBx2s2s16s16s")
FLOW_VALUE = struct.Struct("=QQQQQ")
OVERFLOW_KEY = struct.Struct("=QBBB5x16s")
OTHER_VALUE = struct.Struct("=QQ")  # wire bytes, packets of what is neither TCP nor UDP, per cgroup
DROPS_VALUE = struct.Struct("=QQQQ")  # packets and wire bytes neither map could hold, parse misses, other-map misses
EGRESS, INGRESS = 0, 1
DIRECTIONS = ("egress", "ingress")
PROTOCOLS = {socket.IPPROTO_TCP: "tcp", socket.IPPROTO_UDP: "udp"}


class FlowError(Exception):
    """Why the eBPF flow tracer could not start or keep reading: ``stage`` (``feature``, ``map_create``,
    ``prog_load``, ``attach`` or ``read``), the ``errno`` (``None`` when no system call failed), a message and, for
    a program the verifier rejected, the tail of its log. ``record()`` is the ``flow_error`` line that says so."""

    def __init__(self, stage: str, errno: int | None, message: str, verifier_log: str = ""):
        super().__init__(f"{stage}: {message}")
        self.stage, self.errno, self.message, self.verifier_log = stage, errno, message, verifier_log

    def record(self) -> dict:
        return {"flow_error": {"stage": self.stage, "errno": self.errno, "message": self.message,
                               "verifier_log": self.verifier_log[-VERIFIER_LOG_TAIL:]}}


def _failed(stage: str, error: OSError, what: str, verifier_log: str = "") -> FlowError:
    return FlowError(stage, error.errno, f"{what}: {error.strerror or error}", verifier_log)


# The instruction set, as much of it as the programs use (Documentation/bpf/standardization/instruction-set.rst).
BPF_LD, BPF_LDX, BPF_ST, BPF_STX, BPF_ALU, BPF_JMP, BPF_ALU64 = 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x07
BPF_W, BPF_H, BPF_B, BPF_DW = 0x00, 0x08, 0x10, 0x18
BPF_IMM, BPF_MEM, BPF_ATOMIC = 0x00, 0x60, 0xC0
BPF_K, BPF_X, BPF_TO_BE = 0x00, 0x08, 0x08
BPF_ADD, BPF_SUB, BPF_MUL, BPF_AND, BPF_LSH, BPF_RSH, BPF_MOV, BPF_END = 0x00, 0x10, 0x20, 0x50, 0x60, 0x70, 0xB0, 0xD0
BPF_JA, BPF_JEQ, BPF_JNE, BPF_JLT, BPF_CALL, BPF_EXIT = 0x00, 0x10, 0x50, 0xA0, 0x80, 0x90
BPF_PSEUDO_MAP_FD = 1
SIZES = {1: BPF_B, 2: BPF_H, 4: BPF_W, 8: BPF_DW}
INSTRUCTION = struct.Struct("<BBhi")  # opcode, dst | src << 4 (little-endian bitfields), offset, immediate


class Assembler:
    """A BPF instruction encoder with labels. Each method appends one instruction (``ld_imm64`` two slots); a jump
    names its target label, resolved by ``assemble`` into the offset from the next instruction. The register byte is
    laid out for little-endian hosts, which x86_64 and aarch64 both are."""

    def __init__(self):
        self.code: list[list] = []
        self.labels: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self.code)

    def emit(self, opcode: int, dst: int = 0, src: int = 0, offset: int | str = 0, imm: int = 0) -> None:
        self.code.append([opcode, dst, src, offset, imm])

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"label {name} defined twice")
        self.labels[name] = len(self.code)

    def mov(self, dst: int, imm: int) -> None:
        self.emit(BPF_ALU64 | BPF_MOV | BPF_K, dst, imm=imm)

    def mov_reg(self, dst: int, src: int) -> None:
        self.emit(BPF_ALU64 | BPF_MOV | BPF_X, dst, src)

    def alu(self, op: int, dst: int, imm: int) -> None:
        self.emit(BPF_ALU64 | op | BPF_K, dst, imm=imm)

    def alu_reg(self, op: int, dst: int, src: int) -> None:
        self.emit(BPF_ALU64 | op | BPF_X, dst, src)

    def to_be(self, dst: int, bits: int) -> None:
        """``dst`` from host to network byte order, its low ``bits`` kept (a swap on little-endian hosts)."""
        self.emit(BPF_ALU | BPF_END | BPF_TO_BE, dst, imm=bits)

    def load(self, size: int, dst: int, src: int, offset: int) -> None:
        self.emit(BPF_LDX | BPF_MEM | SIZES[size], dst, src, offset)

    def store(self, size: int, dst: int, offset: int, src: int) -> None:
        self.emit(BPF_STX | BPF_MEM | SIZES[size], dst, src, offset)

    def store_imm(self, size: int, dst: int, offset: int, imm: int) -> None:
        self.emit(BPF_ST | BPF_MEM | SIZES[size], dst, offset=offset, imm=imm)

    def atomic_add(self, dst: int, offset: int, src: int) -> None:
        """``lock *(u64 *)(dst + offset) += src`` (the instruction older kernels call XADD)."""
        self.emit(BPF_STX | BPF_ATOMIC | BPF_DW, dst, src, offset, BPF_ADD)

    def jump(self, label: str) -> None:
        self.emit(BPF_JMP | BPF_JA, offset=label)

    def jump_if(self, op: int, dst: int, imm: int, label: str) -> None:
        self.emit(BPF_JMP | op | BPF_K, dst, offset=label, imm=imm)

    def jump_if_reg(self, op: int, dst: int, src: int, label: str) -> None:
        self.emit(BPF_JMP | op | BPF_X, dst, src, label)

    def call(self, helper: int) -> None:
        self.emit(BPF_JMP | BPF_CALL, imm=helper)

    def exit(self) -> None:
        self.emit(BPF_JMP | BPF_EXIT)

    def load_map(self, dst: int, fd: int) -> None:
        """``dst = map`` by file descriptor (``BPF_PSEUDO_MAP_FD``): the kernel replaces the fd with the map."""
        self.emit(BPF_LD | BPF_DW | BPF_IMM, dst, BPF_PSEUDO_MAP_FD, imm=fd)
        self.emit(0, imm=0)  # The upper half of the 64-bit immediate.

    def assemble(self) -> bytes:
        out = []
        for at, (opcode, dst, src, offset, imm) in enumerate(self.code):
            if isinstance(offset, str):
                if offset not in self.labels:
                    raise ValueError(f"jump to undefined label {offset}")
                offset = self.labels[offset] - at - 1
            out.append(INSTRUCTION.pack(opcode, dst | src << 4, offset, imm))
        return b"".join(out)


# Field offsets of the UAPI contexts the programs read: ``struct __sk_buff`` (stable across kernels: the kernel
# rewrites each access to the real sk_buff) and the ``struct bpf_sock`` that ``skb->sk`` points to.
SKB_LEN, SKB_PROTOCOL, SKB_GSO_SEGS, SKB_SK = 0, 16, 164, 168
SOCK_SRC_IP4, SOCK_SRC_IP6, SOCK_SRC_PORT, SOCK_DST_PORT, SOCK_DST_IP4, SOCK_DST_IP6 = 24, 28, 44, 48, 52, 56
# Where the key's fields are, and the program's stack (offsets from r10, the frame pointer).
KEY_FAMILY, KEY_PROTOCOL, KEY_DIRECTION, KEY_LOCAL_PORT, KEY_REMOTE_PORT, KEY_LOCAL, KEY_REMOTE = 16, 17, 18, 20, 22, 24, 40
STACK_KEY, STACK_VALUE, STACK_HEADER, STACK_L4, STACK_OVERFLOW_KEY = -56, -96, -136, -152, -184
STACK_OTHER_KEY, STACK_DROPS_KEY, STACK_OTHER_VALUE = -192, -200, -216
STACK_PAYLOAD, STACK_WIRE, STACK_SEGMENTS, STACK_NOW = -224, -232, -240, -248
DROPS_MAP_FULL, DROPS_MAP_FULL_BYTES, DROPS_PARSE, DROPS_OTHER_FULL = 0, 8, 16, 24


def flow_program(direction: int, maps: dict[str, int]) -> bytes:
    """The cgroup_skb program for one ``direction`` (``EGRESS`` or ``INGRESS``) over the ``maps`` (``flows``,
    ``overflow``, ``other``, ``drops``: file descriptors). ``__sk_buff`` has no direction, so it is baked in: the
    two programs differ only in it and in which packet end is local.

    Per packet: the IP header is read by family, then the ports at the transport offset (and the TCP header length),
    each with a constant-length ``bpf_skb_load_bytes`` that fits the smallest valid packet -- never one long load,
    which fails on every packet shorter than it (pure ACKs, small UDP). ``skb->data`` is the network header in both
    directions here. Payload is ``len`` minus the headers; a GSO or GRO packet carries ``gso_segs`` segments and one
    header set, so it counts that many packets and that many headers on the wire. The tuple is the socket's own when
    it has a peer (TCP, connected UDP): packet headers are post-NAT on egress and de-NATed on ingress, so only the
    socket's tuple folds both directions into one flow and matches sock_diag's. Unconnected UDP (and a listener's
    handshake) has no peer, so its packets' tuple is used. The flow's entry is created on its first packet; when the
    map is full the bytes go to the overflow entry of the same cgroup and remote address, and only when that is
    full too are they counted as dropped. Neither TCP nor UDP (ICMP, a later fragment, an IPv6 extension header) is
    counted per cgroup in ``other``. It always returns 1: it never drops a packet."""
    flows, overflow, other, drops = maps["flows"], maps["overflow"], maps["other"], maps["drops"]
    local, remote = (KEY_LOCAL, KEY_REMOTE) if direction == EGRESS else (KEY_REMOTE, KEY_LOCAL)
    local_port, remote_port = ((KEY_LOCAL_PORT, KEY_REMOTE_PORT) if direction == EGRESS
                               else (KEY_REMOTE_PORT, KEY_LOCAL_PORT))  # Which packet end is this socket's.
    key, value, header, l4 = STACK_KEY, STACK_VALUE, STACK_HEADER, STACK_L4
    a = Assembler()
    a.mov_reg(6, 1)  # r6: the context, kept across helper calls (r1-r5 are not).
    for at in range(0, FLOW_KEY.size, 8):  # Every key byte is written: the map hashes the padding too.
        a.store_imm(8, 10, key + at, 0)
    a.load(4, 1, 6, SKB_PROTOCOL)  # Big-endian on the wire, loaded as is: compared against the swapped constant.
    a.jump_if(BPF_JEQ, 1, socket.htons(0x0800), "ipv4")
    a.jump_if(BPF_JEQ, 1, socket.htons(0x86DD), "ipv6")
    a.jump("other")

    a.label("ipv4")
    _load_bytes(a, False, header, 20)
    a.load(1, 7, 10, header)  # r7: the header length, IHL words.
    a.alu(BPF_AND, 7, 0x0F)
    a.alu(BPF_LSH, 7, 2)
    a.jump_if(BPF_JLT, 7, 20, "parse_miss")
    a.load(2, 1, 10, header + 6)  # A later fragment has no transport header to read ports from.
    a.to_be(1, 16)
    a.alu(BPF_AND, 1, 0x1FFF)
    a.jump_if(BPF_JNE, 1, 0, "other")
    a.load(1, 8, 10, header + 9)  # r8: the transport protocol.
    a.store_imm(1, 10, key + KEY_FAMILY, 4)
    a.load(4, 1, 10, header + 12)
    a.store(4, 10, key + local, 1)
    a.load(4, 1, 10, header + 16)
    a.store(4, 10, key + remote, 1)
    a.jump("transport")

    a.label("ipv6")
    _load_bytes(a, False, header, 40)
    a.mov(7, 40)
    a.load(1, 8, 10, header + 6)  # The next header; an extension header is not walked, it is counted as other.
    a.store_imm(1, 10, key + KEY_FAMILY, 6)
    for at in (0, 8):
        a.load(8, 1, 10, header + 8 + at)
        a.store(8, 10, key + local + at, 1)
        a.load(8, 1, 10, header + 24 + at)
        a.store(8, 10, key + remote + at, 1)

    a.label("transport")
    a.jump_if(BPF_JEQ, 8, socket.IPPROTO_TCP, "tcp")
    a.jump_if(BPF_JEQ, 8, socket.IPPROTO_UDP, "udp")
    a.jump("other")

    a.label("tcp")
    _load_bytes(a, True, l4, 13)  # The ports and the data offset: within any TCP header's 20 bytes.
    a.load(1, 1, 10, l4 + 12)
    a.alu(BPF_RSH, 1, 4)
    a.alu(BPF_LSH, 1, 2)
    a.jump_if(BPF_JLT, 1, 20, "parse_miss")
    a.alu_reg(BPF_ADD, 7, 1)  # r7: every header's length.
    a.store_imm(1, 10, key + KEY_PROTOCOL, socket.IPPROTO_TCP)
    a.jump("ports")

    a.label("udp")
    _load_bytes(a, True, l4, 4)
    a.alu(BPF_ADD, 7, 8)
    a.store_imm(1, 10, key + KEY_PROTOCOL, socket.IPPROTO_UDP)

    a.label("ports")  # Copied as bytes: they stay in network byte order.
    a.load(2, 1, 10, l4)
    a.store(2, 10, key + local_port, 1)
    a.load(2, 1, 10, l4 + 2)
    a.store(2, 10, key + remote_port, 1)
    a.load(8, 1, 6, SKB_SK)
    a.jump_if(BPF_JEQ, 1, 0, "keyed")
    a.load(2, 2, 1, SOCK_DST_PORT)  # A 16-bit load: the field is __be16 then padding since 6.x, __u32 before.
    a.jump_if(BPF_JEQ, 2, 0, "keyed")  # No peer: unconnected UDP, or a listener.
    a.store(2, 10, key + KEY_REMOTE_PORT, 2)
    a.load(4, 2, 1, SOCK_SRC_PORT)  # Host byte order, unlike dst_port.
    a.to_be(2, 16)
    a.store(2, 10, key + KEY_LOCAL_PORT, 2)
    a.load(1, 2, 10, key + KEY_FAMILY)
    a.jump_if(BPF_JEQ, 2, 6, "socket_ipv6")
    a.load(4, 2, 1, SOCK_SRC_IP4)  # A dual-stack socket's IPv4 packet: its IPv4 addresses are set too.
    a.store(4, 10, key + KEY_LOCAL, 2)
    a.load(4, 2, 1, SOCK_DST_IP4)
    a.store(4, 10, key + KEY_REMOTE, 2)
    a.jump("keyed")
    a.label("socket_ipv6")
    for at in range(0, 16, 4):  # 32-bit loads: the context allows no wider ones of these fields.
        a.load(4, 2, 1, SOCK_SRC_IP6 + at)
        a.store(4, 10, key + KEY_LOCAL + at, 2)
        a.load(4, 2, 1, SOCK_DST_IP6 + at)
        a.store(4, 10, key + KEY_REMOTE + at, 2)

    a.label("keyed")
    a.load(4, 1, 6, SKB_LEN)
    a.jump_if_reg(BPF_JLT, 1, 7, "parse_miss")
    a.mov_reg(2, 1)
    a.alu_reg(BPF_SUB, 2, 7)
    a.store(8, 10, STACK_PAYLOAD, 2)
    a.load(4, 3, 6, SKB_GSO_SEGS)  # 0 or 1 for a single packet.
    a.jump_if(BPF_JNE, 3, 0, "segments")
    a.mov(3, 1)
    a.label("segments")
    a.store(8, 10, STACK_SEGMENTS, 3)
    a.alu(BPF_SUB, 3, 1)  # wire = len + (segments - 1) * headers: one header set is in len already.
    a.alu_reg(BPF_MUL, 3, 7)
    a.alu_reg(BPF_ADD, 3, 1)
    a.store(8, 10, STACK_WIRE, 3)
    a.mov_reg(1, 6)
    a.call(HELPER_SKB_CGROUP_ID)
    a.store(8, 10, key, 0)
    a.mov_reg(1, 6)
    a.call(HELPER_GET_SOCKET_COOKIE)
    a.store(8, 10, key + 8, 0)
    a.store_imm(1, 10, key + KEY_DIRECTION, direction)
    a.call(HELPER_KTIME_GET_NS)
    a.store(8, 10, STACK_NOW, 0)
    for at, slot in ((0, STACK_PAYLOAD), (8, STACK_WIRE), (16, STACK_SEGMENTS)):  # The value a new entry starts at.
        a.load(8, 1, 10, slot)
        a.store(8, 10, value + at, 1)
    a.store(8, 10, value + 24, 0)
    a.store(8, 10, value + 32, 0)
    _lookup_or_insert(a, flows, key, value, "add")

    # The flows map is full: the overflow entry of this cgroup and remote address keeps the bytes attributed.
    okey = STACK_OVERFLOW_KEY
    for at in range(0, OVERFLOW_KEY.size, 8):
        a.store_imm(8, 10, okey + at, 0)
    a.load(8, 1, 10, key)
    a.store(8, 10, okey, 1)
    for at, field in enumerate((KEY_FAMILY, KEY_PROTOCOL, KEY_DIRECTION)):
        a.load(1, 1, 10, key + field)
        a.store(1, 10, okey + 8 + at, 1)
    for at in (0, 8):
        a.load(8, 1, 10, key + KEY_REMOTE + at)
        a.store(8, 10, okey + 16 + at, 1)
    _lookup_or_insert(a, overflow, okey, value, "add")
    _drops_entry(a, drops)  # Both maps are full: the loss is counted, never silent.
    a.load(8, 1, 10, STACK_SEGMENTS)
    a.atomic_add(0, DROPS_MAP_FULL, 1)
    a.load(8, 1, 10, STACK_WIRE)
    a.atomic_add(0, DROPS_MAP_FULL_BYTES, 1)
    a.jump("allow")

    a.label("add")  # r0: the flow's (or overflow's) value. Atomic: one entry can be updated on several CPUs.
    for at, slot in ((0, STACK_PAYLOAD), (8, STACK_WIRE), (16, STACK_SEGMENTS)):
        a.load(8, 1, 10, slot)
        a.atomic_add(0, at, 1)
    a.load(8, 1, 10, STACK_NOW)
    a.store(8, 0, 32, 1)  # A plain store: the newest of racing writers is as good as any.
    a.jump("allow")

    a.label("other")
    a.load(4, 1, 6, SKB_LEN)
    a.store(8, 10, STACK_OTHER_VALUE, 1)
    a.load(4, 1, 6, SKB_GSO_SEGS)
    a.jump_if(BPF_JNE, 1, 0, "other_segments")
    a.mov(1, 1)
    a.label("other_segments")
    a.store(8, 10, STACK_OTHER_VALUE + 8, 1)
    a.mov_reg(1, 6)
    a.call(HELPER_SKB_CGROUP_ID)
    a.store(8, 10, STACK_OTHER_KEY, 0)
    _lookup_or_insert(a, other, STACK_OTHER_KEY, STACK_OTHER_VALUE, "other_add")
    _count_drop(a, drops, DROPS_OTHER_FULL)
    a.label("other_add")
    for at in (0, 8):
        a.load(8, 1, 10, STACK_OTHER_VALUE + at)
        a.atomic_add(0, at, 1)
    a.jump("allow")

    a.label("parse_miss")
    _count_drop(a, drops, DROPS_PARSE)

    a.label("allow")
    a.mov(0, 1)
    a.exit()
    return a.assemble()


def _load_bytes(a: Assembler, transport: bool, to: int, size: int) -> None:
    """``bpf_skb_load_bytes(skb, offset, r10 + to, size)``, to ``parse_miss`` if the packet is shorter: from the
    packet's start (the IP header), or with ``transport`` from r7, the IP header's length."""
    a.mov_reg(1, 6)
    if transport:
        a.mov_reg(2, 7)
    else:
        a.mov(2, 0)
    a.mov_reg(3, 10)
    a.alu(BPF_ADD, 3, to)
    a.mov(4, size)
    a.call(HELPER_SKB_LOAD_BYTES)
    a.jump_if(BPF_JNE, 0, 0, "parse_miss")


def _lookup_or_insert(a: Assembler, fd: int, key: int, value: int, found: str) -> None:
    """Look ``key`` up in map ``fd`` and go to ``found`` with r0 its value; else insert ``value`` (``BPF_NOEXIST``)
    and allow the packet. If the insert fails, look up again (another CPU may have inserted the same key meanwhile),
    and fall through only if the key is still absent: the map is full."""
    for attempt in range(2):
        a.load_map(1, fd)
        a.mov_reg(2, 10)
        a.alu(BPF_ADD, 2, key)
        a.call(HELPER_MAP_LOOKUP)
        a.jump_if(BPF_JNE, 0, 0, found)
        if attempt:
            return
        a.load_map(1, fd)
        a.mov_reg(2, 10)
        a.alu(BPF_ADD, 2, key)
        a.mov_reg(3, 10)
        a.alu(BPF_ADD, 3, value)
        a.mov(4, BPF_NOEXIST)
        a.call(HELPER_MAP_UPDATE)
        a.jump_if(BPF_JEQ, 0, 0, "allow")


def _drops_entry(a: Assembler, drops: int) -> None:
    """r0 = the drops counters (array entry 0); allow the packet if the lookup failed, which it cannot."""
    a.store_imm(4, 10, STACK_DROPS_KEY, 0)
    a.load_map(1, drops)
    a.mov_reg(2, 10)
    a.alu(BPF_ADD, 2, STACK_DROPS_KEY)
    a.call(HELPER_MAP_LOOKUP)
    a.jump_if(BPF_JEQ, 0, 0, "allow")


def _count_drop(a: Assembler, drops: int, counter: int) -> None:
    _drops_entry(a, drops)
    a.mov(1, 1)
    a.atomic_add(0, counter, 1)
    a.jump("allow")


class Bpf:
    """The ``bpf()`` system call, through ctypes (``syscall(__NR_bpf, cmd, &attr, size)``), and the map and
    program commands the tracer uses. Every attribute block is 128 zeroed bytes: shorter than a newer kernel's
    ``union bpf_attr`` is fine, and an older kernel accepts a longer one whose tail is zero.

    ``syscall(command, attr)`` can be replaced (tests): it gets the ctypes buffer, returns the call's result and
    raises ``OSError`` on failure, and may write into the buffer (counts, info lengths) as the kernel does. Pointers
    in an attribute block are addresses of ctypes buffers in this process. ``close`` and ``open_dir`` are the file
    descriptor operations the tracer uses, replaceable likewise."""

    ATTR_SIZE = 128

    def __init__(self, syscall=None, *, machine: str | None = None, close=os.close, open_dir=None):
        import ctypes
        self._ctypes = ctypes
        if syscall is None:
            machine = machine or os.uname().machine
            if machine not in BPF_SYSCALL:
                raise FlowError("feature", ENOSYS, f"no bpf() system call number is known for {machine}")
            syscall = self._libc_syscall(BPF_SYSCALL[machine])
        self.syscall, self.close = syscall, close
        self.open_dir = open_dir or (lambda path: os.open(path, os.O_RDONLY | os.O_DIRECTORY))

    def _libc_syscall(self, number: int):
        ctypes = self._ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        function = libc.syscall
        function.restype = ctypes.c_long

        def call(command: int, attr) -> int:
            result = function(ctypes.c_long(number), ctypes.c_long(command), ctypes.c_void_p(ctypes.addressof(attr)),
                              ctypes.c_uint(ctypes.sizeof(attr)))
            if result < 0:
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error))
            return result
        return call

    def buffer(self, data: bytes | int):
        """A ctypes buffer the kernel can read or write: ``data``'s bytes, or that many zeroed bytes."""
        return self._ctypes.create_string_buffer(data, len(data)) if isinstance(data, bytes) else \
            self._ctypes.create_string_buffer(data)

    def address(self, buffer) -> int:
        return 0 if buffer is None else self._ctypes.addressof(buffer)

    def call(self, command: int, layout: str, *values) -> tuple[int, bytes]:
        """``bpf(command)`` with ``values`` packed by ``layout`` at the start of the attribute block; the result
        and the block as the call left it (also on a failure, as the error's ``attr``)."""
        attr = self.buffer(self.ATTR_SIZE)
        struct.pack_into(layout, attr, 0, *values)
        try:
            result = self.syscall(command, attr)
        except OSError as error:
            error.attr = attr.raw  # A batch lookup's last call fails with ENOENT and still returns entries.
            raise
        return result, attr.raw

    def map_create(self, kind: int, key_size: int, value_size: int, entries: int, flags: int = 0,
                   name: bytes = b"") -> int:
        return self.call(BPF_MAP_CREATE, "=IIIIIII16s", kind, key_size, value_size, entries, flags, 0, 0, name)[0]

    def prog_load(self, insns: bytes, attach_type: int, name: bytes, log_size: int = 0) -> int:
        """Load a cgroup_skb program for ``attach_type`` (its ``expected_attach_type``, so that linking it there can
        never fail on a mismatch). With ``log_size`` the verifier's log is asked for (``log_level`` 1) and, on a
        rejection, attached to the ``OSError`` as ``verifier_log``."""
        code, license_ = self.buffer(insns), self.buffer(b"Apache-2.0\0")  # It calls no GPL-only helper.
        log = self.buffer(log_size) if log_size else None
        try:
            fd = self.call(BPF_PROG_LOAD, "=IIQQIIQII16sII", BPF_PROG_TYPE_CGROUP_SKB, len(insns) // 8,
                           self.address(code), self.address(license_), 1 if log_size else 0, log_size,
                           self.address(log), 0, 0, name, 0, attach_type)[0]
        except OSError as error:
            error.verifier_log = log.value.decode(errors="replace") if log is not None else ""
            raise
        return fd

    def link_create(self, prog_fd: int, target_fd: int, attach_type: int) -> int:
        return self.call(BPF_LINK_CREATE, "=IIII", prog_fd, target_fd, attach_type, 0)[0]

    def _element(self, command: int, fd: int, key: bytes | None, value, flags: int = 0) -> int:
        key_buffer = self.buffer(key) if key is not None else None
        return self.call(command, "=I4xQQQ", fd, self.address(key_buffer), self.address(value), flags)[0]

    def lookup(self, fd: int, key: bytes, value_size: int) -> bytes | None:
        """The value of ``key``, ``None`` if absent."""
        value = self.buffer(value_size)
        try:
            self._element(BPF_MAP_LOOKUP_ELEM, fd, key, value)
        except OSError as error:
            if error.errno == ENOENT:
                return None
            raise
        return value.raw

    def update(self, fd: int, key: bytes, value: bytes, flags: int = 0) -> None:
        self._element(BPF_MAP_UPDATE_ELEM, fd, key, self.buffer(value), flags)

    def delete(self, fd: int, key: bytes) -> bool:
        """Delete ``key``; ``False`` if it was absent."""
        try:
            self._element(BPF_MAP_DELETE_ELEM, fd, key, None)
        except OSError as error:
            if error.errno == ENOENT:
                return False
            raise
        return True

    def lookup_and_delete(self, fd: int, key: bytes, value_size: int) -> bytes | None:
        """``key``'s value as it was deleted, in one call (hash maps from 5.14), ``None`` if absent."""
        value = self.buffer(value_size)
        try:
            self._element(BPF_MAP_LOOKUP_AND_DELETE_ELEM, fd, key, value)
        except OSError as error:
            if error.errno == ENOENT:
                return None
            raise
        return value.raw

    def lookup_and_delete_each(self, fd: int, keys: list[bytes], value_size: int):
        """``lookup_and_delete`` of each of ``keys`` (all one size), yielding ``(key, value or None)``: one attribute
        block and one key and value buffer serve every call, so an eviction costs its system call and nothing more."""
        if not keys:
            return
        key_size = len(keys[0])
        key_buffer, value = self.buffer(key_size), self.buffer(value_size)
        attr = self.buffer(self.ATTR_SIZE)
        struct.pack_into("=I4xQQQ", attr, 0, fd, self.address(key_buffer), self.address(value), 0)
        memmove, syscall = self._ctypes.memmove, self.syscall
        for key in keys:
            memmove(key_buffer, key, key_size)
            try:
                syscall(BPF_MAP_LOOKUP_AND_DELETE_ELEM, attr)
            except OSError as error:
                if error.errno != ENOENT:
                    raise
                yield key, None
            else:
                yield key, value.raw

    def next_key(self, fd: int, key: bytes | None, key_size: int) -> bytes | None:
        """The key after ``key`` (the first with ``None``), ``None`` at the end."""
        following = self.buffer(key_size)
        try:
            self._element(BPF_MAP_GET_NEXT_KEY, fd, key, following)
        except OSError as error:
            if error.errno == ENOENT:
                return None
            raise
        return following.raw

    def lookup_batch(self, fd: int, key_size: int, value_size: int, count: int = 256):
        """Every ``(key, value)`` of a hash map, ``count`` per call (``BPF_MAP_LOOKUP_BATCH``, 5.6). A bucket with
        more entries than ``count`` fails with ENOSPC and is retried with twice the count; ENOENT ends the walk,
        with that call's entries still returned. The batch token is a hash bucket index (u32)."""
        token_in, token_out, first = self.buffer(8), self.buffer(8), True
        keys, values = self.buffer(key_size * count), self.buffer(value_size * count)
        while True:
            done = False
            try:
                _, attr = self.call(BPF_MAP_LOOKUP_BATCH, "=QQQQIIQQ", 0 if first else self.address(token_in),
                                    self.address(token_out), self.address(keys), self.address(values), count, fd, 0, 0)
            except OSError as error:
                if error.errno == ENOSPC:
                    count *= 2
                    keys, values = self.buffer(key_size * count), self.buffer(value_size * count)
                    continue
                if error.errno != ENOENT:
                    raise
                attr, done = error.attr, True
            returned = struct.unpack_from("=I", attr, 32)[0]
            raw_keys, raw_values = keys.raw, values.raw
            for at in range(returned):
                yield (raw_keys[at * key_size:(at + 1) * key_size], raw_values[at * value_size:(at + 1) * value_size])
            if done:
                return
            self._ctypes.memmove(token_in, token_out, 8)
            first = False

    def entries(self, fd: int, key_size: int, value_size: int, batch: bool):
        """Every ``(key, value)`` of a hash map: by batches, or else key by key (``GET_NEXT_KEY`` and a lookup;
        an entry deleted between the two is skipped)."""
        if batch:
            yield from self.lookup_batch(fd, key_size, value_size)
            return
        key = self.next_key(fd, None, key_size)
        while key is not None:
            value = self.lookup(fd, key, value_size)
            if value is not None:
                yield key, value
            key = self.next_key(fd, key, key_size)

    def prog_info(self, fd: int) -> tuple[int, int, int]:
        """``(id, run_time_ns, run_cnt)`` of a program (``struct bpf_prog_info``). The run statistics count only
        while ``BPF_ENABLE_STATS`` is held; they are 0 otherwise."""
        info = self.buffer(216)
        self.call(BPF_OBJ_GET_INFO_BY_FD, "=IIQ", fd, len(info.raw), self.address(info))
        raw = info.raw
        return struct.unpack_from("=I", raw, 4)[0], *struct.unpack_from("=QQ", raw, 192)

    def enable_stats(self) -> int:
        """A descriptor that keeps every program's run time counted while it is open (5.8)."""
        return self.call(BPF_ENABLE_STATS, "=I", BPF_STATS_RUN_TIME)[0]

    def prog_fd_by_id(self, prog_id: int) -> int:
        return self.call(BPF_PROG_GET_FD_BY_ID, "=III", prog_id, 0, 0)[0]


def flow_preflight(cgroup_root: Path = CGROUP_ROOT, proc: Path = Path("/proc"), euid: int | None = None) -> None:
    """Refuse, as a ``feature`` ``FlowError``, a host the tracer cannot measure correctly: not root (loading and
    attaching need CAP_BPF, CAP_NET_ADMIN and CAP_PERFMON, which ``sudo`` gives), no cgroup v2 mount at
    ``cgroup_root``, or a v1 or hybrid hierarchy. On a hybrid host ``bpf_skb_cgroup_id`` returns the id in a v2
    hierarchy the containers are not placed in, so it would load fine and attribute nothing."""
    if (os.geteuid() if euid is None else euid) != 0:
        raise FlowError("feature", EPERM, "the eBPF flow tracer needs root (no passwordless sudo)")
    if not (cgroup_root / "cgroup.controllers").exists():
        raise FlowError("feature", None, f"{cgroup_root} is not a cgroup v2 mount")
    try:
        lines = (proc / "self" / "cgroup").read_text().split()
    except OSError as error:
        raise _failed("feature", error, "cannot read this process's cgroups") from error
    if not lines or any(not line.startswith("0::") for line in lines):
        raise FlowError("feature", None, "cgroup v1 or hybrid hierarchy: sockets are not attributed to containers")


def _raise_memlock() -> None:
    """Before 5.11 map memory is charged to RLIMIT_MEMLOCK; lift it (root may). Harmless where it is not charged."""
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except (ImportError, OSError, ValueError):
        pass


@functools.lru_cache(maxsize=1 << 16)  # A host's flows share few addresses; each new flow is named once.
def _address(family: int, raw: bytes) -> str:
    address = socket.inet_ntop(socket.AF_INET if family == 4 else socket.AF_INET6, raw[:4] if family == 4 else raw)
    return address.removeprefix("::ffff:") if "." in address else address


def flow_key(raw: bytes) -> tuple:
    """A flows map key as ``(cgroup, cookie, protocol, direction, local, remote)``: ``"tcp"`` or ``"udp"``,
    ``"egress"`` or ``"ingress"``, ``"address:port"`` written as sock_diag's are (IPv4-mapped as IPv4)."""
    cgroup, cookie, family, protocol, direction, local_port, remote_port, local, remote = FLOW_KEY.unpack(raw)
    return (cgroup, cookie, PROTOCOLS.get(protocol, str(protocol)), DIRECTIONS[direction],
            f"{_address(family, local)}:{int.from_bytes(local_port, 'big')}",
            f"{_address(family, remote)}:{int.from_bytes(remote_port, 'big')}")


def overflow_key(raw: bytes) -> tuple:
    """An overflow key as ``(cgroup, protocol, direction, remote address)``."""
    cgroup, family, protocol, direction, remote = OVERFLOW_KEY.unpack(raw)
    return cgroup, PROTOCOLS.get(protocol, str(protocol)), DIRECTIONS[direction], _address(family, remote)


def _total(base: tuple | None, value: tuple) -> tuple:
    """A key's cumulative counters: ``value`` (the map's) after ``base`` (what an earlier, evicted entry held)."""
    if base is None:
        return value
    return base[0] + value[0], base[1] + value[1], base[2] + value[2], base[3], value[4]


class FlowTracer:
    """The two linked programs and their maps, read as cumulative counters. ``open`` starts it or raises a
    ``FlowError`` with everything it opened closed; ``close`` (or the process's death) detaches it.

    ``read()`` returns one read: ``start_ns``/``end_ns`` (CLOCK_MONOTONIC) around the map walk;
    ``flows`` ``{(cgroup, cookie, protocol, direction, local, remote): (payload, wire, packets, first_ns, last_ns)}``
    for every entry first seen or changed since the last read and every entry evicted at this read (an unchanged
    entry is not repeated: the caller keeps its last values); ``overflow`` likewise by
    ``(cgroup, protocol, direction, remote address)``; ``other`` ``{cgroup: (wire, packets)}``; ``drops``
    (``map_full`` packets and ``map_full_bytes`` neither map could hold, ``parse`` misses, ``other_full``);
    ``entries`` (live flows), ``evicted`` and ``evict_races`` so far, and the read's ``wall_ns`` and ``cpu_ns``.
    Every counter is cumulative since the tracer started and never goes back: an entry idle for ``idle_s`` is deleted
    from the map after the read and its totals kept here, so a key that comes back counts on from them. An evicted
    key's last values are final; it is not reported again unless it comes back. A packet that lands between the read
    and the delete is caught when the kernel can delete and return the value in one call (5.14), and counted as an
    ``evict_race``; before 5.14 it would be lost, so there an entry is evicted only after ``FLOW_PLAIN_IDLE_S``.

    A read costs one pass over the raw entries, comparing each with its last raw value; only first-seen and changed
    entries are decoded and named, and at most ``FLOW_EVICT_PER_READ`` idle entries are evicted (all of them when a
    map is more than half full), so neither a burst of new flows nor the same burst going idle stalls a read."""

    def __init__(self, bpf: Bpf, idle_s: float = FLOW_IDLE_S):
        self.bpf, self.idle_ns = bpf, int(idle_s * 1e9)
        self.plain_idle_ns = max(self.idle_ns, int(FLOW_PLAIN_IDLE_S * 1e9))
        self.maps: dict[str, int] = {}
        self.programs: list[int] = []
        self.links: list[int] = []
        self.stats: int | None = None
        self.batch = True
        self.and_delete = True
        self.retired: dict[bytes, tuple] = {}
        self.retired_overflow: dict[bytes, tuple] = {}
        # Each live entry's raw value at the last read and its cumulative totals (``retired`` included).
        self.live: dict[bytes, tuple[bytes, tuple]] = {}
        self.live_overflow: dict[bytes, tuple[bytes, tuple]] = {}
        self.capacity = {"flows": FLOW_MAX_ENTRIES, "overflow": FLOW_OVERFLOW_ENTRIES}
        self.evicted = self.evict_races = 0
        self._names: dict[bytes, tuple] = {}

    @classmethod
    def open(cls, *, bpf: Bpf | None = None, cgroup_root: Path = CGROUP_ROOT, proc: Path = Path("/proc"),
             euid: int | None = None, max_entries: int = FLOW_MAX_ENTRIES, overflow_entries: int = FLOW_OVERFLOW_ENTRIES,
             idle_s: float = FLOW_IDLE_S, stats: bool = False) -> FlowTracer:
        """Check the host, create the maps, load both programs, link them at ``cgroup_root`` and try one batch
        read, in that order; the first failure closes everything opened and raises its ``FlowError``. ``stats``
        keeps the programs' run time counted (``cost``); a kernel without it is not a failure.

        ``stats`` is off unless asked for (the root smoke test measures the per-packet cost with it): the descriptor
        only says how long the kernel's switch stays on, and the switch is host-wide, so while it is held every BPF
        program on the node (a CNI's tc and XDP programs, systemd's cgroup programs) pays two clock reads and a
        per-CPU update on each run. A measured run must not slow the datapath of the benchmark it measures, nor
        count that overhead in its own cost; ``cost`` then says ``stats: false``."""
        flow_preflight(cgroup_root, proc, euid)
        tracer = cls(bpf or Bpf(), idle_s)
        try:
            tracer._start(cgroup_root, max_entries, overflow_entries, stats)
        except BaseException:
            tracer.close()
            raise
        return tracer

    def _start(self, cgroup_root: Path, max_entries: int, overflow_entries: int, stats: bool) -> None:
        bpf = self.bpf
        _raise_memlock()
        self.capacity = {"flows": max_entries, "overflow": overflow_entries}
        layouts = {"flows": (BPF_MAP_TYPE_HASH, FLOW_KEY.size, FLOW_VALUE.size, max_entries, BPF_F_NO_PREALLOC),
                   "overflow": (BPF_MAP_TYPE_HASH, OVERFLOW_KEY.size, FLOW_VALUE.size, overflow_entries,
                                BPF_F_NO_PREALLOC),
                   "other": (BPF_MAP_TYPE_HASH, 8, OTHER_VALUE.size, FLOW_OTHER_ENTRIES, BPF_F_NO_PREALLOC),
                   "drops": (BPF_MAP_TYPE_ARRAY, 4, DROPS_VALUE.size, 1, 0)}
        for name, layout in layouts.items():
            try:
                self.maps[name] = bpf.map_create(*layout, name=f"ovperf_{name}".encode())
            except OSError as error:
                raise _failed("map_create", error, f"cannot create the {name} map") from error
        for direction, attach_type in ((EGRESS, BPF_CGROUP_INET_EGRESS), (INGRESS, BPF_CGROUP_INET_INGRESS)):
            name = f"ovperf_flow_{DIRECTIONS[direction][:2]}".encode()
            insns = flow_program(direction, self.maps)
            try:
                self.programs.append(bpf.prog_load(insns, attach_type, name))
            except OSError as error:
                try:  # Again, for the verifier's reasons: a log costs time, so only a rejection asks for it.
                    self.programs.append(bpf.prog_load(insns, attach_type, name, VERIFIER_LOG_BYTES))
                    continue
                except OSError as logged:
                    raise _failed("prog_load", logged, f"the {DIRECTIONS[direction]} program was rejected",
                                  getattr(logged, "verifier_log", "")) from error
        try:
            root = bpf.open_dir(str(cgroup_root))
        except OSError as error:
            raise _failed("attach", error, f"cannot open {cgroup_root}") from error
        try:
            for program, attach_type in zip(self.programs, (BPF_CGROUP_INET_EGRESS, BPF_CGROUP_INET_INGRESS)):
                self.links.append(bpf.link_create(program, root, attach_type))
        except OSError as error:
            raise _failed("attach", error, f"cannot link the programs at {cgroup_root}") from error
        finally:
            bpf.close(root)  # The links hold the cgroup.
        try:
            for _ in bpf.lookup_batch(self.maps["flows"], FLOW_KEY.size, FLOW_VALUE.size):
                break
        except OSError as error:
            if error.errno not in UNSUPPORTED:
                raise _failed("read", error, "cannot read the flows map") from error
            self.batch = False
            try:
                bpf.next_key(self.maps["flows"], None, FLOW_KEY.size)
            except OSError as fallback:
                raise _failed("read", fallback, "cannot read the flows map") from fallback
        if stats:
            try:
                self.stats = bpf.enable_stats()
            except OSError:
                self.stats = None

    def close(self) -> None:
        """Detach and free everything, links first; again is a no-op."""
        fds = [*self.links, *self.programs, *([self.stats] if self.stats is not None else []), *self.maps.values()]
        self.links, self.programs, self.stats, self.maps = [], [], None, {}
        for fd in fds:
            try:
                self.bpf.close(fd)
            except OSError:
                pass

    def __enter__(self) -> FlowTracer:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def program_ids(self) -> list[int]:
        return [self.bpf.prog_info(fd)[0] for fd in self.programs]

    def cost(self) -> dict:
        """The programs' own cost: run time and runs summed over both (counted only while stats are enabled)."""
        run_time = runs = 0
        for fd in self.programs:
            try:
                _, spent, count = self.bpf.prog_info(fd)
            except OSError:
                continue
            run_time, runs = run_time + spent, runs + count
        return {"programs": len(self.programs), "stats": self.stats is not None, "batch": self.batch,
                "and_delete": self.and_delete, "idle_s": self.idle_ns / 1e9, "run_time_ns": run_time, "run_cnt": runs}

    def _retire(self, key: bytes, raw: bytes, retired: dict, changed: dict) -> None:
        retired[key] = changed[key] = _total(retired.get(key), FLOW_VALUE.unpack(raw))
        self.evicted += 1

    def _evict(self, fd: int, keys: list[bytes], live: dict, retired: dict, changed: dict, now: int) -> list[bytes]:
        """Delete idle entries and keep their last values, the kernel's at the delete when it can say; the keys
        deleted. A kernel without the one-call delete is found at the first eviction, and from then on an entry
        waits the longer idle time."""
        gone = []
        if self.and_delete:
            try:
                for key, final in self.bpf.lookup_and_delete_each(fd, keys, FLOW_VALUE.size):
                    raw = live.pop(key)[0]
                    if final is not None and final != raw:
                        self.evict_races += 1
                        raw = final
                    self._retire(key, raw, retired, changed)
                    gone.append(key)
                return gone
            except OSError as error:
                if error.errno not in UNSUPPORTED:
                    raise
                self.and_delete, self.idle_ns = False, self.plain_idle_ns
        since = now - self.idle_ns
        for key in keys:
            if key in live and live[key][1][4] < since:  # Not deleted above, and idle long enough without that call.
                self.bpf.delete(fd, key)
                self._retire(key, live.pop(key)[0], retired, changed)
                gone.append(key)
        return gone

    def _fold(self, name: str, entries: list, live: dict, retired: dict, now: int) -> tuple[dict, list[bytes]]:
        """The entries first seen or changed since the last read, decoded, and the keys evicted at this read."""
        changed, idle, since = {}, [], now - self.idle_ns
        for key, raw in entries:
            known = live.get(key)
            if known is not None and known[0] == raw:
                total = known[1]
            else:
                total = changed[key] = _total(retired.get(key), FLOW_VALUE.unpack(raw))
                live[key] = (raw, total)
            if total[4] < since:
                idle.append(key)
        if len(idle) > FLOW_EVICT_PER_READ and len(entries) <= self.capacity[name] // 2:
            idle.sort(key=lambda key: live[key][1][4])
            del idle[FLOW_EVICT_PER_READ:]
        return changed, self._evict(self.maps[name], idle, live, retired, changed, now)

    def _name(self, key: bytes, parse) -> tuple:
        name = self._names.get(key)
        if name is None:
            name = self._names[key] = parse(key)
        return name

    def read(self) -> dict:
        bpf, maps = self.bpf, self.maps
        if not maps:
            raise FlowError("read", None, "the tracer is closed")
        cpu, start = time.thread_time_ns(), time.monotonic_ns()
        try:
            flows = list(bpf.entries(maps["flows"], FLOW_KEY.size, FLOW_VALUE.size, self.batch))
            overflow = list(bpf.entries(maps["overflow"], OVERFLOW_KEY.size, FLOW_VALUE.size, self.batch))
            other = list(bpf.entries(maps["other"], 8, OTHER_VALUE.size, self.batch))
            drops = bpf.lookup(maps["drops"], bytes(4), DROPS_VALUE.size) or bytes(DROPS_VALUE.size)
            end = time.monotonic_ns()
            current, gone = self._fold("flows", flows, self.live, self.retired, start)
            spilled, spilled_gone = self._fold("overflow", overflow, self.live_overflow, self.retired_overflow, start)
        except OSError as error:
            raise _failed("read", error, "cannot read the flow maps") from error
        map_full, map_full_bytes, parse, other_full = DROPS_VALUE.unpack(drops)
        named = {self._name(key, flow_key): value for key, value in current.items()}
        named_overflow = {self._name(key, overflow_key): value for key, value in spilled.items()}
        for key in (*gone, *spilled_gone):  # Named again if it ever comes back.
            self._names.pop(key, None)
        return {"start_ns": start, "end_ns": end, "flows": named, "overflow": named_overflow,
                "other": {struct.unpack("=Q", key)[0]: OTHER_VALUE.unpack(value) for key, value in other},
                "drops": {"map_full": map_full, "map_full_bytes": map_full_bytes, "parse": parse,
                          "other_full": other_full},
                "entries": len(flows), "evicted": self.evicted, "evict_races": self.evict_races,
                "wall_ns": time.monotonic_ns() - start, "cpu_ns": time.thread_time_ns() - cpu}


def start_flow_tracer(**options) -> tuple[FlowTracer | None, dict | None]:
    """``FlowTracer.open(**options)``, never raising: the tracer, or ``None`` and the ``flow_error`` record that
    says why not (an unexpected error too, as a ``feature`` failure), so the caller goes on with sock_diag alone."""
    try:
        return FlowTracer.open(**options), None
    except FlowError as error:
        return None, error.record()
    except Exception as error:  # A bug here must not cost the run its TCP sampler.
        return None, FlowError("feature", getattr(error, "errno", None), f"{type(error).__name__}: {error}").record()


def parent_gone(parent: int) -> bool:
    """Whether the process that started this one is gone (``parent``: ``os.getppid()`` at start). A root tracer runs
    under ``sudo``; if the controller is killed or its ssh session drops, ``sudo`` goes and this process is
    re-parented, and must stop instead of outliving the run with its programs attached. It needs no environment
    variable, which ``sudo`` would reset."""
    return os.getppid() != parent


# Attribution of traced flows. ``bpf_skb_cgroup_id`` gives each flow its socket's cgroup v2 id, which is the inode of
# the cgroup's directory under the host's cgroup root: a container's leaf cgroup for every container (Docker's
# ``docker-<id>.scope`` or cgroupfs ``docker/<id>``, a Kubernetes container's ``…pod<uid>…/<runtime>-<id>.scope``,
# under a K3s node run in Docker too, because ids are global). ``CgroupOwners`` maps those ids to owners, so a container's
# flows are its owner's whatever process in it made the socket, and however short-lived it was: no descriptor needs
# reading. Where a cgroup is not one owner's alone (a plain process in a session's cgroup, two owners in one
# container), each flow is joined to its process by socket cookie (``owner_socket_cookies``), and what no join reaches
# stays unowned, with its bytes.

# A container's leaf cgroup: its 64-hex id, bare (cgroupfs) or with its runtime's prefix and ``.scope`` (systemd).
_CONTAINER_LEAF = re.compile(r"^(?:cri-containerd-|containerd-|docker-|crio-|libpod-)?([0-9a-f]{64})(?:\.scope)?$")
# A Kubernetes Pod's cgroup, as ``POD_ROOTS`` matches it: ``pod<uid>`` (cgroupfs) or ``pod<uid with underscores>``
# (systemd), wherever it is nested.
_POD_CGROUP = re.compile(r"^(.*?/[^/]*pod[0-9a-f]{8}[-_][0-9a-f]{4}[-_][0-9a-f]{4}[-_][0-9a-f]{4}[-_][0-9a-f]{12}"
                         r"[^/]*)(?:/|$)")


def container_leaf(path: str | None) -> str | None:
    """The container id a cgroup path's last component names (a container's own leaf cgroup), else ``None``."""
    found = _CONTAINER_LEAF.match(path.rstrip("/").rsplit("/", 1)[-1]) if path else None
    return found.group(1) if found else None


def pod_cgroup(path: str | None) -> str | None:
    """The Pod cgroup a path is in (the path up to its ``pod<uid>`` component), else ``None``."""
    found = _POD_CGROUP.match(path) if path else None
    return found.group(1) if found else None


def udp_sockets() -> list[tuple[str, str, int, int | None]]:
    """Every UDP socket of this network namespace, any state, as ``(local, peer, inode, cookie)``: ``udp_diag`` with
    the cookie that joins the socket to its traced flows. sock_diag lists UDP sockets but counts no bytes for them;
    the tracer counts the bytes, and this says which process holds the socket."""
    return [(local, peer, inode, cookie)
            for local, peer, inode, _, _, _, _, cookie in _inet_diag(socket.IPPROTO_UDP, 0xFFFFFFFF, 0, cookies=True)]


def socket_cookies() -> dict[int, int]:
    """Cookie -> inode of every TCP and UDP socket of this network namespace, in any state: the TCP dump asks for all
    of them, not only the established ones the TCP sampler counts, so a connection closing as it is dumped joins too.
    A socket without an inode (TIME_WAIT, a half-open request) has no process to join, and is left out."""
    found = {}
    for _, _, inode, _, _, _, _, cookie in _inet_diag(socket.IPPROTO_TCP, 0xFFFFFFFF, 0, cookies=True):
        if inode and cookie is not None:
            found[cookie] = inode
    for _, _, inode, cookie in udp_sockets():
        if inode and cookie is not None:
            found[cookie] = inode
    return found


def owner_socket_cookies(owners: dict[str, list], namespaces: bool) -> dict[int, int]:
    """``socket_cookies`` of this network namespace, or with ``namespaces`` of each owner's own (``owner_namespaces``):
    a cookie is unique on the host, so the namespaces' dumps merge without clashing. A namespace whose last process
    exited between the listing and the dump has nothing left to join."""
    if not namespaces:
        return socket_cookies()
    found: dict[int, int] = {}
    for path in owner_namespaces(owners).values():
        try:
            with network_namespace(path):
                found.update(socket_cookies())
        except OSError:
            continue
    return found


def cookie_owners(cookies: dict[int, int], inodes: dict[int, tuple[int, str]]) -> dict[int, tuple[int, str]]:
    """Cookie -> ``(pid, owner)`` for each socket (``owner_socket_cookies``: cookie -> inode) an owned process holds
    (``_socket_inodes``: inode -> ``(pid, owner)``): the per-socket attribution of a flow whose cgroup is not one
    owner's alone."""
    return {cookie: inodes[inode] for cookie, inode in cookies.items() if inode in inodes}


class CgroupOwners:
    """Which owner each cgroup id the flow tracer reports belongs to, as ``cgroup`` records of ``flows.jsonl``:
    ``id``, ``owner`` (or ``None``), ``path`` (from the cgroup root, as ``/proc/<pid>/cgroup`` writes it; ``None``
    for a cgroup gone before any rescan saw it), ``exclusive``, and when known ``netns`` (the inode of its processes'
    network namespace: a loopback address is that namespace's), ``via`` (``"pod"``: an unlisted leaf under a known
    Pod), ``name`` (what a shared container's unowned flows are reported as), ``owners`` (who shares it),
    ``extra_pids`` (the most processes seen in an exclusive container that are none of its owner's: an exec, a probe)
    and ``netns_mismatch`` (processes of it in another namespace than the first).

    ``rescan`` is called on the TCP sampler's rescans (``TCP_RESCAN_S``, or when an unknown id shows up) and returns
    the records that are new or changed since the last, to be written as they come: a later record for an id replaces
    the earlier one, so a flow seen before its cgroup was resolved keeps its counters from first sight and is
    attributed when its record arrives. Cgroup ids are never reused, so nothing learned is forgotten: a container that
    restarts is a new cgroup and a new record, and the old one stays as it was.

    A cgroup is an owner's when that owner's processes (its root's tree, ``_process_tree``), or its identity, place it
    there:

    - A container's leaf cgroup (``container_leaf``) is **exclusive by identity** when one owner claims it: every
      flow in it is that owner's, including a process the tree walk could not read and one that exited mid-window. A
      process in it that is not the owner's (``docker exec``, ``kubectl exec``, an exec probe, a healthcheck) is
      counted as ``extra_pids``, a warning, and never demotes it: demoting it would turn the container's short-lived
      and UDP flows unowned for that rescan.
    - Any other cgroup is exclusive only when every process listed in its ``cgroup.procs`` is the owner's.
    - A cgroup claimed by two owners is shared: Docker owners are processes, not containers, and two of them may run
      in one container. Its owner is ``None``; each flow is attributed by its socket cookie (``cookie_owners``), and
      what no join reaches is reported under ``name``: ``container <short id>``, or the container's name when
      ``rescan`` is given it.

    A root whose start ticks cannot be verified (unreadable, or its pid reused) places nothing by its pid. Its owner's
    cgroup comes from its identity instead (``rescan``'s ``identities``, or a third element of the root): a host-view
    cgroup path (Kubernetes: the path ``POD_ROOTS`` read, on the host in the init cgroup namespace), or a container
    id, found by one walk of the cgroup tree for the directory naming it (Docker's systemd and cgroupfs drivers alike).

    An id in the flows that no owner placed is looked up by one walk of the cgroup tree per rescan. One under a Pod
    cgroup that holds an owner's container (an unlisted container, an ephemeral exec) is the Pod's owner, ``via``
    ``"pod"``, so it is never silently merged into a container; anything else is unowned, its bytes kept.

    Every ``/proc`` and cgroup read is of ``proc`` and ``cgroup_root`` (a test's fake trees, by default the host's)."""

    def __init__(self, cgroup_root: Path = CGROUP_ROOT, proc: Path = Path("/proc")):
        self.root, self.proc = cgroup_root, proc
        self.records: dict[int, dict] = {}
        self.paths: dict[int, str] = {}  # id -> path, from walks; ids are never reused, so it only grows
        self.gone: set[int] = set()  # ids a walk did not find: removed before any rescan saw them
        self.claimed: set[int] = set()  # ids an owner ever placed: theirs to re-evaluate, never the unowned rule's
        self.identities: dict[str, str] = {}  # a container id -> its cgroup's path, once a walk found it
        self.walks = 0
        self._walked = False

    # -- reading the trees ---------------------------------------------------------------------------------------

    def _cgroup_of(self, pid: int) -> str | None:
        """A process's cgroup v2 path (its ``0::`` line), or ``None`` when it cannot be read or is gone."""
        try:
            lines = (self.proc / str(pid) / "cgroup").read_text().splitlines()
        except OSError:
            return None
        return next((line[3:] for line in lines if line.startswith("0::")), None)

    def _directory(self, path: str) -> Path:
        return self.root / path.lstrip("/")

    def _ident(self, path: str) -> int | None:
        try:
            return os.stat(self._directory(path)).st_ino
        except OSError:
            return None

    def _procs(self, path: str) -> set[int] | None:
        """The processes directly in a cgroup (its ``cgroup.procs``, readable by anyone), ``None`` when unreadable."""
        try:
            return {int(line) for line in (self._directory(path) / "cgroup.procs").read_text().split()}
        except (OSError, ValueError):
            return None

    def _netns(self, pids) -> tuple[int | None, int]:
        """The network namespace inode of a cgroup's processes (the first readable one's) and how many disagree."""
        first, mismatch = None, 0
        for pid in sorted(pids):
            try:
                inode = os.stat(self.proc / str(pid) / "ns" / "net").st_ino
            except OSError:
                continue
            if first is None:
                first = inode
            elif inode != first:
                mismatch += 1
        return first, mismatch

    def _walk(self) -> None:
        """One walk of the cgroup tree per rescan at most: every directory's id and path."""
        if self._walked:
            return
        self._walked, self.walks = True, self.walks + 1
        pending = [(self.root, "/")]
        while pending:
            directory, path = pending.pop()
            try:
                self.paths[os.stat(directory).st_ino] = path
                entries = list(os.scandir(directory))
            except OSError:
                continue  # Removed while walked.
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        pending.append((Path(entry.path), f"{path.rstrip('/')}/{entry.name}"))
                except OSError:
                    continue

    def _identity_path(self, identity: str) -> str | None:
        """The cgroup path an identity names: a path (it starts with ``/``) as it is, when it exists; a container id
        as the leaf cgroup whose name holds it, found by a walk once and remembered."""
        if identity.startswith("/"):
            return identity if self._ident(identity) is not None else None
        if identity in self.identities:
            return self.identities[identity]
        self._walk()
        for path in sorted(self.paths.values(), key=len):
            if identity in path.rsplit("/", 1)[-1] and self._ident(path) is not None:
                self.identities[identity] = path
                return path
        return None

    # -- the rescan ----------------------------------------------------------------------------------------------

    def rescan(self, owners: dict[str, list], tree: dict[int, str] | None = None, *, seen=(),
               identities: dict[str, list[str]] | None = None, names: dict[str, str] | None = None) -> list[dict]:
        """Resolve ``owners``' cgroups (each root ``[pid, start ticks]``, optionally with a third element, its
        identity) and the ids in ``seen`` (the flows' cgroups) not known yet, and return the records that are new or
        changed. ``tree`` is the owners' processes (``_process_tree(owners)``, read here when not given: a sampler
        that walked it for its sockets passes it on). ``identities`` gives owners more identities (a container id or
        a host-view cgroup path), and ``names`` a container id's name, for a shared container's unowned flows."""
        self._walked = False
        if tree is None:
            tree = _process_tree(owners)
        claims: dict[str, set[str]] = {}  # path -> the owners placing it
        members: dict[str, set[int]] = {}  # owner -> its processes
        for pid, owner in tree.items():
            members.setdefault(owner, set()).add(pid)
            path = self._cgroup_of(pid)
            if path is not None:
                claims.setdefault(path, set()).add(owner)
        for owner, processes in owners.items():
            wanted = list((identities or {}).get(owner, ()))
            for root in processes:
                pid = int(root[0])
                if pid not in tree:  # Unverified (ticks unreadable or a mismatch) or gone: its pid places nothing.
                    wanted += [root[2]] if len(root) > 2 and root[2] else []
            for identity in wanted:
                path = self._identity_path(str(identity))
                if path is not None:
                    claims.setdefault(path, set()).add(owner)
        pods: dict[str, set[str]] = {}  # Pod cgroup -> the owners placing a cgroup in it
        for path, claimed in claims.items():
            pod = pod_cgroup(path)
            if pod is not None:
                pods.setdefault(pod, set()).update(claimed)
        changed = []
        for path, claimed in sorted(claims.items()):
            ident = self._ident(path)
            if ident is None:
                continue  # Removed since its process listed it.
            self.claimed.add(ident)
            self.paths[ident] = path
            changed += self._update(self._claimed(ident, path, claimed, members, names or {}))
        unknown = {int(i) for i in seen} - set(self.records) - self.gone
        if any(i not in self.paths for i in unknown):
            self._walk()
        # An unowned cgroup is looked at again on every rescan: a Pod whose owner arrived later now claims its leaf.
        for ident in sorted(unknown | {i for i, r in self.records.items()
                                       if r["owner"] is None and i not in self.claimed and i not in self.gone}):
            path = self.paths.get(ident)
            if path is None:
                self.gone.add(ident)
                changed += self._update({"id": ident, "owner": None, "path": None, "exclusive": False})
            else:
                changed += self._update(self._unclaimed(ident, path, pods, names or {}))
        return changed

    def _claimed(self, ident: int, path: str, claimed: set[str], members: dict[str, set[int]],
                 names: dict[str, str]) -> dict:
        procs = self._procs(path)
        container = container_leaf(path)
        record: dict = {"id": ident, "path": path}
        if len(claimed) == 1:
            (owner,) = claimed
            foreign = (procs or set()) - members.get(owner, set())
            if container:
                record.update(owner=owner, exclusive=True)
                previous = self.records.get(ident, {}).get("extra_pids", 0)
                if foreign or previous:
                    record["extra_pids"] = max(len(foreign), previous)  # The most seen: a warning, written once.
            else:
                exclusive = procs is not None and not foreign
                record.update(owner=owner if exclusive else None, exclusive=exclusive)
                if not exclusive:
                    record["owners"] = [owner]
        else:
            record.update(owner=None, exclusive=False, owners=sorted(claimed))
        if record["owner"] is None and container:
            record["name"] = names.get(container) or f"container {container[:12]}"
        return self._with_netns(record, procs)

    def _unclaimed(self, ident: int, path: str, pods: dict[str, set[str]], names: dict[str, str]) -> dict:
        record: dict = {"id": ident, "owner": None, "path": path, "exclusive": False}
        owner = _pod_owner(pods.get(pod_cgroup(path) or "", set()))
        if owner is not None:
            record.update(owner=owner, exclusive=True, via="pod")
        elif container_leaf(path):
            record["name"] = names.get(container_leaf(path)) or f"container {container_leaf(path)[:12]}"
        return self._with_netns(record, self._procs(path))

    def _with_netns(self, record: dict, procs: set[int] | None) -> dict:
        netns, mismatch = self._netns(procs or ())
        if netns is None:
            netns = self.records.get(record["id"], {}).get("netns")  # Its processes are gone: it was where it was.
        if netns is not None:
            record["netns"] = netns
        previous = self.records.get(record["id"], {}).get("netns_mismatch", 0)
        if mismatch or previous:
            record["netns_mismatch"] = max(mismatch, previous)
        return record

    def _update(self, record: dict) -> list[dict]:
        if self.records.get(record["id"]) == record:
            return []
        self.records[record["id"]] = record
        return [record]

    # -- what a flow is ------------------------------------------------------------------------------------------

    def owner(self, ident: int) -> str | None:
        """The owner of every flow in cgroup ``ident`` (an exclusive cgroup's), else ``None``."""
        record = self.records.get(ident)
        return record["owner"] if record and record.get("exclusive") else None

    def needs_join(self, ident: int) -> bool:
        """Whether a flow of cgroup ``ident`` is attributed per socket (cookie join): its cgroup is known, at least one
        owner's process sits in it (``owners``, which ``_claimed`` writes for every cgroup it does not give to one
        owner alone), and it is not one owner's alone. An id not resolved yet waits for its record.

        A cgroup no owner claims (the kubelet's, containerd's, an ssh session's, another tenant's container: the
        tracer sees the whole host) is never joined: a join places only sockets that owner processes hold, so it
        would place nothing there, and would still dump every owner namespace's sockets and read every owner's
        descriptors every ``TCP_RESCAN_S`` for as long as that traffic runs. Its flows go to unowned with their
        bytes, as a join that placed nothing leaves them."""
        record = self.records.get(ident)
        return record is not None and not record.get("exclusive") and bool(record.get("owners"))


def _pod_owner(owners: set[str]) -> str | None:
    """The owner a Pod's unlisted leaf belongs to: the Pod's component, which its owners name as ``<component>`` (the
    sandbox) and ``<component>.<container>``: the owner every other one is a container of, else (no sandbox owner
    yet) the one component all of them are containers of, else, for a Pod observed as a single owner, that owner.
    ``None`` when they name no single component."""
    if not owners:
        return None
    for candidate in sorted(owners, key=len):
        others = owners - {candidate}
        if others and all(other.startswith(candidate + ".") for other in others):
            return candidate
    parents = {owner.rsplit(".", 1)[0] for owner in owners}
    if all("." in owner for owner in owners) and len(parents) == 1:
        return parents.pop()
    return next(iter(owners)) if len(owners) == 1 else None


# A shared mapping is a channel when it is a file two owners map with MAP_SHARED, one of them writable: POSIX and
# System V shared memory, memfds and other files. Device nodes (the GPU driver's), libraries, executable mappings
# and POSIX named semaphores (/dev/shm/sem.*, a lock every process of a framework may map) are not channels.
# The path is the rest after the inode's padding; it starts with a non-space character, so nothing backtracks.
_MAPPING = re.compile(r"^([0-9a-f]+)-([0-9a-f]+) (\S{4}) \S+ (\S+) (\d+)\s+(\S.*)?$")
# POSIX shared memory's mount, as path components: a mapping's path is only classified here, never opened.
_SHM_PARTS = ["", "dev", "shm"]


def _in_shm(path: str) -> bool:
    """Whether ``path`` is a file under the POSIX shared memory mount (``<mount>/<name>``)."""
    parts = path.split("/", 3)
    return len(parts) == 4 and parts[:3] == _SHM_PARTS


# Filesystems whose files are memory: a shared mapping of one is shared memory. A mapping of a file on any other
# filesystem (a disk, an overlay) is a file two processes happen to open -- a database, a cache, a log -- not memory
# they hand data through, whatever the file is called.
MEMORY_FILESYSTEMS = frozenset({"tmpfs", "hugetlbfs", "ramfs"})


def disk_devices(mountinfo) -> set[str]:
    """The ``major:minor`` (hex, as ``/proc/<pid>/maps`` prints them) of the mounts in ``/proc/<pid>/mountinfo`` that
    are not memory (``MEMORY_FILESYSTEMS``). A device no mount names -- the kernel's own shared-memory mount, behind
    memfd and System V segments -- is not among them: it is memory."""
    disks = set()
    for line in mountinfo:
        fields, _, rest = line.partition(" - ")
        parts, fstype = fields.split(), rest.split()[:1]
        if len(parts) > 2 and fstype and fstype[0] not in MEMORY_FILESYSTEMS and ":" in parts[2]:
            major, minor = parts[2].split(":", 1)
            if major.isdigit() and minor.isdigit():
                disks.add(f"{int(major):02x}:{int(minor):02x}")
    return disks


def _device(field: str) -> str:
    """A maps ``major:minor`` field normalised to two-digit-or-more hex parts, as ``disk_devices`` writes them."""
    major, _, minor = field.partition(":")
    try:
        return f"{int(major, 16):02x}:{int(minor, 16):02x}"
    except ValueError:
        return field


def shared_mappings(pid: int) -> dict[str, list]:
    """``dev:inode`` -> ``[path, bytes mapped, writable]`` of ``pid``'s shared memory mappings that can carry data
    between processes (``/proc/<pid>/maps``: perms ``s``, not executable, not a device node, library or semaphore,
    and backed by memory rather than a file on disk: ``disk_devices`` of the process's own mounts)."""
    try:
        with open(f"/proc/{pid}/mountinfo") as mountinfo:
            disks = disk_devices(mountinfo)
    except OSError:
        disks = None  # Its mounts unreadable: every shared mapping is kept, as before.
    with open(f"/proc/{pid}/maps") as maps:
        return parse_mappings(maps, disks)


def parse_mappings(lines, disks: set[str] | None = None) -> dict[str, list]:
    """``shared_mappings`` of ``/proc/<pid>/maps`` lines; a mapping on one of ``disks`` (``disk_devices``) is a file,
    not shared memory, and is left out."""
    found: dict[str, list] = {}
    for line in lines:
        if "s " not in line[18:44]:  # Cheap pre-filter: most mappings are private.
            continue
        match = _MAPPING.match(line.rstrip("\n"))
        if not match or match[3][3] != "s" or "x" in match[3] or match[5] == "0":
            continue
        path = match[6] or ""
        name = path.rsplit("/", 1)[-1]
        shm = _in_shm(path)
        if (path.startswith("/dev/") and not shm) or not path or path.startswith("[") \
                or re.search(r"\.so(\.\d+)*$", name) or (shm and name.startswith("sem.")):
            continue
        if disks is not None and _device(match[4]) in disks:
            continue
        entry = found.setdefault(f"{match[4]}:{match[5]}", [path, 0, False])
        entry[1] += int(match[2], 16) - int(match[1], 16)
        entry[2] |= match[3][1] == "w"
    return found


def mig_minors() -> dict[int, str]:
    """``/dev/nvidia-caps/nvidia-cap<minor>`` -> its MIG instance (``gpu3/gi1`` or ``gpu3/gi1/ci0``), from the
    driver's ``/proc/driver/nvidia-caps/mig-minors``; empty without MIG."""
    try:
        lines = Path("/proc/driver/nvidia-caps/mig-minors").read_text().splitlines()
    except OSError:
        return {}
    return {int(minor): name.removesuffix("/access") for name, minor in (line.split() for line in lines if len(line.split()) == 2)
            if minor.isdigit() and name.startswith("gpu")}


def gpu_processes() -> dict:
    """NVML's compute processes (``nvidia-smi --query-compute-apps``): ``pid`` -> GPU UUIDs, or why there are none
    (in a container its pids are often withheld: ``[Insufficient Permissions]``)."""
    tool = shutil.which("nvidia-smi")
    if tool is None:
        return {"available": False, "reason": "nvidia-smi not found"}
    try:
        rows = subprocess.run([tool, "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=10).stdout.splitlines()
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "reason": f"nvidia-smi failed: {exc}"}
    pids: dict[str, list[str]] = {}
    hidden = 0
    for row in rows:
        fields = [f.strip() for f in row.split(",")]
        if len(fields) == 2 and fields[0].isdigit():
            pids.setdefault(fields[0], []).append(fields[1])
        elif len(fields) == 2:
            hidden += 1
    if not pids:
        return {"available": False, "reason": f"NVML lists {hidden} compute processes without their pids" if hidden
                else "NVML lists no compute processes"}
    return {"available": True, "pids": pids, "hidden": hidden}


class ProcessTree(dict):
    """``_process_tree``'s result: pid -> owner, plus what the walk could not establish, so that a sampler counts it
    instead of dropping it silently. ``unreadable_stat`` holds the pids whose ``/proc/<pid>/stat`` could not be read
    (their parent, so whether they are an owner's, is unknown); ``unverified`` the roots whose start could not be
    verified, ``[owner, pid, "unreadable"|"mismatch"]`` (``_root_state``). It is a ``dict`` so that every caller
    that only wants the tree keeps reading it as one."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.unreadable_stat: set[int] = set()
        self.unverified: list[list] = []


def _root_state(pid: int, ticks: str) -> str | None:
    """Whether root ``pid`` started at ``ticks``: ``None`` when it did (verified), ``"gone"`` when it has exited
    (its pid is free, or holds a zombie), else why it cannot be verified: ``"unreadable"`` (its start ticks could not
    be read) or ``"mismatch"`` (a live process under its pid started at another time). A gone root costs nothing,
    because its tree has exited with it; an unverified one may still have a live tree the sampler cannot find, so it
    is written, never treated as gone."""
    try:
        current = process_start_ticks(pid)
    except (OSError, IndexError, ValueError):
        return "unreadable"
    if current == str(ticks):
        return None
    if current is None:
        return "gone"
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return "gone"
    except (OSError, IndexError, ValueError):
        return "mismatch"
    return "gone" if state in ("Z", "X", "x") else "mismatch"


def _stat_unreadable_counts(pid: str) -> bool:
    """Whether a pid whose ``stat`` could not be read is an attribution gap: it may be an owner's, since its parent is
    unknown. Running as root, any is. Otherwise only this user's: another user's process cannot hold this user's
    sockets, and on a ``/proc`` mounted ``hidepid=1`` every other user's ``stat`` refuses, which would otherwise make
    every read on such a host incomplete. A process gone meanwhile is no gap."""
    if os.geteuid() == 0:
        return True
    try:
        return os.stat(f"/proc/{pid}").st_uid == os.geteuid()
    except (FileNotFoundError, ProcessLookupError):
        return False
    except OSError:
        return True


def _process_tree(roots: dict[str, list]) -> ProcessTree:
    """Each live process descending from an owner's root processes (``[pid, start ticks]``), to that owner.

    Nothing it cannot read is dropped silently: a process whose ``stat`` refuses (not one that exited between the
    listing and the read) goes to ``unreadable_stat``, and a root whose start cannot be verified to ``unverified``
    (see ``ProcessTree``)."""
    children: dict[int, list[int]] = {}
    owned = ProcessTree()
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                parent = int(Path(f"/proc/{entry}/stat").read_text().rsplit(")", 1)[1].split()[1])
            except (FileNotFoundError, ProcessLookupError):
                continue  # Exited between the listing and this read.
            except (OSError, IndexError, ValueError):
                if _stat_unreadable_counts(entry):
                    owned.unreadable_stat.add(int(entry))
                continue
            children.setdefault(parent, []).append(int(entry))
    # Every root first: a root inside another owner's tree (a relay its launcher started) stays its own owner's.
    for owner, processes in roots.items():
        for root in processes:
            pid, ticks = int(root[0]), str(root[1])
            state = _root_state(pid, ticks)
            if state is None:
                owned[pid] = owner
            elif state != "gone":
                owned.unverified.append([owner, pid, state])
    pending = list(owned)
    while pending:
        pid = pending.pop()
        for child in children.get(pid, ()):
            if child not in owned:
                owned[child] = owned[pid]
                pending.append(child)
    return owned


def _readable_fd_dir(pid: int) -> str | None:
    """A ``fd`` directory that lists ``pid``'s descriptors, or ``None`` when every one refuses.

    The process's own (``/proc/<pid>/fd``) first. When the kernel refuses it -- as it does a task that is tearing
    down, even to root -- any other thread of the process will do: the threads share one descriptor table, so a
    live worker answers for a main thread that has already finished."""
    try:
        os.listdir(f"/proc/{pid}/fd")
        return f"/proc/{pid}/fd"
    except PermissionError:
        pass
    try:
        threads = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return None
    for tid in threads:
        if tid == str(pid):
            continue
        try:
            os.listdir(f"/proc/{pid}/task/{tid}/fd")
            return f"/proc/{pid}/task/{tid}/fd"
        except OSError:
            continue
    return None


def _descriptor_targets(pid: int, unreadable: set[int] | None):
    """Readable descriptor targets; record access denials separately from process/descriptor exit races."""
    try:
        where = _readable_fd_dir(pid)
    except FileNotFoundError:
        return  # Gone between the listing and this read.
    if where is None:
        if unreadable is not None:
            unreadable.add(pid)
        return
    try:
        descriptors = os.listdir(where)
    except PermissionError:
        if unreadable is not None:
            unreadable.add(pid)
        return
    except OSError:
        return
    for fd in descriptors:
        try:
            yield os.readlink(f"{where}/{fd}")
        except PermissionError:
            if unreadable is not None:
                unreadable.add(pid)
        except OSError:
            continue


def _socket_inodes(processes: dict[int, str], devices: dict[str, set] | None = None,
                   unreadable: set[int] | None = None) -> dict[int, tuple[int, str]]:
    """Socket inode -> ``(pid, owner)`` from each owned process's file descriptors (readable as the same user).
    ``devices`` (owner -> paths) collects the GPU device nodes (``/dev/nvidia*``) each owner holds open."""
    found = {}
    for pid, owner in processes.items():
        for target in _descriptor_targets(pid, unreadable):
            if target.startswith("socket:["):
                found.setdefault(int(target[8:-1]), (pid, owner))
            elif devices is not None and target.startswith("/dev/nvidia"):
                devices.setdefault(owner, set()).add(target)
    return found


CHANNEL_PERIOD_S = 2.0  # Channels TCP cannot count are listed sparsely: they are set up once, not per step.
GPU_PROCESSES_PERIOD_S = 30.0  # nvidia-smi is a process of its own.


class Channels:
    """The channels between owners' process trees on this host that TCP counters cannot count, accumulated over
    the run: connected unix-domain socket pairs, UDP sockets (matched by address later, across hosts), files two
    owners map shared with one of them writable (shared memory), the GPU device nodes each owner holds open, and
    NVML's compute processes when it names their pids. Each ``scan`` adds what it finds; ``changed`` tells when
    the union grew. With ``namespaces`` the unix and UDP sockets are listed in each owner's own network namespace
    (``owner_namespaces``) rather than this one's."""

    def __init__(self, owners: dict[str, list], namespaces: bool = False):
        self.owners, self.namespaces = owners, namespaces
        self.unix: dict[tuple[str, str], set] = {}
        self.udp: set[tuple[str, str, str]] = set()
        self.shm: dict[str, dict] = {}
        self.devices: dict[str, set] = {}
        self.gpu: dict | None = None
        self.gpu_at = -math.inf
        self.mig = mig_minors()
        self.cost = {"scans": 0, "wall_ns": 0, "cpu_ns": 0, "max_wall_ns": 0}

    def scan(self) -> bool:
        wall, cpu = time.monotonic_ns(), time.process_time_ns()
        before = json.dumps(self.document(), sort_keys=True)  # A snapshot: the document shares live dicts.
        tree = _process_tree(self.owners)
        inodes = _socket_inodes(tree, self.devices)
        unix, udp = [], []
        for path in (owner_namespaces(self.owners).values() if self.namespaces else [None]):
            try:
                with network_namespace(path):
                    unix += unix_diag()
                    udp += udp_diag()
            except OSError:
                if path is None:
                    raise
                continue  # The namespace's last process exited between the listing and the dump.
        self._scan_unix(inodes, unix)
        self.udp |= {(inodes[inode][1], local, peer) for local, peer, inode in udp if inode in inodes}
        self._scan_shared(tree)
        if time.monotonic() - self.gpu_at >= GPU_PROCESSES_PERIOD_S:
            self._scan_gpu(tree)
        wall, cpu = time.monotonic_ns() - wall, time.process_time_ns() - cpu
        self.cost["scans"] += 1
        self.cost["wall_ns"] += wall
        self.cost["cpu_ns"] += cpu
        self.cost["max_wall_ns"] = max(self.cost["max_wall_ns"], wall)
        return json.dumps(self.document(), sort_keys=True) != before

    def _scan_unix(self, inodes: dict[int, tuple[int, str]], pairs: list[tuple[int, int]]) -> None:
        """Connected unix-domain socket pairs between two owners."""
        for inode, peer in pairs:
            a, b = inodes.get(inode), inodes.get(peer)
            if a and b and a[1] != b[1]:
                self.unix.setdefault(tuple(sorted((a[1], b[1]))), set()).add(tuple(sorted((inode, peer))))

    @staticmethod
    def _shared_files(tree: dict[int, str]) -> dict[str, dict]:
        """``dev:inode`` -> path, the largest size each owner maps and whether any maps it writable."""
        files: dict[str, dict] = {}
        for pid, owner in tree.items():
            try:
                mapped = shared_mappings(pid)
            except OSError:
                continue
            for key, (path, size, writable) in mapped.items():
                entry = files.setdefault(key, {"path": path, "owners": {}, "writable": False})
                entry["owners"][owner] = max(entry["owners"].get(owner, 0), size)
                entry["writable"] |= writable
        return files

    def _scan_shared(self, tree: dict[int, str]) -> None:
        """Files two owners map shared, one of them writable."""
        for key, entry in self._shared_files(tree).items():
            if len(entry["owners"]) > 1 and entry["writable"]:
                kept = self.shm.setdefault(key, {"path": entry["path"], "owners": {}})
                for owner, size in entry["owners"].items():
                    kept["owners"][owner] = max(kept["owners"].get(owner, 0), size)

    def _scan_gpu(self, tree: dict[int, str]) -> None:
        """NVML's compute processes of the owners, or why it names none."""
        self.gpu_at, found = time.monotonic(), gpu_processes()
        if found.get("available"):
            pids = {str(pid): owner for pid, owner in tree.items()}
            owned = (self.gpu or {}).get("owners", {})
            for pid, uuids in found["pids"].items():
                if pid in pids:
                    owned[pids[pid]] = sorted(set(owned.get(pids[pid], [])) | set(uuids))
            self.gpu = {"available": True, "owners": owned, "hidden": found["hidden"]}
        elif self.gpu is None or not self.gpu.get("available"):
            self.gpu = found

    def document(self) -> dict:
        used = {int(path.rsplit("cap", 1)[1]) for paths in self.devices.values() for path in paths
                if path.startswith("/dev/nvidia-caps/nvidia-cap") and path.rsplit("cap", 1)[1].isdigit()}
        return {"unix": [[a, b, len(pairs)] for (a, b), pairs in sorted(self.unix.items())],
                "udp": [list(entry) for entry in sorted(self.udp)],
                "shm": [{"file": key, **entry} for key, entry in sorted(self.shm.items())],
                "gpu_devices": {owner: sorted(paths) for owner, paths in sorted(self.devices.items())},
                "mig": {str(minor): self.mig[minor] for minor in sorted(used) if minor in self.mig},
                "gpu_processes": self.gpu}


def open_output(path: Path):
    """``path`` created or truncated for writing, as a text stream, never through a symbolic link below the work root.

    A sampler writes into the attempt folder, which a Docker component's workspace mounts into its container: a link
    a container planted there (the file, or a folder on its way) must not make the sampler -- root under ``sudo`` --
    truncate, create or give away a file elsewhere on the host. Below the work root (this script's folder, private
    to its user) every component is opened without following links; a path outside it (a caller of the module
    itself) is opened as given."""
    path = Path(os.path.abspath(path))
    base = Path(os.path.abspath(Path(__file__).parent))
    try:
        relative = path.relative_to(base)
    except ValueError:
        return path.open("w")
    descriptor = os.open(base, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for part in relative.parts[:-1]:
            inner = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = inner
        # Non-blocking: a FIFO planted in its place must not hang the sampler (no reader: refused at once).
        fd = os.open(relative.parts[-1], os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o644,
                     dir_fd=descriptor)
    finally:
        os.close(descriptor)
    if not stat.S_ISREG(os.fstat(fd).st_mode):  # A device node or FIFO is refused before anything is written to it.
        os.close(fd)
        raise OSError(f"{path} is not a regular file")
    os.set_blocking(fd, True)
    os.ftruncate(fd, 0)
    if os.getuid() == 0 and os.environ.get("SUDO_UID", "").isdigit():
        gid = os.environ.get("SUDO_GID", "")
        os.fchown(fd, int(os.environ["SUDO_UID"]), int(gid) if gid.isdigit() else -1)
    return os.fdopen(fd, "w")


def _write_tcp_header(out, owners: dict[str, list], uid: int | None, period: float, channels: bool, follow: bool,
                      flows: str | None = None) -> None:
    """The ``tcp.jsonl`` header. ``flows`` is where the flow tracer of the same sampler writes, relative to the
    export directory (``flows/flows.jsonl``): the reduction then knows a tracer was asked for, and that a missing
    or failed flows file is a fallback to say, not a run without one. Without a tracer the key is absent, so the
    header is byte for byte what it was."""
    out.write(json.dumps({"header": {"owners": owners, "uid": uid, "period_s": period,
                                     "source": "sock_diag inet_diag dump with tcp_info (bytes_acked, bytes_received)",
                                     **({"namespaces": "owner"} if uid is None else {}),
                                     **({"owners_file": True} if follow else {}),
                                     **({"channel_period_s": CHANNEL_PERIOD_S} if channels else {}),
                                     **({"flows": flows} if flows else {})}}) + "\n")


def _merge_owners(owners: dict[str, list], added: dict, identities: dict[str, list[str]] | None = None) -> bool:
    """Add ``added``'s owners and root processes (``[pid, start ticks]``) to ``owners``, which only grow; whether any
    was new.

    A root may carry a third element, its owner's identity (a container id, or the host-view cgroup path of a
    Kubernetes container): it goes to ``identities``, never into ``owners``, whose roots stay ``[pid, start ticks]``
    for every reader of them (the header, the process tree, the channel lister). The flow tracer places an owner
    whose root cannot be verified by that identity (``CgroupOwners.rescan``). A new identity alone is not growth:
    the owners, and so the TCP attribution, are what they were."""
    grew = False
    for owner, processes in added.items():
        roots = owners.setdefault(str(owner), [])
        for root in processes:
            pid, ticks = int(root[0]), str(root[1])
            if [pid, ticks] not in roots:
                roots.append([pid, ticks])
                grew = True
            if identities is not None and len(root) > 2 and root[2]:
                known = identities.setdefault(str(owner), [])
                if str(root[2]) not in known:
                    known.append(str(root[2]))
    return grew


def _owners_file(path: Path, seen: tuple | None) -> tuple[dict | None, tuple | None]:
    """The owners file's document when it changed since ``seen`` (its identity at the last load), else ``None``."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None, seen
    identity = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
    if identity == seen:
        return None, seen
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError):
        return None, seen  # Being replaced: the next read loads it.
    return (document if isinstance(document, dict) else None), identity


def _follow_owners(path: Path | None, seen: tuple | None, owners: dict[str, list], out,
                   identities: dict[str, list[str]] | None = None) -> tuple[tuple | None, bool]:
    """Merge the owners file's new owners into ``owners`` (none without ``path``), and their roots' identities into
    ``identities`` (``_merge_owners``), writing an ``owners`` line (the union, ``t_ns``) when it grew. Returns the
    file's identity at the last load and whether it grew."""
    if path is None:
        return seen, False
    added, seen = _owners_file(path, seen)
    if not (added and _merge_owners(owners, added, identities)):
        return seen, False
    out.write(json.dumps({"owners": owners, "t_ns": time.monotonic_ns()}) + "\n")
    return seen, True


# The kernel's flag on a task that has begun to exit (include/linux/sched.h): set before its descriptors go, and
# while it is set ``/proc/<pid>/fd`` refuses even root, though the task may still read as running.
PF_EXITING = 0x4


def _process_exited(pid: int) -> bool:
    """Ignore a denied fd directory only once the entire process is exiting or has exited: a zombie, or a task the
    kernel has flagged as exiting, with no other thread left. A process with another live thread is not gone -- its
    descriptors are read through that thread (``_readable_fd_dir``) -- so only a process none of whose threads can be
    read, and that is not exiting, counts as unreadable."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        # A zombie leader can still have live workers holding sockets. Field 20
        # counts all threads, including that leader; do not ignore those workers.
        if fields[17] not in ("0", "1"):
            return _threads_exiting(pid)
        return fields[0] in ("Z", "X", "x") or bool(int(fields[6]) & PF_EXITING)
    except FileNotFoundError:
        return True
    except (OSError, IndexError, ValueError):
        return False  # Unknown state cannot establish that missing ownership is harmless.


def _threads_exiting(pid: int) -> bool:
    """Whether every thread of ``pid`` is a zombie or flagged as exiting: the process is going, whichever thread
    the kernel removes last."""
    try:
        threads = os.listdir(f"/proc/{pid}/task")
    except FileNotFoundError:
        return True
    except OSError:
        return False
    for tid in threads:
        try:
            fields = Path(f"/proc/{pid}/task/{tid}/stat").read_text().rsplit(")", 1)[1].split()
        except FileNotFoundError:
            continue  # That thread is gone already.
        except OSError:
            return False
        try:
            if not (fields[0] in ("Z", "X", "x") or int(fields[6]) & PF_EXITING):
                return False
        except (IndexError, ValueError):
            return False
    return True


def _counted(owner_uid: int, uid: int | None) -> bool:
    """Whether a socket of ``owner_uid`` is counted: this user's, or any user's when ``uid`` is ``None`` (the sampler
    then reads only the owners' own network namespaces, so every socket there is theirs or their peers')."""
    return uid is None or owner_uid == uid


def _attribute_sockets(owners: dict[str, list], rows: list, uid: int | None, issues: dict | None = None,
                       tree: dict[int, str] | None = None) -> tuple[dict[int, tuple[int, str]], set[int], bool, int]:
    """The owned processes' socket inodes, the other counted sockets in ``rows``, and whether every owner's process
    has exited, plus the number of processes whose sockets could not be attributed: their descriptors, or their
    ``stat`` (so their place in a tree), could not be read, and they had not exited.

    ``issues`` receives the breakdown the sampler writes on a rescan read: ``unreadable_stat`` (how many of those
    were refused their ``stat``) and ``unverified_roots`` (``[owner, pid, "unreadable"|"mismatch"]``). An unverified
    root is not an exited one: owners are gone only when no root is in the tree and none is unverified, because an
    unverified root's tree may still be running, unseen.

    ``tree`` is ``_process_tree(owners)`` when the caller walked it already (the flow tracer's cgroup rescan on the
    same read uses it too): ``/proc`` is walked once per rescan, not once per user of it."""
    if tree is None:
        tree = _process_tree(owners)
    unreadable_stat = set(getattr(tree, "unreadable_stat", ()))
    unverified = list(getattr(tree, "unverified", ()))
    unreadable: set[int] = set(unreadable_stat)
    inodes = _socket_inodes(tree, unreadable=unreadable)
    missing = {pid for pid in unreadable if not _process_exited(pid)}
    if issues is not None:
        issues["unreadable_stat"] = len(missing & unreadable_stat)
        issues["unverified_roots"] = unverified
    others = {inode for _, _, inode, owner_uid, _, _ in rows if _counted(owner_uid, uid) and inode not in inodes}
    return inodes, others, not tree and not unverified, len(missing)


def _tcp_rows(owners: dict[str, list], namespaces: bool,
              vanished: set[int] | None = None) -> tuple[list, dict[int, int]]:
    """One read of established TCP connections: this namespace's, or with ``namespaces`` each owner's own, and each
    socket's namespace inode in the latter case. A namespace that could not be dumped (its last process exited
    between the listing and the dump) is added to ``vanished``: whatever its sockets carried is missing from this
    read, so it is counted, not skipped silently."""
    if not namespaces:
        return tcp_diag(), {}
    rows, where = [], {}
    for inode, path in owner_namespaces(owners).items():
        try:
            with network_namespace(path):
                found = tcp_diag()
        except OSError:
            if vanished is not None:
                vanished.add(inode)
            continue
        rows += found
        where.update((row[2], inode) for row in found)
    return rows, where


class _TcpSockets:
    """The connections a sampler has seen: their ids, which are attributed, and their last counters."""

    def __init__(self, out):
        self.out = out
        self.ids: dict[tuple[int, str, str], int] = {}  # (inode, local, peer) -> id
        self.attributed: set[int] = set()
        self.last: dict[int, tuple[int, int]] = {}
        # Inode -> socket cookie of the owned sockets, filled on rescans only while the flow tracer runs: the cookie on
        # a complete ``socket`` line is what joins the connection to its traced flow (the reduction's cross-check).
        # Empty without the tracer, so the lines are what they were.
        self.cookies: dict[int, int] = {}

    def ident(self, inode: int, local: str, peer: str, owned: tuple[int, str] | None, netns: int | None = None) -> int:
        """The connection's id; a connection first seen gets a ``socket`` line (``owner`` ``null`` until attributed),
        and again, complete, when it is first attributed, with its network namespace's inode when the sampler reads
        the owners' namespaces (``netns``: the namespace a loopback address belongs to).

        In that namespace mode an unattributed connection's first line is complete too (``local``, ``peer``,
        ``netns``): every socket there is an owner's or a peer's, so one no owner's process holds (a foreign socket:
        an exec'd process, a sidecar) is traffic of that Pod the reduction reports as ``unowned`` with its bytes,
        instead of a line it cannot place and drops. In this user's mode such a socket is just another process of
        the user's (its ssh, its agent), so its line stays bare."""
        key = (inode, local, peer)
        if key not in self.ids:
            self.ids[key] = len(self.ids)
            if owned is None:
                line = {"id": self.ids[key], "inode": inode, "owner": None}
                if netns is not None:
                    line.update(local=local, peer=peer, netns=netns)
                self.out.write(json.dumps({"socket": line}) + "\n")
        ident = self.ids[key]
        if owned is not None and ident not in self.attributed:
            self.attributed.add(ident)
            pid, owner = owned
            self.out.write(json.dumps({"socket": {"id": ident, "inode": inode, "owner": owner, "pid": pid,
                                                  "local": local, "peer": peer,
                                                  **({"netns": netns} if netns is not None else {}),
                                                  **({"cookie": self.cookies[inode]} if inode in self.cookies
                                                     else {})}}) + "\n")
        return ident

    def counters(self, rows: list, inodes: dict[int, tuple[int, str]], uid: int | None,
                 where: dict[int, int] | None = None) -> tuple[list[list[int]], int]:
        """Every counted connection whose counters changed (``[id, bytes_acked, bytes_received]``), owned or not
        yet, and how many owned ones are open. ``where`` gives each socket's namespace inode (``_tcp_rows``)."""
        changed, count = [], 0
        for local, peer, inode, owner_uid, acked, received in rows:
            owned = inodes.get(inode)
            if owned is None and not _counted(owner_uid, uid):
                continue
            count += owned is not None
            ident = self.ident(inode, local, peer, owned, (where or {}).get(inode))
            if self.last.get(ident) != (acked, received):
                self.last[ident] = (acked, received)
                changed.append([ident, acked, received])
        return changed, count


def _list_channels(found: Channels | None, listed: float, out) -> tuple[Channels | None, float]:
    """Every ``CHANNEL_PERIOD_S``, a ``channels`` line when the union grew. Returns the lister (``None`` once the
    namespace refuses a listing) and when it last listed."""
    if found is None or time.monotonic() - listed < CHANNEL_PERIOD_S:
        return found, listed
    listed = time.monotonic()
    try:
        grew = found.scan()
    except OSError as exc:  # A listing the namespace refuses never stops the TCP counters.
        out.write(json.dumps({"channel_error": str(exc)}) + "\n")
        return None, listed
    if grew:
        out.write(json.dumps({"channels": found.document(), "t_ns": time.monotonic_ns()}) + "\n")
    return found, listed


def _write_tcp_read(out, start: int, end: int, count: int, changed: list, unreadable: int,
                    issues: dict | None = None) -> None:
    """One read line. ``issues`` (``unreadable_stat``, ``unverified_roots``, ``foreign``, ``vanished_netns``) are the
    attribution gaps found with it, written only when non-zero, as ``unreadable_processes`` is: a reader that does
    not know a key ignores it."""
    row = {"start_ns": start, "end_ns": end, "open": count, "c": changed}
    if unreadable:
        row["unreadable_processes"] = unreadable
    row.update({key: value for key, value in (issues or {}).items() if value})
    out.write(json.dumps(row) + "\n")


FLOWS_SCHEMA_VERSION = 1
FLOWS_SOURCE = "ebpf cgroup_skb"


def _flow_row(directions: dict[str, tuple]) -> tuple[int, ...]:
    """One flow's ``f`` columns after its id: ``out_payload, in_payload, out_wire, in_wire, out_packets, in_packets,
    last_ns, first_ns``, egress as out and ingress as in. A direction never seen is zero; ``first_ns`` is the
    earliest of the seen directions' and ``last_ns`` the latest."""
    out = directions.get("egress", (0, 0, 0, 0, 0))
    into = directions.get("ingress", (0, 0, 0, 0, 0))
    firsts = [value[3] for value in directions.values() if value[3]]
    return (out[0], into[0], out[1], into[1], out[2], into[2],
            max(value[4] for value in directions.values()), min(firsts) if firsts else 0)


class _Flows:
    """The eBPF flow tracer's half of a TCP sampler: it reads the tracer's maps on every read of the sampler's loop
    and writes ``flows.jsonl`` (``ovperf.multinode.flows`` reads it), the sock_diag half being ``tcp.jsonl``.

    Lines, one JSON object each, every timestamp CLOCK_MONOTONIC ns on this host:

    - ``header``: ``schema_version``, ``source``, ``period_s``, ``kernel``, ``map``, ``cgroup_root``, ``owners``,
      ``uid``, ``idle_s``;
    - ``flow_error``: why the tracer did not start (``stage`` ``feature``, ``map_create``, ``prog_load``,
      ``attach`` or ``read``, ``errno``, ``message``, ``verifier_log``), or why its reads stopped (``read``);
    - ``cgroup``: ``CgroupOwners``' record of a cgroup id the flows carry, when it is new or changed;
    - ``flow``: a flow when first seen (``id``, ``cgroup``, ``cookie``, ``protocol``, ``local``, ``peer``), and again
      with ``owner`` and ``pid`` when a socket-cookie join placed it (its cgroup is not one owner's alone);
    - a read: ``start_ns``/``end_ns`` around the map walk, ``f`` (``[id, out_payload, in_payload, out_wire,
      in_wire, out_packets, in_packets, last_ns, first_ns]``, cumulative, of each flow whose counters changed; a
      flow first seen is always written), and when they changed since the last read that wrote them, ``drops``
      (cumulative ``map_full``, ``map_full_bytes``, ``parse``, ``other_full``), ``overflow`` (cumulative
      ``{cgroup: [payload bytes, packets]}`` the flow map had no room for) and ``other`` (cumulative ``{cgroup:
      [wire bytes, packets]}`` neither TCP nor UDP); ``evicted`` and ``evict_races`` are this read's own counts,
      written when non-zero;
    - ``flow_cost``, once at the end: what the reads and attribution cost, the programs' own run time, and the
      file's size.

    A flow is one socket's traffic with one peer: the egress and ingress entries of a (cgroup, cookie, protocol,
    local, peer) fold into it, as a TCP socket's ``bytes_acked`` and ``bytes_received`` share one id. Its counters
    never go back: an entry the tracer evicted after ``idle_s`` keeps its last values here, and a direction evicted
    while the other still runs keeps counting in the same row.

    Attribution follows the TCP sampler's rescans (``TCP_RESCAN_S``): the cgroups are rescanned with them, when the
    owners grew, and when a flow names a cgroup id not known yet. A flow seen before its cgroup's record is counted
    from first sight and attributed when the record comes, as a TCP socket attributed late keeps its baseline. A
    flow of a cgroup no single owner holds is joined to its process by socket cookie, at most every
    ``TCP_RESCAN_S``, retried only while it keeps changing; what no join reaches stays unowned, with its bytes.

    Nothing here ever stops the TCP sampler: a tracer that cannot start, a read that fails or a bug in the
    attribution writes one ``flow_error`` and ends the flow reads, and the reduction falls back to ``tcp.jsonl``."""

    def __init__(self, out, path: Path, tracer: FlowTracer | None, *, namespaces: bool):
        self.out, self.path, self.tracer, self.namespaces = out, path, tracer, namespaces
        self.cgroups = CgroupOwners() if tracer is not None else None
        self.ids: dict[tuple, int] = {}  # (cgroup, cookie, protocol, local, peer) -> flow id
        self.meta: dict[int, tuple] = {}  # flow id -> its key: (cgroup, cookie, protocol, local, peer)
        self.values: dict[int, dict[str, tuple]] = {}  # flow id -> direction -> its cumulative values
        self.written: dict[int, tuple[int, ...]] = {}  # flow id -> the columns last written (a tuple: untracked by the GC)
        self.seen: set[int] = set()  # the cgroup ids the flows carry
        self.unjoined: set[int] = set()  # flows not placed by a join, changed since the last join tried them
        self.joined: set[int] = set()
        self.overflow: dict[tuple, tuple] = {}
        self.last: dict[str, object] = {}  # drops, overflow and other, as last written
        self.evicted = self.evict_races = 0
        self.rescanned = self.join_tried = -math.inf
        self.stats = {"reads": 0, "wall_ns": 0, "cpu_ns": 0, "max_wall_ns": 0, "entries": 0, "max_entries": 0,
                      "attribution_wall_ns": 0, "attribution_cpu_ns": 0, "rescans": 0, "joins": 0}
        self.cost: dict | None = None  # The programs' own, taken before they are closed.

    @classmethod
    def start(cls, path: Path, owners: dict[str, list], period: float, uid: int | None, namespaces: bool,
              **options) -> _Flows | None:
        """Open ``path``, write the header and start the tracer (``start_flow_tracer``, with ``options``); a tracer
        that cannot start leaves its ``flow_error`` as the file's verdict. ``None`` only when the file itself cannot
        be written: the reduction then finds no flows file and says so."""
        try:
            out = open_output(path)  # Written as root under sudo, given to the agent's user, who collects it.
        except OSError as exc:
            print(f"flow tracer: cannot write {path}: {exc}", file=sys.stderr)
            return None
        out.write(json.dumps({"header": {
            "schema_version": FLOWS_SCHEMA_VERSION, "source": FLOWS_SOURCE, "period_s": period,
            "kernel": os.uname().release, "cgroup_root": str(options.get("cgroup_root", CGROUP_ROOT)),
            "map": {"max_entries": options.get("max_entries", FLOW_MAX_ENTRIES),
                    "overflow_entries": options.get("overflow_entries", FLOW_OVERFLOW_ENTRIES), "prealloc": False},
            "idle_s": options.get("idle_s", FLOW_IDLE_S), "owners": owners, "uid": uid,
            **({"namespaces": "owner"} if namespaces else {})}}) + "\n")
        tracer, error = start_flow_tracer(**options)
        if error is not None:
            out.write(json.dumps(error) + "\n")
        out.flush()
        return cls(out, path, tracer, namespaces=namespaces)

    @property
    def active(self) -> bool:
        return self.tracer is not None

    def _stop(self, record: dict) -> None:
        """Write why the reads stop, keep the programs' cost, and detach: the TCP sampler goes on alone."""
        self.out.write(json.dumps(record) + "\n")
        if self.tracer is not None:
            self.cost = self.tracer.cost()
            self.tracer.close()
            self.tracer = None

    def read(self) -> dict | None:
        """One read of the maps, its own CLOCK_MONOTONIC bracket, or ``None`` when the tracer is not running (any
        more): a failed read writes its ``flow_error`` and ends the flow reads."""
        if self.tracer is None:
            return None
        try:
            return self.tracer.read()
        except FlowError as error:
            self._stop(error.record())
        except Exception as error:  # A bug here must not cost the run its TCP sampler.
            self._stop(FlowError("read", getattr(error, "errno", None), f"{type(error).__name__}: {error}").record())
        return None

    def socket_cookies(self, owners: dict[str, list]) -> dict[int, int]:
        """Cookie -> inode of the sockets in the owners' namespaces (``owner_socket_cookies``); a dump that fails is
        no cookie, never an error: the joins and the cross-check wait for the next rescan."""
        try:
            return owner_socket_cookies(owners, self.namespaces)
        except OSError:
            return {}

    def record(self, read: dict, owners: dict[str, list], *, tree: dict[int, str] | None = None,
               inodes: dict[int, tuple[int, str]] | None = None, cookies: dict[int, int] | None = None,
               grew: bool = False, identities: dict[str, list[str]] | None = None) -> None:
        """Write one read (``read``, ``FlowTracer.read``'s) with what is new about its flows and cgroups.

        ``tree``, ``inodes`` and ``cookies`` are the TCP sampler's own when it rescanned at this read (its process
        tree, its owned sockets' inodes and the cookie dump), shared so ``/proc`` and the sockets are read once;
        ``grew`` says the owners grew at this read; ``identities`` places owners whose root cannot be verified."""
        try:
            self._record(read, owners, tree, inodes, cookies, grew, identities)
        except Exception as error:  # Attribution is best effort; the TCP sampler never pays for a bug in it.
            self._stop(FlowError("read", getattr(error, "errno", None),
                                 f"attribution: {type(error).__name__}: {error}").record())

    def _record(self, read, owners, tree, inodes, cookies, grew, identities) -> None:
        changed = self._fold(read)
        cpu, began = time.thread_time_ns(), time.monotonic_ns()
        now = time.monotonic()
        unknown = self.seen - set(self.cgroups.records) - self.cgroups.gone
        if tree is not None or grew or (unknown and now - self.rescanned >= TCP_RESCAN_S):
            if tree is None:
                tree = _process_tree(owners)
            for record in self.cgroups.rescan(owners, tree, seen=self.seen, identities=identities):
                self.out.write(json.dumps({"cgroup": record}) + "\n")
            self.rescanned, self.stats["rescans"] = now, self.stats["rescans"] + 1
        self._join(owners, tree, inodes, cookies, now)
        self.stats["attribution_wall_ns"] += time.monotonic_ns() - began
        self.stats["attribution_cpu_ns"] += time.thread_time_ns() - cpu
        self._write_read(read, changed)

    def _fold(self, read: dict) -> list[list[int]]:
        """Fold the read's entries into flows, writing a ``flow`` line for each new one; the flows whose columns
        changed, as ``f`` rows."""
        touched = set()
        for (cgroup, cookie, protocol, direction, local, peer), value in read["flows"].items():
            key = (cgroup, cookie, protocol, local, peer)
            ident = self.ids.get(key)
            if ident is None:
                ident = self.ids[key] = len(self.ids)
                self.meta[ident] = key
                self.seen.add(cgroup)
                self.out.write(json.dumps({"flow": {"id": ident, "cgroup": cgroup, "cookie": cookie,
                                                    "protocol": protocol, "local": local, "peer": peer}}) + "\n")
            self.values.setdefault(ident, {})[direction] = tuple(value)
            touched.add(ident)
        changed = []
        for ident in sorted(touched):
            row = _flow_row(self.values[ident])
            if self.written.get(ident) != row:
                self.written[ident] = row
                changed.append([ident, *row])
                if ident not in self.joined:
                    self.unjoined.add(ident)
        for key, value in read.get("overflow", {}).items():
            self.overflow[key] = tuple(value)  # An evicted key is reported once, final: keep it.
        return changed

    def _join(self, owners, tree, inodes, cookies, now: float) -> None:
        """Place the changed flows of shared cgroups by socket cookie, at most every ``TCP_RESCAN_S`` (or whenever
        the TCP sampler's rescan already read the sockets): a join reads every owned process's descriptors."""
        pending = set()
        for ident in list(self.unjoined):
            cgroup = self.meta[ident][0]
            if cgroup not in self.cgroups.records:
                continue  # Not resolved yet: its record decides whether it needs a join.
            if self.cgroups.needs_join(cgroup):
                pending.add(ident)
            else:
                self.unjoined.discard(ident)
        if not pending or (cookies is None and now - self.join_tried < TCP_RESCAN_S):
            return
        if cookies is None:
            cookies = self.socket_cookies(owners)
        if inodes is None:
            inodes = _socket_inodes(tree if tree is not None else _process_tree(owners))
        placed = cookie_owners(cookies, inodes)
        for ident in sorted(pending):
            cgroup, cookie, protocol, local, peer = self.meta[ident]
            if cookie in placed:
                pid, owner = placed[cookie]
                self.joined.add(ident)
                self.out.write(json.dumps({"flow": {"id": ident, "cgroup": cgroup, "cookie": cookie,
                                                    "protocol": protocol, "local": local, "peer": peer,
                                                    "owner": owner, "pid": pid}}) + "\n")
        self.unjoined -= pending  # Tried again only once they change again: an idle unjoined flow costs nothing.
        self.join_tried, self.stats["joins"] = now, self.stats["joins"] + 1

    def _changed(self, name: str, value) -> bool:
        if self.last.get(name) == value:
            return False
        self.last[name] = value
        return True

    def _write_read(self, read: dict, changed: list[list[int]]) -> None:
        row: dict = {"start_ns": read["start_ns"], "end_ns": read["end_ns"], "f": changed}
        drops = dict(read.get("drops") or {})
        if self._changed("drops", drops):
            row["drops"] = drops
        overflow: dict[str, list[int]] = {}
        for (cgroup, *_), (payload, _, packets, *_) in self.overflow.items():
            total = overflow.setdefault(str(cgroup), [0, 0])
            total[0], total[1] = total[0] + payload, total[1] + packets
        if overflow and self._changed("overflow", overflow):
            row["overflow"] = overflow
        other = {str(cgroup): [wire, packets] for cgroup, (wire, packets) in sorted((read.get("other") or {}).items())}
        if other and self._changed("other", other):
            row["other"] = other
        for name in ("evicted", "evict_races"):  # Cumulative in the tracer, this read's own here.
            total = int(read.get(name) or 0)
            if total > getattr(self, name):
                row[name] = total - getattr(self, name)
                setattr(self, name, total)
        self.out.write(json.dumps(row) + "\n")
        stats = self.stats
        stats["reads"] += 1
        stats["wall_ns"] += int(read.get("wall_ns") or 0)
        stats["cpu_ns"] += int(read.get("cpu_ns") or 0)
        stats["max_wall_ns"] = max(stats["max_wall_ns"], int(read.get("wall_ns") or 0))
        stats["entries"] = int(read.get("entries") or 0)
        stats["max_entries"] = max(stats["max_entries"], stats["entries"])

    def close(self) -> None:
        """Write ``flow_cost`` (when the tracer ever ran), detach the programs and close the file."""
        try:
            if self.tracer is not None:
                self.cost = self.tracer.cost()
            if self.cost is not None or self.stats["reads"]:
                self.out.flush()
                self.out.write(json.dumps({"flow_cost": {
                    **self.stats, "evicted": self.evicted, "evict_races": self.evict_races,
                    "flows": len(self.ids), "cgroups": len(self.seen), **(self.cost or {}),
                    "bytes_written": self.out.tell()}}) + "\n")
        finally:
            if self.tracer is not None:
                self.tracer.close()
                self.tracer = None
            self.out.close()


def _lineage() -> tuple[int, int | None]:
    """This process's parent and that parent's parent (``None`` when unreadable)."""
    parent = os.getppid()
    try:
        return parent, int(Path(f"/proc/{parent}/stat").read_text().rsplit(")", 1)[1].split()[1])
    except (OSError, IndexError, ValueError):
        return parent, None


def _orphaned(lineage: tuple[int, int | None]) -> bool:
    """Whether the processes that started this one are gone (``lineage``: ``_lineage()`` at start). A sampler with
    the flow tracer runs as ``sudo``'s child, and ``sudo`` as the supervisor's: if the supervisor is killed or its
    ssh session drops, ``sudo`` is re-parented and may live on, so the parent alone (``parent_gone``) is not enough.
    Either one re-parented means nobody will stop or collect this sampler, which must not outlive the run with its
    programs attached to every packet of the host. It needs no environment variable, which ``sudo`` resets."""
    if parent_gone(lineage[0]):
        return True
    return lineage[1] is not None and _lineage()[1] != lineage[1]


def sample_tcp(owners: dict[str, list], output: Path, period: float, deadline: float, *, channels: bool = False,
               owners_path: Path | None = None, namespaces: bool = False, flows_path: Path | None = None,
               uid: int | None = None, flow_options: dict | None = None) -> None:
    """Per-connection TCP byte counters of the sockets owned by ``owners``' process trees, until stopped.

    ``owners`` maps a name (a component, or a relay such as ``relay:<component>``) to its root processes
    (``[pid, start ticks]``); every descendant's sockets are its own. Each period, one netlink dump reads
    every established connection's ``bytes_acked`` and ``bytes_received``; sockets of this user not yet
    attributed trigger a rescan of the owned processes' descriptors (at most every ``TCP_RESCAN_S``).

    Every established connection of this user is counted from the first read that sees it, owned or not yet:
    a connection attributed later (an owner added later, or a rescan the period throttled) still has its counters
    at every read since it appeared, so a window's baseline is the read before it whenever ownership was learned.
    The owners are this user's processes (it reads their ``/proc/<pid>/fd``), so their connections are this user's.

    JSON lines: a ``header``; a ``socket`` line when a connection is first seen (``id``, ``inode``, ``owner``
    ``null`` until it is attributed) and again, complete (``owner``, ``pid``, ``local``, ``peer``), when it is
    attributed; then per read ``start_ns``/``end_ns`` (CLOCK_MONOTONIC) and ``c``, ``[id, bytes_acked,
    bytes_received]`` of the connections whose counters changed (a connection first seen is always written), and
    ``open``, how many owned connections the read found. SIGTERM records a final read.

    Nothing that leaves a connection unattributed is dropped silently. A rescan read also writes, when non-zero,
    ``unreadable_processes`` (processes whose descriptors or ``stat`` could not be read, that had not exited),
    ``unreadable_stat`` (how many of them by ``stat``), ``unverified_roots`` (``[owner, pid,
    "unreadable"|"mismatch"]``: a root whose start ticks could not be read, or a live process under its pid started
    at another time) and, with ``namespaces``, ``foreign`` (connections in the owners' namespaces no owner holds,
    each with a complete ``socket`` line, ``owner`` ``null``, so that their bytes are reported as ``unowned``). Any
    read writes ``vanished_netns``, the owners' namespaces it could not dump. An unverified root never counts as an
    exited one, so a sampler without ``owners_path`` keeps reading while one is left.

    With ``owners_path`` the owners can grow while it runs (it may start with none): the file holds a JSON object
    like ``owners``, replaced whole by its writer; each time it changes, the new owners are merged and an
    ``owners`` line (the union, ``t_ns``) is written, and they are attributed from the read that follows. Without it, it
    stops by itself once no root process is left, after a final read (the owners have exited: whatever they
    measured has ended).

    With ``channels``, every ``CHANNEL_PERIOD_S`` it also lists the channels TCP cannot count (``Channels``): a
    ``channels`` line (``t_ns`` and the union so far) whenever the union grew, and a ``channel_cost`` line
    (scans, wall and CPU time spent on them) when it stops.

    With ``namespaces`` the owners are processes of other network namespaces (Kubernetes Pods, containers): each read
    dumps every owner's own namespace (``owner_namespaces``) instead of this one, counts its sockets whatever user
    holds them (``uid`` ``null`` in the header), and writes each attributed socket's namespace inode (``netns``).
    Entering another namespace and reading another user's descriptors need root: run it with ``sudo``. Its output
    is then given to the invoking user (``SUDO_UID``), who collects it.

    With ``flows_path`` the same sampler runs the eBPF flow tracer (``FlowTracer``, ``_Flows``) and writes its flows
    there: every TCP and UDP flow of the host, short-lived ones included, by its socket's cgroup. It needs root, so
    the sampler then runs under ``sudo``; ``uid`` keeps the sock_diag half counting the invoking user's sockets (the
    agent's), not root's, and is ignored with ``namespaces``, where every user's socket counts. The map read has a
    bracket of its own, taken right after the sock_diag dump in the same read, so both share one clock while a slow
    map walk never widens the TCP bracket: ``tcp.jsonl`` is what it would be without the tracer, except for its
    header's ``flows`` (where the flows go) and the ``cookie`` of each complete ``socket`` line (what joins it to its
    flow). The tracer never stops the sampler: if it cannot start or a read fails, ``flows.jsonl`` says why
    (``flow_error``) and the TCP counters go on, the reduction's fallback. Running as root with programs attached to
    every packet of the host, it also stops, after its read, once the processes that started it are gone
    (``_orphaned``). ``flow_options`` are ``start_flow_tracer``'s (map sizes, idle eviction, roots for tests).
    """
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    uid = None if namespaces else (os.getuid() if uid is None else uid)
    end_at = time.monotonic() + deadline
    initial, owners, identities = owners, {}, {}
    _merge_owners(owners, initial, identities)
    follow, seen = owners_path is not None, None
    inodes: dict[int, tuple[int, str]] = {}
    foreign: set[int] = set()
    scanned = -math.inf
    found = Channels(owners, namespaces) if channels else None  # Shares ``owners``: it lists the owners added later too.
    listed, count, unreadable = -math.inf, None, 0
    lineage = _lineage() if flows_path is not None else None
    with open_output(output) as out:  # Under sudo, given to the agent's user, who collects it.
        relative = None
        if flows_path is not None:
            try:
                relative = str(flows_path.relative_to(output.parent.parent))  # flows/flows.jsonl under export/
            except ValueError:
                relative = str(flows_path)
        _write_tcp_header(out, owners, uid, period, channels, follow, relative)
        sockets = _TcpSockets(out)
        traced = None
        try:
            if flows_path is not None:
                traced = _Flows.start(flows_path, owners, period, uid, namespaces, **(flow_options or {}))
            while True:
                seen, grew = _follow_owners(owners_path, seen, owners, out, identities)
                if grew:
                    scanned, foreign = -math.inf, set()  # Their sockets are attributed at this read.
                start, vanished = time.monotonic_ns(), set()
                rows, where = _tcp_rows(owners, namespaces, vanished)
                end = time.monotonic_ns()  # The counters' acquisition; attribution below reads no counter.
                # The maps right after, in a bracket of their own: adjacent to the dump, never inside it.
                flow_read = traced.read() if traced is not None else None
                unknown = {inode for _, _, inode, owner_uid, _, _ in rows
                           if _counted(owner_uid, uid) and inode not in inodes and inode not in foreign}
                exited, rescanned, issues = False, False, {}
                tree = cookies = None
                # No owned connection open in the last read either: the owners may have exited.
                if (unknown or not inodes or count == 0) and time.monotonic() - scanned >= TCP_RESCAN_S:
                    tree = _process_tree(owners)
                    inodes, foreign, gone, unreadable = _attribute_sockets(owners, rows, uid, issues, tree)
                    if namespaces:  # Sockets in the owners' namespaces no owner's process holds.
                        issues["foreign"] = len(foreign)
                    exited = gone and not follow  # Every owner's process has exited: this read is the last.
                    scanned, rescanned = time.monotonic(), True
                    if traced is not None and traced.active:  # The cookies that join sockets to their flows.
                        cookies = traced.socket_cookies(owners)
                        sockets.cookies.update((inode, cookie) for cookie, inode in cookies.items() if inode in inodes)
                changed, count = sockets.counters(rows, inodes, uid, where)
                # The counts are the re-scan's, so they are written on that read alone: repeated on the reads after it,
                # one moment's denials would read as seconds of them. A vanished namespace is this read's own miss.
                issues["vanished_netns"] = len(vanished)
                _write_tcp_read(out, start, end, count, changed, unreadable if rescanned else 0, issues)
                if flow_read is not None:
                    traced.record(flow_read, owners, tree=tree, inodes=inodes if rescanned else None,
                                  cookies=cookies, grew=grew, identities=identities)
                    traced.out.flush()
                found, listed = _list_channels(found, listed, out)
                out.flush()
                orphaned = lineage is not None and _orphaned(lineage)
                if exited or orphaned or stop.is_set() or time.monotonic() >= end_at:
                    return
                stop.wait(period)
        finally:
            if found is not None:
                out.write(json.dumps({"channel_cost": found.cost}) + "\n")
            if traced is not None:
                traced.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="The run-owned node supervisor ovperf.multinode stages on each host "
                                                 "and starts itself; not a command for people.")
    parser.add_argument("action", choices=("serve", "request", "info", "network", "tcp", "prepare"),
                        help="serve: own an attempt; request: send one JSON request (stdin) to it; info: protocol and "
                             "source digest; network/tcp: run a sampler; prepare: create or check the work root")
    parser.add_argument("root", type=Path, nargs="?",
                        help="the attempt folder (serve, request), the samples file (network, tcp) or the work root "
                             "(prepare)")
    parser.add_argument("--owner-label", default=OWNER_LABEL, help="the container label that marks the run's ownership")
    parser.add_argument("--container-prefix", default="ovperf", help="the name prefix of the run's containers")
    parser.add_argument("--run-id", help="serve: the run's hexadecimal identity")
    parser.add_argument("--resource", action="append", default=[], help="serve: a resource to lease (repeatable)")
    parser.add_argument("--lease-s", type=float, default=30, help="serve: seconds of ownership each heartbeat renews")
    parser.add_argument("--run-s", type=float, default=7200,
                        help="the absolute limit in seconds: serve stops and cleans up, a sampler stops")
    parser.add_argument("--request-timeout", type=float, default=10, help="request: seconds to wait for the answer")
    parser.add_argument("--pid", type=int, help="network: the process whose network namespace is sampled")
    parser.add_argument("--start-ticks", help="network: the process's start time, so a reused pid is refused")
    parser.add_argument("--period", type=float, default=.1, help="network/tcp: seconds between reads")
    parser.add_argument("--owners", help="tcp: JSON object of owner -> [[pid, start ticks], ...]")
    parser.add_argument("--channels", action="store_true", help="tcp: also list unix, UDP, shared-memory and GPU channels")
    parser.add_argument("--owners-file", type=Path, help="tcp: a JSON file of owners added while it runs (replaced whole)")
    parser.add_argument("--owner-namespaces", action="store_true",
                        help="tcp: read each owner's own network namespace, every user's sockets in it (needs root)")
    parser.add_argument("--flows", type=Path,
                        help="tcp: also run the eBPF flow tracer and write its flows to this file (needs root)")
    parser.add_argument("--uid", type=int,
                        help="tcp: count this user's sockets (the invoking agent's under sudo), not the running user's")
    args = parser.parse_args()
    if args.action == "info":
        print(json.dumps(bundle_info()))
    elif args.root is None:
        parser.error("root is required for serve/request/network/tcp/prepare")
    elif args.action == "prepare":
        # Run from stdin before anything is staged: the work root is not trusted yet.
        print(json.dumps({"work_root": prepare_work_root(str(args.root))}))
    elif args.action == "network":
        if not args.pid or args.pid <= 0 or not 0 < args.period <= 60:
            parser.error("network needs --pid and a period in (0, 60]")
        sample_network(args.pid, args.root, args.period, args.run_s, args.start_ticks)
    elif args.action == "tcp":
        owners = json.loads(args.owners or "null")
        if not isinstance(owners, dict) or not (owners or args.owners_file) or not 0 < args.period <= 60:
            parser.error("tcp needs --owners (or --owners-file) and a period in (0, 60]")
        sample_tcp(owners, args.root, args.period, args.run_s, channels=args.channels, owners_path=args.owners_file,
                   namespaces=args.owner_namespaces, flows_path=args.flows, uid=args.uid)
    elif args.action == "serve":
        serve(args.root, args.run_id, args.resource, args.lease_s, args.run_s,
              owner_label=args.owner_label, container_prefix=args.container_prefix)
    else:
        payload = json.load(sys.stdin)
        print(json.dumps(rpc(args.root, payload, timeout=args.request_timeout)))


if __name__ == "__main__":
    main()
