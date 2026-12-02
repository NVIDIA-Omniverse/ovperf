# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Coordinate cooperating processes on prepared Linux hosts.

Workloads choose commands, readiness and measurement boundaries. The node-side
supervisor retains ownership and cleanup if this controller disappears.
Command, SSH and file-transfer mechanics reuse the worker helpers in
``ovperf.remote``.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import csv
import gzip
import hashlib
import importlib
from importlib import metadata as package_metadata, resources as package_resources
import io
import json
import logging
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Callable, Protocol, Sequence, cast
import uuid

from ovperf.remote import (
    RemoteCommandResult,
    SshTarget,
    _extract_tar_archive as extract_tar_archive,
    _remote_detached_launch_script as detached_launch_script,
    _run_ssh_command,
    _run_tracked_ssh_subprocess,
)


WATCHER_ARCHIVE = "watcher.tar.gz"


class Transport(Protocol):
    def run(self, argv: Sequence[str], *, timeout: float, cwd: str | None = None,
            input_text: str | None = None) -> RemoteCommandResult: ...
    def upload(self, local: Path, remote: str, *, timeout: float) -> RemoteCommandResult: ...
    def download(self, remote: str, local: Path, *, timeout: float) -> RemoteCommandResult: ...


def launcher_path(root: str) -> str:
    """The attempt's collector watcher on its host, beside the attempt folder ``root`` (``_coordination_node.attempt_tools``):
    a Docker component's workspace is that folder, and what the host runs must not be in it."""
    folder = PurePosixPath(root)
    return str(folder.parent / f".{folder.name}.tools" / "launcher")


def validate_command(argv: Sequence[str], timeout: float) -> None:
    if isinstance(argv, (str, bytes)) or not argv or not all(isinstance(x, str) and "\x00" not in x for x in argv):
        raise ValueError("argv must be a nonempty sequence of strings without NUL")
    if not argv[0]:
        raise ValueError("command must not be empty")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")


def checked(result: RemoteCommandResult, operation: str) -> RemoteCommandResult:
    if result.returncode:
        raise RuntimeError(f"{operation} failed (exit {result.returncode}): {result.stderr[-4000:]}")
    return result


def run_ssh_command(command: Sequence[str], *, timeout: float, input_text: str | None = None) -> RemoteCommandResult:
    """Bounded SSH command owned by a RunSession: no console echo, no worker signal registry."""
    validate_command(command, timeout)
    return _run_ssh_command(command, timeout=timeout, input_text=input_text, echo=False, track=False)


def _docker_command_index(argv: Sequence[str]) -> int:
    # Root options precede the command; runtime arguments are left untouched.
    command = 1
    while command < len(argv) and argv[command].startswith("-"):
        argument = argv[command]
        option = argument.split("=", 1)[0]
        if option in {"--config", "--context", "--host", "--log-level", "--tlscacert", "--tlscert", "--tlskey", "-c", "-H", "-l"}:
            command += 1 if "=" in argument else 2
        elif argument[:2] in {"-c", "-H", "-l"} and len(argument) > 2:
            command += 1
        elif option in {"--debug", "--tls", "--tlsverify", "--version", "--help", "-D", "-v", "-h"}:
            command += 1
        elif argument == "--":
            command += 1
            break
        else:
            raise ValueError("Unsupported Docker preparation command")
    return command


def _docker_auth_policy(policy: str) -> tuple[int, float | None]:
    if not re.fullmatch(r"[1-9]\d*", policy, re.ASCII):
        raise ValueError("Docker auth credential ID must be a positive integer")
    try:
        credential_id = int(policy)
    except ValueError:
        raise ValueError("Docker auth credential ID must be a positive integer") from None
    deadline = os.environ.get("OVPERF_GTL_DOCKER_AUTH_DEADLINE")
    if deadline is not None:
        try:
            deadline = float(deadline)
        except ValueError:
            raise ValueError("Docker auth deadline must be finite and positive") from None
        if not math.isfinite(deadline) or deadline <= 0:
            raise ValueError("Docker auth deadline must be finite and positive")
    return credential_id, deadline


def _docker_auth_scripts():
    """The Docker-auth helper's two script builders, or one line that names the setting where no package provides it."""
    try:
        from ovperf._docker_auth import command_script, operation_script
    except ModuleNotFoundError as exc:
        if exc.name != "ovperf._docker_auth":
            raise  # A broken installation of the helper, not a missing one.
        raise ImportError("OVPERF_GTL_DOCKER_AUTH_CREDENTIAL_ID is set, but the Docker-auth helper it selects "
                          "(ovperf._docker_auth) is not installed: unset it, or install the package that provides the helper") from exc
    return command_script, operation_script


def _docker_auth_source(argv: Sequence[str], timeout: float, input_text: str | None,
                        expected_daemon_id: str | None) -> str | None:
    policy = os.environ.get("OVPERF_GTL_DOCKER_AUTH_CREDENTIAL_ID")
    if policy is None or PurePosixPath(argv[0]).name != "docker":
        return None
    command = _docker_command_index(argv)
    subcommand = tuple(argv[command:command + 2])
    if subcommand[:1] != ("pull",) and subcommand not in {("image", "pull"), ("image", "inspect")}:
        return None
    if argv[0] != "docker" or command != 1 or subcommand == ("image", "pull"):
        raise ValueError("Unsupported Docker preparation command")
    credential_id, deadline = _docker_auth_policy(policy)
    if input_text is not None:
        raise ValueError("Authenticated Docker commands cannot accept caller stdin")
    command_script, operation_script = _docker_auth_scripts()
    options = {"deadline_epoch_seconds": deadline}
    if expected_daemon_id is not None:
        options["expected_daemon_id"] = expected_daemon_id
    if len(argv) > 1 and argv[1] == "pull":
        if len(argv) != 3:
            raise ValueError("Unsupported authenticated Docker pull command")
        return operation_script(credential_id, argv[2], timeout, **options)
    return command_script(argv, timeout, **options)


_DOCKER_PRIVATE_PATH = r"/tmp/\.ovperf-docker-[0-9]+-private/operation-[A-Za-z0-9_-]+"
_DOCKER_FAILURE = re.compile(r"ovperf Docker: (endpoint|platform|provisioning|daemon_unavailable|permission_denied|unsupported_cli|proxy|private_storage|credential|docker|timeout|cancelled|cleanup_unconfirmed|operation|guard|registry_tls)(?: path=(" + _DOCKER_PRIVATE_PATH + r"))?\n")


def _docker_qualification(output: str) -> dict | None:
    try:
        value = json.loads(output)
    except (TypeError, ValueError):
        return None
    if (not isinstance(value, dict) or set(value) != {"schema_version", "status", "cleanup", "private_path", "uid",
            "client_version", "server_version", "os", "architecture", "daemon_id"}
            or type(value["schema_version"]) is not int or value["schema_version"] != 1
            or value["status"] != "passed" or value["cleanup"] != "confirmed" or value["os"] != "linux"
            or type(value["uid"]) is not int or value["uid"] < 0 or value["client_version"] != "29.1.3"
            or not all(isinstance(value[k], str) and re.fullmatch(pattern, value[k]) for k, pattern in (
                ("private_path", r"/tmp/\.ovperf-docker-" + str(value["uid"]) + r"-private/operation-[A-Za-z0-9_-]+"),
                ("server_version", r"[0-9][A-Za-z0-9.+_~-]{0,63}"),
                ("architecture", r"[A-Za-z0-9_]{1,32}"), ("daemon_id", r"[A-Za-z0-9:_.-]{1,128}")))):
        return None
    return value


def _qualified_docker_result(result: RemoteCommandResult, transport) -> tuple[RemoteCommandResult, str, str, bool]:
    output, error, cleanup_confirmed = result.stdout, "", result.remote_cleanup_confirmed
    qualification = _docker_qualification(result.stdout)
    if qualification is None or getattr(transport, "_docker_daemon_id", None) not in (None, qualification["daemon_id"]):
        result = replace(result, returncode=1)
        output, error, cleanup_confirmed = "", "Docker qualification failed", False
    else:
        transport._docker_daemon_id = qualification["daemon_id"]
        output = json.dumps(qualification, sort_keys=True) + "\n"
    return result, output, error, cleanup_confirmed


def _docker_failure_result(result: RemoteCommandResult) -> tuple[str, bool]:
    failure = _DOCKER_FAILURE.fullmatch(result.stderr)
    error = result.stderr if failure else f"Docker operation failed (exit {result.returncode})"
    cleanup_confirmed = result.remote_cleanup_confirmed and failure is not None and failure[1] != "cleanup_unconfirmed"
    return error, cleanup_confirmed


def _run_docker_operation(execute: Callable[[], RemoteCommandResult], argv: Sequence[str], transport) -> RemoteCommandResult:
    started = time.perf_counter()
    authenticated = tuple(argv[1:2]) == ("pull",)
    if getattr(transport, "_docker_cleanup_unconfirmed", False):
        return RemoteCommandResult(tuple(argv), 1, 0, "", "ovperf Docker: cleanup_unconfirmed\n",
                                   remote_cleanup_confirmed=False, remote_execution_complete=False)
    try:
        result = execute()
    except Exception:
        if authenticated:
            transport._docker_cleanup_unconfirmed = True
        return RemoteCommandResult(tuple(argv), 1, time.perf_counter() - started, "", "Docker transport failed",
                                   remote_cleanup_confirmed=False, remote_execution_complete=False)
    output, error = result.stdout, ""
    cleanup_confirmed = result.remote_cleanup_confirmed
    if result.returncode:
        error, cleanup_confirmed = _docker_failure_result(result)
        output = ""
    elif authenticated:
        result, output, error, cleanup_confirmed = _qualified_docker_result(result, transport)
    if not cleanup_confirmed:
        if authenticated:
            transport._docker_cleanup_unconfirmed = True
        if result.returncode == 0:
            result = replace(result, returncode=1)
            output, error = "", "ovperf Docker: cleanup_unconfirmed\n"
    # Neither a target traceback nor SSH diagnostics may escape into preparation reports.
    return cast(RemoteCommandResult, replace(
        result, command=tuple(argv), stdout=output, stderr=error,
        remote_cleanup_confirmed=cleanup_confirmed,
        handshake_error="Docker transport failed" if result.handshake_error else None,
        failed_phase="docker_operation" if result.failed_phase else None))


def in_docker_group(transport, argv: Sequence[str]) -> Sequence[str]:
    """``argv`` under ``sg docker`` when the transport's ``docker_group`` is set.

    A node user added to the docker group after the node's long-lived processes started (a setup step on a freshly
    imaged node) holds the membership only in new logins; ``sg`` grants it to one command. ``exec`` keeps the command
    itself as the process a supervisor signals."""
    return ("sg", "docker", "-c", "exec " + shlex.join(argv)) if getattr(transport, "docker_group", False) else argv


class LocalTransport:
    """Local commands reuse the worker subprocess helper and command result."""

    docker_group = False  # in_docker_group: set when provisioning granted the group after the session started

    def run(self, argv: Sequence[str], *, timeout: float, cwd: str | None = None,
            input_text: str | None = None) -> RemoteCommandResult:
        validate_command(argv, timeout)
        source = _docker_auth_source(argv, timeout, input_text, getattr(self, "_docker_daemon_id", None))
        if source is not None:
            return _run_docker_operation(
                lambda: self._run(in_docker_group(self, ("python3", "-I", "-")), timeout=timeout, cwd=cwd, input_text=source),
                argv, self)
        if PurePosixPath(argv[0]).name == "docker":
            argv = in_docker_group(self, argv)
        return self._run(argv, timeout=timeout, cwd=cwd, input_text=input_text)

    def _run(self, argv: Sequence[str], *, timeout: float, cwd: str | None = None,
             input_text: str | None = None) -> RemoteCommandResult:
        started = time.perf_counter()
        try:
            result = _run_tracked_ssh_subprocess(
                argv, timeout=timeout, cwd=cwd, input=input_text, text=True, track=False,
                stdin=subprocess.DEVNULL if input_text is None else None,
            )
            code, out, err = result.returncode, result.stdout, result.stderr
        except OSError as exc:
            code, out, err = 127, "", f"{type(exc).__name__}: {exc}"
        except subprocess.TimeoutExpired as exc:
            # TimeoutExpired can contain bytes even with text=True when output
            # draining also times out. Keep the transport's text result contract.
            out, err = (v.decode(errors="replace") if isinstance(v, bytes) else (v or "")
                        for v in (exc.stdout, exc.stderr))
            code, err = 124, err + f"\nCommand timed out after {timeout:g} seconds"
        return RemoteCommandResult(tuple(argv), code, time.perf_counter() - started, out, err)

    def upload(self, local: Path, remote: str, *, timeout: float) -> RemoteCommandResult:
        # Use a bounded copy process so slow filesystems obey the same deadline.
        if not local.is_file():
            raise ValueError("upload source must be an existing file")
        return self.run(("cp", "--", str(local.resolve()), remote), timeout=timeout)

    def download(self, remote: str, local: Path, *, timeout: float) -> RemoteCommandResult:
        local.parent.mkdir(parents=True, exist_ok=True)
        return self.run(("cp", "--", remote, str(local.resolve())), timeout=timeout)


# ssh's ControlPath limit: the Unix socket path length (sun_path) on Linux.
_SOCKET_PATH_LIMIT = 108


def _control_base() -> str:
    """A private directory short enough for ssh's ControlPath (under the 108-byte socket limit).

    A worker's TMPDIR can be a deep run directory; then the per-user runtime directory,
    else ``~/.ovs`` (created owner-only). ssh first binds ``<ControlPath>.<16 random>``."""
    def fits(base: str) -> bool:
        return len(os.path.join(base, "ovs-xxxxxxxx", "t")) + 17 < _SOCKET_PATH_LIMIT

    for base in (tempfile.gettempdir(), os.environ.get("XDG_RUNTIME_DIR", "")):
        if base and os.path.isdir(base) and fits(base):
            return base
    home = os.path.join(os.path.expanduser("~"), ".ovs")
    os.makedirs(home, mode=0o700, exist_ok=True)
    if not fits(home):
        raise RuntimeError(f"no directory short enough for an SSH control socket (TMPDIR, XDG_RUNTIME_DIR, {home})")
    return home


class SshTransport:
    docker_group = False  # in_docker_group: set when provisioning granted the group after the session started

    def __init__(self, target: SshTarget, *, reuse_connection: bool = False, command_runner=None):
        self._run_command = command_runner or run_ssh_command
        self.target = target
        self.transfer_target = target
        self.control_dir = None
        if reuse_connection:
            self.control_dir = Path(tempfile.mkdtemp(prefix="ovs-", dir=_control_base()))
            self.target = replace(target, options=(*target.options, "-o", "ControlMaster=auto", "-o", "ControlPersist=30",
                                                  "-o", f"ControlPath={self.control_dir / 'c'}"))
            # Bulk SCP and ownership commands must not share a TCP send queue.
            # Packet loss during staging can otherwise starve heartbeat RPCs
            # despite their independent controller thread and node watchdog.
            self.transfer_target = replace(target, options=(*target.options, "-o", "ControlMaster=auto", "-o", "ControlPersist=30",
                                                           "-o", f"ControlPath={self.control_dir / 't'}"))

    def close(self) -> None:
        if self.control_dir is not None:
            for connection in (self.target, self.transfer_target):
                target = replace(connection, options=(*connection.options, "-O", "exit"))
                self._run_command(target.command("")[:-1], timeout=10)
            shutil.rmtree(self.control_dir)
            self.control_dir = None

    def run(
        self, argv: Sequence[str], *, timeout: float,
        cwd: str | None = None, input_text: str | None = None,
    ) -> RemoteCommandResult:
        """Execute literal argv through the existing bounded SSH helper."""
        validate_command(argv, timeout)
        source = _docker_auth_source(argv, timeout, input_text, getattr(self, "_docker_daemon_id", None))
        if source is not None:
            return _run_docker_operation(
                lambda: self._run(in_docker_group(self, ("python3", "-I", "-")), timeout=timeout, cwd=cwd, input_text=source),
                argv, self)
        if PurePosixPath(argv[0]).name == "docker":
            argv = in_docker_group(self, argv)
        return self._run(argv, timeout=timeout, cwd=cwd, input_text=input_text)

    def _run(self, argv: Sequence[str], *, timeout: float, cwd: str | None = None,
             input_text: str | None = None) -> RemoteCommandResult:
        script = "exec " + shlex.join(argv)
        if cwd is not None:
            if not cwd or "\x00" in cwd:
                raise ValueError("cwd must be a nonempty path without NUL")
            script = f"cd -- {shlex.quote(cwd)} && {script}"
        return self._run_command(self.target.command(script), timeout=timeout, input_text=input_text)

    def upload(self, local: Path, remote: str, *, timeout: float) -> RemoteCommandResult:
        if not local.is_file():
            raise ValueError("upload source must be an existing file")
        return self._transfer(local.resolve(), remote, upload=True, timeout=timeout)

    def download(self, remote: str, local: Path, *, timeout: float) -> RemoteCommandResult:
        local.parent.mkdir(parents=True, exist_ok=True)
        return self._transfer(local.resolve(), remote, upload=False, timeout=timeout)

    def _transfer(self, local: Path, remote: str, *, upload: bool, timeout: float) -> RemoteCommandResult:
        validate_command((remote,), timeout)
        if not remote.startswith("/"):
            raise ValueError("remote transfer path must be absolute")
        command = self.transfer_target.scp_command(remote, str(local), upload=upload)
        return self._run_command(command, timeout=timeout)


class RuntimeFailure(RuntimeError):
    category = "execution_failed"


class PreflightFailure(RuntimeFailure):
    category = "preflight_failed"


class DeadlineExceeded(RuntimeFailure):
    category = "deadline_exceeded"


class Cancelled(RuntimeFailure):
    category = "cancelled"


class CleanupUnconfirmed(RuntimeFailure):
    category = "cleanup_unconfirmed"


def identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", value):
        raise ValueError("Identifiers must be 1–48 ASCII letters, digits, underscores or hyphens")
    return value


def positive(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


# The host-side watcher's longest --deadline (_collector_launcher.c).
LAUNCHER_MAX_DEADLINE_S = 7 * 86400


@dataclass(frozen=True)
class Deadlines:
    command_s: float = 10
    readiness_s: float = 30
    collection_s: float = 30
    lease_s: float = 30
    run_s: float = 300

    def __post_init__(self):
        for name, value in vars(self).items():
            positive(value, name)
        if self.run_s > LAUNCHER_MAX_DEADLINE_S:
            # Watchers are bounded by run_s; the native launcher refuses longer deadlines.
            raise ValueError(f"run_s must be at most {LAUNCHER_MAX_DEADLINE_S} seconds (7 days)")


@dataclass(frozen=True)
class Host:
    """A node. ``{uid}`` in ``work_root`` is the node user's id, so users of one host never share it."""
    id: str
    transport: Transport = field(repr=False, compare=False)
    work_root: str = field(default="/tmp/ovperf-{uid}", repr=False)
    python: str = "python3"

    def __post_init__(self):
        identifier(self.id)
        if not isinstance(self.work_root, str) or "\0" in self.work_root or not PurePosixPath(self.work_root).is_absolute() or ".." in PurePosixPath(self.work_root).parts:
            raise ValueError("work_root must be an absolute node path without traversal")
        validate_command((self.python,), 1)


@dataclass(frozen=True)
class Process:
    argv: tuple[str, ...]

    def __post_init__(self):
        validate_command(self.argv, 1)
        object.__setattr__(self, "argv", tuple(self.argv))


_LIFECYCLE_OPTIONS = ("--name", "--label", "--label-file", "--pull", "--rm", "--cidfile", "--detach", "--restart")
# docker run's single-letter flags that take a value: in a cluster ("-it", "-lkey=v"),
# the rest of the token after one of these is its value, not more flags.
_SHORT_WITH_VALUE = set("acehlmpuvw")


def _overrides_lifecycle(option: str) -> bool:
    """Whether ``option`` could set the run's ownership label, name or lifecycle."""
    if option.startswith("--"):
        return option.split("=", 1)[0] in _LIFECYCLE_OPTIONS
    if not option.startswith("-") or len(option) < 2:
        return False
    for flag in option[1:]:  # "-dit" is -d -i -t; "-lovperf.run=x" is --label ovperf.run=x.
        if flag in "dl":
            return True
        if flag in _SHORT_WITH_VALUE:
            return False
    return False


@dataclass(frozen=True)
class Docker:
    """Prepared image only. Runtime never pulls, builds, or provisions it.

    In a session with ``measure`` set, ``measured`` components are observed from
    the host by the collector watcher, which writes ``artifacts/<name>/collector.json``.
    The container itself starts exactly as its image and options define it.
    """
    image: str
    argv: tuple[str, ...] = ()
    options: tuple[str, ...] = ()
    workspace: bool = True
    output: str | None = None
    measured: bool = True

    def __post_init__(self):
        validate_command((self.image,), 1)
        if type(self.workspace) is not bool or type(self.measured) is not bool:
            raise ValueError("workspace and measured must be booleans")
        if self.output is not None and (not isinstance(self.output, str) or "\0" in self.output
                or not PurePosixPath(self.output).is_absolute() or ".." in PurePosixPath(self.output).parts):
            raise ValueError("Container output must be an absolute path without traversal")
        if self.image.startswith("-"):
            raise ValueError("Image cannot be an option")
        if isinstance(self.argv, (str, bytes)) or isinstance(self.options, (str, bytes)):
            raise ValueError("Container arguments and options must be sequences of strings")
        # Definitions are trusted, but ownership and pull policy cannot be overridden.
        for option in self.options:
            if not isinstance(option, str) or "\0" in option or _overrides_lifecycle(option):
                raise ValueError("Container options cannot override runtime ownership/lifecycle")
        if any(not isinstance(arg, str) or "\0" in arg for arg in self.argv):
            raise ValueError("Container arguments must be strings without NUL")
        object.__setattr__(self, "argv", tuple(self.argv))
        object.__setattr__(self, "options", tuple(self.options))


@dataclass(frozen=True)
class Measure:
    """Automatic resource observation for every measured component.

    Nothing is prepared on the hosts: the session compiles the native collector
    watcher on each host (a C compiler) from the C sources of the installed
    ovperf-collector, which its wheel includes from 0.5.0
    (``ovperf_collector.native_source_dir()``; an editable install of an older
    one is found by its project folder). ``collector_source`` names another
    ovperf-collector source tree (its ``c/src``, ``c/include`` and
    ``third_party`` folders) instead. Without either, the session fails as it
    starts, before it contacts a host (``run_repetitions`` prepares the roles'
    images on the hosts before its first session). It runs one
    physical-GPU observer per host (its GPUs and MIG slices) and attaches a
    host-side watcher and a network sampler to every measured Docker
    component's init process.

    Opt-in, off so existing runs keep their outputs: ``node_cpu`` samples
    each observed host's CPU against its capacity (a pod's quota, not the
    machine), probes that capacity at preflight and describes it in the topology;
    ``mig`` records each MIG slice's used memory and lists a MIG-partitioned GPU's
    slices in the topology instead of the GPU.

    Opt-in, off because it runs as root and records the whole host's traffic:
    ``flows`` runs every TCP sampler (``observe_tcp``) with its eBPF flow tracer,
    which attaches two programs at the host's cgroup v2 root and counts every TCP
    and UDP connection of the host, every user's and container's, short-lived ones
    too, by the cgroup of its socket, into the run's evidence. It needs root: the
    sampler then runs under ``sudo -n`` when the host allows it, and as without it
    (TCP only, through sock_diag) when it does not, saying why.

    On by default, with an opt-out, because what it adds is evidence and never
    a failure: ``traffic`` samples the traffic between the session's containers
    without the recipe asking: the first ``clock_edge("start")`` starts
    ``observe_components`` (connections and shared memory channels, counted as the
    node user, without root) on every host whose containers no sampler watches yet
    (a container started later joins it), and ``run_repetitions`` reduces it over
    the measured window: the recipe's, its timeline's, else the clock edges'
    (``ovperf.multinode.session.record_traffic``).
    """
    interval_s: float = .1
    gpm: bool = False
    collector_source: Path | None = None
    node_cpu: bool = False
    mig: bool = False
    flows: bool = False
    traffic: bool = True

    def __post_init__(self):
        positive(self.interval_s, "interval_s")
        if not .01 <= self.interval_s <= 60:
            raise ValueError("interval_s must be between 0.01 and 60 seconds")
        if type(self.gpm) is not bool:
            raise ValueError("gpm must be a boolean")
        for name in ("node_cpu", "mig", "flows", "traffic"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")

    @property
    def hz(self) -> str:
        return str(1 / self.interval_s)

    @property
    def observer_hz(self) -> str:
        # The collector requires GPM pairs more than 110 ms apart; request 5 Hz so
        # the exported rate matches the usable cadence instead of reporting gaps.
        return str(min(1 / self.interval_s, 5)) if self.gpm else self.hz

    @property
    def network_period_s(self) -> float:
        # Byte counters are never interpolated: a window is bracketed by the reads
        # nearest its edges, so the read period bounds the boundary error. A read
        # of /proc/<pid>/net/dev is cheap; 20 Hz keeps any window of 5 s or more
        # within 1 %, whatever interval the resource samples use.
        return min(self.interval_s, .05)

    @property
    def tcp_period_s(self) -> float:
        # Per-connection counters are bracketed the same way, but a netlink dump walks the kernel's whole
        # socket table (every network namespace of the machine): at most twice a second keeps it negligible,
        # and a half-second bound is under 0.5 % of a window of 200 s.
        return max(self.interval_s, .5)


WATCHER_SOURCE_MISSING = (
    "Measurement builds the collector watcher on each host from the ovperf-collector C sources: ovperf-collector "
    "0.5.0 or newer includes them in its wheel, so upgrade it, or set Measure(collector_source=...) "
    "(PodAttempt(collector_source=...) for Pods) to an ovperf-collector source tree holding c/src, c/include and "
    "third_party")


WATCHER_SOURCE_FOLDERS = ("c/src", "c/include", "third_party")  # What the watcher build needs from the collector.


def _installed_collector_source() -> Path | None:
    """The watcher's build inputs the installed ovperf-collector provides: ``ovperf_collector.native_source_dir()``
    (ovperf-collector 0.5.0 or newer: the tree its wheel packages, or an editable install's project folder); for an
    older collector without it, the project folder of an editable install (PEP 610 ``direct_url.json``), only when
    the imported ``ovperf_collector`` lives inside it. ``None`` when it provides neither."""
    try:
        # Looked up when a session measures, not imported with this module: measurement is what needs the collector.
        collector = importlib.import_module("ovperf_collector")
    except (ImportError, OSError):  # Not installed, or its native library cannot load here.
        return None  # No collector in use to match an install record against.
    native_source_dir = getattr(collector, "native_source_dir", None)
    if callable(native_source_dir):
        found = native_source_dir()
        return None if found is None else Path(found)
    location = getattr(collector, "__file__", None)
    if not location:
        return None
    try:
        text = package_metadata.distribution("ovperf-collector").read_text("direct_url.json")
        record = json.loads(text) if text else None
    except (package_metadata.PackageNotFoundError, ValueError):
        return None
    info = record.get("dir_info") if isinstance(record, dict) else None
    if not isinstance(info, dict) or info.get("editable") is not True:
        return None  # A wheel of an older collector: no C sources.
    from urllib.parse import urlsplit
    from urllib.request import url2pathname
    url = urlsplit(str(record.get("url", "")))
    if url.scheme != "file" or url.netloc not in ("", "localhost"):
        return None
    project = Path(url2pathname(url.path)).resolve()
    # The record names where the distribution was installed from; another collector may be the one imported (a
    # checkout on PYTHONPATH, say). Its sources count only when they are the imported collector's own.
    return project if Path(location).resolve().parent.is_relative_to(project) else None


def watcher_sources(source: Path | None = None) -> tuple[str, bytes]:
    """The collector watcher's build inputs as an archive, keyed by their content.

    ``source`` names an ovperf-collector source tree; without it, the tree the installed ovperf-collector provides
    (``_installed_collector_source``: the sources ovperf-collector 0.5.0 or newer packages in its wheel). Neither,
    or a tree without one of ``WATCHER_SOURCE_FOLDERS``, raises ``PreflightFailure`` saying how to get them."""
    if source is None:
        source = _installed_collector_source()
        if source is None:
            raise PreflightFailure(WATCHER_SOURCE_MISSING)
    source = Path(source)
    missing = [name for name in WATCHER_SOURCE_FOLDERS if not (source / name).is_dir()]
    if missing:
        raise PreflightFailure(f"{source} is not an ovperf-collector source tree (no {', '.join(missing)} "
                               f"folder{'s' if len(missing) > 1 else ''}): " + WATCHER_SOURCE_MISSING)
    files = {f"collector/{p.relative_to(source).as_posix()}": p for name in WATCHER_SOURCE_FOLDERS
             for p in (source / name).rglob("*") if p.is_file() and p.name != "nvml.h"}
    for name in ("tools/nvml_header.py", "tools/nvml_header.json"):
        if (source / name).is_file():
            files[f"collector/{name}"] = source / name
    with package_resources.as_file(package_resources.files("ovperf.multinode").joinpath("_collector_launcher.c")) as launcher:
        files["launcher.c"] = Path(launcher)
        digest, archive = hashlib.sha256(), io.BytesIO()
        # No write time in the archive: the same sources always give the same bytes.
        with gzip.GzipFile(fileobj=archive, mode="wb", mtime=0) as compressed, tarfile.open(fileobj=compressed, mode="w") as bundle:
            for name, path in sorted(files.items()):
                digest.update(name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
                bundle.add(path, arcname=name, recursive=False)
    return digest.hexdigest(), archive.getvalue()


_MIG_LIST = re.compile(r"^\s+MIG (\S+)\s+Device\s+(\d+): \(UUID: (MIG-[0-9a-fA-F-]+)\)")
_GPU_LIST = re.compile(r"^GPU \d+: .*\(UUID: (GPU-[0-9a-fA-F-]+)\)")


def _nominal_mib(profile: str) -> int | None:
    """A MIG profile's nominal memory (``2g.48gb`` -> 48 GiB) in MiB: the digits right before its ``gb`` suffix."""
    if not profile.endswith("gb"):
        return None
    stem = profile[:-2]
    start = len(stem)
    while start and stem[start - 1].isdecimal():
        start -= 1
    return int(stem[start:]) * 1024 if start < len(stem) else None


def _listed_slices(listing: str) -> dict[str, list[dict]]:
    """``nvidia-smi -L``'s MIG slices per physical GPU UUID, each with its profile's nominal memory."""
    found, parent = {}, None
    for line in listing.splitlines():
        if gpu := _GPU_LIST.match(line):
            parent = gpu[1]
        elif (mig := _MIG_LIST.match(line)) and parent:
            found.setdefault(parent, []).append({"uuid": mig[3], "profile": mig[1], "index": int(mig[2]),
                                                 "memory_total_mib": _nominal_mib(mig[1])})
    return found


def _slice_index(text: str) -> int | None:
    value = text.split(":", 1)[1]
    return int(value) if value.strip().isdigit() else None


def _slice_total(index: int, text: str) -> list[tuple[int, int]]:
    value = text.split(":", 1)[1].split()
    return [(index, int(value[0]))] if value and value[0].isdigit() else []


def _slice_memory(query: str) -> dict[str, dict[int, int]]:
    """Physical GPU UUID -> MIG slice index -> "Total" MiB under its "Shared FB Memory Usage", from ``nvidia-smi -q``:
    per physical GPU ("GPU <bus id>" ... "GPU UUID"), each "MIG Device" with its "Index" and that total."""
    totals, slices, index, section = {}, [], None, None
    for line in query.splitlines():
        text = line.strip()
        if re.match(r"^GPU [0-9A-Fa-f]+:", line):
            slices, index, section = [], None, None
        elif text == "MIG Device":
            index, section = None, None
        elif text.startswith("Index") and ":" in text and index is None:
            index = _slice_index(text)
        elif text.startswith("Shared FB Memory Usage"):
            section = "fb"
        elif section == "fb" and text.startswith("Total") and index is not None:
            slices.extend(_slice_total(index, text))
            section = None
        elif text.startswith("GPU UUID") and ":" in text:
            totals[text.split(":", 1)[1].strip()] = dict(slices)
    return totals


def mig_slices(listing: str, query: str = "") -> dict[str, list[dict]]:
    """MIG slices per physical GPU UUID from ``nvidia-smi -L``: ``uuid``, ``profile`` (``2g.48gb``), ``index`` and
    ``memory_total_mib``, from ``nvidia-smi -q``'s per-slice "Shared FB Memory Usage" (``query``) or else the
    profile's nominal size."""
    found = _listed_slices(listing)
    totals = _slice_memory(query)
    for parent, rows in found.items():
        for row in rows:
            if row["index"] in totals.get(parent, {}):
                row["memory_total_mib"] = totals[parent][row["index"]]
    return found


def canonical_pci(value: str) -> str:
    domain, bus, rest = value.lower().removeprefix("pci:").split(":")
    return f"{int(domain, 16):04x}:{bus}:{rest}"


class PreparedHost:
    """Cache capabilities within one preflight, not across attempts or reboots."""

    def __init__(self, transport, *, timeout, image_labels=None, python="python3"):
        self.transport, self.timeout, self.python = transport, timeout, python
        self.image_labels = image_labels or {}
        self.images = {}
        self._docker = self._devices = None

    def run(self, argv, input_text=None):
        return checked(self.transport.run(argv, timeout=self.timeout(), input_text=input_text), "host preflight")

    def docker(self):
        if self._docker is None:
            self._docker = json.loads(self.run(["docker", "info", "--format",
                '{"version":{{json .ServerVersion}},"nvidia_runtime":{{with index .Runtimes "nvidia"}}true{{else}}false{{end}}}']).stdout)
        return self._docker

    def image(self, reference):
        if reference not in self.images:
            # Public projection only: never read Config.Env or arbitrary labels.
            fields = {'id': '.Id', 'digests': '.RepoDigests', 'architecture': '.Architecture', 'os': '.Os',
                      'entrypoint': '(index .Config "Entrypoint")', 'command': '(index .Config "Cmd")'}
            if fields.keys() & self.image_labels.keys():
                raise ValueError("Image label aliases must not replace image identity fields")
            fields.update({key: f'(index .Config.Labels {json.dumps(label)})' for key, label in self.image_labels.items()})
            template = '{' + ','.join(json.dumps(k) + ':{{json ' + v + '}}' for k, v in fields.items()) + '}'
            image = json.loads(self.run(["docker", "image", "inspect", "--format", template, reference]).stdout)
            if not re.fullmatch(r"sha256:[a-f0-9]{64}", image.get("id", "")):
                raise PreflightFailure(f"Invalid installed image identity: {reference}")
            if ("@" in reference and reference not in (image.get("digests") or [])) or (reference.startswith("sha256:") and reference != image["id"]):
                raise PreflightFailure(f"Requested image pin was not resolved: {reference}")
            self.images[reference] = {"requested": reference, **image}
            # Launching the resolved immutable ID reuses this preflight evidence.
            self.images.setdefault(image["id"], {"requested": image["id"], **image})
        return self.images[reference]

    def devices(self, *, required=False, refresh=False):
        """The physical GPUs, each with its MIG slices (``mig``) when it has any. Listed once; ``refresh`` lists them
        again, for a recipe that partitions GPUs after preflight."""
        if required and not self.docker().get("nvidia_runtime"):
            raise PreflightFailure("NVIDIA container runtime unavailable")
        if self._devices is None or refresh:
            result = self.transport.run(["nvidia-smi", "--query-gpu=uuid,pci.bus_id,name,driver_version,memory.total",
                                         "--format=csv,noheader,nounits"], timeout=self.timeout())
            if required:
                checked(result, "GPU inventory")
            self._devices = []
            self._read_inventory(result.stdout if result.returncode == 0 else "")
            if self._devices:
                self._attach_mig()
        if required and not self._devices:
            raise PreflightFailure("No physical GPUs available")
        return self._devices

    def _read_inventory(self, stdout: str) -> None:
        for row in csv.reader(io.StringIO(stdout)):
            if len(row) != 5:
                raise PreflightFailure("Malformed GPU inventory")
            uuid, pci, name, driver, memory = (item.strip() for item in row)
            self._devices.append({"uuid": uuid, "pci": canonical_pci(pci), "name": name,
                                  # A MIG host may refuse the parent GPU's total ("[Insufficient Permissions]").
                                  "driver": driver, "memory_total_mib": int(memory) if memory.isdigit() else None})

    def _attach_mig(self) -> None:
        # A MIG GPU's slices are what a workload sees; nvidia-smi -L lists them, -q their memory.
        listing = self.transport.run(["nvidia-smi", "-L"], timeout=self.timeout())
        listed = listing.stdout if listing.returncode == 0 else ""
        if not mig_slices(listed):
            return
        query = self.transport.run(["nvidia-smi", "-q"], timeout=self.timeout())
        slices = mig_slices(listed, query.stdout if query.returncode == 0 else "")
        for device in self._devices:
            if slices.get(device["uuid"]):
                device["mig"] = slices[device["uuid"]]

    def gpu(self, selector):
        selected = [d for d in self.devices(required=True) if
                    (d["uuid"].lower() == selector.lower() if selector.startswith("GPU-") else d["pci"] == canonical_pci(selector))]
        if len(selected) != 1:
            raise PreflightFailure("GPU selector must resolve to one physical device")
        return selected[0]

    def endpoints(self, addresses):
        self.run([self.python, "-I", "-c", """import json,socket,sys
for host,port in json.load(sys.stdin):
    with socket.socket(socket.AF_INET6 if ':' in host else socket.AF_INET,socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        s.bind((host,port))
"""], json.dumps(addresses))



PROTOCOL_VERSION = 1
REQUIRED_CAPABILITIES = {"native-process", "leases", "heartbeat", "durable-cleanup",
                         "clock-exchange", "clock-track", "input-cache", "container-state", "watcher-build"}


class NodeAgent:
    def __init__(self, alias: str, node: Host, run_id: str, deadlines: Deadlines, transport=None,
                 *, owner_label="ovperf.run", container_prefix="ovperf"):
        self.owner_label, self.container_prefix = owner_label, container_prefix
        self.python = getattr(node, "python", "python3")
        self.alias, self.node, self.run_id, self.deadlines = alias, node, run_id, deadlines
        self.transport = transport or node.transport
        self.work_root = node.work_root  # A "{uid}" in it is resolved on the node by start().
        self.started = False
        # Ownership may exist before the socket is ready (or after a lost SSH
        # acknowledgement). Only a verified, renewed supervisor is heartbeat-ready.
        self.heartbeat_ready = False
        self.renewed_at = None  # Controller monotonic time of the last confirmed lease renewal.

    @property
    def root(self) -> str:
        return str(PurePosixPath(self._resolved_work_root()) / self.run_id / self.alias)

    @property
    def script(self) -> str:
        return str(PurePosixPath(self._resolved_work_root()) / f"{self.run_id}-{self.alias}.py")

    def _resolved_work_root(self) -> str:
        if "{uid}" in self.work_root:
            raise RuntimeError(f"The work root of {self.alias} is resolved when its supervisor starts")
        return self.work_root

    def command(self, argv: list[str], *, timeout: float | None = None, input_text: str | None = None):
        return checked(self.transport.run(argv, timeout=timeout or self.deadlines.command_s, input_text=input_text), argv[0])

    def start(self, resources: list[str]) -> None:
        resource = package_resources.files("ovperf.multinode").joinpath("_coordination_node.py")
        source = resource.read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        # The supervisor script and the shared caches are executed from the work
        # root, so it must be this node user's alone before anything is staged in
        # it. The check runs the same source from stdin, writing nothing first.
        try:
            prepared = self.command([self.python, "-I", "-", "prepare", self.node.work_root], input_text=source.decode())
            self.work_root = json.loads(prepared.stdout)["work_root"]
        except (RuntimeError, ValueError, KeyError) as exc:
            raise PreflightFailure(f"Work root on {self.alias} is unavailable or not private: {exc}") from exc
        with package_resources.as_file(resource) as source:
            checked(self.transport.upload(source, self.script, timeout=self.deadlines.command_s), "stage supervisor")
        try:
            info = json.loads(self.command([self.python, "-I", self.script, "info"]).stdout)
        except (RuntimeError, ValueError) as exc:
            raise PreflightFailure("Node supervisor requires Linux and Python 3.10+") from exc
        self.verify_bundle(info, digest)
        argv = [self.python, "-I", self.script, "serve", self.root, "--run-id", self.run_id,
                "--lease-s", str(self.deadlines.lease_s), "--run-s", str(self.deadlines.run_s),
                "--owner-label", self.owner_label, "--container-prefix", self.container_prefix]
        for resource in sorted(set(resources)):
            argv.extend(("--resource", resource))
        # The detached supervisor owns cleanup from this point, including a
        # controller crash or lost bootstrap acknowledgement. Be conservative:
        # a failed SSH command cannot prove the daemon did not start.
        self.started = True
        # From "/": ovperf-remote's launch helper checks its run folder with a Python of its own (``python3 -c``), which
        # imports from the folder it starts in: the controller's working folder for a local host, the node user's home
        # over SSH. Every path the launch uses is absolute, and the supervisor gives each process it starts its own
        # folder, so nothing else depends on where the launch starts.
        self.command(["sh", "-c", "cd / && " + detached_launch_script(shlex.join(argv), self.script + ".run")])
        deadline = time.monotonic() + min(self.deadlines.command_s, self.deadlines.lease_s / 2)
        while time.monotonic() < deadline:
            try:
                self.verify_bundle(self.request({"operation": "handshake"}), digest)
                self.request({"operation": "heartbeat"})
                self.renewed_at = time.monotonic()
                self.heartbeat_ready = True
                return
            except PreflightFailure:
                raise
            except RuntimeError:
                time.sleep(.05)
        raise RuntimeError(f"Supervisor {self.alias} did not become ready; log: {self.script}.run/.ovperf_run/log")

    @staticmethod
    def verify_bundle(info: dict, digest: str) -> None:
        if (not isinstance(info, dict) or info.get("protocol_version") != PROTOCOL_VERSION
                or info.get("sha256") != digest
                or not isinstance(info.get("capabilities"), list)
                or not REQUIRED_CAPABILITIES.issubset(info["capabilities"])):
            raise PreflightFailure("Incompatible supervisor protocol, source digest or capabilities")

    def request(self, payload: dict, *, timeout: float | None = None) -> dict:
        timeout = self.deadlines.command_s if timeout is None else timeout
        result = self.command([self.python, "-I", self.script, "request", self.root, "--request-timeout", str(timeout)], timeout=timeout, input_text=json.dumps(payload))
        return json.loads(result.stdout)

    def start_process(self, name: str, argv: list[str], *, container: str | None = None, timeout: float | None = None) -> dict:
        return self.request({"operation": "start", "name": name, "argv": argv, "container": container}, timeout=timeout)

    def read(self, relative: str, *, optional: bool = False, timeout: float | None = None) -> str:
        path = PurePosixPath(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Artifact must be relative to this node attempt")
        result = self.transport.run(["cat", "--", f"{self.root}/{path}"], timeout=self.deadlines.command_s if timeout is None else timeout)
        if optional and result.returncode:
            return ""
        return checked(result, "read node artifact").stdout

    def put(self, local: Path, relative: str) -> None:
        path = PurePosixPath(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Staged input must be relative to this node attempt")
        self.command(["mkdir", "-p", "--", f"{self.root}/{path.parent}"])
        checked(self.transport.upload(local, f"{self.root}/{path}", timeout=self.deadlines.command_s), "stage input")

    def collect(self, destination: Path, containers: dict, *, timeout: float) -> tuple[list[Path], list[Exception]]:
        """Export owned evidence losslessly, compressing only after quiescence."""
        deadline = time.monotonic() + timeout
        errors = []
        def remaining():
            value = deadline - time.monotonic()
            if value <= 0:
                raise TimeoutError("Collection deadline expired")
            return value
        def command(argv):
            return self.command(argv, timeout=min(self.deadlines.command_s, remaining()))
        for name, (container, path) in containers.items():
            try:
                owner = command(["docker", "inspect", "--format",
                                 '{{index .Config.Labels ' + json.dumps(self.owner_label) + '}}', container]).stdout.strip()
                if owner != self.run_id:
                    raise RuntimeError("Artifact container ownership mismatch")
                command(["mkdir", "-p", f"{self.root}/export/{name}"])
                command(["docker", "cp", f"{container}:{path}/.", f"{self.root}/export/{name}"])
            except Exception as exc:
                errors.append(exc)
        package = """import sys,tarfile
from pathlib import Path
r=Path(sys.argv[1]); paths=list(r.glob('*.log'))+[r/'state.json']+list((r/'artifacts').glob('*.json'))+list((r/'export').rglob('*'))
with tarfile.open(r/'evidence.tar.gz','w:gz',compresslevel=1) as archive:
    for path in paths:
        if path.is_file() and not path.is_symlink():
            name=str(path.relative_to(r))
            archive.add(path,arcname='artifacts/'+name[7:] if name.startswith('export/') else name,recursive=False)
"""
        try:
            command([self.python, "-I", "-c", package, self.root])
            destination.mkdir(parents=True, exist_ok=True)
            archive_path = destination / "evidence.tar.gz"
            checked(self.transport.download(f"{self.root}/evidence.tar.gz", archive_path, timeout=remaining()), "collect evidence archive")
            extract_tar_archive(archive_path, destination, mode="r:gz")
            archive_path.unlink()
        except Exception as exc:
            errors.append(exc)
        return sorted(p for p in destination.rglob("*") if p.is_file()), errors

    def stop(self) -> dict:
        self.heartbeat_ready = False
        if not self.started:
            return {"started": False}
        try:
            self.request({"operation": "stop"})
        except RuntimeError:
            pass  # It may already have expired; the durable ledger is authoritative.
        deadline = time.monotonic() + self.deadlines.collection_s
        while time.monotonic() < deadline:
            try:
                state = json.loads(self.read("state.json"))
                if state.get("cleanup_complete"):
                    return state
            except (RuntimeError, ValueError):
                pass
            time.sleep(.1)
        raise RuntimeError(f"Cleanup acknowledgement unavailable for {self.alias}; node lease remains bounded")


@dataclass
class RunResult:
    run_id: str
    execution: str = "pending"
    cleanup: str = "pending"
    errors: list[dict] = field(default_factory=list)
    artifacts: list[dict] = field(default_factory=list)
    hosts: dict = field(default_factory=dict)
    cleanup_ledgers: dict = field(default_factory=dict)

    @property
    def retry_safe(self) -> bool:
        return self.cleanup == "confirmed"

    def public_dict(self) -> dict:
        from dataclasses import asdict
        return {"schema_version": 1, **asdict(self)}


# Run on each host at preflight with its Python: the machine and boot identity that tells hosts apart, the UTS namespace
# that tells apart containers of one kernel, and any time-namespace offsets. A missing prerequisite is one line,
# ``{"error": ...}``, naming it, never a traceback.
IDENTITY_FILES = ("/etc/machine-id", "/proc/sys/kernel/random/boot_id")
IDENTITY_PROBE = f"""import json, os, pathlib, sys
if sys.platform != "linux" or sys.version_info < (3, 10):
    print(json.dumps({{"error": "the host needs Linux and Python 3.10 or later (found " + sys.platform + " "
                      + ".".join(map(str, sys.version_info[:2])) + ")"}}))
    raise SystemExit
found = []
for path in {IDENTITY_FILES!r}:
    try:
        found.append(pathlib.Path(path).read_text().strip())
    except OSError as error:
        print(json.dumps({{"error": f"{{path}} is unreadable ({{error.strerror}}): the session tells hosts apart by "
                          "their machine and boot identity, so every host needs one"}}))
        raise SystemExit
offsets = pathlib.Path("/proc/self/timens_offsets")
print(json.dumps([*found, os.readlink("/proc/self/ns/uts"), offsets.read_text() if offsets.exists() else ""]))
"""


def kernel_identity(boot_id: str, timens_offsets: str = "") -> str:
    """A kernel's clock identity, hashed (the evidence never holds the boot id): its boot id, plus any non-zero
    time-namespace offsets (which shift CLOCK_MONOTONIC for the namespace's processes). Hosts that share it read
    one monotonic clock."""
    offsets = " ".join(timens_offsets.split())
    zero = all(value == "0" for line in timens_offsets.splitlines() for value in line.split()[1:])
    return hashlib.sha256((boot_id if zero or not offsets else f"{boot_id} {offsets}").encode()).hexdigest()[:16]


class RunSession:
    owner_label = "ovperf.run"
    container_prefix = "ovperf"
    image_labels = {}

    def __init__(self, hosts: tuple[Host, ...], output: Path, *, deadlines: Deadlines | None = None,
                 max_concurrency: int = 4, cancellation: threading.Event | None = None,
                 clock: Callable[[], float] = time.monotonic, measure: Measure | None = None):
        hosts = tuple(hosts)
        if not hosts or any(not isinstance(h, Host) for h in hosts):
            raise ValueError("RunSession requires prepared Hosts")
        if len({h.id for h in hosts}) != len(hosts):
            raise ValueError("Duplicate host identifier")
        if deadlines is not None and not isinstance(deadlines, Deadlines):
            raise ValueError("RunSession requires Deadlines")
        if measure is not None and not isinstance(measure, Measure):
            raise ValueError("measure must be a Measure")
        self.measure = measure
        self._watcher_inputs: tuple[str, bytes] | None = None  # (key, archive), read when the session starts.
        if type(max_concurrency) is not int or not 1 <= max_concurrency <= 32:
            raise ValueError("max_concurrency must be an integer in 1..32")
        self.hosts, self.output = hosts, Path(output)
        self.deadlines = deadlines if deadlines is not None else Deadlines()
        self.max_concurrency = max_concurrency
        self.cancelled = cancellation if cancellation is not None else threading.Event()
        self.clock = clock
        self.result = RunResult(uuid.uuid4().hex)
        self.agents = {h.id: NodeAgent(h.id, h, self.result.run_id, self.deadlines,
                                    owner_label=self.owner_label, container_prefix=self.container_prefix) for h in self.hosts}
        self.prepared = {h.id: PreparedHost(self.agents[h.id].transport, timeout=self.remaining, image_labels=self.image_labels,
                                            python=self.agents[h.id].python) for h in self.hosts}
        self.processes: set[tuple[str, str]] = set()
        self.container_outputs: dict[tuple[str, str], tuple[str, str]] = {}
        # Each watched container's init process, host -> name -> [pid, start ticks] (``observe_components``).
        self.container_roots: dict[str, dict[str, list]] = {}
        self._heartbeat_errors = []
        self._stop_heartbeat = threading.Event()
        self._heartbeat_thread = None
        self._deadline = float("inf")
        self._wait_deadline = float("inf")
        self._entered = False
        self._closed = False
        self.clock_method = None
        self._clock_tracking, self._clock_fallback, self._clock_budget_s, self._clock_first = None, [], 0.0, {}
        self.clock_end_missing = False
        # Host -> kernel identity (``kernel_identity``): hosts sharing one are containers of one machine, one clock.
        self.kernels: dict[str, str] = {}

    def colocated(self) -> dict[str, list[str]]:
        """Each host that shares its kernel with others (pods on one node), to those others."""
        return {alias: sorted(other for other, k in self.kernels.items() if k == kernel and other != alias)
                for alias, kernel in self.kernels.items() if list(self.kernels.values()).count(kernel) > 1}

    def _record_error(self, exc: BaseException, phase: str):
        self.result.errors.append({"phase": phase, "category": getattr(exc, "category", "execution_failed"),
                                   "type": type(exc).__name__, "message": str(exc)})

    def save(self):
        temporary = self.output / "attempt.json.tmp"
        temporary.write_text(json.dumps(self.result.public_dict(), indent=2, allow_nan=False))
        temporary.replace(self.output / "attempt.json")

    def check(self):
        if self.cancelled.is_set():
            raise Cancelled("Attempt cancelled")
        if self.clock() >= min(self._deadline, self._wait_deadline):
            raise DeadlineExceeded("Attempt or wait deadline expired")
        if self._heartbeat_errors:
            raise RuntimeFailure("Ownership renewal failed: " + self._heartbeat_errors[0])

    def remaining(self, limit: float | None = None) -> float:
        self.check()
        return min(self.deadlines.command_s if limit is None else limit,
                   self._deadline - self.clock(), self._wait_deadline - self.clock())

    def preflight(self):
        physical = set()
        for host in sorted(self.hosts, key=lambda h: h.id):
            agent = self.agents[host.id]
            try:
                identity = json.loads(agent.command([host.python, "-I", "-c", IDENTITY_PROBE], timeout=self.remaining()).stdout)
                if isinstance(identity, dict) and isinstance(identity.get("error"), str):
                    raise ValueError(identity["error"])  # A missing prerequisite, said in one line.
                if (not isinstance(identity, list) or len(identity) not in (3, 4) or not all(isinstance(v, str) and v for v in identity[:3])
                        or not all(isinstance(v, str) for v in identity)):
                    raise ValueError("missing machine/boot identity")
                self.kernels[host.id] = kernel_identity(identity[1], identity[3] if len(identity) > 3 else "")
                # Boot identity catches aliases even when machine-id is misconfigured; the UTS namespace tells
                # apart containers sharing one kernel (Kubernetes pods on one node), which aliases of one host share.
                node = (identity[1], identity[2])
                if node in physical:
                    raise ValueError("Host aliases resolve to the same physical node")
                physical.add(node)
                # Machine and boot id, as before pods: the UTS namespace only tells pods apart, above.
                evidence = {"physical_identity": hashlib.sha256(":".join(identity[:2]).encode()).hexdigest(),
                            "kernel": self.kernels[host.id]}
                self.result.hosts[host.id] = evidence
            except Exception as exc:
                raise PreflightFailure(f"{host.id}: {exc}") from exc

    def __enter__(self):
        if self._entered:
            raise RuntimeError("A session is a single fresh attempt")
        self._entered = True
        self.output.mkdir(parents=True, exist_ok=False)
        self._deadline = self.clock() + self.deadlines.run_s
        self.result.execution = "running"
        self.save()
        try:
            if self.measure is not None:
                # Before any host is contacted: without the watcher's build inputs nothing can be measured.
                self._watcher_inputs = watcher_sources(self.measure.collector_source)
            self.preflight()
            # Deterministic acquisition and rollback, not concurrent partial leases.
            claims = self.resource_claims()
            self._heartbeat_thread = threading.Thread(target=self._heartbeat, name="ovperf-heartbeat", daemon=True)
            self._heartbeat_thread.start()
            # Pods of one machine share its physical identity: the alias breaks the tie.
            for alias in sorted(self.agents, key=lambda alias: (self.result.hosts[alias]["physical_identity"], alias)):
                self.check()
                self.agents[alias].start(claims[alias])
            if self.measure is not None:
                self._prepare_measurement()
            self.save()
            return self
        except BaseException as exc:
            self._record_error(exc, "startup")
            self.result.execution = "failed"
            self._close(exc, exc.__traceback__)
            raise

    def _heartbeat(self):
        # Renewal remains independent of workload hooks and continues through
        # evidence collection, until owned resources have been cleaned up.
        period = self.deadlines.lease_s / 3
        with ThreadPoolExecutor(max_workers=self.max_concurrency, thread_name_prefix="ovperf-renew") as pool:
            while not self._stop_heartbeat.wait(period):
                list(pool.map(lambda agent: self._renew(agent, period), self.agents.values()))

    def _renew(self, agent, period: float):
        """Renew one host's lease. A failure is fatal only once the next attempt
        would come too late: one transient SSH error must not end a long run."""
        if not agent.heartbeat_ready:
            return
        try:
            agent.request({"operation": "heartbeat"}, timeout=min(self.deadlines.command_s, period))
            agent.renewed_at = time.monotonic()
        except Exception as exc:
            lapsed = time.monotonic() - (agent.renewed_at or 0)
            self.result.hosts.setdefault(agent.alias, {}).setdefault("renewal_failures", []).append(
                {"error": str(exc), "since_last_renewal_s": round(lapsed, 3)})
            if lapsed >= self.deadlines.lease_s - period:
                self._heartbeat_errors.append(f"{agent.alias}: no renewal for {lapsed:.1f} s of a "
                                              f"{self.deadlines.lease_s:g} s lease; last error: {exc}")

    def resource_claims(self) -> dict[str, list[str]]:
        """Resolve claims after preflight, before ordered acquisition."""
        return {alias: [] for alias in self.agents}

    def measured_devices(self, host: str) -> list[str]:
        """Physical GPU UUIDs observed on ``host``; default is the whole inventory."""
        return [device["uuid"] for device in self.prepared[host].devices()]

    def _prepare_measurement(self):
        """Build (or reuse) the watcher on every host and start one GPU observer per host."""
        key, archive = getattr(self, "_watcher_inputs", None) or watcher_sources(self.measure.collector_source)
        for alias, agent in self.agents.items():
            agent.command(["mkdir", "-p", f"{agent.root}/artifacts"])
            digest = self._watcher(agent, key, archive)["sha256"]
            devices = sorted(set(self.measured_devices(alias)))
            self.result.hosts.setdefault(alias, {})["measurement"] = {"launcher_sha256": digest, "watcher_source": key,
                                                                      "gpus": devices}
            if devices:
                argv = self._observer_argv(agent, devices)
                self.start(alias, "device-observer", Process((*argv, "--deadline", str(self.deadlines.run_s))))

    def _watcher(self, agent: NodeAgent, key: str, archive: bytes) -> dict:
        """The host's watcher build for ``key``, staging the sources when its cache misses them."""
        request = {"operation": "watcher", "key": key}
        watcher = agent.request(request, timeout=self.remaining(max(self.deadlines.command_s, 900)))
        if watcher.get("missing"):
            local = self.output / WATCHER_ARCHIVE
            local.write_bytes(archive)
            agent.put(local, WATCHER_ARCHIVE)
            local.unlink()
            watcher = agent.request({**request, "incoming": WATCHER_ARCHIVE},
                                    timeout=self.remaining(max(self.deadlines.command_s, 900)))
        return watcher

    def _observer_argv(self, agent: NodeAgent, devices: list[str]) -> list:
        measure = self.measure
        argv = [launcher_path(agent.root), "--observer", "--output", f"{agent.root}/artifacts/gpu.json",
                "--hz", measure.observer_hz]
        for device in devices:
            argv += ["--gpu", device]
        if measure.gpm:
            argv.append("--gpm")
        if measure.node_cpu:
            argv.append("--node-cpu")
        if measure.mig:
            argv.append("--mig")
        return argv

    def start(self, host: str, name: str, launch: Process | Docker):
        """Start a named component or finite helper within an acquired host's leases."""
        self.check()
        identifier(name)
        if not isinstance(launch, (Process, Docker)):
            raise ValueError("Launch must be Process or Docker")
        if host not in self.agents:
            raise ValueError(f"Unknown host: {host}")
        agent = self.agents[host]
        if self._closed or not agent.started:
            raise RuntimeFailure("Acquire the host before launching processes")
        if (host, name) in self.processes:
            raise ValueError("Process already launched in this attempt")
        if isinstance(launch, Docker) and self.measure is not None and launch.measured:
            # Its watcher and network sampler are named after it (``_watch``): check them before the container starts.
            longest = 48 - len("-watch")
            if len(name) > longest:
                raise ValueError(f"A measured component's name is at most {longest} characters "
                                 f"(its watcher is {name}-watch): {name}")
        argv, container = self._launch_argv(host, name, launch)
        # A lost launch acknowledgement can still leave a live owned process.
        self.processes.add((host, name))
        agent.start_process(name, argv, container=container, timeout=self.remaining())
        if container and self.measure is not None and launch.measured:
            self._watch(host, name, container)
        return container

    def _launch_argv(self, host: str, name: str, launch: Process | Docker) -> tuple[list[str], str | None]:
        agent = self.agents[host]
        container = None
        if isinstance(launch, Docker):
            self.prepared[host].docker()
            image = self.prepared[host].image(launch.image)
            container = f"{self.container_prefix}-{self.result.run_id}-{name}"
            label_prefix = self.owner_label.removesuffix(".run")
            argv = ["docker", "run", "--pull=never", "--name", container,
                    "--label", f"{self.owner_label}={self.result.run_id}",
                    "--label", f"{label_prefix}.node={host}",
                    "--label", f"{label_prefix}.role={name}",
                    "--label", f"{label_prefix}.attempt={self.result.run_id}"]
            if launch.workspace:
                argv += ["--mount", f"type=bind,src={agent.root},dst=/ovperf/run", "--workdir", "/ovperf/run"]
            argv += [*launch.options, image["id"], *launch.argv]
            if launch.output:
                self.container_outputs[(host, name)] = container, launch.output
        else:
            argv = list(launch.argv)
            if "/" not in argv[0]:
                try:
                    agent.command([agent.python, "-I", "-c", "import shutil,sys; sys.exit(0 if shutil.which(sys.argv[1]) else 1)", argv[0]],
                                  timeout=self.remaining())
                except RuntimeError as exc:
                    raise PreflightFailure(f"{host}: executable unavailable: {argv[0]}") from exc
        return argv, container

    def pull_image(self, host: str, reference: str, *, timeout: float) -> RemoteCommandResult:
        """Pull under the node supervisor, so losing ownership also stops the pull.

        Reuse the transport's target-local authentication and cleanup checks. The
        generated helper contains policy, never credentials; it fetches those on
        the target and cleans them before exiting, including on supervisor TERM.
        """
        argv, agent = ("docker", "pull", reference), self.agents[host]
        validate_command(argv, timeout)
        source = _docker_auth_source(argv, timeout, None, getattr(agent.transport, "_docker_daemon_id", None))
        started, deadline = time.monotonic(), time.monotonic() + timeout
        name = "image-pull-" + uuid.uuid4().hex[:12]
        interrupted = []

        def execute():
            try:
                return supervise()
            except BaseException as error:
                # Cancellation, a deadline or lost ownership is not a Docker failure: the authenticated wrapper
                # still marks its cleanup unconfirmed, and the cause is raised again below.
                interrupted.append(error)
                raise

        def supervise():
            command = in_docker_group(agent.transport, (agent.python, "-I", "-c", source) if source is not None else argv)
            self.start(host, name, Process(command))
            while True:
                self.check()
                if time.monotonic() >= deadline:
                    raise RuntimeFailure("Image pull deadline exceeded")
                code = self.process_status(host, name)["returncode"]
                if code is not None:
                    break
                # Each host is provisioned in its own thread. Do not change the
                # session-wide wait deadline while polling an individual pull. Each status is a node
                # round trip (an SSH command on remote hosts) and a pull takes seconds to minutes.
                self.cancelled.wait(.5)
            return RemoteCommandResult(argv, code, time.monotonic() - started,
                agent.read(name + ".stdout.log", timeout=self.remaining()),
                agent.read(name + ".stderr.log", timeout=self.remaining()))

        if source is None:
            return supervise()
        result = _run_docker_operation(execute, argv, agent.transport)
        if interrupted:
            raise interrupted[0]
        return result

    def _watch(self, host: str, name: str, container: str):
        """Observe a started container's init process tree and network from the host."""
        agent = self.agents[host]
        def container_pid():
            try:
                value = agent.command(["docker", "inspect", "--format", "{{.State.Pid}}", container],
                                      timeout=self.remaining()).stdout.strip()
            except RuntimeError:
                return None  # Not created yet.
            return int(value) if value.isdigit() and int(value) > 0 else None
        def init_process():
            # A container that fails to start (port taken, bad device, crashing
            # entrypoint) never reports a PID; fail with its status instead.
            code = self.process_status(host, name)["returncode"]
            if code is not None:
                raise RuntimeFailure(f"{host}/{name} exited with status {code} before it could be observed")
            pid = container_pid()
            if pid is None:
                return None
            # The start time identifies the process, not just its PID number. It is
            # the container's only if the container still reports that PID afterwards.
            try:
                stat = agent.command(["cat", f"/proc/{pid}/stat"], timeout=self.remaining()).stdout
                ticks = stat.rsplit(")", 1)[1].split()[19]
            except (RuntimeError, IndexError):
                return None
            return (pid, ticks) if ticks.isdigit() and container_pid() == pid else None
        pid, ticks = self.wait(init_process, timeout=self.deadlines.command_s)
        self.container_roots.setdefault(host, {})[name] = [pid, ticks]
        agent.command(["mkdir", "-p", f"{agent.root}/export/{name}"])
        # export/<name> is collected as artifacts/<name>, beside the container's own output.
        self.start(host, identifier(f"{name}-watch"), Process((
            launcher_path(agent.root), "--target", str(pid), "--start-ticks", ticks,
            "--output", f"{agent.root}/export/{name}/collector.json",
            "--hz", self.measure.hz, "--deadline", str(self.deadlines.run_s))))
        self.start(host, identifier(f"{name}-net"), Process((
            agent.python, "-I", agent.script, "network", f"{agent.root}/export/{name}/network.jsonl", "--pid", str(pid),
            "--start-ticks", ticks,
            "--period", str(self.measure.network_period_s), "--run-s", str(self.deadlines.run_s))))
        self.container_watched(host, name, [pid, ticks])

    def container_watched(self, host: str, name: str, root: list) -> None:
        """Called once a measured container's init process is watched (``root``: ``[pid, start ticks]``). Nothing
        here; ``ovperf.multinode.session.MultiNodeAttempt`` adds a container started after the run's traffic
        sampling began to it."""

    def clock_markers(self, reference: str, addresses: dict[str, str], *, exchanges: int = 64) -> dict:
        """Bound every host's monotonic clock against ``reference``'s, over the hosts' own network.

        Markers use the acknowledgement schema of ``ovperf.multinode.measurements`` with
        the reference host as the timing side, so their uncertainty is half the
        fastest host-to-host round trip rather than a controller round trip.
        If any peer cannot be reached over UDP, every host falls back to
        controller acknowledgements; ``clock_method`` records which applied.
        """
        if reference not in self.agents or set(addresses) != set(self.agents):
            raise ValueError("Clock markers need the reference and one address per host")
        # Each peer's supervisor answers on one UDP socket for the attempt; the
        # reference's supervisor runs the exchange over the hosts' own network.
        # A refused request (e.g. a host name instead of an IP) falls back like
        # an unreachable peer; each unanswered exchange waits up to 0.2 s.
        try:
            peers = {alias: [addresses[alias], self.agents[alias].request({"operation": "clock_listen", "address": addresses[alias]})["port"]]
                     for alias in sorted(self.agents) if alias != reference}
            markers = self.agents[reference].request({"operation": "clock_exchange", "peers": peers, "reference": reference,
                                                      "count": exchanges},
                                                     timeout=self.remaining(self.deadlines.command_s + len(peers) * exchanges * .2))
        except RuntimeFailure:
            raise
        except RuntimeError:
            markers = {}
        if all(markers.get(alias) for alias in self.agents):
            self.clock_method = "reference-host UDP exchange"
            return markers
        self.clock_method = "controller acknowledgement (UDP exchange unavailable)"
        return self._controller_markers()

    def _controller_markers(self) -> dict:
        markers = {}
        for alias, other in self.agents.items():
            before = time.monotonic()
            response = other.request({"operation": "heartbeat"})
            markers[alias] = {"controller_sent_s": before, "node_s": response["monotonic_s"], "controller_received_s": time.monotonic()}
        return markers

    def clock_track_start(self, reference: str, addresses: dict[str, str], *, period_s: float = 10, exchanges: int = 64) -> dict:
        """Start drift tracking: ``reference``'s supervisor repeats the exchange every ``period_s``.

        Returns the first sample (the start edge). Falls back, as ``clock_markers``
        does, to controller acknowledgements for the whole attempt when a peer
        cannot be reached over UDP.
        """
        if reference not in self.agents or set(addresses) != set(self.agents):
            raise ValueError("Clock tracking needs the reference and one address per host")
        requested = False
        try:
            peers = {alias: [addresses[alias], self.agents[alias].request({"operation": "clock_listen", "address": addresses[alias]})["port"]]
                     for alias in sorted(self.agents) if alias != reference}
            # One exchange with every peer; stop adds the sampling thread's join and the final exchange.
            self._clock_budget_s = self.deadlines.command_s + len(peers) * exchanges * .2
            requested = True
            first = self.agents[reference].request({"operation": "clock_track", "phase": "start", "peers": peers, "reference": reference,
                                                    "count": exchanges, "period_s": period_s},
                                                   timeout=self.remaining(self._clock_budget_s))["first"]
        except RuntimeFailure:
            raise
        except RuntimeError:
            first = {}
        self._clock_tracking = reference if all(first.get(alias) for alias in self.agents) else None
        if self._clock_tracking:
            self.clock_method = "reference-host UDP exchange, drift-tracked"
            self._clock_first = first
            return first
        if requested:  # The reference may be sampling (a peer was silent, or the reply was lost): stop it.
            try:
                self.agents[reference].request({"operation": "clock_track", "phase": "stop"},
                                               timeout=self.remaining(self._clock_budget_s + 30))
            except RuntimeFailure:
                raise
            except RuntimeError:
                pass
        self.clock_method = "controller acknowledgement (UDP exchange unavailable)"
        self._clock_fallback = [self._controller_markers()]
        return self._clock_fallback[0]

    def clock_track_stop(self) -> list[dict]:
        """Stop drift tracking; every sample from the start edge to this end edge.

        ``clock_end_missing`` is set when the final exchange failed, so the last
        sample is a periodic one taken before the end edge.
        """
        if self._clock_tracking:
            try:
                stopped = self.agents[self._clock_tracking].request({"operation": "clock_track", "phase": "stop"},
                                                                   timeout=self.remaining(self._clock_budget_s + 30))
                if not isinstance(stopped, dict) or not isinstance(stopped.get("samples"), list) or not stopped["samples"]:
                    raise ValueError("clock_track stop returned no samples")
            except RuntimeFailure:
                raise
            except (RuntimeError, ValueError, TypeError) as exc:
                # A lost or garbled reply must not cost the attempt its telemetry: keep the start
                # edge and close with controller acknowledgements, with their wider bound.
                self.result.hosts.setdefault(self._clock_tracking, {})["clock_track_errors"] = [f"stop failed: {exc}"]
                self.clock_method = "reference-host UDP exchange; end edge by controller acknowledgement (stop failed)"
                self.clock_end_missing = True
                return [self._clock_first, self._controller_markers()]
            if stopped.get("errors"):
                self.result.hosts.setdefault(self._clock_tracking, {})["clock_track_errors"] = stopped["errors"]
            self.clock_end_missing = stopped.get("final") is False
            return stopped["samples"]
        return [*self._clock_fallback, self._controller_markers()]

    def process_status(self, host: str, name: str) -> dict:
        self.check()
        state = self.agents[host].request({"operation": "status"}, timeout=self.remaining())
        if state["stopped"]:
            raise RuntimeFailure(f"Supervisor stopped: {state['reason']}")
        return state["processes"][name]

    def wait(self, predicate: Callable[[], object], *, timeout: float | None = None):
        duration = self.deadlines.readiness_s if timeout is None else timeout
        positive(duration, "wait timeout")
        previous = self._wait_deadline
        bound = min(previous, self.clock() + duration)
        self._wait_deadline = bound
        try:
            while True:
                self.check()
                value = predicate()
                self.check()
                if value:
                    return value
                self.cancelled.wait(min(.05, max(0, bound - self.clock())))
        finally:
            self._wait_deadline = previous

    def wait_process(self, host: str, name: str, timeout: float | None = None, *, allow_failure=False) -> int:
        def exited():
            code = self.process_status(host, name)["returncode"]
            return (code,) if code is not None else None
        code = self.wait(exited, timeout=timeout)[0]
        if code and not allow_failure:
            raise RuntimeFailure(f"{host}/{name} exited with status {code}")
        return code

    def wait_file(self, host: str, relative: str, timeout: float, *, process: str | None = None):
        """Wait for a complete JSON readiness/measurement marker from an owned node."""
        def ready():
            # Observe exit first: the producer can publish its final marker between
            # a file read and a later status query.
            exited = process is not None and self.process_status(host, process)["returncode"] is not None
            value = self.agents[host].read(relative, optional=True, timeout=self.remaining())
            if value:
                try:
                    return (json.loads(value),)
                except json.JSONDecodeError:
                    pass
            if exited:
                raise RuntimeFailure(f"{host}/{process} exited before {relative}")
            return None
        return self.wait(ready, timeout=timeout)[0]

    def before_quiesce(self):
        """Workload hook before processes stop; errors cannot bypass cleanup."""

    def collect(self):
        deadline = time.monotonic() + self.deadlines.collection_s
        for alias, agent in self.agents.items():
            if not agent.started:
                continue
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Collection deadline expired")
                containers = {name: value for (host, name), value in self.container_outputs.items() if host == alias}
                paths, errors = agent.collect(self.output / alias, containers, timeout=remaining)
                for path in paths:
                    self._record_artifact(alias, path)
                for error in errors:
                    self._record_error(error, "collection")
            except Exception as exc:
                self._record_error(exc, "collection")

    def _record_artifact(self, alias: str, path: Path) -> None:
        relative = str(path.relative_to(self.output))
        entry = {"name": relative, "path": relative, "host": alias}
        parts = path.relative_to(self.output / alias).parts
        component = parts[1] if parts[0] == "artifacts" and len(parts) > 2 else parts[0].removesuffix(".stdout.log").removesuffix(".stderr.log")
        if (alias, component) in self.processes:
            entry["component"] = component
        self.result.artifacts.append(entry)

    def close(self):
        return self._close()

    def _run_hook(self, hook, phase):
        try:
            hook()
        except Exception as exc:
            self._record_error(exc, phase)
        except BaseException:
            fatal = sys.exc_info()
            self._record_error(fatal[1], phase)
            return fatal

    def _close(self, primary=None, primary_traceback=None):
        if self._closed:
            return self.result
        self._closed = True
        fatal = self._run_hook(self.before_quiesce, "capture_export")
        self._quiesce_agents()
        collection_fatal = self._run_hook(self.collect, "collection")
        self._stop_agents()
        self._save_cleanup_ledgers()
        self._close_transports()
        if self.result.execution == "running":
            self.result.execution = "failed" if self.result.errors else "completed"
        return self._finish_close(primary, primary_traceback, fatal or collection_fatal)

    def _finish_close(self, primary, primary_traceback, fatal):
        # Existing cancellation wins; otherwise deliver the first fatal hook after cleanup.
        if primary is not None and (isinstance(primary, Cancelled) or not isinstance(primary, Exception)):
            fatal = (type(primary), primary, primary_traceback)
        try:
            self.save()
        except Exception as exc:
            if fatal is None:
                raise
            self._record_error(exc, "persistence")
            logging.getLogger(__name__).exception("Failed to save attempt result")
        if fatal is not None:
            if primary is not None and fatal[1] is not primary:
                raise fatal[1].with_traceback(fatal[2]) from primary
            raise fatal[1].with_traceback(fatal[2])
        return self.result

    def _quiesce_agents(self) -> None:
        for agent in self.agents.values():
            if agent.started:
                try:
                    # Stops wait on containers and on processes' final flush; the node
                    # states how long that can take for what it owns.
                    bound = agent.request({"operation": "status"}).get("quiesce_bound_s", 0)
                    agent.request({"operation": "quiesce"}, timeout=self.deadlines.command_s + bound)
                except Exception as exc:
                    self._record_error(exc, "quiesce")

    def _stop_agents(self) -> None:
        self.result.cleanup = "confirmed"
        try:
            for alias, agent in self.agents.items():
                try:
                    state = agent.stop()
                    self.result.cleanup_ledgers[alias] = state
                    if agent.started and (not state.get("cleanup_complete") or state.get("cleanup_errors")):
                        raise CleanupUnconfirmed(f"Cleanup unconfirmed: {state.get('cleanup_errors', [])}")
                except Exception as exc:
                    self.result.cleanup = "unconfirmed"
                    self._record_error(CleanupUnconfirmed(f"{alias}: {exc}"), "cleanup")
        finally:
            self._stop_heartbeat.set()
            if self._heartbeat_thread:
                self._heartbeat_thread.join(timeout=self.deadlines.command_s * (len(self.agents) + 1))

    def _save_cleanup_ledgers(self) -> None:
        for alias, state in self.result.cleanup_ledgers.items():
            if not self.agents[alias].started:
                continue
            try:
                target = self.output / alias / "state.json"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(state, indent=2))
                relative = str(target.relative_to(self.output))
                if not any(a["path"] == relative for a in self.result.artifacts):
                    self.result.artifacts.append({"name": relative, "path": relative, "host": alias})
            except Exception as exc:
                self._record_error(exc, "collection")

    def _close_transports(self) -> None:
        for agent in self.agents.values():
            close = getattr(agent.transport, "close", None)
            if close:
                try:
                    close()
                except Exception as exc:
                    self._record_error(exc, "transport_close")

    def __exit__(self, kind, value, traceback):
        if value is not None:
            self._record_error(value, "workload")
            self.result.execution = "failed"
        self._close(value, traceback)
        if value is None and self.result.cleanup != "confirmed":
            raise CleanupUnconfirmed("Cleanup acknowledgement failed; retry is forbidden")
        if value is None and self.result.errors:
            raise RuntimeFailure("Attempt failed during evidence collection or shutdown")
        return False
