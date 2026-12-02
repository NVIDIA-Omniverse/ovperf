# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import json
import hashlib
import logging
import math
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Mapping, Sequence

import pytest

from .ovstage_symbols import SymbolPreparationError, prepare_ovstage_symbols
from .assets import ASSET_CACHE_DIR_ENV, ensure_asset_cache_dir
from .s3 import S3Error
from ._text import env_flag
from .report import _atomic_write_text

ARTIFACT_PATH_ENV = "OVPERF_CAPTURE_ARTIFACT_PATH"
ARTIFACT_NAME_ENV = "OVPERF_CAPTURE_ARTIFACT_NAME"
CAPTURE_NSYS_ENV = "OVPERF_CAPTURE_NSYS"
# Split-capture contract (--capture nsys-split). The runner does NOT wrap the
# worker in nsys; instead it exports these three variables and tests that
# understand them wrap each of their phase subprocesses in its own
# `nsys profile`, producing one .nsys-rep per phase. Tests that don't
# participate produce no capture (the runner warns when the captures directory
# stays empty). Output files must be written directly into
# $OVPERF_CAPTURE_NSYS_SPLIT_DIR (a `.../nsys/captures` directory -- the
# publisher only collects *.nsys-rep under a `captures/` path) and should be
# named `<scene>__<phase>[__rN]` so scene and phase survive into the published
# artifact layout. The ovrtx benchmarks implement the contract.
CAPTURE_NSYS_SPLIT_ENV = "OVPERF_CAPTURE_NSYS_SPLIT"
CAPTURE_NSYS_SPLIT_DIR_ENV = "OVPERF_CAPTURE_NSYS_SPLIT_DIR"
# shlex-joined `nsys profile ...` prefix, everything up to but excluding
# `-o`/`--`. Computed here so light/cpu-sampling flag logic lives in one place;
# a participating test runs `shlex.split(prefix) + ["-o", base, "--", *cmd]`.
CAPTURE_NSYS_SPLIT_PREFIX_ENV = "OVPERF_CAPTURE_NSYS_SPLIT_PREFIX"
# Truthy => "light" capture for very long/high-volume renders (e.g. a scene whose
# ~2000 s cold load otherwise overflows nsys and yields a timeline-less .nsys-rep):
# flush CUDA buffers periodically. Disable sampling separately if necessary.
CAPTURE_LIGHT_ENV = "OVPERF_CAPTURE_LIGHT"
# Enabled by default for CPU attribution, including code without NVTX ranges.
# Explicit false disables IP/call-stack sampling and OS thread scheduling.
# Sampling changes timings: benchmark numbers come from the unprofiled pass.
CAPTURE_CPU_SAMPLING_ENV = "OVPERF_CAPTURE_CPU_SAMPLING"
# Run a sampling-enabled whole-run capture under passwordless sudo. This is an
# explicit worker policy for hosts whose kernel blocks unprivileged perf events;
# an explicit --no-capture-cpu-sampling still wins and stays unprivileged.
CAPTURE_CPU_SAMPLING_SUDO_ENV = "OVPERF_CAPTURE_CPU_SAMPLING_SUDO"
# Read by ovperf-collector inside the profiled process: every series its sampler
# records (process CPU, memory, GPU utilisation and VRAM, clocks) is also an NVTX
# counter in the collector's domain, so the capture carries the host and GPU
# state next to the ranges. A few hundred NVTX calls a second on the sampler
# thread; nothing on the application's. An explicit value in the environment
# wins, so `OVPC_NVTX_COUNTERS=0` turns it back off.
COLLECTOR_NVTX_COUNTERS_ENV = "OVPC_NVTX_COUNTERS"
# vulkan-annotations rather than vulkan: it keeps ovrtx's debug labels, which name
# the pipeline stage a kernel ran in.
NSYS_TRACES = "cuda,vulkan-annotations,nvtx"

# Current ovlibs link the NVTX profiler into the producer and expose supported
# settings to enable it from process start and configure its domain metadata.
# These are native capture defaults, not dynamic plugin-injection knobs; callers
# can override any value explicitly.
#
# OVRTX startup ignores `OVRTX_<setting-path>` environment variables, so these
# tokens are carried to the worker, which queues them through OVRTX's
# `ovrtx.settings.apply_settings` extension (the ovrtx benchmarks do this).
# `profileFromStart` is required: without it the backend loads with a zero
# capture mask and emits no ranges. `profilerNvtx/domainName` defaults to
# "ovrtx" in OVRTX; the colour has no default, so it stays explicit.
#
# Release dependence, checked in the shipped binaries: the two `profilerNvtx`
# keys exist from OVRTX 0.5 (`libovrtx.dylib.so` carries both strings). OVRTX
# 0.4.x carries only `profilerBackend`, `profileFromStart` and `profilerMask`:
# it accepts the tokens and nothing reads them, so its zones land in the default
# NVTX domain, uncoloured. Every zone of a process shares that one profiler and
# one domain -- OVStage and OVPhysX attached to an OVRTX-owned framework included
# -- so a per-library domain split is not available on any release; names tell
# the libraries apart.
#
# The NVTX backend logs a Warning for every zone it cannot pair on the calling
# thread's zone stack ("endEx() called with ZoneId N that doesn't match any
# zones for current execution stack", then "Profiler ZoneId N was not properly
# ended" for the orphans). OVStage 0.2 attached to OVRTX 0.5 through the legacy
# Fabric bridge hits this constantly -- 26-36k lines per 7-scene capture pass,
# over half of the job's stdout -- while standalone OVRTX 0.5 and OVStage
# 0.3/OVRTX 0.6 log none. Nothing in ovperf can pair those zones, so the
# plugin's channel is held at error under capture only. Its errors still print,
# and `--/plugins/carb.profiler-nvtx.plugin/debugEnd=true` (plus this channel
# back at `warn`) brings the per-zone diagnostics back for an upstream report.
OVRTX_NVTX_PROFILER_LOG_CHANNEL = "carb.profiler-nvtx.plugin"
OVRTX_CAPTURE_SETTINGS_ENV = "OVPERF_CAPTURE_OVRTX_SETTINGS"
OVRTX_NVTX_CAPTURE_SETTINGS = " ".join(
    (
        "--/app/profilerBackend=nvtx",
        "--/app/profileFromStart=true",
        "--/app/profilerMask=1",
        "--/app/profilerNvtx/color=0xff7026db",
        f"--/log/channels/{OVRTX_NVTX_PROFILER_LOG_CHANNEL}=error",
    )
)
# Standalone OVStage reads these two named controls itself; generic
# `OVSTAGE_<setting-path>` variables no longer reach it. They apply only to the
# bundled `benchmark.ovstage` subprocess — OVStage attached to an OVRTX-owned
# framework inherits the host's profiler (measured with a viewer application:
# these two alone produced no framework zones; the OVRTX tokens alone produced
# all of them). OVStage 0.1.1 knows only `OVSTAGE_PROFILER_BACKEND`; the mask
# control is newer. `nvtx` is the only backend bundled in
# the public package; `cpu` and `tracy` abort startup, as does a capture mask
# with no backend.
OVSTAGE_PROFILER_BACKEND_ENV = "OVSTAGE_PROFILER_BACKEND"
OVSTAGE_PROFILER_CAPTURE_MASK_ENV = "OVSTAGE_PROFILER_CAPTURE_MASK"

NVTX_PROFILER_DEFAULTS = {
    OVRTX_CAPTURE_SETTINGS_ENV: OVRTX_NVTX_CAPTURE_SETTINGS,
    OVSTAGE_PROFILER_BACKEND_ENV: "nvtx",
    OVSTAGE_PROFILER_CAPTURE_MASK_ENV: "1",
}


# Set by a coordinating backend (the remote executor) for every pass it runs.
COORDINATED_RUN_ENV = "OVPERF_WORKER_RUN_NAME"


class CaptureSetupError(RuntimeError):
    pass


def extends_benchmark_report(env: Mapping[str, str] | None = None) -> bool:
    """Whether a capture pass may use the benchmark report beside it.

    A coordinating backend runs a clean benchmark pass and then the capture
    pass in a fresh report folder, so the report it finds there belongs to the
    same run: the capture can be skipped when that pass ran nothing, and the
    derived metrics are added to it. A standalone ``ovperf --capture`` cannot
    tell where a report already in its folder came from (an earlier, unrelated
    run in the default folder), so it neither skips because of that report nor
    writes into it.
    """
    values = os.environ if env is None else env
    return bool(str(values.get(COORDINATED_RUN_ENV, "")).strip())


@dataclass(frozen=True)
class PreparedNsysSplitCapture:
    # The worker command unwrapped: in split mode the phase subprocesses wrap
    # themselves, and a second nsys around the whole session would conflict
    # with the injected one.
    command: list[str]
    # The whole environment, credentials included: never part of repr().
    env: dict[str, str] = field(repr=False)
    capture_dir: Path


@dataclass(frozen=True)
class PreparedNsysCapture:
    command: list[str]
    env: dict[str, str] = field(repr=False)
    artifact_path: Path
    # The resolved nsys executable, so the caller can run `nsys export` on the
    # report with the same binary that wrote it.
    nsys: str = "nsys"
    # True when the command runs under sudo, so the caller must restore
    # ownership of the files the run writes.
    privileged: bool = False
    # Owner-only file holding the privileged command's environment. The
    # command removes it when it starts; the caller removes whatever is left
    # (remove_privileged_env_file) once the command has finished.
    env_file: Path | None = None


class NsysCaptureDiagnostics:
    """Recognize the profiler's exact status without retaining workload output."""

    def __init__(self) -> None:
        self.line = ""
        self.long_line = False
        self.failure_reason = None

    def feed(self, data: bytes | str) -> None:
        text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
        start = 0
        for boundary in re.finditer(r"[\r\n]", text):
            self._append_line(text, start, boundary.start())
            self._finish_line()
            start = boundary.end()
        self._append_line(text, start, len(text))

    def _append_line(self, text: str, start: int, end: int) -> None:
        if not self.long_line:
            if len(self.line) + end - start <= 256:
                self.line += text[start:end]
            else:
                self.line = ""
                self.long_line = True

    def _finish_line(self) -> None:
        if not self.long_line and self.line.strip() == "Importer error status: The importer timed out.":
            self.failure_reason = "importer_timeout"
        self.line = ""
        self.long_line = False

    def finish(self) -> dict:
        self._finish_line()
        return {"failure_reason": self.failure_reason} if self.failure_reason else {}


def _read_windows_pipe(fd: int, size: int) -> bytes:
    import _winapi
    import msvcrt

    try:
        available, _ = _winapi.PeekNamedPipe(msvcrt.get_osfhandle(fd), 0)
    except OSError as exc:
        if exc.winerror == _winapi.ERROR_BROKEN_PIPE:
            return b""
        raise
    if not available:
        raise BlockingIOError
    # Only this thread reads the pipe, so these bytes cannot disappear before read.
    return os.read(fd, min(size, available))


def _write_capture_output(destination, data: bytes) -> None:
    stream = getattr(destination, "buffer", None)
    if stream is None:
        destination.write(data.decode("utf-8", errors="replace"))
    else:
        stream.write(data)
    destination.flush()


def _forward_nsys_output(fd, destination, observer, stop) -> None:
    try:
        if sys.platform == "win32" and sys.version_info < (3, 12):
            read = _read_windows_pipe
        else:
            os.set_blocking(fd, False)
            read = os.read
        drained = 0
        while drained < 128:
            stopping = stop.is_set()
            try:
                data = read(fd, 4096)
            except BlockingIOError:
                if stopping:
                    break
                stop.wait(0.01)
                continue
            if not data:
                break
            observer.feed(data)
            _write_capture_output(destination, data)
            if stop.is_set():
                drained += 1
    finally:
        os.close(fd)


@contextmanager
def observe_nsys_output(diagnostics: dict):
    """Tee bounded chunks while leaving subprocess lifetime/deadlines to callers."""
    stop = threading.Event()
    writers, threads, observers = [], [], []

    try:
        for destination in (sys.stdout, sys.stderr):
            read_fd, write_fd = os.pipe()
            observer = NsysCaptureDiagnostics()
            thread = threading.Thread(target=_forward_nsys_output, args=(read_fd, destination, observer, stop))
            writers.append(write_fd)
            observers.append(observer)
            threads.append(thread)
            thread.start()
        yield {"stdout": writers[0], "stderr": writers[1]}
    finally:
        for fd in writers:
            os.close(fd)
        stop.set()
        for thread in threads:
            thread.join()
        for observer in observers:
            diagnostics.update(observer.finish())


@lru_cache(maxsize=16)
def get_nsys_version(nsys: str) -> str | None:
    try:
        with tempfile.TemporaryFile() as output:
            with subprocess.Popen([nsys, "--version"], stdout=output, stderr=subprocess.DEVNULL) as process:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    return None
                if process.returncode:
                    return None
            output.seek(0)
            version = output.read(256).decode("utf-8", errors="replace").strip()
        match = re.fullmatch(r"(?:NVIDIA Nsight Systems version )?((?a:\d)[A-Za-z0-9.+-]{0,95})", version)
        return match.group(1) if match else None
    except OSError:
        return None


def native_report_snapshot(path: Path) -> tuple | None:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        info = path.stat()
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns
    except OSError:
        return None


def _capture_profile_options(command: Sequence[str]) -> list[str]:
    try:
        options = list(command)[list(command).index("profile") + 1:]
    except ValueError:
        options = []
    return options[:options.index("--")] if "--" in options else options


def _capture_option_value(options: list[str], name: str) -> str | None:
    if name in options and options.index(name) + 1 < len(options):
        return options[options.index(name) + 1]
    return None


def _current_native_reports(capture_dir: Path, base: Path | None, previous_native: dict | None) -> list[str]:
    candidates = [Path(str(base) + ".nsys-rep")] if base is not None else capture_dir.glob("*.nsys-rep")
    native = []
    for path in candidates:
        snapshot = native_report_snapshot(path)
        if (path.parent == capture_dir and snapshot and snapshot[2] > 0 and
                (previous_native is None or snapshot != previous_native.get(path.name))):
            native.append(path.name)
    native.sort()
    return native


def _capture_failure_reason(diagnostics: dict, returncode: int | None, native: list[str]) -> str | None:
    reason = diagnostics.get("failure_reason")
    if reason in {"importer_timeout", "external_interruption", "missing_native"}:
        return reason
    if returncode == 124 or returncode is None or returncode < 0:
        return "external_interruption"
    return None if native else "missing_native"


def _capture_source_inputs(capture_dir: Path, base: Path | None, previous_sources: dict | None) -> tuple[list[dict], bool]:
    sources = []
    stale_source = False
    source_paths = [Path(str(base) + ".qdstrm")] if base is not None else capture_dir.glob("*.qdstrm")
    for path in source_paths:
        if path.parent == capture_dir and not path.is_symlink() and path.is_file():
            if previous_sources is not None and native_report_snapshot(path) == previous_sources.get(path.name):
                stale_source = True
                continue
            sources.append({"path": path.name, "size_bytes": path.stat().st_size, "retention_state": "unknown"})
    return sources, stale_source


def _capture_state(setup_requested: dict | None, returncode: int | None, reason: str | None, native: list[str]) -> str:
    if setup_requested is not None:
        return "setup_failed"
    if returncode or reason in {"importer_timeout", "external_interruption"}:
        return "failed"
    return "unverified_native" if native else "empty"


def _source_inventory_state(finalized: bool, sources: list[dict], stale_source: bool) -> str:
    if not finalized:
        return "unknown"
    if sources:
        return "observed"
    return "unknown" if stale_source else "absent"


def _capture_attempt_details(payload: dict, diagnostics: dict, nodeids: Sequence[str] | None, output_base: Path | None) -> None:
    version = diagnostics.get("collector_version")
    if isinstance(version, str) and re.fullmatch(r"(?a:\d)[A-Za-z0-9.+-]{0,95}", version):
        payload["collector_version"] = version
    for name in ("attempt_duration_seconds", "enclosing_remaining_seconds"):
        value = diagnostics.get(name)
        if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
            payload[name] = value
    if nodeids is not None:
        payload["nodeids"] = sorted({nodeid for nodeid in nodeids if isinstance(nodeid, str) and len(nodeid) <= 4096})[:1024]
    if output_base is not None:
        payload["output_basename"] = output_base.name
        phase = re.search(r"__(baseline|cold|warm|both)(?:__r\d+)?$", output_base.name)
        if phase:
            payload["phase"] = phase.group(1)


def _capture_sampling_diagnostics(payload: dict, options: list[str], sampling: bool, returncode: int | None, native: list[str]) -> None:
    if sampling and "--python-sampling=true" not in options:
        payload["diagnostics"] = [
            "Python sampling was requested but the target's nsys profile --help did not advertise "
            "--python-sampling. Capture continued with native sampling and traces. "
            "Use Nsight Systems 2026.4.1 or later for the verified Python sampling/export contract."
        ]
    elif payload["requested"].get("python_sampling") and (returncode or not native):
        payload["diagnostics"] = [
            "Python sampling is unverified. Check capture output and the target's nsys profile --help "
            "for --python-sampling support; use a supported Nsight/CPython release or explicitly "
            "disable both samplers with --no-capture-cpu-sampling. Retained native reports remain usable."
        ]


def _report_nodeids(report: dict) -> set[str]:
    return {test["nodeid"] for test in report["tests"]
            if isinstance(test, dict) and isinstance(test.get("nodeid"), str)}


# A caller that did not snapshot the pass's own report before the attempt.
_REPORT_NOT_RECORDED = object()


def _bind_capture_report(
    payload: dict, capture_dir: Path, previous_report=_REPORT_NOT_RECORDED, *, attempt_ran: bool = True,
) -> None:
    # A changed or reused report must not inherit this attempt's failure in coverage.
    # A coordinated run's benchmark report is this run's: a capture pass that
    # fails, even at setup, is attributed to its tests.
    report_path = capture_dir.parent.parent / "ovperf-report.json"
    if not extends_benchmark_report() or not report_path.exists():
        report_path = capture_dir.parent / "ovperf-report.json"
        # The pass's own report is this attempt's only once the attempt has
        # rewritten it: never after a setup failure (nothing ran), and not
        # while it is still the one an earlier run left there.
        if not attempt_ran or (
            previous_report is not _REPORT_NOT_RECORDED
            and native_report_snapshot(report_path) == previous_report
        ):
            return
    try:
        if not report_path.is_symlink() and report_path.stat().st_size <= 8 * 1024**2:
            report_bytes = report_path.read_bytes()
            report = json.loads(report_bytes)
            report_nodeids = sorted(_report_nodeids(report)) if isinstance(report, dict) and isinstance(report.get("tests"), list) else []
            if report_nodeids:
                payload["owning_report_sha256"] = hashlib.sha256(report_bytes).hexdigest()
                payload["nodeids"] = sorted(set(payload.get("nodeids", report_nodeids)) & set(report_nodeids))
    except (OSError, ValueError, TypeError):
        pass


def write_capture_evidence(
    capture_dir: Path, command: Sequence[str], returncode: int | None, *,
    setup_requested: dict[str, bool] | None = None,
    diagnostics: dict | None = None, output_base: Path | None = None,
    nodeids: Sequence[str] | None = None, previous_native: dict | None = None,
    previous_sources: dict | None = None,
    split_pass: bool = False,
    finalized: bool = True,
    previous_report=_REPORT_NOT_RECORDED,
) -> None:
    """Record requested settings and bounded file outcome, never command/env secrets.

    A native file's presence does not prove CPU samples, stacks, NVTX, or GPU
    activity. Those observations remain unknown until native analysis supplies
    counts for the exact capture and selected scope.
    """
    options = _capture_profile_options(command)
    trace_option = _capture_option_value(options, "-t")
    traces = trace_option.split(",") if trace_option is not None else []
    sampling = _capture_option_value(options, "-s") == "process-tree"
    diagnostics = diagnostics or {}
    base = output_base
    output_option = _capture_option_value(options, "-o")
    if base is None and output_option is not None:
        base = Path(output_option)
    native = _current_native_reports(capture_dir, base, previous_native)
    if not finalized:
        native = []
    reason = _capture_failure_reason(diagnostics, returncode, native) if finalized else None
    sources, stale_source = _capture_source_inputs(capture_dir, base, previous_sources)
    payload = {
        "schema": "ovperf-capture-evidence-v1",
        "finalized": finalized,
        "requested": setup_requested or {
            "cpu_sampling": sampling, "stacks_symbols": sampling and "--resolve-symbols=true" in options,
            "python_sampling": sampling,
            "nvtx": "nvtx" in traces, "child_processes": sampling,
            "gpu_activity": "cuda" in traces or "vulkan" in traces,
            "gpu_metrics": "--gpu-metrics-devices=all" in options,
        },
        "observed": {"cpu_samples": "unknown", "python_samples": "unknown", "resolved_stacks": "unknown",
                     "unresolved_stacks": "unknown", "nvtx_ranges": "unknown",
                     "child_processes": "unknown", "gpu_activity": "unknown"},
        "capture_state": _capture_state(setup_requested, returncode, reason, native),
        "native_reports": native,
        "profiler_exit_code": None if split_pass or not finalized else returncode,
        "collector_version": None,
        "attempt_duration_seconds": None,
        "import_timeout_seconds": None,
        "source_inputs": sources,
        "source_inventory_state": _source_inventory_state(finalized, sources, stale_source),
    }
    if split_pass:
        payload.update(attempt_kind="split_pass", worker_exit_code=returncode)
    if reason is not None and setup_requested is None:
        payload["failure_reason"] = reason
    _capture_attempt_details(payload, diagnostics, nodeids, output_base)
    _capture_sampling_diagnostics(payload, options, sampling, returncode, native)
    _bind_capture_report(payload, capture_dir, previous_report, attempt_ran=setup_requested is None)
    capture_dir.mkdir(parents=True, exist_ok=True)
    sidecar = f"{output_base.name}.capture-evidence.json" if output_base is not None else "capture-evidence.json"
    _atomic_write_text(capture_dir / sidecar, json.dumps(payload, sort_keys=True) + "\n")


def _rebind_capture_sidecar(path: Path, old_digest: str, new_digest: str, shared_nodes: set[str]) -> None:
    snapshot = native_report_snapshot(path)
    if not snapshot or snapshot[2] > 8 * 1024**2:
        return
    try:
        evidence = json.loads(path.read_bytes())
        if (not isinstance(evidence, dict) or evidence.get("schema") != "ovperf-capture-evidence-v1"
                or evidence.get("owning_report_sha256") != old_digest):
            return
        owned = evidence.get("nodeids")
        if (not isinstance(owned, list) or not owned or not all(isinstance(node, str) for node in owned)
                or not set(owned).issubset(shared_nodes)):
            return
        evidence["owning_report_sha256"] = new_digest
        _atomic_write_text(path, json.dumps(evidence, sort_keys=True) + "\n")
    except (OSError, ValueError, TypeError):
        logging.getLogger(__name__).warning("could not rebind capture evidence after report update")


def rebind_capture_evidence(report_path: Path, previous_report_bytes: bytes) -> None:
    """Retain exact attempt ownership across a legitimate report rewrite."""
    try:
        capture_dir = report_path.parent / "nsys/captures"
        if not capture_dir.exists():
            capture_dir = report_path.parent / "captures"
        if (len(previous_report_bytes) > 8 * 1024**2 or report_path.is_symlink()
                or report_path.stat().st_size > 8 * 1024**2
                or report_path.parent.is_symlink() or capture_dir.parent.is_symlink() or capture_dir.is_symlink()):
            return
        current_bytes = report_path.read_bytes()
        previous = json.loads(previous_report_bytes)
        current = json.loads(current_bytes)
        if not all(isinstance(report, dict) and isinstance(report.get("tests"), list)
                   for report in (previous, current)):
            return
        old_nodes, new_nodes = (_report_nodeids(report) for report in (previous, current))
        old_digest = hashlib.sha256(previous_report_bytes).hexdigest()
        new_digest = hashlib.sha256(current_bytes).hexdigest()
        if old_digest == new_digest:
            return
        for path in capture_dir.glob("*capture-evidence.json"):
            _rebind_capture_sidecar(path, old_digest, new_digest, old_nodes & new_nodes)
    except (OSError, ValueError, TypeError):
        logging.getLogger(__name__).warning("could not read capture ownership report after update")


class CaptureArtifactPlugin:
    def __init__(self, artifact_path: Path, *, name: str = "nsys-report") -> None:
        self.artifact_path = artifact_path.expanduser().resolve()
        self.name = name
        self._recorded = False

    @pytest.hookimpl(trylast=True)
    def pytest_runtest_setup(self, item: pytest.Item) -> None:
        if self._recorded:
            return
        recorder = getattr(item, "_ovperf_recorder", None)
        if recorder is None:
            return
        self.artifact_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.artifact_path.exists():
            self.artifact_path.touch()
        recorder.record_artifact(
            self.name,
            path=self.artifact_path,
            mime_type="application/vnd.nvidia.nsys-rep",
            description="Nsight Systems capture for this ovperf worker run.",
        )
        self._recorded = True


def resolve_capture_nsys(value: str | None) -> str:
    fix = f"Install Nsight Systems or set ${CAPTURE_NSYS_ENV} to the nsys executable."
    if not value:
        resolved = shutil.which("nsys")
        if not resolved:
            raise CaptureSetupError(f"nsys executable was not found on PATH. {fix}")
        return resolved

    path = Path(value).expanduser()
    if not path.exists():
        raise CaptureSetupError(f"${CAPTURE_NSYS_ENV} does not exist: {value}. {fix}")
    if not path.is_file() or not os.access(path, os.X_OK):
        raise CaptureSetupError(
            f"${CAPTURE_NSYS_ENV} is not executable: {value}. {fix}"
        )
    return str(path)


def resolve_capture_sudo() -> str:
    """The sudo executable for a privileged capture, verified non-interactive."""
    sudo = shutil.which("sudo")
    if not sudo:
        raise CaptureSetupError(
            "Privileged Nsight capture needs sudo, but no sudo executable was "
            "found on PATH."
        )
    check = subprocess.run(
        [sudo, "-n", "true"], capture_output=True, text=True, check=False
    )
    if check.returncode != 0:
        detail = (check.stderr or check.stdout or "").strip()
        raise CaptureSetupError(
            "Privileged Nsight capture needs passwordless sudo, but `sudo -n "
            f"true` failed: {detail or 'permission denied'}."
        )
    return sudo


def prepare_nsys_capture(
    *,
    worker_command: Sequence[str],
    capture_dir: Path,
    output_base: Path,
    nsys: str | None = None,
    artifact_name: str = "nsys-report",
    base_env: Mapping[str, str] | None = None,
    gpu_metrics: bool = False,
    cpu_sampling: bool | None = None,
) -> PreparedNsysCapture:
    env = os.environ if base_env is None else base_env
    resolved_nsys = resolve_capture_nsys(nsys)
    sampling = (
        _capture_cpu_sampling_enabled(env)
        if cpu_sampling is None
        else cpu_sampling
    )
    debug_symbols = _prepare_ovstage_symbol_path(env, resolved_nsys, sampling)
    sampling_sudo = sys.platform.startswith("linux") and env_flag(env.get(CAPTURE_CPU_SAMPLING_SUDO_ENV))
    sudo = (
        resolve_capture_sudo()
        if gpu_metrics or (sampling and sampling_sudo)
        else None
    )

    try:
        capture_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = Path(str(output_base) + ".nsys-rep")
        if artifact_path.is_symlink():
            raise OSError("capture output must not be a symlink")
        if not artifact_path.exists():
            artifact_path.touch()
    except OSError as exc:
        raise CaptureSetupError(str(exc)) from exc

    capture_env = dict(env)
    for name, value in NVTX_PROFILER_DEFAULTS.items():
        capture_env.setdefault(name, value)
    capture_env.setdefault(COLLECTOR_NVTX_COUNTERS_ENV, "1")
    if not capture_env.get(OVSTAGE_PROFILER_BACKEND_ENV, "").strip():
        # A mask with no backend aborts OVStage startup, so clearing the backend
        # has to clear the mask with it.
        capture_env.pop(OVSTAGE_PROFILER_CAPTURE_MASK_ENV, None)
    capture_env[ARTIFACT_PATH_ENV] = str(artifact_path.resolve())
    capture_env[ARTIFACT_NAME_ENV] = artifact_name
    light = _capture_light_enabled(env)
    command = build_nsys_command(
        worker_command,
        output_base,
        nsys=resolved_nsys,
        gpu_metrics=gpu_metrics,
        cpu_sampling=sampling,
        debug_symbols=debug_symbols,
        cuda_flush_interval_ms=5000 if light else None,
    )
    env_file = None
    if sudo is not None:
        _give_privileged_worker_the_asset_cache(capture_env)
        try:
            env_file = write_privileged_env_file(capture_env)
        except OSError as exc:
            raise CaptureSetupError(f"could not write the privileged capture environment: {exc}") from exc
        command = privileged_capture_command(sudo, env_file, command)
    return PreparedNsysCapture(
        command=command,
        env=capture_env,
        artifact_path=artifact_path,
        nsys=resolved_nsys,
        privileged=sudo is not None,
        env_file=env_file,
    )


def _give_privileged_worker_the_asset_cache(capture_env: dict[str, str]) -> None:
    """Point the root worker at the caller's asset cache, created as the caller.

    The worker runs as root with the caller's HOME, so on its own it would
    reject the caller's default cache (it is not root's) or create a
    root-owned one there. The runner hands back what the worker adds to it.
    A cache that cannot be prepared is left to fail where a test downloads.
    """
    try:
        capture_env[ASSET_CACHE_DIR_ENV] = str(ensure_asset_cache_dir(capture_env))
    except (OSError, S3Error):
        pass


def prepare_nsys_split_capture(
    *,
    worker_command: Sequence[str],
    capture_dir: Path,
    nsys: str | None = None,
    base_env: Mapping[str, str] | None = None,
    gpu_metrics: bool = False,
    cpu_sampling: bool | None = None,
) -> PreparedNsysSplitCapture:
    """Prepare a --capture nsys-split pass (one .nsys-rep per test phase).

    The worker runs unwrapped; participating tests read the
    ``OVPERF_CAPTURE_NSYS_SPLIT*`` contract and wrap each phase subprocess in
    its own ``nsys profile``. ``OVPERF_CAPTURE_ARTIFACT_PATH`` stays unset --
    there is no single artifact, the publisher's captures-directory scan picks
    up every per-phase file.
    """
    if gpu_metrics:
        raise CaptureSetupError(
            "--capture-gpu-metrics is not supported with --capture nsys-split: "
            "GPU metrics need each per-phase nsys to run under sudo from an "
            "unprivileged test process. Use --capture nsys for a GPU-metrics "
            "capture."
        )
    env = os.environ if base_env is None else base_env
    resolved_nsys = resolve_capture_nsys(nsys)
    try:
        capture_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise CaptureSetupError(str(exc)) from exc

    capture_env = dict(env)
    for name, value in NVTX_PROFILER_DEFAULTS.items():
        capture_env.setdefault(name, value)
    capture_env.setdefault(COLLECTOR_NVTX_COUNTERS_ENV, "1")
    if not capture_env.get(OVSTAGE_PROFILER_BACKEND_ENV, "").strip():
        # A mask with no backend aborts OVStage startup, so clearing the backend
        # has to clear the mask with it.
        capture_env.pop(OVSTAGE_PROFILER_CAPTURE_MASK_ENV, None)
    light = _capture_light_enabled(env)
    sampling = _capture_cpu_sampling_enabled(env) if cpu_sampling is None else cpu_sampling
    debug_symbols = _prepare_ovstage_symbol_path(env, resolved_nsys, sampling)
    prefix = build_nsys_prefix(
        nsys=resolved_nsys,
        cpu_sampling=sampling,
        debug_symbols=debug_symbols,
        cuda_flush_interval_ms=5000 if light else None,
    )
    capture_env[CAPTURE_NSYS_SPLIT_ENV] = "1"
    capture_env[CAPTURE_NSYS_SPLIT_DIR_ENV] = str(capture_dir.resolve())
    capture_env[CAPTURE_NSYS_SPLIT_PREFIX_ENV] = shlex.join(prefix)
    return PreparedNsysSplitCapture(
        command=list(worker_command),
        env=capture_env,
        capture_dir=capture_dir,
    )


# Run by the privileged interpreter: read the environment file, remove it, and
# replace this process with the capture command under that environment.
_PRIVILEGED_ENV_LOADER = (
    "import json, os, sys\n"
    "path = sys.argv[1]\n"
    "with open(path, encoding='utf-8') as stream:\n"
    "    environment = json.load(stream)\n"
    "os.unlink(path)\n"
    "os.execvpe(sys.argv[2], sys.argv[2:], environment)\n"
)


def write_privileged_env_file(env: Mapping[str, str]) -> Path:
    """Write ``env`` to a new owner-only file in a new owner-only folder."""
    directory = Path(tempfile.mkdtemp(prefix="ovperf-capture-env-"))
    path = directory / "environment.json"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(dict(env), stream)
    return path


def remove_privileged_env_file(path: Path | None) -> None:
    """Remove an environment file left by a privileged command, and its folder."""
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
        path.parent.rmdir()
    except OSError as exc:
        logging.getLogger(__name__).warning("could not remove the privileged capture environment file: %s", exc)


def privileged_capture_command(
    sudo: str,
    env_file: Path,
    command: Sequence[str],
    *,
    python: str | None = None,
) -> list[str]:
    """Wrap a capture command to run as root with its environment intact.

    GPU metrics sampling needs root. sudoers env_reset/secure_path would strip
    or rewrite an inherited environment, and ``NAME=VALUE`` arguments would
    show every value, credentials included, in the process list. So the
    environment travels in the owner-only file from
    :func:`write_privileged_env_file`; an isolated interpreter (no working
    folder or site packages on its path) reads and removes it, then execs the
    command.
    """
    if isinstance(env_file, Mapping):
        raise TypeError("privileged_capture_command takes the path from write_privileged_env_file, not an environment")
    return [
        sudo,
        "-n",
        python or sys.executable,
        "-I",
        "-S",
        "-c",
        _PRIVILEGED_ENV_LOADER,
        str(env_file),
        *command,
    ]


def _capture_light_enabled(env: Mapping[str, str]) -> bool:
    return env_flag(env.get(CAPTURE_LIGHT_ENV))


def _capture_cpu_sampling_enabled(env: Mapping[str, str]) -> bool:
    return env_flag(env.get(CAPTURE_CPU_SAMPLING_ENV), default=True)


def _prepare_ovstage_symbol_path(
    env: Mapping[str, str],
    nsys: str,
    cpu_sampling: bool,
) -> Path | None:
    if not cpu_sampling or not sys.platform.startswith("linux"):
        return None
    if not _ovstage_in_use(env):
        return None
    try:
        prepared = prepare_ovstage_symbols(env, nsys=nsys)
    except (OSError, SymbolPreparationError) as exc:
        print(
            "ovperf: warning: OVStage symbols were not prepared: "
            f"{exc}. Capture will continue with honest unresolved frames; "
            "configure an exact-build DbgFileSearchPath to work offline.",
            file=sys.stderr,
        )
        return None
    if prepared.source == "operator":
        print(
            "ovperf: using operator-managed OVStage symbols: libovstage.so "
            f"GNU build ID {prepared.build_id} from {prepared.search_path}.",
            file=sys.stderr,
        )
        return None
    print(
        "ovperf: OVStage symbols prepared: libovstage.so GNU build ID "
        f"{prepared.build_id} ({prepared.source}).",
        file=sys.stderr,
    )
    return prepared.search_path


def _ovstage_in_use(env: Mapping[str, str]) -> bool:
    """Whether this run uses OVStage: selected with --ovlib-versions, or installed.

    Symbol preparation (and its warning when no runtime is found) only means
    something for such runs; any other workload is captured without it.
    """
    if str(env.get("OVPERF_OVSTAGE_REQUIREMENT", "")).strip():
        return True
    return any(True for _ in metadata.distributions(name="ovstage"))


def build_nsys_command(
    worker_command: Sequence[str],
    output_base: Path,
    *,
    nsys: str = "nsys",
    traces: str = NSYS_TRACES,
    cpu_sampling: bool = True,
    gpu_metrics: bool = False,
    debug_symbols: Path | None = None,
    cuda_flush_interval_ms: int | None = None,
    cuda_memory_usage: bool = True,
) -> list[str]:
    cmd = build_nsys_prefix(
        nsys=nsys,
        traces=traces,
        cpu_sampling=cpu_sampling,
        gpu_metrics=gpu_metrics,
        debug_symbols=debug_symbols,
        cuda_flush_interval_ms=cuda_flush_interval_ms,
        cuda_memory_usage=cuda_memory_usage,
    )
    cmd.extend(["-o", str(output_base), "--"])
    cmd.extend(worker_command)
    return cmd


@lru_cache(maxsize=16)
def _nsys_supports_python_sampling(nsys: str) -> bool:
    try:
        result = subprocess.run(
            [nsys, "profile", "--help"], capture_output=True, text=True,
            check=False, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and "--python-sampling" in result.stdout


def build_nsys_prefix(
    *,
    nsys: str = "nsys",
    traces: str = NSYS_TRACES,
    cpu_sampling: bool = True,
    gpu_metrics: bool = False,
    debug_symbols: Path | None = None,
    cuda_flush_interval_ms: int | None = None,
    cuda_memory_usage: bool = True,
) -> list[str]:
    """The ``nsys profile`` invocation up to but excluding ``-o``/``--``."""
    cmd = [
        nsys,
        "profile",
        "-t",
        traces,
        "--force-overwrite=true",
        "--wait=primary",
        "--flush-on-cudaprofilerstop=true",
        "--discard-environment=true",
    ]
    if debug_symbols is not None:
        cmd.append(f"--debug-symbols={debug_symbols}")
    if cpu_sampling:
        cmd.extend(["-s", "process-tree", "--cpuctxsw=process-tree", "--resolve-symbols=true"])
        if _nsys_supports_python_sampling(nsys):
            cmd.append("--python-sampling=true")
        # DWARF is a Linux unwind method; Windows uses its native unwinder.
        if sys.platform.startswith("linux"):
            cmd.extend(["-b", "dwarf"])
    else:
        # Explicit lower-overhead capture; keep NVTX/CUDA/Vulkan traces.
        cmd.extend(["--sample=none", "--cpuctxsw=none"])
    if cuda_flush_interval_ms is not None:
        cmd.append(f"--cuda-flush-interval={cuda_flush_interval_ms}")
    if gpu_metrics:
        cmd.append("--gpu-metrics-devices=all")
    # The only view of pinned-host allocations, which nvidia-smi does not see.
    if cuda_memory_usage:
        cmd.append("--cuda-memory-usage=true")
    return cmd


def artifact_plugin_from_env(
    env: Mapping[str, str] | None = None,
) -> CaptureArtifactPlugin | None:
    values = env or os.environ
    raw_path = values.get(ARTIFACT_PATH_ENV)
    if not raw_path:
        return None
    return CaptureArtifactPlugin(
        Path(raw_path),
        name=values.get(ARTIFACT_NAME_ENV, "nsys-report"),
    )
