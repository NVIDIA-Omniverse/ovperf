# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import hashlib
import importlib.util
from importlib import metadata
import json
import logging
import math
import os
import shlex
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Mapping, Sequence

import pytest

from .capture import (
    _REPORT_NOT_RECORDED,
    _current_native_reports,
    CAPTURE_NSYS_ENV,
    CaptureSetupError,
    artifact_plugin_from_env,
    prepare_nsys_capture,
    prepare_nsys_split_capture,
    resolve_capture_nsys,
    resolve_capture_sudo,
    write_capture_evidence,
    get_nsys_version,
    native_report_snapshot,
    observe_nsys_output,
    extends_benchmark_report,
    rebind_capture_evidence,
    remove_privileged_env_file,
)
from ._text import env_flag
from .assets import ASSET_CACHE_DIR_ENV
from .git_metadata import describe_ovperf_build, resolve_ovperf_build
from .github_source import (
    GITHUB_SOURCES_ENV,
    HttpTransport,
    JobSource,
    NoMatch,
    ResolutionError,
    SourceError,
    canonical_github_sources_json,
    parse_github_sources,
    resolve_job_sources,
    token_from_env,
)
from .ovlib_versions import (
    OVLIB_VERSIONS_ENV,
    apply_ovlib_versions_environment,
    canonical_ovlib_versions_json,
    parse_ovlib_versions,
)
from .native_ovphysx_selection import (
    NativeOvphysxSelection,
    OVPHYSX_SDK_SELECTION_ENV,
    parse_native_ovphysx_selection,
    validate_native_selection_request,
)
from .ovrtx_nsys_metrics import (
    derive_metrics,
    export_sqlite,
    has_ovrtx_frames,
    merge_into_report,
)
from .plugin import OvPerfPlugin
from .report import DEFAULT_REPORT_DIR, _atomic_write_text, write_json
from .superluminal import (
    CAPTURE_SUPERLUMINAL_ENV,
    prepare_superluminal_capture,
    resolve_capture_superluminal,
    superluminal_capture_snapshot,
)

DEFAULT_PYTEST_OPTIONS = ("-vv", "-ra", "--capture=no", "--log-cli-level=INFO")
REPORT_FILENAME = "ovperf-report.json"
COLLECT_ONLY_PYTEST_OPTIONS = frozenset(
    {"--collect-only", "--collectonly", "--co"}
)
SERVICE_COMMAND = "service"
DASHBOARD_COMMAND = "dashboard"
REPORT_BACKUP_COMMAND = "report-backup"
SERVICE_DASHBOARD_PACKAGE = "ovperf-service-dashboard"
ANALYZER_PACKAGE = "ovperf-analyzer"
# Commands come from the "ovperf.commands" entry-point group of any installed
# distribution: `ovperf <name> ...` loads the entry point and calls it with the
# remaining arguments.
COMMAND_ENTRY_POINT_GROUP = "ovperf.commands"
# Descriptions of the commands that other ovperf packages provide. Only the
# installed ones are listed in help; these names are still recognized when
# their package is missing, so the error can say which package provides them.
COMMAND_DESCRIPTIONS = {
    "analyze": "Analyze a retained Nsight capture on this host.",
    DASHBOARD_COMMAND: "Serve the ovperf report dashboard.",
    REPORT_BACKUP_COMMAND: "Create or restore version-pinned report snapshots.",
    SERVICE_COMMAND: "Run scheduled ovperf jobs with the service dashboard.",
}
COMMAND_PACKAGES = {
    "analyze": ANALYZER_PACKAGE,
    DASHBOARD_COMMAND: SERVICE_DASHBOARD_PACKAGE,
    REPORT_BACKUP_COMMAND: SERVICE_DASHBOARD_PACKAGE,
    SERVICE_COMMAND: SERVICE_DASHBOARD_PACKAGE,
}

logger = logging.getLogger("ovperf.runner")

# How capture passes start their pytest worker. `python -m ovperf` would put the
# working folder first on sys.path, so an ovperf/ folder or a module such as
# psutil.py there would be imported instead of the installed packages (under
# sudo too, for a privileged capture). `-c` adds the working folder as "", and
# the bootstrap removes it before importing anything else.
_WORKER_BOOTSTRAP = (
    "import sys; sys.path[0:1] = [] if sys.path[:1] == [''] else sys.path[0:1]; "
    "from ovperf.runner import main; main()"
)


def _worker_command(worker_argv: Sequence[str]) -> list[str]:
    """The command that runs ovperf as a capture worker with ``worker_argv``."""
    return [sys.executable, "-c", _WORKER_BOOTSTRAP, *worker_argv]


def _log_ovperf_build() -> None:
    """Log which ovperf build is running so server and worker are unambiguous.

    On a remote worker the build is the launcher-stamped identity (source
    ``env``); locally it is derived from the git checkout. Surfacing it on both
    sides makes a version/commit mismatch immediately visible in the logs.
    """
    build = resolve_ovperf_build()
    logger.info("%s [source: %s]", describe_ovperf_build(build), build.source)


def run(argv: Sequence[str] | None = None) -> int:
    invoked_from_cli = argv is None
    argument_vector = sys.argv[1:] if argv is None else list(argv)
    if argument_vector and _is_command(argument_vector[0]):
        return _run_discovered_command(
            argument_vector[0],
            argument_vector[1:],
            restart_argv=argument_vector,
            auto_reload=invoked_from_cli,
        )

    args, pytest_args = _parse_args(argument_vector, validate_capture=False)
    if args.ovphysx_sdk_selection is not None:
        selection = args.ovphysx_sdk_selection
        os.environ[OVPHYSX_SDK_SELECTION_ENV] = selection.to_json()
        write_json(Path(args.report_dir) / "ovphysx-sdk-selection.json", json.loads(selection.to_json()))
        apply_ovlib_versions_environment(selection.ovlib_versions, source_env={}, target_env=os.environ)
        argument_vector = _with_option_value(argument_vector, "--ovlib-versions", canonical_ovlib_versions_json(selection.ovlib_versions))
        argument_vector = _with_option_value(argument_vector, "--ovphysx-sdk-selection", selection.to_json())
    if args.github_sources:
        try:
            args.github_sources = freeze_github_sources(args.github_sources)
        except (NoMatch, ResolutionError) as exc:
            kind = "no matching source" if isinstance(exc, NoMatch) else "GitHub could not be asked"
            print(f"ovperf: error: GitHub source selection failed ({kind}; nothing else is run instead): {exc}", file=sys.stderr)
            return 2
        # Capture passes re-invoke ovperf with argument_vector: they read the frozen selection from the environment (the
        # option's default) rather than from an argument, so GitHub's answer never shapes the paths built from argv.
        os.environ[GITHUB_SOURCES_ENV] = canonical_github_sources_json(args.github_sources)
        argument_vector = _without_option_value(argument_vector, "--github-sources")
    _validate_capture_args(args, argparse.ArgumentParser(prog="ovperf"))
    history_dir = None if args.no_history else Path(args.history_dir)
    unwritable = _first_unwritable_output_folder(args, history_dir)
    if unwritable:
        print(f"ovperf: error: {unwritable}", file=sys.stderr)
        return 2
    _log_ovperf_build()
    pytest_args = _pytest_args_with_defaults(pytest_args)
    if args.capture in ("nsys", "nsys-split"):
        exit_code = _run_local_nsys_capture(args, argument_vector, history_dir)
    elif args.capture == "superluminal":
        exit_code = _run_local_superluminal_capture(args, argument_vector, history_dir)
    else:
        exit_code = _run_local_pytest(args, pytest_args, history_dir)
    return int(exit_code)


def _first_unwritable_output_folder(args: argparse.Namespace, history_dir: Path | None) -> str | None:
    """Create the output folders up front; describe the first one that fails.

    Without this an unwritable folder only fails inside pytest's session
    start, as a long INTERNALERROR traceback.
    """
    folders = [("--report-dir", Path(args.report_dir))]
    if args.report_file and args.capture == "off":
        # Capture passes do not use --report-file, so it must not stop them.
        folders.append(("--report-file", Path(args.report_file).parent))
    if history_dir is not None:
        folders.append(("--history-dir", history_dir))
    for option, folder in folders:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=folder):
                pass
        except OSError as exc:
            return f"{option} {folder} is not a writable folder ({exc.strerror or exc})"
    return None


def _run_local_pytest(
    args: argparse.Namespace,
    pytest_args: Sequence[str],
    history_dir: Path | None,
) -> int:
    plugins: list[object] = [
        OvPerfPlugin(
            report_dir=Path(args.report_dir),
            report_file=Path(args.report_file) if args.report_file else None,
            gpu_enabled=not args.no_gpu,
            gpu_sample_interval=args.gpu_sample_interval,
            measured_repo=args.measured_repo,
            measured_commit=args.measured_commit,
            history_dir=history_dir,
            ovlib_versions=args.ovlib_versions,
            ovphysx_sdk_selection=getattr(args, "ovphysx_sdk_selection", None),
            github_sources=getattr(args, "github_sources", None),
        )
    ]
    artifact_plugin = artifact_plugin_from_env()
    if artifact_plugin is not None:
        plugins.append(artifact_plugin)
    return int(pytest.main(list(pytest_args), plugins=plugins))


def _run_local_superluminal_capture(
    args: argparse.Namespace,
    argument_vector: Sequence[str],
    history_dir: Path | None,
) -> int:
    capture_report_dir = Path(args.report_dir) / "superluminal"
    worker_argv = _worker_argv_with_report_dir(
        argument_vector,
        capture_report_dir,
        report_file=None,
        history_dir=None if history_dir is None else history_dir / "superluminal",
    )
    try:
        prepared = prepare_superluminal_capture(
            worker_command=_worker_command(worker_argv),
            capture_dir=capture_report_dir / "captures",
            profiler=args.capture_superluminal,
            base_env=os.environ,
        )
        before = superluminal_capture_snapshot(prepared.capture_dir)
        logger.info("running Superluminal capture pass")
        completed = subprocess.run(prepared.command, env=prepared.env, check=False)
        if completed.returncode:
            return int(completed.returncode)
        after = superluminal_capture_snapshot(prepared.capture_dir)
    except (CaptureSetupError, OSError) as exc:
        print(f"ovperf: error: {exc}", file=sys.stderr)
        return 2
    if not any(before.get(path) != signature for path, signature in after.items()):
        print(
            "ovperf: error: --capture superluminal produced no new nonempty .etl "
            f"in {prepared.capture_dir}. The selected tests must implement the "
            "OVPERF_CAPTURE_SUPERLUMINAL_ACTIVE native-subprocess contract.",
            file=sys.stderr,
        )
        return 2
    return 0


def _run_local_nsys_capture(
    args: argparse.Namespace,
    argument_vector: Sequence[str],
    history_dir: Path | None,
) -> int:
    report_dir = Path(args.report_dir)
    if extends_benchmark_report() and not _capture_benchmark_ran_tests(report_dir):
        print(
            "== ovperf capture skipped: the benchmark pass ran no tests "
            "(all skipped); nothing to profile ==",
            flush=True,
        )
        return 0
    capture_report_dir = report_dir / "nsys"
    capture_dir = capture_report_dir / "captures"
    output_base = capture_dir / "ovperf-nsys"

    worker_argv = _worker_argv_with_report_dir(
        argument_vector,
        capture_report_dir,
        report_file=None,
        history_dir=None if history_dir is None else history_dir / "nsys",
    )
    worker_command = _worker_command(worker_argv)

    # A single, explicit capture pass: profile exactly the requested run. Callers
    # that want both clean numbers and a profile run ovperf twice (a coordinating
    # backend such as the remote executor does exactly this).
    if args.capture == "nsys-split":
        return _run_split_capture_pass(args, worker_command, capture_dir)
    try:
        prepared = prepare_nsys_capture(
            worker_command=worker_command,
            capture_dir=capture_dir,
            output_base=output_base,
            nsys=args.capture_nsys,
            base_env=os.environ,
            gpu_metrics=args.capture_gpu_metrics,
            cpu_sampling=args.capture_cpu_sampling,
        )
    except CaptureSetupError as exc:
        _record_capture_setup_failure(capture_dir, args)
        print(f"ovperf: error: {exc}", file=sys.stderr)
        return 2

    logger.info("running Nsight Systems capture")
    # Everything a privileged run writes lands under these folders.
    ownership_roots = _privileged_output_roots(
        capture_report_dir, None if history_dir is None else history_dir / "nsys",
        _privileged_asset_cache(prepared),
    )
    previous_native = {prepared.artifact_path.name: native_report_snapshot(prepared.artifact_path)}
    source_path = Path(str(output_base) + ".qdstrm")
    previous_sources = {source_path.name: native_report_snapshot(source_path)}
    previous_report = native_report_snapshot(capture_report_dir / REPORT_FILENAME)
    diagnostics = {}
    started = time.monotonic()
    try:
        diagnostics["enclosing_remaining_seconds"] = float(prepared.env["OVPERF_WORKER_JOB_DEADLINE_MONOTONIC"]) - started
    except (KeyError, ValueError):
        pass
    _record_capture_evidence(capture_dir, prepared.command, None,
        diagnostics=diagnostics, previous_native=previous_native,
        previous_sources=previous_sources, previous_report=previous_report, finalized=False)
    existing_entries = _entry_identities(ownership_roots) if prepared.privileged else set()
    try:
        diagnostics["collector_version"] = get_nsys_version(prepared.nsys)
        with observe_nsys_output(diagnostics) as streams:
            completed = subprocess.run(prepared.command, env=prepared.env, check=False, **streams)
    except OSError as exc:
        _record_capture_setup_failure(capture_dir, args)
        print(f"ovperf: error: {exc}", file=sys.stderr)
        return 2
    except (KeyboardInterrupt, subprocess.TimeoutExpired):
        diagnostics.setdefault("failure_reason", "external_interruption")
        diagnostics["attempt_duration_seconds"] = time.monotonic() - started
        _record_capture_evidence(capture_dir, prepared.command, None, diagnostics=diagnostics,
                                 previous_native=previous_native, previous_sources=previous_sources,
                                 previous_report=previous_report)
        raise
    finally:
        remove_privileged_env_file(prepared.env_file)
        if prepared.privileged:
            _restore_ownership_after_privileged_capture(ownership_roots, existing_entries)
    diagnostics["attempt_duration_seconds"] = time.monotonic() - started
    _record_capture_evidence(capture_dir, prepared.command, completed.returncode,
                             diagnostics=diagnostics, previous_native=previous_native,
                             previous_sources=previous_sources, previous_report=previous_report)
    if completed.returncode != 0:
        return int(completed.returncode)
    current = native_report_snapshot(prepared.artifact_path)
    if not current or current[2] == 0 or current == previous_native[prepared.artifact_path.name]:
        logger.warning("Nsight capture has no current nonempty native report; skipping metrics export")
        return 0
    _merge_nsys_metrics(
        prepared.artifact_path,
        capture_report_dir / REPORT_FILENAME,
        nsys=prepared.nsys,
        history_dir=history_dir,
    )
    return 0


def _run_split_capture_pass(
    args: argparse.Namespace,
    worker_command: list[str],
    capture_dir: Path,
) -> int:
    try:
        prepared = prepare_nsys_split_capture(
            worker_command=worker_command,
            capture_dir=capture_dir,
            nsys=args.capture_nsys,
            base_env=os.environ,
            gpu_metrics=args.capture_gpu_metrics,
            cpu_sampling=args.capture_cpu_sampling,
        )
    except CaptureSetupError as exc:
        _record_capture_setup_failure(capture_dir, args)
        print(f"ovperf: error: {exc}", file=sys.stderr)
        return 2

    logger.info("running split Nsight Systems capture pass")
    previous_native = {path.name: native_report_snapshot(path) for path in capture_dir.glob("*.nsys-rep")}
    previous_sidecars = {path.name: native_report_snapshot(path) for path in capture_dir.glob("*.capture-evidence.json")}
    previous_report = native_report_snapshot(capture_dir.parent / REPORT_FILENAME)
    prefix = shlex.split(prepared.env.get("OVPERF_CAPTURE_NSYS_SPLIT_PREFIX", ""))
    _record_capture_evidence(capture_dir, prefix, None, previous_native=previous_native, split_pass=True,
                             previous_report=previous_report, finalized=False)
    try:
        completed = subprocess.run(prepared.command, env=prepared.env, check=False)
    except OSError:
        _record_capture_setup_failure(capture_dir, args)
        raise
    except (KeyboardInterrupt, subprocess.TimeoutExpired):
        _record_capture_evidence(capture_dir, prefix, None, previous_native=previous_native, split_pass=True,
                                 diagnostics={"failure_reason": "external_interruption"},
                                 previous_report=previous_report)
        raise
    finally:
        _bind_split_capture_evidence(capture_dir, previous_sidecars, previous_report)
    _record_capture_evidence(
        prepared.capture_dir,
        prefix,
        completed.returncode,
        previous_native=previous_native,
        split_pass=True,
        previous_report=previous_report,
    )
    if not _current_native_reports(prepared.capture_dir, None, previous_native):
        # Only reports this pass wrote count: one left by an earlier capture
        # must not hide a pass that produced none.
        # Deliberately no fallback to a whole-run capture: silently producing
        # the giant single-file report is exactly what nsys-split exists to
        # avoid, so a misconfigured job must be visible instead.
        print(
            "ovperf: warning: --capture nsys-split produced no .nsys-rep in "
            f"{prepared.capture_dir}: the selected tests do not implement the "
            "OVPERF_CAPTURE_NSYS_SPLIT contract; use --capture nsys for a "
            "whole-run capture.",
            file=sys.stderr,
        )
    return int(completed.returncode)


def _bind_split_capture_evidence(capture_dir: Path, previous: dict, previous_report=_REPORT_NOT_RECORDED) -> None:
    report_path = capture_dir.parent.parent / REPORT_FILENAME
    own_report_unchanged = False
    if not extends_benchmark_report() or not report_path.exists():
        report_path = capture_dir.parent / REPORT_FILENAME
        # Only a report this pass rewrote is its own (see _bind_capture_report).
        own_report_unchanged = (previous_report is not _REPORT_NOT_RECORDED
                                and native_report_snapshot(report_path) == previous_report)
    try:
        if own_report_unchanged:
            # Phases record their evidence while the pass runs, bound to whatever
            # report is there then: an earlier run's, since this pass wrote none.
            for path in capture_dir.glob("*.capture-evidence.json"):
                _unbind_split_sidecar(path, previous.get(path.name))
            return
        if report_path.is_symlink() or report_path.stat().st_size > 8 * 1024**2:
            return
        report_bytes = report_path.read_bytes()
        report = json.loads(report_bytes)
        if not isinstance(report, dict) or not isinstance(report.get("tests"), list):
            return
        nodeids = {test["nodeid"] for test in report.get("tests", [])
                   if isinstance(test, dict) and isinstance(test.get("nodeid"), str)}
        digest = hashlib.sha256(report_bytes).hexdigest()
        for path in capture_dir.glob("*.capture-evidence.json"):
            _bind_split_sidecar(path, previous.get(path.name), nodeids, digest)
    except (OSError, ValueError, TypeError):
        logger.warning("could not bind split capture evidence to its report")


def _bind_split_sidecar(path: Path, previous: tuple | None, nodeids: set[str], digest: str) -> None:
    snapshot = native_report_snapshot(path)
    if not snapshot or snapshot[2] > 8 * 1024**2 or snapshot == previous:
        return
    try:
        evidence = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return
    if not isinstance(evidence, dict) or evidence.get("schema") != "ovperf-capture-evidence-v1":
        return
    owned = evidence.get("nodeids")
    if not isinstance(owned, list):
        return
    evidence["nodeids"] = sorted({nodeid for nodeid in owned if isinstance(nodeid, str)} & nodeids)
    if evidence["nodeids"]:
        evidence["owning_report_sha256"] = digest
        _atomic_write_text(path, json.dumps(evidence, sort_keys=True) + "\n")


def _unbind_split_sidecar(path: Path, previous: tuple | None) -> None:
    """Drop the report binding of a sidecar this pass wrote or changed."""
    snapshot = native_report_snapshot(path)
    if not snapshot or snapshot[2] > 8 * 1024**2 or snapshot == previous:
        return
    try:
        evidence = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return
    if (not isinstance(evidence, dict) or evidence.get("schema") != "ovperf-capture-evidence-v1"
            or "owning_report_sha256" not in evidence):
        return
    del evidence["owning_report_sha256"]
    evidence.pop("nodeids", None)
    _atomic_write_text(path, json.dumps(evidence, sort_keys=True) + "\n")


def _record_capture_evidence(capture_dir: Path, command: Sequence[str], returncode: int | None, **kwargs) -> None:
    try:
        write_capture_evidence(capture_dir, command, returncode, **kwargs)
    except OSError as exc:
        logger.warning("could not write capture evidence: %s", exc)


def _record_capture_setup_failure(capture_dir: Path, args: argparse.Namespace) -> None:
    sampling = args.capture_cpu_sampling
    if sampling is None:
        sampling = env_flag(os.environ.get("OVPERF_CAPTURE_CPU_SAMPLING"), default=True)
    requested = {
        "cpu_sampling": sampling, "python_sampling": sampling, "stacks_symbols": sampling, "nvtx": True,
        "child_processes": sampling, "gpu_activity": True,
        "gpu_metrics": bool(args.capture_gpu_metrics),
    }
    try:
        write_capture_evidence(capture_dir, [], None, setup_requested=requested)
    except OSError as exc:
        logger.warning("could not write capture setup evidence: %s", exc)


def _nsys_metric_targets(capture_report: Path) -> list[Path]:
    """Reports the derived metrics belong in: the capture pass's, and the run's.

    The capture pass self-nests under the report dir's ``nsys/`` subtree, so the
    authoritative benchmark report is its sibling one level up. That is the file
    the service ingests, and metrics that only exist in the nested report never
    reach the dashboard.

    Writing to both is deliberate rather than moving the metrics wholesale: the
    nested report stays a complete record of what the capture pass itself
    measured, which is what someone reads when investigating a specific run.

    The authoritative report carries frame time from the clean pass and GPU
    metrics from the profiled one -- two executions of the same test. They stay
    distinguishable by ``source: "nsys"``. Each series is consistent against its
    own history, which is what a regression trend needs; the thing not to do is
    cross-compare the two within one report and expect them to reconcile.
    """
    targets = [capture_report]
    authoritative = capture_report.parent.parent / capture_report.name
    if not extends_benchmark_report():
        # A standalone capture cannot tell which run a report beside it came
        # from, so it never writes into one (see extends_benchmark_report).
        logger.info("standalone capture; nsys metrics stay in %s", capture_report)
    elif authoritative != capture_report and authoritative.exists():
        targets.append(authoritative)
    else:
        logger.info(
            "no authoritative report beside %s; nsys metrics stay in the capture "
            "pass report only",
            capture_report,
        )
    return targets


def _merge_nsys_metrics(
    artifact: Path, report: Path, *, nsys: str, history_dir: Path | None = None,
) -> None:
    """Fold the capture's GPU metrics into the capture and benchmark reports.

    Deriving here rather than in the worker is deliberate: the .nsys-rep is only
    complete once nsys itself has exited, which is after the worker process is
    gone. Only ovrtx captures carry metrics we derive, so every other capture
    returns before the (costly) export.

    Failures only warn: the profile is still a usable artifact for a human, and
    the benchmark numbers this run publishes come from the separate clean pass.
    """
    if not report.exists():
        logger.warning("no capture report at %s; skipping nsys metrics", report)
        return
    if not has_ovrtx_frames(report):
        logger.info("capture ran no ovrtx render loop; not deriving nsys metrics")
        return
    metrics = _derive_nsys_metrics(artifact, nsys=nsys)
    if not metrics:
        return
    for target in _nsys_metric_targets(report):
        before = None
        try:
            if not target.is_symlink() and target.stat().st_size <= 8 * 1024**2:
                before = target.read_bytes()
        except OSError as exc:
            logger.warning("could not read capture owning report before metrics merge: %s", exc)
        target_history = history_dir
        if history_dir is not None and target == report:
            target_history = history_dir / "nsys"
        updated = merge_into_report(target, metrics, history_dir=target_history)
        if before is not None:
            rebind_capture_evidence(target, before)
        logger.info("merged nsys GPU metrics into %d test(s) in %s", updated, target)


NSYS_EXPORT_TIMEOUT_ENV = "OVPERF_NSYS_EXPORT_TIMEOUT_SECONDS"
DEFAULT_NSYS_EXPORT_TIMEOUT_SECONDS = 1800.0


def _nsys_export_timeout(env: Mapping[str, str] | None = None) -> float:
    raw = (os.environ if env is None else env).get(NSYS_EXPORT_TIMEOUT_ENV, "")
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_NSYS_EXPORT_TIMEOUT_SECONDS
    return value if math.isfinite(value) and value > 0 else DEFAULT_NSYS_EXPORT_TIMEOUT_SECONDS


def _derive_nsys_metrics(artifact: Path, *, nsys: str) -> dict:
    """Export the capture to a temporary SQLite file and derive its metrics.

    The export (often gigabytes) lives in a temporary folder beside the
    capture and is removed afterwards; the export is bounded by
    OVPERF_NSYS_EXPORT_TIMEOUT_SECONDS. Failures only warn.
    """
    try:
        with tempfile.TemporaryDirectory(prefix=".ovperf-nsys-export-", dir=artifact.parent) as scratch:
            try:
                database = export_sqlite(
                    artifact, nsys=nsys, out=Path(scratch) / f"{artifact.stem}.sqlite",
                    timeout=_nsys_export_timeout(),
                )
            except (OSError, RuntimeError, sqlite3.Error) as exc:
                logger.warning("could not export the nsys capture %s: %s", artifact, exc)
                return {}
            try:
                return derive_metrics(database)
            except (OSError, RuntimeError, sqlite3.Error) as exc:
                logger.warning("could not derive nsys metrics from %s: %s", artifact, exc)
                return {}
    except OSError as exc:
        logger.warning("could not prepare the nsys export folder beside %s: %s", artifact, exc)
        return {}


def _capture_benchmark_ran_tests(report_dir: Path) -> bool:
    """False only when a benchmark-pass report shows no test actually ran.

    The remote backend runs the capture phase right after the benchmark pass
    with the same ``--report-dir``. When that pass only skipped (e.g. a
    per-scene session whose one scene is skip-listed), there is nothing to
    profile. A missing or unreadable report keeps the explicit-capture
    contract: attempt the capture and let its setup report what is wrong.
    Only consulted for coordinated runs (``extends_benchmark_report``).
    """
    report_path = report_dir / REPORT_FILENAME
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    tests = payload.get("tests") if isinstance(payload, dict) else None
    if not isinstance(tests, list):
        return True
    return any(
        isinstance(test, dict) and test.get("outcome") in ("passed", "failed")
        for test in tests
    )


_CHOWN_BATCH = 200
# Owner of what a privileged capture creates: sudo runs nsys and the worker as root.
PRIVILEGED_RUN_UID = 0


def _privileged_asset_cache(prepared) -> Path | None:
    """The asset cache a privileged worker downloads into (set by prepare_nsys_capture)."""
    value = str(prepared.env.get(ASSET_CACHE_DIR_ENV) or "").strip() if prepared.privileged else ""
    return Path(value) if value else None


def _privileged_output_roots(*folders: Path | None) -> list[Path]:
    """The folders a privileged capture writes to, without duplicates."""
    roots: list[Path] = []
    for folder in folders:
        if folder is not None and Path(os.path.abspath(folder)) not in roots:
            roots.append(Path(os.path.abspath(folder)))
    return roots


def _walk_entries(root: Path):
    """Every entry under ``root``, including ``root``; links are not followed."""
    stack = [str(root)]
    while stack:
        path = stack.pop()
        try:
            info = os.lstat(path)
        except OSError:
            continue
        yield path, info
        if stat.S_ISDIR(info.st_mode):
            try:
                names = os.listdir(path)
            except OSError:
                continue
            stack.extend(os.path.join(path, name) for name in names)


def _entry_identities(roots: Sequence[Path]) -> set[tuple[int, int]]:
    """Device and inode pairs already owned by the privileged user."""
    # A new root-owned entry can reuse an inode freed by a non-root entry.
    return {
        (info.st_dev, info.st_ino)
        for root in roots
        for _path, info in _walk_entries(root)
        if info.st_uid == PRIVILEGED_RUN_UID
    }


def _created_by_privileged_run(
    roots: Sequence[Path], existing: set[tuple[int, int]],
) -> tuple[list[str], list[str]]:
    """New entries owned by root: (directories, other entries).

    Only root-owned entries are the privileged run's: a file another user
    writes into a shared folder during the capture keeps its owner. A new
    root-owned directory's whole subtree is the run's, so it is handed back
    recursively and not descended into here (its contents may not be
    listable yet).
    """
    directories: list[str] = []
    entries: list[str] = []
    for root in roots:
        stack = [str(root)]
        while stack:
            path = stack.pop()
            try:
                info = os.lstat(path)
            except OSError:
                continue
            if (info.st_dev, info.st_ino) not in existing and info.st_uid == PRIVILEGED_RUN_UID:
                (directories if stat.S_ISDIR(info.st_mode) else entries).append(path)
                continue
            if stat.S_ISDIR(info.st_mode):
                try:
                    names = os.listdir(path)
                except OSError:
                    continue
                stack.extend(os.path.join(path, name) for name in names)
    return directories, entries


def _restore_ownership_after_privileged_capture(
    roots: Sequence[Path], existing: set[tuple[int, int]],
) -> None:
    """Hand the files a privileged capture created back to the invoking user.

    nsys and the pytest worker run under sudo, so what they write in the
    capture's report and history folders belongs to root. Only root-owned
    entries that did not exist before the run change owner, so files of other
    users or earlier runs in a shared folder keep theirs; links are changed
    themselves, never followed.
    """
    uid, gid = os.getuid(), os.getgid()
    directories, entries = _created_by_privileged_run(roots, existing)
    detail = None
    for options, paths in ((["-R", "-h"], directories), (["-h"], entries)):
        for start in range(0, len(paths), _CHOWN_BATCH):
            command = ["sudo", "-n", "chown", *options, f"{uid}:{gid}", "--", *paths[start:start + _CHOWN_BATCH]]
            try:
                chown = subprocess.run(command, capture_output=True, text=True, check=False)
            except OSError as exc:
                detail = str(exc)
                break
            if chown.returncode:
                detail = (chown.stderr or chown.stdout or "").strip() or f"chown exited with {chown.returncode}"
                break
        if detail:
            break
    if detail:
        print(
            "ovperf: warning: could not restore ownership of the files the privileged "
            f"capture created: {detail}",
            file=sys.stderr,
        )


def main(argv: Sequence[str] | None = None) -> None:
    raise SystemExit(run(argv))


def _run_discovered_command(
    command: str,
    argv: Sequence[str],
    *,
    restart_argv: Sequence[str],
    auto_reload: bool,
) -> int:
    entry_point = _command_entry_points().get(command)
    if entry_point is None:
        package = COMMAND_PACKAGES.get(command, "another")
        print(
            "ovperf: error: "
            f"`ovperf {command}` is not installed; it is provided by the {package} package.",
            file=sys.stderr,
        )
        return 2
    try:
        handler = entry_point.load()
    except Exception as exc:
        print(
            "ovperf: error: "
            f"could not load `ovperf {command}` from {entry_point.value!r}: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 2
    if command == SERVICE_COMMAND:
        return int(
            handler(
                argv,
                restart_argv=tuple(restart_argv),
                auto_reload=auto_reload,
            )
        )
    return int(handler(argv))


def _command_entry_points() -> dict[str, metadata.EntryPoint]:
    entry_points = metadata.entry_points()
    if hasattr(entry_points, "select"):
        selected = entry_points.select(group=COMMAND_ENTRY_POINT_GROUP)
    else:  # pragma: no cover - Python 3.13 exposes EntryPoints.select.
        selected = entry_points.get(COMMAND_ENTRY_POINT_GROUP, ())
    return {entry_point.name: entry_point for entry_point in selected}


def _is_command(name: str) -> bool:
    """Whether the first argument names a command rather than a pytest target."""
    if not name or name.startswith("-"):
        return False
    return name in COMMAND_DESCRIPTIONS or name in _command_entry_points()


def _command_description(name: str, entry_point: metadata.EntryPoint) -> str:
    if name in COMMAND_DESCRIPTIONS:
        return COMMAND_DESCRIPTIONS[name]
    distribution = getattr(entry_point, "dist", None)
    summary = distribution.metadata.get("Summary") if distribution is not None else None
    if summary:
        return str(summary).strip()
    return f"Provided by {distribution.name}." if distribution is not None else ""


def _remote_execution_installed() -> bool:
    try:
        return importlib.util.find_spec("ovperf.remote_cli") is not None
    except (ImportError, ValueError):
        return False


def _help_epilog(commands: Mapping[str, metadata.EntryPoint]) -> str:
    lines: list[str] = []
    if commands:
        width = max(len(name) for name in commands) + 2
        lines.append("commands:")
        lines.extend(
            f"  {name:<{width}}{_command_description(name, commands[name])}"
            for name in sorted(commands)
        )
        lines += ["", "Use 'ovperf <command> --help' for command-specific options.", ""]
    if _remote_execution_installed():
        lines += ["For remote execution use: python -m ovperf.remote_cli", ""]
    lines += [
        "Pytest test paths and nodeids may be passed directly. Without one, ovperf",
        "runs tests/perf when that folder exists, otherwise pytest's own discovery.",
        "Pytest options must be passed after '--':",
        "  ovperf tests/test_example.py::test_case -- -k smoke",
    ]
    return "\n".join(lines)


def _parse_args(
    argv: Sequence[str] | None, *, validate_capture: bool = True,
) -> tuple[argparse.Namespace, list[str]]:
    env = dict(os.environ)
    commands = _command_entry_points()
    usage = "ovperf [options] [pytest-target ...] [-- pytest-option ...]"
    if commands:
        usage += "\n       ovperf <command> [command-option ...]"
    parser = argparse.ArgumentParser(
        prog="ovperf",
        usage=usage,
        description="Discover and run ovperf performance tests with pytest instrumentation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
        epilog=_help_epilog(commands),
    )
    parser.add_argument(
        "--report-dir",
        default=DEFAULT_REPORT_DIR.as_posix(),
        help="Directory for the JSON report and test artifacts.",
    )
    parser.add_argument(
        "--report-file",
        help=(
            "Path to the JSON report. Defaults to <report-dir>/ovperf-report.json. "
            "Not used by --capture passes, which write <report-dir>/nsys/ "
            "(or superluminal/) ovperf-report.json."
        ),
    )
    parser.add_argument(
        "--history-dir",
        default=DEFAULT_REPORT_DIR.as_posix(),
        help=(
            "Folder that keeps a timestamped copy of every report "
            "(<created-at>-<commit>.json). Defaults to "
            f"{DEFAULT_REPORT_DIR.as_posix()}, the same folder as the default --report-dir."
        ),
    )
    parser.add_argument(
        "--no-history",
        action="store_true",
        help="Do not write the timestamped report copy.",
    )
    parser.add_argument(
        "--capture",
        choices=("off", "nsys", "nsys-split", "superluminal"),
        default="off",
        help=(
            "Run the selected ovlib tests once with a profiler. 'nsys' "
            "profiles the whole run into a single .nsys-rep; 'nsys-split' "
            "exports the OVPERF_CAPTURE_NSYS_SPLIT* contract instead and tests "
            "that implement it wrap each phase subprocess in "
            "its own nsys, producing one .nsys-rep per scene/phase. "
            "'superluminal' samples native subprocesses on Windows for tests "
            "that implement the OVPERF_CAPTURE_SUPERLUMINAL_ACTIVE capture contract."
        ),
    )
    parser.add_argument(
        "--capture-gpu-metrics",
        action="store_true",
        help=(
            "Sample GPU hardware metrics (SM activity etc.) during --capture "
            "nsys. The NVIDIA driver restricts GPU performance counters to "
            "root, so the capture command runs under passwordless sudo."
        ),
    )
    parser.add_argument(
        "--capture-cpu-sampling",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Sample native CPU and Python source stacks, trace thread scheduling, and resolve "
            "symbols during --capture nsys or nsys-split (enabled by default). "
            "Python sampling/export is verified with Nsight Systems 2026.4.1+. "
            "Targets without the Python option retain native sampling and traces. "
            "Use --no-capture-cpu-sampling or OVPERF_CAPTURE_CPU_SAMPLING=0 "
            "for a lower-overhead trace. An explicit flag overrides the "
            "environment. Benchmark numbers must come from an unprofiled run."
        ),
    )
    parser.add_argument(
        "--measured-repo",
        help=(
            "Git repository path or URL whose commit SHA should tag this run. "
            "Defaults to the pytest root repository."
        ),
    )
    parser.add_argument(
        "--measured-commit",
        help=(
            "Explicit commit SHA for --measured-repo. Use this when the measured "
            "checkout is exported without git metadata."
        ),
    )
    parser.add_argument(
        "--ovlib-versions",
        default=env.get(OVLIB_VERSIONS_ENV),
        metavar="JSON",
        help=(
            "Exact OV library versions as a JSON object, for example "
            "'{\"ovrtx\":\"0.4.0.346409\"}'. The mapping is forwarded to "
            "remote workers and exported as OVPERF_<DIST>_REQUIREMENT variables. "
            f"Defaults to ${OVLIB_VERSIONS_ENV}."
        ),
    )
    parser.add_argument(
        "--ovphysx-sdk-selection",
        default=env.get(OVPHYSX_SDK_SELECTION_ENV),
        metavar="JSON",
        help="Frozen native OVPhysX SDK and exact wheel selection.",
    )
    parser.add_argument(
        "--github-sources",
        default=env.get(GITHUB_SOURCES_ENV),
        metavar="JSON",
        help=(
            "GitHub sources the job selects, as a JSON object of repository to selector "
            "(branch, revision, or release with prefix/version/include_prereleases). Resolved "
            "once before the tests run; the frozen commits reach every phase and worker. "
            f"Defaults to ${GITHUB_SOURCES_ENV}."
        ),
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Disable NVIDIA GPU sampling.",
    )
    parser.add_argument(
        "--gpu-sample-interval",
        type=float,
        default=0.1,
        help=(
            "Seconds between fast collector GPU samples (default: 0.1, minimum: 0.001); "
            "clock-event/temperature telemetry is capped at 2 Hz."
        ),
    )
    ovperf_args, separator_pytest_args = _split_separator_args(argv or [])
    args, passthrough_pytest_args = parser.parse_known_args(ovperf_args)
    if not math.isfinite(args.gpu_sample_interval) or args.gpu_sample_interval < 0.001:
        parser.error("--gpu-sample-interval must be finite and at least 0.001 seconds")
    args.capture_nsys = env.get(CAPTURE_NSYS_ENV)
    args.capture_superluminal = env.get(CAPTURE_SUPERLUMINAL_ENV)
    if validate_capture:
        _validate_capture_args(args, parser)
    args.ovlib_versions = _ovlib_versions_from_args(args, env, parser)
    args.ovphysx_sdk_selection = _native_selection_from_args(args, parser)
    args.github_sources = _github_sources_from_args(args, parser)
    _reject_direct_pytest_options(parser, passthrough_pytest_args)
    _reject_collect_only_pytest_options(parser, separator_pytest_args)
    return args, [*passthrough_pytest_args, *separator_pytest_args]


def _ovlib_versions_from_args(
    args: argparse.Namespace,
    env: Mapping[str, str],
    parser: argparse.ArgumentParser,
) -> dict[str, str] | None:
    raw = getattr(args, "ovlib_versions", None)
    if not raw:
        return None
    try:
        versions = parse_ovlib_versions(raw)
        return apply_ovlib_versions_environment(
            versions,
            source_env=env,
            target_env=os.environ,
        )
    except ValueError as exc:
        parser.error(f"--ovlib-versions: {exc}")


def _github_sources_from_args(
    args: argparse.Namespace, parser: argparse.ArgumentParser,
) -> dict[str, JobSource] | None:
    raw = getattr(args, "github_sources", None)
    if not raw:
        return None
    try:
        return parse_github_sources(raw, "--github-sources")
    except SourceError as exc:
        parser.error(str(exc))


def freeze_github_sources(sources, transport=None) -> dict[str, JobSource]:
    """Each selector resolved once, with GH_TOKEN, GITHUB_TOKEN or the service's OVPERF_SOURCE_PRECHECK_TOKEN; entries
    already frozen are kept, so a worker never re-resolves."""
    if all(entry.resolved for entry in sources.values()):
        return dict(sources)
    return resolve_job_sources(sources, transport or HttpTransport(token_from_env()))


def _native_selection_from_args(
    args: argparse.Namespace, parser: argparse.ArgumentParser,
) -> NativeOvphysxSelection | None:
    raw = args.ovphysx_sdk_selection
    if not raw:
        return None
    try:
        if args.ovlib_versions is None:
            raise ValueError("requires --ovlib-versions")
        # The request may be a range: the frozen pair has to satisfy it. An exact request has to match exactly.
        selection = parse_native_ovphysx_selection(raw)
        validate_native_selection_request(selection, args.ovlib_versions)
    except ValueError as exc:
        parser.error(f"--ovphysx-sdk-selection: {exc}")
    os.environ[OVPHYSX_SDK_SELECTION_ENV] = selection.to_json()
    return selection


def _validate_capture_args(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> None:
    if args.capture not in ("nsys", "nsys-split") and args.capture_cpu_sampling is not None:
        flag = "--capture-cpu-sampling" if args.capture_cpu_sampling else "--no-capture-cpu-sampling"
        parser.error(f"{flag} requires --capture nsys or nsys-split")
    if args.capture == "off":
        if args.capture_gpu_metrics:
            parser.error("--capture-gpu-metrics requires --capture nsys")
        return
    if args.capture == "superluminal":
        if args.capture_gpu_metrics:
            parser.error("--capture-gpu-metrics requires --capture nsys")
        try:
            args.capture_superluminal = resolve_capture_superluminal(args.capture_superluminal)
        except CaptureSetupError as exc:
            parser.error(str(exc))
        return
    _validate_nsys_capture_args(args, parser)


def _validate_nsys_capture_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.capture == "nsys-split" and args.capture_gpu_metrics:
        parser.error(
            "--capture-gpu-metrics is not supported with --capture nsys-split "
            "(per-phase captures cannot run under sudo); use --capture nsys"
        )
    try:
        args.capture_nsys = resolve_capture_nsys(args.capture_nsys)
        if args.capture_gpu_metrics:
            resolve_capture_sudo()
    except CaptureSetupError as exc:
        parser.error(str(exc))


def _strip_capture_args(argv: Sequence[str]) -> list[str]:
    result: list[str] = []
    skip_next = False
    options_with_values = {
        "--capture",
    }
    flag_options = {
        "--capture-gpu-metrics",
        "--capture-cpu-sampling",
        "--no-capture-cpu-sampling",
    }
    for index, item in enumerate(argv):
        if skip_next:
            skip_next = False
            continue
        if item == "--":
            result.extend(argv[index:])
            break
        if item in options_with_values:
            skip_next = True
            continue
        if item in flag_options:
            continue
        if any(item.startswith(f"{option}=") for option in options_with_values):
            continue
        result.append(item)
    return result


def _worker_argv_with_report_dir(
    argv: Sequence[str],
    report_dir: Path,
    *,
    report_file: Path | None,
    history_dir: Path | None,
) -> list[str]:
    worker_argv = _strip_capture_args(argv)
    worker_argv = _without_option_value(worker_argv, "--report-file")
    worker_argv = _with_option_value(worker_argv, "--report-dir", str(report_dir))
    if report_file is not None:
        worker_argv = _with_option_value(worker_argv, "--report-file", str(report_file))
    if history_dir is not None:
        worker_argv = _with_option_value(worker_argv, "--history-dir", str(history_dir))
    return worker_argv


def _with_option_value(argv: Sequence[str], option: str, value: str) -> list[str]:
    result: list[str] = []
    replaced = False
    skip_next = False
    for index, item in enumerate(argv):
        if skip_next:
            skip_next = False
            continue
        if item == "--":
            result.extend(argv[index:])
            break
        if item == option:
            result.extend([option, value])
            replaced = True
            skip_next = True
            continue
        if item.startswith(f"{option}="):
            result.extend([option, value])
            replaced = True
            continue
        result.append(item)
    if not replaced:
        result[0:0] = [option, value]
    return result


def _without_option_value(argv: Sequence[str], option: str) -> list[str]:
    result: list[str] = []
    skip_next = False
    for index, item in enumerate(argv):
        if skip_next:
            skip_next = False
            continue
        if item == "--":
            result.extend(argv[index:])
            break
        if item == option:
            skip_next = True
            continue
        if item.startswith(f"{option}="):
            continue
        result.append(item)
    return result


def _split_separator_args(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    try:
        separator_index = argv.index("--")
    except ValueError:
        return list(argv), []
    return list(argv[:separator_index]), list(argv[separator_index + 1:])


def _reject_direct_pytest_options(
    parser: argparse.ArgumentParser,
    pytest_args: Sequence[str],
) -> None:
    direct_options = [arg for arg in pytest_args if arg.startswith("-")]
    if direct_options:
        parser.error(
            "pytest options must be passed after '--': "
            f"{' '.join(direct_options)}"
        )


def _reject_collect_only_pytest_options(
    parser: argparse.ArgumentParser,
    pytest_args: Sequence[str],
) -> None:
    collect_only_options = [
        arg for arg in pytest_args if arg in COLLECT_ONLY_PYTEST_OPTIONS
    ]
    if collect_only_options:
        parser.error(
            "ovperf does not support pytest collection-only mode; "
            "list the tests with pytest's own --collect-only instead"
        )


def _pytest_args_with_defaults(pytest_args: Sequence[str]) -> list[str]:
    normalized_args = list(pytest_args)
    if normalized_args and normalized_args[0] == "--":
        normalized_args = normalized_args[1:]

    default_args = _default_pytest_options(normalized_args)
    default_tests = Path("tests/perf")
    if default_tests.exists() and not _has_explicit_pytest_target(normalized_args):
        return [str(default_tests), *default_args, *normalized_args]
    return [*default_args, *normalized_args]


def _default_pytest_options(pytest_args: Sequence[str]) -> list[str]:
    default_args = list(DEFAULT_PYTEST_OPTIONS)
    if _has_verbosity_option(pytest_args):
        default_args.remove("-vv")
    if _has_capture_option(pytest_args):
        default_args.remove("--capture=no")
    if _has_log_cli_level_option(pytest_args):
        default_args.remove("--log-cli-level=INFO")
    if _has_reporting_option(pytest_args):
        default_args.remove("-ra")
    return default_args


def _has_verbosity_option(pytest_args: Sequence[str]) -> bool:
    return any(
        arg in {"-q", "--quiet", "-v", "--verbose"} or arg.startswith(("-q", "-v"))
        for arg in pytest_args
    )


def _has_capture_option(pytest_args: Sequence[str]) -> bool:
    return any(arg == "-s" or arg.startswith("--capture") for arg in pytest_args)


def _has_log_cli_level_option(pytest_args: Sequence[str]) -> bool:
    return any(
        arg == "--log-cli-level" or arg.startswith("--log-cli-level=")
        for arg in pytest_args
    )


def _has_reporting_option(pytest_args: Sequence[str]) -> bool:
    return any(
        arg == "-r" or (arg.startswith("-r") and not arg.startswith("--"))
        for arg in pytest_args
    )


def _has_explicit_pytest_target(pytest_args: Sequence[str]) -> bool:
    try:
        config = pytest.Config.fromdictargs({}, list(pytest_args))
    except pytest.UsageError:
        return True

    try:
        return bool(config.option.file_or_dir)
    finally:
        config._ensure_unconfigure()
