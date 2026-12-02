# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
import re
import time
import traceback
from pathlib import Path
from typing import Any, Mapping

import pytest

from . import _git_metadata_helpers
from ._text import env_flag
from .git_metadata import (
    GitMetadata,
    resolve_measured_git_metadata,
    resolve_ovperf_build,
)
from .hardware import collect_hardware_fingerprint
from .machine_setup import collect as collect_machine_setup
from .measurement_version import collector_version, measurement_version_for, runner_version
from .native_ovphysx_selection import NativeOvphysxSelection
from .ovlib_versions import redacted_ovlib_versions
from . import collector as _collector
from .recording import PerfRecorder, safe_name
from .report import PerfMetric, history_report_path, utc_now_iso, write_report_copies


# Every test gets a small `collector-summary.json` artifact (the collector's
# summary, hardware record and window summaries the standard metrics were
# computed from). Set this to also request the collector's full document for
# that test session, which is large for a long test.
COLLECTOR_RUN_ARTIFACT_ENV = "OVPERF_COLLECTOR_RUN_ARTIFACT"

WORKER_HOST_ENV = "OVPERF_WORKER_HOST"
WORKER_RUN_NAME_ENV = "OVPERF_WORKER_RUN_NAME"
WORKER_TRANSPORT_ENV = "OVPERF_WORKER_TRANSPORT"
WORKER_JOB_DEADLINE_ENV = "OVPERF_WORKER_JOB_DEADLINE_MONOTONIC"
TEST_EVENT_PREFIX = "== ovperf test event: "
TEST_EVENT_SUFFIX = " =="
FAILURE_REASON_MAX_LENGTH = 500
# Longest readable artifact folder name; a longer one gets a digest suffix.
ARTIFACT_FOLDER_NAME_LIMIT = 200
ANSI_ESCAPE_PATTERN = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_dict_to_git_metadata = _git_metadata_helpers.dict_to_git_metadata
_primary_git_metadata = _git_metadata_helpers.primary_git_metadata
_same_git_metadata = _git_metadata_helpers.same_git_metadata
_single_git_metadata = _git_metadata_helpers.single_git_metadata
_unique_git_metadata = _git_metadata_helpers.unique_git_metadata


@dataclass
class _CollectorRun:
    """One test's collector session: the edge snapshots the standard metrics
    are computed from, and the memory windows the test opened."""

    ovpc: Any
    session: int
    cpu_start: dict[str, float]
    system_cpu_start: tuple[int, int] | None
    started_at: float
    windows: _collector.CollectorWindows


def _dependency_version_metrics(tool_versions: dict[str, str]) -> list[PerfMetric]:
    return [
        PerfMetric(
            name=f"dependency.{safe_name(name)}.version",
            value=version,
            source="dependency",
        )
        for name, version in tool_versions.items()
    ]


def _collector_release() -> str | None:
    """Installed ovperf-collector release, so results say exactly what produced them."""
    try:
        import ovperf_collector
    except ImportError:
        return None
    return getattr(ovperf_collector, "__version__", None)


class OvPerfPlugin:
    def __init__(
        self,
        report_dir: Path,
        report_file: Path | None = None,
        *,
        gpu_enabled: bool = True,
        gpu_sample_interval: float = 0.1,
        measured_repo: str | None = None,
        measured_commit: str | None = None,
        history_dir: Path | None = None,
        ovlib_versions: Mapping[str, str] | None = None,
        ovphysx_sdk_selection: NativeOvphysxSelection | None = None,
        github_sources: Mapping[str, Any] | None = None,
    ) -> None:
        if not math.isfinite(gpu_sample_interval) or gpu_sample_interval < 0.001:
            raise ValueError("GPU sample interval must be finite and at least 0.001 seconds")
        self.report_dir = report_dir.resolve()
        target = Path(report_file) if report_file else self.report_dir / "ovperf-report.json"
        # Resolve the folder, not the file: a link at the report path is
        # replaced by the report, never followed to its target.
        self.report_file = target.parent.resolve() / target.name
        self.gpu_enabled = gpu_enabled
        self.gpu_sample_interval = gpu_sample_interval
        self.measured_repo = measured_repo
        self.measured_commit = measured_commit
        self.history_dir = history_dir.resolve() if history_dir else None
        self.ovlib_versions = dict(ovlib_versions) if ovlib_versions else None
        self.ovphysx_sdk_selection = ovphysx_sdk_selection
        self.github_sources = dict(github_sources) if github_sources else None
        self.results: list[dict[str, Any]] = []
        self.rootpath: Path | None = None
        # Artifact folder name -> the nodeid that owns it in this session.
        self._artifact_folders: dict[str, str] = {}
        self._git_metadata_cache: dict[tuple[str, str | None, str | None, str | None, str | None], GitMetadata] = {}

    def pytest_configure(self, config: pytest.Config) -> None:
        self.rootpath = Path(str(config.rootpath)).resolve()
        config.addinivalue_line(
            "markers",
            "perf: performance tests discovered and instrumented by ovperf",
        )

    def pytest_sessionstart(self) -> None:
        self.report_dir.mkdir(parents=True, exist_ok=True)

    def _artifact_folder(self, nodeid: str) -> str:
        """This test's artifact folder name, unique within the session.

        The readable ``safe_name`` of the nodeid is kept when no other test in
        the session has it and it fits a file name. Otherwise ids such as
        ``t[a/b]`` and ``t[a_b]`` would share one folder and overwrite each
        other's files, so the name gets a short digest of the exact nodeid.
        Names are compared case-folded: on Windows ``t[Cube]`` and ``t[cube]``
        would share one folder too.
        """
        name = safe_name(nodeid)
        if self._artifact_folders.get(name.casefold(), nodeid) == nodeid and len(name) <= ARTIFACT_FOLDER_NAME_LIMIT:
            self._artifact_folders[name.casefold()] = nodeid
            return name
        digest = hashlib.sha256(nodeid.encode("utf-8")).hexdigest()[:16]
        name = f"{name[:ARTIFACT_FOLDER_NAME_LIMIT - len(digest) - 1]}-{digest}"
        self._artifact_folders[name.casefold()] = nodeid
        return name

    def pytest_runtest_setup(self, item: pytest.Item) -> None:
        artifact_dir = self.report_dir / "artifacts" / self._artifact_folder(item.nodeid)
        recorder = PerfRecorder(item.nodeid, artifact_dir, self.report_dir)
        recorder.record_tool_version("ovperf-collector", _collector_release())
        item._ovperf_recorder = recorder  # type: ignore[attr-defined]
        item._ovperf_wall_start = time.perf_counter()  # type: ignore[attr-defined]
        collector_run, reason = self._start_collector(item.name)
        item._ovperf_collector = collector_run  # type: ignore[attr-defined]
        item._ovperf_backend = (  # type: ignore[attr-defined]
            _collector.BACKEND_COLLECTOR if collector_run else _collector.BACKEND_UNAVAILABLE
        )
        item._ovperf_backend_reason = reason  # type: ignore[attr-defined]
        # Keep the fixture usable when native measurements are unavailable;
        # its windows then report unavailable observations.
        item._ovperf_memory_tracker = (  # type: ignore[attr-defined]
            collector_run.windows if collector_run else _collector.CollectorWindows()
        )
        item._ovperf_phase_reports = []  # type: ignore[attr-defined]
        item._ovperf_finished = False  # type: ignore[attr-defined]
        _emit_worker_test_event("started", item.nodeid, name=item.name)

    @pytest.fixture
    def perf_recorder(self, request: pytest.FixtureRequest) -> PerfRecorder:
        recorder = getattr(request.node, "_ovperf_recorder", None)
        if recorder is None:
            raise RuntimeError("ovperf recorder is not available for this test")
        return recorder

    @pytest.fixture
    def memory_tracker(
        self, request: pytest.FixtureRequest
    ) -> _collector.CollectorWindows:
        """Expose named RSS/GPU memory measurement windows to performance tests.

        ``start_window`` /
        ``stop_window`` / ``window``, publishing
        ``process.memory.rss.window.<name>.*`` and ``gpu.memory.used.window.<name>.*``.
        """
        tracker = getattr(request.node, "_ovperf_memory_tracker", None)
        if tracker is None:
            raise RuntimeError("ovperf memory tracker is not available for this test")
        return tracker

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item: pytest.Item, call: pytest.CallInfo[None]):
        outcome = yield
        report = outcome.get_result()
        reports = getattr(item, "_ovperf_phase_reports", None)
        if reports is None:
            # This plugin's setup did not run: an earlier setup hook (a skipif
            # mark, a conftest) skipped or failed the test first. Keep the
            # phase reports anyway so the outcome and its reason are recorded.
            reports = []
            item._ovperf_phase_reports = reports  # type: ignore[attr-defined]
        reports.append(report)
        if report.when == "teardown":
            self._finish_item(item)

    def pytest_sessionfinish(self, exitstatus: int) -> None:
        self._write_report(exitstatus)

    def pytest_terminal_summary(self, terminalreporter: pytest.TerminalReporter) -> None:
        terminalreporter.write_sep("-", f"ovperf report: {self.report_file}")

    def _start_collector(self, test_name: str) -> tuple[_CollectorRun | None, str | None]:
        """Acquire initialization and collection for one test.

        Native edge utilities remain independent of automatic metric selection:
        process CPU ticks preserve self-plus-waited-child accounting, and raw
        system CPU ticks preserve the established interval arithmetic.
        Their edges still enclose native initialization and sampler startup.
        """
        reason = _collector.unavailable_reason()
        if reason is not None:
            return None, reason
        initialized = False
        collecting = False
        test_session = 0
        try:
            import ovperf_collector as ovpc

            cpu_start = ovpc.read_cpu_seconds()
            system_cpu_start = _collector.read_system_cpu()
            started_at = time.perf_counter()
            rc = ovpc.init(
                component="ovperf",
                sample_hz=10.0,
                gpu=self.gpu_enabled,
                # Benchmark RSS includes descendants; standard GPU busy is
                # NVML duty cycle, not GPM SM utilization. These are runner
                # policy even when the collector's own defaults change.
                gpm=False,
                metrics={
                    "gpu.*": {"hz": 1.0 / self.gpu_sample_interval},
                    "gpu.clock_events.*": {"hz": min(2.0, 1.0 / self.gpu_sample_interval)},
                    "gpu.temperature_c": {"hz": min(2.0, 1.0 / self.gpu_sample_interval)},
                    "gpu.memory.temperature_c": {"hz": min(2.0, 1.0 / self.gpu_sample_interval)},
                    "process.tree.rss_bytes": True,
                    "gpu.nvml_utilization_ratio": True,
                    "gpu.nvml_memory_utilization_ratio": True,
                },
                max_samples=200_000,
            )
            if rc not in (ovpc.OK, ovpc.API_ERROR_ALREADY_RUNNING):
                detail = ovpc.get_last_error() or f"status {rc}"
                return None, f"ovperf_collector.init failed: {detail}"
            initialized = True
            if rc == ovpc.API_ERROR_ALREADY_RUNNING:
                # init acquired a reference, but an owner's immutable selection
                # remains authoritative. Inspect without new acquisition work.
                self._require_existing_collector_metrics(ovpc)
            rc = ovpc.start_collection()
            if rc not in (ovpc.OK, ovpc.API_ERROR_ALREADY_RUNNING):
                raise RuntimeError(
                    "ovperf_collector.start_collection failed: "
                    + (ovpc.get_last_error() or f"status {rc}")
                )
            collecting = True
            test_session = int(ovpc.session_begin(test_name) or 0)
            if not test_session:
                raise RuntimeError(
                    "ovperf_collector.session_begin failed: "
                    "no session handle returned"
                )
            return (
                _CollectorRun(
                    ovpc=ovpc,
                    session=test_session,
                    cpu_start=cpu_start,
                    system_cpu_start=system_cpu_start,
                    started_at=started_at,
                    windows=_collector.CollectorWindows(ovpc),
                ),
                None,
            )
        except Exception as exc:  # pragma: no cover - defensive
            if initialized:
                self._release_collector(ovpc, test_session, collecting)
            return None, f"ovperf_collector failed to start: {exc.__class__.__name__}: {exc}"

    def _require_existing_collector_metrics(self, ovpc: Any) -> None:
        selection = ovpc.snapshot(mode="latest").get("selection", {})
        required = ["process.tree.rss_bytes"]
        if self.gpu_enabled:
            required.extend(("gpu.nvml_utilization_ratio", "gpu.nvml_memory_utilization_ratio"))
        missing = [name for name in required if not selection.get(name, {}).get("enabled")]
        if missing:
            raise RuntimeError(
                "existing collector configuration disables required metrics: "
                + ", ".join(missing)
            )

    @staticmethod
    def _release_collector(ovpc: Any, session: int, collecting: bool) -> None:
        if session:
            try:
                ovpc.session_end(session)
            except Exception:  # pragma: no cover - defensive
                pass
        if collecting:
            try:
                ovpc.stop_collection()
            except Exception:  # pragma: no cover - defensive
                pass
        try:
            ovpc.shutdown()
        except Exception:  # pragma: no cover - defensive
            pass

    def _stop_collector(self, item: pytest.Item) -> list[PerfMetric]:
        run: _CollectorRun | None = getattr(item, "_ovperf_collector", None)
        if run is None:
            windows = getattr(item, "_ovperf_memory_tracker", None)
            if windows is None:
                return []  # This plugin did not set up the item.
            closed = windows.close()
            started_at = getattr(item, "_ovperf_wall_start", None)
            return _collector.metrics_from_summary(
                {}, gpu_enabled=self.gpu_enabled, windows=closed,
                wall_time=max(time.perf_counter() - started_at, 0.0) if started_at is not None else None,
            )
        session_ended = False
        collection_stopped = False
        try:
            try:
                windows = run.windows.close()
                cpu_end = run.ovpc.read_cpu_seconds()
                system_cpu_end = _collector.read_system_cpu()
                wall_time = max(time.perf_counter() - run.started_at, 0.0)
            finally:
                # Close the sampled window at the same teardown edge used by
                # the CPU and wall-clock metrics, even if an edge read fails.
                run.ovpc.session_end(run.session)
                session_ended = True
            collection_stopped = True
            rc = run.ovpc.stop_collection()
            if rc != run.ovpc.OK:
                raise RuntimeError(
                    "ovperf_collector.stop_collection failed: "
                    + (run.ovpc.get_last_error() or f"status {rc}")
                )
            summary = run.ovpc.summary(run.session)
            hardware = run.ovpc.hardware_info()
            self._record_collector_artifacts(
                item, run, summary=summary, hardware=hardware, windows=windows,
                cpu_start=run.cpu_start, cpu_end=cpu_end, wall_time=wall_time,
            )
            return _collector.metrics_from_summary(
                summary,
                hardware,
                gpu_enabled=self.gpu_enabled,
                wall_time=wall_time,
                cpu_start=run.cpu_start,
                cpu_end=cpu_end,
                system_cpu_start=run.system_cpu_start,
                system_cpu_end=system_cpu_end,
                windows=windows,
            )
        except Exception as exc:  # pragma: no cover - defensive
            item._ovperf_backend = _collector.BACKEND_UNAVAILABLE  # type: ignore[attr-defined]
            # Where, not only what: a failure here is otherwise undiagnosable
            # from the report alone.
            frames = traceback.extract_tb(exc.__traceback__)
            where = f" at {frames[-1].filename.rsplit('/', 1)[-1]}:{frames[-1].lineno} in {frames[-1].name}" if frames else ""
            item._ovperf_backend_reason = (  # type: ignore[attr-defined]
                f"ovperf_collector failed at teardown: {exc.__class__.__name__}: {exc}{where}"
            )
            return _collector.metrics_from_summary({}, gpu_enabled=self.gpu_enabled)
        finally:
            self._release_collector(
                run.ovpc, 0 if session_ended else run.session, not collection_stopped,
            )

    @staticmethod
    def _record_collector_artifacts(
        item: pytest.Item, run: _CollectorRun, *, summary: dict, hardware: dict,
        windows: list, cpu_start: dict, cpu_end: dict, wall_time: float,
    ) -> None:
        """Keep what the standard metrics were computed from.

        The summary is a few kilobytes and answers "why does this row say
        that": which series existed, their statistics, the window summaries.
        The collector's document for the test session, with sampled series,
        only on request. Never fails the test: the artifact is a convenience,
        the metrics are the product.
        """
        recorder = getattr(item, "_ovperf_recorder", None)
        if recorder is None:
            return
        try:
            document = {
                "schema": "ovperf.collector_summary.v1",
                "wall_time": wall_time,
                "cpu_start": cpu_start,
                "cpu_end": cpu_end,
                "hardware": hardware,
                "summary": summary,
                "windows": {w.name: {"rss": w.rss_enabled, "gpu": w.gpu_enabled,
                                     "summary": w.summary} for w in windows},
            }
            recorder.record_artifact(
                "collector-summary",
                content=json.dumps(document, indent=1, sort_keys=True),
                filename="collector-summary.json",
                mime_type="application/json",
                description="ovperf-collector summary the host metrics were computed from.",
            )
            if env_flag(os.environ.get(COLLECTOR_RUN_ARTIFACT_ENV)):
                path = recorder.artifact_dir / "collector-run.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                if run.ovpc.export(str(path), run.session) == run.ovpc.OK and path.exists():
                    recorder.record_artifact(
                        "collector-run", path=path, mime_type="application/json",
                        description="ovperf-collector run requested for the test session.",
                    )
        except Exception:  # pragma: no cover - defensive
            pass

    @staticmethod
    def _backend_metrics(item: pytest.Item) -> list[PerfMetric]:
        """One row saying which sampler produced the standard metrics, and why
        when it is not the default. Absent for items the plugin did not set up."""
        backend = getattr(item, "_ovperf_backend", None)
        if backend is None:
            return []
        return [
            PerfMetric(
                name=_collector.BACKEND_METRIC,
                value=backend,
                source="ovperf",
                description=getattr(item, "_ovperf_backend_reason", None),
            )
        ]

    def _finish_item(self, item: pytest.Item) -> None:
        if getattr(item, "_ovperf_finished", False):
            return
        item._ovperf_finished = True  # type: ignore[attr-defined]

        collector_metrics = self._stop_collector(item)
        recorder = getattr(item, "_ovperf_recorder", None)
        reports = getattr(item, "_ovperf_phase_reports", [])

        phases = [
            {
                "when": report.when,
                "outcome": report.outcome,
                "duration": report.duration,
            }
            for report in reports
        ]
        outcome = _test_outcome(reports)
        tool_versions = (
            dict(recorder.tool_versions) if recorder and recorder.tool_versions else {}
        )
        total_duration = sum(report.duration for report in reports)
        measurement = measurement_version_for(getattr(item, "path", None))
        runner_measurement_version = runner_version()
        metrics = (
            [PerfMetric(name="execution_time_s", value=total_duration, unit="s", source="ovperf")]
            + (
                [PerfMetric(name="measurement.version", value=measurement.version, source="ovperf")]
                if measurement
                else []
            )
            + collector_metrics
            + self._backend_metrics(item)
            + (recorder.metrics if recorder else [])
            + _dependency_version_metrics(tool_versions)
        )
        if outcome == "skipped":
            self._add_skipped_parameter_metrics(item, metrics)
        result = {
            "nodeid": item.nodeid,
            "name": item.name,
            "outcome": outcome,
            "duration": total_duration,
            "phases": phases,
            "metrics": [metric.as_dict() for metric in metrics],
            "artifacts": [
                artifact.as_dict()
                for artifact in (recorder.artifacts if recorder else [])
            ],
        }
        failure_reason = _failure_reason(reports)
        if failure_reason is None and outcome == "skipped":
            # A skip carries its own reason (e.g. a scene cache that couldn't hold
            # the scene); surface it so the dashboard's "Failure Reason" column
            # explains why the test didn't run instead of showing nothing.
            failure_reason = _skip_reason(reports)
        if failure_reason is not None:
            result["failure_reason"] = failure_reason
        if getattr(recorder, "scene_optimizer_operators", []):
            result["scene_optimizer_operators"] = [
                dict(operator) for operator in recorder.scene_optimizer_operators
            ]
        if tool_versions:
            result["tool_versions"] = tool_versions
        result["measurement_runner_version"] = runner_measurement_version
        collector_measurement_version = collector_version()
        if collector_measurement_version is not None:
            result["measurement_collector_version"] = collector_measurement_version
        if measurement:
            # Per test, like tool_versions: a merged remote report keeps tests intact.
            result["measurement_library"] = measurement.library
            result["measurement_version"] = measurement.version
        # Per test, not per report. A remote run merges every worker's tests into one
        # report whose top level is a deepcopy of the FIRST worker's, so a report-level
        # field would quietly attribute worker 0's machine state to all of them. Tests
        # survive that merge intact, which is why measured_git is carried the same way.
        machine_setup = self._machine_setup()
        if machine_setup is not None:
            result["machine_setup"] = machine_setup
        self.results.append(self._with_test_git_metadata(result, recorder))
        _emit_worker_test_event("finished", item.nodeid, name=item.name, outcome=outcome)

    @staticmethod
    def _add_skipped_parameter_metrics(item: pytest.Item, metrics: list[PerfMetric]) -> None:
        metric_names = {metric.name for metric in metrics}
        params = getattr(getattr(item, "callspec", None), "params", {})
        for parameter_name, value in params.items():
            if not isinstance(value, str | int | float | bool) and value is not None:
                continue
            names = [f"pytest.param.{safe_name(parameter_name)}"]
            if parameter_name == "population_domain":
                names.append("ovstage.population.domain")
            for name in names:
                if name not in metric_names:
                    metrics.append(PerfMetric(name=name, value=value, source="pytest"))
                    metric_names.add(name)

    def _machine_setup(self) -> dict[str, Any] | None:
        """Read once per session: the box cannot change under us mid-run, and re-reading
        it for every test would be the same answer at the cost of one stat each time."""
        if not hasattr(self, "_machine_setup_cache"):
            self._machine_setup_cache = collect_machine_setup()
        return self._machine_setup_cache

    def _write_report(self, exitstatus: int) -> None:
        summary = Counter(result["outcome"] for result in self.results)
        run_git = resolve_measured_git_metadata(
            self.measured_repo,
            fallback_root=self.rootpath,
            commit_sha=self.measured_commit,
        )
        self._fill_missing_test_git_metadata(run_git)
        primary_git = _primary_git_metadata(run_git, self.results)
        payload = {
            "schema_version": 2,
            "created_at": utc_now_iso(),
            "executor_type": "local",
            "exitstatus": exitstatus,
            "rootpath": self.rootpath.as_posix() if self.rootpath else None,
            "ovperf_build": resolve_ovperf_build().as_dict(),
            "commit_sha": primary_git.commit_sha,
            "measured_git": primary_git.as_dict(),
            "measured_repositories": _unique_git_metadata(
                [
                    run_git,
                    *(
                        _dict_to_git_metadata(result.get("measured_git"))
                        for result in self.results
                    ),
                ]
            ),
            "hardware_fingerprint": collect_hardware_fingerprint(),
            "summary": {
                "total": len(self.results),
                "passed": summary.get("passed", 0),
                "failed": summary.get("failed", 0),
                "skipped": summary.get("skipped", 0),
            },
            "tests": self.results,
        }
        if self.ovlib_versions is not None:
            # Reports are shared and uploaded: no URL credentials in them.
            payload["ovlib_versions"] = redacted_ovlib_versions(self.ovlib_versions)
        if self.ovphysx_sdk_selection is not None:
            payload["ovphysx_sdk_selection"] = json.loads(self.ovphysx_sdk_selection.to_json())
        if self.github_sources:
            from .github_source import canonical_github_sources_json
            payload["github_sources"] = json.loads(canonical_github_sources_json(self.github_sources))
        history = history_report_path(self.history_dir, payload) if self.history_dir else None
        if history is not None:
            payload["history_path"] = history.as_posix()
        write_report_copies(self.report_file, payload, history)

    def _with_test_git_metadata(
        self,
        result: dict[str, Any],
        recorder: PerfRecorder | None,
    ) -> dict[str, Any]:
        if recorder is None or recorder.measured_repo is None:
            return result

        metadata = self._metadata_for(
            recorder.measured_repo,
            commit_sha=recorder.measured_commit_sha,
            branch=recorder.measured_branch,
            path=recorder.measured_path,
            source=recorder.measured_source,
        )
        result["commit_sha"] = metadata.commit_sha
        result["measured_git"] = metadata.as_dict()
        return result

    def _metadata_for(
        self,
        repo: str,
        *,
        commit_sha: str | None,
        branch: str | None,
        path: str | None,
        source: str | None,
    ) -> GitMetadata:
        cache_key = (repo, commit_sha, branch, path, source)
        if cache_key not in self._git_metadata_cache:
            self._git_metadata_cache[cache_key] = resolve_measured_git_metadata(
                repo,
                commit_sha=commit_sha,
                branch=branch,
                path=path,
                source=source,
            )
        return self._git_metadata_cache[cache_key]

    def _fill_missing_test_git_metadata(self, run_git: GitMetadata) -> None:
        git_dict = run_git.as_dict()
        for result in self.results:
            if "measured_git" not in result:
                result["measured_git"] = dict(git_dict)
            if "commit_sha" not in result:
                result["commit_sha"] = run_git.commit_sha


def _test_outcome(reports: list[pytest.TestReport]) -> str:
    if any(report.failed for report in reports):
        return "failed"
    if any(report.skipped for report in reports):
        return "skipped"
    if any(report.when == "call" and report.passed for report in reports):
        return "passed"
    # No passing call phase was recorded (e.g. the test was skipped before its
    # phase reports were captured). Never report the absence of a result as a
    # pass — that misleads reports and the dashboard into counting it as success.
    return "skipped"


def _failure_reason(reports: list[pytest.TestReport]) -> str | None:
    for report in reports:
        if not report.failed:
            continue
        # Prefer pytest's crash message (the actual exception) so we don't pick
        # up the func-args / source / locals lines that a long traceback prints
        # first (e.g. "request = <FixtureRequest for <Function ...>>").
        crash = getattr(getattr(report, "longrepr", None), "reprcrash", None)
        crash_message = getattr(crash, "message", None)
        if crash_message:
            reason = _reason_from_text(crash_message)
            if reason:
                return reason
        reason = _reason_from_text(_failure_report_text(report))
        if reason:
            return reason
    return None


def _skip_reason(reports: list[pytest.TestReport]) -> str | None:
    for report in reports:
        if not report.skipped:
            continue
        # pytest records a skip as a (path, lineno, "Skipped: <reason>") tuple;
        # fall back to the rendered longrepr text for any other shape.
        longrepr = getattr(report, "longrepr", None)
        if isinstance(longrepr, tuple) and len(longrepr) == 3:
            text = str(longrepr[2])
        else:
            text = _failure_report_text(report)
        reason = _reason_from_text(text)
        if reason:
            return reason
    return None


def _reason_from_text(text: str) -> str | None:
    lines = text.splitlines()
    # In a long traceback the real error lines are prefixed with "E   ";
    # prefer them over the func-args/source/locals lines that come first.
    for line in lines:
        if ANSI_ESCAPE_PATTERN.sub("", line).lstrip().startswith("E "):
            reason = _clean_failure_reason_line(line)
            if reason:
                return _shorten_failure_reason(reason)
    for line in lines:
        reason = _clean_failure_reason_line(line)
        if reason:
            return _shorten_failure_reason(reason)
    return None


def _failure_report_text(report: pytest.TestReport) -> str:
    try:
        text = report.longreprtext
    except Exception:
        text = ""
    if text:
        return text
    longrepr = getattr(report, "longrepr", None)
    return "" if longrepr is None else str(longrepr)


def _clean_failure_reason_line(line: str) -> str:
    text = ANSI_ESCAPE_PATTERN.sub("", line).strip()
    if not text:
        return ""
    if set(text) <= {"_", "-", "=", " "}:
        return ""
    if text.startswith("_") and text.endswith("_"):
        return ""
    if text == "Traceback (most recent call last):":
        return ""
    if text.startswith("File "):
        return ""
    for prefix in ("E   ", ">   ", "Failed: ", "AssertionError: ", "Skipped: "):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    return " ".join(text.split())


def _shorten_failure_reason(reason: str) -> str:
    if len(reason) <= FAILURE_REASON_MAX_LENGTH:
        return reason
    return reason[: FAILURE_REASON_MAX_LENGTH - 3].rstrip() + "..."


def _emit_worker_test_event(
    event: str,
    nodeid: str,
    *,
    name: str | None = None,
    outcome: str | None = None,
) -> None:
    worker = os.environ.get(WORKER_RUN_NAME_ENV)
    if not worker:
        return
    payload = {
        "event": event,
        "host": os.environ.get(WORKER_HOST_ENV) or worker,
        "nodeid": nodeid,
        "timestamp": utc_now_iso(),
        "transport": os.environ.get(WORKER_TRANSPORT_ENV) or "unknown",
        "worker": worker,
    }
    if name:
        payload["name"] = name
    if outcome:
        payload["outcome"] = outcome
    print(
        TEST_EVENT_PREFIX
        + json.dumps(payload, sort_keys=True, separators=(",", ":"))
        + TEST_EVENT_SUFFIX,
        flush=True,
    )
    if event == "started":
        # Marks the end of environment setup on a worker: the run is now
        # executing tests (remote executors read this marker).
        print("== ovperf phase: running_tests ==", flush=True)
