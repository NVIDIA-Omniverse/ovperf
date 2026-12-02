# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Name the failed tests of a distributed run in the final run summary.

The aggregate ``== ovperf run exit status N (passed=, failed=, skipped=) ==``
line only counts measured-pass test outcomes from the collected reports. It does
not say which tests failed, and it cannot see failures that never produced a
report entry: a capture pass (e.g. nsys) failing after a clean measured pass,
or a pytest process killed mid-test (segfault, OOM kill, job deadline) before
the test emitted its ``finished`` event.

This module derives a short, bounded list of failed tests from two sources:

* each job's saved remote stdout, split into one segment per pytest session
  (the worker runs the measured pass first, then any capture pass, each as its
  own pytest invocation). A test that ``started`` but never ``finished`` in a
  session is attributed to that session's crash; a ``finished`` event with a
  ``failed`` outcome is a regular failure.
* the flattened measured-pass report tests, which carry the runner's
  ``failure_reason`` and cover jobs whose stdout is unavailable.

Jobs that failed without any attributable test (setup / transport errors) are
reported by their worker run name with the first recorded error.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

TEST_EVENT_PREFIX = "== ovperf test event: "
FAILED_TEST_LINE_LIMIT = 20
FAILED_TEST_REASON_MAX_LENGTH = 200
MEASURED_PASS_LABEL = "measured pass"

_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_SESSION_HEADER = re.compile(r"^=+ test session starts =+$")
_SHORT_SUMMARY = re.compile(r"^(FAILED|ERROR) (\S+)(?: - (.*))?$")
_CRASH_MARKERS = (
    re.compile(r"Fatal Python error: .+"),
    re.compile(r"Timed out after \d+(?:\.\d+)?s .+"),
    re.compile(r"Segmentation fault(?: \(core dumped\))?"),
    re.compile(r"Aborted \(core dumped\)"),
)
_MAX_STREAM_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class FailedTest:
    name: str
    nodeid: str
    pass_label: str
    reason: str | None
    run_name: str


def pass_label(index: int, capture: str | None) -> str:
    """Human label for the ``index``-th pytest session of one worker job."""
    if index <= 0:
        return MEASURED_PASS_LABEL
    if capture and capture != "off":
        return f"{capture} capture pass"
    return f"pass {index + 1}"


def _clean(line: str) -> str:
    return _ANSI_ESCAPE.sub("", line).rstrip("\r\n")


def _test_events(line: str) -> Iterable[dict[str, Any]]:
    decoder = json.JSONDecoder()
    start = line.find(TEST_EVENT_PREFIX)
    while start >= 0:
        payload_start = start + len(TEST_EVENT_PREFIX)
        try:
            event, end = decoder.raw_decode(line, payload_start)
        except json.JSONDecodeError:
            end = payload_start
        else:
            if isinstance(event, dict):
                yield event
        start = line.find(TEST_EVENT_PREFIX, end)


def _crash_marker(line: str) -> str | None:
    for pattern in _CRASH_MARKERS:
        match = pattern.search(line)
        if match:
            return match.group(0)
    return None


def _strip_reason_prefix(reason: str) -> str:
    for prefix in ("Failed: ", "AssertionError: "):
        if reason.startswith(prefix):
            return reason[len(prefix) :]
    return reason


def shorten_reason(reason: str | None) -> str | None:
    if not reason:
        return None
    text = " ".join(str(reason).split())
    if not text:
        return None
    if len(text) > FAILED_TEST_REASON_MAX_LENGTH:
        text = text[: FAILED_TEST_REASON_MAX_LENGTH - 3].rstrip() + "..."
    return text


@dataclass
class _Session:
    started: dict[str, str]
    finished: dict[str, str]
    summary_reasons: dict[str, str]
    crash: str | None = None


def _new_session() -> _Session:
    return _Session(started={}, finished={}, summary_reasons={})


def _record_event(sessions: list[_Session], current: _Session | None, event: Mapping[str, Any]) -> _Session | None:
    kind = event.get("event")
    nodeid = str(event.get("nodeid") or "")
    if not nodeid:
        return current
    if kind == "started":
        if current is None or nodeid in current.started:
            # Quiet output or the next pass re-running the same test starts a new segment.
            current = _new_session()
            sessions.append(current)
        current.started[nodeid] = str(event.get("name") or nodeid)
    elif kind == "finished" and current is not None:
        current.finished[nodeid] = str(event.get("outcome") or "finished")
    return current


def _stdout_sessions(lines: Iterable[str]) -> list[_Session]:
    sessions: list[_Session] = []
    for raw_line in lines:
        line = _clean(raw_line)
        stripped = line.strip()
        if _SESSION_HEADER.match(stripped):
            sessions.append(_new_session())
            continue
        current = sessions[-1] if sessions else None
        for event in _test_events(line):
            current = _record_event(sessions, current, event)
        if current is None:
            continue
        summary = _SHORT_SUMMARY.match(stripped)
        if summary and summary.group(3):
            current.summary_reasons.setdefault(
                summary.group(2), _strip_reason_prefix(summary.group(3))
            )
        if current.crash is None:
            current.crash = _crash_marker(line)
    return sessions


def _unfinished_reason(session: _Session, pending_stderr: list[str], exitstatus: int | None) -> str:
    reason = session.crash
    if reason is None and pending_stderr:
        reason = pending_stderr.pop(0)
    if reason is not None:
        return f"{reason} (no finished event)"
    reason = "started but never finished"
    if exitstatus:
        reason += f" (remote ovperf exited with {exitstatus})"
    return reason


def _session_failures(session: _Session, label: str, run_name: str,
                      pending_stderr: list[str], exitstatus: int | None) -> Iterable[FailedTest]:
    for nodeid, name in session.started.items():
        outcome = session.finished.get(nodeid)
        if outcome is None:
            reason = _unfinished_reason(session, pending_stderr, exitstatus)
        elif outcome in {"failed", "error"}:
            reason = session.summary_reasons.get(nodeid) or session.crash
        else:
            continue
        yield FailedTest(name=name, nodeid=nodeid, pass_label=label,
                         reason=shorten_reason(reason), run_name=run_name)


def parse_job_stdout_failures(
    lines: Iterable[str],
    *,
    capture: str | None,
    run_name: str,
    exitstatus: int | None = None,
    stderr_crash_markers: Sequence[str] = (),
) -> list[FailedTest]:
    """Failed tests found in one worker job's remote stdout.

    ``stderr_crash_markers`` are crash lines found in the job's stderr (Python's
    faulthandler writes ``Fatal Python error`` there); they are handed out in
    order to tests that started but never finished when the stdout segment has
    no marker of its own.
    """
    pending_stderr = list(stderr_crash_markers)
    return [
        failure
        for index, session in enumerate(_stdout_sessions(lines))
        for failure in _session_failures(session, pass_label(index, capture), run_name,
                                         pending_stderr, exitstatus)
    ]


def _read_lines(path: Path) -> list[str] | None:
    try:
        if not path.is_file() or path.stat().st_size > _MAX_STREAM_BYTES:
            return None
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None


def _resolve(report_dir: Path, value: Any) -> Path | None:
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else report_dir / path


def _job_results(result: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    jobs = result.get("_job_results")
    if isinstance(jobs, list) and jobs:
        return [job for job in jobs if isinstance(job, Mapping)]
    return [result]


def _job_run_name(job: Mapping[str, Any]) -> str:
    return str(job.get("_artifact_run_name") or job.get("run_name") or "unknown")


def _first_error(job: Mapping[str, Any]) -> str | None:
    errors = job.get("errors")
    if isinstance(errors, list):
        for error in errors:
            if error:
                return str(error)
    return None


def _stdout_job_failures(job: Mapping[str, Any], report_dir: Path, capture: str | None) -> list[FailedTest]:
    stdout = _resolve(report_dir, job.get("stdout_path"))
    lines = _read_lines(stdout) if stdout is not None else None
    if lines is None:
        return []
    stderr = _resolve(report_dir, job.get("stderr_path"))
    stderr_lines = _read_lines(stderr) if stderr is not None else None
    markers = [
        marker
        for marker in (_crash_marker(_clean(line)) for line in stderr_lines or ())
        if marker
    ]
    exitstatus = job.get("exitstatus")
    return parse_job_stdout_failures(
        lines, capture=capture, run_name=_job_run_name(job),
        exitstatus=exitstatus if isinstance(exitstatus, int) else None,
        stderr_crash_markers=markers,
    )


def _reported_failure(test: Mapping[str, Any]) -> FailedTest:
    nodeid = str(test.get("remote_nodeid") or test.get("nodeid") or "")
    run_name = str(test.get("artifact_run_name") or test.get("worker_run_name") or "unknown")
    name = str(test.get("name") or nodeid.rsplit("::", 1)[-1] or nodeid)
    return FailedTest(name=name, nodeid=nodeid, pass_label=MEASURED_PASS_LABEL,
                      reason=shorten_reason(test.get("failure_reason")), run_name=run_name)


def _add_failure(failures: list[FailedTest], index: dict[tuple[str, str, str], int],
                 failure: FailedTest) -> None:
    key = (failure.run_name, failure.nodeid, failure.pass_label)
    existing = index.get(key)
    if existing is None:
        index[key] = len(failures)
        failures.append(failure)
    elif failures[existing].reason is None and failure.reason:
        failures[existing] = failure


def _merge_report_failure(failures: list[FailedTest], index: dict[tuple[str, str, str], int],
                          failure: FailedTest) -> None:
    key = (failure.run_name, failure.nodeid, failure.pass_label)
    existing = index.get(key)
    if existing is not None:
        if failure.reason:
            failures[existing] = replace(failures[existing], reason=failure.reason)
        return
    _add_failure(failures, index, failure)


def collect_failed_tests(
    *,
    remote_results: Sequence[Mapping[str, Any]],
    flattened_tests: Sequence[Mapping[str, Any]],
    report_dir: Path,
    capture: str | None,
) -> list[FailedTest]:
    failures: list[FailedTest] = []
    index: dict[tuple[str, str, str], int] = {}
    jobs_with_failures: set[str] = set()
    failed_jobs: list[Mapping[str, Any]] = []
    jobs = [job for result in remote_results for job in _job_results(result)]
    for job in jobs:
        for failure in _stdout_job_failures(job, report_dir, capture):
            _add_failure(failures, index, failure)
            jobs_with_failures.add(failure.run_name)
        if str(job.get("outcome") or "failed") == "failed":
            failed_jobs.append(job)

    # Prefer the measured report's failure_reason; it also covers jobs without stdout.
    for test in flattened_tests:
        if str(test.get("outcome") or "failed") not in {"failed", "error"}:
            continue
        failure = _reported_failure(test)
        _merge_report_failure(failures, index, failure)
        jobs_with_failures.add(failure.run_name)

    for job in failed_jobs:
        run_name = _job_run_name(job)
        if run_name in jobs_with_failures:
            continue
        _add_failure(failures, index, FailedTest(
            name=f"worker {run_name}", nodeid="", pass_label="no test result",
            reason=shorten_reason(_first_error(job)), run_name=run_name,
        ))
    return failures


def format_failed_test_lines(
    failures: Sequence[FailedTest],
    *,
    limit: int = FAILED_TEST_LINE_LIMIT,
) -> list[str]:
    lines = []
    for failure in failures[:limit]:
        suffix = f" -- {failure.reason}" if failure.reason else ""
        lines.append(
            f"== ovperf failed: {failure.name} ({failure.pass_label}){suffix} =="
        )
    if len(failures) > limit:
        lines.append(f"== ovperf failed: ... and {len(failures) - limit} more ==")
    return lines
