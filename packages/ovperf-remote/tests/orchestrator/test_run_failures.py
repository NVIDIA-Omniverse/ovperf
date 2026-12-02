# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("ovperf.remote", reason="these tests exercise ovperf-remote, which is not installed")

import ovperf.remote as remote  # noqa: E402
from ovperf.run_failures import (  # noqa: E402
    FAILED_TEST_REASON_MAX_LENGTH,
    FailedTest,
    collect_failed_tests,
    format_failed_test_lines,
    parse_job_stdout_failures,
)

NODE = "tests/perf/ovlibs/ovstage/test_ovstage_rendering.py::test_ovstage_rendering"
HEADER = "============================= test session starts =============================="


def _event(kind: str, scene: str, outcome: str | None = None) -> str:
    payload = {
        "event": kind,
        "name": f"test_ovstage_rendering[{scene}]",
        "nodeid": f"{NODE}[{scene}]",
        "worker": "w",
    }
    if outcome:
        payload["outcome"] = outcome
    return f"== ovperf test event: {json.dumps(payload, separators=(',', ':'))} =="


def test_setup_error_in_measured_pass_is_named_with_short_summary_reason() -> None:
    lines = [
        HEADER,
        f"{NODE}[Attic] " + _event("started", "Attic"),
        "ERROR" + _event("finished", "Attic", "failed"),
        "Timed out after 600s installing OV library set ['ovrtx~=0.5.0'].",
        f"ERROR {NODE}[Attic] - Failed: Timed out after 600s installing OV library set ['ovrtx~=0.5.0'].",
        "================= 18 deselected, 1 error in 676.00s ==================",
        HEADER,
        f"{NODE}[Attic] " + _event("started", "Attic"),
        "PASSED" + _event("finished", "Attic", "passed"),
    ]

    failures = parse_job_stdout_failures(lines, capture="nsys", run_name="w-2")

    assert failures == [
        FailedTest(
            name="test_ovstage_rendering[Attic]",
            nodeid=f"{NODE}[Attic]",
            pass_label="measured pass",
            reason="Timed out after 600s installing OV library set ['ovrtx~=0.5.0'].",
            run_name="w-2",
        )
    ]


def test_segfault_in_capture_pass_is_attributed_to_started_test() -> None:
    lines = [
        HEADER,
        _event("started", "RacerX"),
        "PASSED" + _event("finished", "RacerX", "passed"),
        HEADER,
        _event("started", "RacerX"),
        "Fatal Python error: Segmentation fault",
        "",
        "Current thread 0x00007f (most recent call first):",
    ]

    failures = parse_job_stdout_failures(
        lines, capture="nsys", run_name="w", exitstatus=139
    )

    assert len(failures) == 1
    assert failures[0].name == "test_ovstage_rendering[RacerX]"
    assert failures[0].pass_label == "nsys capture pass"
    assert failures[0].reason == (
        "Fatal Python error: Segmentation fault (no finished event)"
    )


def test_crash_marker_from_stderr_and_exit_fallback() -> None:
    lines = [HEADER, _event("started", "A"), HEADER, _event("started", "A")]

    failures = parse_job_stdout_failures(
        lines,
        capture="nsys",
        run_name="w",
        exitstatus=139,
        stderr_crash_markers=["Fatal Python error: Segmentation fault"],
    )

    assert [(f.pass_label, f.reason) for f in failures] == [
        ("measured pass", "Fatal Python error: Segmentation fault (no finished event)"),
        ("nsys capture pass", "started but never finished (remote ovperf exited with 139)"),
    ]


def test_repeated_start_without_session_header_starts_next_pass() -> None:
    lines = [
        _event("started", "A"),
        _event("finished", "A", "passed"),
        _event("started", "A"),
        _event("finished", "A", "failed"),
    ]

    failures = parse_job_stdout_failures(lines, capture=None, run_name="w")

    assert [(f.name, f.pass_label) for f in failures] == [
        ("test_ovstage_rendering[A]", "pass 2")
    ]


def test_collect_merges_report_reason_and_reports_testless_job_failure(
    tmp_path: Path,
) -> None:
    stdout = tmp_path / "remotes" / "w-1" / "_ovperf_remote" / "ssh-stdout.txt"
    stdout.parent.mkdir(parents=True)
    stdout.write_text(
        "\n".join(
            [
                HEADER,
                _event("started", "A"),
                _event("finished", "A", "failed"),
                HEADER,
                _event("started", "A"),
                "Fatal Python error: Segmentation fault",
            ]
        ),
        encoding="utf-8",
    )
    remote_results = [
        {
            "run_name": "w",
            "outcome": "failed",
            "_job_results": [
                {
                    "_artifact_run_name": "w-1",
                    "outcome": "failed",
                    "exitstatus": 1,
                    "stdout_path": "remotes/w-1/_ovperf_remote/ssh-stdout.txt",
                    "errors": ["remote ovperf exited with 1"],
                },
                {
                    "_artifact_run_name": "w-2",
                    "outcome": "failed",
                    "exitstatus": 255,
                    "stdout_path": None,
                    "errors": ["remote workspace sync exited with 255"],
                },
            ],
        }
    ]
    flattened = [
        {
            "nodeid": f"w::{NODE}[A]",
            "remote_nodeid": f"{NODE}[A]",
            "artifact_run_name": "w-1",
            "name": "test_ovstage_rendering[A]",
            "outcome": "failed",
            "failure_reason": "assert fps > 30",
        },
        {
            "nodeid": f"w::{NODE}[B]",
            "remote_nodeid": f"{NODE}[B]",
            "artifact_run_name": "w-3",
            "name": "test_ovstage_rendering[B]",
            "outcome": "failed",
            "failure_reason": None,
        },
        {"nodeid": "w::x", "outcome": "passed", "artifact_run_name": "w-1"},
    ]

    failures = collect_failed_tests(
        remote_results=remote_results,
        flattened_tests=flattened,
        report_dir=tmp_path,
        capture="nsys",
    )

    assert format_failed_test_lines(failures) == [
        "== ovperf failed: test_ovstage_rendering[A] (measured pass) -- assert fps > 30 ==",
        "== ovperf failed: test_ovstage_rendering[A] (nsys capture pass) -- "
        "Fatal Python error: Segmentation fault (no finished event) ==",
        "== ovperf failed: test_ovstage_rendering[B] (measured pass) ==",
        "== ovperf failed: worker w-2 (no test result) -- "
        "remote workspace sync exited with 255 ==",
    ]


def test_format_is_bounded() -> None:
    failures = [
        FailedTest(name=f"t{i}", nodeid=f"n{i}", pass_label="measured pass",
                   reason=None, run_name="w")
        for i in range(25)
    ]

    lines = format_failed_test_lines(failures, limit=3)

    assert lines[-1] == "== ovperf failed: ... and 22 more =="
    assert len(lines) == 4


def test_long_reason_is_truncated_to_one_line() -> None:
    reason = "boom\t" + "x" * 1000
    lines = [HEADER, _event("started", "A"), _event("finished", "A", "failed"),
             f"FAILED {NODE}[A] - {reason}"]

    (failure,) = parse_job_stdout_failures(lines, capture=None, run_name="w")

    assert failure.reason is not None
    assert failure.reason.startswith("boom x")
    assert len(failure.reason) <= FAILED_TEST_REASON_MAX_LENGTH


def test_run_summary_prints_failed_tests_after_unchanged_status_line(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    # Unique basename: the dummy executor imports it in-process, and other runner
    # tests also write a test_sample.py, which pytest would reject as a mismatch.
    test_file = tmp_path / "test_run_failures_sample.py"
    test_file.write_text(
        "def test_alpha():\n    pass\n\n\ndef test_beta():\n    pass\n",
        encoding="utf-8",
    )
    report_dir = tmp_path / "report"
    original = remote.DummyExecutor.run_job

    def run_job(self, job, *, config, report_dir, run_id):
        result = original(self, job, config=config, report_dir=report_dir, run_id=run_id)
        for test in result["remote_report"]["tests"]:
            if test["nodeid"].endswith("test_beta"):
                test["outcome"] = "failed"
                test["name"] = "test_beta"
                test["failure_reason"] = "AssertionError: beta broke"
        result["remote_report"]["summary"].update(passed=1, failed=1)
        result["remote_report"]["exitstatus"] = 1
        result.update(outcome="failed", exitstatus=1)
        return result

    monkeypatch.setattr(remote.DummyExecutor, "run_job", run_job)
    config = remote.RemoteRunConfig(
        hosts=(), report_dir=report_dir, executor_type="dummy", history_dir=None
    )

    exit_code = remote.run_remote_perf_tests(config, (str(test_file),))

    assert exit_code == 1
    out = capsys.readouterr().out.splitlines()
    status_index = out.index(
        "== ovperf run exit status 1 (passed=1, failed=1, skipped=0) =="
    )
    assert out[status_index + 1] == (
        "== ovperf failed: test_beta (measured pass) -- AssertionError: beta broke =="
    )
