# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A report left in a reused report folder never counts as this run's result."""

import json

from ovperf import remote

STALE = {"schema_version": 2, "exitstatus": 0, "summary": {"total": 1, "passed": 1, "failed": 0, "skipped": 0},
         "tests": [{"nodeid": "tests/test_old.py::test_old", "outcome": "passed"}]}


def test_collection_that_brings_no_report_does_not_read_an_old_one(tmp_path, monkeypatch, capsys):
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path)
    attempt = remote._RemoteHostAttempt(
        config=config, host="worker", run_name="worker", artifact_run_name=None, isolate_remote_workdir=False,
        run_id="run-2", report_dir=tmp_path, pytest_args=(), steps=None, deadline_handshake=False,
    )
    (attempt.local_host_dir / "ovperf-report.json").write_text(json.dumps(STALE), encoding="utf-8")
    attempt.is_windows = False
    attempt.remote_report_dir = "/r"
    attempt.run_result = remote.RemoteCommandResult(command=(), returncode=1, duration=0.0, stdout="", stderr="")
    monkeypatch.setattr(remote, "_collect_remote_report", lambda **kwargs: remote.RemoteCollectResult(
        command=("ssh",), returncode=0, stderr_path=None, archive_path=None))

    attempt._collect_report()

    assert attempt.remote_report is None
    assert attempt.report_error.startswith("No remote ovperf report found")


def test_local_worker_that_writes_no_report_does_not_read_an_old_one(tmp_path, monkeypatch):
    worker = remote.WorkerRun(host="localhost", run_name="local", transport="local")
    folder = tmp_path / "local" / "local"
    folder.mkdir(parents=True)
    (folder / "ovperf-report.json").write_text(json.dumps(STALE), encoding="utf-8")
    monkeypatch.setattr(remote.pytest, "main", lambda args, plugins: 4)
    config = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, measured_repo=None)

    result = remote._run_local_worker(config=config, worker=worker, report_dir=tmp_path, pytest_args=("tests",))

    assert result["remote_report"] is None
    assert result["outcome"] == "failed"
