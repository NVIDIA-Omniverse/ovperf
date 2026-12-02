# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavioral boundaries retained while reducing remote scheduler complexity."""

import json
import threading
import traceback
from types import SimpleNamespace

import pytest

from ovperf import remote
from ovperf.handoff_checkpoint import HandoffCommitted, HandoffOwnershipLost


def test_scheduler_transfers_committed_handoff_without_dispatch_or_archive_cleanup(tmp_path, monkeypatch):
    worker = remote.WorkerRun("host", "worker", "ssh")
    config = remote.RemoteRunConfig(hosts=("host",), report_dir=tmp_path)
    archive = tmp_path / "remotes/worker/_ovperf_remote/workspace.tar.gz"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"retained staging")
    committed = HandoffCommitted()
    started = []

    def run_job(job, **kwargs):
        started.extend(job.assigned_nodeids)
        raise committed

    monkeypatch.setattr(remote, "get_executor", lambda _: SimpleNamespace(run_job=run_job))
    monkeypatch.setattr(remote, "_REMOTE_DETACH_REQUESTED", threading.Event())
    monkeypatch.delenv("OVPERF_GTL_JOURNAL_PATH", raising=False)
    with pytest.raises(HandoffCommitted) as raised:
        remote._run_worker_jobs(
            (worker,),
            collected_tests=(remote.CollectedPytestTest("test_first"), remote.CollectedPytestTest("test_pending")),
            pytest_args=(), config=config, report_dir=tmp_path, run_id="run",
        )

    assert raised.value is committed
    assert started == ["test_first"]
    assert archive.read_bytes() == b"retained staging"


@pytest.mark.parametrize("assignment_index", [True, False, "1", 1.0, None])
def test_version_two_checkpoint_rejects_non_integer_assignment_index(tmp_path, assignment_index):
    state = tmp_path / "queue-state.json"
    state.write_text(json.dumps({"schema_version": 2, "run_id": "run", "collection": []}))
    attempts = tmp_path / "queue-state.d"
    attempts.mkdir()
    (attempts / "attempt-count").write_text(json.dumps({"attempt_count": 1}))
    (attempts / "worker.json").write_text(json.dumps({
        "artifact_run_name": "worker", "worker_run_name": "worker", "assignment_index": assignment_index,
    }))

    with pytest.raises(ValueError, match="invalid attempt$"):
        remote._load_gtl_queue_state(state)


@pytest.mark.parametrize("exception", [
    HandoffCommitted, HandoffOwnershipLost, RuntimeError, KeyboardInterrupt, SystemExit,
])
def test_scheduler_delivers_original_exception_and_frames_after_join(tmp_path, monkeypatch, exception):
    worker = remote.WorkerRun("host", "worker", "ssh")
    config = remote.RemoteRunConfig(hosts=("host",), report_dir=tmp_path)
    scheduler = remote._WorkerJobScheduler(
        (worker,), collected_tests=(), pytest_args=(), config=config,
        report_dir=tmp_path, run_id="run", checkpoint_health=None,
    )
    failure = exception()
    scheduler_thread = []

    def original_failure_site():
        scheduler_thread.append(threading.current_thread())
        raise failure

    # Enter the real scheduler thread and foreground join/delivery path, without SSH.
    monkeypatch.setattr(scheduler, "_prepare_queue", lambda: None)
    monkeypatch.setattr(scheduler, "_start_jobs", lambda: [])
    scheduler.running_ssh[("worker", 0)] = None
    monkeypatch.setattr(scheduler, "drain_ssh_scheduler", original_failure_site)
    with pytest.raises(exception) as raised:
        scheduler.run()

    assert raised.value is failure
    assert "original_failure_site" in [frame.name for frame in traceback.extract_tb(raised.value.__traceback__)]
    assert len(scheduler_thread) == 1
    assert scheduler_thread[0] is not threading.current_thread()
    assert not scheduler_thread[0].is_alive()
    assert scheduler.scheduler_errors == []
