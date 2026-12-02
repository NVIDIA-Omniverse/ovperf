# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import threading
import time
from pathlib import Path

import pytest

from ovperf import handoff_checkpoint as checkpoint


def gate_at(tmp_path, generation=1):
    (tmp_path / "writer.json").write_text(json.dumps({"generation": generation}))
    return checkpoint.HandoffGate(tmp_path, generation=generation)


def test_checkpoint_syncs_new_directory_entries_as_well_as_file(tmp_path, monkeypatch):
    import os
    flushed = []
    original = os.fsync
    def fsync(fd):
        flushed.append(Path(os.readlink(f"/proc/self/fd/{fd}")))
        original(fd)
    monkeypatch.setattr(os, "fsync", fsync)
    path = tmp_path / "runs/run-a/checkpoint.json"
    checkpoint._atomic_write_json(path, {"revision": 1})
    assert tmp_path in flushed  # makes creation of runs/ durable
    assert tmp_path / "runs" in flushed  # makes creation of run-a/ durable
    assert path.parent in flushed
    assert path.stat().st_mode & 0o777 == 0o600


def test_existing_unsafe_step_rejects_fence_without_changing_control(tmp_path):
    gate = gate_at(tmp_path)
    with gate.activity():
        with pytest.raises(BlockingIOError):
            gate.pause(operation_id="p1", revision=7)
    assert not (tmp_path / "handoff-control.json").exists()


def test_remote_wait_allows_fence_but_collection_needs_admission_again(tmp_path):
    gate = gate_at(tmp_path)
    with gate.activity():
        with gate.remote_wait():
            gate.pause(operation_id="p1", revision=7)
            gate.resume(operation_id="p1")
        with pytest.raises(BlockingIOError):
            gate.pause(operation_id="p2", revision=8)


def test_fence_prevents_attempt_admission_until_matching_abort(tmp_path):
    gate = gate_at(tmp_path)
    gate.pause(operation_id="p1", revision=7)
    attempted, launched = threading.Event(), threading.Event()
    errors = []
    def worker():
        try:
            attempted.set()
            with gate.activity():
                launched.set()
        except BaseException as exc:
            errors.append(exc)
    worker_thread = threading.Thread(target=worker)
    worker_thread.start()
    try:
        assert attempted.wait(1)
        assert not launched.wait(0.05)
        with pytest.raises(ValueError):
            gate.resume(operation_id="old")
        assert not launched.is_set()
    finally:
        try:
            gate.resume(operation_id="p1")
        finally:
            # Always release the test worker, including when the transition fails.
            try:
                request = gate.request()
                if request["phase"] != "aborted":
                    checkpoint._atomic_write_json(gate.control_path, {**request, "phase": "aborted"})
            finally:
                worker_thread.join(2)
    assert not worker_thread.is_alive()
    assert errors == []
    assert launched.is_set()


def test_stale_generation_cannot_start_or_checkpoint(tmp_path):
    old = gate_at(tmp_path)
    gate_at(tmp_path, generation=2)
    with pytest.raises(checkpoint.HandoffOwnershipLost):
        with old.activity():
            pytest.fail("stale child launched an attempt")
    with pytest.raises(checkpoint.HandoffOwnershipLost):
        old.acknowledge("run-a", {"booking": 123})


def test_ack_is_scoped_and_durable_before_commit(tmp_path):
    gate = gate_at(tmp_path)
    gate.pause(operation_id="p1", revision=7)
    ack = gate.acknowledge("run-a", {"booking": 123})
    assert ack["operation_id"] == "p1"
    assert ack["generation"] == 1
    assert ack["revision"] == 7
    path = tmp_path / "runs/run-a/handoff-checkpoint.json"
    assert json.loads(path.read_text()) == ack
    assert path.stat().st_mode & 0o777 == 0o600
    gate.commit(operation_id="p1")
    with pytest.raises(checkpoint.HandoffCommitted):
        with gate.activity():
            pytest.fail("committed source launched")
    with pytest.raises(ValueError):
        gate.resume(operation_id="p1")


def test_unreadable_control_never_looks_like_open_admission(tmp_path):
    gate = gate_at(tmp_path)
    (tmp_path / "handoff-control.json").write_text('{')
    with pytest.raises(OSError, match="handoff"):
        with gate.activity():
            pytest.fail("corrupt ownership opened admission")


def test_worker_setup_and_collection_participate_in_shared_fence(tmp_path, monkeypatch):
    from ovperf import remote
    from types import SimpleNamespace
    gate = gate_at(tmp_path)
    def execute(*args, **kwargs):
        with pytest.raises(BlockingIOError):
            gate.pause(operation_id="p1", revision=7)
        with gate.remote_wait():
            gate.pause(operation_id="p1", revision=7)
            gate.resume(operation_id="p1")
        return {"outcome": "passed", "remote_report": {"tests": [{"nodeid": "test_a"}]}}
    monkeypatch.setattr(remote, "get_executor", lambda _: SimpleNamespace(run_job=execute))
    job = remote.WorkerJob(remote.WorkerRun("host", "worker", "ssh"), ("test_a",), (), 1)
    config = remote.RemoteRunConfig(hosts=("host",), report_dir=tmp_path, handoff_gate=gate)
    assert remote._run_worker_job(job, config=config, report_dir=tmp_path, run_id="run-a")["outcome"] == "passed"


def test_committed_checkpoint_keeps_local_workspace_for_recovery(tmp_path, monkeypatch):
    from ovperf import remote
    from types import SimpleNamespace
    def execute(*args, **kwargs):
        raise checkpoint.HandoffCommitted()
    monkeypatch.setattr(remote, "get_executor", lambda _: SimpleNamespace(run_job=execute))
    archive = tmp_path / "remotes/worker/_ovperf_remote/workspace.tar.gz"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"retained")
    job = remote.WorkerJob(remote.WorkerRun("host", "worker", "ssh"), ("test_a",), (), 1)
    config = remote.RemoteRunConfig(hosts=("host",), report_dir=tmp_path)
    with pytest.raises(checkpoint.HandoffCommitted):
        remote._run_worker_job(job, config=config, report_dir=tmp_path, run_id="run-a")
    assert archive.read_bytes() == b"retained"


def test_committed_handoff_escapes_ssh_executor_and_preserves_staging(tmp_path, monkeypatch):
    from ovperf import remote

    gate = gate_at(tmp_path)
    executor = remote.SshExecutor()
    monkeypatch.setattr(remote, "get_executor", lambda _: executor)

    def remote_wait(**kwargs):
        # Replace only the remote I/O boundary. Re-entry raises the real signal
        # inside SshExecutor.run_job's generic exception handler.
        with gate.remote_wait():
            gate.pause(operation_id="p1", revision=7)
            gate.commit(operation_id="p1")
        pytest.fail("committed handoff resumed execution")

    monkeypatch.setattr(remote, "_run_remote_host", remote_wait)
    archive = tmp_path / "remotes/worker/_ovperf_remote/workspace.tar.gz"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"retained")
    job = remote.WorkerJob(remote.WorkerRun("host", "worker", "ssh"), ("test_a",), (), 1)
    config = remote.RemoteRunConfig(hosts=("host",), report_dir=tmp_path, handoff_gate=gate)
    recorded = []

    with pytest.raises(checkpoint.HandoffCommitted):
        remote._run_worker_job(job, config=config, report_dir=tmp_path, run_id="run-a",
                               record_result=lambda *args: recorded.append(args))

    assert gate.request()["phase"] == "committed"
    assert recorded == []
    assert archive.read_bytes() == b"retained"


def test_remote_coordinator_acknowledges_once_and_never_cancels_on_failure(tmp_path, monkeypatch):
    from ovperf import remote
    from types import SimpleNamespace
    gate = gate_at(tmp_path)
    gate.pause(operation_id="p1", revision=7)
    calls = []
    def snapshot(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("checkpoint disk unavailable")
        return {"schema_version": 1, "backend": "ssh", **{k: gate.request()[k] for k in ("operation_id", "generation", "revision")}, "booking": 42}
    monkeypatch.setattr(remote, "get_executor", lambda _: SimpleNamespace(checkpoint_handoff=snapshot))
    remote._initialize_gtl_queue_state(tmp_path / "runs/run-a/queue-state.json", "remote-run", [])
    config = remote.RemoteRunConfig(hosts=("host",), report_dir=tmp_path, handoff_gate=gate,
                                    handoff_run_id="run-a")
    remote._checkpoint_remote_handoff(config, ())
    assert not (tmp_path / "runs/run-a/handoff-checkpoint.json").exists()
    remote._checkpoint_remote_handoff(config, ())
    remote._checkpoint_remote_handoff(config, ())
    assert calls == [1, 1]
    gate.commit(operation_id="p1")
    with pytest.raises(checkpoint.HandoffCommitted):
        remote._checkpoint_remote_handoff(config, ())


def test_detached_poll_releases_local_gate_only_after_launch(tmp_path, monkeypatch):
    from ovperf import remote
    from types import SimpleNamespace
    gate = gate_at(tmp_path)
    config = remote.RemoteRunConfig(hosts=("host",), report_dir=tmp_path, handoff_gate=gate)
    def launch(command, **kwargs):
        with pytest.raises(BlockingIOError):
            gate.pause(operation_id="p1", revision=7)
        return remote.RemoteCommandResult(tuple(command), 0, 0, "", "")
    def poll(*args, **kwargs):
        gate.pause(operation_id="p1", revision=7)
        gate.resume(operation_id="p1")
        return SimpleNamespace(stdout=(remote._DETACHED_CTRL_MARKER + "status=0\nlogsize=0\nalive=0\n").encode())
    monkeypatch.setattr(remote, "_run_ssh_command", launch)
    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess", poll)
    with gate.activity():
        result = remote._run_detached_ssh_job(config, host="host", launch_command=("ssh", "host"),
                                            remote_report_dir="/report", timeout=10)
    assert result.returncode == 0


def test_live_queue_checkpoints_and_abort_resumes_without_replaying_attempt(tmp_path, monkeypatch):
    from ovperf import remote
    from types import SimpleNamespace
    gate = gate_at(tmp_path)
    started, finish, acknowledged = threading.Event(), threading.Event(), threading.Event()
    calls, results, errors = [], [], []
    def run_job(job, **kwargs):
        calls.append(job.assigned_nodeids[0])
        manifest = tmp_path / "remotes" / (job.artifact_run_name or job.worker.run_name) / "_ovperf_remote/remote-command.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({"detached": True, "run_started_at": 1000, "run_deadline": 9000,
            **{k: "/remote/" + k for k in ("remote_workdir", "remote_report_dir", "remote_temp_dir", "remote_uv_cache_dir")}}))
        with gate.remote_wait():
            started.set()
            assert finish.wait(5)
        return {"outcome": "passed", "exitstatus": 0, "remote_report": {"tests": [{"nodeid": job.assigned_nodeids[0]}]}}
    def save(*args, **kwargs):
        acknowledged.set()
        return {"schema_version": 1, "backend": "ssh", **{k: gate.request()[k] for k in ("operation_id", "generation", "revision")}, "booking": 42}
    monkeypatch.setattr(remote, "get_executor", lambda _: SimpleNamespace(run_job=run_job, checkpoint_handoff=save))
    monkeypatch.setattr(remote, "_merged_worker_results", lambda *a, **kw: [])
    config = remote.RemoteRunConfig(hosts=("host",), report_dir=tmp_path, handoff_gate=gate, handoff_run_id="run-a")
    workers = (remote.WorkerRun("host", "worker", "ssh"),)
    def run():
        try:
            results.append(remote._run_worker_jobs(workers, collected_tests=[remote.CollectedPytestTest("test_a"),
                remote.CollectedPytestTest("test_b")], pytest_args=(), config=config, report_dir=tmp_path, run_id="remote-run"))
        except BaseException as exc:
            errors.append(exc)
    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert started.wait(2)
        # The worker is waiting remotely, but its coordinator may still hold
        # admission while starting the scheduler or checkpointing the queue.
        deadline = time.monotonic() + 2
        while True:
            try:
                gate.pause(operation_id="p1", revision=7)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
        assert acknowledged.wait(1)
        finish.set()  # remote completion during the pause must not spend the next attempt
        assert calls == ["test_a"]
    finally:
        try:
            if gate.request() is not None:
                gate.resume(operation_id="p1")
        finally:
            try:
                request = gate.request()
                if request is not None and request["phase"] != "aborted":
                    checkpoint._atomic_write_json(gate.control_path, {**request, "phase": "aborted"})
            finally:
                finish.set()
                thread.join(3)
    assert not thread.is_alive()
    assert errors == []
    assert calls == ["test_a", "test_b"]
    assert results[0][1] == {"worker": ("test_a", "test_b")}


@pytest.mark.parametrize("lost_owner", [False, True])
def test_transfer_unwind_never_releases_live_resources(tmp_path, monkeypatch, lost_owner):
    from ovperf import remote
    from types import SimpleNamespace
    gate = gate_at(tmp_path)
    calls = []
    workers = (remote.WorkerRun("host", "worker", "ssh"),)
    executor = SimpleNamespace(acquire=lambda _: workers,
        release=lambda *a, **kw: calls.append("release"),
        detach=lambda *a, **kw: calls.append("detach"))
    monkeypatch.setattr(remote, "get_executor", lambda _: executor)
    monkeypatch.setattr(remote, "_collect_pytest_nodeids", lambda _: remote.PytestCollectionResult(
        tests=(remote.CollectedPytestTest("test_a"),), exitstatus=0, stdout="", stderr=""))
    monkeypatch.setattr(remote, "_resolve_run_git_metadata", lambda _: {})
    def transfer(*a, **kw):
        if lost_owner:
            raise checkpoint.HandoffOwnershipLost("new owner")
        with gate.remote_wait():
            gate.pause(operation_id="p1", revision=7)
            gate.commit(operation_id="p1")
        raise checkpoint.HandoffCommitted()
    monkeypatch.setattr(remote, "_run_worker_jobs", transfer)
    config = remote.RemoteRunConfig(hosts=("host",), report_dir=tmp_path, handoff_gate=gate, handoff_run_id="run-a")
    result = remote.run_remote_perf_tests(config, ())
    assert result != 0
    assert calls == ([] if lost_owner else ["detach"])


def test_checkpoint_copies_active_manifest_and_completed_queue_with_original_deadline(tmp_path):
    from ovperf import remote
    gate = gate_at(tmp_path)
    config = remote.RemoteRunConfig(hosts=("host",), report_dir=tmp_path / "report",
                                    handoff_gate=gate, handoff_run_id="run-a")
    path = tmp_path / "runs/run-a/queue-state.json"
    remote._initialize_gtl_queue_state(path, "remote-run", [{"nodeid": "test_a", "parallel": 1}])
    attempt = {"worker_run_name": "worker", "nodeid": "test_a", "assignment_index": 1,
               "artifact_run_name": "worker", "parallel_limit": 1, "isolate_remote_workdir": False, "state": "active"}
    remote._write_gtl_queue_attempt(path, attempt)
    remote._write_gtl_queue_state(path.parent / "queue-state.d/attempt-count", {"attempt_count": 1})
    manifest = config.report_dir / "remotes/worker/_ovperf_remote/remote-command.json"
    manifest.parent.mkdir(parents=True)
    payload = {"detached": True, "run_started_at": 1000.0, "run_deadline": 9000.0,
               **{key: "/original/" + key for key in
                  ("remote_workdir", "remote_report_dir", "remote_temp_dir", "remote_uv_cache_dir")}}
    manifest.write_text(json.dumps(payload))
    gate.pause(operation_id="p1", revision=7)
    evidence = remote._checkpoint_remote_execution(config, (remote.WorkerRun("host", "worker", "ssh"),))
    saved = json.loads((path.parent / "handoff-queue.json").read_text())
    assert saved["queue"]["attempts"] == [attempt]
    assert saved["manifests"]["worker"] == payload
    assert evidence["queue_sha256"].startswith("sha256:")
    assert (path.parent / "handoff-queue.json").stat().st_mode & 0o777 == 0o600
    payload.pop("run_deadline")
    manifest.write_text(json.dumps(payload))
    with pytest.raises(OSError):
        remote._checkpoint_remote_execution(config, (remote.WorkerRun("host", "worker", "ssh"),))


def test_windows_detached_run_uses_supervisor_and_poll_only_on_recovery(tmp_path, monkeypatch):
    from ovperf import remote
    gate = gate_at(tmp_path)
    calls = []
    config = remote.RemoteRunConfig(hosts=("host",), report_dir=tmp_path, remote_shell="powershell",
                                    executor_type="gtl", handoff_gate=gate)
    def operation(*args, **kwargs):
        calls.append(kwargs)
        if kwargs["phase"] == "handoff_launch":
            assert "Invoke-CimMethod" in kwargs["remote_script"]
            with pytest.raises(BlockingIOError):
                gate.pause(operation_id="p1", revision=7)
            output = "OVPERF_DETACHED_LAUNCHED"
        else:
            gate.pause(operation_id="p1", revision=7)
            gate.resume(operation_id="p1")
            output = remote.WINDOWS_PRIVATE_CLEANUP_MARKER + "\n" + remote._DETACHED_CTRL_MARKER + "status=0 logsize=0 alive=0\n"
        return remote.RemoteCommandResult(("ssh", "host"), 0, 0, output, "")
    monkeypatch.setattr(remote, "_run_powershell_operation", operation)
    with gate.activity():
        result = remote._run_detached_ssh_job(config, host="host", launch_command=(),
            remote_report_dir="C:/Users/test/AppData/Local/Temp/run-a", timeout=10,
            windows_script="exit 0", deadline=9000000000)
    assert result.returncode == 0
    assert result.remote_cleanup_confirmed
    assert remote.WINDOWS_PRIVATE_CLEANUP_MARKER in result.stderr
    assert [call["phase"] for call in calls] == ["handoff_launch", "handoff_poll"]
    calls.clear()
    with gate.activity():
        remote._run_detached_ssh_job(config, host="host", launch_command=(),
            remote_report_dir="C:/Users/test/AppData/Local/Temp/run-a", timeout=10, launch=False)
    assert [call["phase"] for call in calls] == ["handoff_poll"]


def test_direct_ssh_transfer_pins_identity_material_and_assignment_flags(tmp_path, monkeypatch):
    from ovperf import remote
    import dataclasses
    gate = gate_at(tmp_path)
    key, known = tmp_path / "identity", tmp_path / "known_hosts"
    key.write_bytes(b"private-key")
    key.chmod(0o600)
    known.write_bytes(b"host ssh-ed25519 host-key")
    config = remote.RemoteRunConfig(hosts=("user@host",), include_localhost=False, report_dir=tmp_path / "report",
        handoff_gate=gate, handoff_run_id="run-a", ssh_options=("-F", "/dev/null", "-i", str(key), "-o", "UserKnownHostsFile=" + str(known)))
    executor = remote.SshExecutor()
    workers = executor.acquire(config)
    remote._initialize_gtl_queue_state(tmp_path / "runs/run-a/queue-state.json", "remote-run", [])
    gate.pause(operation_id="p1", revision=7)
    evidence = executor.checkpoint_handoff(workers, config=config)
    gate.acknowledge("run-a", {"backend": evidence, **remote._checkpoint_remote_execution(config, workers)})
    gate.commit(operation_id="p1")
    executor.detach(workers, config=config)
    key.unlink()
    config = dataclasses.replace(config, handoff_recovery={"operation_id": "p1", "generation": 1, "revision": 7})
    replacement = remote.SshExecutor()
    assert replacement.acquire(config) == workers
    observed = []
    monkeypatch.setattr(remote, "_run_remote_host", lambda **kw: observed.append(kw) or {"outcome": "passed"})
    job = remote.WorkerJob(workers[0], ("test_a",), (), 2, reattach=True)
    replacement.run_job(job, config=config, report_dir=config.report_dir, run_id="remote-run")
    assert observed[0]["config"].reattach is True
    assert observed[0]["config"].detached_run is True
    options = observed[0]["config"].ssh_options
    copied_key = Path(options[options.index("-i") + 1])
    assert copied_key.read_bytes() == b"private-key"
    assert copied_key.stat().st_mode & 0o777 == 0o600
    cleanup = []
    monkeypatch.setattr(remote, "_cleanup_remote_tmp", lambda cfg, workers: cleanup.append(cfg))
    replacement.release(workers, config=config)
    assert cleanup[0].ssh_options == options
    checkpoint._atomic_write_json(gate.control_path, {**gate.request(), "phase": "aborted"})
    gate.pause(operation_id="p2", revision=8)
    repeated = replacement.checkpoint_handoff(workers, config=config)
    assert repeated["operation_id"] == "p2"
    assert repeated["files"]["ssh-key-0"] == evidence["files"]["ssh-key-0"]


def test_recovery_can_claim_original_work_but_cannot_admit_until_all_claims_are_ready(tmp_path):
    old = gate_at(tmp_path)
    old.pause(operation_id="p1", revision=7)
    old.commit(operation_id="p1")
    gate = gate_at(tmp_path, generation=2)
    gate.begin_recovery(operation_id="p1", revision=7, source_generation=1, cohort=["run-a", "run-b"])
    with pytest.raises(checkpoint.HandoffOwnershipLost):
        with old.activity():
            pytest.fail("old owner admitted work")
    with pytest.raises(ValueError):
        with gate.recovery_activity("foreign", operation_id="p1"):
            pytest.fail("foreign run acquired resources")
    with gate.recovery_activity("run-a", operation_id="p1"):
        gate.acknowledge_recovery("run-a", operation_id="p1")
    with pytest.raises(ValueError):
        gate.open_recovery(operation_id="p1")
    assert gate.request()["phase"] == "recovering"
    with gate.recovery_activity("run-b", operation_id="p1"):
        gate.acknowledge_recovery("run-b", operation_id="p1")
    gate.open_recovery(operation_id="p1")
    with gate.activity():
        assert gate.request()["phase"] == "aborted"


def test_remote_recovery_ack_precedes_new_attempt_and_backend_is_acquired_once(tmp_path, monkeypatch):
    from ovperf import remote
    from types import SimpleNamespace
    old = gate_at(tmp_path)
    old.pause(operation_id="p1", revision=7)
    old.commit(operation_id="p1")
    gate = gate_at(tmp_path, generation=2)
    gate.begin_recovery(operation_id="p1", revision=7, source_generation=1, cohort=["run-a"])
    acquired, ran = threading.Event(), threading.Event()
    calls, results, errors = [], [], []
    workers = (remote.WorkerRun("host", "worker", "ssh"),)
    def acquire(config):
        calls.append("acquire")
        acquired.set()
        return workers
    monkeypatch.setattr(remote, "get_executor", lambda _: SimpleNamespace(acquire=acquire, checkpoint_handoff=lambda: None))
    def run(config, pytest_args, *, acquired_workers=None):
        assert acquired_workers == workers
        ran.set()
        return 0
    monkeypatch.setattr(remote, "_run_admitted_remote_perf_tests", run)
    config = remote.RemoteRunConfig(hosts=("host",), report_dir=tmp_path / "report", handoff_gate=gate,
        handoff_run_id="run-a", handoff_recovery={"operation_id": "p1", "generation": 1, "revision": 7})
    def coordinator():
        try:
            results.append(remote._run_remote_perf_tests(config, ()))
        except BaseException as exc:
            errors.append(exc)
    thread = threading.Thread(target=coordinator)
    thread.start()
    try:
        assert acquired.wait(1)
        assert not ran.wait(0.05)
        assert gate.recovered("run-a") is not None
        gate.open_recovery(operation_id="p1")
    finally:
        try:
            value = gate.request()
            if value["phase"] == "recovering":
                checkpoint._atomic_write_json(gate.control_path, {**value, "phase": "aborted"})
        finally:
            thread.join(2)
    assert not thread.is_alive()
    assert errors == []
    assert calls == ["acquire"] and results == [0] and ran.is_set()


def test_checkpoint_transaction_cannot_mix_abort_and_new_operation_evidence(tmp_path, monkeypatch):
    from ovperf import remote
    from types import SimpleNamespace
    gate = gate_at(tmp_path)
    gate.pause(operation_id="p1", revision=7)
    config = remote.RemoteRunConfig(hosts=("host",), report_dir=tmp_path, handoff_gate=gate, handoff_run_id="run-a")
    remote._initialize_gtl_queue_state(tmp_path / "runs/run-a/queue-state.json", "remote-run", [])
    def snapshot(*args, **kwargs):
        captured = gate.request()
        try:
            gate.resume(operation_id="p1")
        except BlockingIOError:
            pass
        else:
            gate.pause(operation_id="p2", revision=8)
        return {"schema_version": 1, "backend": "ssh", **{k: captured[k] for k in ("operation_id", "generation", "revision")}}
    monkeypatch.setattr(remote, "get_executor", lambda _: SimpleNamespace(checkpoint_handoff=snapshot))
    remote._checkpoint_remote_handoff(config, ())
    assert gate.request()["operation_id"] == "p1"
    ack = json.loads((tmp_path / "runs/run-a/handoff-checkpoint.json").read_text())
    assert ack["operation_id"] == ack["evidence"]["backend"]["operation_id"] == "p1"


def test_corrupt_control_during_remote_wait_is_ownership_loss(tmp_path):
    gate = gate_at(tmp_path)
    with pytest.raises(checkpoint.HandoffOwnershipLost):
        with gate.activity():
            with gate.remote_wait():
                gate.control_path.write_text('{')
    with pytest.raises(checkpoint.HandoffOwnershipLost):
        with gate.activity():
            pytest.fail("corrupt authority admitted work")


def test_ack_cannot_bind_evidence_to_another_operation(tmp_path):
    gate = gate_at(tmp_path)
    gate.pause(operation_id="p1", revision=7)
    original = gate.request()
    gate.resume(operation_id="p1")
    gate.pause(operation_id="p2", revision=8)
    with pytest.raises(checkpoint.HandoffOwnershipLost):
        gate.acknowledge("run-a", {}, expected=original)
    assert not (tmp_path / "runs/run-a/handoff-checkpoint.json").exists()


def test_detached_poll_never_advances_past_delivered_log_bytes(tmp_path):
    import os
    import subprocess
    from ovperf import remote
    report = tmp_path / "report"
    supervisor = Path(remote._remote_detached_run_dir(str(report)))
    supervisor.mkdir(parents=True)
    log = supervisor / "log"
    log.write_bytes(b"first")
    tools = tmp_path / "bin"
    tools.mkdir()
    tail = tools / "tail"
    tail.write_text('#!/bin/sh\n/usr/bin/tail "$@"\nprintf later >> "$LOG_PATH"\n')
    tail.chmod(0o700)
    result = subprocess.run(["sh", "-c", remote._remote_detached_poll_script(str(report), 0)],
        env={**os.environ, "PATH": str(tools) + ":" + os.environ["PATH"], "LOG_PATH": str(log)},
        capture_output=True, check=True)
    body, _, control = result.stdout.rpartition(remote._DETACHED_CTRL_MARKER.encode())
    _, offset, _ = remote._parse_detached_ctrl(control)
    assert offset == len(body) == 5
    followup = subprocess.run(["sh", "-c", remote._remote_detached_poll_script(str(report), offset)],
        capture_output=True, check=True)
    assert followup.stdout.split(remote._DETACHED_CTRL_MARKER.encode())[0] == b"later"


@pytest.mark.parametrize("shell", [None, "powershell"])
@pytest.mark.parametrize("status,alive,deadline,accepted", [("NONE", 1, 9000000000, True),
    ("0", 0, 1, True), ("NONE", 0, 9000000000, False), ("NONE", 1, 1, False)])
def test_recovery_requires_original_remote_process_or_completion(tmp_path, monkeypatch, shell, status, alive, deadline, accepted):
    from types import SimpleNamespace
    from ovperf import remote
    config = remote.RemoteRunConfig(hosts=("original@host",), report_dir=tmp_path, remote_shell=shell)
    snapshot = {"queue": {"attempts": [{"state": "running", "worker_run_name": "w", "artifact_run_name": "w-1"}]},
        "manifests": {"w-1": {"remote_report_dir": "original/report", "run_deadline": deadline}}}
    calls = []
    def execute(*args, **kwargs):
        calls.append((args, kwargs))
        raw = remote._DETACHED_CTRL_MARKER + f"status={status} logsize=4 alive={alive}\n"
        return SimpleNamespace(stdout=raw if shell else raw.encode(), returncode=0)
    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess", execute)
    monkeypatch.setattr(remote, "_run_powershell_operation", execute)
    if accepted:
        remote._verify_handoff_workers(config, snapshot, {"w": "original@host"})
    else:
        with pytest.raises(OSError):
            remote._verify_handoff_workers(config, snapshot, {"w": "original@host"})
    assert len(calls) == 1
    assert "original/report" in str(calls)


def test_completed_assignment_is_recorded_inside_shared_fence(tmp_path, monkeypatch):
    from ovperf import remote
    from types import SimpleNamespace
    gate = gate_at(tmp_path)
    monkeypatch.setattr(remote, 'get_executor', lambda _: SimpleNamespace(run_job=lambda *a, **kw: {'outcome':'passed'}))
    job = remote.WorkerJob(remote.WorkerRun('host','worker','ssh'), ('test_a',), (), 1)
    config = remote.RemoteRunConfig(hosts=('host',), report_dir=tmp_path, handoff_gate=gate)
    called = []
    def record(name,index,result):
        with pytest.raises(BlockingIOError): gate.pause(operation_id='p1',revision=7)
        called.append(result['_artifact_run_name'])
    remote._run_worker_job(job,config=config,report_dir=tmp_path,run_id='run-a',record_result=record)
    assert called == ['worker']


def test_unportable_ssh_does_not_advertise_handoff(tmp_path):
    from ovperf import remote
    executor = remote.SshExecutor()
    config = remote.RemoteRunConfig(hosts=('host',),report_dir=tmp_path)
    workers = executor.acquire(config)
    assert not executor.handoff_supported(workers,config=config)


@pytest.mark.parametrize("stage", ["backend_acquisition", "recovery_acknowledgment"])
def test_recovery_failure_reports_safe_stage_and_preserves_claims(tmp_path, monkeypatch, capsys, stage):
    from ovperf import remote
    from types import SimpleNamespace
    old = gate_at(tmp_path)
    old.pause(operation_id="p1", revision=7)
    old.commit(operation_id="p1")
    gate = gate_at(tmp_path, generation=2)
    gate.begin_recovery(operation_id="p1", revision=7, source_generation=1, cohort=["run-a"])
    def fail(*args, **kwargs):
        raise PermissionError("private-token /private/key https://private.example/")
    workers = (remote.WorkerRun("host", "worker", "ssh"),)
    monkeypatch.setattr(remote, "get_executor", lambda _: SimpleNamespace(
        acquire=fail if stage == "backend_acquisition" else lambda _: workers,
        release=lambda *a, **kw: pytest.fail("released original claims")))
    if stage == "recovery_acknowledgment":
        monkeypatch.setattr(gate, "acknowledge_recovery", fail)
    config = remote.RemoteRunConfig(hosts=("host",), report_dir=tmp_path / "report", handoff_gate=gate,
        handoff_run_id="run-a", handoff_recovery={"operation_id": "p1", "generation": 1, "revision": 7})
    assert remote.run_remote_perf_tests(config, ()) == 75
    error = capsys.readouterr().err
    assert f"Handoff recovery stage={stage}\n" in error
    assert f"stage={stage} category=permission_denied" in error
    assert "private" not in error
    assert gate.request()["phase"] == "recovering"
    assert gate.recovered("run-a") is None


@pytest.mark.parametrize('shell', [None, 'powershell'])
def test_worker_verification_timeout_keeps_stage_and_safe_category(tmp_path, monkeypatch, capsys, shell):
    import subprocess
    from ovperf import remote
    config = remote.RemoteRunConfig(hosts=('private-host',), report_dir=tmp_path, remote_shell=shell)
    snapshot = {'queue': {'attempts': [{'state': 'running', 'artifact_run_name': 'a', 'worker_run_name': 'w'}]},
                'manifests': {'a': {'remote_report_dir': 'private/report'}}}
    def timeout(*a, **kw):
        assert capsys.readouterr().err == 'Handoff recovery stage=worker_verification\n'
        raise subprocess.TimeoutExpired('private-command', 10, stderr='private-token')
    monkeypatch.setattr(remote, '_run_tracked_ssh_subprocess', timeout)
    monkeypatch.setattr(remote, '_run_powershell_operation', timeout)
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        remote._verify_handoff_workers(config, snapshot, {'w': 'private-host'})
    assert checkpoint.failure_category(caught.value) == 'timeout'
    assert 'private' not in capsys.readouterr().err


def test_failure_category_unwraps_context_and_bounds_cyclic_causes():
    import subprocess
    cause = subprocess.TimeoutExpired('private command', 10, stderr='private stderr')
    outer = checkpoint.HandoffOwnershipLost('private wrapper')
    outer.__context__ = cause
    assert checkpoint.failure_category(outer) == 'timeout'
    cause.__cause__ = outer
    assert checkpoint.failure_category(outer) == 'timeout'
    # Explicit cause takes precedence over unrelated implicit context.
    outer.__cause__ = PermissionError('private permission')
    assert checkpoint.failure_category(outer) == 'permission_denied'
    deep = ValueError('private leaf')
    for _ in range(100):
        parent = checkpoint.HandoffOwnershipLost('private wrapper')
        parent.__cause__ = deep
        deep = parent
    assert checkpoint.failure_category(deep) == 'ownership_unverified'


def test_killed_recovery_child_leaves_checkpoint_stage_in_stderr(tmp_path):
    import subprocess
    import sys
    script = '''
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import time
from ovperf import remote
gate = SimpleNamespace(root=Path('private-root'), recovery_activity=lambda *a, **kw: nullcontext())
config = remote.RemoteRunConfig(hosts=('private-host',), report_dir=Path('private-report'),
    handoff_gate=gate, handoff_run_id='run-a', handoff_recovery={'operation_id':'p1'})
remote.get_executor = lambda _: SimpleNamespace(acquire=remote._read_handoff_recovery)
def blocked_read(*a, **kw):
    time.sleep(60)
Path.read_text = blocked_read
remote.run_remote_perf_tests(config, ())
'''
    log = tmp_path / 'stderr.log'
    with log.open('w') as stderr:
        child = subprocess.Popen([sys.executable, '-c', script], stdout=subprocess.DEVNULL, stderr=stderr)
        try:
            deadline = time.monotonic() + 5
            marker = 'Handoff recovery stage=checkpoint_read\n'
            while marker not in log.read_text() and child.poll() is None and time.monotonic() < deadline:
                time.sleep(.01)
            assert child.poll() is None
            assert marker in log.read_text()
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
    assert marker in log.read_text()
    assert 'private' not in log.read_text()
