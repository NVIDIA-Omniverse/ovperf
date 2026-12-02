# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import sys
import threading
import time
import uuid
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ovperf.multinode.coordination import (
    Deadlines, Docker, Host, Process, RunSession, Cancelled, CleanupUnconfirmed, DeadlineExceeded, PreflightFailure, RuntimeFailure, NodeAgent,
)
from ovperf.multinode.coordination import LocalTransport

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux supervisor contract")


def hosts():
    return (Host("local", LocalTransport()),)


def command(script="print('evidence')"):
    return Process((sys.executable, "-c", script))


@pytest.mark.parametrize("failure", ["controller-loss", "absolute-deadline", "lost-launch-ack"])
def test_shared_detached_launch_retains_node_cleanup(failure, monkeypatch):
    host = hosts()[0]
    agent = NodeAgent("local", host, uuid.uuid4().hex,
                      Deadlines(command_s=2, lease_s=1.2, run_s=2.5))
    if failure == "lost-launch-ack":
        execute = host.transport.run
        def lose_ack(argv, **kwargs):
            result = execute(argv, **kwargs)
            if argv[:2] == ["sh", "-c"]:
                assert result.returncode == 0
                raise RuntimeError("launch acknowledgement lost")
            return result
        monkeypatch.setattr(host.transport, "run", lose_ack)
    try:
        if failure == "lost-launch-ack":
            with pytest.raises(RuntimeError, match="acknowledgement lost"):
                agent.start([])
        else:
            agent.start([])
            agent.start_process("child", [sys.executable, "-c", "import time; time.sleep(30)"])
        assert agent.started
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            state = json.loads(agent.read("state.json", optional=True) or "{}")
            if state.get("cleanup_complete"):
                break
            if failure == "absolute-deadline":
                try:
                    agent.request({"operation": "heartbeat"})
                except RuntimeError:
                    pass  # The absolute deadline may close the socket between polls.
            time.sleep(.1)
        assert state.get("cleanup_complete") and not state["cleanup_errors"]
        assert state["reason"] == ("absolute_deadline" if failure == "absolute-deadline" else "controller_lease_expired")
        if failure != "lost-launch-ack":
            assert state["processes"]["child"]["returncode"] is not None
    finally:
        agent.stop()


def test_native_session_keeps_policy_and_partial_evidence_separate(tmp_path):
    session = RunSession(hosts(), tmp_path / "run")
    with session:
        session.start("local", "worker", command())
        assert session.wait_process("local", "worker", timeout=5) == 0
    assert session.result.execution == "completed"
    assert session.result.cleanup == "confirmed" and session.result.retry_safe
    assert (session.output / "local/worker.stdout.log").read_text() == "evidence\n"
    assert all(a["component"] == "worker" for a in session.result.artifacts if a["path"].endswith(".log"))
    assert json.loads((session.output / "attempt.json").read_text())["execution"] == "completed"


def test_clock_track_record_is_collected_with_the_evidence(tmp_path):
    session = RunSession(hosts(), tmp_path / "run")
    with session:
        agent = session.agents["local"]
        agent.request({"operation": "clock_track", "phase": "start", "peers": {}, "reference": "local", "period_s": 600})
        stopped = agent.request({"operation": "clock_track", "phase": "stop"})
    record = json.loads((session.output / "local/artifacts/clock-track.json").read_text())
    assert record["samples"] == stopped["samples"] and len(record["samples"]) == 2


def test_evidence_transfer_compresses_logs_without_changing_content(tmp_path):
    from pathlib import Path

    class ObservedTransport(LocalTransport):
        def download(self, remote, local, **kwargs):
            archive = Path(remote)
            assert archive.name == "evidence.tar.gz"
            assert archive.read_bytes()[:2] == b"\x1f\x8b"
            assert archive.stat().st_size < 100_000
            return super().download(remote, local, **kwargs)

    session = RunSession((Host("local", ObservedTransport()),), tmp_path / "run")
    line = "repeated renderer evidence\n"
    with session:
        session.start("local", "renderer", command(f"import sys; sys.stdout.write({line!r} * 100_000)"))
        session.wait_process("local", "renderer", timeout=5)
    assert session.result.execution == "completed" and session.result.retry_safe
    assert (session.output / "local/renderer.stdout.log").read_text() == line * 100_000
    assert not (session.output / "local/evidence.tar.gz").exists()


@pytest.mark.parametrize("count", [2, 4, 17])
def test_arbitrary_cooperating_processes_use_one_lifecycle(tmp_path, count):
    session = RunSession(hosts(), tmp_path / "run")
    with session:
        producer = "from pathlib import Path; Path('input.json').write_text('21')"
        session.start("local", "producer", command(producer))
        assert session.wait_file("local", "input.json", 5, process="producer") == 21
        for index in range(count - 1):
            session.start("local", f"consumer-{index}", command(
                "import json; from pathlib import Path; print(json.loads(Path('input.json').read_text()) * 2)"))
        for host, name in sorted(session.processes):
            session.wait_process(host, name, 5)
    assert session.result.execution == "completed" and session.result.retry_safe
    ledger = session.result.cleanup_ledgers["local"]["processes"]
    assert len(ledger) == count and all(p["returncode"] == 0 for p in ledger.values())
    for index in range(count - 1):
        assert (session.output / f"local/consumer-{index}.stdout.log").read_text() == "42\n"


def test_invalid_or_closed_launch_does_not_start_processes(tmp_path):
    session = RunSession(hosts(), tmp_path / "run")
    with pytest.raises(RuntimeFailure, match="Acquire"):
        session.start("local", "worker", command())
    with session:
        with pytest.raises(ValueError, match="Unknown host"):
            session.start("missing", "worker", command())
        with pytest.raises(ValueError, match="Identifiers"):
            session.start("local", "../invalid", command())
    with pytest.raises(RuntimeFailure, match="Acquire"):
        session.start("local", "worker", command())
    assert not session.processes


def test_missing_native_tool_preserves_already_started_process_evidence(tmp_path):
    session = RunSession(hosts(), tmp_path / "run")
    with pytest.raises(PreflightFailure, match="executable unavailable"):
        with session:
            session.start("local", "worker", command("print('partial', flush=True); import time; time.sleep(60)"))
            session.wait(lambda: session.agents["local"].read("worker.stdout.log", timeout=session.remaining()).strip(), timeout=5)
            session.start("local", "missing", Process(("ovperf-deliberately-unavailable-executable",)))
    assert session.result.retry_safe
    assert session.result.cleanup_ledgers["local"]["processes"]["worker"]["returncode"] is not None
    assert (session.output / "local/worker.stdout.log").read_text() == "partial\n"


@pytest.mark.parametrize("missing", ["docker", "image"])
def test_unprepared_docker_launch_fails_before_start(tmp_path, monkeypatch, missing):
    session = RunSession(hosts(), tmp_path / "run")
    calls = []
    def unavailable(*args):
        raise PreflightFailure(f"missing {missing}")
    with pytest.raises(PreflightFailure, match=f"missing {missing}"):
        with session:
            prepared = session.prepared["local"]
            monkeypatch.setattr(prepared, "docker", lambda: {})
            monkeypatch.setattr(prepared, missing, unavailable)
            monkeypatch.setattr(session.agents["local"], "start_process", lambda *args, **kw: calls.append(args))
            session.start("local", "worker", Docker("unavailable-image"))
    assert not calls and not session.processes and session.result.retry_safe


def test_nonzero_and_cleanup_failure_keep_primary_and_secondary_errors(tmp_path, monkeypatch):
    session = RunSession(hosts(), tmp_path / "run")
    original = NodeAgent.stop
    def failed_ack(agent):
        original(agent)
        raise RuntimeError("ack lost")
    monkeypatch.setattr(NodeAgent, "stop", failed_ack)
    with pytest.raises(RuntimeFailure, match="status 9"):
        with session:
            session.start("local", "worker", command("print('partial',flush=True); raise SystemExit(9)"))
            session.wait_process("local", "worker")
    assert not session.result.retry_safe
    assert session.result.cleanup == "unconfirmed"
    assert [e["phase"] for e in session.result.errors] == ["workload", "cleanup"]
    assert (session.output / "local/worker.stdout.log").read_text() == "partial\n"


def test_cancel_stops_owned_process(tmp_path):
    cancelled = threading.Event()
    session = RunSession(hosts(), tmp_path / "run", cancellation=cancelled)
    with pytest.raises(Cancelled):
        with session:
            session.start("local", "worker", command('import time; time.sleep(60)'))
            cancelled.set()
            session.wait_process("local", "worker")
    assert session.result.retry_safe
    assert session.result.cleanup_ledgers["local"]["processes"]["worker"]["returncode"] is not None


def test_alias_collision_detected_before_any_launch(tmp_path):
    session = RunSession((*hosts(), Host("alias", LocalTransport())), tmp_path / "run")
    with pytest.raises(PreflightFailure, match="same physical"):
        with session:
            pytest.fail("preflight should reject aliases")
    assert all(not a.started for a in session.agents.values())


def test_heartbeat_independent_of_blocking_workload_phase(tmp_path):
    session = RunSession(hosts(), tmp_path / "run", deadlines=Deadlines(command_s=.3, lease_s=.9, run_s=10))
    with session:
        session.start("local", "worker", command())
        time.sleep(1.8)
        session.wait_process("local", "worker")
    assert session.result.retry_safe


def test_wait_uses_absolute_deadline_even_if_predicate_finishes_late(tmp_path):
    clock = [100.0]
    session = RunSession(hosts(), tmp_path / "run", clock=lambda: clock[0])
    session._deadline = 110
    def slow_predicate():
        assert session.remaining() == 2
        clock[0] = 102.1
        return True
    with pytest.raises(DeadlineExceeded):
        session.wait(slow_predicate, timeout=2)
    assert session.remaining() == pytest.approx(7.9)
    clock[0] = 110
    with pytest.raises(DeadlineExceeded):
        session.check()


@pytest.mark.parametrize("change", [{"protocol_version": 999}, {"sha256": "wrong"}, {"capabilities": []}])
def test_bundle_mismatch_rejected(change):
    info = {"protocol_version": 1, "sha256": "expected", "capabilities": ["native-process", "leases", "heartbeat", "durable-cleanup"]}
    with pytest.raises(PreflightFailure):
        NodeAgent.verify_bundle({**info, **change}, "expected")


def test_a_work_root_another_user_could_change_stops_before_anything_is_staged(tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    session = RunSession((Host("local", LocalTransport(), work_root=str(shared)),), tmp_path / "run")
    agent = session.agents["local"]
    uploads = []
    monkeypatch.setattr(agent.transport, "upload", lambda *args, **kwargs: uploads.append(args))
    with pytest.raises(PreflightFailure, match="not private"):
        agent.start([])
    assert uploads == [] and not agent.started and list(shared.iterdir()) == []
    shared.chmod(0o700)


def test_the_default_work_root_is_the_node_users_own(tmp_path):
    session = RunSession(hosts(), tmp_path / "run")
    agent = session.agents["local"]
    assert Host("local", LocalTransport()).work_root == "/tmp/ovperf-{uid}"
    with pytest.raises(RuntimeError, match="resolved when its supervisor starts"):
        agent.root
    with session:
        assert agent.root.startswith(f"/tmp/ovperf-{os.getuid()}/")


@pytest.mark.parametrize("lost_ack", [False, True])
def test_heartbeat_waits_for_ready_without_losing_startup_ownership(tmp_path, monkeypatch, lost_ack):
    session = RunSession(hosts(), tmp_path / "run")
    agent = session.agents["local"]
    requests = []
    result = SimpleNamespace(returncode=0, stdout="{}", stderr="")
    monkeypatch.setattr(agent.transport, "upload", lambda *args, **kwargs: result)
    monkeypatch.setattr(agent, "verify_bundle", lambda *args: None)
    monkeypatch.setattr(agent, "request", lambda payload, **kwargs: requests.append(payload) or {})
    # Force a renewal tick in the exact interval between conservative ownership
    # registration and supervisor handshake, without depending on wall-clock sleep.
    monkeypatch.setattr(session, "_stop_heartbeat", Mock(wait=Mock(side_effect=[False, True])))
    def bootstrap(argv, **kwargs):
        if argv[1:4] == ["-I", "-", "prepare"]:
            return SimpleNamespace(returncode=0, stdout='{"work_root": "/tmp/ovperf-test"}', stderr="")
        if argv[:2] == ["sh", "-c"]:
            assert agent.started and not agent.heartbeat_ready
            session._heartbeat()
            assert requests == []
            if lost_ack:
                raise RuntimeError("launch acknowledgement lost")
        return result
    monkeypatch.setattr(agent, "command", bootstrap)
    if lost_ack:
        with pytest.raises(RuntimeError, match="acknowledgement lost"):
            agent.start([])
        assert agent.started and not agent.heartbeat_ready
    else:
        agent.start([])
        assert agent.started and agent.heartbeat_ready
        assert requests == [{"operation": "handshake"}, {"operation": "heartbeat"}]
    assert session._heartbeat_errors == []
    session.check()


def test_named_helpers_share_session_evidence_and_json_waits(tmp_path):
    session = RunSession(hosts(), tmp_path / "run")
    with session:
        script = "from pathlib import Path; Path('ready.json').write_text('null'); print('helper evidence')"
        session.start("local", "prepare", Process((sys.executable, "-c", script)))
        assert session.wait_file("local", "ready.json", 2, process="prepare") is None
        session.wait_process("local", "prepare", 2)
        with pytest.raises(ValueError, match="already launched"):
            session.start("local", "prepare", Process(("true",)))
        session.start("local", "worker", command())
        session.wait_process("local", "worker")
    assert session.result.retry_safe
    assert (session.output / "local/prepare.stdout.log").read_text() == "helper evidence\n"
    assert set(session.result.cleanup_ledgers["local"]["processes"]) == {"prepare", "worker"}


def test_docker_launch_preserves_image_workdir_and_declares_outputs(tmp_path, monkeypatch):
    session = RunSession(hosts(), tmp_path / "run")
    calls = []
    with session:
        agent = session.agents["local"]
        monkeypatch.setattr(agent, "start_process", lambda name, argv, **kw: calls.append((name, argv, kw)))
        monkeypatch.setattr(agent, "collect", lambda *args, **kwargs: ([], []))
        monkeypatch.setattr(session.prepared["local"], "docker", lambda: {})
        image_id = "sha256:" + "a" * 64
        monkeypatch.setattr(session.prepared["local"], "image", lambda ref: {"id": image_id})
        container = session.start("local", "renderer", Docker("prepared-image", ("--render",),
                                  options=("--entrypoint", "/app/renderer"), workspace=False, output="/results"))
        argv = calls[0][1]
        assert "--pull=never" in argv and "--workdir" not in argv
        assert argv[-2:] == [image_id, "--render"]
        assert "prepared-image" not in argv
        assert session.container_outputs[("local", "renderer")] == (container, "/results")
        assert calls[0][2]["timeout"] <= session.deadlines.command_s


def test_docker_launch_reuses_preflight_image_after_tag_changes(tmp_path, monkeypatch):
    session = RunSession(hosts(), tmp_path / "run")
    prepared, agent = session.prepared["local"], session.agents["local"]
    inspections, launches = [], []
    image_id = "sha256:" + "a" * 64
    def inspect(argv, **kwargs):
        inspections.append(argv)
        return SimpleNamespace(stdout=json.dumps({"id": image_id}))
    monkeypatch.setattr(prepared, "run", inspect)
    monkeypatch.setattr(prepared, "docker", lambda: {})
    assert prepared.image("prepared:latest")["id"] == image_id
    # Retagging now must not change the executable selected by preflight.
    monkeypatch.setattr(prepared, "run", lambda *args, **kwargs: pytest.fail("Unexpected image reinspection"))
    monkeypatch.setattr(agent, "started", True)
    monkeypatch.setattr(agent, "work_root", "/tmp/ovperf-test")  # As start() resolves it.
    monkeypatch.setattr(agent, "start_process", lambda name, argv, **kw: launches.append(argv))
    session.start("local", "tagged", Docker("prepared:latest"))
    session.start("local", "pinned", Docker(image_id))
    assert len(inspections) == 1
    assert all(argv[-1] == image_id for argv in launches)


@pytest.mark.parametrize("failure", [RuntimeError, Cancelled, KeyboardInterrupt, SystemExit])
def test_capture_and_collection_failures_preserve_primary_and_cleanup(tmp_path, failure):
    class CaptureSession(RunSession):
        def before_quiesce(self):
            raise failure("capture export failed")
        def collect(self):
            super().collect()
            raise failure("secondary collection failure")
    session = CaptureSession(hosts(), tmp_path / "run")
    expected = RuntimeFailure if issubclass(failure, Exception) else failure
    with pytest.raises(expected) as caught:
        with session:
            session.start("local", "worker", command("print('partial',flush=True); raise SystemExit(9)"))
            session.wait_process("local", "worker")
    primary = caught.value if issubclass(failure, Exception) else caught.value.__cause__
    assert isinstance(primary, RuntimeFailure) and "status 9" in str(primary)
    assert [e["phase"] for e in session.result.errors] == ["workload", "capture_export", "collection"]
    assert session.result.cleanup == "confirmed"
    assert (session.output / "local/worker.stdout.log").read_text() == "partial\n"


def test_long_commands_do_not_extend_heartbeat_request_budget(tmp_path, monkeypatch):
    session = RunSession(hosts(), tmp_path / "run", deadlines=Deadlines(command_s=5, lease_s=.9, run_s=10))
    with session:
        agent = session.agents["local"]
        request, budgets = agent.request, []
        def observe(payload, **kwargs):
            if payload["operation"] == "heartbeat":
                budgets.append(kwargs["timeout"])
            return request(payload, **kwargs)
        monkeypatch.setattr(agent, "request", observe)
        session.start("local", "worker", command())
        time.sleep(1.1)
        session.wait_process("local", "worker")
    assert budgets and all(budget <= .3 for budget in budgets)


def test_partial_acquisition_stops_every_started_node_and_heartbeat(tmp_path, monkeypatch):
    hosts = tuple(Host(alias, LocalTransport()) for alias in ("alpha", "beta"))
    session = RunSession(hosts, tmp_path / "run")
    # Exercise two independent supervisors locally; physical-alias rejection has
    # its own test. Simulate the second host losing its startup acknowledgement.
    monkeypatch.setattr(session, "preflight", lambda: session.result.hosts.update(
        {h.id: {"physical_identity": h.id} for h in hosts}))
    start = NodeAgent.start
    def fail_second_ack(agent, claims):
        start(agent, claims)
        agent.start_process("owned", [sys.executable, "-c", "import time; time.sleep(60)"])
        if agent.alias == "beta":
            raise RuntimeError("startup acknowledgement lost")
    monkeypatch.setattr(NodeAgent, "start", fail_second_ack)
    with pytest.raises(RuntimeError, match="acknowledgement lost"):
        with session:
            pytest.fail("Startup should fail")
    assert session.result.execution == "failed" and session.result.retry_safe
    assert set(session.result.cleanup_ledgers) == {"alpha", "beta"}
    assert all(state["processes"]["owned"]["returncode"] is not None
               for state in session.result.cleanup_ledgers.values())
    assert not session._heartbeat_thread.is_alive()
    assert session.close() is session.result


def test_heartbeat_failure_reaches_workload_and_preserves_cleanup(tmp_path, monkeypatch):
    session = RunSession(hosts(), tmp_path / "run", deadlines=Deadlines(command_s=.3, lease_s=.9, run_s=10))
    observed = threading.Event()
    with pytest.raises(RuntimeFailure, match="Ownership renewal failed"):
        with session:
            agent = session.agents["local"]
            request = agent.request
            def failed_heartbeat(payload, **kwargs):
                if payload["operation"] == "heartbeat":
                    observed.set()
                    raise RuntimeError("connection lost")
                return request(payload, **kwargs)
            monkeypatch.setattr(agent, "request", failed_heartbeat)
            session.start("local", "worker", command())
            assert observed.wait(2)
            session.wait(lambda: False, timeout=2)
    assert session.result.retry_safe
    assert not session._heartbeat_thread.is_alive()


def test_one_failed_renewal_is_retried_and_only_a_lapsing_lease_is_fatal(tmp_path):
    session = RunSession(hosts(), tmp_path / "run", deadlines=Deadlines(lease_s=30))
    outcomes = iter([RuntimeError("ssh: connection reset"), {}, RuntimeError("ssh: timed out")])
    def request(payload, **kwargs):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    agent = SimpleNamespace(alias="local", heartbeat_ready=True, renewed_at=time.monotonic(), request=request)
    session._renew(agent, 10)  # One SSH hiccup: two more renewals still fit in the lease.
    assert session._heartbeat_errors == []
    session._renew(agent, 10)
    assert time.monotonic() - agent.renewed_at < 1
    agent.renewed_at -= 20  # The lease would lapse before the next attempt.
    session._renew(agent, 10)
    assert "no renewal for 20" in session._heartbeat_errors[0] and "timed out" in session._heartbeat_errors[0]
    failures = session.result.hosts["local"]["renewal_failures"]
    assert [f["error"] for f in failures] == ["ssh: connection reset", "ssh: timed out"]


def identities(session, rows):
    """Stub each host's identity probe: [machine-id, boot id, UTS namespace]."""
    for alias, row in rows.items():
        session.agents[alias].command = lambda *args, row=row, **kwargs: SimpleNamespace(stdout=json.dumps(row))


def test_pods_sharing_a_kernel_are_distinct_hosts(tmp_path):
    session = RunSession(tuple(Host(alias, LocalTransport()) for alias in ("pod-a", "pod-b")), tmp_path / "run")
    identities(session, {"pod-a": ["m", "boot", "uts:[1]"], "pod-b": ["m", "boot", "uts:[2]"]})
    session.preflight()  # Accepted: their UTS namespaces differ.
    # One machine: the same physical identity (main's, machine and boot id), one kernel clock.
    assert session.result.hosts["pod-a"]["physical_identity"] == session.result.hosts["pod-b"]["physical_identity"]
    assert session.kernels["pod-a"] == session.kernels["pod-b"]


def test_aliases_of_one_host_share_its_namespace_and_are_refused(tmp_path):
    session = RunSession(tuple(Host(alias, LocalTransport()) for alias in ("a", "b")), tmp_path / "run")
    identities(session, {"a": ["m", "boot", "uts:[1]"], "b": ["m", "boot", "uts:[1]"]})
    with pytest.raises(PreflightFailure, match="same physical"):
        session.preflight()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux identity files")
@pytest.mark.parametrize("missing", ["/etc/machine-id", "/proc/sys/kernel/random/boot_id"])
def test_a_host_without_an_identity_file_fails_preflight_naming_it_in_one_line(tmp_path, monkeypatch, missing):
    from ovperf.multinode import coordination
    absent = str(tmp_path / "absent" / missing.rsplit("/", 1)[1])
    monkeypatch.setattr(coordination, "IDENTITY_PROBE", coordination.IDENTITY_PROBE.replace(missing, absent))
    session = RunSession((Host("local", LocalTransport()),), tmp_path / "run")
    with pytest.raises(PreflightFailure) as failure:
        session.preflight()
    message = str(failure.value)
    assert message.startswith(f"local: {absent} is unreadable (No such file or directory)")
    assert "\n" not in message and "Traceback" not in message
