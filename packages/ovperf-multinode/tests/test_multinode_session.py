# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

import pytest

from ovperf.multinode import session


class Agent:
    """A node agent whose supervisor already caches one of two inputs."""
    def __init__(self, cached):
        self.requests, self.puts, self.cached = [], [], cached

    def request(self, payload, **kw):
        self.requests.append(payload)
        if payload.get("phase") == "check":
            return {"missing": sorted(d for d in set(payload["want"].values()) if d not in self.cached)}
        return {}

    def put(self, local, relative):
        with tarfile.open(local) as archive:
            self.puts.append(sorted(archive.getnames()))


@pytest.mark.parametrize("size", [0, 2 * 1024 * 1024 + 7])
def test_file_digest_is_bounded_and_available_without_hashlib_file_digest(tmp_path, monkeypatch, size):
    payload = b"x" * size
    expected = "sha256:" + hashlib.sha256(payload).hexdigest()
    monkeypatch.delattr(hashlib, "file_digest", raising=False)

    class BoundedReader(io.BytesIO):
        def read(self, size=-1):
            assert 0 < size <= 1024 * 1024
            return super().read(size)

    stream = BoundedReader(payload)
    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: stream)
    assert session.file_digest(tmp_path / "input") == expected
    assert stream.closed


def test_staging_propagates_digest_read_errors_without_uploading(tmp_path, monkeypatch):
    monkeypatch.delattr(hashlib, "file_digest", raising=False)

    class BrokenReader(io.BytesIO):
        def read(self, size=-1):
            raise OSError("input read failed")

    stream = BrokenReader(b"input")
    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: stream)
    attempt = object.__new__(session.MultiNodeAttempt)
    attempt.staging = {}
    attempt.agents = {"host": Agent(set())}
    with pytest.raises(OSError, match="input read failed"):
        attempt.stage({"host": {"input": tmp_path / "input"}}, {"input": "sha256:" + "a" * 64})
    assert stream.closed
    assert attempt.agents["host"].puts == []
    assert [request["phase"] for request in attempt.agents["host"].requests] == ["check"]


def test_staging_uploads_only_content_the_host_does_not_hold(tmp_path):
    stage, asset = tmp_path / "stage.usda", tmp_path / "box.usd"
    stage.write_bytes(b"stage")
    asset.write_bytes(b"asset")
    digests = {"stage/stage.usda": session.file_digest(stage), "Assets/box.usd": session.file_digest(asset)}
    attempt = object.__new__(session.MultiNodeAttempt)
    attempt.output, attempt.staging = tmp_path, {}
    attempt.agents = {"cached": Agent({digests["stage/stage.usda"], digests["Assets/box.usd"]}),
                      "cold": Agent({digests["stage/stage.usda"]})}
    files = {"stage/stage.usda": stage, "Assets/box.usd": asset}
    attempt.stage({"cached": files, "cold": files}, digests)
    assert attempt.agents["cached"].puts == [] and attempt.staging["cached"]["uploaded_files"] == 0
    assert attempt.agents["cold"].puts == [[digests["Assets/box.usd"].removeprefix("sha256:")]]
    assert attempt.staging["cold"] == {"files": 2, "uploaded_files": 1, "uploaded_bytes": 5}
    for agent in attempt.agents.values():
        assert agent.requests[-1] == {"operation": "input_cache", "phase": "materialize", "want": digests, "destination": "inputs"}


class Recorder:
    def __init__(self, root: Path):
        self.report_dir, self.artifact_dir = root, root / "artifacts"
        self.artifacts = {}

    def record_artifact(self, name, path=None, filename=None, content=None, mime_type=None):
        self.artifacts[name] = json.loads(content) if content and filename.endswith(".json") else path


class Attempt:
    def __init__(self, tmp_path, *, fail=None, label="setup"):
        self.output, self.fail, self.label = tmp_path / "missing-output", fail, label
        self.hardware, self.images = {"host": {}}, {"role": {}}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def run_workload(self):
        if self.fail:
            raise self.fail

    def topology(self):
        return {"sample": {"key": "sample"}, "setup": {"key": self.label}, "mode": "Smoke"}


def test_failed_workload_still_registers_its_setup(tmp_path):
    with pytest.raises(RuntimeError, match="app exited"):
        recorder = Recorder(tmp_path)
        session.run_repetitions(recorder, nodes={}, roles={}, prefix="sample", repetitions=1,
                                attempt=lambda *_: Attempt(tmp_path, fail=RuntimeError("app exited")),
                                measure=lambda *a: pytest.fail("A failed workload is not measured"),
                                details_key="sample", details=lambda attempt: {"label": attempt.label})
    setup = recorder.artifacts["benchmark-setup"]
    assert setup["topology"]["setup"]["key"] == "setup" and "timelines" not in setup["topology"]


def test_incomplete_telemetry_keeps_its_timeline_and_setup(tmp_path):
    recorder = Recorder(tmp_path)
    with pytest.raises(RuntimeError, match="Incomplete sample telemetry: coverage"):
        session.run_repetitions(recorder, nodes={}, roles={}, prefix="sample", repetitions=1, attempt=lambda *_: Attempt(tmp_path),
                                measure=lambda attempt, repetition, descriptor: (["coverage"], True),
                                details_key="sample", details=lambda attempt: {})
    assert recorder.artifacts["benchmark-setup"]["topology"]["timelines"] == [
        {"repetition": 1, "artifact": "artifacts/sample-timeline-1.json"}]


def test_a_failed_mission_keeps_the_timeline_and_traffic_its_measure_recorded(tmp_path, monkeypatch):
    """measure records the timeline, TCP pairs and channels, then raises for the workload: none of it is lost."""
    recorder, attempt = Recorder(tmp_path), Attempt(tmp_path)
    monkeypatch.setattr(session, "record_links", lambda recorder, prefix, descriptor, timelines, extra: descriptor.update(
        connections=session.merge_connections(descriptor.get("connections", []), list(extra))))

    def measure(current, repetition, descriptor):
        recorder.artifact_dir.mkdir(parents=True, exist_ok=True)
        (recorder.artifact_dir / f"sample-timeline-{repetition}.json").write_text("{}")
        current.tcp_pairs = [{"source": "a", "target": "b", "bytes": 10, "cross_host": True}]
        current.channels = {"pairs": [{"kind": "shm", "source": "a", "target": "b", "cross_host": False, "files": ["/dev/shm/x"]}]}
        current.traffic_artifact = "artifacts/sample-traffic-1.json"
        raise AssertionError("Mission did not pass")

    with pytest.raises(AssertionError, match="Mission did not pass"):
        session.run_repetitions(recorder, nodes={}, roles={}, prefix="sample", repetitions=1, attempt=lambda *_: attempt, measure=measure,
                                details_key="sample", details=lambda attempt: {})
    topology = recorder.artifacts["benchmark-setup"]["topology"]
    assert topology["timelines"] == [{"repetition": 1, "artifact": "artifacts/sample-timeline-1.json",
                                      "traffic": "artifacts/sample-traffic-1.json"}]
    assert {(c["kind"], c["source"], c["target"]) for c in topology["connections"]} == {("tcp", "a", "b"), ("shm", "a", "b")}


def test_changed_setup_between_repetitions_is_rejected_after_registration(tmp_path):
    attempts = iter([Attempt(tmp_path), Attempt(tmp_path, label="other")])
    recorder = Recorder(tmp_path)
    with pytest.raises(RuntimeError, match="changed between repetitions"):
        session.run_repetitions(recorder, nodes={}, roles={}, prefix="sample", repetitions=2, attempt=lambda *_: next(attempts),
                                measure=lambda attempt, repetition, descriptor: ([], True),
                                details_key="sample", details=lambda attempt: {})
    assert [t["repetition"] for t in recorder.artifacts["benchmark-setup"]["topology"]["timelines"]] == [1]


def test_images_are_prepared_once_before_the_first_attempt_and_recorded(tmp_path, monkeypatch):
    from ovperf.multinode.config import Role
    from ovperf.multinode import images
    source, prepared, calls = Role("node", images.Published("registry.example/acme/app", images.Publisher(
        "acme", re.compile(r"v[0-9]+")), "v7")), Role("node", "sha256:" + "1" * 64), []
    monkeypatch.setattr(images, "prepare", lambda nodes, roles, **kw: calls.append(roles) or (
        {"app": prepared}, {"roles": {"app": {"source": "recipe"}}, "hosts": {}}))
    recorder, seen = Recorder(tmp_path), []
    session.run_repetitions(recorder, nodes={}, roles={"app": source}, prefix="sample", repetitions=2,
                            attempt=lambda repetition, roles: seen.append(roles) or Attempt(tmp_path),
                            measure=lambda *a: ([], False), details_key="sample", details=lambda attempt: {})
    assert calls == [{"app": source}] and seen == [{"app": prepared}] * 2
    assert recorder.artifacts["benchmark-setup"]["image_sources"]["roles"] == {"app": {"source": "recipe"}}
    assert recorder.artifacts["image-preparation"]["status"] == "passed"


def test_failed_image_preparation_is_recorded_and_no_attempt_starts(tmp_path, monkeypatch):
    from ovperf.multinode import images

    def fail(nodes, roles, **kw):
        raise images.PreparationFailed("node-a: docker pull failed", {"roles": {"app": {"source": "recipe"}}, "hosts": {"node-a": {}}})

    monkeypatch.setattr(images, "prepare", fail)
    recorder = Recorder(tmp_path)
    with pytest.raises(images.PreparationFailed):
        session.run_repetitions(recorder, nodes={}, roles={}, prefix="sample", repetitions=1,
                                attempt=lambda *_: pytest.fail("No attempt after failed preparation"),
                                measure=lambda *a: ([], False), details_key="sample", details=lambda attempt: {})
    assert recorder.artifacts["image-preparation"] == {"schema_version": 1, "status": "failed", "error": "node-a: docker pull failed",
                                                       "roles": {"app": {"source": "recipe"}}, "hosts": {"node-a": {}}}


def test_an_attempt_refuses_roles_whose_images_were_not_prepared(tmp_path):
    from ovperf.multinode.config import ConfigError, Role
    from ovperf.multinode import images
    source = images.Published("registry.example/acme/app", images.Publisher("acme", re.compile(r"v[0-9]+")), "v7")
    with pytest.raises(ConfigError, match="need prepared images: app"):
        session.MultiNodeAttempt({}, {"app": Role("node", source)}, tmp_path, deadlines=None, measure=None)


def test_node_work_roots_default_per_user(tmp_path):
    from ovperf.multinode.config import ConfigError, parse_nodes
    nodes = parse_nodes({"local": {"transport": "local"}}, path=tmp_path / "config.json")
    assert nodes["local"].work_root == "/tmp/ovperf-node-{uid}"


def test_node_work_root_socket_limit_uses_the_longest_uid(tmp_path):
    from ovperf.multinode.config import ConfigError, parse_nodes
    nodes = parse_nodes({"local": {"transport": "local"}}, path=tmp_path / "config.json")
    # 52 characters fit with a short uid but not with the longest one.
    root = "/tmp/" + "w" * 43 + "-{uid}"
    with pytest.raises(ConfigError, match="socket path limit"):
        parse_nodes({"local": {"transport": "local", "work_root": root}}, path=tmp_path / "config.json")


def test_a_failed_upload_leaves_no_inputs_archive_in_the_report(tmp_path):
    """The report directory is uploaded whole; private sample inputs must never be left in it."""
    stage = tmp_path / "stage.usda"
    stage.write_bytes(b"private stage")
    digests = {"stage/stage.usda": session.file_digest(stage)}
    failing = Agent(set())
    def put(local, relative):
        assert not str(local).startswith(str(tmp_path / "report"))
        raise RuntimeError("upload interrupted")
    failing.put = put
    attempt = object.__new__(session.MultiNodeAttempt)
    attempt.output, attempt.staging = tmp_path / "report", {}
    attempt.output.mkdir()
    attempt.agents = {"host": failing}
    with pytest.raises(RuntimeError, match="upload interrupted"):
        attempt.stage({"host": {"stage/stage.usda": stage}}, digests)
    assert list(attempt.output.iterdir()) == []


@pytest.mark.parametrize("root", ["/tmp/ovperf,dst=/etc", "/tmp/ovperf $HOME", "/tmp/a;b", "/tmp/{gid}/x"])
def test_work_root_is_a_plain_path(tmp_path, root):
    from ovperf.multinode.config import ConfigError, parse_nodes
    with pytest.raises(ConfigError, match="work_root may contain only"):
        parse_nodes({"local": {"transport": "local", "work_root": root}}, path=tmp_path / "config.json")
    assert parse_nodes({"local": {"transport": "local", "work_root": "/scratch/me.x/ovperf-{uid}"}},
                       path=tmp_path / "config.json")["local"].work_root == "/scratch/me.x/ovperf-{uid}"


def test_hosts_behind_one_gateway_differ_by_port(tmp_path):
    from ovperf.multinode.config import ConfigError, parse_nodes
    node = lambda port: {"transport": "ssh", "host": "gateway.example", "port": port}
    assert set(parse_nodes({"a": node(2201), "b": node(2202)}, path=tmp_path / "c.json")) == {"a", "b"}
    with pytest.raises(ConfigError, match="distinct hosts"):
        parse_nodes({"a": node(2201), "b": node(2201)}, path=tmp_path / "c.json")


def test_image_pulls_respect_an_existing_host_claim_and_release_their_own(tmp_path, monkeypatch):
    from ovperf.multinode import images
    from ovperf.multinode.config import Node, Role
    from ovperf.multinode.coordination import Deadlines, Host
    import uuid

    node = Node('local', work_root='/tmp/ovperf-prep-' + uuid.uuid4().hex[:8])
    monkeypatch.setattr(session, 'Deadlines', lambda **kw: Deadlines(command_s=1, collection_s=1, lease_s=3, **kw))
    nodes, roles = {'node': node}, {'app': Role('node', 'sha256:' + 'a' * 64)}
    pulled = []
    def rival(name):
        return session._ImagePreparation((Host('node', node.make_transport(), node.work_root),), tmp_path / name,
                                         deadlines=session.Deadlines(run_s=60))
    def provision(*args, **kwargs):
        with pytest.raises(RuntimeError):
            with rival('during-pull'):
                pytest.fail('An image pull must hold the host claim')
        pulled.append(True)
        return {'node': {}}
    monkeypatch.setattr(images, 'provision', provision)
    with rival('active-benchmark'):
        with pytest.raises(images.PreparationFailed):
            images.prepare(nodes, roles, ownership=session.image_ownership(Recorder(tmp_path / 'blocked'), nodes))
    assert pulled == []
    images.prepare(nodes, roles, ownership=session.image_ownership(Recorder(tmp_path / 'ready'), nodes))
    assert pulled == [True]
    with rival('next-benchmark'):
        pass


def test_losing_the_host_lease_stops_an_in_progress_image_pull(tmp_path, monkeypatch):
    import os
    import sys
    import uuid
    from ovperf.multinode import images
    from ovperf.multinode.config import Node, Role
    from ovperf.multinode.coordination import Deadlines, Host

    # A real supervised process, without a Docker daemon or registry access.
    docker = tmp_path / "docker"
    stopped = tmp_path / "pull-stopped"
    docker.write_text(f"#!{sys.executable}\n" + "import pathlib, signal, sys, time\n"
        "if sys.argv[1:3] == ['image', 'inspect']: sys.exit(1)\n"
        "if sys.argv[1] != 'pull': sys.exit(0)\n"
        f"def stop(*_): pathlib.Path({str(stopped)!r}).touch(); sys.exit(1)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "while True: time.sleep(.05)\n")
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("OVPERF_GTL_DOCKER_AUTH_CREDENTIAL_ID", raising=False)
    node = Node("local", work_root="/tmp/ovperf-pull-" + uuid.uuid4().hex[:8])
    nodes = {"node": node}
    owners = []

    class LosingLease(session._ImagePreparation):
        def __enter__(self):
            owners.append(self)
            return super().__enter__()

        def _renew(self, agent, period):
            pass  # Let the target expire its lease without controller cleanup.

    original = session._ImagePreparation
    monkeypatch.setattr(session, "_ImagePreparation", LosingLease)
    monkeypatch.setattr(session, "Deadlines", lambda **kw: Deadlines(command_s=2, collection_s=2, lease_s=1.5, **kw))
    with pytest.raises(images.PreparationFailed):
        images.prepare(nodes, {"app": Role("node", "registry.example/app@sha256:" + "a" * 64)},
                       ownership=session.image_ownership(Recorder(tmp_path / "run"), nodes))
    assert stopped.exists()
    state = json.loads(Path(owners[0].agents["node"].root, "state.json").read_text())
    assert state["reason"] == "controller_lease_expired" and state["cleanup_complete"]
    assert len(state["processes"]) == 1
    assert next(iter(state["processes"].values()))["returncode"] is not None
    with original((Host("node", node.make_transport(), node.work_root),), tmp_path / "next-run",
                  deadlines=Deadlines(command_s=2, collection_s=2, lease_s=3, run_s=30)):
        assert stopped.exists()  # A new owner cannot inherit the previous pull.


@pytest.mark.parametrize("failure", [KeyboardInterrupt("cancelled"), SystemExit(3)])
def test_base_exception_registers_evidence_and_setup_then_propagates(tmp_path, monkeypatch, failure):
    recorder = Recorder(tmp_path)
    current = Attempt(tmp_path, fail=failure)
    evidence = []
    monkeypatch.setattr(session, "register_evidence", lambda *args: evidence.append(args[1]))
    with pytest.raises(type(failure)) as raised:
        session.run_repetitions(recorder, nodes={}, roles={}, prefix="sample", repetitions=1,
                                attempt=lambda *_: current,
                                measure=lambda *args: pytest.fail("A failed workload is not measured"),
                                details_key="sample", details=lambda attempt: {"label": attempt.label})
    assert raised.value is failure
    assert evidence == [current]
    assert recorder.artifacts["benchmark-setup"]["topology"]["setup"]["key"] == "setup"


def test_a_malformed_span_setting_fails_before_any_image_is_prepared(tmp_path, monkeypatch):
    from ovperf.multinode import images, spans
    monkeypatch.setenv(spans.SPAN_LIMIT_ENV, "lots")
    monkeypatch.setattr(images, "prepare", lambda *a, **kw: pytest.fail("images are prepared after the settings are checked"))
    with pytest.raises(ValueError, match=spans.SPAN_LIMIT_ENV):
        session.run_repetitions(Recorder(tmp_path), nodes={}, roles={}, prefix="sample", repetitions=1,
                                attempt=lambda *a: pytest.fail("no attempt"), measure=None, details_key="d", details=None)


# -- Traffic: the eBPF flow tracer (``observe_tcp(flows=)``) and the session's own sampling (``Measure(traffic=)``) ----

from types import SimpleNamespace  # noqa: E402

from ovperf.multinode.coordination import Cancelled, Measure  # noqa: E402


def test_measure_samples_traffic_unless_told_not_to_and_traces_flows_only_on_request():
    # The flow tracer runs as root and records the whole host's traffic: never without the recipe asking.
    assert not Measure().flows and Measure().traffic
    assert Measure(flows=True).flows and not Measure(traffic=False).traffic
    for name in ("flows", "traffic"):
        with pytest.raises(ValueError, match=f"{name} must be a boolean"):
            Measure(**{name: 1})


def sampler(probe: dict | Exception | None = None, *, measure=None):
    """A ``MultiNodeAttempt`` with host ``a``, whose sudo probe answers ``probe`` (``{"uid", "problem"}``) or raises it;
    its sampler has read at once."""
    attempt = session.MultiNodeAttempt.__new__(session.MultiNodeAttempt)
    probes, commands = [], []

    def command(argv, input_text=None, timeout=None):
        commands.append(argv)
        if argv[1:4] == ["-I", "-c", session.SUDO_PROBE]:
            probes.append(argv)
            if isinstance(probe, Exception):
                raise probe
            return SimpleNamespace(stdout=json.dumps(probe))
        return SimpleNamespace(stdout="")
    agent = SimpleNamespace(python="python3", script="/r/node.py", root="/r", command=command,
                            read=lambda relative, optional=False, timeout=None: '{"start_ns": 1, "end_ns": 2, "c": []}\n')
    attempt.agents, attempt.tcp_owners, attempt.tcp_relays, attempt.tcp_owners_files = {"a": agent}, {}, [], {}
    attempt.processes, attempt.measure, attempt.deadlines = set(), measure, SimpleNamespace(run_s=60)
    attempt.result = SimpleNamespace(hosts={})
    started = []

    def start(host, name, launch):
        attempt.processes.add((host, name))
        started.append(launch.argv)
    attempt.start, attempt.process_status = start, lambda host, name: {"returncode": None}
    attempt.remaining, attempt.wait = (lambda limit=None: 30), (lambda predicate, timeout=None: predicate())
    return attempt, started, probes, commands


def test_with_passwordless_sudo_the_sampler_runs_as_root_with_the_flow_tracer_and_the_agents_uid():
    attempt, started, probes, commands = sampler({"uid": 1000, "problem": None}, measure=Measure(flows=True))
    attempt.observe_tcp("a", {"x": [[10, "7"]]}, group="docker")
    argv = started[0]
    # Root reads every process's descriptors: no group; the uid keeps the sock_diag half counting the agent's sockets.
    assert argv[:6] == ("sudo", "-n", "python3", "-I", "/r/node.py", "tcp") and "sg" not in argv
    assert argv[argv.index("--flows") + 1] == "/r/export/flows/flows.jsonl" and argv[argv.index("--uid") + 1] == "1000"
    assert ["mkdir", "-p", "/r/export/tcp", "/r/export/flows"] in commands
    assert attempt.flow_paths == {"a": "artifacts/flows/flows.jsonl"} and attempt.flow_problems == {}
    assert attempt.result.hosts["a"]["traffic_sampler"] == {"flows": "artifacts/flows/flows.jsonl", "flow_problem": None,
                                                            "channels": True, "root": True}


def test_without_passwordless_sudo_the_sampler_starts_as_before_and_says_why(caplog):
    attempt, started, probes, _ = sampler({"uid": 1000, "problem": "no passwordless sudo (sudo: a password is required)"},
                                          measure=Measure(flows=True))
    attempt.observe_tcp("a", {"x": [[10, "7"]]}, group="docker")
    argv = started[0]
    assert argv[:3] == ("sg", "docker", "-c") and "--flows" not in argv[3] and "--uid" not in argv[3]
    assert attempt.flow_paths == {"a": None}
    assert attempt.flow_problems == {"a": "no passwordless sudo (sudo: a password is required)"}
    assert attempt.result.hosts["a"]["traffic_sampler"]["flow_problem"] == attempt.flow_problems["a"]
    assert any("UDP is not measured" in r.getMessage() and "no passwordless sudo" in r.getMessage() for r in caplog.records)
    # One probe per host: a second sampler on the host (a later attempt's would be its own) asks no more.
    attempt.processes.clear()
    attempt.observe_tcp("a", {"x": [[10, "7"]]})
    assert len(probes) == 1 and started[1][:4] == ("python3", "-I", "/r/node.py", "tcp")


def test_a_failed_sudo_probe_is_a_reason_but_the_attempts_own_cancellation_is_not():
    attempt, started, _, _ = sampler(RuntimeError("python3 exited 1"), measure=Measure(flows=True))
    attempt.observe_tcp("a", {"x": [[10, "7"]]})
    assert started[0][:4] == ("python3", "-I", "/r/node.py", "tcp")
    assert attempt.flow_problems == {"a": "the sudo probe failed: python3 exited 1"}
    attempt, started, _, _ = sampler(Cancelled("Attempt cancelled"), measure=Measure(flows=True))
    with pytest.raises(Cancelled):
        attempt.observe_tcp("a", {"x": [[10, "7"]]})


def test_flows_off_asks_no_sudo_and_records_the_choice():
    attempt, started, probes, _ = sampler({"uid": 1000, "problem": None}, measure=Measure(flows=False))
    attempt.observe_tcp("a", {"x": [[10, "7"]]})
    assert not probes and started[0][:4] == ("python3", "-I", "/r/node.py", "tcp") and "--flows" not in started[0]
    assert attempt.flow_problems == {"a": session.FLOWS_OFF}
    attempt, started, probes, _ = sampler({"uid": 1000, "problem": None}, measure=Measure(flows=True))
    attempt.observe_tcp("a", {"x": [[10, "7"]]}, flows=False)  # The call's own choice wins over the Measure's.
    assert not probes and "--flows" not in started[0]
    # Without a Measure, or with the default one, nothing runs as root and sudo is never asked.
    for measure in (None, Measure()):
        attempt, started, probes, _ = sampler({"uid": 1000, "problem": None}, measure=measure)
        attempt.observe_tcp("a", {"x": [[10, "7"]]})
        assert not probes and started[0][0] != "sudo" and "--flows" not in started[0]
        assert attempt.flow_problems == {"a": session.FLOWS_OFF}


def traffic_attempt(measure=Measure()):
    attempt = session.MultiNodeAttempt.__new__(session.MultiNodeAttempt)
    attempt.measure, attempt.processes, attempt.result = measure, set(), SimpleNamespace(hosts={})
    attempt.container_roots = {"a": {"cpu-a": [30, "300"]}, "b": {"gpu-b": [40, "400"]}, "c": {"x": [50, "500"]}}
    calls = []

    def observe_tcp(host, owners, relays=None, *, channels=True, follow=False):
        if host == "c":
            raise RuntimeError("c/tcp-sampler exited before its first read")
        assert follow  # A container watched later joins it (``container_watched``).
        calls.append((host, owners, channels))
    attempt.observe_tcp = observe_tcp
    return attempt, calls


def test_the_session_samples_its_containers_traffic_once_and_never_twice_on_a_host(caplog):
    attempt, calls = traffic_attempt()
    attempt.processes.add(("b", "tcp-sampler"))  # The recipe started its own there (observe_components, observe_tcp).
    attempt.observe_traffic()
    attempt.observe_traffic()  # Once per attempt.
    assert calls == [("a", {"cpu-a": [[30, "300"]]}, True)] and attempt.traffic_hosts == ["a"]
    # A host where it cannot start is a warning, never the run's failure.
    assert attempt.traffic_problems == {"c": "the traffic sampler did not start: c/tcp-sampler exited before its first read"}
    assert attempt.result.hosts["c"]["traffic_sampler"]["problem"] == attempt.traffic_problems["c"]
    assert any("its containers' traffic is not measured" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("measure", [None, Measure(traffic=False)])
def test_an_unmeasured_run_or_one_that_opted_out_samples_nothing_by_itself(measure):
    attempt, calls = traffic_attempt(measure)
    attempt.observe_traffic()
    assert calls == [] and not getattr(attempt, "traffic_hosts", None)


def test_the_window_start_edge_samples_the_traffic_before_the_clock_starts():
    attempt, calls = traffic_attempt()
    attempt.container_roots.pop("c")
    order = []
    attempt.observe_traffic = lambda: order.append("traffic")
    attempt.telemetry, attempt.kernels, attempt.agents = {"acknowledgements": {}}, {}, {"a": None}
    attempt.address = lambda alias: "127.0.0.1"
    attempt.clock_track_start = lambda reference, addresses: order.append("clock") or {}
    attempt.clock_method = "exchange"
    attempt.clock_edge("start", "a")
    assert order == ["traffic", "clock"] and attempt.clock_reference == "a"


def traffic_recorder(tmp_path, monkeypatch, *, timeline=None):
    recorder = Recorder(tmp_path)
    recorder.artifact_dir.mkdir(parents=True)
    if timeline is not None:
        (recorder.artifact_dir / "sample-timeline-1.json").write_text(json.dumps(timeline))
    reduced = []

    def record_tcp(recorder, prefix, repetition, attempt, start, end, steps, reference, window_basis=None):
        reduced.append((prefix, repetition, start, end, steps, reference))
        attempt.window_basis = window_basis
        attempt.tcp_pairs = [{"source": "a", "target": "b", "bytes": 10, "cross_host": True}]
        return ["tcp: host a: 1 process unreadable"]
    monkeypatch.setattr(session, "record_tcp", record_tcp)
    return recorder, reduced


def sampled(**fields):
    return SimpleNamespace(**{"traffic_hosts": ["a"], "tcp_pairs": None, "clock_reference": "a",
                              "telemetry": {"window": {"start_s": 100.0, "end_s": 110.0}}, **fields})


def test_the_sessions_own_traffic_is_reduced_over_the_window_the_recipe_recorded(tmp_path, monkeypatch, caplog):
    recorder, reduced = traffic_recorder(tmp_path, monkeypatch, timeline={"duration_s": 10.0, "steps": [{}, {}, {}]})
    attempt = sampled()
    assert session.record_traffic(recorder, "sample", 1, attempt) == ["tcp: host a: 1 process unreadable"]
    assert reduced == [("sample", 1, 100.0, 110.0, 3, "a")] and attempt.tcp_pairs
    # A warning, not a failure; the log gives the count, the -tcp-N.json the text read from the hosts.
    assert any(r.levelname == "WARNING" and "1 traffic problem(s)" in r.getMessage() and "sample-tcp-1.json" in r.getMessage()
               for r in caplog.records)
    assert not any("process unreadable" in r.getMessage() for r in caplog.records)
    # A timeline over another span gives no per-step traffic: it would be wrong.
    recorder, reduced = traffic_recorder(tmp_path / "other", monkeypatch, timeline={"duration_s": 5.0, "steps": [{}]})
    session.record_traffic(recorder, "sample", 1, sampled())
    assert reduced[0][4] is None


def test_traffic_the_recipe_reduced_or_the_session_did_not_sample_is_left_alone(tmp_path, monkeypatch):
    recorder, reduced = traffic_recorder(tmp_path, monkeypatch)
    assert session.record_traffic(recorder, "sample", 1, sampled(tcp_pairs=[])) == []
    assert session.record_traffic(recorder, "sample", 1, sampled(traffic_hosts=[])) == []
    assert session.record_traffic(recorder, "sample", 1, SimpleNamespace()) == []
    assert reduced == []
    problems = session.record_traffic(recorder, "sample", 1, sampled(telemetry={}))
    assert reduced == [] and problems == ["traffic: sampled, but not reduced: no measured window (no telemetry "
                                          "window, timeline window or clock edges)"]
    # Kept in the run's evidence, where verify and the summary read it, not only logged.
    assert recorder.artifacts["sample-tcp-1"]["warnings"] == [
        "sampled, but not reduced: no measured window (no telemetry window, timeline window or clock edges)"]
    assert recorder.artifacts["sample-tcp-1"]["pairs"] == [] and recorder.artifacts["sample-tcp-1"]["reduced"] is False


def test_a_recipe_that_keeps_its_window_only_in_its_timeline_still_gets_its_traffic_reduced(tmp_path, monkeypatch):
    """A recipe that computes its window while reducing its telemetry never puts it on the attempt; its
    timeline keeps it (``record_timeline``), and the session's traffic is reduced over it, per step too."""
    recorder, reduced = traffic_recorder(tmp_path, monkeypatch, timeline={
        "duration_s": 10.0, "steps": [{}, {}], "window": {"start_s": 50.0, "end_s": 60.0}})
    attempt = sampled(telemetry={})
    assert session.record_traffic(recorder, "sample", 1, attempt) == ["tcp: host a: 1 process unreadable"]
    assert reduced == [("sample", 1, 50.0, 60.0, 2, "a")] and attempt.window_basis == "timeline"


def test_without_any_recorded_window_the_traffic_is_reduced_between_the_clock_edges(tmp_path, monkeypatch):
    """The reference host's clock at the run's two clock edges: the whole instrumented run, never per step."""
    recorder, reduced = traffic_recorder(tmp_path, monkeypatch)
    samples = [{"a": {"node_s": 40.0}, "b": {"node_s": 7.0}}, {"a": {"node_s": 45.0}}, {"a": {"node_s": 70.0}}]
    attempt = sampled(telemetry={"clock_samples": samples})
    session.record_traffic(recorder, "sample", 1, attempt)
    assert reduced == [("sample", 1, 40.0, 70.0, None, "a")] and attempt.window_basis == "clock edges"


def test_record_timeline_keeps_the_measured_window_beside_the_steps(tmp_path):
    recorder = Recorder(tmp_path)
    descriptor = {"sample": {"key": "s"}, "setup": {"key": "t"}, "mode": "m"}
    session.record_timeline(recorder, "sample", 1, descriptor, {"hosts": {}, "steps": [],
                                                                "window": {"start_s": 1.5, "end_s": 9.5, "start_ns": 1}},
                            8.0, [])
    assert recorder.artifacts["sample-timeline-1"]["window"] == {"start_s": 1.5, "end_s": 9.5}
    session.record_timeline(recorder, "sample", 2, descriptor, {"hosts": {}, "steps": []}, 8.0, [])
    assert "window" not in recorder.artifacts["sample-timeline-2"]


@pytest.mark.parametrize("diagnostic", [True, False])
def test_a_timeline_records_its_setups_diagnostic_flag_and_passes_the_identity_check(tmp_path, diagnostic):
    from ovperf.multinode.verify import timeline_error
    recorder = Recorder(tmp_path)
    descriptor = {"sample": {"key": "s"}, "setup": {"key": "t"}, "mode": "m", "diagnostic": diagnostic, "hosts": []}
    session.record_timeline(recorder, "sample", 1, descriptor, {"hosts": [], "steps": []}, 8.0, [])
    timeline = recorder.artifacts["sample-timeline-1"]
    assert timeline["diagnostic"] is diagnostic
    assert timeline_error(timeline, descriptor, 1) is None


def test_a_container_started_after_the_traffic_edge_joins_the_runs_traffic(caplog):
    """Humanoid launches its app after the start edge: it becomes an owner of its host's sampler, or the first owner
    of a new one; a host the recipe samples itself is left alone; a failure is a warning."""
    attempt, calls = traffic_attempt()
    added = []
    attempt.tcp_owners_files = {"a": "owners.json"}
    attempt.add_tcp_owners = lambda host, owners: added.append((host, owners))
    attempt.container_watched("a", "early", [1, "1"])  # Before the edge: ``observe_traffic`` takes it.
    assert not added and not calls
    attempt.observe_traffic()
    calls.clear()
    attempt.container_watched("a", "app", [60, "600"])
    assert added == [("a", {"app": [[60, "600"]]})]
    attempt.container_watched("d", "worker", [70, "700"])
    assert calls == [("d", {"worker": [[70, "700"]]}, True)] and "d" in attempt.traffic_hosts
    attempt.processes.add(("e", "tcp-sampler"))
    attempt.container_watched("e", "other", [80, "800"])  # The recipe's own sampler there.
    assert len(added) == 1 and len(calls) == 1

    def refuse(host, owners):
        raise RuntimeError("owners file not writable")
    attempt.add_tcp_owners = refuse
    attempt.container_watched("a", "late", [90, "900"])
    assert attempt.traffic_problems["a"] == "late was not added to the traffic sampler: owners file not writable"


def test_a_failing_reduction_of_the_sessions_traffic_is_a_warning(tmp_path, monkeypatch):
    recorder = Recorder(tmp_path)
    monkeypatch.setattr(session, "record_tcp", lambda *a, **k: (_ for _ in ()).throw(ValueError("no reads")))
    assert session.record_traffic(recorder, "sample", 1, sampled()) == ["traffic: not reduced: no reads"]


def test_run_repetitions_reduces_the_sessions_own_traffic_into_the_setups_connections(tmp_path, monkeypatch):
    recorder, reduced = traffic_recorder(tmp_path, monkeypatch)
    attempt = Attempt(tmp_path)
    attempt.traffic_hosts, attempt.tcp_pairs, attempt.clock_reference = ["a"], None, "a"
    attempt.telemetry = {"window": {"start_s": 1.0, "end_s": 2.0}}
    session.run_repetitions(recorder, nodes={}, roles={}, prefix="sample", repetitions=1, attempt=lambda *_: attempt,
                            measure=lambda current, repetition, descriptor: ([], False),
                            details_key="sample", details=lambda attempt: {})
    assert reduced == [("sample", 1, 1.0, 2.0, None, "a")]
    connections = recorder.artifacts["benchmark-setup"]["topology"]["connections"]
    assert {(c["kind"], c["source"], c["target"]) for c in connections} == {("tcp", "a", "b")}


def test_record_setup_is_public_for_recipes_that_run_their_own_repetitions():
    assert session.record_setup is session._record_setup


def test_a_setup_without_link_edges_still_records_what_measured_its_traffic(tmp_path):
    # ``record_links`` adds ``traffic_sources`` too; a setup without timelines takes the other branch and must not
    # lose the legend's line.
    recorder = Recorder(tmp_path)
    recorder.artifact_dir.mkdir(parents=True)
    (recorder.artifact_dir / "sample-tcp-1.json").write_text(json.dumps({"traffic_sources": {"a": {
        "links": "ebpf", "protocols": ["tcp", "udp"], "reason": None, "totals": "interface counters",
        "shared_memory": "on"}}}))
    descriptor = {"connections": []}
    session.record_setup(recorder, "sample", descriptor, "sample", {}, [], {1: [
        {"source": "a", "target": "b", "bytes": 10, "cross_host": True, "protocol": "udp", "traffic_source": "ebpf"}]},
        {}, {}, False, {})
    topology = recorder.artifacts["benchmark-setup"]["topology"]
    assert topology["traffic_sources"]["line"] == ("Links: eBPF (TCP + UDP) · Totals: interface counters · "
                                                   "Shared memory: on")
    assert [(c["kind"], c["measured_by"]) for c in topology["connections"]] == [("udp-flow", "ebpf")]


def test_a_kubernetes_roots_container_id_reaches_the_sampler_and_a_bare_root_stays_pid_and_ticks():
    attempt, *_ = sampler({"uid": 1000, "problem": None})
    roots = attempt._tcp_roots("a", {"x": [[10, "7", "c" * 64], [11, "8", None], [12, "9"]]})
    # The node places an owner whose root it cannot verify by this identity (flow tracer cgroup attribution).
    assert roots == {"x": [[10, "7", "c" * 64], [11, "8"], [12, "9"]]}
