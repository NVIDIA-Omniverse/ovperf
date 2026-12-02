# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Automatic session measurement: host-side watchers, GPU observers and network samplers."""
import importlib.metadata
import io
import json
import shutil
import sys
import tarfile
import time
from types import ModuleType, SimpleNamespace

import pytest

from ovperf.multinode.coordination import (Docker, Host, LocalTransport, Measure, PreflightFailure, Process, RunSession,
                                           RuntimeFailure, launcher_path, watcher_sources)
from ovperf.remote import RemoteCommandResult

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux supervisor contract")

IMAGE_ID = "sha256:" + "a" * 64


def measured_session(tmp_path, monkeypatch, *, image=None, **measure):
    session = RunSession((Host("local", LocalTransport()),), tmp_path / "run", measure=Measure(**measure))
    agent = session.agents["local"]
    launches = []
    monkeypatch.setattr(agent, "started", True)
    monkeypatch.setattr(agent, "work_root", "/tmp/ovperf-test")  # As start() resolves it.
    monkeypatch.setattr(agent, "start_process", lambda name, argv, **kw: launches.append((name, argv)))
    monkeypatch.setattr(session, "process_status", lambda host, name: {"returncode": None})
    monkeypatch.setattr(session.prepared["local"], "docker", lambda: {})
    monkeypatch.setattr(session.prepared["local"], "image",
                        lambda ref: {"id": IMAGE_ID, "entrypoint": ["/entry"], "command": ["default"], **(image or {})})
    return session, agent, launches


@pytest.mark.parametrize("kwargs", [{"interval_s": 0}, {"interval_s": 120}, {"gpm": 1}, {"node_cpu": 1}, {"mig": 1}])
def test_measure_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        Measure(**kwargs)


def test_watcher_is_built_from_a_collector_source_tree(tmp_path):
    key, archive = watcher_sources()
    assert len(key) == 64 and archive
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        names = bundle.getnames()
    assert {"collector/tools/nvml_header.py", "collector/tools/nvml_header.json"} <= set(names)
    assert not any(name.endswith("/nvml.h") for name in names)


def test_watcher_sources_rejects_missing_collector_tree(tmp_path):
    with pytest.raises(PreflightFailure, match="collector_source"):
        watcher_sources(tmp_path)


class RecordingTransport:
    """Records every command; any command fails, as an unreachable host would."""

    def __init__(self, on_call=None):
        self.calls, self.on_call = [], on_call

    def _record(self, kind, *args):
        if self.on_call:
            self.on_call()
        self.calls.append((kind, *args))
        return RemoteCommandResult(tuple(map(str, args)), 1, 0.0, "", "unreachable")

    def run(self, argv, **kwargs):
        return self._record("run", *argv)

    def upload(self, local, remote, **kwargs):
        return self._record("upload", local, remote)

    def download(self, remote, local, **kwargs):
        return self._record("download", remote, local)


NO_FUNCTION = object()


def installed_collector(monkeypatch, *, native_source_dir=NO_FUNCTION, direct_url=None, package=None,
                        importable=True):
    """ovperf-collector as installed: with ``native_source_dir`` (a folder or None) it has the function ovperf-collector
    0.5.0 adds, else it is an older one without it; ``direct_url`` is its PEP 610 record (None: none, as a wheel);
    ``package`` is the folder it is imported from; without ``importable`` its import fails."""
    module = ModuleType("ovperf_collector")
    if native_source_dir is not NO_FUNCTION:
        module.native_source_dir = lambda: native_source_dir
    if package is not None:
        package.mkdir(parents=True, exist_ok=True)
        module.__file__ = str(package / "__init__.py")
    monkeypatch.setitem(sys.modules, "ovperf_collector", module if importable else None)
    record = None if direct_url is None else json.dumps(direct_url)
    found = SimpleNamespace(read_text=lambda name: record if name == "direct_url.json" else None)
    distribution = importlib.metadata.distribution
    monkeypatch.setattr(importlib.metadata, "distribution",
                        lambda name: found if name == "ovperf-collector" else distribution(name))


def collector_tree(root, marker="watch"):
    """A folder laid out as the collector's source tree, as ovperf-collector's wheel packages it (no nvml.h)."""
    for name, text in {"c/src/watcher.c": f"int {marker};\n", "c/include/watcher.h": "#pragma once\n",
                       "third_party/lib/LICENSE": "license\n", "tools/nvml_header.py": "# fetch\n",
                       "tools/nvml_header.json": "{}\n"}.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


def archived(archive):
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        return {member.name: bundle.extractfile(member).read() for member in bundle.getmembers() if member.isfile()}


def test_the_sources_the_installed_collector_packages_are_used_by_default(tmp_path, monkeypatch):
    tree = collector_tree(tmp_path / "packaged")
    installed_collector(monkeypatch, native_source_dir=tree)
    key, archive = watcher_sources()
    assert archived(archive)["collector/c/src/watcher.c"] == b"int watch;\n"
    assert {"collector/tools/nvml_header.py", "collector/tools/nvml_header.json", "launcher.c"} <= set(archived(archive))
    # The key is the files' content: the same files from an explicit tree elsewhere give the same key.
    assert key == watcher_sources(collector_tree(tmp_path / "elsewhere"))[0]


def test_an_older_collector_is_found_through_its_editable_install(tmp_path, monkeypatch):
    tree = collector_tree(tmp_path / "project")
    installed_collector(monkeypatch, direct_url={"url": tree.as_uri(), "dir_info": {"editable": True}},
                        package=tree / "src/ovperf_collector")
    assert watcher_sources() == watcher_sources(tree)


@pytest.mark.parametrize("imported", ["elsewhere", "not importable"])
def test_an_editable_record_counts_only_for_the_collector_imported_from_it(tmp_path, monkeypatch, imported):
    # Another collector is the one in use (a checkout on PYTHONPATH over an editable install), or none imports at all:
    # the recorded project's sources would not be its own.
    tree = collector_tree(tmp_path / "project")
    installed_collector(monkeypatch, direct_url={"url": tree.as_uri(), "dir_info": {"editable": True}},
                        package=tmp_path / "checkout/src/ovperf_collector", importable=imported == "elsewhere")
    with pytest.raises(PreflightFailure, match="ovperf-collector 0.5.0 or newer includes them in its wheel"):
        watcher_sources()


@pytest.mark.parametrize("direct_url", [None, {"url": "https://example.invalid/collector.whl", "archive_info": {}},
                                        {"url": "file:///nowhere", "dir_info": {}}])
def test_an_older_collector_installed_from_a_wheel_has_no_sources(tmp_path, monkeypatch, direct_url):
    installed_collector(monkeypatch, direct_url=direct_url)
    with pytest.raises(PreflightFailure, match="ovperf-collector 0.5.0 or newer includes them in its wheel"):
        watcher_sources()


def test_an_explicit_collector_source_wins(tmp_path, monkeypatch):
    installed_collector(monkeypatch, native_source_dir=collector_tree(tmp_path / "packaged", marker="packaged"))
    chosen = collector_tree(tmp_path / "chosen", marker="chosen")
    key, archive = watcher_sources(chosen)
    assert archived(archive)["collector/c/src/watcher.c"] == b"int chosen;\n"
    assert key != watcher_sources()[0]


def test_the_same_files_always_give_the_same_key(tmp_path):
    first = collector_tree(tmp_path / "first")
    second = tmp_path / "second"
    shutil.copytree(first, second)
    assert watcher_sources(first)[0] == watcher_sources(second)[0]
    (second / "c/src/watcher.c").write_text("int changed;\n")
    assert watcher_sources(first)[0] != watcher_sources(second)[0]


def test_a_measured_session_without_collector_sources_fails_before_contacting_any_host(tmp_path, monkeypatch):
    installed_collector(monkeypatch)  # An older collector installed from its wheel.
    transport = RecordingTransport()
    session = RunSession((Host("node", transport),), tmp_path / "run", measure=Measure())
    with pytest.raises(PreflightFailure, match="0.5.0 or newer includes them in its wheel, so upgrade it") as failure:
        with session:
            pass
    assert "collector_source" in str(failure.value) and "\n" not in str(failure.value)
    assert transport.calls == []
    attempt = json.loads((tmp_path / "run" / "attempt.json").read_text())
    assert attempt["execution"] == "failed" and attempt["errors"][0]["category"] == "preflight_failed"
    assert attempt["hosts"] == {}


def test_a_collector_source_that_is_no_source_tree_is_named(tmp_path):
    with pytest.raises(PreflightFailure, match=f"{tmp_path} is not an ovperf-collector source tree"):
        watcher_sources(tmp_path)


def test_a_partial_collector_source_tree_is_refused_naming_what_it_lacks(tmp_path):
    (tmp_path / "c/src").mkdir(parents=True)
    (tmp_path / "c/src/a.c").write_text("int a;")
    with pytest.raises(PreflightFailure, match="no c/include, third_party folders"):
        watcher_sources(tmp_path)


def test_pods_without_collector_sources_say_so_before_any_host_is_contacted(tmp_path, monkeypatch):
    from ovperf.multinode.kubernetes import PodAttempt
    installed_collector(monkeypatch)  # An older collector installed from its wheel.
    seen = []
    transport = RecordingTransport(on_call=lambda: seen.append(attempt.watch_problem))
    node = SimpleNamespace(make_transport=lambda: transport, work_root="/tmp/ovperf-{uid}", transport="ssh", host="node")
    attempt = PodAttempt({"node": node}, tmp_path / "run", deadlines=None, host_of={})
    with pytest.raises(PreflightFailure):
        with attempt:
            pass
    assert seen and all(problem and "0.5.0 or newer includes them in its wheel" in problem for problem in seen)


@pytest.mark.parametrize("length,starts", [(42, True), (43, False), (48, False)])
def test_a_measured_container_name_too_long_for_its_watcher_is_refused_before_it_starts(tmp_path, monkeypatch, length, starts):
    session, agent, launches = measured_session(tmp_path, monkeypatch)
    monkeypatch.setattr(session, "_watch", lambda host, name, container: None)
    name = "c" * length
    if starts:
        session.start("local", name, Docker("app"))
        assert [launched for launched, _ in launches] == [name]
    else:
        with pytest.raises(ValueError, match="at most 42 characters"):
            session.start("local", name, Docker("app"))
        assert launches == [] and ("local", name) not in session.processes
    # Unmeasured components and processes keep the 48-character limit.
    session.start("local", "u" * 48, Docker("app", measured=False))
    session.start("local", "p" * 48, Process(("true",)))


def test_session_rejects_non_measure_option(tmp_path):
    with pytest.raises(ValueError, match="Measure"):
        RunSession((Host("local", LocalTransport()),), tmp_path / "run", measure={"interval_s": .1})


@pytest.mark.parametrize("launch", [
    Docker("app"), Docker("app", ("--flag",), output="/out"),
    Docker("app", ("arg",), options=("--entrypoint", "/override")),
])
def test_measured_container_starts_unchanged_and_is_watched_from_the_host(tmp_path, monkeypatch, launch):
    session, agent, launches = measured_session(tmp_path, monkeypatch)
    # Not created, no PID yet, then a PID that changes before it can be confirmed:
    # only a PID the container still reports after its start time was read is used.
    inspected, commands = iter([RuntimeError("No such object"), "0", "4242", "4343", "4343", "4343"]), []
    def command(argv, **kwargs):
        commands.append(argv)
        if argv[0] == "cat":
            pid = argv[1].split("/")[2]
            return SimpleNamespace(stdout=f"{pid} (init (x)) S 1 " + " ".join(["0"] * 17) + f" 77{pid} 0 0\n")
        if argv[:2] != ["docker", "inspect"]:
            return SimpleNamespace(stdout="")
        value = next(inspected)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(stdout=value + "\n")
    monkeypatch.setattr(agent, "command", command)
    session.start("local", "component", launch)
    (name, argv), (watcher, watch_argv), (network, network_argv) = launches
    # The image's own entrypoint and the caller's options are untouched.
    assert name == "component" and argv[argv.index(IMAGE_ID):] == [IMAGE_ID, *launch.argv]
    assert argv[argv.index(IMAGE_ID) - len(launch.options):argv.index(IMAGE_ID)] == list(launch.options)
    assert "/ovperf/launcher" not in " ".join(argv)
    assert watcher == "component-watch"
    assert watch_argv == [launcher_path(agent.root), "--target", "4343", "--start-ticks", "774343",
                          "--output", f"{agent.root}/export/component/collector.json",
                          "--hz", "10.0", "--deadline", str(session.deadlines.run_s)]
    # The same host reads the component's network counters, with no helper container.
    assert network == "component-net"
    assert network_argv == [agent.python, "-I", agent.script, "network", f"{agent.root}/export/component/network.jsonl",
                            "--pid", "4343", "--start-ticks", "774343", "--period", "0.05", "--run-s", str(session.deadlines.run_s)]
    assert ["mkdir", "-p", f"{agent.root}/export/component"] in commands
    # The watched init process is kept for the TCP sampler (``observe_components``), under a name of the session's
    # own: recipes keep their members in ``watched`` (set before the session's __init__), which it must not reset.
    assert not hasattr(session, "watched")
    assert session.container_roots == {"local": {"component": [4343, "774343"]}}


def test_container_that_exits_before_its_pid_fails_with_its_status(tmp_path, monkeypatch):
    session, agent, launches = measured_session(tmp_path, monkeypatch)
    monkeypatch.setattr(agent, "command", lambda argv, **kw: SimpleNamespace(stdout="0\n"))
    monkeypatch.setattr(session, "process_status", lambda host, name: {"returncode": 125})
    started = time.monotonic()
    with pytest.raises(RuntimeFailure, match="exited with status 125"):
        session.start("local", "component", Docker("app"))
    assert time.monotonic() - started < 1 and [name for name, _ in launches] == ["component"]


def test_unmeasured_components_and_sessions_start_no_watcher(tmp_path, monkeypatch):
    session, _, launches = measured_session(tmp_path, monkeypatch)
    session.start("local", "helper", Docker("app", ("x",), options=("--entrypoint", "/bin/cp"), measured=False))
    assert [name for name, _ in launches] == ["helper"]
    assert launches[0][1][-4:] == ["--entrypoint", "/bin/cp", IMAGE_ID, "x"]
    plain = RunSession((Host("other", LocalTransport()),), tmp_path / "plain")
    agent = plain.agents["other"]
    monkeypatch.setattr(agent, "started", True)
    monkeypatch.setattr(agent, "work_root", "/tmp/ovperf-test")  # As start() resolves it.
    calls = []
    monkeypatch.setattr(agent, "start_process", lambda name, argv, **kw: calls.append(name))
    monkeypatch.setattr(plain.prepared["other"], "docker", lambda: {})
    monkeypatch.setattr(plain.prepared["other"], "image", lambda ref: {"id": IMAGE_ID})
    plain.start("other", "component", Docker("app", ("x",), output="/out"))
    assert calls == ["component"]


def prepared_session(tmp_path, monkeypatch, *, cached, devices, **measure):
    session, agent, _ = measured_session(tmp_path, monkeypatch, **measure)
    session.output.mkdir(parents=True)
    requests, uploads, started = [], [], []
    def request(payload, **kw):
        requests.append(payload)
        return {"sha256": "sha256:" + "c" * 64} if cached or "incoming" in payload else {"missing": True}
    monkeypatch.setattr(agent, "request", request)
    monkeypatch.setattr(agent, "command", lambda argv, **kw: SimpleNamespace(stdout=""))
    monkeypatch.setattr(agent, "put", lambda local, relative: uploads.append((local.read_bytes(), relative)))
    monkeypatch.setattr(session, "start", lambda host, name, launch: started.append((name, launch)))
    monkeypatch.setattr(session, "measured_devices", lambda host: devices)
    session._prepare_measurement()
    return session, requests, uploads, started


@pytest.mark.parametrize("gpm,hz,node_cpu,mig", [(False, "10.0", False, False), (True, "5", False, False),
                                                  (False, "10.0", True, True)])
def test_measurement_builds_the_watcher_on_the_host_and_observes_selected_gpus(tmp_path, monkeypatch, gpm, hz, node_cpu, mig):
    session, requests, uploads, started = prepared_session(
        tmp_path, monkeypatch, cached=False, devices=["GPU-b", "GPU-a", "GPU-a"], gpm=gpm, node_cpu=node_cpu, mig=mig)
    key, archive = watcher_sources()
    # Only a missing build uploads the collector source, and nothing remains locally.
    assert requests == [{"operation": "watcher", "key": key},
                        {"operation": "watcher", "key": key, "incoming": "watcher.tar.gz"}]
    assert uploads == [(archive, "watcher.tar.gz")] and not (session.output / "watcher.tar.gz").exists()
    [(observer, launch)] = started
    assert observer == "device-observer" and isinstance(launch, Process)
    argv = list(launch.argv)
    assert argv[argv.index("--hz") + 1] == hz
    assert [argv[i + 1] for i, v in enumerate(argv) if v == "--gpu"] == ["GPU-a", "GPU-b"]
    # Node CPU and MIG slice memory only on request.
    assert ("--gpm" in argv) is gpm and ("--node-cpu" in argv) is node_cpu and ("--mig" in argv) is mig
    assert argv[argv.index("--deadline") + 1] == str(session.deadlines.run_s) and "--" not in argv
    assert session.result.hosts["local"]["measurement"] == {"launcher_sha256": "sha256:" + "c" * 64,
                                                            "watcher_source": key, "gpus": ["GPU-a", "GPU-b"]}


def test_a_built_watcher_is_reused_and_gpuless_hosts_start_no_observer(tmp_path, monkeypatch):
    _, requests, uploads, started = prepared_session(tmp_path, monkeypatch, cached=True, devices=[])
    assert len(requests) == 1 and uploads == [] and started == []


def clock_session(tmp_path, monkeypatch, exchanged):
    session = RunSession((Host("reference", LocalTransport()), Host("peer", LocalTransport())), tmp_path / "run")
    requests = []

    def request(alias, payload, **kw):
        requests.append((alias, payload["operation"]))
        if payload["operation"] == "clock_listen":
            return {"port": 4242}
        if payload["operation"] == "clock_exchange":
            assert payload["peers"] == {"peer": ["192.0.2.2", 4242]} and payload["reference"] == "reference"
            return exchanged
        return {"monotonic_s": 5.0}
    for alias, agent in session.agents.items():
        monkeypatch.setattr(agent, "request", lambda payload, alias=alias, **kw: request(alias, payload, **kw))
    return session, requests


def test_clock_markers_come_from_the_reference_host_when_every_peer_answers(tmp_path, monkeypatch):
    marker = {"controller_sent_s": 1.0, "node_s": 2.0, "controller_received_s": 1.0002}
    session, requests = clock_session(tmp_path, monkeypatch, {"peer": marker, "reference": marker})
    assert session.clock_markers("reference", {"reference": "192.0.2.1", "peer": "192.0.2.2"})["peer"] == marker
    assert session.clock_method == "reference-host UDP exchange"
    assert requests == [("peer", "clock_listen"), ("reference", "clock_exchange")]


def test_clock_markers_fall_back_to_controller_acknowledgements_as_a_whole(tmp_path, monkeypatch):
    session, _ = clock_session(tmp_path, monkeypatch, {"peer": None, "reference": {"controller_sent_s": 1.0, "node_s": 1.0,
                                                                                  "controller_received_s": 1.1}})
    markers = session.clock_markers("reference", {"reference": "192.0.2.1", "peer": "192.0.2.2"})
    assert session.clock_method.startswith("controller acknowledgement")
    assert all(m["node_s"] == 5.0 and m["controller_received_s"] > m["controller_sent_s"] for m in markers.values())
    with pytest.raises(ValueError):
        session.clock_markers("reference", {"reference": "192.0.2.1"})


def test_clock_tracking_runs_on_the_reference_host_or_falls_back_as_a_whole(tmp_path, monkeypatch):
    marker = {"controller_sent_s": 1.0, "node_s": 2.0, "controller_received_s": 1.0002}
    fallback = "controller acknowledgement (UDP exchange unavailable)"
    cases = (({"peer": marker, "reference": marker}, "reference-host UDP exchange, drift-tracked"),
             ({"peer": None, "reference": marker}, fallback), (RuntimeError("refused"), fallback))
    for index, (first, method) in enumerate(cases):
        session = RunSession((Host("reference", LocalTransport()), Host("peer", LocalTransport())), tmp_path / str(index))
        calls = []

        def request(alias, payload, **kw):
            calls.append((alias, payload.get("operation"), payload.get("phase")))
            if payload["operation"] == "clock_listen":
                return {"port": 4242}
            if payload["operation"] == "clock_track":
                if isinstance(first, Exception):
                    raise first
                return {"first": first} if payload["phase"] == "start" else {"samples": [first, first, first]}
            return {"monotonic_s": 5.0}
        for alias, agent in session.agents.items():
            monkeypatch.setattr(agent, "request", lambda payload, alias=alias, **kw: request(alias, payload, **kw))
        session.clock_track_start("reference", {"reference": "192.0.2.1", "peer": "192.0.2.2"}, period_s=5)
        samples = session.clock_track_stop()
        assert session.clock_method == method
        if isinstance(first, dict) and first["peer"]:
            assert len(samples) == 3 and ("reference", "clock_track", "stop") in calls
        else:
            assert len(samples) == 2 and all(s["peer"]["node_s"] == 5.0 for s in samples)
        # A start that reached the reference is always stopped (a lost reply may hide a running sampler).
        assert ("reference", "clock_track", "stop") in calls


def test_clock_tracking_stop_has_the_budget_of_a_lost_peer_under_default_deadlines(tmp_path, monkeypatch):
    marker = {"controller_sent_s": 1.0, "node_s": 2.0, "controller_received_s": 1.0002}
    session = RunSession((Host("reference", LocalTransport()), Host("peer", LocalTransport())), tmp_path / "run")
    timeouts = {}

    def request(alias, payload, timeout=None, **kw):
        if payload["operation"] == "clock_listen":
            return {"port": 4242}
        timeouts[payload.get("phase")] = timeout
        return {"first": {"peer": marker, "reference": marker}} if payload["phase"] == "start" else {"samples": [{"peer": marker, "reference": marker}], "errors": []}
    for alias, agent in session.agents.items():
        monkeypatch.setattr(agent, "request", lambda payload, alias=alias, **kw: request(alias, payload, **kw))
    session.clock_track_start("reference", {"reference": "192.0.2.1", "peer": "192.0.2.2"}, exchanges=64)
    session.clock_track_stop()
    assert session.clock_end_missing is False  # Older supervisors do not report the final exchange.
    # Start covers one exchange with a silent peer (64 x 0.2 s); stop adds the sampler join and the final one.
    assert timeouts["start"] == pytest.approx(session.deadlines.command_s + 12.8)
    assert timeouts["stop"] == pytest.approx(timeouts["start"] + 30)


def test_clock_tracking_stops_the_reference_when_the_start_reply_is_lost(tmp_path, monkeypatch):
    session = RunSession((Host("reference", LocalTransport()), Host("peer", LocalTransport())), tmp_path / "run")
    calls = []

    def request(alias, payload, **kw):
        calls.append((alias, payload["operation"], payload.get("phase")))
        if payload["operation"] == "clock_listen":
            return {"port": 4242}
        if payload["operation"] == "clock_track" and payload["phase"] == "start":
            raise RuntimeError("timed out waiting for the supervisor")
        return {"monotonic_s": 5.0, "samples": []}
    for alias, agent in session.agents.items():
        monkeypatch.setattr(agent, "request", lambda payload, alias=alias, **kw: request(alias, payload, **kw))
    session.clock_track_start("reference", {"reference": "192.0.2.1", "peer": "192.0.2.2"})
    assert ("reference", "clock_track", "stop") in calls
    assert session.clock_method.startswith("controller acknowledgement")


def test_clock_markers_fall_back_when_a_host_refuses_the_exchange(tmp_path, monkeypatch):
    session, _ = clock_session(tmp_path, monkeypatch, {})
    monkeypatch.setattr(session.agents["peer"], "request", lambda payload, **kw: (_ for _ in ()).throw(
        RuntimeError("'lab-node-1' does not appear to be an IPv4 or IPv6 address"))
        if payload["operation"] == "clock_listen" else {"monotonic_s": 5.0})
    markers = session.clock_markers("reference", {"reference": "192.0.2.1", "peer": "lab-node-1"})
    assert session.clock_method.startswith("controller acknowledgement") and set(markers) == {"reference", "peer"}


@pytest.mark.parametrize("window_s", [5, 30])
def test_network_reads_bracket_any_window_of_five_seconds_within_one_percent(window_s):
    """Counters are read at 20 Hz whatever the resource interval, so short windows still qualify."""
    import random
    from ovperf.multinode.measurements import counter_window
    period = Measure(interval_s=1).network_period_s
    random_offset = random.Random(7)
    for _ in range(200):
        phase = random_offset.uniform(0, period)
        reads = [{"start_ns": round((phase + i * period) * 1e9), "end_ns": round((phase + i * period) * 1e9) + 20_000,
                  "pid": 7, "pid_start_ticks": "1", "counters": {d: {"bytes": i, "packets": i} for d in ("rx", "tx")}}
                 for i in range(int((window_s + 2) / period))]
        start = random_offset.uniform(.5, 1)
        bracket = counter_window(reads, start, start + window_s)
        assert bracket["window_boundary_uncertainty_s"] / window_s <= .01


def test_a_failed_final_clock_exchange_is_reported(tmp_path, monkeypatch):
    marker = {"controller_sent_s": 1.0, "node_s": 2.0, "controller_received_s": 1.0002}
    session = RunSession((Host("reference", LocalTransport()), Host("peer", LocalTransport())), tmp_path / "run")

    def request(alias, payload, **kw):
        if payload["operation"] == "clock_listen":
            return {"port": 4242}
        if payload["phase"] == "start":
            return {"first": {"peer": marker, "reference": marker}}
        return {"samples": [{"peer": marker, "reference": marker}], "errors": ["timed out"], "final": False}
    for alias, agent in session.agents.items():
        monkeypatch.setattr(agent, "request", lambda payload, alias=alias, **kw: request(alias, payload, **kw))
    session.clock_track_start("reference", {"reference": "192.0.2.1", "peer": "192.0.2.2"})
    assert len(session.clock_track_stop()) == 1
    assert session.clock_end_missing is True
    assert session.result.hosts["reference"]["clock_track_errors"] == ["timed out"]


@pytest.mark.parametrize("reply", [RuntimeError("connection reset"), "{not json", {"errors": []}])
def test_a_lost_or_garbled_stop_reply_keeps_the_attempts_clock_evidence(tmp_path, monkeypatch, reply):
    marker = {"controller_sent_s": 1.0, "node_s": 2.0, "controller_received_s": 1.0002}
    session = RunSession((Host("reference", LocalTransport()), Host("peer", LocalTransport())), tmp_path / "run")

    def request(alias, payload, **kw):
        if payload["operation"] == "clock_listen":
            return {"port": 4242}
        if payload["operation"] == "heartbeat":
            return {"monotonic_s": 9.0}
        if payload["phase"] == "start":
            return {"first": {"peer": marker, "reference": marker}}
        if isinstance(reply, Exception):
            raise reply
        return json.loads(reply) if isinstance(reply, str) else reply
    for alias, agent in session.agents.items():
        monkeypatch.setattr(agent, "request", lambda payload, alias=alias, **kw: request(alias, payload, **kw))
    session.clock_track_start("reference", {"reference": "192.0.2.1", "peer": "192.0.2.2"})
    samples = session.clock_track_stop()
    # The start edge from the reference host, then an end edge by controller acknowledgement.
    assert samples[0] == {"peer": marker, "reference": marker} and samples[1]["peer"]["node_s"] == 9.0
    assert session.clock_end_missing and "stop failed" in session.result.hosts["reference"]["clock_track_errors"][0]
