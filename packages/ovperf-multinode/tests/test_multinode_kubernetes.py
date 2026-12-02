# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kubernetes Pods as measured components: finding them, sampling them in their own namespaces, joining their ends."""
import io
import json
import os
import re
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from ovperf.multinode import _coordination_node as node
from ovperf.multinode import kubernetes, tcp
from ovperf.multinode.coordination import RuntimeFailure
from ovperf.multinode.kubernetes import Pod, PodAttempt
from ovperf.multinode.session import MultiNodeAttempt

UID_A = "0a1b2c3d-0000-4000-8000-00000000000a"
UID_B = "0a1b2c3d-0000-4000-8000-00000000000b"


def write(path: Path, header: dict, sockets: list[dict], reads: list[tuple[float, float, list]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [{"header": header}, *({"socket": s} for s in sockets),
             *({"start_ns": int(a * 1e9), "end_ns": int(b * 1e9), "c": c} for a, b, c in reads)]
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")


# -- joining the two ends of a connection --------------------------------------------------------------------------

def test_a_service_client_and_the_server_it_reached_are_one_connection_across_hosts(tmp_path):
    """The client holds the Service's address as its peer, the server the client's own: the client's address joins
    them. The server's other client connects to it directly and is matched by its 4-tuple as before."""
    write(tmp_path / "a/artifacts/tcp/tcp.jsonl", {"period_s": .5}, [
        {"id": 0, "owner": "runtime", "pid": 10, "local": "10.42.0.5:41000", "peer": "10.43.0.9:50051", "netns": 1},
        {"id": 1, "owner": "client", "pid": 11, "local": "10.42.0.6:42000", "peer": "10.42.1.7:50051", "netns": 2}],
        [(9.0, 9.1, [[0, 0, 0], [1, 0, 0]]), (20.0, 20.1, [[0, 500, 50], [1, 70, 7]])])
    write(tmp_path / "b/artifacts/tcp/tcp.jsonl", {"period_s": .5}, [
        {"id": 0, "owner": "server", "pid": 20, "local": "10.42.1.7:50051", "peer": "10.42.0.5:41000", "netns": 3},
        {"id": 1, "owner": "server", "pid": 20, "local": "10.42.1.7:50051", "peer": "10.42.0.6:42000", "netns": 3}],
        [(9.0, 9.1, [[0, 0, 0], [1, 0, 0]]), (20.0, 20.1, [[0, 50, 500], [1, 7, 70]])])
    clock = {"clock_samples": [], "kernels": {"a": "boot", "b": "boot"}}
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], clock, "a", 9.5, 19.5)
    pairs = {(p["source"], p["target"]): (p["bytes"], p["cross_host"]) for p in reduced["pairs"]}
    assert pairs == {("runtime", "server"): (500, True), ("server", "runtime"): (50, True),
                     ("client", "server"): (70, True), ("server", "client"): (7, True)}


def test_a_server_address_shared_by_several_clients_joins_none_of_them_by_translation():
    """Only an address one socket holds and one other sees as its peer is a client's; a server's is many's."""
    owned = {("a", None, "10.0.0.1:80", "10.0.0.2:1"): {"local": "10.0.0.1:80", "peer": "10.0.0.2:1"},
             ("a", None, "10.0.0.1:80", "10.0.0.3:2"): {"local": "10.0.0.1:80", "peer": "10.0.0.3:2"},
             ("b", None, "10.0.0.4:5", "10.0.0.1:80"): {"local": "10.0.0.4:5", "peer": "10.0.0.1:80"},
             ("b", None, "10.0.0.5:6", "10.0.0.1:80"): {"local": "10.0.0.5:6", "peer": "10.0.0.1:80"}}
    ends = tcp._Ends(owned)
    lonely = {"local": "10.0.0.9:7", "peer": "10.0.0.1:80"}  # Its server holds none of its addresses.
    assert ends.translated(lonely) is None


def test_loopback_connections_of_two_pods_on_one_host_stay_in_their_own_namespaces(tmp_path):
    """Two Pods each talk to themselves over 127.0.0.1 with the same ports: each pair is internal to its own Pod."""
    write(tmp_path / "a/artifacts/tcp/tcp.jsonl", {"period_s": .5}, [
        {"id": 0, "owner": "app-0", "pid": 10, "local": "127.0.0.1:5000", "peer": "127.0.0.1:6000", "netns": 1},
        {"id": 1, "owner": "app-0", "pid": 10, "local": "127.0.0.1:6000", "peer": "127.0.0.1:5000", "netns": 1},
        {"id": 2, "owner": "app-1", "pid": 20, "local": "127.0.0.1:5000", "peer": "127.0.0.1:6000", "netns": 2},
        {"id": 3, "owner": "app-1", "pid": 20, "local": "127.0.0.1:6000", "peer": "127.0.0.1:5000", "netns": 2}],
        [(9.0, 9.1, [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]),
         (20.0, 20.1, [[0, 10, 20], [1, 20, 10], [2, 30, 40], [3, 40, 30]])])
    reduced = tcp.reduce_tcp(tmp_path, ["a"], {"clock_samples": []}, "a", 9.5, 19.5)
    assert reduced["pairs"] == [] and reduced["internal"] == {"app-0": 30, "app-1": 70}


# -- the sampler in the owners' namespaces --------------------------------------------------------------------------

def test_a_namespace_sampler_reads_each_owner_namespace_and_counts_every_user(monkeypatch, tmp_path):
    entered = []
    monkeypatch.setattr(node, "owner_namespaces", lambda owners: {101: "/proc/10/ns/net", 202: "/proc/20/ns/net"})

    class Enter:
        def __init__(self, path):
            self.path = path

        def __enter__(self):
            entered.append(self.path)

        def __exit__(self, *_):
            return False
    monkeypatch.setattr(node, "network_namespace", Enter)
    dumps = {"/proc/10/ns/net": [("10.42.0.5:1", "10.42.1.7:2", 7, 0, 5, 6)],
             "/proc/20/ns/net": [("10.42.0.6:3", "10.42.1.7:2", 8, 1000, 9, 9)]}
    monkeypatch.setattr(node, "tcp_diag", lambda: dumps[entered[-1]])
    rows, where = node._tcp_rows({"x": [[10, "1"]]}, namespaces=True)
    assert entered == ["/proc/10/ns/net", "/proc/20/ns/net"] and where == {7: 101, 8: 202}
    assert node._counted(1000, None) and not node._counted(1000, 0)

    out = (tmp_path / "tcp.jsonl").open("w")
    sockets = node._TcpSockets(out)
    changed, count = sockets.counters(rows, {7: (10, "runtime")}, None, where)
    out.close()
    lines = [json.loads(line)["socket"] for line in (tmp_path / "tcp.jsonl").read_text().splitlines()]
    assert count == 1 and len(changed) == 2  # Another user's connection is counted, unowned until attributed.
    assert {"id": 0, "inode": 7, "owner": "runtime", "pid": 10, "local": "10.42.0.5:1", "peer": "10.42.1.7:2",
            "netns": 101} in lines


def test_a_namespace_that_vanishes_between_listing_and_dump_is_skipped(monkeypatch):
    monkeypatch.setattr(node, "owner_namespaces", lambda owners: {101: "/proc/10/ns/net"})

    def gone(path):
        raise FileNotFoundError(path)
    monkeypatch.setattr(node, "network_namespace", gone)
    assert node._tcp_rows({"x": [[10, "1"]]}, namespaces=True) == ([], {})


def test_owner_namespaces_are_those_of_live_roots(monkeypatch):
    import os
    me = [os.getpid(), node.process_start_ticks(os.getpid())]
    found = node.owner_namespaces({"x": [me, [me[0], "0"]], "y": [[2 ** 22 + 1, "1"]]})
    assert list(found.values()) == [f"/proc/{me[0]}/ns/net"]


def namespace_attempt():
    attempt = MultiNodeAttempt.__new__(MultiNodeAttempt)
    attempt.result = SimpleNamespace(hosts={})
    commands = []
    agent = SimpleNamespace(python="python3", script="/r/node.py", root="/r",
                            read=lambda relative, optional=False, timeout=None: '{"start_ns": 1, "end_ns": 2, "c": []}\n',
                            command=lambda argv, input_text=None: commands.append((argv, input_text)))
    attempt.agents, attempt.tcp_owners, attempt.tcp_relays, attempt.tcp_owners_files = {"a": agent}, {}, [], {}
    attempt.processes, attempt.measure, attempt.deadlines = set(), None, SimpleNamespace(run_s=60)
    started = []
    attempt.start = lambda host, name, launch: started.append(launch.argv)
    attempt.process_status = lambda host, name: {"returncode": None}
    attempt.remaining = lambda limit=None: 30
    attempt.wait = lambda predicate, timeout=None: predicate()
    return attempt, started


def test_observe_tcp_in_namespaces_runs_the_sampler_under_sudo_without_a_measure():
    attempt, started = namespace_attempt()
    attempt.observe_tcp("a", {}, follow=True, namespaces=True)
    argv = started[0]
    assert argv[:6] == ("sudo", "-n", "python3", "-I", "/r/node.py", "tcp") and "--owner-namespaces" in argv
    assert argv[argv.index("--period") + 1] == "0.5"  # The default Measure's period: no GPU observation needed.
    # The default Measure traces no flows (root and the whole host's traffic only on request).
    assert "--flows" not in argv and "--uid" not in argv
    assert attempt.flow_paths == {"a": None}
    attempt, started = namespace_attempt()
    attempt.observe_tcp("a", {}, follow=True, namespaces=True, flows=True)
    argv = started[0]
    # Asked for, the tracer runs in the sampler that is root already: no probe, no uid (every user's sockets).
    assert argv[argv.index("--flows") + 1] == "/r/export/flows/flows.jsonl" and "--uid" not in argv
    assert attempt.flow_paths == {"a": "artifacts/flows/flows.jsonl"} and attempt.flow_problems == {}
    with pytest.raises(ValueError, match="group does not apply"):
        namespace_attempt()[0].observe_tcp("a", {}, group="docker", namespaces=True)


def test_pods_traffic_without_flows_is_the_tcp_sampler_alone_and_says_it_was_a_choice():
    attempt, started = namespace_attempt()
    attempt.agents["b"] = attempt.agents["a"]
    attempt.epoch_offset = lambda host: None
    attempt.telemetry = {}
    PodAttempt.start_tcp(attempt, flows=False)
    assert all("--flows" not in argv and argv[:2] == ("sudo", "-n") for argv in started)
    assert attempt.flow_paths == {"a": None, "b": None} and set(attempt.flow_problems.values()) == {kubernetes.FLOWS_OFF}
    assert attempt.result.hosts["a"]["traffic_sampler"] == {"flows": None, "flow_problem": kubernetes.FLOWS_OFF,
                                                            "channels": True, "root": True}
    _, warnings = kubernetes.pod_observation({"flow_problem": attempt.flow_problems})
    assert warnings == []  # Turned off on purpose: nothing went unmeasured that the run asked for.


# -- Pods ------------------------------------------------------------------------------------------------------------

def item(name, uid, phase="Running", node_name="k3s-0", ip="10.42.0.5", component=None):
    return {"metadata": {"name": name, "uid": uid, "labels": {"component": component or name}},
            "spec": {"nodeName": node_name}, "status": {"phase": phase, "podIP": ip}}


def test_pods_are_the_running_ones_the_recipe_names():
    document = {"items": [item("rel-server-0", UID_A, component="server"), item("rel-app-0", UID_B, component="app-0"),
                          item("rel-prepare", "u3", component="skip"), item("rel-pending", "u4", phase="Pending")]}
    pods = kubernetes.pods_from(document, lambda i: None if i["metadata"]["labels"]["component"] == "skip"
                                else i["metadata"]["labels"]["component"])
    assert pods == [Pod("rel-server-0", UID_A, "k3s-0", "10.42.0.5", "server"),
                    Pod("rel-app-0", UID_B, "k3s-0", "10.42.0.5", "app-0")]
    with pytest.raises(ValueError, match="Two Pods are component server"):
        kubernetes.pods_from({"items": [item("a", UID_A), item("b", UID_B)]}, lambda i: "server")


def fake_process(proc: Path, pid: int, ppid: int, ticks: int, cgroup: str):
    (proc / str(pid)).mkdir(parents=True)
    (proc / str(pid) / "cgroup").write_text(f"0::{cgroup}\n")
    (proc / str(pid) / "stat").write_text(f"{pid} (x) S {ppid} " + "0 " * 17 + f"{ticks} 0\n")


def test_pod_roots_are_the_processes_whose_parent_is_outside_the_pod(tmp_path):
    """The sandbox and each container's init are roots (their parents are containerd shims); a container's children
    are not. Both cgroup drivers' spellings of the UID are read."""
    proc = tmp_path / "proc"
    fake_process(proc, 100, 1, 50, "/system.slice/containerd.service")  # A shim, outside every Pod.
    fake_process(proc, 101, 100, 60, f"/docker/abc/kubepods/besteffort/pod{UID_A}/pause1")
    fake_process(proc, 102, 100, 61, f"/docker/abc/kubepods/besteffort/pod{UID_A}/ctr1")
    fake_process(proc, 103, 102, 62, f"/docker/abc/kubepods/besteffort/pod{UID_A}/ctr1")
    fake_process(proc, 201, 100, 70, f"/kubepods.slice/kubepods-pod{UID_B.replace('-', '_')}.slice/cri-x.scope")
    fake_process(proc, 301, 100, 80, "/kubepods/besteffort/pod00000000-0000-4000-8000-000000000999/c")  # Not wanted.
    found = subprocess.run([sys.executable, "-c", kubernetes.POD_ROOTS, str(proc)], input=json.dumps([UID_A, UID_B]),
                           capture_output=True, text=True, check=True).stdout
    roots = {uid: [root[:3] for root in found] for uid, found in json.loads(found).items()}
    assert roots == {UID_A: [[101, "60", None], [102, "61", None]], UID_B: [[201, "70", None]]}


def test_pod_processes_that_cannot_be_read_are_counted_not_dropped(tmp_path):
    """A process that exits while listed is gone; one whose cgroup or stat cannot be read for another reason might
    have been a Pod's root, so the listing says how many there were."""
    proc = tmp_path / "proc"
    fake_process(proc, 101, 1, 60, f"/kubepods/besteffort/pod{UID_A}/ctr1")
    (proc / "102" / "cgroup").mkdir(parents=True)  # Reading it fails, and not because the process is gone.
    (proc / "103").mkdir()  # Gone: its files vanished with it.
    run = lambda: json.loads(subprocess.run([sys.executable, "-c", kubernetes.POD_ROOTS, str(proc)],
                                            input=json.dumps([UID_A]), capture_output=True, text=True, check=True).stdout)
    found = run()
    assert found["unreadable"] == 1 and [root[:2] for root in found[UID_A]] == [[101, "60"]]
    (proc / "102" / "cgroup").rmdir()
    assert "unreadable" not in run()  # Only when there are any, so an earlier reader sees UIDs alone.


def test_unreadable_pod_listings_are_kept_and_warned_about_inside_the_window():
    attempt = PodAttempt.__new__(PodAttempt)
    answers = iter([{UID_A: [[101, "60"]], "unreadable": 2}, {UID_A: [[101, "60"]]}])
    agent = SimpleNamespace(python="python3", command=lambda argv, input_text=None, timeout=None:
                            SimpleNamespace(stdout=json.dumps(next(answers))))
    attempt.agents, attempt.remaining, attempt.unreadable_roots = {"a": agent}, lambda limit=None: 30, {}
    assert attempt.pod_roots("a", [UID_A]) == {UID_A: [[101, "60"]]}
    assert attempt.pod_roots("a", [UID_A]) == {UID_A: [[101, "60"]]}
    [[at, count]] = attempt.unreadable_roots["a"]
    assert count == 2
    document, warnings = kubernetes.pod_observation({"unreadable_roots": attempt.unreadable_roots,
                                                     "start_s": at - 1, "end_s": at + 1})
    assert document["unreadable_roots"] == {"a": {"listings": 1, "max_processes": 2}}
    assert any(w.startswith("a: up to 2 processes could not be read") for w in warnings)
    document, warnings = kubernetes.pod_observation({"unreadable_roots": attempt.unreadable_roots,
                                                     "start_s": at + 1, "end_s": at + 2})
    assert document["unreadable_roots"] == {} and warnings == []  # Before the window: it cost nothing measured.


def test_a_host_without_the_flow_tracer_is_a_warning_naming_why():
    document, warnings = kubernetes.pod_observation({"flows": {"a": None, "b": "artifacts/flows/flows.jsonl"},
                                                     "flow_problem": {"a": "no passwordless sudo"}})
    assert document["flows"] == {"a": None, "b": "artifacts/flows/flows.jsonl"}
    assert warnings == ["a: the eBPF flow tracer did not run (no passwordless sudo); its links are measured by the TCP "
                        "sampler, TCP only: UDP is not measured."]


def pod_attempt():
    attempt = PodAttempt.__new__(PodAttempt)
    attempt.host_of, attempt.pods, attempt.tcp_owners_files = {"k3s-0": "a", "k3s-1": "b"}, {}, {"a": "/r/o", "b": "/r/o"}
    roots = {UID_A: [[101, "60"], [102, "61"]]}  # No container ids: the Pod is one owner, as before.
    attempt.pod_roots = lambda host, uids: {uid: roots[uid] for uid in uids if uid in roots}
    networks, added = [], []
    attempt._sample_network = lambda host, component, sandbox: networks.append((host, component, sandbox))
    attempt.watching, attempt.watch_hz = False, 1.0
    attempt.add_tcp_owners = lambda host, owners: added.append((host, owners))
    return attempt, networks, added


def test_observe_pods_samples_each_new_pod_once_and_leaves_unknown_ones_for_later():
    attempt, networks, added = pod_attempt()
    pods = [Pod("rel-server-0", UID_A, "k3s-0", "10.42.0.5", "server"),
            Pod("rel-app-0", UID_B, "k3s-0", "10.42.0.6", "app-0"),  # Its processes are not found yet.
            Pod("other", "u9", "elsewhere", None, "other")]  # On no host of the attempt.
    assert attempt.observe_pods(pods) == ["server"]
    assert networks == [("a", "server", [101, "60"])] and added == [("a", {"server": [[101, "60"], [102, "61"]]})]
    assert attempt.pods["server"] == {"pod": "rel-server-0", "uid": UID_A, "node": "k3s-0", "ip": "10.42.0.5", "host": "a",
                                      "roots": [[101, "60"], [102, "61"]], "containers": {}, "observed_cids": []}
    assert attempt.observe_pods(pods) == []  # Observed once.


def test_pods_are_observed_only_once_the_tcp_samplers_follow():
    attempt, _, _ = pod_attempt()
    attempt.tcp_owners_files = {}
    with pytest.raises(RuntimeFailure, match="start_tcp"):
        attempt.observe_pods([])


def test_a_pod_attempt_maps_kubernetes_nodes_only_onto_its_own_hosts(tmp_path):
    with pytest.raises(ValueError, match="does not have: c"):
        PodAttempt({"a": None}, tmp_path, deadlines=None, host_of={"k3s-0": "a", "k3s-2": "c"})


def network(path: Path, reads: list[tuple[float, int, int]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"start_ns": int(t * 1e9), "end_ns": int(t * 1e9) + 1000, "pid": 101,
                                        "pid_start_ticks": "60", "counters": {"rx": {"bytes": rx, "packets": 1},
                                                                              "tx": {"bytes": tx, "packets": 1}}}) + "\n"
                                for t, rx, tx in reads))


def test_each_pod_network_is_its_interface_bytes_over_the_window(tmp_path):
    network(tmp_path / "a/artifacts/server/network.jsonl", [(1.0, 0, 0), (5.0, 100, 10), (21.0, 2_000_100, 30_010)])
    pods = {"server": {"host": "a"}, "app-0": {"host": "a"}}  # app-0's sampler left nothing.
    reduced = kubernetes.reduce_pod_network(tmp_path, pods, {"clock_samples": []}, "a", 2.0, 20.0)
    server = reduced["pods"]["server"]
    assert server["counters"]["rx"]["bytes"] == 2_000_100 and server["rates"]["tx"]["MB_per_s"] == pytest.approx(30_010 / 20e6)
    assert len(reduced["failures"]) == 1 and reduced["failures"][0].startswith("app-0:")

    recorded = []
    recorder = SimpleNamespace(record_metric=lambda name, value, unit, description=None: recorded.append((name, value)),
                               record_artifact=lambda *a, **k: recorded.append(("artifact", k["filename"])))
    attempt = SimpleNamespace(pods=pods, output=tmp_path, telemetry={"clock_samples": []})
    problems = kubernetes.record_pod_network(recorder, "bench", 1, attempt, 2.0, 20.0, "a")
    assert ("bench.rep1.component.server.network_rx_bytes", 2_000_100) in recorded
    assert ("artifact", "bench-pod-network-1.json") in recorded and problems[0].startswith("pod network: app-0")


def test_a_pod_born_and_gone_inside_the_window_counts_over_its_own_life(tmp_path):
    # The install opens the window before any Pod exists, and a Pod may end before the window closes.
    network(tmp_path / "a/artifacts/app-00/network.jsonl", [(5.0, 1_000, 100), (10.0, 4_000, 400), (15.0, 11_000, 1_100)])
    network(tmp_path / "a/artifacts/client/network.jsonl", [(7.0, 50, 5)])  # One read only.
    pods = {"app-00": {"host": "a"}, "client": {"host": "a"}}
    reduced = kubernetes.reduce_pod_network(tmp_path, pods, {"clock_samples": []}, "a", 2.0, 20.0)
    app = reduced["pods"]["app-00"]
    assert app["clipped"] and app["observed_s"] == pytest.approx(10.0, abs=1e-5)
    assert app["counters"]["rx"]["bytes"] == 10_000 and app["rates"]["rx"]["MB_per_s"] == pytest.approx(10_000 / 10e6, rel=1e-4)
    assert reduced["failures"] == ["client: 1 network read(s) of the Pod"]
    gone = kubernetes.reduce_pod_network(tmp_path, {"app-00": {"host": "a"}}, {"clock_samples": []}, "a", 16.0, 20.0)
    assert gone["failures"] and "not read inside" in gone["failures"][0]  # Its last read was before the window.


# -- containers ------------------------------------------------------------------------------------------------------

CID = {name: (str(n) * 64)[:64] for n, name in enumerate(("pause", "worker", "helper", "wait", "main"), 1)}
CID_HEX = "c" * 64


@pytest.mark.parametrize("line, cid", [
    # cgroup v2, cgroupfs driver
    (f"0::/kubepods/burstable/pod{UID_A}/{CID_HEX}", CID_HEX),
    # cgroup v2, systemd driver
    (f"0::/kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod{UID_A.replace('-', '_')}.slice/"
     f"cri-containerd-{CID_HEX}.scope", CID_HEX),
    # cgroup v1, both drivers
    (f"4:cpu,cpuacct:/kubepods/besteffort/pod{UID_A}/{CID_HEX}", CID_HEX),
    (f"7:memory:/kubepods.slice/kubepods-pod{UID_A.replace('-', '_')}.slice/docker-{CID_HEX}.scope", CID_HEX),
    (f"0::/kubepods.slice/kubepods-pod{UID_A.replace('-', '_')}.slice/crio-{CID_HEX}.scope", CID_HEX),
    # K3s run in Docker: the node container's cgroup first
    (f"0::/system.slice/docker-{'d' * 64}.scope/kubepods/burstable/pod{UID_A}/{CID_HEX}", CID_HEX),
    (f"0::/docker/{'d' * 64}/kubepods/besteffort/pod{UID_A}/containerd-{CID_HEX}.scope", CID_HEX),
    # The Pod's own cgroup, or a segment that is no container id
    (f"0::/kubepods/burstable/pod{UID_A}", None),
    (f"0::/kubepods/burstable/pod{UID_A}/ctr1", None),
    (f"0::/kubepods/burstable/pod{UID_A}/{CID_HEX}0", None),
])
def test_a_root_carries_the_container_id_its_cgroup_names(tmp_path, line, cid):
    proc = tmp_path / "proc"
    fake_process(proc, 100, 1, 50, "/system.slice/containerd.service")
    (proc / "101").mkdir(parents=True)
    (proc / "101" / "cgroup").write_text(f"12:pids:/\n{line}\n" if not line.startswith("0::") else f"{line}\n")
    (proc / "101" / "stat").write_text("101 (x) S 100 " + "0 " * 17 + "60 0\n")
    found = subprocess.run([sys.executable, "-c", kubernetes.POD_ROOTS, str(proc)], input=json.dumps([UID_A]),
                           capture_output=True, text=True, check=True).stdout
    roots = json.loads(found)
    assert {uid: [root[:3] for root in found] for uid, found in roots.items()} == {UID_A: [[101, "60", cid]]}
    assert roots[UID_A][0][3] == line.split(":", 2)[-1]  # The path that names the Pod, for container_of and evidence.


def pod_item(name, uid, component=None):
    found = item(name, uid, component=component)
    found["spec"]["initContainers"] = [{"name": "wait-ready"}, {"name": "main", "restartPolicy": "Always"}]
    found["spec"]["containers"] = [{"name": "worker-0"}, {"name": "helper-0"}]
    found["status"]["initContainerStatuses"] = [
        {"name": "wait-ready", "containerID": f"containerd://{CID['wait']}", "state": {"terminated": {"exitCode": 0}}},
        {"name": "main", "containerID": f"containerd://{CID['main']}", "state": {"running": {}}}]
    found["status"]["containerStatuses"] = [
        {"name": "worker-0", "containerID": f"containerd://{CID['worker']}", "state": {"running": {}}},
        {"name": "helper-0", "state": {"waiting": {"reason": "ContainerCreating"}}}]  # No id yet.
    return found


def test_a_pod_lists_its_containers_by_id_with_init_and_sidecar():
    [pod] = kubernetes.pods_from({"items": [pod_item("rel-app-0", UID_A)]}, lambda i: "app-00")
    assert pod.containers == {
        CID["wait"]: {"name": "wait-ready", "init": True, "sidecar": False, "running": False},
        CID["main"]: {"name": "main", "init": False, "sidecar": True, "running": True},
        CID["worker"]: {"name": "worker-0", "init": False, "sidecar": False, "running": True}}
    assert kubernetes.container_id("docker://abc") == "abc" and kubernetes.container_id(None) is None


def container_attempt(roots):
    attempt, networks, added = pod_attempt()
    attempt.pod_roots = lambda host, uids: {uid: roots[uid] for uid in uids if uid in roots}
    attempt.watching, attempt.watch_hz = True, 2.0
    commands, started = [], []
    attempt.used = {}  # What CGROUP_CPU answers, by pid.

    attempt.asked = []  # Each CGROUP_CPU call's [pid, ticks] list, with the watchers started before it.

    def command(argv, input_text=None, **_):
        commands.append(argv)
        asked = json.loads(input_text) if input_text and "CLOCK_BOOTTIME" in argv[-1] else []
        if asked:
            attempt.asked.append((asked, len(started)))
        return SimpleNamespace(stdout=json.dumps({str(pid): attempt.used[pid] for pid, _ in asked if pid in attempt.used}))
    attempt.agents = {"a": SimpleNamespace(root="/r", python="python3", command=command)}
    attempt.deadlines, attempt.max_concurrency, attempt.remaining = SimpleNamespace(run_s=600), 4, lambda: 60.0
    attempt.start = lambda host, name, launch: started.append((host, name, launch.argv))
    return attempt, networks, added, started


def test_each_container_is_an_owner_of_its_own_with_a_watcher_and_the_sandbox_stays_the_pods():
    roots = {UID_A: [[101, "60", CID["pause"]], [102, "61", CID["main"]], [103, "62", CID["worker"]]]}
    attempt, networks, added, started = container_attempt(roots)
    pod = kubernetes.pods_from({"items": [pod_item("rel-app-0", UID_A)]}, lambda i: "app-00")[0]
    assert attempt.observe_pods([pod]) == ["app-00"]
    assert networks == [("a", "app-00", [101, "60", CID["pause"]])]  # The sandbox holds the Pod's namespace.
    assert added == [("a", {"app-00": [[101, "60", CID["pause"]]], "app-00.main": [[102, "61", CID["main"]]],
                            "app-00.worker-0": [[103, "62", CID["worker"]]]})]
    piece = lambda cid, pid, ticks: {"cid": CID[cid], "pid": pid, "ticks": ticks, "output": "collector.json"}
    assert attempt.pods["app-00"]["containers"] == {
        "app-00.main": {"name": "main", "init": False, "sidecar": True, "cid": CID["main"],
                        "pieces": [piece("main", 102, "61")]},
        "app-00.worker-0": {"name": "worker-0", "init": False, "sidecar": False, "cid": CID["worker"],
                            "pieces": [piece("worker", 103, "62")]}}
    watch = {name: argv for _, name, argv in started}
    argv = watch[kubernetes.process_name("app-00.main", "watch")]
    assert argv[:3] == ("/.r.tools/launcher", "--target", "102") and argv[argv.index("--start-ticks") + 1] == "61"
    assert argv[argv.index("--output") + 1] == "/r/export/app-00.main/collector.json"
    assert argv[argv.index("--hz") + 1] == "2.0" and argv[argv.index("--deadline") + 1] == "600"
    assert len(started) == 2  # One watcher per container, none on the sandbox.

    # The helper starts later: the next listing names it, and only it is added.
    later = pod_item("rel-app-0", UID_A)
    later["status"]["containerStatuses"][1] = {"name": "helper-0", "containerID": f"containerd://{CID['helper']}",
                                               "state": {"running": {}}}
    roots[UID_A].append([104, "70", CID["helper"]])
    assert attempt.observe_pods(kubernetes.pods_from({"items": [later]}, lambda i: "app-00")) == []
    assert added[1] == ("a", {"app-00.helper-0": [[104, "70", CID["helper"]]]})
    assert "app-00.helper-0" in attempt.pods["app-00"]["containers"] and len(started) == 3
    added.clear()
    assert attempt.observe_pods(kubernetes.pods_from({"items": [later]}, lambda i: "app-00")) == [] and added == []


def test_a_container_not_listed_yet_waits_for_the_listing_that_names_it():
    roots = {UID_A: [[101, "60", CID["pause"]], [102, "61", CID["main"]]]}
    attempt, _, added, started = container_attempt(roots)
    early = pod_item("rel-app-0", UID_A)
    early["status"]["initContainerStatuses"] = []
    early["status"]["containerStatuses"] = []
    attempt.observe_pods(kubernetes.pods_from({"items": [early]}, lambda i: "app-00"))
    assert added == [("a", {"app-00": [[101, "60", CID["pause"]]]})] and started == []
    attempt.observe_pods(kubernetes.pods_from({"items": [pod_item("rel-app-0", UID_A)]}, lambda i: "app-00"))
    assert added[1] == ("a", {"app-00.main": [[102, "61", CID["main"]]]}) and len(started) == 1


def test_without_the_watcher_containers_are_owners_but_unwatched():
    roots = {UID_A: [[101, "60", CID["pause"]], [102, "61", CID["main"]]]}
    attempt, _, added, started = container_attempt(roots)
    attempt.watching = False
    attempt.observe_pods(kubernetes.pods_from({"items": [pod_item("rel-app-0", UID_A)]}, lambda i: "app-00"))
    assert "app-00.main" in added[0][1] and started == []


def test_process_names_are_identifiers_unique_per_owner():
    names = {kubernetes.process_name(owner, "watch") for owner in ("a.b", "a-b", "x" * 60, "x" * 61)}
    assert len(names) == 4 and kubernetes.process_name("server", "watch") == "server-watch"


def collector(path: Path, origin: float, cpu: list, rss: list, *, hz: float = 1.0, cores: float | None = 8.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "metadata": {"runtime.monotonic_origin_s": str(origin)},
        "hardware": {"cpu": {"effective_cores": cores}} if cores else {},
        "sampling": {"metric_config": [{"name": kubernetes.CONTAINER_CPU, "hz": hz},
                                       {"name": kubernetes.CONTAINER_RAM, "hz": hz}]},
        "series": [{"name": kubernetes.CONTAINER_CPU, "t": [t for t, _ in cpu], "v": [v for _, v in cpu]},
                   {"name": kubernetes.CONTAINER_RAM, "t": [t for t, _ in rss], "v": [v for _, v in rss]}]}))


def test_sum_series_counts_each_series_only_while_it_lives():
    a = [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]
    b = [[1.1, 2.0], [2.1, 2.0]]  # Starts later and ends earlier, read a little after the grid.
    assert kubernetes.sum_series([a, b], 1.0) == [[0.0, 1.0], [1.0, 1.0], [2.0, 3.0], [3.0, 1.0]]
    assert kubernetes.sum_series([[[0.0, 5.0]], [[10.0, 1.0]]], 1.0) == [[0.0, 5.0], [10.0, 1.0]]  # Gaps count nothing.
    assert kubernetes.sum_series([], 1.0) == []


def test_pod_resources_are_its_containers_cgroups_on_the_reference_clock(tmp_path):
    root = tmp_path / "multinode"
    # The collector stamps seconds from its own start; its origin puts them on the host's monotonic clock.
    collector(root / "a/artifacts/app-00.main/collector.json", 1000.0, [(0, .25), (1, .5), (2, None), (3, .5)],
              [(0, 1e9), (1, 2e9), (3, 2e9)], cores=8.0)
    collector(root / "a/artifacts/app-00.worker/collector.json", 1001.0, [(0, .1), (1, .1)], [(0, 5e8), (1, 5e8)], cores=2.0)
    collector(root / "b/artifacts/server.main/collector.json", 50.0, [(0, .5)], [(0, 1e8)])
    pods = {"app-00": {"host": "a", "containers": {"app-00.main": {}, "app-00.worker": {}, "app-00.gone": {}}},
            "server": {"host": "b", "containers": {"server.main": {}}},
            "old": {"host": "a"}}  # Observed before containers were: nothing to reduce.
    reduced = kubernetes.reduce_pod_resources(root, pods, {"clock_samples": []}, "a")
    main = reduced["containers"]["app-00.main"]
    assert main["cpu_cores"] == [[1000.0, 2.0], [1001.0, 4.0], [1003.0, 4.0]]  # A failed read is left out.
    assert main["ram_bytes"][1] == [1001.0, 2e9] and main["effective_cores"] == 8.0 and main["pod"] == "app-00"
    assert reduced["containers"]["app-00.worker"]["cpu_cores"] == [[1001.0, .2], [1002.0, .2]]
    total = reduced["pods"]["app-00"]
    assert total["cpu_cores"] == [[1000.0, 2.0], [1001.0, 4.2], [1002.0, 4.2]] + [[1003.0, 4.0]]
    assert total["ram_bytes"][1] == [1001.0, 2.5e9]
    assert "old" not in reduced["pods"] and any(f.startswith("app-00.gone:") for f in reduced["failures"])
    assert any(f.startswith("server:") for f in reduced["failures"])  # Host b has no clock samples against a.


def test_a_peer_container_is_placed_through_the_clock_model(tmp_path):
    root = tmp_path / "multinode"
    collector(root / "b/artifacts/server.main/collector.json", 50.0, [(0, .5), (1, .5)], [(0, 1e8), (1, 1e8)])
    pods = {"server": {"host": "b", "containers": {"server.main": {}}}}
    clock = {"kernels": {"a": "k", "b": "k"}}  # One machine: one monotonic clock.
    reduced = kubernetes.reduce_pod_resources(root, pods, clock, "a")
    assert reduced["containers"]["server.main"]["cpu_cores"] == [[50.0, 4.0], [51.0, 4.0]]
    collector(root / "b/artifacts/server.main/collector.json", 50.0, [(0, .5)], [(0, 1e8)], cores=None)
    assert "effective_cores" in kubernetes.reduce_pod_resources(root, pods, clock, "a")["failures"][0]


def test_pod_resources_are_placed_on_the_reference_hosts_epoch(tmp_path):
    root = tmp_path / "multinode"
    collector(root / "a/artifacts/app-00.main/collector.json", 1000.0, [(0, .25), (1, .5)], [(0, 1e9), (1, 3e9)])
    pods = {"app-00": {"host": "a", "containers": {"app-00.main": {}}}, "server": {"host": "a"}}
    evidence = {"output": str(root), "pods": pods, "reference": "a", "end_s": 2000.0,
                "telemetry": {"clock_samples": [], "epoch_offset_s": {"a": 1.7e9}}}
    found = kubernetes.pod_resources(evidence)
    assert found["clock"] == "epoch"
    assert found["containers"]["app-00.main"]["cpu_cores"] == [[1.7e9 + 1000.0, 2.0], [1.7e9 + 1001.0, 4.0]]
    assert found["pods"]["app-00"]["ram_bytes"] == [[1.7e9 + 1000.0, 1e9], [1.7e9 + 1001.0, 3e9]]
    assert kubernetes.resource_means(found) == {"app-00.main": {"cpu_cores": 3.0, "ram_bytes": 2e9},
                                                "app-00": {"cpu_cores": 3.0, "ram_bytes": 2e9}}
    series = {s["id"]: s for s in kubernetes.resource_series(found, ["app-00", "app-00.main", "server"], 1.7e9 + 999.0)}
    assert series["component.app-00.main.cpu"]["points"] == [[1.0, 2.0], [2.0, 4.0]]  # Cores used, not a share.
    assert series["component.app-00.main.cpu"]["unit"] == series["component.app-00.cpu"]["unit"] == "cores"
    assert series["component.app-00.ram"]["points"] == [[1.0, 1.0], [2.0, 3.0]]  # GB
    assert "unit" not in series["component.app-00.ram"]
    assert series["component.app-00.cpu"]["scope"] == kubernetes.POD_SCOPE["cpu"] and len(series) == 4
    del evidence["telemetry"]["epoch_offset_s"]
    unanchored = kubernetes.pod_resources(evidence)
    assert unanchored["clock"] == "monotonic" and "no epoch anchor" in unanchored["failures"][-1]
    assert kubernetes.pod_resources({**evidence, "pods": {"server": {"host": "a"}}}) is None


def test_start_tcp_reads_each_hosts_epoch_anchor():
    attempt, _, _ = pod_attempt()
    attempt.agents = {"a": SimpleNamespace(python="python3", command=lambda argv, **_: SimpleNamespace(stdout="1700000000.5\n")),
                      "b": SimpleNamespace(python="python3", command=lambda argv, **_: (_ for _ in ()).throw(RuntimeError("gone")))}
    attempt.telemetry, attempt.remaining = {}, lambda limit=None: 30
    attempt.observe_tcp = lambda *a, **k: None
    attempt.start_tcp()
    assert attempt.telemetry["epoch_offset_s"] == {"a": 1700000000.5, "b": None}


def test_a_pods_containers_become_components_of_the_setup():
    pods = [{"id": "app-00", "kind": "app", "host": "node-a", "gpu_ids": ["node-a:3"]},
            {"id": "server", "kind": "compute", "host": "node-a", "gpu_ids": []}]
    document = {"items": [pod_item("rel1-app-0-x", UID_A), {"metadata": {"name": "rel1-prepare-y"},
                                                               "spec": {"containers": [{"name": "prepare"}]}}]}
    observed = {"server": {"containers": {"server.main": {"name": "main", "init": False, "sidecar": False, "cid": "c"},
                                          "server.wait": {"name": "wait", "init": True, "sidecar": False, "cid": "d"}}}}
    added = kubernetes.container_components(
        pods, {"rel1-app-0-x": "app-00"}, document=document, observed=observed, gpu_owners={"app-00.main"},
        metric_names=lambda name: {"cpu_cores": f"p.component.{name}.cpu_cores"})
    assert pods[0]["containers"] == ["app-00.main", "app-00.worker-0", "app-00.helper-0", "app-00.wait-ready"]
    assert pods[1]["containers"] == ["server.main", "server.wait"]
    main = next(c for c in added if c["id"] == "app-00.main")
    assert main == {"id": "app-00.main", "label": "main", "pod": "app-00", "host": "node-a", "kind": "container", "role": "main",
                    "init": False, "gpu_ids": ["node-a:3"], "cpu_scope": kubernetes.CONTAINER_CPU_SCOPE,
                    "metrics": {"cpu_cores": "p.component.app-00.main.cpu_cores"}}
    worker = next(c for c in added if c["id"] == "app-00.worker-0")
    assert worker["role"] == "worker" and worker["gpu_ids"] == [] and not worker["init"]
    assert next(c for c in added if c["id"] == "app-00.wait-ready")["init"]
    assert len(pods) == 2 + 6 and not any(c.get("pod") == "prepare" for c in pods)  # A Job mapped to nothing has none.
    assert kubernetes.gpu_holders({"gpu": {"a": {"instances": {"app-00.main": ["gpu3"], "server.main": []}}}}) == {"app-00.main"}


def test_two_containers_of_one_pod_talking_over_loopback_are_a_pair_and_an_edge(tmp_path):
    """Containers of a Pod share its network namespace: their loopback connection joins two owners, not one."""
    write(tmp_path / "a/artifacts/tcp/tcp.jsonl", {"period_s": .5}, [
        {"id": 0, "owner": "app-00.worker-0", "pid": 10, "local": "127.0.0.1:5000", "peer": "127.0.0.1:6000", "netns": 1},
        {"id": 1, "owner": "app-00.helper-0", "pid": 11, "local": "127.0.0.1:6000", "peer": "127.0.0.1:5000", "netns": 1},
        {"id": 2, "owner": "app-01.worker-1", "pid": 20, "local": "127.0.0.1:5000", "peer": "127.0.0.1:6000", "netns": 2},
        {"id": 3, "owner": "app-01", "pid": 21, "local": "127.0.0.1:6000", "peer": "127.0.0.1:5000", "netns": 2}],
        [(9.0, 9.1, [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]),
         (20.0, 20.1, [[0, 100, 900], [1, 900, 100], [2, 7, 0], [3, 0, 7]])])
    reduced = tcp.reduce_tcp(tmp_path, ["a"], {"clock_samples": []}, "a", 9.5, 19.5)
    pairs = {(p["source"], p["target"]): (p["bytes"], p["cross_host"]) for p in reduced["pairs"]}
    assert pairs == {("app-00.worker-0", "app-00.helper-0"): (100, False),
                     ("app-00.helper-0", "app-00.worker-0"): (900, False),
                     ("app-01.worker-1", "app-01"): (7, False)}  # A container and its Pod's own (sandbox) owner.
    edges = tcp.tcp_edges("p", {1: reduced["pairs"]})
    assert {(e["source"], e["target"]) for e in edges} >= {("app-00.worker-0", "app-00.helper-0")}
    assert all("__" not in e["source"] + e["target"] for e in edges)


# -- launching a release ---------------------------------------------------------------------------------------------

needs_sh = pytest.mark.skipif(shutil.which("sh") is None or shutil.which("bash") is None, reason="needs a shell")


def test_a_printed_install_is_read_with_its_timeout():
    text = "noise\nhelm install local1 /p/chart \\\n  -f output/a.yaml \\\n  --wait --wait-for-jobs --timeout 310m\n"
    assert kubernetes.printed_install(text) == (["/p/chart", "-f", "output/a.yaml", "--wait", "--wait-for-jobs",
                                                 "--timeout", "310m"], 310 * 60)
    assert kubernetes.printed_install("helm install x /p/chart -f a.yaml\nmore") == (["/p/chart", "-f", "a.yaml"], None)
    with pytest.raises(ValueError, match="setup.py printed no helm install"):
        kubernetes.printed_install("nothing", "setup.py")
    with pytest.raises(ValueError, match="unreadable --timeout"):
        kubernetes.printed_install("helm install x c --timeout soon")
    assert kubernetes.chart_install("c/", values=["v.yaml"], timeout_s=90) == (
        ["c/", "-f", "v.yaml", "--wait", "--wait-for-jobs", "--timeout", "90s"], 90)


def test_overrides_go_last_and_a_key_the_caller_names_stays_a_string():
    overrides = (("a", "2"), ("b.c", "x"), ("app.env.FLAG", "1"), ("my_env.x", "1"))
    helm = kubernetes.with_overrides(["chart/", "--set", "a=1"], overrides, strings=re.compile(r"(^|\.)env\."))
    assert helm == ["chart/", "--set", "a=1", "--set", "a=2", "--set", "b.c=x",
                    "--set-string", "app.env.FLAG=1", "--set", "my_env.x=1"]


def test_overrides_guess_no_string_keys_without_a_rule():
    helm = kubernetes.with_overrides(["chart/"], (("a.environment.X", "1"), ("b", "2")))
    assert helm == ["chart/", "--set", "a.environment.X=1", "--set", "b=2"]


def fake_tools(tmp_path, **scripts):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for tool, body in scripts.items():
        (bin_dir / tool).write_text(f"#!/bin/sh\n{body}\n")
        (bin_dir / tool).chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}


@needs_sh
@pytest.mark.parametrize("conditions, rc, said", [("Complete=True ", 0, "completed"), ("Failed=True ", 1, "failed")])
def test_an_install_that_does_not_wait_is_followed_through_its_job(tmp_path, conditions, rc, said):
    env = fake_tools(tmp_path, helm=f'echo "$@" > {tmp_path}/helm-args', kubectl=f"""
n=$(cat {tmp_path}/looks 2>/dev/null || echo 0); echo $((n + 1)) > {tmp_path}/looks
[ "$n" = 0 ] && {{ echo 'Error from server (NotFound): jobs.batch "r-finalize" not found' >&2; exit 1; }}
[ "$n" = 1 ] && exit 0
printf '{conditions}'""")
    script = kubernetes.install_script("r", ["/p/chart", "-f", "a b.yaml"], follow_job="r-finalize", tag="t", poll_s=0)
    done = subprocess.run(["sh", "-c", script], capture_output=True, text=True, timeout=30, env=env)
    assert done.returncode == rc and f"[t] r: the finalize Job {said}" in done.stdout
    assert shlex.split((tmp_path / "helm-args").read_text()) == ["install", "r", "/p/chart", "-f", "a", "b.yaml", "--debug"]
    assert (tmp_path / "looks").read_text().strip() == "3"


@needs_sh
def test_a_failed_install_does_not_wait_for_its_job(tmp_path):
    env = fake_tools(tmp_path, helm="exit 7", kubectl=f"touch {tmp_path}/looked")
    script = kubernetes.install_script("r", ["/p/chart"], follow_job="r-finalize")
    assert subprocess.run(["sh", "-c", script], capture_output=True, timeout=30, env=env).returncode == 7
    assert not (tmp_path / "looked").exists()
    assert kubernetes.install_script("r", ["/p/chart", "--wait"]) == "helm install r /p/chart --wait --debug\n"


@needs_sh
def test_stale_releases_and_their_pods_are_removed(tmp_path):
    calls = tmp_path / "calls"
    env = fake_tools(tmp_path, helm=f'if [ "$1" = list ]; then printf "run-1\\nother\\n"; else echo helm "$@" >> {calls}; fi',
                     kubectl=f'if [ "$1" = get ]; then printf "run-2\\nrun-2\\nnginx\\n"; else echo kubectl "$@" >> {calls}; fi')
    subprocess.run(["bash", "-c", kubernetes.stale_releases_script("^run-[0-9]+$", label="team/app", wait_s=5)], env=env, check=True)
    assert calls.read_text().splitlines() == ["helm uninstall run-1 --wait",
                                              "kubectl wait --for=delete pod -l team/app=run-2 --timeout=5s"]
    assert r"{.metadata.labels.app\.kubernetes\.io/instance}{" + '"\\n"}' in kubernetes.stale_releases_script("x")


@needs_sh
def test_a_stale_release_pattern_and_label_are_data_not_shell_source(tmp_path):
    calls, marker = tmp_path / "calls", tmp_path / "marker"
    env = fake_tools(tmp_path, helm=f'if [ "$1" = list ]; then printf "it\'s-1\\nother\\n"; else echo helm "$@" >> {calls}; fi',
                     kubectl=f'if [ "$1" = get ]; then printf "it\'s-2\\n"; else echo kubectl "$@" >> {calls}; fi')
    pattern = f"^it's-[0-9]+$|$(touch {marker})"
    subprocess.run(["bash", "-c", kubernetes.stale_releases_script(pattern, label="team/app's", wait_s=5)], env=env, check=True)
    assert not marker.exists()  # Never evaluated.
    assert calls.read_text().splitlines() == ["helm uninstall it's-1 --wait",
                                              "kubectl wait --for=delete pod -l team/app's=it's-2 --timeout=5s"]


def test_an_install_can_leave_the_chart_values_out_of_its_log():
    assert kubernetes.install_script("r", ["/p/chart"], debug=False) == "helm install r /p/chart\n"
    assert kubernetes.install_script("r", ["/p/chart"]).endswith(" --debug\n")  # Unchanged by default.


@needs_sh
def test_a_release_is_collected_then_uninstalled(tmp_path):
    calls = tmp_path / "calls"
    env = fake_tools(tmp_path, helm=f'echo helm "$@" >> {calls}', kubectl=f"""echo kubectl "$@" >> {calls}
case "$*" in
  "get pods -o name -l app.kubernetes.io/instance=r") echo pod/r-a ;;
  "get pod/r-a -o jsonpath="*) echo "wait main" ;;
  logs*) echo "[pod/r-a/$4] 2026-11-17T00:00:00Z line" ;;
  *) echo "{{}}" ;;
esac""")
    script = kubernetes.collect_script("r", before_uninstall="echo before >> calls", after_uninstall="echo after >> calls")
    subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env, check=True)
    assert {"pods.txt", "pods.json", "events.txt", "services.json", "logs-r-a.log"} <= {p.name for p in tmp_path.iterdir()}
    assert (tmp_path / "logs-r-a.log").read_text().splitlines() == ["[pod/r-a/wait] 2026-11-17T00:00:00Z line",
                                                                     "[pod/r-a/main] 2026-11-17T00:00:00Z line"]
    lines = calls.read_text().splitlines()
    assert "kubectl get pods -l app.kubernetes.io/instance=r -o json" in lines
    assert lines.index("before") < lines.index("helm status r") < lines.index("helm uninstall r --wait") < lines.index("after")


PODS = {"items": [
    {"metadata": {"name": "r-app-0-abc"}, "status": {"initContainerStatuses": [{"name": "wait", "state": {"terminated": {"exitCode": 1, "reason": "Error"}}}]}},
    {"metadata": {"name": "r-app-1-def"}, "status": {"initContainerStatuses": [{"name": "wait", "state": {"terminated": {"exitCode": 1, "reason": "Error"}}}]}},
    {"metadata": {"name": "r-compute-xyz"}, "status": {"containerStatuses": [{"name": "main", "state": {"waiting": {"reason": "CrashLoopBackOff"}},
                                                                              "lastState": {"terminated": {"exitCode": 139, "reason": "Error"}}}]}},
    {"metadata": {"name": "r-prep-q"}, "status": {"containerStatuses": [{"name": "main", "state": {"terminated": {"exitCode": 0, "reason": "Completed"}}}]}},
    {"metadata": {"name": "r-app-3-bb"}, "spec": {"nodeName": "n1"},
     "status": {"containerStatuses": [{"name": "main", "state": {"terminated": {"exitCode": 128, "reason": "StartError",
                                                                                "message": "no such device: nvidia.com/gpu=4"}}}]}}]}


def kubectl_answers(monkeypatch, pods, logs="boom: cannot open /workspace\n", rows=""):
    seen = []

    def fake(argv, **kwargs):
        seen.append((argv, kwargs.get("env")))
        out = json.dumps(pods) if "json" in argv else rows if "--no-headers" in argv else logs
        return SimpleNamespace(returncode=0, stdout=out, stderr="")
    monkeypatch.setattr(kubernetes.subprocess, "run", fake)
    return seen


def test_failing_containers_are_found_and_explained_once_per_kind(monkeypatch):
    seen = kubectl_answers(monkeypatch, PODS)
    failed = kubernetes.failed_containers("r", env={"KUBECONFIG": "/k"})
    assert [(p, c, code) for p, c, code, _, _ in failed] == [("r-app-0-abc", "wait", 1), ("r-app-1-def", "wait", 1),
                                                             ("r-compute-xyz", "main", 139), ("r-app-3-bb", "main", 128)]
    assert seen[0][0][-2:] == ["-l", "app.kubernetes.io/instance=r"] and seen[0][1]["KUBECONFIG"] == "/k"
    report = kubernetes.crash_report("r", failed, tag="t")
    assert report.count("--- ") == 3 and "[t] --- r-app-0-abc/wait: exit 1" in report
    assert "r-compute-xyz/main: exit 139" in report and "boom: cannot open /workspace" in report
    # One that never started is a kind apart from one that was killed, with the runtime's message.
    assert "r-app-3-bb/main: exit 128 StartError on n1 no such device: nvidia.com/gpu=4" in report


def test_a_failed_install_reports_its_failing_containers(monkeypatch, capsys):
    kubectl_answers(monkeypatch, {"items": [PODS["items"][2]]}, logs="RuntimeError: lost its policy\n")
    out = io.BytesIO()
    kubernetes.report_failing("r", out, tag="t")
    assert "[t] helm install failed" in out.getvalue().decode() and "lost its policy" in capsys.readouterr().out
    kubectl_answers(monkeypatch, {"items": []})
    quiet = io.BytesIO()
    kubernetes.report_failing("r", quiet)
    assert quiet.getvalue() == b""


def test_progress_counts_pod_phases_and_quotes_the_chosen_pod(monkeypatch):
    kubectl_answers(monkeypatch, {}, logs="frame 120\n", rows="r-app-0 2/2 Running 0 1h\nr-compute 1/1 Running 0 1h\nr-prep 0/1 Completed 0 1h\n")
    assert kubernetes.progress_line("r", quoted=lambda pod: "-app-" in pod) == "pods 1 Completed, 2 Running; r-app-0: frame 120"
    assert kubernetes.progress_line("r") == "pods 1 Completed, 2 Running"


def run(tmp_path, script, **kwargs):
    log = tmp_path / "install.log"
    code = kubernetes.run_release(["sh", "-s"], script.encode(), log, release="r", tag="t", poll_s=0.05,
                                  **{"timeout_s": 30, "crash_looks": None, **kwargs})
    return code, log.read_text()


@needs_sh
def test_run_release_returns_the_installs_own_exit(tmp_path, monkeypatch):
    kubectl_answers(monkeypatch, {"items": []})
    assert run(tmp_path, "echo installed\n") == (0, "installed\n")
    assert run(tmp_path, "exit 3\n")[0] == 3


@needs_sh
def test_run_release_stops_an_install_at_its_limit(tmp_path, capsys):
    code, log = run(tmp_path, "sleep 30\n", timeout_s=0.2, limit="install_timeout_minutes")
    assert code == kubernetes.TIMED_OUT_RC and "(install_timeout_minutes)" in log and "[t] r: stopped after" in capsys.readouterr().out


@needs_sh
def test_run_release_stops_an_install_whose_pods_keep_failing(tmp_path, monkeypatch):
    kubectl_answers(monkeypatch, PODS)
    code, log = run(tmp_path, "sleep 30\n", progress_s=0.05, crash_looks=2)
    assert code == kubernetes.CRASHED_RC and "[t] pods are failing; stopping helm install" in log and "[t] --- r-app-0-abc" in log


@needs_sh
def test_a_check_of_the_callers_stops_the_install_with_its_code(tmp_path):
    looks = []

    def watchdog(out):
        looks.append(1)
        if len(looks) == 1:
            out.write(b"watchdog: stopping\n")
        return 125 if len(looks) >= 3 else None
    code, log = run(tmp_path, "sleep 30\n", checks=((0.01, watchdog),))
    assert code == 125 and "watchdog: stopping" in log and len(looks) == 3


@needs_sh
def test_a_done_condition_follows_an_install_that_returned(tmp_path):
    polls = iter([None, None, 0])
    assert run(tmp_path, "true\n", done=lambda: next(polls))[0] == 0
    assert run(tmp_path, "exit 4\n", done=lambda: pytest.fail("a failed install is not followed"))[0] == 4
    assert run(tmp_path, "true\n", done=lambda: 9)[0] == 9


def test_release_pods_lists_the_release_and_names_them_by_the_callers_map(monkeypatch):
    item_a, item_b = item("r-server-0", UID_A), item("r-other", UID_B)
    seen = kubectl_answers(monkeypatch, {"items": [item_a, item_b]})
    pods = kubernetes.release_pods("r", lambda document: {"r-server-0": "server"}, env={"KUBECONFIG": "/k"})
    assert [p.component for p in pods] == ["server"] and seen[0][0][:5] == ["kubectl", "get", "pods", "-l", "app.kubernetes.io/instance=r"]
    monkeypatch.setattr(kubernetes.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="refused"))
    with pytest.raises(OSError, match="refused"):
        kubernetes.release_pods("r", lambda document: {})


class FakeSession:
    def __init__(self, fail_start=False):
        self.output, self.telemetry, self.tcp_owners, self.tcp_relays = Path("/out"), {"x": 1}, {"a": {}}, []
        self.pods, self.watch_problem, self.edges, self.fail_start, self.exited = {"server": {"host": "a"}}, None, [], fail_start, False

    def __enter__(self):
        return self

    def clock_edge(self, edge, reference):
        self.edges.append((edge, reference))

    def start_tcp(self, flows=None):
        if self.fail_start:
            raise RuntimeError("no sudo")
        self.tcp_owners_files, self.flows_asked = {"a": "/o"}, flows
        self.flow_paths, self.flow_problems = {"a": "artifacts/flows/flows.jsonl"}, {}

    def observe_pods(self, pods):
        return []

    def __exit__(self, *_):
        self.exited = True


def test_observe_release_brackets_the_block_and_keeps_its_evidence(tmp_path, monkeypatch):
    session, ran = FakeSession(), []
    with kubernetes.observe_release(lambda: session, lambda: [], tmp_path / "e.json", reference="a", tag="t"):
        ran.append(session.edges[:])
    assert ran == [[("start", "a")]] and session.edges == [("start", "a"), ("end", "a")] and session.exited
    evidence = json.loads((tmp_path / "e.json").read_text())
    assert evidence["pods"] == {"server": {"host": "a"}} and evidence["reference"] == "a" and evidence["problem"] is None
    assert evidence["start_s"] <= evidence["end_s"] and evidence["output"] == "/out"
    # Which hosts ran the eBPF flow tracer, and why one did not: the run's traffic sources are read from here.
    assert evidence["flows"] == {"a": "artifacts/flows/flows.jsonl"} and evidence["flow_problem"] == {}
    assert evidence["unreadable_roots"] == {} and session.flows_asked is None


def test_observe_release_passes_the_flows_choice_to_its_samplers(tmp_path):
    session = FakeSession()
    with kubernetes.observe_release(lambda: session, lambda: [], tmp_path / "e.json", reference="a", flows=False):
        pass
    assert session.flows_asked is False


def test_observe_release_never_fails_the_block(tmp_path, capsys):
    ran = []
    with kubernetes.observe_release(lambda: (_ for _ in ()).throw(RuntimeError("no hosts")), lambda: [], tmp_path / "e.json",
                                    reference="a", tag="t"):
        ran.append(1)
    assert ran and not (tmp_path / "e.json").exists() and "[t] the Pods' traffic is not measured: no hosts" in capsys.readouterr().out
    session = FakeSession(fail_start=True)
    with kubernetes.observe_release(lambda: session, lambda: [], tmp_path / "e.json", reference="a"):
        ran.append(2)
    evidence = json.loads((tmp_path / "e.json").read_text())
    assert ran == [1, 2] and evidence["problem"] == "the samplers did not start: no sudo" and evidence["start_s"] is None
    assert session.edges == [("start", "a")]  # No end edge without a start.


def test_a_root_is_its_container_by_the_id_its_status_reports_wherever_the_path_puts_it():
    """The id Kubernetes reports, found in the cgroup path whatever the runtime and driver wrap it in."""
    cid = "c" * 64
    containers = {cid: {"name": "helper"}}
    assert kubernetes.container_of([1, "1", None, f"/x/kubepods/pod{UID_A}/k3s-{cid}-task.v2"], containers) == cid
    assert kubernetes.container_of([1, "1", cid, None], containers) == cid
    assert kubernetes.container_of([1, "1", None, f"/x/kubepods/pod{UID_A}/{'d' * 64}"], containers) is None
    assert kubernetes.container_of([1, "1"], containers) is None


def test_the_observation_says_which_pods_were_left_whole_and_why():
    evidence = {"pods": {"app-00": {"pod": "p0", "uid": UID_A, "host": "a", "roots": [[1, "1"], [2, "2"]],
                                    "containers": {}, "cgroups": {"1": "/odd/layout/pod-x/abc"}},
                         "server": {"pod": "p1", "uid": UID_B, "host": "a", "roots": [[3, "3"]],
                                    "containers": {"server.compute": {"name": "compute"}}}},
                "watch_problem": "no C compiler"}
    document, warnings = kubernetes.pod_observation(evidence)
    assert document["pods"]["app-00"]["roots"] == 2 and document["pods"]["server"]["containers"] == ["server.compute"]
    assert any("app-00" in w and "/odd/layout/pod-x/abc" in w for w in warnings)
    assert any("no C compiler" in w for w in warnings) and not any(w.startswith("server") for w in warnings)


def test_a_restarted_container_gets_a_watcher_of_its_own_and_the_earlier_one_keeps_its_file():
    roots = {UID_A: [[101, "60", CID["pause"]], [102, "61", CID["main"]], [103, "62", CID["worker"]]]}
    attempt, _, added, started = container_attempt(roots)
    attempt.observe_pods(kubernetes.pods_from({"items": [pod_item("rel-app-0", UID_A)]}, lambda i: "app-00"))
    # The worker restarts: a new container id, a new init process; the status lists only the new one.
    restarted = pod_item("rel-app-0", UID_A)
    new = "e" * 64
    restarted["status"]["containerStatuses"][0]["containerID"] = f"containerd://{new}"
    roots[UID_A] = [root for root in roots[UID_A] if root[0] != 103] + [[105, "90", new]]
    added.clear()
    attempt.observe_pods(kubernetes.pods_from({"items": [restarted]}, lambda i: "app-00"))
    assert added == [("a", {"app-00.worker-0": [[105, "90", new]]})]  # Its traffic follows the new run.
    worker = attempt.pods["app-00"]["containers"]["app-00.worker-0"]
    assert [p["cid"] for p in worker["pieces"]] == [CID["worker"], new] and worker["cid"] == CID["worker"]
    assert worker["pieces"][1]["output"] == "collector-1.json"
    argv = {name: argv for _, name, argv in started}[kubernetes.process_name("app-00.worker-0", "watch1")]
    assert argv[argv.index("--target") + 1] == "105"
    assert argv[argv.index("--output") + 1] == "/r/export/app-00.worker-0/collector-1.json"
    document, warnings = kubernetes.pod_observation({"pods": attempt.pods})
    assert document["pods"]["app-00"]["restarts"] == {"app-00.worker-0": 1}
    assert any(w.startswith("app-00.worker-0 restarted 1 time:") for w in warnings)


def test_what_a_container_used_before_its_watcher_attached_is_kept_on_its_run():
    roots = {UID_A: [[101, "60", CID["pause"]], [102, "61", CID["main"]], [103, "62", CID["worker"]]]}
    attempt, _, _, started = container_attempt(roots)
    attempt.used = {102: {"start_s": 10.0, "attach_s": 40.0, "cpu_s": 15.0}}
    attempt.observe_pods(kubernetes.pods_from({"items": [pod_item("rel-app-0", UID_A)]}, lambda i: "app-00"))
    containers = attempt.pods["app-00"]["containers"]
    assert containers["app-00.main"]["pieces"][0]["unobserved"] == {"start_s": 10.0, "attach_s": 40.0, "cpu_s": 15.0}
    assert "unobserved" not in containers["app-00.worker-0"]["pieces"][0]  # Its cgroup gave no total.
    assert len(started) == 2


def test_cgroup_cpu_reads_each_containers_total_since_it_started(tmp_path):
    proc, cgroups = tmp_path / "proc", tmp_path / "cgroup"
    for pid, ticks, path in ((7, "500", "/kubepods/pod-a/c1"), (8, "600", "/kubepods/pod-a/c2")):
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "stat").write_text(f"{pid} (x) S 1 " + " ".join(["0"] * 17) + f" {ticks} 0\n")
        (proc / str(pid) / "cgroup").write_text(f"0::{path}\n")
    (cgroups / "kubepods/pod-a/c1").mkdir(parents=True)
    (cgroups / "kubepods/pod-a/c1/cpu.stat").write_text("usage_usec 2500000\nuser_usec 2000000\n")
    found = json.loads(subprocess.run(
        [sys.executable, "-c", kubernetes.CGROUP_CPU, str(cgroups), str(proc)], capture_output=True, text=True, check=True,
        input=json.dumps([[7, "500"], [8, "600"], [9, "1"], [7, "501"]])).stdout)
    assert set(found) == {"7"}  # No cgroup total (8), gone (9); a reused pid's ticks differ.
    hz = os.sysconf("SC_CLK_TCK")
    assert found["7"]["cpu_s"] == 2.5 and found["7"]["attach_s"] > 0
    assert abs(found["7"]["start_s"] - (500 / hz - (time.clock_gettime(time.CLOCK_BOOTTIME) - time.monotonic()))) < 1


def test_a_restarted_containers_runs_are_stitched_with_a_gap_and_its_unseen_start_marked(tmp_path):
    root = tmp_path / "multinode"
    collector(root / "a/artifacts/app-00.main/collector.json", 1000.0, [(0, .25), (1, .25)], [(0, 1e9), (1, 1e9)])
    collector(root / "a/artifacts/app-00.main/collector-1.json", 1010.0, [(0, .5), (1, .5)], [(0, 2e9), (1, 2e9)])
    pieces = [{"cid": "c1", "output": "collector.json", "unobserved": {"start_s": 990.0, "attach_s": 1000.0, "cpu_s": 5.0}},
              {"cid": "c2", "output": "collector-1.json"}]
    pods = {"app-00": {"host": "a", "containers": {"app-00.main": {"pieces": pieces}}}}
    reduced = kubernetes.reduce_pod_resources(root, pods, {"clock_samples": []}, "a")
    main = reduced["containers"]["app-00.main"]
    assert main["cpu_cores"] == [[1000.0, 2.0], [1001.0, 2.0], [1010.0, 4.0], [1011.0, 4.0]] and main["restarts"] == 1
    assert main["unobserved"] == [{"from_s": 990.0, "to_s": 1000.0, "cpu_cores": .5}]
    total = reduced["pods"]["app-00"]
    assert not [t for t, _ in total["cpu_cores"] if 1002.0 < t < 1010.0]  # Nothing summed across the gap.
    assert total["unobserved"] == [{"from_s": 990.0, "to_s": 1000.0, "cpu_cores": .5}]
    series = {s["id"]: s for s in kubernetes.resource_series(reduced, ["app-00.main"], 995.0)}
    assert series["component.app-00.main.cpu"]["unobserved"] == [{"from": 0.0, "to": 5.0, "mean": .5}]
    assert series["component.app-00.main.ram"]["unobserved"] == [{"from": 0.0, "to": 5.0}]
    assert series["component.app-00.main.cpu"]["restarts"] == 1
    moved = kubernetes.epoch_resources(reduced, 100.0)
    assert moved["containers"]["app-00.main"]["unobserved"][0]["from_s"] == 1090.0


def test_the_pod_watch_lists_at_once_then_every_second_at_first():
    listed = []
    attempt = SimpleNamespace(observe_pods=lambda pods: listed.append(time.monotonic()))
    with kubernetes.PodWatch(attempt, lambda: [], period_s=30, fast_s=.05, fast_for_s=10):
        time.sleep(.3)
    assert len(listed) >= 4  # At once, then fast; the 30 s period never comes into it.


def test_each_containers_unwatched_start_ends_at_its_own_watchers_attach():
    """The CPU a cgroup used before its watcher attached is read right after that watcher starts, one container per
    read: a batch read after every watcher would stretch each window over samples its own watcher already took."""
    roots = {UID_A: [[101, "60", CID["pause"]], [102, "61", CID["main"]], [103, "62", CID["worker"]]]}
    attempt, _, _, started = container_attempt(roots)
    attempt.max_concurrency = 1  # In order, so each read is seen right after its own watcher's start.
    attempt.observe_pods(kubernetes.pods_from({"items": [pod_item("rel-app-0", UID_A)]}, lambda i: "app-00"))
    assert [asked for asked, _ in attempt.asked] == [[[102, "61"]], [[103, "62"]]]
    assert [before for _, before in attempt.asked] == [1, 2]  # Each read follows its own watcher, not the batch.


def test_a_pending_pod_is_observed_once_a_container_of_it_runs():
    """A sidecar runs while the Pod's other init containers do, before the Pod is Running: the Pod is listed from then,
    so the sidecar's start is watched rather than left until every init container has finished."""
    pending = pod_item("rel-app-0", UID_A)
    pending["status"]["phase"] = "Pending"
    assert kubernetes.pod_active(pending)  # The main sidecar runs.
    assert [p.component for p in kubernetes.pods_from({"items": [pending]}, lambda i: "app-00")] == ["app-00"]
    for entry in pending["status"]["initContainerStatuses"] + pending["status"]["containerStatuses"]:
        entry["state"] = {"waiting": {"reason": "PodInitializing"}}
    assert not kubernetes.pod_active(pending)  # Nothing runs yet.
    unplaced = pod_item("rel-app-0", UID_A)
    unplaced["spec"].pop("nodeName", None)
    assert not kubernetes.pod_active(unplaced)
    done = pod_item("rel-app-0", UID_A)
    done["status"]["phase"] = "Succeeded"
    assert not kubernetes.pod_active(done)
