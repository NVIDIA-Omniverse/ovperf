# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-connection TCP traffic: the node sampler, the window reduction and the merged topology edges."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import pytest
from types import SimpleNamespace

from ovperf.multinode import _coordination_node as node
from ovperf.multinode import connections, session, tcp
from ovperf.multinode.coordination import Host, LocalTransport, RunSession, RuntimeFailure, kernel_identity
from ovperf.multinode.measurements import clock_model
from ovperf.multinode.session import MultiNodeAttempt


def marker(t):
    return {"controller_sent_s": t, "node_s": t, "controller_received_s": t + .4}  # A loose (0.4 s) exchange.


CLOCK = {"clock_samples": [{"a": marker(0.0), "b": marker(0.0)}, {"a": marker(100.0), "b": marker(100.0)}]}


def write(path: Path, header: dict, sockets: list[dict], reads: list[tuple[float, float, list]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [{"header": header}, *({"socket": s} for s in sockets),
             *({"start_ns": int(a * 1e9), "end_ns": int(b * 1e9), "c": c} for a, b, c in reads)]
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")


def two_hosts(root: Path):
    """Host a: app and helper talk over loopback; helper reaches store (host b) through relay:store (an SSH tunnel
    client); app talks to store-direct on b over the network; helper has a connection to something unknown.
    Host b: store's tunnel end (peer: the SSH daemon, not owned) and store-direct's socket to app."""
    write(root / "a/artifacts/tcp/tcp.jsonl", {"period_s": .5}, [
        {"id": 0, "inode": 1, "owner": "app", "pid": 10, "local": "127.0.0.1:5000", "peer": "127.0.0.1:6000"},
        {"id": 1, "inode": 2, "owner": "helper", "pid": 11, "local": "127.0.0.1:6000", "peer": "127.0.0.1:5000"},
        {"id": 2, "inode": 3, "owner": "helper", "pid": 11, "local": "127.0.0.1:7000", "peer": "127.0.0.1:51056"},
        {"id": 3, "inode": 4, "owner": "relay:store", "pid": 12, "local": "127.0.0.1:51056", "peer": "127.0.0.1:7000"},
        {"id": 4, "inode": 5, "owner": "helper", "pid": 11, "local": "10.0.0.1:8000", "peer": "10.9.9.9:443"},
        {"id": 5, "inode": 6, "owner": "app", "pid": 10, "local": "10.0.0.1:9000", "peer": "10.0.0.2:50053"},
        {"id": 6, "inode": 7, "owner": "app", "pid": 10, "local": "127.0.0.1:5100", "peer": "127.0.0.1:5101"},
        {"id": 7, "inode": 8, "owner": "app", "pid": 10, "local": "127.0.0.1:5101", "peer": "127.0.0.1:5100"}],
        [(9.0, 9.1, [[0, 100, 50], [1, 50, 100], [2, 10, 1000], [3, 1000, 10], [4, 0, 0], [5, 0, 0], [6, 1, 1], [7, 1, 1]]),
         (10.0, 10.1, []),
         (20.0, 20.1, [[0, 1100, 250], [1, 250, 1100], [2, 30, 5000], [3, 5000, 30], [4, 7, 9], [5, 400, 40],
                       [6, 31, 21], [7, 21, 31]])])
    write(root / "b/artifacts/tcp/tcp.jsonl", {"period_s": .5}, [
        {"id": 0, "inode": 1, "owner": "store", "pid": 20, "local": "127.0.0.1:50056", "peer": "127.0.0.1:33333"},
        {"id": 1, "inode": 2, "owner": "store-direct", "pid": 21, "local": "10.0.0.2:50053", "peer": "10.0.0.1:9000"}],
        [(9.0, 9.1, [[0, 900, 9], [1, 0, 0]]), (20.0, 20.1, [[0, 4900, 29], [1, 40, 400]])])


RELAYS = [{"owner": "relay:store", "component": "store", "host": "a", "target_host": "b", "target": "127.0.0.1:50056"}]


def test_each_direction_is_counted_once_from_its_sender_and_a_relay_stands_for_its_component(tmp_path):
    two_hosts(tmp_path)
    clock = {**CLOCK, "kernels": {"a": "boot", "b": "boot"}}  # One kernel: the window maps exactly.
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], clock, "a", 9.5, 19.5, RELAYS)
    pairs = {(p["source"], p["target"]): p for p in reduced["pairs"]}
    assert {k: p["bytes"] for k, p in pairs.items()} == {
        ("app", "helper"): 1000, ("helper", "app"): 200,  # loopback, each from its sender's bytes_acked
        ("helper", "store"): 20, ("store", "helper"): 4000,  # through the tunnel: both directions from helper's own socket
        ("app", "store-direct"): 400, ("store-direct", "app"): 40,  # across hosts, matched by the 4-tuple
        ("helper", "external"): 7, ("external", "helper"): 9}
    assert pairs[("store", "helper")]["cross_host"] and pairs[("app", "store-direct")]["cross_host"]
    assert not pairs[("app", "helper")]["cross_host"]
    assert reduced["relayed"] == {"store": 4000 + 20}  # The tunnel's far end carries the same bytes: evidence only.
    assert reduced["internal"] == {"app": 50}
    assert reduced["connections"] == {"attributed": 5, "external": 1, "internal": 2, "pod": 0, "relayed": 1}
    assert pairs[("app", "helper")]["MB_per_s"] == pytest.approx(1000 / 11 / 1e6)  # Bracketing reads 9.05 .. 20.05
    names = [name for name, *_ in tcp.tcp_metrics("bench", 2, reduced, steps=10)]
    assert "bench.rep2.tcp.store__helper.bytes" in names and "bench.rep2.tcp.store__helper.bytes_per_step" in names
    assert "bench.rep2.tcp.helper__external.MB_per_s" in names


def test_a_tree_of_several_services_is_split_by_process_and_an_unlisted_process_is_no_edge(tmp_path):
    # One container on each host runs two services; a third process on a is no listed service.
    write(tmp_path / "a/artifacts/tcp/tcp.jsonl", {"period_s": .5}, [
        {"id": 0, "inode": 1, "owner": "cpu-a", "pid": 30, "local": "127.0.0.1:5000", "peer": "127.0.0.1:6000"},
        {"id": 1, "inode": 2, "owner": "cpu-a", "pid": 31, "local": "127.0.0.1:6000", "peer": "127.0.0.1:5000"},
        {"id": 2, "inode": 3, "owner": "cpu-a", "pid": 30, "local": "10.0.0.1:9000", "peer": "10.0.0.2:7000"},
        {"id": 3, "inode": 4, "owner": "cpu-a", "pid": 32, "local": "10.0.0.1:9100", "peer": "10.0.0.2:7000"}],
        [(9.0, 9.1, [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]),
         (20.0, 20.1, [[0, 300, 100], [1, 100, 300], [2, 500, 60], [3, 70, 8]])])
    write(tmp_path / "b/artifacts/tcp/tcp.jsonl", {"period_s": .5}, [
        {"id": 0, "inode": 1, "owner": "gpu-b", "pid": 40, "local": "10.0.0.2:7000", "peer": "10.0.0.1:9000"},
        {"id": 1, "inode": 2, "owner": "gpu-b", "pid": 40, "local": "10.0.0.2:7000", "peer": "10.0.0.1:9100"}],
        [(9.0, 9.1, [[0, 0, 0], [1, 0, 0]]), (20.0, 20.1, [[0, 60, 500], [1, 8, 70]])])
    processes = {"a": {30: "region_0", 31: "region_1"}, "b": {40: "render"}}
    clock = {**CLOCK, "kernels": {"a": "boot", "b": "boot"}}
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], clock, "a", 9.5, 19.5, processes=processes)
    assert {(p["source"], p["target"]): p["bytes"] for p in reduced["pairs"]} == {
        ("region_0", "region_1"): 300, ("region_1", "region_0"): 100,
        ("region_0", "render"): 500, ("render", "region_0"): 60}
    # The unlisted process's connection, and render's end of it, are evidence, never an edge.
    assert reduced["unattributed"] == {"cpu-a": 70 + 8} and reduced["connections"]["unattributed"] == 2
    # Without a split the trees are the components, as for any recipe.
    plain = tcp.reduce_tcp(tmp_path, ["a", "b"], clock, "a", 9.5, 19.5)
    assert {(p["source"], p["target"]) for p in plain["pairs"]} == {("cpu-a", "gpu-b"), ("gpu-b", "cpu-a")}
    assert "unattributed" not in plain and plain["internal"] == {"cpu-a": 400}


def test_a_window_the_reads_do_not_bracket_is_a_problem_not_a_number(tmp_path):
    two_hosts(tmp_path)
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b", "c"], {**CLOCK, "kernels": {"a": "k", "b": "k", "c": "k"}}, "a", 9.5, 25.0)
    assert any("a: TCP reads do not bracket" in f for f in reduced["failures"])
    assert any(f.startswith("c: no TCP samples") for f in reduced["failures"])


@pytest.mark.parametrize("operation", ["listdir", "readlink"])
@pytest.mark.parametrize("error", [PermissionError, FileNotFoundError])
def test_sampler_distinguishes_unreadable_owners_from_closed_descriptors(tmp_path, monkeypatch, operation, error):
    path = tmp_path / "tcp.jsonl"
    monkeypatch.setattr(node, "_process_tree", lambda owners: {123: "app"})
    monkeypatch.setattr(node, "tcp_diag", lambda: [("127.0.0.1:1", "127.0.0.1:2", 42, os.getuid(), 100, 20)])
    monkeypatch.setattr(node.signal, "signal", lambda *args: None)

    def denied(*args):
        raise error("descriptor unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(node.os, "listdir", denied if operation == "listdir" else lambda path: ["4"])
        patch.setattr(node.os, "readlink", denied if operation == "readlink" else lambda path: "socket:[42]")
        patch.setattr(node.Path, "read_text", lambda path: "123 (app) S 1")
        node.sample_tcp({"app": [[123, "1"]]}, path, .1, 0)
    read = next(row for row in map(json.loads, path.read_text().splitlines()) if "start_ns" in row)
    assert read.get("unreadable_processes", 0) == (1 if error is PermissionError else 0)


@pytest.mark.parametrize("state,threads", [("Z", 1), ("X", 1), ("S", 1), ("T", 1), ("gone", 1),
                                         ("unknown", 1), ("Z", 2), ("X", 2), ("Z", None)])
def test_unreadable_exited_process_does_not_invalidate_tcp_ownership(monkeypatch, state, threads):
    monkeypatch.setattr(node, "_process_tree", lambda owners: {123: "app"})

    def denied(*args):
        raise PermissionError("descriptor unavailable")

    def process_stat(path):
        if state == "gone":
            raise FileNotFoundError("process reaped")
        if state == "unknown":
            raise PermissionError("process state unavailable")
        fields = [state] + ["0"] * 16 + ([str(threads)] if threads is not None else [])
        return "123 (app (with parentheses)) " + " ".join(fields)

    monkeypatch.setattr(node.os, "listdir", denied)
    monkeypatch.setattr(node.Path, "read_text", process_stat)
    _, _, _, unreadable = node._attribute_sockets({"app": [[123, "1"]]}, [], os.getuid())
    assert unreadable == (0 if state == "gone" or (state in {"Z", "X"} and threads == 1) else 1)


def test_unreadable_tcp_ownership_is_a_reported_gap_in_totals_and_timeline(tmp_path):
    two_hosts(tmp_path)
    path = tmp_path / "a/artifacts/tcp/tcp.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    next(row for row in rows if "start_ns" in row)["unreadable_processes"] = 1
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    clock = {**CLOCK, "kernels": {"a": "boot", "b": "boot"}}
    reduced = tcp.reduce_tcp(tmp_path, ["a"], clock, "a", 9.5, 19.5)
    assert not reduced["pairs"] and not reduced["hosts"]
    assert reduced["failures"] == ["a: TCP ownership incomplete at -0.5 s: 1 unreadable process(es)"]  # the read bracketing the window
    assert not tcp.traffic_series(tmp_path, ["a"], clock, "a", 9.5, 19.5)["edges"]


def test_a_connection_first_seen_inside_the_window_counts_from_zero(tmp_path):
    document = {"reads": [(0, 1, {0: (5, 5)}), (10, 11, {1: (7, 3)}), (20, 21, {0: (15, 6), 1: (9, 4)})]}
    assert tcp.window_deltas(document, 2, 19)["deltas"] == {0: [10, 1], 1: [9, 4]}


def test_tcp_edges_merge_into_the_link_edge_of_their_pair_and_survive_a_backfill():
    links = [{"id": "link:a->b", "source": "a", "target": "b", "kind": "yatp-link", "label": "r", "cross_host": False,
              "metrics": {"link_count": "k.rep{rep}.link.a__b.count"}}]
    edges = tcp.tcp_edges("k", {1: [{"source": "a", "target": "b", "bytes": 5, "cross_host": True},
                                    {"source": "b", "target": "c", "bytes": 3, "cross_host": False},
                                    {"source": "c", "target": "a", "bytes": 0, "cross_host": False}]})
    assert [e["id"] for e in edges] == ["tcp:a->b", "tcp:b->c"] and edges[0]["label"] == "TCP bytes (per connection)"
    declared = [{"id": "declared", "source": "c", "target": "d", "metrics": {}}]
    merged = connections.merge_connections(declared, links + edges)
    assert [e["id"] for e in merged] == ["declared", "link:a->b", "tcp:b->c"]
    both = merged[1]
    assert both["kind"] == "yatp-link" and both["traffic"] == "TCP bytes (per connection)" and both["cross_host"]
    assert both["metrics"]["link_count"] == "k.rep{rep}.link.a__b.count"
    assert both["metrics"]["network_bytes"] == "k.rep{rep}.tcp.a__b.bytes"
    assert connections.merge_connections(merged, links + edges) == merged  # Idempotent.
    # A backfill recomputes the links only: the stored TCP edges are recovered and merged again.
    assert connections.merge_connections(merged, links + connections.measured_edges(merged)) == merged
    # A recipe's own connection for a pair wins over both.
    assert connections.merge_connections([{"id": "mine", "source": "a", "target": "b"}], links + edges)[0]["id"] == "mine"


class Recorder:
    def __init__(self, root: Path):
        self.report_dir, self.artifact_dir = root, root / "artifacts" / "test"
        self.artifacts, self.metrics = {}, {}

    def record_artifact(self, name, path=None, filename=None, content=None, mime_type=None):
        if content is not None:
            self.artifact_dir.mkdir(parents=True, exist_ok=True)
            (self.artifact_dir / filename).write_text(content)
        self.artifacts[name] = json.loads(content) if content and filename.endswith(".json") else path

    def record_metric(self, name, value, unit=None, description=None):
        self.metrics[name] = value


def test_any_recipe_whose_roles_have_pids_gets_measured_edges(tmp_path):
    two_hosts(tmp_path / "out")
    recorder = Recorder(tmp_path)

    class Attempt:
        output, hardware, images = tmp_path / "out", {"a": {}}, {"app": {}}
        telemetry = {**CLOCK, "kernels": {"a": "k", "b": "k"}}
        tcp_owners, tcp_relays, tcp_pairs = {"a": {}, "b": {}}, RELAYS, None
        result = type("Result", (), {"artifacts": []})()

        def record_evidence(self, *args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def run_workload(self):
            pass

        def topology(self):
            return {"sample": {"key": "s"}, "setup": {"key": "x"}, "mode": "Smoke", "connections": []}

    def measure(attempt, repetition, descriptor):
        return tcp.record_tcp(recorder, "k", repetition, attempt, 9.5, 19.5, 10, "a"), False

    session.run_repetitions(recorder, nodes={}, roles={}, prefix="k", repetitions=1, attempt=lambda *_: Attempt(), measure=measure,
                            details_key="k", details=lambda attempt: {})
    edges = recorder.artifacts["benchmark-setup"]["topology"]["connections"]
    assert {(e["source"], e["target"]) for e in edges} == {("app", "helper"), ("helper", "app"), ("helper", "store"), ("store", "helper"),
                                                          ("app", "store-direct"), ("store-direct", "app")}
    assert recorder.metrics["k.rep1.tcp.store__helper.bytes"] == 4000
    assert recorder.metrics["k.rep1.tcp.helper__external.bytes"] == 7  # Recorded, never drawn.
    assert recorder.artifacts["k-tcp-1"]["relayed"] == {"store": 4020}


def test_the_node_sampler_reads_its_owners_connections_over_loopback(tmp_path):
    try:
        node.tcp_diag()
    except OSError as exc:
        pytest.skip(f"sock_diag unavailable: {exc}")
    server = socket.create_server(("127.0.0.1", 0))
    server_port = server.getsockname()[1]
    client = socket.create_connection(server.getsockname())
    accepted, _ = server.accept()
    ticks = node.process_start_ticks(os.getpid())
    output = tmp_path / "tcp.jsonl"
    sampler = subprocess.Popen([sys.executable, node.__file__, "tcp", str(output), "--owners",
                                json.dumps({"me": [[os.getpid(), ticks]]}), "--period", ".1", "--run-s", "30"])
    try:
        for _ in range(100):
            if output.is_file() and '"socket"' in output.read_text():
                break
            time.sleep(.05)
        client.sendall(b"x" * 100_000)
        received = 0
        while received < 100_000:
            received += len(accepted.recv(1 << 16))
        time.sleep(.3)
    finally:
        sampler.terminate()
        sampler.wait(10)
        for s in (client, accepted, server):
            s.close()
    document = tcp.read_tcp(output)
    assert document["header"]["owners"] == {"me": [[os.getpid(), ticks]]}
    ours = {s["id"]: s for s in document["sockets"].values() if s["owner"] == "me"}
    final = {}
    for _, _, changes in document["reads"]:
        final.update(changes)
    sent = [final[i][0] for i, s in ours.items() if s["peer"].endswith(f":{server_port}")]
    assert sent and sent[0] >= 100_000  # The client's bytes_acked: every byte the server read.


def sampler_reads(output: Path, at_least: int = 1):
    """Wait until the sampler wrote ``at_least`` reads."""
    for _ in range(200):
        if output.is_file() and output.read_text().count('"start_ns"') >= at_least:
            return
        time.sleep(.05)
    raise AssertionError("the sampler wrote no read")


def exchange(sender, receiver, size: int):
    sender.sendall(b"x" * size)
    received = 0
    while received < size:
        received += len(receiver.recv(1 << 16))


def test_a_following_sampler_counts_a_connection_from_before_its_owner_was_added(tmp_path):
    """Started before its owners exist (as a recipe starts it before a workload whose components it learns only once
    they run), the sampler counts every connection of its user from the read that first saw it: an owner added inside
    the window gets the window's bytes, not what its connection carried before the window."""
    try:
        node.tcp_diag()
    except OSError as exc:
        pytest.skip(f"sock_diag unavailable: {exc}")
    server = socket.create_server(("127.0.0.1", 0))
    server_port = server.getsockname()[1]
    client = socket.create_connection(server.getsockname())
    accepted, _ = server.accept()
    ticks = node.process_start_ticks(os.getpid())
    output, owners = tmp_path / "tcp.jsonl", tmp_path / "owners.json"
    owners.write_text("{}")
    sampler = subprocess.Popen([sys.executable, node.__file__, "tcp", str(output), "--owners", "{}", "--owners-file",
                                str(owners), "--period", ".1", "--run-s", "30"])
    try:
        sampler_reads(output)
        exchange(client, accepted, 50_000)  # Before the window, and before the owner is known.
        time.sleep(.3)
        start_ns = time.monotonic_ns()
        time.sleep(.3)
        part = tmp_path / "owners.json.part"
        part.write_text(json.dumps({"me": [[os.getpid(), ticks]]}))
        os.replace(part, owners)
        exchange(client, accepted, 100_000)
        time.sleep(.3)
        end_ns = time.monotonic_ns()
        time.sleep(.3)
    finally:
        sampler.terminate()
        sampler.wait(10)
        for s in (client, accepted, server):
            s.close()
    document = tcp.read_tcp(output)
    assert document["header"]["owners"] == {"me": [[os.getpid(), ticks]]}  # Added while it ran.
    assert document["sockets"] and all(s["owner"] == "me" for s in document["sockets"].values())  # Never-owned: left out.
    ident = next(i for i, s in document["sockets"].items() if s["peer"].endswith(f":{server_port}"))
    window = tcp.window_deltas(document, start_ns, end_ns)
    assert window["deltas"][ident][0] == 100_000  # The client's bytes_acked over the window only.


def test_a_sampler_whose_owners_exit_reads_once_more_and_stops(tmp_path):
    """Whatever the owners measured ended before they exited: the read that finds them gone is kept, after it."""
    try:
        node.tcp_diag()
    except OSError as exc:
        pytest.skip(f"sock_diag unavailable: {exc}")
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    output = tmp_path / "tcp.jsonl"
    sampler = subprocess.Popen([sys.executable, node.__file__, "tcp", str(output), "--owners",
                                json.dumps({"child": [[child.pid, node.process_start_ticks(child.pid)]]}),
                                "--period", ".1", "--run-s", "30"])
    try:
        sampler_reads(output)
        child.kill()
        child.wait()
        exited_ns = time.monotonic_ns()
        assert sampler.wait(10) == 0  # By itself, within a rescan period.
    finally:
        child.kill()
        sampler.kill()
    assert tcp.read_tcp(output)["reads"][-1][0] >= exited_ns


# A recorded multi-host run, on the node's monotonic clock: the workload opened its measured phase at 7059.147 s by
# itself; the sampler, started once the controller had watched the last member (at 7059.83 s), read first at
# 7059.975 s.
RUN_WINDOW = (7059.147258043289, 7260.939455509186)


def test_reads_that_start_after_the_window_opened_are_refused_not_estimated():
    late = {"reads": [(7059.974693775e9 + i * 1e9, 7060.01020572e9 + i * 1e9, {0: (1000 * i, 0)}) for i in range(300)]}
    with pytest.raises(ValueError, match="do not bracket"):
        tcp.window_deltas(late, RUN_WINDOW[0] * 1e9, RUN_WINDOW[1] * 1e9)
    # A sampler that read before the window opened (the recipe starts it before bench.py) brackets it.
    early = {"reads": [(7000e9, 7000.03e9, {0: (0, 0)}), *late["reads"]]}
    window = tcp.window_deltas(early, RUN_WINDOW[0] * 1e9, RUN_WINDOW[1] * 1e9)
    assert window["start_ns"] == 7000e9 and window["deltas"] == {0: [1000 * 201, 0]}  # Through the read at 7260.975 s.


def test_a_connection_attributed_after_it_was_first_seen_keeps_its_baseline(tmp_path):
    """The sampler file names a connection's owner when it learns it; its counters were written since it was seen."""
    path = tmp_path / "tcp.jsonl"
    lines = [{"header": {"owners": {}, "period_s": 1}}, {"socket": {"id": 0, "inode": 5, "owner": None}},
             {"socket": {"id": 1, "inode": 6, "owner": None}}, {"start_ns": 0, "end_ns": 1, "c": [[0, 70, 7], [1, 1, 1]]},
             {"owners": {"me": [[10, "7"]]}, "t_ns": 5},
             {"socket": {"id": 0, "inode": 5, "owner": "me", "pid": 10, "local": "127.0.0.1:1", "peer": "127.0.0.1:2"}},
             {"start_ns": 10, "end_ns": 11, "c": [[0, 100, 9], [1, 5, 5]]}]
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    document = tcp.read_tcp(path)
    assert document["header"]["owners"] == {"me": [[10, "7"]]} and list(document["sockets"]) == [0]  # 1: no owner's.
    assert tcp.window_deltas(document, 2, 9)["deltas"][0] == [30, 2]


def test_pods_on_one_kernel_share_an_exact_clock_and_say_so_in_the_topology(tmp_path):
    assert kernel_identity("boot", "monotonic 0 0\nboottime 0 0\n") == kernel_identity("boot") != "boot"  # Hashed.
    assert kernel_identity("boot", "monotonic 5 0\nboottime 0 0\n") != kernel_identity("boot")  # Another clock.
    samples = [{"a": marker(0.0), "b": {**marker(0.0), "node_s": 0.3}}]
    loose = clock_model(samples, "b", "a")
    assert loose["uncertainty_ns"] > 0 and loose["kind"] == "estimated"
    exact = clock_model(samples, "b", "a", kernels={"a": "k", "b": "k"})
    assert (exact["offset_ns"], exact["uncertainty_ns"], exact["basis"], exact["kind"]) == (0, 0, "same kernel", "shared")
    assert clock_model(samples, "b", "a", kernels={"a": "k", "b": "other"})["kind"] == "estimated"
    run = RunSession(tuple(Host(alias, LocalTransport()) for alias in ("pod-a", "pod-b", "other")), tmp_path / "run")
    rows = {"pod-a": ["m", "boot", "uts:[1]", "monotonic 0 0\n"], "pod-b": ["m", "boot", "uts:[2]", ""],
            "other": ["n", "boot-2", "uts:[3]"]}
    for alias, row in rows.items():
        run.agents[alias].command = lambda *args, row=row, **kwargs: type("R", (), {"stdout": json.dumps(row)})()
    run.preflight()
    assert run.kernels == {"pod-a": kernel_identity("boot"), "pod-b": kernel_identity("boot"), "other": kernel_identity("boot-2")}
    import hashlib  # The physical identity is main's: machine and boot id.
    assert run.result.hosts["other"]["physical_identity"] == hashlib.sha256(b"n:boot-2").hexdigest()
    assert run.colocated() == {"pod-a": ["pod-b"], "pod-b": ["pod-a"]}
    host = type("H", (), {"kernels": run.kernels, "colocated": run.colocated, "hardware": {a: {} for a in rows},
                          "devices": {a: [] for a in rows}, "cpu_capacity": {}, "measure": None})()
    assert all("node" not in h for h in MultiNodeAttempt.topology_hosts(host, "k", False))  # Only with node_cpu.
    host.measure = SimpleNamespace(node_cpu=True)
    hosts = {h["id"]: h for h in MultiNodeAttempt.topology_hosts(host, "k", False)}
    assert hosts["pod-a"]["colocated_with"] == ["pod-b"] and hosts["pod-a"]["node"] == hosts["pod-b"]["node"]
    assert "colocated_with" not in hosts["other"] and hosts["other"]["node"] != hosts["pod-a"]["node"]


def test_observe_components_samples_every_watched_container_by_its_init_process(tmp_path):
    attempt = MultiNodeAttempt.__new__(MultiNodeAttempt)
    attempt.container_roots = {"a": {"cpu-a": [30, "300"], "gpu-a": [31, "310"]}, "b": {"gpu-b": [40, "400"]}}
    calls = []
    attempt.observe_tcp = lambda host, owners, relays=None, *, channels=True: calls.append((host, owners, channels))
    attempt.observe_components(channels=False)
    assert calls == [("a", {"cpu-a": [[30, "300"]], "gpu-a": [[31, "310"]]}, False), ("b", {"gpu-b": [[40, "400"]]}, False)]


def sampler_attempt(reads_after: int = 0, exits: bool = False):
    """A ``MultiNodeAttempt`` whose host ``a`` runs a sampler that writes its first read after ``reads_after`` reads of
    its file (or, with ``exits``, exits without one)."""
    attempt = MultiNodeAttempt.__new__(MultiNodeAttempt)
    reads, commands = [], []

    def read(relative, optional=False, timeout=None):
        reads.append(relative)
        header = json.dumps({"header": {"owners": {}}}) + "\n"
        return header + ("" if exits or len(reads) <= reads_after else json.dumps({"start_ns": 1, "end_ns": 2, "c": []}) + "\n")
    agent = SimpleNamespace(python="python3", script="/r/node.py", root="/r", read=read, reads=reads, commands=commands,
                            command=lambda argv, input_text=None: commands.append((argv, input_text)))
    attempt.agents, attempt.tcp_owners, attempt.tcp_relays, attempt.tcp_owners_files = {"a": agent}, {}, [], {}
    attempt.processes = set()
    attempt.measure, attempt.deadlines = SimpleNamespace(tcp_period_s=.5), SimpleNamespace(run_s=60)
    started = []
    attempt.start = lambda host, name, launch: started.append(launch.argv)
    attempt.process_status = lambda host, name: {"returncode": 1 if exits and len(reads) >= 2 else None}
    attempt.remaining = lambda limit=None: 30

    def wait(predicate, timeout=None):
        for _ in range(100):
            value = predicate()
            if value:
                return value
        raise AssertionError("never ready")
    attempt.wait = wait
    return attempt, agent, started


def test_observe_tcp_returns_only_once_the_sampler_has_read(tmp_path):
    """A window opened after ``observe_tcp`` returns has a read at or before its start: it waits for the first one."""
    attempt, agent, started = sampler_attempt(reads_after=3)
    attempt.observe_tcp("a", {"x": [[10, "7"]]})
    assert len(started) == 1 and agent.reads == ["export/tcp/tcp.jsonl"] * 4  # The header alone is not a read.
    attempt, agent, started = sampler_attempt(exits=True)
    with pytest.raises(RuntimeFailure, match="exited before its first read"):
        attempt.observe_tcp("a", {"x": [[10, "7"]]})


def test_a_following_sampler_starts_without_owners_and_gets_them_added_whole(tmp_path):
    attempt, agent, started = sampler_attempt()
    with pytest.raises(ValueError, match="not started with follow"):
        attempt.add_tcp_owners("a", {"x": [[10, "7"]]})
    attempt.observe_tcp("a", {}, group="docker", follow=True)
    assert "--owners-file /r/tcp-owners.json" in started[0][3] and attempt.tcp_owners == {"a": {}}
    attempt.add_tcp_owners("a", {"x": [[10, "7"]]})
    attempt.add_tcp_owners("a", {"x": [[10, "7"], [11, "8"]], "y": [[12, "9"]]})
    # Each time the whole union, written beside and renamed over the file the sampler reads.
    writes = [(argv, json.loads(text)) for argv, text in agent.commands if text is not None]
    assert [w for _, w in writes] == [{}, {"x": [[10, "7"]]}, {"x": [[10, "7"], [11, "8"]], "y": [[12, "9"]]}]
    assert all('mv -f -- "$1.part" "$1"' in argv[2] and argv[-1] == "/r/tcp-owners.json" for argv, _ in writes)
    assert attempt.tcp_owners["a"] == {"x": [[10, "7"], [11, "8"]], "y": [[12, "9"]]}


def test_duplicate_following_sampler_cannot_replace_the_live_owners_file():
    attempt, agent, started = sampler_attempt()
    attempt.processes = set()
    attempt.observe_tcp("a", {"x": [[10, "7"]]}, follow=True)
    before = list(agent.commands)
    attempt.processes.add(("a", "tcp-sampler"))
    # Exercise the real duplicate-launch check, with no remote process involved.
    attempt.start = RunSession.start.__get__(attempt)
    attempt.check = lambda: None
    attempt._closed, agent.started = False, True
    with pytest.raises(ValueError, match="already launched"):
        attempt.observe_tcp("a", {"y": [[12, "9"]]}, follow=True)
    assert agent.commands == before
    assert attempt.tcp_owners == {"a": {"x": [[10, "7"]]}}
    attempt.add_tcp_owners("a", {"y": [[12, "9"]]})
    assert json.loads(agent.commands[-1][1]) == {"x": [[10, "7"]], "y": [[12, "9"]]}


def test_a_sampler_for_owners_of_another_group_runs_with_that_group(tmp_path):
    """The kernel shows a process's descriptors only to one of the same user and group: owners started under
    ``sg docker`` are read by a sampler started the same way, which execs into the sampler itself."""
    attempt, agent, started = sampler_attempt()
    attempt.observe_tcp("a", {"x": [[10, "7"]]}, group="docker")
    grouped = started[0]
    attempt, agent, started = sampler_attempt()
    attempt.observe_tcp("a", {"x": [[10, "7"]]})
    plain = started[0]
    assert grouped[:3] == ("sg", "docker", "-c") and grouped[3].startswith("exec python3 -I /r/node.py tcp /r/export/tcp/tcp.jsonl")
    assert plain[:4] == ("python3", "-I", "/r/node.py", "tcp")



def fake_proc(monkeypatch, fds: dict, stats: dict):
    """``/proc`` as ``fds`` (an fd directory -> its descriptor targets, or ``None`` when the kernel refuses it) and
    ``stats`` (a stat path -> ``(state, flags, threads)``)."""
    def listdir(path):
        path = str(path)
        if path in fds:
            if fds[path] is None:
                raise PermissionError(path)
            return [str(i) for i in range(len(fds[path]))]
        tasks = sorted({p.split("/task/")[1].split("/")[0] for p in list(fds) + list(stats) if p.startswith(path + "/")})
        if path.endswith("/task") and tasks:
            return tasks
        raise FileNotFoundError(path)

    def readlink(path):
        directory, fd = str(path).rsplit("/", 1)
        return fds[directory][int(fd)]

    def read_text(self, *args, **kwargs):
        state, flags, threads = stats[str(self)]
        return f"1 (app) {state} " + " ".join([*["0"] * 5, str(flags), *["0"] * 10, str(threads)])
    monkeypatch.setattr(node.os, "listdir", listdir)
    monkeypatch.setattr(node.os, "readlink", readlink)
    monkeypatch.setattr(node.Path, "read_text", read_text)


def test_a_process_flagged_as_exiting_is_gone_though_it_reads_as_running(monkeypatch):
    """A one-thread task the kernel has begun to exit refuses its fd list even to root, while still state R."""
    fake_proc(monkeypatch, {"/proc/7/fd": None}, {"/proc/7/stat": ("R", node.PF_EXITING, 1)})
    assert node._process_exited(7)
    fake_proc(monkeypatch, {"/proc/7/fd": None}, {"/proc/7/stat": ("R", 0, 1)})
    assert not node._process_exited(7)  # running, not exiting, refusing: really unreadable


def test_a_finished_main_thread_is_read_through_a_live_worker(monkeypatch):
    """The threads share one descriptor table: a worker still alive answers for the main thread that is gone."""
    fake_proc(monkeypatch, {"/proc/7/fd": None, "/proc/7/task/7/fd": None, "/proc/7/task/8/fd": ["socket:[555]"]},
              {"/proc/7/stat": ("Z", 0, 2)})
    unreadable = set()
    assert list(node._descriptor_targets(7, unreadable)) == ["socket:[555]"] and not unreadable


def test_a_live_worker_that_refuses_leaves_the_process_unreadable(monkeypatch):
    fake_proc(monkeypatch, {"/proc/7/fd": None, "/proc/7/task/7/fd": None, "/proc/7/task/8/fd": None},
              {"/proc/7/stat": ("Z", 0, 2), "/proc/7/task/7/stat": ("Z", 0, 2), "/proc/7/task/8/stat": ("S", 0, 2)})
    unreadable = set()
    assert list(node._descriptor_targets(7, unreadable)) == [] and unreadable == {7}
    assert not node._process_exited(7)  # a worker is alive and not exiting
    # Every thread exiting: the process is going, nothing it held is missing.
    fake_proc(monkeypatch, {"/proc/7/fd": None, "/proc/7/task/7/fd": None, "/proc/7/task/8/fd": None},
              {"/proc/7/stat": ("Z", 0, 2), "/proc/7/task/7/stat": ("Z", 0, 2), "/proc/7/task/8/stat": ("R", node.PF_EXITING, 2)})
    assert node._process_exited(7)


def test_ownership_incomplete_only_after_the_window_keeps_the_hosts_traffic(tmp_path):
    """The teardown re-scan after the last connection closed measures nothing the window reports."""
    two_hosts(tmp_path)
    path = tmp_path / "a/artifacts/tcp/tcp.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    reads = [row for row in rows if "start_ns" in row]
    late = dict(reads[-1], start_ns=reads[-1]["start_ns"] + 60_000_000_000, end_ns=reads[-1]["end_ns"] + 60_000_000_000,
                unreadable_processes=7)
    path.write_text("\n".join(json.dumps(row) for row in rows + [late]) + "\n")
    clock = {**CLOCK, "kernels": {"a": "boot", "b": "boot"}}
    reduced = tcp.reduce_tcp(tmp_path, ["a"], clock, "a", 9.5, 19.5)
    assert reduced["pairs"] and not reduced["failures"]
    assert tcp.traffic_series(tmp_path, ["a"], clock, "a", 9.5, 19.5)["edges"]



def namespace_host(root: Path, extra: dict | None = None, late: dict | None = None):
    """A namespace-mode sampler on host a: app and helper share Pod netns 7, a foreign socket (no owner process holds
    it) talks inside that netns, another in netns 9 (no owner's). ``extra`` goes on the read bracketing the window's
    start, ``late`` on a read long after it."""
    reads = [(9.0, 9.1, [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]),
             (20.0, 20.1, [[0, 100, 10], [1, 10, 100], [2, 3000, 1000], [3, 50, 5]])]
    write(root / "a/artifacts/tcp/tcp.jsonl", {"period_s": .5}, [
        {"id": 0, "inode": 1, "owner": "app", "pid": 10, "local": "127.0.0.1:5000", "peer": "127.0.0.1:6000", "netns": 7},
        {"id": 1, "inode": 2, "owner": "helper", "pid": 11, "local": "127.0.0.1:6000", "peer": "127.0.0.1:5000", "netns": 7},
        {"id": 2, "inode": 3, "owner": None, "local": "10.0.0.7:8080", "peer": "10.0.0.1:50000", "netns": 7},
        {"id": 3, "inode": 4, "owner": None, "local": "10.0.0.9:53", "peer": "10.0.0.1:50001", "netns": 9},
        {"id": 4, "inode": 5}], reads)  # A first-sight line without endpoints stays out.
    path = root / "a/artifacts/tcp/tcp.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    [row for row in rows if "start_ns" in row][0].update(extra or {})
    if late:
        rows.append({"start_ns": 80 * 10**9, "end_ns": 80 * 10**9 + 1, "c": [], **late})
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


def test_foreign_sockets_are_unowned_bytes_per_network_namespace_never_an_edge(tmp_path):
    namespace_host(tmp_path, extra={"foreign": 2, "vanished_netns": 1})
    clock = {**CLOCK, "kernels": {"a": "boot", "b": "boot"}}
    reduced = tcp.reduce_tcp(tmp_path, ["a"], clock, "a", 9.5, 19.5)
    assert {(p["source"], p["target"]) for p in reduced["pairs"]} == {("app", "helper"), ("helper", "app")}
    # netns 7 holds two owners, so its foreign socket is named by the namespace, as netns 9's is.
    assert reduced["unowned"] == {
        "unowned:netns 7": {"bytes": 4000, "connections": 1, "protocols": ["tcp"], "hosts": ["a"], "netns": 7,
                            "by_host": {"a": 4000}, "scope": "release"},
        "unowned:netns 9": {"bytes": 55, "connections": 1, "protocols": ["tcp"], "hosts": ["a"], "netns": 9,
                            "by_host": {"a": 55}, "scope": "release"}}
    assert reduced["warnings"] == ["host a: 2 foreign sockets, 1 network namespaces vanished; 0.0 MB unattributed in the release's Pods and containers"]
    assert reduced["traffic_sources"]["a"]["links"] == "sock_diag" and not reduced["fallback"]


def test_a_foreign_socket_in_one_owners_network_namespace_is_that_owners_unowned_traffic(tmp_path):
    namespace_host(tmp_path)
    path = tmp_path / "a/artifacts/tcp/tcp.jsonl"
    path.write_text(path.read_text().replace('"owner": "helper", "pid": 11, "local": "127.0.0.1:6000", "peer": "127.0.0.1:5000", "netns": 7',
                                             '"owner": "helper", "pid": 11, "local": "127.0.0.1:6000", "peer": "127.0.0.1:5000", "netns": 8'))
    reduced = tcp.reduce_tcp(tmp_path, ["a"], {**CLOCK, "kernels": {"a": "boot"}}, "a", 9.5, 19.5)
    assert reduced["unowned"]["unowned:app"]["bytes"] == 4000


def test_an_unverified_root_leaves_a_tcp_sampler_host_out_like_an_unreadable_process(tmp_path):
    namespace_host(tmp_path, extra={"unverified_roots": [["worker", 42, "mismatch"]]})
    reduced = tcp.reduce_tcp(tmp_path, ["a"], {**CLOCK, "kernels": {"a": "boot"}}, "a", 9.5, 19.5)
    assert reduced["failures"] == ["a: TCP ownership incomplete at -0.5 s: 1 unreadable process(es)"]
    assert reduced["warnings"] == ["host a: 1 root(s) unverified (worker: mismatch)"]
    assert reduced["traffic_sources"]["a"]["links"] == "none"


def test_silent_drop_counts_after_the_window_are_no_warning(tmp_path):
    namespace_host(tmp_path, late={"unreadable_processes": 3, "unreadable_stat": 3, "foreign": 4,
                                   "unverified_roots": [["worker", 42, "unreadable"]]})
    reduced = tcp.reduce_tcp(tmp_path, ["a"], {**CLOCK, "kernels": {"a": "boot"}}, "a", 9.5, 19.5)
    assert not reduced["failures"]
    assert reduced["warnings"] == ["host a: traffic no owner holds; 0.0 MB unattributed in the release's Pods and containers"]  # The foreign sockets' bytes only.


def test_external_traffic_is_listed_per_owner_and_peer_address(tmp_path):
    two_hosts(tmp_path)
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], {**CLOCK, "kernels": {"a": "boot", "b": "boot"}}, "a", 9.5, 19.5, RELAYS)
    assert reduced["external"] == [{"owner": "helper", "protocol": "tcp", "peer": "10.9.9.9", "sent": 7, "received": 9,
                                    "packets_sent": 0, "packets_received": 0, "connections": 1,
                                    "peer_ports": ["443"], "local_ports": ["8000"]}]
    assert {p["protocol"] for p in reduced["pairs"]} == {"tcp"} and {p["traffic_source"] for p in reduced["pairs"]} == {"sock_diag"}
    assert reduced["cross_check"] == {"verdict": "inconclusive", "hosts": {}}


def proc_listing(monkeypatch, stats: dict):
    """``/proc`` as ``stats``: pid -> its ``stat`` text, or the exception reading it raises."""
    monkeypatch.setattr(node.os, "listdir", lambda path: [str(pid) for pid in stats])

    def read_text(path, *args, **kwargs):
        found = stats[int(str(path).split("/")[2])]
        if isinstance(found, Exception):
            raise found
        return found
    monkeypatch.setattr(node.Path, "read_text", read_text)


def test_a_process_whose_stat_refuses_is_counted_and_one_that_exited_is_not(monkeypatch):
    proc_listing(monkeypatch, {10: "10 (a) S 1", 11: "11 (b) S 10", 12: PermissionError("hidden"),
                               13: FileNotFoundError("exited"), 14: ProcessLookupError("exiting")})
    monkeypatch.setattr(node, "process_start_ticks", lambda pid: "7")
    monkeypatch.setattr(node, "_stat_unreadable_counts", lambda pid: True)
    tree = node._process_tree({"a": [[10, "7"]]})
    assert tree == {10: "a", 11: "a"} and tree.unreadable_stat == {12} and tree.unverified == []


def test_a_stat_refused_by_hidepid_for_another_users_process_is_no_gap(monkeypatch):
    monkeypatch.setattr(node.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(node.os, "stat", lambda path: SimpleNamespace(st_uid=0 if path.endswith("/1") else 1000))
    assert not node._stat_unreadable_counts("1") and node._stat_unreadable_counts("2")
    monkeypatch.setattr(node.os, "geteuid", lambda: 0)
    assert node._stat_unreadable_counts("1")  # Root reads every stat: any refusal is a gap.


def test_unverified_roots_are_told_apart_from_gone_ones(monkeypatch):
    def ticks(pid):
        if pid == 1:
            raise PermissionError("stat refused")
        return {2: "7", 3: None, 4: "99", 5: "99"}[pid]
    monkeypatch.setattr(node, "process_start_ticks", ticks)
    monkeypatch.setattr(node.Path, "read_text", lambda path: f"5 (z) {'Z' if '/5/' in str(path) else 'S'} 1")
    assert [node._root_state(pid, "7") for pid in (1, 2, 3, 4, 5)] == ["unreadable", None, "gone", "mismatch", "gone"]


def test_an_unverified_root_is_written_and_never_reads_as_every_owner_gone(monkeypatch):
    tree = node.ProcessTree()
    tree.unverified.append(["worker", 42, "mismatch"])
    tree.unreadable_stat.add(12)
    monkeypatch.setattr(node, "_process_tree", lambda owners: tree)
    monkeypatch.setattr(node, "_socket_inodes", lambda processes, unreadable=None: {})
    monkeypatch.setattr(node, "_process_exited", lambda pid: False)
    issues = {}
    _, _, gone, unreadable = node._attribute_sockets({"worker": [[42, "7"]]}, [], os.getuid(), issues)
    assert not gone and unreadable == 1
    assert issues == {"unreadable_stat": 1, "unverified_roots": [["worker", 42, "mismatch"]]}
    tree.unverified.clear()
    assert node._attribute_sockets({"worker": [[42, "7"]]}, [], os.getuid())[2]  # Truly gone: the sampler stops.


def test_a_namespace_sampler_writes_foreign_sockets_whole_and_counts_every_drop(tmp_path, monkeypatch):
    """Pod netns 7 holds the owner's socket and a foreign one; netns 9 vanished before its dump. The file the sampler
    writes is the reduction's: the foreign socket's bytes come back as ``unowned``, never as an owner's edge."""
    tree = node.ProcessTree({10: "app"})
    tree.unverified.append(["worker", 42, "unreadable"])
    monkeypatch.setattr(node, "_process_tree", lambda owners: tree)
    monkeypatch.setattr(node, "_socket_inodes", lambda processes, unreadable=None: {1: (10, "app")})
    monkeypatch.setattr(node, "owner_namespaces", lambda owners: {7: "/proc/10/ns/net", 9: "/proc/42/ns/net"})
    monkeypatch.setattr(node, "tcp_diag", lambda: [("10.0.0.7:8080", "10.0.0.1:5000", 1, 0, 100, 10),
                                                    ("10.0.0.7:9090", "10.0.0.1:5001", 2, 0, 300, 30)])
    monkeypatch.setattr(node.signal, "signal", lambda *args: None)

    @node.contextlib.contextmanager
    def namespace(path):
        if path == "/proc/42/ns/net":
            raise FileNotFoundError(path)
        yield
    monkeypatch.setattr(node, "network_namespace", namespace)
    path = tmp_path / "a/artifacts/tcp/tcp.jsonl"
    path.parent.mkdir(parents=True)
    node.sample_tcp({"app": [[10, "7"]], "worker": [[42, "7"]]}, path, .1, 0, namespaces=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert {"id": 1, "inode": 2, "owner": None, "local": "10.0.0.7:9090", "peer": "10.0.0.1:5001",
            "netns": 7} in [row["socket"] for row in rows if "socket" in row]
    read = next(row for row in rows if "start_ns" in row)
    assert read["foreign"] == 1 and read["vanished_netns"] == 1
    assert read["unverified_roots"] == [["worker", 42, "unreadable"]] and "unreadable_stat" not in read
    document = tcp.read_tcp(path)
    assert set(document["sockets"]) == {0} and set(document["unowned"]) == {1}
    assert document["issues"][0][2] == {"foreign": 1, "vanished_netns": 1,
                                        "unverified_roots": [["worker", 42, "unreadable"]]}


def test_a_sampler_of_this_users_sockets_keeps_bare_lines_and_writes_no_foreign_count(tmp_path, monkeypatch):
    """Another socket of the same user (its ssh) is not an owner's traffic: no endpoints, so never ``unowned``."""
    monkeypatch.setattr(node, "_process_tree", lambda owners: {10: "app"})
    monkeypatch.setattr(node, "_socket_inodes", lambda processes, unreadable=None: {})
    monkeypatch.setattr(node, "tcp_diag", lambda: [("10.0.0.1:22", "10.0.0.2:5000", 5, os.getuid(), 1, 1)])
    monkeypatch.setattr(node.signal, "signal", lambda *args: None)
    path = tmp_path / "tcp.jsonl"
    node.sample_tcp({"app": [[10, "7"]]}, path, .1, 0)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["socket"] for row in rows if "socket" in row] == [{"id": 0, "inode": 5, "owner": None}]
    assert "foreign" not in next(row for row in rows if "start_ns" in row)
