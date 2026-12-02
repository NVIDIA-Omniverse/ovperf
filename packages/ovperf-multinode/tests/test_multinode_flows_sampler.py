# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The TCP sampler with its eBPF flow tracer (``sample_tcp(..., flows_path=...)``): the ``flows.jsonl`` it writes, read
back by ``ovperf.multinode.flows``, and the ``tcp.jsonl`` beside it, unchanged by the tracer.

The tracer is a fake (``FakeTracer``) that returns ``FlowTracer.read``'s documents, and the cgroups a fake
``CgroupOwners`` whose records arrive when a test says: what is under test is the loop, the writer and the join, not
the kernel programs (``test_multinode_flows_bpf``) or the cgroup trees (``test_multinode_flows_attribution``)."""
import json
import os
from types import SimpleNamespace

import pytest

from ovperf.multinode import _coordination_node as node
from ovperf.multinode import flows

CLIENT, SERVER = "10.0.0.7:40000", "10.0.0.9:8080"


def entry(payload, wire, packets, first, last):
    return (payload, wire, packets, first, last)


def flow_read(start, flows=None, *, overflow=None, other=None, drops=None, evicted=0, evict_races=0, entries=None):
    """A ``FlowTracer.read()`` document at ``start`` s."""
    found = flows or {}
    return {"start_ns": int(start * 1e9), "end_ns": int(start * 1e9) + 1000, "flows": found,
            "overflow": overflow or {}, "other": other or {},
            "drops": drops or {"map_full": 0, "map_full_bytes": 0, "parse": 0, "other_full": 0},
            "entries": len(found) if entries is None else entries, "evicted": evicted, "evict_races": evict_races,
            "wall_ns": 5000, "cpu_ns": 4000}


class FakeTracer:
    """``FlowTracer``'s surface: scripted reads (a ``FlowError`` in the script is raised), ``cost`` and ``close``."""

    def __init__(self, reads):
        self.reads, self.closed, self.calls = list(reads), 0, []

    def read(self):
        self.calls.append(node.time.monotonic_ns())
        item = self.reads.pop(0) if len(self.reads) > 1 else self.reads[0]
        if isinstance(item, Exception):
            raise item
        return item

    def cost(self):
        return {"programs": 2, "stats": True, "batch": True, "run_time_ns": 900, "run_cnt": 30}

    def close(self):
        self.closed += 1


class FakeCgroups(node.CgroupOwners):
    """``CgroupOwners`` whose ``rescan`` hands out the records a test scripted, one list per rescan."""
    script: list = []
    calls: list = []

    def rescan(self, owners, tree=None, *, seen=(), identities=None, names=None):
        FakeCgroups.calls.append({"owners": owners, "tree": tree, "seen": set(seen), "identities": identities})
        found = FakeCgroups.script.pop(0) if FakeCgroups.script else []
        return [record for record in found if self._update(dict(record))]


class Stops:
    """``threading.Event`` for ``sample_tcp``: it stops after ``reads`` reads, without sleeping."""

    def __init__(self, reads):
        self.left = reads

    def set(self):
        self.left = 0

    def is_set(self):
        return self.left <= 1

    def wait(self, _):
        self.left -= 1


@pytest.fixture
def sampler(tmp_path, monkeypatch):
    """Run ``sample_tcp`` with a fake tracer, sock_diag rows and processes; returns ``run(reads, **kwargs)`` giving
    ``(tcp rows, flows rows, tracer)``."""
    monkeypatch.setattr(node.signal, "signal", lambda *args: None)
    monkeypatch.setattr(node, "TCP_RESCAN_S", 0.0)
    monkeypatch.setattr(node, "CgroupOwners", FakeCgroups)
    monkeypatch.setattr(node, "_process_tree", lambda owners: node.ProcessTree({10: "app"}))
    monkeypatch.setattr(node, "_socket_inodes", lambda processes, unreadable=None: {1: (10, "app"), 3: (10, "app")})
    monkeypatch.setattr(node, "tcp_diag", lambda: [(CLIENT, SERVER, 1, os.getuid(), 100, 10)])
    monkeypatch.setattr(node, "owner_socket_cookies", lambda owners, namespaces: {77: 1, 99: 3})
    monkeypatch.setattr(node, "_lineage", lambda: (os.getppid(), 1))
    FakeCgroups.script, FakeCgroups.calls = [], []

    def run(reads, *, script=(), tracer=None, error=None, stops=None, **kwargs):
        FakeCgroups.script = [list(records) for records in script]
        tracer = tracer or FakeTracer(reads)
        monkeypatch.setattr(node, "start_flow_tracer", lambda **options: (None, error) if error else (tracer, None))
        monkeypatch.setattr(node, "threading", SimpleNamespace(Event=lambda: Stops(stops or len(reads))))
        out = tmp_path / "export/tcp/tcp.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        path = tmp_path / "export/flows/flows.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        node.sample_tcp({"app": [[10, "7"]]}, out, .5, 60, flows_path=path, **kwargs)
        load = lambda p: [json.loads(line) for line in p.read_text().splitlines()]  # noqa: E731
        return load(out), load(path), tracer
    return run


_LAST: dict = {}  # Where the current test's sampler writes its flows (``tmp_path``).


@pytest.fixture(autouse=True)
def _remember(tmp_path):
    _LAST["path"] = tmp_path / "export/flows/flows.jsonl"


def lines(rows, key):
    return [row[key] for row in rows if key in row]


def reads_of(rows):
    return [row for row in rows if "start_ns" in row]


def test_without_a_tracer_the_tcp_file_is_what_it_was(tmp_path, monkeypatch):
    """No ``flows_path``: no ``flows`` header key, no cookie on socket lines, no tracer started, no flows file."""
    monkeypatch.setattr(node.signal, "signal", lambda *args: None)
    monkeypatch.setattr(node, "_process_tree", lambda owners: {10: "app"})
    monkeypatch.setattr(node, "_socket_inodes", lambda processes, unreadable=None: {1: (10, "app")})
    monkeypatch.setattr(node, "tcp_diag", lambda: [(CLIENT, SERVER, 1, os.getuid(), 100, 10)])
    monkeypatch.setattr(node, "start_flow_tracer", lambda **options: pytest.fail("the tracer was started"))
    monkeypatch.setattr(node, "owner_socket_cookies", lambda *args: pytest.fail("cookies were dumped"))
    path = tmp_path / "tcp.jsonl"
    node.sample_tcp({"app": [[10, "7"]]}, path, .1, 0)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]["header"] == {"owners": {"app": [[10, "7"]]}, "uid": os.getuid(), "period_s": .1,
                                 "source": "sock_diag inet_diag dump with tcp_info (bytes_acked, bytes_received)"}
    assert lines(rows, "socket") == [{"id": 0, "inode": 1, "owner": "app", "pid": 10, "local": CLIENT,
                                      "peer": SERVER}]
    assert list(tmp_path.iterdir()) == [path]


def test_the_flows_file_folds_directions_writes_changes_only_and_reads_back(sampler):
    """Egress and ingress of one socket are one flow; a read writes only the flows that changed; ``read_flows`` gives
    the owned flow its counters from first sight and the extras of each read."""
    key = (5, 77, "tcp", CLIENT, SERVER)
    out, into = (*key[:3], "egress", *key[3:]), (*key[:3], "ingress", *key[3:])
    udp = (5, 78, "udp", "egress", "10.0.0.7:5353", "10.96.0.10:53")
    reads = [flow_read(1.0, {out: entry(100, 152, 1, 900, 1000), into: entry(10, 62, 1, 950, 950)},
                       other={5: (84, 1)}),
             flow_read(1.5, {out: entry(100, 152, 1, 900, 1000), into: entry(10, 62, 1, 950, 950)},
                       other={5: (84, 1)}),
             flow_read(2.0, {out: entry(300, 404, 3, 900, 2000), into: entry(10, 62, 1, 950, 950),
                             udp: entry(29, 57, 1, 1990, 1990)},
                       overflow={(5, "udp", "egress", "10.96.0.10"): entry(40, 68, 2, 1, 2)},
                       drops={"map_full": 1, "map_full_bytes": 60, "parse": 0, "other_full": 0}, evicted=2)]
    script = [[{"id": 5, "owner": "app", "path": "/kubepods/pod/abc", "exclusive": True, "netns": 4026}]]
    tcp_rows, rows, tracer = sampler(reads, script=script)
    assert rows[0]["header"]["schema_version"] == 1 and rows[0]["header"]["source"] == "ebpf cgroup_skb"
    assert rows[0]["header"]["owners"] == {"app": [[10, "7"]]} and rows[0]["header"]["uid"] == os.getuid()
    assert lines(rows, "flow") == [
        {"id": 0, "cgroup": 5, "cookie": 77, "protocol": "tcp", "local": CLIENT, "peer": SERVER},
        {"id": 1, "cgroup": 5, "cookie": 78, "protocol": "udp", "local": "10.0.0.7:5353", "peer": "10.96.0.10:53"}]
    assert lines(rows, "cgroup") == script[0]
    first, second, third = reads_of(rows)
    assert first["f"] == [[0, 100, 10, 152, 62, 1, 1, 1000, 900]] and first["other"] == {"5": [84, 1]}
    assert first["drops"] == {"map_full": 0, "map_full_bytes": 0, "parse": 0, "other_full": 0}
    assert second == {"start_ns": int(1.5e9), "end_ns": int(1.5e9) + 1000, "f": []}  # Nothing changed.
    assert third["f"] == [[0, 300, 10, 404, 62, 3, 1, 2000, 900], [1, 29, 0, 57, 0, 1, 0, 1990, 1990]]
    assert third["overflow"] == {"5": [40, 2]} and third["evicted"] == 2 and "other" not in third
    assert third["drops"]["map_full_bytes"] == 60
    cost = lines(rows, "flow_cost")[0]
    assert cost["reads"] == 3 and cost["max_wall_ns"] == 5000 and cost["programs"] == 2 and cost["flows"] == 2
    assert cost["bytes_written"] > 0 and tracer.closed == 1
    assert tcp_rows[0]["header"]["flows"] == "flows/flows.jsonl"

    document = flows.read_flows(_LAST["path"])
    assert set(document["sockets"]) == {0, 1} and document["sockets"][0]["owner"] == "app"
    assert document["sockets"][0]["netns"] == 4026 and document["sockets"][1]["protocol"] == "udp"
    assert document["reads"][0][2] == {0: (100, 10, 152, 62, 1, 1)}
    assert document["times"][2][1] == (1990, 1990)
    assert document["extras"][2]["overflow"] == {"5": [40, 2]}


def test_a_direction_evicted_while_the_other_runs_keeps_its_last_counters(sampler):
    """The tracer reports an evicted entry once, final; the flow's row keeps that direction's totals after it."""
    key = (5, 77, "tcp")
    out, into = (*key, "egress", CLIENT, SERVER), (*key, "ingress", CLIENT, SERVER)
    reads = [flow_read(1.0, {out: entry(100, 152, 1, 900, 1000), into: entry(10, 62, 1, 950, 950)}),
             flow_read(40.0, {out: entry(500, 700, 5, 900, 39000)}, evicted=1)]  # Ingress evicted at 1.0's read.
    _, rows, _ = sampler(reads, script=[[{"id": 5, "owner": "app", "path": "/a", "exclusive": True}]])
    assert reads_of(rows)[1]["f"] == [[0, 500, 10, 700, 62, 5, 1, 39000, 900]]


def test_a_flow_seen_before_its_cgroup_is_known_keeps_its_baseline_and_is_attributed_late(sampler):
    out = (6, 77, "tcp", "egress", CLIENT, SERVER)
    reads = [flow_read(1.0, {out: entry(100, 152, 1, 900, 1000)}),
             flow_read(2.0, {out: entry(300, 404, 3, 900, 2000)})]
    _, rows, _ = sampler(reads, script=[[], [{"id": 6, "owner": "app", "path": "/b", "exclusive": True}]])
    assert [r["seen"] for r in FakeCgroups.calls] == [{6}, {6}]
    document = flows.read_flows(_LAST["path"])
    assert document["sockets"][0]["owner"] == "app"
    assert [read[2] for read in document["reads"]] == [{0: (100, 0, 152, 0, 1, 0)}, {0: (300, 0, 404, 0, 3, 0)}]


def test_a_shared_cgroups_flow_is_joined_by_cookie_and_the_tcp_socket_line_carries_its_cookie(sampler):
    """Cgroup 7 holds two owners: its flows are placed per socket. Cookie 77 is the app's socket inode 1; cookie 55
    is nobody's and stays unowned, named by its cgroup. The complete TCP socket line gets cookie 77 too, the key of
    the cross-check."""
    joined, stranger = (7, 77, "tcp", "egress", CLIENT, SERVER), (7, 55, "udp", "egress", "10.0.0.1:1", "10.0.0.2:2")
    reads = [flow_read(1.0, {joined: entry(100, 152, 1, 900, 1000), stranger: entry(5, 33, 1, 950, 950)})]
    shared = {"id": 7, "owner": None, "path": "/session.scope", "exclusive": False, "owners": ["app", "helper"]}
    tcp_rows, rows, _ = sampler(reads, script=[[shared]])
    assert lines(rows, "flow")[2:] == [{"id": 0, "cgroup": 7, "cookie": 77, "protocol": "tcp", "local": CLIENT,
                                        "peer": SERVER, "owner": "app", "pid": 10}]
    assert lines(tcp_rows, "socket")[0]["cookie"] == 77
    document = flows.read_flows(_LAST["path"])
    assert document["sockets"][0]["owner"] == "app" and document["sockets"][0]["pid"] == 10
    assert document["unowned"][1]["name"] == "unowned:/session.scope"


def test_an_unjoined_flow_is_tried_again_only_once_it_changes(sampler, monkeypatch):
    dumps = []
    monkeypatch.setattr(node, "owner_socket_cookies", lambda owners, namespaces: dumps.append(1) or {})
    stranger = (7, 55, "udp", "egress", "10.0.0.1:1", "10.0.0.2:2")
    reads = [flow_read(1.0, {stranger: entry(5, 33, 1, 950, 950)}),
             flow_read(2.0, {stranger: entry(5, 33, 1, 950, 950)}),
             flow_read(3.0, {stranger: entry(9, 66, 2, 950, 2950)})]
    _, rows, _ = sampler(reads, script=[[{"id": 7, "owner": None, "path": "/s", "exclusive": False,
                                          "owners": ["app"]}]])
    assert len(lines(rows, "flow")) == 1  # Never placed.
    cost = lines(rows, "flow_cost")[0]
    assert cost["joins"] == 2  # The first read and the third, when it changed; not the idle second.


def test_a_cgroup_no_owner_claims_is_never_joined(sampler):
    """The kubelet's or an ssh session's traffic changes on every read, and no owner process holds its sockets: a
    join would place nothing and cost a socket dump every rescan, so its flows go to unowned without one."""
    kubelet = (7, 55, "tcp", "egress", "10.0.0.1:1", "10.0.0.2:2")
    reads = [flow_read(at, {kubelet: entry(5 * at, 33, 1, 950, 950 + at)}) for at in (1.0, 4.0, 7.0)]
    _, rows, _ = sampler(reads, script=[[{"id": 7, "owner": None, "path": "/system.slice/kubelet.service",
                                          "exclusive": False}]])
    assert lines(rows, "flow_cost")[0]["joins"] == 0


def test_a_tracer_that_cannot_start_leaves_the_tcp_sampler_whole(sampler):
    error = {"flow_error": {"stage": "prog_load", "errno": 13, "message": "rejected", "verifier_log": "R1 !read_ok"}}
    tcp_rows, rows, _ = sampler([None], error=error)
    assert [list(row) for row in rows] == [["header"], ["flow_error"]] and rows[1] == error
    assert reads_of(tcp_rows)[0]["c"] == [[0, 100, 10]] and tcp_rows[0]["header"]["flows"] == "flows/flows.jsonl"
    assert flows.read_flows(_LAST["path"])["error"]["stage"] == "prog_load"


def test_a_read_that_fails_ends_the_flow_reads_not_the_tcp_reads(sampler):
    out = (5, 77, "tcp", "egress", CLIENT, SERVER)
    reads = [flow_read(1.0, {out: entry(100, 152, 1, 900, 1000)}), node.FlowError("read", 14, "bad address"),
             flow_read(3.0, {out: entry(900, 952, 9, 900, 3000)})]
    tcp_rows, rows, tracer = sampler(reads, script=[[{"id": 5, "owner": "app", "path": "/a", "exclusive": True}]])
    assert len(reads_of(tcp_rows)) == 3 and len(reads_of(rows)) == 1
    assert lines(rows, "flow_error") == [{"stage": "read", "errno": 14, "message": "bad address", "verifier_log": ""}]
    assert tracer.closed == 1 and len(tracer.calls) == 2  # Never read again after the failure.
    assert lines(rows, "flow_cost")[0]["run_cnt"] == 30  # Its cost, taken before it was closed.


def test_a_bug_in_attribution_is_a_flow_error_not_a_dead_sampler(sampler, monkeypatch):
    def broken(self, *args, **kwargs):
        raise KeyError("boom")
    monkeypatch.setattr(FakeCgroups, "rescan", broken)
    out = (5, 77, "tcp", "egress", CLIENT, SERVER)
    tcp_rows, rows, tracer = sampler([flow_read(1.0, {out: entry(1, 1, 1, 1, 1)})] * 2)
    assert len(reads_of(tcp_rows)) == 2
    assert lines(rows, "flow_error")[0]["stage"] == "read" and "attribution" in lines(rows, "flow_error")[0]["message"]
    assert tracer.closed == 1


def test_the_map_read_has_its_own_bracket_right_after_the_sock_diag_dump(sampler, monkeypatch):
    """Ordering: the dump's bracket ends, then the map is read, then the process tree is walked."""
    events = []
    monkeypatch.setattr(node, "tcp_diag", lambda: events.append("dump") or [(CLIENT, SERVER, 1, os.getuid(), 1, 1)])
    monkeypatch.setattr(node, "_process_tree", lambda owners: events.append("tree") or node.ProcessTree({10: "app"}))

    class Ordered(FakeTracer):
        def read(self):
            events.append("map")
            return super().read()
    sampler([], tracer=Ordered([flow_read(1.0)]), stops=1)
    assert events == ["dump", "map", "tree"]  # One tree walk, shared by the TCP and cgroup rescans.
    assert FakeCgroups.calls[0]["tree"] == {10: "app"}


def test_uid_counts_the_invoking_users_sockets_and_namespaces_ignore_it(sampler, monkeypatch):
    monkeypatch.setattr(node, "tcp_diag", lambda: [(CLIENT, SERVER, 1, 4242, 1, 1), (CLIENT, "10.0.0.1:2", 9, 0, 1, 1)])
    monkeypatch.setattr(node, "_socket_inodes", lambda processes, unreadable=None: {})
    tcp_rows, rows, _ = sampler([flow_read(1.0)], uid=4242)
    assert tcp_rows[0]["header"]["uid"] == 4242 and rows[0]["header"]["uid"] == 4242
    assert [s["inode"] for s in lines(tcp_rows, "socket")] == [1]  # Root's socket (uid 0) is not counted.
    monkeypatch.setattr(node, "owner_namespaces", lambda owners: {})
    tcp_rows, rows, _ = sampler([flow_read(1.0)], uid=4242, namespaces=True)
    assert tcp_rows[0]["header"]["uid"] is None and rows[0]["header"]["namespaces"] == "owner"


def test_root_identities_reach_the_cgroup_rescan_and_never_the_owners(sampler, tmp_path):
    owners = tmp_path / "owners.json"
    owners.write_text(json.dumps({"worker": [[42, "9", "/kubepods/podx/cri-containerd-abc.scope"]]}))
    tcp_rows, _, _ = sampler([flow_read(1.0)], owners_path=owners)
    assert lines(tcp_rows, "owners")[-1] == {"app": [[10, "7"]], "worker": [[42, "9"]]}
    assert FakeCgroups.calls[-1]["identities"] == {"worker": ["/kubepods/podx/cri-containerd-abc.scope"]}


def test_merge_owners_keeps_roots_as_pid_and_ticks():
    owners, identities = {}, {}
    assert node._merge_owners(owners, {"a": [[1, "2", "cid"], [3, "4"]]}, identities)
    assert not node._merge_owners(owners, {"a": [[1, "2", "cid"]]}, identities)  # A known identity is no growth.
    assert owners == {"a": [[1, "2"], [3, "4"]]} and identities == {"a": ["cid"]}
    assert node._merge_owners({}, {"a": [[1, "2", "cid"]]})  # Without a place for identities, they are dropped.


def test_a_sampler_whose_starters_are_gone_reads_once_more_and_stops(sampler, monkeypatch):
    ancestry = iter([(1, 1), (1, 1), (1, 300)])  # sudo re-parented after the second read.
    monkeypatch.setattr(node, "_lineage", lambda: next(ancestry))
    monkeypatch.setattr(node.os, "getppid", lambda: 1)
    tcp_rows, rows, _ = sampler([flow_read(1.0)], stops=10)
    assert len(reads_of(tcp_rows)) == 2 and len(reads_of(rows)) == 2


def test_orphaned_watches_the_parent_and_its_parent(monkeypatch):
    monkeypatch.setattr(node.os, "getppid", lambda: 50)
    monkeypatch.setattr(node, "_lineage", lambda: (50, 7))
    assert not node._orphaned((50, 7))
    assert node._orphaned((51, 7))  # sudo itself died: re-parented.
    monkeypatch.setattr(node, "_lineage", lambda: (50, 1))
    assert node._orphaned((50, 7))  # The supervisor died: sudo re-parented.
    assert not node._orphaned((50, None))  # Its parent unreadable at start: the parent alone decides.


def test_main_passes_flows_and_uid_to_the_sampler(monkeypatch, tmp_path):
    called = {}
    monkeypatch.setattr(node, "sample_tcp", lambda *args, **kwargs: called.update(args=args, kwargs=kwargs))
    base = ["node.py", "tcp", str(tmp_path / "tcp.jsonl"), "--owners", '{"a": [[1, "2"]]}']
    monkeypatch.setattr(node.sys, "argv", [*base, "--flows", str(tmp_path / "flows.jsonl"), "--uid", "1001"])
    node.main()
    assert called["kwargs"]["flows_path"] == tmp_path / "flows.jsonl" and called["kwargs"]["uid"] == 1001
    monkeypatch.setattr(node.sys, "argv", base)
    node.main()
    assert called["kwargs"]["flows_path"] is None and called["kwargs"]["uid"] is None
