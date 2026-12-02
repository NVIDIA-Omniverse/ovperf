# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Channels TCP counters cannot count (unix, UDP, shared memory, GPU devices) and the traffic over time."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from ovperf.multinode import _coordination_node as node
from ovperf.multinode import channels, connections, session, tcp

from test_multinode_tcp import CLOCK, RELAYS, Recorder, two_hosts, write

OWNER_A = r"""
import mmap, os, socket, sys, time
root = sys.argv[1]
SHARED = "/dev/shm/ovperf-channels-" + os.path.basename(root)  # memory, as shared memory is
server = socket.socket(socket.AF_UNIX); server.bind(os.path.join(root, "u.sock")); server.listen()
udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); udp.bind(("127.0.0.1", 0))
with open(SHARED, "wb") as f:
    f.write(bytes(1 << 20))
f = open(SHARED, "r+b")
shared = mmap.mmap(f.fileno(), 1 << 20, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
open(os.path.join(root, "port"), "w").write(str(udp.getsockname()[1]))
peer, _ = server.accept()
time.sleep(60)
"""
OWNER_B = r"""
import mmap, os, socket, sys, time
root = sys.argv[1]
SHARED = "/dev/shm/ovperf-channels-" + os.path.basename(root)  # memory, as shared memory is
while not os.path.exists(os.path.join(root, "port")) or not open(os.path.join(root, "port")).read():
    time.sleep(.02)
client = socket.socket(socket.AF_UNIX); client.connect(os.path.join(root, "u.sock"))
udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); udp.connect(("127.0.0.1", int(open(os.path.join(root, "port")).read())))
f = open(SHARED, "rb")
shared = mmap.mmap(f.fileno(), 1 << 20, mmap.MAP_SHARED, mmap.PROT_READ)
open(os.path.join(root, "ready"), "w").write("1")
time.sleep(60)
"""


def test_the_node_sampler_lists_unix_udp_and_shared_memory_between_its_owners(tmp_path):
    try:
        node.unix_diag(), node.udp_diag()
    except OSError as exc:
        pytest.skip(f"sock_diag unavailable: {exc}")
    children = [subprocess.Popen([sys.executable, "-c", source, str(tmp_path)]) for source in (OWNER_A, OWNER_B)]
    output = tmp_path / "tcp.jsonl"
    try:
        for _ in range(200):
            if (tmp_path / "ready").exists():
                break
            time.sleep(.05)
        owners = {name: [[child.pid, node.process_start_ticks(child.pid)]] for name, child in zip("ab", children)}
        sampler = subprocess.Popen([sys.executable, node.__file__, "tcp", str(output), "--owners", json.dumps(owners),
                                    "--period", ".1", "--run-s", "30", "--channels"])
        time.sleep(1.0)
        sampler.terminate()
        sampler.wait(10)
    finally:
        for child in children:
            child.kill()
            child.wait()
        Path(f"/dev/shm/ovperf-channels-{tmp_path.name}").unlink(missing_ok=True)
    found = channels.read_channels(output)
    assert found["cost"]["scans"] >= 1 and found["cost"]["wall_ns"] > 0
    listed = found["channels"]
    assert listed["unix"] == [["a", "b", 1]]
    shm = [m for m in listed["shm"] if m["path"] == f"/dev/shm/ovperf-channels-{tmp_path.name}"]
    assert shm and shm[0]["owners"] == {"a": 1 << 20, "b": 1 << 20}
    reduced = channels.reduce_channels(tmp_path, ["."], path="tcp.jsonl")
    kinds = {(p["kind"], p["source"], p["target"]) for p in reduced["pairs"]}
    assert {("unix", "a", "b"), ("udp", "a", "b"), ("shm", "a", "b")} <= kinds
    assert reduced["listed"] == ["."] and reduced["gpu"]["."]["processes"] is not None


def channel_lines(path: Path, document: dict, cost: dict | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        out.write(json.dumps({"channels": document, "t_ns": 1}) + "\n")
        if cost:
            out.write(json.dumps({"channel_cost": cost}) + "\n")


def test_channels_are_matched_per_pair_relays_and_unknown_peers_left_out(tmp_path):
    channel_lines(tmp_path / "a/artifacts/tcp/tcp.jsonl", {
        "unix": [["app", "pump", 2], ["pump", "relay:rtx", 1]],
        "udp": [["app", "127.0.0.1:4000", "127.0.0.1:5000"], ["pump", "0.0.0.0:5000", "0.0.0.0:0"],
                ["app", "10.0.0.1:4001", "10.0.0.2:6000"], ["app", "127.0.0.1:4002", "127.0.0.1:9999"]],
        "shm": [{"file": "0:1", "path": "/dev/shm/frames", "owners": {"app": 4 << 20, "pump": 8 << 20, "relay:rtx": 1}}],
        "gpu_devices": {"pump": ["/dev/nvidia2", "/dev/nvidia-caps/nvidia-cap282", "/dev/nvidia-caps/nvidia-cap283", "/dev/nvidiactl"],
                        "rtx-local": ["/dev/nvidia2", "/dev/nvidia-caps/nvidia-cap282"], "app": ["/dev/nvidia3"]},
        "mig": {"282": "gpu2/gi1", "283": "gpu2/gi1/ci0"},
        "gpu_processes": {"available": False, "reason": "NVML lists 4 compute processes without their pids"}},
        {"scans": 3, "wall_ns": 3_000_000, "cpu_ns": 2_000_000, "max_wall_ns": 1_500_000})
    channel_lines(tmp_path / "b/artifacts/tcp/tcp.jsonl", {"unix": [], "shm": [], "gpu_devices": {}, "mig": {},
                                                          "udp": [["rtx", "10.0.0.2:6000", "0.0.0.0:0"]]})
    reduced = channels.reduce_channels(tmp_path, ["a", "b", "missing"])
    pairs = {(p["kind"], p["source"], p["target"]): p for p in reduced["pairs"]}
    assert set(pairs) == {("unix", "app", "pump"), ("udp", "app", "pump"), ("udp", "app", "rtx"), ("shm", "app", "pump")}
    assert pairs[("unix", "app", "pump")]["sockets"] == 2
    assert pairs[("shm", "app", "pump")]["mapped_bytes"] == 8 << 20 and pairs[("shm", "app", "pump")]["files"] == ["/dev/shm/frames"]
    assert pairs[("udp", "app", "rtx")]["cross_host"] and not pairs[("udp", "app", "pump")]["cross_host"]
    assert reduced["gpu"]["a"]["instances"] == {"pump": ["gpu2/gi1"], "rtx-local": ["gpu2/gi1"], "app": ["gpu3"]}
    assert reduced["cost"]["a"]["scans"] == 3 and reduced["failures"] == ["missing: no channel listing (No such file or directory)"]
    edges = channels.channel_edges("k", {1: reduced})
    shm = next(e for e in edges if e["kind"] == "shm")
    assert shm["label"] == "shared memory" and shm["metrics"] == {"mapped_bytes": "k.rep{rep}.shm.app__pump.mapped_bytes"}
    assert next(e for e in edges if e["kind"] == "unix")["label"] == "unix socket · bytes not measured"
    assert next(e for e in edges if e["kind"] == "udp")["label"] == "UDP · bytes not measured"


def test_channel_edges_sit_beside_the_traffic_edge_of_their_pair_and_survive_a_backfill():
    link = {"id": "link:a->b", "source": "a", "target": "b", "kind": "yatp-link", "label": "r", "metrics": {"link_count": "x"}}
    tcp_edge = {"id": "tcp:a->b", "source": "a", "target": "b", "kind": "tcp", "label": "TCP", "metrics": {"network_bytes": "y"}}
    shm = {"id": "shm:a->b", "source": "a", "target": "b", "kind": "shm", "label": "shared memory", "metrics": {"mapped_bytes": "z"}}
    merged = connections.merge_connections([], [link, tcp_edge, shm])
    assert [(e["id"], e["kind"]) for e in merged] == [("shm:a->b", "shm"), ("link:a->b", "yatp-link")]
    assert merged[1]["traffic"] == "TCP" and merged[1]["metrics"] == {"link_count": "x", "network_bytes": "y"}
    again = connections.merge_connections(merged, [link, *connections.measured_edges(merged)])
    assert again == merged
    # A pair the recipe declares keeps only its own edge.
    assert connections.merge_connections([{"id": "mine", "source": "a", "target": "b"}], [link, shm]) == [
        {"id": "mine", "source": "a", "target": "b"}]


def component(id, gpus=()):
    return {"id": id, "host": "h", "gpu_ids": list(gpus)}


def test_the_traffic_over_time_spreads_each_reads_bytes_between_its_read_and_the_one_before(tmp_path):
    two_hosts(tmp_path)
    series = tcp.traffic_series(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 21.0, RELAYS)
    assert series["bin_s"] == .5 and series["bins"] == 23
    edges = {(e["source"], e["target"]): e["bytes"] for e in series["edges"]}
    # Host a reads at 10.05 s (nothing changed) and 20.05 s: app's 1000 bytes to helper spread over [0.55, 10.55] s
    # of the window, 50 per bin, the first bin holding its 0.45 s share.
    app_helper = edges[("app", "helper")]
    assert sum(app_helper) == pytest.approx(1000) and app_helper[0] == 0 and app_helper[1] == 45 and max(app_helper) == 50
    assert app_helper[21] == 5
    assert sum(edges[("store", "helper")]) == pytest.approx(4000) and sum(edges[("helper", "store")]) == pytest.approx(20)
    assert not any("external" in key for key in edges)
    # Bytes before the window are left out: host b's interval starts at its baseline read, before the window.
    assert sum(edges[("store-direct", "app")]) < 40
    # A window ending before the last read keeps only its share.
    early = tcp.traffic_series(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5, RELAYS)
    assert sum({(e["source"], e["target"]): e["bytes"] for e in early["edges"]}[("app", "helper")]) == pytest.approx(945)


def test_a_traced_repetition_records_its_traffic_over_time_and_the_setup_names_it(tmp_path):
    two_hosts(tmp_path / "out")
    channel_lines(tmp_path / "out/a/artifacts/tcp/tcp.jsonl", {"unix": [["app", "pump", 1]], "udp": [], "shm": [],
                                                              "gpu_devices": {}, "mig": {}, "gpu_processes": None})
    recorder = Recorder(tmp_path)

    class Attempt:
        output, hardware, images = tmp_path / "out", {"a": {}}, {"app": {}}
        telemetry = {**CLOCK, "kernels": {"a": "k", "b": "k"}}
        tcp_owners, tcp_relays, tcp_pairs, channels, traffic_artifact = {"a": {}, "b": {}}, RELAYS, None, None, None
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
            return {"sample": {"key": "s"}, "setup": {"key": "x"}, "mode": "Smoke", "connections": [],
                    "components": [component("app", ["G"]), component("pump", ["G"])]}

    def measure(attempt, repetition, descriptor):
        problems = tcp.record_tcp(recorder, "k", repetition, attempt, 9.5, 19.5, 10, "a")
        session.record_timeline(recorder, "k", repetition, descriptor, {"steps": [], "hosts": []}, 10.0, [])
        return problems, True

    session.run_repetitions(recorder, nodes={}, roles={}, prefix="k", repetitions=1, attempt=lambda *_: Attempt(), measure=measure,
                            details_key="k", details=lambda attempt: {})
    topology = recorder.artifacts["benchmark-setup"]["topology"]
    assert topology["timelines"] == [{"repetition": 1, "artifact": "artifacts/test/k-timeline-1.json",
                                      "traffic": "artifacts/test/k-traffic-1.json"}]
    assert recorder.artifacts["k-traffic-1"]["bins"] == 20
    edges = {e["id"]: e for e in topology["connections"]}
    assert edges["unix:app->pump"]["label"] == "unix socket · bytes not measured"
    assert recorder.artifacts["k-channels-1"]["listed"] == ["a"]


def test_only_shared_data_mappings_count_as_shared_memory():
    maps = [
        "7f0000000000-7f0000014000 rw-s 00000000 00:1a 101                        /dev/shm/cuda.shm.3e8.24d01e.1",
        "7f0000014000-7f0000015000 rw-s 00000000 00:1a 102                        /dev/shm/sem.carbonite-sharedmemory",
        "7f0000015000-7f0000016000 rw-s 00000000 00:05 103                        /dev/nvidia2",
        "7f0000016000-7f0000017000 r-xs 00000000 08:01 104                        /opt/shared/code.bin",
        "7f0000017000-7f0000018000 r--s 00000000 08:01 105                        /usr/lib/libfoo.so.1",
        "7f0000018000-7f0000019000 rw-p 00000000 00:1a 106                        /dev/shm/private",
        "7f0000019000-7f000001b000 rw-s 00000000 00:01 107                        /memfd:frames (deleted)",
        "7f000001b000-7f000001c000 rw-s 00002000 00:1a 101                        /dev/shm/cuda.shm.3e8.24d01e.1",
        "7f000001c000-7f000001d000 rw-s 00000000 00:00 0                          [anon]",
    ]
    assert node.parse_mappings(line + "\n" for line in maps) == {
        "00:1a:101": ["/dev/shm/cuda.shm.3e8.24d01e.1", 0x15000, True], "00:01:107": ["/memfd:frames (deleted)", 0x2000, True]}


def test_a_shared_file_whose_name_holds_so_is_shared_memory_not_a_library():
    maps = ["7f0000000000-7f0000001000 rw-s 00000000 00:1a 201                        /dev/shm/robot.sock.buf",
            "7f0000001000-7f0000002000 rw-s 00000000 08:01 202                        /usr/lib/libbar.so"]
    assert node.parse_mappings(line + "\n" for line in maps) == {"00:1a:201": ["/dev/shm/robot.sock.buf", 0x1000, True]}


def test_a_scan_reports_a_shared_mapping_that_grew_or_gained_an_owner(monkeypatch):
    mapped = {1: {"k": ["/dev/shm/x", 4096, True]}, 2: {"k": ["/dev/shm/x", 4096, True]}}
    tree = {1: "a", 2: "b"}
    for name, value in (("mig_minors", lambda: {}), ("_process_tree", lambda owners: dict(tree)),
                        ("_socket_inodes", lambda processes, devices=None: {}), ("unix_diag", lambda: []),
                        ("udp_diag", lambda: []), ("shared_mappings", lambda pid: mapped[pid]),
                        ("gpu_processes", lambda: {"available": False})):
        monkeypatch.setattr(node, name, value)
    found = node.Channels({})
    assert found.scan() is True
    assert found.scan() is False  # Nothing new.
    mapped[2] = {"k": ["/dev/shm/x", 1 << 30, True]}
    assert found.scan() is True and found.document()["shm"][0]["owners"]["b"] == 1 << 30
    tree[3], mapped[3] = "c", {"k": ["/dev/shm/x", 4096, True]}
    assert found.scan() is True and set(found.document()["shm"][0]["owners"]) == {"a", "b", "c"}


def test_a_root_inside_another_owners_tree_stays_its_own_owners(monkeypatch, tmp_path):
    # 10 is the launcher; 11, its child, is a relay's root; 12 the relay's child.
    proc = tmp_path / "proc"
    for pid, parent in ((10, 1), (11, 10), (12, 11)):
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "stat").write_text(f"{pid} (x) S {parent} 0 0")
    real_path, real_listdir = node.Path, os.listdir
    # os.listdir is the module everyone shares (Path.iterdir calls it on 3.12+): redirect, never call back into it.
    monkeypatch.setattr(node.os, "listdir", lambda path: real_listdir(str(path).replace("/proc", str(proc), 1)))
    monkeypatch.setattr(node, "Path", lambda path: real_path(str(path).replace("/proc", str(proc), 1)))
    monkeypatch.setattr(node, "process_start_ticks", lambda pid: "7")
    assert node._process_tree({"a": [[10, "7"]], "relay:b": [[11, "7"]]}) == {10: "a", 11: "relay:b", 12: "relay:b"}


def test_a_shared_file_on_disk_is_not_shared_memory():
    """Two processes mapping one file of a disk (a database's index, a cache) share a file, not memory they hand data
    through: only memory-backed mappings are channels, told apart by the filesystem the kernel says they are on."""
    mountinfo = [
        "29 1 253:1 / / rw,relatime - ext4 /dev/mapper/root rw",
        "31 29 0:26 / /dev/shm rw,nosuid,nodev - tmpfs shm rw,size=8388608k",
        "40 29 0:45 / /var/tmp/cache rw - overlay overlay rw",
    ]
    disks = node.disk_devices(line + "\n" for line in mountinfo)
    assert disks == {"fd:01", "00:2d"}
    maps = [
        "7f0000000000-7f0000008000 rw-s 00000000 fd:01 1234                       /var/tmp/cache/optix7cache.db-shm",
        "7f0000010000-7f0000020000 rw-s 00000000 00:2d 77                         /var/tmp/cache/other.idx",
        "7f0000100000-7f0000200000 rw-s 00000000 00:1a 201                        /dev/shm/frames",
        "7f0000300000-7f0000400000 rw-s 00000000 00:01 9                          /memfd:ring (deleted)",
    ]
    found = node.parse_mappings((line + "\n" for line in maps), disks)
    assert {entry[0] for entry in found.values()} == {"/dev/shm/frames", "/memfd:ring (deleted)"}
    # Without the process's mounts (unreadable), every shared mapping is kept, as before.
    assert len(node.parse_mappings(line + "\n" for line in maps)) == 4
