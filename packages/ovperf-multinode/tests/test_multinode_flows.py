# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""eBPF flow traffic: reading the flow tracer's file, choosing each host's source, and reducing it with the TCP code."""
import json
from pathlib import Path
from types import SimpleNamespace
import warnings

import pytest

from ovperf.multinode import flows, tcp


def marker(t):
    return {"controller_sent_s": t, "node_s": t, "controller_received_s": t + .4}


CLOCK = {"clock_samples": [{"a": marker(0.0), "b": marker(0.0)}, {"a": marker(100.0), "b": marker(100.0)}],
         "kernels": {"a": "boot", "b": "boot"}}  # One kernel: the window maps exactly.
NS = 1_000_000_000


def write_tcp(path: Path, sockets: list[dict], reads: list[tuple], header: dict | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [{"header": {"period_s": .5, "flows": "flows/flows.jsonl", "channel_period_s": 2, **(header or {})}},
             *({"socket": s} for s in sockets),
             *({"start_ns": int(a * NS), "end_ns": int(b * NS), "c": c, **extra} for a, b, c, *rest in reads
               for extra in [rest[0] if rest else {}])]
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")


def write_flows(path: Path, cgroups: list[dict], flow_lines: list[dict], reads: list[tuple], errors: list[dict] = ()):
    """``reads`` each ``(start_s, end_s, [[id, out, in, out_wire, in_wire, out_pkts, in_pkts, last_s, first_s]], extra)``;
    the times are seconds, written as ns."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def row(entry):
        return [*entry[:7], *(int(t * NS) for t in entry[7:])]

    lines = [{"header": {"schema_version": 1, "source": "ebpf cgroup_skb", "period_s": .5}},
             *({"flow_error": e} for e in errors), *({"cgroup": c} for c in cgroups), *({"flow": f} for f in flow_lines),
             *({"start_ns": int(a * NS), "end_ns": int(b * NS), "f": [row(e) for e in f], **(rest[0] if rest else {})}
               for a, b, f, *rest in reads)]
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")


def flow(ident, cgroup, cookie, protocol, local, peer, **more):
    return {"id": ident, "cgroup": cgroup, "cookie": cookie, "protocol": protocol, "local": local, "peer": peer, **more}


def two_traced_hosts(root: Path):
    """Host a runs app (cgroup 100), host b runs render (cgroup 200), both containers. They talk TCP 10.0.0.1:9000 <->
    10.0.0.2:7000 and UDP on the same ports (TCP never joins UDP). app also sends UDP to a DNS server, and a
    short-lived TCP connection opens and closes inside the window. The TCP sampler on each host saw the long-lived
    TCP connection only, with the same cookie."""
    cgroups_a = [{"id": 100, "owner": "app", "path": "/docker-a.scope", "exclusive": True, "netns": 1}]
    cgroups_b = [{"id": 200, "owner": "render", "path": "/docker-b.scope", "exclusive": True, "netns": 2}]
    write_flows(root / "a/artifacts/flows/flows.jsonl", cgroups_a, [
        flow(0, 100, 11, "tcp", "10.0.0.1:9000", "10.0.0.2:7000"),
        flow(1, 100, 12, "udp", "10.0.0.1:9000", "10.0.0.2:7000"),
        flow(2, 100, 13, "udp", "10.0.0.1:40000", "10.0.0.53:53"),
        flow(3, 100, 14, "tcp", "10.0.0.1:41000", "10.0.0.2:7000")], [
        (9.0, 9.1, [[0, 1000, 100, 1100, 150, 10, 5, 9.0, 1.0], [1, 0, 0, 0, 0, 0, 0, 9.0, 1.0]]),
        (20.0, 20.1, [[0, 501000, 20100, 520000, 21000, 400, 300, 19.9, 1.0], [1, 3000, 200, 3200, 260, 30, 10, 19.0, 1.0],
                      [2, 40, 160, 68, 188, 1, 1, 12.0, 12.0], [3, 600, 60, 700, 120, 3, 2, 14.0, 13.0]])])
    write_flows(root / "b/artifacts/flows/flows.jsonl", cgroups_b, [
        flow(0, 200, 21, "tcp", "10.0.0.2:7000", "10.0.0.1:9000"),
        flow(1, 200, 22, "udp", "10.0.0.2:7000", "10.0.0.1:9000"),
        flow(2, 200, 23, "tcp", "10.0.0.2:7000", "10.0.0.1:41000")], [
        (9.0, 9.1, [[0, 100, 1000, 150, 1100, 5, 10, 9.0, 1.0], [1, 0, 0, 0, 0, 0, 0, 9.0, 1.0]]),
        (20.0, 20.1, [[0, 20100, 501000, 21000, 520000, 300, 400, 19.9, 1.0], [1, 200, 3000, 260, 3200, 10, 30, 19.0, 1.0],
                      [2, 60, 600, 120, 700, 2, 3, 14.0, 13.0]])])
    write_tcp(root / "a/artifacts/tcp/tcp.jsonl", [
        {"id": 0, "inode": 1, "owner": "app", "pid": 10, "local": "10.0.0.1:9000", "peer": "10.0.0.2:7000", "cookie": 11}],
        [(9.0, 9.1, [[0, 1000, 100]]), (20.0, 20.1, [[0, 501000, 20100]])])
    write_tcp(root / "b/artifacts/tcp/tcp.jsonl", [
        {"id": 0, "inode": 1, "owner": "render", "pid": 20, "local": "10.0.0.2:7000", "peer": "10.0.0.1:9000", "cookie": 21}],
        [(9.0, 9.1, [[0, 100, 1000]]), (20.0, 20.1, [[0, 20100, 501000]])])


def by_pair(reduced):
    return {(p["source"], p["target"], p["protocol"]): p["bytes"] for p in reduced["pairs"]}


def test_flows_read_like_sockets_owned_by_their_cgroup_with_six_counters_and_flow_times(tmp_path):
    two_traced_hosts(tmp_path)
    document = flows.read_flows(tmp_path / "a/artifacts/flows/flows.jsonl")
    assert document["source"] == "ebpf" and document["error"] is None
    assert document["sockets"][1] == {"id": 1, "owner": "app", "local": "10.0.0.1:9000", "peer": "10.0.0.2:7000",
                                      "protocol": "udp", "cookie": 12, "cgroup": 100, "netns": 1}
    assert document["reads"][1][2][0] == (501000, 20100, 520000, 21000, 400, 300)
    assert document["times"][1][3] == (13 * NS, 14 * NS)


def test_tcp_and_udp_pair_across_hosts_by_tuple_and_never_join_each_other(tmp_path):
    two_traced_hosts(tmp_path)
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)
    assert by_pair(reduced) == {
        ("app", "render", "tcp"): 500000 + 600,  # the long-lived connection plus the short-lived one in the window
        ("render", "app", "tcp"): 20000 + 60,
        ("app", "render", "udp"): 3000, ("render", "app", "udp"): 200,
        ("app", "external", "udp"): 40, ("external", "app", "udp"): 160}
    assert {p["traffic_source"] for p in reduced["pairs"]} == {"ebpf"}
    assert not reduced["failures"] and not reduced["fallback"] and not reduced["warnings"]
    assert reduced["hosts"]["a"]["source"] == "ebpf" and reduced["hosts"]["a"]["fallback_reason"] is None
    assert reduced["traffic_sources"]["a"] == {"links": "ebpf", "protocols": ["tcp", "udp"], "ebpf": "on", "reason": None,
                                               "totals": "interface counters", "shared_memory": "on"}
    assert reduced["source"].startswith("per-flow kernel packet counters (eBPF")
    names = [name for name, *_ in tcp.tcp_metrics("f", 1, reduced, steps=10)]
    assert "f.rep1.tcp.app__render.bytes" in names and "f.rep1.udp.app__render.bytes_per_step" in names
    assert "f.rep1.udp.app__external.MB_per_s" in names


def test_measured_udp_is_a_udp_flow_edge_beside_the_tcp_edge_of_its_pair(tmp_path):
    two_traced_hosts(tmp_path)
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)
    edges = {e["id"]: e for e in tcp.tcp_edges("f", {1: [p for p in reduced["pairs"] if "external" not in (p["source"], p["target"])]})}
    assert sorted(edges) == ["tcp:app->render", "tcp:render->app", "udp:app->render", "udp:render->app"]
    udp = edges["udp:app->render"]
    assert udp["kind"] == "udp-flow" and udp["label"] == "UDP bytes (per flow)" and udp["protocol"] == "udp"
    assert udp["traffic_source"] == "ebpf" and udp["cross_host"]
    assert udp["metrics"]["network_bytes"] == "f.rep{rep}.udp.app__render.bytes"
    assert edges["tcp:app->render"]["kind"] == "tcp" and edges["tcp:app->render"]["metrics"]["network_bytes"] == "f.rep{rep}.tcp.app__render.bytes"
    # Pairs recorded before the tracer have no protocol or source: TCP from the TCP sampler.
    old = tcp.tcp_edges("f", {1: [{"source": "a", "target": "b", "bytes": 1, "cross_host": False}]})[0]
    assert old["protocol"] == "tcp" and old["traffic_source"] == "sock_diag" and old["id"] == "tcp:a->b"


def test_a_flow_whose_packets_fell_outside_the_window_is_left_out_by_its_flow_times(tmp_path):
    reads = [(9.0, 9.1, []),
             (12.0, 12.1, [[0, 50, 5, 90, 45, 1, 1, 9.3, 9.2],     # opened and closed before the window opened
                           [1, 70, 7, 110, 47, 1, 1, 11.0, 10.0]]),  # inside it
             (20.0, 20.1, [[2, 30, 3, 70, 43, 1, 1, 19.9, 19.8]])]  # opened after the window closed
    write_flows(tmp_path / "a/artifacts/flows/flows.jsonl", [{"id": 1, "owner": "app", "exclusive": True}],
                [flow(i, 1, i, "tcp", f"10.0.0.1:{4000 + i}", "10.9.9.9:443") for i in range(3)], reads)
    document = flows.read_flows(tmp_path / "a/artifacts/flows/flows.jsonl")
    assert tcp.window_deltas(document, 9.5 * NS, 19.5 * NS)["deltas"] == {1: [70, 7, 110, 47, 1, 1]}


def test_external_peers_are_listed_by_address_with_their_ports_and_packets(tmp_path):
    reads = [(9.0, 9.1, []), (20.0, 20.1, [[i, 10, 100, 60, 150, 1, 2, 15.0, 14.0] for i in range(3)])]
    write_flows(tmp_path / "a/artifacts/flows/flows.jsonl", [{"id": 1, "owner": "app", "exclusive": True}],
                [flow(i, 1, i, "tcp", "10.0.0.7:8080", f"10.0.0.1:{50000 + i}") for i in range(3)], reads)
    reduced = tcp.reduce_tcp(tmp_path, ["a"], CLOCK, "a", 9.5, 19.5, flow_problems=None)
    assert reduced["external"] == [{"owner": "app", "protocol": "tcp", "peer": "10.0.0.1", "sent": 30, "received": 300,
                                    "packets_sent": 3, "packets_received": 6, "connections": 3,
                                    "peer_ports": ["50000", "50001", "50002"], "local_ports": ["8080"]}]


def test_unowned_flows_are_reported_by_cgroup_and_a_cookie_join_owns_a_shared_cgroups_flow(tmp_path):
    cgroups = [{"id": 5, "owner": None, "path": "/system.slice/docker.service", "exclusive": False},
               {"id": 6, "owner": None, "path": "/kubepods/pod1/c1", "name": "other-sidecar"}]
    write_flows(tmp_path / "a/artifacts/flows/flows.jsonl", cgroups, [
        flow(0, 5, 1, "tcp", "10.0.0.1:5000", "10.0.0.9:80", owner="app", pid=10),  # joined to app by its cookie
        flow(1, 5, 2, "udp", "10.0.0.1:5001", "10.0.0.9:53"),  # never joined: the shared cgroup's
        flow(2, 6, 3, "udp", "10.0.0.2:5002", "10.0.0.9:53")], [
        (9.0, 9.1, []), (20.0, 20.1, [[0, 10, 1, 0, 0, 0, 0, 12.0, 11.0], [1, 20, 2, 0, 0, 0, 0, 12.0, 11.0],
                                      [2, 30, 3, 0, 0, 0, 0, 12.0, 11.0]])])
    reduced = tcp.reduce_tcp(tmp_path, ["a"], CLOCK, "a", 9.5, 19.5)
    assert by_pair(reduced) == {("app", "external", "tcp"): 10, ("external", "app", "tcp"): 1}
    assert reduced["unowned"] == {
        "unowned:/system.slice/docker.service": {"bytes": 22, "connections": 1, "protocols": ["udp"], "hosts": ["a"], "cgroup": 5,
                                                 "by_host": {"a": 22}, "scope": "host"},
        "unowned:other-sidecar": {"bytes": 33, "connections": 1, "protocols": ["udp"], "hosts": ["a"], "cgroup": 6,
                                  "by_host": {"a": 33}, "scope": "host"}}
    # Neither cgroup is in a Pod or a network namespace of the release: the host's, a note and no warning.
    assert not any(w.startswith("host a") for w in reduced["warnings"])
    assert reduced["notes"] == ["host a: 0.0 MB of other host traffic, outside the release (other-sidecar 0.0 MB, "
                                "docker.service 0.0 MB)"]


def test_the_same_host_cgroup_on_two_hosts_is_one_unowned_name_but_each_hosts_note_counts_its_own(tmp_path):
    for host, size in (("a", 3_000_000), ("b", 1_000_000)):
        write_flows(tmp_path / f"{host}/artifacts/flows/flows.jsonl", [
            {"id": 1, "owner": "app", "path": "/docker-a.scope", "exclusive": True},
            {"id": 5, "owner": None, "path": "/system.slice/kubelet.service", "exclusive": False}], [
            flow(0, 1, 1, "tcp", "10.0.0.1:5000", "10.0.0.9:80"), flow(1, 5, 2, "tcp", "10.0.0.1:10250", "10.0.0.9:9")], [
            (9.0, 9.1, []), (20.0, 20.1, [[0, 10, 1, 0, 0, 0, 0, 12.0, 11.0], [1, size, 0, 0, 0, 0, 0, 12.0, 11.0]])])
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)
    kubelet = reduced["unowned"]["unowned:/system.slice/kubelet.service"]
    assert kubelet["bytes"] == 4_000_000 and kubelet["by_host"] == {"a": 3_000_000, "b": 1_000_000}
    lines = {w.split(":", 1)[0]: w for w in reduced["notes"]}
    assert lines["host a"].startswith("host a: 3.0 MB of other host traffic") and (
        lines["host b"].startswith("host b: 1.0 MB of other host traffic"))


K3S = "/system.slice/docker-" + "d" * 64 + ".scope/system.slice/system-k3s.slice"


def _k3s_leaf(pod: str, container: str) -> str:
    return f"{K3S}/kubepods-pod{pod}.slice:cri-containerd:{container * 64}"


def test_unowned_traffic_inside_the_releases_pods_warns_and_the_rest_of_the_host_is_a_note(tmp_path):
    """On a K3s host, traffic no owner holds is almost all the host's own (the K3s server, other system services,
    avahi, another Pod). Only the unlisted containers of the release's Pods (K3s's flat
    ``kubepods-pod<uid>.slice:cri-containerd:<id>`` leaves) are a coverage gap."""
    app, other = "0a1b2c3d_0000_4000_8000_00000000000a", "0a1b2c3d_0000_4000_8000_00000000000b"
    cgroups = [
        {"id": 1, "owner": "app", "path": _k3s_leaf(app, "c"), "exclusive": True, "netns": 50},
        {"id": 2, "owner": "app.main", "path": _k3s_leaf(app, "b"), "exclusive": True, "netns": 50},
        {"id": 3, "owner": None, "path": _k3s_leaf(app, "9"), "exclusive": False, "netns": 50},  # unlisted container
        {"id": 4, "owner": None, "path": f"{K3S}/k3s.service", "exclusive": False, "netns": 40},
        {"id": 5, "owner": None, "path": "/system.slice/system-backup.slice/backup.service", "exclusive": False,
         "netns": 40},
        {"id": 6, "owner": None, "path": "/system.slice/avahi-daemon.service", "exclusive": False, "netns": 40},
        {"id": 7, "owner": None, "path": _k3s_leaf(other, "d"), "exclusive": False, "netns": 60},  # another Pod
        {"id": 8, "owner": None, "path": "/system.slice/rpcbind.socket", "exclusive": False}]
    write_flows(tmp_path / "node0/artifacts/flows/flows.jsonl", cgroups, [
        flow(0, 2, 1, "tcp", "10.0.0.9:50051", "10.0.0.12:46428"),
        *(flow(i, i + 2, i + 10, "tcp", f"10.0.0.{i}:{6000 + i}", f"10.0.0.99:{7000 + i}") for i in range(1, 7))], [
        (9.0, 9.1, []), (20.0, 20.1, [[0, 10, 10, 0, 0, 0, 0, 19.0, 12.0], [1, 1_200_000, 0, 0, 0, 0, 0, 19.0, 12.0],
                                      [2, 300_000_000, 0, 0, 0, 0, 0, 19.0, 12.0], [3, 80_000_000, 0, 0, 0, 0, 0, 19.0, 12.0],
                                      [4, 1_500_000, 0, 0, 0, 0, 0, 19.0, 12.0], [5, 60_000_000, 0, 0, 0, 0, 0, 19.0, 12.0],
                                      [6, 1_600, 0, 0, 0, 0, 0, 19.0, 12.0]])])
    reduced = tcp.reduce_tcp(tmp_path, ["node0"], {**CLOCK, "kernels": {"node0": "boot"}}, "node0", 9.5, 19.5)
    scopes = {name: entry["scope"] for name, entry in reduced["unowned"].items()}
    assert scopes == {f"unowned:{_k3s_leaf(app, '9')}": "release", f"unowned:{K3S}/k3s.service": "host",
                      "unowned:/system.slice/system-backup.slice/backup.service": "host",
                      "unowned:/system.slice/avahi-daemon.service": "host", f"unowned:{_k3s_leaf(other, 'd')}": "host",
                      "unowned:/system.slice/rpcbind.socket": "host"}
    assert reduced["warnings"] == ["host node0: traffic no owner holds; 1.2 MB unattributed in the release's Pods and "
                                   "containers"]
    assert reduced["notes"] == [
        "host node0: 441.5 MB of other host traffic, outside the release (k3s.service 300.0 MB, "
        "backup.service 80.0 MB, kubepods-pod0a1b2c3d_0000_4000_8000_00000000000b.slice:cri-containerd:"
        "dddddddddddd 60.0 MB, 2 more)"]


def test_a_container_sharing_an_owners_network_is_the_releases_unless_the_host_uses_that_network_too(tmp_path):
    """Docker: a sidecar in an owner container's network namespace is the release's; with host networking every
    container shares the host's namespace with its services, so another container there is the host's."""
    cgroups = [
        {"id": 1, "owner": "app", "path": "/system.slice/docker-" + "a" * 64 + ".scope", "exclusive": True, "netns": 5},
        {"id": 2, "owner": None, "path": "/system.slice/docker-" + "b" * 64 + ".scope", "exclusive": False, "netns": 5},
        {"id": 3, "owner": "render", "path": "/system.slice/docker-" + "c" * 64 + ".scope", "exclusive": True, "netns": 1},
        {"id": 4, "owner": None, "path": "/system.slice/docker-" + "e" * 64 + ".scope", "exclusive": False, "netns": 1},
        {"id": 5, "owner": None, "path": "/system.slice/sshd.service", "exclusive": False, "netns": 1},
        {"id": 6, "owner": None, "path": "/user.slice/session-1.scope", "exclusive": False, "netns": 1,
         "owners": ["tool"]}]  # an owner's process shares it: the cookie join missed this flow
    write_flows(tmp_path / "a/artifacts/flows/flows.jsonl", cgroups,
                [flow(i, i + 1, i, "tcp", f"10.0.0.{i}:{6000 + i}", f"10.0.0.99:{7000 + i}") for i in range(6)],
                [(9.0, 9.1, []), (20.0, 20.1, [[i, 1000, 0, 0, 0, 0, 0, 19.0, 12.0] for i in range(6)])])
    reduced = tcp.reduce_tcp(tmp_path, ["a"], CLOCK, "a", 9.5, 19.5)
    assert {name.rsplit("/", 1)[-1][:9]: entry["scope"] for name, entry in reduced["unowned"].items()} == {
        "docker-bb": "release", "docker-ee": "host", "sshd.serv": "host", "session-1": "release"}
    assert reduced["warnings"] == ["host a: traffic no owner holds; 0.0 MB unattributed in the release's Pods and "
                                   "containers"]
    assert reduced["notes"] == ["host a: 0.0 MB of other host traffic, outside the release (docker-eeeeeeeeeeee.scope "
                                "0.0 MB, sshd.service 0.0 MB)"]


def test_a_flow_attributed_after_it_was_first_seen_keeps_its_baseline(tmp_path):
    path = tmp_path / "a/artifacts/flows/flows.jsonl"
    write_flows(path, [], [flow(0, 7, 1, "tcp", "10.0.0.1:1", "10.9.9.9:443")], [
        (9.0, 9.1, [[0, 100, 10, 0, 0, 0, 0, 9.0, 1.0]]), (20.0, 20.1, [[0, 400, 40, 0, 0, 0, 0, 19.0, 1.0]])])
    path.write_text(path.read_text() + json.dumps({"cgroup": {"id": 7, "owner": "app", "exclusive": True}}) + "\n")
    reduced = tcp.reduce_tcp(tmp_path, ["a"], CLOCK, "a", 9.5, 19.5)
    assert by_pair(reduced)[("app", "external", "tcp")] == 300


def test_a_service_client_and_the_server_it_reached_are_one_flow_pair_across_hosts(tmp_path):
    """The eBPF twin of the Kubernetes DNAT test: the client's peer is the Service address, the server's peer the
    client's own address; the client address joins them (``_Ends``)."""
    write_flows(tmp_path / "a/artifacts/flows/flows.jsonl", [{"id": 1, "owner": "client", "exclusive": True}],
                [flow(0, 1, 1, "tcp", "10.0.0.5:40000", "10.96.0.10:80")],
                [(9.0, 9.1, []), (20.0, 20.1, [[0, 300, 3000, 0, 0, 0, 0, 15.0, 14.0]])])
    write_flows(tmp_path / "b/artifacts/flows/flows.jsonl", [{"id": 2, "owner": "server", "exclusive": True}],
                [flow(0, 2, 2, "tcp", "10.0.1.6:8080", "10.0.0.5:40000")],
                [(9.0, 9.1, []), (20.0, 20.1, [[0, 3000, 300, 0, 0, 0, 0, 15.0, 14.0]])])
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)
    assert by_pair(reduced) == {("client", "server", "tcp"): 300, ("server", "client", "tcp"): 3000}


def test_loopback_flows_join_only_within_their_cgroups_network_namespace(tmp_path):
    """The eBPF twin of the loopback scope test: two Pods each use 127.0.0.1:5000 <-> :6000 in their own netns."""
    cgroups = [{"id": 1, "owner": "a1", "exclusive": True, "netns": 11}, {"id": 2, "owner": "a2", "exclusive": True, "netns": 11},
               {"id": 3, "owner": "b1", "exclusive": True, "netns": 22}, {"id": 4, "owner": "b2", "exclusive": True, "netns": 22}]
    write_flows(tmp_path / "a/artifacts/flows/flows.jsonl", cgroups, [
        flow(0, 1, 1, "tcp", "127.0.0.1:5000", "127.0.0.1:6000"), flow(1, 2, 2, "tcp", "127.0.0.1:6000", "127.0.0.1:5000"),
        flow(2, 3, 3, "tcp", "127.0.0.1:5000", "127.0.0.1:6000"), flow(3, 4, 4, "tcp", "127.0.0.1:6000", "127.0.0.1:5000")],
        [(9.0, 9.1, []), (20.0, 20.1, [[0, 10, 0, 0, 0, 0, 0, 15.0, 14.0], [1, 0, 10, 0, 0, 0, 0, 15.0, 14.0],
                                       [2, 20, 0, 0, 0, 0, 0, 15.0, 14.0], [3, 0, 20, 0, 0, 0, 0, 15.0, 14.0]])])
    reduced = tcp.reduce_tcp(tmp_path, ["a"], CLOCK, "a", 9.5, 19.5)
    assert by_pair(reduced) == {("a1", "a2", "tcp"): 10, ("b1", "b2", "tcp"): 20}


def test_a_per_process_split_names_an_ebpf_flow_by_its_tcp_sampler_twins_pid(tmp_path):
    """A recipe that splits each container per process (``processes``) keeps its service edges on an eBPF host: a
    flow in an exclusive cgroup has no join and so no pid, and borrows its TCP sampler twin's by cookie. A flow the
    sampler never listed (the short-lived TCP one, the UDP ones) stays unattributed evidence."""
    two_traced_hosts(tmp_path)
    processes = {"a": {10: "frontend"}, "b": {20: "renderer"}}
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5, processes=processes)
    assert reduced["hosts"]["a"]["source"] == "ebpf"
    assert by_pair(reduced) == {("frontend", "renderer", "tcp"): 500000, ("renderer", "frontend", "tcp"): 20000}
    assert reduced["unattributed"] == {"app": 600 + 3000 + 40, "render": 60 + 200}
    series = tcp.traffic_series(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5, processes=processes)
    assert {(e["source"], e["target"], e["protocol"]) for e in series["edges"]} == {
        ("frontend", "renderer", "tcp"), ("renderer", "frontend", "tcp")}


def test_a_tracer_that_never_measured_falls_back_to_the_tcp_sampler_with_a_warning_naming_why(tmp_path):
    two_traced_hosts(tmp_path)
    path = tmp_path / "a/artifacts/flows/flows.jsonl"
    path.write_text(json.dumps({"flow_error": {"stage": "sudo", "errno": 1, "message": "a password is required"}}) + "\n")
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)
    assert reduced["traffic_sources"]["a"]["links"] == "sock_diag"
    assert reduced["traffic_sources"]["a"]["reason"] == "no passwordless sudo (a password is required)"
    assert reduced["traffic_sources"]["a"]["ebpf"] == "unavailable"
    assert reduced["fallback"] == [{"host": "a", "reason": "no passwordless sudo (a password is required)"}]
    assert reduced["warnings"][0] == ("a: eBPF unavailable (no passwordless sudo (a password is required)); links from "
                                      "the TCP sampler (TCP only, UDP not measured)")
    # Host a's sockets join host b's flows by tuple: TCP only from a's side, b's UDP has no owned peer on a.
    pairs = by_pair(reduced)
    assert pairs[("app", "render", "tcp")] == 500000 and ("app", "render", "udp") not in pairs
    assert {p["traffic_source"] for p in reduced["pairs"] if p["source"] == "app"} == {"sock_diag"}
    assert reduced["source"].count(" / ") == 1  # Both sources named.


@pytest.mark.parametrize(("change", "reason"), [
    (lambda root: (root / "a/artifacts/flows/flows.jsonl").unlink(), "flows.jsonl missing"),
    (lambda root: _append(root / "a/artifacts/flows/flows.jsonl", {"flow_error": {"stage": "prog_load", "errno": 13,
                                                                                  "message": "verifier rejected"}}),
     "prog_load failed: verifier rejected (errno 13)"),
])
def test_each_reason_to_fall_back_is_named(tmp_path, change, reason):
    two_traced_hosts(tmp_path)
    change(tmp_path)
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)
    assert reduced["fallback"] == [{"host": "a", "reason": reason}]


def _append(path: Path, row: dict):
    path.write_text(path.read_text() + json.dumps(row) + "\n")


def test_reads_stopped_before_the_window_ended_fall_back_and_say_why(tmp_path):
    two_traced_hosts(tmp_path)
    path = tmp_path / "a/artifacts/flows/flows.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1] + [json.dumps({"flow_error": {"stage": "read", "errno": 5, "message": "EIO"}})]) + "\n")
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)
    assert reduced["fallback"] == [{"host": "a", "reason": "eBPF reads do not bracket the measured window "
                                                           "(read failed: EIO (errno 5))"}]
    # A read error after the window ended costs nothing.
    two_traced_hosts(tmp_path)
    _append(path, {"flow_error": {"stage": "read", "errno": 5, "message": "EIO"}})
    assert not tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)["fallback"]


@pytest.mark.parametrize(("lost", "falls_back"), [(5000, False), (6000, True)])
def test_bytes_a_full_map_lost_send_the_host_to_the_fallback_only_above_one_percent(tmp_path, lost, falls_back):
    two_traced_hosts(tmp_path)
    path = tmp_path / "a/artifacts/flows/flows.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    reads = [row for row in rows if "start_ns" in row]
    reads[0]["drops"] = {"map_full": 2, "parse": 0, "lost_bytes": 100}  # Before the window: not counted.
    reads[1]["drops"] = {"map_full": 9, "parse": 3, "lost_bytes": 100 + lost}
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)
    # The window's bytes on a: 500000 + 20000 + 3200 + 200 + 660 = 524060; 1 % of it is 5240.6.
    assert bool(reduced["fallback"]) is falls_back
    if falls_back:
        assert reduced["fallback"][0]["reason"].startswith("flow map full: 6000 B lost, 1.1 %")
    else:
        assert reduced["hosts"]["a"]["flows"]["map_full"] == 7 and reduced["hosts"]["a"]["flows"]["lost_bytes"] == 5000
        assert any(w.startswith("host a: 7 packets not counted (flow map full, 5000 B), 3 packets unparsed") for w in reduced["warnings"])


@pytest.mark.parametrize(("kept", "falls_back"), [(3000, False), (9000, True)])
def test_bytes_a_full_map_kept_without_ports_are_warned_about_and_owners_count_as_lost(tmp_path, kept, falls_back):
    """The overflow map keeps a full flow map's bytes per cgroup, without ports, so they are in no pair: named per
    owner in the host's warning, and an owner's count towards the 1 % rule (an unowned cgroup's do not)."""
    two_traced_hosts(tmp_path)
    path = tmp_path / "a/artifacts/flows/flows.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    reads = [row for row in rows if "start_ns" in row]
    reads[0]["overflow"] = {"100": [500, 5]}  # Before the window: not counted.
    reads[1]["overflow"] = {"100": [500 + kept, 9], "999": [200000, 90]}
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)
    assert bool(reduced["fallback"]) is falls_back
    if falls_back:
        assert reduced["fallback"][0]["reason"].startswith(f"flow map full: {kept} B lost ({kept} B of the owners' "
                                                           "kept without ports)")
    else:
        assert reduced["hosts"]["a"]["flows"]["overflow"] == {"100": [kept, 4], "999": [200000, 90]}
        line = next(w for w in reduced["warnings"] if w.startswith("host a: "))
        assert "0.2 MB kept without ports (flow map full; not in pairs: unowned:cgroup 999 0.2 MB, app 0.0 MB)" in line


def test_lost_bytes_named_as_the_tracer_reads_them_count_the_same(tmp_path):
    two_traced_hosts(tmp_path)
    path = tmp_path / "a/artifacts/flows/flows.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    [row for row in rows if "start_ns" in row][1]["drops"] = {"map_full": 9, "map_full_bytes": 6000, "parse": 0}
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    assert tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)["fallback"][0]["reason"].startswith(
        "flow map full: 6000 B lost")


def test_full_map_packets_without_their_bytes_are_refused(tmp_path):
    two_traced_hosts(tmp_path)
    path = tmp_path / "a/artifacts/flows/flows.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    [row for row in rows if "start_ns" in row][1]["drops"] = {"map_full": 1, "parse": 0}
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    assert tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)["fallback"][0]["reason"] == (
        "flow map full: 1 packet(s) lost, their bytes not counted")


def test_a_tracer_that_attributes_nothing_while_the_sampler_saw_the_owners_bytes_is_unattributed(tmp_path):
    two_traced_hosts(tmp_path)
    path = tmp_path / "a/artifacts/flows/flows.jsonl"
    path.write_text("\n".join(line for line in path.read_text().splitlines() if '"cgroup": {' not in line) + "\n")
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)
    assert reduced["fallback"][0]["reason"].startswith("unattributed: no eBPF bytes are the owners' while the TCP "
                                                       "sampler saw 520000 B")


def test_the_controllers_reason_for_not_tracing_is_the_fallback_reason_and_not_asking_is_no_warning(tmp_path):
    two_traced_hosts(tmp_path)
    (tmp_path / "a/artifacts/flows/flows.jsonl").unlink()
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5, flow_problems={"a": "no passwordless sudo"})
    assert reduced["fallback"] == [{"host": "a", "reason": "no passwordless sudo"}]
    # A sampler the tracer was not asked for (``Measure(flows=False)``, or a run from before it) warns of nothing.
    path = tmp_path / "a/artifacts/tcp/tcp.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["header"]["flows"] = None
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)
    assert not reduced["fallback"] and not reduced["warnings"]
    assert reduced["traffic_sources"]["a"] == {"links": "sock_diag", "protocols": ["tcp"], "ebpf": "off",
                                               "reason": "not requested", "totals": "interface counters",
                                               "shared_memory": "on"}
    # Turned off by the run: one fixed reason, whatever the controller wrote, and no warning either.
    off = "the eBPF flow tracer was turned off (Measure(flows=False))"
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5, flow_problems={"a": off})
    assert not reduced["fallback"] and not reduced["warnings"]
    assert reduced["traffic_sources"]["a"]["reason"] == tcp.OFF == "turned off (Measure(flows=False))"
    assert reduced["traffic_sources"]["a"]["ebpf"] == "off"
    # The legend's line says "eBPF off", never "eBPF unavailable", for the user's own choice.
    assert tcp.traffic_sources_line(reduced["traffic_sources"]) == (
        "Links: TCP sampler (TCP only) on a; eBPF (TCP + UDP) on b · eBPF off on a · Totals: interface counters · "
        "Shared memory: on")


def test_ebpf_off_reads_the_records_field_and_the_reason_only_of_older_records():
    """A choice is told from a failure by the record's ``ebpf`` field, whatever its reason says; a record written
    before the field existed is read by its reason."""
    assert tcp.ebpf_off({"ebpf": "off", "reason": "any wording"})
    assert not tcp.ebpf_off({"ebpf": "unavailable", "reason": "not requested"})
    assert not tcp.ebpf_off({"ebpf": "on", "reason": None})
    assert tcp.ebpf_off({"reason": "not requested"}) and tcp.ebpf_off({"reason": tcp.OFF})
    assert not tcp.ebpf_off({"reason": "no passwordless sudo"}) and not tcp.ebpf_off({})
    line = tcp.traffic_sources_line({"a": {"links": "sock_diag", "ebpf": "off", "reason": "skipped by the recipe"}})
    assert "eBPF off on a" in line and "unavailable" not in line


def test_a_host_with_neither_source_has_no_links_and_says_why(tmp_path):
    two_traced_hosts(tmp_path)
    (tmp_path / "a/artifacts/flows/flows.jsonl").unlink()
    (tmp_path / "a/artifacts/tcp/tcp.jsonl").unlink()
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5, flow_problems={"a": "no passwordless sudo"})
    assert reduced["failures"][0].startswith("a: no TCP samples")
    record = reduced["traffic_sources"]["a"]
    assert record["links"] == "none" and record["protocols"] == [] and record["shared_memory"] == "off"
    assert record["ebpf"] == "unavailable"
    assert record["reason"].startswith("eBPF: no passwordless sudo; TCP sampler: no TCP samples")
    assert reduced["warnings"][0].startswith("a: eBPF unavailable (no passwordless sudo); no traffic links (no TCP samples")


def test_the_cross_check_passes_within_tolerance_and_reports_short_lived_flows_only_ebpf_saw(tmp_path):
    two_traced_hosts(tmp_path)
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)
    check = reduced["cross_check"]
    assert check["verdict"] == "pass" and set(check["hosts"]) == {"a", "b"}
    a = check["hosts"]["a"]
    assert a["only_ebpf"] == 1 and a["only_sock_diag"] == 0 and a["compared"] == 1  # only_ebpf: the short-lived one.
    out = next(p for p in a["pairs"] if p["direction"] == "out")
    assert out == {"source": "app", "target": "render", "direction": "out", "ebpf": 500000, "sock_diag": 500000,
                   "ratio": 1.0, "verdict": "pass", "retransmit_bytes": 0, "connections": 1,
                   # 64 KiB plus the rate (500000 B over 11 s) times the boundary uncertainty (0.6 s)
                   "tolerance": pytest.approx(65536 + 500000 / 11 * .6, abs=.1)}


def test_ebpf_short_of_tcp_info_beyond_the_window_edge_fails_the_cross_check_as_a_warning(tmp_path):
    two_traced_hosts(tmp_path)
    path = tmp_path / "a/artifacts/tcp/tcp.jsonl"
    write_tcp(path, [{"id": 0, "inode": 1, "owner": "app", "pid": 10, "local": "10.0.0.1:9000", "peer": "10.0.0.2:7000",
                      "cookie": 11}], [(9.0, 9.1, [[0, 1000, 100]]), (20.0, 20.1, [[0, 701000, 20100]])])
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)
    assert reduced["cross_check"]["verdict"] == "fail" and reduced["cross_check"]["hosts"]["b"]["verdict"] == "pass"
    assert reduced["warnings"] == ["a: eBPF and tcp_info disagree on 1 long-lived TCP pair direction(s): "
                                   "app -> render out 500000 B vs 700000 B"]
    assert not reduced["failures"]


def test_a_long_lived_connection_ebpf_counted_nothing_for_fails_the_cross_check(tmp_path):
    """Driven from the sampler's side: tcp_info's 500 kB against eBPF's 0 for the same cookie is bytes eBPF missed,
    a failure, never a check with nothing to compare. A flow eBPF has no line for at all counts 0 the same way."""
    two_traced_hosts(tmp_path)
    path = tmp_path / "a/artifacts/flows/flows.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    [row for row in rows if "start_ns" in row][1]["f"][0] = [0, 1000, 100, 1100, 150, 10, 5, 9 * NS, 1 * NS]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    check = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)["cross_check"]["hosts"]["a"]
    assert check["verdict"] == "fail" and check["only_sock_diag"] == 0
    out = next(p for p in check["pairs"] if p["direction"] == "out")
    assert (out["source"], out["target"], out["ebpf"], out["sock_diag"]) == ("app", "render", 0, 500000)
    for row in rows:  # No flow line and no counters for the connection at all.
        row["f"] = [entry for entry in row.get("f", []) if entry[0] != 0] if "start_ns" in row else None
    path.write_text("\n".join(json.dumps({k: v for k, v in row.items() if v is not None}) for row in rows
                              if row.get("flow", {}).get("id") != 0) + "\n")
    check = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)["cross_check"]["hosts"]["a"]
    assert check["verdict"] == "fail" and check["only_sock_diag"] == 1


def test_a_cross_check_with_no_long_lived_connection_is_inconclusive_not_a_pass(tmp_path):
    two_traced_hosts(tmp_path)
    for host, ident in (("a", 0), ("b", 0)):  # The sampler listed the connection on one read only (the last).
        path = tmp_path / f"{host}/artifacts/tcp/tcp.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        [row for row in rows if "start_ns" in row][0]["c"] = []
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    assert tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)["cross_check"]["verdict"] == "inconclusive"


def _opened_inside_the_window(root: Path, ebpf_out_at_end: int = 501000):
    """Host a alone, as a Kubernetes install's window has it: the samplers start before any Pod, so the window opens
    before the connection does. Both sources first see it at 12 s (tcp_info counting from its birth, eBPF from its
    first packet), the sampler lists it again at 15 s and last at 18 s; it closes before 20 s, the tracer counting
    5000 B more (its last data and FIN) after the sampler's last listing."""
    write_flows(root / "a/artifacts/flows/flows.jsonl",
                [{"id": 100, "owner": "app", "path": "/kubepods/pod-a/cri-a", "exclusive": True, "netns": 1}],
                [flow(0, 100, 11, "tcp", "10.0.0.1:9000", "10.0.0.2:7000")], [
        (9.0, 9.1, []), (12.0, 12.1, [[0, 1000, 100, 1100, 150, 10, 5, 12.0, 11.0]]),
        (15.0, 15.1, [[0, 301000, 10100, 320000, 11000, 200, 150, 15.0, 11.0]]),
        (18.0, 18.1, [[0, ebpf_out_at_end, 20100, 520000, 21000, 400, 300, 18.0, 11.0]]),
        (20.0, 20.1, [[0, ebpf_out_at_end + 5000, 20100, 525000, 21000, 405, 300, 19.0, 11.0]])])
    write_tcp(root / "a/artifacts/tcp/tcp.jsonl", [
        {"id": 0, "inode": 1, "owner": "app", "pid": 10, "local": "10.0.0.1:9000", "peer": "10.0.0.2:7000", "cookie": 11}],
        [(9.0, 9.1, []), (12.0, 12.1, [[0, 1000, 100]]), (15.0, 15.1, [[0, 301000, 10100]]),
         (18.0, 18.1, [[0, 501000, 20100]]), (20.0, 20.1, [])])


def test_a_connection_opened_inside_the_window_is_cross_checked_over_the_reads_that_saw_it(tmp_path):
    """A Kubernetes run's cross-check can be inconclusive with no pair (only_sock_diag 0, no_cookie 0): every
    connection has its eBPF twin, but none is present at the read bracketing the window's start, which a
    Kubernetes install's window opens before any Pod. Each connection is compared from the first read that listed
    it to the last one that changed it, both sources subtracting their own value at the first."""
    _opened_inside_the_window(tmp_path)
    check = tcp.reduce_tcp(tmp_path, ["a"], CLOCK, "a", 9.5, 19.5)["cross_check"]["hosts"]["a"]
    assert check["verdict"] == "pass" and check["compared"] == 1
    out = next(p for p in check["pairs"] if p["direction"] == "out")
    assert (out["ebpf"], out["sock_diag"], out["connections"]) == (500000, 500000, 1)  # 12 s to 18 s, not the FIN.
    assert out["tolerance"] == pytest.approx(65536 + 500000 / 6 * .6, abs=.1)  # Its rate over its own 6 s.


def test_a_connection_opened_inside_the_window_that_ebpf_undercounted_fails_the_cross_check(tmp_path):
    _opened_inside_the_window(tmp_path, ebpf_out_at_end=301000)
    check = tcp.reduce_tcp(tmp_path, ["a"], CLOCK, "a", 9.5, 19.5)["cross_check"]["hosts"]["a"]
    out = next(p for p in check["pairs"] if p["direction"] == "out")
    assert check["verdict"] == "fail" and (out["ebpf"], out["sock_diag"]) == (300000, 500000)


def test_an_unreadable_owner_process_costs_an_ebpf_host_nothing_when_every_owner_cgroup_is_exclusive(tmp_path):
    two_traced_hosts(tmp_path)
    path = tmp_path / "a/artifacts/tcp/tcp.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    [row for row in rows if "start_ns" in row][0].update(unreadable_processes=2, unreadable_stat=1)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)
    assert not reduced["failures"] and reduced["hosts"]["a"]["source"] == "ebpf"
    assert reduced["hosts"]["a"]["gate_waived"].startswith("TCP ownership incomplete at -0.5 s: 2 unreadable")
    assert "host a: 2 processes unreadable (1 by stat), ownership gate waived: " in reduced["warnings"][0]
    # A shared owner cgroup needs the process trees: the host is left out, as without eBPF.
    flows_path = tmp_path / "a/artifacts/flows/flows.jsonl"
    flows_path.write_text(flows_path.read_text().replace('"exclusive": true', '"exclusive": false'))
    reduced = tcp.reduce_tcp(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)
    assert reduced["failures"] == ["a: TCP ownership incomplete at -0.5 s: 2 unreadable process(es)"]
    assert reduced["traffic_sources"]["a"]["links"] == "none"


def test_the_ownership_gate_is_waived_only_when_no_owner_needs_a_join_and_every_owner_is_placed():
    exclusive = {1: {"owner": "a", "exclusive": True}}
    assert flows.exclusive_owners({"cgroups": exclusive}, {"a": []})
    # b and c share a cgroup: their flows are placed by joins through the process trees the sampler could not read.
    shared = {**exclusive, 2: {"owner": None, "exclusive": False, "owners": ["b", "c"]}}
    assert not flows.exclusive_owners({"cgroups": shared})
    # A plain process with foreign neighbours: one claimant, still no exclusive cgroup.
    assert not flows.exclusive_owners({"cgroups": {**exclusive, 2: {"owner": None, "exclusive": False, "owners": ["b"]}}})
    # An owner the sampler lists that no exclusive cgroup places.
    assert not flows.exclusive_owners({"cgroups": exclusive}, {"a": [], "b": []})
    # A cgroup no owner claims (the kubelet's) waives nothing and costs nothing.
    unclaimed = {**exclusive, 3: {"owner": None, "exclusive": False, "path": "/kubepods.slice"}}
    assert flows.exclusive_owners({"cgroups": unclaimed}, {"a": []})


def test_the_traffic_series_keeps_each_protocol_apart_and_names_its_source(tmp_path):
    two_traced_hosts(tmp_path)
    series = tcp.traffic_series(tmp_path, ["a", "b"], CLOCK, "a", 9.5, 19.5)
    keys = {(e["source"], e["target"], e["protocol"]) for e in series["edges"]}
    assert ("app", "render", "udp") in keys and ("app", "render", "tcp") in keys
    assert series["source"].startswith("per-flow kernel packet counters (eBPF), TCP and UDP")
    assert series["measured_by"] == "ebpf"  # The dashboard's track label names the tool from it.


def test_record_tcp_records_udp_metrics_traffic_sources_and_warns_without_failing(tmp_path):
    two_traced_hosts(tmp_path / "out")
    (tmp_path / "out/a/artifacts/flows/flows.jsonl").unlink()

    class Recorder:
        report_dir, artifact_dir = tmp_path, tmp_path / "artifacts"
        metrics, artifacts = {}, {}

        def record_metric(self, name, value, unit=None, description=None):
            self.metrics[name] = value

        def record_artifact(self, name, filename=None, content=None, mime_type=None, path=None):
            self.artifacts[name] = json.loads(content)

    attempt = SimpleNamespace(output=tmp_path / "out", telemetry=CLOCK, tcp_owners={"a": {}, "b": {}}, tcp_relays=[],
                              tcp_pairs=None, channels=None, traffic_artifact=None,
                              flow_problems={"a": "no passwordless sudo"})
    recorder = Recorder()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        problems = tcp.record_tcp(recorder, "f", 1, attempt, 9.5, 19.5, None, "a")
    assert problems[0] == "traffic: a: eBPF unavailable (no passwordless sudo); links from the TCP sampler (TCP only, UDP not measured)"
    assert any("no passwordless sudo" in str(w.message) for w in caught)
    assert attempt.traffic_sources["a"]["links"] == "sock_diag" and attempt.traffic_sources["b"]["links"] == "ebpf"
    assert recorder.artifacts["f-tcp-1"]["traffic_sources"] == attempt.traffic_sources
    # b's tracer measured its UDP; a's end, from the TCP sampler, has no UDP, so its peer is no known process.
    assert recorder.metrics["f.rep1.udp.render__external.bytes"] == 200
    assert {p["protocol"] for p in attempt.tcp_pairs} == {"tcp"}


def test_the_traffic_sources_line_says_what_measured_what_per_host_when_they_differ():
    on = {"links": "ebpf", "reason": None, "totals": "interface counters", "shared_memory": "on"}
    assert tcp.traffic_sources_line({"a": on, "b": on}) == (
        "Links: eBPF (TCP + UDP) · Totals: interface counters · Shared memory: on")
    fallback = {**on, "links": "sock_diag", "reason": "no passwordless sudo"}
    assert tcp.traffic_sources_line({"node1": fallback}) == (
        "Links: TCP sampler (TCP only) · eBPF unavailable on node1: no passwordless sudo · Totals: interface counters · "
        "Shared memory: on")
    assert tcp.traffic_sources_line({"a": on, "b": {**fallback, "shared_memory": "off"}}) == (
        "Links: eBPF (TCP + UDP) on a; TCP sampler (TCP only) on b · eBPF unavailable on b: no passwordless sudo · "
        "Totals: interface counters · Shared memory: on on a; off on b")
    assert tcp.traffic_sources_line({"a": {**on, "links": "sock_diag", "reason": "not requested"}}).startswith(
        "Links: TCP sampler (TCP only) · eBPF off on a · Totals")


def test_a_measured_edge_replaces_the_declared_interface_byte_edges_of_its_pair():
    declared = [{"id": "peer_tx", "source": "client", "target": "peer", "label": "gRPC · peer interface bytes",
                 "metrics": {"network_bytes": "p.rep{rep}.network.peer_tx.bytes"}},
                {"id": "peer_rx", "source": "peer", "target": "client", "label": "gRPC · peer interface bytes"},
                {"id": "other_tx", "source": "client", "target": "other", "label": "gRPC · peer interface bytes",
                 "metrics": {"network_bytes": "p.rep{rep}.network.other_tx.bytes"}},
                {"id": "semantic", "source": "client", "target": "peer", "label": "control"}]
    measured = tcp.tcp_edges("p", {1: [{"source": "client", "target": "peer", "bytes": 5, "cross_host": True}]})
    assert [e["id"] for e in tcp.replace_declared(declared, measured)] == ["other_tx", "semantic"]
    assert tcp.replace_declared(declared, []) == declared


def test_a_pods_client_ports_reused_across_services_join_by_learned_translations_and_its_ip_is_never_external(tmp_path):
    """The app-00 Pod's (10.0.0.12) containers reach server and store through their Services, and Linux gives one
    ephemeral port to two connections with different destinations (46428 to server's and store's Service, 53642 to
    server's from client-1 and store's from client-2). Each such client address is held by two clients and seen by
    two servers, so it alone joins nothing: without more, server.main <-> 10.0.0.12 and server.events <->
    10.0.0.12:53642 would be external. The translations the unique ports teach (each Service address to its server)
    join them. A server connection whose client no owned socket holds (a process of the Pod nobody lists) is the
    Pod's: an edge with ``app-00``, never external."""
    server_svc, store_svc = "10.96.0.20", "10.96.0.30"  # Service addresses; the Pods are 10.0.0.9 and 10.0.0.11.
    cgroups = [{"id": 1, "owner": "app-00.client-1", "exclusive": True, "netns": 10},
               {"id": 2, "owner": "app-00.client-2", "exclusive": True, "netns": 10},
               {"id": 3, "owner": "server.main", "exclusive": True, "netns": 20},
               {"id": 4, "owner": "server.events", "exclusive": True, "netns": 20},
               {"id": 5, "owner": "store.main", "exclusive": True, "netns": 30}]
    links = [  # (client cgroup, client port, Service address, server cgroup, server address)
        (2, 40000, f"{server_svc}:50051", 3, "10.0.0.9:50051"),  # unique ports: each teaches its Service's server
        (2, 40001, f"{server_svc}:50052", 4, "10.0.0.9:50052"),
        (1, 40002, f"{store_svc}:53052", 5, "10.0.0.11:53052"),
        (1, 46428, f"{server_svc}:50051", 3, "10.0.0.9:50051"),  # 46428 and 53642: each two clients', two servers' peer
        (1, 46428, f"{store_svc}:53052", 5, "10.0.0.11:53052"),
        (1, 53642, f"{server_svc}:50052", 4, "10.0.0.9:50052"),
        (2, 53642, f"{store_svc}:53052", 5, "10.0.0.11:53052")]
    lines, rows = [], []
    for n, (client, port, service, server, address) in enumerate(links):
        sent = 1000 * (n + 1)
        lines += [flow(2 * n, client, 2 * n + 1, "tcp", f"10.0.0.12:{port}", service),
                  flow(2 * n + 1, server, 2 * n + 2, "tcp", address, f"10.0.0.12:{port}")]
        rows += [[2 * n, sent, 10 * sent, 0, 0, 0, 0, 15.0, 14.0], [2 * n + 1, 10 * sent, sent, 0, 0, 0, 0, 15.0, 14.0]]
    lines.append(flow(99, 3, 99, "tcp", "10.0.0.9:50051", "10.0.0.12:46500"))  # its client is no owner's
    rows.append([99, 70, 7, 0, 0, 0, 0, 15.0, 14.0])
    write_flows(tmp_path / "a/artifacts/flows/flows.jsonl", cgroups, lines, [(9.0, 9.1, []), (20.0, 20.1, rows)])
    reduced = tcp.reduce_tcp(tmp_path, ["a"], CLOCK, "a", 9.5, 19.5)
    assert by_pair(reduced) == {
        ("app-00.client-2", "server.main", "tcp"): 1000, ("server.main", "app-00.client-2", "tcp"): 10000,
        ("app-00.client-2", "server.events", "tcp"): 2000, ("server.events", "app-00.client-2", "tcp"): 20000,
        ("app-00.client-1", "store.main", "tcp"): 3000 + 5000, ("store.main", "app-00.client-1", "tcp"): 30000 + 50000,
        ("app-00.client-1", "server.main", "tcp"): 4000, ("server.main", "app-00.client-1", "tcp"): 40000,
        ("app-00.client-1", "server.events", "tcp"): 6000, ("server.events", "app-00.client-1", "tcp"): 60000,
        ("app-00.client-2", "store.main", "tcp"): 7000, ("store.main", "app-00.client-2", "tcp"): 70000,
        ("server.main", "app-00", "tcp"): 70, ("app-00", "server.main", "tcp"): 7}
    assert reduced["external"] == []
    assert reduced["pod_unattributed"] == [{
        "owner": "server.main", "protocol": "tcp", "peer": "10.0.0.12", "sent": 70, "received": 7, "packets_sent": 0,
        "packets_received": 0, "connections": 1, "peer_ports": ["46500"], "local_ports": ["50051"], "pod": "app-00"}]
    assert reduced["connections"]["pod"] == 1 and reduced["connections"]["external"] == 0


def test_a_service_client_seen_as_two_flows_with_one_tuple_joins_its_server_both_times(tmp_path):
    """One client 4-tuple carried by two flows (a cookie that changed: the port reused for a new connection to the
    same Service) is one end: both flows reach the server through the Service, neither is external."""
    cgroups = [{"id": 1, "owner": "app-00.client", "exclusive": True, "netns": 10},
               {"id": 3, "owner": "server.main", "exclusive": True, "netns": 20}]
    write_flows(tmp_path / "a/artifacts/flows/flows.jsonl", cgroups, [
        flow(0, 1, 1, "tcp", "10.0.0.12:46428", "10.96.0.1:50051"), flow(1, 1, 2, "tcp", "10.0.0.12:46428", "10.96.0.1:50051"),
        flow(2, 3, 3, "tcp", "10.0.0.9:50051", "10.0.0.12:46428")],
        [(9.0, 9.1, []), (20.0, 20.1, [[0, 10, 20, 0, 0, 0, 0, 15.0, 14.0], [1, 30, 40, 0, 0, 0, 0, 15.0, 14.0],
                                        [2, 60, 40, 0, 0, 0, 0, 15.0, 14.0]])])
    reduced = tcp.reduce_tcp(tmp_path, ["a"], CLOCK, "a", 9.5, 19.5)
    assert reduced["external"] == []
    assert by_pair(reduced) == {("app-00.client", "server.main", "tcp"): 40, ("server.main", "app-00.client", "tcp"): 60}


def test_an_ambiguous_client_address_no_learned_translation_decides_joins_nothing(tmp_path):
    """Two clients share a port to two Services, and no unique connection taught where either Service leads: no
    pair is guessed. The servers' ends are still the client Pod's, never external."""
    cgroups = [{"id": 1, "owner": "app-00.client", "exclusive": True, "netns": 10},
               {"id": 3, "owner": "server.main", "exclusive": True, "netns": 20},
               {"id": 5, "owner": "store.main", "exclusive": True, "netns": 30}]
    write_flows(tmp_path / "a/artifacts/flows/flows.jsonl", cgroups, [
        flow(0, 1, 1, "tcp", "10.0.0.12:46428", "10.96.0.1:50051"), flow(1, 1, 2, "tcp", "10.0.0.12:46428", "10.96.0.2:53052"),
        flow(2, 3, 3, "tcp", "10.0.0.9:50051", "10.0.0.12:46428"), flow(3, 5, 4, "tcp", "10.0.0.11:53052", "10.0.0.12:46428")],
        [(9.0, 9.1, []), (20.0, 20.1, [[i, 10, 20, 0, 0, 0, 0, 15.0, 14.0] for i in range(4)])])
    reduced = tcp.reduce_tcp(tmp_path, ["a"], CLOCK, "a", 9.5, 19.5)
    assert {(row["owner"], row["pod"]) for row in reduced["pod_unattributed"]} == {
        ("server.main", "app-00"), ("store.main", "app-00")}
    assert {row["owner"] for row in reduced["external"]} == {"app-00.client"}  # Its peers are Service addresses.
    assert not any(p["source"] == "app-00.client" and p["target"] != "external" for p in reduced["pairs"])
