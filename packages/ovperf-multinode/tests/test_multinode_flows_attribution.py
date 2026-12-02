# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attribution of the flow tracer's cgroup ids to owners, against a fake ``/proc`` and ``/sys/fs/cgroup`` built in
``tmp_path``: a cgroup's id is its directory's inode there exactly as on a host, so ``CgroupOwners`` reads the fakes
as it reads the real trees. Also the socket cookie that sock_diag reports, which joins a flow in a shared cgroup to the
process holding its socket."""
import socket
import struct

import pytest

from ovperf.multinode import _coordination_node as node

UID = "0b3c5f8e-1a2b-4c3d-8e9f-0123456789ab"
POD = f"/kubepods.slice/kubepods-besteffort.slice/kubepods-besteffort-pod{UID.replace('-', '_')}.slice"
CID_A, CID_B, CID_C, SANDBOX = "a" * 64, "b" * 64, "c" * 64, "5" * 64
DOCKER_A, DOCKER_B = "1" * 64, "2" * 64


class Host:
    """A fake host: cgroup directories with their ``cgroup.procs`` and processes with their cgroup and netns."""

    def __init__(self, tmp_path):
        self.root, self.proc = tmp_path / "cgroup", tmp_path / "proc"
        self.root.mkdir()
        (self.root / "cgroup.procs").write_text("")
        self.netns = tmp_path / "netns"
        self.netns.mkdir()

    def cgroup(self, path: str, *pids: int) -> int:
        directory = self.root / path.lstrip("/")
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "cgroup.procs").write_text("".join(f"{pid}\n" for pid in pids))
        return directory.stat().st_ino

    def process(self, pid: int, path: str, netns: str = "host") -> None:
        """A process in ``path``, its netns a link to a shared file per name, so one name is one inode."""
        (self.proc / str(pid) / "ns").mkdir(parents=True)
        (self.proc / str(pid) / "cgroup").write_text(f"0::{path}\n")
        target = self.netns / netns
        target.touch()
        (self.proc / str(pid) / "ns" / "net").symlink_to(target)

    def inode(self, netns: str) -> int:
        return (self.netns / netns).stat().st_ino

    def owners(self) -> node.CgroupOwners:
        return node.CgroupOwners(self.root, self.proc)


@pytest.fixture
def host(tmp_path):
    return Host(tmp_path)


def by_id(records):
    return {record["id"]: record for record in records}


# -- containers ------------------------------------------------------------------------------------------------------

def test_a_kubernetes_container_is_exclusive_by_identity_and_an_exec_in_it_is_a_warning(host):
    """The container's init is the owner's root; a ``kubectl exec`` lands in the same leaf without descending from
    it. The leaf stays the owner's (its short-lived and UDP flows with it), and the stranger is counted, not used."""
    leaf = f"{POD}/cri-containerd-{CID_A}.scope"
    ident = host.cgroup(leaf, 101, 102, 900)
    for pid in (101, 102, 900):
        host.process(pid, leaf, "pod")
    owners = host.owners()
    (record,) = owners.rescan({"app.main": [[101, "60"]]}, {101: "app.main", 102: "app.main"})
    assert record == {"id": ident, "path": leaf, "owner": "app.main", "exclusive": True, "extra_pids": 1,
                      "netns": host.inode("pod")}
    assert owners.owner(ident) == "app.main" and not owners.needs_join(ident)


def test_the_extra_pids_warning_keeps_the_most_seen_so_exec_probes_do_not_rewrite_the_record(host):
    leaf = f"/system.slice/docker-{DOCKER_A}.scope"
    host.cgroup(leaf, 10, 11)
    host.process(10, leaf)
    host.process(11, leaf)
    owners, roots = host.owners(), {"app": [[10, "1"]]}
    assert owners.rescan(roots, {10: "app"})[0]["extra_pids"] == 1
    host.cgroup(leaf, 10)  # The probe exited.
    assert owners.rescan(roots, {10: "app"}) == []
    host.cgroup(leaf, 10, 11, 12)
    host.process(12, leaf)
    assert owners.rescan(roots, {10: "app"})[0]["extra_pids"] == 2


def test_two_docker_owners_in_one_container_share_it_and_its_remainder_is_named_after_the_container(host):
    """Docker owners are processes, not containers: two of them in one container leave its flows to the cookie join,
    and what the join cannot reach is reported under the container's name, never anonymously."""
    leaf = f"/system.slice/docker-{DOCKER_A}.scope"
    ident = host.cgroup(leaf, 10, 20)
    host.process(10, leaf)
    host.process(20, leaf)
    owners = host.owners()
    (record,) = owners.rescan({"client": [[10, "1"]], "server": [[20, "2"]]}, {10: "client", 20: "server"})
    assert record["owner"] is None and record["exclusive"] is False
    assert record["owners"] == ["client", "server"] and record["name"] == f"container {DOCKER_A[:12]}"
    assert owners.needs_join(ident) and owners.owner(ident) is None
    (named,) = host.owners().rescan({"client": [[10, "1"]], "server": [[20, "2"]]}, {10: "client", 20: "server"},
                                    names={DOCKER_A: "web-1"})
    assert named["name"] == "web-1"


def test_two_docker_containers_on_the_host_network_are_told_apart_by_their_cgroups(host):
    ids = {}
    for pid, cid, owner in ((10, DOCKER_A, "front"), (20, DOCKER_B, "back")):
        path = f"/system.slice/docker-{cid}.scope"
        ids[owner] = host.cgroup(path, pid)
        host.process(pid, path)
    owners = host.owners()
    records = by_id(owners.rescan({"front": [[10, "1"]], "back": [[20, "2"]]}, {10: "front", 20: "back"}))
    assert {records[i]["owner"] for i in ids.values()} == {"front", "back"}
    assert records[ids["front"]]["netns"] == records[ids["back"]]["netns"] == host.inode("host")


# -- plain processes ---------------------------------------------------------------------------------------------------

def test_a_plain_process_cgroup_is_exclusive_only_when_every_process_in_it_is_the_owners(host):
    session = "/user.slice/user-1000.slice/session-3.scope"
    ident = host.cgroup(session, 10, 11)
    host.process(10, session)
    host.process(11, session)
    owners = host.owners()
    (alone,) = owners.rescan({"app": [[10, "1"]]}, {10: "app", 11: "app"})
    assert alone["owner"] == "app" and alone["exclusive"] is True
    host.cgroup(session, 10, 11, 12)  # The user's shell, not the app's.
    host.process(12, session)
    (shared,) = owners.rescan({"app": [[10, "1"]]}, {10: "app", 11: "app"})
    assert shared["id"] == ident and shared["owner"] is None and shared["exclusive"] is False
    assert shared["owners"] == ["app"] and "name" not in shared
    assert owners.needs_join(ident)


def test_an_unreadable_cgroup_procs_is_not_exclusive(host):
    session = "/user.slice/session-4.scope"
    host.cgroup(session, 10)
    host.process(10, session)
    (host.root / session.lstrip("/") / "cgroup.procs").unlink()
    (record,) = host.owners().rescan({"app": [[10, "1"]]}, {10: "app"})
    assert record["exclusive"] is False and record["owner"] is None


# -- identity ----------------------------------------------------------------------------------------------------------

def test_an_unverified_kubernetes_root_is_placed_by_its_host_view_cgroup_path(host):
    """Its ticks could not be verified, so its pid places nothing (it may be another process now); the path
    ``POD_ROOTS`` read, on the host, still names its container."""
    leaf = f"{POD}/cri-containerd-{CID_A}.scope"
    ident = host.cgroup(leaf, 101)
    host.process(101, leaf, "pod")
    owners = host.owners()
    (record,) = owners.rescan({"app.main": [[101, "60", leaf]]}, {})
    assert record["owner"] == "app.main" and record["exclusive"] is True and record["id"] == ident
    assert record["extra_pids"] == 1  # Unverified, the process in it is not known to be the owner's.
    assert owners.walks == 0  # A path needs no walk.


@pytest.mark.parametrize("path", [f"/system.slice/docker-{DOCKER_A}.scope", f"/docker/{DOCKER_A}"])
def test_an_unverified_docker_root_is_placed_by_its_container_id_under_either_cgroup_driver(host, path):
    ident = host.cgroup(path)
    host.cgroup("/system.slice/docker.service")
    owners = host.owners()
    (record,) = owners.rescan({"app": [[10, "1"]]}, {}, identities={"app": [DOCKER_A]})
    assert record["id"] == ident and record["path"] == path and record["owner"] == "app" and record["exclusive"]
    assert owners.rescan({"app": [[10, "1"]]}, {}, identities={"app": [DOCKER_A]}) == []
    assert owners.walks == 1  # Found once, remembered.


def test_a_verified_root_places_its_cgroup_by_its_pid_not_by_a_stale_identity(host):
    """A restart is a new container and a new cgroup id; the old record stays as it was."""
    old, new = f"/system.slice/docker-{DOCKER_A}.scope", f"/system.slice/docker-{DOCKER_B}.scope"
    old_id = host.cgroup(old, 10)
    host.process(10, old)
    owners = host.owners()
    (first,) = owners.rescan({"app": [[10, "1"]]}, {10: "app"})
    host.cgroup(old)  # Exited. (Kept: a fake tree's filesystem may reuse an inode, the kernel's cgroup ids never.)
    new_id = host.cgroup(new, 30)
    host.process(30, new)
    (second,) = owners.rescan({"app": [[10, "1"], [30, "5"]]}, {30: "app"})
    assert first["id"] == old_id and second["id"] == new_id and second["owner"] == "app"
    assert owners.records[old_id] == first


# -- ids only the flows name -------------------------------------------------------------------------------------------

def test_an_unlisted_leaf_under_a_known_pod_is_the_pods_component_via_the_pod(host):
    """An ephemeral container or one the status does not list yet: the Pod's, said so, not a container's."""
    sandbox, main = f"{POD}/cri-containerd-{SANDBOX}.scope", f"{POD}/cri-containerd-{CID_A}.scope"
    host.cgroup(sandbox, 100)
    host.cgroup(main, 101)
    debug = host.cgroup(f"{POD}/cri-containerd-{CID_C}.scope", 300)
    for pid, path in ((100, sandbox), (101, main), (300, f"{POD}/cri-containerd-{CID_C}.scope")):
        host.process(pid, path, "pod")
    owners = host.owners()
    records = by_id(owners.rescan({"app": [[100, "1"]], "app.main": [[101, "2"]]},
                                  {100: "app", 101: "app.main"}, seen=[debug]))
    assert records[debug] == {"id": debug, "owner": "app", "path": f"{POD}/cri-containerd-{CID_C}.scope",
                              "exclusive": True, "via": "pod", "netns": host.inode("pod")}
    assert owners.owner(debug) == "app"


def test_a_pod_whose_owners_are_only_containers_gives_its_unlisted_leaf_to_their_component(host):
    main, other = f"{POD}/cri-containerd-{CID_A}.scope", f"{POD}/cri-containerd-{CID_B}.scope"
    host.cgroup(main, 101)
    host.cgroup(other, 102)
    host.process(101, main)
    host.process(102, other)
    debug = host.cgroup(f"{POD}/cri-containerd-{CID_C}.scope")
    records = by_id(host.owners().rescan({"app.main": [[101, "2"]], "app.sidecar": [[102, "3"]]},
                                         {101: "app.main", 102: "app.sidecar"}, seen=[debug]))
    assert records[debug]["owner"] == "app" and records[debug]["via"] == "pod"


def test_a_cgroup_no_owner_placed_is_unowned_with_its_path_and_netns(host):
    kubelet = "/system.slice/k3s.service"
    ident = host.cgroup(kubelet, 50)
    host.process(50, kubelet, "node")
    owners = host.owners()
    (record,) = owners.rescan({}, {}, seen=[ident])
    assert record == {"id": ident, "owner": None, "path": kubelet, "exclusive": False, "netns": host.inode("node")}
    assert owners.rescan({}, {}, seen=[ident]) == []  # Written once.


def test_an_unowned_container_is_named_after_it(host):
    leaf = f"/system.slice/docker-{DOCKER_B}.scope"
    ident = host.cgroup(leaf)
    (record,) = host.owners().rescan({}, {}, seen=[ident], names={DOCKER_B: "minio"})
    assert record["owner"] is None and record["name"] == "minio"


def test_a_cgroup_removed_before_any_rescan_is_unowned_and_not_looked_for_again(host):
    owners = host.owners()
    (record,) = owners.rescan({}, {}, seen=[987654321])
    assert record == {"id": 987654321, "owner": None, "path": None, "exclusive": False}
    walks = owners.walks
    assert owners.rescan({}, {}, seen=[987654321]) == [] and owners.walks == walks


def test_kernel_sockets_in_the_root_cgroup_are_unowned(host):
    root = host.root.stat().st_ino
    (record,) = host.owners().rescan({}, {}, seen=[root])
    assert record["path"] == "/" and record["owner"] is None


def test_an_unowned_flow_cgroup_is_attributed_once_its_pod_owner_arrives(host):
    """Late attribution: a leaf first seen unowned is rewritten when an owner of its Pod is known, so its flows,
    counted from first sight, are the Pod's from then on."""
    debug = host.cgroup(f"{POD}/cri-containerd-{CID_C}.scope")
    owners = host.owners()
    (first,) = owners.rescan({}, {}, seen=[debug])
    assert first["owner"] is None
    main = f"{POD}/cri-containerd-{CID_A}.scope"
    host.cgroup(main, 101)
    host.process(101, main)
    records = by_id(owners.rescan({"app.main": [[101, "2"]]}, {101: "app.main"}))
    assert records[debug]["owner"] == "app" and records[debug]["via"] == "pod"


def test_a_cgroup_whose_processes_disagree_on_their_netns_says_how_many(host):
    leaf = f"/system.slice/docker-{DOCKER_A}.scope"
    host.cgroup(leaf, 10, 11)
    host.process(10, leaf, "one")
    host.process(11, leaf, "two")
    (record,) = host.owners().rescan({"app": [[10, "1"]]}, {10: "app", 11: "app"})
    assert record["netns"] == host.inode("one") and record["netns_mismatch"] == 1


@pytest.mark.parametrize(("path", "expected"), [
    (f"/system.slice/docker-{DOCKER_A}.scope", DOCKER_A), (f"/docker/{DOCKER_A}", DOCKER_A),
    (f"{POD}/cri-containerd-{CID_A}.scope", CID_A), (f"/kubepods/besteffort/pod{UID}/{CID_A}", CID_A),
    (f"/system.slice/crio-{CID_A}.scope", CID_A), (POD, None), ("/user.slice/session-3.scope", None), (None, None)])
def test_container_leaves_are_recognised_under_every_runtime_and_driver(path, expected):
    assert node.container_leaf(path) == expected


def test_a_pod_cgroup_is_found_under_both_drivers_and_a_k3s_node_container():
    assert node.pod_cgroup(f"{POD}/cri-containerd-{CID_A}.scope") == POD
    nested = f"/system.slice/docker-{DOCKER_A}.scope/kubepods/besteffort/pod{UID}"
    assert node.pod_cgroup(f"{nested}/{CID_A}") == nested
    assert node.pod_cgroup("/system.slice/k3s.service") is None


# -- socket cookies ----------------------------------------------------------------------------------------------------

def diag_message(family, local, lport, peer, pport, inode, cookie, uid=1000):
    """One ``inet_diag_msg`` body: family, state, timer, retrans, then ``inet_diag_sockid`` (ports big-endian,
    addresses, interface, cookie as two native 32-bit halves, low first), expires, queues, uid, inode."""
    raw = lambda a: socket.inet_pton(family, a).ljust(16, b"\0")
    halves = (0xFFFFFFFF, 0xFFFFFFFF) if cookie is None else (cookie & 0xFFFFFFFF, cookie >> 32)
    return (struct.pack("=BBBB", family, 1, 0, 0) + struct.pack(">HH", lport, pport) + raw(local) + raw(peer)
            + struct.pack("=III", 0, *halves) + struct.pack("=IIIII", 0, 0, 0, uid, inode))


def fake_dumps(monkeypatch, messages):
    """``_diag_dump`` answering each (family, protocol) request with its messages."""
    def dump(request):
        family, protocol = request[0], request[1]
        for body in messages.get((family, protocol), []):
            yield body, 0, len(body)
    monkeypatch.setattr(node, "_diag_dump", dump)


def test_the_diag_cookie_is_read_as_two_native_halves_low_first(monkeypatch):
    cookie = 0x0000_1234_8765_4321
    fake_dumps(monkeypatch, {(socket.AF_INET, socket.IPPROTO_UDP): [
        diag_message(socket.AF_INET, "10.0.0.1", 9000, "0.0.0.0", 0, 77, cookie),
        diag_message(socket.AF_INET, "10.0.0.1", 9001, "0.0.0.0", 0, 78, None)],
        (socket.AF_INET6, socket.IPPROTO_UDP): [diag_message(socket.AF_INET6, "::1", 53, "::1", 5353, 79, 5)]})
    assert node.udp_sockets() == [("10.0.0.1:9000", "0.0.0.0:0", 77, cookie), ("10.0.0.1:9001", "0.0.0.0:0", 78, None),
                                  ("::1:53", "::1:5353", 79, 5)]
    # The TCP sampler's rows keep their shape: the cookie is only there when asked for.
    assert [len(row) for row in node._inet_diag(socket.IPPROTO_UDP, 0xFFFFFFFF, 0)] == [7, 7, 7]
    assert node.udp_diag() == [("10.0.0.1:9000", "0.0.0.0:0", 77), ("10.0.0.1:9001", "0.0.0.0:0", 78),
                               ("::1:53", "::1:5353", 79)]


def test_socket_cookies_cover_tcp_and_udp_and_skip_sockets_without_an_inode(monkeypatch):
    fake_dumps(monkeypatch, {
        (socket.AF_INET, socket.IPPROTO_TCP): [diag_message(socket.AF_INET, "10.0.0.1", 5000, "10.0.0.2", 80, 11, 101),
                                               diag_message(socket.AF_INET, "10.0.0.1", 5001, "10.0.0.2", 80, 0, 102)],
        (socket.AF_INET, socket.IPPROTO_UDP): [diag_message(socket.AF_INET, "10.0.0.1", 53, "0.0.0.0", 0, 12, 103)]})
    assert node.socket_cookies() == {101: 11, 103: 12}


def test_the_cookie_join_owns_a_shared_cgroups_flow_by_the_process_holding_its_socket():
    joined = node.cookie_owners({101: 11, 103: 12, 104: 13}, {11: (10, "client"), 12: (20, "server")})
    assert joined == {101: (10, "client"), 103: (20, "server")}


def test_cookies_are_dumped_in_each_owners_namespace_in_namespace_mode(monkeypatch):
    entered = []
    monkeypatch.setattr(node, "owner_namespaces", lambda owners: {1: "/proc/10/ns/net", 2: "/proc/20/ns/net"})

    class Enter:
        def __init__(self, path):
            self.path = path

        def __enter__(self):
            entered.append(self.path)
            if self.path == "/proc/20/ns/net":
                raise FileNotFoundError(self.path)  # Its last process exited.

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(node, "network_namespace", Enter)
    monkeypatch.setattr(node, "socket_cookies", lambda: {len(entered): 100 + len(entered)})
    assert node.owner_socket_cookies({"a": [[10, "1"]]}, True) == {1: 101}
    assert entered == ["/proc/10/ns/net", "/proc/20/ns/net"]
    assert node.owner_socket_cookies({"a": [[10, "1"]]}, False) == {2: 102}
