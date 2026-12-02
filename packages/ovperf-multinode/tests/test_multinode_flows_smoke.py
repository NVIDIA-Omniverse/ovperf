# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Root-only smoke test of the eBPF flow tracer on a real kernel: the verifier accepts both programs, they link at
the cgroup v2 root, and what they count matches what was sent, packet header arithmetic included.

It needs root and is skipped otherwise; it is not run in CI. It loads the node script by path, so on a test host it
needs only Python and pytest, not the package::

    sudo -n python3 -m pytest -v -m root packages/ovperf-multinode/tests/test_multinode_flows_smoke.py

A remote ovperf run executes tests as the unprivileged task user, so the same file also works without sudo on the
command line: selected with ``-m root`` and not root, its one unprivileged test re-runs this file under ``sudo -n``
and fails with the inner run's output when any root case fails. Without ``-m root`` (CI) that test skips, so a CI
runner with passwordless sudo never loads programs into its kernel::

    python -m ovperf.remote_cli ... packages/ovperf-multinode/tests/test_multinode_flows_smoke.py -- -m root

Each case is one failure mode the design review found: packets shorter than 60 B, GSO super-packets, IPv6, an
unconnected UDP socket with two peers, a thousand short connections through a tiny map (eviction and overflow),
two cgroups (the socket's cgroup, not the softirq's task), a DNAT on loopback (one flow per socket, sock_diag's
tuple), the programs' per-packet cost, and a SIGKILLed controller (the tracer exits and nothing stays attached).
The DNAT case adds one iptables rule on ``lo`` and removes it; the cgroup case makes two transient systemd scopes."""
import importlib.util
import os
from pathlib import Path
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time

import pytest

NODE_SCRIPT = Path(__file__).resolve().parents[1] / "src" / "ovperf" / "multinode" / "_coordination_node.py"
SO_COOKIE = 57


def root_only(test):
    """A case that loads programs into the kernel: marked ``root`` and skipped unless this process is root."""
    needs_root = pytest.mark.skipif(os.geteuid() != 0, reason="loading and linking BPF programs needs root")
    return pytest.mark.root(needs_root(test))


def _load_node():
    spec = importlib.util.spec_from_file_location("ovperf_flow_node", NODE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


node = _load_node()


@pytest.fixture
def tracer():
    flows = node.FlowTracer.open(stats=True)  # Run-time stats for the per-packet cost; off in a measured run.
    yield flows
    flows.close()


def cookie(sock: socket.socket) -> int:
    return struct.unpack("=Q", sock.getsockopt(socket.SOL_SOCKET, SO_COOKIE, 8))[0]


def cgroup_id(pid: int | str = "self") -> int:
    """The cgroup v2 id of a process, as ``bpf_skb_cgroup_id`` returns it: its cgroup directory's inode."""
    (path,) = [line[3:] for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines() if line.startswith("0::")]
    return os.stat(f"/sys/fs/cgroup{path}").st_ino


def by_cookie(flows: dict, wanted: int) -> dict:
    """``{direction: (key, value)}`` of one socket's flows."""
    return {key[3]: (key, value) for key, value in flows.items() if key[1] == wanted}


def endpoint(sock_name) -> str:
    return f"{sock_name[0]}:{sock_name[1]}"


class Server:
    """A loopback TCP server on a thread: each connection is drained to EOF, after an optional ``reply``; the
    accepted sockets' cookies are kept."""

    def __init__(self, family=socket.AF_INET, address="127.0.0.1", port=0, reply=b"", mss=None):
        self.listener = socket.socket(family, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if mss:
            self.listener.setsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG, mss)
        self.listener.bind((address, port))
        self.listener.listen(128)
        self.port, self.reply = self.listener.getsockname()[1], reply
        self.cookies, self.received, self.accepted = [], 0, []
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.listener.accept()
            except OSError:
                return
            self.cookies.append(cookie(conn))
            self.accepted.append(conn)
            if self.reply:
                conn.sendall(self.reply)
            while chunk := conn.recv(1 << 20):
                self.received += len(chunk)
            conn.close()

    def close(self):
        self.listener.close()
        self.thread.join(5)


@root_only
def test_packets_shorter_than_60_bytes_are_counted(tracer):
    """The server sends nothing back: its egress is pure ACKs (52 B with timestamps). A 10-byte UDP datagram is
    38 B on the wire."""
    server = Server()
    try:
        with socket.create_connection(("127.0.0.1", server.port)) as client:
            client.sendall(b"a" * 100)
            time.sleep(.2)
            flows = tracer.read()["flows"]
            served = by_cookie(flows, server.cookies[0])
        acks = served["egress"][1]
        assert acks[0] == 0 and acks[2] >= 1 and acks[1] <= 60 * acks[2]
        assert served["ingress"][1][0] == 100
    finally:
        server.close()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver, \
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        receiver.bind(("127.0.0.1", 0))
        sender.connect(receiver.getsockname())
        sender.send(b"0123456789")
        assert receiver.recv(64) == b"0123456789"
        flows = tracer.read()["flows"]
        sent, got = by_cookie(flows, cookie(sender))["egress"], by_cookie(flows, cookie(receiver))["ingress"]
        # The packet's tuple, read before the sockets close.
        packet_tuple = (endpoint(receiver.getsockname()), endpoint(sender.getsockname()))
    assert sent[1][:3] == (10, 38, 1) and got[1][:3] == (10, 38, 1)
    assert got[0][4:] == packet_tuple


@root_only
def test_a_large_loopback_send_counts_payload_exactly_and_packets_per_segment(tracer):
    """4 MiB with a 1000-byte MSS: loopback carries GSO super-packets of up to 64 segments, so without the
    ``gso_segs`` correction the packet count would be some 60 times too low. Payload matches tcp_info."""
    size, mss = 4 << 20, 1000
    server = Server(mss=mss)
    try:
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.setsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG, mss)
        client.connect(("127.0.0.1", server.port))
        client.sendall(b"m" * size)
        deadline = time.monotonic() + 10
        while server.received < size and time.monotonic() < deadline:
            time.sleep(.05)
        time.sleep(.2)  # The last ACKs.
        flows = tracer.read()["flows"]
        local, peer = endpoint(client.getsockname()), endpoint(client.getpeername())
        (row,) = [row for row in node.tcp_diag() if row[0] == local and row[1] == peer]
        sent = by_cookie(flows, cookie(client))["egress"][1]
        got = by_cookie(flows, server.cookies[0])["ingress"][1]
        client.close()
    finally:
        server.close()
    assert sent[0] == size == got[0]
    # tcp_info bytes_acked: nothing retransmitted on loopback. An active opener's count includes the SYN's one
    # sequence number (snd_una moves from the ISN when the SYN-ACK arrives), so it reads size + 1 on Linux 6.8.
    assert row[4] in (size, size + 1)
    assert sent[2] >= .9 * size / mss, f"{sent[2]} packets for {size} B at MSS {mss}: GSO segments not counted"
    assert 40 <= (sent[1] - sent[0]) / sent[2] <= 60  # One IP and TCP header per segment on the wire.


def _ipv6_loopback() -> bool:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_DGRAM) as probe:
            probe.bind(("::1", 0))
        return True
    except OSError:
        return False


@root_only
@pytest.mark.skipif(not _ipv6_loopback(), reason="no IPv6 on loopback")
def test_ipv6_loopback_tcp_and_udp(tracer):
    server = Server(socket.AF_INET6, "::1")
    try:
        with socket.create_connection(("::1", server.port)) as client:
            client.sendall(b"6" * 5000)
            time.sleep(.2)
            flows = tracer.read()["flows"]
            key, value = by_cookie(flows, cookie(client))["egress"]
            local_port = client.getsockname()[1]
        assert key[2:] == ("tcp", "egress", f"::1:{local_port}", f"::1:{server.port}")
        assert value[0] == 5000
    finally:
        server.close()
    with socket.socket(socket.AF_INET6, socket.SOCK_DGRAM) as receiver, \
            socket.socket(socket.AF_INET6, socket.SOCK_DGRAM) as sender:
        receiver.bind(("::1", 0))
        sender.sendto(b"x" * 33, receiver.getsockname())
        receiver.recv(64)
        flows = tracer.read()["flows"]
        sent = by_cookie(flows, cookie(sender))["egress"]
        receiver_port = receiver.getsockname()[1]
    assert sent[0][2] == "udp" and sent[0][5] == f"::1:{receiver_port}"
    assert sent[1][:3] == (33, 33 + 48, 1)


@root_only
def test_one_unconnected_udp_socket_sending_to_two_peers_is_two_flows(tracer):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender, \
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as first, \
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as second:
        first.bind(("127.0.0.1", 0))
        second.bind(("127.0.0.1", 0))
        sender.sendto(b"1" * 11, first.getsockname())
        sender.sendto(b"2" * 22, second.getsockname())
        first.recv(64)
        second.recv(64)
        flows = tracer.read()["flows"]
        mine = {key[5]: value[0] for key, value in flows.items() if key[1] == cookie(sender) and key[3] == "egress"}
        assert mine == {endpoint(first.getsockname()): 11, endpoint(second.getsockname()): 22}


@root_only
def test_a_thousand_short_connections_through_a_tiny_map_lose_no_byte():
    """16 entries and a 0.2 s idle time: the map fills at once (the whole host's traffic is keyed), so most
    connections land in the overflow entry of this cgroup and 127.0.0.1, and idle ones are evicted at reads. Every
    byte the clients sent is still counted, once."""
    loops, size = 1000, 100
    mine = cgroup_id()
    seen: dict = {}
    spilled: dict = {}
    server = Server()
    try:
        with node.FlowTracer.open(max_entries=16, idle_s=.2) as small:
            clients = set()
            for at in range(loops):
                with socket.create_connection(("127.0.0.1", server.port)) as client:
                    clients.add(cookie(client))
                    client.sendall(b"s" * size)
                if at % 50 == 49:
                    read = small.read()
                    seen.update(read["flows"])
                    spilled.update(read["overflow"])
            deadline = time.monotonic() + 10
            while server.received < loops * size and time.monotonic() < deadline:
                time.sleep(.05)
            time.sleep(.5)  # Past the idle time: the final read evicts every one of them.
            read = small.read()
            seen.update(read["flows"])
            spilled.update(read["overflow"])
    finally:
        server.close()
    counted = sum(value[0] for key, value in seen.items() if key[1] in clients and key[3] == "egress")
    overflowed = sum(value[0] for key, value in spilled.items() if key == (mine, "tcp", "egress", "127.0.0.1"))
    assert counted + overflowed == loops * size
    assert overflowed > 0 and read["evicted"] > 0
    assert read["drops"]["map_full"] == 0


SCOPE_RECEIVER = """
import os, socket, struct, sys
path = open('/proc/self/cgroup').read().split('0::', 1)[1].strip()
with socket.socket() as listener:
    listener.bind(('127.0.0.1', 0)); listener.listen(1)
    open(sys.argv[1], 'w').write(str(listener.getsockname()[1]))
    conn, _ = listener.accept()
    while conn.recv(1 << 16):
        pass
    cookie = struct.unpack('=Q', conn.getsockopt(socket.SOL_SOCKET, 57, 8))[0]
    open(sys.argv[2], 'w').write(f"{cookie} {os.stat('/sys/fs/cgroup' + path).st_ino}")
"""
SCOPE_SENDER = """
import os, socket, struct, sys
path = open('/proc/self/cgroup').read().split('0::', 1)[1].strip()
with socket.create_connection(('127.0.0.1', int(sys.argv[1]))) as conn:
    conn.sendall(b'c' * 50000)
    cookie = struct.unpack('=Q', conn.getsockopt(socket.SOL_SOCKET, 57, 8))[0]
open(sys.argv[2], 'w').write(f"{cookie} {os.stat('/sys/fs/cgroup' + path).st_ino}")
"""


def _wait_for(path: Path, timeout: float = 15) -> str:
    deadline = time.monotonic() + timeout
    while not (path.exists() and path.read_text()) and time.monotonic() < deadline:
        time.sleep(.05)
    return path.read_text()


@root_only
@pytest.mark.skipif(shutil.which("systemd-run") is None, reason="no systemd-run")
def test_each_end_is_attributed_to_its_own_sockets_cgroup(tracer, tmp_path):
    """Sender and receiver in two transient scopes: the receiver's bytes arrive in softirq, wherever the CPU was,
    and must still land in the receiver's cgroup."""
    run = ["systemd-run", "--scope", "--quiet", "--collect", sys.executable, "-c"]
    port, received, sent = tmp_path / "port", tmp_path / "received", tmp_path / "sent"
    receiver = subprocess.Popen([*run, SCOPE_RECEIVER, str(port), str(received)])
    try:
        sender = subprocess.run([*run, SCOPE_SENDER, _wait_for(port), str(sent)], timeout=30, check=True)
        assert sender.returncode == 0
        receiver.wait(30)
    finally:
        if receiver.poll() is None:
            receiver.kill()
            receiver.wait()
    flows = tracer.read()["flows"]
    sender_cookie, sender_cgroup = map(int, sent.read_text().split())
    receiver_cookie, receiver_cgroup = map(int, received.read_text().split())
    assert len({sender_cgroup, receiver_cgroup, cgroup_id()}) == 3
    out_key, out = by_cookie(flows, sender_cookie)["egress"]
    in_key, got = by_cookie(flows, receiver_cookie)["ingress"]
    assert out_key[0] == sender_cgroup and in_key[0] == receiver_cgroup
    assert out[0] == got[0] == 50000


@root_only
@pytest.mark.skipif(shutil.which("iptables") is None, reason="no iptables")
def test_a_dnat_on_loopback_folds_both_directions_into_sock_diags_tuple(tracer):
    """Connections to 127.0.0.1:18080 are DNATed to 18081: the client's packets leave post-NAT and its replies
    arrive de-NATed, yet both directions are keyed by the client socket's own tuple, the one sock_diag reports."""
    rule = ["OUTPUT", "-t", "nat", "-o", "lo", "-p", "tcp", "-d", "127.0.0.1", "--dport", "18080", "-j", "DNAT",
            "--to-destination", "127.0.0.1:18081"]
    try:
        server = Server(port=18081, reply=b"r" * 500)
    except OSError:
        pytest.skip("port 18081 is in use")
    subprocess.run(["iptables", "-I", *rule], check=True)
    try:
        with socket.create_connection(("127.0.0.1", 18080)) as client:
            client.sendall(b"q" * 1000)
            assert client.recv(1024)
            time.sleep(.2)
            flows = tracer.read()["flows"]
            local = endpoint(client.getsockname())
            diag = {(row[0], row[1]) for row in node.tcp_diag()}
            mine = by_cookie(flows, cookie(client))
    finally:
        subprocess.run(["iptables", "-D", *rule], check=False)
        server.close()
    assert set(mine) == {"egress", "ingress"}
    for key, _ in mine.values():
        assert key[4:] == (local, "127.0.0.1:18080")
    assert (local, "127.0.0.1:18080") in diag
    assert mine["egress"][1][0] == 1000 and mine["ingress"][1][0] == 500
    served = by_cookie(flows, server.cookies[0])
    assert {key[4] for key, _ in served.values()} == {"127.0.0.1:18081"}


@root_only
def test_the_programs_per_packet_cost_is_measured(tracer):
    server = Server()
    try:
        for _ in range(20):
            with socket.create_connection(("127.0.0.1", server.port)) as client:
                client.sendall(b"c" * 1000)
    finally:
        server.close()
    cost = tracer.cost()
    if not cost["stats"]:
        pytest.skip("this kernel has no BPF_ENABLE_STATS")
    assert cost["run_cnt"] > 0
    per_packet = cost["run_time_ns"] / cost["run_cnt"]
    print(f"flow tracer cost: {per_packet:.0f} ns per packet over {cost['run_cnt']} runs")
    assert per_packet < 20000


ORPHAN_TRACER = """
import importlib.util, os, sys, time
spec = importlib.util.spec_from_file_location('ovperf_flow_node', sys.argv[1])
node = importlib.util.module_from_spec(spec); sys.modules[spec.name] = node; spec.loader.exec_module(node)
parent = os.getppid()
tracer = node.FlowTracer.open()
ids = tracer.program_ids()
open(sys.argv[2], 'w').write(' '.join(map(str, [os.getpid(), *ids])))
while not node.parent_gone(parent):
    tracer.read()
    time.sleep(.1)
tracer.read()
tracer.close()
"""
ORPHAN_CONTROLLER = """
import subprocess, sys, time
subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2], sys.argv[3]])
time.sleep(600)
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return Path(f"/proc/{pid}/stat").exists() and Path(f"/proc/{pid}/stat").read_text().split(")")[1].split()[0] != "Z"


@root_only
def test_a_killed_controller_leaves_no_tracer_and_no_program_attached(tmp_path):
    started = tmp_path / "started"
    controller = subprocess.Popen([sys.executable, "-c", ORPHAN_CONTROLLER, ORPHAN_TRACER, str(NODE_SCRIPT),
                                   str(started)])
    try:
        pid, *ids = map(int, _wait_for(started, 30).split())
        assert len(ids) == 2 and _alive(pid)
    finally:
        controller.send_signal(signal.SIGKILL)  # Only the process this test started.
        controller.wait()
    deadline = time.monotonic() + 10
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(.1)
    assert not _alive(pid), "the tracer outlived its controller"
    bpf = node.Bpf()
    deadline = time.monotonic() + 10
    remaining = set(ids)
    while remaining and time.monotonic() < deadline:  # Programs are freed after an RCU grace period.
        for prog_id in list(remaining):
            try:
                os.close(bpf.prog_fd_by_id(prog_id))
            except OSError as error:
                assert error.errno == node.ENOENT
                remaining.discard(prog_id)
        time.sleep(.2)
    assert not remaining, f"programs {sorted(remaining)} are still loaded"
    if shutil.which("bpftool"):
        tree = subprocess.run(["bpftool", "cgroup", "tree"], capture_output=True, text=True, check=False).stdout
        assert "ovperf_flow" not in tree


@pytest.mark.root
@pytest.mark.skipif(os.geteuid() == 0, reason="already root: the cases above run in this process")
def test_the_root_cases_pass_under_passwordless_sudo(request):
    """Re-run this file as root through ``sudo -n``, for a remote ovperf run whose tests run as the task user.

    Only when ``-m root`` selected it: CI runs every test file without a marker expression, and a hosted runner's
    passwordless sudo must not load programs into its kernel. The inner run writes no bytecode or cache files, so
    nothing root-owned is left in the checkout, and leaves the package's pytest plugin out, since the node script is
    loaded by path. Its whole output is printed, per-packet cost included, and its result is this test's."""
    if "root" not in (request.config.getoption("markexpr") or ""):
        pytest.skip("not selected with -m root")
    if subprocess.run(["sudo", "-n", "true"], capture_output=True, check=False).returncode != 0:
        pytest.skip("not root and no passwordless sudo")
    inner = subprocess.run(
        ["sudo", "-n", "env", "PYTHONDONTWRITEBYTECODE=1", sys.executable, "-m", "pytest", "-v", "-rA", "-s",
         "-m", "root", "-p", "no:cacheprovider", "-p", "no:ovperf_multinode", __file__],
        capture_output=True, text=True, timeout=1800, check=False)
    print(f"== flow tracer smoke under sudo (exit {inner.returncode}) ==\n{inner.stdout}\n{inner.stderr}")
    assert inner.returncode == 0, f"root cases failed under sudo (exit {inner.returncode}):\n{inner.stdout[-8000:]}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-m", "root", "-p", "no:cacheprovider"]))
