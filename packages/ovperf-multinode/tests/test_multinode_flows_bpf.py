# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The eBPF flow tracer's core without a kernel: the instruction encoder against known bytes, the two cgroup_skb
programs run by a small interpreter of their bytecode over crafted packets, and the bpf() layer against a fake
kernel that keeps the maps the interpreter writes, so that a read sees what the programs counted.

The interpreter proves the programs' semantics, not that the kernel's verifier accepts them: the root smoke test
(test_multinode_flows_smoke.py) loads and attaches them on a real kernel."""
import ctypes
from dataclasses import dataclass, field
import socket
import struct
import time

import pytest

from ovperf.multinode import _coordination_node as node

MASK = (1 << 64) - 1
EEXIST, E2BIG, EFAULT, EACCES = 17, 7, 14, 13
FDS = {"flows": 3, "overflow": 4, "other": 5, "drops": 6}
NOW = 10**12


# --- the encoder -------------------------------------------------------------------------------------------------

def encoded(build) -> bytes:
    a = node.Assembler()
    build(a)
    return a.assemble()


@pytest.mark.parametrize(("build", "expected"), [
    (lambda a: a.mov(0, 1), "b700000001000000"),
    (lambda a: a.mov_reg(6, 1), "bf16000000000000"),
    (lambda a: a.exit(), "9500000000000000"),
    (lambda a: a.call(node.HELPER_SKB_CGROUP_ID), "850000004f000000"),
    (lambda a: a.alu(node.BPF_ADD, 3, -136), "0703000078ffffff"),
    (lambda a: a.alu(node.BPF_AND, 7, 0x0F), "570700000f000000"),
    (lambda a: a.alu(node.BPF_LSH, 7, 2), "6707000002000000"),
    (lambda a: a.alu(node.BPF_RSH, 1, 4), "7701000004000000"),
    (lambda a: a.alu_reg(node.BPF_SUB, 2, 7), "1f72000000000000"),
    (lambda a: a.alu_reg(node.BPF_MUL, 3, 7), "2f73000000000000"),
    (lambda a: a.load(4, 2, 6, 16), "6162100000000000"),
    (lambda a: a.load(2, 2, 1, 48), "6912300000000000"),
    (lambda a: a.load(1, 7, 10, -136), "71a778ff00000000"),
    (lambda a: a.load(8, 1, 6, 168), "7961a80000000000"),
    (lambda a: a.store(2, 10, -34, 1), "6b1adeff00000000"),
    (lambda a: a.store(8, 10, -56, 0), "7b0ac8ff00000000"),
    (lambda a: a.store_imm(8, 10, -8, 0), "7a0af8ff00000000"),
    (lambda a: a.store_imm(1, 10, -40, 6), "720ad8ff06000000"),
    (lambda a: a.atomic_add(0, 8, 1), "db10080000000000"),
    (lambda a: a.to_be(2, 16), "dc02000010000000"),
    (lambda a: a.load_map(1, 5), "1811000005000000" "0000000000000000"),
], ids=["mov-imm", "mov-reg", "exit", "call", "add-imm-negative", "and", "lsh", "rsh", "sub-reg", "mul-reg",
        "ldx-w", "ldx-h", "ldx-b", "ldx-dw", "stx-h", "stx-dw", "st-dw", "st-b", "atomic-add", "be16", "ld-map-fd"])
def test_each_instruction_is_encoded_as_the_kernel_reads_it(build, expected):
    assert encoded(build).hex() == expected


def test_jumps_resolve_labels_forward_and_backward_counting_ld_imm64_as_two_slots():
    def build(a):
        a.label("top")
        a.jump_if(node.BPF_JEQ, 0, 0, "end")  # Over the jump and the two-slot load: +3.
        a.load_map(1, 3)
        a.jump("top")  # Back to the first instruction: -4.
        a.label("end")
        a.jump_if_reg(node.BPF_JLT, 1, 7, "end")  # To itself: -1.
        a.exit()
    code = encoded(build)
    assert code[0:8].hex() == "1500030000000000"
    assert code[24:32].hex() == "0500fcff00000000"
    assert code[32:40].hex() == "ad71ffff00000000"


def test_an_undefined_or_repeated_label_is_refused():
    a = node.Assembler()
    a.jump("nowhere")
    with pytest.raises(ValueError, match="undefined label nowhere"):
        a.assemble()
    a.label("here")
    with pytest.raises(ValueError, match="twice"):
        a.label("here")


# --- the programs' structure -------------------------------------------------------------------------------------

def instructions(code: bytes) -> list[tuple]:
    return [node.INSTRUCTION.unpack_from(code, at) for at in range(0, len(code), 8)]


@pytest.mark.parametrize("direction", [node.EGRESS, node.INGRESS])
def test_the_program_is_well_formed(direction):
    code = instructions(node.flow_program(direction, FDS))
    assert 100 < len(code) < 4096
    assert code[-1][0] == node.BPF_JMP | node.BPF_EXIT
    wide = {at + 1 for at, (opcode, *_) in enumerate(code) if opcode == node.BPF_LD | node.BPF_DW | node.BPF_IMM}
    helpers = set()
    for at, (opcode, regs, offset, imm) in enumerate(code):
        if at in wide:
            assert (opcode, regs, offset, imm) == (0, 0, 0, 0)  # The upper half of a map reference.
            continue
        if opcode == node.BPF_LD | node.BPF_DW | node.BPF_IMM:
            assert regs >> 4 == node.BPF_PSEUDO_MAP_FD and imm in FDS.values()
        if opcode & 0x07 == node.BPF_JMP and opcode not in (node.BPF_JMP | node.BPF_CALL, node.BPF_JMP | node.BPF_EXIT):
            target = at + 1 + offset
            assert 0 <= target < len(code) and target not in wide
        if opcode == node.BPF_JMP | node.BPF_CALL:
            helpers.add(imm)
    # Only skb-based attribution: never bpf_get_current_cgroup_id (80) or any task-based helper.
    assert helpers == {node.HELPER_MAP_LOOKUP, node.HELPER_MAP_UPDATE, node.HELPER_KTIME_GET_NS,
                       node.HELPER_SKB_LOAD_BYTES, node.HELPER_GET_SOCKET_COOKIE, node.HELPER_SKB_CGROUP_ID}
    loads = [(imm, regs) for opcode, regs, _, imm in code if opcode == node.BPF_ALU64 | node.BPF_MOV | node.BPF_K
             and regs & 0x0F == 4]
    assert {imm for imm, _ in loads} <= {20, 40, 13, 4, node.BPF_NOEXIST}  # Constant, short loads only: never 60 B.


def test_the_two_programs_differ_only_in_direction_and_which_end_is_local():
    egress, ingress = (instructions(node.flow_program(d, FDS)) for d in (node.EGRESS, node.INGRESS))
    assert len(egress) == len(ingress)
    differ = [(e, i) for e, i in zip(egress, ingress) if e != i]
    assert differ and len(differ) <= 12
    for e, i in differ:
        assert e[0] == i[0] and e[1] == i[1]  # Same instruction, another stack slot or immediate.


# --- a fake kernel: the maps, programs and links the bpf() layer creates ------------------------------------------

@dataclass
class FakeMap:
    kind: int
    key_size: int
    value_size: int
    max_entries: int
    flags: int
    name: bytes
    entries: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind == node.BPF_MAP_TYPE_ARRAY:
            for index in range(self.max_entries):
                self.entries[struct.pack("=I", index)] = bytearray(self.value_size)


@dataclass
class FakeProgram:
    insns: bytes
    attach_type: int
    name: bytes
    license: bytes
    prog_id: int
    run_time_ns: int = 0
    run_cnt: int = 0


class FakeKernel:
    """``bpf()``, ``close`` and ``open_dir`` as the kernel would answer them, with failures to inject: ``fail``
    maps a command to an errno (or a list of errnos, one per call, ``0`` to succeed)."""

    def __init__(self, *, batch=True, and_delete=True, bucket=1, fail=None, verifier_log="R1 invalid mem access"):
        self.maps: dict[int, FakeMap] = {}
        self.programs: dict[int, FakeProgram] = {}
        self.links: dict[int, tuple] = {}
        self.open: set[int] = set()
        self.closed: list[int] = []
        self.calls: list[tuple[int, bytes]] = []
        self.batch, self.and_delete, self.bucket = batch, and_delete, bucket
        self.fail = dict(fail or {})
        self.verifier_log = verifier_log
        self.next_fd, self.before_delete = 10, None

    def _fd(self) -> int:
        fd, self.next_fd = self.next_fd, self.next_fd + 1
        self.open.add(fd)
        return fd

    def close(self, fd: int) -> None:
        assert fd in self.open, f"fd {fd} closed twice or never opened"
        self.open.remove(fd)
        self.closed.append(fd)
        self.maps.pop(fd, None)
        self.links.pop(fd, None)

    def open_dir(self, path: str) -> int:
        if self._failure("open_dir"):
            raise OSError(self._failure_errno, "fake open failure")
        fd = self._fd()
        self.links[fd] = ("dir", path)
        return fd

    def _failure(self, command) -> bool:
        planned = self.fail.get(command)
        if isinstance(planned, list):
            planned = planned.pop(0) if planned else 0
        self._failure_errno = planned
        return bool(planned)

    def syscall(self, command: int, attr) -> int:
        raw = attr.raw
        self.calls.append((command, raw))
        if self._failure(command):
            if command == node.BPF_PROG_LOAD:
                self._write_log(raw)
            raise OSError(self._failure_errno, "fake failure")
        return getattr(self, f"_cmd_{command}")(attr, raw)

    def _write_log(self, raw):
        log_level, log_size, log_buf = struct.unpack_from("=IIQ", raw, 24)
        if log_level and log_size:
            text = (("x" * 9000) + self.verifier_log).encode()[-(log_size - 1):] + b"\0"
            ctypes.memmove(log_buf, text, len(text))

    def _cmd_0(self, attr, raw):  # MAP_CREATE
        kind, key_size, value_size, entries, flags, _, _, name = struct.unpack_from("=IIIIIII16s", raw)
        fd = self._fd()
        self.maps[fd] = FakeMap(kind, key_size, value_size, entries, flags, name.rstrip(b"\0"))
        return fd

    def _element(self, raw):
        fd, key, value, flags = struct.unpack_from("=I4xQQQ", raw)
        m = self.maps[fd]
        return m, (ctypes.string_at(key, m.key_size) if key else None), value, flags

    def _cmd_1(self, attr, raw):  # LOOKUP_ELEM
        m, key, value, _ = self._element(raw)
        if key not in m.entries:
            raise OSError(node.ENOENT, "no entry")
        ctypes.memmove(value, bytes(m.entries[key]), m.value_size)
        return 0

    def _cmd_2(self, attr, raw):  # UPDATE_ELEM
        m, key, value, flags = self._element(raw)
        if flags == node.BPF_NOEXIST and key in m.entries:
            raise OSError(EEXIST, "exists")
        if key not in m.entries and len(m.entries) >= m.max_entries:
            raise OSError(E2BIG, "full")
        m.entries[key] = bytearray(ctypes.string_at(value, m.value_size))
        return 0

    def _cmd_3(self, attr, raw):  # DELETE_ELEM
        m, key, _, _ = self._element(raw)
        if m.entries.pop(key, None) is None:
            raise OSError(node.ENOENT, "no entry")
        return 0

    def _cmd_4(self, attr, raw):  # GET_NEXT_KEY
        m, key, following, _ = self._element(raw)
        keys = list(m.entries)
        at = keys.index(key) + 1 if key in m.entries else 0
        if at >= len(keys):
            raise OSError(node.ENOENT, "end")
        ctypes.memmove(following, keys[at], m.key_size)
        return 0

    def _cmd_21(self, attr, raw):  # LOOKUP_AND_DELETE_ELEM
        if not self.and_delete:
            raise OSError(node.ENOTSUPP, "not supported")
        m, key, value, _ = self._element(raw)
        if self.before_delete:
            self.before_delete(m, key)
        if key not in m.entries:
            raise OSError(node.ENOENT, "no entry")
        ctypes.memmove(value, bytes(m.entries.pop(key)), m.value_size)
        return 0

    def _cmd_24(self, attr, raw):  # MAP_LOOKUP_BATCH: each ``bucket`` entries are one hash bucket.
        if not self.batch:
            raise OSError(node.EINVAL, "no batch ops")
        in_batch, out_batch, keys, values, count, fd, elem_flags, flags = struct.unpack_from("=QQQQIIQQ", raw)
        assert (elem_flags, flags) == (0, 0)
        m = self.maps[fd]
        items = list(m.entries.items())
        at = struct.unpack("=I", ctypes.string_at(in_batch, 4))[0] if in_batch else 0
        returned = 0
        while at < len(items):
            bucket = items[at:at - at % self.bucket + self.bucket]
            if len(bucket) > count - returned:
                if not returned:
                    raise OSError(node.ENOSPC, "bucket larger than count")
                break
            for key, value in bucket:
                ctypes.memmove(keys + returned * m.key_size, key, m.key_size)
                ctypes.memmove(values + returned * m.value_size, bytes(value), m.value_size)
                returned += 1
            at += len(bucket)
        struct.pack_into("=I", attr, 32, returned)
        ctypes.memmove(out_batch, struct.pack("=I", at), 4)
        if at >= len(items):
            raise OSError(node.ENOENT, "end")
        return 0

    def _cmd_5(self, attr, raw):  # PROG_LOAD
        (kind, count, insns, license_, _, _, _, _, _, name, _, attach_type) = struct.unpack_from("=IIQQIIQII16sII", raw)
        assert kind == node.BPF_PROG_TYPE_CGROUP_SKB
        fd = self._fd()
        self.programs[fd] = FakeProgram(ctypes.string_at(insns, count * 8), attach_type, name.rstrip(b"\0"),
                                        ctypes.string_at(license_), 100 + fd)
        return fd

    def _cmd_28(self, attr, raw):  # LINK_CREATE
        prog_fd, target_fd, attach_type, flags = struct.unpack_from("=IIII", raw)
        assert prog_fd in self.programs and target_fd in self.open and flags == 0
        fd = self._fd()
        self.links[fd] = ("link", prog_fd, self.links[target_fd][1], attach_type)
        return fd

    def _cmd_15(self, attr, raw):  # OBJ_GET_INFO_BY_FD
        fd, size, info = struct.unpack_from("=IIQ", raw)
        program = self.programs[fd]
        data = bytearray(size)
        struct.pack_into("=I", data, 4, program.prog_id)
        struct.pack_into("=QQ", data, 192, program.run_time_ns, program.run_cnt)
        ctypes.memmove(info, bytes(data), size)
        return 0

    def _cmd_32(self, attr, raw):  # ENABLE_STATS
        assert struct.unpack_from("=I", raw)[0] == node.BPF_STATS_RUN_TIME
        return self._fd()

    def bpf(self) -> node.Bpf:
        return node.Bpf(self.syscall, close=self.close, open_dir=self.open_dir)

    def program(self, attach_type: int) -> bytes:
        (code,) = [p.insns for p in self.programs.values() if p.attach_type == attach_type]
        return code

    def map(self, name: str) -> FakeMap:
        (found,) = [m for m in self.maps.values() if m.name == f"ovperf_{name}".encode()]
        return found


# --- an interpreter of the emitted bytecode -----------------------------------------------------------------------

@dataclass
class Region:
    data: bytearray
    kind: str
    init: bytearray | None = None  # The stack's written bytes: reading any other is the verifier's error too.
    reads: set = field(default_factory=set)


@dataclass(frozen=True)
class Ptr:
    region: Region
    offset: int

    def __add__(self, delta: int) -> "Ptr":
        return Ptr(self.region, self.offset + delta)


@dataclass(frozen=True)
class MapRef:
    fd: int


def ipv4(src: str, dst: str, proto: int, l4: bytes, *, frag: int = 0, options: bytes = b"") -> bytes:
    ihl = 5 + len(options) // 4
    total = ihl * 4 + len(l4)
    return struct.pack(">BBHHHBBH4s4s", 0x40 | ihl, 0, total, 1, frag, 64, proto, 0, socket.inet_aton(src),
                       socket.inet_aton(dst)) + options + l4


def ipv6(src: str, dst: str, next_header: int, l4: bytes) -> bytes:
    return struct.pack(">IHBB16s16s", 6 << 28, len(l4), next_header, 64, socket.inet_pton(socket.AF_INET6, src),
                       socket.inet_pton(socket.AF_INET6, dst)) + l4


def tcp(sport: int, dport: int, payload: bytes = b"", *, doff: int = 5) -> bytes:
    return struct.pack(">HHIIBBHHH", sport, dport, 1, 1, doff << 4, 0x10, 65535, 0, 0) + bytes(doff * 4 - 20) + payload


def udp(sport: int, dport: int, payload: bytes = b"") -> bytes:
    return struct.pack(">HHHH", sport, dport, 8 + len(payload), 0) + payload


def bpf_sock(family: int, src: str, src_port: int, dst: str, dst_port: int) -> Region:
    """A ``struct bpf_sock`` as the kernel presents it: addresses and ``dst_port`` in network byte order,
    ``src_port`` in host order."""
    data = bytearray(80)
    struct.pack_into("=I", data, 4, family)
    if family == socket.AF_INET:
        data[24:28], data[52:56] = socket.inet_aton(src), socket.inet_aton(dst)
    else:
        data[28:44] = socket.inet_pton(socket.AF_INET6, src)
        data[56:72] = socket.inet_pton(socket.AF_INET6, dst)
    struct.pack_into("=I", data, 44, src_port)
    struct.pack_into(">H", data, 48, dst_port)
    return Region(data, "sock")


@dataclass
class Skb:
    packet: bytes
    cgroup: int = 7001
    cookie: int = 42
    sock: Region | None = None
    gso_segs: int = 0
    # What the task the packet interrupted would answer: the program must never ask.
    current_cgroup: int = 999999

    def context(self) -> Region:
        data = bytearray(184)
        struct.pack_into("=I", data, node.SKB_LEN, len(self.packet))
        protocol = 0x86DD if self.packet[0] >> 4 == 6 else 0x0800
        struct.pack_into("=I", data, node.SKB_PROTOCOL, socket.htons(protocol))
        struct.pack_into("=I", data, node.SKB_GSO_SEGS, self.gso_segs)
        return Region(data, "ctx")


class Interpreter:
    """Runs a program over one packet against the fake kernel's maps. It follows the verifier's rules it can
    check cheaply: the context is read only at the four fields the programs need, the stack is read only where
    written, a map value only after a null check, and a helper's memory only where it is initialised."""

    CONTEXT_FIELDS = {(node.SKB_LEN, 4), (node.SKB_PROTOCOL, 4), (node.SKB_GSO_SEGS, 4), (node.SKB_SK, 8)}

    def __init__(self, kernel: FakeKernel, now: int = NOW):
        self.kernel, self.now = kernel, now
        self.helpers: list[int] = []

    def run(self, code: bytes, skb: Skb) -> int:
        insns = instructions(code)
        stack = Region(bytearray(512), "stack", bytearray(512))
        context = skb.context()
        regs: list = [0] * 11
        regs[1], regs[10] = Ptr(context, 0), Ptr(stack, 512)
        pc = steps = 0
        while True:
            steps += 1
            assert steps < 5000, "runaway program"
            opcode, reg_byte, offset, imm = insns[pc]
            dst, src = reg_byte & 0x0F, reg_byte >> 4
            pc += 1
            kind = opcode & 0x07
            if opcode == node.BPF_LD | node.BPF_DW | node.BPF_IMM:
                assert src == node.BPF_PSEUDO_MAP_FD
                regs[dst] = MapRef(imm)
                pc += 1
            elif kind == node.BPF_ALU64:
                regs[dst] = self._alu(opcode & 0xF0, regs[dst], regs[src] if opcode & node.BPF_X else imm & MASK)
            elif opcode == node.BPF_ALU | node.BPF_END | node.BPF_TO_BE:
                assert imm == 16
                regs[dst] = int.from_bytes((regs[dst] & 0xFFFF).to_bytes(2, "little"), "big")
            elif kind == node.BPF_LDX:
                regs[dst] = self._load(regs[src] + offset, self._size(opcode), skb)
            elif kind == node.BPF_STX and opcode & 0xE0 == node.BPF_ATOMIC:
                assert imm == node.BPF_ADD and self._size(opcode) == 8
                target = regs[dst] + offset
                assert target.region.kind == "map_value"
                old = self._load(target, 8, skb)
                self._store(target, 8, (old + regs[src]) & MASK)
            elif kind == node.BPF_STX:
                assert isinstance(regs[src], int), "a pointer stored to memory"
                self._store(regs[dst] + offset, self._size(opcode), regs[src])
            elif kind == node.BPF_ST:
                self._store(regs[dst] + offset, self._size(opcode), imm & MASK)
            elif opcode == node.BPF_JMP | node.BPF_EXIT:
                return regs[0]
            elif opcode == node.BPF_JMP | node.BPF_CALL:
                result = self._call(imm, regs, skb)
                regs[0] = result & MASK if isinstance(result, int) else result  # A map value is a pointer.
                regs[1:6] = [None] * 5  # Scratched: a program that reads them after a call is wrong.
            elif opcode == node.BPF_JMP | node.BPF_JA:
                pc += offset
            elif kind == node.BPF_JMP:
                left, right = regs[dst], (regs[src] if opcode & node.BPF_X else imm & MASK)
                if isinstance(left, (Ptr, MapRef)):
                    assert right == 0 and opcode & 0xF0 in (node.BPF_JEQ, node.BPF_JNE)
                    left = 1
                taken = {node.BPF_JEQ: left == right, node.BPF_JNE: left != right,
                         node.BPF_JLT: left < right}[opcode & 0xF0]
                if taken:
                    pc += offset
            else:
                raise AssertionError(f"unexpected opcode {opcode:#x}")

    @staticmethod
    def _size(opcode: int) -> int:
        return {node.BPF_B: 1, node.BPF_H: 2, node.BPF_W: 4, node.BPF_DW: 8}[opcode & 0x18]

    @staticmethod
    def _alu(op: int, left, right):
        if op == node.BPF_MOV:
            return right
        if isinstance(left, Ptr):
            assert op in (node.BPF_ADD, node.BPF_SUB) and isinstance(right, int)
            delta = right if right < 1 << 63 else right - (1 << 64)
            return left + (delta if op == node.BPF_ADD else -delta)
        assert isinstance(left, int) and isinstance(right, int), "arithmetic on a pointer"
        return {node.BPF_ADD: left + right, node.BPF_SUB: left - right, node.BPF_MUL: left * right,
                node.BPF_AND: left & right, node.BPF_LSH: left << (right & 63),
                node.BPF_RSH: left >> (right & 63)}[op] & MASK

    def _load(self, ptr: Ptr, size: int, skb: Skb):
        region, at = ptr.region, ptr.offset
        if region.kind == "ctx":
            assert (at, size) in self.CONTEXT_FIELDS, f"context read at {at} ({size} B)"
            region.reads.add(at)
            if at == node.SKB_SK:
                return Ptr(skb.sock, 0) if skb.sock is not None else 0
        if region.kind == "sock":
            region.reads.add((at, size))
        if region.kind == "stack":
            assert all(region.init[at:at + size]), f"uninitialised stack read at {at - 512}"
        assert 0 <= at and at + size <= len(region.data), f"{region.kind} read out of bounds at {at}"
        return int.from_bytes(region.data[at:at + size], "little")

    @staticmethod
    def _store(ptr: Ptr, size: int, value: int) -> None:
        region, at = ptr.region, ptr.offset
        assert region.kind in ("stack", "map_value"), f"store to {region.kind}"
        assert 0 <= at and at + size <= len(region.data)
        region.data[at:at + size] = (value & ((1 << size * 8) - 1)).to_bytes(size, "little")
        if region.init is not None:
            region.init[at:at + size] = b"\1" * size

    @staticmethod
    def _memory(ptr: Ptr, size: int) -> bytes:
        assert ptr.region.kind == "stack" and all(ptr.region.init[ptr.offset:ptr.offset + size])
        return bytes(ptr.region.data[ptr.offset:ptr.offset + size])

    def _call(self, helper: int, regs: list, skb: Skb) -> int:
        self.helpers.append(helper)
        if helper == node.HELPER_SKB_LOAD_BYTES:
            assert regs[1].region.kind == "ctx"
            at, to, size = regs[2], regs[3], regs[4]
            if at + size > len(skb.packet):
                return -EFAULT
            to.region.data[to.offset:to.offset + size] = skb.packet[at:at + size]
            to.region.init[to.offset:to.offset + size] = b"\1" * size
            return 0
        if helper == node.HELPER_SKB_CGROUP_ID:
            return skb.cgroup
        if helper == node.HELPER_GET_SOCKET_COOKIE:
            return skb.cookie
        if helper == node.HELPER_KTIME_GET_NS:
            return self.now
        m = self.kernel.maps[regs[1].fd]
        key = self._memory(regs[2], m.key_size)
        if helper == node.HELPER_MAP_LOOKUP:
            value = m.entries.get(key)
            return Ptr(Region(value, "map_value"), 0) if value is not None else 0
        if helper == node.HELPER_MAP_UPDATE:
            if regs[4] == node.BPF_NOEXIST and key in m.entries:
                return -EEXIST
            if key not in m.entries and len(m.entries) >= m.max_entries:
                return -E2BIG
            m.entries[key] = bytearray(self._memory(regs[3], m.value_size))
            return 0
        raise AssertionError(f"helper {helper} called (bpf_get_current_cgroup_id is 80)")


@pytest.fixture
def cgroup_host(tmp_path):
    root, proc = tmp_path / "cgroup", tmp_path / "proc"
    root.mkdir()
    (root / "cgroup.controllers").write_text("cpu memory\n")
    (proc / "self").mkdir(parents=True)
    (proc / "self" / "cgroup").write_text("0::/user.slice/session-1.scope\n")
    return {"cgroup_root": root, "proc": proc, "euid": 0}


@pytest.fixture
def traced(cgroup_host):
    kernel = FakeKernel()
    tracer = node.FlowTracer.open(bpf=kernel.bpf(), **cgroup_host)
    yield kernel, tracer
    tracer.close()


def send(kernel: FakeKernel, attach_type: int, skb: Skb, now: int = NOW) -> Interpreter:
    """Run the program for ``attach_type`` over ``skb`` (it must allow the packet) and return the interpreter."""
    interpreter = Interpreter(kernel, now)
    assert interpreter.run(kernel.program(attach_type), skb) == 1
    return interpreter


EG, IN = node.BPF_CGROUP_INET_EGRESS, node.BPF_CGROUP_INET_INGRESS


def flows(tracer) -> dict:
    return tracer.read()["flows"]


# --- the programs over crafted packets ----------------------------------------------------------------------------

def test_an_ipv4_tcp_segment_is_keyed_by_the_socket_cgroup_cookie_and_tuple(traced):
    kernel, tracer = traced
    sock = bpf_sock(socket.AF_INET, "10.0.0.1", 40000, "10.0.0.2", 8080)
    send(kernel, EG, Skb(ipv4("10.0.0.1", "10.0.0.2", 6, tcp(40000, 8080, b"x" * 100)), sock=sock))
    assert flows(tracer) == {(7001, 42, "tcp", "egress", "10.0.0.1:40000", "10.0.0.2:8080"): (100, 140, 1, NOW, NOW)}


def test_packets_of_one_flow_add_up_and_keep_their_first_time(traced):
    kernel, tracer = traced
    sock = bpf_sock(socket.AF_INET, "10.0.0.1", 40000, "10.0.0.2", 8080)
    for at, size in enumerate((10, 20, 30)):
        send(kernel, EG, Skb(ipv4("10.0.0.1", "10.0.0.2", 6, tcp(40000, 8080, b"x" * size)), sock=sock), NOW + at)
    (value,) = flows(tracer).values()
    assert value == (60, 60 + 3 * 40, 3, NOW, NOW + 2)


def test_a_pure_ack_shorter_than_60_bytes_is_counted(traced):
    kernel, tracer = traced
    packet = ipv4("10.0.0.2", "10.0.0.1", 6, tcp(8080, 40000))
    assert len(packet) == 40
    send(kernel, IN, Skb(packet, sock=bpf_sock(socket.AF_INET, "10.0.0.1", 40000, "10.0.0.2", 8080)))
    assert flows(tracer) == {(7001, 42, "tcp", "ingress", "10.0.0.1:40000", "10.0.0.2:8080"): (0, 40, 1, NOW, NOW)}
    assert tracer.read()["drops"]["parse"] == 0


def test_a_tcp_header_with_options_is_not_counted_as_payload(traced):
    kernel, tracer = traced
    sock = bpf_sock(socket.AF_INET, "10.0.0.1", 40000, "10.0.0.2", 8080)
    send(kernel, EG, Skb(ipv4("10.0.0.1", "10.0.0.2", 6, tcp(40000, 8080, b"y" * 7, doff=8)), sock=sock))
    (value,) = flows(tracer).values()
    assert value[:3] == (7, 7 + 20 + 32, 1)


def test_a_tiny_udp_datagram_to_an_unconnected_socket_is_keyed_by_the_packet(traced):
    """29 B on the wire; the receiving socket has no peer, so the packet's source is the remote end."""
    kernel, tracer = traced
    packet = ipv4("10.0.0.9", "10.0.0.1", 17, udp(5353, 53, b"q"))
    assert len(packet) == 29
    send(kernel, IN, Skb(packet, sock=bpf_sock(socket.AF_INET, "0.0.0.0", 53, "0.0.0.0", 0), cookie=77))
    assert flows(tracer) == {(7001, 77, "udp", "ingress", "10.0.0.1:53", "10.0.0.9:5353"): (1, 29, 1, NOW, NOW)}


def test_one_unconnected_udp_socket_sending_to_two_peers_makes_two_flows(traced):
    kernel, tracer = traced
    sock = bpf_sock(socket.AF_INET, "0.0.0.0", 9000, "0.0.0.0", 0)
    for peer in ("10.0.0.2", "10.0.0.3"):
        send(kernel, EG, Skb(ipv4("10.0.0.1", peer, 17, udp(9000, 7000, b"z" * 10)), sock=sock, cookie=5))
    assert set(flows(tracer)) == {(7001, 5, "udp", "egress", "10.0.0.1:9000", "10.0.0.2:7000"),
                                  (7001, 5, "udp", "egress", "10.0.0.1:9000", "10.0.0.3:7000")}


def test_a_connected_socket_behind_nat_is_keyed_by_its_own_tuple_in_both_directions(traced):
    """Egress headers are post-SNAT/DNAT and ingress headers de-NATed: only the socket's tuple folds them."""
    kernel, tracer = traced
    sock = bpf_sock(socket.AF_INET, "10.42.0.1", 41000, "10.43.0.10", 80)  # A client of a ClusterIP.
    send(kernel, EG, Skb(ipv4("10.42.0.1", "10.42.1.7", 6, tcp(61000, 8080, b"a" * 50)), sock=sock))
    send(kernel, IN, Skb(ipv4("10.43.0.10", "10.42.0.1", 6, tcp(80, 41000, b"b" * 30)), sock=sock))
    tuples = {key[3]: key[4:] for key in flows(tracer)}
    assert tuples == {"egress": ("10.42.0.1:41000", "10.43.0.10:80"), "ingress": ("10.42.0.1:41000", "10.43.0.10:80")}


def test_connected_udp_uses_the_socket_tuple_too(traced):
    kernel, tracer = traced
    sock = bpf_sock(socket.AF_INET, "10.0.0.1", 6000, "10.0.0.2", 6001)
    send(kernel, EG, Skb(ipv4("192.168.0.1", "10.0.0.2", 17, udp(30000, 6001, b"u" * 12)), sock=sock))
    ((key, value),) = flows(tracer).items()
    assert key[2:] == ("udp", "egress", "10.0.0.1:6000", "10.0.0.2:6001") and value[:3] == (12, 40, 1)


def test_attribution_uses_the_packets_socket_never_the_interrupted_task(traced):
    kernel, tracer = traced
    skb = Skb(ipv4("10.0.0.2", "10.0.0.1", 17, udp(1, 2, b"p")), cgroup=31337, cookie=8080, current_cgroup=1)
    interpreter = send(kernel, IN, skb)
    ((key, _),) = flows(tracer).items()
    assert key[:2] == (31337, 8080)
    assert 80 not in interpreter.helpers


def test_ipv6_tcp_reads_the_socket_ipv6_addresses(traced):
    kernel, tracer = traced
    sock = bpf_sock(socket.AF_INET6, "fd00::1", 45000, "fd00::2", 443)
    send(kernel, IN, Skb(ipv6("fd00::2", "fd00::1", 6, tcp(443, 45000, b"s" * 64)), sock=sock))
    assert flows(tracer) == {(7001, 42, "tcp", "ingress", "fd00::1:45000", "fd00::2:443"): (64, 124, 1, NOW, NOW)}


def test_ipv6_udp_to_an_unconnected_socket_uses_the_packet_addresses(traced):
    kernel, tracer = traced
    send(kernel, IN, Skb(ipv6("::1", "::1", 17, udp(5000, 5001, b"v" * 3)),
                         sock=bpf_sock(socket.AF_INET6, "::", 5001, "::", 0)))
    ((key, value),) = flows(tracer).items()
    assert key[2:] == ("udp", "ingress", "::1:5001", "::1:5000") and value[:3] == (3, 51, 1)


def test_an_ipv6_extension_header_is_counted_per_cgroup_as_other(traced):
    kernel, tracer = traced
    packet = ipv6("fd00::2", "fd00::1", 0, bytes(8) + tcp(1, 2, b"e"))  # Hop-by-hop first.
    send(kernel, IN, Skb(packet, cgroup=55))
    read = tracer.read()
    assert read["flows"] == {} and read["other"] == {55: (len(packet), 1)}


def test_neither_tcp_nor_udp_and_later_fragments_are_counted_as_other(traced):
    kernel, tracer = traced
    send(kernel, EG, Skb(ipv4("10.0.0.1", "10.0.0.2", 1, bytes(16)), cgroup=9))  # ICMP
    send(kernel, EG, Skb(ipv4("10.0.0.1", "10.0.0.2", 17, b"rest of a datagram", frag=185), cgroup=9))
    read = tracer.read()
    assert read["flows"] == {} and read["other"] == {9: (36 + 38, 2)}


def test_a_gso_super_packet_counts_every_segment_and_its_headers(traced):
    kernel, tracer = traced
    sock = bpf_sock(socket.AF_INET, "10.0.0.1", 40000, "10.0.0.2", 8080)
    payload = b"g" * (10 * 1448)
    send(kernel, EG, Skb(ipv4("10.0.0.1", "10.0.0.2", 6, tcp(40000, 8080, payload, doff=8)), sock=sock, gso_segs=10))
    send(kernel, IN, Skb(ipv4("10.0.0.2", "10.0.0.1", 6, tcp(8080, 40000, payload, doff=8)), sock=sock, gso_segs=10))
    for value in flows(tracer).values():
        assert value[:3] == (14480, 14480 + 10 * 52, 10)


def test_a_udp_gso_send_counts_eight_byte_headers(traced):
    kernel, tracer = traced
    send(kernel, EG, Skb(ipv4("10.0.0.1", "10.0.0.2", 17, udp(1, 2, b"d" * 4000)),
                         sock=bpf_sock(socket.AF_INET, "10.0.0.1", 1, "10.0.0.2", 2), gso_segs=4))
    (value,) = flows(tracer).values()
    assert value[:3] == (4000, 4000 + 4 * 28, 4)


@pytest.mark.parametrize("packet", [
    ipv4("10.0.0.1", "10.0.0.2", 6, b"")[:12],  # Shorter than an IPv4 header.
    ipv4("10.0.0.1", "10.0.0.2", 6, b"\0" * 6),  # A TCP header cut short.
    ipv4("10.0.0.1", "10.0.0.2", 6, tcp(1, 2, doff=15)[:20]),  # A data offset past the packet.
    ipv6("::1", "::1", 17, b"")[:30],  # Shorter than an IPv6 header.
], ids=["ipv4-short", "tcp-cut", "doff-past-end", "ipv6-short"])
def test_a_truncated_packet_is_a_counted_parse_miss_and_still_allowed(traced, packet):
    kernel, tracer = traced
    send(kernel, EG, Skb(packet))
    read = tracer.read()
    assert read["flows"] == {} and read["drops"]["parse"] == 1


def test_a_full_flows_map_spills_to_the_overflow_entry_then_counts_the_loss(cgroup_host):
    kernel = FakeKernel()
    with node.FlowTracer.open(bpf=kernel.bpf(), max_entries=1, overflow_entries=1, **cgroup_host) as tracer:
        sock = bpf_sock(socket.AF_INET, "0.0.0.0", 9000, "0.0.0.0", 0)
        for peer, port in (("10.0.0.2", 1), ("10.0.0.2", 2), ("10.0.0.2", 3), ("10.0.0.3", 4)):
            send(kernel, EG, Skb(ipv4("10.0.0.1", peer, 17, udp(9000, port, b"o" * 10)), sock=sock))
        read = tracer.read()
    assert list(read["flows"]) == [(7001, 42, "udp", "egress", "10.0.0.1:9000", "10.0.0.2:1")]
    assert read["overflow"] == {(7001, "udp", "egress", "10.0.0.2"): (20, 76, 2, NOW, NOW)}
    assert read["drops"] == {"map_full": 1, "map_full_bytes": 38, "parse": 0, "other_full": 0}


def test_the_program_reads_only_the_context_fields_it_needs_and_skb_sk_after_a_null_check(traced):
    kernel, _ = traced
    sock = bpf_sock(socket.AF_INET, "10.0.0.1", 40000, "10.0.0.2", 8080)
    skb = Skb(ipv4("10.0.0.1", "10.0.0.2", 6, tcp(40000, 8080, b"x")), sock=sock)
    send(kernel, EG, skb)
    # dst_port is read as 16 bits: the field is __be16 then padding since 6.x.
    assert sock.reads == {(node.SOCK_DST_PORT, 2), (node.SOCK_SRC_PORT, 4), (node.SOCK_SRC_IP4, 4),
                          (node.SOCK_DST_IP4, 4)}
    send(kernel, EG, Skb(ipv4("10.0.0.1", "10.0.0.2", 6, tcp(40000, 8080, b"x"))))  # No socket: the packet's tuple.


# --- the bpf() layer ----------------------------------------------------------------------------------------------

def test_the_syscall_number_is_chosen_per_architecture(monkeypatch):
    chosen = []
    monkeypatch.setattr(node.Bpf, "_libc_syscall", lambda self, number: chosen.append(number) or (lambda *_: 0))
    node.Bpf(machine="x86_64")
    node.Bpf(machine="aarch64")
    assert chosen == [321, 280]
    with pytest.raises(node.FlowError) as error:
        node.Bpf(machine="riscv64")
    assert error.value.stage == "feature" and "riscv64" in error.value.message


def test_open_creates_four_maps_loads_one_program_per_direction_and_links_each_at_the_cgroup_root(traced,
                                                                                                    cgroup_host):
    kernel, tracer = traced
    assert {m.name: (m.kind, m.key_size, m.value_size, m.flags) for m in kernel.maps.values()} == {
        b"ovperf_flows": (node.BPF_MAP_TYPE_HASH, 56, 40, node.BPF_F_NO_PREALLOC),
        b"ovperf_overflow": (node.BPF_MAP_TYPE_HASH, 32, 40, node.BPF_F_NO_PREALLOC),
        b"ovperf_other": (node.BPF_MAP_TYPE_HASH, 8, 16, node.BPF_F_NO_PREALLOC),
        b"ovperf_drops": (node.BPF_MAP_TYPE_ARRAY, 4, 32, 0)}
    assert kernel.map("flows").max_entries == node.FLOW_MAX_ENTRIES
    programs = {p.name: (p.attach_type, p.license) for p in kernel.programs.values()}
    assert programs == {b"ovperf_flow_eg": (node.BPF_CGROUP_INET_EGRESS, b"Apache-2.0"),
                        b"ovperf_flow_in": (node.BPF_CGROUP_INET_INGRESS, b"Apache-2.0")}
    links = sorted(link[1:] for link in kernel.links.values() if link[0] == "link")
    assert links == sorted((fd, str(cgroup_host["cgroup_root"]), p.attach_type) for fd, p in kernel.programs.items())
    assert len(kernel.open) == 4 + 2 + 2  # Maps, programs, links; the cgroup directory is closed.


def test_attribute_blocks_have_the_uapi_layouts(traced):
    kernel, _ = traced
    by_command = {}
    for command, raw in kernel.calls:
        by_command.setdefault(command, []).append(raw)
    create = by_command[node.BPF_MAP_CREATE][0]
    assert struct.unpack_from("=IIIII", create) == (node.BPF_MAP_TYPE_HASH, 56, 40, node.FLOW_MAX_ENTRIES,
                                                    node.BPF_F_NO_PREALLOC)
    assert create[28:40] == b"ovperf_flows"
    load = by_command[node.BPF_PROG_LOAD][0]
    assert struct.unpack_from("=II", load) == (node.BPF_PROG_TYPE_CGROUP_SKB, len(node.flow_program(0, FDS)) // 8)
    assert struct.unpack_from("=I", load, 68)[0] == node.BPF_CGROUP_INET_EGRESS  # expected_attach_type
    assert struct.unpack_from("=II", load, 24) == (0, 0)  # No verifier log unless a load fails.
    link = by_command[node.BPF_LINK_CREATE][1]
    assert struct.unpack_from("=I", link, 8)[0] == node.BPF_CGROUP_INET_INGRESS
    batch = by_command[node.BPF_MAP_LOOKUP_BATCH][0]
    assert struct.unpack_from("=Q", batch, 0)[0] == 0  # The first call starts at the first bucket.
    assert struct.unpack_from("=I", batch, 36)[0] == kernel_map_fd(kernel, "flows")
    assert all(len(raw) == node.Bpf.ATTR_SIZE for _, raw in kernel.calls)


def kernel_map_fd(kernel: FakeKernel, name: str) -> int:
    (fd,) = [fd for fd, m in kernel.maps.items() if m.name == f"ovperf_{name}".encode()]
    return fd


@pytest.mark.parametrize(("fail", "stage"), [
    ({node.BPF_MAP_CREATE: [0, 0, node.EPERM]}, "map_create"),
    ({node.BPF_PROG_LOAD: [0, node.EINVAL, node.EINVAL]}, "prog_load"),
    ({node.BPF_LINK_CREATE: [0, node.EINVAL]}, "attach"),
    ({"open_dir": node.ENOENT}, "attach"),
    ({node.BPF_MAP_LOOKUP_BATCH: node.EPERM}, "read"),
    ({node.BPF_MAP_LOOKUP_BATCH: node.EINVAL, node.BPF_MAP_GET_NEXT_KEY: node.EPERM}, "read"),
], ids=["map", "verifier", "link", "cgroup-dir", "batch", "next-key"])
def test_every_failure_names_its_stage_and_closes_everything_it_opened(cgroup_host, fail, stage):
    kernel = FakeKernel(fail=fail)
    tracer, error = node.start_flow_tracer(bpf=kernel.bpf(), **cgroup_host)
    assert tracer is None
    assert error["flow_error"]["stage"] == stage and error["flow_error"]["errno"] in (node.EPERM, node.EINVAL,
                                                                                       node.ENOENT)
    assert kernel.open == set() and not kernel.links


def test_a_verifier_rejection_carries_the_tail_of_its_log(cgroup_host):
    kernel = FakeKernel(fail={node.BPF_PROG_LOAD: [EACCES, EACCES]},
                        verifier_log="R2 invalid mem access 'scalar'")
    tracer, error = node.start_flow_tracer(bpf=kernel.bpf(), **cgroup_host)
    record = error["flow_error"]
    assert tracer is None and record["stage"] == "prog_load" and record["errno"] == 13
    assert record["verifier_log"].endswith("R2 invalid mem access 'scalar'")
    assert len(record["verifier_log"]) <= node.VERIFIER_LOG_TAIL
    retried = [raw for command, raw in kernel.calls if command == node.BPF_PROG_LOAD][1]
    assert struct.unpack_from("=II", retried, 24) == (1, node.VERIFIER_LOG_BYTES)


def test_a_load_that_passes_when_retried_with_a_log_is_kept(cgroup_host):
    kernel = FakeKernel(fail={node.BPF_PROG_LOAD: [node.EINVAL, 0]})
    tracer, error = node.start_flow_tracer(bpf=kernel.bpf(), **cgroup_host)
    assert error is None and len(tracer.programs) == 2
    tracer.close()


@pytest.mark.parametrize(("change", "reason"), [
    ({"euid": 1000}, "needs root"),
    ({"cgroup_root": "missing"}, "not a cgroup v2 mount"),
    ({"hybrid": True}, "v1 or hybrid"),
])
def test_a_host_it_cannot_measure_is_refused_before_any_bpf_call(cgroup_host, tmp_path, change, reason):
    options = dict(cgroup_host)
    if "euid" in change:
        options["euid"] = change["euid"]
    if "cgroup_root" in change:
        options["cgroup_root"] = tmp_path / change["cgroup_root"]
    if "hybrid" in change:
        (options["proc"] / "self" / "cgroup").write_text("12:cpuset:/\n0::/user.slice\n")
    kernel = FakeKernel()
    tracer, error = node.start_flow_tracer(bpf=kernel.bpf(), **options)
    assert tracer is None and error["flow_error"]["stage"] == "feature" and reason in error["flow_error"]["message"]
    assert kernel.calls == []


def test_an_unexpected_error_is_reported_not_raised(cgroup_host):
    def broken(command, attr):
        raise RuntimeError("bug")
    tracer, error = node.start_flow_tracer(bpf=node.Bpf(broken, close=lambda fd: None), **cgroup_host)
    assert tracer is None and error["flow_error"]["stage"] == "feature" and "RuntimeError: bug" in \
        error["flow_error"]["message"]


def _fill(kernel, count: int, last_ns: int = NOW) -> None:
    sock = bpf_sock(socket.AF_INET, "0.0.0.0", 9000, "0.0.0.0", 0)
    for port in range(1, count + 1):
        send(kernel, EG, Skb(ipv4("10.0.0.1", "10.0.0.2", 17, udp(9000, port, b"r")), sock=sock), last_ns)


@pytest.mark.parametrize("options", [{}, {"batch": False}, {"bucket": 300}], ids=["batch", "next-key", "enospc"])
def test_every_entry_is_read_by_batches_or_key_by_key(cgroup_host, options):
    kernel = FakeKernel(**options)
    with node.FlowTracer.open(bpf=kernel.bpf(), **cgroup_host) as tracer:
        assert tracer.batch == options.get("batch", True)
        _fill(kernel, 600)
        read = tracer.read()
    assert len(read["flows"]) == read["entries"] == 600
    assert {key[5] for key in read["flows"]} == {f"10.0.0.2:{port}" for port in range(1, 601)}
    if "bucket" in options:
        counts = [struct.unpack_from("=I", raw, 32)[0] for command, raw in kernel.calls
                  if command == node.BPF_MAP_LOOKUP_BATCH]
        assert 512 in counts  # Retried with twice the count after ENOSPC.


def test_an_idle_flow_is_evicted_once_and_a_key_that_comes_back_counts_on(traced):
    kernel, tracer = traced
    old = time.monotonic_ns() - int(60e9)
    sock = bpf_sock(socket.AF_INET, "10.0.0.1", 40000, "10.0.0.2", 8080)
    skb = lambda: Skb(ipv4("10.0.0.1", "10.0.0.2", 6, tcp(40000, 8080, b"x" * 100)), sock=sock)  # noqa: E731
    send(kernel, EG, skb(), old)
    first = tracer.read()
    assert first["flows"] == {(7001, 42, "tcp", "egress", "10.0.0.1:40000", "10.0.0.2:8080"): (100, 140, 1, old, old)}
    assert first["evicted"] == 1 and kernel.map("flows").entries == {}
    assert tracer.read()["flows"] == {}  # Final: not reported again.
    fresh = time.monotonic_ns()
    send(kernel, EG, skb(), fresh)
    assert list(tracer.read()["flows"].values()) == [(200, 280, 2, old, fresh)]


def test_a_packet_between_the_read_and_the_eviction_is_kept_and_counted_as_a_race(traced):
    kernel, tracer = traced
    old = time.monotonic_ns() - int(60e9)
    _fill(kernel, 1, old)

    def late_packet(m, key):
        value = m.entries[key]
        struct.pack_into("=Q", value, 0, struct.unpack_from("=Q", value)[0] + 5)
    kernel.before_delete = late_packet
    read = tracer.read()
    assert [v[0] for v in read["flows"].values()] == [6] and read["evict_races"] == 1


def _udp(kernel, port: int, last_ns: int, size: int = 1) -> None:
    sock = bpf_sock(socket.AF_INET, "0.0.0.0", 9000, "0.0.0.0", 0)
    send(kernel, EG, Skb(ipv4("10.0.0.1", "10.0.0.2", 17, udp(9000, port, b"r" * size)), sock=sock), last_ns)


def test_a_read_decodes_and_reports_only_the_entries_that_changed(traced, monkeypatch):
    """The validation run's reads cost 18 ms on average and 110 ms at worst (22 % of the period) with at most 10,675
    entries, most of them unchanged: every read decoded, named and returned every live entry. Now an unchanged entry
    costs one comparison of its raw value, and only first-seen, changed and evicted entries are reported."""
    kernel, tracer = traced
    now = time.monotonic_ns()
    for port in range(1, 201):
        _udp(kernel, port, now)
    assert len(tracer.read()["flows"]) == 200
    decoded = []
    real_total = node._total
    monkeypatch.setattr(node, "_total", lambda base, value: decoded.append(value) or real_total(base, value))
    read = tracer.read()
    assert read["flows"] == {} and read["entries"] == 200 and decoded == []
    _udp(kernel, 7, now + 1, size=5)
    read = tracer.read()
    assert list(read["flows"]) == [(7001, 42, "udp", "egress", "10.0.0.1:9000", "10.0.0.2:7")] and len(decoded) == 1
    assert read["flows"][(7001, 42, "udp", "egress", "10.0.0.1:9000", "10.0.0.2:7")][:3] == (6, 6 + 2 * 28, 2)


def test_short_flows_are_evicted_after_a_few_seconds_so_the_map_stays_small(traced):
    """The run's map held up to 10,675 entries because a short connection stayed keyed for the 30 s idle time:
    143 evictions per read waiting 60 reads each. With the kernel's delete-and-return a flow idle for ``FLOW_IDLE_S``
    (5 s) is evicted, a racing packet still counted."""
    kernel, tracer = traced
    now = time.monotonic_ns()
    _udp(kernel, 1, now - int(6e9))
    _udp(kernel, 2, now - int(1e9))
    read = tracer.read()
    assert read["evicted"] == 1 and tracer.cost()["idle_s"] == node.FLOW_IDLE_S == 5.0
    assert [node.flow_key(key)[5] for key in kernel.map("flows").entries] == ["10.0.0.2:2"]
    assert [key[5] for key in read["flows"]] == ["10.0.0.2:1", "10.0.0.2:2"]  # First seen, one of them final.


def test_without_lookup_and_delete_a_flow_waits_the_longer_idle_time(cgroup_host):
    """A packet racing a plain delete would be lost: on such a kernel only a flow idle for ``FLOW_PLAIN_IDLE_S`` goes."""
    kernel = FakeKernel(and_delete=False)
    with node.FlowTracer.open(bpf=kernel.bpf(), **cgroup_host) as tracer:
        now = time.monotonic_ns()
        _udp(kernel, 1, now - int(6e9))
        _udp(kernel, 2, now - int(31e9))
        read = tracer.read()
        assert read["evicted"] == 1 and not tracer.and_delete and tracer.cost()["idle_s"] == node.FLOW_PLAIN_IDLE_S
        assert [key[5] for key in read["flows"]] == ["10.0.0.2:1", "10.0.0.2:2"]  # Both first seen; one evicted.
        assert len(kernel.map("flows").entries) == 1
        assert tracer.read()["evicted"] == 1  # Nothing more until it has been idle for 30 s.


def test_a_burst_going_idle_together_is_evicted_over_several_reads_longest_idle_first(cgroup_host, monkeypatch):
    """Each eviction is a system call; a burst of short connections goes idle together, and evicting all of them in
    one read stalled it. At most ``FLOW_EVICT_PER_READ`` go per read, the longest idle first, and every byte is
    still reported once, as its flow's final value."""
    monkeypatch.setattr(node, "FLOW_EVICT_PER_READ", 4)
    kernel = FakeKernel()
    with node.FlowTracer.open(bpf=kernel.bpf(), **cgroup_host) as tracer:
        old = time.monotonic_ns() - int(60e9)
        for port in range(1, 11):
            _udp(kernel, port, old + port, size=port)
        finals, evicted, left = {}, [], []
        for _ in range(3):
            read = tracer.read()
            evicted.append(read["evicted"])
            finals.update({key[5]: value[0] for key, value in read["flows"].items()})
            left.append(sorted(int(node.flow_key(key)[5].split(":")[1]) for key in kernel.map("flows").entries))
        assert evicted == [4, 8, 10] and left == [[5, 6, 7, 8, 9, 10], [9, 10], []]
        before = len(kernel.calls)
        assert tracer.read()["flows"] == {} and len(kernel.calls) - before == 4  # The three walks and drops only.
    assert finals == {f"10.0.0.2:{port}": port for port in range(1, 11)}


def test_a_map_more_than_half_full_evicts_every_idle_entry_at_once(cgroup_host, monkeypatch):
    monkeypatch.setattr(node, "FLOW_EVICT_PER_READ", 2)
    kernel = FakeKernel()
    with node.FlowTracer.open(bpf=kernel.bpf(), max_entries=16, **cgroup_host) as tracer:
        old = time.monotonic_ns() - int(60e9)
        for port in range(1, 10):
            _udp(kernel, port, old)
        assert tracer.read()["evicted"] == 9 and kernel.map("flows").entries == {}


def test_without_lookup_and_delete_an_idle_flow_is_deleted_plainly(cgroup_host):
    kernel = FakeKernel(and_delete=False)
    with node.FlowTracer.open(bpf=kernel.bpf(), **cgroup_host) as tracer:
        _fill(kernel, 3, time.monotonic_ns() - int(60e9))
        read = tracer.read()
        assert read["evicted"] == 3 and not tracer.and_delete and kernel.map("flows").entries == {}


def test_idle_overflow_entries_are_evicted_too(cgroup_host):
    kernel = FakeKernel()
    with node.FlowTracer.open(bpf=kernel.bpf(), max_entries=1, **cgroup_host) as tracer:
        _fill(kernel, 3, time.monotonic_ns() - int(60e9))
        read = tracer.read()
        (spilled,) = read["overflow"].values()
        assert list(read["overflow"]) == [(7001, "udp", "egress", "10.0.0.2")] and spilled[:3] == (2, 58, 2)
        assert kernel.map("overflow").entries == {} and read["evicted"] == 2


def test_a_read_failure_is_a_read_flow_error(traced):
    kernel, tracer = traced
    kernel.fail[node.BPF_MAP_LOOKUP_BATCH] = EFAULT
    with pytest.raises(node.FlowError) as error:
        tracer.read()
    assert error.value.stage == "read" and error.value.record()["flow_error"]["errno"] == EFAULT


def test_cost_sums_both_programs_run_time_while_stats_are_held(cgroup_host):
    kernel = FakeKernel()
    with node.FlowTracer.open(bpf=kernel.bpf(), stats=True, **cgroup_host) as tracer:
        for program, (spent, runs) in zip(kernel.programs.values(), ((300, 3), (500, 7))):
            program.run_time_ns, program.run_cnt = spent, runs
        assert tracer.cost() == {"programs": 2, "stats": True, "batch": True, "and_delete": True, "idle_s": node.FLOW_IDLE_S,
                                 "run_time_ns": 800, "run_cnt": 10}
        assert tracer.program_ids() == [100 + fd for fd in tracer.programs]


def test_a_kernel_without_run_time_stats_still_traces(cgroup_host):
    kernel = FakeKernel(fail={node.BPF_ENABLE_STATS: node.EINVAL})
    with node.FlowTracer.open(bpf=kernel.bpf(), stats=True, **cgroup_host) as tracer:
        assert tracer.stats is None and tracer.cost()["stats"] is False


def test_run_time_stats_stay_off_unless_asked_for(cgroup_host):
    """The kernel's run-time stats switch is host-wide (every BPF program on the node pays for it), so a measured
    run's tracer never turns it on."""
    kernel = FakeKernel()
    with node.FlowTracer.open(bpf=kernel.bpf(), **cgroup_host) as tracer:
        assert tracer.stats is None and tracer.cost()["stats"] is False
        assert len(kernel.open) == 4 + 2 + 2  # Maps, programs, links: no stats descriptor.


def test_close_detaches_links_before_programs_and_maps_and_is_idempotent(traced):
    kernel, tracer = traced
    links, programs = list(tracer.links), list(tracer.programs)
    maps, before = list(tracer.maps.values()), len(kernel.closed)  # The cgroup directory was closed at open.
    tracer.close()
    tracer.close()
    closed = kernel.closed[before:]
    assert closed[:2] == links and closed[2:4] == programs and closed[-4:] == maps and len(closed) == 8
    assert kernel.open == set()
    with pytest.raises(node.FlowError, match="closed"):
        tracer.read()


def test_the_flow_error_record_is_one_json_line_with_its_stage(traced):
    record = node.FlowError("attach", 22, "cannot link", "v" * 10000).record()
    assert set(record["flow_error"]) == {"stage", "errno", "message", "verifier_log"}
    assert len(record["flow_error"]["verifier_log"]) == node.VERIFIER_LOG_TAIL


def test_parent_gone_follows_the_parent_process(monkeypatch):
    monkeypatch.setattr(node.os, "getppid", lambda: 4242)
    assert not node.parent_gone(4242)
    monkeypatch.setattr(node.os, "getppid", lambda: 1)  # Re-parented: sudo and the controller are gone.
    assert node.parent_gone(4242)


def test_ipv4_mapped_addresses_are_written_as_ipv4():
    raw = node.FLOW_KEY.pack(1, 2, 6, 6, 0, b"\x1f\x90", b"\x00\x50", socket.inet_pton(socket.AF_INET6, "::ffff:10.0.0.1"),
                             socket.inet_pton(socket.AF_INET6, "::ffff:10.0.0.2"))
    assert node.flow_key(raw) == (1, 2, "tcp", "egress", "10.0.0.1:8080", "10.0.0.2:80")
