# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Windows contracts; run on Windows, without requiring a GPU."""

import ctypes
import json
import os
import socket
import subprocess
import sys
import threading
import textwrap
import time

import pytest

import ovperf_collector as ovpc

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows native backend")


def test_windows_native_support():
    assert ovpc.SUPPORTED, "Windows must load the native collector, not inert stubs"


def test_windows_hardware_identity():
    hw = ovpc.hardware_info()
    assert hw["os"]["id"] == "windows"
    assert hw["os"]["hostname"] == socket.gethostname()
    assert hw["cpu"]["logical_cores"] > 0
    assert hw["cpu"]["physical_cores"] > 0
    assert hw["memory"]["total_bytes"] > 0
    assert hw["memory"]["available_bytes"] > 0
    # Windows commit limit is not Linux swap capacity.
    assert hw["memory"]["swap_total_bytes"] is None


def test_windows_process_start_anchor_uses_sampler_clock():
    assert ovpc.init(gpu=False, metrics={"*": False}) == ovpc.OK
    try:
        anchors = {entry["label"]: entry for entry in ovpc.run()["anchors"]}
        start, initialized = anchors["process_start"], anchors["init"]
        wall_age = initialized["realtime"] - start["realtime"]
        for clock in ("monotonic", "monotonic_raw"):
            # QPC and GetTickCount64 are distinct clock domains. Launch-to-init
            # duration must agree across the exported anchors, not inherit an
            # unrelated uptime offset. Allow scheduling/clock-read jitter.
            measured_age = initialized[clock] - start[clock]
            assert abs(measured_age - wall_age) < 0.05, (clock, measured_age, wall_age)
    finally:
        ovpc.shutdown()


def test_windows_resident_memory_increases_after_touching_pages():
    assert ovpc.init(gpu=False, metrics={"*": False, "process.memory.rss_bytes": True,
                                      "cpu.process.user_s": True}) == ovpc.OK
    try:
        before = ovpc.snapshot(mode="fresh")["metrics"]
        data = bytearray(16 * 1024 * 1024)
        for offset in range(0, len(data), 4096):
            data[offset] = 1
        until = time.perf_counter() + 0.15
        while time.perf_counter() < until:
            sum(range(1000))
        after = ovpc.snapshot(mode="fresh")["metrics"]
        assert after["process.memory.rss_bytes"]["value"] > before["process.memory.rss_bytes"]["value"]
    finally:
        ovpc.shutdown()


def test_windows_user_cpu_time_increases_after_busy_work():
    assert ovpc.init(gpu=False, metrics={"*": False, "process.memory.rss_bytes": True,
                                      "cpu.process.user_s": True}) == ovpc.OK
    try:
        before = ovpc.snapshot(mode="fresh")["metrics"]
        data = bytearray(16 * 1024 * 1024)
        for offset in range(0, len(data), 4096):
            data[offset] = 1
        until = time.perf_counter() + 0.15
        while time.perf_counter() < until:
            sum(range(1000))
        after = ovpc.snapshot(mode="fresh")["metrics"]
        assert after["cpu.process.user_s"]["value"] > before["cpu.process.user_s"]["value"]
    finally:
        ovpc.shutdown()


def test_windows_unavailable_metrics_are_not_zero():
    unsupported = ["cpu.cgroup.utilization_ratio", "cpu.children.user_s", "cpu.children.system_s",
                   "process.memory.rss_anon_bytes", "process.memory.rss_file_bytes",
                   "process.memory.rss_shmem_bytes", "process.io.read_bytes", "process.io.write_bytes"]
    assert ovpc.init(gpu=False, metrics={"*": False, **dict.fromkeys(unsupported, True)}) == ovpc.OK
    try:
        point = ovpc.snapshot(mode="fresh")["metrics"]
        for name in unsupported:
            assert point[name]["available"] is False, name
            assert point[name]["value"] is None, name
    finally:
        ovpc.shutdown()


def test_windows_logical_io_counts_transferred_bytes(tmp_path):
    names = ["process.io.rchar_bytes", "process.io.wchar_bytes"]
    assert ovpc.init(gpu=False, metrics={"*": False, **dict.fromkeys(names, True)}) == ovpc.OK
    try:
        before = ovpc.snapshot(mode="fresh")["metrics"]
        content = b"x" * (1024 * 1024)
        path = tmp_path / "io.bin"
        with path.open("wb", buffering=0) as f:
            assert f.write(content) == len(content)
            os.fsync(f.fileno())
        with path.open("rb", buffering=0) as f:
            assert f.read() == content
        after = ovpc.snapshot(mode="fresh")["metrics"]
        for name in names:
            assert after[name]["value"] - before[name]["value"] >= len(content)
        cap = ovpc.hardware_info()["capability"]
        assert cap["process_io_storage_bytes"] is False
    finally:
        ovpc.shutdown()


def test_windows_tree_and_thread_lifecycle():
    names = ["process.tree.rss_bytes", "process.tree.process_count", "process.threads_count"]
    assert ovpc.init(gpu=False, metrics={"*": False, **dict.fromkeys(names, True)}) == ovpc.OK
    stop = threading.Event()
    worker = threading.Thread(target=stop.wait)
    child = None
    try:
        before = ovpc.snapshot(mode="fresh")["metrics"]
        worker.start()
        child = subprocess.Popen([sys.executable, "-c",
                                  "import sys; data=bytearray(16*1024*1024); print('ready', flush=True); sys.stdin.readline()"],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert child.stdout.readline().strip() == "ready"
        during = ovpc.snapshot(mode="fresh")["metrics"]
        assert during[names[0]]["value"] > before[names[0]]["value"]
        assert during[names[1]]["value"] >= before[names[1]]["value"] + 1
        assert during[names[2]]["value"] >= before[names[2]]["value"] + 1
        # A Windows venv launcher owns another interpreter process. Let that
        # interpreter exit normally before the launcher finishes waiting for it.
        child.communicate(input="\n", timeout=5)
        assert child.returncode == 0
        after = ovpc.snapshot(mode="fresh")["metrics"]
        assert after[names[1]]["value"] == before[names[1]]["value"]
    finally:
        stop.set()
        if worker.ident:
            worker.join(timeout=5)
        if child is not None:
            if child.poll() is None:
                try:
                    child.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.communicate(timeout=5)
            child.stdin.close()
            child.stdout.close()
        ovpc.shutdown()


def test_windows_unicode_export_and_atomic_replace(tmp_path):
    path = tmp_path / "측정 결과.json"
    assert ovpc.init(gpu=False, metrics={"*": False}) == ovpc.OK
    try:
        assert ovpc.start_collection() == ovpc.OK
        value = ovpc.counter("windows.export", "count")
        value.set(1)
        assert ovpc.export(str(path)) == ovpc.OK
        assert json.loads(path.read_text(encoding="utf-8"))["summary"]["windows.export"]["max"] == 1
        assert ovpc.set_auto_flush(str(path), 3600) == ovpc.OK
        value.set(2)
        assert ovpc.flush_now() == ovpc.OK
        assert json.loads(path.read_text(encoding="utf-8"))["summary"]["windows.export"]["max"] == 2
        assert not list(tmp_path.glob("*.tmp.*"))
    finally:
        ovpc.shutdown()


def test_windows_shutdown_under_readers():
    script = textwrap.dedent("""
        import concurrent.futures, threading, time
        import ovperf_collector as ovpc
        assert ovpc.init(gpu=False, metrics={"*": False, "process.memory.rss_bytes": True}) == ovpc.OK
        assert ovpc.start_collection() == ovpc.OK
        stop = threading.Event()
        def read():
            while not stop.is_set():
                ovpc.summary()
                ovpc.hardware_info()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            readers = [pool.submit(read) for _ in range(4)]
            try:
                time.sleep(0.05)
                assert ovpc.shutdown() == ovpc.OK
            finally:
                stop.set()
            for reader in readers:
                reader.result()
    """)
    # A deadlock fails this test instead of hanging the entire test process.
    subprocess.run([sys.executable, "-c", script], check=True, timeout=15)


def test_windows_flush_preserves_file_held_without_delete_sharing(tmp_path):
    path = tmp_path / "held.json"
    assert ovpc.init(gpu=False, metrics={"*": False}) == ovpc.OK
    try:
        assert ovpc.start_collection() == ovpc.OK
        value = ovpc.counter("windows.export", "count")
        value.set(1)
        assert ovpc.export(str(path)) == ovpc.OK
        assert ovpc.set_auto_flush(str(path), 3600) == ovpc.OK
        with path.open("rb") as reader:
            original = reader.read()
            value.set(2)
            assert ovpc.flush_now() == ovpc.API_ERROR_IO
            assert path.read_bytes() == original
            assert not list(tmp_path.glob("*.tmp.*"))
        assert ovpc.flush_now() == ovpc.OK
        assert json.loads(path.read_text())["summary"]["windows.export"]["max"] == 2
    finally:
        ovpc.shutdown()


def test_windows_restarts_do_not_leak_handles():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.GetProcessHandleCount.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]

    def count():
        result = ctypes.c_ulong()
        assert kernel.GetProcessHandleCount(kernel.GetCurrentProcess(), ctypes.byref(result))
        return result.value

    # Warm up lazily loaded libraries before measuring owned OS handles.
    ovpc.hardware_info()
    before = count()
    for _ in range(20):
        assert ovpc.init(gpu=False, metrics={"*": False, "process.tree.rss_bytes": True}) == ovpc.OK
        assert ovpc.start_collection() == ovpc.OK
        ovpc.snapshot(mode="fresh")
        assert ovpc.shutdown() == ovpc.OK
    assert count() <= before + 2
