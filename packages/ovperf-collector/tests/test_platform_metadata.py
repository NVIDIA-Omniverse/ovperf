# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Platform metadata describes probed support, including explicit unknowns."""

from __future__ import annotations

import ctypes as c
import os
from pathlib import Path
import sys

import pytest

import ovperf_collector as ovpc


@pytest.fixture(scope="module")
def platform_hardware():
    ovpc.shutdown()
    # Inventory must remain available without starting any metric acquisition.
    assert ovpc.init("platform-metadata", metrics={"*": False}) == ovpc.OK
    try:
        hardware = ovpc.hardware_info()
        assert not ovpc.is_collecting()
        return hardware
    finally:
        ovpc.shutdown()


def test_host_capability_schema_is_shared(platform_hardware):
    cap = platform_hardware["capability"]
    for field in ("process_io_source", "process_cpu_allowance_source"):
        assert field in cap
        assert cap[field] is None or isinstance(cap[field], str)
    for field in ("process_io_storage_bytes", "process_io_transfer_bytes", "system_cpu", "job_object_limits"):
        assert field in cap
        assert cap[field] is None or isinstance(cap[field], bool)
    assert cap["job_object_limits"] is (False if sys.platform == "win32" else None)


def test_io_capabilities_match_os_counter_meaning(platform_hardware):
    cap = platform_hardware["capability"]
    if sys.platform == "win32":
        from ctypes import wintypes

        kernel = c.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.argtypes = []
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        counters = (c.c_ulonglong * 6)()
        kernel.GetProcessIoCounters.argtypes = [wintypes.HANDLE, c.c_void_p]
        kernel.GetProcessIoCounters.restype = wintypes.BOOL
        has_io = bool(kernel.GetProcessIoCounters(kernel.GetCurrentProcess(), c.byref(counters)))
        assert cap["process_io"] is has_io
        assert cap["process_io_source"] == ("get_process_io_counters" if has_io else None)
        # Windows transfer counters include cache/device/network I/O; they
        # cannot claim Linux bytes fetched from or sent to storage.
        assert cap["process_io_storage_bytes"] is False
        assert cap["process_io_transfer_bytes"] is has_io
    elif sys.platform == "darwin":
        libsystem = c.CDLL("/usr/lib/libSystem.B.dylib")
        libsystem.proc_pid_rusage.argtypes = [c.c_int, c.c_int, c.c_void_p]
        libsystem.proc_pid_rusage.restype = c.c_int
        usage = (c.c_uint64 * 32)()  # room for struct rusage_info_v2 (160 bytes)
        has_io = libsystem.proc_pid_rusage(os.getpid(), 2, usage) == 0
        assert cap["process_io"] is has_io
        assert cap["process_io_source"] == ("proc_pid_rusage" if has_io else None)
        # Disk I/O bytes have the Linux storage meaning; macOS has no logical
        # rchar/wchar transfer counter.
        assert cap["process_io_storage_bytes"] is has_io
        assert cap["process_io_transfer_bytes"] is False
    else:
        try:
            lines = Path("/proc/self/io").read_text().splitlines()
        except OSError:
            lines = []
        counters = {}
        for line in lines:
            name, _, value = line.partition(":")
            if value.strip().isdigit():
                counters[name] = int(value)
        storage = {"read_bytes", "write_bytes"}
        transfer = {"rchar", "wchar"}
        has_io = bool((storage | transfer) & counters.keys())
        assert cap["process_io"] is has_io
        assert cap["process_io_source"] == ("procfs" if has_io else None)
        assert cap["process_io_storage_bytes"] is (storage <= counters.keys())
        assert cap["process_io_transfer_bytes"] is (transfer <= counters.keys())


def test_system_cpu_capability_requires_a_whole_host_source(platform_hardware):
    if sys.platform == "win32":
        from ctypes import wintypes

        kernel = c.WinDLL("kernel32", use_last_error=True)
        kernel.GetActiveProcessorGroupCount.argtypes = []
        kernel.GetActiveProcessorGroupCount.restype = c.c_ushort
        kernel.GetSystemTimes.argtypes = [c.POINTER(wintypes.FILETIME)] * 3
        kernel.GetSystemTimes.restype = wintypes.BOOL
        idle, kernel_time, user = (wintypes.FILETIME() for _ in range(3))
        available = kernel.GetActiveProcessorGroupCount() == 1 and bool(
            kernel.GetSystemTimes(c.byref(idle), c.byref(kernel_time), c.byref(user))
        )
    elif sys.platform == "darwin":
        libsystem = c.CDLL("/usr/lib/libSystem.B.dylib")
        libsystem.mach_host_self.restype = c.c_uint32
        libsystem.host_processor_info.argtypes = [
            c.c_uint32, c.c_int, c.POINTER(c.c_uint32), c.POINTER(c.POINTER(c.c_int32)),
            c.POINTER(c.c_uint32)]
        libsystem.vm_deallocate.argtypes = [c.c_uint32, c.c_size_t, c.c_size_t]
        libsystem.mach_port_deallocate.argtypes = [c.c_uint32, c.c_uint32]
        task = c.c_uint32.in_dll(libsystem, "mach_task_self_").value
        host = libsystem.mach_host_self()
        count, info, info_count = c.c_uint32(), c.POINTER(c.c_int32)(), c.c_uint32()
        processor_cpu_load_info, cpu_state_max = 2, 4
        status = libsystem.host_processor_info(host, processor_cpu_load_info, c.byref(count),
                                               c.byref(info), c.byref(info_count))
        available = status == 0 and count.value > 0 and info_count.value >= cpu_state_max * count.value
        if status == 0:
            libsystem.vm_deallocate(task, c.cast(info, c.c_void_p).value, info_count.value * 4)
        libsystem.mach_port_deallocate(task, host)
    else:
        try:
            with Path("/proc/stat").open() as stream:
                fields = stream.readline().split()
        except OSError:
            fields = []
        available = bool(fields and fields[0] == "cpu" and len(fields) >= 6
                         and all(value.isdigit() for value in fields[1:]))
    assert platform_hardware["capability"]["system_cpu"] is available


def test_cpu_allowance_source_matches_the_denominator(platform_hardware):
    source = platform_hardware["capability"]["process_cpu_allowance_source"]
    effective = platform_hardware["cpu"]["effective_cores"]
    if sys.platform == "win32":
        from ctypes import wintypes

        kernel = c.WinDLL("kernel32", use_last_error=True)
        kernel.GetActiveProcessorGroupCount.argtypes = []
        kernel.GetActiveProcessorGroupCount.restype = c.c_ushort
        kernel.GetCurrentProcess.argtypes = []
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, c.POINTER(c.c_size_t), c.POINTER(c.c_size_t)]
        kernel.GetProcessAffinityMask.restype = wintypes.BOOL
        process, system = c.c_size_t(), c.c_size_t()
        if kernel.GetActiveProcessorGroupCount() == 1 and kernel.GetProcessAffinityMask(
            kernel.GetCurrentProcess(), c.byref(process), c.byref(system)
        ) and process.value:
            assert source == "process_affinity_mask"
            assert effective == process.value.bit_count()
        else:
            assert source is None
            assert effective is None
    else:
        quota = platform_hardware["container"]["cpu_max_cores"]
        if source is None:
            # An assumed one-core fallback must not be labelled as measured.
            assert effective == (min(1.0, quota) if quota is not None else 1.0)
            return
        base, *constraints = source.split("+")
        assert base in ("sched_getaffinity", "online_cpu_count")
        # A fixed native affinity mask can be unavailable on a large host
        # where Python's dynamically sized mask still succeeds.
        cores = len(os.sched_getaffinity(0)) if base == "sched_getaffinity" else os.sysconf("SC_NPROCESSORS_ONLN")
        assert constraints == (["cgroup_quota"] if quota is not None else [])
        if quota is not None:
            cores = min(cores, quota)
        assert effective == cores


def test_gpu_driver_model_has_a_stable_nullable_schema(platform_hardware):
    for gpu in platform_hardware["gpus"]:
        assert "driver_model" in gpu
        assert gpu["driver_model"] in (None, "wddm", "tcc", "mcdm")
        if sys.platform != "win32":
            # The API is Windows-only. Linux compute capability does not
            # establish any Windows driver model.
            assert gpu["driver_model"] is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only NVML driver models")
def test_gpu_driver_model_matches_current_nvml_mode(platform_hardware):
    gpus = platform_hardware["gpus"]
    if not gpus:
        pytest.skip("No NVIDIA GPU was discovered")
    nvml = c.CDLL("nvml.dll")
    query = getattr(nvml, "nvmlDeviceGetDriverModel_v2", None)
    if query is None:
        query = getattr(nvml, "nvmlDeviceGetDriverModel", None)
    if query is None:
        assert all(gpu["driver_model"] is None for gpu in gpus)
        return
    query.argtypes = [c.c_void_p, c.POINTER(c.c_int), c.POINTER(c.c_int)]
    query.restype = c.c_int
    nvml.nvmlInit_v2.argtypes, nvml.nvmlInit_v2.restype = [], c.c_int
    nvml.nvmlShutdown.argtypes, nvml.nvmlShutdown.restype = [], c.c_int
    nvml.nvmlDeviceGetHandleByUUID.argtypes = [c.c_char_p, c.POINTER(c.c_void_p)]
    nvml.nvmlDeviceGetHandleByUUID.restype = c.c_int
    assert nvml.nvmlInit_v2() == 0
    try:
        for gpu in gpus:
            handle = c.c_void_p()
            assert nvml.nvmlDeviceGetHandleByUUID(gpu["uuid"].encode(), c.byref(handle)) == 0
            current, pending = c.c_int(-1), c.c_int(-1)
            status = query(handle, c.byref(current), c.byref(pending))
            expected = {0: "wddm", 1: "tcc", 2: "mcdm"}.get(current.value) if status == 0 else None
            assert gpu["driver_model"] == expected
    finally:
        assert nvml.nvmlShutdown() == 0
