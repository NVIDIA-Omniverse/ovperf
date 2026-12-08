# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded retention for a capture that does not end soon.

A hundred-hour profile at 10 Hz is 3.6 M samples per metric, which is why
`max_samples` exists. The contract it has to keep is narrow: memory stops
growing, the series still spans the whole run rather than its first hours, and
the headline statistics stay exact even though samples were dropped.
"""

from __future__ import annotations

import os
import sys

import ovperf_collector

if sys.platform == "win32":
    import ctypes as c
    from ctypes import wintypes

    class ProcessMemoryCounters(c.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", c.c_size_t), ("WorkingSetSize", c.c_size_t),
            ("QuotaPeakPagedPoolUsage", c.c_size_t), ("QuotaPagedPoolUsage", c.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", c.c_size_t), ("QuotaNonPagedPoolUsage", c.c_size_t),
            ("PagefileUsage", c.c_size_t), ("PeakPagefileUsage", c.c_size_t),
        ]

    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.argtypes = []
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = c.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, c.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
elif sys.platform == "darwin":
    import ctypes as c

    libsystem = c.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    libsystem.proc_pid_rusage.argtypes = [c.c_int, c.c_int, c.c_void_p]
    libsystem.proc_pid_rusage.restype = c.c_int


def rss() -> int:
    if sys.platform == "win32":
        memory = ProcessMemoryCounters()
        memory.cb = c.sizeof(memory)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), c.byref(memory), c.sizeof(memory)):
            raise c.WinError(c.get_last_error())
        return memory.WorkingSetSize
    if sys.platform == "darwin":
        # struct rusage_info_v0 (RUSAGE_INFO_V0 = 0): a 16-byte UUID, then
        # 64-bit counters; ri_resident_size sits at byte offset 64.
        usage = (c.c_uint64 * 12)()
        if libsystem.proc_pid_rusage(os.getpid(), 0, usage) != 0:
            raise OSError(c.get_errno(), "proc_pid_rusage failed")
        return usage[8]
    with open("/proc/self/statm") as stream:
        return int(stream.read().split()[1]) * os.sysconf("SC_PAGESIZE")


def series(name: str) -> dict:
    return next(s for s in ovperf_collector.run()["series"] if s["name"] == name)


def test_unbounded_is_the_default(collector):
    c = collector.counter("ret.default", "count")
    for i in range(2000):
        c.set(float(i))
    s = series("ret.default")
    assert s["stride"] == 1
    assert len(s["t"]) == s["seen"] == 2000


def test_cap_bounds_memory_and_keeps_the_whole_span():
    ovperf_collector.shutdown()
    assert ovperf_collector.init("retention", sample_hz=1.0, gpu=False, max_samples=20_000) == ovperf_collector.OK
    try:
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        c = ovperf_collector.counter("ret.long", "count")
        base = rss()
        for i in range(1_000_000):
            c.set(float(i))
        grew = rss() - base

        s = series("ret.long")
        assert s["seen"] == 1_000_000
        # Retention is capped, not merely slowed.
        assert len(s["t"]) <= 40_000, len(s["t"])
        assert s["stride"] > 1
        # 1M samples unbounded is ~16 MB of payload; the cap must be far under.
        assert grew < 6_000_000, grew
        # The series still covers the run instead of stopping early: the last
        # retained value is near the end, not near the beginning.
        assert s["v"][-1] > 900_000
    finally:
        ovperf_collector.shutdown()


def test_dropped_samples_do_not_corrupt_the_headline_stats():
    """min/max/mean are accumulated on every sample, so a spike that lands
    between two retained samples still shows up in the summary."""
    ovperf_collector.shutdown()
    assert ovperf_collector.init("retention", sample_hz=1.0, gpu=False, max_samples=1000) == ovperf_collector.OK
    try:
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        c = ovperf_collector.counter("ret.spike", "count")
        for i in range(200_000):
            c.set(999.0 if i == 123_457 else 7.0)

        s = series("ret.spike")
        assert max(s["v"]) == 7.0, "the spike should not have been retained"
        assert ovperf_collector.summary()["ret.spike"]["max"] == 999.0
        assert ovperf_collector.summary()["ret.spike"]["min"] == 7.0
    finally:
        ovperf_collector.shutdown()
