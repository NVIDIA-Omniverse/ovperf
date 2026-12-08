# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The hardware and capability record.

Fields here are asserted as present rather than as equal to a value: the point
of the record is that a run three months from now can be interpreted, and a
missing key is what breaks that.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import pytest

import ovperf_collector


def test_callable_before_init(hardware):
    ovperf_collector.shutdown()
    assert ovperf_collector.hardware_info()["os"]["kernel"]


def test_os_distribution_present(hardware):
    os_block = hardware["os"]
    assert os_block["kernel"]
    assert os_block["arch"]
    assert os_block["hostname"]
    # /etc/os-release: the distribution, not just the kernel. A kernel version
    # alone does not identify the userspace a run happened on.
    assert os_block["id"]
    assert os_block["pretty_name"]
    assert os_block["version_id"]


def test_available_memory_present(hardware):
    memory = hardware["memory"]
    assert memory["total_bytes"] > 0
    # MemAvailable, not MemFree: the kernel's estimate of what a new allocation
    # can get. MemFree ignores reclaimable page cache and reads far too low.
    assert memory["available_bytes"] is not None
    assert 0 < memory["available_bytes"] <= memory["total_bytes"]


def test_effective_memory_accounts_for_the_cgroup_limit(hardware):
    memory = hardware["memory"]
    container = hardware["container"]
    limit = container["memory_max_bytes"]
    # /proc/meminfo is not namespaced, so total_bytes reports the host even
    # inside a limited container. The effective pair is what a consumer should
    # size against.
    assert memory["effective_limit_bytes"] > 0
    assert 0 <= memory["effective_available_bytes"] <= memory["effective_limit_bytes"]
    if limit is None:
        assert memory["effective_limit_bytes"] == memory["total_bytes"]
    else:
        assert memory["effective_limit_bytes"] == limit


def test_cpu_block(hardware):
    cpu = hardware["cpu"]
    assert cpu["logical_cores"] >= 1
    assert cpu["physical_cores"] <= cpu["logical_cores"]


def test_cpu_allowance_block(hardware):
    cpu = hardware["cpu"]
    if sys.platform == "win32" and hardware["capability"]["process_cpu_allowance_source"] is None:
        # Multiple processor groups have no proven allowance in this backend.
        assert cpu["affinity_cores"] is None
        assert cpu["effective_cores"] is None
    else:
        assert cpu["affinity_cores"] >= 1
        # The denominator every utilisation ratio in the run was divided by.
        assert cpu["effective_cores"] > 0


def test_container_block_present(hardware):
    container = hardware["container"]
    if sys.platform == "win32":
        assert container["in_container"] is None  # Container detection is not probed.
        assert container["cgroup_version"] == 0
        assert hardware["capability"]["job_object_limits"] is False
    else:
        assert isinstance(container["in_container"], bool)
    assert isinstance(container["cgroup_v2"], bool)
    # 2, 1 (legacy hierarchies, read through the v1 fallback) or 0 (neither
    # mounted). cgroup_v2 stays for readers that already key on it.
    assert container["cgroup_version"] in (0, 1, 2)
    assert container["cgroup_v2"] == (container["cgroup_version"] == 2)
    # Limits are read, not merely detected. None means "the kernel says
    # unlimited", which is a different fact from zero and must not collapse
    # into it.
    for field in ("cpu_max_cores", "memory_max_bytes", "memory_high_bytes"):
        assert field in container
        if sys.platform == "win32":
            assert container[field] is None
        else:
            assert container[field] is None or container[field] > 0


def test_cgroup_limits_are_read_not_guessed(hardware):
    if not hardware["container"]["cgroup_v2"]:
        pytest.skip("cgroup v2 is not available on this host")
    current = hardware["container"]["memory_current_bytes"]
    assert current is None or current > 0


def test_capability_block(hardware):
    cap = hardware["capability"]
    for field in (
        "nvml",
        "gpm",
        "gpu_utilization_source",
        "cpu_frequency",
        "cpu_frequency_source",
        "process_io",
        "cgroup_limits",
        "nvtx",
    ):
        assert field in cap
    assert cap["gpu_utilization_source"] in (
        ("ioreport", "none") if sys.platform == "darwin" else ("gpm", "utilization_rates", "none"))
    assert cap["gpu_discovery"] in ("ready", "empty", "partial", "failed", "disabled")
    assert "gpu_discovery_error" in cap


def test_cpu_frequency_capability_source(hardware):
    cap = hardware["capability"]
    # cpufreq is the live governor value; a VM without it falls back to the
    # "cpu MHz" lines of /proc/cpuinfo, which there may be the nominal clock.
    # macOS reads performance-state residency through IOReport. Either way the
    # reader is told which one the frequency series came from.
    sources = {
        "win32": ("processor_power_information", "none"),
        "darwin": ("ioreport", "none"),
    }.get(sys.platform, ("cpufreq", "cpuinfo", "none"))
    assert cap["cpu_frequency_source"] in sources
    assert cap["cpu_frequency"] == (cap["cpu_frequency_source"] != "none")


def test_cgroup_capability_matches_container(hardware):
    cap = hardware["capability"]
    assert cap["cgroup_limits"] == (hardware["container"]["cgroup_version"] != 0)


def test_disabled_gpu_inventory_does_not_start_collection():
    ovperf_collector.shutdown()
    assert ovperf_collector.init("cpu-only", gpu=False, metrics={"*": False}) == ovperf_collector.OK
    try:
        hardware = ovperf_collector.hardware_info()
        cap = hardware["capability"]
        assert cap["gpu_discovery"] == "disabled"
        assert hardware["gpus"] == []
        assert not ovperf_collector.is_collecting()
    finally:
        ovperf_collector.shutdown()


@pytest.mark.parametrize("forced", ["cpuinfo", "none"] + {
    "win32": ["processor_power_information"], "darwin": ["ioreport"]}.get(sys.platform, []))
def test_cpu_frequency_source_can_be_pinned(monkeypatch, forced):
    """OVPC_CPU_FREQ_SOURCE drives the /proc/cpuinfo path on a box that has
    cpufreq, which is the only way that code runs outside a VM; `none` is the
    "neither source" host, which must simply leave the series out."""
    ovperf_collector.shutdown()
    monkeypatch.setenv("OVPC_CPU_FREQ_SOURCE", forced)
    assert ovperf_collector.init("pytest", sample_hz=50.0) == ovperf_collector.OK
    try:
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        time.sleep(0.3)
        cap = ovperf_collector.hardware_info()["capability"]
        summary = ovperf_collector.summary()
        present = summary.get("cpu.frequency_mhz.mean", {}).get("n", 0) > 0
        if forced == "none" or (sys.platform == "win32" and forced == "cpuinfo"):
            assert cap["cpu_frequency_source"] == "none"
            assert cap["cpu_frequency"] is False
            assert not present
        else:
            # x86 always prints "cpu MHz"; an ARM /proc/cpuinfo never does,
            # and there the honest answer is still "none".
            assert cap["cpu_frequency_source"] in (forced, "none")
            assert present == (cap["cpu_frequency_source"] == forced)
            if present:
                mean = summary["cpu.frequency_mhz.mean"]
                assert 100.0 < mean["min"] <= mean["max"] < 10000.0, mean
    finally:
        ovperf_collector.shutdown()


def test_cpu_frequency_series_matches_the_capability(collector, hardware):
    """On any Linux box with /proc/cpuinfo the clock series is present now;
    only a kernel that publishes neither source leaves it out."""
    time.sleep(0.3)  # the 1 Hz sweep also runs when collection starts
    summary = collector.summary()
    present = "cpu.frequency_mhz.mean" in summary and summary["cpu.frequency_mhz.mean"]["n"] > 0
    assert present == hardware["capability"]["cpu_frequency"]
    if present:
        mean = summary["cpu.frequency_mhz.mean"]
        assert 100.0 < mean["min"] <= mean["max"] < 10000.0, mean


def test_effective_cores_follows_affinity(hardware):
    if sys.platform == "win32":
        import ctypes as c
        from ctypes import wintypes

        kernel = c.WinDLL("kernel32", use_last_error=True)
        kernel.GetActiveProcessorGroupCount.argtypes = []
        kernel.GetActiveProcessorGroupCount.restype = c.c_ushort
        if kernel.GetActiveProcessorGroupCount() != 1:
            assert hardware["cpu"]["effective_cores"] is None
            return
        kernel.GetCurrentProcess.argtypes = []
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, c.POINTER(c.c_size_t), c.POINTER(c.c_size_t)]
        kernel.GetProcessAffinityMask.restype = wintypes.BOOL
        process, system = c.c_size_t(), c.c_size_t()
        assert kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), c.byref(process), c.byref(system))
        assert hardware["cpu"]["affinity_cores"] == process.value.bit_count()
        assert hardware["cpu"]["effective_cores"] == process.value.bit_count()
        return
    if sys.platform == "darwin":
        # No affinity mask can narrow a macOS process: every online CPU.
        online = os.sysconf("SC_NPROCESSORS_ONLN")
        assert hardware["cpu"]["affinity_cores"] == online
        assert hardware["cpu"]["effective_cores"] == online
        assert hardware["capability"]["process_cpu_allowance_source"] == "online_cpu_count"
        return
    # sched_getaffinity is the limit taskset imposes, and the collector must
    # divide by it rather than by the machine's core count.
    assert hardware["cpu"]["effective_cores"] <= max(
        hardware["cpu"]["logical_cores"], len(os.sched_getaffinity(0))
    )


def test_software_versions(hardware):
    assert hardware["software"]["ovperf_collector"] == ovperf_collector.__version__


def test_provenance_omits_unset_ci_fields(monkeypatch):
    """A laptop run must not carry empty CI scaffolding.

    Absent means absent: a null machine_kind in a metrics store is worse than no
    key, because it looks like a machine that was identified as nothing.
    """
    for var in (
        "OVPC_PLATFORM_TYPE",
        "OMNIPERF_PLATFORM_TYPE",
        "PLATFORM_TYPE",
        "MACHINE_KIND",
        "MACHINE_OS",
        "MACHINE_DRIVER",
        "CI_JOB_ID",
        "CI_PIPELINE_ID",
        "CI_PROJECT_PATH",
        "CI_JOB_NAME",
        "CI_COMMIT_SHA",
        "CI_COMMIT_REF_NAME",
        "CI_RUNNER_DESCRIPTION",
        "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES",
    ):
        monkeypatch.delenv(var, raising=False)

    prov = ovperf_collector.hardware_info()["provenance"]
    assert set(prov) == {"gpu_count"}


def test_provenance_captures_the_machine_and_job(monkeypatch):
    """These fields identify the machine and the job a run came from.

    They cannot be probed from the hardware -- they are only knowable from
    what the job's environment declares.
    """
    monkeypatch.setenv("OVPC_PLATFORM_TYPE", "EXAMPLE_PLATFORM_A")
    monkeypatch.setenv("MACHINE_KIND", "EXAMPLE_MACHINE_KIND_A")
    monkeypatch.setenv("MACHINE_OS", "example-os-1")
    monkeypatch.setenv("CI_JOB_ID", "12345")

    prov = ovperf_collector.hardware_info()["provenance"]
    assert prov["platform_type"] == "EXAMPLE_PLATFORM_A"
    assert prov["machine_kind"] == "EXAMPLE_MACHINE_KIND_A"
    assert prov["machine_os"] == "example-os-1"
    assert prov["ci_job_id"] == "12345"


@pytest.mark.parametrize("names, expected", [
    ({"PLATFORM_TYPE": "EXAMPLE_PLATFORM_B"}, "EXAMPLE_PLATFORM_B"),
    ({"OMNIPERF_PLATFORM_TYPE": "EXAMPLE_PLATFORM_C", "PLATFORM_TYPE": "EXAMPLE_PLATFORM_B"}, "EXAMPLE_PLATFORM_C"),
    ({"OVPC_PLATFORM_TYPE": "EXAMPLE_PLATFORM_A", "OMNIPERF_PLATFORM_TYPE": "EXAMPLE_PLATFORM_C"}, "EXAMPLE_PLATFORM_A"),
    pytest.param({"OVPC_PLATFORM_TYPE": "", "PLATFORM_TYPE": "EXAMPLE_PLATFORM_B"}, None,
                 marks=pytest.mark.skipif(sys.platform == "win32", reason=(
                     "Windows removes an environment variable set to an empty string, "
                     "so an empty value counts as unset there"))),
])
def test_provenance_reads_older_platform_type_spellings(monkeypatch, names, expected):
    """OVPC_PLATFORM_TYPE is the setting; the older spellings still work.

    The first name that is set decides, so a job that sets an older spelling
    keeps its field, and setting the new name to empty records none (except
    on Windows, where an empty value is unset).
    """
    for var in ("OVPC_PLATFORM_TYPE", "OMNIPERF_PLATFORM_TYPE", "PLATFORM_TYPE"):
        monkeypatch.delenv(var, raising=False)
    for var, value in names.items():
        monkeypatch.setenv(var, value)

    assert ovperf_collector.hardware_info()["provenance"].get("platform_type") == expected


def test_gpu_count_matches_the_gpu_array():
    hw = ovperf_collector.hardware_info()
    assert hw["provenance"]["gpu_count"] == len(hw["gpus"])


def test_benchmark_settings_default(monkeypatch):
    monkeypatch.delenv("OVPC_BENCHMARK_DETAILS", raising=False)
    hardware = ovperf_collector.hardware_info()
    if sys.platform != "linux":
        assert "benchmark_settings" not in hardware
        return
    settings = hardware["benchmark_settings"]
    assert set(settings) == {"cpufreq_governors", "idle_governor", "clocksource"}
    clock = Path("/sys/devices/system/clocksource/clocksource0/current_clocksource")
    try:
        expected = clock.read_text().strip()
    except OSError:
        expected = None
    assert settings["clocksource"] == expected


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process affinity")
def test_benchmark_settings_follow_recording_boundaries(tmp_path, monkeypatch):
    original = os.sched_getaffinity(0)
    if len(original) < 2:
        pytest.skip("two allowed CPUs are needed to change the placement")
    first, second = sorted(original)[:2]
    monkeypatch.setenv("OVPC_BENCHMARK_DETAILS", "1")
    assert ovperf_collector.init("settings", gpu=False) == ovperf_collector.OK
    try:
        os.sched_setaffinity(0, {first})
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        before = ovperf_collector.run()["hardware"]["benchmark_settings"]
        assert before["numa"]["cpus_allowed"] == str(first)
        assert before["gpu_irq_effective_cpus"] == {}
        assert "changed_at_stop" not in before
        if before["cpufreq_governors"] is not None:
            assert list(before["cpufreq_governors"].values()) == [str(first)]
        os.sched_setaffinity(0, {second})
        assert ovperf_collector.stop_collection() == ovperf_collector.OK
        os.sched_setaffinity(0, original)
        path = tmp_path / "run.json"
        assert ovperf_collector.export(path) == ovperf_collector.OK
        result = json.loads(path.read_text())["hardware"]["benchmark_settings"]
        changed = result.pop("changed_at_stop")
        assert result == before
        assert changed["numa"]["cpus_allowed"] == str(second)
        assert all(value != before[key] for key, value in changed.items())
        monkeypatch.delenv("OVPC_BENCHMARK_DETAILS")
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        assert "numa" not in ovperf_collector.run()["hardware"]["benchmark_settings"]
        assert ovperf_collector.stop_collection() == ovperf_collector.OK
    finally:
        os.sched_setaffinity(0, original)
        ovperf_collector.shutdown()
