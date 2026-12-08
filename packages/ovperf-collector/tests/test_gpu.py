# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU collection.

Skipped wholesale when the host has no NVIDIA driver, because the library is
required to run unchanged on a CPU-only runner and there is nothing to assert
about NVML there.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time

import ovperf_collector
import pytest

_HW = ovperf_collector.hardware_info()
_HAS_NVML = _HW["capability"]["nvml"] and _HW["gpus"]

pytestmark = pytest.mark.skipif(not _HAS_NVML, reason="no NVIDIA driver on this host")


@pytest.fixture(scope="module")
def nvml_memory(tmp_path_factory):
    """Check device memory independently; unified-memory GPUs may not expose it."""
    package = Path(__file__).resolve().parents[1]
    build = tmp_path_factory.mktemp("nvml-memory")
    compiler = shutil.which(os.environ.get("CC", "cc")) or shutil.which("clang")
    assert compiler, "GPU contract tests require a C compiler for the official-header probe"
    resolver = runpy.run_path(str(package / "tools/nvml_header.py"))
    header = resolver["include_dir"](build)
    executable = build / ("nvml-memory.exe" if sys.platform == "win32" else "nvml-memory")
    command = [compiler, "-std=c11", "-I", str(header),
               str(package / "c/tests/nvml_memory_probe.c"), "-o", str(executable)]
    if sys.platform != "win32":
        command.append("-ldl")
    subprocess.run(command, check=True, capture_output=True)
    result = {}
    for gpu in _HW["gpus"]:
        output = subprocess.check_output([str(executable), gpu["uuid"]], text=True)
        status, total = map(int, output.split())
        assert status in (0, 3), (gpu["uuid"], status)  # SUCCESS or NOT_SUPPORTED only.
        result[gpu["uuid"]] = (status, total if status == 0 else 0)
    return result


def _assert_memory_series(gpu, series, nvml_memory):
    for suffix in ("used_bytes", "reserved_bytes"):
        name = f"gpu.{gpu['index']}.memory.{suffix}"
        if nvml_memory[gpu["uuid"]][0] == 0:
            sample = series[name]
            assert (sample["n"] if "n" in sample else len(sample["v"])) > 0
        else:
            assert name not in series


@pytest.mark.gpu
def test_devices_are_described(hardware, nvml_memory):
    for gpu in hardware["gpus"]:
        assert gpu["name"]
        # Index labels retain physical PCI/UUID metadata because enumeration
        # order is not guaranteed stable across reboots.
        assert gpu["pci_bus_id"]
        assert gpu["uuid"]
        status, total = nvml_memory[gpu["uuid"]]
        assert gpu["total_memory_bytes"] == total
        assert total > 0 if status == 0 else total == 0
        assert gpu["compute_capability"]


@pytest.mark.gpu
def test_utilisation_source_matches_the_reported_capabilities(hardware):
    for gpu in hardware["gpus"]:
        # Missing queries are accepted only with an explicit driver capability
        # result. Permission errors or a broken collector must still fail.
        assert gpu["nvml_utilization_status"] in (0, 3), gpu
        if gpu["gpm_supported"]:
            assert gpu["utilization_source"] == "gpm"
        elif gpu["nvml_utilization_status"] == 0:
            assert gpu["utilization_source"] == "utilization_rates"
        else:
            assert gpu["utilization_source"] == "none"
        if gpu["nvml_utilization_status"] == 3:
            assert gpu["nvml_utilization_error"] == "Not Supported"


@pytest.mark.gpu
@pytest.mark.parametrize("collector", [{'metrics': {'gpu.nvml*': True}}], indirect=True)
def test_utilisation_and_memory_series_exist(collector, hardware, nvml_memory):
    time.sleep(0.4)
    summary = collector.summary()
    for gpu in hardware["gpus"]:
        index = gpu["index"]
        if gpu["utilization_source"] != "none":
            assert summary[f"gpu.{index}.utilization_ratio"]["n"] > 0
        else:
            assert f"gpu.{index}.utilization_ratio" not in summary
        _assert_memory_series(gpu, summary, nvml_memory)
        assert gpu["nvml_utilization_status"] in (0, 3), gpu
        for suffix in ("nvml_utilization_ratio", "nvml_memory_utilization_ratio"):
            name = f"gpu.{index}.{suffix}"
            if gpu["nvml_utilization_status"] == 0:
                assert summary[name]["n"] > 0
            else:
                assert name not in summary


@pytest.mark.gpu
def test_utilisation_is_a_ratio(collector, hardware):
    time.sleep(0.4)
    summary = collector.summary()
    for gpu in hardware["gpus"]:
        name = f"gpu.{gpu['index']}.utilization_ratio"
        if gpu["utilization_source"] == "none":
            assert gpu["nvml_utilization_status"] == 3
            assert name not in summary
        else:
            s = summary[name]
            assert 0.0 <= s["min"] <= s["max"] <= 1.0


@pytest.mark.gpu
def test_every_device_gets_its_own_series(collector, hardware, nvml_memory):
    # Multi-GPU: one series per inventory index, no aggregation that would hide a device.
    time.sleep(0.4)
    summary = collector.summary()
    indices = {gpu["index"] for gpu in hardware["gpus"]}
    assert len(indices) == len(hardware["gpus"])
    for gpu in hardware["gpus"]:
        _assert_memory_series(gpu, summary, nvml_memory)
        if gpu["utilization_source"] != "none":
            assert summary[f"gpu.{gpu['index']}.utilization_ratio"]["n"] > 0


@pytest.mark.gpu
@pytest.mark.parametrize("collector", [{'metrics': {'gpu.sm_occupancy_ratio': True}, 'gpm': True}], indirect=True)
def test_gpm_metrics_only_when_gpm_is_the_source(collector, hardware):
    time.sleep(0.5)
    names = set(collector.summary())
    for gpu in hardware["gpus"]:
        index = gpu["index"]
        has_occupancy = f"gpu.{index}.sm_occupancy_ratio" in names
        assert has_occupancy == (gpu["utilization_source"] == "gpm")


@pytest.mark.gpu
def test_mig_instances_are_listed_when_enabled(hardware):
    for gpu in hardware["gpus"]:
        if gpu["mig_mode"] == 1:
            assert gpu["mig_instances"], "MIG is on but no instances were enumerated"
        else:
            assert gpu["mig_instances"] == []


@pytest.mark.gpu
def test_rates_only_raw_and_explicit_legacy_series_agree(nvml_memory):
    ovperf_collector.shutdown()
    assert ovperf_collector.init("rates-only", gpm=False, metrics={"gpu.nvml*": True}) == ovperf_collector.OK
    try:
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        time.sleep(0.5)
        doc = ovperf_collector.run()
        series = {s["name"]: s for s in doc["series"]}
        for gpu in doc["hardware"]["gpus"]:
            prefix = f"gpu.{gpu['index']}."
            _assert_memory_series(gpu, series, nvml_memory)
            assert gpu["nvml_utilization_status"] in (0, 3), gpu
            for raw, explicit in (("utilization_ratio", "nvml_utilization_ratio"),
                                  ("memory_utilization_ratio", "nvml_memory_utilization_ratio")):
                if gpu["nvml_utilization_status"] == 3:
                    assert gpu["nvml_utilization_error"] == "Not Supported"
                    assert prefix + raw not in series
                    assert prefix + explicit not in series
                else:
                    assert series[prefix + raw]["t"] == series[prefix + explicit]["t"]
                    assert series[prefix + raw]["v"] == series[prefix + explicit]["v"]
    finally:
        ovperf_collector.shutdown()


@pytest.mark.gpu
def test_cuda_visibility_does_not_remap_nvml_device_identity(hardware):
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(
        str(gpu["index"]) for gpu in reversed(hardware["gpus"]))
    output = subprocess.check_output(
        [sys.executable, "-c", "import json, ovperf_collector as pc; print(json.dumps(pc.hardware_info()))"],
        env=environment, text=True, timeout=30,
    )
    remapped = json.loads(output)
    def identity(devices):
        return {(g["index"], g["pci_bus_id"], g["uuid"]) for g in devices}

    assert identity(remapped["gpus"]) == identity(hardware["gpus"])


@pytest.mark.gpu
@pytest.mark.parametrize("collector", [{'metrics': {'gpu.nvml*': True, 'gpu.sm_occupancy_ratio': True}, 'gpm': True}], indirect=True)
def test_shared_nested_sessions_keep_each_devices_independent_sources(collector, hardware, nvml_memory):
    with collector.session("outer-gpu") as outer, collector.session("inner-gpu") as inner:
        time.sleep(0.5)
    for session in (outer, inner):
        summary = collector.summary(session.id)
        for gpu in hardware["gpus"]:
            prefix = f"gpu.{gpu['index']}."
            _assert_memory_series(gpu, summary, nvml_memory)
            if gpu["gpm_supported"]:
                assert summary[prefix + "sm_occupancy_ratio"]["n"] > 0
            assert gpu["nvml_utilization_status"] in (0, 3), gpu
            if gpu["nvml_utilization_status"] == 3:
                assert prefix + "nvml_utilization_ratio" not in summary
            else:
                assert summary[prefix + "nvml_utilization_ratio"]["n"] > 0
