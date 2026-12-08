# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The node's CPU: the capacity the collector's host can use and its usage against it.

In a Kubernetes pod with a CPU quota the machine's /proc/stat counts other
tenants and more CPUs than the pod may use; the node figure is the pod's
cgroup against its quota. The fake cgroup trees are covered by the native
cpu_capacity test; these check the live record and the affinity case, which
needs no privileges.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import pytest

import ovperf_collector

# The node CPU record and metric come from Linux's /proc and cgroups; the Windows backend has neither.
pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="node CPU is Linux-only")

NODE = "cpu.node.utilization_ratio"
PROBE = f"""
import json, sys, time
import ovperf_collector
hw = ovperf_collector.hardware_info()
ovperf_collector.init("probe", sample_hz=50.0, gpu=False, metrics={{"*": False, "{NODE}": True}})
assert ovperf_collector.start_collection() == ovperf_collector.OK
busy = time.time() + 0.5
while time.time() < busy:
    pass
out = {{"hardware": hw, "summary": ovperf_collector.summary()}}
ovperf_collector.shutdown()
sys.stdout.write(json.dumps(out))
"""


def _probe(prefix: list[str]) -> dict:
    result = subprocess.run([*prefix, sys.executable, "-c", PROBE], check=True, capture_output=True, text=True,
                            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    return json.loads(result.stdout)


def test_the_node_capacity_is_recorded_with_its_basis():
    node = ovperf_collector.hardware_info()["cpu"]["node"]
    assert node["capacity_basis"] in {"cgroup_cpu_max", "cgroup_cpuset", "sched_getaffinity", "logical_cores"}
    assert node["logical_cores"] >= 1
    assert 0 < node["capacity_cores"] <= node["logical_cores"]
    assert (node["cgroup"] is not None) == node["capacity_basis"].startswith("cgroup_")


def test_the_node_metric_is_opt_in():
    catalog = {entry["name"]: entry for entry in ovperf_collector.available_metrics()}
    assert catalog[NODE]["default_enabled"] is False and catalog[NODE]["unit"] == "ratio"


def test_an_affinity_limited_node_is_its_allowed_cpus():
    taskset = shutil.which("taskset")
    if taskset is None or len(os.sched_getaffinity(0)) < 2:
        pytest.skip("taskset unavailable or the host has a single core")
    if ovperf_collector.hardware_info()["cpu"]["node"]["capacity_basis"].startswith("cgroup_"):
        pytest.skip("this host's cgroup limits the node; the affinity mask does not")
    out = _probe([taskset, "-c", "0"])
    node = out["hardware"]["cpu"]["node"]
    assert node["capacity_basis"] == "sched_getaffinity" and node["capacity_cores"] == 1
    # The busy loop fills the one allowed CPU: order 1, not order 1/logical.
    assert out["summary"][NODE]["max"] > 0.5, out["summary"][NODE]
