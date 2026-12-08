# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Container behaviour.

Two things have to hold inside a container: the cgroup limits must be read
rather than merely detected, and a utilisation ratio must be taken against the
process's own allowance. Dividing process CPU seconds by the host's total --
which is what /proc/stat gives you -- reports a value wrong by the ratio of
host cores to quota, and wrong with no error to notice.

The affinity case is exercised everywhere because taskset needs no privileges;
the cgroup quota case asserts only where a quota actually exists, such as in a
container started with a CPU limit.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import pytest

import ovperf_collector

PROBE = """
import json, sys, time
import ovperf_collector
hw = ovperf_collector.hardware_info()
ovperf_collector.init("probe", sample_hz=50.0)
assert ovperf_collector.start_collection() == ovperf_collector.OK
busy = time.time() + 0.4
while time.time() < busy:
    pass
time.sleep(0.1)
out = {"hardware": hw, "summary": ovperf_collector.summary()}
ovperf_collector.shutdown()
sys.stdout.write(json.dumps(out))
"""


def _run_probe(prefix: list[str]) -> dict:
    result = subprocess.run(
        [*prefix, sys.executable, "-c", PROBE],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    return json.loads(result.stdout)


def test_effective_cores_follows_the_affinity_mask():
    taskset = shutil.which("taskset")
    if taskset is None or not hasattr(os, "sched_getaffinity") or len(os.sched_getaffinity(0)) < 2:
        pytest.skip("taskset unavailable or the host has a single core")
    out = _run_probe([taskset, "-c", str(min(os.sched_getaffinity(0)))])
    cpu = out["hardware"]["cpu"]
    # A tighter fractional cgroup quota still limits a one-core affinity mask.
    assert cpu["affinity_cores"] == 1
    quota = out["hardware"]["container"]["cpu_max_cores"]
    assert cpu["effective_cores"] == pytest.approx(min(1.0, quota) if quota is not None else 1.0)
    # A busy loop pinned to one core spends its allowance on that core, so the
    # ratio is order 1. The assertions above are the actual claim and they are
    # exact; what follows corroborates that the ratio really used that
    # denominator.
    logical = out["hardware"]["cpu"]["logical_cores"]
    ratio = out["summary"]["cpu.process.utilization_ratio"]["max"]
    # The loop ran and the answer is order 1, not order 1/logical.
    assert ratio > 0.2, ratio
    # Against a host-core denominator the same run would read 1/logical: 0.03
    # with 32 cores, 0.016 with 64. Separating that from the
    # order-1 answer needs the two to be far apart, and with two cores
    # they are 0.5 and 1.0, which is inside the noise of a contended shared
    # core plus the 10 ms USER_HZ quantisation. So this half runs only where it
    # can actually discriminate.
    if logical >= 4:
        assert ratio > 4.0 / logical, (ratio, logical)


def test_cgroup_limits_are_read_when_present():
    hw = ovperf_collector.hardware_info()
    container = hw["container"]
    if not container["cgroup_v2"]:
        pytest.skip("no cgroup v2 on this host")
    # None is a legitimate answer meaning "unlimited"; a wrong type is not.
    for field in ("cpu_max_cores", "memory_max_bytes", "memory_high_bytes"):
        assert container[field] is None or isinstance(container[field], (int, float))
    assert isinstance(container["cgroup_path"], str)


def test_quota_becomes_the_denominator():
    hw = ovperf_collector.hardware_info()
    quota = hw["container"]["cpu_max_cores"]
    if quota is None:
        pytest.skip("no cgroup cpu quota on this runner")
    # This is the case a container with a CPU limit covers. The quota binds
    # only where it is tighter than the affinity mask, because both are real.
    expected = min(quota, hw["cpu"]["affinity_cores"])
    assert hw["cpu"]["effective_cores"] == pytest.approx(expected)


def test_the_tighter_of_quota_and_affinity_wins():
    taskset = shutil.which("taskset")
    hw = ovperf_collector.hardware_info()
    quota = hw["container"]["cpu_max_cores"]
    if taskset is None or not hasattr(os, "sched_getaffinity") or quota is None or quota < 2:
        pytest.skip("needs taskset and a cgroup quota of at least two cores")
    # A two core quota plus a one core pin allows one core, not two. Taking the
    # quota unconditionally would halve every utilisation ratio in the run.
    out = _run_probe([taskset, "-c", str(min(os.sched_getaffinity(0)))])
    assert out["hardware"]["cpu"]["effective_cores"] == 1.0


def test_container_detection_is_consistent():
    container = ovperf_collector.hardware_info()["container"]
    if container["in_container"]:
        assert container["runtime"]
    # A runtime name without the flag would mean detection half-fired.
    assert not (container["runtime"] and not container["in_container"])
