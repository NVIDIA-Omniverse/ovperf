# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Network counters: a measured process's interface bytes, read from its host."""
from __future__ import annotations

import copy
import json
import signal
import subprocess
import sys
import time

import pytest

from ovperf.multinode.measurements import NetworkUnavailable, counter_delta

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux /proc network counters")

NODE = __import__("ovperf.multinode._coordination_node", fromlist=["_"]).__file__


def test_sampler_reads_a_process_namespace_until_stopped_or_exited(tmp_path):
    target = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    output = tmp_path / "network.jsonl"
    sampler = subprocess.Popen([sys.executable, NODE, "network", str(output), "--pid", str(target.pid), "--period", ".05"])
    try:
        deadline = time.monotonic() + 10
        while (not output.exists() or len(output.read_text().splitlines()) < 3) and time.monotonic() < deadline:
            time.sleep(.05)
        sampler.send_signal(signal.SIGTERM)
        assert sampler.wait(10) == 0
    finally:
        target.kill()
        target.wait()
    reads = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(reads) >= 3 and {r["pid"] for r in reads} == {target.pid}
    assert set(reads[0]["counters"]) == {"rx", "tx"}
    assert all(a["end_ns"] < b["start_ns"] for a, b in zip(reads, reads[1:]))
    counter_delta(reads[0], reads[-1])
    # A target that is gone ends the sampler without inventing reads.
    gone = tmp_path / "gone.jsonl"
    assert subprocess.run([sys.executable, NODE, "network", str(gone), "--pid", str(target.pid)], timeout=10).returncode == 0
    assert gone.read_text() == ""


@pytest.fixture
def observations():
    before = {"pid": 42, "pid_start_ticks": "7", "start_ns": 1_000_000_000, "end_ns": 1_000_000_100,
              "counters": {d: {"bytes": 1000, "packets": 10} for d in ("rx", "tx")}}
    after = copy.deepcopy(before)
    after.update(start_ns=3_000_000_000, end_ns=3_000_000_100)
    after["counters"]["rx"] = {"bytes": 400_001_000, "packets": 300_000}
    return before, after


def test_counter_delta_is_directional_and_keeps_bounds(observations):
    result = counter_delta(*observations)
    assert result["rates"]["rx"]["MB_per_s"] == 200
    assert result["rates"]["tx"]["B_per_s"] == 0
    assert result["boundary_uncertainty_s"] == 1e-7


@pytest.mark.parametrize("mutation", ["reset", "missing", "pid", "reused", "clock", "negative"])
def test_bad_counter_windows_are_unavailable(observations, mutation):
    before, after = observations
    if mutation == "reset":
        after["counters"]["tx"]["bytes"] = 0
    elif mutation == "missing":
        del after["counters"]["tx"]
    elif mutation == "pid":
        after["pid"] += 1
    elif mutation == "reused":
        after["pid_start_ticks"] = "8"
    elif mutation == "clock":
        after["start_ns"] = 1
    else:
        after["counters"]["rx"]["packets"] = -1
    with pytest.raises(NetworkUnavailable):
        counter_delta(before, after)
