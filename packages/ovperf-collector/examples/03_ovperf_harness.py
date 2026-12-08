# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How a pytest-based benchmark harness adopts this.

The harness owns the collector for the whole process; each test is a session.
A session bounds a window of the same continuous series, so one sampler thread
serves every test and the per-test summary is a slice rather than a new run.

    pytest examples/03_ovperf_harness.py
"""

import json
import os
import time

import pytest

import ovperf_collector


@pytest.fixture(scope="session", autouse=True)
def collector():
    """One collector per process, not per test.

    Starting it per test would restart the sampler between tests and lose the
    idle baseline each one is measured against.
    """
    ovperf_collector.init("ovperf", sample_hz=10.0)
    ovperf_collector.start_collection()
    yield
    # Provenance names the machine and the CI job; without it a row in a
    # metrics store cannot be attributed to hardware.
    hw = ovperf_collector.hardware_info()
    print(json.dumps(hw["provenance"], indent=1))
    ovperf_collector.export(os.environ.get("OVPC_OUT", "ovperf-metrics.json"))
    ovperf_collector.shutdown()


@pytest.fixture
def session(request):
    """Bound one test's window inside the shared series."""
    sid = ovperf_collector.session_begin(request.node.name)
    yield sid
    ovperf_collector.session_end(sid)
    for name, stats in sorted(ovperf_collector.summary(sid).items()):
        if name.startswith(("scope.", "rate.")):
            print(f"  {name:<40} p95={stats['p95']:.3f} {stats['unit']}")


def test_scene_load(session):
    with ovperf_collector.scope("open_stage"):
        time.sleep(0.05)
    with ovperf_collector.scope("first_frame"):
        time.sleep(0.03)

    s = ovperf_collector.summary(session)
    assert s["scope.open_stage.duration_ms"]["max"] > 40


def test_steady_state(session):
    steps = ovperf_collector.metric("sim.step_count", "count")
    for i in range(60):
        with ovperf_collector.scope("step"):
            time.sleep(0.005)
        ovperf_collector.record(steps, i + 1)
        ovperf_collector.frame_tick("sim")

    s = ovperf_collector.summary(session)
    # The tail is the number a regression gate should key on: a mean hides the
    # stall that a p95 makes obvious.
    assert s["scope.step.duration_ms"]["p95"] < 100
    assert s["rate.sim.interval_ms"]["n"] == 59
