# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Smallest useful integration: start, measure, write the run out.

Run:  python examples/01_minimal.py
"""

import time

import ovperf_collector

ovperf_collector.init("my-service")
ovperf_collector.start_collection()

# A scope is a wall-clock span. It becomes scope.<name>.duration_ms, and an
# NVTX range if the process happens to be under a profiler.
with ovperf_collector.scope("load_stage"):
    time.sleep(0.2)

objects = ovperf_collector.metric("scene.object_count", "count")

for _ in range(120):
    time.sleep(1 / 60)
    ovperf_collector.record(objects, 1500)
    # An OV library has no frame of its own, so the application declares one.
    # The collector derives rate.render.interval_ms and its percentiles.
    ovperf_collector.frame_tick("render")

for name, stats in sorted(ovperf_collector.summary().items()):
    print(f"{name:<44} n={stats['n']:<5} mean={stats['mean']:.4g} {stats['unit']}")

ovperf_collector.export("run.json")
ovperf_collector.shutdown()
