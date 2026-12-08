# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nsight Systems integration.

The code is identical whether or not a profiler is attached. Without one the
NVTX calls take the inert path and only the time series is produced; under nsys
the same scopes and counters appear on the timeline.

    python examples/02_nvtx.py                       # time series only
    nsys profile -t nvtx,cuda -o run \\
        python examples/02_nvtx.py                   # + timeline
    nsys stats --report nvtx_sum run.nsys-rep
"""

import time

import ovperf_collector

ovperf_collector.init("renderer")
ovperf_collector.start_collection()
print("NVTX enabled:", bool(ovperf_collector.nvtx_enabled()))

# A domain groups this component's ranges so they filter on their own row in
# the Nsight UI instead of being mixed with every other library's. Its colour
# is the default for every event in it, so the component reads as one colour
# on the timeline without repeating it at each call site.
dom = ovperf_collector.domain("renderer", color="teal")

triangles = ovperf_collector.metric("renderer.triangle_count", "count")

# A Counter writes the time series and plots a point on the Nsight timeline
# from the same call, so the value is readable at the instant it changed.
# A counter takes a domain but no colour: NVTX carries none for a counter, so
# Nsight owns the track colour.
objects = ovperf_collector.counter("scene.object_count", "count", domain=dom)

# A series that belongs on the timeline but not in the export is registered
# straight on the domain. The id resolves once; sampling takes no string.
queue_depth = dom.counter("renderer.queue_depth", "count")

for frame in range(240):
    with ovperf_collector.scope("frame", domain=dom, color="purple"):
        # A colour at the call site wins over the domain default, which is how
        # one phase is picked out of the frame at a glance.
        with ovperf_collector.scope("simulate", domain=dom, color="orange"):
            time.sleep(0.002)
        with ovperf_collector.scope("render", domain=dom, color="blue"):
            time.sleep(0.004)

        # A marker is a point event: the UI shows its payload on hover.
        dom.mark("shader_cache_miss", frame % 7, color="red")

        # A counter is a plotted track, drawn at the timestamp of this call.
        objects.set(1500 + 500 * (frame % 60))
        dom.counter_sample(queue_depth, frame % 16)

    ovperf_collector.record(triangles, 2_400_000 + frame)
    ovperf_collector.frame_tick("render")

s = ovperf_collector.summary()
print(f"frame p95      {s['scope.frame.duration_ms']['p95']:.3f} ms")
print(f"render p95     {s['scope.render.duration_ms']['p95']:.3f} ms")
print(f"interval p95   {s['rate.render.interval_ms']['p95']:.3f} ms")

ovperf_collector.export("run.json")
ovperf_collector.shutdown()
