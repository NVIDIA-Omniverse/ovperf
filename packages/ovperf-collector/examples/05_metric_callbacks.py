# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bridging ovperf_collector to another observability layer.

The library depends on no observability SDK. It hands every value it records
to a callback and lets the consumer decide where it goes -- here, printed;
in a real consumer, an OTel instrument or a Prometheus registry.

    python examples/05_metric_callbacks.py
"""

import ctypes
import time

import ovperf_collector
from ovperf_collector import _binding

GAUGE = ctypes.CFUNCTYPE(None, ctypes.POINTER(_binding.GaugeEvent), ctypes.c_void_p)
HIST = ctypes.CFUNCTYPE(None, ctypes.POINTER(_binding.HistogramEvent), ctypes.c_void_p)

seen: dict[str, int] = {}
durations: list[tuple[str, float]] = []


def on_gauge(event, _user_data):
    # Sampler readings arrive here on the sampler thread, so keep it short.
    seen[event[0].name.text()] = seen.get(event[0].name.text(), 0) + 1


def on_histogram(event, _user_data):
    durations.append((event[0].name.text(), event[0].sample))


# The trampolines must outlive the subscription: a ctypes callback collected
# while C still holds it is a crash, not an exception.
gauge_cb, hist_cb = GAUGE(on_gauge), HIST(on_histogram)

ovperf_collector.init("renderer", sample_hz=20.0)
_binding.lib.ovpc_set_gauge_callback(gauge_cb, None)
_binding.lib.ovpc_set_histogram_callback(hist_cb, None)
ovperf_collector.start_collection()

for _ in range(5):
    with ovperf_collector.scope("frame"):
        time.sleep(0.01)
time.sleep(0.3)

_binding.lib.ovpc_set_gauge_callback(None, None)
_binding.lib.ovpc_set_histogram_callback(None, None)

print(f"gauge series seen: {len(seen)}")
for name in sorted(seen)[:5]:
    print(f"  {name:44} {seen[name]} samples")
median = sorted(d for _, d in durations)[len(durations) // 2]
print(f"scopes: {len(durations)}, median {median:.2f} ms")

# The series is written either way; a subscriber is an extra consumer.
print(f"still in the summary: {len(ovperf_collector.summary())} metrics")
ovperf_collector.shutdown()
