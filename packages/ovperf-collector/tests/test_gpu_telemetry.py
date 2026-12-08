# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU-only telemetry options preserve the existing sampler and flat ABI."""
from __future__ import annotations

import ctypes
import math

import ovperf_collector as collector
import pytest
from ovperf_collector import _binding


@pytest.mark.parametrize("rate", [0.0, 1.0, 2.0, 5.0, 10.0])
def test_gpu_false_disables_telemetry_without_changing_sample_hz(rate):
    assert collector.init(gpu=False, sample_hz=7, gpu_telemetry_hz=rate) == collector.OK
    try:
        assert collector.is_initialized() and not collector.is_running()
        document = collector.run()
        sampling = document["sampling"]
        assert sampling["sample_hz"] == 7.0
        assert sampling["gpu_telemetry_requested_hz"] == rate
        assert sampling["gpu_telemetry_hz"] == 0.0
        assert not any(name.startswith("gpu.") for name in sampling["metrics"])
        assert not any(s["name"].startswith("gpu.") for s in document["series"])
    finally:
        collector.shutdown()


@pytest.mark.parametrize("rate", [-1.0, math.inf, -math.inf, math.nan])
def test_invalid_telemetry_rate_leaves_collector_stopped(rate):
    assert collector.init(gpu=False, gpu_telemetry_hz=rate) == collector.API_ERROR_INVALID_ARGUMENT
    assert not collector.is_initialized()
    assert collector.init(gpu=False, gpu_telemetry_hz=0) == collector.OK
    collector.shutdown()


def test_flat_configuration_layout_stays_compatible():
    assert ctypes.sizeof(_binding.Config) == 48
    assert _binding.Config.nvtx_counters.offset == 44


def test_default_requested_telemetry_rate_is_preserved():
    assert collector.init(gpu=False) == collector.OK
    try:
        assert collector.run()["sampling"]["gpu_telemetry_requested_hz"] == 2.0
    finally:
        collector.shutdown()
