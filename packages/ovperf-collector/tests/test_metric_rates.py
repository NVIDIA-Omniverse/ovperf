# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent enabled/rate rules for the automatic native sampler."""

from __future__ import annotations

import ctypes
import math
import sys
import time
from itertools import pairwise
from types import MappingProxyType

import ovperf_collector as collector
import pytest
from ovperf_collector import _binding

from test_metric_selection import DEFAULT_METRICS

RSS = "process.memory.rss_bytes"
ANON = "process.memory.rss_anon_bytes"
FILE = "process.memory.rss_file_bytes"
PER_CORE = "cpu.frequency_mhz.per_core"
HW_THERMAL = "gpu.clock_events.hw_thermal_s"
HW_POWER_BRAKE = "gpu.clock_events.hw_power_brake_s"


def _configuration(**kwargs):
    collector.shutdown()
    assert collector.init(**kwargs) == collector.OK
    try:
        assert collector.is_initialized() and not collector.is_running()
        sampling = collector.run()["sampling"]
        resolved = {entry["name"]: entry for entry in sampling["metric_config"]}
        assert len(resolved) == 51
        assert sampling["metrics"] == [
            name for name, entry in resolved.items() if entry["enabled"]
        ]
        return resolved
    finally:
        collector.shutdown()


@pytest.mark.parametrize(
    ("setting", "error", "message"),
    [
        ({}, ValueError, "at least one"),
        ({"rate": 2}, ValueError, "unknown metric option"),
        ({"enabled": True, "typo": 2}, ValueError, "unknown metric option"),
        ({1: 2}, ValueError, "unknown metric option"),
        ({"enabled": 1}, TypeError, "enabled must be bool"),
        ({"enabled": None}, TypeError, "enabled must be bool"),
        ({"hz": True}, TypeError, "hz must be a number"),
        ({"hz": "2"}, TypeError, "hz must be a number"),
        ({"hz": None}, TypeError, "hz must be a number"),
        ({"hz": []}, TypeError, "hz must be a number"),
        ({"hz": 0}, ValueError, "hz must be finite"),
        ({"hz": -1}, ValueError, "hz must be finite"),
        ({"hz": 1000.1}, ValueError, "hz must be finite"),
        ({"hz": math.inf}, ValueError, "hz must be finite"),
        ({"hz": -math.inf}, ValueError, "hz must be finite"),
        ({"hz": math.nan}, ValueError, "hz must be finite"),
        ({"hz": 10**1000}, ValueError, "hz must be finite"),
    ],
)
def test_invalid_nested_options_fail_before_native_initialization(monkeypatch, setting, error, message):
    def unexpected(*_args):
        pytest.fail("invalid metric options reached native initialization")

    # Keep the lazy proxy dynamic when the monkeypatch restores this symbol.
    monkeypatch.setattr(_binding._ensure(), "ovpc_config_init", unexpected)
    with pytest.raises(error, match=message):
        collector.init(metrics={RSS: setting})


@pytest.mark.parametrize("hz", [0.125, 2, 1000])
def test_rate_rules_forward_ordered_fields_and_owned_storage(monkeypatch, hz):
    observed = []
    options = MappingProxyType({"hz": hz})

    def initialize(config_ptr):
        config = ctypes.cast(config_ptr, ctypes.POINTER(_binding._ConfigList)).contents
        for index in range(config.entry_count):
            entry = config.entries[index]
            if entry.key_type == 4 and entry.key in (2, 3):
                observed.append((entry.value.string_value.text(), "enabled", entry.key == 2))
            elif entry.key_type == 5:
                assert entry.key == 0
                assert entry.value.blob_value.size == ctypes.sizeof(_binding._MetricRule)
                rule = ctypes.cast(
                    entry.value.blob_value.data, ctypes.POINTER(_binding._MetricRule)
                ).contents
                observed.append((rule.selector.text(), rule.fields, rule.enabled, rule.hz))
        return _binding.Result(collector.API_ERROR_INVALID_ARGUMENT)

    monkeypatch.setattr(_binding._ensure(), "ovpc_initialize", initialize)
    assert collector.init(gpu=False, metrics={
        "*": False,
        "process.*": options,
        RSS: {"enabled": True, "hz": 7.5},
        ANON: {"enabled": False},
    }) == collector.API_ERROR_INVALID_ARGUMENT
    assert observed == [
        ("*", "enabled", False),
        ("process.*", 2, False, float(hz)),
        (RSS, 3, True, 7.5),
        (ANON, "enabled", False),
    ]
    assert dict(options) == {"hz": hz}


def test_explicit_rate_rules_surface_an_old_native_rejection(monkeypatch):
    def unsupported(_config_ptr):
        return _binding.Result(collector.API_ERROR_INVALID_ARGUMENT)

    monkeypatch.setattr(_binding._ensure(), "ovpc_initialize", unsupported)
    collector.shutdown()
    assert collector.init(gpu=False, metrics={RSS: {"hz": 2}}) \
        == collector.API_ERROR_INVALID_ARGUMENT
    assert not collector.is_initialized()


def test_catalog_exposes_default_rates_without_initialization():
    collector.shutdown()
    catalog = {entry["name"]: entry for entry in collector.available_metrics()}
    assert len(catalog) == 51
    slow = {
        "cpu.frequency_mhz.min", "cpu.frequency_mhz.mean", "cpu.frequency_mhz.max", PER_CORE,
        ANON, FILE, "process.memory.rss_shmem_bytes", "process.memory.peak_rss_bytes",
        "process.threads_count", "system.memory.available_bytes", HW_THERMAL, HW_POWER_BRAKE,
    }
    for name, entry in catalog.items():
        expected = 1 if name in slow else (
            2 if name.startswith("gpu.clock_events.")
            or name in {"gpu.temperature_c", "gpu.memory.temperature_c"} else 10
        )
        assert entry["default_hz"] == expected, name
        assert entry["default_enabled"] is (name in DEFAULT_METRICS)
    assert not collector.is_initialized()


def test_rate_only_preserves_disabled_defaults_and_explicit_selection():
    resolved = _configuration(gpu=False, metrics={
        "*": False,
        "process.*": {"hz": 2},
        RSS: {"enabled": True},
        PER_CORE: {"hz": 5},
    })
    assert resolved[RSS] == {"name": RSS, "enabled": True, "hz": 2}
    assert resolved[ANON] == {"name": ANON, "enabled": False, "hz": 2}
    assert resolved[PER_CORE] == {"name": PER_CORE, "enabled": False, "hz": 5}


def test_later_rules_override_only_the_fields_they_supply():
    resolved = _configuration(gpu=False, sample_hz=3, metrics={
        "process.*": {"enabled": False, "hz": 4},
        RSS: {"enabled": True, "hz": 20},
        "process.memory.*": {"hz": 7},
    })
    assert resolved[RSS] == {"name": RSS, "enabled": True, "hz": 7}
    assert resolved[ANON] == {"name": ANON, "enabled": False, "hz": 7}
    assert resolved["process.io.read_bytes"]["hz"] == 4


def test_explicit_rates_override_legacy_defaults_and_enable_rules():
    resolved = _configuration(gpu=False, sample_hz=3, per_core_freq=True, metrics={
        RSS: {"hz": 25},
        PER_CORE: {"enabled": False, "hz": 4},
    })
    assert resolved[RSS]["hz"] == 25
    assert resolved["process.io.read_bytes"]["hz"] == 3
    assert resolved[PER_CORE] == {"name": PER_CORE, "enabled": False, "hz": 4}


def test_global_source_gates_apply_after_metric_rules():
    resolved = _configuration(gpu=False, gpm=False, metrics={"gpu.*": {"enabled": True, "hz": 10}})
    assert all(not entry["enabled"] for name, entry in resolved.items() if name.startswith("gpu."))


def test_metric_rules_override_only_supplied_legacy_telemetry_fields():
    resolved = _configuration(gpu=True, gpu_telemetry_hz=0, metrics={
        "gpu.clock_events.reasons_mask": {"enabled": True, "hz": 4},
        HW_THERMAL: {"hz": 3},
    })
    assert resolved["gpu.clock_events.reasons_mask"] == {
        "name": "gpu.clock_events.reasons_mask", "enabled": True, "hz": 4,
    }
    assert resolved[HW_THERMAL] == {"name": HW_THERMAL, "enabled": False, "hz": 3}


def test_unknown_rate_selector_is_rejected_without_starting():
    collector.shutdown()
    assert collector.init(gpu=False, metrics={"process.no_such_metric": {"hz": 2}}) \
        == collector.API_ERROR_INVALID_ARGUMENT
    assert not collector.is_initialized()


def test_metrics_sharing_a_source_keep_independent_series_timestamps():
    # Windows and macOS have no anon/file RSS split; peak resident memory and
    # thread count share their status source and exercise the same scheduling.
    fast_metric, slow_metric = (
        ("process.memory.peak_rss_bytes", "process.threads_count")
        if sys.platform in ("win32", "darwin") else (ANON, FILE)
    )
    darwin = sys.platform == "darwin"
    # macOS timer coalescing under background QoS can stretch every wake well
    # past its deadline; rates 25x apart keep the ratio meaningful there.
    fast_hz, slow_hz = (50, 2) if darwin else (20, 5)
    collector.shutdown()
    assert collector.init(gpu=False, metrics={
        "*": False,
        fast_metric: {"enabled": True, "hz": fast_hz},
        slow_metric: {"enabled": True, "hz": slow_hz},
    }) == collector.OK
    try:
        assert collector.start_collection() == collector.OK
        if darwin:
            # Wait for slow samples rather than a fixed time.
            deadline = time.monotonic() + 10.0
            while True:
                series = {entry["name"]: entry for entry in collector.run()["series"]}
                slow = series.get(slow_metric, {}).get("t", [])
                if len(slow) >= 3 or time.monotonic() > deadline:
                    break
                time.sleep(0.05)
            fast = series[fast_metric]["t"]
            assert len(slow) >= 3
        else:
            time.sleep(0.8)
            series = {entry["name"]: entry for entry in collector.run()["series"]}
            fast, slow = series[fast_metric]["t"], series[slow_metric]["t"]
            assert len(slow) >= 2
        assert len(fast) >= 2 * len(slow)
        # OS scheduling can delay one wake without moving the next deadline.
        # The phase/skip contract is checked with injected times in the native
        # metric_schedule test; a minimum wall-clock gap is not that contract.
        assert all(later > earlier for earlier, later in pairwise(fast))
        assert all(later > earlier for earlier, later in pairwise(slow))
    finally:
        collector.shutdown()
