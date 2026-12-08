# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public metric discovery and automatic-sampler selection."""

from __future__ import annotations

import ctypes

import ovperf_collector as collector
import pytest
from ovperf_collector import _binding

DEFAULT_METRICS = [
    "cpu.process.utilization_ratio",
    "cpu.process.user_s",
    "cpu.process.system_s",
    "cpu.system.utilization_ratio",
    "cpu.cgroup.utilization_ratio",
    "cpu.frequency_mhz.min",
    "cpu.frequency_mhz.mean",
    "cpu.frequency_mhz.max",
    "process.memory.rss_bytes",
    "process.memory.peak_rss_bytes",
    "process.io.read_bytes",
    "process.io.write_bytes",
    "process.threads_count",
    "gpu.utilization_ratio",
    "gpu.memory_utilization_ratio",
    "gpu.memory.used_bytes",
    "gpu.memory.reserved_bytes",
    "gpu.process.memory_bytes",
    "gpu.clock_sm_mhz",
    "gpu.clock_events.reasons_mask",
    "gpu.clock_events.sw_power_cap_s",
    "gpu.clock_events.sync_boost_s",
    "gpu.clock_events.sw_thermal_s",
    "gpu.temperature_c",
    "gpu.memory.temperature_c",
]

REASONS = "gpu.clock_events.reasons_mask"
HW_THERMAL = "gpu.clock_events.hw_thermal_s"
HW_POWER_BRAKE = "gpu.clock_events.hw_power_brake_s"
PER_CORE = "cpu.frequency_mhz.per_core"


def _configured_metrics(**kwargs) -> list[str]:
    collector.shutdown()
    assert collector.init(**kwargs) == collector.OK
    try:
        assert collector.is_initialized() and not collector.is_running()
        return collector.run()["sampling"]["metrics"]
    finally:
        collector.shutdown()


def test_catalog_marks_expensive_clock_metrics_disabled_by_default():
    catalog = {entry["name"]: entry for entry in collector.available_metrics()}

    assert catalog[HW_THERMAL]["default_enabled"] is False
    assert catalog[HW_POWER_BRAKE]["default_enabled"] is False
    assert catalog[REASONS]["default_enabled"] is True
    assert all(set(entry) == {"name", "series", "unit", "kind", "default_enabled", "default_hz"}
               for entry in catalog.values())


def test_catalog_is_available_before_init():
    collector.shutdown()
    names = [entry["name"] for entry in collector.available_metrics()]
    assert names
    assert len(names) == len(set(names))
    assert not collector.is_initialized()


@pytest.mark.parametrize("options", [{}, {"metrics": {}}, {"gpu_telemetry_hz": 2}])
def test_default_selection_is_exact_across_python_entry_paths(options):
    expected = DEFAULT_METRICS.copy()
    at = expected.index("gpu.process.memory_bytes")
    expected[at:at] = ["gpu.process.complete_code", "gpu.process.compute_status_code",
                       "gpu.process.graphics_status_code", "gpu.process.observed_count"]
    assert _configured_metrics(**options) == expected


@pytest.mark.parametrize("options", [{}, {"gpu_telemetry_hz": 2}])
def test_python_omitted_gpm_forwards_false(monkeypatch, options):
    observed = []

    def flat(cfg):
        observed.append(bool(cfg.collect_gpm))
        return _binding.Result(collector.API_ERROR_INVALID_ARGUMENT)

    def extended(cfg, *_args):
        observed.append(bool(cfg.collect_gpm))
        return collector.API_ERROR_INVALID_ARGUMENT

    # Patch the CDLL itself: restoring a dynamic _LazyLib attribute would pin
    # the native function there and bypass later unsupported-platform stubs.
    monkeypatch.setattr(_binding._ensure(), "ovpc_initialize_struct", flat)
    monkeypatch.setattr(_binding, "initialize_with_options", extended)
    collector.shutdown()
    assert collector.init(**options) == collector.API_ERROR_INVALID_ARGUMENT
    assert observed == [False]


@pytest.mark.parametrize("metric", ["process.tree.rss_bytes", "cpu.children.user_s",
                                    "gpu.nvml_utilization_ratio", "gpu.memory.attributed_bytes"])
def test_optional_metric_enable_and_rate_only_rules(metric):
    assert metric not in _configured_metrics(metrics={metric: {"hz": 3}})
    assert metric in _configured_metrics(metrics={metric: True})


def test_gpm_metric_needs_both_source_and_metric_opt_in():
    metric = "gpu.sm_occupancy_ratio"
    assert metric not in _configured_metrics(metrics={metric: True})
    assert metric not in _configured_metrics(gpm=True)
    assert metric in _configured_metrics(gpm=True, metrics={metric: True})


@pytest.mark.parametrize("metric", [HW_THERMAL, HW_POWER_BRAKE])
def test_expensive_clock_metrics_can_be_enabled_independently(metric):
    configured = _configured_metrics(metrics={metric: True})
    assert metric in configured


def test_wildcard_can_form_a_one_metric_whitelist():
    assert _configured_metrics(metrics={"*": False, REASONS: True}) == [REASONS]


def test_later_matching_rule_wins():
    assert REASONS in _configured_metrics(metrics={"*": False, REASONS: True})
    assert REASONS not in _configured_metrics(metrics={REASONS: True, "*": False})


def test_legacy_per_core_default_can_be_overridden_explicitly():
    assert PER_CORE in _configured_metrics(per_core_freq=True)
    assert PER_CORE not in _configured_metrics(per_core_freq=True, metrics={PER_CORE: False})
    assert PER_CORE in _configured_metrics(per_core_freq=False, metrics={PER_CORE: True})


def test_unknown_selector_is_rejected_without_starting_collector():
    collector.shutdown()
    assert collector.init(gpu=False, metrics={"gpu.typo.not_a_metric": True}) \
        == collector.API_ERROR_INVALID_ARGUMENT
    assert not collector.is_initialized()


@pytest.mark.parametrize("metrics", [[], "gpu.*", 7, object()])
def test_metrics_must_be_a_mapping(metrics):
    collector.shutdown()
    with pytest.raises(TypeError, match="metrics must be a mapping"):
        collector.init(gpu=False, metrics=metrics)
    assert not collector.is_initialized()


@pytest.mark.parametrize(
    ("metrics", "error", "message"),
    [
        ({1: True}, TypeError, "metric selector must be str"),
        ({"": True}, ValueError, "non-empty string"),
        ({"cpu\0system": True}, ValueError, "without NUL"),
        ({REASONS: 1}, TypeError, "value must be bool"),
        ({REASONS: None}, TypeError, "value must be bool"),
    ],
)
def test_invalid_metric_rule_is_rejected_before_initialization(metrics, error, message):
    collector.shutdown()
    with pytest.raises(error, match=message):
        collector.init(gpu=False, metrics=metrics)
    assert not collector.is_initialized()


def test_empty_mapping_keeps_the_flat_initializer(monkeypatch):
    def unexpected(*_args, **_kwargs):
        pytest.fail("empty metrics mapping used the extensible initializer")

    monkeypatch.setattr(_binding, "initialize_with_options", unexpected)
    collector.shutdown()
    try:
        assert collector.init(gpu=False, metrics={}) == collector.OK
    finally:
        collector.shutdown()


def test_explicit_rules_surface_an_old_native_rejection(monkeypatch):
    calls = []

    def unsupported(cfg, gpu_telemetry_hz, metrics):
        calls.append((gpu_telemetry_hz, metrics))
        return collector.API_ERROR_INVALID_ARGUMENT

    monkeypatch.setattr(_binding, "initialize_with_options", unsupported)
    collector.shutdown()
    assert collector.init(gpu=False, metrics={REASONS: True}) \
        == collector.API_ERROR_INVALID_ARGUMENT
    assert calls == [(None, [(REASONS.encode(), True)])]
    assert not collector.is_initialized()


def test_rules_are_forwarded_as_ordered_string_entries(monkeypatch):
    cfg = _binding.Config()
    cfg.component = b"pytest"
    cfg.sample_hz = 10
    cfg.collect_gpu = 0
    cfg.collect_gpm = 0
    cfg.per_core_freq = 0
    cfg.nvtx = -1
    cfg.max_samples = 0
    cfg.nvtx_counters = -1
    observed = []

    def initialize(config_ptr):
        config = ctypes.cast(config_ptr, ctypes.POINTER(_binding._ConfigList)).contents
        for index in range(config.entry_count):
            entry = config.entries[index]
            if entry.key_type == 4 and entry.key in (2, 3):
                observed.append((entry.key, entry.value.string_value.text()))
        return _binding.Result(collector.OK)

    monkeypatch.setattr(_binding._ensure(), "ovpc_initialize", initialize)
    assert _binding.initialize_with_options(
        cfg, None, [(b"*", False), (REASONS.encode(), True)]
    ) == collector.OK
    assert observed == [(3, "*"), (2, REASONS)]


def test_old_native_without_catalog_fails_only_when_discovery_is_requested(monkeypatch):
    class OldNative:
        pass

    monkeypatch.setattr(_binding, "_ensure", lambda: OldNative())
    with pytest.raises(RuntimeError, match="does not support metric discovery"):
        collector.available_metrics()
