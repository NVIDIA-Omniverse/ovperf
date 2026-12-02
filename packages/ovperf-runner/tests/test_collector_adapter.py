# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The collector summary maps onto the names, units and arithmetic ovperf
already reports, and adds what the legacy sampler never had.

Pure translation, so it needs no GPU and no collector: feed it a summary shaped
like the real one and check the names, units and numbers.
"""

from __future__ import annotations

import pytest

from ovperf import collector
from ovperf.collector import (
    MIB,
    CollectorWindows,
    WindowSummary,
    metrics_from_summary,
    system_cpu_utilization,
)


def entry(mean=0.0, mx=0.0, mn=0.0, n=1, unit="", kind="gauge"):
    return {"n": n, "mean": mean, "min": mn, "max": mx, "p50": mean,
            "p95": mean, "p99": mean, "unit": unit, "kind": kind}


SUMMARY = {
    "cpu.process.utilization_ratio": entry(mean=0.10, mx=0.2, n=20, unit="ratio"),
    "cpu.system.utilization_ratio": entry(mean=0.05, mx=0.1, n=20, unit="ratio"),
    "cpu.process.user_s": entry(mean=1.0, mx=2.0, n=20, unit="s", kind="counter"),
    "cpu.frequency_mhz.min": entry(mean=2000.0, mx=2400.0, mn=1200.0, n=3, unit="MHz"),
    "cpu.frequency_mhz.mean": entry(mean=3000.0, mx=3400.0, mn=2200.0, n=3, unit="MHz"),
    "cpu.frequency_mhz.max": entry(mean=3500.0, mx=3800.0, mn=3200.0, n=3, unit="MHz"),
    "process.memory.rss_bytes": entry(mean=100 * MIB, mx=200 * MIB, n=7, unit="B"),
    "process.tree.rss_bytes": entry(mean=300 * MIB, mx=500 * MIB, n=7, unit="B"),
    "process.tree.process_count": entry(mean=2.0, mx=2.0, mn=1.0, n=7, unit="count"),
    "process.io.write_bytes": entry(mean=50.0, mx=90.0, mn=10.0, n=7, unit="B", kind="counter"),
    "gpu.0000:09:00.0.utilization_ratio": entry(mean=0.4, mx=0.9, n=21, unit="ratio"),
    "gpu.0000:09:00.0.nvml_utilization_ratio": entry(mean=0.4, mx=0.9, n=21, unit="ratio"),
    "gpu.0000:09:00.0.memory.used_bytes": entry(mean=512 * MIB, mx=1024 * MIB, n=21, unit="B"),
    "gpu.0000:09:00.0.memory_utilization_ratio": entry(mean=0.25, mx=0.5, n=21, unit="ratio"),
    "gpu.0000:09:00.0.nvml_memory_utilization_ratio": entry(mean=0.25, mx=0.5, n=21, unit="ratio"),
    "gpu.0000:09:00.0.clock_sm_mhz": entry(mean=1800.0, mx=2100.0, mn=300.0, n=21, unit="MHz"),
    "gpu.0000:09:00.0.sm_occupancy_ratio": entry(mean=0.3, mx=0.6, n=21, unit="ratio"),
    "gpu.0000:09:00.0.process.pid4242.memory_bytes": entry(mean=1.0, mx=2.0, n=21, unit="B"),
    "scope.render.duration_ms": entry(mean=12.0, mx=15.0, n=200, unit="ms", kind="duration"),
    "rate.frame.interval_ms": {
        **entry(mean=20.0, mx=40.0, mn=8.0, n=600, unit="ms", kind="duration"),
        "hz": 62.5,
    },
}
GENERIC_SUMMARY = {name: value for name, value in SUMMARY.items() if ".nvml_" not in name}
HARDWARE = {
    "gpus": [{"name": "RTX PRO 6000", "index": 0, "pci_bus_id": "0000:09:00.0"}],
    "cpu": {"effective_cores": 8.0},
    "capability": {"nvml": True},
}
CPU_START = {"user": 1.0, "system": 0.5, "children_user": 0.0, "children_system": 0.0}
CPU_END = {"user": 2.5, "system": 1.0, "children_user": 3.0, "children_system": 2.0}


def by_name(metrics):
    return {m.name: m for m in metrics}


def translate(**overrides):
    kwargs = dict(
        gpu_enabled=True,
        wall_time=4.0,
        cpu_start=CPU_START,
        cpu_end=CPU_END,
        system_cpu_start=(1000, 500),
        system_cpu_end=(1200, 550),
    )
    kwargs.update(overrides)
    return by_name(metrics_from_summary(SUMMARY, HARDWARE, **kwargs))


# ------------------------------------------------------- the standard set
LEGACY_NAMES = {
    "wall_time",
    "cpu.process.user",
    "cpu.process.system",
    "cpu.process.total",
    "cpu.process.utilization",
    "cpu.system.utilization",
    "process.memory.rss.available",
    "process.memory.rss.sample_count",
    "process.memory.rss.avg",
    "process.memory.rss.max",
    "gpu.available",
    "gpu.count",
    "gpu.sample_count",
    "gpu.utilization.avg",
    "gpu.utilization.max",
    "gpu.memory.used.avg",
    "gpu.memory.used.max",
}


def test_minimal_retained_summary_preserves_standard_cpu_rss_gpu_values():
    retained = {name: SUMMARY[name] for name in (
        "process.memory.rss_bytes", "process.tree.rss_bytes",
        "gpu.0000:09:00.0.nvml_utilization_ratio", "gpu.0000:09:00.0.memory.used_bytes",
    )}
    metrics = by_name(metrics_from_summary(
        retained, HARDWARE, wall_time=4.0, cpu_start=CPU_START, cpu_end=CPU_END,
        system_cpu_start=(1000, 500), system_cpu_end=(1200, 550),
        windows=[WindowSummary("measure", True, True, retained)],
    ))
    expected = {
        "wall_time": (4.0, "s"), "cpu.process.user": (4.5, "s"),
        "cpu.process.system": (2.5, "s"), "cpu.process.total": (7.0, "s"),
        "cpu.process.utilization": (175.0, "%"), "cpu.system.utilization": (75.0, "%"),
        "process.memory.rss.avg": (300.0, "MiB"), "process.memory.rss.max": (500.0, "MiB"),
        "gpu.utilization.avg": (40.0, "%"), "gpu.utilization.max": (90.0, "%"),
        "gpu.memory.used.avg": (512.0, "MiB"), "gpu.memory.used.max": (1024.0, "MiB"),
        "process.memory.rss.window.measure.avg": (300.0, "MiB"),
    }
    assert LEGACY_NAMES <= metrics.keys()
    for name, (value, unit) in expected.items():
        assert metrics[name].value == pytest.approx(value), name
        assert metrics[name].unit == unit, name
        assert metrics[name].source == "ovperf", name
    assert "cpu.frequency.avg" not in metrics


@pytest.mark.parametrize("source", ["gpm", "none", "future_source"])
def test_non_nvml_generic_utilization_is_not_reported_as_nvml_busy(source):
    hardware = {"gpus": [{**HARDWARE["gpus"][0], "utilization_source": source}]}
    metrics = by_name(metrics_from_summary(GENERIC_SUMMARY, hardware))
    assert metrics["gpu.available"].value is False
    assert "gpu.utilization.avg" not in metrics
    assert "gpu.memory.utilization.avg" not in metrics
    assert metrics["gpu0.utilization_ratio.avg"].value == pytest.approx(0.4)


def test_global_gpm_source_is_used_when_device_source_is_missing():
    hardware = {**HARDWARE, "capability": {"gpu_utilization_source": "gpm"}}
    metrics = by_name(metrics_from_summary(GENERIC_SUMMARY, hardware))
    assert metrics["gpu.available"].value is False
    assert "gpu.memory.utilization.avg" not in metrics


def test_missing_device_source_does_not_inherit_another_gpu_source():
    summary = {"gpu.0000:0a:00.0.utilization_ratio": entry(mean=0.9, mx=0.95, n=9)}
    hardware = {"gpus": [
        {"index": 0, "pci_bus_id": "0000:09:00.0", "utilization_source": "utilization_rates"},
        {"index": 1, "pci_bus_id": "0000:0a:00.0"},
    ]}
    metrics = by_name(metrics_from_summary(summary, hardware))
    assert metrics["gpu.available"].value is False
    assert "gpu.utilization.avg" not in metrics


def test_global_source_does_not_label_every_device_in_older_hardware_metadata():
    hardware = {
        "gpus": [{"index": 0, "pci_bus_id": "0000:09:00.0"},
                 {"index": 1, "pci_bus_id": "0000:0a:00.0"}],
        "capability": {"gpu_utilization_source": "gpm"},
    }
    metrics = by_name(metrics_from_summary({}, hardware))
    assert metrics["gpu0.utilization_source"].value == "unknown"
    assert metrics["gpu1.utilization_source"].value == "unknown"


def test_nvml_alias_selection_is_per_device_and_never_double_counts():
    summary = {
        "gpu.0000:09:00.0.utilization_ratio": entry(mean=0.9, mx=0.95, n=9),
        "gpu.0000:09:00.0.memory_utilization_ratio": entry(mean=0.8, mx=0.9, n=9),
        "gpu.0000:09:00.0.nvml_utilization_ratio": entry(mean=0.2, mx=0.3, n=4),
        "gpu.0000:09:00.0.nvml_memory_utilization_ratio": entry(mean=0.1, mx=0.2, n=4),
        "gpu.0000:0a:00.0.utilization_ratio": entry(mean=0.6, mx=0.7, n=6),
        "gpu.0000:0a:00.0.memory_utilization_ratio": entry(mean=0.3, mx=0.4, n=6),
        "gpu.0000:0a:00.0.nvml_utilization_ratio": entry(mean=0.6, mx=0.7, n=6),
        "gpu.0000:0a:00.0.nvml_memory_utilization_ratio": entry(mean=0.3, mx=0.4, n=6),
    }
    hardware = {"gpus": [
        {"index": 0, "pci_bus_id": "0000:09:00.0", "utilization_source": "gpm"},
        {"index": 1, "pci_bus_id": "0000:0a:00.0", "utilization_source": "utilization_rates"},
    ], "capability": {"gpu_utilization_source": "gpm"}}
    metrics = by_name(metrics_from_summary(summary, hardware))
    assert metrics["gpu.sample_count"].value == 10
    assert metrics["gpu.utilization.avg"].value == pytest.approx(40.0)
    assert metrics["gpu.utilization.max"].value == pytest.approx(70.0)
    assert metrics["gpu.memory.utilization.avg"].value == pytest.approx(20.0)
    assert metrics["gpu.memory.utilization.max"].value == pytest.approx(40.0)
    assert metrics["gpu0.utilization_ratio.avg"].value == pytest.approx(0.9)


def test_unavailable_nvml_alias_does_not_fall_back_to_gpm():
    summary = {**SUMMARY, "gpu.0000:09:00.0.nvml_utilization_ratio": entry(mean=None)}
    hardware = {"gpus": [{**HARDWARE["gpus"][0], "utilization_source": "gpm"}]}
    metrics = by_name(metrics_from_summary(summary, hardware))
    assert metrics["gpu.available"].value is False
    assert "gpu.utilization.avg" not in metrics
    assert metrics["ovperf.collector.non_finite_series"].value == 1


def test_partial_nvml_coverage_is_explicit_in_report_metrics():
    summary = {
        "gpu.0000:09:00.0.utilization_ratio": entry(mean=0.9, mx=0.95, n=9),
        "gpu.0000:0a:00.0.utilization_ratio": entry(mean=0.6, mx=0.7, n=6),
        "gpu.0000:0a:00.0.nvml_utilization_ratio": entry(mean=0.6, mx=0.7, n=6),
    }
    hardware = {"gpus": [
        {"index": 0, "pci_bus_id": "0000:09:00.0", "utilization_source": "gpm"},
        {"index": 1, "pci_bus_id": "0000:0a:00.0", "utilization_source": "utilization_rates"},
    ]}
    metrics = by_name(metrics_from_summary(summary, hardware))
    assert metrics["gpu.count"].value == 2
    assert metrics["gpu.utilization.device_count"].value == 1
    assert metrics["gpu.utilization.device_count"].source == "ovperf-collector"
    assert metrics["gpu.sample_count"].value == 6
    assert metrics["gpu.utilization.avg"].value == pytest.approx(60.0)
    assert metrics["gpu0.utilization_source"].value == "gpm"
    assert metrics["gpu1.utilization_source"].value == "utilization_rates"


@pytest.mark.parametrize("source", ["utilization_rates", None])
def test_final_source_cannot_prove_generic_utilization_was_nvml_for_the_entire_window(source):
    # An existing owner's GPM source may fail mid-window and finish as NVML.
    # The generic summary can then contain both definitions, even though the
    # final hardware record says utilization_rates. Old metadata is no proof either.
    summary = {
        "gpu.0000:09:00.0.utilization_ratio": entry(mean=0.7, mx=0.9, n=9),
        "gpu.0000:09:00.0.memory_utilization_ratio": entry(mean=0.6, mx=0.8, n=9),
    }
    gpu = {"index": 0, "pci_bus_id": "0000:09:00.0"}
    if source is not None:
        gpu["utilization_source"] = source
    metrics = by_name(metrics_from_summary(summary, {"gpus": [gpu]}))
    assert metrics["gpu.available"].value is False
    assert "gpu.utilization.avg" not in metrics
    assert "gpu.memory.utilization.avg" not in metrics
    assert metrics["gpu0.utilization_ratio.avg"].value == pytest.approx(0.7)


def test_the_standard_metrics_keep_their_names_units_and_source():
    """These are the names the database rows and dashboard trends are keyed
    on. They must come out exactly as the legacy sampler spelled them, with
    ``source="ovperf"``, or every trend line steps at the switch."""
    m = translate()
    assert LEGACY_NAMES <= set(m)
    for name in LEGACY_NAMES:
        assert m[name].source == "ovperf", name
    assert m["wall_time"].unit == "s"
    assert m["cpu.process.total"].unit == "s"
    assert m["cpu.process.utilization"].unit == "%"
    assert m["cpu.system.utilization"].unit == "%"
    assert m["process.memory.rss.avg"].unit == "MiB"
    assert m["gpu.utilization.max"].unit == "%"
    assert m["gpu.memory.used.max"].unit == "MiB"

    assert m["gpu.count"].value == 1
    assert m["gpu.sample_count"].value == 21
    assert m["gpu.utilization.avg"].value == pytest.approx(40.0)
    assert m["gpu.utilization.max"].value == pytest.approx(90.0)
    assert m["gpu.memory.used.avg"].value == pytest.approx(512.0)
    assert m["gpu.memory.used.max"].value == pytest.approx(1024.0)


def test_descriptions_preserve_the_established_report_contract():
    """Descriptions are stored with every row and shown by the dashboard."""
    rss = (
        "Combined resident set size of the test process and its descendants. "
        "Summed per-process RSS can double-count shared memory."
    )
    descriptions = {
        "process.memory.rss.avg": rss,
        "process.memory.rss.max": rss,
        "gpu.memory.used.avg": (
            "Mean whole-device VRAM in use while the test ran. Only "
            "attributable to the workload on an isolated machine."
        ),
        "gpu.memory.used.max": (
            "Peak whole-device VRAM in use while the test ran. Includes what "
            "other processes hold, so trend it only across runs on the same "
            "reserved hardware."
        ),
        "cpu.process.utilization": (
            "Process CPU utilization. Values can exceed 100 for multi-threaded tests."
        ),
    }
    m = translate()
    for name, description in descriptions.items():
        assert m[name].description == description, name


def test_cpu_seconds_and_utilization_use_the_legacy_arithmetic():
    """Seconds from the edge snapshots, children included, and utilisation as
    seconds over wall time -- one saturated core is 100%. Not the collector's
    time-weighted ratio of the allowance."""
    m = translate()
    assert m["cpu.process.user"].value == pytest.approx((2.5 - 1.0) + 3.0)
    assert m["cpu.process.system"].value == pytest.approx((1.0 - 0.5) + 2.0)
    assert m["cpu.process.total"].value == pytest.approx(7.0)
    assert m["cpu.process.utilization"].value == pytest.approx(7.0 / 4.0 * 100.0)


@pytest.mark.parametrize("child_value", [None, float("nan")])
def test_cpu_seconds_without_reaped_child_accounting(child_value):
    start, end = {"user": 1.0, "system": 0.5}, {"user": 2.5, "system": 1.0}
    if child_value is not None:
        start.update(children_user=child_value, children_system=child_value)
        end.update(children_user=child_value, children_system=child_value)
    metrics = translate(cpu_start=start, cpu_end=end)
    assert metrics["cpu.process.total"].value == pytest.approx(2.0)
    assert metrics["cpu.process.utilization"].value == pytest.approx(50.0)
    assert "reaped-child" in metrics["cpu.process.total"].description
    assert metrics["ovperf.collector.cpu_children_available"].value is False


def test_system_utilization_comes_from_proc_stat_edges_when_available():
    """(1 - idle/total) over the test window, the legacy definition."""
    m = translate()
    assert m["cpu.system.utilization"].value == pytest.approx(75.0)
    assert system_cpu_utilization((10, 5), (10, 5)) is None
    assert system_cpu_utilization(None, (1, 1)) is None
    # Without edge snapshots the collector's own series stands in.
    m = translate(system_cpu_start=None, system_cpu_end=None)
    assert m["cpu.system.utilization"].value == pytest.approx(5.0)


def test_rss_is_the_process_tree_not_this_process():
    """The legacy sampler summed the tree; a renderer in a worker process is
    most of the memory. /proc/self alone would read 100 MiB here, not 300."""
    m = translate()
    assert m["process.memory.rss.available"].value is True
    assert m["process.memory.rss.sample_count"].value == 7
    assert m["process.memory.rss.avg"].value == pytest.approx(300.0)
    assert m["process.memory.rss.max"].value == pytest.approx(500.0)
    # An older collector without the tree series cannot satisfy the combined
    # process-and-descendants contract. Preserve its self RSS as additive data.
    summary = {k: v for k, v in SUMMARY.items() if not k.startswith("process.tree.")}
    m = by_name(metrics_from_summary(summary, HARDWARE))
    assert m["process.memory.rss.available"].value is False
    assert "process.memory.rss.sample_count" not in m
    assert "process.memory.rss.avg" not in m
    assert "process.memory.rss.max" not in m
    assert m["process.memory.rss_bytes.avg"].value == pytest.approx(100 * MIB)
    assert m["process.memory.rss_bytes.avg"].unit == "B"
    assert m["process.memory.rss_bytes.avg"].source == "ovperf-collector"
    m = by_name(metrics_from_summary({}, HARDWARE))
    assert m["process.memory.rss.available"].value is False


@pytest.mark.parametrize(
    "tree_entry",
    [
        None,
        {},
        entry(n=0),
        entry(mean="invalid"),
        entry(mean=float("nan")),
        entry(mx=float("inf")),
    ],
    ids=["missing", "empty", "no-samples", "invalid", "nan", "infinite"],
)
def test_unusable_tree_rss_never_narrows_combined_metrics_to_self_rss(tree_entry):
    own = entry(mean=100 * MIB, mx=200 * MIB, n=7, unit="B")
    summary = {"process.memory.rss_bytes": own}
    window_summary = {"process.memory.rss_bytes": own}
    if tree_entry is not None:
        summary["process.tree.rss_bytes"] = tree_entry
        window_summary["process.tree.rss_bytes"] = tree_entry

    window = WindowSummary("measure", True, False, window_summary)
    m = by_name(metrics_from_summary(summary, HARDWARE, windows=[window]))

    assert m["process.memory.rss.available"].value is False
    assert m["process.memory.rss.available"].description == (
        "No process-tree RSS samples were collected."
    )
    assert "process.memory.rss.sample_count" not in m
    assert "process.memory.rss.avg" not in m
    assert "process.memory.rss.max" not in m
    assert m["process.memory.rss.window.measure.available"].value is False
    assert m["process.memory.rss.window.measure.available"].description == (
        "No process-tree RSS samples were collected during memory window 'measure'."
    )
    assert "process.memory.rss.window.measure.sample_count" not in m
    assert "process.memory.rss.window.measure.avg" not in m
    assert "process.memory.rss.window.measure.max" not in m


def test_zero_tree_rss_remains_a_valid_combined_measurement():
    tree = entry(mean=0.0, mx=0.0, mn=0.0, n=3, unit="B")
    window = WindowSummary("measure", True, False, {"process.tree.rss_bytes": tree})

    m = by_name(metrics_from_summary(
        {"process.tree.rss_bytes": tree}, HARDWARE, windows=[window]
    ))

    for prefix in ("process.memory.rss", "process.memory.rss.window.measure"):
        assert m[f"{prefix}.available"].value is True
        assert m[f"{prefix}.sample_count"].value == 3
        assert m[f"{prefix}.avg"].value == pytest.approx(0.0)
        assert m[f"{prefix}.avg"].unit == "MiB"
        assert m[f"{prefix}.max"].value == pytest.approx(0.0)
        assert m[f"{prefix}.max"].unit == "MiB"


def test_gpu_disabled_is_reported_the_legacy_way() -> None:
    disabled = translate(gpu_enabled=False)
    assert disabled["gpu.enabled"].value is False
    assert "gpu.available" not in disabled
    assert disabled["gpu.enabled"].description == "GPU sampling was disabled for this run."


def test_missing_nvml_is_reported_the_legacy_way() -> None:
    missing = by_name(metrics_from_summary(
        {"process.memory.rss_bytes": entry(mx=MIB, n=1)},
        {"capability": {"nvml": False, "nvml_error": "libnvidia-ml.so.1: not found"}},
    ))
    assert missing["gpu.available"].value is False
    assert missing["gpu.available"].description == "libnvidia-ml.so.1: not found"
    assert "gpu.enabled" not in missing
    assert "gpu.utilization.avg" not in missing


def test_memory_windows_publish_the_legacy_fields():
    window = WindowSummary(
        name="after_first_frame",
        rss_enabled=True,
        gpu_enabled=True,
        summary={
            "process.tree.rss_bytes": entry(mean=200 * MIB, mx=250 * MIB, n=3, unit="B"),
            "gpu.0000:09:00.0.memory.used_bytes": entry(mean=1000 * MIB, mx=1000 * MIB, n=3),
        },
    )
    m = translate(windows=[window])
    assert m["process.memory.rss.window.after_first_frame.available"].value is True
    assert m["process.memory.rss.window.after_first_frame.sample_count"].value == 3
    assert m["process.memory.rss.window.after_first_frame.avg"].value == pytest.approx(200.0)
    assert m["process.memory.rss.window.after_first_frame.max"].value == pytest.approx(250.0)
    assert m["gpu.memory.used.window.after_first_frame.avg"].value == pytest.approx(1000.0)
    assert m["gpu.memory.used.window.after_first_frame.max"].unit == "MiB"
    assert m["gpu.memory.used.window.after_first_frame.avg"].source == "ovperf"

    empty = WindowSummary(name="empty", rss_enabled=True, gpu_enabled=True, summary={})
    m = translate(windows=[empty])
    assert m["process.memory.rss.window.empty.available"].value is False
    assert m["gpu.memory.used.window.empty.available"].value is False
    assert "process.memory.rss.window.empty.avg" not in m

    m = translate(windows=[empty], gpu_enabled=False)
    assert (m["gpu.memory.used.window.empty.available"].description
            == "GPU sampling was disabled for this run.")


@pytest.mark.parametrize("gpu_enabled", [False, True])
def test_memory_windows_keep_per_window_metric_order_and_unavailable_reasons(gpu_enabled):
    windows = [
        WindowSummary("both", True, True, {
            "process.tree.rss_bytes": entry(mean=2 * MIB, mx=3 * MIB, n=2),
            "gpu.0.memory.used_bytes": entry(mean=4 * MIB, mx=5 * MIB, n=3),
        }),
        WindowSummary("rss_only", True, False, {"process.tree.rss_bytes": None}),
        WindowSummary("gpu_only", False, True, {}),
    ]
    metrics = [metric for metric in metrics_from_summary({}, windows=windows, gpu_enabled=gpu_enabled)
               if ".window." in metric.name]
    assert [(metric.name, metric.value, metric.unit) for metric in metrics] == [
        ("process.memory.rss.window.both.available", True, None),
        ("process.memory.rss.window.both.sample_count", 2, None),
        ("process.memory.rss.window.both.avg", 2.0, "MiB"),
        ("process.memory.rss.window.both.max", 3.0, "MiB"),
        ("gpu.memory.used.window.both.available", True, None),
        ("gpu.memory.used.window.both.sample_count", 3, None),
        ("gpu.memory.used.window.both.avg", 4.0, "MiB"),
        ("gpu.memory.used.window.both.max", 5.0, "MiB"),
        ("process.memory.rss.window.rss_only.available", False, None),
        ("gpu.memory.used.window.gpu_only.available", False, None),
    ]
    assert all(metric.source == collector.STANDARD_SOURCE for metric in metrics)
    assert metrics[-2].description == (
        "No process-tree RSS samples were collected during memory window 'rss_only'."
    )
    expected_gpu_reason = (
        "No GPU memory samples were collected during memory window 'gpu_only'."
        if gpu_enabled else "GPU sampling was disabled for this run."
    )
    assert metrics[-1].description == expected_gpu_reason


# ------------------------------------------------------- the additive set
def test_frequencies_are_added_for_the_database():
    m = translate()
    assert m["cpu.frequency.avg"].value == pytest.approx(3000.0)
    assert m["cpu.frequency.min"].value == pytest.approx(1200.0)
    assert m["cpu.frequency.max"].value == pytest.approx(3800.0)
    assert m["cpu.frequency.avg"].unit == "MHz"
    assert m["cpu.frequency.avg"].source == "ovperf-collector", "cpu.frequency.avg"
    # The per-sample min/mean/max series are represented by the figures above.
    assert not any(name.startswith("cpu.frequency_mhz.") for name in m)

    assert m["gpu.clock.sm.avg"].value == pytest.approx(1800.0)
    assert m["gpu.clock.sm.max"].value == pytest.approx(2100.0)
    assert m["gpu.clock.sm.avg"].source == "ovperf-collector", "gpu.clock.sm.avg"

    assert m["gpu.memory.utilization.avg"].value == pytest.approx(25.0)
    assert m["gpu.memory.utilization.max"].value == pytest.approx(50.0)
    assert m["gpu.memory.utilization.avg"].source == "ovperf-collector", "gpu.memory.utilization.avg"


def test_everything_else_passes_through_under_a_stable_name():
    m = translate()
    # Per-GPU series carry the NVML index, not the bus id.
    assert m["gpu0.sm_occupancy_ratio.avg"].value == pytest.approx(0.3)
    assert m["gpu0.sm_occupancy_ratio.p95"].unit == "ratio"
    assert m["gpu0.clock_sm_mhz.max"].value == pytest.approx(2100.0)
    assert m["scope.render.duration_ms.p95"].value == pytest.approx(12.0)
    assert m["scope.render.duration_ms.sample_count"].value == 200
    # The CPU-seconds series are represented by cpu.process.{user,system,total}
    # from the edge snapshots, so they do not pass through a second time.
    assert not any(name.startswith("cpu.process.user_s") for name in m)
    # Per-pid series have no stable identity across runs and are dropped.
    assert not any("pid4242" in name for name in m)
    # Series already represented by a standard metric are not repeated.
    assert "process.tree.rss_bytes.avg" not in m
    assert "cpu.process.utilization_ratio.avg" not in m
    # Generic utilization remains visible because its source can change
    # during a window; standard metrics use only the explicit NVML alias.
    assert m["gpu0.utilization_ratio.avg"].value == pytest.approx(0.4)

    # A counter reports its movement, not a mean of a staircase.
    assert m["process.io.write_bytes.delta"].value == pytest.approx(80.0)
    assert m["process.io.write_bytes.final"].value == pytest.approx(90.0)
    assert "process.io.write_bytes.avg" not in m
    assert m["process.io.write_bytes.delta"].source == "ovperf-collector"


def test_frame_rate_is_reported_beside_the_interval():
    # The collector's summary carries `hz` for a frame-tick series: frames over
    # the summed intervals of the window. A dashboard wants that number, not
    # the interval it would have to invert.
    m = by_name(metrics_from_summary(SUMMARY, HARDWARE))
    assert m["rate.frame.interval_ms.avg"].value == 20.0
    assert m["rate.frame.fps"].value == 62.5
    assert m["rate.frame.fps"].unit == "fps"
    assert m["rate.frame.fps"].source == "ovperf-collector"
    # An older document without `hz` falls back to the reciprocal mean.
    older = {"rate.frame.interval_ms": entry(mean=25.0, mx=30.0, mn=20.0, n=40,
                                            unit="ms", kind="duration")}
    assert by_name(metrics_from_summary(older, HARDWARE))["rate.frame.fps"].value == 40.0
    # A scope duration is not a cadence and gets no rate.
    assert "scope.render.fps" not in m


@pytest.mark.parametrize("memory_series", ["memory_utilization_ratio", "nvml_memory_utilization_ratio"])
def test_a_null_statistic_cannot_take_the_standard_metrics_down(memory_series):
    """Seen on a real render: NVML returned a NaN for one GPU series, the
    collector exported its mean as JSON null, and a sum over the GPU entries
    raised, losing every standard metric of that test. The series is left out
    and counted; everything else is produced as usual."""
    summary = dict(SUMMARY)
    poisoned_name = f"gpu.0000:09:00.0.{memory_series}"
    poisoned = dict(SUMMARY[poisoned_name])
    poisoned["mean"] = None
    summary[poisoned_name] = poisoned
    nan_clock = dict(SUMMARY["gpu.0000:09:00.0.clock_sm_mhz"])
    nan_clock["max"] = float("nan")
    summary["gpu.0000:09:00.0.clock_sm_mhz"] = nan_clock
    m = by_name(metrics_from_summary(summary, HARDWARE, wall_time=4.0,
                                     cpu_start=CPU_START, cpu_end=CPU_END))
    assert LEGACY_NAMES <= set(m)
    assert m["gpu.available"].value is True
    assert m["gpu.utilization.avg"].value == pytest.approx(40.0)
    assert f"gpu0.{memory_series}.avg" not in m
    if memory_series == "memory_utilization_ratio":
        # A bad generic series cannot poison the valid explicit NVML alias.
        assert m["gpu.memory.utilization.avg"].value == pytest.approx(25.0)
        assert m["gpu.memory.utilization.max"].value == pytest.approx(50.0)
    else:
        # A valid generic series cannot replace a bad authoritative alias.
        assert "gpu.memory.utilization.avg" not in m
        assert "gpu.memory.utilization.max" not in m
        assert m["gpu0.memory_utilization_ratio.avg"].value == pytest.approx(0.25)
    assert "gpu.clock.sm.avg" not in m
    assert "gpu0.clock_sm_mhz.avg" not in m
    assert m["cpu.frequency.avg"].value == pytest.approx(3000.0)  # the rest is unaffected
    assert m["ovperf.collector.non_finite_series"].value == 2
    assert poisoned_name in m["ovperf.collector.non_finite_series"].description
    assert "gpu.0000:09:00.0.clock_sm_mhz" in m["ovperf.collector.non_finite_series"].description
    assert m["ovperf.collector.non_finite_series"].source == "ovperf-collector"


def test_a_null_statistic_in_a_standard_series_reports_unavailable_not_a_crash():
    summary = dict(SUMMARY)
    poisoned_name = "gpu.0000:09:00.0.nvml_utilization_ratio"
    poisoned = dict(SUMMARY[poisoned_name])
    poisoned["mean"] = None
    summary[poisoned_name] = poisoned
    m = by_name(metrics_from_summary(summary, HARDWARE))
    assert m["gpu.available"].value is False
    assert "gpu.utilization.avg" not in m
    assert "gpu.utilization.max" not in m
    assert "gpu0.nvml_utilization_ratio.avg" not in m
    assert m["gpu0.utilization_ratio.avg"].value == pytest.approx(0.4)
    assert m["ovperf.collector.non_finite_series"].value == 1
    assert poisoned_name in m["ovperf.collector.non_finite_series"].description
    assert m["process.memory.rss.avg"].value == pytest.approx(300.0)


def test_a_series_with_no_samples_is_not_reported():
    m = by_name(metrics_from_summary({"scope.idle.duration_ms": entry(n=0)}, {}))
    assert not any(name.startswith("scope.idle") for name in m)


def test_stable_name_helpers() -> None:
    bus_index = collector._bus_index(HARDWARE, SUMMARY)
    assert bus_index == {"0000:09:00.0": 0}
    assert collector.stable_name("gpu.0000:09:00.0.clock_sm_mhz", bus_index) == "gpu0.clock_sm_mhz"
    assert collector.stable_name("gpu.0000:09:00.0.process.pid7.memory_bytes", bus_index) is None
    assert collector.stable_name("cpu.frequency_mhz.max", bus_index) == "cpu.frequency_mhz.max"


@pytest.mark.parametrize("hz, expected", [
    (None, 40.0), ("62.5", 40.0), (float("nan"), 40.0),
    (0.0, 40.0), (-1.0, 40.0), (float("-inf"), 40.0),
    (float("inf"), float("inf")), (62.5, 62.5), (10**400, 10**400),
], ids=["missing", "string", "nan", "zero", "negative", "negative_infinity", "infinity", "positive", "large_integer"])
def test_frame_rate_fallback_preserves_nan_and_infinity_behavior(hz, expected):
    sample = entry(mean=25.0)
    sample["hz"] = hz
    metrics = by_name(metrics_from_summary({"rate.frame.interval_ms": sample}))
    assert metrics["rate.frame.fps"].value == expected


def test_gpu_name_mapping_keeps_ascii_pci_function_grammar():
    ascii_match = collector._GPU_DEVICE_RE.fullmatch("gpu.0000:09:00.0.clock_sm_mhz")
    unicode_match = collector._GPU_DEVICE_RE.fullmatch("gpu.0000:09:00.٠.clock_sm_mhz")
    assert ascii_match.groupdict() == {"bus": "0000:09:00.0", "rest": "clock_sm_mhz"}
    assert unicode_match.groupdict() == {"bus": "0000:09:00", "rest": "٠.clock_sm_mhz"}
    # Without the hardware document the bus ids are indexed in sorted order.
    assert collector._bus_index(None, {"gpu.b.x": {}, "gpu.a.x": {}}) == {"a": 0, "b": 1}


def test_counter_classification_uses_explicit_kind_and_legacy_names() -> None:
    assert collector.is_counter("anything", {"kind": "counter"})
    assert not collector.is_counter("process.io.write_bytes", {"kind": "gauge"})
    assert collector.is_counter("process.io.write_bytes")


# -------------------------------------------------------------- windows API
class FakeCollector:
    """Enough of ovperf_collector for CollectorWindows."""

    def __init__(self, running=True):
        self.running = running
        self.next_id = 1
        self.begun: list[tuple[int, str]] = []
        self.ended: list[int] = []
        self.summaries: dict[int, dict] = {}

    def session_begin(self, name):
        if not self.running:
            return 0
        session = self.next_id
        self.next_id += 1
        self.begun.append((session, name))
        return session

    def session_end(self, session):
        self.ended.append(session)

    def summary(self, session=0):
        return self.summaries.get(session, {"process.tree.rss_bytes": entry(mean=MIB, mx=MIB, n=1)})


def test_collector_windows_follow_the_memory_tracker_contract():
    fake = FakeCollector()
    windows = CollectorWindows(fake)
    field = windows.start_window("after first frame", started_at=12.5)
    assert field == "after_first_frame"
    assert fake.begun == [(1, "after_first_frame")]
    with pytest.raises(ValueError):
        windows.start_window("after_first_frame")
    with pytest.raises(KeyError):
        windows.stop_window("never_started")
    windows.stop_window(field, stopped_at=13.5)
    assert fake.ended == [1]
    with pytest.raises(ValueError):
        windows.stop_window(field)
    with windows.window("steady", gpu=False) as name:
        assert name == "steady"
    assert fake.ended == [1, 2]
    windows.start_window("left_open")
    summaries = windows.close()
    # Every window is closed by close(), in the order they were opened.
    assert fake.ended == [1, 2, 3]
    assert [w.name for w in summaries] == ["after_first_frame", "steady", "left_open"]
    assert summaries[1].gpu_enabled is False
    with pytest.raises(RuntimeError):
        windows.start_window("after_close")


def test_collector_windows_report_unavailable_when_the_collector_is_not_running():
    windows = CollectorWindows(FakeCollector(running=False))
    windows.start_window("w")
    [summary] = windows.close()
    assert summary.summary == {}
    m = by_name(metrics_from_summary({}, {}, windows=[summary]))
    assert m["process.memory.rss.window.w.available"].value is False


def test_mgpu_memory_survives_missing_utilization_and_identity_is_mapped():
    hardware = {"gpus": [
        {"index": 1, "pci_bus_id": "0000:01:00.0", "uuid": "GPU-A"},
        {"index": 0, "pci_bus_id": "0000:02:00.0", "uuid": "GPU-B"},
    ]}
    summary = {
        "gpu.0000:01:00.0.nvml_utilization_ratio": entry(.5, .8, n=5),
        "gpu.0000:02:00.0.memory.used_bytes": entry(100 * MIB, 200 * MIB, n=5),
    }
    result = {m.name: m for m in metrics_from_summary(summary, hardware)}
    assert result["gpu.memory.used.avg"].value == 100
    assert result["gpu.utilization.avg"].value == 50
    assert result["gpu1.identity"].value == "GPU-A"
    assert result["gpu0.identity"].value == "GPU-B"
    assert result["gpu.utilization.coverage_complete"].value is False
    assert result["gpu.memory.used.coverage_complete"].value is False
    summary.pop("gpu.0000:01:00.0.nvml_utilization_ratio")
    result = {m.name: m for m in metrics_from_summary(summary, hardware)}
    assert result["gpu.memory.used.max"].value == 200
    assert result["gpu.available"].value is False


@pytest.mark.parametrize("prefix", ["gpu.0", "gpu.0000:09:00.0", "gpu.GPU-A"])
@pytest.mark.parametrize("physical", [None, entry(mean=100 * MIB, mx=120 * MIB, n=3, unit="B")])
def test_mig_memory_does_not_supply_whole_gpu_or_window_metrics(prefix, physical):
    summary = {
        f"{prefix}.mig0.memory.used_bytes": entry(mean=40 * MIB, mx=50 * MIB, n=4, unit="B"),
        f"{prefix}.mig2.memory.used_bytes": entry(mean=60 * MIB, mx=80 * MIB, n=5, unit="B"),
    }
    if physical is not None:
        summary[f"{prefix}.memory.used_bytes"] = physical
    window = WindowSummary("measure", False, True, summary)
    metrics = by_name(metrics_from_summary(summary, windows=[window]))

    if physical is None:
        assert "gpu.memory.used.avg" not in metrics
        assert "gpu.memory.used.max" not in metrics
        assert metrics["gpu.memory.used.window.measure.available"].value is False
        assert "gpu.memory.used.window.measure.sample_count" not in metrics
        assert "gpu.memory.used.window.measure.avg" not in metrics
        assert "gpu.memory.used.window.measure.max" not in metrics
    else:
        for name in ("gpu.memory.used", "gpu.memory.used.window.measure"):
            assert metrics[f"{name}.avg"].value == pytest.approx(100)
            assert metrics[f"{name}.max"].value == pytest.approx(120)
            assert metrics[f"{name}.avg"].unit == "MiB"
        assert metrics["gpu.memory.used.window.measure.sample_count"].value == 3


@pytest.mark.parametrize("prefix", ["gpu.0", "gpu.0000:09:00.0", "gpu.GPU-A"])
def test_mig_memory_is_preserved_as_per_slice_additive_metrics(prefix):
    summary = {
        f"{prefix}.mig0.memory.used_bytes": entry(mean=40 * MIB, mx=50 * MIB, n=4, unit="B"),
        f"{prefix}.mig2.memory.used_bytes": entry(mean=60 * MIB, mx=80 * MIB, n=5, unit="B"),
    }
    hardware = {"gpu_devices": {"selection_mode": "explicit", "devices": [
        {"nvml_index": 2, "id": "GPU-A", "series_prefix": prefix},
    ]}}
    metrics = by_name(metrics_from_summary(summary, hardware))

    for index, mean, peak, count in ((0, 40, 50, 4), (2, 60, 80, 5)):
        name = f"gpu2.mig{index}.memory.used_bytes"
        for stat, value in (("avg", mean * MIB), ("max", peak * MIB), ("p95", mean * MIB)):
            metric = metrics[f"{name}.{stat}"]
            assert metric.value == value
            assert metric.unit == "B"
            assert metric.source == "ovperf-collector"
        assert metrics[f"{name}.sample_count"].value == count
    assert metrics["gpu.memory.used.contributing_devices"].value == ""
    assert metrics["gpu.memory.used.coverage_complete"].value is False


@pytest.mark.parametrize("pci", ["0000:01:00.0", None])
@pytest.mark.parametrize("prefixes", [("gpu.GPU-B", "gpu.GPU-A"), ("gpu.0", "gpu.1")])
def test_manifest_maps_aliases_and_sources_when_pci_is_shared_or_unavailable(pci, prefixes):
    hardware = {"gpus": [
        {"index": 1, "pci_bus_id": pci, "uuid": "GPU-A", "utilization_source": "gpm"},
        {"index": 0, "pci_bus_id": pci, "uuid": "GPU-B", "utilization_source": "utilization_rates"},
    ], "gpu_devices": {"selection_mode": "explicit", "devices": [
        {"nvml_index": 0, "id": "GPU-B", "series_prefix": prefixes[0], "pci_bus_id": pci},
        {"nvml_index": 1, "id": "GPU-A", "series_prefix": prefixes[1], "pci_bus_id": pci},
    ]}}
    summary = {f"{prefix}.{suffix}": entry(mean=value, mx=value)
               for prefix, value in ((prefixes[1], 0.1), (prefixes[0], 0.2))
               for suffix in ("nvml_utilization_ratio", "memory.used_bytes", "clock_sm_mhz")}
    result = by_name(metrics_from_summary(summary, hardware))
    assert result["gpu1.identity"].value == "GPU-A"
    assert result["gpu0.identity"].value == "GPU-B"
    assert result["gpu1.utilization_source"].value == "gpm"
    assert result["gpu0.utilization_source"].value == "utilization_rates"
    assert result["gpu1.clock_sm_mhz.avg"].value == 0.1
    assert result["gpu0.clock_sm_mhz.avg"].value == 0.2
    assert result["gpu.memory.used.coverage_complete"].value is True


@pytest.mark.parametrize("contributors", [[], ["0"], ["0", "1"]])
def test_gpu_coverage_metrics_can_be_recorded_as_scalars(tmp_path, contributors):
    from ovperf.recording import PerfRecorder

    hardware = {"gpu_devices": {"selection_mode": "explicit", "devices": [
        {"nvml_index": i, "id": f"GPU-{i}", "series_prefix": f"gpu.{i}"}
        for i in range(2)
    ]}}
    summary = {f"gpu.{device}.{suffix}": entry(mean=1, mx=1)
               for device in contributors
               for suffix in ("nvml_utilization_ratio", "memory.used_bytes")}
    metrics = metrics_from_summary(summary, hardware)
    recorder = PerfRecorder("coverage", tmp_path, tmp_path)
    for metric in metrics:
        recorder.record_metric(metric.name, metric.value, metric.unit)
    result = by_name(recorder.metrics)
    for name in ("utilization", "memory.used"):
        assert result[f"gpu.{name}.contributing_devices"].value == ",".join(contributors)
        assert result[f"gpu.{name}.coverage_complete"].value is (len(contributors) == 2)


def test_an_apple_gpu_keeps_the_standard_names_and_states_its_own_definitions():
    # An Apple GPU has no NVML: its utilization is the active residency of
    # its performance states and its memory is unified system memory. The
    # NVML-defined trend metrics stay absent, and the ones that carry an Apple
    # value say what it is.
    summary = {
        "gpu.0.utilization_ratio": entry(mean=0.5, mx=0.9, n=4, unit="ratio"),
        "gpu.0.memory.used_bytes": entry(mean=2048 * MIB, mx=3072 * MIB, n=40, unit="B"),
        "gpu.0.clock_sm_mhz": entry(mean=600.0, mx=1380.0, mn=338.0, n=4, unit="MHz"),
    }
    hardware = {
        "os": {"id": "macos"},
        "gpus": [{"name": "Apple M3 Pro", "index": 0, "pci_bus_id": None, "utilization_source": "ioreport"}],
        "cpu": {"effective_cores": 12.0},
        "capability": {"nvml": False, "nvml_error": "NVML is not available on macOS",
                       "gpu_utilization_source": "ioreport"},
    }

    metrics = by_name(metrics_from_summary(summary, hardware))

    assert metrics["gpu.available"].value is False
    assert "gpu<N>" in metrics["gpu.available"].description
    assert "gpu.utilization.avg" not in metrics and "gpu.utilization.max" not in metrics
    assert metrics["gpu.memory.used.avg"].value == 2048
    assert metrics["gpu.memory.used.max"].value == 3072
    for name in ("gpu.memory.used.avg", "gpu.memory.used.max"):
        assert "Apple GPU" in metrics[name].description
        assert "VRAM in use" not in metrics[name].description
    assert metrics["gpu.clock.sm.avg"].value == 600.0
    assert "Apple GPU" in metrics["gpu.clock.sm.avg"].description
    assert "SM clock" not in metrics["gpu.clock.sm.max"].description
    assert metrics["gpu0.utilization_ratio.avg"].value == 0.5

    # The same series from NVML keep the established wording.
    nvidia = by_name(metrics_from_summary(SUMMARY, HARDWARE))
    assert "VRAM in use" in nvidia["gpu.memory.used.avg"].description
    assert "SM clock" in nvidia["gpu.clock.sm.avg"].description


def test_numeric_gpu_labels_keep_their_index_without_hardware_metadata():
    summary = {"gpu.3.clock_sm_mhz": {"n": 4, "mean": 1500.0, "min": 1400.0, "max": 1600.0, "p95": 1590.0, "unit": "mhz"}}

    names = {metric.name for metric in collector.metrics_from_summary(summary, None)}

    assert "gpu3.clock_sm_mhz.avg" in names
    assert not any(name.startswith("gpu0.") for name in names)


def test_sampled_system_cpu_fallback_says_how_it_was_measured():
    summary = {"cpu.system.utilization_ratio": {"n": 20, "mean": 0.25, "min": 0.1, "max": 0.4, "p95": 0.35, "unit": "ratio"}}

    [metric] = [m for m in collector.metrics_from_summary(summary, None, gpu_enabled=False)
                if m.name == "cpu.system.utilization"]

    assert metric.value == pytest.approx(25.0)
    assert "sampled" in metric.description
