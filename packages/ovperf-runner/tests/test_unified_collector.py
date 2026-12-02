# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runner ownership and unavailable-data contracts for collector 0.3.

Native acquisition is replaced at its module boundary; the report assembly,
configuration checks, hardware mapping and cleanup are the production code.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from ovperf import collector as adapter
from ovperf import hardware
from ovperf import plugin as plugin_module
from ovperf.plugin import OvPerfPlugin


REQUIRED = (
    "process.tree.rss_bytes",
    "gpu.nvml_utilization_ratio",
    "gpu.nvml_memory_utilization_ratio",
)


class NativeCollector:
    SUPPORTED = True
    OK = 0
    API_ERROR_ALREADY_RUNNING = 3

    def __init__(self, *, initialized=False, collecting=False, missing=()):
        self.references = int(initialized)
        self.captures = int(collecting)
        self.calls = []
        self.selection = {
            name: {"enabled": name not in missing, "hz": 10.0}
            for name in REQUIRED
        }
        self.cpu_reads = 0
        self.next_session = 1
        self.fail_start = False

    def get_version(self):
        return (0, 3, 0)

    def get_last_error(self):
        return "native start failure"

    def init(self, **options):
        self.calls.append(("init", options))
        already = bool(self.references)
        self.references += 1
        return self.API_ERROR_ALREADY_RUNNING if already else self.OK

    def is_initialized(self):
        return bool(self.references)

    def is_collecting(self):
        return bool(self.captures)

    def start_collection(self):
        self.calls.append(("start_collection",))
        if self.fail_start:
            return 1
        already = bool(self.captures)
        self.captures += 1
        return self.API_ERROR_ALREADY_RUNNING if already else self.OK

    def stop_collection(self):
        self.calls.append(("stop_collection",))
        assert self.captures > 0, "released another owner's collection"
        self.captures -= 1
        return self.OK

    def shutdown(self):
        self.calls.append(("shutdown",))
        assert self.references > 0, "released another owner's initialization"
        self.references -= 1
        return self.OK

    def snapshot(self, mode="fresh"):
        self.calls.append(("snapshot", mode))
        return {
            "schema": "ovperf_collector.snapshot.v1",
            "timestamp": 100.0,
            "metrics": {},
            "selection": self.selection,
        }

    def read_cpu_seconds(self):
        self.cpu_reads += 1
        return {
            "user": float(self.cpu_reads), "system": 0.0,
            "children_user": float(self.cpu_reads), "children_system": 0.0,
        }

    def read_system_cpu(self):
        return (100 * self.cpu_reads, 50 * self.cpu_reads)

    def session_begin(self, name):
        self.calls.append(("session_begin", name))
        if not self.captures:
            return 0
        result = self.next_session
        self.next_session += 1
        return result

    def session_end(self, session):
        self.calls.append(("session_end", session))

    def summary(self, session=0):
        self.calls.append(("summary", session))
        return {
            "process.tree.rss_bytes": {
                "n": 2, "mean": 4 * adapter.MIB, "min": 3 * adapter.MIB,
                "max": 5 * adapter.MIB, "p50": 4 * adapter.MIB,
                "p95": 5 * adapter.MIB, "p99": 5 * adapter.MIB,
                "unit": "B", "kind": "gauge",
            }
        }

    def hardware_info(self):
        return {"gpus": [], "capability": {"nvml": False}}


@pytest.fixture
def native(monkeypatch):
    result = NativeCollector()
    monkeypatch.setitem(sys.modules, "ovperf_collector", result)
    monkeypatch.setattr(adapter, "unavailable_reason", lambda: None)

    def forbidden_legacy(*_args, **_kwargs):
        raise AssertionError("a second resource sampler must never start")

    monkeypatch.setattr(plugin_module, "MetricSession", forbidden_legacy, raising=False)
    monkeypatch.delenv("OVPERF_METRICS_BACKEND", raising=False)
    monkeypatch.delenv("OVPERF_DISABLE_COLLECTOR", raising=False)
    return result


def finish_test(plugin, during=None):
    item = SimpleNamespace(nodeid="test_example.py::test_example", name="test_example")
    plugin.pytest_runtest_setup(item)
    if during is not None:
        during(item)
    item._ovperf_recorder.record_metric("workload.answer", 42, "count")
    item._ovperf_phase_reports = [
        SimpleNamespace(when="call", outcome="passed", duration=0.25,
                        failed=False, skipped=False, passed=True)
    ]
    plugin._finish_item(item)
    plugin._finish_item(item)
    assert len(plugin.results) == 1
    return item, {entry["name"]: entry for entry in plugin.results[0]["metrics"]}


def test_plugin_starts_and_stops_its_collection_explicitly(tmp_path, native):
    _item, metrics = finish_test(OvPerfPlugin(report_dir=tmp_path))

    calls = [call[0] for call in native.calls]
    assert calls.index("init") < calls.index("start_collection") < calls.index("session_begin")
    assert calls.index("session_end") < calls.index("stop_collection") < calls.index("shutdown")
    assert native.references == native.captures == 0
    assert metrics["cpu.process.total"]["value"] == pytest.approx(2.0)
    assert metrics["process.memory.rss.avg"]["value"] == 4.0
    assert metrics["workload.answer"]["value"] == 42
    assert metrics["ovperf.metrics_backend"]["value"] == "ovperf-collector"


@pytest.mark.parametrize("interval, expected_hz", [(None, 10.0), (0.25, 4.0), (2.0, 0.5)])
def test_gpu_sample_interval_configures_collector_rates(tmp_path, native, interval, expected_hz):
    options = {} if interval is None else {"gpu_sample_interval": interval}
    finish_test(OvPerfPlugin(report_dir=tmp_path, **options))

    init_options = next(call[1] for call in native.calls if call[0] == "init")
    assert init_options["metrics"]["gpu.*"] == {"hz": expected_hz}
    assert init_options["metrics"]["gpu.clock_events.*"] == {"hz": min(2.0, expected_hz)}


def test_compatible_existing_owner_keeps_its_capture_and_reference(tmp_path, native):
    native.references = native.captures = 1
    _item, metrics = finish_test(OvPerfPlugin(report_dir=tmp_path))

    assert native.references == native.captures == 1
    assert ("snapshot", "latest") in native.calls
    assert metrics["ovperf.metrics_backend"]["value"] == "ovperf-collector"
    assert metrics["process.memory.rss.avg"]["value"] == 4.0


def test_incompatible_owner_reports_unavailable_without_a_second_sampler(tmp_path, native):
    native.references = native.captures = 1
    native.selection["process.tree.rss_bytes"]["enabled"] = False
    _item, metrics = finish_test(OvPerfPlugin(report_dir=tmp_path))

    assert native.references == native.captures == 1
    assert not any(call[0] == "start_collection" for call in native.calls)
    assert metrics["ovperf.metrics_backend"]["value"] == "unavailable"
    assert "process.tree.rss_bytes" in metrics["ovperf.metrics_backend"]["description"]
    assert metrics["process.memory.rss.available"]["value"] is False
    assert "process.memory.rss.avg" not in metrics
    assert metrics["workload.answer"]["value"] == 42


def test_missing_collector_keeps_workload_metrics_and_unavailable_windows(tmp_path, native, monkeypatch):
    monkeypatch.setattr(adapter, "unavailable_reason", lambda: "collector native library missing")
    times = iter([100.0, 100.25])
    monkeypatch.setattr(plugin_module.time, "perf_counter", lambda: next(times))

    def during(item):
        with item._ovperf_memory_tracker.window("steady"):
            pass

    item, metrics = finish_test(OvPerfPlugin(report_dir=tmp_path), during=during)

    assert metrics["ovperf.metrics_backend"]["value"] == "unavailable"
    assert "native library missing" in metrics["ovperf.metrics_backend"]["description"]
    assert metrics["workload.answer"]["value"] == 42
    assert metrics["process.memory.rss.available"]["value"] is False
    assert metrics["process.memory.rss.window.steady.available"]["value"] is False
    assert metrics["gpu.memory.used.window.steady.available"]["value"] is False
    assert "cpu.process.total" not in metrics
    assert metrics["wall_time"]["value"] == pytest.approx(0.25)
    assert metrics["wall_time"]["unit"] == "s"
    assert native.calls == []
    assert item._ovperf_memory_tracker is not None


def test_start_failure_releases_initialization_without_stopping_another_capture(tmp_path, native):
    native.fail_start = True
    _item, metrics = finish_test(OvPerfPlugin(report_dir=tmp_path))

    assert native.references == native.captures == 0
    assert not any(call[0] == "stop_collection" for call in native.calls)
    assert metrics["ovperf.metrics_backend"]["value"] == "unavailable"
    assert "native start failure" in metrics["ovperf.metrics_backend"]["description"]


def test_hardware_gpu_identity_uses_collector_without_starting_collection(native, monkeypatch):
    monkeypatch.setattr(hardware.shutil, "which", lambda _name: None)
    native.hardware_info = lambda: {
        "gpus": [{"index": 2, "name": "Example GPU", "uuid": "private-device-id",
                  "total_memory_bytes": 8 * 1024**3}],
        "software": {"driver": "600.1"}, "capability": {"nvml": True},
    }

    details = hardware._collect_gpu_details()

    assert details == {
        "available": True, "source": "ovperf-collector", "error": None,
        "gpus": [{"index": 2, "name": "Example GPU", "driver_version": "600.1",
                  "memory_total_mib": 8192}],
    }
    assert native.calls == []
