# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which sampler the plugin puts behind the standard metrics, and what the
report says about it.

The collector is faked at the module boundary so these run anywhere; the real
one is exercised end to end by tools/collector_smoke in CI.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import types
from types import SimpleNamespace

import pytest

from ovperf import collector as adapter
from ovperf import plugin as plugin_module
from ovperf.recording import PerfRecorder
from ovperf.plugin import (
    COLLECTOR_RUN_ARTIFACT_ENV,
    OvPerfPlugin,
)

MIB = 1024.0 * 1024.0


class FakeReport:
    def __init__(self, when, outcome, duration=0.1):
        self.when, self.outcome, self.duration = when, outcome, duration
        self.longreprtext, self.longrepr = "", None

    failed = property(lambda self: self.outcome == "failed")
    skipped = property(lambda self: self.outcome == "skipped")
    passed = property(lambda self: self.outcome == "passed")


def entry(mean=0.0, mx=0.0, mn=0.0, n=1, unit=""):
    return {"n": n, "mean": mean, "min": mn, "max": mx, "p50": mean, "p95": mean,
            "p99": mean, "unit": unit, "kind": "gauge"}


def fake_collector_module(*, init_rc=0, whole_run_rss_mib=None):
    """A stand-in ovperf_collector: records calls, returns a plausible summary."""
    mod = types.ModuleType("ovperf_collector")
    mod.SUPPORTED = True
    mod.OK = 0
    mod.API_ERROR_ALREADY_RUNNING = 3
    mod.calls = []
    cpu = iter([
        {"user": 1.0, "system": 0.5, "children_user": 0.0, "children_system": 0.0},
        {"user": 2.0, "system": 1.0, "children_user": 1.0, "children_system": 0.5},
    ])
    mod.get_version = lambda: (0, 3, 0)
    mod.get_last_error = lambda: "nope"
    mod.read_cpu_seconds = lambda: next(cpu)
    system_cpu = iter([(1000, 500), (1200, 550)])
    mod.read_system_cpu = lambda: next(system_cpu)
    mod.start_collection = lambda: mod.calls.append(("start_collection",)) or 0
    mod.stop_collection = lambda: mod.calls.append(("stop_collection",)) or 0
    mod.init = lambda **kw: mod.calls.append(("init", kw)) or init_rc
    mod.shutdown = lambda: mod.calls.append(("shutdown",)) or 0
    mod.next_session = 7

    def session_begin(name):
        session = mod.next_session
        mod.next_session += 1
        mod.calls.append(("session_begin", name, session))
        return session

    mod.session_begin = session_begin
    mod.session_end = lambda sid: mod.calls.append(("session_end", sid))

    def summary(session=0):
        mod.calls.append(("summary", session))
        rss_mib = (
            whole_run_rss_mib
            if session == 0 and whole_run_rss_mib is not None
            else 300
        )
        return {
            "process.tree.rss_bytes": entry(
                mean=rss_mib * MIB, mx=(rss_mib + 100) * MIB, n=5, unit="B"
            ),
            "process.memory.rss_bytes": entry(mean=100 * MIB, mx=100 * MIB, n=5, unit="B"),
            "cpu.frequency_mhz.mean": entry(
                mean=3000.0, mx=3200.0, mn=2800.0, n=2, unit="MHz"
            ),
            "gpu.0000:01:00.0.utilization_ratio": entry(
                mean=0.5, mx=0.8, n=9, unit="ratio"
            ),
            "gpu.0000:01:00.0.nvml_utilization_ratio": entry(
                mean=0.5, mx=0.8, n=9, unit="ratio"
            ),
            "gpu.0000:01:00.0.memory.used_bytes": entry(
                mean=2 * MIB, mx=3 * MIB, n=9, unit="B"
            ),
            "gpu.0000:01:00.0.clock_sm_mhz": entry(
                mean=1500.0, mx=1900.0, n=9, unit="MHz"
            ),
        }

    mod.summary = summary

    def export(path, session=0):
        mod.calls.append(("export", session))
        Path(path).write_text("{}", encoding="utf-8")
        return mod.OK

    mod.export = export
    mod.hardware_info = lambda: {
        "gpus": [{"index": 0, "pci_bus_id": "0000:01:00.0", "name": "fake"}],
        "cpu": {"effective_cores": 4.0},
        "capability": {"nvml": True},
    }
    return mod


@pytest.fixture
def fake_ovpc(monkeypatch):
    mod = fake_collector_module()
    monkeypatch.setitem(sys.modules, "ovperf_collector", mod)
    return mod


def run_one_test(plugin, item_name="test_sample"):
    item = SimpleNamespace(nodeid=f"tests/test_sample.py::{item_name}", name=item_name)
    plugin.pytest_runtest_setup(item)
    item._ovperf_recorder = PerfRecorder(
        item.nodeid, plugin.report_dir / "artifacts" / item_name, plugin.report_dir
    )
    item._ovperf_phase_reports = [
        FakeReport("setup", "passed"), FakeReport("call", "passed"), FakeReport("teardown", "passed"),
    ]
    plugin._finish_item(item)
    [result] = plugin.results
    return item, {m["name"]: m for m in result["metrics"]}


# ------------------------------------------------------------ collector
def test_collector_is_the_default_and_produces_the_legacy_names(tmp_path, fake_ovpc):
    plugin = OvPerfPlugin(report_dir=tmp_path)

    item, metrics = run_one_test(plugin)

    # The collector was explicitly started and released.
    assert [c[0] for c in fake_ovpc.calls] == [
        "init", "start_collection", "session_begin", "session_end",
        "stop_collection", "summary", "shutdown",
    ]
    assert fake_ovpc.calls[0][1]["component"] == "ovperf"
    assert fake_ovpc.calls[2][1:] == ("test_sample", 7)
    assert fake_ovpc.calls[5] == ("summary", 7)
    # The standard names, unprefixed, attributed to ovperf as before.
    for name in ("wall_time", "cpu.process.total", "cpu.process.utilization",
                 "process.memory.rss.avg", "gpu.utilization.avg", "gpu.memory.used.max"):
        assert name in metrics, name
        assert metrics[name]["source"] == "ovperf", name
    assert metrics["cpu.process.total"]["value"] == pytest.approx((2.0 - 1.0 + 1.0) + (1.0 - 0.5 + 0.5))
    assert metrics["process.memory.rss.avg"]["value"] == pytest.approx(300.0)
    assert metrics["gpu.utilization.avg"]["value"] == pytest.approx(50.0)
    # The additive set is there too, attributed to the collector.
    assert metrics["cpu.frequency.avg"]["source"] == "ovperf-collector"
    assert metrics["gpu.clock.sm.avg"]["value"] == pytest.approx(1500.0)
    assert metrics["gpu0.clock_sm_mhz.max"]["value"] == pytest.approx(1900.0)
    assert not any(name.startswith("collector.") for name in metrics)
    # And the report says who measured.
    assert metrics["ovperf.metrics_backend"]["value"] == "ovperf-collector"
    assert "description" not in metrics["ovperf.metrics_backend"]
    assert isinstance(item._ovperf_memory_tracker, adapter.CollectorWindows)


def test_every_test_keeps_a_collector_summary_artifact(tmp_path, fake_ovpc):
    plugin = OvPerfPlugin(report_dir=tmp_path)
    _item, metrics = run_one_test(plugin)
    [result] = plugin.results
    artifacts = {a["name"]: a for a in result["artifacts"]}
    assert "collector-summary" in artifacts
    path = tmp_path / artifacts["collector-summary"]["path"]
    document = json.loads(path.read_text())
    assert document["schema"] == "ovperf.collector_summary.v1"
    assert "process.tree.rss_bytes" in document["summary"]
    assert document["hardware"]["gpus"][0]["index"] == 0
    assert "collector-run" not in artifacts  # every sample only on request


def test_collector_init_preserves_tree_rss_and_nvml_busy_policy(tmp_path, fake_ovpc):
    run_one_test(OvPerfPlugin(report_dir=tmp_path))

    options = fake_ovpc.calls[0][1]
    assert options["gpm"] is False
    assert options["metrics"] == {
        "gpu.*": {"hz": 10.0},
        "gpu.clock_events.*": {"hz": 2.0},
        "gpu.temperature_c": {"hz": 2.0},
        "gpu.memory.temperature_c": {"hz": 2.0},
        "process.tree.rss_bytes": True,
        "gpu.nvml_utilization_ratio": True,
        "gpu.nvml_memory_utilization_ratio": True,
    }


def test_collector_scopes_summary_and_export_request_to_the_test(
    tmp_path, monkeypatch
):
    mod = fake_collector_module(whole_run_rss_mib=900)
    monkeypatch.setitem(sys.modules, "ovperf_collector", mod)
    monkeypatch.setenv(COLLECTOR_RUN_ARTIFACT_ENV, "1")

    plugin = OvPerfPlugin(report_dir=tmp_path)
    _item, metrics = run_one_test(plugin)

    assert metrics["process.memory.rss.avg"]["value"] == pytest.approx(300.0)
    assert ("summary", 7) in mod.calls
    assert ("summary", 0) not in mod.calls
    assert ("export", 7) in mod.calls
    assert ("session_end", 7) in mod.calls
    assert mod.calls.index(("session_end", 7)) < mod.calls.index(("summary", 7))
    [result] = plugin.results
    artifacts = {artifact["name"] for artifact in result["artifacts"]}
    assert "collector-run" in artifacts


def test_a_null_statistic_from_the_collector_keeps_the_standard_metrics(tmp_path, monkeypatch):
    mod = fake_collector_module()
    good = mod.summary()
    good["gpu.0000:01:00.0.clock_sm_mhz"]["mean"] = None  # what a NaN sample exports as
    mod.summary = lambda session=0: good
    monkeypatch.setitem(sys.modules, "ovperf_collector", mod)
    plugin = OvPerfPlugin(report_dir=tmp_path)
    _item, metrics = run_one_test(plugin)
    assert metrics["ovperf.metrics_backend"]["value"] == "ovperf-collector"
    assert metrics["process.memory.rss.avg"]["value"] == pytest.approx(300.0)
    assert metrics["gpu.utilization.avg"]["value"] == pytest.approx(50.0)
    assert "gpu.clock.sm.avg" not in metrics
    assert metrics["ovperf.collector.non_finite_series"]["value"] == 1


def test_a_teardown_failure_names_where_it_happened(tmp_path, monkeypatch):
    mod = fake_collector_module()
    def boom(session=0):
        raise RuntimeError("summary exploded")
    mod.summary = boom
    monkeypatch.setitem(sys.modules, "ovperf_collector", mod)
    plugin = OvPerfPlugin(report_dir=tmp_path)
    _item, metrics = run_one_test(plugin)
    marker = metrics["ovperf.metrics_backend"]
    assert marker["value"] == "unavailable"
    assert "RuntimeError: summary exploded" in marker["description"]
    assert " at test_plugin_metrics_backend.py:" in marker["description"]
    assert " in boom" in marker["description"]
    assert ("session_end", 7) in mod.calls
    assert ("shutdown",) in mod.calls  # the reference is still released


def test_memory_tracker_windows_go_to_the_collector(tmp_path, fake_ovpc):
    plugin = OvPerfPlugin(report_dir=tmp_path)
    item = SimpleNamespace(nodeid="tests/test_sample.py::test_w", name="test_w")
    plugin.pytest_runtest_setup(item)
    tracker = item._ovperf_memory_tracker
    with tracker.window("steady_state"):
        pass
    item._ovperf_phase_reports = [FakeReport("call", "passed")]
    plugin._finish_item(item)
    [result] = plugin.results
    metrics = {m["name"]: m for m in result["metrics"]}
    assert ("session_begin", "steady_state", 8) in fake_ovpc.calls
    assert ("session_end", 8) in fake_ovpc.calls
    assert metrics["process.memory.rss.window.steady_state.available"]["value"] is True
    assert metrics["process.memory.rss.window.steady_state.avg"]["value"] == pytest.approx(300.0)
    assert metrics["gpu.memory.used.window.steady_state.max"]["value"] == pytest.approx(3.0)


def test_gpu_disabled_is_passed_through_to_the_collector(tmp_path, fake_ovpc):
    plugin = OvPerfPlugin(report_dir=tmp_path, gpu_enabled=False)
    _item, metrics = run_one_test(plugin)
    assert fake_ovpc.calls[0][1]["gpu"] is False
    assert metrics["gpu.enabled"]["value"] is False
    assert "gpu.available" not in metrics


def test_items_the_plugin_did_not_set_up_carry_no_backend_row(tmp_path):
    plugin = OvPerfPlugin(report_dir=tmp_path)
    item = SimpleNamespace(nodeid="tests/test_sample.py::test_x", name="test_x",
                           _ovperf_phase_reports=[FakeReport("call", "passed")])
    plugin._finish_item(item)
    [result] = plugin.results
    assert [m["name"] for m in result["metrics"]] == ["execution_time_s"]


def test_init_failure_does_not_release_an_unacquired_reference(tmp_path, monkeypatch):
    mod = fake_collector_module(init_rc=1)
    monkeypatch.setitem(sys.modules, "ovperf_collector", mod)
    _item, metrics = run_one_test(OvPerfPlugin(report_dir=tmp_path))
    assert metrics["ovperf.metrics_backend"]["value"] == "unavailable"
    assert "init failed: nope" in metrics["ovperf.metrics_backend"]["description"]
    assert [call[0] for call in mod.calls] == ["init"]


def test_missing_test_session_releases_collection_and_initialization(tmp_path, monkeypatch):
    mod = fake_collector_module()
    mod.session_begin = lambda _name: 0
    monkeypatch.setitem(sys.modules, "ovperf_collector", mod)
    _item, metrics = run_one_test(OvPerfPlugin(report_dir=tmp_path))
    assert metrics["ovperf.metrics_backend"]["value"] == "unavailable"
    assert "session_begin failed" in metrics["ovperf.metrics_backend"]["description"]
    assert [call[0] for call in mod.calls] == [
        "init", "start_collection", "stop_collection", "shutdown",
    ]


def test_colliding_test_ids_get_their_own_artifact_folders(tmp_path, fake_ovpc):
    plugin = OvPerfPlugin(report_dir=tmp_path)
    folders = {}
    for nodeid in ("tests/test_x.py::test_x[a/b]", "tests/test_x.py::test_x[a_b]", "tests/test_x.py::test_x[a/b]"):
        item = SimpleNamespace(nodeid=nodeid, name=nodeid.rsplit("::", 1)[1])
        plugin.pytest_runtest_setup(item)
        folders.setdefault(nodeid, set()).add(item._ovperf_recorder.artifact_dir)
        item._ovperf_recorder.record_artifact("note", content=nodeid, filename="note.txt")
        item._ovperf_phase_reports = [FakeReport("setup", "passed"), FakeReport("call", "passed"),
                                      FakeReport("teardown", "passed")]
        plugin._finish_item(item)

    first, second = (folders[n] for n in ("tests/test_x.py::test_x[a/b]", "tests/test_x.py::test_x[a_b]"))
    assert len(first) == 1 and len(second) == 1  # one folder per nodeid, also when it runs again
    assert first != second
    # The first owner keeps the readable name existing readers rely on.
    assert next(iter(first)).name == "tests_test_x.py_test_x_a_b"
    for result in plugin.results:
        [note] = [a["path"] for a in result["artifacts"] if a["name"] == "note"]
        assert (tmp_path / note).read_text(encoding="utf-8") == result["nodeid"]


def test_test_ids_that_differ_only_in_case_get_their_own_artifact_folders(tmp_path, fake_ovpc):
    # Windows file systems ignore case, so these would share one folder there.
    plugin = OvPerfPlugin(report_dir=tmp_path)
    names = []
    for nodeid in ("tests/test_x.py::test_scene[Cube]", "tests/test_x.py::test_scene[cube]"):
        item = SimpleNamespace(nodeid=nodeid, name=nodeid.rsplit("::", 1)[1])
        plugin.pytest_runtest_setup(item)
        names.append(item._ovperf_recorder.artifact_dir.name)

    assert names[0] == "tests_test_x.py_test_scene_Cube"
    assert names[0].casefold() != names[1].casefold()


def test_long_test_ids_get_a_bounded_artifact_folder(tmp_path, fake_ovpc):
    plugin = OvPerfPlugin(report_dir=tmp_path)
    nodeid = "tests/test_x.py::test_x[" + "scene" * 80 + "]"
    item = SimpleNamespace(nodeid=nodeid, name="test_x")

    plugin.pytest_runtest_setup(item)

    name = item._ovperf_recorder.artifact_dir.name
    assert len(name) <= 200
    assert name != plugin_module.safe_name(nodeid)
