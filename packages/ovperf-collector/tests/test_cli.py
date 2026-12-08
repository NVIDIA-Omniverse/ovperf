# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import sys

import pytest

import ovperf_collector as pc


def invoke(*args, **env):
    return subprocess.run(
        [sys.executable, "-m", "ovperf_collector", *args],
        capture_output=True, text=True, env={**os.environ, **env}, timeout=30,
    )


def test_help_and_version_work_without_a_loadable_native_library(tmp_path):
    env = {"OVPC_LIBRARY": str(tmp_path / "missing")}
    help_text = invoke("--help", **env)
    assert help_text.returncode == 0, help_text.stderr
    assert all(name in help_text.stdout for name in ("settings", "metrics", "snapshot"))
    version = invoke("--version", **env)
    assert version.returncode == 0 and pc.__version__ in version.stdout
    failure = invoke("metrics", "--json", **env)
    if pc.SUPPORTED:
        assert failure.returncode == 1 and failure.stdout == ""
        assert "OVPC_LIBRARY" in failure.stderr and "Traceback" not in failure.stderr


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux benchmark settings")
def test_settings_query_uses_native_fields_and_opt_in_details():
    basic = invoke("settings", "--json", OVPC_BENCHMARK_DETAILS="0")
    assert basic.returncode == 0, basic.stderr
    assert set(json.loads(basic.stdout)) == {"cpufreq_governors", "idle_governor", "clocksource"}
    detailed = invoke("settings", "--details", "--json", OVPC_BENCHMARK_DETAILS="0")
    assert detailed.returncode == 0, detailed.stderr
    assert {"numa", "gpu_irq_effective_cpus"} <= json.loads(detailed.stdout).keys()
    assert "clocksource" in invoke("settings").stdout


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux benchmark settings")
@pytest.mark.parametrize(("options", "env", "expect_gpu"), [
    ([], "0", False), (["--details"], "0", True), ([], "1", True),
])
def test_settings_queries_gpu_only_for_irq_placement(options, env, expect_gpu, monkeypatch):
    from unittest.mock import Mock

    from ovperf_collector.__main__ import main

    initialize = Mock(return_value=pc.API_SUCCESS)
    shutdown = Mock()
    monkeypatch.setenv("OVPC_BENCHMARK_DETAILS", env)
    monkeypatch.setattr(pc, "init", initialize)
    monkeypatch.setattr(pc, "shutdown", shutdown)
    monkeypatch.setattr(pc, "hardware_info", lambda: {"benchmark_settings": {}})
    assert main(["settings", "--json", *options]) == 0
    initialize.assert_called_once()
    assert initialize.call_args.kwargs["gpu"] is expect_gpu
    shutdown.assert_called_once_with()


@pytest.mark.skipif(not pc.SUPPORTED, reason="native metrics")
def test_metrics_lists_the_native_catalog():
    result = invoke("metrics", "--json")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == pc.available_metrics()
    assert "process.memory.rss_bytes" in invoke("metrics").stdout


@pytest.mark.skipif(not pc.SUPPORTED, reason="native metrics")
def test_snapshot_reads_only_the_requested_metrics():
    names = {"process.memory.rss_bytes", "cpu.process.user_s"}
    result = invoke("snapshot", "--metric", "process.memory.rss_bytes", "--metric", "cpu.process.user_s", "--json")
    assert result.returncode == 0, result.stderr
    point = json.loads(result.stdout)
    assert point["mode"] == "fresh"
    assert point["gpu_devices"]["selection_mode"] == "disabled"
    assert {key for key, rule in point["selection"].items() if rule["enabled"]} == names
    assert point["metrics"]["process.memory.rss_bytes"]["available"]
    assert "process.memory.rss_bytes" in invoke("snapshot", "--metric", "process.memory.rss_bytes").stdout


@pytest.mark.skipif(not pc.SUPPORTED, reason="native metrics")
def test_unknown_metric_is_a_usage_error():
    result = invoke("snapshot", "--metric", "typo", "--json")
    assert result.returncode == 2 and result.stdout == ""
    assert "typo" in result.stderr and "metrics" in result.stderr


@pytest.mark.skipif(not pc.SUPPORTED, reason="native metrics")
def test_snapshot_accepts_the_gpm_source_for_an_opt_in_metric():
    result = invoke("snapshot", "--gpm", "--interval", "0.1", "--metric", "gpu.sm_occupancy_ratio", "--json")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["selection"]["gpu.sm_occupancy_ratio"]["enabled"]


@pytest.mark.skipif(not pc.SUPPORTED, reason="native metrics")
def test_gpm_without_an_interval_is_a_usage_error():
    result = invoke("snapshot", "--gpm", "--metric", "gpu.sm_occupancy_ratio", "--json")
    assert result.returncode == 2 and result.stdout == ""
    assert "--interval" in result.stderr


@pytest.mark.parametrize("seconds", ["0", "-1", "nan", "inf", "3601", "soon"])
def test_interval_must_be_a_positive_bounded_duration(seconds):
    result = invoke("snapshot", "--interval", seconds, "--json")
    assert result.returncode == 2 and result.stdout == ""
    assert "--interval" in result.stderr and "Traceback" not in result.stderr


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux CPU utilization sources")
def test_interval_reports_utilization_over_the_window():
    names = ("cpu.process.utilization_ratio", "cpu.system.utilization_ratio")
    result = invoke("snapshot", "--interval", "0.2", *(f"--metric={name}" for name in names), "--json")
    assert result.returncode == 0, result.stderr
    readings = json.loads(result.stdout)["metrics"]
    assert all(readings[name]["available"] and readings[name]["fresh"] for name in names), readings


@pytest.mark.skipif(not pc.SUPPORTED, reason="native metrics")
@pytest.mark.parametrize("name", ["gpu.sm_occupancy_ratio", "gpu.process.complete_code"])
def test_explicit_metric_disabled_by_its_source_is_a_usage_error(name):
    result = invoke("snapshot", "--metric", name, "--json")
    assert result.returncode == 2 and result.stdout == ""
    assert name in result.stderr and "disabled" in result.stderr


def test_disabled_metric_fails_before_waiting_for_an_interval(monkeypatch, capsys):
    from unittest.mock import Mock

    from ovperf_collector import __main__ as cli

    name = "gpu.sm_occupancy_ratio"
    monkeypatch.setattr(pc, "SUPPORTED", True)
    monkeypatch.setattr(pc, "available_metrics", lambda: [{"name": name}])
    monkeypatch.setattr(pc, "init", lambda **kwargs: pc.API_SUCCESS)
    monkeypatch.setattr(pc, "shutdown", lambda: pc.API_SUCCESS)
    monkeypatch.setattr(pc, "snapshot", lambda **kwargs: {"selection": {name: {"enabled": False}}})
    delay = Mock()
    monkeypatch.setattr(cli.time, "sleep", delay)
    with pytest.raises(SystemExit) as error:
        cli.main(["snapshot", "--metric", name, "--interval", "3600"])
    assert error.value.code == 2 and name in capsys.readouterr().err
    delay.assert_not_called()


@pytest.mark.skipif(not pc.SUPPORTED, reason="native metrics")
def test_process_diagnostic_with_its_source_is_accepted():
    result = invoke("snapshot", "--metric", "gpu.process.complete_code", "--metric", "gpu.process.memory_bytes", "--json")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["selection"]["gpu.process.complete_code"]["enabled"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux benchmark settings")
def test_details_override_is_scoped_even_when_the_probe_fails(monkeypatch, capsys):
    from ovperf_collector.__main__ import main

    def unavailable():
        assert os.environ["OVPC_BENCHMARK_DETAILS"] == "1"
        raise RuntimeError("hardware query failed")

    monkeypatch.setenv("OVPC_BENCHMARK_DETAILS", "0")
    monkeypatch.setattr(pc, "init", lambda **kwargs: pc.API_SUCCESS)
    monkeypatch.setattr(pc, "shutdown", lambda: pc.API_SUCCESS)
    monkeypatch.setattr(pc, "hardware_info", unavailable)
    assert main(["settings", "--details", "--json"]) == 1
    assert os.environ["OVPC_BENCHMARK_DETAILS"] == "0"
    result = capsys.readouterr()
    assert result.out == "" and "hardware query failed" in result.err


@pytest.mark.skipif(sys.platform.startswith("linux") or not pc.SUPPORTED, reason="native non-Linux platform")
def test_settings_explains_the_linux_scope():
    result = invoke("settings", "--json")
    assert result.returncode == 1 and result.stdout == "" and "Linux" in result.stderr
