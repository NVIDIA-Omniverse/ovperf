# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from ovperf.measurement_version import collector_version, runner_version
from ovperf.plugin import (
    WORKER_HOST_ENV,
    WORKER_RUN_NAME_ENV,
    WORKER_TRANSPORT_ENV,
    OvPerfPlugin,
    _emit_worker_test_event,
    _test_outcome,
)
from ovperf.recording import PerfRecorder


class FakeReport:
    def __init__(
        self,
        when: str,
        outcome: str,
        duration: float = 0.0,
        longreprtext: str = "",
        longrepr: object = None,
    ) -> None:
        self.when = when
        self.outcome = outcome
        self.duration = duration
        self.longreprtext = longreprtext
        self.longrepr = longrepr

    @property
    def failed(self) -> bool:
        return self.outcome == "failed"

    @property
    def skipped(self) -> bool:
        return self.outcome == "skipped"

    @property
    def passed(self) -> bool:
        return self.outcome == "passed"


def test_finish_item_returns_when_item_is_already_finished(tmp_path) -> None:
    plugin = OvPerfPlugin(report_dir=tmp_path)
    item = SimpleNamespace(
        nodeid="tests/test_sample.py::test_sample",
        name="test_sample",
        _ovperf_finished=True,
    )

    plugin._finish_item(item)

    assert plugin.results == []


def test_finish_item_handles_missing_recorder_and_metric_session(tmp_path) -> None:
    plugin = OvPerfPlugin(report_dir=tmp_path)
    item = SimpleNamespace(
        nodeid="tests/test_sample.py::test_sample",
        name="test_sample",
        _ovperf_phase_reports=[
            FakeReport("setup", "passed", 0.1),
            FakeReport("call", "skipped", 0.2),
            FakeReport("teardown", "passed", 0.3),
        ],
    )

    plugin._finish_item(item)

    assert item._ovperf_finished is True
    [result] = plugin.results
    assert result["nodeid"] == "tests/test_sample.py::test_sample"
    assert result["name"] == "test_sample"
    assert result["outcome"] == "skipped"
    assert result["duration"] == pytest.approx(0.6)
    assert result["phases"] == [
        {"when": "setup", "outcome": "passed", "duration": 0.1},
        {"when": "call", "outcome": "skipped", "duration": 0.2},
        {"when": "teardown", "outcome": "passed", "duration": 0.3},
    ]
    assert result["metrics"] == [
        {"name": "execution_time_s", "value": pytest.approx(0.6), "unit": "s", "source": "ovperf"}
    ]
    assert result["artifacts"] == []


def test_finish_item_records_scalar_params_for_skipped_item(tmp_path) -> None:
    plugin = OvPerfPlugin(report_dir=tmp_path)
    item = SimpleNamespace(
        nodeid="tests/test_sample.py::test_sample[alpha-2-False-None-scene]",
        name="test_sample[alpha-2-False-None-scene]",
        callspec=SimpleNamespace(
            params={
                "variant/name": "alpha",
                "variant": 2,
                "enabled": False,
                "optional": None,
                "scene": {"name": "not serialized"},
            }
        ),
        _ovperf_phase_reports=[
            FakeReport("setup", "skipped"),
            FakeReport("teardown", "passed"),
        ],
    )

    plugin._finish_item(item)

    [result] = plugin.results
    assert result["nodeid"] == item.nodeid
    assert result["name"] == item.name
    param_metrics = [m for m in result["metrics"] if m["source"] == "pytest"]
    assert param_metrics == [
        {"name": "pytest.param.variant_name", "value": "alpha", "source": "pytest"},
        {"name": "pytest.param.variant", "value": 2, "source": "pytest"},
        {"name": "pytest.param.enabled", "value": False, "source": "pytest"},
        {"name": "pytest.param.optional", "value": None, "source": "pytest"},
    ]


def test_finish_item_records_domain_alias_for_non_population_skipped_item(
    tmp_path,
) -> None:
    plugin = OvPerfPlugin(report_dir=tmp_path)
    item = SimpleNamespace(
        nodeid="tests/perf/test_other.py::test_other[ALL]",
        name="test_other[ALL]",
        callspec=SimpleNamespace(params={"population_domain": "ALL"}),
        _ovperf_phase_reports=[
            FakeReport("setup", "skipped"),
            FakeReport("teardown", "passed"),
        ],
    )

    plugin._finish_item(item)

    [result] = plugin.results
    param_metrics = [m for m in result["metrics"] if m["source"] == "pytest"]
    assert param_metrics == [
        {
            "name": "pytest.param.population_domain",
            "value": "ALL",
            "source": "pytest",
        },
        {"name": "ovstage.population.domain", "value": "ALL", "source": "pytest"},
    ]


@pytest.mark.parametrize(
    "existing_name",
    ("pytest.param.population_domain", "ovstage.population.domain"),
)
def test_finish_item_only_fills_missing_skipped_param_metrics(
    tmp_path,
    existing_name: str,
) -> None:
    plugin = OvPerfPlugin(report_dir=tmp_path)
    recorder = PerfRecorder(
        "tests/test_sample.py::test_sample[PHYSICS]",
        tmp_path / "artifacts" / "test_sample",
        tmp_path,
    )
    recorder.record_metric(existing_name, "fixture-value")
    item = SimpleNamespace(
        nodeid="tests/test_sample.py::test_sample[PHYSICS]",
        name="test_sample[PHYSICS]",
        callspec=SimpleNamespace(params={"population_domain": "PHYSICS"}),
        _ovperf_recorder=recorder,
        _ovperf_phase_reports=[
            FakeReport("setup", "skipped"),
            FakeReport("teardown", "passed"),
        ],
    )

    plugin._finish_item(item)

    [result] = plugin.results
    assert len(result["metrics"]) == 3
    metrics = {metric["name"]: metric for metric in result["metrics"]}
    assert set(metrics) == {
        "execution_time_s",
        "pytest.param.population_domain",
        "ovstage.population.domain",
    }
    assert metrics[existing_name]["value"] == "fixture-value"


def test_finish_item_does_not_synthesize_dependency_metrics(tmp_path) -> None:
    plugin = OvPerfPlugin(report_dir=tmp_path)
    recorder = PerfRecorder(
        "tests/test_sample.py::test_sample",
        tmp_path / "artifacts" / "test_sample",
        tmp_path,
    )
    recorder.record_metric("sample.duration", 12.3, "ms")
    item = SimpleNamespace(
        nodeid="tests/test_sample.py::test_sample",
        name="test_sample",
        callspec=SimpleNamespace(params={"variant": 2}),
        _ovperf_recorder=recorder,
        _ovperf_phase_reports=[
            FakeReport("setup", "passed"),
            FakeReport("call", "passed"),
            FakeReport("teardown", "passed"),
        ],
    )

    plugin._finish_item(item)

    [result] = plugin.results
    assert [metric["name"] for metric in result["metrics"]] == ["execution_time_s", "sample.duration"]
    assert "tool_versions" not in result


def test_finish_item_projects_tool_versions_as_dependency_metrics(tmp_path) -> None:
    plugin = OvPerfPlugin(report_dir=tmp_path)
    recorder = PerfRecorder(
        "tests/test_sample.py::test_sample",
        tmp_path / "artifacts" / "test_sample",
        tmp_path,
    )
    recorder.record_tool_version("ovrtx", "0.4.0.331676")
    item = SimpleNamespace(
        nodeid="tests/test_sample.py::test_sample",
        name="test_sample",
        _ovperf_recorder=recorder,
        _ovperf_phase_reports=[
            FakeReport("setup", "passed", 0.1),
            FakeReport("call", "passed", 0.2),
            FakeReport("teardown", "passed", 0.3),
        ],
    )

    plugin._finish_item(item)

    [result] = plugin.results
    metrics = {metric["name"]: metric for metric in result["metrics"]}
    assert metrics["dependency.ovrtx.version"] == {
        "name": "dependency.ovrtx.version",
        "value": "0.4.0.331676",
        "source": "dependency",
    }
    assert result["tool_versions"] == {"ovrtx": "0.4.0.331676"}


def test_finish_item_normalizes_dependency_metric_names(tmp_path) -> None:
    plugin = OvPerfPlugin(report_dir=tmp_path)
    recorder = PerfRecorder(
        "tests/test_sample.py::test_sample",
        tmp_path / "artifacts" / "test_sample",
        tmp_path,
    )
    recorder.record_tool_version("unsafe dependency/name", "1.2.3")
    item = SimpleNamespace(
        nodeid="tests/test_sample.py::test_sample",
        name="test_sample",
        _ovperf_recorder=recorder,
        _ovperf_phase_reports=[
            FakeReport("setup", "passed"),
            FakeReport("call", "passed"),
            FakeReport("teardown", "passed"),
        ],
    )

    plugin._finish_item(item)

    [result] = plugin.results
    metric_names = {metric["name"] for metric in result["metrics"]}
    assert "dependency.unsafe_dependency_name.version" in metric_names


def test_finish_item_records_concise_failure_reason(tmp_path) -> None:
    plugin = OvPerfPlugin(report_dir=tmp_path)
    item = SimpleNamespace(
        nodeid="tests/test_sample.py::test_sample",
        name="test_sample",
        _ovperf_phase_reports=[
            FakeReport("setup", "passed", 0.1),
            FakeReport(
                "call",
                "failed",
                0.2,
                longreprtext=(
                    "______ test_sample ______\n"
                    "Failed: expected `Final status: succeeded` in the final "
                    "Codex message.\n"
                    "extra diagnostic tail"
                ),
            ),
            FakeReport("teardown", "passed", 0.3),
        ],
    )

    plugin._finish_item(item)

    [result] = plugin.results
    assert (
        result["failure_reason"]
        == "expected `Final status: succeeded` in the final Codex message."
    )


def test_finish_item_failure_reason_skips_traceback_funcargs(tmp_path) -> None:
    # A long traceback prints the test's func-args (and source) before the real
    # "E   ..." exception line; the recorded reason must be the exception, not
    # "request = <FixtureRequest ...>".
    plugin = OvPerfPlugin(report_dir=tmp_path)
    item = SimpleNamespace(
        nodeid=(
            "tests/perf/ovlibs/ovrtx/test_warehouses.py::"
            "test_warehouses[DSX_Factory_Main]"
        ),
        name="test_warehouses[DSX_Factory_Main]",
        _ovperf_phase_reports=[
            FakeReport("setup", "passed", 0.1),
            FakeReport(
                "call",
                "failed",
                0.2,
                longreprtext=(
                    "____ test_warehouses[DSX_Factory_Main] ____\n"
                    "\n"
                    "request = <FixtureRequest for <Function "
                    "test_warehouses[DSX_Factory_Main]>>\n"
                    "scene = {'name': 'DSX_Factory_Main'}\n"
                    "\n"
                    "    def test_warehouses(request, scene):\n"
                    ">       run_scene(request, scene)\n"
                    "\n"
                    "tests/perf/ovlibs/ovrtx/test_warehouses.py:11:\n"
                    "E   Failed: Rendered image looks flat: luminance range is 0..0\n"
                ),
            ),
            FakeReport("teardown", "passed", 0.3),
        ],
    )

    plugin._finish_item(item)

    [result] = plugin.results
    assert (
        result["failure_reason"]
        == "Rendered image looks flat: luminance range is 0..0"
    )


def test_finish_item_records_skip_reason_as_failure_reason(tmp_path) -> None:
    # A skipped scene (e.g. no scene cache drive had room) carries its reason in
    # the call-phase report's (path, lineno, "Skipped: <reason>") longrepr tuple;
    # it must surface in failure_reason for the dashboard's Failure Reason column.
    plugin = OvPerfPlugin(report_dir=tmp_path)
    item = SimpleNamespace(
        nodeid="tests/perf/ovlibs/ovrtx/test_ovrtx.py::test_ovrtx[Huge]",
        name="test_ovrtx[Huge]",
        _ovperf_phase_reports=[
            FakeReport("setup", "passed", 0.1),
            FakeReport(
                "call",
                "skipped",
                0.2,
                longrepr=(
                    "tests/perf/_ovrtx_perf.py",
                    484,
                    "Skipped: Skipping 'Huge': no scene cache drive has enough "
                    "free space to localize it.",
                ),
            ),
            FakeReport("teardown", "passed", 0.3),
        ],
    )

    plugin._finish_item(item)

    [result] = plugin.results
    assert result["outcome"] == "skipped"
    assert (
        result["failure_reason"]
        == "Skipping 'Huge': no scene cache drive has enough free space to localize it."
    )


def test_finish_item_skip_reason_falls_back_to_longreprtext(tmp_path) -> None:
    # When the skip isn't a (path, lineno, reason) tuple, fall back to the
    # rendered longrepr text.
    plugin = OvPerfPlugin(report_dir=tmp_path)
    item = SimpleNamespace(
        nodeid=(
            "tests/perf/ovlibs/ovrtx/test_ovrtx.py::test_ovrtx[Franks_Apt]"
        ),
        name="test_ovrtx[Franks_Apt]",
        _ovperf_phase_reports=[
            FakeReport("setup", "skipped", 0.1, longreprtext="Skipped: hangs the renderer"),
            FakeReport("teardown", "passed", 0.1),
        ],
    )

    plugin._finish_item(item)

    [result] = plugin.results
    assert result["outcome"] == "skipped"
    assert result["failure_reason"] == "hangs the renderer"


def test_finish_item_skipped_without_reason_has_no_failure_reason(tmp_path) -> None:
    plugin = OvPerfPlugin(report_dir=tmp_path)
    item = SimpleNamespace(
        nodeid="tests/test_sample.py::test_sample",
        name="test_sample",
        _ovperf_phase_reports=[
            FakeReport("setup", "passed", 0.1),
            FakeReport("call", "skipped", 0.2),
            FakeReport("teardown", "passed", 0.3),
        ],
    )

    plugin._finish_item(item)

    [result] = plugin.results
    assert result["outcome"] == "skipped"
    assert "failure_reason" not in result


def test_test_outcome_prefers_failed_over_skipped() -> None:
    assert _test_outcome([FakeReport("call", "skipped")]) == "skipped"
    assert (
        _test_outcome(
            [
                FakeReport("setup", "skipped"),
                FakeReport("call", "failed"),
            ]
        )
        == "failed"
    )


def test_test_outcome_requires_passing_call_report() -> None:
    assert (
        _test_outcome(
            [
                FakeReport("setup", "passed"),
                FakeReport("call", "passed"),
                FakeReport("teardown", "passed"),
            ]
        )
        == "passed"
    )


def test_test_outcome_does_not_default_empty_reports_to_passed() -> None:
    assert _test_outcome([]) == "skipped"


def test_test_outcome_without_call_phase_is_not_passed() -> None:
    # A setup/teardown that pass but no recorded call phase must not count as a
    # pass — the test never actually ran to completion.
    assert (
        _test_outcome(
            [
                FakeReport("setup", "passed"),
                FakeReport("teardown", "passed"),
            ]
        )
        == "skipped"
    )


def test_worker_test_events_include_remote_identity(monkeypatch, capsys) -> None:
    monkeypatch.setenv(WORKER_HOST_ENV, "host-a")
    monkeypatch.setenv(WORKER_RUN_NAME_ENV, "host-a")
    monkeypatch.setenv(WORKER_TRANSPORT_ENV, "ssh")

    _emit_worker_test_event(
        "started",
        "tests/perf/test_sample.py::test_remote",
        name="test_remote",
    )

    output = capsys.readouterr().out
    assert output.startswith("== ovperf test event: ")
    assert '"event":"started"' in output
    assert '"host":"host-a"' in output
    assert '"transport":"ssh"' in output
    assert '"worker":"host-a"' in output
    assert '"nodeid":"tests/perf/test_sample.py::test_remote"' in output


def _bench_state(path, profile="stability", lock="2302"):
    import json

    path.write_text(
        json.dumps(
            {
                "ts": "2026-09-29T00:00:00+00:00",
                "governor": "schedutil",
                "per_gpu": [{"index": 0, "gpu_lock_applied": lock}],
                "applied": {
                    "mode": "S",
                    "profile": profile,
                    "guest": True,
                    "cpu_scope": "host",
                    "governor": None,
                    "gpu_lock_mhz": {"0": int(lock)},
                },
            }
        )
    )
    return path


def _item():
    return SimpleNamespace(
        nodeid="tests/test_sample.py::test_sample",
        name="test_sample",
        _ovperf_phase_reports=[FakeReport("call", "passed", 0.1)],
    )


def _finish_one(tmp_path):
    plugin = OvPerfPlugin(report_dir=tmp_path)
    plugin._finish_item(_item())
    return plugin.results[0]


def test_each_result_carries_the_machine_setup_it_was_measured_under(tmp_path, monkeypatch):
    # Stamped per test rather than per report: a remote run merges every worker's tests
    # under a report whose top level is a copy of the FIRST worker's, so a report-level
    # field would attribute worker 0's machine state to all of them.
    monkeypatch.setenv("BENCH_STATE", str(_bench_state(tmp_path / "state.json")))
    setup = _finish_one(tmp_path)["machine_setup"]
    assert setup["profile"] == "stability"
    assert setup["requested"]["gpu_lock_mhz"] == {"0": 2302}


def test_a_box_nothing_was_applied_to_carries_no_key(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_STATE", str(tmp_path / "absent.json"))
    assert "machine_setup" not in _finish_one(tmp_path)


def test_the_state_file_is_read_once_per_session_not_once_per_test(tmp_path, monkeypatch):
    # The box cannot change under us mid-run, and a long matrix would otherwise stat and
    # parse the same file for every test it records.
    state = _bench_state(tmp_path / "state.json")
    monkeypatch.setenv("BENCH_STATE", str(state))
    plugin = OvPerfPlugin(report_dir=tmp_path)
    plugin._finish_item(_item())
    state.unlink()  # gone for the second test; the cached value must still be used
    plugin._finish_item(_item())
    assert plugin.results[1]["machine_setup"] == plugin.results[0]["machine_setup"]


def test_finish_item_stamps_measurement_version(tmp_path) -> None:
    libs = tmp_path / "perf" / "ovlibs"
    (libs / "ovrtx").mkdir(parents=True)
    (libs.parent / "MEASUREMENT_CHANGELOG.md").write_text("## ovrtx v1, ovstage v1 -- Baseline\n")
    (libs / "ovrtx" / "MEASUREMENT_CHANGELOG.md").write_text("## ovrtx v2 -- New window\n")
    test_file = libs / "ovrtx" / "test_x.py"
    test_file.write_text("")
    plugin = OvPerfPlugin(report_dir=tmp_path)
    item = SimpleNamespace(
        nodeid="perf/ovlibs/ovrtx/test_x.py::test_x",
        name="test_x",
        path=test_file,
        _ovperf_phase_reports=[FakeReport("call", "passed")],
    )

    plugin._finish_item(item)

    [result] = plugin.results
    assert result["measurement_library"] == "ovrtx"
    assert result["measurement_version"] == 2
    metrics = {metric["name"]: metric for metric in result["metrics"]}
    assert metrics["measurement.version"]["value"] == 2
    assert result["measurement_runner_version"] == runner_version()
    assert result["measurement_collector_version"] == collector_version()


def test_finish_item_omits_measurement_version_outside_ovlibs(tmp_path) -> None:
    plugin = OvPerfPlugin(report_dir=tmp_path)
    item = SimpleNamespace(
        nodeid="tests/test_sample.py::test_sample",
        name="test_sample",
        path=tmp_path / "test_sample.py",
        _ovperf_phase_reports=[FakeReport("call", "passed")],
    )

    plugin._finish_item(item)

    [result] = plugin.results
    assert "measurement_version" not in result
    # The runner level applies to every test, versioned library or not.
    assert result["measurement_runner_version"] == runner_version()
    assert all(metric["name"] != "measurement.version" for metric in result["metrics"])


@pytest.mark.skipif(os.name == "nt", reason="symlinks")
def test_a_link_at_the_report_path_is_replaced_not_followed(tmp_path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("keep me", encoding="utf-8")
    report_dir = tmp_path / "report"
    report_dir.mkdir()
    (report_dir / "ovperf-report.json").symlink_to(outside)

    plugin = OvPerfPlugin(report_dir=report_dir)
    plugin._write_report(0)

    assert outside.read_text(encoding="utf-8") == "keep me"
    assert not (report_dir / "ovperf-report.json").is_symlink()
