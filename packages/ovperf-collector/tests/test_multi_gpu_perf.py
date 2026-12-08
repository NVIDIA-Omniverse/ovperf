# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A noisy or incomplete performance comparison must not turn into a pass."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest

spec = importlib.util.spec_from_file_location("multi_gpu_perf", Path(__file__).parents[1] / "tools/multi_gpu_perf.py")
perf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(perf)


def measurements():
    rows = []
    for count in (1, 2):
        for repeat in range(7):
            for arm in ("reference_a", "candidate", "reference_b"):
                factor = 1.001 if arm == "reference_b" else 1
                rows.append({"devices": count, "repetition": repeat, "arm": arm,
                             **{metric: factor * (50_000_000 if metric == "rss_bytes" else 100) for metric in perf.METRICS}})
    return rows


def test_equivalent_versions_pass_and_report_both_gpu_counts():
    result = perf.summarize(measurements())
    assert result["status"] == "passed"
    assert set(result["comparisons"]) == {"1", "2"}


@pytest.mark.parametrize("metric", perf.METRICS)
def test_consistent_regression_fails(metric):
    rows = measurements()
    for row in rows:
        if row["arm"] == "candidate" and row["devices"] == 2:
            row[metric] *= .8 if metric == "throughput" else 1.2
    result = perf.summarize(rows)
    assert result["status"] == "regression"
    assert result["comparisons"]["2"][metric]["status"] == "regression"


def test_noisy_workload_control_is_inconclusive_not_passed():
    rows = measurements()
    for row in rows:
        if row["arm"] == "reference_b":
            row["throughput"] *= 1.1
    assert perf.summarize(rows)["status"] == "inconclusive"


def test_mixed_exceedances_are_inconclusive():
    rows = measurements()
    for row in rows:
        if row["arm"] == "candidate" and row["repetition"] < 4:
            row["cpu_ms_per_second"] *= 1.2
    assert perf.summarize(rows)["status"] == "inconclusive"


@pytest.mark.parametrize("problem", ["missing", "duplicate", "too_few", "nan", "zero", "bool"])
def test_invalid_or_incomplete_measurements_cannot_pass(problem):
    rows = measurements()
    if problem == "missing":
        rows.pop()
    elif problem == "duplicate":
        rows.append(rows[0])
    elif problem == "too_few":
        rows = [r for r in rows if r["repetition"] < 6]
    else:
        rows[0]["cpu_ms_per_second"] = {"nan": float("nan"), "zero": 0, "bool": True}[problem]
    with pytest.raises(ValueError):
        perf.summarize(rows)


def test_candidate_cannot_inflate_its_own_noise_allowance():
    rows = measurements()
    before = perf.summarize(rows)["comparisons"]["1"]["cpu_ms_per_second"]["detection_envelope_percent"]
    for row in rows:
        if row["arm"] == "candidate":
            row["cpu_ms_per_second"] *= 2 + row["repetition"]
    result = perf.summarize(rows)
    assert result["status"] == "regression"
    assert result["comparisons"]["1"]["cpu_ms_per_second"]["detection_envelope_percent"] == before


def test_failed_measurement_exits_nonzero_and_saves_error(tmp_path, monkeypatch):
    import ovperf_collector
    from types import SimpleNamespace
    monkeypatch.setattr(perf, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(ovperf_collector, "hardware_info", lambda: {"gpus": []})
    monkeypatch.setattr(sys, "argv", ["multi_gpu_perf", "--output", str(tmp_path / "result"),
                                    "--workload-python", sys.executable, "--candidate-library", "/unused",
                                    "--reference-library", "/unused", "--reference-source", "/unused"])
    assert perf.main() == 1
    import json
    assert json.loads((tmp_path / "result/summary.json").read_text())["status"] == "error"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process-group and procfs cleanup contract")
@pytest.mark.parametrize("exit_race", [None, FileNotFoundError, ProcessLookupError])
def test_trial_timeout_kills_its_workload_group(tmp_path, monkeypatch, exit_race):
    pid_file = tmp_path / "child.pid"
    child_code = "import time; time.sleep(60)"
    code = ("import subprocess,sys,time; from pathlib import Path; "
            f"p=subprocess.Popen([sys.executable,'-c',{child_code!r}]); "
            f"Path({str(pid_file)!r}).write_text(str(p.pid)); time.sleep(60)")
    with (tmp_path / "trial.log").open("w") as log:
        with pytest.raises(subprocess.TimeoutExpired):
            perf.run_trial([sys.executable, "-c", code], log, os.environ.copy(), 1)
    assert pid_file.exists()
    import time
    proc = Path("/proc") / pid_file.read_text() / "stat"
    if exit_race:
        original_read = Path.read_text
        original_exists = Path.exists
        monkeypatch.setattr(Path, "exists", lambda path: True if path == proc else original_exists(path))
        def disappearing_task(path, *args, **kwargs):
            if path == proc:
                raise exit_race("task reaped during proc read")
            return original_read(path, *args, **kwargs)
        monkeypatch.setattr(Path, "read_text", disappearing_task)
    for _ in range(100):
        try:
            state = proc.read_text().rsplit(")", 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            # Exit/reaping can remove the task during open or read, including
            # after an earlier existence check. Both mean cleanup succeeded.
            break
        if state == "Z":
            break
        time.sleep(.01)
    else:
        pytest.fail("timed-out observer left its workload running")
