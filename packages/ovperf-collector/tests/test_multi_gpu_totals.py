# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Snapshot aggregation requires complete, fresh physical-device coverage."""
import importlib.util
from pathlib import Path

import pytest

# The tool reads process state through psutil, which the dev extra leaves out.
pytest.importorskip("psutil", reason="tools/multi_gpu_check.py needs psutil")
spec = importlib.util.spec_from_file_location("multi_gpu_check", Path(__file__).parents[1] / "tools/multi_gpu_check.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def observation(value):
    return {"value": value, "available": True, "fresh": True, "timestamp": 1.0}


def snapshot():
    return {"gpu_devices": {"selection_mode": "explicit", "devices": [
        {"id": "A", "series_prefix": "gpu.a"}, {"id": "B", "series_prefix": "gpu.b"}]},
        "metrics": {"gpu.a.memory.used_bytes": observation(100), "gpu.b.memory.used_bytes": observation(200),
                    "gpu.a.process.complete_code": observation(1), "gpu.b.process.complete_code": observation(1),
                    "gpu.a.process.pid123.memory_bytes": observation(10), "gpu.b.process.pid123.memory_bytes": observation(20)}}


def test_complete_total_requires_every_device_and_freshness():
    s = snapshot()
    assert module.snapshot_totals(s)["bytes"] == 300
    s["metrics"]["gpu.b.memory.used_bytes"]["fresh"] = False
    assert module.snapshot_totals(s)["bytes"] is None
    s["metrics"].pop("gpu.b.memory.used_bytes")
    assert module.snapshot_totals(s)["bytes"] is None


def test_pid_pairs_are_distinct_across_devices_but_duplicates_count_once():
    s = snapshot()
    pids = {"A": [123, 123], "B": [123]}
    assert module.snapshot_totals(s, pids)["bytes"] is None
    assert module.snapshot_totals(s, pids, verified_pid_scope=True)["bytes"] == 30
    s["metrics"]["gpu.b.process.complete_code"]["value"] = 0
    assert module.snapshot_totals(s, pids, verified_pid_scope=True)["bytes"] is None


@pytest.mark.parametrize("pids", [{}, {"A": [123]}, {"B": [123]}])
def test_missing_pid_mapping_cannot_be_a_complete_workload_total(pids):
    total = module.snapshot_totals(snapshot(), pids, verified_pid_scope=True)
    assert total["complete"] is False
    assert total["bytes"] is None


def test_explicit_verified_empty_pid_sets_are_distinct_from_missing_mappings():
    s = snapshot()
    assert module.snapshot_totals(s, {"A": [], "B": []}, verified_pid_scope=True)["bytes"] == 0
    assert module.snapshot_totals(s, {"A": [123], "B": []}, verified_pid_scope=True)["bytes"] == 10
    assert module.snapshot_totals(s, {"A": [], "B": []})["bytes"] is None
    s["metrics"]["gpu.b.process.complete_code"]["value"] = 0
    assert module.snapshot_totals(s, {"A": [], "B": []}, verified_pid_scope=True)["bytes"] is None


def test_profiles_reject_unknown_workloads(tmp_path):
    with pytest.raises(ValueError, match="unsupported workload profile"):
        module.benchmark_command("unknown", "/runtime/python.sh", tmp_path / "out")


def test_workers_profile_builds_parallel_launch_command(tmp_path):
    cmd = module.benchmark_command("workers", "/runtime/python.sh", tmp_path / "out")
    assert "--nproc-per-node=2" in cmd
    assert cmd[cmd.index("--output") + 1] == str(tmp_path / "out/native")


@pytest.mark.parametrize("explicit_cwd", [False, True])
@pytest.mark.parametrize("exit_code", [0, 7])
def test_external_command_keeps_paths_visibility_and_exit_status(tmp_path, monkeypatch, explicit_cwd, exit_code):
    """Execute a real relative script with mocked GPU observations on any host."""
    import json
    import subprocess
    import sys
    from types import SimpleNamespace

    # Model the Linux namespace API; the CLI platform guard has its own test.
    monkeypatch.setattr(module, "sys", SimpleNamespace(platform="linux"))
    caller = tmp_path / "caller"
    workload = tmp_path / "workload" if explicit_cwd else caller
    caller.mkdir()
    workload.mkdir(exist_ok=True)
    script = workload / "job.py"
    script.write_text(
        "import json, os, pathlib, sys, time\n"
        "pathlib.Path(os.environ['OVPC_WORKLOAD_OUTPUT'], 'result.json').write_text(json.dumps({"
        "'cwd': os.getcwd(), 'mask': os.environ['CUDA_VISIBLE_DEVICES'], 'args': sys.argv[1:]}))\n"
        f"time.sleep(.1)\nsys.exit({exit_code})\n"
    )
    output = tmp_path / "results"
    args = ["multi_gpu_check", "--gpu-devices", "GPU-selected", "--output", str(output)]
    if explicit_cwd:
        args += ["--workload-cwd", "../workload"]
    args += ["--", sys.executable, "job.py", "--custom-flag", "a b"]
    monkeypatch.chdir(caller)
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-workload")
    monkeypatch.setattr(module.os, "readlink", lambda path: "pid:[test]")
    manifest = {"devices": [{"id": "GPU-selected", "series_prefix": "gpu.a"}]}
    monkeypatch.setattr(module.pc, "snapshot", lambda **kw: {
        "gpu_devices": manifest, "metrics": {"gpu.a.memory.used_bytes": observation(100)}})
    child = {}
    real_popen = subprocess.Popen

    def popen(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        child["pid"] = process.pid
        return process

    monkeypatch.setattr(module.subprocess, "Popen", popen)
    monkeypatch.setattr(module.psutil, "Process", lambda pid: SimpleNamespace(
        pid=pid, children=lambda **kw: [], create_time=lambda: 1.0,
        name=lambda: "job", environ=lambda: {}))
    monkeypatch.setattr(module.pc, "run", lambda: {"gpu_devices": manifest, "series": [
        {"name": f"gpu.a.process.pid{child['pid']}.memory_bytes", "v": [100]}]})
    for name in ("init", "start_collection", "stop_collection", "shutdown", "export", "export_csv", "export_summary_csv"):
        monkeypatch.setattr(module.pc, name, lambda *args, **kw: 0)

    assert module.main() == (0 if exit_code == 0 else 1)
    result = json.loads((output / "native/result.json").read_text())
    assert result == {"cwd": str(workload), "mask": "GPU-workload", "args": ["--custom-flag", "a b"]}
    validation = json.loads((output / "validation.json").read_text())
    assert validation["exit_code"] == exit_code
    assert validation["passed"] is (exit_code == 0)
    command = json.loads((output / "command.json").read_text())
    assert command["cwd"] == str(workload)
    assert command["workload_output"] == str(output / "native")
