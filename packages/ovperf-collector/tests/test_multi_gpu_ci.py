# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CI must reject plausible-looking partial or misattributed metric captures."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("multi_gpu_ci", Path(__file__).parents[1] / "tools/multi_gpu_ci.py")
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


@pytest.fixture
def bundle(tmp_path):
    devices = [{"id": f"GPU-{i}", "uuid": f"GPU-{i}", "series_prefix": f"gpu.{i}"} for i in (0, 1)]
    manifest = {"devices": devices, "selection_mode": "explicit"}
    series, metrics = [], {}
    for device in devices:
        for suffix, value in {"memory.used_bytes": 100, "memory.attributed_bytes": 30,
                              "memory.residual_bytes": 70, "nvml_utilization_ratio": .5,
                              "process.complete_code": 1, "process.compute_status_code": 0,
                              "process.graphics_status_code": 0, "process.pid123.memory_bytes": 30}.items():
            name = device["series_prefix"] + "." + suffix
            series.append({"name": name, "v": [value] * 5})
            metrics[name] = {"value": value, "available": True, "fresh": True}
    doc = {"gpu_devices": manifest, "series": series}
    snapshots = [{"gpu_devices": copy.deepcopy(manifest), "metrics": copy.deepcopy(metrics)} for _ in range(2)]
    def save(name, value):
        (tmp_path / name).write_text(json.dumps(value))
    save("collector.json", doc)
    save("snapshots.json", snapshots)
    save("validation.json", {"passed": True, "verified_pid_scope": True,
                             "device_pids": {d["id"]: [123] for d in devices}})
    for name in ("samples.csv", "summary.csv"):
        (tmp_path / name).write_text("name,value\nmetric,1\n")
        save(name + ".metadata.json", {"gpu_devices": manifest})
    (tmp_path / "native").mkdir()
    save("native/worker-123.json", {"pid": 123, "rank": -1, "devices": devices})
    return tmp_path, doc, snapshots, save


def test_complete_two_gpu_capture_passes(bundle):
    path, _, _, _ = bundle
    assert ci.audit(path, "synthetic")["passed"]


@pytest.mark.parametrize("problem", ["missing_utilization", "incomplete", "sentinel", "wrong_uuid", "bad_total", "stale", "wrong_pid"])
def test_partial_or_inconsistent_capture_fails(bundle, problem):
    path, doc, snapshots, save = bundle
    if problem == "missing_utilization":
        doc["series"] = [s for s in doc["series"] if s["name"] != "gpu.1.nvml_utilization_ratio"]
    elif problem in ("incomplete", "sentinel"):
        name, value = ("gpu.1.process.complete_code", 0) if problem == "incomplete" else ("gpu.1.memory.used_bytes", 2**64 - 1)
        next(s for s in doc["series"] if s["name"] == name)["v"][0] = value
    elif problem == "wrong_uuid":
        snapshots[0]["gpu_devices"]["devices"][1]["uuid"] = "GPU-wrong"
    elif problem == "bad_total":
        snapshots[0]["metrics"]["gpu.1.memory.residual_bytes"]["value"] = 10
    elif problem == "stale":
        snapshots[0]["metrics"]["gpu.1.memory.used_bytes"]["fresh"] = False
    else:
        worker = json.loads((path / "native/worker-123.json").read_text())
        worker["pid"] = 456
        save("native/worker-123.json", worker)
    save("collector.json", doc)
    save("snapshots.json", snapshots)
    with pytest.raises(ValueError):
        ci.audit(path, "synthetic")


@pytest.mark.parametrize("uuids", [[], ["GPU-1"], ["GPU-1", "GPU-1"], ["MIG-1", "MIG-2"]])
def test_preflight_rejects_insufficient_duplicate_or_mig_devices(uuids):
    with pytest.raises(ValueError, match="two identifiable physical GPUs"):
        ci.physical_uuids({"gpus": [{"uuid": uuid} for uuid in uuids]})


def test_required_mode_returns_failure_instead_of_skip(tmp_path, monkeypatch):
    monkeypatch.setattr(ci.pc, 'hardware_info', lambda: {'gpus': []})
    monkeypatch.setattr(ci.sys, 'argv', ['multi_gpu_ci', '--output', str(tmp_path / 'run'), '--workload-python', '/unused'])
    assert ci.main() == 1
    assert json.loads((tmp_path / 'run/validation.json').read_text())['passed'] is False


def test_two_workers_on_same_gpu_fail(bundle):
    path, _, _, save = bundle
    save('native/worker-123.json', {'pid': 123, 'rank': 0, 'world_size': 2, 'devices': [{'uuid': 'GPU-0'}]})
    save('native/worker-456.json', {'pid': 456, 'rank': 1, 'world_size': 2, 'devices': [{'uuid': 'GPU-0'}]})
    with pytest.raises(ValueError, match='distinct GPUs'):
        ci.audit(path, 'workers')
