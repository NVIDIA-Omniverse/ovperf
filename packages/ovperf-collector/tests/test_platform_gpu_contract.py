# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The same real-driver identity and full-catalog contract on all native OSes."""
import importlib.util
import json
import math
import time

import pytest
import ovperf_collector as pc

pytestmark = pytest.mark.gpu


@pytest.fixture
def devices():
    pc.shutdown()
    hardware = pc.hardware_info()
    if not hardware["capability"]["nvml"] or not hardware["gpus"]:
        pytest.skip("A real NVIDIA GPU is required; tools/platform_ci.py rejects this skip")
    yield hardware["gpus"]
    pc.shutdown()


@pytest.mark.parametrize("selector_kind", ["uuid", "pci"])
def test_each_physical_selector_preserves_identity_and_all_metric_exports(devices, selector_kind, tmp_path):
    for gpu in devices:
        selector = gpu["uuid"] if selector_kind == "uuid" else "pci:" + gpu["pci_bus_id"]
        assert pc.init(gpu_devices=[selector], metrics={"*": True}, gpm=True, sample_hz=20) == pc.OK
        try:
            catalog = pc.available_metrics()
            assert set(pc.run()["sampling"]["metrics"]) == {metric["name"] for metric in catalog}
            snapshot = pc.snapshot(mode="fresh")
            device, = snapshot["gpu_devices"]["devices"]
            prefix = device["series_prefix"] + "."
            assert device["uuid"] == gpu["uuid"]
            assert device["pci_bus_id"] == gpu["pci_bus_id"]
            assert device["nvml_index"] == gpu["index"]
            assert device["series_prefix"] == f"gpu.{gpu['index']}"
            # Fixed observations must exist even when unsupported by the driver.
            # Per-core and per-process series depend on runtime topology/activity.
            expected = {metric["series"].replace("<device>", str(gpu["index"]))
                        for metric in catalog if "<PID>" not in metric["series"]
                        and "<N>" not in metric["series"]}
            for _ in range(2):
                assert pc.start_collection() == pc.OK
                time.sleep(.25)
                assert pc.stop_collection() == pc.OK
                fresh = pc.snapshot(mode="fresh")
                assert fresh["gpu_devices"] == snapshot["gpu_devices"]
                assert expected <= fresh["metrics"].keys(), expected - fresh["metrics"].keys()
                for name, observation in fresh["metrics"].items():
                    if name.startswith("gpu."):
                        assert name.startswith(prefix)
                    if observation["available"]:
                        assert observation["value"] is not None and math.isfinite(observation["value"])
                    else:
                        assert observation["value"] is None
                run = pc.run()
                assert run["gpu_devices"] == snapshot["gpu_devices"]
                assert any(s["name"].startswith(prefix) and s["v"] for s in run["series"])
                path = tmp_path / "run.json"
                assert pc.export(str(path)) == pc.OK
                assert json.loads(path.read_text())["gpu_devices"] == snapshot["gpu_devices"]
                assert pc.export_csv(str(tmp_path / "run.csv"), include_context=True) == pc.OK
                # Parquet is an optional extra; without pyarrow the call reports it.
                parquet = pc.export_parquet(str(tmp_path / "run.parquet"))
                assert parquet == (pc.OK if importlib.util.find_spec("pyarrow") else pc.API_ERROR_INVALID_ARGUMENT)
        finally:
            assert pc.shutdown() == pc.OK


def test_all_physical_devices_remain_distinct_across_restart(devices):
    assert pc.init(gpu_devices=[gpu["uuid"] for gpu in reversed(devices)], metrics={"*": True}, gpm=True) == pc.OK
    try:
        before = pc.snapshot(mode="fresh")["gpu_devices"]
        actual = before["devices"]
        assert {gpu["uuid"] for gpu in actual} == {gpu["uuid"] for gpu in devices}
        assert len({gpu["series_prefix"] for gpu in actual}) == len(devices)
        for _ in range(2):
            assert pc.start_collection() == pc.OK
            time.sleep(.25)
            assert pc.stop_collection() == pc.OK
            assert pc.run()["gpu_devices"] == before
            for device in actual:
                assert any(s["name"].startswith(device["series_prefix"] + ".") and s["v"] for s in pc.run()["series"])
    finally:
        assert pc.shutdown() == pc.OK
