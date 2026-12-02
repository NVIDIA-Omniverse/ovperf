# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

from pytest import approx, mark

from ovperf.multinode.telemetry import reduce_resources


def gpu_document(series):
    times = [i / 10 for i in range(101)]
    return {"metadata": {"runtime.monotonic_origin_s": 0}, "sampling": {"metric_config": []},
            "gpu_devices": {"devices": [{"uuid": "GPU-a", "series_prefix": "gpu.0"}]},
            "series": [{"name": f"gpu.0.{name}", "t": times, "v": [1.0] * len(times)} for name in series]}


def reduce(tmp_path, series, hardware=None):
    (tmp_path / "app/artifacts").mkdir(parents=True, exist_ok=True)
    document = {**gpu_document(series), **({"hardware": {"gpus": [{"uuid": "GPU-a", **hardware}]}} if hardware else {})}
    (tmp_path / "app/artifacts/gpu.json").write_text(json.dumps(document))
    return reduce_resources(tmp_path, {"app": []}, {"app": [{"uuid": "GPU-a"}]}, {"clock_samples": [{"app": {}}]}, "app", 1.0, 9.0, .1)


def test_a_missing_gpu_series_is_a_failure_even_while_the_device_answers_other_queries(tmp_path):
    # Valid temperature and clocks all window do not show utilization or used memory are unsupported.
    _, observations, _, failures = reduce(tmp_path, ["temperature_c", "clock_sm_mhz"])
    assert failures == ["device.app.GPU-a.active: required measured-window coverage below 95%",
                        "device.app.GPU-a.vram: required measured-window coverage below 95%"]
    assert "unsupported" not in observations["device.app.GPU-a.active"]
    _, _, scalars, failures = reduce(tmp_path, ["temperature_c", "clock_sm_mhz", "nvml_utilization_ratio", "memory.used_bytes"])
    assert failures == [] and scalars["device.app.GPU-a.active"][0] == 1.0


def test_utilization_is_unmeasured_only_where_nvml_reports_it_not_supported(tmp_path):
    hosts, observations, scalars, failures = reduce(tmp_path, ["memory.used_bytes"], {
        "nvml_utilization_status": 3, "nvml_utilization_error": "Not Supported"})
    assert failures == [] and observations["device.app.GPU-a.active"]["unsupported"] is True
    assert "device.app.GPU-a.active" not in scalars
    assert "GPU-a: no active samples, not measured: NVML reports utilization not supported (Not Supported)." in hosts[0]["warnings"]
    # Any other probe failure (a permission error, a lost GPU) stays a missing measurement.
    _, _, _, failures = reduce(tmp_path, ["memory.used_bytes"], {"nvml_utilization_status": 4})
    assert failures == ["device.app.GPU-a.active: required measured-window coverage below 95%"]


def series(name, value=1.0):
    times = [i / 10 for i in range(101)]
    return {"name": name, "t": times, "v": [value] * len(times)}


def test_a_pods_node_cpu_is_its_cgroup_over_its_quota_and_a_component_is_its_allowance(tmp_path):
    # A pod with a 48-CPU quota on a 192-CPU machine; a role container pinned to 32 CPUs, half busy.
    node = {"capacity_cores": 48, "capacity_basis": "cgroup_cpu_max", "cgroup": "/", "logical_cores": 192}
    gpu = {**gpu_document(["temperature_c", "clock_sm_mhz", "nvml_utilization_ratio", "memory.used_bytes"]),
           "hardware": {"cpu": {"logical_cores": 192, "node": node}}}
    gpu["series"].append(series("cpu.node.utilization_ratio", .75))
    role = {"metadata": {"runtime.monotonic_origin_s": 0}, "sampling": {"metric_config": []},
            "hardware": {"cpu": {"logical_cores": 192, "effective_cores": 32}},
            "series": [series("cpu.cgroup.utilization_ratio", .5), series("process.tree.rss_bytes", 2e9)]}
    (tmp_path / "app/artifacts/rtx").mkdir(parents=True)
    (tmp_path / "app/artifacts/gpu.json").write_text(json.dumps(gpu))
    (tmp_path / "app/artifacts/rtx/collector.json").write_text(json.dumps(role))
    reduce = lambda **opted: reduce_resources(tmp_path, {"app": ["rtx"]}, {"app": [{"uuid": "GPU-a"}]},
                                              {"clock_samples": [{"app": {}}]}, "app", 1.0, 9.0, .1, **opted)
    # Without node_cpu: the component's ratio only, as before; no node series, capacity or cores.
    hosts, observations, scalars, failures = reduce()
    assert failures == [] and set(scalars) == {"component.rtx.cpu", "component.rtx.ram",
                                               "device.app.GPU-a.active", "device.app.GPU-a.vram",
                                               "device.app.GPU-a.temperature", "device.app.GPU-a.clock"}
    assert "cpu_capacity" not in hosts[0] and "allowance_cores" not in observations["component.rtx.cpu"]
    hosts, observations, scalars, failures = reduce(node_cpu=True)
    assert failures == []
    assert scalars["component.rtx.cpu"][0] == approx(.5) and scalars["component.rtx.cpu_cores"] == (approx(16.0), "cores")
    assert observations["component.rtx.cpu"]["allowance_cores"] == 32
    assert scalars["node.app.cpu"][0] == approx(.75) and scalars["node.app.cpu_cores"] == (approx(36.0), "cores")
    assert observations["node.app.cpu"]["capacity"] == node and hosts[0]["cpu_capacity"] == node
    timeline = {s["id"]: s for s in hosts[0]["series"]}
    assert timeline["node.app.cpu"]["metric"] == "cpu" and "48 CPUs (cgroup_cpu_max, cgroup /)" in timeline["node.app.cpu"]["scope"]
    assert timeline["node.app.cpu"]["points"][0][1] == approx(75.0)


MIG_GPU = {"uuid": "GPU-a", "mig_mode": 1, "nvml_utilization_status": 3, "mig_instances": [
    {"gi": 1, "ci": 0, "index": 0, "uuid": "MIG-x", "total_memory_bytes": 50e9, "series_prefix": "gpu.0.mig0"},
    {"gi": 2, "ci": 0, "index": 1, "uuid": "MIG-y", "total_memory_bytes": 50e9, "series_prefix": "gpu.0.mig1"}]}


def reduce_mig(tmp_path, slices):
    gpu = {**gpu_document(["temperature_c", "clock_sm_mhz"]), "hardware": {"gpus": [MIG_GPU]}}
    gpu["series"] += [series(f"gpu.0.{name}.memory.used_bytes", value) for name, value in slices.items()]
    (tmp_path / "app/artifacts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "app/artifacts/gpu.json").write_text(json.dumps(gpu))
    return reduce_resources(tmp_path, {"app": []}, {"app": [{"uuid": "GPU-a"}]},
                            {"clock_samples": [{"app": {}}]}, "app", 1.0, 9.0, .1)


def test_each_mig_slice_has_its_own_vram_series_in_place_of_the_gpus(tmp_path):
    hosts, observations, scalars, failures = reduce_mig(tmp_path, {"mig0": 2e9, "mig1": 3e9})
    assert failures == [] and observations["device.app.GPU-a.vram"]["unsupported"] is True
    assert observations["device.app.GPU-a.active"]["unsupported"] is True
    assert scalars["device.app.MIG-x.vram"][0] == approx(2e9) and scalars["device.app.MIG-y.vram"][0] == approx(3e9)
    assert observations["device.app.MIG-x.vram"]["scope"] == "MIG slice's own used memory"
    assert "GPU-a: no vram samples, not measured: MIG-partitioned, each slice's used memory is measured instead." in hosts[0]["warnings"]
    assert {s["id"] for s in hosts[0]["series"] if s["metric"] == "vram"} >= {"device.app.MIG-x.vram", "device.app.MIG-y.vram"}


def test_a_mig_slice_without_its_used_memory_is_a_failure(tmp_path):
    _, _, _, failures = reduce_mig(tmp_path, {"mig0": 2e9})
    assert failures == ["device.app.MIG-y.vram: the MIG slice's used memory was not recorded"]


def test_enabled_mig_memory_cannot_disappear_behind_valid_parent_memory(tmp_path):
    gpu = {**gpu_document(["memory.used_bytes"]), "hardware": {"gpus": [MIG_GPU]}}
    gpu["sampling"]["metric_config"] = [{"name": "gpu.mig.memory.used_bytes", "enabled": True, "hz": 2}]
    (tmp_path / "app/artifacts").mkdir(parents=True)
    (tmp_path / "app/artifacts/gpu.json").write_text(json.dumps(gpu))
    _, _, _, failures = reduce_resources(tmp_path, {"app": []}, {"app": [{"uuid": "GPU-a"}]}, {}, "app", 1, 9, .1)
    assert failures == [f"device.app.MIG-{name}.vram: the MIG slice's used memory was not recorded" for name in ("x", "y")]
    # Explicitly disabled and older records without the new config keep parent-memory validation.
    for config in [[{"name": "gpu.mig.memory.used_bytes", "enabled": False, "hz": 2}], []]:
        gpu["sampling"]["metric_config"] = config
        (tmp_path / "app/artifacts/gpu.json").write_text(json.dumps(gpu))
        assert reduce_resources(tmp_path, {"app": []}, {"app": [{"uuid": "GPU-a"}]}, {}, "app", 1, 9, .1)[3] == []


@mark.parametrize("mig_hz,parent_hz", [(2, 10), (10, 2)])
def test_mig_memory_coverage_and_timeline_use_the_mig_sampling_rate(tmp_path, mig_hz, parent_hz):
    gpu = {**gpu_document([]), "hardware": {"gpus": [MIG_GPU]}}
    gpu["sampling"]["metric_config"] = [{"name": name, "enabled": True, "hz": hz} for name, hz in
        [("gpu.mig.memory.used_bytes", mig_hz), ("gpu.memory.used_bytes", parent_hz)]]
    times = [i / mig_hz for i in range(10 * mig_hz + 1)]
    gpu["series"] = [{"name": f"gpu.0.mig{i}.memory.used_bytes", "t": times, "v": [2e9] * len(times)} for i in (0, 1)]
    (tmp_path / "app/artifacts").mkdir(parents=True)
    (tmp_path / "app/artifacts/gpu.json").write_text(json.dumps(gpu))
    hosts, observations, _, failures = reduce_resources(tmp_path, {"app": []}, {"app": [{"uuid": "GPU-a"}]}, {}, "app", 1, 9, .1)
    assert failures == []
    assert observations["device.app.MIG-x.vram"]["coverage"] == approx(1)
    assert next(s for s in hosts[0]["series"] if s["id"] == "device.app.MIG-x.vram")["period_s"] == approx(1 / mig_hz)


@mark.parametrize("times", [None, [], [0, .1]])
def test_opted_in_node_cpu_without_samples_in_the_window_reports_a_warning(tmp_path, times):
    gpu = gpu_document(["nvml_utilization_ratio", "memory.used_bytes"])
    gpu["hardware"] = {"cpu": {"node": {"capacity_cores": 8, "capacity_basis": "logical_cores"}}}
    gpu["sampling"]["metric_config"] = [{"name": "cpu.node.utilization_ratio", "enabled": True, "hz": 10}]
    if times is not None:
        gpu["series"].append({"name": "cpu.node.utilization_ratio", "t": times, "v": [.5] * len(times)})
    (tmp_path / "app/artifacts").mkdir(parents=True)
    (tmp_path / "app/artifacts/gpu.json").write_text(json.dumps(gpu))
    hosts, observations, scalars, failures = reduce_resources(tmp_path, {"app": []}, {"app": [{"uuid": "GPU-a"}]},
                                                             {}, "app", 1, 9, .1, node_cpu=True)
    assert not observations["node.app.cpu"]["available"] and "node.app.cpu" not in scalars
    assert failures == []  # Optional node CPU reports a gap without invalidating the GPU measurements.
    assert "Node CPU covers less than 95% of the measured interval." in hosts[0]["warnings"]


def test_a_run_recorded_before_node_cpu_has_no_node_series(tmp_path):
    hosts, observations, scalars, _ = reduce(tmp_path, ["temperature_c", "clock_sm_mhz", "nvml_utilization_ratio", "memory.used_bytes"])
    assert "node.app.cpu" not in observations and "cpu_capacity" not in hosts[0]


def test_a_component_below_95_percent_fails_unless_the_caller_relaxes_coverage(tmp_path):
    def role(first_s):
        times = [round(first_s + i / 10, 3) for i in range(int((10 - first_s) * 10) + 1)]
        return {"metadata": {"runtime.monotonic_origin_s": 0}, "sampling": {"metric_config": []},
                "hardware": {"cpu": {"logical_cores": 8, "effective_cores": 8}},
                "series": [{"name": name, "t": times, "v": [.5] * len(times)}
                           for name in ("cpu.cgroup.utilization_ratio", "process.tree.rss_bytes")]}

    def run(first_s, **relaxed):
        (tmp_path / "app/artifacts/brain").mkdir(parents=True, exist_ok=True)
        (tmp_path / "app/artifacts/brain/collector.json").write_text(json.dumps(role(first_s)))
        hosts, _, _, failures = reduce_resources(tmp_path, {"app": ["brain"]}, {"app": []},
                                                 {"clock_samples": [{"app": {}}]}, "app", 1.0, 9.0, .1, **relaxed)
        return hosts[0]["warnings"], failures

    # ~90% of [1, 9] s: below the 95% requirement by default.
    assert run(1.8)[1] == ["component.brain.cpu: required measured-window coverage below 95%",
                           "component.brain.ram: required measured-window coverage below 95%"]
    warnings, failures = run(1.8, min_coverage=.8)  # Relaxed explicitly: a warning instead.
    assert failures == [] and any(w.startswith("component.brain.cpu covers 9") for w in warnings)
    assert run(5.0, min_coverage=.8)[1] == ["component.brain.cpu: required measured-window coverage below 80%",
                                            "component.brain.ram: required measured-window coverage below 80%"]


def test_a_single_host_run_without_clock_evidence_is_its_own_reference(tmp_path):
    (tmp_path / "app/artifacts").mkdir(parents=True)
    (tmp_path / "app/artifacts/gpu.json").write_text(json.dumps(gpu_document(["nvml_utilization_ratio", "memory.used_bytes"])))
    hosts, _, scalars, failures = reduce_resources(tmp_path, {"app": []}, {"app": [{"uuid": "GPU-a"}]}, {}, "app", 1.0, 9.0, .1)
    assert failures == [] and hosts[0]["alignment"]["basis"] == "reference host"
    assert scalars["device.app.GPU-a.active"][0] == 1.0
