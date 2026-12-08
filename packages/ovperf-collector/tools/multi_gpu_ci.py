#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Required two-physical-GPU CI workloads and metric checks (never skip)."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import ovperf_collector as pc


def require(condition, message):
    if not condition:
        raise ValueError(message)


def physical_uuids(hardware):
    uuids = [d.get("uuid", "") for d in hardware.get("gpus", [])]
    require(len(uuids) == 2 and len(set(uuids)) == 2 and
            all(u.startswith("GPU-") for u in uuids),
            "CI requires exactly two identifiable physical GPUs")
    return uuids


def audit(directory, profile):
    """Check saved observations, including independent CUDA workload identities."""
    directory = Path(directory)
    doc = json.loads((directory / "collector.json").read_text())
    validation = json.loads((directory / "validation.json").read_text())
    snapshots = json.loads((directory / "snapshots.json").read_text())
    manifest = doc["gpu_devices"]
    devices = manifest["devices"]
    require(validation["passed"] and validation["verified_pid_scope"], "workload/PID preflight failed")
    require(len(devices) == 2 and len({d["uuid"] for d in devices}) == 2, "two distinct devices required")
    require(manifest["selection_mode"] == "explicit", "explicit physical selection required")
    require(len(snapshots) >= 2, "fresh snapshots missing")
    require(all(s["gpu_devices"] == manifest for s in snapshots), "snapshot identity mismatch")
    for name in ("samples.csv", "summary.csv"):
        require((directory / name).stat().st_size > 0, f"empty {name}")
        metadata = json.loads((directory / (name + ".metadata.json")).read_text())
        require(metadata["gpu_devices"] == manifest, "CSV identity mismatch")
    workers = [json.loads(p.read_text()) for p in (directory / "native").glob("worker-*.json")]
    require(len(workers) == (1 if profile == "synthetic" else 2), "workload identities missing")
    expected = {d["uuid"] for d in devices}
    if profile == "synthetic":
        require({d["uuid"] for d in workers[0]["devices"]} == expected, "single PID did not use both GPUs")
    else:
        require({w["rank"] for w in workers} == {0, 1} and len({w["pid"] for w in workers}) == 2,
                "two independent ranks required")
        require(all(len(w["devices"]) == 1 and w["world_size"] == 2 for w in workers), "worker placement invalid")
        require({w["devices"][0]["uuid"] for w in workers} == expected, "workers did not use distinct GPUs")
    series = {s["name"]: s for s in doc["series"]}
    result = {}
    for device in devices:
        prefix = device["series_prefix"]
        counts = {}
        for suffix in ("nvml_utilization_ratio", "memory.used_bytes", "memory.attributed_bytes",
                       "memory.residual_bytes", "process.complete_code", "process.compute_status_code", "process.graphics_status_code"):
            values = series.get(prefix + "." + suffix, {}).get("v", [])
            require(len(values) >= 5 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values),
                    f"missing/invalid {prefix}.{suffix}")
            if suffix == "nvml_utilization_ratio":
                require(all(0 <= v <= 1 for v in values), "utilization outside [0,1]")
            elif suffix == "process.complete_code":
                require(all(v == 1 for v in values), "incomplete process enumeration")
            elif suffix.endswith("_status_code"):
                require(all(v == 0 for v in values), "process source failed")
            elif suffix != "memory.residual_bytes":
                require(all(0 <= v < 2**63 for v in values), "invalid memory or unavailable sentinel")
            counts[suffix] = len(values)
        for worker in workers:
            if device["uuid"] not in {d["uuid"] for d in worker["devices"]}:
                continue
            pid = worker["pid"]
            values = series.get(f"{prefix}.process.pid{pid}.memory_bytes", {}).get("v", [])
            require(values and all(v is None or (math.isfinite(v) and 0 <= v < 2**63) for v in values)
                    and any(v is not None and v > 0 for v in values), "CUDA PID/device memory missing or invalid")
            require(pid in validation["device_pids"][device["id"]], "CUDA PID differs from observed process")
        for snapshot in snapshots:
            metrics = snapshot["metrics"]
            def value(suffix):
                item = metrics.get(prefix + "." + suffix, {})
                require(item.get("fresh") and item.get("available"), f"snapshot missing {prefix}.{suffix}")
                require(isinstance(item.get("value"), (int, float)) and math.isfinite(item["value"]), "invalid snapshot value")
                return item["value"]
            used, attributed, residual = [value("memory." + n) for n in ("used_bytes", "attributed_bytes", "residual_bytes")]
            require(0 <= value("nvml_utilization_ratio") <= 1, "snapshot utilization invalid")
            require(value("process.complete_code") == 1, "snapshot process enumeration incomplete")
            require(value("process.compute_status_code") == value("process.graphics_status_code") == 0, "snapshot source failure")
            require(abs(used - attributed - residual) <= 1, "residual arithmetic mismatch")
            pid_sum = sum(m["value"] for n, m in metrics.items() if n.startswith(prefix + ".process.pid")
                          and n.endswith(".memory_bytes") and m.get("available") and m.get("fresh"))
            require(abs(pid_sum - attributed) <= 1, "attributed PID sum mismatch")
        result[device["uuid"]] = counts
    return {"passed": True, "profile": profile, "snapshots": len(snapshots), "devices": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload-python", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    try:
        hardware = pc.hardware_info()
        (output / "hardware.json").write_text(json.dumps(hardware, indent=2))
        uuids = physical_uuids(hardware)
        listing = subprocess.run(["nvidia-smi", "-L"], check=True, capture_output=True, text=True, timeout=30).stdout
        (output / "nvidia-smi.txt").write_text(listing)
        require("MIG " not in listing, "MIG instances do not satisfy physical-GPU CI")
        environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(uuids)}
        for profile in ("synthetic", "workers"):
            destination = output / profile
            command = [sys.executable, str(Path(__file__).with_name("multi_gpu_check.py")),
                       "--gpu-devices", ",".join(uuids), "--require-multi-gpu", "--timeout", "120",
                       "--profile", profile, "--workload-python", args.workload_python, "--output", str(destination)]
            try:
                with (output / f"{profile}.log").open("w") as log:
                    subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
                results[profile] = audit(destination, profile)
            except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
                results[profile] = {"passed": False, "error": str(exc)}
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
        results["preflight"] = {"passed": False, "error": str(exc)}
    passed = len(results) == 2 and all(r["passed"] for r in results.values())
    report = {"passed": passed, "results": results}
    (output / "validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
