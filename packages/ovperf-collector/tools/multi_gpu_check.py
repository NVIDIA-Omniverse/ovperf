#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observe an existing workload on explicitly selected physical GPUs.

Run this with the collector environment; the command uses its own runtime.
Output retains the raw benchmark log, snapshots, run, CSV context and PID/start
identities. Device utilization includes unrelated processes on those devices.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil
import ovperf_collector as pc


def snapshot_totals(snapshot, workload_pids=None, *, verified_pid_scope=False):
    """Complete fresh device/driver-attributed totals; never sum device peaks.

    A verified PID mapping must include every selected device. An explicit
    empty list means verified no workload PIDs on that device; omission means
    unknown coverage and cannot contribute a complete zero.
    """
    devices = snapshot.get("gpu_devices", {}).get("devices", [])
    values, times = [], {}
    metrics = snapshot.get("metrics", {})
    complete = bool(devices) and (workload_pids is None or verified_pid_scope)
    seen = set()
    for device in devices:
        identity, prefix = device["id"], device["series_prefix"]
        if identity in seen:
            continue
        seen.add(identity)
        if workload_pids is None:
            names = [prefix + ".memory.used_bytes"]
        else:
            if identity not in workload_pids:
                complete = False
                continue
            status = metrics.get(prefix + ".process.complete_code", {})
            complete &= status.get("value") == 1 and status.get("fresh", False) and status.get("available", False)
            names = [f"{prefix}.process.pid{pid}.memory_bytes" for pid in set(workload_pids[identity])]
        for name in names:
            item = metrics.get(name, {})
            valid = item.get("available", False) and item.get("fresh", False)
            complete &= valid
            if valid:
                values.append(item["value"])
                times[name] = item["timestamp"]
    manifest = snapshot.get("gpu_devices", {})
    if manifest.get("selection_mode") == "nvml_all":
        complete &= manifest.get("inventory_complete", False)
    return {"complete": bool(complete), "bytes": sum(values) if complete else None, "acquisition_times": times}


def benchmark_command(profile, python, output):
    """Build only the bundled CUDA workloads; external applications supply argv."""
    if profile not in ("synthetic", "workers"):
        raise ValueError(f"unsupported workload profile: {profile}")
    script = Path(__file__).resolve().parents[1] / "examples/multi_gpu_workload.py"
    prefix = [python]
    if profile == "workers":
        prefix += ["-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc-per-node=2", "--max-restarts=0"]
    return [*prefix, str(script), "--output", str(Path(output).resolve() / "native"), "--seconds", "8"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.platform != "linux":
        parser.error("this GPU qualification tool requires Linux; native Windows and macOS collection is supported separately")
    parser.add_argument("--gpu-devices", required=True, help="Comma-separated full GPU UUIDs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--require-multi-gpu", action="store_true")
    parser.add_argument("--sample-hz", type=float, default=10)
    parser.add_argument("--profile", choices=["synthetic", "workers"])
    parser.add_argument("--workload-python", help="Python executable or runtime bootstrap wrapper")
    parser.add_argument("--workload-cwd", type=Path, default=Path.cwd(),
                        help="Workload working directory (default: caller's directory)")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    args.output = args.output.resolve()
    if args.profile:
        if command or not args.workload_python:
            parser.error("--profile requires --workload-python and excludes a raw command")
        command = benchmark_command(args.profile, args.workload_python, args.output)
    if not command:
        parser.error("workload command required after --")
    args.workload_cwd = args.workload_cwd.resolve()
    if not args.workload_cwd.is_dir():
        parser.error("--workload-cwd must be an existing directory")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "native").mkdir()
    rc = pc.init(gpu_devices=args.gpu_devices.split(","), sample_hz=args.sample_hz,
                 gpm=False, metrics={"gpu.nvml*": True, "gpu.memory.attributed_bytes": True,
                                     "gpu.memory.residual_bytes": True})
    if rc:
        error = pc.get_last_error()
        (args.output / "validation.json").write_text(json.dumps({"passed": False, "error": error, "stage": "initialization"}))
        raise RuntimeError(error)
    child = None
    snapshots, processes = [], {}
    failure = None
    observer_namespace = os.readlink("/proc/self/ns/pid")
    try:
        initial = pc.snapshot(mode="fresh")
        manifest = initial["gpu_devices"]
        if args.require_multi_gpu and len(manifest["devices"]) < 2:
            raise RuntimeError("two usable selected GPUs required")
        (args.output / "command.json").write_text(json.dumps({
            "argv": command, "cwd": str(args.workload_cwd),
            "collector_version": pc.__version__, "gpu_devices": manifest,
            "observer_pid_namespace": observer_namespace,
            "environment": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "NCCL_CUMEM_ENABLE")},
            "child_cuda_visible_devices": args.gpu_devices if args.profile else os.environ.get("CUDA_VISIBLE_DEVICES"),
            "workload_output": str(args.output / "native"),
        }, indent=2))
        if pc.start_collection():
            raise RuntimeError(pc.get_last_error())
        start = time.monotonic()
        with (args.output / "workload.log").open("w") as log:
            environment = {**os.environ, "OVPC_WORKLOAD_OUTPUT": str(args.output / "native")}
            if args.profile:
                environment["CUDA_VISIBLE_DEVICES"] = args.gpu_devices
            child = subprocess.Popen(command, cwd=args.workload_cwd, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, env=environment)
            while child.poll() is None:
                try:
                    parent = psutil.Process(child.pid)
                    for process in [parent, *parent.children(recursive=True)]:
                        processes[process.pid] = {"pid": process.pid, "start_time": process.create_time(), "name": process.name(),
                            "local_rank": process.environ().get("LOCAL_RANK"),
                            "pid_namespace": os.readlink(f"/proc/{process.pid}/ns/pid")}
                except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                    pass
                snapshots.append(pc.snapshot(mode="fresh"))
                if time.monotonic() - start > args.timeout:
                    raise TimeoutError(f"benchmark exceeded {args.timeout}s")
                time.sleep(.5)
            if child.returncode:
                raise RuntimeError(f"benchmark exited {child.returncode}; see workload.log")
    except Exception as exc:
        failure = str(exc)
    finally:
        if child and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
        pc.stop_collection()
        doc = pc.run()
        pc.export(str(args.output / "collector.json"))
        pc.export_csv(str(args.output / "samples.csv"), include_context=True)
        pc.export_summary_csv(str(args.output / "summary.csv"), include_context=True)
        pc.shutdown()
    pairs = {}
    for device in doc.get("gpu_devices", {}).get("devices", []):
        prefix = device["series_prefix"]
        observed = []
        for pid in processes:
            name = f"{prefix}.process.pid{pid}.memory_bytes"
            if any(s["name"] == name and any(v is not None and v > 0 for v in s["v"]) for s in doc["series"]):
                observed.append(pid)
        pairs[device["id"]] = observed
    if not failure and (not pairs or any(not pids for pids in pairs.values())):
        failure = "workload PID memory was not observed on every selected GPU"
    verified_scope = bool(pairs) and all(pairs.values()) and all(processes[pid].get("pid_namespace") == observer_namespace
                         for pids in pairs.values() for pid in pids)
    if pairs and not verified_scope:
        failure = failure or "workload PID namespace differs from the observer namespace"
    snapshot_coverage = {}
    for device in doc.get("gpu_devices", {}).get("devices", []):
        name = device["series_prefix"] + ".memory.used_bytes"
        snapshot_coverage[device["id"]] = any(
            s.get("metrics", {}).get(name, {}).get("available", False)
            and s["metrics"][name].get("fresh", False) for s in snapshots)
    if not snapshot_coverage or not all(snapshot_coverage.values()):
        failure = failure or "fresh device memory snapshots missing"
    result = {"passed": failure is None, "error": failure, "exit_code": child.returncode if child else None,
              "device_pids": pairs, "verified_pid_scope": verified_scope, "fresh_snapshot_coverage": snapshot_coverage,
              "processes": list(processes.values()), "snapshot_count": len(snapshots)}
    (args.output / "validation.json").write_text(json.dumps(result, indent=2))
    (args.output / "snapshots.json").write_text(json.dumps(snapshots))
    print(json.dumps(result, indent=2), flush=True)
    return 0 if failure is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
