#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare reference/candidate collectors on the same fixed two-GPU workload.

Exit 0: no regression detected at the reported sensitivity; 1: regression or
invalid measurement; 2: inconclusive. Each pair includes a repeated reference
control. Thresholds come from those controls, not from the candidate results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import select
import signal
import statistics
import subprocess
import sys
import time

METRICS = ("cpu_ms_per_second", "rss_bytes", "snapshot_p50_ms", "snapshot_p95_ms",
           "export_ms", "cadence_p95_ms", "throughput")
# Same host-workload reproducibility ceiling as bench/overhead.c.
MAX_THROUGHPUT_CONTROL_NOISE = 0.03
MIN_REPETITIONS = 7


def save(path, document):
    Path(path).write_text(json.dumps(document, indent=2, allow_nan=False))


def quantile(values, fraction):
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)]


def summarize(rows):
    """Use complete paired controls; never silently drop failed/invalid trials."""
    results = {}
    for count in (1, 2):
        selected = [r for r in rows if r["devices"] == count]
        repetitions = sorted({r["repetition"] for r in selected})
        if len(repetitions) < MIN_REPETITIONS:
            raise ValueError("at least seven complete repetitions per GPU count are required")
        triples = []
        for repeat in repetitions:
            trial = [r for r in selected if r["repetition"] == repeat]
            if len(trial) != 3 or {r["arm"] for r in trial} != {"reference_a", "reference_b", "candidate"}:
                raise ValueError("each repetition requires two reference controls and one candidate")
            triple = {r["arm"]: r for r in trial}
            for row in trial:
                for metric in METRICS:
                    value = row[metric]
                    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                        raise ValueError(f"invalid {metric} observation")
            triples.append(triple)
        comparisons = {}
        for metric in METRICS:
            controls, changes, references, candidates = [], [], [], []
            for trial in triples:
                a, b, c = (trial[arm][metric] for arm in ("reference_a", "reference_b", "candidate"))
                center = math.sqrt(a * b)
                controls.append(abs(math.log(b / a)))
                # Positive always means worse, including throughput loss.
                changes.append(math.log(center / c if metric == "throughput" else c / center))
                references.append(center)
                candidates.append(c)
            # Allow twice the largest observed reference/reference difference.
            # Page granularity is the minimum observable RSS difference.
            floor = math.log1p(mmap.PAGESIZE / min(references)) if metric == "rss_bytes" else 0.0
            envelope = max(2 * max(controls), floor)
            median = statistics.median(changes)
            noisy = metric == "throughput" and math.expm1(max(controls)) > MAX_THROUGHPUT_CONTROL_NOISE
            if noisy:
                status = "inconclusive"
            elif all(change > envelope for change in changes):
                # Seven paired exceedances: one-sided sign probability <= 1/128.
                status = "regression"
            elif median > envelope:
                status = "inconclusive"
            else:
                status = "within_control_envelope"
            comparisons[metric] = {
                "status": status, "reference_median": statistics.median(references),
                "candidate_median": statistics.median(candidates),
                "median_cost_increase_percent": 100 * math.expm1(median),
                "control_noise_percent": 100 * math.expm1(max(controls)),
                "detection_envelope_percent": 100 * math.expm1(envelope),
            }
        results[str(count)] = comparisons
    states = [m["status"] for c in results.values() for m in c.values()]
    status = "regression" if "regression" in states else "inconclusive" if "inconclusive" in states else "passed"
    return {"status": status, "comparisons": results}


def read_line(process, timeout=90):
    if not select.select([process.stdout], [], [], timeout)[0]:
        raise TimeoutError("CUDA workload did not respond")
    line = process.stdout.readline()
    if not line:
        raise RuntimeError("CUDA workload exited before completing the handshake")
    return json.loads(line)


def run_trial(command, log, environment, timeout):
    """Own the whole observer/workload process group, including on timeout."""
    trial = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                             env=environment, start_new_session=True)
    try:
        status = trial.wait(timeout=timeout)
        if status:
            raise subprocess.CalledProcessError(status, command)
    finally:
        try:
            os.killpg(trial.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        trial.wait()


def measure(args):
    """One isolated observer process, using the requested wrapper/native pair."""
    import psutil
    import ovperf_collector as pc

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    process = psutil.Process()
    child = None
    owned = False
    try:
        if Path(pc.library_path()).resolve() != Path(os.environ["OVPC_LIBRARY"]).resolve():
            raise ValueError("loaded native library differs from the requested build")
        with (output / "workload.stderr").open("w") as errors:
            child = subprocess.Popen(
                [args.workload_python, str(Path(__file__).with_name("multi_gpu_perf_workload.py"))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, text=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(args.gpu_uuids)},
            )
            ready = read_line(child)
            if not ready.get("ready") or len(set(ready["devices"])) != 2 or set(ready["devices"]) != set(args.gpu_uuids):
                raise ValueError("workload CUDA identities do not match the two physical GPUs")
            selected = args.gpu_uuids[:args.devices]
            start = time.perf_counter()
            status = pc.init(component="mgpu-perf", sample_hz=10, gpu_devices=selected, gpm=False,
                             nvtx=False, nvtx_counters=False, max_samples=2048,
                             metrics={"*": False, "gpu.memory.used_bytes": True,
                                      "gpu.nvml_utilization_ratio": True, "gpu.process.memory_bytes": True})
            if status != pc.OK:
                raise RuntimeError(f"collector init failed: {pc.get_last_error()}")
            owned = True
            initialization_ms = (time.perf_counter() - start) * 1000
            pc.snapshot(mode="fresh")  # Prime reusable process buffers outside the CPU interval.
            if pc.start_collection() != pc.OK:
                raise RuntimeError("collector start failed")
            time.sleep(.25)  # Ensure initial sampler work is outside steady-state accounting.
            cpu_start, wall_start = time.process_time(), time.monotonic()
            child.stdin.write(json.dumps({"seconds": args.seconds}) + "\n")
            child.stdin.flush()
            workload = read_line(child, args.seconds + 60)
            cpu_ms = (time.process_time() - cpu_start) * 1000
            wall = time.monotonic() - wall_start
            rss = process.memory_info().rss
            if pc.stop_collection() != pc.OK:
                raise RuntimeError("collector stop failed")
            latencies = []
            for _ in range(100):
                start = time.perf_counter()
                snapshot = pc.snapshot(mode="fresh")
                latencies.append((time.perf_counter() - start) * 1000)
                if {d["uuid"] for d in snapshot["gpu_devices"]["devices"]} != set(selected):
                    raise ValueError("snapshot device selection changed")
                for d in snapshot["gpu_devices"]["devices"]:
                    for suffix in ("memory.used_bytes", "nvml_utilization_ratio", "process.complete_code"):
                        value = snapshot["metrics"][d["series_prefix"] + "." + suffix]
                        if not value["available"] or not value["fresh"]:
                            raise ValueError("fresh snapshot is missing a required observation")
                        if suffix == "process.complete_code" and value["value"] != 1:
                            raise ValueError("incomplete process observations cannot be a performance result")
            start = time.perf_counter()
            if pc.export(str(output / "collector.json")) != pc.OK:
                raise RuntimeError("collector export failed")
            export_ms = (time.perf_counter() - start) * 1000
            doc = json.loads((output / "collector.json").read_text())
            gaps = []
            sample_counts = {}
            for d in doc["gpu_devices"]["devices"]:
                prefix = d["series_prefix"]
                series = next(s for s in doc["series"] if s["name"] == prefix + ".memory.used_bytes")
                if len(series["t"]) < args.seconds * 5:
                    raise ValueError("collector missed more than half its requested samples")
                sample_counts[d["uuid"]] = len(series["t"])
                gaps.extend((b - a) * 1000 for a, b in zip(series["t"], series["t"][1:]))
                pid = next((s for s in doc["series"] if s["name"] == f"{prefix}.process.pid{child.pid}.memory_bytes"), None)
                if not pid or not any(v is not None and v > 0 for v in pid["v"]):
                    raise ValueError("CUDA PID memory is absent from the selected GPU")
            result = {
                "cpu_ms_per_second": cpu_ms / wall, "rss_bytes": rss,
                "snapshot_p50_ms": statistics.median(latencies), "snapshot_p95_ms": quantile(latencies, .95),
                "export_ms": export_ms, "cadence_p95_ms": quantile(gaps, .95),
                "throughput": workload["throughput"], "initialization_ms": initialization_ms,
                "observer_seconds": wall, "workload": workload, "workload_identity": ready,
                "gpu_uuids": selected, "sample_counts": sample_counts,
                "wrapper_version": pc.__version__, "native_version": pc.get_version(),
                "wrapper_path": pc.__file__, "library_path": pc.library_path(),
                "library_sha256": hashlib.sha256(Path(pc.library_path()).read_bytes()).hexdigest(),
                "snapshot_latencies_ms": latencies,
            }
            save(output / "measurement.json", result)
            child.stdin.write("stop\n")
            child.stdin.flush()
            if child.wait(timeout=20) != 0:
                raise RuntimeError("CUDA workload failed during shutdown")
            return 0
    finally:
        if owned:
            pc.stop_collection()
            pc.shutdown()
        if child is not None:
            if child.poll() is None:
                child.kill()
            child.wait()


def compare(args):
    import ovperf_collector as pc

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    report = {"schema": "ovperf_collector.mgpu_performance.v1", "status": "error"}
    try:
        # Freeze both scripts so edits during a local comparison cannot change
        # the workload or observer midway through its paired repetitions.
        frozen_script = output / "multi_gpu_perf.py"
        frozen_script.write_bytes(Path(__file__).read_bytes())
        frozen_workload = output / "multi_gpu_perf_workload.py"
        frozen_workload.write_bytes(Path(__file__).with_name("multi_gpu_perf_workload.py").read_bytes())
        hardware = pc.hardware_info()
        uuids = [d["uuid"] for d in hardware.get("gpus", [])]
        if len(uuids) != 2 or len(set(uuids)) != 2 or not all(u.startswith("GPU-") for u in uuids):
            raise ValueError("performance comparison requires exactly two physical GPUs")
        listing = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True, timeout=30).stdout
        if "MIG " in listing:
            raise ValueError("MIG is not supported by this physical-GPU comparison")
        report.update(hardware=hardware, seconds=args.seconds, repetitions=args.repetitions,
                      reference_revision=args.reference_revision, candidate_revision=args.candidate_revision,
                      reference_source=str(args.reference_source.resolve()), candidate_source=str(args.candidate_source.resolve()),
                      profile={"sample_hz": 10, "max_samples": 2048, "gpm": False, "nvtx": False},
                      workload_sha256=hashlib.sha256(frozen_workload.read_bytes()).hexdigest())
        if args.repetitions < MIN_REPETITIONS:
            raise ValueError("performance verdict requires at least seven repetitions")
        for repeat in range(args.repetitions):
            for count in ((1, 2) if repeat % 2 == 0 else (2, 1)):
                arms = ("reference_a", "candidate", "reference_b") if repeat % 2 == 0 else ("candidate", "reference_a", "reference_b")
                for arm in arms:
                    reference = arm.startswith("reference")
                    source = args.reference_source if reference else args.candidate_source
                    library = args.reference_library if reference else args.candidate_library
                    destination = output / f"{repeat}-{count}-{arm}"
                    command = [sys.executable, str(frozen_script), "--measure", "--output", str(destination),
                               "--workload-python", args.workload_python, "--devices", str(count),
                               "--seconds", str(args.seconds), "--gpu-uuids", *uuids]
                    with (output / f"{destination.name}.log").open("w") as log:
                        run_trial(command, log,
                                  {**os.environ, "PYTHONPATH": str(source.resolve()), "OVPC_LIBRARY": str(library.resolve())},
                                  args.seconds + 150)
                    row = json.loads((destination / "measurement.json").read_text())
                    row.update(repetition=repeat, devices=count, arm=arm)
                    rows.append(row)
                    save(output / "raw.json", rows)
                    print(f"measured repetition={repeat} GPUs={count} arm={arm}", flush=True)
        report.update(summarize(rows))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        report.update(status="error", error=str(error))
    save(output / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return {"passed": 0, "regression": 1, "error": 1, "inconclusive": 2}[report["status"]]


def cancel(signum, _frame):
    # A supervising process may stop the comparison while run_trial owns a detached
    # observer/CUDA group. Unwind its finally instead of abandoning that group.
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.platform != "linux":
        parser.error("this GPU qualification tool requires Linux; native Windows and macOS collection is supported separately")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workload-python", required=True)
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--reference-source", type=Path)
    parser.add_argument("--reference-library", type=Path)
    parser.add_argument("--candidate-source", type=Path, default=Path(__file__).parents[1] / "src")
    parser.add_argument("--candidate-library", type=Path)
    parser.add_argument("--reference-revision", default="unspecified")
    parser.add_argument("--candidate-revision", default="unspecified")
    parser.add_argument("--measure", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--devices", type=int, choices=(1, 2))
    parser.add_argument("--gpu-uuids", nargs=2)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds < 1:
        parser.error("--seconds must be finite and at least one")
    if not args.measure and not all((args.reference_source, args.reference_library, args.candidate_library)):
        parser.error("comparison requires reference source/library and candidate library")
    previous = signal.signal(signal.SIGTERM, cancel)
    try:
        return measure(args) if args.measure else compare(args)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
