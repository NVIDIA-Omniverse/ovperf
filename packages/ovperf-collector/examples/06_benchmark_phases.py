# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Snapshot, named recording windows, timings, and explicit output files.

Run in an empty output directory with ovperf-collector installed. Writes
snapshot.json, run.json, measure.json, measure.csv, and summary.csv.
"""

import json
import time

import ovperf_collector as pc


def check(status: int) -> None:
    if status != pc.API_SUCCESS:
        raise RuntimeError(f"Collector status {status}: {pc.get_last_error()}")


def main() -> None:
    if not pc.SUPPORTED:
        raise RuntimeError("Native collection is not supported on this platform")
    check(pc.init("service", gpu=False, max_samples=0))
    try:
        point = pc.snapshot(mode="fresh")
        with open("snapshot.json", "w", encoding="utf-8") as output:
            json.dump(point, output, indent=2)

        check(pc.start_collection())
        check(pc.set_metadata("workload", "example"))
        objects = pc.counter("scene.object_count", "count")
        rate = pc.FrameRate()
        durations = pc.Statistics()

        with pc.session("warmup") as warmup:
            if not warmup.id:
                raise RuntimeError("Could not begin warmup session")
            time.sleep(0.02)

        with pc.session("MEASURE") as measured:
            if not measured.id:
                raise RuntimeError("Could not begin measurement session")
            check(pc.annotate("measurement_started"))
            pc.frame_tick("render")
            for count in range(3):
                with pc.scope("step") as step:
                    time.sleep(0.1)  # Leave time for periodic observations.
                if step.elapsed_seconds is None:
                    raise RuntimeError("Scope duration is unavailable")
                durations.add(step.elapsed_seconds)
                rate.add(step.elapsed_seconds)
                objects.set(count + 1)
                pc.frame_tick("render")

        check(pc.stop_collection())
        check(pc.export("run.json"))
        check(measured.export("measure.json"))
        check(pc.export_csv("measure.csv", measured.id))
        check(pc.export_summary_csv("summary.csv", measured.id))
        print("Mean step duration (s):", durations.mean)
        print("Step-only FPS:", rate.fps)
        print("Recorded frame intervals:", measured.summary()["rate.render.interval_ms"])
    finally:
        pc.shutdown()


if __name__ == "__main__":
    main()
