# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared status reads preserve selected outputs and independent scheduling."""

import threading
import time

import ovperf_collector as ovpc


PEAK = "process.memory.peak_rss_bytes"
THREADS = "process.threads_count"


def test_peak_rss_fresh_snapshot_without_threads():
    ovpc.shutdown()
    assert ovpc.init(gpu=False, metrics={"*": False, PEAK: True}) == ovpc.OK
    try:
        metrics = ovpc.snapshot(mode="fresh")["metrics"]
        assert metrics[PEAK]["available"]
        assert metrics[PEAK]["value"] > 0
        assert THREADS not in metrics
    finally:
        ovpc.shutdown()


def test_fresh_snapshot_reads_selected_threads_between_periodic_deadlines():
    ovpc.shutdown()
    assert ovpc.init(gpu=False, metrics={
        "*": False,
        PEAK: {"enabled": True, "hz": 200},
        THREADS: {"enabled": True, "hz": 1},
    }) == ovpc.OK
    stop = threading.Event()
    worker = threading.Thread(target=stop.wait)
    try:
        assert ovpc.start_collection() == ovpc.OK
        before = ovpc.snapshot(mode="fresh")["metrics"][THREADS]
        assert before["available"] and before["value"] > 0
        worker.start()
        time.sleep(0.12)
        current = ovpc.snapshot(mode="fresh")["metrics"]
        assert current[THREADS]["available"]
        assert current[THREADS]["value"] >= before["value"] + 1
        assert current[PEAK]["available"] and current[PEAK]["value"] > 0
        # Fresh queries must not insert 200 Hz thread samples into the
        # recording or advance the thread metric's independent deadline.
        series = {entry["name"]: entry for entry in ovpc.run()["series"]}
        assert len(series[PEAK]["t"]) >= 2 * len(series[THREADS]["t"])
        assert len(series[THREADS]["t"]) <= 2
    finally:
        stop.set()
        if worker.ident:
            worker.join(timeout=2)
        ovpc.shutdown()
