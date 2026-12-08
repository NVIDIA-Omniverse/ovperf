# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded public-runtime races, with subprocess isolation for deadlocks."""
from __future__ import annotations

import concurrent.futures
import ctypes
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import threading

import pytest

import ovperf_collector as ovpc


def _mixed(threads: int, directory: Path, iterations: int) -> None:
    path = directory / "shared.json"
    barrier = threading.Barrier(threads)
    assert ovpc.init(gpu=False, nvtx=False, metrics={"*": False}) == ovpc.OK
    try:
        assert ovpc.set_auto_flush(str(path), 1) == ovpc.OK
        assert ovpc.start_collection() == ovpc.OK

        def worker(index: int) -> dict:
            name = f"mixed.worker.{index}"
            rng = random.Random(0x12936A5 ^ index)
            assert ovpc.set_thread_name(name) == ovpc.OK
            barrier.wait(timeout=10)
            counter = ovpc.counter(name, "count")
            for value in range(iterations):
                counter.set(value)
                action = rng.randrange(5)
                if action == 0:
                    snapshot = ovpc.snapshot(mode="fresh")
                    assert math.isfinite(snapshot["timestamp"])
                    for observation in snapshot["metrics"].values():
                        if observation["value"] is not None:
                            assert math.isfinite(observation["value"])
                elif action == 1:
                    assert ovpc.flush_now() == ovpc.OK
                elif action == 2:
                    assert ovpc.export(str(path)) == ovpc.OK
                elif action == 3:
                    with ovpc.scope(name, nvtx=False) as span:
                        pass
                    assert span.elapsed_seconds is not None
                else:
                    assert isinstance(ovpc.hardware_info(), dict)
            return ovpc.snapshot(mode="fresh")

        with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
            snapshots = list(pool.map(worker, range(threads)))
        assert ovpc.set_auto_flush(str(path), 0) == ovpc.OK
        assert ovpc.stop_collection() == ovpc.OK
        assert ovpc.flush_now() == ovpc.OK
        assert ovpc.shutdown() == ovpc.OK
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["schema"] == "ovperf_collector.run.v1"
        series = {item["name"]: item for item in document["series"]}
        for index in range(threads):
            name = f"mixed.worker.{index}"
            assert document["summary"][name]["n"] == iterations
            assert series[name]["v"] == list(range(iterations))
        assert not list(directory.glob("*.tmp.*"))
        assert all(math.isfinite(snapshot["timestamp"]) for snapshot in snapshots)
    finally:
        ovpc.shutdown()


def _callback_unregister() -> None:
    assert ovpc.init(gpu=False, nvtx=False, metrics={"*": False}) == ovpc.OK
    entered, release = threading.Event(), threading.Event()
    observed: list[int] = []
    userdata = ctypes.c_int(77)
    callback_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)

    @callback_type
    def callback(_event, user):
        entered.set()
        if release.wait(timeout=10):
            observed.append(ctypes.cast(user, ctypes.POINTER(ctypes.c_int)).contents.value)

    producer = None
    try:
        assert ovpc.start_collection() == ovpc.OK
        slot = ovpc.metric("callback.inflight", "count")
        assert slot >= 0
        assert ovpc.lib.ovpc_set_gauge_callback(
            ctypes.cast(callback, ctypes.c_void_p), ctypes.byref(userdata)
        ).status == ovpc.OK
        producer = threading.Thread(target=ovpc.record, args=(slot, 1))
        producer.start()
        assert entered.wait(timeout=10)
        # Unregistration prevents future dispatch; the already executing
        # callback and its userdata remain owned until the producer joins.
        assert ovpc.lib.ovpc_set_gauge_callback(None, None).status == ovpc.OK
        release.set()
        producer.join(timeout=10)
        assert not producer.is_alive() and observed == [77]
        ovpc.record(slot, 2)
        assert observed == [77]
        assert ovpc.summary()["callback.inflight"]["n"] == 2
    finally:
        release.set()
        if producer is not None:
            producer.join(timeout=10)
        ovpc.lib.ovpc_set_gauge_callback(None, None)
        ovpc.shutdown()
        # Keep both Python objects reachable through native callback completion.
        assert callback and userdata.value == 77


@pytest.mark.parametrize("threads", [1, 2, 4, 8, 16, 32])
def test_mixed_native_calls(threads, tmp_path):
    iterations = int(os.environ.get("OVPC_CONCURRENCY_ITERATIONS", "20"))
    assert 1 <= iterations <= 10000
    subprocess.run(
        [sys.executable, __file__, "mixed", str(threads), str(tmp_path), str(iterations)],
        check=True, timeout=120,
    )


def test_callback_unregister_preserves_inflight_call():
    subprocess.run([sys.executable, __file__, "callback"], check=True, timeout=30)


if __name__ == "__main__":
    if sys.argv[1] == "mixed":
        _mixed(int(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
    else:
        assert sys.argv[1] == "callback"
        _callback_unregister()
