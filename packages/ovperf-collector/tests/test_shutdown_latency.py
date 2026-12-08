# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stopping the collector must wake its sampler, including after restarts."""

from __future__ import annotations

import time

import ovperf_collector


def _wait_for_first_observation() -> None:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        rss = ovperf_collector.summary().get("process.memory.rss_bytes", {})
        if rss.get("n", 0) > 0:
            return
        time.sleep(0.005)
    raise AssertionError("sampler did not publish its first RSS observation")


def test_shutdown_wakes_sampler_across_restarts(monkeypatch):
    # A two-second period separates the missing wakeup from ordinary CI
    # scheduling noise. This tests lifecycle responsiveness, not sample cost.
    monkeypatch.setenv("OVPC_CPU_FREQ_SOURCE", "none")
    ovperf_collector.shutdown()
    for lifetime in range(3):
        assert ovperf_collector.init(
            f"prompt-stop-{lifetime}", sample_hz=0.5, gpu=False, nvtx=False
        ) == ovperf_collector.OK
        try:
            assert ovperf_collector.start_collection() == ovperf_collector.OK
            _wait_for_first_observation()
            started = time.monotonic()
            result = ovperf_collector.shutdown()
            elapsed = time.monotonic() - started
        finally:
            ovperf_collector.shutdown()
        assert result == ovperf_collector.OK
        assert not ovperf_collector.is_running()
        assert elapsed < 0.5, (
            f"lifetime {lifetime}: shutdown waited {elapsed:.3f}s for a 2s sample period"
        )


def test_final_reference_wakes_sampler_without_stopping_other_holders(monkeypatch):
    monkeypatch.setenv("OVPC_CPU_FREQ_SOURCE", "none")
    ovperf_collector.shutdown()
    assert ovperf_collector.init(
        "first-holder", sample_hz=0.5, gpu=False, nvtx=False
    ) == ovperf_collector.OK
    try:
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        assert ovperf_collector.init("second-holder") == ovperf_collector.API_ERROR_ALREADY_RUNNING
        _wait_for_first_observation()
        assert ovperf_collector.shutdown() == ovperf_collector.OK
        assert ovperf_collector.is_running(), "the second holder still owns the sampler"
        counter = ovperf_collector.counter("remaining-holder.value")
        counter.set(23.0)
        assert counter.last == 23.0

        started = time.monotonic()
        result = ovperf_collector.shutdown()
        elapsed = time.monotonic() - started
        assert result == ovperf_collector.OK
        assert not ovperf_collector.is_running()
        assert elapsed < 0.5, f"final release waited {elapsed:.3f}s for a 2s sample period"
    finally:
        # Release either outstanding reference if an assertion failed early.
        ovperf_collector.shutdown()
        ovperf_collector.shutdown()


def test_subnormal_sample_rate_stays_idle_and_stops_promptly(monkeypatch):
    # A positive rate is accepted even when its reciprocal overflows. It must
    # not produce an invalid deadline that turns the sampler into a busy loop.
    monkeypatch.setenv("OVPC_CPU_FREQ_SOURCE", "none")
    ovperf_collector.shutdown()
    assert ovperf_collector.init(
        "very-slow-sampler", sample_hz=5e-324, gpu=False, nvtx=False
    ) == ovperf_collector.OK
    try:
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        _wait_for_first_observation()
        time.sleep(0.05)
        observations = ovperf_collector.summary()["process.memory.rss_bytes"]["n"]
        started = time.monotonic()
        result = ovperf_collector.shutdown()
        elapsed = time.monotonic() - started
    finally:
        ovperf_collector.shutdown()
    assert result == ovperf_collector.OK
    assert not ovperf_collector.is_running()
    assert observations == 1, "an unrepresentable period caused premature sampling"
    assert elapsed < 0.5, f"shutdown waited {elapsed:.3f}s at a subnormal sample rate"
