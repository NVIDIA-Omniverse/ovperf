# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public lifecycle and point-query behavior, including result ownership."""
from __future__ import annotations

import json
import math
import time

import pytest

import ovperf_collector as ovpc


def api():
    for name in ("start_collection", "stop_collection", "is_initialized", "is_collecting", "snapshot", "read_system_cpu"):
        assert hasattr(ovpc, name), f"missing explicit collection API: {name}"


@pytest.fixture
def prepared():
    api()
    assert ovpc.init(gpu=False, metrics={"*": False, "process.memory.rss_bytes": True}) == ovpc.OK
    try:
        yield
    finally:
        ovpc.shutdown()


def test_init_only_point_read_has_no_history_and_owns_data(prepared):
    assert ovpc.is_initialized() and not ovpc.is_collecting() and not ovpc.is_running()
    cold = ovpc.snapshot(mode="latest")
    assert set(cold["metrics"]) == {"process.memory.rss_bytes"}
    assert cold["metrics"]["process.memory.rss_bytes"]["value"] is None
    point = ovpc.snapshot(mode="fresh")
    memory = point["metrics"]["process.memory.rss_bytes"]
    assert memory["value"] > 0 and memory["available"] and memory["fresh"]
    assert memory["unit"] == "B" and memory["timestamp"] <= point["timestamp"]
    assert memory["age_seconds"] >= 0
    assert ovpc.run()["series"] == []
    assert ovpc.shutdown() == ovpc.OK
    assert memory["value"] > 0
    assert not ovpc.is_initialized()


def test_collection_references_stop_preserves_and_restart_clears(prepared):
    value = ovpc.counter("test.user", "count")
    assert ovpc.start_collection() == ovpc.OK
    value.set(3)
    assert ovpc.start_collection() == ovpc.API_ERROR_ALREADY_RUNNING
    value.set(4)
    assert ovpc.stop_collection() == ovpc.OK
    assert ovpc.is_collecting()
    assert ovpc.stop_collection() == ovpc.OK
    assert not ovpc.is_collecting()
    retained = next(s for s in ovpc.run()["series"] if s["name"] == "test.user")
    assert retained["v"] == [3, 4]
    value.set(999)
    assert value.last == 4
    assert ovpc.start_collection() == ovpc.OK
    value.set(7)
    assert ovpc.stop_collection() == ovpc.OK
    restarted = next(s for s in ovpc.run()["series"] if s["name"] == "test.user")
    assert restarted["v"] == [7]


def test_query_validation_does_not_start_or_record(prepared):
    for mode in ("nearest", "", None, 1):
        with pytest.raises((TypeError, ValueError)):
            ovpc.snapshot(mode=mode)
    assert not ovpc.is_collecting()
    assert ovpc.run()["series"] == []


def test_scope_returns_the_same_duration_as_recorded(prepared):
    assert ovpc.start_collection() == ovpc.OK
    with ovpc.scope("measured", nvtx=False) as span:
        time.sleep(0.002)
    assert span.elapsed_seconds > 0
    assert span.end() == span.elapsed_seconds
    samples = next(s for s in ovpc.run()["series"] if s["name"] == "scope.measured.duration_ms")
    assert samples["v"] == pytest.approx([span.elapsed_seconds * 1000])
    assert ovpc.stop_collection() == ovpc.OK
    with ovpc.scope("inactive", nvtx=False) as empty:
        pass
    assert empty.elapsed_seconds is None


def test_repeated_scopes_keep_exact_samples_across_flush_and_restart(prepared, tmp_path):
    path = tmp_path / "scopes.json"
    assert ovpc.set_auto_flush(str(path), 3600) == ovpc.OK
    span = ovpc.scope("repeated", nvtx=False)
    for _ in range(2):
        assert ovpc.start_collection() == ovpc.OK
        expected = []
        for i in range(20):
            with span:
                pass
            expected.append(span.elapsed_seconds * 1000)
            if i == 9:
                assert ovpc.flush_now() == ovpc.OK
                partial = json.loads(path.read_text())
                series = next(s for s in partial["series"] if s["name"] == "scope.repeated.duration_ms")
                assert series["v"] == expected
        assert ovpc.stop_collection() == ovpc.OK
        assert ovpc.flush_now() == ovpc.OK
        doc = json.loads(path.read_text())
        # Hardware metadata includes live host memory headroom on each export.
        # The stopped recording's samples and statistics must be identical.
        current = ovpc.run()
        assert doc["series"] == current["series"]
        assert doc["summary"] == current["summary"]
        series = next(s for s in doc["series"] if s["name"] == "scope.repeated.duration_ms")
        assert series["v"] == expected
        assert len(series["t"]) == len(expected)
        stats = doc["summary"]["scope.repeated.duration_ms"]
        assert stats["n"] == len(expected)
        assert stats["min"] == min(expected)
        assert stats["max"] == max(expected)


def test_system_cpu_edges_are_available_without_initialization():
    api()
    assert not ovpc.is_initialized()
    before = ovpc.read_system_cpu()
    assert before is not None
    total, idle = before
    assert isinstance(total, int) and isinstance(idle, int)
    assert 0 <= idle <= total
    after = ovpc.read_system_cpu()
    assert after[0] >= total and after[1] >= idle
    assert not ovpc.is_initialized()


def test_manual_flush_requires_initialization_not_collection(tmp_path):
    ovpc.shutdown()
    assert ovpc.flush_now() == ovpc.API_ERROR_NOT_RUNNING
    assert "not initialized" in ovpc.get_last_error()
    assert ovpc.init(gpu=False) == ovpc.OK
    try:
        path = tmp_path / "init-only.json"
        assert ovpc.set_auto_flush(str(path), 60) == ovpc.OK
        assert not ovpc.is_collecting()
        assert ovpc.flush_now() == ovpc.OK
        assert path.exists()
    finally:
        ovpc.shutdown()
