# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NVTX.

Two things must hold: every entry point is safe with no profiler attached, and
every NVTX shape exists -- mark, push/pop, overlapping
start/end, a chosen domain, and a payload carrying a statistic.
"""

from __future__ import annotations

import time

import ovperf_collector


def test_disabled_without_a_profiler(collector):
    # NSYS_PROFILING_SESSION_ID is what nsys exports into the target process
    # tree, and pytest is not running under one.
    assert not collector.nvtx_enabled()


def test_every_entry_point_is_a_safe_noop(collector):
    collector.mark("marker")
    collector.range_push("pushed")
    collector.range_pop()
    handle = collector.range_start("started")
    collector.range_end(handle)
    # Disabled means no handle is minted, and ending a zero handle is a no-op
    # rather than a crash.
    assert handle == 0


def test_payload_types(collector):
    for payload in (None, 42, -7, 3.5, True):
        collector.mark("payload", payload=payload)


def test_payload_rejects_nonsense(collector):
    try:
        collector.mark("bad", payload="not a number")
    except TypeError:
        return
    raise AssertionError("a string payload should be rejected")


def test_named_domain(collector):
    domain = collector.domain("ovrtx.render")
    assert collector.domain("ovrtx.render").id == domain.id
    domain.mark("in domain", payload=1)
    domain.range_push("pushed", payload=2.0)
    domain.range_pop()
    handle = domain.range_start("overlapping")
    domain.range_end(handle)


def test_range_context_manager(collector):
    domain = collector.domain("ovrtx.overlap")
    with domain.range("a", payload=1), domain.range("b", payload=2):
        pass


def test_forced_on_without_a_profiler():
    # Forcing emission proves the domain and range plumbing works even where
    # no injection library will consume it; NVTX itself no-ops downstream.
    ovperf_collector.shutdown()
    assert ovperf_collector.init("nvtx-forced", nvtx=True) == ovperf_collector.OK
    try:
        assert ovperf_collector.nvtx_enabled()
        domain = ovperf_collector.domain("forced")
        domain.mark("marker", payload=1.0)
        # NVTX mints range ids in the injection library. With no profiler
        # attached there is none, so 0 is the correct answer here and ending
        # it has to stay safe.
        handle = domain.range_start("range", payload=2)
        domain.range_end(handle)
        ovperf_collector.range_push("stacked")
        ovperf_collector.range_pop()
        assert ovperf_collector.hardware_info()["capability"]["nvtx"] is True
    finally:
        ovperf_collector.shutdown()


def test_sampled_series_can_be_mirrored_without_a_profiler(monkeypatch):
    # nvtx_counters forced on with no injection library: the counter
    # registration the sampler attempts on its first tick returns no id, and
    # the mirror must settle into a no-op rather than fail the sample or the
    # run. The series behind it is recorded exactly as before.
    ovperf_collector.shutdown()
    rc = ovperf_collector.init("nvtx-mirror", sample_hz=50.0, nvtx=True, nvtx_counters=True)
    assert rc == ovperf_collector.OK
    try:
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            time.sleep(0.05)
            if ovperf_collector.summary().get("process.memory.rss_bytes", {}).get("n", 0) >= 3:
                break
        assert ovperf_collector.summary()["process.memory.rss_bytes"]["n"] >= 3
    finally:
        ovperf_collector.shutdown()
    # The environment spelling reaches the same switch when init() leaves it
    # unset, which is how a harness wrapping an application turns it on.
    monkeypatch.setenv("OVPC_NVTX_COUNTERS", "1")
    assert ovperf_collector.init("nvtx-mirror-env", sample_hz=50.0, nvtx=True) == ovperf_collector.OK
    try:
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        time.sleep(0.1)
    finally:
        ovperf_collector.shutdown()


def test_counter_set_emits_without_a_profiler(collector):
    # The NVTX side of Counter.set must not change what the series records.
    c = collector.counter("nvtx.counter")
    c.set(5.0)
    assert collector.summary()["nvtx.counter"]["max"] == 5.0


# ------------------------------------------------------------------- colours
def test_named_colors_map_to_packed_argb(collector):
    assert collector.color("red") == 0xFFE53935
    assert collector.color("teal") == 0xFF00897B
    # An unknown name is not an error: the tool picks instead. Raising here
    # would fail a call that only wanted a nicer timeline.
    assert collector.color("chartreuse") == 0
    assert collector.color(None) == 0
    # A packed value passes through, so a caller with its own palette needs no
    # entry in the table.
    assert collector.color(0xFF123456) == 0xFF123456


def test_every_named_color_resolves(collector):
    assert all(collector.color(name) for name in collector.NAMED_COLORS)


def test_domain_color_is_a_default_not_a_lock(collector):
    domain = collector.domain("ovrtx.colored", color="teal")
    assert domain.color == 0xFF00897B
    # Per call wins over the domain default; omitting it inherits.
    domain.mark("inherits")
    domain.mark("overrides", color="red")
    with domain.range("inherits"), domain.range("overrides", color=0xFF102030):
        pass


def test_color_is_accepted_everywhere_an_event_is_emitted(collector):
    domain = collector.domain("ovrtx.everywhere")
    collector.mark("m", color="red")
    collector.range_push("p", color="green")
    collector.range_pop()
    collector.range_end(collector.range_start("s", color="blue"))
    with collector.scope("scoped", domain=domain, color="orange"):
        pass
    collector.frame_tick("ticked", domain=domain, color="purple")
    assert "scope.scoped.duration_ms" in collector.summary()


def test_domain_is_accepted_where_only_a_name_used_to_be(collector):
    domain = collector.domain("ovrtx.routed")
    # Counters take a domain but no colour: NVTX carries none for a counter.
    collector.counter("routed.count", "count", domain=domain).set(3.0)
    handle = collector.scope_begin("routed", domain=domain)
    collector.scope_end(handle)
    summary = collector.summary()
    assert summary["routed.count"]["max"] == 3.0
    assert "scope.routed.duration_ms" in summary
