# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The status, version, logging and metric-callback surface of the C API.

The metric callbacks are the reason this file is not just a shape check: they
are tested by subscribing for real and asserting that ordinary use -- a
sampler reading, a scope, a frame tick -- delivers events.
"""

from __future__ import annotations

import ctypes
import time

import pytest

import ovperf_collector
from ovperf_collector import _binding

lib = _binding.lib


# ------------------------------------------------------------------ version
def test_version_macros_are_the_single_source_of_truth():
    major, minor, patch = ovperf_collector.get_version()
    assert (major, minor, patch) == tuple(int(x) for x in ovperf_collector.__version__.split("."))


# ------------------------------------------------------------------- status
def test_status_codes_match_the_c_enum():
    assert ovperf_collector.API_SUCCESS == 0
    assert ovperf_collector.OK == ovperf_collector.API_SUCCESS
    # Distinct codes, no accidental aliasing after an edit.
    codes = [
        ovperf_collector.API_ERROR,
        ovperf_collector.API_TIMEOUT,
        ovperf_collector.API_ERROR_ALREADY_RUNNING,
        ovperf_collector.API_ERROR_NOT_RUNNING,
        ovperf_collector.API_ERROR_INVALID_ARGUMENT,
        ovperf_collector.API_ERROR_IO,
        ovperf_collector.API_ERROR_OUT_OF_MEMORY,
        ovperf_collector.API_ERROR_FULL,
    ]
    assert len(set(codes)) == len(codes)


def test_last_error_carries_the_detail(collector):
    # A result struct only ever carries a status; the sentence lives here.
    ovperf_collector.shutdown()  # drops the fixture's reference
    assert ovperf_collector.shutdown() == ovperf_collector.API_ERROR_NOT_RUNNING
    assert "no outstanding reference" in ovperf_collector.get_last_error()
    assert ovperf_collector.init("refill") == ovperf_collector.OK


# ---------------------------------------------------------------- telemetry
GAUGE = ctypes.CFUNCTYPE(None, ctypes.POINTER(_binding.GaugeEvent), ctypes.c_void_p)
HIST = ctypes.CFUNCTYPE(None, ctypes.POINTER(_binding.HistogramEvent), ctypes.c_void_p)
SPAN = ctypes.CFUNCTYPE(None, ctypes.POINTER(_binding.SpanEvent), ctypes.c_void_p)
COUNTER = ctypes.CFUNCTYPE(None, ctypes.POINTER(_binding.CounterEvent), ctypes.c_void_p)


@pytest.fixture
def subscription(collector):
    """Subscribes all four callbacks and unsubscribes whatever the test does.

    The trampolines are kept alive in the dict: a ctypes callback that gets
    collected while the C side still holds it is a crash, not a test failure.
    """
    seen = {"gauge": [], "histogram": [], "span": [], "counter": [], "_keep": []}

    def on_gauge(e, _ud):
        seen["gauge"].append((e[0].name.text(), e[0].value))

    def on_hist(e, _ud):
        seen["histogram"].append((e[0].name.text(), e[0].sample))

    def on_span(e, _ud):
        seen["span"].append((e[0].name.text(), e[0].span_id, e[0].start_ts, e[0].end_ts))

    def on_counter(e, _ud):
        seen["counter"].append((e[0].name.text(), e[0].delta))

    for factory, fn, setter in (
        (GAUGE, on_gauge, lib.ovpc_set_gauge_callback),
        (HIST, on_hist, lib.ovpc_set_histogram_callback),
        (SPAN, on_span, lib.ovpc_set_span_callback),
        (COUNTER, on_counter, lib.ovpc_set_counter_callback),
    ):
        trampoline = factory(fn)
        seen["_keep"].append(trampoline)
        assert setter(trampoline, None).status == ovperf_collector.OK
    try:
        yield seen
    finally:
        # Unregistering does not join a callback already copied by the sampler.
        # Drain it while the Python trampolines and their user data still live.
        ovperf_collector.stop_collection()
        for setter in (
            lib.ovpc_set_gauge_callback,
            lib.ovpc_set_histogram_callback,
            lib.ovpc_set_span_callback,
            lib.ovpc_set_counter_callback,
        ):
            setter(None, None)
        ovperf_collector.set_metrics_enabled(True)
        ovperf_collector.set_metrics_filter(None)


def test_record_delivers_a_gauge(collector, subscription):
    collector.counter("tel.gauge_probe", "count").set(42.0)
    names = dict(subscription["gauge"])
    assert names["tel.gauge_probe"] == 42.0


def test_sampler_readings_are_delivered_too(collector, subscription):
    # Not just user writes: the whole point is that the machine readings the
    # sampler takes are available to a consumer bridging to OTel.
    time.sleep(0.25)
    names = {n for n, _ in subscription["gauge"]}
    assert any(n.startswith("process.") or n.startswith("cpu.") for n in names), names


def test_scope_delivers_a_histogram(collector, subscription):
    with collector.scope("tel_scope"):
        time.sleep(0.01)

    hist = dict(subscription["histogram"])
    assert "scope.tel_scope.duration_ms" in hist
    assert hist["scope.tel_scope.duration_ms"] >= 9.0


def test_scope_delivers_a_span(collector, subscription):
    with collector.scope("tel_scope"):
        time.sleep(0.01)

    spans = [s for s in subscription["span"] if s[0] == "scope.tel_scope.duration_ms"]
    assert len(spans) == 1
    _, span_id, start, end = spans[0]
    assert span_id != 0
    assert end > start


def test_frame_tick_delivers_a_counter(collector, subscription):
    collector.frame_tick("tel_frame")
    collector.frame_tick("tel_frame")
    ticks = [d for n, d in subscription["counter"] if n == "tel_frame"]
    assert ticks == [1.0, 1.0]


def test_metrics_can_be_switched_off(collector, subscription):
    ovperf_collector.set_metrics_enabled(False)
    assert not ovperf_collector.metrics_enabled()
    collector.counter("tel.muted", "count").set(1.0)
    assert "tel.muted" not in {n for n, _ in subscription["gauge"]}

    ovperf_collector.set_metrics_enabled(True)
    collector.counter("tel.unmuted", "count").set(1.0)
    assert "tel.unmuted" in {n for n, _ in subscription["gauge"]}


def test_metrics_filter_selects_a_prefix(collector, subscription):
    ovperf_collector.set_metrics_filter("tel.kept")
    collector.counter("tel.kept.one", "count").set(1.0)
    collector.counter("tel.dropped.one", "count").set(1.0)
    names = {n for n, _ in subscription["gauge"]}
    assert "tel.kept.one" in names
    assert "tel.dropped.one" not in names


def test_the_series_is_unaffected_by_a_subscriber(collector, subscription):
    """A callback is an extra consumer, not a replacement for the export."""
    collector.counter("tel.both", "count").set(7.0)
    assert collector.summary()["tel.both"]["max"] == 7.0


# ------------------------------------------------------------------ logging
LOG = ctypes.CFUNCTYPE(None, ctypes.POINTER(_binding.LogEvent), ctypes.c_void_p)


def test_log_callback_registers_and_clears(collector):
    got = []

    def on_log(e, _ud):
        got.append((e[0].severity, e[0].message.text()))

    trampoline = LOG(on_log)
    assert lib.ovpc_set_log_callback(ovperf_collector.LOG_INFO, trampoline, None).status == ovperf_collector.OK
    assert ovperf_collector.flush_log() == ovperf_collector.OK
    # Clearing must be safe whether or not anything was ever delivered.
    assert lib.ovpc_set_log_callback(ovperf_collector.LOG_NONE, None, None).status == ovperf_collector.OK
