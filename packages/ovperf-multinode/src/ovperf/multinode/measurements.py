# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reduce existing collector observations and network counter reads.

Network counters are a process's interface bytes (``/proc/<pid>/net/dev``,
loopback excluded), read from its host by the node supervisor; resource
sampling itself remains in ovperf-collector.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import mean


class InvalidMeasurement(ValueError):
    pass


def finite(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise InvalidMeasurement(f"{label} must be finite")
    return value


def interval(start: float, end: float) -> float:
    duration = finite(end, "end") - finite(start, "start")
    if duration <= 0:
        raise InvalidMeasurement("Observation interval must be positive")
    return duration


def distribution(values: list[float]) -> dict:
    """Hyndman/Fan type 7 (linear interpolation), retaining population size."""
    samples = sorted(finite(v, "sample") for v in values)
    if any(v < 0 for v in samples):
        raise InvalidMeasurement("Duration cannot be negative")
    if not samples:
        return {"count": 0, "available": False, "reason": "empty population"}
    def quantile(p):
        index = (len(samples) - 1) * p
        low = math.floor(index)
        return samples[low] + (samples[min(low + 1, len(samples) - 1)] - samples[low]) * (index - low)
    return {"available": True, "count": len(samples), "algorithm": "Hyndman-Fan type 7",
            "min": samples[0], "mean": mean(samples), "p50": quantile(.5),
            "p95": quantile(.95), "p99": quantile(.99), "max": samples[-1]}


@dataclass(frozen=True)
class ClockBound:
    """Remote monotonic offset relative to controller, bounded by one exchange."""
    minimum_s: float
    maximum_s: float

    @classmethod
    def acknowledgement(cls, sent_s: float, remote_s: float, received_s: float) -> ClockBound:
        interval(sent_s, received_s)
        finite(remote_s, "remote acknowledgement")
        return cls(remote_s - received_s, remote_s - sent_s)


def coverage(observed: list[tuple[float, float]], start_s: float, end_s: float) -> float:
    duration = interval(start_s, end_s)
    spans = []
    for start, end in observed:
        interval(start, end)
        start, end = max(start, start_s), min(end, end_s)
        if end > start:
            spans.append((start, end))
    total = 0.0
    cursor = start_s
    for start, end in sorted(spans):
        if end > cursor:
            total += end - max(start, cursor)
            cursor = end
    return min(1.0, total / duration)


# Worst-case drift assumed for a host with no clock samples late in the run.
MAX_CLOCK_DRIFT = 100e-6


SAME_KERNEL = "same kernel"


def clock_model(samples: list[dict], node: str, reference: str, *, until_s: float | None = None,
                kernels: dict[str, str] | None = None) -> dict:
    """Linear drift model of ``node``'s clock against ``reference``'s from repeated exchanges, as a YATP alignment row.

    The row maps ``node``'s clock (``domain``) onto ``reference``'s:
    ``reference = local + offset_ns + drift * (local - origin_ns)``, YATP's
    alignment convention, with ``uncertainty_ns`` its bound and ``basis`` the
    evidence. Beside YATP's keys it keeps ``kind`` (``shared`` for the
    reference itself, else ``estimated``), ``samples`` (the exchanges used) and,
    when the bound was widened, ``warning``.

    Each sample holds one marker per host in the acknowledgement schema, so each
    bounds the offset (node minus reference) at that exchange. The exchange is
    placed on the reference host's own clock (its marker's ``node_s``), never on
    the timing side's: after a fallback to controller acknowledgements, that is
    the controller's clock, unrelated to the reference's. A least-squares line
    through those offsets against the reference clock is inverted exactly into
    the row. The bound is the worst sample's own half-width plus its distance
    from the line, so a clock that jumps mid-run widens the bound rather than
    being hidden. Fewer than two samples keep a constant offset.

    ``kernels`` maps hosts to their kernel identity (boot id and time-namespace
    offsets, ``RunSession.kernels``): two hosts with the same one are containers
    of one machine (pods on one node) reading one CLOCK_MONOTONIC, so the row is
    exact: ``kind`` ``shared`` like the reference's own, offset, drift and
    uncertainty zero, ``basis`` ``same kernel``, whatever the exchanges measured.
    When ``node`` stops answering before the last sample, or every sample stops
    before ``until_s`` (the end of the interval being placed, on the reference
    clock), the bound also grows by ``MAX_CLOCK_DRIFT`` over the unsampled gap
    and ``warning`` says so.
    """
    if node == reference:
        return {"domain": node, "reference": reference, "offset_ns": 0, "uncertainty_ns": 0, "drift": 0.0, "origin_ns": 0,
                "basis": "reference host", "kind": "shared", "samples": len(samples)}
    if kernels and kernels.get(node) and kernels.get(node) == kernels.get(reference):
        return {"domain": node, "reference": reference, "offset_ns": 0, "uncertainty_ns": 0, "drift": 0.0, "origin_ns": 0,
                "basis": SAME_KERNEL, "kind": "shared", "samples": len(samples)}
    points = _offset_points(samples, node, reference)
    if not points:
        raise InvalidMeasurement(f"No clock samples for {node}")
    origin = points[0][0]
    drift, offset = _drift_fit(points)
    bound = max(half + abs(mid - (offset + drift * (t - origin))) for t, mid, half in points)
    end = max([sample[reference]["node_s"] for sample in samples if sample.get(reference)] + ([until_s] if until_s is not None else []))
    gap = end - points[-1][0]
    if gap > 0:
        bound += MAX_CLOCK_DRIFT * gap
    # The fit is node = reference + offset + drift * (reference - origin); its exact inverse is the row.
    result = {"domain": node, "reference": reference, "offset_ns": round(-offset * 1e9), "uncertainty_ns": round(bound * 1e9),
              "drift": -drift / (1 + drift), "origin_ns": round((origin + offset) * 1e9),
              "basis": f"ovperf clock samples ({len(points)}, {'linear drift' if len(points) >= 2 else 'constant'})",
              "kind": "estimated", "samples": len(points)}
    if gap > 0:
        result["warning"] = (f"{node}: clock samples stop {gap:.0f} s before the end; bound widened by "
                             f"{MAX_CLOCK_DRIFT * gap * 1e3:.1f} ms ({MAX_CLOCK_DRIFT * 1e6:.0f} ppm assumed drift)")
    return result


def _offset_points(samples: list[dict], node: str, reference: str) -> list[tuple[float, float, float]]:
    """Each sample both hosts answered: (reference ``node_s``, offset midpoint, half-width)."""
    points = []
    for sample in samples:
        remote, local = sample.get(node), sample.get(reference)
        if not remote or not local:
            continue
        own = ClockBound.acknowledgement(remote["controller_sent_s"], remote["node_s"], remote["controller_received_s"])
        ref = ClockBound.acknowledgement(local["controller_sent_s"], local["node_s"], local["controller_received_s"])
        low, high = own.minimum_s - ref.maximum_s, own.maximum_s - ref.minimum_s
        points.append((local["node_s"], (low + high) / 2, (high - low) / 2))
    return points


def _drift_fit(points: list[tuple[float, float, float]]) -> tuple[float, float]:
    """(drift, offset at the first point) of the least-squares line through the offsets; a constant offset when
    the points span no time."""
    origin = points[0][0]
    if not (len(points) >= 2 and points[-1][0] > origin):
        return 0.0, points[0][1]
    ts, offsets = [t - origin for t, _, _ in points], [o for _, o, _ in points]
    mean_t, mean_o = sum(ts) / len(ts), sum(offsets) / len(offsets)
    variance = sum((t - mean_t) ** 2 for t in ts)
    drift = sum((t - mean_t) * (o - mean_o) for t, o in zip(ts, offsets)) / variance if variance else 0.0
    return drift, mean_o - drift * mean_t


def to_reference(t_node: float, row: dict) -> float:
    """A node timestamp (seconds) on the reference clock, by its alignment ``row`` (``clock_model``)."""
    return t_node + row["offset_ns"] / 1e9 + row.get("drift", 0) * (t_node - row.get("origin_ns", 0) / 1e9)


def to_node(t_reference: float, row: dict) -> float:
    """A reference timestamp (seconds) on the node's clock: the exact inverse of ``to_reference``."""
    drift = row.get("drift", 0)
    return (t_reference - row["offset_ns"] / 1e9 + drift * row.get("origin_ns", 0) / 1e9) / (1 + drift)


def series_points(document: dict, name: str, *, origin_s: float) -> list[tuple[float, float | None]]:
    origin = finite(origin_s, "collector monotonic origin")
    indexed = {s["name"]: s for s in document["series"]}
    series = indexed.get(name, {"t": [], "v": []})
    if len(series["t"]) != len(series["v"]):
        raise InvalidMeasurement("Mismatched sample timestamps and values")
    points = {}
    previous = -math.inf
    for timestamp, value in zip(series["t"], series["v"]):
        if not math.isfinite(timestamp) or timestamp <= previous:
            raise InvalidMeasurement("Resource sample timestamps must increase")
        previous = timestamp
        points[origin + timestamp] = value if isinstance(value, (float, int)) and math.isfinite(value) else None
    status = indexed.get(name + ".nvml_status_code", {"t": [], "v": []})
    for timestamp, value in zip(status["t"], status["v"]):
        if value != 0:
            points[origin + timestamp] = None  # Explicit failed queries split the series.
    return sorted(points.items())


def series_summary(document: dict, name: str, window: dict, *, period: float, origin_s: float) -> dict:
    start, end = window["start_s"], window["end_s"]
    if end <= start:
        return {"available": False, "coverage": 0, "reason": "clock bounds leave no common measured interval"}
    duration = interval(start, end)
    points = series_points(document, name, origin_s=origin_s)
    units = next((s.get("unit") for s in document["series"] if s["name"] == name), None)
    spans = []
    weighted = 0.0
    observed = []
    for (a, x), (b, y) in zip(points, points[1:]):
        if x is None or y is None or b - a > 1.5 * period:
            continue
        left, right = max(a, start), min(b, end)
        if right <= left:
            continue
        first = x + (y - x) * (left - a) / (b - a)
        last = x + (y - x) * (right - a) / (b - a)
        spans.append((left, right))
        weighted += (first + last) / 2 * (right - left)
        observed.extend((first, last))
    fraction = coverage(spans, start, end)
    if not spans:
        status = next((s for s in document["series"] if s["name"] == name + ".nvml_status_code"), {})
        codes = sorted(set(status.get("v", [])))
        return {"available": False, "coverage": 0, "unit": units, "nvml_status_codes": codes,
                "reason": "no consecutive valid samples in the measured window"}
    return {"available": True, "coverage": fraction, "mean": weighted / (fraction * duration),
            "min": min(observed), "observed_max": max(observed), "sample_count": sum(start <= t <= end and v is not None for t, v in points),
            "source": name, "unit": units, "window": window, "method": "time-weighted adjacent samples; gaps over 1.5 periods and failed queries excluded"}


class NetworkUnavailable(RuntimeError):
    pass


def _counter_difference(before: dict, after: dict, name: str) -> dict:
    values = {}
    for field in ("bytes", "packets"):
        initial, final = before[field], after[field]
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (initial, final)) or final < initial:
            raise NetworkUnavailable(f"Invalid or reset counter: {name}/{field}")
        values[field] = final - initial
    return values


def counter_delta(before: dict, after: dict) -> dict:
    for field in ("pid", "pid_start_ticks"):
        if field not in before or before.get(field) != after.get(field):
            raise NetworkUnavailable(f"Counter provenance changed: {field}")
    for observation in (before, after):
        start, end = observation["start_ns"], observation["end_ns"]
        if not isinstance(start, int) or not isinstance(end, int) or end < start:
            raise NetworkUnavailable("Invalid counter acquisition timestamps")
    if before["end_ns"] >= after["start_ns"]:
        raise NetworkUnavailable("Counter acquisitions overlap or are reversed")
    if not before["counters"] or set(before["counters"]) != set(after["counters"]):
        raise NetworkUnavailable("Incomplete counter read")
    deltas = {name: _counter_difference(before["counters"][name], after["counters"][name], name)
              for name in sorted(before["counters"])}
    elapsed = ((after["start_ns"] + after["end_ns"]) - (before["start_ns"] + before["end_ns"])) / 2e9
    uncertainty = (before["end_ns"] - before["start_ns"] + after["end_ns"] - after["start_ns"]) / 2e9
    return {"duration_s": elapsed, "boundary_uncertainty_s": uncertainty, "counters": deltas,
            "rates": {name: {"B_per_s": value["bytes"] / elapsed, "MB_per_s": value["bytes"] / elapsed / 1e6}
                      for name, value in deltas.items()}}


def counter_window(snapshots: list[dict], start_s: float, end_s: float) -> dict:
    """Bracket a measured window with actual reads, never interpolate byte counters."""
    interval(start_s, end_s)
    # Validate every adjacent read so resets/provenance changes cannot disappear
    # behind otherwise plausible totals at the selected endpoints.
    for before, after in zip(snapshots, snapshots[1:]):
        counter_delta(before, after)
    before = [s for s in snapshots if s["end_ns"] / 1e9 <= start_s]
    after = [s for s in snapshots if s["start_ns"] / 1e9 >= end_s]
    if not before or not after:
        raise NetworkUnavailable("Network observations do not bracket the measured window")
    first, last = before[-1], after[0]
    return {**counter_delta(first, last), "start_ns": first["start_ns"], "end_ns": last["end_ns"],
            "window_boundary_uncertainty_s": max(start_s - first["start_ns"] / 1e9, last["end_ns"] / 1e9 - end_s),
            "source": "/proc/<pid>/net/dev read from the host", "layer": "interface bytes, loopback excluded",
            "semantics": "actual counter acquisitions bracketing measurement; boundary traffic included, no interpolation"}
