# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable caller-owned timing and arithmetic; never loads the collector.

These small accumulators intentionally stay in Python to avoid a foreign call
on each frame and to work on platforms without the native sampler. Their
numerical contract matches ``ovperf_timing.h``. Golden tests compare all three
language surfaces. Objects belong to one thread or require caller locking.
"""

from __future__ import annotations

import math
import operator
import time
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real

__all__ = ["Timer", "Statistics", "StatisticsSnapshot", "FrameRate", "FrameRateSnapshot"]

_UINT64_MAX = 2**64 - 1


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    try:
        converted = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def _frames(value: int) -> int:
    if isinstance(value, bool):
        raise TypeError("frames must be a positive integer")
    converted = operator.index(value)
    if converted <= 0 or converted > _UINT64_MAX:
        raise ValueError("frames must be between 1 and 2**64 - 1")
    return converted


def _clock_ns() -> int | None:
    try:
        value = time.monotonic_ns()
    except OSError:
        return None
    return value if 0 <= value <= _UINT64_MAX else None


def _fps(frames: int, seconds: float) -> float | None:
    if frames == 0 or seconds <= 0.0:
        return None
    value = frames / seconds
    return value if math.isfinite(value) else None


class Timer:
    """Independent monotonic wall timer; construction is idle.

    Start explicitly or enter a context manager. ``elapsed_seconds`` reads a
    checkpoint while running. ``stop()`` freezes and returns the result; repeated
    stops return that same value. Idle/failed-clock readings are ``None`` and a
    measured zero is ``0.0``. Synchronize GPU work explicitly if it belongs inside
    the measured span. No collector initialization or publication occurs here.
    """

    __slots__ = ("_started_ns", "_elapsed_ns")

    def __init__(self) -> None:
        self._started_ns: int | None = None
        self._elapsed_ns: int | None = None

    @property
    def running(self) -> bool:
        """Whether the timer currently has an active start timestamp."""
        return self._started_ns is not None

    def start(self) -> Timer:
        """Start once and return self; raise if already running or the clock fails."""
        if self.running:
            raise RuntimeError("timer is already running")
        now = _clock_ns()
        if now is None:
            raise OSError("monotonic clock unavailable")
        self._started_ns = now
        self._elapsed_ns = None
        return self

    @property
    def elapsed_seconds(self) -> float | None:
        """Checkpoint or frozen seconds; None while idle or when unavailable."""
        if self._started_ns is not None:
            now = _clock_ns()
            if now is None or now < self._started_ns:
                return None
            return (now - self._started_ns) * 1e-9
        return self._elapsed_ns * 1e-9 if self._elapsed_ns is not None else None

    def stop(self) -> float | None:
        """Freeze and return seconds; repeated stops reuse the result, failure returns None."""
        if self._started_ns is not None:
            now = _clock_ns()
            if now is None or now < self._started_ns:
                return None
            self._elapsed_ns = now - self._started_ns
            self._started_ns = None
        return self._elapsed_ns * 1e-9 if self._elapsed_ns is not None else None

    def __enter__(self) -> Timer:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()


@dataclass(frozen=True, slots=True)
class StatisticsSnapshot:
    """Immutable arithmetic statistics: count, sum, min, max, last, and computed mean."""
    count: int
    sum: float
    min: float | None
    max: float | None
    last: float | None

    @property
    def mean(self) -> float | None:
        """Arithmetic mean, or None for an empty snapshot."""
        return self.sum / self.count if self.count else None


class Statistics:
    """Arithmetic sample statistics in fixed memory, without sample retention.

    Every finite sample, including zero and negatives, has equal weight. This
    differs from the collector's time-weighted gauge mean. Invalid samples or
    aggregate overflow raise before changing any state.
    """

    __slots__ = ("_count", "_sum", "_min", "_max", "_last")

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Clear all accumulated values."""
        self._count = 0
        self._sum = 0.0
        self._min: float | None = None
        self._max: float | None = None
        self._last: float | None = None

    def add(self, value: float) -> None:
        """Add one finite equally weighted value; reject invalid/overflowing input."""
        value = _finite(value, "value")
        total = self._sum + value
        if self._count == _UINT64_MAX or not math.isfinite(total):
            raise ValueError("statistics count or sum overflow")
        if self._min is None or value < self._min:
            self._min = value
        if self._max is None or value > self._max:
            self._max = value
        self._last = value
        self._sum = total
        self._count += 1

    @property
    def count(self) -> int:
        return self._count

    @property
    def sum(self) -> float:
        return self._sum

    @property
    def min(self) -> float | None:
        return self._min

    @property
    def max(self) -> float | None:
        return self._max

    @property
    def last(self) -> float | None:
        return self._last

    @property
    def mean(self) -> float | None:
        return self._sum / self._count if self._count else None

    def snapshot(self, reset: bool = False) -> StatisticsSnapshot:
        """Return an immutable StatisticsSnapshot; optionally reset the accumulator."""
        result = StatisticsSnapshot(self._count, self._sum, self._min, self._max, self._last)
        if reset:
            self.reset()
        return result


@dataclass(frozen=True, slots=True)
class FrameRateSnapshot:
    """Immutable frame count and total seconds, with a computed fps property."""
    frames: int
    total_seconds: float

    @property
    def fps(self) -> float | None:
        """Frames divided by seconds, or None when the rate is unavailable."""
        return _fps(self.frames, self.total_seconds)


class FrameRate:
    """Frames divided by summed frame durations, cumulative since reset.

    ``tick`` observes completed intervals from its second call onward; the first
    call only establishes a baseline. ``add`` accepts already measured durations.
    Do not count one frame through both APIs. Inputs are validated before state
    changes. ``snapshot(reset=True)`` preserves the tick baseline for finite HUD
    windows of whole frame intervals; it does not implement a sliding window.
    Empty or zero-duration windows have unavailable FPS (``None``).
    """

    __slots__ = ("_frames", "_total_seconds", "_last_tick_seconds")

    def __init__(self) -> None:
        self._frames = 0
        self._total_seconds = 0.0
        self._last_tick_seconds: float | None = None

    @classmethod
    def from_durations(cls, durations: Iterable[float]) -> FrameRate:
        """Consume selected durations in seconds once, one frame per duration."""
        result = cls()
        for duration in durations:
            result.add(duration)
        return result

    def reset(self, keep_tick: bool = False) -> None:
        """Clear accumulated frames/time; optionally preserve the last tick boundary."""
        self._frames = 0
        self._total_seconds = 0.0
        if not keep_tick:
            self._last_tick_seconds = None

    def _add(self, elapsed_seconds: float, frames: int) -> None:
        total = self._total_seconds + elapsed_seconds
        if frames > _UINT64_MAX - self._frames or not math.isfinite(total):
            raise ValueError("frame count or elapsed time overflow")
        self._frames += frames
        self._total_seconds = total

    def add(self, elapsed_seconds: float, frames: int = 1) -> None:
        """Add an observed nonnegative duration for a positive number of frames."""
        elapsed_seconds = _finite(elapsed_seconds, "elapsed_seconds")
        if elapsed_seconds < 0.0:
            raise ValueError("elapsed_seconds must be nonnegative")
        self._add(elapsed_seconds, _frames(frames))

    def tick(self, frames: int = 1) -> bool:
        """Read the portable monotonic clock; return whether an interval was added."""
        now = _clock_ns()
        if now is None:
            raise OSError("monotonic clock unavailable")
        return self.tick_at(now * 1e-9, frames)

    def tick_at(self, monotonic_seconds: float, frames: int = 1) -> bool:
        """Use a timestamp in the monotonic clock domain; first valid call primes."""
        monotonic_seconds = _finite(monotonic_seconds, "monotonic_seconds")
        frames = _frames(frames)
        if monotonic_seconds < 0.0:
            raise ValueError("monotonic_seconds must be nonnegative")
        if self._last_tick_seconds is None:
            self._last_tick_seconds = monotonic_seconds
            return False
        elapsed = monotonic_seconds - self._last_tick_seconds
        if elapsed < 0.0:
            raise ValueError("monotonic_seconds must not move backward")
        self._add(elapsed, frames)
        self._last_tick_seconds = monotonic_seconds
        return True

    @property
    def frames(self) -> int:
        return self._frames

    @property
    def total_seconds(self) -> float:
        return self._total_seconds

    @property
    def fps(self) -> float | None:
        return _fps(self._frames, self._total_seconds)

    def snapshot(self, reset: bool = False) -> FrameRateSnapshot:
        """Return an immutable FrameRateSnapshot; reset=True preserves the tick boundary."""
        result = FrameRateSnapshot(self._frames, self._total_seconds)
        if reset:
            self.reset(keep_tick=True)
        return result
