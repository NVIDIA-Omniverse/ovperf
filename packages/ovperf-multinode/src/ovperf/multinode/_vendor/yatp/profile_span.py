# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Emit an opt-in YATP named span record to a caller-selected stream.

The caller supplies nonempty, non-whitespace producer and operation tokens.
``simulation_time_ns`` is a nanosecond watermark, or ``-1`` when unknown.
``emit_process`` declares the process once; ``Span`` keys record identifiers
the other side of a call also records (docs/contract.md, Recorded relationships).
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import TextIO

_instance = ""


def monotonic_ns() -> int:
    """Return the Linux monotonic timestamp shared by local containers."""
    return time.monotonic_ns()


def emit_operation(
    producer: str,
    name: str,
    start_ns: int,
    simulation_time_ns: int = -1,
    *,
    enabled: bool,
    sink: TextIO = sys.stderr,
    details: str = "",
) -> None:
    """Emit one named operation record when the owning scenario enables capture.

    ``details`` is appended verbatim after the emitter's process and thread.
    """
    if not enabled:
        return
    duration_ms = (monotonic_ns() - start_ns) / 1_000_000
    print(
        f"[{producer}-op] name={name} sim_time_ns={simulation_time_ns} "
        f"mono_start_ns={start_ns} {duration_ms:.3f} ms"
        + (f" pid={os.getpid()} tid={threading.get_native_id()} {details}" if details else ""),
        file=sink,
        flush=True,
    )


def process_instance() -> str:
    """The instance named by ``emit_process``, or empty when it was not called."""
    return _instance


def emit_process(service: str, role: str, host: str, *, enabled: bool, sink: TextIO = sys.stderr,
                 details: str = "") -> str:
    """Declare this process once, before its first operation; returns its instance.

    The instance is ``<host>-<pid>-<start>``, unique in a capture.
    """
    global _instance
    if not enabled:
        return _instance
    _instance = f"{host}-{os.getpid()}-{monotonic_ns()}"
    print(f"[yatp-process] instance={_instance} service={service} role={role} host={host} pid={os.getpid()}"
          + (f" {details}" if details else ""), file=sink, flush=True)
    return _instance


class Span:
    """Time a scope and emit it on exit.

    ``keys`` are identifiers the other side of a call also records; a rule in
    the capture definition joins the two operations by them. ``details`` is
    appended verbatim after the keys.
    """

    def __init__(self, producer: str, name: str, simulation_time_ns: int = -1, *, enabled: bool,
                 sink: TextIO = sys.stderr, keys=None, details: str = ""):
        self.producer, self.name, self.simulation_time_ns = producer, name, simulation_time_ns
        self.enabled, self.sink, self.keys, self.details = enabled, sink, dict(keys or {}), details
        self.start_ns = monotonic_ns() if enabled else 0

    def __enter__(self) -> "Span":
        return self

    def __exit__(self, *exc) -> None:
        fields = [*(f"key.{key}={value}" for key, value in self.keys.items()), *([self.details] if self.details else [])]
        emit_operation(self.producer, self.name, self.start_ns, self.simulation_time_ns,
                       enabled=self.enabled, sink=self.sink, details=" ".join(fields))


def emit_metric(
    producer: str,
    kind: str,
    name: str,
    value: float,
    unit: str,
    mono_time_ns: int,
    simulation_time_ns: int = -1,
    *,
    enabled: bool,
    sink: TextIO = sys.stderr,
) -> None:
    """Print a counter, gauge, or capture value; arguments belong to the caller."""
    if enabled:
        print(
            f"[{producer}-metric] kind={kind} name={name} "
            f"sim_time_ns={simulation_time_ns} mono_time_ns={mono_time_ns} "
            f"value={value} unit={unit}",
            file=sink,
            flush=True,
        )
