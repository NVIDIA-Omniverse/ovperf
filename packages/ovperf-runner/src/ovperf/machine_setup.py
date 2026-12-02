# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a machine-setup script applied to this box, carried into the result rows.

A result says nothing by itself about the machine state it was measured under: a
clock-locked run and a free-boosting one look identical, and a requested setup profile
(say "stability") can mean different settings on different machines.

So this records what was **applied**, read back from the state file the setup script
(`bench-setup.sh`) writes: ``$BENCH_STATE``, else ``~/.bench-setup-state.json``. Without
that file nothing is recorded. The profile is kept alongside it as the caller's intent,
never as the answer.

Absent is not "nothing was applied" — it means nothing recorded it, which is also true of
every row written before this existed. Callers must keep those apart.

**Deliberately narrow, because two other recorders already cover the observable half.**
``hardware_fingerprint`` reaches the DB row as ``meta.hardware.details`` and carries
``cpu.governors``, ``cpu.drivers`` and the frequency limits. ``ovperf-collector`` writes 92
hardware fields to ``collector-summary.json`` — ``cpu.governor``, per-GPU
``persistence_mode`` and ``mig_mode``, ``container.in_container`` and its runtime,
``os.boot_id`` and ``os.uptime_s`` — plus the sampled clock, temperature and clock-event
series.

Those measure what was true *during the run*. This records only what asking cannot be
recovered from afterwards:

* **the clock lock that was requested.** NVML cannot read a lock back, so once the process
  exits nothing on the box knows a lock was asked for. Everything else here is context for
  reading it.
* **the board's own clock ceilings** (``clocks.max.sm``, top of the supported table).
  Neither other recorder keeps them, and they are what says whether a lock was even
  askable — these cards advertise a clock and decline to hold it.
* **intent**: the profile, and whether the CPU rows were this box's to set at all.

Anything the collector observes is left to the collector. Carrying a second copy would
invite the two to disagree with nothing to say which is right, and the observation is
always the better witness.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def state_path() -> Path:
    """Where ``bench-setup.sh`` puts its state file, resolved the same way it does.

    ``BENCH_STATE`` wins, then the invoking user's home. Reproducing the script's own
    default is deliberate: a caller that ran the script the ordinary way gets this for free
    and does not have to know the path, and there is exactly one place the two can drift.
    """
    override = os.environ.get("BENCH_STATE")
    if override:
        return Path(override)
    return Path.home() / ".bench-setup-state.json"


def _as_mhz(value: Any) -> int | None:
    """The state file writes the applied lock as a string, and "none" when there is none.

    Normalised to an int here so a query can compare it against the board's own numbers
    without casting, and so one field is not sometimes a string and sometimes a number.
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _gpu_summary(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Per GPU: what it was locked to, and what it claims it can do.

    Neither the hardware fingerprint (name, index, memory, driver) nor the collector
    (persistence, MIG, observed clocks) keeps the board's clock ceilings, so this is the
    only record of what a lock could even have asked for.

    Both, because they disagree in practice — a board can advertise a clock in its supported
    table and decline to hold it, with no throttle reason set. A row that records only the
    requested lock cannot be told apart from one that got it.
    """
    summary = []
    per_gpu = state.get("per_gpu")
    for gpu in per_gpu if isinstance(per_gpu, list) else []:
        if not isinstance(gpu, dict):
            continue
        summary.append(
            {
                "index": gpu.get("index"),
                "lock_mhz": _as_mhz(gpu.get("gpu_lock_applied")),
                "clocks_max_sm": gpu.get("clocks_max_sm"),
                "supported_gr_max": gpu.get("supported_gr_max"),
            }
        )
    return summary


def collect(path: Path | None = None) -> dict[str, Any] | None:
    """The compact machine-setup record, or ``None`` when the box was left as found.

    ``None`` rather than an empty dict: nothing ran, so there is nothing to say, and a caller
    that omits the key keeps "not recorded" distinguishable from "recorded as unchanged".

    Never raises. A malformed or half-written state file must not fail a benchmark that has
    already produced its numbers — the record is evidence about the run, not part of it.
    """
    state_file = path or state_path()
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict):
        return None

    applied = state.get("applied")
    if not isinstance(applied, dict):
        # A state file with no `applied` block predates it, or the script died between
        # snapshotting and applying. Either way we cannot say what was done to the box, and
        # guessing from the as-found snapshot would be inventing the answer.
        return None

    observed = state.get("guest_observed") or {}
    record: dict[str, Any] = {
        "source": "bench-setup.sh",
        "applied_at": state.get("ts"),
        "profile": applied.get("profile"),
        # "requested", not "applied": whether a write took is observable afterwards and the
        # collector observes it. What cannot be recovered is that we asked.
        "requested": {
            "governor": applied.get("governor"),
            "boost": applied.get("boost"),
            "cpu_pin_khz": applied.get("cpu_pin_khz"),
            "gpu_lock_mhz": applied.get("gpu_lock_mhz") or {},
        },
        "cpu_scope": applied.get("cpu_scope"),
        "guest": applied.get("guest"),
        "gpus": _gpu_summary(state),
    }
    # Only the two nothing else keeps. in_container, boot_id, uptime and the GPU's
    # persistence mode are all in the collector's hardware block already.
    if isinstance(observed, dict) and observed:
        record["observed"] = {
            "clocksource": observed.get("clocksource"),
            "gpu_virtualization_mode": observed.get("gpu_virtualization_mode"),
        }
    return record
