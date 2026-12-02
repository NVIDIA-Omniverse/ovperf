# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A host's CPU capacity: what its tenants can use, which in a container or a Kubernetes pod is not the machine.

The same resolution as ovperf-collector's ``hardware.cpu.node`` (the denominator of the observer's
``cpu.node.utilization_ratio``), run at preflight so the topology records it on every host, observed or not:
the tightest CPU quota (cgroup v2 ``cpu.max``, v1 ``cpu.cfs_quota_us``/``cpu.cfs_period_us``) or restricted
cpuset (``cpuset.cpus.effective``) on the probing process's cgroup path, its outermost cgroup on a tie; else
a restricted affinity mask (``sched_getaffinity``); else every logical CPU. The module is self-contained:
preflight runs its source on the host with the host's Python.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def _read(path: Path) -> str | None:
    try:
        return path.read_text()
    except OSError:
        return None


def _cpus(text: str | None) -> int | None:
    """``0-3,8`` -> 5."""
    total = 0
    for part in (text or "").strip().split(","):
        low, _, high = part.partition("-")
        if low.strip().isdigit():
            total += int(high) - int(low) + 1 if high.strip().isdigit() else 1
    return total or None


def _quota(directory: Path, v1: bool) -> float | None:
    if v1:
        quota, period = _read(directory / "cpu.cfs_quota_us"), _read(directory / "cpu.cfs_period_us")
        try:
            value, length = float(quota or ""), float(period or "")
        except ValueError:
            return None
        return value / length if value > 0 and length > 0 else None
    fields = (_read(directory / "cpu.max") or "").split()
    if len(fields) == 2 and fields[0] != "max":
        try:
            value = float(fields[0]) / float(fields[1])
        except (ValueError, ZeroDivisionError):
            return None
        return value if value > 0 else None
    return None


def _directories(base: Path, path: str) -> list[tuple[Path, str]]:
    """``path``'s cgroup directories under ``base``, leaf first: (directory, cgroup path). A leaf not under this
    mount (another namespace's view) leaves the mount root alone."""
    parts = [p for p in path.split("/") if p]
    if parts and not base.joinpath(*parts).exists():
        parts = []
    return [(base.joinpath(*parts[:n]), "/" + "/".join(parts[:n])) for n in range(len(parts), -1, -1)]


def _cpu_hierarchy(mount: Path, cgroup_file: str) -> tuple[Path, bool, str] | None:
    """(base directory, v1, cgroup path) of the CPU controller the probing process sits in, or ``None``."""
    text = _read(Path(cgroup_file)) or ""
    lines = [line.split(":", 2) for line in text.splitlines() if line.count(":") >= 2]
    unified = next((path for number, controllers, path in lines if number == "0" and not controllers), None)
    v1_cpu = next((path for _, controllers, path in lines if "cpu" in controllers.split(",")), None)
    if unified is not None and (mount / "cgroup.controllers").exists():
        return mount, False, unified
    if v1_cpu is not None:
        return next((mount / name for name in ("cpu", "cpu,cpuacct") if (mount / name).exists()),
                    mount / "cpu"), True, v1_cpu
    return None


def _directory_limit(directory: Path, v1: bool) -> tuple[float, str] | None:
    """The tightest CPU limit set on ``directory`` itself: (cores, basis), or ``None``."""
    candidates = [(_quota(directory, v1), "cgroup_cpu_max")]
    if not v1:  # A v1 cpuset is a separate tree whose usage cpuacct does not give.
        candidates.append((_cpus(_read(directory / "cpuset.cpus.effective")), "cgroup_cpuset"))
    limits = [(value, basis) for value, basis in candidates if value]
    return min(limits, key=lambda item: item[0]) if limits else None


def _cgroup_limit(base: Path, v1: bool, path: str, logical: int) -> tuple[float, str, str] | None:
    best = None
    # Leaf to root: an equal limit further up wins, as that cgroup holds every process it applies to.
    for directory, cgroup in _directories(base, path):
        limit = _directory_limit(directory, v1)
        if limit is None:
            continue
        value, basis = limit
        if value < logical and (best is None or value <= best[0]):
            best = (value, basis, cgroup)
    return best


def cpu_capacity(root: str = "/sys/fs/cgroup", cgroup_file: str = "/proc/self/cgroup",
                 logical: int | None = None, affinity: int | None = None) -> dict:
    """``logical_cores`` (the machine's, for reference), ``capacity_cores``, ``basis`` (``cgroup_cpu_max``,
    ``cgroup_cpuset``, ``sched_getaffinity`` or ``logical_cores``) and the limiting ``cgroup`` (or ``None``)."""
    logical = logical or os.cpu_count() or 1
    if affinity is None:
        affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else logical
    found = {"logical_cores": logical, "capacity_cores": logical, "basis": "logical_cores", "cgroup": None}
    hierarchy = _cpu_hierarchy(Path(root), cgroup_file)
    best = _cgroup_limit(*hierarchy, logical) if hierarchy is not None else None
    if best:
        value, basis, cgroup = best
        return {**found, "capacity_cores": int(value) if float(value).is_integer() else round(value, 3),
                "basis": basis, "cgroup": cgroup}
    if affinity and affinity < logical:
        return {**found, "capacity_cores": affinity, "basis": "sched_getaffinity"}
    return found


def memory_limit(root: str = "/sys/fs/cgroup", cgroup_file: str = "/proc/self/cgroup") -> dict:
    """The tightest memory limit on the probing process's cgroup path (v2 ``memory.max``, v1
    ``memory.limit_in_bytes``): ``memory_limit_bytes`` and its ``memory_cgroup``, or ``{}`` when none binds it
    (the machine's memory is then the limit)."""
    text, mount = _read(Path(cgroup_file)) or "", Path(root)
    lines = [line.split(":", 2) for line in text.splitlines() if line.count(":") >= 2]
    unified = next((path for number, controllers, path in lines if number == "0" and not controllers), None)
    v1 = next((path for _, controllers, path in lines if "memory" in controllers.split(",")), None)
    if unified is not None and (mount / "cgroup.controllers").exists():
        base, path, name = mount, unified, "memory.max"
    elif v1 is not None:
        base, path, name = mount / "memory", v1, "memory.limit_in_bytes"
    else:
        return {}
    best = None
    for directory, cgroup in _directories(base, path):
        value = (_read(directory / name) or "").strip()
        if value.isdigit() and int(value) < 1 << 60 and (best is None or int(value) <= best[0]):  # Outermost on a tie.
            best = (int(value), cgroup)
    return {"memory_limit_bytes": best[0], "memory_cgroup": best[1]} if best else {}


if __name__ == "__main__":
    print(json.dumps({**cpu_capacity(), **memory_limit()}))
