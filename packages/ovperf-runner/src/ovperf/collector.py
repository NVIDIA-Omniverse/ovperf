# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ovperf-collector as the runner's metrics backend.

The adapter lives here rather than in ovperf-collector so the dependency arrow
points one way: the collector imports nothing from the runner, so other
applications can use it without pulling the runner in.

Two jobs, kept apart on purpose:

* **The standard metrics keep their names, units and meaning.** ``wall_time``,
  ``cpu.process.*``, ``cpu.system.utilization``, ``process.memory.rss.*``,
  ``gpu.*`` and the ``memory_tracker`` windows are what the database rows and
  the dashboard trends are keyed on. They are produced here from the
  collector's output with the established arithmetic -- CPU seconds and
  system utilisation from a snapshot at each edge, RSS
  over the whole process tree, GPU figures whole-device -- so a trend line
  continues across the switch without a step. They carry ``source="ovperf"``
  as they always did; ``ovperf.metrics_backend`` says which sampler produced
  them.
* **Everything else the collector measures is added**, under names that are
  stable across machines and runs (``gpu0.clock_sm_mhz.avg`` rather than a PCI
  bus id, no pids). CPU and GPU frequency, GPU memory-controller utilisation,
  the anon/file/shmem split, IO bytes, scope durations: additive rows, so a
  dashboard that does not know them is unaffected and one that does has them.

Units follow ovperf's existing choices for the standard set (percent, MiB);
the additive set keeps the collector's self-describing names (``_ratio``,
``_bytes``, ``_mhz``) so a reader who has only the name knows what it holds.
"""

from __future__ import annotations

import math
import re
import sys
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from .report import PerfMetric

MIB = 1024.0 * 1024.0
_GPU_MEMORY_USED_SUFFIX = ".memory.used_bytes"

#: ``source`` of the metrics the collector adds beyond the standard set.
SOURCE = "ovperf-collector"
#: ``source`` of the standard metrics, whichever sampler produced them. The
#: names, units and semantics are ovperf's, and a consumer that reads the field
#: must keep seeing the same value across the switch of backend.
STANDARD_SOURCE = "ovperf"

#: One string metric per test naming the sampler behind the standard metrics.
BACKEND_METRIC = "ovperf.metrics_backend"
BACKEND_COLLECTOR = "ovperf-collector"
BACKEND_UNAVAILABLE = "unavailable"
#: Count of collector series left out because a statistic was not a finite
#: number (JSON ``null`` for a NaN), with their names in the description.
NON_FINITE_METRIC = "ovperf.collector.non_finite_series"
#: Set only when the additive metrics could not be produced; the standard set
#: is computed first and is never lost to a failure here.
EXTRAS_ERROR_METRIC = "ovperf.collector.extras_error"

# Established descriptions are stored with every row and shown by the dashboard.
_RSS_DESCRIPTION = (
    "Combined resident set size of the test process and its descendants. "
    "Summed per-process RSS can double-count shared memory."
)
_CPU_UTIL_DESCRIPTION = (
    "Process CPU utilization. Values can exceed 100 for multi-threaded tests."
)
_GPU_MEM_AVG_DESCRIPTION = (
    "Mean whole-device VRAM in use while the test ran. Only "
    "attributable to the workload on an isolated machine."
)
_GPU_MEM_MAX_DESCRIPTION = (
    "Peak whole-device VRAM in use while the test ran. Includes what "
    "other processes hold, so trend it only across runs on the same "
    "reserved hardware."
)
_GPU_DISABLED_DESCRIPTION = "GPU sampling was disabled for this run."
# An Apple GPU shares the system's memory and has no NVML: its figures carry
# the standard names with Apple's definitions, and say so.
_APPLE_GPU_MEM_AVG_DESCRIPTION = (
    "Mean system memory the Apple GPU held in use for all its clients while "
    "the test ran. Unified memory, not dedicated VRAM; memory is counted once "
    "the GPU has used it."
)
_APPLE_GPU_MEM_MAX_DESCRIPTION = (
    "Peak system memory the Apple GPU held in use for all its clients while "
    "the test ran. Includes what other processes hold, so trend it only "
    "across runs on the same machine."
)
_APPLE_GPU_UNAVAILABLE_DESCRIPTION = (
    "NVML is not available on macOS. The Apple GPU's active residency and "
    "clock are reported per device as gpu<N>.*, and the memory it holds in "
    "use as gpu.memory.used.*."
)


def _apple_gpu(hardware: dict | None) -> bool:
    """Whether the GPU series come from an Apple GPU rather than NVML."""
    system = (hardware or {}).get("os")
    return isinstance(system, dict) and system.get("id") == "macos"


def unavailable_reason() -> str | None:
    """Why the collector cannot be the backend on this host, or None.

    Three distinct answers, because each wants a different fix: the package is
    not installed; the platform has no native backend (import works, every call is a
    no-op); or the shared library did not build, which is what a host without
    a C toolchain looks like after ``setup.py`` fell back to a Python-only
    install.
    """
    try:
        import ovperf_collector
    except ImportError as exc:
        return f"ovperf_collector is not installed ({exc.__class__.__name__})"
    if not ovperf_collector.SUPPORTED:
        return f"ovperf_collector does not support {sys.platform}"
    try:
        # The first call that loads the shared library.
        ovperf_collector.get_version()
    except Exception as exc:  # ImportError for a missing .so, OSError for a broken one
        first_line = str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__
        return f"libovperf_collector could not be loaded: {first_line}"
    return None


def available() -> bool:
    """Whether the collector can be imported, supports this platform and loads."""
    return unavailable_reason() is None


# ------------------------------------------------------------- system CPU
def read_system_cpu() -> tuple[int, int] | None:
    """Native edge read, independent of selected automatic observations.

    Exact total/idle deltas preserve the established system utilization
    arithmetic; averaging periodic utilization ratios would change it.
    """
    import ovperf_collector as ovpc

    return ovpc.read_system_cpu()


def system_cpu_utilization(
    start: tuple[int, int] | None, end: tuple[int, int] | None
) -> float | None:
    if start is None or end is None:
        return None
    total_delta = end[0] - start[0]
    idle_delta = end[1] - start[1]
    if total_delta <= 0:
        return None
    return (1.0 - (idle_delta / total_delta)) * 100.0


# ---------------------------------------------------------------- windows
def memory_window_field_name(name: str) -> str:
    """Normalize the stable report field for a named memory window."""
    field_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()).strip("_.-")
    if not field_name:
        raise ValueError("memory window name must not be empty")
    return field_name


@dataclass(frozen=True)
class WindowSummary:
    """One ``memory_tracker`` window: its name, what it measured, and the
    collector's summary narrowed to the window's session."""

    name: str
    rss_enabled: bool
    gpu_enabled: bool
    summary: dict


@dataclass
class _Window:
    session: int
    rss: bool
    gpu: bool
    stopped: bool = False


class CollectorWindows:
    """The ``memory_tracker`` fixture's API over collector sessions.

    ``start_window`` opens a collector session and ``stop_window`` closes it;
    ``close`` returns each window's summary for :func:`metrics_from_summary`.
    A session is also an NVTX range, so the window is visible in a capture.

    ``started_at`` and ``stopped_at`` are accepted for compatibility with the
    legacy tracker, which could backdate a boundary to a timestamp handed
    across from a worker process. A collector session opens when it is
    asked to; the worker's event reaches the parent within about ten
    milliseconds, which is inside one sampling period, so the window differs
    from the backdated one by at most one sample at each edge. The session
    boundary itself takes a reading, so a window shorter than a period still
    holds a sample, as the legacy tracker's boundary capture did.
    """

    def __init__(self, ovpc=None) -> None:
        self._ovpc = ovpc
        self._windows: dict[str, _Window] = {}
        self._lock = threading.Lock()
        self._closed = False

    def start_window(
        self,
        name: str,
        *,
        rss: bool = True,
        gpu: bool = True,
        started_at: float | None = None,
    ) -> str:
        """Start a named window and return its report field name."""
        del started_at  # see the class docstring
        field_name = memory_window_field_name(name)
        with self._lock:
            if self._closed:
                raise RuntimeError("metric session has already stopped")
            if field_name in self._windows:
                raise ValueError(f"memory window {field_name!r} already exists")
            # 0 means the collector is not running; the window then reports
            # unavailable rather than the whole run's figures.
            session = int(self._ovpc.session_begin(field_name) or 0) if self._ovpc else 0
            self._windows[field_name] = _Window(session=session, rss=rss, gpu=gpu)
        return field_name

    def stop_window(self, name: str, *, stopped_at: float | None = None) -> None:
        del stopped_at  # see the class docstring
        field_name = memory_window_field_name(name)
        with self._lock:
            window = self._windows.get(field_name)
            if window is None:
                raise KeyError(f"memory window {field_name!r} was not started")
            if window.stopped:
                raise ValueError(f"memory window {field_name!r} has already stopped")
            window.stopped = True
            if window.session:
                self._ovpc.session_end(window.session)

    @contextmanager
    def window(self, name: str, *, rss: bool = True, gpu: bool = True) -> Iterator[str]:
        """Measure RSS/GPU memory during a named ``with`` block."""
        field_name = self.start_window(name, rss=rss, gpu=gpu)
        try:
            yield field_name
        finally:
            self.stop_window(field_name)

    def close(self) -> list[WindowSummary]:
        """Close every open window and return their summaries, in order."""
        with self._lock:
            self._closed = True
            out: list[WindowSummary] = []
            for name, window in self._windows.items():
                if not window.stopped:
                    window.stopped = True
                    if window.session:
                        self._ovpc.session_end(window.session)
                summary = self._ovpc.summary(window.session) if window.session else {}
                out.append(WindowSummary(name, window.rss, window.gpu, summary or {}))
            return out


# ------------------------------------------------------------- name mapping
#: ``gpu.0.clock_sm_mhz`` -> device label and metric; also reads legacy PCI labels.
_GPU_DEVICE_RE = re.compile(r"^gpu\.(?P<bus>[^.]+(?:\.(?a:\d)+)?)\.(?P<rest>.+)$")

#: Series carrying a process id, e.g. ``…process.pid1234.memory_bytes``.
_PID_SERIES_RE = re.compile(r"(?:^|\.)process\.pid\d+(?:\.|$)")

#: Series whose samples are a running total since the process started, not a
#: reading of something at that instant. The distinction matters because the
#: statistics differ: the mean of a counter is the mean of a staircase, which
#: is a number about when the run was sampled and not about the run, and its
#: p95 is just a late sample. What a reader wants from a counter is how much it
#: moved. Suffix match, so a per-device or per-cgroup variant is covered too.
#:
#: Fallback only: a collector new enough to tag each summary entry with
#: `"kind"` is believed over the spelling of the name. The suffixes cover the
#: documents written before the tag existed.
_COUNTER_SUFFIXES = (
    ".rchar_bytes",
    ".wchar_bytes",
    ".read_bytes",
    ".write_bytes",
    ".peak_rss_bytes",
)


def is_counter(name: str, entry: dict | None = None) -> bool:
    kind = (entry or {}).get("kind")
    if kind is not None:
        return kind == "counter"
    return name.endswith(_COUNTER_SUFFIXES)


def _bus_index(hardware: dict | None, summary: dict) -> dict[str, int]:
    """Map each GPU series label to its NVML device index.

    Falls back to the bus ids present in the summary, ordered, when the
    hardware document does not list them -- the ordering only has to be
    deterministic for one machine, since the index is what makes the name
    portable to the next one.
    """
    manifest = (hardware or {}).get("gpu_devices", {})
    if manifest.get("devices"):
        return {device["series_prefix"][4:]: device["nvml_index"] for device in manifest["devices"]}
    index = {
        str(gpu["pci_bus_id"]): int(gpu["index"])
        for gpu in ((hardware or {}).get("gpus") or [])
        if gpu.get("pci_bus_id") is not None and gpu.get("index") is not None
    }
    if index:
        return index
    seen = sorted({
        match.group("bus")
        for match in (_GPU_DEVICE_RE.match(name) for name in summary)
        if match
    })
    if seen and all(label.isdigit() for label in seen):
        # Current series labels are NVML indices already: keep them, so a run
        # that sees only GPU 3 still reports gpu3.
        return {label: int(label) for label in seen}
    return {bus: i for i, bus in enumerate(seen)}


def stable_name(name: str, bus_index: dict[str, int]) -> str | None:
    """A collector series name rewritten for a database keyed on metric names.

    Current GPU series use NVML index labels; older reports use PCI/UUID labels.
    The per-run manifest maps either form to the existing ``gpuN`` trend aliases.
    Physical identity remains separate metadata. Per-PID series are omitted
    because process IDs are not stable across runs.

    Returns ``None`` for a series that has no stable name and should not be
    stored. Per-pid GPU memory is the only such case today, and its total is
    already reported as ``gpuN.memory.attributed_bytes``.
    """
    if _PID_SERIES_RE.search(name):
        return None
    match = _GPU_DEVICE_RE.match(name)
    if not match:
        return name
    bus = match.group("bus")
    if bus not in bus_index:
        return name
    return f"gpu{bus_index[bus]}.{match.group('rest')}"


_STATS = ("mean", "min", "max", "p95")


def _finite_stats(entry: dict | None) -> bool:
    """Whether an entry has samples and finite statistics.

    The collector writes JSON ``null`` for a NaN or infinite statistic (a
    sample that was itself NaN poisons the running mean), and a ``None`` in an
    arithmetic reduction here would take every standard metric down with it.
    Such a series is left out and counted, never propagated.
    """
    if not entry or not entry.get("n"):
        return False
    for key in _STATS:
        value = entry.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            return False
    return True


def _is_whole_gpu_metric(name: str, suffix: str) -> bool:
    match = _GPU_DEVICE_RE.match(name)
    return match is not None and f".{match.group('rest')}" == suffix


def _gpu_series(summary: dict[str, dict], suffix: str) -> list[dict]:
    """Finite whole-device samples, excluding MIG and other nested series."""
    return [v for k, v in summary.items()
            if _is_whole_gpu_metric(k, suffix) and _finite_stats(v)]


def _gpu_hardware_by_series(hardware: dict | None) -> dict[str, dict]:
    """Hardware keyed by the device part of its series prefix, not PCI location.

    Manifest NVML indices join within this document only. PCI may collide or
    be unavailable, so it is only a fallback for pre-manifest documents.
    """
    gpus = (hardware or {}).get("gpus") or []
    devices = (hardware or {}).get("gpu_devices", {}).get("devices", [])
    if devices:
        by_index = {gpu.get("index"): gpu for gpu in gpus}
        return {device["series_prefix"][4:]: by_index.get(device["nvml_index"], {})
                for device in devices}
    return {str(gpu["pci_bus_id"]): gpu for gpu in gpus if gpu.get("pci_bus_id") is not None}


def _gpu_utilization_sources(hardware: dict | None, summary: dict) -> dict[str, str]:
    """Each device's utilization source at the hardware snapshot.

    The global capability describes the first usable device, so it cannot
    fill a hole in device-specific metadata. Summaries predating
    source metadata are explicitly labelled. This snapshot does not establish
    the source of every sample in a generic series: GPM can fail mid-window.
    """
    by_bus = {bus: gpu["utilization_source"] for bus, gpu in _gpu_hardware_by_series(hardware).items()
              if "utilization_source" in gpu}
    capability = (hardware or {}).get("capability") or {}
    fallback = ("unknown" if by_bus or "gpu_utilization_source" in capability
                else "legacy_unspecified")
    buses = set(_bus_index(hardware, summary))
    buses.update(match.group("bus") for name in summary
                 if (match := _GPU_DEVICE_RE.match(name)))
    return {bus: str(by_bus.get(bus, fallback)) for bus in buses}


def _nvml_gpu_series(summary: dict, metric: str) -> list[dict]:
    """At most one ordinary NVML duty-cycle series per device.

    Explicit aliases are unambiguous even if a generic series changes from
    GPM to NVML mid-window. End-of-window metadata cannot prove that every
    generic sample used NVML, so generic series never supply these figures.
    """
    return [entry for name, entry in sorted(summary.items())
            if (match := _GPU_DEVICE_RE.match(name))
            and match.group("rest") == f"nvml_{metric}" and _finite_stats(entry)]


def _mean_of_means(entries: list[dict]) -> float:
    return sum(e["mean"] for e in entries) / len(entries)


def _window_values(
    prefix: str, entries: list[dict], *, description: str, unavailable_description: str
) -> list[tuple[str, object, str | None, str | None]]:
    """The four fields a memory window publishes, from the entries that fall
    inside it. Empty entries mean the window saw no sample."""
    entries = [e for e in entries if _finite_stats(e)]
    if not entries:
        return [(f"{prefix}.available", False, None, unavailable_description)]
    return [
        (f"{prefix}.available", True, None, None),
        (f"{prefix}.sample_count", sum(e["n"] for e in entries), None, None),
        (f"{prefix}.avg", _mean_of_means(entries) / MIB, "MiB", description),
        (f"{prefix}.max", max(e["max"] for e in entries) / MIB, "MiB", description),
    ]


# -------------------------------------------------------------- translation
def metrics_from_summary(
    summary: dict[str, dict],
    hardware: dict | None = None,
    *,
    gpu_enabled: bool = True,
    wall_time: float | None = None,
    cpu_start: dict[str, float] | None = None,
    cpu_end: dict[str, float] | None = None,
    system_cpu_start: tuple[int, int] | None = None,
    system_cpu_end: tuple[int, int] | None = None,
    windows: Sequence[WindowSummary] = (),
) -> list[PerfMetric]:
    """Map a collector summary onto ovperf's report metrics.

    ``summary`` is what ``ovperf_collector.summary()`` returns: one entry per
    metric with ``{n, mean, min, max, p50, p95, p99, unit, kind}``. The
    standard metrics come first, with established names, units and arithmetic;
    then the windows; then everything else the collector measured, under
    stable names.
    """
    out: list[PerfMetric] = []
    seen: set[str] = set()
    non_finite = sorted(name for name, entry in summary.items()
                        if entry and entry.get("n") and not _finite_stats(entry))

    def standard(name: str, value: object, unit: str | None = None,
                 description: str | None = None) -> None:
        out.append(PerfMetric(name, value, unit, STANDARD_SOURCE, description))

    def extra(name: str, value: object, unit: str | None = None,
              description: str | None = None) -> None:
        out.append(PerfMetric(name, value, unit, SOURCE, description))

    def take(key: str) -> dict | None:
        entry = summary.get(key)
        if entry is not None:
            seen.add(key)
        return entry

    _cpu_metrics(take, standard, extra, wall_time, cpu_start, cpu_end)
    _system_cpu_metrics(take, standard, system_cpu_start, system_cpu_end)
    _rss_metrics(take, standard)
    util = _gpu_metrics(summary, hardware, gpu_enabled, seen, standard)
    _memory_window_metrics(windows, gpu_enabled, standard)

    # -- what the legacy sampler never had ---------------------------------------
    # Produced after the standard set and behind a guard: a defect here costs
    # the added rows and says so, never the rows the dashboard trends are on.
    before_extras = len(out)
    try:
        if gpu_enabled:
            extra("gpu.utilization.device_count", len(util), None,
                  "Devices contributing ordinary NVML utilization samples; compare with gpu.count.")
        _additive_metrics(summary, hardware, seen, take, extra)
    except Exception as exc:  # pragma: no cover - the guard is the point
        del out[before_extras:]
        extra(EXTRAS_ERROR_METRIC, f"{exc.__class__.__name__}: {exc}")
    if non_finite:
        extra(NON_FINITE_METRIC, len(non_finite), None,
              "Collector series left out for a non-finite statistic: " + ", ".join(non_finite))
    return out


def _cpu_metrics(take, standard, extra, wall_time, cpu_start, cpu_end) -> None:
    # -- wall time and CPU seconds -------------------------------------------
    if wall_time is not None:
        standard("wall_time", wall_time, "s")

    # CPU seconds come from a direct read at each edge, not from the sampled
    # series: at 10 Hz the series misses up to a period at each end, which on a
    # two second test is about a tenth of the answer. Children are included
    # because the legacy sampler counted RUSAGE_CHILDREN, and a benchmark that
    # renders in worker processes has most of its CPU there.
    for key in ("cpu.process.user_s", "cpu.process.system_s",
                "cpu.children.user_s", "cpu.children.system_s"):
        take(key)
    if cpu_start and cpu_end and all(
        math.isfinite(edge.get(key, math.nan))
        for edge in (cpu_start, cpu_end) for key in ("user", "system")
    ):
        # Windows has no reaped-child accounting. Keep measured own-process
        # edges usable and make the narrower scope explicit in the report.
        children_available = all(
            math.isfinite(edge.get(key, math.nan))
            for edge in (cpu_start, cpu_end) for key in ("children_user", "children_system")
        )
        user_s = cpu_end["user"] - cpu_start["user"]
        system_s = cpu_end["system"] - cpu_start["system"]
        description = None
        if children_available:
            user_s += cpu_end["children_user"] - cpu_start["children_user"]
            system_s += cpu_end["children_system"] - cpu_start["children_system"]
        else:
            description = "Current process only; reaped-child CPU accounting is unavailable."
            extra("ovperf.collector.cpu_children_available", False, description=description)
        user_s, system_s = max(user_s, 0.0), max(system_s, 0.0)
        total_s = user_s + system_s
        standard("cpu.process.user", user_s, "s", description)
        standard("cpu.process.system", system_s, "s", description)
        standard("cpu.process.total", total_s, "s", description)
        if wall_time is not None and wall_time > 0:
            # Seconds over wall time: one saturated core is 100%.
            standard("cpu.process.utilization", (total_s / wall_time) * 100.0, "%",
                     _CPU_UTIL_DESCRIPTION + (" " + description if description else ""))
    take("cpu.process.utilization_ratio")  # represented by the figure above


def _system_cpu_metrics(take, standard, system_cpu_start, system_cpu_end) -> None:
    sys_ratio = take("cpu.system.utilization_ratio")
    sys_util = system_cpu_utilization(system_cpu_start, system_cpu_end)
    if sys_util is not None:
        standard("cpu.system.utilization", sys_util, "%")
    elif _finite_stats(sys_ratio):
        standard("cpu.system.utilization", sys_ratio["mean"] * 100.0, "%",
                 "Mean of the sampled system CPU utilization: the edge tick snapshots "
                 "were unavailable, so this is not the edge-to-edge figure.")


def _rss_metrics(take, standard) -> None:
    # -- process memory --------------------------------------------------------
    # The whole tree, as the legacy sampler summed it; /proc/self alone reads
    # low by everything the render workers hold.
    tree = take("process.tree.rss_bytes")
    take("process.tree.process_count")
    if _finite_stats(tree):
        standard("process.memory.rss.available", True)
        standard("process.memory.rss.sample_count", tree["n"])
        standard("process.memory.rss.avg", tree["mean"] / MIB, "MiB", _RSS_DESCRIPTION)
        standard("process.memory.rss.max", tree["max"] / MIB, "MiB", _RSS_DESCRIPTION)
    else:
        standard("process.memory.rss.available", False, None,
                 "No process-tree RSS samples were collected.")


def _gpu_metrics(summary, hardware, gpu_enabled, seen, standard) -> list[dict]:
    # -- GPU, whole device -----------------------------------------------------
    util = _nvml_gpu_series(summary, "utilization_ratio")
    used = _gpu_series(summary, _GPU_MEMORY_USED_SUFFIX)
    seen.update(k for k in summary if _is_whole_gpu_metric(k, _GPU_MEMORY_USED_SUFFIX))
    # Generic series can mix GPM and NVML samples; preserve them as additive
    # data, never substitute them for an unavailable explicit NVML alias.
    gpus = (hardware or {}).get("gpus") or []
    if not gpu_enabled:
        standard("gpu.enabled", False, None, _GPU_DISABLED_DESCRIPTION)
    elif not util:
        capability = (hardware or {}).get("capability") or {}
        reason = capability.get("nvml_error") or (
            "No ordinary NVML GPU utilization samples were collected."
            if _gpu_series(summary, ".utilization_ratio") else "No GPU samples were collected."
        )
        if _apple_gpu(hardware) and gpus:
            reason = _APPLE_GPU_UNAVAILABLE_DESCRIPTION
        standard("gpu.available", False, None, str(reason))
    else:
        standard("gpu.available", True)
        standard("gpu.count", len(gpus) or len(util))
        standard("gpu.sample_count", sum(u["n"] for u in util))
        standard("gpu.utilization.avg", _mean_of_means(util) * 100.0, "%")
        standard("gpu.utilization.max", max(u["max"] for u in util) * 100.0, "%")
    if gpu_enabled and used:
        apple = _apple_gpu(hardware)
        standard("gpu.memory.used.avg", _mean_of_means(used) / MIB, "MiB",
                 _APPLE_GPU_MEM_AVG_DESCRIPTION if apple else _GPU_MEM_AVG_DESCRIPTION)
        standard("gpu.memory.used.max", max(u["max"] for u in used) / MIB, "MiB",
                 _APPLE_GPU_MEM_MAX_DESCRIPTION if apple else _GPU_MEM_MAX_DESCRIPTION)
    return util


def _memory_window_metrics(windows, gpu_enabled, standard) -> None:
    # -- memory windows --------------------------------------------------------
    for window in windows:
        if window.rss_enabled:
            w_tree = window.summary.get("process.tree.rss_bytes") or {}
            for name, value, unit, description in _window_values(
                f"process.memory.rss.window.{window.name}",
                [w_tree],
                description=(
                    "Combined resident set size of the test process and its "
                    f"descendants during memory window {window.name!r}. Summed "
                    "per-process RSS can double-count shared memory."
                ),
                unavailable_description=(
                    "No process-tree RSS samples were collected during memory window "
                    f"{window.name!r}."
                ),
            ):
                standard(name, value, unit, description)
        if window.gpu_enabled:
            for name, value, unit, description in _window_values(
                f"gpu.memory.used.window.{window.name}",
                _gpu_series(window.summary, _GPU_MEMORY_USED_SUFFIX),
                description=f"GPU memory used during memory window {window.name!r}.",
                unavailable_description=(
                    _GPU_DISABLED_DESCRIPTION if not gpu_enabled else
                    f"No GPU memory samples were collected during memory window {window.name!r}."
                ),
            ):
                standard(name, value, unit, description)


def _aggregate_additive_metrics(summary, hardware, take, extra) -> dict:
    # CPU frequency: the collector keeps min/mean/max across cores per sample;
    # one figure each for the run is what a trend wants.
    f_min, f_mean, f_max = (take("cpu.frequency_mhz.min"), take("cpu.frequency_mhz.mean"),
                            take("cpu.frequency_mhz.max"))
    if _finite_stats(f_mean):
        extra("cpu.frequency.avg", f_mean["mean"], "MHz",
              "Mean CPU clock across cores, averaged over the test.")
        extra("cpu.frequency.min", (f_min if _finite_stats(f_min) else f_mean)["min"], "MHz",
              "Slowest core clock seen during the test.")
        extra("cpu.frequency.max", (f_max if _finite_stats(f_max) else f_mean)["max"], "MHz",
              "Fastest core clock seen during the test.")
        extra("cpu.frequency.sample_count", f_mean["n"])

    # The across-GPU figures below sit beside the per-GPU series, which still
    # pass through under `gpu<N>.…`: on a multi-GPU box the per-device trend is
    # the one that shows a single card throttling.
    clocks = _gpu_series(summary, ".clock_sm_mhz")
    if clocks:
        apple = _apple_gpu(hardware)
        extra("gpu.clock.sm.avg", _mean_of_means(clocks), "MHz",
              "Mean clock of the Apple GPU while powered over the test."
              if apple else "Mean SM clock over the test, averaged across GPUs.")
        extra("gpu.clock.sm.max", max(c["max"] for c in clocks), "MHz",
              "Highest interval-mean clock of the Apple GPU during the test."
              if apple else "Highest SM clock seen on any GPU during the test.")

    sources = _gpu_utilization_sources(hardware, summary)
    mem_util = _nvml_gpu_series(summary, "memory_utilization_ratio")
    if mem_util:
        extra("gpu.memory.utilization.device_count", len(mem_util), None,
              "Devices contributing ordinary NVML memory-controller utilization samples.")
        extra("gpu.memory.utilization.avg", _mean_of_means(mem_util) * 100.0, "%",
              "Mean memory-controller utilisation across GPUs (nvidia-smi's utilization.memory).")
        extra("gpu.memory.utilization.max", max(m["max"] for m in mem_util) * 100.0, "%")

    return sources


def _gpu_identity_metrics(summary, hardware, bus_index, extra) -> None:
    manifest = (hardware or {}).get("gpu_devices", {})
    canonical = {d["series_prefix"][4:]: d["id"] for d in manifest.get("devices", [])}
    identities = {bus: device.get("uuid") or "pci:" + bus
                  for bus, device in _gpu_hardware_by_series(hardware).items()}
    identities.update(canonical)
    for bus, identity in identities.items():
        if bus not in bus_index:
            continue
        extra(f"gpu{bus_index[bus]}.identity", identity, None,
              "Physical UUID or PCI location; gpuN is a run-local alias.")
    for suffix, name in ((".nvml_utilization_ratio", "utilization"), (_GPU_MEMORY_USED_SUFFIX, "memory.used")):
        contributors = [bus for bus in bus_index if _finite_stats(summary.get("gpu." + bus + suffix, {}))]
        extra(f"gpu.{name}.requested_device_count", len(bus_index), None)
        extra(f"gpu.{name}.contributing_devices", ",".join(contributors), None)
        extra(f"gpu.{name}.coverage_complete", bool(bus_index) and len(contributors) == len(bus_index) and
              (manifest.get("selection_mode") != "nvml_all" or manifest.get("inventory_complete", False)), None)


def _append_series_metrics(name, entry, stable, extra) -> None:
    unit = entry.get("unit") or None
    if is_counter(name, entry):
        # How much it moved, and where it ended. An average and a p95 of a
        # running total read like interval figures and are not -- a reader
        # comparing "average bytes written" between two runs would be
        # comparing sampling schedules.
        extra(f"{stable}.delta", entry["max"] - entry["min"], unit)
        extra(f"{stable}.final", entry["max"], unit)
        extra(f"{stable}.sample_count", entry["n"])
        return
    extra(f"{stable}.avg", entry["mean"], unit)
    extra(f"{stable}.max", entry["max"], unit)
    extra(f"{stable}.p95", entry["p95"], unit)
    extra(f"{stable}.sample_count", entry["n"])
    if not (name.startswith("rate.") and name.endswith(".interval_ms")):
        return
    # Frames over summed intervals, or reciprocal mean for older documents.
    hz = entry.get("hz")
    if not isinstance(hz, int | float) or (isinstance(hz, float) and math.isnan(hz)) or hz <= 0.0:
        hz = 1000.0 / entry["mean"] if entry["mean"] > 0.0 else None
    if hz is not None:
        extra(f"{stable[: -len('.interval_ms')]}.fps", hz, "fps",
              "Frames per second over the run: frame ticks over the summed intervals.")


def _additive_metrics(summary, hardware, seen, take, extra) -> None:
    """Everything the legacy sampler never had, appended by ``extra``."""
    sources = _aggregate_additive_metrics(summary, hardware, take, extra)
    bus_index = _bus_index(hardware, summary)
    _gpu_identity_metrics(summary, hardware, bus_index, extra)
    for bus, source in sorted(sources.items()):
        name = stable_name(f"gpu.{bus}.utilization_source", bus_index)
        extra(name, source, None,
              "Utilization source at the hardware snapshot; generic series may mix sources over time.")
    for name, entry in sorted(summary.items()):
        if name in seen or not _finite_stats(entry):
            continue
        stable = stable_name(name, bus_index)
        if stable is None:
            continue
        _append_series_metrics(name, entry, stable, extra)
