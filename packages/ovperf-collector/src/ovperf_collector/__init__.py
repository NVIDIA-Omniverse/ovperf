# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Performance metrics for native applications.

Prepare sources with init(), query snapshot() without recording, or use
start_collection() for scopes, sessions, counters, and exports. Balance
collection and initialization ownership with stop_collection() and shutdown().
Export before final shutdown. Timer, Statistics, and FrameRate work independently.

The C, C++, and Python interfaces share the same native collector state. NVTX
instrumentation can correlate recorded work with an Nsight Systems capture.
See the package usage guide and categorized API reference for examples."""

from __future__ import annotations

import ctypes
import json
import math
import operator
import os
import sys
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from . import _binding
from ._binding import WRAPPER_VERSION, lib, library_path, native_source_dir, to_str
from ._timing import FrameRate, FrameRateSnapshot, Statistics, StatisticsSnapshot, Timer
from ._regions import Category, InstrumentationMode, Region, region, set_category_filter

if TYPE_CHECKING:
    from ._decorators import configure, profile

__version__ = WRAPPER_VERSION


def __getattr__(name: str):
    """Resolve dynamic support and load decorator state only when requested."""
    if name == "SUPPORTED":
        return _binding.SUPPORTED
    if name in {"configure", "profile"}:
        from ._decorators import configure, profile

        globals().update(configure=configure, profile=profile)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "API_ERROR",
    "API_ERROR_ALREADY_RUNNING",
    "API_ERROR_FULL",
    "API_ERROR_INVALID_ARGUMENT",
    "API_ERROR_IO",
    "API_ERROR_NOT_RUNNING",
    "API_ERROR_OUT_OF_MEMORY",
    "API_SUCCESS",
    "API_TIMEOUT",
    "LOG_ERROR",
    "LOG_INFO",
    "LOG_NONE",
    "LOG_VERBOSE",
    "LOG_WARNING",
    "METRIC_COUNTER",
    "METRIC_DURATION",
    "METRIC_GAUGE",
    "NAMED_COLORS",
    "SUPPORTED",
    "Counter",
    "Category",
    "InstrumentationMode",
    "Region",
    "region",
    "profile",
    "configure",
    "set_category_filter",
    "Domain",
    "Range",
    "Scope",
    "Session",
    "Timer",
    "Statistics",
    "StatisticsSnapshot",
    "FrameRate",
    "FrameRateSnapshot",
    "annotate",
    "auto_flush_seconds",
    "available_metrics",
    "color",
    "counter",
    "domain",
    "export",
    "export_csv",
    "export_parquet",
    "export_summary_csv",
    "flush_log",
    "flush_now",
    "frame_tick",
    "get_last_error",
    "get_version",
    "hardware_info",
    "init",
    "is_running",
    "is_initialized",
    "is_collecting",
    "library_path",
    "mark",
    "metric",
    "metrics_enabled",
    "native_source_dir",
    "now",
    "nvtx_enabled",
    "process_start_time",
    "range_end",
    "range_pop",
    "range_push",
    "range_start",
    "read_cpu_seconds",
    "read_system_cpu",
    "record",
    "run",
    "scope",
    "scope_begin",
    "scope_end",
    "scope_end_elapsed",
    "session",
    "session_begin",
    "session_end",
    "set_auto_flush",
    "set_metadata",
    "set_thread_name",
    "set_metrics_enabled",
    "set_metrics_filter",
    "shutdown",
    "snapshot",
    "start_collection",
    "stop_collection",
    "summary",
]

# ovpc_api_status_t. The names mirror the C enum so a Python caller and a
# C caller quote the same code when something fails.
# ovpc_log_severity_t
LOG_VERBOSE = 0
LOG_INFO = 1
LOG_WARNING = 2
LOG_ERROR = 3
LOG_NONE = 4

API_SUCCESS = 0
API_ERROR = 1
API_TIMEOUT = 2
API_ERROR_ALREADY_RUNNING = 3
API_ERROR_NOT_RUNNING = 4
API_ERROR_INVALID_ARGUMENT = 5
API_ERROR_IO = 6
API_ERROR_OUT_OF_MEMORY = 7
API_ERROR_FULL = 8

OK = API_SUCCESS

# ovpc_metric_kind_t. How a series should be read, carried as "kind" on every
# summary entry and series in the export: a gauge is averaged, a counter is
# a running total whose delta is the result, a duration is one sample per
# event whose percentiles are the result.
METRIC_GAUGE = 0
METRIC_COUNTER = 1
METRIC_DURATION = 2


def _b(s: str | None) -> bytes | None:
    return s.encode() if isinstance(s, str) else s


# The legacy JSON writer's invalid-argument code (OVPC_ERR_INVALID), which an
# unknown session also returns.
_ERR_INVALID = -3
_UINT32_MAX = 2**32 - 1
_UINT64_MAX = 2**64 - 1


def _native_path(path: str | bytes | os.PathLike, name: str = "path") -> bytes:
    """A file path for a native call: str, bytes or os.PathLike, without NUL.

    The native writers take a NUL-terminated path, so an embedded NUL would
    silently name the file its prefix names; Python's own open() refuses it."""
    try:
        value = os.fsencode(path)
    except TypeError:
        raise TypeError(f"{name} must be a str, bytes or os.PathLike, not {type(path).__name__}") from None
    if b"\0" in value:
        raise ValueError(f"{name} must not contain NUL characters")
    return value


def _flush_interval(seconds: int) -> int:
    """Seconds as the native unsigned 64-bit interval, without wrapping."""
    if isinstance(seconds, bool):
        raise TypeError("flush interval must be an integer number of seconds")
    try:
        value = operator.index(seconds)
    except TypeError:
        raise TypeError("flush interval must be an integer number of seconds") from None
    if not 0 <= value <= _UINT64_MAX:
        # -1 would wrap to an interval no run outlives, 2**64 to 0 (off).
        raise ValueError("flush interval must be between 0 and 2**64 - 1 seconds")
    return value


def _retention(max_samples: int) -> int:
    """max_samples as the native unsigned 32-bit threshold, without wrapping."""
    if isinstance(max_samples, float) and max_samples.is_integer():
        max_samples = int(max_samples)
    if isinstance(max_samples, bool):
        raise TypeError("max_samples must be an integer")
    try:
        value = operator.index(max_samples)
    except TypeError:
        raise TypeError("max_samples must be an integer") from None
    if not 0 <= value <= _UINT32_MAX:
        # 2**32 would wrap to 0, which keeps every sample.
        raise ValueError("max_samples must be between 0 and 2**32 - 1")
    return value


def _sidecar(path: str | bytes | os.PathLike) -> str | bytes:
    value = os.fspath(path)
    return value + (b".metadata.json" if isinstance(value, bytes) else ".metadata.json")


def _payload(value: Any):
    """Map a Python value onto an NVTX payload. bool is checked before int
    because it is one, and would otherwise land in the integer branch."""
    if value is None:
        return lib.ovpc_payload_none()
    if isinstance(value, bool):
        return lib.ovpc_payload_i64(int(value))
    if isinstance(value, int):
        return lib.ovpc_payload_i64(value) if value < 0 else lib.ovpc_payload_u64(value)
    if isinstance(value, float):
        return lib.ovpc_payload_f64(value)
    raise TypeError(f"NVTX payload must be int, float, bool or None, not {type(value).__name__}")


# ------------------------------------------------------------------ lifecycle
def init(
    component: str = "ovperf_collector",
    sample_hz: float = 10.0,
    gpu: bool = True,
    gpm: bool = False,
    per_core_freq: bool = False,
    nvtx: bool | None = None,
    max_samples: int = 0,
    flush_path: str | os.PathLike | None = None,
    flush_seconds: int = 60,
    nvtx_counters: bool | None = None,
    gpu_telemetry_hz: float | None = None,
    metrics: Mapping[str, bool | Mapping[str, bool | float]] | None = None,
    gpu_devices: Sequence[str] | None = None,
) -> int:
    """Prepare selected sources without starting collection. Reference counted.

    component      identifies this library or service; becomes the NVTX domain
    sample_hz      legacy default for fast metrics; explicit metric hz wins
    gpu_devices    nonempty full UUID/pci: selectors; None observes all NVML devices.
                   Explicit conflicting nested selections fail without acquiring a reference.
    gpu / gpm      global GPU collection (on) and GPM backend (off) gates
    per_core_freq  legacy enabled default for per-core CPU frequency
    nvtx           None follows the profiler, True/False forces it
    max_samples    per-metric decimation threshold; 0 keeps everything. The
                   threshold is rounded to storage capacity, not an exact
                   sample-count ceiling. Thinning preserves full-run coverage
    nvtx_counters  also plot every sampled series (CPU, memory, GPU) as an
                   NVTX counter in the component domain while a profiler is
                   attached. None reads OVPC_NVTX_COUNTERS from the
                   environment; the default is off
    flush_path     optional full-run JSON destination for periodic flushes
                   (str, bytes or os.PathLike, at most 511 bytes)
    flush_seconds  flush interval when a path is set; 0 disables periodic flush
    gpu_telemetry_hz legacy clock-event/temperature default, capped by sample_hz.
                   None uses native defaults; 0 skips these extra queries
                   unless explicitly enabled by a metric rule. Explicit metric
                   hz overrides the legacy cadence. Values require a native
                   library with this config key.
    metrics        ordered automatic-metric rules. A bool changes enabled only;
                   a mapping supplies enabled and/or hz (finite, 0 < hz <= 1000).
                   ``*`` is the wildcard; later matches override only supplied
                   fields. Rate-only rules do not enable disabled metrics.
                   None or an empty mapping keeps native defaults and uses the
                   old flat ABI when gpu_telemetry_hz is also unset. Explicit
                   rates require native support and are never silently ignored

    Returns 0 on success and API_ERROR_ALREADY_RUNNING when another component
    in this process got there first. Both acquire a reference; an existing
    owner's configuration stays in effect. Call ``snapshot(mode="latest")``
    to inspect its selection before starting a shared recording.

    Invalid arguments raise TypeError or ValueError before any reference is
    taken. If flush setup fails after a successful initialization, the
    reference is released and its status returned.
    """
    if gpu_devices is not None and not _binding.SUPPORTED:
        return API_ERROR_INVALID_ARGUMENT
    devices = _gpu_device_selectors(gpu_devices, gpu)
    metric_rules = _metric_rules(metrics)
    retained = _retention(max_samples)
    flush = (_native_path(flush_path, "flush_path"), _flush_interval(flush_seconds)) if flush_path else None
    # The library fills the defaults for the struct THIS wrapper was built
    # against, sized by the caller. A by-value ovpc_config_default() would
    # instead assume the library and the wrapper agree on the layout, which is
    # the one thing a version-skewed install does not guarantee.
    cfg = _binding.Config()
    rc = int(lib.ovpc_config_init(cfg, ctypes.sizeof(cfg)).status)
    if rc != OK:
        return rc
    cfg.component = _b(component)
    cfg.sample_hz = sample_hz
    cfg.collect_gpu = int(gpu)
    cfg.collect_gpm = int(gpm)
    cfg.per_core_freq = int(per_core_freq)
    cfg.nvtx = -1 if nvtx is None else int(nvtx)
    cfg.max_samples = retained
    cfg.nvtx_counters = -1 if nvtx_counters is None else int(nvtx_counters)
    # No atexit hook: shutdown stays explicit by design, and a harness that runs
    # several measurement processes wants the teardown where it wrote it.
    if gpu_telemetry_hz is None and not metric_rules and devices is None:
        rc = int(lib.ovpc_initialize_struct(cfg).status)
    elif devices is None:
        rc = _binding.initialize_with_options(cfg, gpu_telemetry_hz, metric_rules)
    else:
        rc = _binding.initialize_with_options(cfg, gpu_telemetry_hz, metric_rules, devices)
    if rc == OK and flush is not None:
        # Only armed when a path is given. A default interval with no path
        # would be a setting that silently does nothing. A failure here is
        # reported, and this initialization's reference released, rather than
        # leaving a run without the checkpoints the caller asked for.
        status = int(lib.ovpc_set_auto_flush(*flush).status)
        if status != OK:
            shutdown()
            return status
    return rc


def _gpu_device_selectors(gpu_devices: Sequence[str] | None, gpu: bool) -> list[bytes] | None:
    if gpu_devices is None:
        return None
    if isinstance(gpu_devices, (str, bytes)) or not isinstance(gpu_devices, Sequence):
        raise TypeError("gpu_devices must be a sequence of full UUID or pci: identifiers")
    if not gpu or not gpu_devices:
        raise ValueError("gpu_devices requires gpu=True and a nonempty selection")
    if any(not isinstance(d, str) or not d or "\0" in d for d in gpu_devices):
        raise ValueError("gpu_devices entries must be nonempty strings without NUL")
    return [d.encode("utf-8") for d in gpu_devices]


def _metric_options(setting: Mapping[str, bool | float]) -> dict[str, bool | float]:
    if not setting:
        raise ValueError("metric options must contain at least one of enabled or hz")
    options = dict(setting)
    for field in options:
        if field not in ("enabled", "hz"):
            raise ValueError(f"unknown metric option: {field!r}")
    if "enabled" in options and not isinstance(options["enabled"], bool):
        raise TypeError("metric enabled must be bool")
    if "hz" in options:
        hz = options["hz"]
        if isinstance(hz, bool) or not isinstance(hz, (int, float)):
            raise TypeError("metric hz must be a number (int or float), excluding bool")
        if hz <= 0 or hz > 1000 or not math.isfinite(hz):
            raise ValueError("metric hz must be finite and in (0, 1000]")
        options["hz"] = float(hz)
    return options


def _metric_rules(
    metrics: Mapping[str, bool | Mapping[str, bool | float]] | None,
) -> list[tuple[bytes, bool | dict[str, bool | float]]]:
    """Validate every selector before the native initializer sees any of them."""
    if metrics is None:
        return []
    if not isinstance(metrics, Mapping):
        raise TypeError(f"metrics must be a mapping, not {type(metrics).__name__}")

    rules: list[tuple[bytes, bool | dict[str, bool | float]]] = []
    for selector, setting in metrics.items():
        if not isinstance(selector, str):
            raise TypeError(f"metric selector must be str, not {type(selector).__name__}")
        if not selector or "\0" in selector:
            raise ValueError("metric selector must be a non-empty string without NUL characters")
        if isinstance(setting, bool):
            rules.append((selector.encode(), setting))
            continue
        if not isinstance(setting, Mapping):
            raise TypeError(
                f"metric selector value must be bool or a mapping, not {type(setting).__name__}"
            )
        rules.append((selector.encode(), _metric_options(setting)))
    return rules


def available_metrics() -> list[dict[str, Any]]:
    """Describe automatic sampler metrics without starting the collector."""
    document = _binding.metric_catalog_json()
    return json.loads(document) if document else []


def shutdown() -> int:
    """Release this caller's reference.

    The collector stops when the last one goes, so another OV library holding
    a reference keeps it running.
    """
    return int(lib.ovpc_shutdown().status)


def start_collection() -> int:
    """Acquire periodic collection, starting a new recording on the first owner.

    SUCCESS and ALREADY_RUNNING both acquire a collection reference. Balance
    either with stop_collection(). A new recording clears previous samples and
    sessions, keeping initialization and registered metric handles.
    """
    if not _binding.SUPPORTED:
        return API_ERROR_NOT_RUNNING
    return int(lib.ovpc_start_collection().status)


def stop_collection() -> int:
    """Release collection; the last owner joins the sampler and retains results."""
    if not _binding.SUPPORTED:
        return API_ERROR_NOT_RUNNING
    return int(lib.ovpc_stop_collection().status)


def is_initialized() -> bool:
    """Whether source resources and the immutable selection are prepared."""
    return bool(lib.ovpc_is_initialized())


def is_collecting() -> bool:
    """Whether a recording is active (the same condition as is_running)."""
    return bool(lib.ovpc_is_collecting())


def snapshot(*, mode: str = "latest") -> dict[str, Any]:
    """Read enabled observations without appending samples to the recording.

    ``latest`` performs no source I/O; ``fresh`` requests selected reads. Each
    metric carries availability, acquisition time, age and freshness. Active
    interval-based GPM values remain cached with their original timestamp.
    Timestamps are absolute monotonic seconds, unlike run.v1's relative times.
    Requires init(), but never starts collection. Returned data is independently
    owned and remains usable after shutdown. Unsupported platforms return an
    empty document with available=False. Failures on supported native platforms still raise.
    """
    if mode not in ("latest", "fresh"):
        raise ValueError("snapshot mode must be 'latest' or 'fresh'")
    if not _binding.SUPPORTED:
        return {
            "schema": "ovperf_collector.snapshot.v1", "mode": mode,
            "timestamp": time.monotonic(), "metrics": {}, "selection": {},
            "available": False,
            "reason": "native metric snapshots are unavailable on this platform",
        }
    handle = ctypes.c_void_p()
    result = lib.ovpc_snapshot_capture(int(mode == "fresh"), ctypes.byref(handle))
    if int(result.status) != OK:
        raise RuntimeError(get_last_error() or f"snapshot failed with status {result.status}")
    try:
        document = lib.ovpc_snapshot_json(handle)
        if not document:
            raise RuntimeError("snapshot serialization failed")
        return json.loads(document)
    finally:
        lib.ovpc_snapshot_destroy(handle)


def annotate(name: str, text: str = "") -> int:
    """Record a named instant into the run document.

    A session marks a span; this marks a point -- "the cache was dropped
    here", "the first frame landed here". Under a profiler it is also an NVTX
    marker, so a capture and an export tell the same story.
    """
    return int(lib.ovpc_annotate(_b(name), _b(text)).status)


def set_metadata(key: str, value: str = "") -> int:
    """Name the run for a reader of the document alone.

    Which benchmark, which scene, which build: the facts the machine record
    cannot supply. Written as ``"metadata": {key: value}`` in run.v1 and into
    the Parquet file metadata; a key set twice keeps the last value. Up to 32
    keys of 63 bytes, values of 255.
    """
    return int(lib.ovpc_set_metadata(_b(key), _b(str(value))).status)


def set_thread_name(name: str) -> int:
    """Name the calling OS thread, without requiring collector initialization.

    Linux retains complete UTF-8 characters within 15 bytes, macOS within 63.
    Windows retains the full name. Enabled NVTX also receives the full name. Return an API
    status; reject empty names, embedded NULs, and invalid Unicode.
    Return API_ERROR on unsupported platforms.
    """
    if not _binding.SUPPORTED:
        return API_ERROR
    if not isinstance(name, str) or not name or "\0" in name:
        return API_ERROR_INVALID_ARGUMENT
    try:
        encoded = name.encode("utf-8")
    except UnicodeEncodeError:
        return API_ERROR_INVALID_ARGUMENT
    return int(lib.ovpc_set_thread_name(encoded).status)


def process_start_time() -> float | None:
    """When this process started, as Unix epoch seconds from the OS.

    For a collector observing this process, the same figure the run document
    carries as its ``process_start`` anchor (a C caller that observes another
    process gets that process's start there), available before ``init()`` and
    without reading the document back, so "launch to first frame" can be
    measured from inside the process. None when the OS cannot supply the
    process creation time, and on macOS.
    """
    if sys.platform == "win32":
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(kernel.GetCurrentProcess(), *(ctypes.byref(t) for t in times)):
            return None
        created = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
        return (created - 116444736000000000) / 10_000_000
    try:
        with open("/proc/self/stat", encoding="ascii", errors="replace") as f:
            stat = f.read()
        with open("/proc/stat", encoding="ascii", errors="replace") as f:
            btime = next(
                float(line.split()[1]) for line in f if line.startswith("btime ")
            )
        import os

        start_ticks = int(stat.rsplit(")", 1)[1].split()[19])
        return btime + start_ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, StopIteration, IndexError, ValueError, AttributeError):
        return None


def set_auto_flush(path: str | os.PathLike | None, seconds: int) -> int:
    """Write the whole run document to `path` every `seconds`.

    Durability, not memory: a run that dies still leaves everything up to the
    last flush on disk. The samples stay in memory afterwards; use
    `init(max_samples=...)` to bound that instead.

    The write goes to a temporary beside `path` and is renamed over it, so an
    interrupted flush leaves the previous complete document rather than a
    truncated one. `seconds=0` turns it off; `path=None` clears the path.
    `path` is a str, bytes or os.PathLike of at most 511 bytes; a longer one
    returns API_ERROR_INVALID_ARGUMENT. A negative or non-integer interval
    raises ValueError or TypeError.
    """
    native = None if path is None else _native_path(path)
    return int(lib.ovpc_set_auto_flush(native, _flush_interval(seconds)).status)


def auto_flush_seconds() -> int:
    """Interval currently configured, 0 when off."""
    return int(lib.ovpc_auto_flush_seconds())


def flush_now() -> int:
    """Flush on this thread without waiting for the interval."""
    return int(lib.ovpc_flush_now().status)


def read_cpu_seconds() -> dict[str, float]:
    """Cumulative CPU seconds for this process, read now, not sampled.

    `{user, system, children_user, children_system}`. Take one at the start of
    a measurement and one at the end: the difference uses those edges rather
    than sampler scheduling. Linux counters retain their kernel tick granularity;
    macOS reports microseconds from getrusage().

    `children_*` counts reaped children on Linux and macOS. Windows reports only
    `user` and `system`; unavailable child accounting is omitted, never measured zero.
    """
    import ctypes as _c

    if not _binding.SUPPORTED:
        return {}
    values = [_c.c_double() for _ in range(4)]
    rc = lib.ovpc_read_cpu_seconds(*(_c.byref(v) for v in values))
    if int(rc.status) != OK:
        return {}
    keys = ("user", "system", "children_user", "children_system")
    return {key: value.value for key, value in zip(keys, values, strict=True)
            if math.isfinite(value.value)}


def read_system_cpu() -> tuple[int, int] | None:
    """Whole-system cumulative (total, idle+iowait) ticks, without initialization.

    Use two edges for interval busy = 1 - delta_idle / delta_total. This explicit
    utility sums the first eight /proc/stat CPU fields on Linux. It excludes
    guest and guest_nice, which are already included in user and nice.
    Automatic selected observations are available through snapshot().
    """
    if not _binding.SUPPORTED:
        return None
    total, idle = ctypes.c_uint64(), ctypes.c_uint64()
    result = lib.ovpc_read_system_cpu(ctypes.byref(total), ctypes.byref(idle))
    return (total.value, idle.value) if int(result.status) == OK else None


def get_last_error() -> str:
    """Return the most recent native thread-local diagnostic, or an empty string.

    Python validation and I/O exceptions do not update this channel. A missing
    pyarrow dependency returns a status without setting a native diagnostic."""
    return lib.ovpc_get_last_error().text()


def get_version() -> tuple[int, int, int]:
    """The C library's (major, minor, patch). Compiled-in, not parsed."""
    import ctypes as _c

    major, minor, patch = (_c.c_uint32() for _ in range(3))
    lib.ovpc_get_version(_c.byref(major), _c.byref(minor), _c.byref(patch))
    return major.value, minor.value, patch.value


def set_metrics_enabled(enabled: bool) -> int:
    """Set callback delivery on/off; return status. Sampling and history are unchanged."""
    return int(lib.ovpc_set_metrics_enabled(int(enabled)).status)


def metrics_enabled() -> bool:
    """Return whether native metric callback delivery is enabled."""
    return bool(lib.ovpc_metrics_enabled())


def set_metrics_filter(prefix: str | None) -> int:
    """Filter callback delivery by metric-name prefix; None clears it. Return status.

    This does not change automatic-metric selection or recorded/exported data."""
    return int(lib.ovpc_set_metrics_filter(_b(prefix)).status)


def flush_log(timeout_ns: int = 0) -> int:
    """Return the native log-flush status; log delivery is synchronous."""
    return int(lib.ovpc_flush_log(timeout_ns).status)


def is_running() -> bool:
    """Return whether collection is active; compatibility alias for is_collecting()."""
    return bool(lib.ovpc_is_running())


def now() -> float:
    """Seconds since init()."""
    return float(lib.ovpc_now())


# -------------------------------------------------------------------- metrics
def metric(name: str, unit: str = "", kind: int = METRIC_GAUGE) -> int:
    """Register a slot. Recording by slot skips the name lookup entirely.

    `kind` is METRIC_GAUGE, METRIC_COUNTER or METRIC_DURATION and travels with
    the series into every export; a name keeps the kind it was first
    registered with."""
    return int(lib.ovpc_metric_typed(_b(name), _b(unit), int(kind)))


def record(slot: int, value: float) -> None:
    """Record value in a registered slot while collecting; return None.

    Resolve raw slots again after final shutdown and reinitialization."""
    lib.ovpc_record(slot, float(value))


class Counter:
    """A recorded user metric, with optional NVTX counter publication.

    Construct while initialized. The default kind is METRIC_GAUGE; use
    METRIC_COUNTER for a cumulative total. Slots re-resolve after collector
    generation changes. Recreate named Domain objects after final shutdown."""

    __slots__ = ("_domain", "_generation", "_kind", "_nvtx", "_slot", "_unit", "name")

    def __init__(
        self,
        name: str,
        unit: str = "",
        domain: Domain | None = None,
        kind: int = METRIC_GAUGE,
    ) -> None:
        self.name = name
        self._unit = unit
        self._kind = kind
        # No colour: NVTX carries none for a counter, so the tool owns the
        # track and only the domain is ours to choose.
        self._domain = domain.id if domain else 0
        self._generation = 0
        self._slot = -1
        self._nvtx = 0
        self._resolve()

    def _resolve(self) -> None:
        self._generation = lib.ovpc_generation()
        self._slot = metric(self.name, self._unit, self._kind)
        # Initialization resets public domain slots. Drop the counter id so
        # the next write registers against the new initialization's domain.
        self._nvtx = 0

    @property
    def slot(self) -> int:
        """Return the native metric slot, resolving a changed collector generation."""
        if self._generation != lib.ovpc_generation():
            self._resolve()
        return self._slot

    def set(self, value: float) -> None:
        """Record a value and, when enabled and collecting, publish an NVTX point."""
        lib.ovpc_record(self.slot, float(value))
        if lib.ovpc_nvtx_enabled() and is_collecting():
            # Also published as an NVTX counter, so Nsight plots the value on
            # the timeline at the instant it was written instead of hiding it
            # in a marker tooltip.
            if not self._nvtx:
                self._nvtx = int(
                    lib.ovpc_nvtx_counter(self._domain, _b(self.name), _b(self._unit))
                )
            lib.ovpc_nvtx_counter_sample(self._domain, self._nvtx, float(value))

    def add(self, delta: float = 1.0) -> None:
        """Record last + delta; this read/modify/write is not an atomic increment."""
        self.set(self.last + delta)

    @property
    def last(self) -> float:
        """Return the last native value, or zero for an empty/invalid slot."""
        return float(lib.ovpc_last(self.slot))


def counter(
    name: str, unit: str = "", domain: Domain | None = None, kind: int = METRIC_GAUGE
) -> Counter:
    """`c = ovperf_collector.counter("scene.object_count"); c.set(1234)`

    Despite the name this is a gauge by default -- `set()` replaces the value.
    Pass `kind=METRIC_COUNTER` for a running total so consumers report its
    delta rather than its mean."""
    return Counter(name, unit, domain, kind)


# --------------------------------------------------------------------- scopes
class Scope:
    """Context manager recording scope.<name>.duration_ms during collection.

    Construction is idle; entry begins an inclusive host wall-time span. Scopes
    nest on one thread and repeated names share a series. nvtx=True also requests
    a range subject to the global NVTX gate. No file is written automatically.
    Use Range for overlapping/cross-thread NVTX spans without duration recording."""

    __slots__ = ("_color", "_domain", "_handle", "_nvtx", "name", "elapsed_seconds")

    def __init__(
        self,
        name: str,
        domain: Domain | None = None,
        color: str | int | None = None,
        nvtx: bool = True,
    ) -> None:
        self.name = name
        self._domain = domain.id if domain else 0
        self._color = _as_color(color) or (domain.color if domain else 0)
        # On by default: a scope is a span, and a span belongs on the timeline.
        # The push is inert anyway with no profiler attached, so the reason to
        # turn it off is a hot inner scope whose range would swamp a capture.
        self._nvtx = nvtx
        self._handle = 0
        self.elapsed_seconds: float | None = None

    def __enter__(self) -> Scope:
        if self._handle:
            raise RuntimeError("scope is already active")
        self.elapsed_seconds = None
        self._handle = lib.ovpc_scope_begin(
            self._domain, _b(self.name), self._color, int(self._nvtx)
        )
        return self

    def __exit__(self, *exc) -> None:
        self.end()

    def end(self) -> float | None:
        """End once and return recorded seconds, or None; repeated calls reuse the result."""
        if self._handle:
            self.elapsed_seconds = scope_end_elapsed(self._handle)
            self._handle = 0
        return self.elapsed_seconds


def scope(
    name: str,
    domain: Domain | None = None,
    color: str | int | None = None,
    nvtx: bool = True,
) -> Scope:
    """`with ovperf_collector.scope("load_stage"): ...`

    Under a profiler the scope is also an NVTX range. Pass `nvtx=False` to time
    it without putting a range on the timeline.
    """
    return Scope(name, domain, color, nvtx)


def scope_begin(
    name: str,
    domain: Domain | None = None,
    color: str | int | None = None,
    nvtx: bool = True,
) -> int:
    """Explicit pair for code that cannot use a context manager."""
    return int(
        lib.ovpc_scope_begin(
            domain.id if domain else 0,
            _b(name),
            _as_color(color) or (domain.color if domain else 0),
            int(nvtx),
        )
    )


def scope_end(handle: int) -> None:
    """End the matching scope on its starting thread in stack order; return None."""
    lib.ovpc_scope_end(handle)


def scope_end_elapsed(handle: int) -> float | None:
    """End a recorded scope and return its recorded seconds, or None if invalid."""
    if not _binding.SUPPORTED:
        return None
    elapsed = float(lib.ovpc_scope_end_elapsed(handle))
    return elapsed if math.isfinite(elapsed) else None


def frame_tick(
    name: str = "frame",
    domain: Domain | None = None,
    color: str | int | None = None,
    count: int = 1,
) -> None:
    """Call once per frame. Publishes rate.<name>.interval_ms.

    Frame cadence is a property of the application, not of an OV library, so
    the application has to declare it. ``count`` reports several frames at
    once -- a presenter polled once per UI frame may have seen more than one
    arrive -- splitting the interval evenly so ``n`` still counts frames and
    the summary's ``hz`` stays exact.
    """
    lib.ovpc_frame_tick_n(
        domain.id if domain else 0,
        _b(name),
        _as_color(color) or (domain.color if domain else 0),
        max(1, int(count)),
    )


# ----------------------------------------------------------------------- nvtx
NAMED_COLORS = (
    "red",
    "green",
    "blue",
    "yellow",
    "orange",
    "purple",
    "cyan",
    "magenta",
    "teal",
    "gray",
    "black",
    "white",
)


def color(value: str | int | None) -> int:
    """A name from NAMED_COLORS, or packed 0xAARRGGBB, to packed 0xAARRGGBB.

    An unknown name and None both give 0, which leaves the choice to the tool
    rather than failing a call that only wanted a nicer timeline.
    """
    if not value:
        return 0
    if isinstance(value, int):
        return value & 0xFFFFFFFF
    return int(lib.ovpc_color(_b(value)))


# Bound here because every `color=` keyword below shadows the function itself.
_as_color = color


class Domain:
    """A named NVTX domain. Reusing a name reuses the domain."""

    __slots__ = ("_color", "_id", "name")

    def __init__(self, name: str | None = None, color: str | int | None = None) -> None:
        self.name = name or ""
        self._id = int(lib.ovpc_nvtx_domain(_b(name))) if name else 0
        # The default for every event in this domain, so a component is one
        # colour on the timeline without repeating it at each call site.
        self._color = _as_color(color)

    @property
    def id(self) -> int:
        """Native domain handle; zero selects the component domain."""
        return self._id

    @property
    def color(self) -> int:
        """Default packed 0xAARRGGBB color for events in this domain."""
        return self._color

    def _color_of(self, value: str | int | None) -> int:
        return _as_color(value) or self._color

    def mark(self, message: str, payload: Any = None, color: str | int | None = None) -> None:
        """Publish an NVTX-only marker in this domain; return None."""
        lib.ovpc_nvtx_mark(self._id, _b(message), _payload(payload), self._color_of(color))

    def range_push(self, message: str, payload: Any = None, color: str | int | None = None) -> None:
        """Push an NVTX-only stack range; pair with range_pop on this thread."""
        lib.ovpc_nvtx_range_push(self._id, _b(message), _payload(payload), self._color_of(color))

    def range_pop(self) -> None:
        """Pop this thread's most recent stack range in this domain."""
        lib.ovpc_nvtx_range_pop(self._id)

    def range_start(self, message: str, payload: Any = None, color: str | int | None = None) -> int:
        """Start an NVTX-only handle range; returns zero when unavailable."""
        return int(
            lib.ovpc_nvtx_range_start(
                self._id, _b(message), _payload(payload), self._color_of(color)
            )
        )

    def range_end(self, handle: int) -> None:
        """End a handle range in this domain; it may end on another thread."""
        lib.ovpc_nvtx_range_end(self._id, handle)

    def counter(self, name: str, unit: str = "") -> int:
        """Register an NVTX-only plotted counter; return zero when unavailable.

        Publish values with counter_sample(). This creates no collector series."""
        return int(lib.ovpc_nvtx_counter(self._id, _b(name), _b(unit)))

    def counter_sample(self, counter: int, value: float) -> None:
        """Publish an NVTX-only counter point; a zero handle is a no-op."""
        lib.ovpc_nvtx_counter_sample(self._id, counter, float(value))

    def range(self, message: str, payload: Any = None, color: str | int | None = None) -> Range:
        """Return an idle Range context manager in this domain."""
        return Range(message, payload, domain=self, color=color)


def domain(name: str, color: str | int | None = None) -> Domain:
    """Return a named NVTX Domain with an optional default event color."""
    return Domain(name, color)


class Range:
    """NVTX-only handle range that may overlap or end on another thread.

    Construction is idle. Enter the context or call start(), then end() once.
    Unlike Scope, this does not record a duration series or write files."""

    __slots__ = ("_color", "_domain", "_handle", "_payload", "message")

    def __init__(
        self,
        message: str,
        payload: Any = None,
        domain: Domain | None = None,
        color: str | int | None = None,
    ) -> None:
        self.message = message
        self._payload = payload
        self._domain = domain.id if domain else 0
        self._color = _as_color(color) or (domain.color if domain else 0)
        self._handle = 0

    def __enter__(self) -> Range:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.end()

    def start(self) -> int:
        """Begin the NVTX range; return its handle, or zero when unavailable."""
        self._handle = int(
            lib.ovpc_nvtx_range_start(
                self._domain, _b(self.message), _payload(self._payload), self._color
            )
        )
        return self._handle

    def end(self) -> None:
        """End the active NVTX range once; return None."""
        if self._handle:
            lib.ovpc_nvtx_range_end(self._domain, self._handle)
            self._handle = 0


def nvtx_enabled() -> bool:
    """Return the configured NVTX gate, not proof of an attached profiler.

    init(nvtx=None) detects NSYS_PROFILING_SESSION_ID; True/False forces the gate."""
    return bool(lib.ovpc_nvtx_enabled())


def mark(message: str, payload: Any = None, color: str | int | None = None) -> None:
    """Publish an NVTX-only marker in the component domain; return None."""
    lib.ovpc_nvtx_mark(0, _b(message), _payload(payload), _as_color(color))


def range_push(message: str, payload: Any = None, color: str | int | None = None) -> None:
    """Push an NVTX-only stack range in the component domain on this thread."""
    lib.ovpc_nvtx_range_push(0, _b(message), _payload(payload), _as_color(color))


def range_pop() -> None:
    """Pop this thread's most recent component-domain stack range."""
    lib.ovpc_nvtx_range_pop(0)


def range_start(message: str, payload: Any = None, color: str | int | None = None) -> int:
    """Start an NVTX-only component-domain handle range; zero when unavailable."""
    return int(lib.ovpc_nvtx_range_start(0, _b(message), _payload(payload), _as_color(color)))


def range_end(handle: int) -> None:
    """End a component-domain handle range; it may end on another thread."""
    lib.ovpc_nvtx_range_end(0, handle)


# ------------------------------------------------------------------- sessions
class Session:
    """Context manager selecting a time window within an active recording.

    Construction is idle. Entry begins the window; exit closes it and keeps its
    ID for summary(), run(), or explicit export(path). All recorded metrics in
    the window are selected, across threads. Windows may nest or overlap.
    An ID of zero is a failed begin, but zero in export/query selects all data.
    No sampler is started and no file is written by the context manager itself."""

    __slots__ = ("_id", "name")

    def __init__(self, name: str) -> None:
        self.name = name
        self._id = 0

    def __enter__(self) -> Session:
        self.begin()
        return self

    def __exit__(self, *exc) -> None:
        self.end()

    def begin(self) -> int:
        """Begin a measurement window; return its ID, or zero on failure."""
        self._id = int(lib.ovpc_session_begin(_b(self.name)))
        return self._id

    def end(self) -> None:
        """Close this window while retaining its ID for later queries and export."""
        if self._id:
            lib.ovpc_session_end(self._id)

    @property
    def id(self) -> int:
        """Measurement window ID; zero before begin or when begin failed."""
        return self._id

    def summary(self) -> dict:
        """Return an owned per-metric summary for this session ID.

        Empty before a successful begin: ID zero would select the whole run."""
        return summary(self._id) if self._id else {}

    def run(self) -> dict:
        """Return an owned run document filtered by this session ID.

        Empty before a successful begin: ID zero would select the whole run."""
        return run(self._id) if self._id else {}

    def export(self, path: str | os.PathLike) -> int:
        """Write JSON for this session ID; return zero or a legacy negative error.

        Before a successful begin this writes nothing and returns -3, the
        code an unknown session returns, rather than exporting the whole run.
        On a platform without a native library it is the same no-op as
        export(): success, and no file."""
        if not self._id and _binding.SUPPORTED:
            _native_path(path)
            return _ERR_INVALID
        return export(path, self._id)


def session(name: str) -> Session:
    """`with ovperf_collector.session("scene_load") as w: ...` then `w.export(path)`."""
    return Session(name)


def session_begin(name: str) -> int:
    """Begin a measurement window during collection; return ID, zero on failure."""
    return int(lib.ovpc_session_begin(_b(name)))


def session_end(handle: int) -> None:
    """Close a measurement window; end NVTX-backed sessions in thread/stack order."""
    lib.ovpc_session_end(handle)


# --------------------------------------------------------------------- output
def hardware_info() -> dict:
    """OS, CPU, memory including what is available, container limits, GPUs, and
    runtime capabilities; callable before init().

    Native ``capability.gpu_discovery`` distinguishes ready, empty, partial,
    failed, and disabled inventories. ``gpus`` lists opened NVML devices;
    it does not imply CUDA visibility or current-process activity. After init,
    this returns that collector's inventory without starting periodic sampling.
    """
    text = to_str(lib.ovpc_hardware_info_json)
    # Empty when the collector produced nothing, which is the normal answer on
    # a platform it does not support rather than a parse failure.
    return json.loads(text) if text else {}


def summary(session: int = 0) -> dict:
    """Return owned statistics by metric, filtered by session (zero selects all).

    Entries include n, mean, min, max, p50, p95, p99, unit, kind, and hz for
    frame intervals. Means are time-weighted for every kind. Counter deltas
    are not computed. An unknown session returns an empty dictionary."""
    text = to_str(lib.ovpc_summary_json, session)
    return json.loads(text) if text else {}


def run(session: int = 0) -> dict:
    """Return the owned run.v1 document; session zero selects the whole recording.

    Includes hardware, metadata, sampling configuration, sessions, annotations,
    anchors, summaries, and retained series. Unknown sessions return {}."""
    text = to_str(lib.ovpc_run_json, session)
    return json.loads(text) if text else {}


def export_parquet(path: str, session: int = 0) -> int:
    """Write compressed Parquet samples plus run context in file metadata.

    Columns: metric, unit, kind, t, value, always as dictionary-encoded strings
    and doubles. The file metadata carries the run context, its clock anchors,
    sampling configuration and each series' seen/stride retention.
    session=0 selects all data. Requires optional pyarrow; when it is not
    installed this returns API_ERROR_INVALID_ARGUMENT without setting
    get_last_error(), and an installed pyarrow that fails to import raises its
    ImportError. No run document (uninitialized/unknown session) returns
    API_ERROR_NOT_RUNNING. A valid zero-sample document can be exported. Other
    Python errors, including file I/O, can raise. On an unsupported platform with
    pyarrow installed this is a successful no-op. Success returns zero."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ModuleNotFoundError as error:
        if error.name not in ("pyarrow", "pyarrow.parquet"):
            # pyarrow is there but something it needs is not: say what.
            raise
        # The only reason this function returns INVALID_ARGUMENT, so the code
        # is the whole message. Reporting it through get_last_error() would
        # mean a second error channel racing the C one, where a stale message
        # from either can shadow a fresh one from the other. A pyarrow that is
        # installed but fails to import (for example built against another
        # numpy) raises instead, so it is not mistaken for a missing one.
        return API_ERROR_INVALID_ARGUMENT

    if not _binding.SUPPORTED:
        return OK
    doc = run(session)
    if not doc:
        return API_ERROR_NOT_RUNNING

    metric: list[str] = []
    unit: list[str] = []
    kind: list[str] = []
    t: list[float] = []
    value: list[float] = []
    for series in doc["series"]:
        n = len(series["t"])
        metric.extend([series["name"]] * n)
        unit.extend([series.get("unit", "")] * n)
        kind.extend([series.get("kind", "gauge")] * n)
        t.extend(series["t"])
        value.extend(series["v"])

    table = pa.table(
        {
            # Dictionary encoded: a metric name repeats once per sample, and
            # storing it as a string column would dominate the file.
            # Typed explicitly: an empty run would otherwise infer null
            # columns, and a dataset of runs would not share one schema.
            "metric": pa.array(metric, type=pa.string()).dictionary_encode(),
            "unit": pa.array(unit, type=pa.string()).dictionary_encode(),
            "kind": pa.array(kind, type=pa.string()).dictionary_encode(),
            "t": pa.array(t, type=pa.float64()),
            "value": pa.array(value, type=pa.float64()),
        },
        metadata={
            # Travels inside the file, so a reader that has only the parquet
            # still knows which run and which machine it came from.
            b"ovperf_collector_version": doc["ovpc_version"].encode(),
            b"schema": doc["schema"].encode(),
            b"component": doc["component"].encode(),
            b"hardware": json.dumps(doc["hardware"]).encode(),
            b"gpu_devices": json.dumps(doc.get("gpu_devices", {})).encode(),
            b"metadata": json.dumps(doc.get("metadata", {})).encode(),
            b"sessions": json.dumps(doc["sessions"]).encode(),
            b"annotations": json.dumps(doc["annotations"]).encode(),
            # t is seconds since the init anchor; the anchors join it to
            # other clocks. Retention says how much each series was thinned.
            b"anchors": json.dumps(doc.get("anchors", [])).encode(),
            b"sampling": json.dumps(doc.get("sampling", {})).encode(),
            b"series_retention": json.dumps({
                series["name"]: {"seen": series.get("seen"), "stride": series.get("stride")}
                for series in doc["series"]
            }).encode(),
        },
    )
    pq.write_table(table, path, compression="zstd")
    return OK


def export_csv(path: str, session: int = 0, *, include_context: bool = False) -> int:
    """Write long-format CSV with columns metric,unit,kind,t,value.

    One row per retained sample, filtered by session (zero selects all). No run
    metadata unless include_context=True writes <path>.metadata.json from the
    same owned run document. Either file failure raises. Returns zero on success or API_ERROR_NOT_RUNNING when no run
    document exists (uninitialized/unknown session); a zero-sample run is valid.
    file errors raise. Unsupported native platforms return zero without a file."""
    import csv as _csv

    if not _binding.SUPPORTED:
        return OK  # nothing to write, and not an error on this platform
    doc = run(session)
    if not doc:
        return API_ERROR_NOT_RUNNING
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = _csv.writer(handle)
        writer.writerow(["metric", "unit", "kind", "t", "value"])
        for series in doc["series"]:
            name, unit = series["name"], series.get("unit", "")
            kind = series.get("kind", "gauge")
            writer.writerows(
                (name, unit, kind, t, v)
                for t, v in zip(series["t"], series["v"], strict=True)
            )
    if include_context:
        with open(_sidecar(path), "w", encoding="utf-8") as handle:
            json.dump({k: v for k, v in doc.items() if k not in ("series", "summary")}, handle)
    return OK


def export_summary_csv(path: str, session: int = 0, *, include_context: bool = False) -> int:
    """Write CSV statistics with one row per metric.

    Columns: metric,n,mean,min,max,p50,p95,p99,unit,kind. The JSON hz field is
    omitted. Returns zero on success or API_ERROR_NOT_RUNNING for an
    empty summary; file errors raise. include_context=True writes the same
    owned run context to <path>.metadata.json. Unsupported platforms write no file."""
    import csv as _csv

    if not _binding.SUPPORTED:
        return OK
    doc = run(session) if include_context else None
    if include_context and not doc:
        return API_ERROR_NOT_RUNNING
    stats = doc.get("summary", {}) if include_context else summary(session)
    if not stats:
        return API_ERROR_NOT_RUNNING
    fields = ["n", "mean", "min", "max", "p50", "p95", "p99", "unit", "kind"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = _csv.writer(handle)
        writer.writerow(["metric", *fields])
        for name in sorted(stats):
            row = stats[name]
            writer.writerow([name, *(row.get(f) for f in fields)])
    if include_context:
        with open(_sidecar(path), "w", encoding="utf-8") as handle:
            json.dump({k: v for k, v in doc.items() if k not in ("series", "summary")}, handle)
    return OK


def export(path: str | os.PathLike, session: int = 0) -> int:
    """Write run JSON directly to path, filtered by session (zero selects all).

    `path` is a str, bytes or os.PathLike; a path with a NUL raises ValueError.
    Returns zero on success or a legacy negative native error. The writer does
    not update get_last_error(), so that diagnostic can be stale. This is not
    an atomic temp-file replacement.
    Export before final shutdown. Unsupported platforms write no file."""
    return int(lib.ovpc_export_json(_native_path(path), session))
