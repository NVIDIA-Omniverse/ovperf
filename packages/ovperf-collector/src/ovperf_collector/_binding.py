# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ctypes binding to libovperf_collector.

Resource collection is native: the sampler thread, /proc, NVML, NVTX and slot
table live in the C core, so a process
that drives ovperf_collector from both languages shares one time series.

Load order matters and is deliberate:

1. `OVPC_LIBRARY`, for a consumer that ships its own build. When it is set,
   it is the only candidate: a library that fails to load is an error, never a
   reason to drive a different collector instance.
2. `libovperf_collector.so.0` (`libovperf_collector.0.dylib` on macOS,
   `ovperf_collector.dll` on Windows) already loaded in this process. If a C++
   library loaded it, the two languages genuinely share state.
3. The copy inside this package, for a plain `pip install`.
4. A system copy, when the package has no copy of its own or its copy fails
   to load (for example a source tree with no built library): on Linux through
   the loader search, then on every platform through system discovery.

Only step 3 is guaranteed to exist, and only steps 1 and 2 can merge with a
host process, which is why 2 is tried first. On Linux and macOS step 2 matches
only an image already loaded in the process: the loader search would otherwise
find a stale copy on the library path, or on macOS in the working directory,
before the package's own. System discovery on macOS accepts only an absolute
path. On Windows the bare name is searched with the safe DLL search, which
also matches an already-loaded module.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import sys
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

WRAPPER_VERSION = "0.5.0"

__all__ = [
    "SUPPORTED",
    "WRAPPER_VERSION",
    "CounterEvent",
    "GaugeEvent",
    "HistogramEvent",
    "Label",
    "LogEvent",
    "Payload",
    "Result",
    "SpanEvent",
    "String",
    "lib",
    "library_path",
    "metric_catalog_json",
    "native_source_dir",
]

if sys.platform == "win32":
    _SONAME = "ovperf_collector.dll"
elif sys.platform == "darwin":
    _SONAME = "libovperf_collector.0.dylib"
else:
    _SONAME = "libovperf_collector.so.0"
_lib: ctypes.CDLL | None = None
_path: str | None = None

# Additive instrumentation APIs are absent from older compatible 0.4 wheels.
# Keep their existing operations usable. A requested new API reports a clear
# upgrade error instead of failing unrelated calls while declaring symbols.
_INSTRUMENTATION_SYMBOLS = frozenset({
    "ovpc_set_thread_name", "ovpc_category_register", "ovpc_category_set_filter",
    "ovpc_category_enabled_modes", "ovpc_region_enabled_modes", "ovpc_region_begin",
    "ovpc_region_end", "ovpc_region_begin_into",
})


class Result(ctypes.Structure):
    """Mirrors ovpc_result_t. Status only -- the detail comes from
    ovpc_get_last_error(), which is why nothing is embedded here."""

    _fields_ = [("status", ctypes.c_int)]


class String(ctypes.Structure):
    """Mirrors ovpc_string_t: a length-prefixed, non-owning UTF-8 view."""

    _fields_ = [("ptr", ctypes.c_char_p), ("length", ctypes.c_size_t)]

    def text(self) -> str:
        return self.ptr.decode("utf-8", "replace") if self.ptr and self.length else ""


class RegionState(ctypes.Structure):
    """Caller-owned ovpc_region_t, shared with C and C++ consumers."""

    _fields_ = [
        ("started", ctypes.c_double), ("elapsed", ctypes.c_double),
        ("scope", ctypes.c_uint64), ("range", ctypes.c_uint64),
        ("domain", ctypes.c_uint32), ("generation", ctypes.c_uint32),
        ("modes", ctypes.c_uint32), ("active", ctypes.c_uint32),
    ]


class Label(ctypes.Structure):
    _fields_ = [("key", String), ("value", String)]


def _metric_event(value_field: str) -> type:
    """The three scalar metric events differ only in the name of their value."""

    return type(
        "".join(w.capitalize() for w in value_field.split("_")) + "Event",
        (ctypes.Structure,),
        {
            "_fields_": [
                ("name", String),
                (value_field, ctypes.c_double),
                ("labels", ctypes.POINTER(Label)),
                ("label_count", ctypes.c_size_t),
                ("timestamp", ctypes.c_double),
            ]
        },
    )


CounterEvent = _metric_event("delta")
GaugeEvent = _metric_event("value")
HistogramEvent = _metric_event("sample")


class SpanEvent(ctypes.Structure):
    _fields_ = [
        ("name", String),
        ("span_id", ctypes.c_uint64),
        ("start_ts", ctypes.c_double),
        ("end_ts", ctypes.c_double),
        ("labels", ctypes.POINTER(Label)),
        ("label_count", ctypes.c_size_t),
    ]


class LogEvent(ctypes.Structure):
    _fields_ = [
        ("severity", ctypes.c_int),
        ("message", String),
        ("channel", String),
        ("timestamp", ctypes.c_double),
    ]


class Payload(ctypes.Structure):
    """Mirrors ovpc_payload. The union is spelled out because ctypes needs the
    exact layout, not an approximation of it."""

    class _Value(ctypes.Union):
        _fields_ = [("i64", ctypes.c_int64), ("u64", ctypes.c_uint64), ("f64", ctypes.c_double)]

    _fields_ = [("type", ctypes.c_int), ("value", _Value)]

    NONE = 0
    I64 = 1
    U64 = 2
    F64 = 3


class _Config(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("component", ctypes.c_char_p),
        ("sample_hz", ctypes.c_double),
        ("collect_gpu", ctypes.c_int),
        ("collect_gpm", ctypes.c_int),
        ("per_core_freq", ctypes.c_int),
        ("nvtx", ctypes.c_int),
        ("max_samples", ctypes.c_uint32),
        ("nvtx_counters", ctypes.c_int),
    ]


Config = _Config


class _Blob(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("size", ctypes.c_size_t)]


class _MetricRule(ctypes.Structure):
    _fields_ = [
        ("selector", String),
        ("fields", ctypes.c_uint32),
        ("enabled", ctypes.c_bool),
        ("hz", ctypes.c_double),
    ]


class _ConfigValue(ctypes.Union):
    _fields_ = [
        ("bool_value", ctypes.c_bool),
        ("int_value", ctypes.c_int64),
        ("uint_value", ctypes.c_uint64),
        ("double_value", ctypes.c_double),
        ("string_value", String),
        ("blob_value", _Blob),
    ]


class _ConfigEntry(ctypes.Structure):
    _fields_ = [("key_type", ctypes.c_int), ("key", ctypes.c_int), ("value", _ConfigValue)]


class _ConfigList(ctypes.Structure):
    _fields_ = [("entries", ctypes.POINTER(_ConfigEntry)), ("entry_count", ctypes.c_size_t)]


def initialize_with_options(
    cfg: _Config,
    gpu_telemetry_hz: float | None,
    metrics: list[tuple[bytes, bool | Mapping[str, bool | float]]],
    gpu_devices: list[bytes] | None = None,
) -> int:
    """Use the extensible ABI without growing the frozen, by-value Config."""
    entries = [
        _ConfigEntry(4, 0, _ConfigValue(string_value=String(cfg.component, len(cfg.component)))),
        _ConfigEntry(3, 0, _ConfigValue(double_value=cfg.sample_hz)),
        _ConfigEntry(0, 0, _ConfigValue(bool_value=bool(cfg.collect_gpu))),
        _ConfigEntry(0, 1, _ConfigValue(bool_value=bool(cfg.collect_gpm))),
        _ConfigEntry(0, 2, _ConfigValue(bool_value=bool(cfg.per_core_freq))),
        _ConfigEntry(1, 0, _ConfigValue(int_value=cfg.nvtx)),
        _ConfigEntry(2, 0, _ConfigValue(uint_value=cfg.max_samples)),
    ]
    if gpu_telemetry_hz is not None:
        entries.append(_ConfigEntry(3, 1, _ConfigValue(double_value=gpu_telemetry_hz)))
    if cfg.nvtx_counters != -1:
        entries.append(_ConfigEntry(0, 3, _ConfigValue(bool_value=bool(cfg.nvtx_counters))))
    for device in gpu_devices or []:
        entries.append(_ConfigEntry(4, 4, _ConfigValue(string_value=String(device, len(device)))))
    rule_storage = []
    _append_metric_entries(entries, metrics, rule_storage)
    # Both selector bytes and native rule structs stay owned until this call
    # returns. The native initializer copies the resolved configuration.
    values = (_ConfigEntry * len(entries))(*entries)
    config = _ConfigList(values, len(entries))
    return int(lib.ovpc_initialize(ctypes.byref(config)).status)


def _append_metric_entries(entries, metrics, rule_storage):
    for selector, setting in metrics:
        if isinstance(setting, bool) or "hz" not in setting:
            # Preserve the legacy string keys for enabled-only rules.
            enabled = setting if isinstance(setting, bool) else setting["enabled"]
            key = 2 if enabled else 3
            entries.append(
                _ConfigEntry(4, key, _ConfigValue(string_value=String(selector, len(selector))))
            )
        else:
            # OVPC_CONFIG_METRIC_RULE is BLOB key 0. Field bits are enabled=1,
            # hz=2; missing enabled must not be inferred from a rate override.
            rule = _MetricRule(
                String(selector, len(selector)),
                2 | (1 if "enabled" in setting else 0),
                setting.get("enabled", False),
                setting["hz"],
            )
            rule_storage.append(rule)
            entries.append(_ConfigEntry(5, 0, _ConfigValue(
                blob_value=_Blob(ctypes.addressof(rule), ctypes.sizeof(rule))
            )))


def initialize_with_gpu_telemetry(cfg: _Config, rate: float) -> int:
    """Compatibility helper retained for callers of the private binding."""
    return initialize_with_options(cfg, rate, [])


def _candidates() -> Iterator[tuple[str, int]]:
    """Each library to try, in order, with its dlopen mode (unused on Windows)."""
    # RTLD_GLOBAL so a C++ extension loaded later resolves against this same
    # copy instead of pulling in a second one.
    mode = ctypes.RTLD_GLOBAL
    explicit = os.environ.get("OVPC_LIBRARY")
    if explicit:
        yield explicit, mode
        return
    # Before the bundled copy: an already-loaded host library must win, or the
    # two languages would each get their own sampler and their own series.
    loaded_only = mode | getattr(os, "RTLD_NOLOAD", 0)
    yield _SONAME, (mode if sys.platform == "win32" else loaded_only)
    here = Path(__file__).resolve().parent
    if sys.platform == "win32":
        yield str(here / _SONAME), mode
    elif sys.platform == "darwin":
        yield from ((str(p), mode) for p in sorted(here.glob("libovperf_collector*.dylib")))
    else:
        yield from ((str(p), mode) for p in sorted(here.glob("libovperf_collector*.so*")))
        yield from ((str(p), mode) for p in sorted(here.glob("_ovperf_collector*.so")))
        # After the package's own: a copy on LD_LIBRARY_PATH or in the system
        # library folders is tried only when the package has no copy that loads.
        yield _SONAME, mode
    # System discovery can launch subprocesses. Reach it only if every direct
    # candidate failed to load; an existing host library still has priority.
    found = ctypes.util.find_library("ovperf_collector")
    if found and (sys.platform != "darwin" or found.startswith("/")):
        yield found, mode


def _load() -> tuple[ctypes.CDLL, str]:
    errors = []
    for cand, mode in _candidates():
        try:
            if sys.platform == "win32":
                # ctypes uses safe DLL search flags; the public ABI is cdecl.
                return ctypes.CDLL(cand), cand
            return ctypes.CDLL(cand, mode=mode), cand
        except OSError as exc:
            errors.append(f"  {cand}: {exc}")
    explicit = os.environ.get("OVPC_LIBRARY")
    if explicit:
        raise ImportError(
            f"OVPC_LIBRARY names a libovperf_collector that could not be loaded: {errors[0].strip()}. "
            "Point it at a working build, or unset it to use the installed library."
        )
    raise ImportError(
        "libovperf_collector could not be loaded. Build it with `cmake --build`, install "
        "the wheel, or point OVPC_LIBRARY at it.\nTried:\n" + "\n".join(errors)
    )


def _declare(lib: ctypes.CDLL) -> None:
    c = ctypes
    sigs = {
        "ovpc_config_default": ([], _Config),
        "ovpc_config_init": ([c.POINTER(_Config), c.c_uint32], Result),
        "ovpc_initialize_struct": ([c.POINTER(_Config)], Result),
        "ovpc_initialize": ([c.POINTER(_ConfigList)], Result),
        "ovpc_start_collection": ([], Result),
        "ovpc_stop_collection": ([], Result),
        "ovpc_is_initialized": ([], c.c_int),
        "ovpc_is_collecting": ([], c.c_int),
        "ovpc_snapshot_capture": ([c.c_int, c.POINTER(c.c_void_p)], Result),
        "ovpc_snapshot_json": ([c.c_void_p], c.c_char_p),
        "ovpc_snapshot_destroy": ([c.c_void_p], None),
        "ovpc_shutdown": ([], Result),
        "ovpc_get_version": ([c.POINTER(c.c_uint32)] * 3, None),
        "ovpc_get_last_error": ([], String),
        "ovpc_set_metrics_enabled": ([c.c_int], Result),
        "ovpc_metrics_enabled": ([], c.c_int),
        "ovpc_set_metrics_filter": ([c.c_char_p], Result),
        "ovpc_annotate": ([c.c_char_p, c.c_char_p], Result),
        "ovpc_set_metadata": ([c.c_char_p, c.c_char_p], Result),
        "ovpc_set_thread_name": ([c.c_char_p], Result),
        "ovpc_read_cpu_seconds": ([c.POINTER(c.c_double)] * 4, Result),
        "ovpc_read_system_cpu": ([c.POINTER(c.c_uint64)] * 2, Result),
        "ovpc_set_auto_flush": ([c.c_char_p, c.c_uint64], Result),
        "ovpc_auto_flush_seconds": ([], c.c_uint64),
        "ovpc_flush_now": ([], Result),
        "ovpc_flush_log": ([c.c_uint64], Result),
        "ovpc_set_log_callback": ([c.c_int, c.c_void_p, c.c_void_p], Result),
        "ovpc_set_counter_callback": ([c.c_void_p, c.c_void_p], Result),
        "ovpc_set_gauge_callback": ([c.c_void_p, c.c_void_p], Result),
        "ovpc_set_histogram_callback": ([c.c_void_p, c.c_void_p], Result),
        "ovpc_set_span_callback": ([c.c_void_p, c.c_void_p], Result),
        "ovpc_is_running": ([], c.c_int),
        "ovpc_now": ([], c.c_double),
        "ovpc_version": ([], c.c_char_p),
        "ovpc_generation": ([], c.c_uint32),
        "ovpc_metric": ([c.c_char_p, c.c_char_p], c.c_int32),
        "ovpc_metric_typed": ([c.c_char_p, c.c_char_p, c.c_int], c.c_int32),
        "ovpc_record": ([c.c_int32, c.c_double], None),
        "ovpc_record_at": ([c.c_int32, c.c_double, c.c_double], None),
        "ovpc_last": ([c.c_int32], c.c_double),
        "ovpc_scope_begin": ([c.c_uint32, c.c_char_p, c.c_uint32, c.c_int], c.c_uint64),
        "ovpc_scope_end": ([c.c_uint64], None),
        "ovpc_scope_end_elapsed": ([c.c_uint64], c.c_double),
        "ovpc_category_register": ([c.c_char_p], c.c_int32),
        "ovpc_category_set_filter": ([c.c_uint32, c.c_char_p, c.c_char_p], Result),
        "ovpc_category_enabled_modes": ([c.c_int32], c.c_uint32),
        "ovpc_region_enabled_modes": ([c.c_int32, c.c_uint32], c.c_uint32),
        "ovpc_region_begin": ([c.c_int32, c.c_char_p, c.c_uint32, c.c_uint32, c.c_uint32], RegionState),
        "ovpc_region_begin_into": ([c.POINTER(RegionState), c.c_int32, c.c_char_p, c.c_uint32, c.c_uint32, c.c_uint32], None),
        "ovpc_region_end": ([c.POINTER(RegionState)], c.c_double),
        "ovpc_frame_tick": ([c.c_uint32, c.c_char_p, c.c_uint32], None),
        "ovpc_frame_tick_n": ([c.c_uint32, c.c_char_p, c.c_uint32, c.c_uint32], None),
        "ovpc_session_begin": ([c.c_char_p], c.c_uint64),
        "ovpc_session_end": ([c.c_uint64], None),
        "ovpc_payload_none": ([], Payload),
        "ovpc_payload_i64": ([c.c_int64], Payload),
        "ovpc_payload_u64": ([c.c_uint64], Payload),
        "ovpc_payload_f64": ([c.c_double], Payload),
        "ovpc_nvtx_domain": ([c.c_char_p], c.c_uint32),
        "ovpc_nvtx_enabled": ([], c.c_int),
        "ovpc_color": ([c.c_char_p], c.c_uint32),
        "ovpc_nvtx_mark": ([c.c_uint32, c.c_char_p, Payload, c.c_uint32], None),
        "ovpc_nvtx_range_push": ([c.c_uint32, c.c_char_p, Payload, c.c_uint32], None),
        "ovpc_nvtx_range_pop": ([c.c_uint32], None),
        "ovpc_nvtx_range_start": ([c.c_uint32, c.c_char_p, Payload, c.c_uint32], c.c_uint64),
        "ovpc_nvtx_range_end": ([c.c_uint32, c.c_uint64], None),
        "ovpc_nvtx_counter": ([c.c_uint32, c.c_char_p, c.c_char_p], c.c_uint64),
        "ovpc_nvtx_counter_sample": ([c.c_uint32, c.c_uint64, c.c_double], None),
        "ovpc_hardware_info_json": ([c.c_char_p, c.c_size_t], c.c_size_t),
        "ovpc_summary_json": ([c.c_char_p, c.c_size_t, c.c_uint64], c.c_size_t),
        "ovpc_run_json": ([c.c_char_p, c.c_size_t, c.c_uint64], c.c_size_t),
        "ovpc_export_json": ([c.c_char_p, c.c_uint64], c.c_int),
    }
    for name, (argtypes, restype) in sigs.items():
        if name in _INSTRUMENTATION_SYMBOLS and not hasattr(lib, name):
            continue
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype


def library_path() -> str:
    """Which libovperf_collector this process is driving. Worth printing when two
    components disagree about whether they share a sampler."""
    _ensure()
    return _path or ""


# The parts of the native library's build inputs, where the collector's source
# tree keeps them: the C sources and private headers, the public C headers,
# the vendored NVTX headers, and the script that fetches the build-only NVML
# header with the pin it checks the header against.
_SOURCE_FOLDERS = (("c", "src"), ("c", "include"), ("third_party",))
_SOURCE_FILES = (("tools", "nvml_header.py"), ("tools", "nvml_header.json"))


def native_source_dir() -> Path | None:
    """The folder holding the native library's build inputs, laid out as the
    collector's source tree. The build inputs are exactly ``c/src``,
    ``c/include``, ``third_party`` (NVTX, with its license),
    ``tools/nvml_header.py`` and ``tools/nvml_header.json``; read only those.
    The folder may hold other files: an editable project's build outputs, among
    them the ``nvml.h`` that ``tools/nvml_header.py`` downloads into a build
    folder, or a ``__pycache__`` folder an installer adds under ``tools``. The
    copy a wheel carries holds no ``nvml.h``.

    An editable install returns its project folder, the one its PEP 610
    ``direct_url.json`` names. An install of a native wheel returns the copy the
    wheel carries in ``ovperf_collector/sdk/source``. Anything else, such as a
    package without a native library, returns ``None``: so does a folder that
    lacks one of the parts.
    """
    return _native_source_dir(Path(__file__).resolve().parent, sys.path)


def _native_source_dir(package: Path, search: Iterable[str]) -> Path | None:
    for folder in (_editable_project(package, search), package / "sdk" / "source"):
        if folder is not None and _holds_native_sources(folder):
            return folder
    return None


def _holds_native_sources(folder: Path) -> bool:
    try:
        return (all(folder.joinpath(*part).is_dir() for part in _SOURCE_FOLDERS)
                and all(folder.joinpath(*part).is_file() for part in _SOURCE_FILES))
    except OSError:
        return False


def _editable_project(package: Path, search: Iterable[str]) -> Path | None:
    """The project folder of an editable install of this package: one counts
    only when the package running is the one in it."""
    for record in _installation_records(search):
        project = _editable_folder(record)
        if project is not None and package.is_relative_to(project):
            return project
    return None


def _installation_records(search: Iterable[str]) -> Iterator[Path]:
    """Where each ovperf-collector installation on the search path keeps its
    PEP 610 direct_url.json, in the order of the search path."""
    for entry in search:
        folder = entry or os.curdir
        try:
            names = sorted(os.listdir(folder))
        except (OSError, TypeError, ValueError):
            continue
        for name in names:
            stem, _, kind = name.rpartition(".")
            if kind.lower() == "dist-info" and stem.partition("-")[0].lower().replace(".", "_") == "ovperf_collector":
                yield Path(folder, name, "direct_url.json")


def _editable_folder(record: Path) -> Path | None:
    """The folder a PEP 610 direct_url.json names for an editable install."""
    try:
        origin = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    directory = origin.get("dir_info") if isinstance(origin, dict) else None
    url = origin.get("url") if isinstance(origin, dict) else None
    if not isinstance(directory, dict) or directory.get("editable") is not True or not isinstance(url, str):
        return None
    from urllib.parse import urlsplit
    from urllib.request import url2pathname

    location = urlsplit(url)
    if location.scheme != "file" or location.netloc not in ("", "localhost"):
        return None
    try:
        return Path(url2pathname(location.path)).resolve()
    except (OSError, ValueError):
        return None


def _check_version_skew(lib: ctypes.CDLL, path: str) -> None:
    """Catch a Python wrapper driving a different C build.

    The two ship together but need not be installed together: an
    OVPC_LIBRARY pointing at a stale build is how they drift in practice,
    and without this the first symptom is a wrong argtype far from the cause.
    """
    major, minor, patch = (ctypes.c_uint32() for _ in range(3))
    lib.ovpc_get_version(ctypes.byref(major), ctypes.byref(minor), ctypes.byref(patch))
    c_version = (major.value, minor.value, patch.value)
    wrapper = tuple(int(x) for x in WRAPPER_VERSION.split("."))
    if c_version[:2] != wrapper[:2]:
        got = ".".join(str(v) for v in c_version)
        raise ImportError(
            f"ovperf_collector version skew: the Python wrapper is {WRAPPER_VERSION} but "
            f"{path} is {got}. Point OVPC_LIBRARY at a matching build or "
            "reinstall the wheel."
        )


# Native macOS builds require 15.0 or newer on Apple silicon. This flag checks
# OS family and architecture; the build target and native loader enforce the
# minimum OS. Intel Macs and x86_64 Python under Rosetta have no native library.
# Use os.uname, not platform, whose import costs every process about 100 KiB.
SUPPORTED = (sys.platform.startswith("linux") or sys.platform == "win32" or
             (sys.platform == "darwin" and os.uname().machine == "arm64"))


class _Inert:
    """Stands in for the library on a platform it does not support.

    The native collector supports the platforms `SUPPORTED` names. Importing it
    inside a cross-platform harness must also work on other systems, so on an
    unsupported platform legacy entry points become no-ops and metrics remain
    empty. New collection/query entry points explicitly report unavailable;
    portable timing utilities do not use this binding.

    This is deliberately NOT what happens when the library is merely missing on
    a supported platform. There it is a real failure -- a broken install, a bad
    OVPC_LIBRARY -- and swallowing it would turn a build problem into a silently
    empty report.
    Unsupported platform is a fact; missing library on a supported one is a bug.
    """

    def __getattr__(self, name: str):
        def inert(*_args, **_kwargs):
            if name.endswith("_json"):
                return 0  # a zero-length document
            if name in ("ovpc_get_last_error",):
                return String()
            if name in ("ovpc_config_default",):
                return _Config()
            if name in ("ovpc_payload_none", "ovpc_payload_i64", "ovpc_payload_u64",
                        "ovpc_payload_f64"):
                return Payload()
            if name.startswith("ovpc_") and name.endswith(
                ("config_init", "initialize", "initialize_struct", "shutdown", "annotate",
                 "flush_now", "set_auto_flush", "flush_log", "set_metadata",
                 "set_metrics_enabled", "set_metrics_filter")
            ):
                return Result()  # status 0
            return 0

        return inert


def _ensure() -> ctypes.CDLL:
    global _lib, _path
    if _lib is None:
        if not SUPPORTED:
            _lib, _path = _Inert(), ""
            return _lib
        lib_, path_ = _load()
        # Check the stable version function before asking an older library for
        # newly introduced symbols, so skew reports a useful install error.
        lib_.ovpc_get_version.argtypes = [ctypes.POINTER(ctypes.c_uint32)] * 3
        lib_.ovpc_get_version.restype = None
        _check_version_skew(lib_, path_)
        _declare(lib_)
        _lib, _path = lib_, path_
    return _lib


class _LazyLib:
    """Defers loading to first use so `import ovperf_collector` cannot fail on a host
    that only wants to read the version."""

    def __getattr__(self, name: str):
        try:
            return getattr(_ensure(), name)
        except AttributeError as exc:
            if name in _INSTRUMENTATION_SYMBOLS:
                raise ImportError(
                    f"The loaded ovperf_collector runtime lacks {name}. "
                    "Install the matching collector build with instrumentation support "
                    "or update OVPC_LIBRARY."
                ) from exc
            raise


lib = _LazyLib()


def to_str(fn, *args) -> str:
    """Call a `(buf, cap, ...) -> needed` C serialiser and return the text.

    Serialisers follow snprintf: the return value is the length THIS call
    needed, and a value at or above `cap` means the output was truncated. The
    document is rebuilt on every call, so a field that grew between the sizing
    pass and the writing pass -- uptime, resident memory, a new series -- makes
    the second document longer than the first. Retrying is what keeps that from
    silently producing invalid JSON.
    """
    cap = fn(None, 0, *args)
    if not cap:
        return ""
    for _ in range(8):
        # Slack proportional to the document, not a constant. A run sampling at
        # 100 Hz grows by far more than 4 KiB between the sizing call and the
        # writing call, so a fixed margin never catches up on a large document
        # and the retries run out -- which is how this used to fail at 50 and
        # 100 Hz while passing at 10.
        cap += max(4096, cap // 8)
        buf = ctypes.create_string_buffer(cap)
        needed = fn(buf, cap, *args)
        if needed < cap:
            return buf.value.decode("utf-8", "replace")
        cap = max(cap, needed)
    raise RuntimeError("ovperf_collector serialiser kept outgrowing its buffer")


def metric_catalog_json() -> str:
    """Return the native metric catalog without making it an import-time ABI."""
    native = _ensure()
    try:
        fn = native.ovpc_metric_catalog_json
    except AttributeError as exc:
        raise RuntimeError(
            "this ovperf_collector native library does not support metric discovery; "
            "install a library that provides ovpc_metric_catalog_json"
        ) from exc
    # The symbol is optional so it cannot live in _declare(), whose lookups
    # intentionally verify the minimum ABI while loading the library.
    if hasattr(fn, "argtypes"):
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        fn.restype = ctypes.c_size_t
    return to_str(fn)


# No platform check at import time, on purpose. `SUPPORTED` is the only gate:
# on a platform the C core does not cover, `import ovperf_collector` succeeds
# and every call is a no-op through `_Inert`. Raising here would fail the import
# on exactly the machines the no-op path exists for.
