# Python API reference

[Usage guide](usage.md) · [C and C++ API](native-api.md)

This page indexes every name in `ovperf_collector.__all__` for version 0.5.
Signatures below omit type annotations where the surrounding table supplies the
contract. Import with `import ovperf_collector as pc`. Private modules beginning
with `_` are implementation details.

## Function decorators

`configure(*, modes=0, on_timing=None)` selects startup policy for Python function
annotations. Call it before importing modules containing decorated functions.
It replaces any prior configuration until the first successful decoration, which
freezes the policy even if that function is disabled. Subsequent `configure`
calls raise `RuntimeError`; collector shutdown does not reset the configuration.
This call does not load native code or alter collector lifecycle, category filters,
explicit `Region` contexts, or native instrumentation.

`profile(function=None, *, name=None, category=None,
modes=InstrumentationMode.ALL, domain=0, color=0, on_timing=None)` supports
`@profile`, `@profile(...)`, and `profile(function, ...)`. The requested modes are
capabilities: each function installs only `requested_modes & configured_modes`.
The default `ALL` follows the application's selection, whose default is zero.
An empty intersection returns the original function unchanged, with no wrapper
or native loading. Pass category strings to avoid constructing a native-backed
`Category` before the decorator runs. Mode masks and callback types are validated
at declaration; active-region options are validated only for enabled functions.

Enabled synchronous functions create one `Region` per call. `name=None` uses
the module and qualified function name; category strings register once when
decorating. Application code owns initialization and collection. Recursive and
concurrent calls use independent state. Place the decorator inside `classmethod`
or `staticmethod`. Coroutine, generator, and async-generator functions are
rejected when enabled; instrument synchronous work between suspension points.

An effective `TIMING` bit requires a callback. A function's `on_timing` overrides
the configured default; `None` inherits it. Decoration raises `ValueError` if
neither callback exists when timing is effective. Callbacks are not used when
`TIMING` is excluded by startup configuration or the function's requested modes.
`RECORD` alone needs no callback even though recording measures durations.

The callback receives `(label, elapsed_seconds)` after successful calls and
region cleanup. Elapsed time is `None` when runtime category filtering or the
clock prevents timing. Callback exceptions propagate. On a workload exception
the region closes and the same exception propagates; the callback is skipped,
while active `RECORD` still records the failed call. `NVTX` alone does not read a
local clock or create duration series. See [usage](usage.md#optional-function-instrumentation).

## Generate the full HTML reference

Python's standard-library `pydoc` includes public classes, method signatures,
properties, constants, and docstrings. With the desired package version installed:

```bash
mkdir -p build/api
cd build/api
python -m pydoc -w ovperf_collector ovperf_collector._timing ovperf_collector._binding
```

Open `build/api/ovperf_collector.html` relative to the directory where you started.
The two companion pages keep links to the re-exported timing and binding APIs
working; underscore-prefixed modules remain private. No documentation framework
is required. For a source checkout, install that
checkout first so the generated reference matches its code. `pydoc` imports the
package but does not call `init()` or start collection. The dynamic `SUPPORTED`
attribute is described below even if it is absent from generated HTML. See
[Python's pydoc documentation](https://docs.python.org/3/library/pydoc.html).

## Platform, versions, and status

| Name | Contract |
| --- | --- |
| `SUPPORTED` | Boolean checking the OS family (Linux or Windows), and on macOS also the architecture (arm64). It does not check the CPU architecture on Linux or Windows, or the OS version, load the native library or prove it is installed. Native macOS collection requires 15.0 or newer; the build and native loader enforce the minimum OS. Check initialization when your program needs recorded files. |
| `library_path()` | Resolve and return the native-library path. Unsupported platforms return an empty string; missing/broken libraries on a supported platform raise `ImportError`. `OVPC_LIBRARY` selects an explicit library, which is then the only one tried. |
| `native_source_dir()` | `pathlib.Path` of the folder holding the native library's build inputs, laid out as the source tree. The build inputs are exactly `c/src`, `c/include`, `third_party` (NVTX with its license), `tools/nvml_header.py` and `tools/nvml_header.json`; read only those. The folder may hold other files: an editable project's build outputs, among them the `nvml.h` that `tools/nvml_header.py` downloads into a build folder, or a `__pycache__` folder an installer adds under `tools`. A native wheel returns the copy it carries in `ovperf_collector/sdk/source`, which holds no `nvml.h`; an editable install returns the project folder its PEP 610 `direct_url.json` names. `None` when neither holds every part, for example on a platform without a native library. It loads no native code. |
| `get_version()` | Native `(major, minor, patch)` tuple. Python package version is `__version__`. Major/minor wrapper-native skew is rejected by the loader. |
| `get_last_error()` | Native thread-local diagnostic string, empty when none. Not an error channel for Python exceptions or missing optional dependencies. |

Native collection requires Linux, Windows or macOS 15.0 or newer on Apple silicon. Standalone Python timing helpers require no
native library. Unsupported snapshot queries return an empty metrics document
with `available=False`; some legacy operations, including exports, are no-ops.
A zero status on such a platform does not prove that a file was written.

Lifecycle and configuration calls return integer `API_*` statuses:

| Constant | Meaning |
| --- | --- |
| `API_SUCCESS` | Success (`0`); `OK` is a compatibility alias outside `__all__`. |
| `API_ERROR_ALREADY_RUNNING` | Initialization or collection already has an owner; the call still acquires a reference. |
| `API_ERROR_NOT_RUNNING` | Required initialization or collection state is absent. |
| `API_ERROR_INVALID_ARGUMENT` | Invalid argument; also returned by `export_parquet` when `pyarrow` cannot be imported. |
| `API_ERROR_IO` | Native I/O failure. |
| `API_ERROR_OUT_OF_MEMORY` | Allocation failure. |
| `API_ERROR_FULL` | Fixed-capacity resource exhausted. |
| `API_TIMEOUT` | Timeout status. |
| `API_ERROR` | Other failure. |

`export()` exposes the C JSON writer's **legacy negative** error codes, not the
positive `API_*` failures; success is still zero. Its failure path does not update `get_last_error()`, so retain the numeric result. `metric()` returns a slot or a
negative error, and scope/session handles use zero for failure. Python argument
validation, snapshot failures, and CSV/Parquet I/O can raise exceptions. Check
each call's return contract rather than treating every integer as a status.

## Initialization and recording

```python
init(component="ovperf_collector", sample_hz=10.0, gpu=True, gpm=False,
     per_core_freq=False, nvtx=None, max_samples=0, flush_path=None,
     flush_seconds=60, nvtx_counters=None, gpu_telemetry_hz=None,
     metrics=None, gpu_devices=None)
```

| Parameter | Purpose |
| --- | --- |
| `component` | Service/library name and default NVTX domain. |
| `sample_hz` | Default cadence for fast automatic metrics; explicit metric rates override it. |
| `gpu`, `gpm` | GPU collection and optional GPM backend gates. GPM is off by default. |
| `per_core_freq` | Legacy enable flag for per-core CPU frequency. |
| `nvtx` | `None`: detect `NSYS_PROFILING_SESSION_ID`; `True`/`False`: force the gate. |
| `max_samples` | Per-metric decimation threshold; `0` retains all. Storage grows in capacity blocks, so this is not an exact sample-count ceiling. An integer from 0 to 2**32 - 1 (an integral float is accepted); other values raise before initialization. |
| `flush_path`, `flush_seconds` | Optional full-run JSON flush destination and interval. A path is required: a `str`, `bytes` or `os.PathLike` of at most 511 bytes, without NUL. The interval is an integer from 0 to 2**64 - 1. Invalid values raise before initialization; if the flush cannot be set up after initialization, `init()` releases its reference and returns that status. |
| `nvtx_counters` | Mirror sampled metrics onto NVTX counter tracks. `None` reads `OVPC_NVTX_COUNTERS`, otherwise defaults off; the global NVTX gate also applies. |
| `gpu_telemetry_hz` | Legacy temperature/clock-event cadence, capped by `sample_hz`; `None` uses native defaults, `0` disables these unless explicit rules enable them. |
| `metrics` | Ordered mapping from patterns to enabled booleans or `{enabled, hz}` rules; rates alone do not enable a metric. See [selection](metric-selection.md). |
| `gpu_devices` | A nonempty sequence of full GPU UUIDs or `pci:` identifiers. `None` keeps the first owner's selection, or all NVML-accessible devices for a new owner. Requires `gpu=True`; conflicting explicit owners fail without acquiring a reference. See [multi-GPU collection](multi-gpu.md). |

On Linux, using ovperf-collector in a child created by direct fork while the
parent is collecting GPM metrics is unsupported and may hang during shutdown.
Launch a fresh process via fork+exec and initialize the collector in that process.
Python's `multiprocessing` forks by default on Linux before Python 3.14; use
`multiprocessing.get_context("spawn")` or `"forkserver"` for such children.
On macOS, a child created by direct fork from a process with several threads
can use the collector only if the parent used it before the fork; see
[macOS fork limitation](lifecycle-and-timing.md#macos-fork-limitation).

| Call | Result and ownership |
| --- | --- |
| `init(...)` | Prepare selected sources, without recording. First owner fixes configuration. Both success and already-running acquire a reference. |
| `shutdown()` | Release one initialization reference. Final release stops collection and frees history/registrations. |
| `start_collection()` | Acquire a collection reference. First start clears old samples, sessions, annotations, and observation cache; retains metadata, registration, and configuration. |
| `stop_collection()` | Release one collection reference. Final stop joins the sampler and retains results for export. |
| `is_initialized()` | Boolean: source resources are prepared. |
| `is_collecting()` | Boolean: collection is active. |
| `is_running()` | Compatibility spelling of `is_collecting()`. |
| `now()` | Seconds since initialization; zero while uninitialized. |

Balance each acquired start with stop and each acquired init with shutdown.
Read/export results before another first start or final shutdown. See
[lifecycle and timing](lifecycle-and-timing.md) for multiple owners and restarts.

## Observations and process information

| Call | Result |
| --- | --- |
| `available_metrics()` | List of automatic-metric definitions; no initialization needed. Custom registered metrics are not in this catalog. |
| `snapshot(*, mode="latest")` | Owned `snapshot.v1` dictionary. Requires initialization on native platforms. `latest` reads cache; `fresh` requests selected source reads. No recording side effects. |
| `hardware_info()` | Owned hardware/capability dictionary; callable before initialization. Availability depends on host, driver, and permissions. |
| `process_start_time()` | Process start as Unix epoch seconds, or `None`; reads Linux `/proc` or Windows `GetProcessTimes` without initialization. `None` on macOS, where the run document's `process_start` anchor carries it. |
| `read_cpu_seconds()` | Cumulative `{user, system, children_user, children_system}` CPU seconds on Linux and macOS, `{user, system}` on Windows, or `{}` on failure. Children are reaped children; callable without initialization. |
| `read_system_cpu()` | Whole-system `(total, idle)` cumulative ticks, or `None`. Linux idle includes iowait; Windows uses `GetSystemTimes` 100 ns ticks; macOS sums Mach per-processor scheduler ticks. No initialization needed. |

Snapshot timestamps are absolute monotonic seconds, while run timestamps are
relative to initialization. Returned Python dictionaries own their data and
survive native shutdown. Inspect observation availability and age, not just value.

On native platforms, check GPU discovery immediately after initialization when
your workload requires a device; periodic collection is not required:

```python
status = pc.init("gpu-workload", gpu=True, gpm=False,
                 metrics={"*": False, "gpu.process.memory_bytes": True})
# Joining an existing owner also takes a reference, released below.
if status not in (pc.API_SUCCESS, pc.API_ERROR_ALREADY_RUNNING):
    raise RuntimeError(f"Collector initialization failed: {status}")
try:
    hardware = pc.hardware_info()
    capability = hardware["capability"]
    if not hardware["gpus"]:
        raise RuntimeError(f"GPU discovery: {capability['gpu_discovery']}; "
                           f"{capability['gpu_discovery_error']}")
    point = pc.snapshot(mode="fresh")
finally:
    pc.shutdown()
```

The collector reports discovery facts; the application decides whether an empty,
partial, or failed inventory is acceptable. NVML initialization alone does not
prove device availability. See [GPU metrics](metrics.md#gpu) for per-PID
activity, query status, truncation, and memory availability.

## Application metrics

| Call or member | Contract |
| --- | --- |
| `metric(name, unit="", kind=METRIC_GAUGE)` | Register a metric while initialized; returns a slot or negative error. First registration determines kind. |
| `record(slot, value)` | Record one numeric sample while collecting; returns `None`. Resolve raw slots again after final shutdown/reinitialization. |
| `Counter(name, unit="", domain=None, kind=METRIC_GAUGE)` | Object wrapper around registration and recording. Construct while initialized. |
| `counter(name, unit="", domain=None, kind=METRIC_GAUGE)` | Factory returning `Counter`. |
| `Counter.set(value)` | Record the value and publish an NVTX counter point when enabled and collecting. |
| `Counter.add(delta=1.0)` | Set the last value plus delta; not an atomic multi-thread increment. |
| `Counter.last`, `Counter.slot`, `Counter.name` | Last value, resolved native slot, and metric name. An empty/invalid native slot reads as zero. |
| `METRIC_GAUGE` | Current value, with time-weighted mean in collector summaries. Default even for `Counter`. |
| `METRIC_COUNTER` | Cumulative total; the consumer computes deltas from observations. |
| `METRIC_DURATION` | An elapsed-duration sample, such as a scope or frame interval. |

Counter wrappers re-resolve after collector generations change. Construct/use
native-backed objects only while initialized; recreate named NVTX `Domain`
objects and associated handles after final shutdown.

## Scopes, sessions, and annotations

| Call or member | Contract |
| --- | --- |
| `Scope(name, domain=None, color=None, nvtx=True)` | Context manager recording `scope.<name>.duration_ms`. Construction is idle; context entry begins. |
| `scope(name, domain=None, color=None, nvtx=True)` | Factory returning `Scope`. |
| `Scope.end()` | End once; return recorded seconds or `None`. Repeated calls return the saved result. |
| `Scope.elapsed_seconds`, `Scope.name` | Last completed duration in seconds (or `None`) and scope name. |
| `scope_begin(name, domain=None, color=None, nvtx=True)` | Explicit begin; returns handle, zero on failure. |
| `scope_end(handle)` | End the matching scope; returns `None`. Pair on the same thread in stack order. |
| `scope_end_elapsed(handle)` | End and return recorded seconds, or `None` for an invalid/unavailable measurement. |
| `frame_tick(name="frame", domain=None, color=None, count=1)` | Record `rate.<name>.interval_ms`; first call sets a baseline. `count` splits the elapsed interval evenly among that many frames. |
| `Session(name)` | Context manager selecting a time window across recorded metrics. Construction is idle. |
| `session(name)` | Factory returning `Session`. |
| `Session.begin()`, `session_begin(name)` | Begin a window; return its ID, zero on failure. |
| `Session.end()`, `session_end(handle)` | Close the window; return `None`. Python `Session.end()` retains the ID. |
| `Session.id`, `Session.name` | Window ID and name. Never pass a failed ID as an export filter: zero selects the whole run. |
| `Session.summary()`, `Session.run()`, `Session.export(path)` | Convenience calls using the saved session ID; export is explicit. Before a successful begin they select nothing: `{}`, `{}`, and `-3` from export without writing a file, never the whole run. On a platform without a native library, export stays the no-op that returns success. |
| `annotate(name, text="")` | Record a timestamped annotation and, if enabled, an NVTX marker; returns status. |
| `set_metadata(key, value="")` | Set a run label; returns status. Up to 32 keys of 63 bytes and values of 255 bytes. Repeated keys replace their values. |

Scopes and sessions require collection. Metadata and annotations require
initialization; a new first start clears existing annotations. Session filtering
uses timestamps, not thread ownership. A scope crossing a session boundary is
not split. Sessions are intended for bounded phases (maximum 256 between
recording resets), while repeated scopes share a series. See the
[usage guide](usage.md#record-sessions-and-timed-scopes) for output examples.

## Regions, categories, and thread names

| Call or member | Contract |
| --- | --- |
| `InstrumentationMode` | `IntFlag` of requested operations: `TIMING`, `RECORD`, `NVTX`, and `ALL`. Recording also measures elapsed time. |
| `Category(name="default")` | Register once per library or subsystem; handles survive shutdown. Raises `ValueError` when the name cannot be registered. `Category.id` and `Category.name` identify it. `Category.enabled_modes` is the filter mask only; it does not imply active collection or capture. |
| `Region(name, *, category=None, modes=InstrumentationMode.ALL, domain=0, color=0)` | Reusable context manager with independent timing, recording, and NVTX. `name` is a string or a callable returning one. `end()` returns elapsed seconds or `None`; `elapsed_seconds` keeps the last result; `modes` reports the operations selected at begin, after filters and runtime checks. |
| `region(name, *, category=None, modes=InstrumentationMode.ALL, domain=0, color=0)` | Factory returning `Region`. |
| `set_category_filter(modes=InstrumentationMode.ALL, *, include=None, exclude=None)` | Replace the filters of the selected operations; returns the native API status. `include` and `exclude` take a string or a sequence of category prefixes. `None` includes all categories; an empty include list includes none. Prefixes match exact categories and dot-separated descendants; exclusion wins. Filters persist across collection restart and collector shutdown. Existing `Scope`/`Range` calls do not use these filters. |
| `set_thread_name(name)` | Name the calling OS thread; no initialization required. Linux retains complete UTF-8 characters within 15 bytes, macOS within 63; Windows retains the full name. Enabled NVTX also receives the full name. Returns an API status: empty names, embedded NULs, and invalid Unicode return `API_ERROR_INVALID_ARGUMENT`; unsupported platforms return `API_ERROR`. |

`Category`, `set_category_filter` and entering a `Region` need the native
library and raise `RuntimeError` on an unsupported platform. See
[filtered instrumentation](instrumentation.md),
[category filtering](category-filtering.md) and [thread names](thread-names.md)
for lifetime rules, filter syntax and platform behavior.

## NVTX timeline

These calls affect NVTX only; use `Counter`, `Scope`, `frame_tick`, or `annotate`
when collector exports should also contain the observation. Initialize before
creating domains/handles. Global gating is set by `init(nvtx=...)`.

| Call or member | Contract |
| --- | --- |
| `nvtx_enabled()` | Current NVTX gate; forcing it on does not attach a profiler. |
| `color(value)` | Named color, packed `0xAARRGGBB`, or `None` to packed color. Unknown names/`None` return zero (tool default). |
| `NAMED_COLORS` | Supported names: red, green, blue, yellow, orange, purple, cyan, magenta, teal, gray, black, white. |
| `Domain(name=None, color=None)` | Named NVTX domain; no name uses the component domain. |
| `domain(name, color=None)` | Factory returning `Domain`. |
| `Domain.id`, `Domain.color`, `Domain.name` | Native domain handle, default packed color, and name. Domain zero is the component domain. |
| `mark(message, payload=None, color=None)` | Marker in the component domain. `Domain.mark(...)` has the same arguments. |
| `range_push(message, payload=None, color=None)`, `range_pop()` | Stack ranges in the component domain. `Domain.range_push(...)` and `Domain.range_pop()` use that domain. Same thread, stack order. |
| `range_start(message, payload=None, color=None)`, `range_end(handle)` | Explicit handle ranges; may overlap and cross threads. Matching `Domain` methods use that domain. |
| `Range(message, payload=None, domain=None, color=None)` | Context manager for a handle range. Construction is idle; `start()` returns a handle, `end()` closes it. `message` stores its label. No duration series. |
| `Domain.range(message, payload=None, color=None)` | Factory returning `Range` in this domain. |
| `Domain.counter(name, unit="")` | Register a plotted counter; returns handle, zero when unavailable. |
| `Domain.counter_sample(counter, value)` | Publish a numeric NVTX point; zero counter is a no-op. Returns `None`. |

Payloads accept `None`, booleans, integers, or floats. Arbitrary strings are not
numeric payloads; use the event message. Domain and range handles are tied to
the current initialized lifetime. The package supplies NVTX instrumentation,
not a custom `nsys stats` report plugin.

## Summaries, files, and flushing

| Call | Result |
| --- | --- |
| `summary(session=0)` | Owned dictionary keyed by metric; includes sample counts, time-weighted means, extrema, percentiles, units, kinds, and `hz` for frame intervals. No counter delta is calculated. |
| `run(session=0)` | Owned full `ovperf_collector.run.v1` dictionary, including context and retained series. |
| `export(path, session=0)` | Write run JSON directly to the target; zero on success, legacy negative errors otherwise. `path` is a `str`, `bytes` or `os.PathLike`; a NUL in it raises `ValueError`. |
| `export_csv(path, session=0, *, include_context=False)` | Long CSV: `metric,unit,kind,t,value`. No run metadata unless `include_context=True`, which also writes `<path>.metadata.json` from the same owned run document. Zero on success; no run document (uninitialized/unknown session) returns `API_ERROR_NOT_RUNNING`; file errors raise. |
| `export_summary_csv(path, session=0, *, include_context=False)` | CSV: `metric,n,mean,min,max,p50,p95,p99,unit,kind`. JSON's `hz` field is omitted. `include_context=True` also writes the same run context to `<path>.metadata.json`. Empty summary returns `API_ERROR_NOT_RUNNING`; file errors raise. |
| `export_parquet(path, session=0)` | Compressed sample table plus run context in metadata, including clock anchors, sampling configuration and each series' `seen`/`stride`. Columns keep the same types in an empty run. Requires optional `pyarrow`; when it is not installed this returns `API_ERROR_INVALID_ARGUMENT` without setting the native diagnostic, and an installed `pyarrow` that fails to import raises its `ImportError`. No run document (uninitialized/unknown session) returns `API_ERROR_NOT_RUNNING`; other Python errors can raise. |
| `set_auto_flush(path, seconds)` | Configure periodic full-run JSON replacement; returns status. Zero seconds disables the interval; `None` clears the path. `path` is a `str`, `bytes` or `os.PathLike` of at most 511 bytes (`API_ERROR_INVALID_ARGUMENT` otherwise); a NUL in it, or an interval outside 0 to 2**64 - 1, raises. |
| `auto_flush_seconds()` | Configured interval; zero when disabled. |
| `flush_now()` | Write to the configured flush path now; returns status. Does not clear history. |

`session=0` selects all data; a nonzero ID selects a time window. Unknown nonzero
IDs return empty query dictionaries and fail JSON export without replacing the
file. Export before final shutdown. Periodic/manual flushes use a temporary file
and rename; normal exports do not provide that atomic replacement behavior.
See [output formats](usage.md#read-the-output) and [retention](design.md).

## Standalone timing and arithmetic

These Python objects neither load the native collector nor publish values.
They are caller-owned; use separate objects per thread or external locking.

| Type | Methods and values |
| --- | --- |
| `Timer()` | Idle construction. `start()` returns self; context entry starts it. `stop()` returns and freezes seconds. `running` and `elapsed_seconds` are properties. Idle/failed readings return `None`; a measured zero is valid. |
| `Statistics()` | `add(value)`, `reset()`, `snapshot(reset=False)`. Properties: `count`, `sum`, `min`, `max`, `last`, `mean`. Finite values, including zero/negative values, have equal weight. |
| `StatisticsSnapshot(count, sum, min, max, last)` | Immutable result of `Statistics.snapshot()`, with the same fields and a computed `mean` property. Empty mean/extrema/last are `None`. |
| `FrameRate()` | `add(elapsed_seconds, frames=1)`, `tick(frames=1)`, `tick_at(monotonic_seconds, frames=1)`, `from_durations(durations)`, `reset(keep_tick=False)`, `snapshot(reset=False)`. Properties: `frames`, `total_seconds`, `fps`. |
| `FrameRateSnapshot(frames, total_seconds)` | Immutable result of `FrameRate.snapshot()`, with those fields and computed `fps`. FPS is frames divided by summed seconds, or `None` when unavailable. |

The first valid tick returns `False` and establishes a baseline; later ticks
return `True` after recording an interval. Resetting snapshots preserve that
baseline. Invalid inputs or accumulator overflow raise before state changes.
These helpers do not synchronize GPU work, retain duration samples, calculate
percentiles, or implement a sliding window. See
[timing contracts](lifecycle-and-timing.md) for boundary cases.

## Native callback controls

Python exposes controls for the C callback system, but callback registration
itself uses the [native API](native-api.md#callbacks).

| Name | Contract |
| --- | --- |
| `set_metrics_enabled(enabled)` | Enable/disable callback delivery; returns status. Does not stop recording or sampling. |
| `metrics_enabled()` | Current callback-delivery gate. |
| `set_metrics_filter(prefix)` | Deliver only matching metric-name prefixes; `None` clears the filter. Does not change automatic-metric selection or exports. |
| `flush_log(timeout_ns=0)` | Status-returning compatibility flush; native log delivery is synchronous. |
| `LOG_NONE`, `LOG_ERROR`, `LOG_WARNING`, `LOG_INFO`, `LOG_VERBOSE` | Native logging levels for callback integration. |

Callbacks execute synchronously on the emitting thread. Keep them short and do
not call collector APIs from metric callbacks; see [OV integration](ov-conformance.md).
