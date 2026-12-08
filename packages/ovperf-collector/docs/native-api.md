# Native C and C++ API

Collector 0.5 provides a process-wide C core and C++17 wrappers over the same
state. Initialization prepares sources; collection starts only when explicitly
requested. See the [usage guide](usage.md) for workflows and
[lifecycle and timing](lifecycle-and-timing.md) for restart and query semantics.

## Compile-out annotations

Starting with 0.4.8, the `OVPC_ENABLE_INSTRUMENTATION` consumer compiler definition
defaults to `1`, preserving 0.4.7 macro behavior. Set it to `0` before including
the headers to erase region/function macros and their arguments even at `-O0`.
For C++ categories used only by macros, use `OVPC_CATEGORY` so their registration
also disappears:

```cpp
#include <ovperf_collector/regions.hpp>

void step()
{
    OVPC_CATEGORY(category, "myapp.physics");
    OVPC_FUNCTION(category, OVPC_INSTRUMENT_NVTX);
    // Perform work.
}
```

`OVPC_REGION(category, modes, label)` also compiles out. C callers can disable
`OVPC_REGION_BEGIN`, `OVPC_FUNCTION_BEGIN`, and `OVPC_REGION_END`; category/mode/label
arguments are not evaluated and no state variable is declared. Use those macros
only as statements when they can be compiled out. Explicit C registration,
`ovpc::Category`, `ovpc::Region`, timers, and lifecycle calls remain unchanged;
the switch does not remove direct API calls or code outside the macros.

Consumers can choose a target using their own CMake option:

```cmake
option(MY_APP_PROFILE "Compile profiling annotations" OFF)
find_package(ovperf_collector CONFIG REQUIRED)
if(MY_APP_PROFILE)
    target_link_libraries(my_app PRIVATE ovperf_collector::ovperf_collector)
else()
    target_link_libraries(my_app PRIVATE ovperf_collector::instrumentation_disabled)
endif()
```

The disabled target supplies headers, C++17, and the `0` definition with no core
link dependency. It is available in source-installed and wheel SDKs. SDK package
discovery still requires a complete matching SDK, including its runtime files;
this is not a separately distributed headers-only SDK. A disabled macro-only
executable does not need the collector at execution time. Rebuild to change this
selection. An enabled build can use category filters dynamically but keeps their
call/check overhead.

The explicit classes and ABI have identical definitions in enabled and disabled
translation units. Different functions can therefore use different policies.
Consumer inline/template functions containing macros must use a consistent
definition across every translation unit defining that function to satisfy the
C++ one-definition rule. Apply the switch consistently to a consumer target when
it uses such headers. Do not combine the disabled target with another target
that defines `OVPC_ENABLE_INSTRUMENTATION=1`.

## API reference

| Need | C | C++ | Reference |
| --- | --- | --- | --- |
| Prepare sources or record a run | `ovpc_initialize`, `ovpc_start_collection` | `init`, `start_collection` | [Lifecycle](#lifecycle) |
| Select automatic metrics and rates | `ovpc_config_t`, entry helpers | `Config`, `MetricRule` | [Configuration](#configuration) |
| Read selected resources on demand | `ovpc_snapshot_capture` | `Snapshot`, `snapshot` | [Snapshots](#snapshots) |
| Record application values | `ovpc_metric_typed`, `ovpc_record` | `Counter`, `metric`, `record` | [Metrics](#application-metrics) |
| Time an operation or declare cadence | `ovpc_scope_begin`, `ovpc_frame_tick` | `Scope`, `frame_tick` | [Scopes and frames](#scopes-and-frame-cadence) |
| Export one phase or the whole run | `ovpc_session_begin`, JSON functions | `Session`, JSON functions | [Sessions and output](#sessions-and-output) |
| Label a run | `ovpc_annotate`, `ovpc_set_metadata` | `annotate`, `set_metadata` | [Annotations and metadata](#annotations-and-metadata) |
| Read CPU counters at measurement edges | `ovpc_read_cpu_seconds`, `ovpc_read_system_cpu` | `read_system_cpu`; C API for process CPU | [CPU readings](#direct-cpu-readings) |
| Add profiler markers, ranges or counters | `ovpc_nvtx_*`, payload helpers | `Domain`, `Range`, NVTX helpers | [NVTX](#nvtx) |
| Bridge logs and metric events | Callback registration functions | Use the C API | [Callbacks](#callbacks) |
| Measure time, statistics or FPS without collection | `ovpc_timer_*`, `ovpc_statistics_*`, `ovpc_frame_rate_*` | `Timer`, `Statistics`, `FrameRate` | [Timing utilities](#standalone-timing-utilities) |

## Build and headers

The native implementation supports Linux, Windows and macOS 15.0 or newer on Apple silicon and uses C11; the C++ interface needs
C++17. NVML loads dynamically, and vendored NVTX headers avoid a CUDA toolkit
build dependency. C++ and C callers still link the native library, including
when using only its timing utilities. The
[CMake configuration](../CMakeLists.txt) defines these targets:

| Consumer | Target with `add_subdirectory` | Target from an installed package |
| --- | --- | --- |
| C, shared library | `ovperf_collector::core` | `ovperf_collector::ovpc_core` |
| C, static library | `ovpc_core_static` | `ovperf_collector::ovpc_core_static` |
| C++ wrapper and shared core | `ovperf_collector::ovperf_collector` | `ovperf_collector::ovperf_collector` |

For an existing C++ application target, with the package source checked out at
`vendor/ovperf-collector`:

```cmake
set(OVPC_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(OVPC_BUILD_BENCH OFF CACHE BOOL "" FORCE)
add_subdirectory(vendor/ovperf-collector)
target_link_libraries(myapp PRIVATE ovperf_collector::ovperf_collector)
```

An installed package uses `find_package(ovperf_collector 0.5 CONFIG REQUIRED)`
and the target above. Its package config resolves `Threads::Threads` itself on
Linux and macOS, so no preceding `find_package(Threads)` is needed.
Set `CMAKE_PREFIX_PATH` to the installation prefix if needed. The targets carry
the native `dl`, threads and math linkage.

| Include | Contents |
| --- | --- |
| [`<ovperf_collector/ovperf_collector.h>`](../c/include/ovperf_collector/ovperf_collector.h) | Public C types, lifecycle, observations, recording, output, NVTX and callbacks |
| [`<ovperf_collector/ovperf_collector_config.h>`](../c/include/ovperf_collector/ovperf_collector_config.h) | Inline configuration-entry constructors |
| [`<ovperf_collector/ovperf_timing.h>`](../c/include/ovperf_collector/ovperf_timing.h) | Caller-owned C timing utilities |
| [`<ovperf_collector/ovperf_collector.hpp>`](../cpp/include/ovperf_collector/ovperf_collector.hpp) | C++ wrappers in namespace `ovpc`; also includes timing utilities |
| [`<ovperf_collector/timing.hpp>`](../cpp/include/ovperf_collector/timing.hpp) | C++ timing utilities alone |

## Return values and ownership

| Return type | Contract |
| --- | --- |
| `ovpc_result_t` | Inspect `.status`, an `ovpc_api_status_t`. `OVPC_API_SUCCESS` is zero. Initialization and start also accept `OVPC_API_ERROR_ALREADY_RUNNING` as an acquired reference. |
| Integer status from a C++ wrapper | Lifecycle, annotation and metadata wrappers return the C `.status` value, using the same `OVPC_API_*` constants. They do not throw for a native status failure. |
| Legacy `ovpc_status` | `OVPC_OK` is zero; `OVPC_ERR_ALREADY_RUNNING`, `OVPC_ERR_NOT_RUNNING`, `OVPC_ERR_INVALID`, `OVPC_ERR_IO`, `OVPC_ERR_NOMEM`, `OVPC_ERR_FULL` are negative. Metric registration and file export use this family. |
| Handle | Check the documented sentinel: negative for metric slots; zero for scope/session/NVTX range or counter failure. Domain zero is valid and means the component domain. |
| `double` | Timing and unavailable snapshot values can be NaN. `ovpc_last` instead returns zero for an empty or invalid slot. |

`ovpc_api_status_t` also defines `OVPC_API_ERROR`, `OVPC_API_TIMEOUT`,
`OVPC_API_ERROR_NOT_RUNNING`, `OVPC_API_ERROR_INVALID_ARGUMENT`,
`OVPC_API_ERROR_IO`, `OVPC_API_ERROR_OUT_OF_MEMORY` and `OVPC_API_ERROR_FULL`.
Compare the named status from the relevant family; positive status values are
not interchangeable with the legacy negative codes.

| Signature | Result and lifetime |
| --- | --- |
| `ovpc_string_t ovpc_get_last_error(void)` | Borrowed thread-local diagnostic; copy it before a later failure overwrites it. `{NULL, 0}` means no detail. Some low-level operations return a failure without updating this string, so status remains authoritative. |
| `void ovpc_get_version(uint32_t* major, uint32_t* minor, uint32_t* patch)` | Writes the library version; each output may be null. Header constants are `OVPC_VERSION_MAJOR`, `OVPC_VERSION_MINOR`, `OVPC_VERSION_PATCH`. |
| `const char* ovpc_version(void)` | Borrowed static version string; never free it. C++ `std::string version()` returns a copy. |

`ovpc_string_t` is a non-owning UTF-8 `{const char* ptr, size_t length}` view.
Input views need not end in NUL; returned views do. Plain `const char*` inputs
use NUL-terminated strings. Configuration strings/rules need to remain valid
until initialization returns. Registered metric names/units and metadata are
copied. Snapshot storage and callback-event storage have separate lifetimes,
described below.

## Lifecycle

| C signature | Behavior |
| --- | --- |
| `ovpc_result_t ovpc_initialize(const ovpc_config_t* cfg)` | Acquire initialization ownership; null or empty configuration uses defaults. Prepares sources and registrations without starting a sampler. |
| `ovpc_result_t ovpc_initialize_struct(const ovpc_config* cfg)` | Same lifecycle using the flat compatibility configuration; null uses defaults. |
| `ovpc_result_t ovpc_start_collection(void)` | Acquire collection ownership. The first start creates the sampler and begins a new recording. Requires initialization. |
| `ovpc_result_t ovpc_stop_collection(void)` | Release one collection reference. The final stop drains and joins the sampler; recorded data remains exportable. |
| `ovpc_result_t ovpc_shutdown(void)` | Release one initialization reference. The final shutdown stops remaining collection and releases registrations and recording data. |
| `int ovpc_is_initialized(void)` | Nonzero while initialization is held. |
| `int ovpc_is_collecting(void)` | Nonzero while collection is active. |
| `int ovpc_is_running(void)` | Compatibility alias for collecting, not initialization. |
| `double ovpc_now(void)` | Monotonic seconds relative to initialization; zero when uninitialized. Stop/start preserves this clock origin. |

Both `SUCCESS` and `ALREADY_RUNNING` acquire a reference for initialize/start.
Balance each accepted initialization with shutdown and each accepted start
with stop, releasing collection ownership first. The first initializer's
configuration wins; another initializer does not reconfigure the process.
Stop/shutdown without the corresponding outstanding reference returns
`OVPC_API_ERROR_NOT_RUNNING`.

A new first start clears samples, sessions, annotations and the observation
cache. It retains metric registrations, metadata and selection. Export the old
recording before restarting. Initialization is required for registration,
metadata, annotations and exports; active collection is additionally required
for recording, scopes, frame ticks and session begin. Lifecycle calls from
collector callbacks are rejected without consuming references.

The C++ equivalents are `int init(const Config& cfg = Config{})`,
`int init(const std::string& component)`, `int shutdown()`,
`int start_collection()`, `int stop_collection()`, `bool is_initialized()`,
`bool is_collecting()`, `bool is_running()` and `double now()`.
There is no C++ RAII owner for initialization or collection; callers balance
these operations themselves.

## Configuration

[`ovpc_config_t`](../c/include/ovperf_collector/ovperf_collector.h) contains
`entries` and `entry_count`. Each `ovpc_config_entry_t` has a key-type tag,
typed key union and corresponding value union. Unknown/malformed keys and
unmatched metric selectors are errors. The `_COUNT` enum values are sentinels,
not configuration keys.

| Key | Value type | Default and meaning |
| --- | --- | --- |
| `OVPC_CONFIG_COMPONENT` | string | `"ovperf_collector"`; also names domain zero. |
| `OVPC_CONFIG_SAMPLE_HZ` | double | `10.0`; compatibility default for fast metrics, including cgroup CPU. Slower catalog defaults are capped by it; explicit metric rates may exceed it. Supply a finite rate in `(0, 1000]`. |
| `OVPC_CONFIG_COLLECT_GPU` | bool | `true`; master gate for GPU acquisition. |
| `OVPC_CONFIG_COLLECT_GPM` | bool | `false`; allow GPM where supported, with NVML fallback for compatible metrics. |
| `OVPC_CONFIG_PER_CORE_FREQ` | bool | `false`; seed per-core frequency enablement. |
| `OVPC_CONFIG_NVTX_MODE` | int64 | `-1` detects the profiler, `0` disables the NVTX gate, `1` enables it. |
| `OVPC_CONFIG_TARGET_PID` | int64 | `0` observes the caller. Linux: a positive PID (at most `INT_MAX`) of a visible process makes it the subject instead, for example a container's init process watched from the host. See "Target process" below. Joining a running collector with a different subject fails, and no target (or `0`) means the caller; shutdown restores the default. Other platforms reject nonzero. |
| `OVPC_CONFIG_NVTX_COUNTERS` | bool | Off unless enabled by `OVPC_NVTX_COUNTERS=1`; an explicit key overrides the environment. Plots sampled series when NVTX is enabled. |
| `OVPC_CONFIG_MAX_SAMPLES` | uint64 | `0` retains all samples; otherwise a per-metric decimation threshold. Capacity grows from 256 by doubling, so this is not an exact retained-count limit. The implementation stores a `uint32_t`; a larger value is an invalid entry. |
| `OVPC_CONFIG_GPU_TELEMETRY_HZ` | double | Omitted: catalog clock/thermal defaults. Explicit finite nonnegative values seed rates capped by `sample_hz`; zero seeds disabled metrics. Later rules can override these fields. |
| `OVPC_CONFIG_METRIC_ENABLE` | string | Enable matching logical automatic metrics; repeatable. |
| `OVPC_CONFIG_METRIC_DISABLE` | string | Disable matching logical automatic metrics; repeatable. |
| `OVPC_CONFIG_METRIC_RULE` | blob | One `ovpc_metric_rule_t`; repeatable. Blob size must equal `sizeof(ovpc_metric_rule_t)`. |
| `OVPC_CONFIG_AUTO_FLUSH_PATH` | string | No path by default; copied destination for whole-run flushes and `ovpc_flush_now()`. At most 511 bytes without NUL; a longer path is an invalid entry. |
| `OVPC_CONFIG_AUTO_FLUSH_SECONDS` | uint64 | `0` disables periodic flush. Initialization schedules flushes only when both a nonempty path and nonzero interval are supplied; a path alone is kept for `ovpc_flush_now()`. |

### Target process

With `OVPC_CONFIG_TARGET_PID` set, everything that describes "this process"
describes the target instead:

- process and process-tree sources read `/proc/<pid>` and its descendants;
- cgroup CPU and the hardware record's `container` block come from the
  target's own cgroup, never from the host root (v1 or v2);
- `effective_cores`, `affinity_cores` and the CPU allowance source use the
  target's affinity mask and quota;
- the run JSON `pid` and the `process_start` anchor are the target's;
- GPU per-process attribution (`gpu.<index>.process.pid<PID>.*`) matches the
  target's PID only, not its descendants.

The target's start time, allowance and cgroup are recorded when it is set.
Once the target has exited, or its PID names a different process, the
hardware record keeps those recorded values instead of describing whatever
holds the PID.

`ovpc_metric_rule_t` contains `selector`, `fields`, `enabled` and `hz`.
Set `fields` to `OVPC_METRIC_RULE_ENABLED`, `OVPC_METRIC_RULE_HZ`, or their
bitwise OR. A rate must be finite and in `(0, 1000]`; a rate-only rule never
enables a metric. Rules follow catalog/compatibility defaults in entry order,
with the last match winning for each supplied field. Only `*` is a wildcard.
The GPU/GPM source gates apply after rules. See
[metric selection](metric-selection.md) for logical names, defaults and rates.
For compatibility, nonpositive or NaN `sample_hz` falls back to 10 Hz;
values above 1000 Hz are rejected. Use selection rules to disable metrics.

The [entry-helper header](../c/include/ovperf_collector/ovperf_collector_config.h)
provides these inline functions, all returning an `ovpc_config_entry_t` value:

| Constructor signature | Use |
| --- | --- |
| `ovpc_config_entry_bool(ovpc_config_bool_t key, bool value)` | Boolean key. |
| `ovpc_config_entry_int64(ovpc_config_int64_t key, int64_t value)` | Signed key. |
| `ovpc_config_entry_uint64(ovpc_config_uint64_t key, uint64_t value)` | Unsigned key. |
| `ovpc_config_entry_double(ovpc_config_double_t key, double value)` | Rate key. |
| `ovpc_config_entry_string(ovpc_config_string_t key, ovpc_string_t value)` | String view; no ownership transfer. |
| `ovpc_config_entry_metric_rule(const ovpc_metric_rule_t* rule)` | Rule and selector remain caller-owned through initialization. |
| `ovpc_config_entry_component(ovpc_string_t name)` | Component shorthand. |
| `ovpc_config_entry_sample_hz(double hz)` | Compatibility sampling-rate shorthand. |
| `ovpc_config_entry_max_samples(uint64_t samples)` | Retention shorthand. |
| `ovpc_config_entry_gpu_telemetry_hz(double hz)` | Clock/thermal-rate shorthand. |
| `ovpc_config_entry_gpu_device(ovpc_string_t device)` | Repeatable full UUID or qualified `pci:` selector; the string remains caller-owned through initialization. Requires GPU collection. |
| `ovpc_config_entry_metric(ovpc_string_t selector, bool enabled)` | Enable/disable selector shorthand. |

For example, this configuration selects only process RSS:

```c
#include <ovperf_collector/ovperf_collector_config.h>

ovpc_result_t initialize_rss(void)
{
    const char rss[] = "process.memory.rss_bytes";
    ovpc_config_entry_t entries[] = {
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, false),
        ovpc_config_entry_metric((ovpc_string_t){"*", 1}, false),
        ovpc_config_entry_metric((ovpc_string_t){rss, sizeof rss - 1}, true),
    };
    const ovpc_config_t config = {entries, sizeof entries / sizeof entries[0]};
    return ovpc_initialize(&config);
}
```

Check the returned status and balance an acquired reference with
`ovpc_shutdown()`. Use a fresh snapshot for an on-demand reading, or explicitly
start collection for history.

For the flat compatibility shape, call
`ovpc_result_t ovpc_config_init(ovpc_config* cfg, uint32_t struct_size)` with
`sizeof *cfg` before setting fields. It records the caller's prefix size;
`ovpc_config ovpc_config_default(void)` returns defaults by value. The frozen
flat fields are `struct_size`, `component`, `sample_hz`, `collect_gpu`,
`collect_gpm`, `per_core_freq`, `nvtx`, `max_samples` and `nvtx_counters`.
The last field uses `-1` for the environment default, `0` for off and `1` for on.
New options use typed keys.

C++ `Config` exposes the same user-facing fields, with owned strings and no
`struct_size`, plus `std::optional<double> gpu_telemetry_hz` and
`std::vector<MetricRule> metrics`, and
`std::optional<std::vector<std::string>> gpu_devices`. An omitted GPU selection
keeps all NVML-accessible devices for a new owner; an explicit nonempty selection
uses full UUIDs or qualified `pci:` identifiers. Conflicting explicit nested
selections fail without acquiring a reference. See [multi-GPU collection](multi-gpu.md).
`MetricRule` has owned `std::string name`,
`std::optional<bool> enabled = true` and `std::optional<double> hz`:
`{"gpu.*", false}` changes enablement, `{"gpu.*", true, 2.0}` changes both,
and `MetricRule::at_hz(const std::string& name, double hz)` changes rate only.
Use the C API for automatic-flush configuration.

## Snapshots

Snapshots contain selected automatic observations, including physical
device/core/PID names and selected diagnostic companions. They do not include
application metrics registered with `ovpc_metric`. Capture requires
initialization and is refused inside callbacks.

| C signature | Return and ownership |
| --- | --- |
| `ovpc_result_t ovpc_snapshot_capture(ovpc_snapshot_mode_t mode, ovpc_snapshot_t** out)` | On success, writes a newly owned immutable snapshot. On failure, clears `*out` when provided. Modes are `OVPC_SNAPSHOT_LATEST` and `OVPC_SNAPSHOT_FRESH`. |
| `size_t ovpc_snapshot_count(const ovpc_snapshot_t* snapshot)` | Observation count; zero for null. |
| `const ovpc_observation_t* ovpc_snapshot_at(const ovpc_snapshot_t* snapshot, size_t index)` | Borrowed observation; null for null snapshot or out-of-range index. |
| `double ovpc_snapshot_time(const ovpc_snapshot_t* snapshot)` | Absolute monotonic capture seconds; NaN for null. |
| `const char* ovpc_snapshot_json(const ovpc_snapshot_t* snapshot)` | Borrowed NUL-terminated JSON; null for null snapshot. |
| `void ovpc_snapshot_destroy(ovpc_snapshot_t* snapshot)` | Frees the snapshot and all borrowed observations, names, units and JSON. Null is accepted. |

`ovpc_observation_t` exposes `name`, `unit`, `value`, `timestamp`, `age_seconds`,
`valid` and `fresh`. Test `valid` before consuming a value; unavailable values
are NaN, not zero. Snapshot/observation timestamps are absolute
`CLOCK_MONOTONIC` seconds (`CLOCK_UPTIME_RAW` on macOS, the `ovpc_monotonic_seconds()`
clock), unlike run timestamps relative to initialization.
The snapshot owns its storage and remains usable after collector shutdown.

`LATEST` does no source I/O. `FRESH` acquires selected observations without
appending history or emitting callbacks/NVTX. Sources are acquired sequentially;
interval-based or unsupported diagnostics can remain cached with `fresh == 0`.
The first fresh CPU-rate query can be unavailable. During collection, GPM uses
the sampler's cache; idle queries do not sleep to manufacture a GPM interval.

C++ `Snapshot(SnapshotMode mode = SnapshotMode::latest)` is a movable,
noncopyable RAII owner; `Snapshot snapshot(SnapshotMode mode = SnapshotMode::latest)`
returns one. Modes are `latest` and
`fresh`. It provides `size_t size() const`, `double timestamp() const`,
`const ovpc_observation_t& at(size_t index) const` and
`std::string json() const`. Construction throws `std::runtime_error` on capture
failure, and `at` throws `std::out_of_range`. `json` returns a copy; references
from `at` remain borrowed until the owning snapshot is destroyed or replaced.

## Application metrics

| C signature | Behavior |
| --- | --- |
| `size_t ovpc_metric_catalog_json(char* out, size_t capacity)` | Discover logical automatic metrics before initialization. Returns JSON using the [buffer convention](#sessions-and-output). |
| `int32_t ovpc_metric(const char* name, const char* unit)` | Register/resolve a gauge; returns a slot or negative `ovpc_status`. |
| `int32_t ovpc_metric_typed(const char* name, const char* unit, ovpc_metric_kind_t kind)` | Register/resolve a typed metric. The first registration of a name fixes its unit and kind. |
| `void ovpc_record(int32_t slot, double value)` | Append at `ovpc_now()` while collecting. Invalid/stale slots and nonfinite values are ignored. |
| `void ovpc_record_at(int32_t slot, double value, double t)` | Append using initialization-relative seconds. Supply finite timestamps in chronological order for meaningful interval statistics. |
| `double ovpc_last(int32_t slot)` | Last value; zero for an empty, invalid or unavailable slot. |
| `uint32_t ovpc_generation(void)` | Handle-generation token; changes when final shutdown invalidates registrations. Stop/start retains handles. |

Kinds are `OVPC_METRIC_GAUGE` (instantaneous value), `OVPC_METRIC_COUNTER`
(cumulative value to consume as a delta) and `OVPC_METRIC_DURATION` (elapsed
time per sample). The collector does not infer kind from a metric name.
Names must be nonempty and fit the native limit of 159 bytes; units are copied
into 15 bytes plus NUL. Explicit metrics are outside automatic metric selection.

C++ `Counter` defaults to `MetricKind::Gauge`, despite its name. Constructors
accept `(const char* name, const char* unit = "", MetricKind kind = MetricKind::Gauge)`,
the equivalent `std::string` pair, or `(const Domain& domain, const char* name,
const char* unit = "", MetricKind kind = MetricKind::Gauge)`. Enum values are
`MetricKind::Gauge`, `Counter` and `Duration`.

| C++ member or helper | Behavior |
| --- | --- |
| `void Counter::set(double value)` | Record a value and, when enabled and collecting, sample its NVTX counter. |
| `void Counter::add(double delta = 1.0)` | Read last value and record last plus delta. This compound operation is not an atomic increment. |
| `double Counter::last()` | Return last value under the C rules. |
| `const std::string& Counter::name() const` | Borrow the wrapper's owned name. |
| `int32_t Counter::slot()` | Resolve again if the native generation changed; check negative failures. |
| `int32_t metric(const char* name, const char* unit = "", MetricKind kind = MetricKind::Gauge)` | Register without a wrapper. |
| `void record(int32_t slot, double value)` | Forward to `ovpc_record`; it does not add the wrapper's NVTX-counter behavior. |

Construct and use `Counter` while initialized; reuse it across collection
stop/start and later initialized lifetimes. The C++ counter synchronizes its
registration cache, so threads may call `set()`, `last()` and `slot()` on the
same object. A slot lookup that failed with `OVPC_ERR_NOT_RUNNING` is retried
when initialized. Other failures stay cached until the generation changes.
Recording and NVTX sampling are separate calls, not a lifecycle transaction;
coordinate final shutdown/reinitialization with instrumentation callers.
`add()` remains a read followed by a write, not an atomic multi-thread increment.
Object assignment, movement and destruction still require ordinary C++ lifetime
synchronization with users of that object.

## Scopes and frame cadence

| C signature | Behavior |
| --- | --- |
| `uint64_t ovpc_scope_begin(uint32_t domain, const char* name, uint32_t color, int nvtx)` | Begin a recorded wall-clock span. Returns zero when inactive, invalid or unable to register. |
| `void ovpc_scope_end(uint64_t scope)` | End on the originating thread in last-in-first-out order. |
| `double ovpc_scope_end_elapsed(uint64_t scope)` | Same end operation, returning the exact recorded seconds; NaN for an invalid token or a scope outside its recording. |
| `void ovpc_frame_tick(uint32_t domain, const char* name, uint32_t color)` | Declare one frame boundary; records `rate.<name>.interval_ms` from the second tick onward. Null/empty name uses `frame`. |
| `void ovpc_frame_tick_n(uint32_t domain, const char* name, uint32_t color, uint32_t count)` | Split elapsed time evenly among a batch of frames. Zero means one frame; the maximum batch is 4096. |

A scope records `scope.<name>.duration_ms` and optionally pushes an NVTX range.
Its result is a duration sample, not a session ID or a resource-window export.
Scope names must leave room for this prefix/suffix; scopes nest up to 64 deep
per thread. End them before stopping collection to obtain a recorded duration.
Neither scopes nor timers synchronize GPU work automatically.

Frame cadence tracks up to 32 distinct names until final shutdown; stop/start
preserves the registrations. A frame label may
contain up to 142 bytes, excluding its terminating NUL, for its
`rate.<name>.interval_ms` series to fit in the metric registry. Longer labels
still reach NVTX and the counter callback in full, but do not create a rate
series. Frame labels must remain NUL-terminated and valid until the tick
call returns; callbacks borrow them only for the duration of the callback.

C++ `Scope` accepts `(const char* name, uint32_t color = 0, bool nvtx = true)`,
the `std::string` form, or `(const Domain&, const char* name, uint32_t color = 0,
bool nvtx = true)`. It is noncopyable and nonmovable; destruction calls `end()`.
`double end()` is idempotent at wrapper level; `double elapsed_seconds() const`
returns NaN until ended, then the recorded seconds.

The explicit C++ helpers are `uint64_t scope_begin(const char* name,
uint32_t color = 0, bool nvtx = true)` and its leading-`Domain` overload,
`void scope_end(uint64_t handle)` and `double scope_end_elapsed(uint64_t handle)`.
Cadence helpers are `void frame_tick(const char* name = "frame",
uint32_t color = 0)` and `void frame_ticks(const char* name, uint32_t count,
uint32_t color = 0)`, both also accepting a leading `const Domain&`.
Frame cadence is shared by name; use distinct names for distinct streams.

## Sessions and output

| C signature | Behavior |
| --- | --- |
| `uint64_t ovpc_session_begin(const char* name)` | Open a measurement window while collecting; zero on failure. Null/empty name uses `session`. Up to 256 sessions are retained per recording. |
| `void ovpc_session_end(uint64_t session)` | Close the window and drain earlier in-flight sampling. Repeated end preserves the original cutoff. |
| `size_t ovpc_hardware_info_json(char* buf, size_t cap)` | Hardware/capability identity; callable before initialization. May perform hardware reads. |
| `size_t ovpc_summary_json(char* buf, size_t cap, uint64_t session)` | Summary over the selected window; zero when uninitialized or the nonzero session ID is unknown. |
| `size_t ovpc_run_json(char* buf, size_t cap, uint64_t session)` | Run document with hardware, metadata, series and summary; same invalid-session behavior. |
| `int ovpc_export_json(const char* path, uint64_t session)` | Write the run document to a file; `OVPC_OK` or negative `ovpc_status`. Writes directly to the path and replaces existing contents. |
| `ovpc_result_t ovpc_set_auto_flush(const char* path, uint64_t seconds)` | Set periodic whole-run export; initialization required. Nonzero seconds requires a path; zero disables the schedule. A path longer than 511 bytes returns `OVPC_API_ERROR_INVALID_ARGUMENT` and changes nothing. |
| `uint64_t ovpc_auto_flush_seconds(void)` | Configured interval; zero when disabled or uninitialized. |
| `ovpc_result_t ovpc_flush_now(void)` | Synchronously write the whole run to the configured flush path. Requires initialization and a configured path. |

Session zero always selects the whole run. A session selects resource samples
within a time window; a scope records the elapsed time of an operation. Session
windows may nest or overlap, but their NVTX push/pop ranges must end on their
originating thread in stack order. For arbitrary overlap or cross-thread
profiler spans, use NVTX start/end ranges.

JSON buffer functions return the required byte count excluding NUL. First call
with `(NULL, 0)`, then provide at least `required + 1` bytes. The document can
grow between calls: if the fill call returns `needed >= capacity`, resize and
retry. The caller owns the buffer. A zero-length result is not a JSON document.
Close a session or stop collection before final export; export before shutdown
or a new first start invalidates the recording.

Periodic flush runs only during collection. `flush_now` can also export an
initialized, idle collector. Flush writes use a unique temporary beside the
destination followed by rename, preserving the old complete file on failure.
Concurrent flushes publish complete documents with the last rename winning.
Direct exports preserve normal file permissions and link handling. Their writes
and flush publication are serialized within the loaded library so concurrent
SDK writers cannot interleave file contents. This also makes other outputs wait
behind a slow direct write. Synchronous callers capture their document and
release collector state before any output wait or file I/O. Periodic flush
tries publication once; if another output owns it, the temporary is removed
and the retained recording is eligible for the next scheduled flush. Thus a
blocked direct export does not make the sampler, shutdown or `fork()` wait for
that export. A forked child starts with independent output ownership; output
to the same file from separate processes requires application coordination.
Output ownership is global to the loaded library, including different paths:
a blocked direct export can keep postponing periodic publication indefinitely.
Windows explicit flush retries access-denied and sharing-violation replacements with
at most 100 ms of retry delays; persistent failures still return an I/O error
from `flush_now`. Periodic flush makes one replacement attempt without retry
sleeps, then retains data for the next scheduled interval. The retry budget does
not bound the OS call itself. Periodic flush remains best-effort; use `flush_now`
when a caller needs an explicit result.
Direct export is not crash-atomic: readers may see
an incomplete document and an I/O failure may leave partial contents. Use flush
when preserving the previous complete document is required.
Flush retains all in-memory data; use `max_samples` for retention limits.
Decimation reduces series/percentile resolution; a bounded session summary
uses the retained samples inside its window.

| C++ signature | Return/behavior |
| --- | --- |
| `std::string hardware_info()` | Owned JSON string; callable before init. |
| `std::string summary(uint64_t session = 0)` | Owned summary JSON; empty on unavailable output. |
| `std::string run_json(uint64_t session = 0)` | Owned run JSON; empty on unavailable output. |
| `int export_json(const std::string& path, uint64_t session = 0)` | C legacy export status, not `OVPC_API_*`. |
| `uint64_t session_begin(const char* name)` | Forward to native begin. |
| `void session_end(uint64_t id)` | Forward to native end. |

`hardware_info()`, `summary()` and `run_json()` retry with a buffer that grows
with the document, which a live recording keeps extending between calls, and
throw `ovpc::DocumentSizeError`, which derives from `std::runtime_error`, if it
still outgrows the buffer after eight attempts. An empty string means no document is available, never a document
that could not be copied.

C++ `Session(const char* name)` and `Session(const std::string& name)` are
noncopyable, nonmovable guards. Destruction calls `void end()`. Accessors are
`uint64_t id() const`, `std::string summary() const`,
`std::string run_json() const` and `int export_json(const std::string& path) const`.
While active, these export methods use its session ID. **`end()` clears the
guard's ID to zero**, so later calls through the guard select the whole run.
Save the ID before ending to export a closed window:

```cpp
#include <ovperf_collector/ovperf_collector.hpp>

// Called while the collector is initialized and collecting.
int export_phase(void (*work)())
{
    ovpc::Session phase{"compute"};
    const auto id = phase.id();
    if (!id) return OVPC_ERR_INVALID;
    {
        ovpc::Scope step{"step"};
        work();
    }
    phase.end();
    return ovpc::export_json("compute.json", id);
}
```

Check the export status. The caller still owns its collection/initialization
references. There are no C++ wrapper functions for automatic flushing; call
the C API directly.

## Annotations and metadata

| C signature | Behavior |
| --- | --- |
| `ovpc_result_t ovpc_annotate(const char* name, const char* text)` | Record an instant and emit an NVTX marker when enabled. Requires a nonempty name; null text means empty. Up to 4096 annotations per recording. |
| `ovpc_result_t ovpc_set_metadata(const char* key, const char* value)` | Copy a run label, replacing a prior value for the key. Requires a nonempty key; null value means empty. Up to 32 keys; keys/values truncate to 63/255 bytes. |

Both require initialization. A new recording clears annotations; metadata
survives stop/start and is released on final shutdown.
C++ provides `int annotate(const char* name, const char* text = "")` and
`int set_metadata(const char* key, const char* value)`, plus equivalent
`const std::string&` overloads. Their returned integers are `OVPC_API_*` statuses.

## Direct CPU readings

| C signature | Behavior |
| --- | --- |
| `ovpc_result_t ovpc_read_cpu_seconds(double* user, double* system, double* children_user, double* children_system)` | Read cumulative process CPU seconds and CPU consumed by reaped children from the kernel. Windows child outputs are NaN because reaped-child accounting is unavailable; macOS reports reaped children through `getrusage`. Any output may be null. |
| `ovpc_result_t ovpc_read_system_cpu(uint64_t* total, uint64_t* idle)` | Read cumulative system ticks. Linux idle includes iowait; Windows uses `GetSystemTimes` 100 ns ticks without an iowait component; macOS sums Mach per-processor scheduler ticks, also without iowait. Both outputs are required and remain unchanged on failure. |

These calls work without initialization and independently of metric selection.
Read at both measurement edges and subtract; for system busy ratio use
`1 - delta_idle / delta_total` when `delta_total > 0`.
C++ `read_system_cpu()` returns
`std::optional<std::pair<std::uint64_t, std::uint64_t>>` in `(total, idle)` order,
or `std::nullopt` on failure. Use the C function for process CPU seconds.

## NVTX

NVTX calls annotate the profiler timeline; direct markers, ranges and counters
do not create collector JSON series. Each initialization resets the 32 domain
slots, with the configured component in slot zero. Re-resolve named domains and
register counters for each initialization; names are stored in 63 bytes. Backend
domain handles are cached by name until process exit, so in-flight emissions do
not access destroyed domains or block shutdown. This retains one small cache
entry per distinct backend domain name, with no bridge-owned counter history.
Counter IDs are NVTX's full-width IDs; repeated registration calls reach NVTX
without bridge deduplication. Profiler-owned allocations follow the backend's
domain lifetime. The bridge does not validate stale or wrong-domain raw IDs.
Coordinate raw instrumentation with lifecycle changes and balance ranges before
final shutdown; unfinished ranges are not automatically closed. After `fork()`,
raw NVTX calls retain the parent's enabled state and domain slots until child
initialization recreates its backend domains. Fork support for those inherited
handles still depends on the attached profiler.
`OVPC_CONFIG_NVTX_MODE` controls the gate:
`-1` detects `NSYS_PROFILING_SESSION_ID`, `0` disables it, `1` enables it.
Enabling the gate does not itself attach a profiler.

| C signature | Behavior |
| --- | --- |
| `uint32_t ovpc_nvtx_domain(const char* name)` | Resolve a named domain. Repeated names share a handle; null/empty name or exhausted domain capacity returns zero. |
| `int ovpc_nvtx_enabled(void)` | Report the configured NVTX gate. |
| `uint32_t ovpc_color(const char* name)` | Map a color name to `0xAARRGGBB`; unknown/null returns zero, leaving color to the tool. |
| `ovpc_payload ovpc_payload_none(void)` | Payload tagged `OVPC_PAYLOAD_NONE`. |
| `ovpc_payload ovpc_payload_i64(int64_t v)` | Payload tagged `OVPC_PAYLOAD_I64`. |
| `ovpc_payload ovpc_payload_u64(uint64_t v)` | Payload tagged `OVPC_PAYLOAD_U64`. |
| `ovpc_payload ovpc_payload_f64(double v)` | Payload tagged `OVPC_PAYLOAD_F64`. |
| `void ovpc_nvtx_mark(uint32_t domain, const char* message, ovpc_payload payload, uint32_t color)` | Point marker. |
| `void ovpc_nvtx_range_push(uint32_t domain, const char* message, ovpc_payload payload, uint32_t color)` | Begin a same-thread stack range. |
| `void ovpc_nvtx_range_pop(uint32_t domain)` | End the most recent range on that domain/thread. |
| `uint64_t ovpc_nvtx_range_start(uint32_t domain, const char* message, ovpc_payload payload, uint32_t color)` | Begin an overlapping or cross-thread range; zero when unavailable. |
| `void ovpc_nvtx_range_end(uint32_t domain, uint64_t range)` | End using the same domain and returned ID. Zero is a no-op. |
| `uint64_t ovpc_nvtx_counter(uint32_t domain, const char* name, const char* unit)` | Register a plotted numeric track; zero when disabled/unavailable. |
| `void ovpc_nvtx_counter_sample(uint32_t domain, uint64_t counter, double value)` | Sample the track; zero counter is a no-op. |

Payloads are returned by value; `ovpc_payload` contains a type tag and
`i64`/`u64`/`f64` value union. Colors accept red, green, blue, yellow, orange,
purple, cyan, magenta, teal, gray/grey, black and white, or a packed numeric
color at the event call site. All emission functions are inert when the gate
is off.

C++ `Domain()` selects domain zero. Named constructors accept
`(const char* name, uint32_t color = 0)`, `(const char* name, const char* color)`
or `(const std::string& name, uint32_t color = 0)`. It stores a native handle,
not ownership of the collector. `uint32_t id() const` and
`uint32_t color() const` inspect it. A zero event color uses the domain default.

| C++ domain member | Return/behavior |
| --- | --- |
| `void mark(const char* message, ovpc_payload p = ovpc_payload_none(), uint32_t color = 0) const` | Marker. |
| `void range_push(const char* message, ovpc_payload p = ovpc_payload_none(), uint32_t color = 0) const` | Stack-range begin. |
| `void range_pop() const` | Stack-range end. |
| `uint64_t range_start(const char* message, ovpc_payload p = ovpc_payload_none(), uint32_t color = 0) const` | Overlapping-range begin. |
| `void range_end(uint64_t range) const` | Overlapping-range end. |
| `uint64_t counter(const char* name, const char* unit = "") const` | Register a profiler track. |
| `void counter_sample(uint64_t counter, double value) const` | Sample that track. |

Namespace-level `mark`, `range_push`, `range_pop`, `range_start` and `range_end`
have the same parameters/returns and use domain zero. Other helpers are
`bool nvtx_enabled()`, `uint32_t color(const char* name)` and
`ovpc_payload payload()` with overloads for `std::int64_t`, `std::uint64_t`
and `double`.

`Range(const char* message, ovpc_payload p = ovpc_payload_none(), uint32_t color = 0)`
and the leading-`const Domain&` overload wrap start/end ranges. `Range` is
noncopyable and move-constructible, without move assignment. Its destructor
and idempotent `void end()` close the range. A moved range can be closed on
another thread; it does not record a duration metric or open a session.

## Callbacks

Use these C entry points from C or C++; no observability SDK is required.
Callbacks run synchronously on the producing thread, including the sampler
thread. Keep them short and do not call back into the collector. Event pointers,
strings and label arrays are borrowed for the call; copy anything retained.
Keep caller-owned `user_data` valid until event producers have finished.
Replacing/disabling a callback does not join an invocation already in flight.

| C signature | Behavior |
| --- | --- |
| `ovpc_result_t ovpc_set_log_callback(ovpc_log_severity_t threshold, ovpc_log_callback_t callback, void* user_data)` | Set the callback and minimum severity. Null callback disables it. This release emits no log events, so a registered callback receives nothing. A call's failure comes back through its return value and `ovpc_get_last_error()`; an automatic flush's failure is not reported, so call `ovpc_flush_now()` for a flush status. |
| `ovpc_result_t ovpc_flush_log(uint64_t timeout_ns)` | Immediate success: log delivery has no queued work; timeout is unused. |
| `ovpc_result_t ovpc_set_counter_callback(ovpc_counter_callback_t cb, void* ud)` | Receive frame-tick deltas, including batched counts. Null disables delivery. |
| `ovpc_result_t ovpc_set_gauge_callback(ovpc_gauge_callback_t cb, void* ud)` | Receive recorded values, including automatic and explicit metrics. Null disables delivery. |
| `ovpc_result_t ovpc_set_histogram_callback(ovpc_histogram_callback_t cb, void* ud)` | Receive completed scope durations in milliseconds. Null disables delivery. |
| `ovpc_result_t ovpc_set_span_callback(ovpc_span_callback_t cb, void* ud)` | Receive completed scopes with begin/end timestamps. Null disables delivery. |
| `ovpc_result_t ovpc_set_metrics_enabled(int enabled)` | Gate metric-callback emission only. Does not stop sampling or history recording. |
| `int ovpc_metrics_enabled(void)` | Inspect that emission gate. |
| `ovpc_result_t ovpc_set_metrics_filter(const char* prefix)` | Copy a metric-callback name prefix filter; null/empty clears it. Does not change automatic metric selection. |

Each callback typedef is `void (*)(const <event_type>* event, void* user_data)`:

| Callback / event type | Event fields |
| --- | --- |
| `ovpc_log_callback_t` / `ovpc_log_event_t` | `severity`, `message`, `channel`, `timestamp`. Severities: `OVPC_LOG_VERBOSE`, `OVPC_LOG_INFO`, `OVPC_LOG_WARNING`, `OVPC_LOG_ERROR`, `OVPC_LOG_NONE` (disabled threshold). |
| `ovpc_counter_callback_t` / `ovpc_counter_event_t` | `name`, `delta`, `labels`, `label_count`, `timestamp`. |
| `ovpc_gauge_callback_t` / `ovpc_gauge_event_t` | `name`, `value`, `labels`, `label_count`, `timestamp`. |
| `ovpc_histogram_callback_t` / `ovpc_histogram_event_t` | `name`, `sample`, `labels`, `label_count`, `timestamp`. |
| `ovpc_span_callback_t` / `ovpc_span_event_t` | `name`, `span_id`, `start_ts`, `end_ts`, `labels`, `label_count`. |

Event names and log strings use `ovpc_string_t`; `ovpc_label_t` is a pair of
string views named `key` and `value`. Metric events currently contain no labels.
Event timestamps use the recording's initialization-relative clock. The
callback registry is process-wide; installing a callback replaces the prior
one of that type. Registrations, metric filter and emission gate survive
shutdown. Stop event producers and clear callbacks before releasing their
`user_data`.

## Standalone timing utilities

These [C helpers](../c/include/ovperf_collector/ovperf_timing.h) and
[C++ wrappers](../cpp/include/ovperf_collector/timing.hpp) need no collector
initialization, sampler, metric registration, allocation or NVTX. They read
the monotonic clock and maintain fixed-size caller-owned state. They do not
record or export collector metrics. Each object belongs to one thread unless
the caller synchronizes access.

### C utilities

Zero-initialize `ovpc_timer_t`, `ovpc_statistics_t` and `ovpc_frame_rate_t`
before use. Inspect their snapshot fields but change state only through the
functions. Positive operation returns mean success; errors use negative
`ovpc_status`, with a special zero return for the first frame tick.

| Signature | Behavior |
| --- | --- |
| `double ovpc_monotonic_seconds(void)` | Absolute `CLOCK_MONOTONIC` seconds; NaN on clock failure. macOS uses `CLOCK_UPTIME_RAW`, which like Linux and Python's `time.monotonic()` excludes sleep. |
| `int ovpc_timer_start(ovpc_timer_t* timer)` | Start an idle/stopped timer; `1` on success. An already-running timer is invalid. |
| `double ovpc_timer_stop(ovpc_timer_t* timer)` | Freeze elapsed seconds; repeated stops return the same result. NaN for invalid/idle/failed-clock state. |
| `double ovpc_timer_elapsed_seconds(const ovpc_timer_t* timer)` | Running checkpoint or frozen elapsed seconds; NaN when unavailable. |
| `void ovpc_statistics_reset(ovpc_statistics_t* stats)` | Clear the accumulator. |
| `int ovpc_statistics_add(ovpc_statistics_t* stats, double value)` | Accept a finite sample, including zero/negative values; `1` on success. |
| `double ovpc_statistics_mean(const ovpc_statistics_t* stats)` | Arithmetic mean; NaN if empty. Fields `count`, `sum`, `min`, `max`, `last` expose the aggregate; extrema/last are unavailable when count is zero. |
| `void ovpc_frame_rate_reset(ovpc_frame_rate_t* rate, int keep_tick)` | Clear frame/time totals; nonzero `keep_tick` preserves the previous tick boundary. |
| `int ovpc_frame_rate_add(ovpc_frame_rate_t* rate, double elapsed_seconds, uint64_t frames)` | Add finite nonnegative seconds and positive frames; `1` on success. Does not alter the tick anchor. |
| `int ovpc_frame_rate_tick(ovpc_frame_rate_t* rate, uint64_t frames)` | Tick using the monotonic clock; first valid tick returns zero and establishes an anchor. Later accepted intervals return `1`. |
| `int ovpc_frame_rate_tick_at(ovpc_frame_rate_t* rate, double monotonic_seconds, uint64_t frames)` | Same operation using a supplied finite, nonnegative timestamp of the clock `ovpc_monotonic_seconds()` reads. Backward timestamps are invalid; equal timestamps are valid. |
| `double ovpc_frame_rate_fps(const ovpc_frame_rate_t* rate)` | `frames / total_seconds`; NaN for empty/zero-duration/nonfinite quotient. |

Rejected timing/statistics/frame-rate updates leave state unchanged. A failed
or backward clock at timer stop leaves the timer running. Zero duration is
valid and counted; unavailable FPS remains distinct from zero. Do not count
the same frame through both `add` and `tick`. Statistics use equal sample
weights, unlike the collector's time-weighted gauge mean.

### C++ utilities

The wrappers initialize their own state. `Timer` starts idle; start it
explicitly. These are value objects, not guards that start timing on
construction or publish on destruction.

| Class | Public members |
| --- | --- |
| `Timer` | `bool start()`, `double stop()`, `double elapsed_seconds() const`, `bool running() const`. Seconds can be NaN under the C timer rules. |
| `Statistics` | `bool add(double value)`, `void reset()`, `uint64_t count() const`, `double sum() const`, `std::optional<double> min() const`, `max() const`, `last() const`, `mean() const`, `StatisticsSnapshot snapshot(bool clear = false)`. |
| `StatisticsSnapshot` | Value fields `count`, `sum`, optional `min`, `max`, `last`; `std::optional<double> mean() const`. |
| `FrameRate` | `bool add(double elapsed_seconds, uint64_t frames = 1)`, `bool tick(uint64_t frames = 1)`, `bool tick_at(double monotonic_seconds, uint64_t frames = 1)`, `void reset(bool keep_tick = false)`, `uint64_t frames() const`, `double total_seconds() const`, `std::optional<double> fps() const`, `FrameRateSnapshot snapshot(bool clear = false)`. |
| `FrameRateSnapshot` | Value fields `frames`, `total_seconds`; `std::optional<double> fps() const`. |

`FrameRate::tick`/`tick_at` return false both when priming and on invalid input;
use the C API if these cases must be distinguished. Optional statistics/FPS
results are empty when unavailable. `Statistics::snapshot(true)` returns the
current aggregate and clears it. `FrameRate::snapshot(true)` clears aggregate
totals while retaining the tick boundary, producing successive whole-frame
windows without dropping the next interval. It is not a sliding window.
