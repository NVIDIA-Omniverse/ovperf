# Design

The collector keeps native resource collection, metric storage and export in one
C library. C++ and Python consumers share that state when they load the same
`libovperf_collector.so.0`. This lets a native library record application metrics
into the resource history owned by its host process.

```text
C++ application or library             Python application
ovperf_collector.hpp                   src/ovperf_collector/
             \                         /
              ovperf_collector.h — C ABI
                         |
              libovperf_collector.so.0
                         |
       /proc, sysfs, cgroups, NVML, NVTX3
```

The names here are the Linux ones. The library is `libovperf_collector.0.dylib`
on macOS and `ovperf_collector.dll` on Windows, and [platforms](platforms.md)
lists what each of them reads in place of `/proc`, sysfs and cgroups.

The C++ wrapper is header-only. Python loads the native library lazily through
`ctypes`; its standalone timing utilities use Python's monotonic clock and do
not load the native library. Timer, Statistics and FrameRate hold caller-owned
state separately from the process-wide collector.

## Loading and dependencies

The CMake targets use the platform dynamic-loader, thread and math libraries.
NVML is loaded at run time (`dlopen("libnvidia-ml.so.1")` on Linux); individual
entry points are resolved by name. Missing NVML or unsupported queries leave GPU observations
unavailable while supported host sources remain usable.

NVTX3 headers are vendored under `third_party/`. Building the collector does not
require the CUDA toolkit or Nsight Systems. Python has no mandatory runtime pip
dependencies; native wheels include the shared library. Parquet export uses
an optional Python dependency, documented in the [user guide](usage.md).

Python loads `OVPC_LIBRARY` when it is set, and nothing else: a library it
names that fails to load raises `ImportError`. Otherwise it takes a copy of the
shared library already loaded in the process (on Windows, the safe DLL search
for its name), then the package's own copy, and only then a copy the system
loader or discovery finds, so a stale build on `LD_LIBRARY_PATH` does not
replace the installed one. It loads with `RTLD_GLOBAL`. Using the same library
avoids separate native registries. An explicit override or independently
linked copies can defeat that sharing; inspect `library_path()` when diagnosing
integration.
On first native use the wrapper checks that the library has its own major and
minor version, and refuses any other.

## Initialization and collection

Initialization prepares selected sources and registrations without creating a
sampler. Initialization and collection have separate reference counts:

| Operation | Effect |
|---|---|
| First `init` | Prepare sources; retain the first caller's configuration |
| Additional `init` | Acquire a reference without changing configuration |
| First `start_collection` | Start one sampler and clear the previous recording |
| Additional `start_collection` | Acquire a collection reference without resetting data |
| Final `stop_collection` | Drain sampling, take selected final memory/tree readings, close open sessions and retain results |
| Final `shutdown` | Stop remaining collection and free native collector state |

For both initialization and start, success and `ALREADY_RUNNING` acquire a
reference that the caller must release. Export stopped results before the next
successful first start or final shutdown. A failed start preserves the previous
recording. See [lifecycle and timing](lifecycle-and-timing.md) for ownership,
restart, snapshot and thread rules.

A `latest` snapshot reads cached observations without source I/O. A `fresh`
snapshot acquires selected sources under the sampler's synchronization without
appending history, emitting callbacks/NVTX counters or triggering automatic
flush. Observations have individual availability, timestamps, age and freshness.
CPU rate queries use their own baseline, as do the macOS IOReport clocks and
GPU utilization, which are interval means. During collection, fresh GPM queries
return the sampler cache; init-only GPM queries never sleep to manufacture an
interval.

## Sampling and storage

The native catalog in `c/src/ovpc_metrics_list.h` defines 51 logical automatic
metrics, with 25 enabled by default. [Metric configuration](metric-selection.md)
lists the rates, override order and source gates. GPM is opt-in.

One native thread maintains independent metric deadlines. It reads sources
needed by due metrics and shares acquisitions within a poll. Disabling one
consumer does not remove the cost of a source still needed by another.
The loop waits on a condition variable with absolute monotonic deadlines;
stopping signals that wait. Missed periods are skipped after a stall. Driver
refresh rates and call latency can make observed cadence slower than requested.
Process-tree discovery and final boundary reads can add observations outside
periodic deadlines.

Metric names resolve to integer handles through a registry. Recording checks
the handle and appends timestamps and values under the registry mutex. Buffers
grow as needed. Handles include an initialization generation: final shutdown
invalidates them, while stop/start keeps registrations. The Counter wrappers
re-resolve their metric handle after reinitialization.

`max_samples=0` retains all samples, subject to available memory. A positive cap
causes per-series decimation: retained data continues to span the recording at
lower resolution. Exported `stride` and `seen` describe retention; `seen` is the
recording-wide number of accepted observations even in a session export.

## Statistics and windows

The run summary reports `n`, `mean`, `min`, `max`, `p50`, `p95`, `p99`, `unit`
and `kind`. `n` counts retained samples in the selected window. The mean uses
trapezoidal time weighting between selected sample timestamps, or the last
value when there is no positive time span. This algorithm also applies to
duration series; use Statistics for an equal-weight arithmetic mean.
Percentiles use nearest rank over retained samples.

On macOS the CPU clock series and the GPU's utilization and clock are means
over an interval, not readings at a timestamp. Their mean weighs each value by
the length of its interval instead; see
[Apple silicon clocks on macOS](platforms.md#apple-silicon-clocks-on-macos).

For a decimated whole-recording export, min, max and time-weighted mean use
accumulators updated on every accepted sample. Session summaries and percentiles
use retained data. A `rate.*` duration summary additionally has `hz` when its
summed retained intervals are positive: `n * 1000 / sum(interval_ms)`. With a
cap, this rate is based on retained intervals. Scope duration summaries do not
add a frame rate.

A scope records one elapsed-duration sample at scope end. A session is a named
time window over all recorded series; it does not create a duration series or
own a sampler. Session ID `0` selects the whole current recording. Recorded
windows may overlap; NVTX push/pop ranges still require owner-thread stack
order. A closed session drains automatic samples timestamped before its cutoff.

Session selection includes samples whose timestamps fall within its boundaries;
it does not clip a scope's duration to the window. A scope ending inside a
session can therefore include work begun before it. Frame-tick batches are
stamped at the completing tick and have the same boundary limitation. Complete
the timed work inside the intended session when measuring a phase.

## Export and clocks

`ovperf_collector.run.v1` is the recording document. It contains hardware and
capability data, metadata, sampling configuration, sessions, annotations, clock
anchors, summaries and timestamp/value series. The [metric reference](metrics.md)
describes names and units. JSON is native; Python also provides CSV and optional
Parquet exports.

`kind` records how to interpret a series: a gauge is a level, a counter is a
cumulative value, and a duration is elapsed time per sample. Counter resets and
deltas are the consumer's responsibility; the collector does not turn cumulative
values into incident counts. The first registration of a metric name fixes its
unit and kind.

Series and session timestamps use monotonic seconds relative to initialization.
Snapshots use absolute monotonic seconds. Clock anchors record realtime,
monotonic and monotonic-raw values for external trace alignment. The process/init
anchors survive recording restarts; a new recording replaces the prior `stop`
anchor. NVML field-value timestamps are separate epoch-microsecond companions.

Native JSON serializers follow a size/fill convention. Each call builds a new
document, so wrappers retry if it grows between sizing and writing. A live export
can include a poll in progress; atomic file publication does not freeze every
part of a changing run. Stop collection before a final whole-recording export.
Automatic flush runs on the sampler; explicit export and `flush_now` run on the
caller. Final shutdown frees data rather than returning an exportable recording.

## NVTX and callbacks

`nvtx=None` (native `-1`) enables the collector's NVTX gate when
`NSYS_PROFILING_SESSION_ID` is nonempty at initialization. `True` forces the gate
on and `False` forces it off. An enabled gate does not prove a profiler is
attached or supports NVTX counters; NVTX may still resolve to no-op entry points.

`nvtx_counters=True` mirrors automatic recorded values into NVTX counters in the
component domain. `None` reads `OVPC_NVTX_COUNTERS` (`1`, `true`, `yes`, `on`);
otherwise mirroring defaults off. It also requires the NVTX gate. Registration
is cached per series. Counter wrappers emit their own application values
independently of automatic mirroring while collection and NVTX are active.
A low-level `record()` call writes history without that wrapper's NVTX emission.

Scopes optionally push NVTX ranges; sessions push ranges when NVTX is enabled.
Raw marks and ranges require initialized NVTX domains but do not require
collection. They do not create resource history or exported scope samples.

The C ABI offers gauge, histogram, span and frame-counter callbacks. Delivery
is synchronous on the thread producing the value and occurs outside the registry
mutex. A slow callback still delays that thread, including the sampler.
Callbacks must stay short and must not call back into the collector. Callback
enablement and prefix filtering control delivery, not metric selection or
retained history. See [API conventions](ov-conformance.md).

## Source and platform limits

CPU process utilization divides process CPU seconds by elapsed time and the
initial effective core allowance: the tighter of affinity and a readable cgroup
quota. The host and cgroup ratios use different CPU accounting scopes. Ratios
are fractions rather than percentages, but the collector does not clamp them
to `[0, 1]`. Hardware metadata exposes the allowance and cgroup limits.

GPU metrics use every device NVML opens, up to the native device limit. They are
not filtered by `CUDA_VISIBLE_DEVICES`. Device names use `gpu.<nvml_index>`, with
UUID and actual PCI location retained in the device manifest. Per-PID memory merges compute and
graphics lists using the maximum for duplicate PIDs and includes unrelated
processes. [GPU telemetry](gpu-telemetry.md) documents source status and limits.
Generic utilization can switch from GPM to NVML after a runtime GPM failure;
use explicit `nvml_*` ratios when a history must retain NVML's definition.

Native resource collection supports Linux, Windows and macOS 15.0 or newer on Apple silicon; see [platforms](platforms.md) for source differences. Python timing utilities also work on
unsupported operating systems, where native collection reports unavailable.
Missing source data is not a zero observation; nullable hardware fields can
mean unsupported, unreadable or unlimited, depending on the field.

The flat `ovpc_config` layout is frozen; new options use `ovpc_config_t` entries.
The SONAME and `run.v1` schema do not imply unchanged lifecycle behavior between
pre-1.0 minor versions. Match the wrapper and native version.

## Measuring overhead

`bench/overhead.c` compares a fixed-work frame loop with collection stopped and
active. `bench/cost.c` measures individual operations. Both run on Linux and
macOS. On macOS frames are timed with `CLOCK_UPTIME_RAW`, because Darwin's
`CLOCK_MONOTONIC` counts whole microseconds, and `--all-metrics` replaces the
default selection with every catalog metric at 10 Hz as a stress profile.
These are measurement tools, not universal cost guarantees. Compare the selected sources and rates on
the target host, separate initialization/collection/export, and report observed
cadence and measurement noise. Callback, NVTX and driver work can all affect
application timing.

The host workload gate computes each ON/OFF change within its matched block
group, then uses the median of those changes. Each metric's noise floor is the
median absolute OFF/control change from the same groups. This preserves the
counterbalanced experiment when host speed drifts between groups; independent
arm medians are retained only as descriptive values. The JSON report identifies
this estimator as `median_of_paired_changes`. Median-frame and throughput
budgets remain 1%, the p95 budget remains 3%, and excessive control noise still
produces an inconclusive result rather than a pass.
