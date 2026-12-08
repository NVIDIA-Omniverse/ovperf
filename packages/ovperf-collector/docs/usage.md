# Usage guide

[Overview](../README.md) · [Python API](api.md) · [C and C++ API](native-api.md)

## Command line

After installation, run `ovperf-collector --help` to list commands.
`python -m ovperf_collector` accepts the same arguments. Each command writes
one result to stdout. Use `--json` after the command for machine-readable output.

| Example | Output |
| --- | --- |
| `ovperf-collector settings` | Current Linux CPU frequency governor by allowed CPU group, idle governor, and kernel clocksource. GPU discovery runs only when detailed settings are enabled. |
| `ovperf-collector settings --details --json` | The same settings plus the process's NUMA placement and effective IRQ CPUs by GPU PCI address. Unreadable settings are `null`. |
| `ovperf-collector metrics` | Logical metric names, units, and default sampling settings. The catalog describes what the collector supports across hosts. |
| `ovperf-collector snapshot --metric gpu.temperature_c --metric process.memory.rss_bytes --json` | A fresh point query for exactly these logical metrics, with the native snapshot's timestamps, units, selection, and availability. Process metrics describe the CLI process. |
| `ovperf-collector snapshot --interval 1 --metric cpu.system.utilization_ratio` | Two fresh reads one second apart. The second read reports utilization over that second. |

With no `--metric`, a snapshot uses the native defaults. Selecting only CPU,
process, or system metrics skips GPU discovery. Utilization ratios and NVIDIA
GPU Performance Monitoring (GPM) metrics are measured between two reads, so a
single read reports them as unavailable. Add `--interval SECONDS` to read them.
GPM-only metrics such as `gpu.sm_occupancy_ratio` also need `--gpm`, which
requires `--interval`. GPU process diagnostics share a memory
query. To request `gpu.process.complete_code`, also select
`--metric gpu.process.memory_bytes`. An explicitly requested metric disabled
by its source settings gives a usage error (exit 2). Availability of an enabled metric depends
on the host and source.
Text output marks unavailable or cached observations. Scripts can check each
JSON observation's `available` and `fresh` fields. To measure an application's
own process or collect a time series, use the Python or native API in that application.

## Optional function instrumentation

Configure Python annotations once during application startup, before importing
instrumented modules. Each decorator installs the intersection of its requested
modes and the configured modes. With the default `modes=0`, it returns the original
function, adding no per-call checks or wrappers. Import and decoration themselves
still have startup cost.

For example, an application can select modes with a CLI argument:

```python
import argparse
from collections import deque
import ovperf_collector as pc

Mode = pc.InstrumentationMode
parser = argparse.ArgumentParser()
parser.add_argument("--instrumentation", choices=["off", "timing", "nvtx", "both"], default="off")
args = parser.parse_args()
selected = {"off": 0, "timing": Mode.TIMING, "nvtx": Mode.NVTX,
            "both": Mode.TIMING | Mode.NVTX}[args.instrumentation]
durations = deque(maxlen=1024)
pc.configure(modes=selected, on_timing=lambda label, seconds: durations.append((label, seconds)))

# Import application modules containing decorated functions after configure().
```

Library functions declare their capabilities independently of the application's
startup choice:

```python
@pc.profile(category="myapp.physics", modes=Mode.NVTX)
def step(world):
    return world.step()

@pc.profile(category="myapp.compute", modes=Mode.TIMING | Mode.NVTX)
def compute_batch(values):
    return sum(values)
```

Under `--instrumentation timing`, `step` remains the original function and
`compute_batch` delivers timings to the configured callback. Under `nvtx`, both
emit ranges when the application's collector and profiler are ready. Under `off`,
both remain the original functions. An unqualified `@pc.profile` requests all
capabilities and follows the global selection.

The first decorated function freezes configuration, including when it selects
no effective modes. Later `configure` calls raise `RuntimeError` so import order
cannot silently mix startup policies. Restart to select another policy; shutdown
of the native collector does not reset Python configuration. Passing a category
string registers it only when the decorator installs instrumentation.

A function can override the default timing sink:

```python
local_durations = deque(maxlen=128)

@pc.profile(modes=Mode.TIMING | Mode.NVTX,
            on_timing=lambda label, seconds: local_durations.append((label, seconds)))
def simulate(values):
    return sum(values)
```

A callback is required only when `TIMING` is in the effective mode intersection.
Use the per-function callback when supplied, otherwise the configured default.
The callback runs after successful calls; runtime-filtered or unavailable timing
produces `None`. A workload exception propagates unchanged after region cleanup,
without calling the callback. Active `RECORD` still retains failed-call durations.
Callbacks run synchronously on the caller's thread and their cost is outside the
region. Keep them cheap and bound retained data in long-running applications.

`configure` only selects decorator behavior. The application still initializes
once for NVTX and starts collection for `RECORD`. Request and configure `RECORD`
explicitly to retain duration series; it needs no callback by itself. Local
`TIMING` needs no collector initialization. Existing runtime category filters
continue to apply to installed regions; they cannot activate a function that
was returned unchanged at startup.

Enabled calls use independent regions for recursion and threads. Coroutine and
generator functions are rejected when enabled; annotate synchronous work between
suspension points instead. Decorate inside `classmethod` or `staticmethod` so
`profile` receives the function. For the corresponding native build switch, see
[compile-out annotations](native-api.md#compile-out-annotations).

## Operation reference

| You need | Use | Result |
| --- | --- | --- |
| A duration, FPS, or arithmetic statistics | `Timer`, `FrameRate`, `Statistics` | Caller-owned values; no initialization or files |
| Current host or GPU observations | `init()` → `snapshot()` | An owned dictionary; no recording required |
| Samples over time | `init()` → `start_collection()` | History available to summaries and exports |
| A timed code block | `with scope("step")` during collection | `scope.step.duration_ms` samples; optional NVTX range |
| Separate warmup and measurement results | `with session("MEASURE")` | A time window you can export explicitly |
| A profiler-only span or value | `Domain.range()`, `Domain.counter()` | NVTX events; no collector series |

Native examples require a supported platform (`pc.SUPPORTED == True`): Linux,
Windows or macOS 15.0 or newer on Apple silicon. See the
[README](../README.md#get-started) for installation.

## Query a snapshot without recording

```python
import json
import ovperf_collector as pc

def check(status):
    if status != pc.API_SUCCESS:
        raise RuntimeError(f"Collector status {status}: {pc.get_last_error()}")

if not pc.SUPPORTED:
    raise RuntimeError("Native collection is not supported on this platform")
check(pc.init("service", gpu=False, metrics={
    "*": False,
    "process.memory.rss_bytes": True,
}))
try:
    point = pc.snapshot(mode="fresh")
    assert not pc.is_collecting()
    with open("snapshot.json", "w", encoding="utf-8") as output:
        json.dump(point, output, indent=2)
finally:
    pc.shutdown()
```

`fresh` requests selected source reads. `latest` reads the cache without source
I/O; values may be unavailable before a source has been read. A snapshot neither
appends samples nor emits recording callbacks or NVTX counters. Its dictionary
remains usable after shutdown.

Selected fields from `snapshot.json` look like this; values vary by host and time:

```json
{
  "schema": "ovperf_collector.snapshot.v1",
  "mode": "fresh",
  "metrics": {
    "process.memory.rss_bytes": {
      "value": 16252928,
      "unit": "B",
      "timestamp": 2081302.930250939,
      "age_seconds": 0.0000033299438655376434,
      "available": true,
      "fresh": true
    }
  }
}
```

Check each observation's `available`, `fresh`, and `age_seconds`. Snapshot
timestamps are absolute monotonic seconds. Interval-based GPM values can remain
cached even in a fresh query. `selection` reports the resolved enabled flags and
rates; [metric selection](metric-selection.md) explains the rules.

## Record sessions and timed scopes

Run the complete [phase example](../examples/06_benchmark_phases.py) from an
empty output directory. The following is its recording pattern:

```python
import time
import ovperf_collector as pc

def check(status):
    if status != pc.API_SUCCESS:
        raise RuntimeError(f"Collector status {status}: {pc.get_last_error()}")

if not pc.SUPPORTED:
    raise RuntimeError("Native collection is not supported on this platform")
check(pc.init("service", gpu=False, max_samples=0))
try:
    check(pc.start_collection())
    check(pc.set_metadata("workload", "example"))
    objects = pc.counter("scene.object_count", "count")

    with pc.session("warmup") as warmup:
        if not warmup.id:
            raise RuntimeError("Could not begin warmup session")
        time.sleep(0.02)

    with pc.session("MEASURE") as measured:
        if not measured.id:
            raise RuntimeError("Could not begin measurement session")
        check(pc.annotate("measurement_started"))
        pc.frame_tick("render")  # Establish the first interval boundary.
        for count in range(3):
            with pc.scope("step") as step:
                time.sleep(0.1)  # Replace with your service's work.
            objects.set(count + 1)
            pc.frame_tick("render")
        print(step.elapsed_seconds)

    check(pc.stop_collection())
    check(pc.export("run.json"))
    check(measured.export("measure.json"))
    check(pc.export_csv("measure.csv", measured.id))
    check(pc.export_summary_csv("summary.csv", measured.id))
finally:
    pc.shutdown()
```

```mermaid
flowchart TB
    init["init: prepare sources"] --> start["start_collection: new history"]
    start --> warmup["warmup session"] --> measure["MEASURE session"]
    measure --> stop["stop_collection: retain history"]
    stop --> whole["run.json: whole recording"]
    stop --> phase["measure.json: MEASURE window"]
    whole --> shutdown["shutdown: release resources"]
    phase --> shutdown
```

**A scope records a duration; a session selects a time window.** Repeated
`scope("step")` calls share one duration series. They do not create individual
files. A session does not create a file either: call `session.export(path)` or
`export(path, session.id)` to save its window.

Sessions include all recorded process metrics in the window, including other
threads. They may nest or overlap. Scope durations are inclusive wall time and
are timestamped when the scope ends; a scope crossing a session boundary is
not split into smaller durations. Pair scopes on the same thread in stack order.
Use `Range` for overlapping or cross-thread NVTX spans, which do not produce
duration series. End NVTX-backed sessions on their starting thread in stack order.

Check session IDs: `0` means the whole run, including when a session failed to
begin. Python keeps a session's ID after context exit. The C++ guard clears it
on `end()`; save its ID first, as shown in the [native guide](native-api.md).

## Read the output

The complete phase example explicitly writes these files in the current directory:

```text
snapshot.json   fresh observation taken before collection
run.json        warmup and measurement, raw samples and summaries
measure.json    samples and summaries within MEASURE
measure.csv     one row per retained sample within MEASURE
summary.csv     one row per metric within MEASURE
```

Run JSON uses `ovperf_collector.run.v1`. It contains `component`, `metadata`,
`hardware`, `sampling`, `sessions`, `annotations`, `anchors`, `summary`, and
`series`. Selected fields from a recording with three `step` scopes:

```json
{
  "schema": "ovperf_collector.run.v1",
  "component": "service",
  "metadata": {"workload": "example"},
  "series": [{
    "name": "scope.step.duration_ms",
    "unit": "ms",
    "kind": "duration",
    "t": [0.121, 0.222, 0.323],
    "v": [100.1, 100.2, 100.1],
    "seen": 3,
    "stride": 1
  }]
}
```

This is an illustrative excerpt, not the complete document. `t[i]` and `v[i]`
form one sample. Run timestamps are seconds since `init()`; session exports
keep that origin. A scoped export can include metadata for overlapping sessions.

`pc.summary(measured.id)` returns a dictionary keyed by metric name. Each entry
includes `n`, `mean`, `min`, `max`, `p50`, `p95`, `p99`, `unit`, and `kind`.
The mean uses time weighting between sample timestamps for every metric kind,
including durations; the macOS interval series are weighted by the length of
their intervals instead (see [platforms](platforms.md#apple-silicon-clocks-on-macos)).
`Statistics` provides a separate arithmetic mean.
Frame-interval summaries also expose `hz`; cumulative-counter deltas must be
computed by the consumer. See
[export semantics](design.md) before deriving KPIs from retained data.

| Export | Contents |
| --- | --- |
| `export(path, session=0)` | Full JSON context, summaries, and retained series |
| `export_csv(path, session=0)` | `metric,unit,kind,t,value`; no run metadata unless `include_context=True` |
| `export_summary_csv(path, session=0)` | `metric,n,mean,min,max,p50,p95,p99,unit,kind`; the JSON `hz` field is omitted |
| `export_parquet(path, session=0)` | Same sample columns as CSV; compressed, with run context in file metadata |

For Parquet, install the `parquet` extra (`ovperf-collector[parquet]`); this adds
`pyarrow`. Without it, `export_parquet()` returns `API_ERROR_INVALID_ARGUMENT`; an
installed `pyarrow` that cannot be imported raises its `ImportError` instead.
The other exports need no extra Python dependency.

## Calculate durations, statistics, and FPS

These helpers do not initialize native collection, record samples, or export
files. They also work on platforms without the native sampler:

```python
import time
import ovperf_collector as pc

with pc.Timer() as timer:
    time.sleep(0.01)
print(timer.elapsed_seconds)  # Seconds; None when unavailable.

durations = [0.010, 0.020, 0.030]
rate = pc.FrameRate.from_durations(durations)
assert rate.frames == 3
assert rate.fps == 50.0  # 3 / 0.060, not the average of instantaneous FPS.

stats = pc.Statistics()
for seconds in durations:
    stats.add(seconds)
print(stats.snapshot())  # count, sum, min, max, last; also a mean property.
```

For a live display, call `rate.tick()` at each frame boundary, then read
`rate.snapshot(reset=True)` at your display interval. The first tick only sets
the baseline; a resetting snapshot preserves that baseline for the next window.
This is a sequence of windows, not a sliding-window FPS calculation. Empty or
zero-duration windows return `fps=None`. `add(seconds, frames=N)` accepts a
measured batch; do not also count the same frames with `tick()`.

To record application frame intervals, call `pc.frame_tick("render")` during
collection. It writes `rate.render.interval_ms` and an NVTX marker when enabled.
For a batch, `count=N` divides the elapsed interval evenly among N frames; it
cannot recover individual frame timings. To export a computed FPS value, set
it explicitly on `pc.counter("render.fps", "Hz")` while collecting.

`Timer` and `Scope` measure host wall time. Synchronize asynchronous work yourself
if completion belongs inside the measurement. `Statistics` does not retain
samples or calculate percentiles; there is no built-in 1%-low FPS helper.

## Custom metrics and Nsight Systems

`Counter` is a **gauge by default**. Use a gauge for queue depth or object count;
use `kind=pc.METRIC_COUNTER` for a cumulative total. During collection,
`Counter.set(value)` writes the collector series and, when NVTX is enabled,
publishes a plotted NVTX counter. It does not require `nvtx_counters=True`.

```python
# Inside an initialized, active recording:
depth = pc.counter("queue.depth", "count")
depth.set(4)  # Recorded series and NVTX counter.

timeline = pc.domain("service.queue", color="green")
handle = timeline.counter("queue.capacity", "count")
timeline.counter_sample(handle, 64)  # NVTX only; absent from JSON.
with timeline.range("dispatch"):
    timeline.mark("ready", payload=4)  # NVTX only.
pc.annotate("batch_ready", "4 items")  # Run JSON and NVTX marker.
```

| Setting | Default | Effect |
| --- | --- | --- |
| `init(nvtx=None)` | Auto-detect `NSYS_PROFILING_SESSION_ID` | Enable NVTX when launched by Nsight Systems; `True`/`False` forces the gate |
| `scope(..., nvtx=True)` | On | Request an NVTX range as well as the duration series, subject to the global gate |
| `init(nvtx_counters=None)` | Read `OVPC_NVTX_COUNTERS`; otherwise off | Mirror automatic sampled metrics as NVTX counter tracks when enabled |

`nvtx_enabled()` reports the gate, not proof that a profiler is attached.
`scope(..., nvtx=False)` still records the duration. Collector JSON export does
not require Nsight Systems.

Run the [NVTX example](../examples/02_nvtx.py) from the package directory:

```bash
nsys profile --trace=nvtx --sample=none --cpuctxsw=none \
  -o capture python examples/02_nvtx.py
nsys stats --report nvtx_sum capture.nsys-rep
nsys-ui capture.nsys-rep
```

The UI shows NVTX spans, markers, and custom counter tracks. `nvtx_sum` is a
built-in range-summary report; this package does **not** install custom
`nsys stats` report scripts. Add `cuda` to `--trace` when the workload uses CUDA.
Profiler settings affect capture cost; do not assume a profiled run has the same
performance as an unprofiled run. See the
[Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html).

To capture only the example's measurement session:

```bash
nsys profile --trace=nvtx --sample=none --cpuctxsw=none \
  --capture-range=nvtx --nvtx-capture=MEASURE@service \
  --capture-range-end=stop -o measure python examples/06_benchmark_phases.py
```

The selector is `session-name@component`. Sessions use registered NVTX labels,
so this works with the default registered-string capture filter.

## Keep ownership and storage explicit

- `init()` prepares sources; it does not start sampling. The first initialization
  fixes configuration. `API_SUCCESS` and `API_ERROR_ALREADY_RUNNING` both acquire
  references; balance each with `shutdown()`.
- `start_collection()` separately acquires a recording reference. Balance both
  successful status values with `stop_collection()`. The first start clears
  previous recording data; the final stop retains it. Export before the next
  recording or final shutdown. The examples assume one owner in a fresh process.
- `max_samples=0`, the default, retains all samples, so memory use and each
  periodic flush grow for the whole recording. A positive per-series threshold
  progressively decimates history. Storage capacity rounds the threshold; it is
  not an exact sample-count ceiling, ring buffer, or limit on total process memory.
  `seen` and `stride` describe thinning. Session statistics and percentiles use
  retained samples; preserve raw data when later KPI recomputation needs it.
- `init(flush_path="run.json", flush_seconds=60)` enables periodic replacement of
  the full JSON file while collecting. `flush_now()` requests that write now.
  Flushes use a temporary file and rename; ordinary `export()` writes directly.
  Flushing does not clear history or append a lossless log.
- Check integer status results. Native error details come from `get_last_error()`;
  Python validation and file errors can raise exceptions. On unsupported
  platforms some exports are no-ops, so check `SUPPORTED` before requiring files.

### Long recordings

For a recording that runs for hours, bound each series and keep a crash-safe
copy on disk:

```python
check(pc.init("service", max_samples=100_000, flush_path="run.json", flush_seconds=300))
```

With a threshold, the whole-run minimum, maximum and time-weighted mean still
use every sample, because they accumulate as samples arrive. Percentiles,
session statistics and the exported series use the retained, thinned samples,
so short spikes late in a long run can be missing from them. Keep the default
`max_samples=0` when you need every sample, and expect memory use and the
flush file to grow with the run.

For shared-library ownership, callback integration, and exact numerical behavior,
continue with [lifecycle and timing](lifecycle-and-timing.md),
[OV integration](ov-conformance.md), and the [API reference](api.md).
