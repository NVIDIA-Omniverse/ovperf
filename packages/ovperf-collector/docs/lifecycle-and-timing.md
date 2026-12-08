# Initialization, point queries and frame timing

The collector separates preparing sources from recording them. A HUD can use
only the timing utility; a service can query selected resources on demand; a
benchmark can explicitly start a time series. All use the same package.

## Three usage patterns

| Need | Calls | Sampler / retained history |
| --- | --- | --- |
| FPS display | `FrameRate` or `Timer` | None; no native library load in Python |
| Selected resource query | `init`, `snapshot`, `shutdown` | None |
| Recording | `init`, `start_collection`, scopes/counters/queries, `stop_collection`, export, `shutdown` | One sampler; exports retained until shutdown or next start |

```python
import ovperf_collector as pc

# HUD: no init, GPU polling, or time-series collection.
rate = pc.FrameRate()
def on_frame_presented():
    rate.tick()
def refresh_hud():
    window = rate.snapshot(reset=True)
    show_fps(window.fps)  # None until an interval has been observed
```

The first tick establishes the clock baseline. Subsequent ticks count completed
intervals. Resetting the display window keeps that baseline, so the next frame's
interval is retained. This is an explicit reset window, not a sliding average.
Each utility object belongs to one thread; a caller sharing
it across threads must supply synchronization. Separate objects share no state.

For a benchmark, supply its chosen measured durations rather than including
logging, image capture or bookkeeping in frame cadence:

```python
rate = pc.FrameRate()
for _ in range(frame_count):
    with pc.Timer() as timer:
        render_step()
        wait_for_gpu()  # Only if GPU completion belongs in the measured span.
    rate.add(timer.elapsed_seconds)
fps = rate.fps
```

FPS is `frame count / summed seconds`: 10 ms and 30 ms frames produce 50 FPS.
It is not the average of their individual FPS values. `add(seconds, frames=N)`
supports batched frame counts. Empty or zero-duration windows have unavailable
FPS (`None` in Python, NaN in C, an empty optional in C++). Valid zero duration
is still counted. Invalid/nonfinite input and overflow leave state unchanged.
`Statistics` gives equal-weight count, sum, mean, min, max and last without storing
samples. It differs from the recording's time-weighted gauge mean.
Neither Timer nor FrameRate synchronizes GPU work or publishes a collector series.

## Linux fork limitation

On Linux, using ovperf-collector in a child created by direct fork while the
parent is collecting GPM metrics is unsupported and may hang during shutdown.
Launch a fresh process via fork+exec and initialize the collector in that process.

## macOS fork limitation

On macOS the IOReport library the collector reads its clocks through creates
CoreFoundation objects. In a child created by direct fork from a process that
had several threads, macOS ends the child when it first creates an object of
a class the parent had not used. A child that initializes the collector, or
asks for the hardware record, subscribes to IOReport and is ended that way
unless the parent had finished one of the two before the fork. Launch a fresh
process (fork+exec, or the `spawn` start method of Python's `multiprocessing`,
its default on macOS), or call `hardware_info()` in the parent before it
forks. A child of a single-threaded parent is not affected. Neither is a build
without IOReport, nor a child that subscribes to nothing: with
`OVPC_CPU_FREQ_SOURCE=none` the clock source is not probed, so the hardware
record, and an initialization with the GPU off or without
`gpu.utilization_ratio` and `gpu.clock_sm_mhz`, touch no IOReport
subscription.

When `NVTX_INJECTION64_PATH` names a library, NVTX opens that library during
the first initialization that enables NVTX, under the collector's lock. A
`fork` from another thread at that moment can leave both threads waiting for
each other. Finish that initialization before another thread forks.

## Init-only selected queries

```python
rc = pc.init(gpu=False, metrics={"*": False, "process.memory.rss_bytes": True})
if rc not in (pc.OK, pc.API_ERROR_ALREADY_RUNNING):
    raise RuntimeError(pc.get_last_error())
try:
    point = pc.snapshot(mode="fresh")
    rss = point["metrics"]["process.memory.rss_bytes"]
    if rss["available"]:
        consume(rss["value"], rss["timestamp"])
finally:
    pc.shutdown()
```

`init` fixes the enabled logical metrics. Snapshots expose their physical names
(including device/core/PID dimensions) and selected source-status companions.
Disabled metrics are not acquired or returned as observations. `selection` is
configuration metadata listing enabled flags and rates; it may include disabled
catalog entries, except the opt-in `cpu.node.utilization_ratio` and
`gpu.mig.memory.used_bytes`, which are listed only when enabled. User-defined
counters/scopes and static hardware identity are separate APIs, outside this
automatic metric selection.

| Snapshot field | Meaning |
| --- | --- |
| `schema` | `ovperf_collector.snapshot.v1` |
| `mode` | `latest` or `fresh` |
| `timestamp` | Snapshot capture time, absolute monotonic seconds |
| `metrics[name].value`, `unit` | Number and unit, or null value when unavailable |
| `available` | The source produced a valid observation |
| `timestamp`, `age_seconds` | That observation's acquisition time and age, or null |
| `fresh` | This call acquired the observation, rather than returning its cache |

`latest` does no source I/O. Immediately after initialization or the first
`start_collection()` of each new recording, values can be unavailable: starting
clears the previous recording's observation cache. `fresh` requests selected source reads without appending history,
callbacks, NVTX counters or automatic flush. Different sources are read in
sequence; the API does not promise a simultaneous instantaneous hardware sample.
Timestamps use the monotonic clock and cannot be treated as calendar time.
The run export uses seconds relative to its init anchor.
Recording end anchors use `stop`; starting a new recording
clears prior stop anchors while retaining the initial process/init anchors.
Permanently unsupported NVML diagnostics keep their original acquisition time
and `fresh=false`; cached failures are not repeatedly appended to run history.

On a platform without a native backend, such as an Intel Mac or FreeBSD,
source installation produces a pure Python package without compiling the core. Timer, FrameRate and Statistics work
normally. The native lifecycle stays inert: `init()`/`shutdown()` are harmless,
`start_collection()`/`stop_collection()` report `API_ERROR_NOT_RUNNING`, and
`is_initialized()`/`is_collecting()` remain false. `snapshot()` returns the usual
schema, mode and monotonic timestamp with empty metrics/selection, `available=false`
and a reason. It does not fabricate CPU/GPU readings or store metric selection.
Invalid arguments still raise. Native collection requires Linux, Windows or
macOS 15.0 or newer on Apple silicon. On those OS families and architectures,
a missing, broken or OS-incompatible native library raises instead of
masquerading as an unsupported platform.

The native recording `scope` is inert on such a platform; use `Timer` for a
portable duration.

Annotations belong to one recording. `annotate()` can also be used after init
for an explicit init-only export, but a subsequent start clears these annotations.
Use `set_metadata()` for labels that should survive recording restarts. Automatic
flush runs only while sampling; init-only callers can use `flush_now()` or
`export()` explicitly. Session start and final stop take extra selected
process-tree observations; final stop also takes selected detailed-memory
readings. Their sample counts can exceed the periodic tick count.

GPU PID queries scan the source lists with a reusable buffer and retain up to
64 processes per device, always reserving an entry for the collector PID.
Repeated init-only queries replace that roster without consuming recording slots.
Both successful queries omitting the current PID establish zero memory and
inactive status; failed queries leave its memory unavailable. A reported PID
can be active even when NVML cannot report its memory. Query-status observations
distinguish complete, empty, partial, failed, and truncated lists. Periodic
history reserves the current PID's slot and retains at most 63 other distinct
PIDs per initialization. See [GPU availability](metrics.md#gpu) for codes,
namespace assumptions, and aggregation rules.

Rates need a prior observation. The first fresh CPU interval can be unavailable;
a later query uses a separate query baseline and does not shorten the periodic
sampler's interval. GPM requires two driver samples and minimum spacing. During
recording, a fresh query returns the GPM cache with its original time and
`fresh=false`; it never steals the active sampler's baseline. In init-only mode,
queries seed/advance a separate GPM sequence without sleeping. macOS's interval
sources (the IOReport CPU clock, GPU clock and GPU utilization) follow the CPU
rule instead: a fresh query measures from the previous fresh query on its own
baseline, during recording too, and one sooner than 50 ms after the previous
keeps that one's value with `fresh=false`. Between the sampler's reads a latest
observation keeps its value. Callers decide
whether an observation's age meets their needs. Unavailable is distinct from zero.

In C, `ovpc_snapshot_capture(mode, &handle)` creates an immutable owned handle.
`ovpc_snapshot_count/at/time/json` inspect it; `ovpc_snapshot_destroy` releases it.
Observation names and units and JSON strings are borrowed from that handle.
They survive collector shutdown but not handle destruction. Python returns an
independent dictionary. C++ `ovpc::Snapshot` is a movable, noncopyable RAII owner:

```cpp
ovpc::Config config;
config.collect_gpu = false;
config.metrics = {{"*", false}, {"process.memory.rss_bytes", true}};
ovpc::init(config);
auto point = ovpc::snapshot(ovpc::SnapshotMode::fresh);
ovpc::shutdown();
if (point.size() && point.at(0).valid) consume(point.at(0).value);
```

## Recording ownership and restart

`init` and `start_collection` have independent process-wide references. For each,
SUCCESS and ALREADY_RUNNING both mean a reference was acquired. Balance init
with shutdown and start with stop. Existing init configuration is retained:
inspect `snapshot(mode="latest")["selection"]` before joining if particular
metrics are required. Calling init again does not reconfigure another owner.

```python
pc.init("benchmark")
pc.start_collection()
try:
    fps_metric = pc.counter("render.fps", "fps")
    with pc.scope("render", nvtx=False) as span:
        render_step()
        wait_for_gpu()
    # Exactly the duration recorded by this scope, available on exit.
    frames = pc.FrameRate.from_durations([span.elapsed_seconds])
    if frames.fps is not None:
        fps_metric.set(frames.fps)
finally:
    pc.stop_collection()
pc.export("run.json")
pc.shutdown()
```

Scopes and sessions serve different measurements. A scope appends one duration
sample at its end. A session selects a time window across every recorded series;
it does not create a `scope.*` series. Session filtering uses sample timestamps,
so a scope ending inside a session retains its full duration even if it began
before that session. Frame-tick batches are also stamped at the completing tick.
Keep timed work inside the chosen session when measuring one phase.

Python `Session.end()` retains its ID, so `window.export(path)` still selects
that closed window. C++ `Session::end()` clears its ID: save `window.id()` before
ending it, then call `ovpc::summary(id)`, `ovpc::run_json(id)` or
`ovpc::export_json(path, id)`. An ID of `0` selects the whole recording.

The first start begins a new recording. Additional start references do not reset
it. The final stop drains in-flight sampling, joins the sampler and retains
results for summary/export. A subsequent first start clears prior samples and
closed sessions, retaining registrations and init selection. The reset happens
only after the sampler thread is created; a failed start preserves the stopped
export and observation cache. Each recording retains the original init/process
clock anchors and replaces the prior stop anchor. Export before a successful
start if the earlier recording is needed. Final shutdown frees the collector.
Callbacks cannot call lifecycle operations or capture snapshots, avoiding a
recursive lock dependency. Query, sampling, session boundaries and flush obey
the same source/state synchronization; snapshots never launch another sampler.

The standalone Timer works without recording. A collector Scope records only
while collection is active; an inactive or invalid scope has no elapsed result.
Low-level scope callers can use `scope_end_elapsed` to obtain the same recorded
seconds rather than taking a second clock reading.
NVTX session and scope ranges remain owned by their initiating thread across a
stop/restart. End them on that thread in stack order; an old recording's scope
can close its range but returns no recorded elapsed value. Pending NVTX sessions
are tracked separately from cleared session data, with a limit of 256 per thread
(scopes allow 64). A full stack rejects begin before pushing a range. Final
shutdown invalidates pending ranges; stale scope tokens cannot close ranges
belonging to a later initialization. Backend domains remain cached by name so
an in-flight emission cannot use a destroyed domain.

## Explicit collection calls

Initialization alone records nothing. Call `start_collection()` after `init()`
when a time series is wanted. Call `stop_collection()` before final export,
then `shutdown()`. Check `is_initialized()` for resource ownership;
`is_collecting()` and `is_running()` both indicate active recording.
Utility-only users need neither lifecycle call. Python timing utilities are
portable; native resource collection supports Linux, Windows and macOS 15.0
or newer on Apple silicon, and unavailable sources are reported explicitly.
