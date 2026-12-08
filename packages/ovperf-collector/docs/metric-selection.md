# Selecting automatic metrics and sampling rates

Each automatic CPU, process, system and GPU metric has an independent `enabled`
setting and requested `hz`. Configure them once at initialization. These rules
control automatic acquisition/recording and selected point snapshots.
Caller-created counters, scopes, frame ticks and static hardware identity are
outside this catalog. Initialization prepares only;
call `start_collection()` for recording or `snapshot(mode="fresh")` for a point
query. See [lifecycle and timing](lifecycle-and-timing.md).

## Ordered rules

Python accepts an ordered mapping. A bool changes `enabled` only. A nested
mapping supplies `enabled`, `hz`, or both:

```python
import ovperf_collector as collector

collector.init(metrics={
    "gpu.*": {"hz": 2},
    "gpu.utilization_ratio": {"enabled": True, "hz": 10},
    "gpu.clock_events.hw_thermal_s": {"enabled": True, "hz": 1},
    "process.io.*": False,
})
```

`*` matches zero or more characters. Rules follow mapping insertion order, and
the last matching rule wins **for each supplied field**. In the example, GPU
utilization requests 10 Hz while other enabled GPU metrics request 2 Hz. The
hardware thermal duration is explicitly enabled at 1 Hz; the hardware
power-brake duration stays disabled even though `gpu.*` changes its rate.

Rate-only rules never enable a metric. This whitelist enables one metric at
2 Hz; all other metrics remain disabled:

```python
collector.init(metrics={
    "*": False,
    "process.*": {"hz": 2},
    "process.memory.rss_bytes": True,
})
```

Selectors match logical names before a GPU device, CPU number or process ID is
inserted into the physical series name. `gpu.process.memory_bytes` controls all
`gpu.<device>.process.pid<PID>.memory_bytes` series;
`cpu.frequency_mhz.per_core` controls all `cpu.frequency_mhz.core<N>` series.
Source companions such as `nvml_status_code` and `nvml_timestamp_us` follow their
parent metric's sampling and are not separate configuration entries.

## Discovery and defaults

`available_metrics()` reads the loaded native catalog without starting the
collector. Each entry contains `name`, `series`, `unit`, `kind`,
`default_enabled` and `default_hz`:

```python
for metric in collector.available_metrics():
    print(metric["name"], metric["default_enabled"], metric["default_hz"])
```

The 51 logical metrics below are the catalog defaults, before legacy options,
ordered rules and source gates are applied. A rate is retained for disabled
metrics so they have a cadence when explicitly enabled. Exactly 25 metrics are
enabled and 26 are off: 22 are opt-in, and four process-query diagnostics follow
the process-memory metrics, as described below the table. GPM is off by default in C, C++ and Python, including
omitted configuration. Enabled metrics can still be absent on unsupported hardware.

| Logical metric | Enabled | Hz |
|---|---|---:|
| `cpu.process.utilization_ratio` | yes | 10 |
| `cpu.process.user_s` | yes | 10 |
| `cpu.process.system_s` | yes | 10 |
| `cpu.children.user_s` | no | 10 |
| `cpu.children.system_s` | no | 10 |
| `cpu.system.utilization_ratio` | yes | 10 |
| `cpu.cgroup.utilization_ratio` | yes | 10 |
| `cpu.node.utilization_ratio` | no (Linux only) | 10 |
| `cpu.frequency_mhz.min` | yes | 1 |
| `cpu.frequency_mhz.mean` | yes | 1 |
| `cpu.frequency_mhz.max` | yes | 1 |
| `cpu.frequency_mhz.per_core` | no | 1 |
| `process.memory.rss_bytes` | yes | 10 |
| `process.memory.rss_anon_bytes` | no | 1 |
| `process.memory.rss_file_bytes` | no | 1 |
| `process.memory.rss_shmem_bytes` | no | 1 |
| `process.memory.peak_rss_bytes` | yes | 1 |
| `process.io.read_bytes` | yes | 10 |
| `process.io.write_bytes` | yes | 10 |
| `process.io.rchar_bytes` | no | 10 |
| `process.io.wchar_bytes` | no | 10 |
| `process.tree.rss_bytes` | no | 10 |
| `process.tree.process_count` | no | 10 |
| `process.threads_count` | yes | 1 |
| `system.memory.available_bytes` | no | 1 |
| `gpu.utilization_ratio` | yes | 10 |
| `gpu.memory_utilization_ratio` | yes | 10 |
| `gpu.nvml_utilization_ratio` | no | 10 |
| `gpu.nvml_memory_utilization_ratio` | no | 10 |
| `gpu.memory.used_bytes` | yes | 10 |
| `gpu.memory.reserved_bytes` | yes | 10 |
| `gpu.mig.memory.used_bytes` | no | 10 |
| `gpu.memory.attributed_bytes` | no | 10 |
| `gpu.memory.residual_bytes` | no | 10 |
| `gpu.process.complete_code` | no (follows process memory) | 10 |
| `gpu.process.compute_status_code` | no (follows process memory) | 10 |
| `gpu.process.graphics_status_code` | no (follows process memory) | 10 |
| `gpu.process.observed_count` | no (follows process memory) | 10 |
| `gpu.process.memory_bytes` | yes | 10 |
| `gpu.clock_sm_mhz` | yes | 10 |
| `gpu.sm_occupancy_ratio` | no | 10 |
| `gpu.graphics_util_ratio` | no | 10 |
| `gpu.dram_bw_util_ratio` | no | 10 |
| `gpu.clock_events.reasons_mask` | yes | 2 |
| `gpu.clock_events.sw_power_cap_s` | yes | 2 |
| `gpu.clock_events.sync_boost_s` | yes | 2 |
| `gpu.clock_events.sw_thermal_s` | yes | 2 |
| `gpu.clock_events.hw_thermal_s` | no | 1 |
| `gpu.clock_events.hw_power_brake_s` | no | 1 |
| `gpu.temperature_c` | yes | 2 |
| `gpu.memory.temperature_c` | yes | 2 |

The four rows marked "follows process memory" are process-query diagnostics.
Their catalog default is off, and initialization resolves them from the
process-memory metrics `gpu.process.memory_bytes`,
`gpu.memory.attributed_bytes` and `gpu.memory.residual_bytes`: the diagnostics
are enabled whenever one of those is enabled, at the fastest enabled rate among
them, and disabled otherwise. A rule that names a diagnostic does not change
this, and the diagnostics add no process-list query. A default initialization
with GPU collection therefore resolves 29 enabled metrics.

| Diagnostic | Unit | Meaning |
|---|---|---|
| `gpu.process.complete_code` | `code` | 1 only when both process queries, the memory observations and roster retention are complete; otherwise 0 |
| `gpu.process.compute_status_code` | `code` | NVML status of the compute-process query; -1 when the entry point is absent |
| `gpu.process.graphics_status_code` | `code` | NVML status of the graphics-process query; -1 when the entry point is absent |
| `gpu.process.observed_count` | `count` | Number of retained PIDs reported by NVML, without the reserved collector entry when it is absent from both lists |

[Multi-GPU collection](multi-gpu.md#process-memory-and-completeness) describes
how these diagnostics relate to process memory.

## Legacy precedence and source gates

Configuration is resolved in this order:

1. Start with the native catalog's enabled/rate defaults.
2. Apply compatibility defaults: `sample_hz` replaces catalog rates of 10 Hz
   and caps slower catalog rates; `per_core_freq` sets per-core enablement.
   A supplied positive `gpu_telemetry_hz` replaces clock-event/temperature rates,
   capped by `sample_hz`. A zero telemetry rate seeds those metrics as disabled
   while retaining their rates after the `sample_hz` adjustment.
3. Apply metric rules in order, changing only the fields each rule supplies.
   Explicit metric rates may exceed `sample_hz`; an explicit `enabled` rule can
   override `per_core_freq=False` or `gpu_telemetry_hz=0`.
4. Apply global source gates. `gpu=False` disables every GPU metric; `gpm=False`
   disables GPM-only metrics while NVML fallback metrics can remain enabled.

A rate-only rule after `gpu_telemetry_hz=0` leaves the metric disabled. An
explicit enabled rule still cannot override `gpu=False` or make unsupported
hardware produce a sample. Unsupported values are absent from recording history;
selected snapshots can contain an unavailable observation with a null value.
Static GPU identity remains available when GPU discovery is enabled. Metadata
that requires a successful source probe may remain unknown when that source is
disabled; for example, `hardware.gpus[].gpm_supported` is `null` until a
successful support probe is available.

Enable optional metrics explicitly; changing their rate alone keeps them off:

```python
collector.init(metrics={"process.tree.rss_bytes": True})
collector.shutdown()
# GPM-only metrics require both the backend and their metric selector.
collector.init(gpm=True, metrics={"gpu.sm_occupancy_ratio": True})
collector.shutdown()
```

`gpm=True` retains the existing behavior of the generic GPU utilization ratios:
they use GPM when available and fall back to NVML when GPM is unavailable.
`gpu.utilization_ratio` defaults to NVML device busy, while explicit GPM uses SM
utilization. Likewise, NVML memory busy and GPM DRAM bandwidth are distinct
measurements. Inspect each device's `hardware.gpus[].utilization_source`.
The optional `gpu.nvml_utilization_ratio` and `gpu.nvml_memory_utilization_ratio`
remain NVML-only even when GPM is enabled. Prefer these explicit aliases when a
history must keep the NVML definition: generic ratios can switch to NVML after a
runtime GPM failure, and final source metadata does not label each earlier sample.

The default per-PID GPU-memory series still enumerate the existing NVML process
list; they are not restricted to the collector process or its descendants.
Disabling attributed/residual outputs does not remove the process query needed
by `gpu.process.memory_bytes`. Metric rules apply to selected point snapshots;
static hardware identity remains separate.

## Independent cadence and shared source cost

Every logical metric has its own deadline and each physical series retains its
own timestamp/value arrays. The sampler reads a source when an enabled metric
needs it and records only metrics that are due. Shared acquisitions are reused
within that poll: `/proc/<pid>/status` serves detailed RSS and thread counts,
for example, and one NVML utilization call can serve several ratios.

On macOS the IOReport series are exceptions, because a read closes an interval
for every series it feeds: `cpu.frequency_mhz.*` is read at most 20 times a
second, `gpu.utilization_ratio` and `gpu.clock_sm_mhz` about once a second,
and every series one read closes is recorded together, whichever was due. See
[platforms](platforms.md#apple-silicon-clocks-on-macos).

Changing detailed RSS to 2 Hz while explicitly configuring another consumer of
`/proc/<pid>/status` at 10 Hz reduces RSS samples, but the shared source still needs the faster
polls. A disabled metric whose source remains needed does not save all that
source's cost. GPU field batches contain the due fields, and derived metrics
still require their underlying sources. Per-GPU/core/PID instances use their
logical metric's cadence. Enabled process-tree readings at session start and
final stop, plus final detailed-memory readings, can add samples outside periodic
deadlines. Fresh snapshots perform selected acquisitions independently of those
deadlines without adding history.

Requested Hz is a scheduling target, not a measured rate or the hardware's
refresh rate. Query latency and thread scheduling can delay observations;
missed periods are skipped rather than emitted as catch-up samples. Drivers
can return cached values and repeated NVML source timestamps at a faster
requested rate. Derive the observed intervals from each series's `t` values;
use NVML timestamp companions where available to inspect source refresh.
The collector keeps successful repeated values and does not invent intermediate
values. A short event can occur between polls.

## Validation, version compatibility and exports

`hz` must be an int or float, finite, greater than zero and at most 1000.
Python rejects bools as rates, empty nested mappings, unknown fields, non-bool
`enabled`, non-mapping settings, non-string selectors, and empty or embedded-NUL
selectors before calling native initialization. Unknown or unmatched selectors
return `API_ERROR_INVALID_ARGUMENT` from the native initializer before the
sampler starts. A zero rate is invalid; use `enabled=False` to disable a metric.

An omitted or empty `metrics` mapping uses the flat initializer when
`gpu_telemetry_hz` is also unset. Bool-only rules, including nested
`{"enabled": ...}`, use string enable/disable keys. Rules containing `hz` use
the BLOB metric-rule key. The flat C ABI and extensible entry layout remain
unchanged; unsupported keys are initialization errors.

The Python wrapper requires a native library of its own major and minor
version. It rejects any other library on first native use before declaring
newer symbols. This configuration encoding does not bypass that version check.

The `ovperf_collector.run.v1` schema remains unchanged; physical GPU series use
the index prefixes described in [multi-GPU collection](multi-gpu.md).
`sampling.metrics` keeps the ordered enabled-name array. The additive
`sampling.metric_config` array contains `{name, enabled, hz}` for all 51 logical
metrics after resolution, including disabled metrics. Read this array for
individual requested rates. The legacy `sampling.gpu_telemetry_hz` is the maximum
enabled telemetry rate, or zero when none is enabled; it does not describe every
series. Retention and session selection still apply to the unchanged
per-series `t`/`v` arrays; different series need not have matching lengths or
timestamps.

Hz is a requested collection rate, not a promise that hardware produces a new
value that often. GPM preserves a minimum 110 ms between device snapshots.
A request inside that interval waits for the next eligible GPM collection;
its exported timestamp records when it was collected. Metrics with different
rates retain separate integration baselines, including aliases of the same
GPM counter. Metrics with equal rates share samples and query batches. When GPM is explicitly enabled, at its
default 10 Hz schedule this guard can yield about 5 GPM samples per second;
NVML and other sources keep their own schedules. Slower source calls can also
delay collection. Missed deadlines are skipped without replaying a burst.

## C and C++

C callers can mix legacy enabled-only entries with BLOB rules. Only set flags
for fields that should change, and keep each rule and selector alive until
`ovpc_initialize()` returns:

```c
const ovpc_metric_rule_t gpu_rate = {
    .selector = {"gpu.*", sizeof("gpu.*") - 1},
    .fields = OVPC_METRIC_RULE_HZ,
    .hz = 2.0,
};
const ovpc_metric_rule_t utilization = {
    .selector = {"gpu.utilization_ratio", sizeof("gpu.utilization_ratio") - 1},
    .fields = OVPC_METRIC_RULE_ENABLED | OVPC_METRIC_RULE_HZ,
    .enabled = true,
    .hz = 10.0,
};
const ovpc_config_entry_t entries[] = {
    ovpc_config_entry_metric_rule(&gpu_rate),
    ovpc_config_entry_metric_rule(&utilization),
    ovpc_config_entry_metric((ovpc_string_t){"process.io.*", sizeof("process.io.*") - 1}, false),
};
const ovpc_config_t config = {entries, 3};
ovpc_initialize(&config);
```

The BLOB size must equal `sizeof(ovpc_metric_rule_t)`; zero or unknown field
flags are invalid. The helper constructs the correct key and size without
growing `ovpc_config_entry_t`.

C++ uses owning `MetricRule` values. `{name, bool}` remains valid, a third field
sets Hz, and `at_hz()` changes the rate without supplying enablement:

```cpp
ovpc::Config config;
config.metrics = {
    {"*", false},
    ovpc::MetricRule::at_hz("process.*", 2),
    {"process.memory.rss_bytes", true, 20},
};
ovpc::init(config);
```

The C++ initializer keeps strings and native rule storage alive through the
native call. An empty metrics vector uses the flat initializer when telemetry
is also unset. Native validation and source gates are shared by all three
languages.

## Extending the catalog

A new automatic metric needs one native catalog row containing its default
enabled/rate settings, plus acquisition, deadline and recording wiring. The
catalog drives discovery, logical-to-physical naming and source dependencies;
no per-metric Python or C++ configuration code is required.
