# GPU clock and thermal telemetry

The sampler collects raw GPU clock-event reasons, cumulative reason durations
and temperatures at independent per-metric rates. Hardware thermal and hardware
power-brake durations are opt-in with 1 Hz defaults; other series below default
to enabled at 2 Hz. The collector records source values without classifying runs
or calculating incident counts.

```python
import ovperf_collector as collector

collector.init(gpu=True, gpm=False, sample_hz=10, gpu_telemetry_hz=2,
               max_samples=0)
try:
    collector.start_collection()
    try:
        with collector.session("MEASURE"):
            benchmark()
    finally:
        collector.stop_collection()
    collector.export("collector.json")  # Whole recording, including the session.
finally:
    collector.shutdown()
```

Enable either opt-in duration through the automatic metric selector, optionally
choosing its own rate:

```python
collector.init(metrics={
    "gpu.clock_events.hw_thermal_s": {"enabled": True, "hz": 1},
    "gpu.clock_events.hw_power_brake_s": {"enabled": True, "hz": 0.5},
})
```

See [Selecting automatic metrics](metric-selection.md) for discovery,
wildcards and source-gate behavior.

`gpu_telemetry_hz` provides a legacy default for these series. Values must be
finite and nonnegative; its cadence and omitted catalog defaults are capped at
`sample_hz` before metric rules are applied. `0` seeds these series as disabled;
later explicit `enabled` rules can restore them. A rate-only rule keeps their
enablement unchanged. Explicit per-metric rates override legacy rates and caps.
`gpu=False` always disables all GPU sampling.

The run's `sampling.metric_config` records every resolved enabled/rate setting;
the legacy `gpu_telemetry_hz` field summarizes the maximum enabled telemetry
rate. Requested rates describe scheduling, while actual intervals come from
individual series timestamps. C callers use `ovpc_config_entry_gpu_telemetry_hz()` with
`ovpc_initialize()`; C++ callers set `ovpc::Config::gpu_telemetry_hz`.
The flat `ovpc_config` ABI is unchanged and uses native defaults. Unset
Python/C++ telemetry and metric options use that initializer. Explicit rate rules
use the BLOB metric-rule key. The Python wrapper requires a native library of
its own major and minor version and rejects any other on first native use.

## GPU utilization and memory defaults

Clock and thermal telemetry remains enabled at the rates above independently
of GPM. GPM defaults to off; ordinary `gpu.<device>.utilization_ratio` and
`memory_utilization_ratio` therefore use NVML utilization rates when supported.
Explicit `gpm=True` retains GPM SM utilization and DRAM-bandwidth behavior for
these generic ratios; per-device `hardware.gpus[].utilization_source` identifies
the source. GPM-only metrics additionally require explicit metric enablement.
NVML device busy, SM utilization, memory busy and DRAM bandwidth are different
measurements. Enable the optional `gpu.nvml_utilization_ratio` and
`gpu.nvml_memory_utilization_ratio` to retain NVML observations alongside GPM.

A runtime GPM failure can switch generic ratios to NVML for the rest of a
recording. Final source metadata does not prove that earlier samples used the
same source. Explicit `nvml_*` aliases retain the NVML definition.

GPU used/reserved memory, per-PID memory, SM clocks, and the enabled telemetry
remain in the default set. Per-PID memory retains the existing driver-reported
process scope; attributed/residual aggregate outputs are opt-in. The complete
catalog of 51 metrics, 25 of them enabled by default, is in
[metric selection](metric-selection.md).

## Recorded values

Names below are prefixed with `gpu.<index>.`, using the NVML inventory index.
The device manifest retains the UUID and PCI address for each index. Durations are absolute cumulative
counters, converted from NVML nanoseconds to floating-point seconds. A
decreased/reset counter is retained.
No delta, rate, reset correction or event count is calculated by the collector.

| Series suffix | NVML source | Unit / meaning |
|---|---|---|
| `clock_events.reasons_mask` | `nvmlDeviceGetCurrentClocksEventReasons` | Bitmask of currently reported clock-event reasons; zero is a valid value |
| `clock_events.sw_power_cap_s` | `nvmlDeviceGetFieldValues`, field 74 | Cumulative software power-capping time, seconds |
| `clock_events.sync_boost_s` | Same, field 76 | Cumulative synchronization boost-group limitation time, seconds |
| `clock_events.sw_thermal_s` | Same, field 269 | Cumulative software thermal limitation time, seconds |
| `clock_events.hw_thermal_s` | Same, field 270 | Cumulative hardware thermal limitation time, seconds; disabled by default |
| `clock_events.hw_power_brake_s` | Same, field 271 | Cumulative hardware power-brake time, seconds; disabled by default |
| `temperature_c` | `nvmlDeviceGetTemperature`, GPU sensor | GPU temperature, degrees Celsius |
| `memory.temperature_c` | `nvmlDeviceGetFieldValues`, field 82 | Memory temperature, degrees Celsius, if supported |

Every source has a companion `.nvml_status_code` series. Each field-value source
also has `.nvml_timestamp_us`, containing NVML's original epoch-microsecond
timestamp. GPU hardware metadata records the supported reason mask and maximum
operating GPU/memory temperatures, each with its own status. Each static probe
runs once at initialization only when its associated reason or temperature
metric is enabled; its metadata keys are absent when that metric is disabled.
Current/supported reason APIs fall back to their older
`ClocksThrottleReasons` names when the newer symbols are absent.

Status `0` is NVML success, `3` is unsupported, and `-1` means the entry point
is absent. Other statuses retain their NVML return codes. Failed/unsupported
values are omitted; they are never replaced with zero. Permanently unsupported
or absent sources cache their first status and are not retried during that
initialization lifetime. Snapshots keep that status with its original time and
`fresh=false`; cached failures are not repeatedly appended to recording history.
Transient failures are retried. A successful batch may provide a timestamp for a
failed field, which is retained alongside the status.
A failed batch or a zero/unset source timestamp produces no timestamp sample.

## Timestamp arrays and limits

The `ovperf_collector.run.v1` series shape remains unchanged. For example,
this **illustrative** subset preserves an idle observation, overlapping reasons
and a cleared mask:

```json
{
  "name": "gpu.<device-id>.clock_events.reasons_mask",
  "unit": "bitmask",
  "kind": "gauge",
  "t": [0.012, 0.512, 1.013],
  "v": [1, 36, 0]
}
```

`t[i]` and `v[i]` belong together. `t` uses seconds since collector initialization
on the same monotonic clock as existing metrics and sessions. The telemetry
timestamp is captured immediately before acquiring a GPU's batch of queries;
the queries are sequential, not physically simultaneous. Field-source epoch
timestamps describe when NVML obtained its values and can repeat when the
driver returns cached data. With `max_samples=0`, every successful finite value
is retained, including repeats. A positive cap permits the usual decimation.
Companion series can have missing values, so align them by `t`, not by array
index. Close a session before exporting its window for a stable boundary;
a live whole-run export can observe a poll in progress. Retain the whole-run
capture for counter observations on either side of short phases.

The current NVML reason bits are GPU idle `0x01`, application clock setting
`0x02`, software power cap `0x04`, hardware slowdown `0x08`, sync boost `0x10`,
software thermal slowdown `0x20`, hardware thermal slowdown `0x40`, hardware
power brake `0x80`, and display clock setting `0x100`. Multiple bits may coexist.
Idle and configured clock limits are recorded without treating them as faults.
Thermal reasons do not directly identify GPU-core versus memory origin: correlate
available temperatures, thresholds, utilization and clocks externally. Unsupported
memory temperature leaves that attribution unknown. These APIs do not report
CPU throttling. Frequency alone cannot distinguish inactivity from throttling.

2 Hz gives a nominal 500 ms observation interval; 1 Hz is suitable for coarse
thermal trends, while 5/10 Hz provides finer snapshots at higher polling cost.
Actual intervals jitter and are quantized to sampler wakeups. Missed periods
are skipped after a stall. None of these rates guarantees exact event times or
counts: a short event can occur between polls. Supported cumulative counters can
reveal accumulated reason time across those gaps, but overlapping reasons cannot
be summed as independent incidents. Counter resets and NVML caching must be
handled by downstream readers. A phase shorter than one interval may have no
sample and must not be interpreted as evidence that no limitation occurred.

## Cost and verification

Each GPU telemetry poll adds at most three NVML API calls: current reason mask,
GPU temperature, and one batch containing the due duration/temperature fields.
Calls for metrics that are not due are skipped. A batch API call can still
perform multiple driver operations. The
existing sampler thread performs this work; its CPU time, driver contention and
session-boundary waits are real costs. They are not eliminated by using another
thread. Query latency is hardware/driver dependent and is not a universal constant.

The native `gpu_telemetry*` tests cover reason masks, zero values, cumulative
resets, error timestamps, transient failures, unsupported and missing sources,
legacy symbols, disabled calls, cadence caps and stalled sampling. Python/C++
tests cover configuration and the preserved flat ABI. For workload overhead,
compare `gpu_telemetry_hz=0` against the desired rate with identical GPU/GPM and
sampling settings. Separate initialization, steady collection and export/shutdown
costs; repeat the same workload in balanced order without profiling the primary
comparison. Report measurement noise and actual timestamp intervals as well as
total runtime.

Source definitions and fallback handling are in
[`ovpc_gpu.c`](../c/src/ovpc_gpu.c); automatic names and defaults are in
[`ovpc_metrics_list.h`](../c/src/ovpc_metrics_list.h).
NVML reference: [device queries](https://docs.nvidia.com/deploy/nvml-api/api/group__nvmlDeviceQueries.html),
[field definitions](https://docs.nvidia.com/deploy/nvml-api/api/group__nvmlFieldValueEnums.html),
[clock-event reasons](https://docs.nvidia.com/deploy/nvml-api/api/group__nvmlClocksEventReasons.html).
