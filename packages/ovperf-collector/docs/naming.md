# Metric naming convention

Built-in names describe the measurement, unit and physical instance. Application
metrics should follow the same convention and use their component as a prefix.
The recording API accepts caller-supplied names; it does not enforce this grammar
or reserve prefixes at runtime.

## Names and units

Use lower-case words, `.` between components and `_` within a component. Preserve
source-provided device identifiers, including their case and punctuation.
Most names end with the measurement's unit:

```text
process.memory.rss_bytes
cpu.process.utilization_ratio
gpu.0.memory.used_bytes
scope.render.duration_ms
rate.present.interval_ms
```

| Unit | Suffix | Unit field |
|---|---|---|
| bytes | `_bytes` | `B` |
| fraction | `_ratio` | `ratio` |
| milliseconds | `_ms` | `ms` |
| microseconds | `_us` | `us` |
| seconds | `_s` | `s` |
| degrees Celsius | `_c` | `degC` |
| bitmask | `_mask` | `bitmask` |
| API status code | `_code` | `code` |
| megahertz | `_mhz` | `MHz` |
| count | `_count` | `count` |

The export also stores explicit `unit` and `kind` fields. `kind` distinguishes
a gauge, a cumulative counter and a duration; a unit suffix alone cannot do so.
Ratios encode fractions, where 1 means 100%. The collector does not clamp all
ratios to `[0, 1]`; CPU interval arithmetic can exceed that range. Convert to
percent only for presentation. Keep byte measurements in bytes.

## Instance qualifiers

Logical selectors omit physical instances. Exported series insert them as below:

| Instance | Logical selector | Physical series example |
|---|---|---|
| GPU | `gpu.memory.used_bytes` | `gpu.0.memory.used_bytes` |
| GPU process | `gpu.process.memory_bytes` | `gpu.0.process.pid4831.memory_bytes` |
| CPU core | `cpu.frequency_mhz.per_core` | `cpu.frequency_mhz.core3` |

GPU labels use the decimal NVML inventory index (`gpu.0`, `gpu.1`), including
when only a subset is selected. They are not CUDA-visible ordinals. The
`gpu_devices.devices` manifest maps `series_prefix` and `nvml_index` to UUID
and `pci_bus_id`. Inspect that physical identity when comparing runs; indices
can change after reboot or inventory reordering. A PID identifies a process in
its reporting context and can be reused after exit. CPU numbers are the operating
system's logical CPU indices for that host configuration.

## Collector prefixes

| Prefix | Contents |
|---|---|
| `cpu.` | CPU accounting and frequency |
| `process.` | Self/tree memory, threads and file I/O |
| `system.` | Host memory |
| `gpu.` | Device memory, utilization, clocks and telemetry |
| `scope.` | `scope.<name>.duration_ms` from recorded scopes |
| `rate.` | `rate.<name>.interval_ms` from frame ticks |
| `collector.` | Reserved by convention for collector diagnostics |

Use a component prefix for application values, such as
`renderer.shaders_compiled_count` or `physics.solver.iterations_count`, to avoid
collisions. Names are process-wide: NVTX domains do not create separate recording
namespaces. The first registration fixes a name's unit and kind.

## Statistics and stability

`summary()` derives `n`, `mean`, `min`, `max`, `p50`, `p95` and `p99`; avoid
putting those statistics into application series names. CPU frequency is an
explicit exception: `cpu.frequency_mhz.min`, `.mean` and `.max` aggregate across
cores at one acquisition, while `core<N>` holds individual core observations.

Published names and units are an interface to stored comparisons. Add a new
measurement rather than silently renaming or rescaling an existing one, and
retain an old measurement while consumers migrate. Integer handles are runtime
registry identifiers, not persistent metric IDs for joining exports.

## Report mapping

A report adapter must choose measurement scope and aggregation explicitly:

| Report quantity | Collector data | Interpretation |
|---|---|---|
| Self RSS | `process.memory.rss_bytes` | This process only |
| Combined descendant RSS | `process.tree.rss_bytes` | Opt-in sum of self and live descendants; shared pages may be counted more than once |
| Device GPU memory | `gpu.<device>.memory.used_bytes` | NVML v2 device used memory; reserved memory is separate |
| MIG instance memory | `gpu.<device>.mig<k>.memory.used_bytes` | One MIG instance's used memory, `k` its NVML MIG device index |
| Per-process GPU memory | `gpu.<device>.process.pid<PID>.memory_bytes` | Driver process lists, including unrelated processes |
| Frame rate | `rate.<name>.interval_ms` summary `hz`, or `FrameRate.fps` | Frames divided by summed selected intervals |
| Elapsed work | `scope.<name>.duration_ms` or `Timer` | Caller-defined wall-clock span; GPU synchronization must be explicit |
| CPU utilization | `cpu.process.utilization_ratio` | Process CPU time normalized to its effective allowance |

Hardware identity and `hardware.provenance` accompany exports, but the collector
does not translate these metrics into a database's schema or benchmark KPI names.
