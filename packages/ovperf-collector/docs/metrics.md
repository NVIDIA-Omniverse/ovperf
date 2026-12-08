# Metrics

Names follow the [naming convention](naming.md). Recorded series carry `unit`
and `kind`; export includes only series with retained samples in the selected
window. Unsupported values produce no sample. Snapshot observations can instead
be present with `available=false` and a null value. Hardware capability fields
and GPU diagnostic companions describe source availability.

All automatic metrics accept independent enabled/rate rules, except four GPU
process-query diagnostics that follow their consumers. Rates mentioned
below are defaults; [metric configuration](metric-selection.md) lists all 51
defaults (25 enabled, 26 off), precedence, source sharing and timestamp behavior.
GPM is disabled by default. Initialization prepares sources; call
`start_collection()` to record history or `snapshot(mode="fresh")` to query them.

The sources named in the tables below are the Linux ones.
[Platforms](platforms.md) gives the Windows and macOS sources and the series
each of them lacks.

## Naming

```
<family>.<subject>.<measure>_<unit>
```

Ratios are fractions, where 1 means 100%; they are not universally clamped to
`[0, 1]`. Byte counts use bytes. Recorded scope/frame durations use milliseconds;
cumulative CPU and GPU clock-reason durations use seconds. GPU series contain a
device identifier and per-process GPU series also contain the PID.

## CPU

| metric | unit | notes |
|---|---|---|
| `cpu.process.utilization_ratio` | ratio | This process, over its own allowance. 1.0 means it is using every core it is entitled to. The sampler uses the tighter readable cgroup quota and affinity allowance at initialization. `hardware.cpu.effective_cores` reports the allowance when hardware metadata is read. |
| `cpu.system.utilization_ratio` | ratio | The whole host, from `/proc/stat`, busy over total with idle and iowait excluded. Not namespaced: inside a container this is still the host. |
| `cpu.cgroup.utilization_ratio` | ratio | The cgroup's own accounting, from `cpu.stat` `usage_usec` (v2) or `cpuacct.usage` (v1), over the same allowance. Present where either hierarchy exposes it. |
| `cpu.node.utilization_ratio` | ratio | Opt-in, Linux only (the Windows and macOS backends do not provide it). The node the collector runs on, over its capacity (`hardware.cpu.node`): with a CPU quota or restricted cpuset on the collector's cgroup path (a container or a Kubernetes pod), the tightest such cgroup's `cpu.stat`/`cpuacct.usage` over that limit; with only a restricted affinity mask, the allowed CPUs' `/proc/stat` lines; otherwise every CPU of `/proc/stat`. A limiting cgroup without readable accounting gives no value rather than the machine's. |
| `cpu.frequency_mhz.min` / `.mean` / `.max` | MHz | Aggregated across cores, default 1 Hz. From `cpufreq/scaling_cur_freq` where sysfs has it; where it does not, which includes most VMs, from the `cpu MHz` lines of `/proc/cpuinfo`, which on a VM may be the nominal clock rather than a live one. On macOS, from IOReport: the mean hardware clock of each core's cluster while the cluster was active since the previous read, over the cores of the clusters that ran ([platforms](platforms.md#apple-silicon-clocks-on-macos)). `hardware.capability.cpu_frequency_source` says which; `OVPC_CPU_FREQ_SOURCE=cpufreq\|cpuinfo\|none` pins it on Linux, and on Windows and macOS any of the three turns the series off. |
| `cpu.frequency_mhz.core<N>` | MHz | Opt in with `per_core_freq=True` or a `cpu.frequency_mhz.per_core` enabled rule. Default 1 Hz; polling cost grows with the number of cores. |

The cumulative self CPU counters `cpu.process.user_s` and
`cpu.process.system_s` are enabled at 10 Hz. `cpu.children.user_s` and
`cpu.children.system_s` are opt-in at 10 Hz; they keep the existing waited-for
child CPU accounting semantics.

## Process memory

| metric | unit | notes |
|---|---|---|
| `process.memory.rss_bytes` | B | Resident pages, from `statm`. On macOS, the task's resident size, which excludes pages the memory compressor holds: the RSS of `ps`, not the footprint Activity Monitor shows. |
| `process.memory.rss_anon_bytes` | B | Opt-in. Anonymous resident pages, default 1 Hz from `/proc/<pid>/status`. |
| `process.memory.rss_file_bytes` | B | Opt-in. File-backed resident pages, default 1 Hz from `/proc/<pid>/status`. |
| `process.memory.rss_shmem_bytes` | B | Opt-in. Default 1 Hz, from the same status read. |
| `process.memory.peak_rss_bytes` | B | Default 1 Hz, from `VmHWM`. The kernel high-water mark includes peaks between polls. |
| `process.tree.rss_bytes` | B | Opt-in. RSS summed over this process and discovered live descendants, default 10 Hz plus boundary readings. Shared pages can be counted more than once. |
| `process.tree.process_count` | count | Opt-in. How many processes contributed to `process.tree.rss_bytes` at that sample. |
| `process.threads_count` | count | `Threads:` from `/proc/<pid>/status`, default 1 Hz. |

The anon/file/shmem split describes resident memory composition; it does not
diagnose a leak by itself.

Tree discovery reads `/proc/<pid>/task/<tid>/children`, with a limit of 256 PIDs
including self. Periodic discovery normally refreshes at most once per second
when a tree metric is due; a disappeared member, session start or final stop can
trigger an extra refresh. Unreadable child lists can leave partial or self-only
results. `hardware.capability.process_tree` checks root child-list readability;
it does not certify complete descendant coverage.

## System memory

| metric | unit | notes |
|---|---|---|
| `system.memory.available_bytes` | B | Opt-in. `MemAvailable` from `/proc/meminfo`, at 1 Hz: what a new allocation can expect from the host. On macOS, free plus inactive pages, an upper bound that includes anonymous memory needing compression to reuse; it repeats values when selected faster than about 2 Hz. Not namespaced: inside a container this is the host's headroom, and the container's own limit is `hardware.container.memory_max_bytes`. Pressure and swap show here even while this process holds steady. |

## Process IO

| metric | unit | notes |
|---|---|---|
| `process.io.read_bytes` / `.write_bytes` | B | Block device IO. On macOS, physical bytes this process's threads submitted to block devices, page-ins and filesystem metadata included, counted when the I/O is issued. |
| `process.io.rchar_bytes` / `.wchar_bytes` | B | Opt-in. Includes the page cache. |

These cumulative counters describe the collector process and are absent when
its `/proc/<pid>/io` cannot be read. Compute deltas in the consuming application.

## GPU

`<index>` is the decimal NVML inventory index, for example `gpu.0`. Each opened
device has its own series; selected subsets retain their inventory indices.
`gpu_devices.devices` maps each `series_prefix` to `nvml_index`, UUID and
`pci_bus_id`. Indices are run-local labels and may differ from CUDA ordinals.

| metric | unit | notes |
|---|---|---|
| `gpu.<index>.utilization_ratio` | ratio | NVML device busy by default; explicit GPM opt-in uses SM utilisation, falling back to `nvmlDeviceGetUtilizationRates` when GPM is unavailable. On macOS it is the Apple GPU's active residency, the share of the interval since the previous read spent in a powered performance state, read about once a second and once more when a recording stops (`ioreport`; see [platforms](platforms.md#apple-gpu-on-macos)). `hardware.gpus[].utilization_source` says which. |
| `gpu.<index>.memory_utilization_ratio` | ratio | NVML memory busy by default; explicit GPM uses DRAM bandwidth, a distinct measurement. |
| `gpu.<index>.nvml_utilization_ratio` | ratio | Opt-in. Explicit NVML device duty cycle from `nvmlDeviceGetUtilizationRates`, sampled independently of GPM. |
| `gpu.<index>.nvml_memory_utilization_ratio` | ratio | Opt-in. Explicit NVML memory duty cycle from the same call; distinct from GPM DRAM bandwidth. |
| `gpu.<index>.memory.used_bytes` | B | NVML v2 device used memory. No v1 fallback; a missing or failed v2 query produces no value. On macOS, unified system memory the Apple GPU holds in use for all its clients, counted once the GPU has used it. |
| `gpu.<index>.mig<k>.memory.used_bytes` | B | Opt-in (`gpu.mig.memory.used_bytes`). On a MIG-enabled GPU, each MIG instance's own used memory (NVML MIG device index `k`, named with its UUID in `mig_instances[]`). An unprivileged caller gets no whole-GPU value on such a GPU; utilization is not available per instance. |
| `gpu.<index>.memory.reserved_bytes` | B | The driver and firmware carve-out, reported separately. |
| `gpu.<index>.memory.attributed_bytes` | B | Opt-in. Sum of process memory only when both process queries succeed, the exported roster is complete, and every memory value is available. A complete empty list yields zero. |
| `gpu.<index>.memory.residual_bytes` | B | Opt-in. Device used minus complete attributed memory. Missing process data leaves this unavailable. A discrepancy describes unattributed memory or mismatched query timing; it does not identify the cause. |
| `gpu.<index>.process.pid<PID>.memory_bytes` | B | Per process. Compute and graphics lists merged with `max()`, because a process can appear in both with the same value. On macOS, this process only: its resident graphics-tagged memory from the task ledger. |
| `gpu.<index>.process.pid<PID>.active_count` | count | The observed process's PID only (the caller, or `OVPC_CONFIG_TARGET_PID`; not its descendants): 1 when either list reports it, 0 when both queries succeed without it, unavailable otherwise. Independent of memory availability. |
| `gpu.<index>.process.query_status_code` | code | 0 complete, 1 empty, 2 partial, 3 failed, 4 truncated output roster. Included with process-memory collection. |
| `gpu.<index>.process.complete_code` | code | 1 only when both queries, memory observations, and roster retention are complete; otherwise 0. |
| `gpu.<index>.process.compute_status_code` | code | Compute-process query NVML status; -1 when the entry point is absent. |
| `gpu.<index>.process.graphics_status_code` | code | Graphics-process query NVML status; -1 when the entry point is absent. |
| `gpu.<index>.process.observed_count` | count | Number of retained PIDs reported by NVML; excludes the reserved collector entry when absent from both lists. |
| `gpu.<index>.clock_sm_mhz` | MHz | NVML's current SM clock. On macOS, the Apple GPU's mean clock while powered since the previous read, from IOReport, read about once a second and once more when a recording stops; an interval spent powered off has no sample. |
| `gpu.<index>.sm_occupancy_ratio` | ratio | Opt-in. GPM only. Active warps over theoretical maximum. |
| `gpu.<index>.graphics_util_ratio` | ratio | Opt-in. GPM only. |
| `gpu.<index>.dram_bw_util_ratio` | ratio | Opt-in. GPM only. |

GPM-only metrics need both `gpm=True` and an enabled metric rule. The retained
per-PID GPU-memory series keep the NVML process-list scope, including unrelated
processes reported by the driver; there is no collector-PID or tree filter.

Process queries grow a reusable buffer when NVML reports insufficient space,
with at most four attempts per source and 65,536 entries. The exported roster
retains up to 64 PIDs, always reserving one entry for the collector PID. It is
scanned across both full source lists even when other output entries are dropped.
The current PID also receives the first periodic history slot. Other historical
PID series remain limited to the lifetime roster capacity.

A missing current PID means **known zero only after both queries succeed**.
If either query fails, memory observations are unavailable, including values
from the successful half. `NVML_VALUE_NOT_AVAILABLE` also leaves memory
unavailable; a reported PID can still be active. Unknown values appear as
`value: null, available: false` in snapshots and produce no memory samples in
periodic exports. Query-status series preserve when those gaps occurred.
Observed numeric zero remains a valid measurement. PID matching uses the
collector's `getpid()` and NVML's returned PID namespace; this is not PID-namespace
translation or GPU assignment detection.

Each GPM metric is retained only when its own query succeeds with a finite
value. Failure of one does not erase the others or create a zero sample.
If both GPM and NVML utilization are unavailable, the utilization series are
absent and `utilization_source` is `none`; identity and supported memory/clock
queries remain available. `nvml_utilization_status` and
`nvml_utilization_error` record the initial NVML capability probe. Permanent
unsupported queries stop polling; transient errors can be retried.

Use the explicit `nvml_*` series when a KPI requires NVML duty cycle. With GPM
enabled, generic ratios can contain GPM observations followed by NVML values
after runtime fallback; final `utilization_source` metadata does not identify
every historical sample. GPM SM utilization and DRAM bandwidth have different
meanings from NVML device and memory busy.
Device indices retain NVML's physical enumeration even if another device cannot
be opened. `CUDA_VISIBLE_DEVICES` is recorded as provenance; it does not filter
NVML devices or remap their identities. Select workload devices by UUID or PCI
bus ID in the consuming harness. MIG-specific attribution is not provided.

GPU and supported memory temperatures, clock-event reasons and most cumulative
reason durations default to 2 Hz. Hardware thermal and hardware power-brake
durations are disabled by default with 1 Hz rates. Enable and set rates through
[automatic metric configuration](metric-selection.md). Power draw is not collected.

## Application metrics

| metric | unit | notes |
|---|---|---|
| `scope.<name>.duration_ms` | ms | One wall-clock sample at valid scope completion while its recording remains active. It does not synchronize the GPU. |
| `rate.<name>.interval_ms` | ms | From the second `frame_tick` onward while collecting. A batch divides the elapsed interval evenly across `count` samples, all stamped at that tick. The summary adds `hz = n * 1000 / sum(interval_ms)` when the retained sum is positive. |
| Caller-named `Counter` | caller's | Defaults to gauge kind; use an explicit kind for cumulative counters. |

Applications define which event is a frame. `frame_tick` records application
cadence; the standalone `FrameRate` utility computes frames divided by summed
selected durations without recording a metric. It does not automatically publish
an FPS series. With decimation, exported `hz` is based on retained intervals.
Session selection uses sample timestamps, not partial durations crossing a boundary.
See [lifecycle and timing](lifecycle-and-timing.md).

## Hardware record

One object, `hardware`, inside every export and also available on its own from
`hardware_info()` before `init()`.

| block | contents |
|---|---|
| `os` | `id`, `version_id`, `pretty_name` from `/etc/os-release`; `kernel`, `arch`, `hostname`, `boot_id`, `uptime_s` |
| `cpu` | `model`, `logical_cores`, `physical_cores`, `sockets`, `affinity_cores`, `effective_cores`, `governor`, `node` (Linux only: `capacity_cores`, `capacity_basis`: `cgroup_cpu_max`, `cgroup_cpuset`, `sched_getaffinity` or `logical_cores`, `cgroup`, `logical_cores`) |
| `memory` | `total_bytes`, `available_bytes` (MemAvailable; free plus inactive pages on macOS), `free_bytes`, `swap_total_bytes`, `hugepages_total`, `effective_limit_bytes`, `effective_available_bytes` |
| `container` | `in_container`, `runtime`, `cgroup_v2`, `cgroup_version`, `cgroup_path`, `cpu_max_cores`, `cpuset_cores`, `memory_max_bytes`, `memory_high_bytes`, `memory_current_bytes`, `memory_peak_bytes` |
| `gpus[]` | `index`, `pci_bus_id`, `name`, `uuid`, `total_memory_bytes`, `compute_capability`, `pcie_gen`, `pcie_width`, `persistence_mode`, `accounting_mode`, `gpm_supported`, `utilization_source`, `nvml_utilization_status`, `nvml_utilization_error`, `driver_model`, `mig_mode`, `mig_instances[]` (`gi`, `ci`, `index`, `uuid`, `total_memory_bytes`, `series_prefix`) |
| `software` | `ovperf_collector`, `driver`, `nvml` |
| `gpu_devices` | `selection_mode`, `inventory_complete`, `inventory_count`, `device_limit`, `diagnostic`, `requested[]`, `devices[]` (`id`, `identity_kind`, `identity_stable`, `nvml_index`, `uuid`, `pci_bus_id`, `series_prefix`) |
| `capability` | `nvml`, `nvml_error`, `gpu_discovery`, `gpu_discovery_error`, `gpm`, `gpu_utilization_source`, `cpu_frequency`, `cpu_frequency_source`, `system_cpu`, `process_cpu_allowance_source`, `process_io`, `process_io_source`, `process_io_storage_bytes`, `process_io_transfer_bytes`, `process_tree`, `cgroup_limits`, `job_object_limits`, `nvtx` |
| `provenance` | `gpu_count`, and one string for each of these environment variables that is set: `platform_type` (`OVPC_PLATFORM_TYPE`; when it is unset, the older spellings `OMNIPERF_PLATFORM_TYPE`, then `PLATFORM_TYPE`; the first of these that is set decides, and set to an empty value it records no `platform_type`, except on Windows, where an empty value counts as unset), `machine_kind`, `machine_os`, `machine_driver` (`MACHINE_KIND`, `MACHINE_OS`, `MACHINE_DRIVER`), `ci_project_path`, `ci_pipeline_id`, `ci_job_id`, `ci_job_name`, `ci_commit_sha`, `ci_commit_branch`, `ci_runner_description` (`CI_PROJECT_PATH`, `CI_PIPELINE_ID`, `CI_JOB_ID`, `CI_JOB_NAME`, `CI_COMMIT_SHA`, `CI_COMMIT_REF_NAME`, `CI_RUNNER_DESCRIPTION`), `rank`, `local_rank`, `world_size` (`RANK`, `LOCAL_RANK`, `WORLD_SIZE`), `cuda_visible_devices`, `nvidia_visible_devices` (recorded also when set to an empty value) |

A null limit field can mean unlimited, unsupported or unreadable; the export
does not distinguish all those cases. Do not interpret it as zero or assume a
verified unlimited allowance.

Linux records `hardware.benchmark_settings` once per recording. For example,
`"cpufreq_governors":{"powersave":"0-3","performance":"4-7"}` groups the
observed process's allowed logical CPUs by their frequency governor.
`idle_governor` and `clocksource` are the kernel's selected names.
`hardware.cpu.governor` continues to report CPU 0.

Set `OVPC_BENCHMARK_DETAILS=1` before `start_collection()` to also record
`numa` (the process leader's allowed CPUs, allowed memory nodes and distinct
mapping policies) and `gpu_irq_effective_cpus` (the union of effective MSI/MSI-X
IRQ CPUs per selected GPU PCI address). An unreadable setting is `null`. An
empty GPU map means the inventory is empty or GPU collection is disabled.

Before a recording, hardware queries return current settings. Once started,
all run and session exports use the recording's start values. At stop, only
fields that differ are added under `changed_at_stop`. A later export retains
these values even if the harness has restored the machine. The two reads show
endpoint differences and cannot detect a temporary change between them.

`gpu_discovery` describes initialization-time NVML enumeration: `ready` (all
reported devices opened), `empty` (successful enumeration of zero devices),
`partial` (some handles or the inventory limit prevented complete enumeration),
`failed` (no usable inventory), or `disabled` (`init(gpu=False)`). `gpus` lists
opened devices, with their count in the existing `provenance.gpu_count` field.
`gpu_discovery_error` records discovery failures.
`capability.nvml` alone only establishes that NVML initialized successfully.
Discovery does not establish CUDA visibility, PID activity, or metric support,
and does not track later hotplug. CPU collection can continue without a GPU.

`memory.total_bytes` is the host's even inside a container, because
`/proc/meminfo` is not namespaced. `effective_limit_bytes` and
`effective_available_bytes` fold in `memory.max` and `memory.current` and are
what a consumer should size against.

Capability data is probed at runtime and can depend on selection. In particular,
`nvtx` reports the collector gate rather than proof of a captured trace, and
`gpm_supported` may be null when support has not been probed. Hardware metadata
is separate from the selected time-series catalog.
