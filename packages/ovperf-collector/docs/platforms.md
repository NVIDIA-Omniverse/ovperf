# Platforms and metric sources

Native collection supports Linux x86-64/AArch64, Windows 10 or newer x64 and
macOS 15.0 or newer on Apple silicon (arm64). Windows and macOS use the same Python API, C ABI,
C++ headers, lifecycle, metric selection, snapshots, and JSON/CSV/Parquet formats.
A missing native library on any of them raises an installation error. An Intel
Mac, and an x86_64 Python running under Rosetta, are unsupported platforms: the
package installs without a native library, and the entry points do nothing or
report an error; see [lifecycle](lifecycle-and-timing.md).

Linux release wheels require glibc 2.35+ and use
`py3-none-manylinux_2_35_x86_64` or `py3-none-manylinux_2_35_aarch64`.
Ubuntu 22.04+ meets that floor.
The wheels do not support glibc 2.34 distributions (RHEL 9 and derivatives or
Amazon Linux 2023), Ubuntu 20.04, or musl-based Alpine. Windows retains
`py3-none-win_amd64`. All require Python 3.10+.
From 0.5.0, macOS release wheels use `py3-none-macosx_15_0_arm64`. Local source
builds produce `py3-none-macosx_<target>_arm64` wheels.
A universal2 interpreter's build is tagged for the architecture
it ran as: `_arm64` with the library, `_x86_64` (an Intel Mac or Rosetta)
without one, never `universal2`. The library's minimum macOS is chosen as
the tag is: at least 15.0, raised by the building interpreter's deployment target
or `MACOSX_DEPLOYMENT_TARGET`, at the tag's major-version granularity. An explicit
target below 15.0 or an invalid version is rejected. Direct CMake builds default
to 15.0 and reject a lower `CMAKE_OSX_DEPLOYMENT_TARGET`; a build for arm64 uses
a native arm64 Python, not Rosetta. CMake applies this policy to the target
system, including when a toolchain file selects it, rather than the build host.
When included with `add_subdirectory`, the collector preserves the parent's
deployment-target cache and other targets. An unset target defaults to 15.0
only within the collector directory; an explicit target below 15.0 is rejected
instead of raised. A parent's target of 15.0 or newer is retained.

The 15.0 deployment minimum is separate from the OS versions exercised at
runtime. Native collection has been run on the following environments:

| macOS version | Hardware | Runtime coverage |
| --- | --- | --- |
| 15.8 | Apple M4, physical | CPU and process metrics, IOReport CPU/GPU clocks and GPU utilization, Metal load, and exports |
| 26.7.1 | Apple M3 Pro, physical | CPU and process metrics, IOReport CPU/GPU clocks and GPU utilization, Metal load, and exports |
| 15.8.2 | arm64 virtual machine | Native interfaces and Python integration; no physical IOReport clock coverage |

macOS 15.0 itself has not been exercised on physical hardware. A deployment
target does not establish runtime coverage for every OS update or chip. Actual
sampling intervals also depend on scheduling, as described below.

The minimum OS applies to the native library. Individual observations also need
the corresponding OS/driver interface and supported device layout. In particular,
an OS version alone does not establish IOReport support: virtual machines,
unknown chip layouts and changed private interfaces can leave CPU/GPU clocks
and GPU utilization unavailable. Capability fields and each observation's
`available` flag describe that at runtime. No measured zero is substituted.

RSS remains resident memory and excludes compressed pages; it is not a process
footprint. IOReport interval means also cannot be reconstructed exactly from
exported values after samples have been dropped. These definitions are unchanged
by the OS support floor; see the source and timing details below.

| Measurement | Linux | Windows | macOS |
| --- | --- | --- | --- |
| Process CPU seconds | `/proc/self/stat` | `GetProcessTimes` | `getrusage`, including reaped children |
| Process CPU ratio | CPU seconds / wall time / allowance | CPU seconds / wall time / affinity cores | CPU seconds / wall time / online cores |
| Whole-host CPU | `/proc/stat` | `GetSystemTimes`; kernel time includes idle | `host_processor_info` per-processor ticks of 10 ms: sampled faster than a few times a second, the ratio moves in steps |
| RSS / peak RSS | procfs | Working set / peak working set | Mach task resident size / `resident_size_max` |
| Process tree / threads | procfs | Toolhelp snapshots and held process handles | `proc_listchildpids` and `proc_pid_rusage` with start-time identity / `proc_pidinfo` |
| Available physical memory | `MemAvailable` | `GlobalMemoryStatusEx` | Free plus inactive pages from `host_statistics64` |
| CPU frequency | cpufreq, then cpuinfo | `CallNtPowerInformation`: OS-reported current MHz, not cycle-measured turbo frequency | IOReport cluster performance states: each cluster's mean hardware clock while active since the previous read |
| Storage I/O bytes | `read_bytes` / `write_bytes` | Unavailable | `proc_pid_rusage` disk I/O bytes |
| Logical I/O transfer bytes | `rchar` / `wchar` | `GetProcessIoCounters`: cached, file, network, and device transfers | Unavailable |
| GPU and NVTX | NVML / NVTX3 | Driver `nvml.dll` / NVTX3 | IOReport GPU performance states (utilization, clock), IOAccelerator in-use memory and the task graphics ledger, no NVML / NVTX3 without an Nsight target |

Windows does not report Linux storage `read_bytes`/`write_bytes`, anonymous/file/
shared RSS splits, reaped-child CPU, cgroup limits, Linux free-page/hugepage counts,
or swap capacity. Selected unsupported observations have `available=false` and
`value=null`; no measured-zero substitute is used. Enable logical I/O explicitly:

```python
ovperf_collector.init(metrics={"process.io.rchar_bytes": True,
                              "process.io.wchar_bytes": True})
```

`read_cpu_seconds()` returns only `user` and `system` on Windows. The C entry point
returns NaN for child outputs. Windows container identity is unknown
(`null`); job-object resource limits are not measured. Hardware effective memory
describes host physical headroom, and effective CPU cores describe affinity,
not Windows job limits. Capability fields record these sources and limitations.
On hosts with multiple processor groups, process/system CPU ratios and frequency
are unavailable; cumulative own-process CPU seconds and memory still work.

macOS does not report anonymous/file/shared RSS splits, logical I/O transfer
counters, cgroup limits or hugepage counts; selected observations are
`available=false` with `value=null`, as on Windows. CPU frequency, GPU
utilization and the GPU clock come from IOReport; see
[Apple silicon clocks](#apple-silicon-clocks-on-macos). NVTX calls remain valid
no-ops without an injection library. `in_container` is `false` and `cgroup_version` is 0: macOS
processes run in no cgroup, and Docker is not a macOS deployment target.
macOS has no CPU affinity mask that confines a process, so `affinity_cores`, the
effective cores and every CPU ratio's denominator are the online CPU count
(`process_cpu_allowance_source` is `online_cpu_count`). Background QoS (for
example `taskpolicy -b`, some launchd jobs and CI agents) still keeps work on
the efficiency cores, so a process ratio well below 1 does not by itself mean
idle capacity. CPU seconds and ratios count performance and efficiency cores
alike; `sysctl hw.perflevel0.physicalcpu` and `hw.perflevel1.physicalcpu` give
the split. The sampler uses a strict Dispatch timer to signal a native condition
variable and limit macOS timer coalescing. It does not raise thread priority or
change process or service policies. Shutdown cancels the timer and waits for its
callbacks before releasing their storage; the collector owns no timer file
descriptor that could be reused by the application.

Dispatch can add process worker threads, which are included in
`process.threads_count`; they are not application workload threads. The extra
count varies with other Dispatch users and the system's worker pool, whose
threads can outlive a recording or collector shutdown.
After a parent loads the collector library, a fork child's sampler initializes
with native condition waits and does not use the inherited Dispatch runtime. Native waits
also cover timer allocation failure. In these fallback cases, macOS can coalesce
timeouts well beyond the requested interval, especially in service processes.
An exec starts a fresh runtime with strict timers available again. Stop signals
interrupt either wait, and deadlines use the same uptime clock as sample
timestamps. Requested rates remain best effort under scheduling or collection
delays; inspect sample timestamps when cadence matters. Reaped-child CPU has
the Linux `cutime`/`cstime` meaning.

Memory and I/O keep their names with these macOS meanings:

- Resident size is the task's resident pages, the RSS that `ps` and psutil
  report. Pages the memory compressor holds, or that are swapped out, are not
  resident: under memory pressure RSS falls without the process freeing
  anything, and it reads lower than the memory footprint Activity Monitor and
  `top` show. The peak is the kernel's high-water mark of the same quantity.
- Darwin has no `MemAvailable`. `system.memory.available_bytes` is free plus
  inactive pages, the convention psutil follows. It is an upper bound: inactive
  pages include anonymous memory that must be compressed or swapped before it
  can be reused, so it reads higher than a Linux `MemAvailable` would. The
  kernel serves these statistics to other than Apple's own processes from a
  cache when they are requested more than a few times a second system-wide, so
  a selection faster than about 2 Hz repeats values.
- Storage I/O bytes are the physical bytes this process's threads submitted to
  block devices, counted when the I/O is issued. Page-ins and filesystem
  metadata are included; a read served from the page cache is not.
- Swap files grow on demand, so `swap_total_bytes` is `null`, as is
  `free_bytes` when the VM statistics cannot be read.

Process-tree members are limited to descendants this
user can inspect and, as on Windows, stay counted until they exit. XPC services
and applications started through launchd are children of launchd, not of the
process that asked for them, and are not part of its tree. Discovery
admits a process only while it is still the child of a re-verified member and
only if it started before the walk began, so a brand-new child joins at the next
refresh; each read checks a member's kernel start time, so a reused PID is never
counted. The
hardware record reports `os.id` `macos`, `kernel` as `Darwin <release>`, and
`boot_id` from `kern.bootsessionuuid`.

The collector's monotonic clock on macOS, including the `monotonic_raw` anchor
field, is `CLOCK_UPTIME_RAW` (`mach_absolute_time`). Darwin's own
`CLOCK_MONOTONIC` and `CLOCK_MONOTONIC_RAW` keep counting during sleep, while
Linux `CLOCK_MONOTONIC` and Python's `time.monotonic()` do not; sample, snapshot
and timer timestamps therefore compare directly with `time.monotonic()`.
libc++'s `std::chrono::steady_clock` reads `CLOCK_MONOTONIC_RAW` on macOS and
does count sleep, so a C++ caller that needs a timestamp on the collector's
clock uses `ovpc_monotonic_seconds()` or `clock_gettime(CLOCK_UPTIME_RAW)`.
Process creation comes from the kernel's
own `mach_absolute_time` and wall-clock records, with no correlation through the
current time.

Windows records the DNS hostname. Process creation comes from `GetProcessTimes`
and is correlated with the sampler's QPC clock, rather than using the unrelated
`GetTickCount64` uptime as a sample timestamp. A historical wall-clock adjustment
before initialization cannot be reconstructed from the process creation record.

Sampling uses a high-resolution waitable timer on Windows 10 1803 and newer,
without changing the system timer resolution. Older Windows 10 versions fall
back to an ordinary timer, which can limit fast sampling to the host timer tick
(often about 15.6 ms). Requested rates are best effort on every platform; inspect
actual sample timestamps when cadence matters.

GPU capabilities remain device/driver dependent. Under WDDM, NVML cannot always
report per-process GPU memory; its unavailable sentinel remains unavailable.
GPM, telemetry fields, clock-event counters, and memory queries are runtime probed.
Each GPU's `driver_model` records the current Windows model (`wddm`, `tcc`, or
`mcdm`), or `null` when the query is unsupported or unknown, including on Linux.
No CUDA toolkit, WMI service, administrative privilege, or Python dependency is
required by the collector runtime.

Metric configuration describes selection, not hardware support. For example,
`metrics={"*": True}` enables every catalog entry but cannot make a driver expose
an unsupported counter. Inspect each snapshot observation's `available` field
and the hardware `capability` object; a selected series with no recorded samples
must not be interpreted as measured zero. Capability keys for I/O, system CPU,
CPU allowance, and job-object limits have the same schema on all three
operating systems, with `null` for concepts that do not apply.
`process_cpu_allowance_source` lists the limits considered; `+cgroup_quota`
does not imply the quota is tighter than the process affinity mask.

### Apple GPU on macOS

There is no NVIDIA driver or NVML for Apple silicon. `capability.nvml` is `false`
with the reason in `nvml_error`, and the Apple GPU is discovered through IOKit
instead: `gpu_discovery` is `ready`, and each accelerator that publishes driver
statistics appears in `hardware.gpus[]` with its name (for example `Apple M3 Pro`)
and `utilization_source` `ioreport`. PCI location, UUID, dedicated memory,
compute capability, PCIe, persistence, accounting and GPM fields are `null`, and
`mig_mode` is -1; device selectors (NVIDIA UUIDs or PCI addresses) cannot match
it. The series carry their catalog names with these definitions:

- `gpu.<index>.utilization_ratio` is the GPU's active residency: the share of
  the interval since the previous read that the GPU spent in a powered
  performance state, from IOReport (next section). It is the figure
  `powermetrics` reports as the GPU's active residency, which tools such as
  asitop and macmon show as GPU usage. It is not NVML's duty cycle, and it is
  not the driver's busy percentage: the GPU stays powered for a while after
  its work ends, so a desktop that the driver calls 30% busy reads about 50%.
  A saturating Metal compute kernel reads 100%.
- The driver's own "Device Utilization %", which Stats and nvtop show, is not
  used. A read returns the unweighted mean of the values the driver published
  since the previous read by any process, and zero when it published none; on
  an M3 Pro it publishes every 8 ms under load and every 60 ms to 0.6 s
  otherwise. A load busy 30% of the time, 47% with the desktop's own work, read 37%
  at 50 ms intervals, 41% at 100 ms, 65% at 500 ms and 94% at one second, and a
  second reader left the first with zeros. The active residency of the same
  load read 66-68% at every interval from 0.1 s to 2 s.
- `gpu.<index>.clock_sm_mhz` is the GPU's mean clock while powered over the
  same interval. Apple GPUs have no SMs; the series keeps its catalog name. An
  interval the GPU spent entirely powered off has a utilization of zero and no
  clock sample.
- Both are means over an interval, read by the sampler about once a second:
  at a sampling cadence each read of the GPU's states costs up to about 2 ms of
  CPU time in the GPU driver, and a mean loses nothing by being read less often. A
  one-hertz selection is read at every tick. A faster one is read at its first
  tick 0.95 s or more after the previous read, so between 0.95 and two seconds
  apart: every 1.8 s at 1.1 Hz, every second at 10 Hz, every 0.95 to 1 s at
  20 Hz or faster. One read closes the interval of both series, so each takes the
  value of every read: selected at different rates, both are recorded at the
  faster one. Stopping a recording closes the open interval, so a recording
  shorter than a second still has one value and a longer one is covered to
  its end; a remainder shorter than 45 ms, just after a scheduled read or in a
  recording that lasted no longer, is not reported. The interval opens at the
  sampler's first read, a few milliseconds after the start, so a recording
  has no value unless that read came 45 ms or more before its end.
- The device manifest (`gpu_devices`) keeps its schema names: `selection_mode`
  `nvml_all` means every discovered device and `nvml_index` is the device's
  position, although NVML is not involved.
- `gpu.<index>.memory.used_bytes` is the driver's "In use system memory":
  unified system memory the GPU holds in use for all its clients. Memory is
  counted once the GPU has used it, so a buffer that was only allocated, or
  only written by the CPU, is not in it. It is a level, read at its selected
  rate. There is no device total or reserved carve-out, so
  `total_memory_bytes` is `null` and `memory.reserved_bytes` stays
  unavailable. Reading it takes the driver's pending "Device Utilization %"
  from tools that show that value, so Stats or nvtop read low or zero while a
  recording runs.
- `gpu.<index>.process.pid<PID>.memory_bytes` exists only for this process: its
  graphics-tagged memory from the task ledger, which is resident, nonvolatile
  memory counted in the process footprint. Pages the memory compressor holds
  are not in it. The IORegistry names the other GPU clients, but nothing gives
  their memory to an unprivileged reader, so `process.query_status_code` is 2
  (partial), the compute and graphics status codes are -1 (no NVML entry
  point), and attributed and residual memory stay unavailable. `active_count`
  is 1 while this process holds GPU memory.
- NVML's memory duty cycle, duty-cycle companions, GPM metrics, clock-event
  reasons and temperatures have no Apple source and stay unavailable; no
  telemetry status series is recorded.
- A virtual machine's paravirtual GPU publishes in-use memory but no
  performance states (for example a GitHub-hosted macOS runner): `utilization_source` is
  `none`, and utilization and the clock stay unavailable.

### Apple silicon clocks on macOS

No public interface reports an Apple silicon clock (`hw.cpufrequency` is
absent). IOReport, the private library behind `powermetrics`, does without
privilege. Drivers publish cumulative residency for each state of a channel
and every subscriber takes its own differences, so one reader never disturbs
another.

- The cores of a cluster share one clock. The power manager publishes each
  cluster's performance states ("CPU Complex Performance States": the states
  it ran in as channels `ECPM`, `PCPM` and, for a second performance cluster,
  `PCPM1`, and the states macOS requested as `ECPU`, `PCPU`, `PCPU1`), the
  GPU driver publishes the GPU's ("GPU Performance States", channel `GPUPH`),
  and the power manager's IORegistry node lists each state's frequency
  (`voltage-states1-sram` and `voltage-states5-sram` for the efficiency and
  performance clusters, `voltage-states9` for the GPU).
- A value is the residency-weighted mean frequency of the active states over
  the interval since the previous read: what the cluster or GPU ran at while
  it was running, not an instantaneous reading. Idle (`IDLE`, `DOWN`) and
  powered-off (`OFF`) time is excluded.
- `cpu.frequency_mhz.core<N>` is the clock of logical CPU N's cluster; every
  core of a cluster reports the same value. The device tree places each
  logical CPU in a cluster (`cluster-type`, `logical-cluster-id`), and the k-th
  channel of a core type is that type's k-th cluster in that order. A cluster
  idle for a whole interval has no value, and `min`/`mean`/`max` cover the
  cores of the clusters that have one.
- Each cluster has two channels. The hardware one (`ECPM`, `PCPM`, `PCPM1`)
  holds the state the cluster ran in. That is below the requested state when
  several cores are busy: on an M3 Pro six busy performance cores request
  4056 MHz and run at 3576 MHz. The requested one (`ECPU`, `PCPU`, `PCPU1`)
  holds the state macOS asked for.
- The hardware channel does not count the time a performance cluster spends
  in its highest states, which it reaches only with one or two cores busy:
  with one busy core on an M3 Pro it accounts for about a tenth of the
  interval, at 3576 to 3624 MHz, while the core runs at 3960 to 4056 MHz. The
  requested channel covers the whole interval, so the time the hardware
  channel leaves out is taken from the highest states that were requested. A
  cluster that was busy therefore has a clock in every interval.
- Measured against cycles counted in 50-microsecond bursts on a busy
  performance core of an M3 Pro, the reported clock was between 0.3% low and
  1.0% high with one busy core, up to 2.4% high with exactly two, and 0.0% to
  0.5% high with three to six. With two busy cores the uncounted time runs at
  3960 MHz and is reported at the requested 4056 MHz, which is the largest of
  those figures. The hardware channel alone reads about a tenth low with one
  busy core.
- The per-core channels ("CPU Core Performance States") are requests too and
  are not used.
- Layouts this library maps: efficiency and performance clusters with the
  channel and table names above, the layout of the M1 to M4 families other
  than the Ultra. A two-die chip (`DIE_0_PCPM` on an Ultra) and a chip with a
  third core type or its tables elsewhere (M5 Pro and Max) report no CPU
  frequency: `cpu_frequency_source` is `none`. The cycle-counter accuracy
  comparison above covers the M3 Pro only; it is separate from the M4 runtime
  coverage listed at the top of this page. The other layouts have no recorded
  physical-hardware accuracy comparison.
  The mapping, including two performance clusters, is tested with the device
  tree and the library scripted (`macos_ioreport_layouts`), which runs on a
  VM too.
- `capability.cpu_frequency_source` is `ioreport`, confirmed by subscribing
  once per process, since the layout checks need a subscription: every
  cluster must have both channels, with the same states.
  `OVPC_CPU_FREQ_SOURCE=none` turns the series off; `cpufreq` and `cpuinfo` do
  too, since neither exists on macOS. Turned off, the source is `none` and
  nothing is subscribed to find out; the probe runs at the first call that
  wants a source.
- One read gives every frequency series its value for the interval it
  closes. Selected at different rates, `min`, `mean`, `max` and the per-core
  series are all recorded at the fastest selected rate; none covers only the
  last part of a longer interval.
- The shortest interval asked for is 50 ms: over a few milliseconds a cluster
  passes through one or two states. A selection faster than 20 Hz is read 20
  times a second. A read that timer jitter brings up to 5 ms early is still
  taken, so no interval shorter than 45 ms is reported. Between reads the
  last value stays the latest one.
- The first read of a recording comes on the first sweep of the fastest
  selected metric that is 50 ms or more after its start: after 0.1 s at the
  default rates, and after one period when every selected metric is slower
  than 20 Hz (a second at 1 Hz). Until then a `latest` snapshot has no clock.
  A recording that stops sooner still has the value its stop closes, unless
  it lasted less than 45 ms.
- The mean a summary reports for these series weighs each value by the
  length of the interval it is the mean of, whatever the spacing of the
  reads. An interval without a value, such as one a cluster spent idle, adds
  no weight to the value after it. A session's mean holds the values read
  inside the session, the first over the part of its interval that lies in
  the session; a value read after the session ends is not in it, though its
  interval began inside. A clock value is the mean while the cluster or the
  GPU was running, so the mean of a clock series is weighted by the length of
  the intervals, not by the time spent running. Percentiles are taken over
  the values. An export holds each value with the time of its read, not the
  length of its interval, so the mean of a series in which a read had no
  value is not what its samples alone give. Readings an application records
  under the name of one of these series are samples of it, and add no weight
  to the mean while the series also holds interval means.
- Starting a recording starts a new interval, so no value spans the gap
  between recordings. A start whose reading fails yields no value until the
  next reading has started one. The GPU is subscribed at initialization when its
  utilization or clock is selected, so `hardware_info()` before initialization
  never pays for it.
- A reading that holds no residency, or only what a reading 10 ms or more
  before it held, is as good as none: the interval stays open and the next
  reading closes all of it. Within 10 ms the counters may not have moved yet,
  so a recording that starts as another stops starts its interval all the
  same. One that holds none for a cluster is no start for that cluster: its next
  value comes two readings later, and `min`/`mean`/`max` cover the other
  clusters until then. An interval is reported only when it holds no more
  residency than the time that passed (half as much again, and 0.1 s, are
  allowed for the reads); one that holds more is dropped and the next reading
  starts over. A start that was not a reading of its own time can therefore
  add no more than that allowance to a value, never the time since boot.
- That comparison needs residency counted in ticks of the Mach clock, which
  the readings settle once. An interval of 10 ms or more between two readings
  settles it when it holds the time that passed, within a half (0.99 to 1.01
  of it on an M3 Pro at 100 ms). Residency counts something else when such an
  interval does not and the channel holds the time since boot neither at the
  interval's start nor at its end:
  a channel that covers all of the time holds it less the seconds its counter
  started after the clock (13 s for the CPU clusters and 8 s for the GPU on an
  M3 Pro, twelve days after boot and eight of them asleep). Intervals are then
  reported without the comparison. Until one or the other is seen, the
  comparison applies.
- Snapshots measure their own interval. A `fresh` snapshot reports the mean
  since the previous `fresh` snapshot, or since initialization, on a baseline
  the sampler does not share: it is fresh during a recording too, and it
  neither shortens nor depends on the sampler's interval. A snapshot sooner
  than 50 ms after the previous one keeps that one's value with `fresh=false`,
  because so short an interval says little. Between the sampler's reads a
  `latest` snapshot keeps the last recorded value with its age.
- Every symbol is resolved at run time. The frequency tables (Hz or kHz,
  50 MHz to 10 GHz, CPU tables ascending, a zero only as the first entry), the
  channel names and the state names (`IDLE`, `DOWN`, `OFF`, `P<n>`,
  `V<m>P<n>`; one state per CPU table entry; GPU states beyond its table never
  occupied) are checked. So is the type of every value the library and the
  IORegistry return: a value of another type leaves no reader, or stops one
  that was reading, and is never used as the type it is not. Anything unexpected, including a macOS update that
  changes the private interface, leaves the series unavailable rather than
  guessed. A VM has no power manager and reports neither clock.
- Cost on an M3 Pro, at a sampling cadence: one CPU read takes about 3 ms of
  the sampler's CPU time on a quiet machine (2.4 to 3.3 ms) and about 1 ms
  under heavy load from other applications. The default 1 Hz therefore costs
  up to 0.3% of a core, and 20 reads a second 2% to 6%. One GPU read takes
  0.4 to 2.2 ms, again the most on a quiet machine (0.1 ms back to back,
  because the driver pays to refresh an idle GPU's counters), hence the
  one-second interval. Reading does not keep the GPU powered. Subscribing,
  with the first readings, adds about 10 ms to initialization.
- A build can leave the library out. With the CMake option
  `OVPC_MACOS_IOREPORT=OFF` (`OVPC_MACOS_IOREPORT=0` in the environment of a
  wheel build) the collector neither loads nor names it: CPU frequency and
  the GPU's utilization and clock are unavailable with source `none`, as on a
  VM, and every other series is unchanged. A wheel built either way has the
  same name and metadata: keep the two apart, and reinstall with
  `--force-reinstall` when switching.

### Collector overhead on macOS

Measured on an M3 Pro (macOS 26.7, Release build) with other applications
running.

- The application's frame time (`bench/overhead.c`, a 0.2 ms frame, collection
  off against on in matched blocks): with the default metrics the median frame
  time changed by -1.1% to +0.4% across eight runs, +0.03% at their median, and
  all eight passed the gate; with every metric at 10 Hz (`--all-metrics`) it
  changed by +0.04% to +0.7% across four runs, and all four passed. Under
  heavier background load the frame time itself steps by several percent in
  every arm alike, and a single run can then fail or be inconclusive by chance.
- The sampler's CPU time while the application idles, default metrics: about
  1% of one core on a quiet machine (0.95% to 1.05%), where the IOReport
  reads take longest, down to 0.3% under heavy load from other applications.
  Without the CPU frequency (`OVPC_CPU_FREQ_SOURCE=none`) it is 0.2% to 0.7%,
  and without GPU metrics 0.2% to 0.5%. Every metric at 10 Hz: 1.3% to 4%.
  Wakeups follow the sampling rate (10 a second); CPU clocks selected faster
  than the other metrics, or at a rate 20 Hz does not divide, add their own.
- Back-to-back calls in `bench/cost.c` understate this: a source called once per
  100 ms, as the sampler calls it, costs about ten times more (`proc.read` 12 us
  against 100 us, the GPU memory read 14 us against 145 us). Its cadence section
  times calls that way, and its default-sampler total (0.3% to 1.0% of a core)
  matches the measured CPU time. The CPU clocks are timed only there: a read
  sooner than 45 ms after the previous one is declined.
- Initialization takes about 10 ms with the IOReport sources, about 5 ms
  without GPU metrics and about 4 ms without the CPU frequency; starting a
  recording takes about 1 ms. The first initialization in a process also
  confirms the clock source for the hardware record, unless
  `OVPC_CPU_FREQ_SOURCE` turns it off, which takes about 6 ms more when the
  frequency series are not selected. It does so under the lock a `fork` waits
  for; a probe that first runs later is started over in a forked child, so a
  child never waits for one its parent left half done. The
  IOReport library itself is opened before that lock is taken: a `fork` holds
  the loader's lock first, and a library opened under the collector's lock
  would leave the two threads waiting for each other. NVTX opens the library
  named in `NVTX_INJECTION64_PATH` under that lock, in the first
  initialization that enables NVTX, as on every platform; see the fork
  limitation below.
- A child created by `fork` without `exec` can use the collector when the
  parent had one thread, or had used the collector before the fork. See
  [macOS fork limitation](lifecycle-and-timing.md#macos-fork-limitation).

## macOS build and installation

macOS builds use the system Clang from the Xcode Command Line Tools and the SDK's
CMake project, with CMake >=3.22 and Ninja as build requirements. As on Windows,
build failures are fatal: a missing compiler must not produce a wheel without
native collection. The library is `libovperf_collector.0.dylib` with install name
`@rpath/libovperf_collector.0.dylib`. An explicit `OVPC_LIBRARY` is loaded as
given, and an already loaded library is considered before the bundled copy.
Otherwise the bare library name matches only an image already in the process,
and system discovery accepts only absolute paths, because dyld and
`find_library` would also resolve a bare name against the working directory.

```bash
python -m pip install ./packages/ovperf-collector

cmake -S packages/ovperf-collector -B collector-build -G Ninja -DOVPC_BUILD_BENCH=OFF
cmake --build collector-build
ctest --test-dir collector-build --output-on-failure
```

These commands build and run the native C/C++ tests that are built for macOS,
the macOS host test among them. With the package and `pytest` installed,
`python -m pytest` in the package directory runs the Python suite:
`tests/test_multi_gpu_totals.py` and `tests/test_multi_gpu_tool_platforms.py`
also need `psutil`, the Parquet export tests are skipped without `pyarrow`,
and tests marked `gpu`, `mgpu` or `nsys` need the hardware or tool their
marker names in `pyproject.toml`. The
[SDK verifier](native-sdk.md#validation) builds C and C++ consumers against an
installed wheel.

Omit `-DOVPC_BUILD_BENCH=OFF` to build `bench/cost.c` and the
`bench/overhead.c` gate as well; `ctest` then runs the gate as `overhead_gate`.
The gate holds each measure to the larger of its budget and its own control's
noise, and exits 0 for a pass, 1 over budget, 2 when the machine is too noisy
for the result to mean anything, and 3 when the benchmark itself could not
run. On a shared machine the frame time steps by several percent between
blocks, which can tip one run either way. On a virtual machine frame times
vary by more than the budgets between identical runs, so the gate is
meaningful only on a physical Mac; a VM also has no power manager, so its
measurements exclude the IOReport clocks.

## Windows build and installation

Windows source builds require LLVM-MinGW UCRT x64 with CMake >=3.22 and Ninja.
MSVC is not a supported compiler for building this C core. Windows build failures
are fatal; a missing compiler must not produce a wheel without native collection.
Use a native C11 compiler; a C++ application can consume the DLL through the
installed C ABI and header-only C++ interface. Linux continues to use pthreads;
Windows synchronization uses Win32 primitives and needs no winpthreads DLL.

```powershell
$env:CC = 'x86_64-w64-mingw32-clang'
$env:CXX = 'x86_64-w64-mingw32-clang++'
python -m pip install .\packages\ovperf-collector

cmake -S packages/ovperf-collector -B collector-build -G Ninja -DOVPC_BUILD_BENCH=OFF
cmake --build collector-build
$env:PATH = "$pwd/collector-build;$env:PATH"
ctest --test-dir collector-build --output-on-failure
```

To build a `py3-none-win_amd64` wheel instead of installing in place, see
[Build a wheel with the SDK](native-sdk.md#build-a-wheel-with-the-sdk); install
the result with `python -m pip install --force-reinstall <wheel>`.

The DLL name is `ovperf_collector.dll`. `OVPC_LIBRARY` accepts an explicit path;
an already loaded DLL with that name is considered before the bundled copy so
C++, C, and Python can share one sampler. Windows file paths are UTF-8 at the
public C boundary and converted to UTF-16 for native filesystem calls.
Atomic flush replaces the destination only when Windows permits deletion sharing.
If another reader holds it without `FILE_SHARE_DELETE`, flush returns an I/O error
and preserves the previous complete file. Close the reader before retrying.

The tests that run on Windows cover the host backend, C++ examples, shared
C++/Python state, and the portable Python suite. The C tests that depend on procfs,
fork, ELF symbol interposition, and fake-NVML loading do not run on Windows.
The overhead and cost benchmarks run on Linux and macOS and are not ported to
Windows.

`tools/platform_ci.py` checks a Windows x64, Linux x64 or Linux ARM64 host
with one or two physical NVIDIA GPUs in one command: the native
C/C++ tests, a wheel built through the source distribution and installed in a
clean environment, the installed-wheel and SDK verifiers, and the common Python
test modules, including the real-GPU ones. It needs CMake, Ninja, `build` and
`uv`. GPU count and UUIDs are checked; skipped common tests are failures.

```bash
python packages/ovperf-collector/tools/platform_ci.py \
  --platform linux-x64 --gpus 1 --output /path/to/results-directory
```

The tool needs Python 3.11 or newer and, outside a Git checkout, `--revision`.
`--platform` is `windows-x64`, `linux-x64` or `linux-arm64`. With
`--compare <directory>` it checks instead that the results of all six
platform/GPU combinations in that directory passed the same tests at the same
revision. Linux-specific fault injection runs with the native tests on a
Linux host and is not among the tests compared across platforms; the tool runs
no sanitizer and no Nsight test.

The `multi_gpu_check.py`, `multi_gpu_in_process.py`, and `multi_gpu_perf.py`
validation tools require Linux process groups, procfs PID namespaces,
and pipe polling. They reject other OSes before starting collection or workloads.
Their pure report audits and comparison calculations are tested on Windows too;
this restriction does not affect the native GPU selection or collection API.
