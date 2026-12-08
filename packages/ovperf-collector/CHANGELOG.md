# Changelog

## 0.5.0

- Add an `ovperf-collector` command for Linux benchmark settings, metric
  discovery, and one-shot metric snapshots, with text and JSON output.

- Record Linux CPU governors and the kernel clocksource at recording boundaries.
  Enable `OVPC_BENCHMARK_DETAILS=1` to include NUMA placement and GPU IRQ affinity.
- Serialize JSON numbers with the C numeric locale while preserving the
  application's locale. Count Linux guest CPU time once in system and allowed-CPU
  utilization, including the standalone system CPU counter API.
- Include complete license and attribution texts in CMake SDK installations
  from both package archives and the public source snapshot.
- Use a strict Dispatch timer for macOS sampler wakeups to limit timer
  coalescing, with native condition waits after fork or if a timer is unavailable.
- macOS native collection requires macOS 15.0 or newer on Apple silicon
  (arm64). Source builds, direct CMake builds and wheel tags enforce this
  floor. Individual IOReport observations still depend on the chip layout
  and available private driver interfaces. Include vendored-code provenance
  documentation in source distributions.
- Use SPDX license metadata with setuptools 77 or newer. Remove an overwritten
  GPU timestamp assignment and make empty snapshot handling explicit on every
  native platform, preserving the empty snapshot's JSON result.

- The minor version changes. The Python wrapper loads a native library of its
  own major and minor version, so a 0.5 wrapper refuses a 0.4 library. A CMake
  consumer of the SDK requests `find_package(ovperf_collector 0.5 CONFIG
  REQUIRED)`; a request for 0.4 does not match 0.5.0.
- Add the opt-in `cpu.node.utilization_ratio` and `hardware.cpu.node`: the node's
  CPU usage over its capacity, which in a container or Kubernetes pod with a CPU
  quota or restricted cpuset is that cgroup against its limit, not the machine.
- A CPU quota on an ancestor cgroup now bounds `effective_cores` (a process in a
  pod's unlimited child cgroup shares the pod's quota). Where such a quota exists,
  `cpu.process.utilization_ratio`, `cpu.cgroup.utilization_ratio` and
  `effective_cores` are now over the quota rather than the machine's cores, so
  they read higher than with 0.4.x for the same workload: compare CPU ratios
  between 0.4.x and 0.5.0 only on hosts without an ancestor quota, or compare
  cores busy (ratio × `effective_cores`). Hosts without one are unchanged.
- Add the opt-in `gpu.mig.memory.used_bytes`: each MIG instance's used memory as
  `gpu.<device>.mig<k>.memory.used_bytes`. Name the instances (`index`, `uuid`,
  `total_memory_bytes`, `series_prefix`) in `mig_instances[]`.
- `cpu.node.utilization_ratio` and `gpu.mig.memory.used_bytes` appear in a
  snapshot's `selection` only when they are enabled; a default snapshot does
  not list them.
- Add native macOS collection on Apple silicon through the existing Python, C
  and C++ APIs: process and system CPU, reaped-child CPU, resident memory and its
  peak, thread count, process tree, storage I/O bytes, available system memory
  and the hardware record. The Apple GPU's utilization is its active
  residency, the share of an interval spent in a powered performance state,
  and its clock the mean frequency of those states, both from IOReport
  (`utilization_source` `ioreport`); in-use memory comes from the IORegistry
  and this process's GPU memory from its task ledger. CPU frequency is the
  mean hardware clock of each core's cluster while active since the previous
  read, also from IOReport (`cpu_frequency_source` `ioreport`): the state the
  cluster ran in, and for the highest states, which the hardware channel does
  not count, the state that was requested. These are interval means: the
  sampler reads the GPU's about once a second and closes the open interval
  when a recording stops, the shortest interval asked for is 50 ms (none shorter
  than 45 ms is reported), so the CPU clocks are read at most 20 times a
  second, a fresh snapshot measures from the previous fresh snapshot, and a
  summary's mean weighs each value by the length of its interval. NVML-only GPU series, cgroup limits, RSS
  splits and logical I/O transfer counters remain unavailable. macOS source
  builds on Apple silicon now compile the native library through CMake and fail without a
  compiler instead of installing timing-only, and their wheels carry the C/C++
  SDK. `OVPC_MACOS_IOREPORT=OFF` builds a library that neither loads nor names
  the IOReport library; the CPU frequency series and the GPU's utilization and
  clock are then unavailable. Python
  `process_start_time()` stays `None` on macOS. The overhead and per-source
  cost benchmarks build and run on macOS, where the overhead benchmark has an
  `--all-metrics` stress profile. The 0.5.0 release adds a macOS 15.0+ arm64
  wheel to the Linux x86-64, Linux ARM64 and Windows x64 wheels, and includes
  a collector-only source snapshot. See docs/platforms.md.

- Changed behavior: on Linux the Python wrapper loads its own
  `libovperf_collector.so.0` before a copy on `LD_LIBRARY_PATH` or in the
  system library folders, so an older build of the same minor version no
  longer replaces the installed one; a copy a host application already loaded
  is still shared. When `OVPC_LIBRARY` is set it is the only library tried,
  and one that fails to load raises `ImportError` instead of falling back to
  another copy.
- Changed behavior: invalid Python arguments are refused instead of wrapping.
  `init(max_samples=...)` outside 0 to 2**32 - 1 or not an integer, a flush
  interval outside 0 to 2**64 - 1, and a path containing a NUL raise before
  `init()` takes a reference. When the flush cannot be set up after a
  successful initialization, `init()` releases its reference and returns that
  status. `export()`, `Session.export()`, `set_auto_flush()` and
  `init(flush_path=...)` accept `str`, `bytes` and `os.PathLike` paths.
- Changed behavior: a `Session` that never began, or failed to begin at the
  256-session limit, returns `{}` from `summary()` and `run()` and -3 from
  `export()` without writing a file; it used to select the whole run. On a
  platform without a native library, `Session.export()` stays the no-op that
  returns success, like `export()`.
- Changed behavior: a flush path of 512 bytes or more, or a typed path with an
  embedded NUL, returns `OVPC_API_ERROR_INVALID_ARGUMENT` instead of being cut
  short, and `OVPC_CONFIG_MAX_SAMPLES` above `UINT32_MAX` is an invalid entry
  instead of wrapping (2^32 wrapped to "keep every sample"). A typed flush path
  without an interval is kept for `ovpc_flush_now()`.
- Changed behavior: the C++ `run_json()`, `summary()` and `hardware_info()`
  helpers grow their buffer with the document and throw
  `ovpc::DocumentSizeError`, which derives from `std::runtime_error`, when it
  still outgrows the buffer; during a long recording at 50-100 Hz they
  returned an empty string.
- The run document's `init` anchor is taken at the origin of run timestamps;
  it was taken after the sources opened, so joining run times with other clocks
  was off by the setup time (for example NVML initialization).
- JSON exports are valid UTF-8 when a stored label was cut inside a multibyte
  character: each byte that does not start a complete, well-formed UTF-8
  character, such as the remaining bytes of a cut character, becomes U+FFFD.
- `OVPC_PLATFORM_TYPE` sets `provenance.platform_type`; `OMNIPERF_PLATFORM_TYPE`
  and `PLATFORM_TYPE` remain accepted when it is unset.
- `export_parquet()` raises the `ImportError` of an installed pyarrow that
  cannot be imported (for example pyarrow 14 or 15 beside numpy 2) instead of
  reporting pyarrow as missing. Its columns keep the same types in an empty
  run, and its metadata adds the clock `anchors`, `sampling` and each series'
  `seen` and `stride` (`series_retention`).
- Adding the collector to a CMake project with `add_subdirectory` no longer
  sets the parent project's build type to Release.
- Native wheels carry the native library's build inputs in
  `ovperf_collector/sdk/source`, laid out as in the source tree: `c/src`,
  `c/include`, the vendored NVTX headers in `third_party` with their license,
  and `tools/nvml_header.py` with its pin `tools/nvml_header.json`, never the
  NVML header. The new `native_source_dir()` returns that folder, or the
  project folder of an editable install, so code built from the collector's
  sources needs no source checkout.
- Documentation: long-run retention with `max_samples`, the `spawn` start
  method for `multiprocessing` children of a process collecting GPM, checking
  `SUPPORTED` before relying on output files, and that the log callback
  receives no events in this release: an automatic flush's failure is not
  reported, and `flush_now()` (`ovpc_flush_now()`) returns a flush status. The
  package's own tests skip those that need `psutil` or pyarrow when they are
  not installed.

## 0.4.8

- Preserve matched OFF/ON/control blocks in the host overhead benchmark so
  shared speed drift does not become an apparent regression; existing budgets
  and the fail-closed control-noise policy remain unchanged.

- Restore the Python decorator configuration lock after fork, preserving the
  inherited modes, timing callback, and configuration-freeze state.
- Load decorator support on first API access so consumers that do not use it
  avoid its import-time memory cost.
- Add `OVPC_ENABLE_INSTRUMENTATION=0` to remove C/C++ annotation macros without
  argument evaluation, plus `OVPC_CATEGORY` and a no-runtime-link CMake target.
  Explicit region APIs and the shared collector ABI remain unchanged.
- Add startup-only Python `configure` and `profile` decorators. Each function
  uses the intersection of global and per-function modes; disabled functions
  remain unchanged. Configuration freezes on first decoration. Timing callbacks
  inherit the application default or use a per-function override, while enabled
  synchronous calls use independent regions for recursion and concurrency.
- Fix concurrent native Counter caches, NVTX domain lifetime races,
  and initialization/automatic-flush ownership. Repair
  standalone hardware-probe allocation failure and fork lock handling.
- Serialize direct JSON exports and flush publication without making blocked
  direct output hold collector state or prevent a FIFO reader from being forked.
  Defer busy automatic publication to the next scheduled interval while retaining
  recorded data. Preserve direct-export file permissions and link semantics.
- Cache NVTX backend domains by name across collector restarts so emission does
  not acquire lifecycle or registration locks. Preserve per-initialization domain
  slots and full backend counter IDs without retaining a counter history.
  Keep inactive and permanently failed C++ Counter calls from repeatedly registering.
- Retry transient Windows explicit flush replacement failures with a bounded
  delay, retaining the previous complete file and reporting persistent I/O
  failures. Periodic flush makes one attempt without retry sleeps.

### Known issues

On Linux, using ovperf-collector in a child created by direct fork while the
parent is collecting GPM metrics is unsupported and may hang during shutdown.
Launch a fresh process via fork+exec and initialize the collector in that process.

## 0.4.7

- Fix Linux GPU initialization and shutdown hanging when NVML forks a helper
  while the calling thread owns collector lifecycle locks. Preserve parent
  ownership and independent initialization in forked children.
- Keep application and NVML helper fork handlers in one lock order, including
  callback and category state. Add bounded fork/exec regressions covering
  repeated initialization, shutdown, and independent child initialization.

- Include C/C++ headers, relocatable CMake targets, and a Windows import library
  in every Linux and Windows wheel, including local source builds. No SDK
  opt-in is required, and native build failures are fatal on both platforms.
- Add calling-thread names in C, C++, and Python without a new runtime dependency.
- Add independent timing, recording, and NVTX category filters with dotted
  library/subsystem prefixes and exclusion rules.
- Add caller-owned regions, C++ RAII and function macros, and Python contexts
  with lazy labels. Preserve existing Timer, Scope, and Range behavior.
- Reduce region overhead with in-place native state, shared recording clocks,
  cached Python bindings and fixed labels, and fewer calls for disabled regions.

## 0.4.6

- First version published on PyPI: wheels for Linux x86-64, Linux ARM64 and
  Windows x64. The Windows DLL is Authenticode-signed.
