# ovperf-collector

A small helper for collecting performance metrics in services that run without the Kit runtime.

Services that run outside the Kit runtime need a way to collect common
performance metrics. This library combines host and GPU observations with
timings and values supplied by your code. It provides a C core, a C++
interface, and Python bindings.

```mermaid
flowchart LR
    host["Host and GPU metrics"] --> collector["ovperf-collector"]
    service["Your service: scopes, sessions, counters"] --> collector
    collector --> query["Snapshots for live queries"]
    collector --> files["Recorded metrics: JSON, CSV, Parquet"]
    collector --> nsight["NVTX ranges and counters in Nsight Systems"]
```

See [multi-GPU collection and validation](docs/multi-gpu.md) for physical-device
selection, process-memory completeness, and generic workload validation.

The Python wrapper loads only a native library of its own major and minor
version.

## What it provides

- **Observe:** query selected metrics once, or sample them during a recording.
- **Measure:** time code scopes, group observations into named sessions, and
  record application counters and frame intervals.
- **Inspect:** export samples and summaries, or correlate measurements with an
  Nsight Systems capture.
- **Calculate:** use standalone timers, statistics, and frame-rate helpers
  without initializing the collector.

The service owns the workload, measurement boundaries, and KPI definitions.
The collector supplies observations and common arithmetic; it does not launch
workloads or infer when asynchronous GPU work finishes.

## Get started

Python 3.10 or later. Native collection supports Linux x86-64 and ARM64
(`aarch64`), Windows x64 and macOS 15.0 or newer on Apple silicon (arm64).
From 0.5.0, release wheels cover all four OS/architecture combinations.
Linux release wheels use
`manylinux_2_35` and require glibc 2.35 or newer (for example, Ubuntu 22.04+).
These wheels do not support glibc 2.34 distributions (RHEL 9 and derivatives
or Amazon Linux 2023), Ubuntu 20.04, or musl-based Alpine Linux.

Clone this repository and install the collector from its package directory:

```bash
git clone https://github.com/NVIDIA-Omniverse/ovperf.git
cd ovperf
python -m pip install ./packages/ovperf-collector
```

Run `ovperf-collector --help` for command-line queries. Use `settings` for
Linux benchmark settings, `metrics` to discover metric names, and `snapshot`
for a point reading. See the [command-line examples](docs/usage.md#command-line).

To build from source, run `python -m pip install .` from this package directory
with a C compiler installed: on Linux a C11 compiler (gcc or clang) and the C
library headers, on Windows LLVM-MinGW UCRT x64 (MSVC is not supported), and on
macOS the Xcode Command Line Tools (see `docs/platforms.md`). The build step
also downloads setuptools from PyPI, and on Windows and macOS CMake and Ninja. To run the package's own tests as well, install
the `dev` extra (`python -m pip install '.[dev]'`) and run `pytest tests`; the
tests of the multi-GPU tools also need `psutil`, and the Parquet tests the
`parquet` extra, and are skipped without them. Linux, Windows and macOS (Apple silicon) source
builds include the native SDK automatically and fail if the runtime or SDK
cannot be built.

Native source builds download the official NVML 13.1.68 header and verify its
SHA-256 hash. For an offline build, set `OVPC_NVML_INCLUDE_DIR` to a directory
containing that exact `nvml.h` (source and hashes: `tools/nvml_header.json`).
The header stays in the build directory and is excluded from wheels, source
archives and the C/C++ SDK. Installing a wheel requires no header or
CUDA toolkit; on Linux and Windows, GPU metrics still load NVML from the installed NVIDIA driver.
Native wheels carry the build inputs, including `tools/nvml_header.py`, in
`ovperf_collector/sdk/source`; `ovperf_collector.native_source_dir()` returns
them, or this folder for an editable install.

macOS native builds require a native arm64 Python and a macOS SDK/toolchain
that supports the deployment target. Intel Macs and Rosetta are unsupported.
The minimum deployment target is 15.0. A newer Python deployment target or an
explicit `MACOSX_DEPLOYMENT_TARGET` may raise it; neither can lower it below
15.0. The generated wheel tag and native library record the same target.
Direct CMake builds default to 15.0 and reject a lower target.

The OS minimum is a requirement for native collection, not a promise that every
device exposes every metric. CPU clocks, GPU utilization and GPU clocks use
Apple's private IOReport interface and undocumented driver tables. Missing or
unrecognized interfaces leave those metrics unavailable; virtual machines and
unmapped chip layouts may lack them. `OVPC_MACOS_IOREPORT=0` during a Python
build (or `-DOVPC_MACOS_IOREPORT=OFF` with CMake) disables those three metrics.
Other undocumented interfaces, including libproc, remain in that build.
See [platform support](docs/platforms.md) for the sources and limitations.

Upgrade the Python wrapper and native SDK/runtime together to 0.5.x. A 0.5.x
wrapper rejects a 0.4.x runtime, including one selected with `OVPC_LIBRARY`.

GPU observations depend on the driver and device. For example, GB10 uses
unified memory and NVML may not expose dedicated GPU memory totals or usage;
those memory series remain absent. Host and process memory are separate metrics,
not substitutes for unavailable GPU observations.

Start with the [usage guide](docs/usage.md) and its
[runnable recording example](examples/06_benchmark_phases.py). The Kit
runtime is not required. Native collection supports Linux, Windows 10+ x64 and macOS 15.0+ on Apple silicon;
the standalone Python timing helpers also work without the native library.

## Documentation

| Read this | For |
| --- | --- |
| [Platform support](docs/platforms.md) | OS-specific metrics, Windows and macOS builds, and unavailable values |
| [Usage guide](docs/usage.md) | Snapshots, sessions, scopes, FPS, Nsight, and output files |
| [Python API](docs/api.md) | Public API by task, defaults, and generated HTML reference |
| [C and C++ API](docs/native-api.md) | Building, linking, native entry points, and ownership |
| [Metric catalog](docs/metrics.md) | Names, units, sources, and interpretation |
| [Metric selection](docs/metric-selection.md) | Choose observations and sampling rates |
| [GPU telemetry](docs/gpu-telemetry.md) | NVML, optional GPM, and availability |
| [Lifecycle and timing](docs/lifecycle-and-timing.md) | Shared ownership, query modes, and timing contracts |
| [Filtered instrumentation](docs/instrumentation.md) | Independent timing, recording, and NVTX regions with lazy labels |
| [Category filtering](docs/category-filtering.md) | Select library and subsystem instrumentation at runtime |
| [Thread names](docs/thread-names.md) | Name the calling OS thread and annotate it through NVTX |
| [Native SDK](docs/native-sdk.md) | Build SDK wheels and link C/C++ consumers, including MSVC on Windows |
| [Design](docs/design.md) | Sampling, retention, and export semantics |
| [Naming](docs/naming.md) / [OV integration](docs/ov-conformance.md) | Naming rules, native callbacks, and ABI conventions |

See the [repository README](../../README.md) for the snapshot version and licensing.

## Component licenses

The collector is Apache-2.0. [THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt)
lists its incorporated components. `third_party/nvtx3/` contains NVTX3 under
Apache-2.0 WITH LLVM-exception, Copyright (c) 2009-2025 NVIDIA CORPORATION &
AFFILIATES. All rights reserved. Its complete terms are in `LICENSE-NVTX.txt`
and `third_party/nvtx3/LICENSE.txt`. Windows binaries incorporate MinGW-w64
runtime portions (`LICENSE-MINGW-W64.txt`) and LLVM compiler-rt builtins
(`LICENSE-LLVM.txt`). NVML's build-only header is not distributed; its usage
notice is in `LICENSE-NVML.txt`. The [wheel README](README.pypi.md#license)
lists the components, authors and shipped notices seen by package consumers.

## Contributions

This project is currently not accepting contributions.
