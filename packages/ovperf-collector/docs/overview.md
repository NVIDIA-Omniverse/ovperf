# Documentation overview

The [package README](../README.md) describes the purpose and data flow.

| Task | Documentation |
| --- | --- |
| Use the collector in a service | [Usage guide](usage.md) |
| Look up Python calls or generate API HTML | [Python API](api.md) |
| Embed the native library | [C and C++ API](native-api.md) |
| Choose automatic metrics and rates | [Metric selection](metric-selection.md) |
| Interpret collected values | [Metric catalog](metrics.md), [GPU telemetry](gpu-telemetry.md) |
| Understand ownership and recording boundaries | [Lifecycle and timing](lifecycle-and-timing.md) |
| Understand storage and integration | [Design](design.md), [naming](naming.md), [OV integration](ov-conformance.md) |

The sections below hold the package's installation and packaging notes:

- [Install](#install): platforms, the macOS wheel, version matching, long runs and the optional extras.
- [Native SDK](#native-sdk): link a C or C++ application against the wheel.
- [Native build inputs](#native-build-inputs): the native sources a wheel carries, and `native_source_dir()`.
- [Known limitations](#known-limitations): forking on Linux while GPM metrics are collected.

[Platform support](platforms.md), the [usage guide](usage.md), the
[native SDK guide](native-sdk.md) and [lifecycle and timing](lifecycle-and-timing.md)
cover these topics in more detail.

## Install

```bash
python -m pip install ovperf-collector
```

Python 3.10 or later is required. Native collection supports Linux x86-64 and
ARM64 with glibc 2.35 or newer, and Windows 10 or later on x64. GPU metrics
on Linux and Windows require a supported NVIDIA GPU and an installed NVIDIA driver; unavailable
metrics are omitted. The base package has no mandatory Python dependencies.

Releases on PyPI are wheels only, so `pip install` compiles nothing and needs
no compiler, CUDA toolkit or NVIDIA header. On a platform without a wheel, such
as Linux with glibc older than 2.35 (RHEL 9, Amazon Linux 2023, Ubuntu 20.04),
musl-based Linux or Windows on Arm, pip finds no matching distribution.

Starting with 0.5.0, native wheels also support **macOS 15.0 or newer, Apple
silicon (arm64)** with a native arm64 Python. Intel Macs and Rosetta are
unsupported. Building from source additionally requires a macOS SDK/toolchain.
A source build may require a newer macOS when its Python or explicit deployment
target does; its wheel tag records that requirement.
CPU/GPU clocks and GPU utilization use Apple's private IOReport interface;
availability depends on the chip and OS interfaces, not just the OS version.
Set `OVPC_MACOS_IOREPORT=0` when building to omit these observations. This does
not remove the other undocumented Apple interfaces used for host observations.

The 0.5.x Python wrapper requires a matching 0.5.x native runtime. Upgrade both
together; a 0.4.x runtime selected through `OVPC_LIBRARY` is rejected.

On a platform without a native library (for example an Intel Mac or FreeBSD,
from a source install), the package imports and its timing helpers work, but
collection is a no-op and several calls, including exports, return success
without writing anything. Check `ovperf_collector.SUPPORTED` before relying on
output files.

Recordings keep every sample by default. For long runs, pass
`init(max_samples=...)` to thin each series; the whole-run minimum, maximum and
time-weighted mean stay exact, while percentiles and session statistics use the
retained samples.

For optional Parquet export:

```bash
python -m pip install 'ovperf-collector[parquet]'
```

The `dev` extra installs pytest for the package's own tests: install
`'.[dev]'` from an unpacked source distribution and run `pytest tests`. Tests
that need `psutil` or the `parquet` extra are skipped without them.

## Native SDK

Starting with 0.4.7, official Linux x86-64, Linux ARM64, and Windows x64 wheels
include a C/C++ SDK in `ovperf_collector/sdk`. The macOS arm64 wheel includes it
from 0.5.0. It contains headers in `include/`,
CMake files in `lib/cmake/ovperf_collector/`, and, on Windows, the import library
`lib/ovperf_collector.lib`. Native applications link the packaged collector
runtime without rebuilding it or starting Python.

Set `CMAKE_PREFIX_PATH` to the absolute installed `ovperf_collector/sdk` directory.
For an existing C++ target:

```cmake
find_package(ovperf_collector CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE ovperf_collector::ovperf_collector)
```

This target requires C++17. C targets can link `ovperf_collector::core` instead.
Keep the SDK and shared runtime in their installed relative locations. For
deployment, make the runtime available through the application's library search
path; on Windows, placing `ovperf_collector.dll` beside the executable suffices.

## Native build inputs

Starting with 0.5.0, native wheels also carry the native library's build
inputs in `ovperf_collector/sdk/source`, laid out as in the source tree and the
same on every platform: the C sources and private headers in `c/src`, the
public C headers in `c/include`, the vendored NVTX headers with their license
and README in `third_party`, and `tools/nvml_header.py`, which downloads the
official NVML build header and checks it against the SHA-256 hashes in
`tools/nvml_header.json`. The NVML header itself is not included.

`ovperf_collector.native_source_dir()` returns that folder as a
`pathlib.Path`. For an editable install it returns the project folder that the
install's PEP 610 `direct_url.json` names. It returns `None` when neither
holds every part, for example on a platform without a native library. The
build inputs are exactly `c/src`, `c/include`, `third_party`,
`tools/nvml_header.py` and `tools/nvml_header.json`; read only those. The
folder may hold other files: an editable project's build outputs, among them
a downloaded `nvml.h`, or a `__pycache__` folder an installer adds under
`tools`.

## Known limitations

On Linux, using ovperf-collector in a child created by direct fork while the
parent is collecting GPM metrics is unsupported and may hang during shutdown.
Launch a fresh process via fork+exec and initialize the collector in that process.
Python's `multiprocessing` forks by default on Linux before Python 3.14; use the
`spawn` or `forkserver` start method for such children.
