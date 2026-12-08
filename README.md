# OVPerf

OVPerf is a toolkit for benchmarking NVIDIA Omniverse workloads. Use it to run
repeatable performance tests and record what the host, GPU, and application are
doing during a measured interval. You can also coordinate a benchmark across machines, or explore an existing Nsight Systems capture.

## Package guides

| Package | Version | What you can do with it |
| --- | --- | --- |
| [ovperf-runner](packages/ovperf-runner/README.md) | 0.1.6 | Discover and run performance tests with pytest, record measurements, and write reports. Try the [example test](packages/ovperf-runner/README.md#quick-start). |
| [ovperf-remote](packages/ovperf-remote/README.md) | 0.1.3 | Run commands on a remote machine and retrieve benchmark logs and reports. See the [quick start](packages/ovperf-remote/README.pypi.md#quick-start). |
| [ovperf-multinode](packages/ovperf-multinode/README.md) | 0.1.3 | Coordinate cooperating processes or containers across Linux hosts and align their measurements. Start with [writing a recipe](packages/ovperf-multinode/README.md#writing-a-recipe). |
| [ovperf-profile-generator](packages/ovperf-profile-generator/README.md) | 0.1.10 | Turn a recorded Nsight Systems trace (`.nsys-rep`) into an interactive profile you can browse locally. See the [conversion example](packages/ovperf-profile-generator/README.pypi.md#quick-start). |
| [ovperf-collector](packages/ovperf-collector/README.md) | 0.5.0 | Collect host, GPU, and application performance metrics from C, C++, or Python without the Kit runtime. See [get started](packages/ovperf-collector/README.md#get-started). |

The [changelog](CHANGELOG.md) records when package sources were added here.
The [snapshot version](VERSION.md) and [manifest](public-manifest.json) describe this source snapshot.

## ovperf-collector licensing

ovperf-collector is licensed under Apache-2.0; see [LICENSE](LICENSE). A build
of the package copies that file into `packages/ovperf-collector`, where the
package metadata expects it, so its source archive and wheels carry it. Build
from a copy of this whole repository: a copy of the package directory alone
has no license, and its build stops.
[THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt) lists the incorporated
components. Their license files are in `packages/ovperf-collector`:

- NVTX v3 C headers in `third_party/nvtx3`, Apache-2.0 WITH LLVM-exception:
  `LICENSE-NVTX.txt` and `third_party/nvtx3/LICENSE.txt`
- MinGW-w64 runtime portions in Windows binaries, ZPL-2.1, public-domain and
  file-specific permissive terms: `LICENSE-MINGW-W64.txt`
- LLVM compiler-rt builtins in Windows binaries, Apache-2.0 WITH
  LLVM-exception: `LICENSE-LLVM.txt`
- The NVML header used at build time and not distributed, under the NVIDIA
  terms reproduced in its notice: `LICENSE-NVML.txt`

## ovperf-collector external materials

A source build of the package downloads the NVML header pinned in
`packages/ovperf-collector/tools/nvml_header.json` from NVIDIA and verifies its
SHA-256; its terms are in `packages/ovperf-collector/LICENSE-NVML.txt`. The
build front end installs the build requirements named in
`packages/ovperf-collector/pyproject.toml` from a Python package index. The
helper `packages/ovperf-collector/tools/install_windows_toolchain.ps1`, written
for a GitHub Actions runner, downloads the pinned llvm-mingw toolchain when it
is run, and tools in `packages/ovperf-collector/tools` that set up an
environment of their own, such as `platform_ci.py`, install Python packages
from a package index when they are run.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

## Contributions

This project is currently not accepting contributions.
