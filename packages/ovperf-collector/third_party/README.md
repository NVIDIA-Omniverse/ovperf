# Vendored third-party headers

## nvtx3

NVIDIA Tools Extension v3, C headers only (the C++ wrapper and the memory
extension are left out; ovperf-collector binds the C API). Apache-2.0 WITH
LLVM-exception, see `nvtx3/LICENSE.txt`.

Copyright (c) 2009-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

Vendored so that NVTX is unconditional: `libovperf_collector` always contains the
instrumentation path, and a consumer needs neither the CUDA toolkit nor Nsight
Systems installed to build it. NVTX3 is header-only and self-disabling -- with
no profiler injection library loaded every entry point is a no-op, which is why
carrying it costs nothing at runtime.

Provenance: Nsight Systems 2026.1.1, `target-linux-x64/nvtx/include/nvtx3`.
Upstream: https://github.com/NVIDIA/NVTX (tag `v3.4.0`, commit
`60147cb506070b6af9ac8f2ca6a09ae034fb8d5d`)

The 31 headers and `LICENSE.txt` are byte-identical to that tag: the headers
to its `c/include/nvtx3/` and the license to its `LICENSE.txt`. Five headers
of the tag are not vendored: `nvtx3.hpp`, `nvToolsExtMem.h`,
`nvToolsExtMemCudaRt.h`, `nvtxDetail/nvtxExtImplMem_v1.h` and
`nvtxDetail/nvtxExtImplMemCudaRt_v1.h`.

Do not edit these files. Refresh by copying a newer upstream tree wholesale.
