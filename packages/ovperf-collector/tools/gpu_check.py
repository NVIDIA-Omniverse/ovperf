# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail loudly when the collector cannot see the GPU it is meant to measure.

The GPU tests skip themselves when NVML is unreachable, which is right for a
laptop and wrong for a GPU CI job: the run would go green having tested
nothing. This runs first and turns that silence into an error.

    python tools/gpu_check.py
"""

from __future__ import annotations

import sys

import ovperf_collector as pc


def main() -> int:
    hw = pc.hardware_info()

    capability = hw["capability"]
    gpus = hw["gpus"]
    if not gpus:
        print("no GPU visible to the collector", file=sys.stderr)
        print(f"  nvml capability: {capability.get('nvml')}", file=sys.stderr)
        print("  a container needs NVIDIA_DRIVER_CAPABILITIES and a mounted driver", file=sys.stderr)
        return 1

    print(f"{len(gpus)} GPU(s) visible (nvml capability: {capability.get('nvml')})")
    for gpu in gpus:
        # A GPU that shares the system's memory, as Apple's does, has no total.
        total = gpu["total_memory_bytes"]
        print(f"  {gpu['name']}")
        print(f"    utilization source : {gpu['utilization_source']}")
        print(f"    memory             : {f'{total / 1e9:.1f} GB' if total else 'no dedicated total'}")
        print(f"    compute capability : {gpu.get('compute_capability')}")
        print(f"    gpm supported      : {gpu.get('gpm_supported')}")
        print(f"    uuid               : {gpu.get('uuid')}")
    print(f"nvtx capability: {capability.get('nvtx')}")

    # Sampling has to produce GPU series, not merely find a device. A driver
    # that enumerates but refuses queries would pass the check above.
    pc.init("gpu-check", sample_hz=20.0)
    pc.start_collection()
    try:
        import time

        time.sleep(0.6)
        series = [name for name in pc.summary() if name.startswith("gpu.")]
    finally:
        pc.shutdown()

    if not series:
        print("a device was enumerated but produced no gpu.* series", file=sys.stderr)
        return 1
    print(f"{len(series)} gpu.* series collected, e.g. {series[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
