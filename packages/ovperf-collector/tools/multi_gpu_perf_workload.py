#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed two-GPU work, with a handshake excluding CUDA startup from measurement."""
import json
import sys
import time

import torch

if torch.cuda.device_count() != 2:
    raise RuntimeError("performance workload requires two CUDA-visible GPUs")
torch.manual_seed(0)
matrices = []
devices = []
for index in range(2):
    with torch.cuda.device(index):
        matrices.append(tuple(torch.randn(4096, 4096, device=index) for _ in range(3)))
        uuid = str(torch.cuda.get_device_properties(index).uuid)
        devices.append(uuid if uuid.startswith("GPU-") else "GPU-" + uuid)


def step():
    for index, (a, b, output) in enumerate(matrices):
        torch.mm(a, b, out=output)
    for index in range(2):
        torch.cuda.synchronize(index)


warmup_start = time.monotonic()
while time.monotonic() - warmup_start < 3:
    step()
print(json.dumps({"ready": True, "devices": devices, "torch": torch.__version__,
                  "cuda": torch.version.cuda}), flush=True)
seconds = json.loads(sys.stdin.readline())["seconds"]
start = time.monotonic()
iterations = 0
while time.monotonic() - start < seconds:
    step()
    iterations += 1
elapsed = time.monotonic() - start
print(json.dumps({"iterations": iterations, "seconds": elapsed,
                  "throughput": iterations / elapsed}), flush=True)
# Keep contexts/allocations alive while the observer measures fresh snapshots.
sys.stdin.readline()
