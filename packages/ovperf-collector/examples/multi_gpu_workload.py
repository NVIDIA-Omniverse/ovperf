# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone single-process and distributed CUDA workload."""
import argparse
import json
import os
import time
from pathlib import Path

import torch

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--seconds', type=float, default=8)
args = parser.parse_args()
assert torch.cuda.device_count() == 2, 'Both local GPUs must be CUDA-visible'
rank = int(os.environ.get('LOCAL_RANK', '-1'))
devices = [rank] if rank >= 0 else [0, 1]
buffers, matrices = [], []
identities = []
for device in devices:
    torch.cuda.set_device(device)
    buffers.append(torch.ones((32 * 1024 * 1024 * (device + 1),), dtype=torch.uint8, device=device))
    matrices.append((torch.randn(1024, 1024, device=device), torch.randn(1024, 1024, device=device)))
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid)
    identities.append({'ordinal': device, 'name': props.name, 'uuid': uuid if uuid.startswith('GPU-') else 'GPU-' + uuid})
    torch.cuda.synchronize(device)
# Warm up matrix kernels before measuring steady workload throughput.
for _ in range(8):
    for device, (a, b) in zip(devices, matrices):
        torch.mm(a, b)
        torch.cuda.synchronize(device)
start = time.monotonic()
iterations = 0
while time.monotonic() - start < args.seconds:
    for device, (a, b) in zip(devices, matrices):
        torch.cuda.set_device(device)
        torch.mm(a, b)
        torch.cuda.synchronize(device)
    iterations += 1
result = {'pid': os.getpid(), 'rank': rank, 'world_size': int(os.environ.get('WORLD_SIZE', '1')),
          'devices': identities, 'iterations': iterations, 'torch': torch.__version__,
          'cuda': torch.version.cuda, 'seconds': time.monotonic() - start}
args.output.mkdir(parents=True, exist_ok=True)
(args.output / f'worker-{os.getpid()}.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result), flush=True)
