#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise in-process collection on two physical GPUs.

One process observes both GPUs, or two distributed ranks each observe one GPU.
Both layouts use fresh boundary snapshots, optional capture, rank-local
sidecars, and a rank-zero report. PyTorch is an optional workload dependency.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(directory, profile, capture, uuids):
    """Re-read independent rank files and validate actual values, not just exits."""
    directory = Path(directory)
    files = sorted(directory.glob('rank-*.json'))
    require(len(files) == (2 if profile == 'distributed' else 1), 'missing rank output')
    rows = [json.loads(p.read_text()) for p in files]
    require({r['rank'] for r in rows} == set(range(len(rows))), 'invalid ranks')
    require(len({r['pid'] for r in rows}) == len(rows), 'duplicate worker PID')
    report = json.loads((directory / 'report.json').read_text())
    require(report['writer_rank'] == 0 and report['workers'] == rows, 'rank-zero report mismatch')
    result = []
    for row in rows:
        expected = [uuids[row['rank']]] if profile == 'distributed' else uuids
        require(row['cuda_uuids'] == expected, 'CUDA placement mismatch')
        require(row['world_size'] == len(rows) and row['iterations'] > 0, 'incomplete workload')
        require(row['clean_shutdown'], 'collector lifecycle leaked')
        require(row['run']['pid'] == row['pid'], 'collector ran outside workload process')
        if profile == 'distributed' and row['rank'] == 1:
            require(row['peer_shutdown_verified'], 'peer shutdown independence unverified')
        manifest = row['run']['gpu_devices']
        require([d['uuid'] for d in manifest['devices']] == expected, 'collector selection mismatch')
        require(len(row['boundaries']) >= 4, 'missing measurement boundaries')
        require(all(s['gpu_devices'] == manifest for s in row['boundaries']), 'boundary identity mismatch')
        series = {s['name']: s['v'] for s in row['run']['series']}
        if not capture:
            require(not any(series.values()), 'snapshot-only mode retained history')
        for device in manifest['devices']:
            prefix = device['series_prefix'] + '.'
            observed = []
            for snapshot in row['boundaries']:
                def value(suffix):
                    item = snapshot['metrics'].get(prefix + suffix, {})
                    v = item.get('value')
                    require(item.get('available') and item.get('fresh') and
                            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v),
                            f'unavailable/stale/nonfinite {prefix + suffix}')
                    return v
                used, attributed, residual = [value('memory.' + n) for n in ('used_bytes', 'attributed_bytes', 'residual_bytes')]
                pid_memory = value(f"process.pid{row['pid']}.memory_bytes")
                util = value('nvml_utilization_ratio')
                require(0 <= util <= 1, 'invalid utilization')
                require(0 < pid_memory <= attributed < 2**63 and 0 <= used < 2**63, 'invalid PID memory')
                require(value('process.complete_code') == 1 and
                        value('process.compute_status_code') == value('process.graphics_status_code') == 0,
                        'incomplete process observations')
                require(abs(used - attributed - residual) <= 1, 'invalid residual')
                pid_sum = sum(m['value'] for n, m in snapshot['metrics'].items()
                              if n.startswith(prefix + 'process.pid') and n.endswith('.memory_bytes')
                              and m.get('available') and m.get('fresh'))
                require(abs(pid_sum - attributed) <= 1, 'invalid attributed sum')
                observed.append({'used_bytes': used, 'pid_bytes': pid_memory, 'utilization': util})
            # Rank-local selection must never leak the other GPU into metrics/exports.
            prefixes = tuple(d['series_prefix'] + '.' for d in manifest['devices'])
            require(all(not n.startswith('gpu.') or n.startswith(prefixes) for n in series), 'unselected GPU series')
            if capture:
                for suffix in ('memory.used_bytes', f"process.pid{row['pid']}.memory_bytes", 'nvml_utilization_ratio'):
                    values = series.get(prefix + suffix, [])
                    require(len(values) >= 5 and all(v is not None and math.isfinite(v) for v in values), 'missing captured metrics')
                    require(all(0 <= v <= 1 if suffix == 'nvml_utilization_ratio' else 0 < v < 2**63 for v in values), 'invalid captured metrics')
            result.append({'rank': row['rank'], 'pid': row['pid'], 'uuid': device['uuid'],
                           'boundaries': len(observed), 'samples': len(series.get(prefix + 'memory.used_bytes', [])),
                           'ranges': {n: [min(o[n] for o in observed), max(o[n] for o in observed)] for n in observed[0]}})
    return {'passed': True, 'profile': profile, 'capture': capture, 'devices': result}


def worker(args):
    import torch
    import torch.distributed as dist
    import ovperf_collector as pc

    rank = int(os.environ.get('LOCAL_RANK', '0'))
    world = int(os.environ.get('WORLD_SIZE', '1'))
    require(torch.cuda.device_count() == 2, 'two CUDA-visible GPUs required')
    require(world == (2 if args.profile == 'distributed' else 1), 'wrong world size')
    if world == 2:
        dist.init_process_group('gloo', timeout=timedelta(seconds=60))
    devices = [rank] if world == 2 else [0, 1]
    tensors, uuids = [], []
    for device in devices:
        torch.cuda.set_device(device)
        uuid = str(torch.cuda.get_device_properties(device).uuid)
        uuids.append(uuid if uuid.startswith('GPU-') else 'GPU-' + uuid)
        tensors.append((torch.randn(1024, 1024, device=device), torch.randn(1024, 1024, device=device),
                        torch.empty(1024, 1024, device=device),
                        torch.ones(32 * 1024 * 1024 * (device + 1), device=device, dtype=torch.uint8)))
    def step():
        for device, (a, b, out, allocation) in zip(devices, tensors):
            torch.mm(a, b, out=out)
            torch.cuda.synchronize(device)
    for _ in range(8):
        step()
    if world == 2:
        dist.barrier()
    initialized = collecting = False
    try:
        require(not pc.is_initialized(), 'unexpected collector owner')
        # Initialize for fresh boundaries; recording is an independent opt-in.
        rc = pc.init(component='multi-gpu-in-process-test', gpu_devices=uuids, gpm=False, nvtx=False,
                     sample_hz=10, max_samples=128, metrics={'*': False,
                     'process.memory.rss_bytes': True, 'gpu.nvml_utilization_ratio': True,
                     'gpu.memory.used_bytes': True, 'gpu.memory.reserved_bytes': True,
                     'gpu.process.memory_bytes': True,
                     # Additional opt-in totals let this test audit PID accounting.
                     'gpu.memory.attributed_bytes': True, 'gpu.memory.residual_bytes': True})
        require(rc == 0, pc.get_last_error())
        initialized = True
        require(not pc.is_collecting(), 'init unexpectedly started capture')
        if world == 2:
            dist.barrier()  # Both processes must own initialized collectors concurrently.
        if args.capture:
            require(pc.start_collection() == 0, pc.get_last_error())
            collecting = True
        import time
        boundaries, iterations = [], 0
        for _ in range(2):
            boundaries.append(pc.snapshot(mode='fresh'))
            end = time.monotonic() + .6
            while time.monotonic() < end:
                step()
                iterations += 1
            boundaries.append(pc.snapshot(mode='fresh'))
        if collecting:
            require(pc.stop_collection() == 0, pc.get_last_error())
            collecting = False
        run = pc.run()  # Preserve sidecar before shutdown destroys the run.
        peer_shutdown_verified = False
        if world == 2:
            if rank == 0:
                require(pc.shutdown() == 0, pc.get_last_error())
                initialized = False
            dist.barrier()
            if rank == 1:
                # Rank zero's shutdown must not tear down this process's collector.
                require(pc.is_initialized(), 'peer shutdown destroyed rank-local collector')
                boundaries.append(pc.snapshot(mode='fresh'))
                require(pc.run()['series'] == run['series'], 'post-stop snapshot changed history')
                peer_shutdown_verified = True
    finally:
        if collecting:
            pc.stop_collection()
        if initialized:
            require(pc.shutdown() == 0, pc.get_last_error())
    row = {'rank': rank, 'world_size': world, 'pid': os.getpid(), 'cuda_uuids': uuids,
           'iterations': iterations, 'boundaries': boundaries, 'run': run,
           'peer_shutdown_verified': peer_shutdown_verified,
           'torch_version': torch.__version__, 'cuda_version': torch.version.cuda,
           'collector_library': pc.library_path(),
           'clean_shutdown': not pc.is_initialized() and not pc.is_collecting()}
    (args.output / f'rank-{rank}.json').write_text(json.dumps(row, indent=2))
    rows = [row]
    if world == 2:
        rows = [None] * world
        dist.all_gather_object(rows, row)
    if rank == 0:
        (args.output / 'report.json').write_text(json.dumps({'writer_rank': rank, 'workers': rows}, indent=2))
    if world == 2:
        dist.destroy_process_group()


def launch(command, environment, log):
    """Bound torchrun and all its ranks, including a stuck collective on failure."""
    with log.open('w') as stream:
        process = subprocess.Popen(command, env=environment, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            require(process.wait(timeout=120) == 0, f'workload failed; see {log}')
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            if process.returncode:
                stream.flush()
                print(log.read_text()[-16000:], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.platform != "linux":
        parser.error("this GPU qualification tool requires Linux; native Windows and macOS collection is supported separately")
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workload-python')
    parser.add_argument('--profile', choices=('single-process', 'distributed'))
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    if args.profile:
        worker(args)
        return 0
    import ovperf_collector as pc
    from multi_gpu_ci import physical_uuids
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    try:
        require(args.workload_python, '--workload-python required')
        uuids = physical_uuids(pc.hardware_info())
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': ','.join(uuids),
               'PYTHONPATH': str(Path(__file__).resolve().parents[1] / 'src'),
               'OVPC_LIBRARY': pc.library_path()}
        for profile in ('single-process', 'distributed'):
            for capture in (False, True):
                directory = args.output.resolve() / f'{profile}-capture-{int(capture)}'
                directory.mkdir()
                command = [args.workload_python]
                if profile == 'distributed':
                    command += ['-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc_per_node=2']
                command += [str(Path(__file__).resolve()), '--profile', profile, '--output', str(directory)]
                if capture:
                    command += ['--capture']
                (directory / 'command.json').write_text(json.dumps(command))
                launch(command, env, directory / 'workload.log')
                results.append(audit(directory, profile, capture, uuids))
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
        results.append({'passed': False, 'error': str(exc)})
    report = {'passed': len(results) == 4 and all(r['passed'] for r in results), 'results': results}
    (args.output / 'validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
