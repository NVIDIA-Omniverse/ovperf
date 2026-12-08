# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression checks for the in-process single-process and distributed GPU scenarios."""
import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('multi_gpu_in_process', Path(__file__).parents[1] / 'tools/multi_gpu_in_process.py')
scenario = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scenario)


def rows(profile, capture):
    result = []
    for rank in range(2 if profile == 'distributed' else 1):
        indices = [rank] if profile == 'distributed' else [0, 1]
        devices = [{'uuid': f'GPU-{i}', 'series_prefix': f'gpu.{i}'} for i in indices]
        manifest = {'devices': devices}
        metrics = {}
        for device in devices:
            for suffix, value in {'memory.used_bytes': 100, 'memory.attributed_bytes': 30,
                                  'memory.residual_bytes': 70, 'nvml_utilization_ratio': .5,
                                  'process.complete_code': 1, 'process.compute_status_code': 0,
                                  'process.graphics_status_code': 0,
                                  f'process.pid{100 + rank}.memory_bytes': 30}.items():
                metrics[device['series_prefix'] + '.' + suffix] = {'value': value, 'fresh': True, 'available': True}
        result.append({'rank': rank, 'world_size': 2 if profile == 'distributed' else 1, 'pid': 100 + rank,
                       'cuda_uuids': [d['uuid'] for d in devices], 'iterations': 10, 'clean_shutdown': True, 'peer_shutdown_verified': True,
                       'run': {'pid': 100 + rank, 'gpu_devices': manifest, 'series': [
                           {'name': n, 'v': [m['value']] * 5 if capture else []} for n, m in metrics.items()]},
                       'boundaries': [copy.deepcopy({'gpu_devices': manifest, 'metrics': metrics}) for _ in range(4)]})
    return result


def save(path, workers):
    for row in workers:
        (path / f"rank-{row['rank']}.json").write_text(json.dumps(row))
    (path / 'report.json').write_text(json.dumps({'writer_rank': 0, 'workers': workers}))


@pytest.mark.parametrize('profile', ['single-process', 'distributed'])
@pytest.mark.parametrize('capture', [False, True])
def test_valid_boundaries_and_optional_capture(tmp_path, profile, capture):
    save(tmp_path, rows(profile, capture))
    result = scenario.audit(tmp_path, profile, capture, ['GPU-0', 'GPU-1'])
    assert result['passed'] and len(result['devices']) == 2
    assert result['devices'][0]['ranges']['pid_bytes'] == [30, 30]
    assert result['devices'][0]['samples'] == (5 if capture else 0)


@pytest.mark.parametrize('problem', ['wrong_device', 'duplicate_pid', 'leaked_lifecycle', 'stale', 'missing_pid',
                                     'sentinel', 'bad_total', 'bad_pid_sum', 'incomplete', 'nan', 'missing_capture',
                                     'foreign_series', 'missing_rank', 'wrong_report_owner'])
def test_reject_partial_or_misattributed_rank_output(tmp_path, problem):
    workers = rows('distributed', True)
    row = workers[1]
    metrics = row['boundaries'][0]['metrics']
    if problem == 'wrong_device':
        row['cuda_uuids'] = ['GPU-0']
    elif problem == 'duplicate_pid':
        row['pid'] = 100
    elif problem == 'leaked_lifecycle':
        row['clean_shutdown'] = False
    elif problem == 'stale':
        metrics['gpu.1.memory.used_bytes']['fresh'] = False
    elif problem == 'missing_pid':
        del metrics['gpu.1.process.pid101.memory_bytes']
    elif problem == 'sentinel':
        metrics['gpu.1.process.pid101.memory_bytes']['value'] = 2**64 - 1
    elif problem == 'bad_total':
        metrics['gpu.1.memory.residual_bytes']['value'] = 1
    elif problem == 'bad_pid_sum':
        metrics['gpu.1.process.pid999.memory_bytes'] = {'value': 10, 'available': True, 'fresh': True}
    elif problem == 'incomplete':
        metrics['gpu.1.process.complete_code']['value'] = 0
    elif problem == 'nan':
        metrics['gpu.1.nvml_utilization_ratio']['value'] = float('nan')
    elif problem == 'missing_capture':
        row['run']['series'] = []
    elif problem == 'foreign_series':
        row['run']['series'].append({'name': 'gpu.0.memory.used_bytes', 'v': [100]})
    elif problem == 'missing_rank':
        workers = workers[:1]
    save(tmp_path, workers)
    if problem == 'wrong_report_owner':
        (tmp_path / 'report.json').write_text(json.dumps({'writer_rank': 1, 'workers': workers}))
    with pytest.raises(ValueError):
        scenario.audit(tmp_path, 'distributed', True, ['GPU-0', 'GPU-1'])


def test_snapshots_must_not_start_history(tmp_path):
    save(tmp_path, rows('single-process', True))
    with pytest.raises(ValueError, match='retained history'):
        scenario.audit(tmp_path, 'single-process', False, ['GPU-0', 'GPU-1'])


def test_rank_one_must_survive_peer_shutdown(tmp_path):
    workers = rows('distributed', True)
    workers[1]['peer_shutdown_verified'] = False
    save(tmp_path, workers)
    with pytest.raises(ValueError, match='peer shutdown'):
        scenario.audit(tmp_path, 'distributed', True, ['GPU-0', 'GPU-1'])


def test_external_observer_does_not_satisfy_in_process_contract(tmp_path):
    workers = rows('single-process', True)
    workers[0]['run']['pid'] = 999
    save(tmp_path, workers)
    with pytest.raises(ValueError, match='outside workload process'):
        scenario.audit(tmp_path, 'single-process', True, ['GPU-0', 'GPU-1'])


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process-group cleanup contract")
def test_worker_traceback_is_visible_in_ci(tmp_path, capsys):
    import os
    import sys
    with pytest.raises(ValueError, match='workload failed'):
        scenario.launch([sys.executable, '-c', "raise RuntimeError('worker diagnostic')"],
                        os.environ.copy(), tmp_path / 'worker.log')
    assert 'RuntimeError: worker diagnostic' in capsys.readouterr().out


def test_launcher_forwards_resolved_collector_library(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setattr(scenario, "sys", SimpleNamespace(platform="linux"))
    library = str(tmp_path / 'custom-collector.so')
    collector = SimpleNamespace(
        hardware_info=lambda: {'gpus': [{'uuid': 'GPU-0'}, {'uuid': 'GPU-1'}]},
        library_path=lambda: library,
    )
    monkeypatch.setitem(sys.modules, 'ovperf_collector', collector)
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / 'tools'))
    monkeypatch.setattr(sys, 'argv', ['multi_gpu_in_process.py', '--output',
                                     str(tmp_path / 'result'), '--workload-python', sys.executable])
    environments = []
    monkeypatch.setattr(scenario, 'launch', lambda command, environment, log: environments.append(environment))
    monkeypatch.setattr(scenario, 'audit', lambda *args: {'passed': True})

    assert scenario.main() == 0
    assert len(environments) == 4
    assert all(environment['OVPC_LIBRARY'] == library for environment in environments)
