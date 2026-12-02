# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ovperf import capture, runner


@pytest.fixture(autouse=True)
def _coordinated_two_pass_run(monkeypatch):
    # These tests model the coordinated layout: a benchmark report at the top
    # of the report folder and the capture pass nested under nsys/.
    monkeypatch.setenv(capture.COORDINATED_RUN_ENV, "worker-1")


@pytest.mark.parametrize('status,reason', [
    ('Importer error status: The importer timed out.\n', 'importer_timeout'),
    ('workload: The importer timed out.\n', None),
    ('Importer error status: A different error.\n', None),
    ('x' * 100000 + 'Importer error status: The importer timed out.\n', None),
], ids=['importer', 'workload', 'other_status', 'long_line'])
def test_importer_status_is_exact_and_bounded(status, reason):
    observer = capture.NsysCaptureDiagnostics()
    for offset in range(0, len(status), 7):
        observer.feed(status[offset:offset + 7])
    assert observer.finish().get('failure_reason') == reason


def test_importer_status_scans_output_chunks_without_character_iteration():
    class OutputChunk(str):
        def __iter__(self):
            pytest.fail('capture output must be scanned in chunks, not character by character')

    observer = capture.NsysCaptureDiagnostics()
    observer.feed(OutputChunk('progress\r\nImporter error status: The importer timed out.\n'))
    assert observer.finish() == {'failure_reason': 'importer_timeout'}


@pytest.mark.parametrize('chunks,reason', [
    (['Importer error ', 'status: The importer timed out.'], 'importer_timeout'),
    ([b'progress\r', b'\nImporter error status: The importer timed out.\r', b'\n'], 'importer_timeout'),
    (['x' * 256, 'Importer error status: The importer timed out.\n'], None),
    (['x' * 100000, 'Importer error status: The importer timed out.\r', '\n'], None),
    (['x' * 100000 + '\r', 'Importer error status: The importer timed out.\n'], 'importer_timeout'),
    (['Importer error status: The importer timed out. suffix\n'], None),
], ids=['chunk_boundary', 'crlf_boundary', 'bounded_suffix', 'oversized_suffix', 'after_long_line', 'status_suffix'])
def test_importer_status_chunk_boundaries_keep_exact_bounded_lines(chunks, reason):
    observer = capture.NsysCaptureDiagnostics()
    for chunk in chunks:
        observer.feed(chunk)
        assert len(observer.line) <= 256
    assert observer.finish().get('failure_reason') == reason


def test_importer_status_parsers_keep_output_channels_independent():
    stdout = capture.NsysCaptureDiagnostics()
    stderr = capture.NsysCaptureDiagnostics()
    stdout.feed('Importer error status:')
    stderr.feed(' The importer timed out.\n')
    assert stdout.finish() == stderr.finish() == {}


@pytest.mark.parametrize('exit_code', [0, 1])
def test_import_failure_keeps_actual_exit_and_own_sources(tmp_path, exit_code):
    output = tmp_path / 'ovperf-nsys'
    (tmp_path / 'ovperf-nsys.qdstrm').write_bytes(b'source')
    (tmp_path / 'other.qdstrm').write_bytes(b'unrelated')
    private = tmp_path / 'secret.qdstrm'
    private.symlink_to(tmp_path / 'ovperf-nsys.qdstrm')
    capture.write_capture_evidence(tmp_path, capture.build_nsys_prefix(), exit_code,
        output_base=output, diagnostics={'failure_reason': 'importer_timeout',
        'collector_version': '2026.5.1.161-265138896106v0', 'attempt_duration_seconds': 1.25,
        'secret': 'do not persist'})
    payload = json.loads((tmp_path / 'ovperf-nsys.capture-evidence.json').read_text())
    assert payload['capture_state'] == 'failed'
    assert payload['failure_reason'] == 'importer_timeout'
    assert payload['profiler_exit_code'] == exit_code
    assert payload['collector_version'] == '2026.5.1.161-265138896106v0'
    assert payload['import_timeout_seconds'] is None
    assert payload['source_inputs'] == [{'path': 'ovperf-nsys.qdstrm', 'size_bytes': 6,
                                       'retention_state': 'unknown'}]
    assert 'do not persist' not in json.dumps(payload)


def test_native_evidence_rejects_stale_sibling_and_accepts_current_report(tmp_path):
    output = tmp_path / 'phase'
    native = tmp_path / 'phase.nsys-rep'
    native.write_bytes(b'old')
    before = {native.name: capture.native_report_snapshot(native)}
    (tmp_path / 'sibling.nsys-rep').write_bytes(b'valid sibling')
    capture.write_capture_evidence(tmp_path, capture.build_nsys_prefix(), 0,
                                  output_base=output, previous_native=before)
    payload = json.loads((tmp_path / 'phase.capture-evidence.json').read_text())
    assert payload['native_reports'] == []
    assert payload['capture_state'] == 'empty'
    native.write_bytes(b'new native')
    capture.write_capture_evidence(tmp_path, capture.build_nsys_prefix(), 0,
                                  output_base=output, previous_native=before)
    assert json.loads((tmp_path / 'phase.capture-evidence.json').read_text())['native_reports'] == [native.name]


def test_native_report_snapshot_rejects_symlink(tmp_path):
    # Preserve the original stale-to-current evidence calls before replacing the file.
    output = tmp_path / 'phase'
    native = tmp_path / 'phase.nsys-rep'
    native.write_bytes(b'old')
    before = {native.name: capture.native_report_snapshot(native)}
    (tmp_path / 'sibling.nsys-rep').write_bytes(b'valid sibling')
    capture.write_capture_evidence(tmp_path, capture.build_nsys_prefix(), 0,
                                  output_base=output, previous_native=before)
    payload = json.loads((tmp_path / 'phase.capture-evidence.json').read_text())
    native.write_bytes(b'new native')
    capture.write_capture_evidence(tmp_path, capture.build_nsys_prefix(), 0,
                                  output_base=output, previous_native=before)
    json.loads((tmp_path / 'phase.capture-evidence.json').read_text())['native_reports']
    native.unlink()
    native.symlink_to(tmp_path / 'sibling.nsys-rep')
    assert capture.native_report_snapshot(native) is None


@pytest.mark.parametrize('interrupted', [False, True])
def test_runner_streams_import_status_without_export_or_benchmark_change(tmp_path, monkeypatch, capsys, interrupted):
    report = tmp_path / 'ovperf-report.json'
    benchmark = b'{"summary":{"failed":0,"passed":2,"skipped":1,"total":3},"tests":[{"nodeid":"x::test","outcome":"passed"}]}'
    report.write_bytes(benchmark)
    capture_dir = tmp_path / 'nsys/captures'
    capture_dir.mkdir(parents=True)
    native = capture_dir / 'ovperf-nsys.nsys-rep'
    native.write_bytes(b'old stale report')
    args = argparse.Namespace(report_dir=str(tmp_path), capture='nsys', capture_nsys='fake',
                              capture_gpu_metrics=False, capture_cpu_sampling=False)
    prepared = capture.PreparedNsysCapture(command=['fake', 'profile', '-o', str(native.with_suffix('')), '--', 'worker'],
        env={}, artifact_path=native, nsys='fake')
    monkeypatch.setattr(runner, 'prepare_nsys_capture', lambda **_kwargs: prepared)
    monkeypatch.setattr(runner, 'get_nsys_version', lambda _nsys: '2026.5.1')
    def profile(command, **kwargs):
        pending = json.loads((capture_dir / 'capture-evidence.json').read_text())
        assert pending['profiler_exit_code'] is None
        assert pending['capture_state'] == 'empty'
        os.write(kwargs['stdout'], b'Importer error status: The importer timed out.\n')
        os.write(kwargs['stderr'], b'worker progress\n')
        if interrupted:
            raise subprocess.TimeoutExpired(command, 1)
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(runner.subprocess, 'run', profile)
    monkeypatch.setattr(runner, '_merge_nsys_metrics', lambda *_args, **_kwargs: pytest.fail('no current native report'))
    if interrupted:
        with pytest.raises(subprocess.TimeoutExpired):
            runner._run_local_nsys_capture(args, ['x::test'], None)
    else:
        assert runner._run_local_nsys_capture(args, ['x::test'], None) == 0
    assert report.read_bytes() == benchmark
    payload = json.loads((capture_dir / 'capture-evidence.json').read_text())
    assert payload['failure_reason'] == 'importer_timeout'
    assert payload['profiler_exit_code'] is None if interrupted else payload['profiler_exit_code'] == 0
    assert payload['native_reports'] == []
    assert payload['nodeids'] == ['x::test']
    output = capsys.readouterr()
    assert 'Importer error status:' in output.out
    assert 'worker progress' in output.err


def test_external_timeout_does_not_invent_importer_status(tmp_path):
    capture.write_capture_evidence(tmp_path, capture.build_nsys_prefix(), 124)
    payload = json.loads((tmp_path / 'capture-evidence.json').read_text())
    assert payload['failure_reason'] == 'external_interruption'
    assert payload['profiler_exit_code'] == 124


def test_real_profiler_streams_both_channels_and_drains_terminal_status(capsys):
    diagnostics = {}
    with capture.observe_nsys_output(diagnostics) as streams:
        subprocess.run([sys.executable, '-c',
            "import sys; print('x'*100000); print('Importer error status: The importer timed out.'); "
            "print('stderr progress', file=sys.stderr)"], check=True, **streams)
    assert diagnostics == {'failure_reason': 'importer_timeout'}
    output = capsys.readouterr()
    assert 'Importer error status:' in output.out
    assert output.err == 'stderr progress\n'


def test_split_binding_only_updates_current_owned_attempts(tmp_path, monkeypatch):
    capture_dir = tmp_path / 'nsys/captures'
    capture_dir.mkdir(parents=True)
    report = tmp_path / 'ovperf-report.json'
    report.write_text(json.dumps({'tests': [{'nodeid': 'x::test'}]}))
    old = capture_dir / 'old.capture-evidence.json'
    old.write_text(json.dumps({'schema': 'ovperf-capture-evidence-v1', 'nodeids': ['x::test']}))
    old_bytes = old.read_bytes()
    previous = {old.name: capture.native_report_snapshot(old)}
    (capture_dir / 'a-malformed.capture-evidence.json').write_text('{')
    current = capture_dir / 'new.capture-evidence.json'
    current.write_text(json.dumps({'schema': 'ovperf-capture-evidence-v1', 'nodeids': ['x::test', 'other::test']}))
    glob = Path.glob
    monkeypatch.setattr(Path, 'glob', lambda self, pattern: iter(sorted(glob(self, pattern))))
    runner._bind_split_capture_evidence(capture_dir, previous)
    payload = json.loads(current.read_text())
    import hashlib
    assert payload['owning_report_sha256'] == hashlib.sha256(report.read_bytes()).hexdigest()
    assert payload['nodeids'] == ['x::test']
    assert old.read_bytes() == old_bytes


def test_standalone_split_binding_skips_a_report_the_pass_did_not_write(tmp_path, monkeypatch):
    monkeypatch.delenv(capture.COORDINATED_RUN_ENV, raising=False)
    capture_dir = tmp_path / 'nsys/captures'
    capture_dir.mkdir(parents=True)
    nested = tmp_path / 'nsys/ovperf-report.json'
    nested.write_text(json.dumps({'tests': [{'nodeid': 'x::test'}]}))
    previous_report = capture.native_report_snapshot(nested)
    sidecar = capture_dir / 'phase.capture-evidence.json'
    sidecar.write_text(json.dumps({'schema': 'ovperf-capture-evidence-v1', 'nodeids': ['x::test']}))

    runner._bind_split_capture_evidence(capture_dir, {}, previous_report)

    assert 'owning_report_sha256' not in json.loads(sidecar.read_text())


def _standalone_split_pass_that_writes_no_report(tmp_path, monkeypatch):
    """A split pass whose phase records evidence, then the worker stops early.

    An earlier run left <report-dir>/nsys/ovperf-report.json for the same test,
    so the phase binds its evidence to that report while the pass runs.
    """
    monkeypatch.delenv(capture.COORDINATED_RUN_ENV, raising=False)
    capture_dir = tmp_path / 'nsys/captures'
    capture_dir.mkdir(parents=True)
    earlier = tmp_path / 'nsys/ovperf-report.json'
    earlier.write_text(json.dumps({'tests': [{'nodeid': 't.py::test_scene', 'outcome': 'passed'}]}))
    phase = capture_dir / 'ovperf-nsys__cold'
    args = argparse.Namespace(capture_nsys='fake', capture_gpu_metrics=False, capture_cpu_sampling=False)
    prepared = capture.PreparedNsysSplitCapture(command=['worker'],
        env={capture.CAPTURE_NSYS_SPLIT_PREFIX_ENV: 'fake profile'}, capture_dir=capture_dir)
    monkeypatch.setattr(runner, 'prepare_nsys_split_capture', lambda **_kwargs: prepared)

    def worker(cmd, **_kwargs):
        capture.write_capture_evidence(capture_dir, ['nsys', 'profile', '-o', str(phase), 'python'], 1,
                                       output_base=phase, nodeids=['t.py::test_scene'])
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(runner.subprocess, 'run', worker)
    assert runner._run_split_capture_pass(args, ['worker'], capture_dir) == 1
    return capture_dir / 'ovperf-nsys__cold.capture-evidence.json'


def test_split_phase_evidence_is_not_left_bound_to_an_earlier_report(tmp_path, monkeypatch):
    sidecar = _standalone_split_pass_that_writes_no_report(tmp_path, monkeypatch)

    evidence = json.loads(sidecar.read_text())
    assert evidence['capture_state'] == 'failed'
    assert 'owning_report_sha256' not in evidence and 'nodeids' not in evidence


def test_publisher_lists_no_attempt_for_a_split_pass_that_wrote_no_report(tmp_path, monkeypatch):
    db = pytest.importorskip('ovperf_publisher.db', reason='ovperf-publisher reads capture evidence')
    _standalone_split_pass_that_writes_no_report(tmp_path, monkeypatch)

    assert db.discover_capture_attempts(tmp_path) == []


def test_split_binding_ignores_non_mapping_report(tmp_path):
    (tmp_path / 'ovperf-report.json').write_text('[]')
    runner._bind_split_capture_evidence(tmp_path / 'nsys/captures', {})


def test_split_binding_does_not_follow_a_sidecar_swapped_to_a_symlink(tmp_path, monkeypatch):
    capture_dir = tmp_path / 'nsys/captures'
    capture_dir.mkdir(parents=True)
    (tmp_path / 'ovperf-report.json').write_text(json.dumps({'tests': [{'nodeid': 'x::test'}]}))
    sidecar = capture_dir / 'phase.capture-evidence.json'
    sidecar.write_text(json.dumps({'schema': 'ovperf-capture-evidence-v1', 'nodeids': ['x::test']}))
    victim = tmp_path / 'unrelated.json'
    victim.write_text('retain me')
    read_bytes = Path.read_bytes

    def swap_after_read(path):
        data = read_bytes(path)
        if path == sidecar:
            path.unlink()
            path.symlink_to(victim)
        return data

    monkeypatch.setattr(Path, 'read_bytes', swap_after_read)
    runner._bind_split_capture_evidence(capture_dir, {})
    assert victim.read_text() == 'retain me'


def test_stale_source_is_not_advertised_for_current_attempt(tmp_path):
    source = tmp_path / 'phase.qdstrm'
    source.write_bytes(b'old source')
    capture.write_capture_evidence(tmp_path, capture.build_nsys_prefix(), 0,
        output_base=tmp_path / 'phase', previous_sources={source.name: capture.native_report_snapshot(source)})
    payload = json.loads((tmp_path / 'phase.capture-evidence.json').read_text())
    assert payload['source_inputs'] == []
    assert payload['source_inventory_state'] == 'unknown'


def test_split_pass_worker_exit_is_not_a_profiler_exit(tmp_path, monkeypatch):
    capture_dir = tmp_path / 'nsys/captures'
    capture_dir.mkdir(parents=True)
    (tmp_path / 'ovperf-report.json').write_text(json.dumps({'tests': [{'nodeid': 'x::test'}]}))
    args = argparse.Namespace(capture_nsys='fake', capture_gpu_metrics=False, capture_cpu_sampling=False)
    prepared = capture.PreparedNsysSplitCapture(command=['worker'],
        env={capture.CAPTURE_NSYS_SPLIT_PREFIX_ENV: 'fake profile'}, capture_dir=capture_dir)
    monkeypatch.setattr(runner, 'prepare_nsys_split_capture', lambda **_kwargs: prepared)
    monkeypatch.setattr(runner.subprocess, 'run', lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 7))
    assert runner._run_split_capture_pass(args, ['worker'], capture_dir) == 7
    payload = json.loads((capture_dir / 'capture-evidence.json').read_text())
    assert payload['profiler_exit_code'] is None
    assert payload['worker_exit_code'] == 7
    assert payload['attempt_kind'] == 'split_pass'


@pytest.mark.parametrize('authoritative', [True, False])
@pytest.mark.parametrize('interrupted', [False, True])
def test_successful_capture_keeps_ownership_during_and_after_metric_export(tmp_path, monkeypatch, authoritative, interrupted):
    import hashlib
    from ovperf.ovrtx_nsys_metrics import TestGpuMetrics
    pytest.importorskip("ovperf_publisher.db", reason="checks the reports with ovperf-publisher, which is not installed")
    from ovperf_publisher.db import _report_capture_path, discover_capture_attempts, discover_nsys_captures
    node = 'x::test'
    frame_metric = {'name': 'ovrtx.render.frame_time.average_steady_state', 'value': 20, 'unit': 'ms', 'source': 'test'}
    payload = {'tests': [{'nodeid': node, 'outcome': 'passed', 'metrics': [frame_metric],
        'artifacts': [{'name': 'nsys-report', 'path': 'nsys/captures/ovperf-nsys.nsys-rep'}]}]}
    report = tmp_path / 'ovperf-report.json'
    if authoritative:
        report.write_text(json.dumps(payload))
    captures = tmp_path / 'nsys/captures'
    captures.mkdir(parents=True)
    native = captures / 'ovperf-nsys.nsys-rep'
    command = capture.build_nsys_command(['worker'], native.with_suffix(''), nsys='fake', cpu_sampling=False)
    prepared = capture.PreparedNsysCapture(command=command, env={}, artifact_path=native, nsys='fake')
    args = argparse.Namespace(report_dir=str(tmp_path), capture='nsys', capture_nsys='fake',
        capture_gpu_metrics=False, capture_cpu_sampling=False)
    monkeypatch.setattr(runner, 'prepare_nsys_capture', lambda **_kwargs: prepared)
    monkeypatch.setattr(runner, 'get_nsys_version', lambda _nsys: '2026.5.1')
    def profile(cmd, **kwargs):
        native.write_bytes(b'current native')
        (tmp_path / 'nsys/ovperf-report.json').write_text(json.dumps({'tests': [
            {'nodeid': node, 'metrics': [frame_metric], 'artifacts': [
                {'name': 'nsys-report', 'path': 'captures/ovperf-nsys.nsys-rep'}]}]}))
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(runner.subprocess, 'run', profile)
    def export(*_args, **_kwargs):
        evidence = json.loads((captures / 'capture-evidence.json').read_bytes())
        assert evidence['finalized'] is True
        assert evidence['profiler_exit_code'] == 0
        assert evidence['native_reports'] == [native.name]
        assert _report_capture_path(tmp_path, 'nsys/captures/ovperf-nsys.nsys-rep') == (native, None)
        [attempt] = discover_capture_attempts(tmp_path)
        assert attempt['state'] == 'unverified_native'
        if interrupted:
            raise SystemExit(143)
        return tmp_path / 'native.sqlite'
    monkeypatch.setattr(runner, 'export_sqlite', export)
    monkeypatch.setattr(runner, 'derive_metrics', lambda _database: {
        node: TestGpuMetrics(node, frames=2, cuda_kernel_launches=4, cuda_kernel_time_ms=1.5)})
    if interrupted:
        with pytest.raises(SystemExit):
            runner._run_local_nsys_capture(args, [node], None)
    else:
        assert runner._run_local_nsys_capture(args, [node], None) == 0
    if not authoritative:
        report = tmp_path / 'nsys/ovperf-report.json'
    changed = json.loads(report.read_bytes())
    assert changed['tests'][0]['metrics'][0] == frame_metric
    assert any(metric.get('source') == 'nsys' for metric in changed['tests'][0]['metrics']) is not interrupted
    evidence = json.loads((captures / 'capture-evidence.json').read_bytes())
    assert evidence['owning_report_sha256'] == hashlib.sha256(report.read_bytes()).hexdigest()
    assert len(discover_capture_attempts(tmp_path)) == 1
    assert discover_nsys_captures(tmp_path)[0]['capture_request']['nvtx'] is True


def test_rebinding_preserves_narrow_ownership_and_rejects_foreign_sidecars(tmp_path):
    import hashlib
    report = tmp_path / 'ovperf-report.json'
    before = json.dumps({'tests': [{'nodeid': 'first'}]}).encode()
    report.write_bytes(before)
    captures = tmp_path / 'nsys/captures'
    captures.mkdir(parents=True)
    for name, node, digest in [('owned', 'first', hashlib.sha256(before).hexdigest()),
                               ('foreign_node', 'second', hashlib.sha256(before).hexdigest()),
                               ('foreign_hash', 'first', '0' * 64)]:
        (captures / f'{name}.capture-evidence.json').write_text(json.dumps({
            'schema': 'ovperf-capture-evidence-v1', 'owning_report_sha256': digest, 'nodeids': [node]}))
    foreign_before = (captures / 'foreign_node.capture-evidence.json').read_bytes()
    report.write_text(json.dumps({'tests': [{'nodeid': 'first'}, {'nodeid': 'second'}]}))
    capture.rebind_capture_evidence(report, before)
    owned = json.loads((captures / 'owned.capture-evidence.json').read_bytes())
    assert owned['owning_report_sha256'] == hashlib.sha256(report.read_bytes()).hexdigest()
    assert owned['nodeids'] == ['first']
    assert (captures / 'foreign_node.capture-evidence.json').read_bytes() == foreign_before
    assert json.loads((captures / 'foreign_hash.capture-evidence.json').read_bytes())['owning_report_sha256'] == '0' * 64


@pytest.mark.parametrize('stop_phase', ['profile', 'version_probe'])
def test_lost_terminal_record_remains_unknown_even_with_a_native_file(tmp_path, monkeypatch, stop_phase):
    pytest.importorskip("ovperf_publisher.db", reason="checks the reports with ovperf-publisher, which is not installed")
    from ovperf_publisher.db import discover_capture_attempts, discover_nsys_captures
    report = tmp_path / 'ovperf-report.json'
    report_bytes = json.dumps({'tests': [{'nodeid': 'x::test', 'outcome': 'passed'}]}).encode()
    report.write_bytes(report_bytes)
    capture_dir = tmp_path / 'nsys/captures'
    capture_dir.mkdir(parents=True)
    native = capture_dir / 'ovperf-nsys.nsys-rep'
    prepared = capture.PreparedNsysCapture(command=['fake', 'profile', '-o', str(native.with_suffix(''))],
        env={}, artifact_path=native, nsys='fake')
    monkeypatch.setattr(runner, 'prepare_nsys_capture', lambda **_kwargs: prepared)
    def stop_without_a_terminal_diagnostic(cmd, **kwargs):
        native.write_bytes(b'unverified native left behind')
        raise SystemExit(143)
    monkeypatch.setattr(runner, 'get_nsys_version',
        stop_without_a_terminal_diagnostic if stop_phase == 'version_probe' else lambda _nsys: '2026.5.1')
    monkeypatch.setattr(runner.subprocess, 'run', stop_without_a_terminal_diagnostic)
    args = argparse.Namespace(report_dir=str(tmp_path), capture='nsys', capture_nsys='fake',
        capture_gpu_metrics=False, capture_cpu_sampling=False)
    with pytest.raises(SystemExit):
        runner._run_local_nsys_capture(args, ['x::test'], None)
    [attempt] = discover_capture_attempts(tmp_path)
    assert attempt['state'] == 'unknown'
    assert attempt['finalized'] is False
    assert attempt['profiler_exit_code'] is None
    assert 'failure_reason' not in attempt
    assert attempt['recovery_available'] == 'unknown'
    assert discover_nsys_captures(tmp_path) == []
    assert report.read_bytes() == report_bytes


def test_split_capture_warns_when_only_older_reports_exist(tmp_path, monkeypatch, capsys):
    capture_dir = tmp_path / 'nsys/captures'
    capture_dir.mkdir(parents=True)
    (capture_dir / 'scene__cold.nsys-rep').write_bytes(b'from an earlier capture')
    args = argparse.Namespace(capture_nsys='fake', capture_gpu_metrics=False, capture_cpu_sampling=False)
    prepared = capture.PreparedNsysSplitCapture(command=['worker'],
        env={capture.CAPTURE_NSYS_SPLIT_PREFIX_ENV: 'fake profile'}, capture_dir=capture_dir)
    monkeypatch.setattr(runner, 'prepare_nsys_split_capture', lambda **_kwargs: prepared)
    monkeypatch.setattr(runner.subprocess, 'run', lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 0))

    assert runner._run_split_capture_pass(args, ['worker'], capture_dir) == 0

    assert 'produced no .nsys-rep' in capsys.readouterr().err
