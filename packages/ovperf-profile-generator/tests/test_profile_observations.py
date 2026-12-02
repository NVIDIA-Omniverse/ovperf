# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib

import pytest

from ovperf import profile_common


def test_hash_observes_chunks_without_claiming_validated_items(tmp_path):
    source = tmp_path / 'capture.bin'
    source.write_bytes(b'a' * (2 * 1024 * 1024 + 13))
    events = []
    digest = profile_common._sha256(source, progress_observer=events.append)
    assert digest == hashlib.sha256(source.read_bytes()).hexdigest()
    assert any(0 < event['completed_bytes'] < source.stat().st_size for event in events)
    assert events[-1]['completed_bytes'] == source.stat().st_size
    assert all(event['state'] == 'active' and event['current_item'] == source.name for event in events)
    assert all(event['completed_items'] is None and event['total_items'] is None and event['unit'] == 'bytes' for event in events)


def test_copy_observes_chunks_without_claiming_atomic_registration(tmp_path):
    source, target = tmp_path / 'source.bin', tmp_path / 'target.bin'
    source.write_bytes(b'a' * (2 * 1024 * 1024 + 13))
    events = []
    result = profile_common.copyfile_with_progress(source, target, progress_observer=events.append,
                                                  current_item='bundle/resource.bin')
    assert result == target
    assert target.read_bytes() == source.read_bytes()
    assert any(0 < event['completed_bytes'] < source.stat().st_size for event in events)
    assert all(event['state'] == 'active' and event['current_item'] == 'bundle/resource.bin' for event in events)
    assert all(event['completed_items'] is None and event['total_items'] is None and event['unit'] == 'bytes' for event in events)


def test_optional_observer_errors_preserve_hash_result(tmp_path):
    source, target = tmp_path / 'source.bin', tmp_path / 'target.bin'
    source.write_bytes(b'original')
    def broken(event):
        raise RuntimeError('optional observer failed')
    assert profile_common._sha256(source, progress_observer=broken) == hashlib.sha256(b'original').hexdigest()


def test_optional_observer_errors_preserve_copy_result(tmp_path):
    source, target = tmp_path / 'source.bin', tmp_path / 'target.bin'
    source.write_bytes(b'original')
    def broken(event):
        raise RuntimeError('optional observer failed')
    profile_common.copyfile_with_progress(source, target, progress_observer=broken)
    assert target.read_bytes() == b'original'


def test_optional_observer_errors_preserve_validation_failure(tmp_path):
    source, target = tmp_path / 'source.bin', tmp_path / 'target.bin'
    source.write_bytes(b'original')
    def broken(event):
        raise RuntimeError('optional observer failed')
    assert not profile_common.completed_bundle_matches(source, tmp_path / 'missing', {}, progress_observer=broken)


def test_observed_hash_preserves_missing_file_error(tmp_path):
    source, target = tmp_path / 'source.bin', tmp_path / 'target.bin'
    source.write_bytes(b'original')
    def broken(event):
        raise RuntimeError('optional observer failed')
    with pytest.raises(FileNotFoundError):
        profile_common._sha256(tmp_path / 'missing', progress_observer=broken)


def test_validation_does_not_complete_an_invalid_bundle(tmp_path):
    source = tmp_path / 'source.bin'
    source.write_bytes(b'original')
    events = []
    assert not profile_common.completed_bundle_matches(source, tmp_path / 'missing', {}, progress_observer=events.append)
    assert events[0]['state'] == 'active'
    assert events[-1]['state'] == 'failed'
    assert all(event.get('completed_items', 0) == 0 for event in events)


def test_observed_copy_keeps_same_file_protection_for_hardlinks(tmp_path):
    source, target = tmp_path / 'source.bin', tmp_path / 'target.bin'
    source.write_bytes(b'original')
    target.hardlink_to(source)
    with pytest.raises(profile_common.shutil.SameFileError):
        profile_common.copyfile_with_progress(source, target, progress_observer=lambda event: None)
    assert source.read_bytes() == b'original'


def test_delivery_observer_coalesces_file_operations_and_flushes_latest(monkeypatch):
    monkeypatch.setattr(profile_common.time, 'monotonic', lambda: 0)
    events = []
    observe = profile_common.coalesce_delivery_observer(events.append)
    for i in range(1000):
        for operation in ('validate_bundle', 'hash', 'validate_result'):
            observe(dict(stage='validation', state='active', operation=operation,
                         current_item=f'{i}.bin', completed_bytes=i, completed_items=i))
    assert len(events) == 1
    observe.flush()
    assert events[-1]['completed_items'] == 999
    observe(dict(stage='validation', state='complete', operation='validate_result', completed_items=1000))
    observe(dict(stage='publication', state='active', operation='resources'))
    observe(dict(stage='publication', state='active', operation='commit_associations'))
    assert [event['operation'] for event in events[-2:]] == ['resources', 'commit_associations']
    assert events[-3]['state'] == 'complete'


def test_delivery_sampling_forwards_slow_activity_and_ignores_optional_failures(monkeypatch):
    clock = [0]
    monkeypatch.setattr(profile_common.time, 'monotonic', lambda: clock[0])
    events = []
    def observer(event):
        events.append(event)
        raise RuntimeError('optional observer')
    observe = profile_common.coalesce_delivery_observer(observer)
    observe(dict(stage='extraction', state='active', operation='extract', completed_bytes=0))
    observe(dict(stage='extraction', state='active', operation='extract', completed_bytes=10))
    clock[0] = .5
    observe(dict(stage='extraction', state='active', operation='extract', completed_bytes=20))
    assert [event['completed_bytes'] for event in events] == [0, 20]
    observe.flush()
    assert len(events) == 2


def test_delivery_transition_flushes_last_observation_of_previous_stage(monkeypatch):
    monkeypatch.setattr(profile_common.time, 'monotonic', lambda: 0)
    events = []
    observe = profile_common.coalesce_delivery_observer(events.append)
    observe(dict(stage='validation', state='active', operation='hash', completed_bytes=0))
    observe(dict(stage='validation', state='active', operation='hash', completed_bytes=123))
    observe(dict(stage='local_registration', state='active', operation='copy', completed_bytes=0))
    assert [event['completed_bytes'] for event in events] == [0, 123, 0]
