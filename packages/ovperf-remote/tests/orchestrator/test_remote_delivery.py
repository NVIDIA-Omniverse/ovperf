# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import subprocess
import tarfile
import threading

import pytest

pytest.importorskip("ovperf.remote", reason="these tests exercise ovperf-remote, which is not installed")

from ovperf import remote  # noqa: E402


def test_collection_reports_compressed_bytes_before_transfer_finishes(tmp_path, monkeypatch):
    received = threading.Event()
    events = []
    archive_path = tmp_path / 'fixture.tar.gz'
    with tarfile.open(archive_path, 'w:gz') as archive:
        member = tarfile.TarInfo('result.bin')
        member.size = 3000
        archive.addfile(member, io.BytesIO(b'x' * member.size))
    payload = archive_path.read_bytes()
    def observe(event):
        events.append(event)
        if event['stage'] == 'download' and event.get('completed_bytes', 0) > 0:
            received.set()
    def transfer(command, **kwargs):
        kwargs['stdout'].write(payload[:30])
        kwargs['stdout'].flush()
        assert received.wait(2), 'download stayed unobservable until subprocess exit'
        kwargs['stdout'].write(payload[30:])
        return subprocess.CompletedProcess(command, 0, stderr=b'')
    monkeypatch.setattr(remote, '_run_tracked_ssh_subprocess', transfer)
    result = remote._collect_remote_report(config=remote.RemoteRunConfig(hosts=(), report_dir=tmp_path),
        host='hidden-host', remote_report_dir='/private/remote', report_dir=tmp_path,
        destination=tmp_path / 'collected', metadata_dir=tmp_path, progress_observer=observe)
    assert result.returncode == 0
    download = [event for event in events if event['stage'] == 'download']
    assert download[-1]['state'] == 'completed'
    assert download[-1]['completed_bytes'] == len(payload)
    assert all(event['representation'] == 'compressed_archive' and event.get('total_bytes') is None for event in download)
    assert events[-1]['stage'] == 'extraction' and events[-1]['state'] == 'completed'
    assert events[-1]['completed_items'] == 1
    assert (tmp_path / 'collected/result.bin').read_bytes() == b'x' * 3000
    assert all('/private' not in str(event) and 'hidden-host' not in str(event) for event in events)


@pytest.mark.parametrize('broken_observer', [False, True])
def test_observed_extraction_preserves_malicious_archive_rejection(tmp_path, broken_observer):
    archive_path = tmp_path / 'fixture.tar.gz'
    with tarfile.open(archive_path, 'w:gz') as archive:
        member = tarfile.TarInfo('../escape')
        archive.addfile(member, io.BytesIO())
    events = []
    def observe(event):
        events.append(event)
        if broken_observer:
            raise RuntimeError('optional callback')
    with pytest.raises(ValueError, match='unsafe path'):
        remote._extract_tar_archive(archive_path, tmp_path / 'collected', progress_observer=observe)
    assert not (tmp_path / 'escape').exists()
    assert not any(event['state'] == 'completed' for event in events)


def test_extraction_reports_large_item_activity_and_verified_entry_counts(tmp_path, monkeypatch):
    clock = iter(i * .6 for i in range(10000))
    monkeypatch.setattr(remote.time, 'monotonic', lambda: next(clock))
    archive_path = tmp_path / 'fixture.tar.gz'
    with tarfile.open(archive_path, 'w:gz') as archive:
        member = tarfile.TarInfo('safe/result.bin')
        member.size = 2 * 1024 * 1024 + 7
        archive.addfile(member, io.BytesIO(b'x' * member.size))
    events = []
    remote._extract_tar_archive(archive_path, tmp_path / 'collected', progress_observer=events.append)
    assert any(0 < event.get('completed_bytes', 0) < member.size and event['completed_items'] == 0 for event in events)
    assert events[-1]['state'] == 'completed' and events[-1]['completed_items'] == 1
    assert all(event['current_item'] in (None, 'safe/result.bin') for event in events)


def test_extraction_samples_many_small_members_and_flushes_exact_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(remote.time, 'monotonic', lambda: 0)
    archive_path = tmp_path / 'many.tar.gz'
    with tarfile.open(archive_path, 'w:gz') as archive:
        for i in range(1000):
            member = tarfile.TarInfo(f'bundle/{i}.bin')
            member.size = 1
            archive.addfile(member, io.BytesIO(b'x'))
    events = []
    remote._extract_tar_archive(archive_path, tmp_path / 'collected', progress_observer=events.append)
    assert len(events) <= 3, 'Small members must not each enter the delivery model'
    assert events[-1]['state'] == 'completed'
    assert events[-1]['completed_items'] == 1000
    assert events[-1]['completed_bytes'] == 1000


@pytest.mark.parametrize('error', [RuntimeError, KeyboardInterrupt])
def test_extraction_ignores_optional_failures_but_keeps_cancellation(tmp_path, error):
    archive_path = tmp_path / 'fixture.tar.gz'
    with tarfile.open(archive_path, 'w:gz') as archive:
        member = tarfile.TarInfo('result.bin')
        member.size = 1
        archive.addfile(member, io.BytesIO(b'x'))
    def observe(event):
        raise error('observer')
    if error is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            remote._extract_tar_archive(archive_path, tmp_path / 'collected', progress_observer=observe)
    else:
        remote._extract_tar_archive(archive_path, tmp_path / 'collected', progress_observer=observe)
        assert (tmp_path / 'collected/result.bin').read_bytes() == b'x'
