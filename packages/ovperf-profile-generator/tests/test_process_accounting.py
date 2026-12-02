# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Descriptor races must not hide siblings or bypass operation control."""
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import psutil
import pytest

from ovperf import profile_process as product

pytestmark = pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux proc descriptors')


@pytest.fixture
def proc_scan(tmp_path, monkeypatch):
    """Inject one captured identity before a real, readable unlinked sibling."""
    source = tmp_path / 'spill'
    stream = source.open('w+b')
    stream.write(b'x' * 4096)
    stream.flush()
    source.unlink()
    sibling = psutil.Process(os.getpid())
    fake_pid = 999999999
    fd_dir = Path(f'/proc/{fake_pid}/fd')
    fd = fd_dir / '7'
    state = SimpleNamespace(operation='readable', lifecycle='live', attempts=0, identities=0,
                            denied=PermissionError(13, 'descriptor denied'), escaped=False)

    def running():
        state.identities += 1
        if state.lifecycle == 'unknown':
            raise psutil.AccessDenied(fake_pid)
        if state.lifecycle == 'vanished' and state.attempts:
            raise psutil.NoSuchProcess(fake_pid)
        return state.lifecycle != 'reused' and not (state.lifecycle == 'reused_after' and state.attempts)

    def status():
        if state.lifecycle in ('zombie', 'thread_alive') or state.lifecycle == 'exiting' and state.attempts >= 3:
            return psutil.STATUS_ZOMBIE
        if state.lifecycle == 'dead':
            return psutil.STATUS_DEAD
        return psutil.STATUS_RUNNING

    captured = SimpleNamespace(pid=fake_pid, is_running=running, status=status,
                               num_threads=lambda: 2 if state.lifecycle == 'thread_alive' else 1)
    monkeypatch.setattr(product, '_linux_process_tree', lambda root: [captured, sibling])
    real_iterdir, real_readlink, real_stat = Path.iterdir, os.readlink, Path.stat

    def deny(operation):
        if state.operation == operation and not (state.lifecycle == 'recover' and state.attempts >= 3):
            raise state.denied

    def iterdir(path):
        if path != fd_dir:
            return real_iterdir(path)
        state.attempts += 1
        deny('list')
        return iter([fd])

    def readlink(path, *args, **kwargs):
        if Path(path) != fd:
            return real_readlink(path, *args, **kwargs)
        deny('readlink')
        return '/elsewhere/etilqs_escape (deleted)' if state.escaped else str(tmp_path / 'owned') + ' (deleted)'

    def stat(path, *args, **kwargs):
        if path != fd:
            return real_stat(path, *args, **kwargs)
        deny('stat')
        return SimpleNamespace(st_dev=12345, st_ino=67890, st_size=8192)

    monkeypatch.setattr(Path, 'iterdir', iterdir)
    monkeypatch.setattr(os, 'readlink', readlink)
    monkeypatch.setattr(Path, 'stat', stat)
    try:
        yield tmp_path, state
    finally:
        stream.close()


@pytest.mark.parametrize('operation', ['list', 'readlink', 'stat'])
@pytest.mark.parametrize('lifecycle', ['zombie', 'dead', 'exiting', 'recover', 'vanished', 'reused'])
def test_exit_or_recovery_preserves_live_sibling(proc_scan, operation, lifecycle):
    root, state = proc_scan
    state.operation, state.lifecycle = operation, lifecycle
    assert product.temporary_bytes(root, os.getpid()) == (12288 if lifecycle == 'recover' else 4096)
    if lifecycle in ('exiting', 'recover'):
        assert state.attempts >= 3


@pytest.mark.parametrize('lifecycle', ['reused', 'reused_after', 'vanished'])
@pytest.mark.parametrize('escaped', [False, True])
def test_readable_changed_identity_discards_staged_observations(proc_scan, lifecycle, escaped):
    root, state = proc_scan
    state.lifecycle, state.escaped = lifecycle, escaped
    assert product.temporary_bytes(root, os.getpid()) == 4096
    assert state.identities > 0


@pytest.mark.parametrize('operation', ['list', 'readlink', 'stat'])
@pytest.mark.parametrize('lifecycle', ['live', 'unknown', 'thread_alive'])
def test_unverifiable_live_owner_fails_closed_with_cause(proc_scan, operation, lifecycle):
    root, state = proc_scan
    state.operation, state.lifecycle = operation, lifecycle
    started = time.monotonic()
    with pytest.raises(RuntimeError, match='cannot verify temporary-disk usage') as caught:
        product.temporary_bytes(root, os.getpid())
    assert isinstance(caught.value.__cause__, (PermissionError, psutil.AccessDenied))
    assert time.monotonic() - started < 1


def test_live_escaped_spill_still_fails(proc_scan):
    root, state = proc_scan
    state.escaped = True
    with pytest.raises(RuntimeError, match='escaped owned scratch'):
        product.temporary_bytes(root, os.getpid())


def test_terminal_leader_with_surviving_threads_is_not_complete(proc_scan):
    root, state = proc_scan
    state.lifecycle = 'thread_alive'
    with pytest.raises(RuntimeError, match='cannot verify temporary-disk usage'):
        product.temporary_bytes(root, os.getpid())


def test_missing_descriptor_directory_for_live_identity_is_not_complete(proc_scan):
    root, state = proc_scan
    state.operation = 'list'
    state.denied = FileNotFoundError(2, 'descriptor directory unavailable')
    with pytest.raises(RuntimeError, match='cannot verify temporary-disk usage') as caught:
        product.temporary_bytes(root, os.getpid())
    assert caught.value.__cause__ is state.denied


@pytest.mark.parametrize('operation', ['readlink', 'stat'])
def test_closed_descriptor_does_not_skip_sibling(proc_scan, operation):
    root, state = proc_scan
    state.operation = operation
    state.denied = FileNotFoundError(2, 'closed descriptor')
    assert product.temporary_bytes(root, os.getpid()) == 4096


def test_visible_and_unlinked_aliases_count_once(tmp_path):
    path = tmp_path / 'spill'
    with path.open('w+b') as stream:
        stream.write(b'x' * 4096)
        stream.flush()
        duplicate = os.dup(stream.fileno())
        try:
            assert product.temporary_bytes(tmp_path, os.getpid()) == 4096
            path.unlink()
            assert product.temporary_bytes(tmp_path, os.getpid()) == 4096
        finally:
            os.close(duplicate)


@pytest.mark.parametrize('mode', ['deadline', 'cancellation'])
def test_retry_obeys_original_control(proc_scan, mode):
    root, state = proc_scan
    state.operation = 'readlink'
    error = FileNotFoundError('owner lost during retry')
    def check():
        if state.attempts >= 2 and mode == 'cancellation':
            raise error
    start = time.monotonic()
    with pytest.raises(ValueError if mode == 'deadline' else FileNotFoundError) as caught:
        product.temporary_bytes(root, os.getpid(), check=check, deadline=start + .025)
    if mode == 'cancellation':
        assert caught.value is error
    else:
        assert 'processing-time' in str(caught.value)
    assert state.attempts >= 2 and time.monotonic() - start < .1


@pytest.mark.parametrize('deadline', [None, .025])
def test_denied_descendants_share_original_grace_and_deadline(proc_scan, monkeypatch, deadline):
    root, state = proc_scan
    state.operation, state.lifecycle = 'readlink', 'recover'
    captured = product._linux_process_tree(None)[0]
    class Next:
        pid = captured.pid
        def is_running(self):
            state.lifecycle = 'live'
            return True
        status = staticmethod(lambda: psutil.STATUS_RUNNING)
    monkeypatch.setattr(product, '_linux_process_tree', lambda _: [captured, Next()])
    clock = [0.0]
    monkeypatch.setattr(product.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(product.time, 'sleep', lambda duration: clock.__setitem__(0, clock[0] + duration))
    with pytest.raises(ValueError if deadline else RuntimeError):
        product.temporary_bytes(root, os.getpid(), deadline=deadline)
    assert clock[0] == pytest.approx(deadline or .1)


@pytest.mark.parametrize('control_error', [FileNotFoundError, PermissionError, psutil.AccessDenied])
def test_sampling_does_not_swallow_owner_control_errors(proc_scan, control_error):
    root, state = proc_scan
    error = control_error(123)
    def check():
        if state.attempts:
            raise error
    with pytest.raises(control_error) as caught:
        product.temporary_bytes(root, os.getpid(), check=check)
    assert caught.value is error


@pytest.mark.parametrize('sampler', ['parent', 'child'])
def test_slow_scratch_scan_backs_off_while_rss_and_final_check_continue(tmp_path, monkeypatch, sampler):
    from ovperf import hot_path_v3 as v3

    clock = [1.0]
    scans, memory_checks = [], []

    def slow_scan(*args, **kwargs):
        scans.append(clock[0])
        clock[0] += .3
        return 0

    def rss(pid):
        memory_checks.append(clock[0])
        return 0

    def exercise(control):
        control()
        control()
        assert scans == pytest.approx([1.0])
        assert memory_checks == pytest.approx([1.0, 1.3])
        clock[0] = 2.19
        control()
        assert scans == pytest.approx([1.0])
        clock[0] = 2.21
        control()
        assert scans == pytest.approx([1.0, 2.21])

    monkeypatch.setattr(product.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(product, 'temporary_bytes', slow_scan)
    if sampler == 'parent':
        def receive(messages, process, errors, control):
            exercise(control)
            return 'result', 'done'

        monkeypatch.setattr(product, '_process_tree_rss', rss)
        monkeypatch.setattr(product, '_receive_worker_message', receive)
        assert product.run(time.time, (), {}, temp_dir=tmp_path) == 'done'
    else:
        source = tmp_path / 'capture.sqlite'
        source.touch()
        builder = v3._SQLiteBundleBuilder(
            started=1.0, max_seconds=30, max_generation_seconds=30, ai_elapsed=0,
            next_rss_check=0.0, next_scratch_check=0.0, last_phase=None, last_tick=1.0,
            phase_seconds={}, scope={}, store=SimpleNamespace(timings={}, _active_timings={}),
            _process_tree_rss=rss, _scratch=tmp_path, sqlite_path=source,
            writer=None, progress=None, max_memory_bytes=1, max_temp_bytes=1,
        )
        exercise(lambda: builder._tick('output'))
        builder._tick('output', force=True)
    assert scans == pytest.approx([1.0, 2.21, 2.51])


@pytest.mark.parametrize('mode', ['deadline', 'cancellation'])
def test_final_accounting_rechecks_control_and_cleans_worker(tmp_path, monkeypatch, mode):
    state = dict(offset=0, cancelled=False, sampled=False)
    real_time, real_sample, real_start = time.monotonic, product.temporary_bytes, product.subprocess.Popen
    started = []
    error = RuntimeError('owner cancelled during accounting')

    def check():
        if state['cancelled']:
            raise error

    def sample(root, pid, **kwargs):
        total = real_sample(root, pid, **kwargs)
        if pid is None:
            state.update(sampled=True, offset=60 if mode == 'deadline' else 0, cancelled=mode == 'cancellation')
        return total

    def start(*args, **kwargs):
        child = real_start(*args, **kwargs)
        started.append(child)
        return child

    monkeypatch.setattr(product, 'temporary_bytes', sample)
    monkeypatch.setattr(product.time, 'monotonic', lambda: real_time() + state['offset'])
    monkeypatch.setattr(product.subprocess, 'Popen', start)
    with pytest.raises(ValueError if mode == 'deadline' else RuntimeError) as caught:
        product.run(time.sleep, (0,), {}, check=check, max_seconds=30, temp_dir=tmp_path,
                    finish=lambda *_: pytest.fail('must not promote after control expires'))
    if mode == 'cancellation':
        assert caught.value is error
    else:
        assert 'processing-time' in str(caught.value)
    assert state['sampled'] and started and all(child.poll() is not None for child in started)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('limits,message', [({'max_seconds': 1}, 'processing-time'),
    ({'max_seconds': 20, 'max_generation_seconds': 1}, 'non-AI processing-time')])
def test_generator_rechecks_clock_after_accounting(tmp_path, monkeypatch, limits, message):
    import hashlib
    import sqlite3
    from ovperf import hot_path_v3 as v3
    source = tmp_path / 'capture.sqlite'
    with sqlite3.connect(source) as db:
        db.execute('CREATE TABLE NVTX_EVENTS(start,end,eventType,globalTid,text)')
        db.execute("INSERT INTO NVTX_EVENTS VALUES(100,200,59,16777217,'parent')")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    output = tmp_path / 'bundle'
    output.mkdir()
    (output / 'previous').write_text('accepted')
    real_time, real_sample = time.monotonic, product.temporary_bytes
    offset = [0]
    progress = []
    def sample(*args, **kwargs):
        count = real_sample(*args, **kwargs)
        offset[0] = 5
        return count
    monkeypatch.setattr(product, 'temporary_bytes', sample)
    monkeypatch.setattr(product.time, 'monotonic', lambda: real_time() + offset[0])
    with pytest.raises(ValueError, match=message):
        v3._build_sqlite(source, output, options=v3._SQLiteBuildOptions(source={}, progress=progress.append, **limits))
    assert progress == [], 'must not report stale successful progress after accounting expires'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    assert (output / 'previous').read_text() == 'accepted'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['bundle', 'capture.sqlite']


def lose_worker_with_pipe_holder(pid_path):
    import subprocess
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    Path(pid_path).write_text(str(child.pid))
    os._exit(17)


def test_worker_loss_collects_descendant_holding_protocol_pipe(tmp_path):
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    previous = ctypes.c_int()
    assert libc.prctl(37, ctypes.byref(previous), 0, 0, 0) == 0  # GET_CHILD_SUBREAPER
    assert libc.prctl(36, 1, 0, 0, 0) == 0  # Reap our orphaned test descendant.
    pid_path = tmp_path / 'descendant.pid'
    collected = False
    try:
        with pytest.raises(RuntimeError, match='worker exited'):
            product.run(lose_worker_with_pipe_holder, (str(pid_path),), {}, temp_dir=tmp_path, max_seconds=5)
        pid = int(pid_path.read_text())
        observed, status = os.waitpid(pid, 0)
        collected = True
        assert observed == pid and os.WIFSIGNALED(status)
        assert not psutil.pid_exists(pid)
        assert not list(tmp_path.glob('.ovperf-sqlite-*'))
    finally:
        if pid_path.exists() and not collected:
            pid = int(pid_path.read_text())
            try:
                if os.waitpid(pid, os.WNOHANG)[0] == 0:
                    os.kill(pid, 9)
                    os.waitpid(pid, 0)
            except (ProcessLookupError, ChildProcessError):
                pass
        assert libc.prctl(36, previous.value, 0, 0, 0) == 0


def test_real_exiting_decoder_preserves_sibling(tmp_path, monkeypatch):
    import subprocess
    child_code = '''
import mmap,os,sys
memory=mmap.mmap(-1,64*1024**2)
for offset in range(0,len(memory),4096): memory[offset]=1
fds=[os.open('/dev/null',os.O_RDONLY) for _ in range(2048)]
print('ready',flush=True)
sys.stdin.buffer.read(1)
os._exit(0)
'''
    sibling = psutil.Process(os.getpid())
    observed = 0
    path = tmp_path / 'sibling'
    with path.open('w+b') as stream:
        stream.write(b'x' * 4096)
        stream.flush()
        path.unlink()
        for _ in range(4):
            child = subprocess.Popen([sys.executable, '-c', child_code], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            try:
                assert child.stdout.readline() == b'ready\n'
                captured = psutil.Process(child.pid)
                monkeypatch.setattr(product, '_linux_process_tree', lambda _: [captured, sibling])
                child.stdin.write(b'x'); child.stdin.flush()
                until = time.monotonic() + 1
                while time.monotonic() < until:
                    try:
                        os.readlink(f'/proc/{child.pid}/fd/0')
                    except PermissionError:
                        observed += 1
                        break
                    except FileNotFoundError:
                        break
                assert product.temporary_bytes(tmp_path, os.getpid()) == 4096
                assert child.wait(timeout=2) == 0  # Accounting must not consume exit status.
            finally:
                if child.poll() is None: child.kill()
                child.wait(); child.stdin.close(); child.stdout.close()
    if not observed:
        pytest.skip('kernel did not expose an exiting descriptor denial in four trials')


def test_real_live_nondumpable_process_fails_closed(tmp_path, monkeypatch):
    import subprocess
    child = subprocess.Popen([sys.executable, '-c',
        "import ctypes,sys;ctypes.CDLL(None).prctl(4,0);print('ready',flush=True);sys.stdin.buffer.read(1)"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert child.stdout.readline() == b'ready\n'
        captured = psutil.Process(child.pid)
        monkeypatch.setattr(product, '_linux_process_tree', lambda _: [captured])
        try:
            os.readlink(f'/proc/{child.pid}/fd/0')
        except PermissionError:
            with pytest.raises(RuntimeError, match='cannot verify temporary-disk usage'):
                product.temporary_bytes(tmp_path, os.getpid())
            assert child.poll() is None
        else:
            pytest.skip('host can inspect nondumpable processes')
    finally:
        child.kill(); child.wait(); child.stdin.close(); child.stdout.close()
