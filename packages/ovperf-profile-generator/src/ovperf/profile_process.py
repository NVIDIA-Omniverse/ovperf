# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Own SQLite scratch and its process tree across generation and validation."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing
import errno
import os
import importlib
from pathlib import Path
import pickle
import queue
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time

import psutil

from .profile_common import (DEFAULT_MAX_SECONDS, DEFAULT_MAX_MEMORY_BYTES,
    DEFAULT_MAX_TEMP_BYTES, _linux_process_tree, _process_tree_rss,
    _terminate_process_tree)

_DISK_USAGE_UNVERIFIABLE = 'cannot verify temporary-disk usage'
_USAGE_SAMPLE_SECONDS = .2
_IMPORT_PATH_FILE = 'import-path'
# Isolated mode (-I) keeps the working folder, PYTHONPATH and user site out of
# the worker's start-up; the worker then imports only from the caller's own
# absolute import roots, read from its private scratch folder.
_WORKER_BOOTSTRAP = '\n'.join((
    'import sys',
    f"with open(sys.argv[1] + '/{_IMPORT_PATH_FILE}', encoding='utf-8', errors='surrogateescape') as stream:",
    "    sys.path[:] = stream.read().split('\\0')",
    'from pathlib import Path',
    'from ovperf.profile_process import _worker',
    '_worker(Path(sys.argv[1]))',
))


def _worker_import_path():
    """Return the caller's absolute import roots without its working folder."""
    try:
        working = os.path.realpath(os.getcwd())
    except OSError:
        working = None
    roots = []
    for entry in sys.path:
        if not isinstance(entry, str) or not entry or not os.path.isabs(entry):
            continue  # '' and relative entries resolve against the working folder.
        if working is not None and os.path.realpath(entry) == working:
            continue
        if entry not in roots:
            roots.append(entry)
    return roots


def _scratch_check_after(started):
    finished = time.monotonic()
    # Each sampler spends at most a quarter of its steady-state time scanning.
    return finished + max(_USAGE_SAMPLE_SECONDS, 3 * (finished - started))


def _same_live_process(process):
    if not process.is_running():
        return False
    if process.status() in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD):
        # A zombie thread-group leader can still have live threads.
        if sys.platform.startswith('linux') and process.num_threads() > 1:
            raise psutil.AccessDenied(process.pid, msg='terminal leader has surviving threads')
        return False
    return True


def _temporary_entries(directory):
    try:
        with os.scandir(directory) as entries:
            yield from entries
    except (FileNotFoundError, PermissionError):
        # Preserve the walk's policy for disappeared or unreadable directories.
        pass


def _account_temporary_entry(entry, directories, sizes):
    try:
        # DirEntry.stat() does not populate file identities on Windows.
        info = os.stat(entry.path, follow_symlinks=False)
        if stat.S_ISDIR(info.st_mode):
            directories.append(entry.path)
            return
        if stat.S_ISLNK(info.st_mode):
            info = os.stat(entry.path)
    except OSError as error:
        # Match Path.is_file() for vanished paths, broken links and link loops.
        if (error.errno not in (errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP)
                and getattr(error, 'winerror', None) not in (21, 123, 1921)):
            raise
        return
    if stat.S_ISREG(info.st_mode):
        sizes[info.st_dev, info.st_ino] = info.st_size


def _visible_temporary_sizes(root, checkpoint):
    sizes, position = {}, 0
    root = os.fspath(root)
    directories = [root]
    while directories:
        directory = directories.pop()
        if directory != root and os.path.islink(directory):
            continue
        for entry in _temporary_entries(directory):
            if position % 256 == 0:
                checkpoint()
            position += 1
            _account_temporary_entry(entry, directories, sizes)
    return sizes


def _open_temporary_sizes(process, root):
    observed, escaped = {}, False
    if sys.platform.startswith('linux'):
        descriptors = list(Path(f'/proc/{process.pid}/fd').iterdir())
        for fd in descriptors:
            try:
                target = os.readlink(fd)
                owned = target.startswith(str(root) + os.sep)
                escaped |= Path(target).name.startswith('etilqs_') and not owned
                if owned:
                    info = fd.stat()
                    observed[info.st_dev, info.st_ino] = info.st_size
            except FileNotFoundError:
                continue
    else:
        for opened in process.open_files():
            path = Path(opened.path)
            escaped |= path.name.startswith('etilqs_') and not path.is_relative_to(root)
    return observed, escaped


def _retry_temporary_scan(exc, retry_until, deadline, checkpoint):
    # Exit can deny descriptors before Z; share one bounded grace per scan.
    now = time.monotonic()
    if retry_until is None:
        retry_until = min(now + .1, deadline if deadline is not None else float('inf'))
    checkpoint()
    now = time.monotonic()
    if now >= retry_until:
        raise RuntimeError(_DISK_USAGE_UNVERIFIABLE) from exc
    time.sleep(min(.01, retry_until - now))
    return retry_until


def _scan_temporary_process(process, root, checkpoint, retry_until, deadline):
    while True:
        checkpoint()
        try:
            if not _same_live_process(process):
                return None, retry_until
            observed, escaped = _open_temporary_sizes(process, root)
            if not _same_live_process(process):
                return None, retry_until
        except psutil.NoSuchProcess:
            return None, retry_until
        except (PermissionError, FileNotFoundError, psutil.AccessDenied) as exc:
            retry_until = _retry_temporary_scan(exc, retry_until, deadline, checkpoint)
            continue
        except OSError as exc:
            raise RuntimeError(_DISK_USAGE_UNVERIFIABLE) from exc
        if escaped:
            raise RuntimeError('SQLite temporary file escaped owned scratch')
        return observed, retry_until


def _process_temporary_sizes(processes, root, sizes, checkpoint, deadline):
    retry_until = None
    for process in processes:
        observed, retry_until = _scan_temporary_process(process, root, checkpoint, retry_until, deadline)
        if observed is not None:
            sizes.update(observed)


def temporary_bytes(root, pid, *, check=None, deadline=None):
    """Count each visible or unlinked owned file once; reject escaped SQLite spill."""
    def checkpoint():
        if check is not None:
            check()
        if deadline is not None and time.monotonic() >= deadline:
            raise ValueError('processing-time limit exceeded during SQLite work')

    checkpoint()
    root = Path(root).resolve()
    sizes = _visible_temporary_sizes(root, checkpoint)
    checkpoint()
    if pid is None:
        return sum(sizes.values())
    try:
        process = psutil.Process(pid)
        processes = (_linux_process_tree(process) if sys.platform.startswith('linux')
                     else [process, *process.children(recursive=True)])
    except psutil.NoSuchProcess:
        processes = []
    except (psutil.AccessDenied, OSError) as exc:
        raise RuntimeError(_DISK_USAGE_UNVERIFIABLE) from exc
    _process_temporary_sizes(processes, root, sizes, checkpoint, deadline)
    checkpoint()
    return sum(sizes.values())


def _read_worker_messages(process, messages):
    try:
        while True:
            messages.put(pickle.load(process.stdout))
    except BaseException:
        # Only the diagnostic crosses this thread boundary; EOF is normal.
        error = sys.exc_info()[1]
        try:
            messages.put(('closed', str(error)))
        finally:
            del error  # Do not retain this frame through the exception traceback.


def _receive_worker_message(messages, process, errors, control):
    while True:
        control()
        try:
            message = messages.get(timeout=.05)
        except queue.Empty:
            if process.poll() is not None:
                errors.seek(0)
                raise RuntimeError(f'SQLite worker exited ({process.returncode}) without a result: '
                                   + errors.read(4096).decode(errors='replace'))
            continue
        if message[0] == 'closed':
            errors.seek(0)
            raise RuntimeError(f'SQLite worker exited or protocol failed ({process.poll()}): {message[1]} '
                               + errors.read(4096).decode(errors='replace'))
        return message


def _unpack_worker_value(value, send, receive):
    if isinstance(value, _IteratorToken):
        def items():
            while True:
                send(('next', value.number))
                message = receive()
                if message[0] == 'stop':
                    return
                if message[0] == 'error':
                    raise _restore_error(message[1])
                yield _unpack_worker_value(message[1], send, receive)
        return items()
    if isinstance(value, dict):
        return {key: _unpack_worker_value(item, send, receive) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_unpack_worker_value(item, send, receive) for item in value)
    return value


def _check_worker_control(check, deadline):
    if check is not None:
        check()
    if time.monotonic() >= deadline:
        raise ValueError('processing-time limit exceeded during SQLite work')


def _check_worker_memory(process, max_memory_bytes):
    if _process_tree_rss(process.pid) > max_memory_bytes:
        raise ValueError('resident-memory limit exceeded during SQLite work')


def _check_worker_scratch(process, scratch, worker_finished, check_control, deadline, max_temp_bytes):
    started = time.monotonic()
    pid = process.pid if not worker_finished and process.poll() is None else None
    disk = temporary_bytes(scratch, pid, check=check_control, deadline=deadline)
    check_control()
    if disk > max_temp_bytes:
        raise ValueError('temporary-disk limit exceeded during SQLite work')
    return _scratch_check_after(started)


def _finish_worker(process, control, finish, message):
    while process.poll() is None:
        control()
        time.sleep(.01)
    if process.returncode:
        raise RuntimeError(f'SQLite worker exited ({process.returncode})')
    control(force=True)
    return finish(message[1],control) if finish is not None else message[1]


def run(function, args, options, *, temp_dir=None, check=None, callbacks=None,
        max_seconds=DEFAULT_MAX_SECONDS, max_memory_bytes=DEFAULT_MAX_MEMORY_BYTES,
        max_temp_bytes=DEFAULT_MAX_TEMP_BYTES, scratch_argument=None, finish=None,
        prefix='.ovperf-sqlite-'):
    """Execute trusted package code; callbacks stay in the caller's thread."""
    deadline = time.monotonic() + max_seconds
    if check is not None:
        check()
    callbacks = callbacks or {}
    with tempfile.TemporaryDirectory(prefix=prefix, dir=temp_dir) as temporary:
        scratch = Path(temporary).resolve()
        options = dict(options)
        if scratch_argument:
            options[scratch_argument] = scratch
        with (scratch/'request').open('wb') as stream:
            pickle.dump((function, args, options, tuple(callbacks)), stream)
        (scratch/_IMPORT_PATH_FILE).write_text('\0'.join(_worker_import_path()),
                                               encoding='utf-8', errors='surrogateescape')
        env = dict(os.environ, TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch),
                   SQLITE_TMPDIR=str(scratch))
        with (scratch/'stderr').open('w+b') as errors:
            process = subprocess.Popen([sys.executable, '-I', '-c', _WORKER_BOOTSTRAP, str(scratch)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, env=env,
                start_new_session=os.name != 'nt')
            reader = None
            try:
                messages = queue.Queue()

                reader = threading.Thread(target=_read_worker_messages, args=(process, messages), daemon=True)
                reader.start()
                next_rss = next_scratch = -float('inf')
                worker_finished = False
                def check_control():
                    _check_worker_control(check, deadline)
                def control(force=False):
                    nonlocal next_rss, next_scratch
                    check_control()
                    now = time.monotonic()
                    if force or now >= next_rss:
                        next_rss = now + _USAGE_SAMPLE_SECONDS
                        _check_worker_memory(process, max_memory_bytes)
                    if force or now >= next_scratch:
                        next_scratch = _check_worker_scratch(
                            process, scratch, worker_finished, check_control, deadline, max_temp_bytes)
                def receive():
                    return _receive_worker_message(messages, process, errors, control)
                def send(value):
                    pickle.dump(value, process.stdin)
                    process.stdin.flush()
                def unpack(value):
                    return _unpack_worker_value(value, send, receive)
                while True:
                    message = receive()
                    if message[0] == 'result':
                        worker_finished = True
                        return _finish_worker(process, control, finish, message)
                    if message[0] == 'error':
                        raise _restore_error(message[1])
                    _, name, values, keywords = message
                    result = callbacks[name](*unpack(values), **unpack(keywords))
                    control()
                    send(('return', result))
            finally:
                # Also reap decoders when the SQLite owner died before its pool.
                _terminate_process_tree(process)
                process.wait()
                if reader is not None and reader.ident is not None:
                    reader.join()
                process.stdin.close()
                process.stdout.close()


class _IteratorToken:
    def __init__(self, number):
        self.number = number


def _error_info(error, depth=0):
    return {'module': type(error).__module__, 'name': type(error).__name__, 'message': str(error),
            'attributes': {key: getattr(error, key) for key in ('errno', 'sqlite_errorcode', 'sqlite_errorname')
                           if isinstance(getattr(error, key, None), (str, int))},
            'cause': _error_info(error.__cause__, depth + 1) if error.__cause__ is not None and depth < 4 else None}


def _restore_error(info):
    try:
        kind=getattr(importlib.import_module(info['module']),info['name'])
        if not issubclass(kind,Exception): raise TypeError('nonstandard worker error')
        error=kind(info['message'])
    except Exception:
        error=RuntimeError(info['name']+': '+info['message'])
    for key,value in info['attributes'].items(): setattr(error,key,value)
    if info['cause'] is not None: error.__cause__=_restore_error(info['cause'])
    return error


def _pack_worker_value(value, iterators):
    if isinstance(value, Iterator):
        number = len(iterators)
        iterators[number] = value
        return _IteratorToken(number)
    if isinstance(value, dict):
        return {key: _pack_worker_value(item, iterators) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_pack_worker_value(item, iterators) for item in value)
    return value


def _worker_callback(name, incoming, send):
    def call(*args, **kwargs):
        iterators = {}
        def pack(value):
            return _pack_worker_value(value, iterators)
        send(('call', name, pack(args), pack(kwargs)))
        while True:
            message = pickle.load(incoming)
            if message[0] == 'return':
                return message[1]
            try:
                send(('item', pack(next(iterators[message[1]]))))
            except StopIteration:
                send(('stop',))
    return call


def _worker(scratch):
    incoming, outgoing = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr  # Package diagnostics must not corrupt the private protocol.
    def send(value):
        pickle.dump(value, outgoing)
        outgoing.flush()
    try:
        # This fresh interpreter exclusively owns SQLite's process-global setting.
        with closing(sqlite3.connect(':memory:')) as setup:
            directory = str(scratch).replace("'", "''")
            setup.execute("PRAGMA temp_store_directory='" + directory + "'")
            if setup.execute('PRAGMA temp_store_directory').fetchone() != (str(scratch),):
                raise RuntimeError('SQLite does not support owned temporary storage')
        with (scratch/'request').open('rb') as stream:
            function, args, options, callbacks = pickle.load(stream)

        options.update({name: _worker_callback(name, incoming, send) for name in callbacks})
        send(('result', function(*args, **options)))
    except BaseException:
        # Serialize the active failure, never its unpicklable traceback.
        error = sys.exc_info()[1]
        try:
            send(('error', _error_info(error)))
        finally:
            del error


if __name__ == '__main__':
    from ovperf.profile_process import _worker as worker
    worker(Path(sys.argv[1]))
