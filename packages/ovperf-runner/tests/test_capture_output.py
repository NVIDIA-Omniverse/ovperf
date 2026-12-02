# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

from ovperf import capture


@pytest.fixture
def windows_pipe_api(monkeypatch):
    api = SimpleNamespace(ERROR_BROKEN_PIPE=109)
    monkeypatch.setitem(sys.modules, '_winapi', api)
    monkeypatch.setitem(sys.modules, 'msvcrt', SimpleNamespace(get_osfhandle=lambda fd: fd + 100))
    return api


@pytest.mark.parametrize('available', [0, 2, 100000])
def test_windows_pipe_read_only_consumes_available_bounded_bytes(monkeypatch, windows_pipe_api, available):
    def peek(handle, size):
        assert (handle, size) == (107, 0)
        return available, 0

    def read(fd, size):
        assert (fd, size) == (7, min(4096, available))
        assert available
        return b'x' * size

    windows_pipe_api.PeekNamedPipe = peek
    monkeypatch.setattr(capture.os, 'read', read)
    if available:
        assert capture._read_windows_pipe(7, 4096) == b'x' * min(4096, available)
    else:
        with pytest.raises(BlockingIOError):
            capture._read_windows_pipe(7, 4096)


@pytest.mark.parametrize('winerror', [109, 6])
def test_windows_pipe_read_distinguishes_eof_and_unexpected_errors(windows_pipe_api, winerror):
    error = OSError('pipe error')
    error.winerror = winerror

    def peek(_handle, _size):
        raise error

    windows_pipe_api.PeekNamedPipe = peek
    if winerror == 109:
        assert capture._read_windows_pipe(7, 4096) == b''
    else:
        with pytest.raises(OSError) as caught:
            capture._read_windows_pipe(7, 4096)
        assert caught.value is error


@pytest.mark.parametrize('cancelled', [False, True])
@pytest.mark.parametrize('legacy_windows', [False, True])
def test_real_capture_process_output_deadline_and_pipe_cleanup(cancelled, legacy_windows):
    # Isolate cleanup so a blocked reader fails the test instead of hanging pytest.
    program = textwrap.dedent('''
        import os, subprocess, sys, threading
        from ovperf import capture

        if LEGACY_WINDOWS and sys.platform != 'win32':
            import select
            from types import SimpleNamespace

            # Emulate only the availability query; consume real subprocess pipes.
            sys.modules['_winapi'] = SimpleNamespace(ERROR_BROKEN_PIPE=109,
                PeekNamedPipe=lambda fd, size: (int(bool(select.select([fd], [], [], 0)[0])), 0))
            sys.modules['msvcrt'] = SimpleNamespace(get_osfhandle=lambda fd: fd)
            capture.sys = SimpleNamespace(platform='win32', version_info=(3, 10),
                                          stdout=sys.stdout, stderr=sys.stderr)

        before = set(threading.enumerate())
        diagnostics = {}
        retained = None
        try:
            with capture.observe_nsys_output(diagnostics) as streams:
                retained = os.dup(streams['stdout'])
                code = "import sys,time; print('worker progress', file=sys.stderr, flush=True); print('Importer error status: The importer timed out.', flush=True)"
                if CANCELLED:
                    code += "; time.sleep(30)"
                try:
                    subprocess.run([sys.executable, '-c', code], check=True,
                                   timeout=0.5 if CANCELLED else 5, **streams)
                except subprocess.TimeoutExpired:
                    assert CANCELLED
                else:
                    assert not CANCELLED
            assert diagnostics == {'failure_reason': 'importer_timeout'}
            assert set(threading.enumerate()) == before
            for fd in streams.values():
                try:
                    os.fstat(fd)
                except OSError:
                    pass
                else:
                    raise AssertionError('capture writer still open')
        finally:
            if retained is not None:
                os.close(retained)
    ''').replace('CANCELLED', repr(cancelled)).replace('LEGACY_WINDOWS', repr(legacy_windows))
    result = subprocess.run([sys.executable, '-c', program], check=True,
                            capture_output=True, text=True, timeout=10)
    assert result.stdout == 'Importer error status: The importer timed out.\n'
    assert result.stderr == 'worker progress\n'
