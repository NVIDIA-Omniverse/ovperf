# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cancellation crosses SQLite, reader-thread and child-process boundaries."""
import io
import gc
import queue
import sqlite3
import threading
import traceback
import weakref
from types import SimpleNamespace

import pytest

from ovperf import hot_path_v3 as v3
from ovperf import profile_process as process
from ovperf import profile_validation_v3 as validation


class TerminalFailure(BaseException):
    pass


ERRORS = [ValueError, EOFError, KeyboardInterrupt, SystemExit, TerminalFailure]


@pytest.mark.parametrize('error_type', ERRORS)
@pytest.mark.parametrize('callback_tracebacks', [False, True])
def test_validation_sqlite_restores_identity_traceback_and_cause(error_type, callback_tracebacks, capsys):
    error = error_type('stop validation')
    def fail():
        raise error
    _, callback, state = validation._validation_progress(fail)
    sqlite3.enable_callback_tracebacks(callback_tracebacks)
    try:
        with sqlite3.connect(':memory:') as db:
            db.set_progress_handler(callback, 1)
            with pytest.raises(error_type) as caught:
                try:
                    db.execute('SELECT 1')
                except sqlite3.Error as sql_error:
                    validation._validation_failure(sql_error, state)
        assert caught.value is error
        assert isinstance(error.__cause__, sqlite3.OperationalError)
        assert 'fail' in [frame.name for frame in traceback.extract_tb(error.__traceback__)]
        assert state == [None]
        assert capsys.readouterr().err == ''
    finally:
        sqlite3.enable_callback_tracebacks(False)


@pytest.mark.parametrize('error_type', ERRORS)
def test_generation_sqlite_failure_preserves_previous_bundle(tmp_path, monkeypatch, error_type):
    error = error_type('stop generation')
    captured = []
    def fail(_phase):
        raise error
    def ingest(builder):
        store = builder.store
        captured.append(store)
        store.tick = fail
        store.db.set_progress_handler(store.watchdog, 1)
        store.db.execute('SELECT 1')
    monkeypatch.setattr(v3._SQLiteBundleBuilder, '_ingest_source', ingest)
    output = tmp_path / 'bundle'
    output.mkdir()
    (output / 'previous').write_text('accepted')
    with pytest.raises(error_type) as caught:
        v3._build_sqlite(tmp_path / 'capture', output, options=v3._SQLiteBuildOptions(source={}))
    assert caught.value is error
    assert isinstance(error.__cause__, sqlite3.OperationalError)
    assert 'fail' in [frame.name for frame in traceback.extract_tb(error.__traceback__)]
    assert captured[0].sql_error is None
    assert (output / 'previous').read_text() == 'accepted'
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize('error_type', ERRORS)
def test_reader_delivers_closed_sentinel_without_thread_hook(monkeypatch, error_type):
    error = error_type('reader stopped')
    messages = queue.Queue()
    calls = []
    def read(_stream):
        if not calls:
            calls.append(True)
            return ('result', 42)
        raise error
    monkeypatch.setattr(process.pickle, 'load', read)
    hooks = []
    monkeypatch.setattr(threading, 'excepthook', hooks.append)
    child = SimpleNamespace(stdout=io.BytesIO())
    reader = threading.Thread(target=process._read_worker_messages, args=(child, messages))
    reader.start()
    reader.join(timeout=5)
    assert not reader.is_alive()
    assert messages.get_nowait() == ('result', 42)
    assert messages.get_nowait() == ('closed', 'reader stopped')
    assert not hooks and messages.empty()


@pytest.mark.parametrize('delivery_fails', [False, True])
def test_reader_releases_exception_frame_without_cyclic_gc(monkeypatch, delivery_fails):
    class Payload:
        pass

    references = []

    def read(_stream):
        payload = Payload()
        references.append(weakref.ref(payload))
        raise ValueError('reader stopped')

    def put(_message):
        if delivery_fails:
            raise RuntimeError('delivery failed')

    monkeypatch.setattr(process.pickle, 'load', read)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        try:
            process._read_worker_messages(SimpleNamespace(stdout=io.BytesIO()), SimpleNamespace(put=put))
        except RuntimeError as error:
            assert delivery_fails and str(error) == 'delivery failed'
        assert references and references[0]() is None
    finally:
        if was_enabled:
            gc.enable()


@pytest.mark.parametrize('expression,kind', [
    ("ValueError('worker stopped')", ValueError),
    ("EOFError('worker stopped')", EOFError),
    ("KeyboardInterrupt('worker stopped')", RuntimeError),
    ("SystemExit('worker stopped')", RuntimeError),
    ("type('TerminalFailure', (BaseException,), {})('worker stopped')", RuntimeError),
])
def test_worker_failure_metadata_is_delivered_and_child_reaped(tmp_path, monkeypatch, expression, kind):
    children = []
    start = process.subprocess.Popen
    def record(*args, **kwargs):
        child = start(*args, **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(process.subprocess, 'Popen', record)
    with pytest.raises(kind, match='worker stopped'):
        process.run(eval, (f'(_ for _ in ()).throw({expression})',), {},
                    temp_dir=tmp_path, max_seconds=20)
    assert children and all(child.poll() is not None for child in children)
    assert list(tmp_path.iterdir()) == []
