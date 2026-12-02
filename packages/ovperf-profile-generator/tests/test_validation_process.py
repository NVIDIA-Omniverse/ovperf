# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SQLite spill belongs to the operation, including concurrent library callers."""
import os
import sqlite3
import time
import tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pytest
from ovperf import profile_validation_v3 as validation


def spill(observe=None):
    # Exceed SQLite's sorter buffer, keeping the test's disk use bounded.
    with sqlite3.connect(':memory:') as db:
        db.execute('PRAGMA temp_store=FILE')
        db.execute('PRAGMA cache_size=-64')
        db.execute('CREATE TABLE rows(value TEXT)')
        db.executemany('INSERT INTO rows VALUES(?)', ((str(i)+'x'*1024,) for i in range(20000)))
        rows = db.execute('SELECT value,lag(value) OVER(ORDER BY value) FROM rows ORDER BY substr(value,2)')
        next(rows)
        if observe is not None:
            observe()
        for _ in rows:
            pass
    return True


def test_direct_validator_checks_cancellation_before_missing_evidence(tmp_path):
    error = RuntimeError('collection owner lost')
    def check():
        raise error
    with pytest.raises(RuntimeError, match='collection owner lost') as caught:
        validation.validate_bundle(tmp_path, {}, progress=check, temp_dir=tmp_path)
    assert caught.value is error


def test_owned_sort_spill_is_charged_and_cleaned(tmp_path):
    from ovperf.profile_process import run
    with pytest.raises(ValueError, match='temporary-disk limit'):
        # Hold the spill cursor while the parent crosses its 200 ms sampling
        # interval. Otherwise a fast sorter can finish between two samples.
        run(spill, (), {}, temp_dir=tmp_path, max_temp_bytes=2*1024**2,
            callbacks={'observe': lambda: time.sleep(.25)})
    assert list(tmp_path.iterdir()) == []


def test_concurrent_workers_do_not_touch_parent_sqlite_or_each_other(tmp_path):
    from ovperf.profile_process import run
    with sqlite3.connect(':memory:') as unrelated:
        unrelated.execute('CREATE TEMP TABLE keep(value)')
        unrelated.execute('INSERT INTO keep VALUES(42)')
        old = unrelated.execute('PRAGMA temp_store_directory').fetchone()
        with ThreadPoolExecutor(2) as pool:
            good = pool.submit(run, spill, (), {}, temp_dir=tmp_path)
            bad = pool.submit(run, spill, (), {}, temp_dir=tmp_path, max_temp_bytes=1)
            with pytest.raises(ValueError, match='temporary-disk limit'):
                bad.result()
            assert good.result()
        assert unrelated.execute('SELECT value FROM keep').fetchone() == (42,)
        assert unrelated.execute('PRAGMA temp_store_directory').fetchone() == old
    assert list(tmp_path.iterdir()) == []


def test_worker_loss_cleans_up_scratch(tmp_path):
    from ovperf.profile_process import run
    with pytest.raises(RuntimeError, match='worker exited'):
        run(os._exit, (17,), {}, temp_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_callback_error_preserves_identity_and_cleans_up_scratch(tmp_path):
    from ovperf.profile_process import run
    error = RuntimeError('cancelled')
    def check():
        raise error
    with pytest.raises(RuntimeError) as caught:
        run(time.sleep, (10,), {}, temp_dir=tmp_path, check=check)
    assert caught.value is error
    assert list(tmp_path.iterdir()) == []


def test_library_generation_keeps_unrelated_temporary_tables(tmp_path):
    from ovperf.hot_path_v3 import build_sqlite
    source = tmp_path/'source.sqlite'
    with sqlite3.connect(source) as db:
        db.execute('CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,globalTid INTEGER,textId INTEGER,text TEXT)')
        db.execute("INSERT INTO NVTX_EVENTS VALUES(100,200,59,16777217,NULL,'parent')")
    with sqlite3.connect(':memory:') as unrelated:
        unrelated.execute('CREATE TEMP TABLE keep(value)')
        unrelated.execute('INSERT INTO keep VALUES(42)')
        old = unrelated.execute('PRAGMA temp_store_directory').fetchone()
        def observe(usage):
            assert unrelated.execute('PRAGMA temp_store_directory').fetchone() == old
        build_sqlite(source, tmp_path/'bundle', source={}, start_ns=100, end_ns=200, progress=observe)
        assert unrelated.execute('SELECT value FROM keep').fetchone() == (42,)


def invoke(callback):
    return callback({'items': ((i, iter(range(2))) for i in range(1000))})


def test_worker_streams_ai_iterators_and_calls_back_on_owner_thread(tmp_path):
    import threading
    from ovperf.profile_process import run
    owner = threading.get_ident()
    def callback(value):
        assert threading.get_ident() == owner
        first = next(value['items'])
        assert first[0] == 0 and list(first[1]) == [0, 1]
        return 'accepted'
    assert run(invoke, (), {}, callbacks={'callback': callback}, temp_dir=tmp_path) == 'accepted'
    assert list(tmp_path.iterdir()) == []


def storage_full():
    with sqlite3.connect(Path(tempfile.gettempdir())/'full.sqlite') as db:
        db.execute('PRAGMA max_page_count=2')
        db.execute('CREATE TABLE rows(value BLOB)')
        db.execute('INSERT INTO rows VALUES(zeroblob(1000000))')


def test_actual_sqlite_full_preserves_error_code_and_cleans_scratch(tmp_path):
    from ovperf.profile_process import run
    with pytest.raises(sqlite3.OperationalError, match='full') as caught:
        run(storage_full, (), {}, temp_dir=tmp_path)
    assert getattr(caught.value, 'sqlite_errorcode', None) == getattr(sqlite3, 'SQLITE_FULL', None)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('limits,message', [({'max_seconds': .01}, 'processing-time'),
                                          ({'max_memory_bytes': 1}, 'resident-memory')])
def test_validation_worker_limits_cleanup(tmp_path, limits, message):
    from ovperf.profile_process import run
    with pytest.raises(ValueError, match=message):
        run(time.sleep, (10,), {}, temp_dir=tmp_path, **limits)
    assert list(tmp_path.iterdir()) == []


def test_failed_worker_setup_preserves_original_cause(tmp_path):
    from ovperf.profile_process import run
    with pytest.raises(FileNotFoundError):
        run(spill, (), {}, temp_dir=tmp_path/'missing')
    assert list(tmp_path.iterdir()) == []


def test_generation_callback_cancel_preserves_previous_output_and_source(tmp_path):
    from ovperf.hot_path_v3 import build_sqlite
    import hashlib
    source = tmp_path/'source.sqlite'
    with sqlite3.connect(source) as db:
        db.execute('CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,globalTid INTEGER,textId INTEGER,text TEXT)')
        db.execute("INSERT INTO NVTX_EVENTS VALUES(100,200,59,16777217,NULL,'parent')")
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    output = tmp_path/'bundle'
    output.mkdir()
    (output/'index.html').write_text('previous accepted bundle')
    error = RuntimeError('owner cancelled')
    def cancel(usage):
        raise error
    with pytest.raises(RuntimeError) as caught:
        build_sqlite(source, output, source={}, progress=cancel)
    assert caught.value is error
    assert (output/'index.html').read_text() == 'previous accepted bundle'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ['bundle','source.sqlite']


def test_store_schema_setup_closes_connection_on_failure(tmp_path, monkeypatch):
    from ovperf import hot_path_v3 as v3
    from ovperf.profile_common import _ClosingSQLiteConnection
    connections=[]
    class Broken(_ClosingSQLiteConnection):
        def executescript(self, sql):
            raise sqlite3.OperationalError('schema setup failed')
    def connect(path):
        db=sqlite3.connect(path, factory=Broken)
        connections.append(db)
        return db
    monkeypatch.setattr(v3,'_connection',connect)
    with pytest.raises(sqlite3.OperationalError,match='schema setup failed'):
        v3.Store(tmp_path/'database',{}, {}, lambda *args: None)
    with pytest.raises(sqlite3.ProgrammingError,match='closed'):
        connections[0].execute('SELECT 1')


def fast_write():
    (Path(tempfile.gettempdir())/'fast').write_bytes(b'x'*(3*1024**2))
    return True


def test_fast_worker_cannot_skip_final_disk_check(tmp_path):
    from ovperf.profile_process import run
    with pytest.raises(ValueError,match='temporary-disk limit'):
        run(fast_write,(),{},temp_dir=tmp_path,max_temp_bytes=1024**2)
    assert list(tmp_path.iterdir()) == []


class KeywordError(Exception):
    def __init__(self, *, reason):
        super().__init__(reason)


def custom_failure():
    raise KeywordError(reason='setup failed')


def caused_failure():
    try:
        storage_full()
    except sqlite3.Error as exc:
        raise ValueError('SQLite processing failed: '+str(exc)) from exc


def test_unusual_worker_exception_returns_promptly(tmp_path):
    from ovperf.profile_process import run
    with pytest.raises(RuntimeError,match='KeywordError: setup failed'):
        run(custom_failure,(),{},temp_dir=tmp_path,max_seconds=5)
    assert list(tmp_path.iterdir()) == []


def test_worker_exception_preserves_sqlite_cause(tmp_path):
    from ovperf.profile_process import run
    with pytest.raises(ValueError,match='SQLite processing failed') as caught:
        run(caused_failure,(),{},temp_dir=tmp_path)
    assert isinstance(caught.value.__cause__, sqlite3.OperationalError)
    assert getattr(caught.value.__cause__, 'sqlite_errorcode', None) == getattr(sqlite3, 'SQLITE_FULL', None)
    assert list(tmp_path.iterdir()) == []


def test_supervisor_setup_failure_reaps_started_child(tmp_path,monkeypatch):
    from ovperf import profile_process
    processes=[]
    popen=profile_process.subprocess.Popen
    def start(*args,**kwargs):
        process=popen(*args,**kwargs)
        processes.append(process)
        return process
    def fail(_thread):
        raise RuntimeError('cannot start reader')
    monkeypatch.setattr(profile_process.subprocess,'Popen',start)
    monkeypatch.setattr(profile_process.threading.Thread,'start',fail)
    with pytest.raises(RuntimeError,match='cannot start reader'):
        profile_process.run(time.sleep,(10,),{},temp_dir=tmp_path)
    assert len(processes)==1 and processes[0].poll() is not None
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def completed(tmp_path):
    import hashlib
    import json
    from ovperf.hot_path_v3 import build_sqlite
    from ovperf.profile_common import analysis_request
    native=tmp_path/'capture.nsys-rep'
    native.write_bytes(b'native fixture')
    source=tmp_path/'capture.sqlite'
    with sqlite3.connect(source) as db:
        db.execute('CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,globalTid INTEGER,textId INTEGER,text TEXT)')
        db.execute("INSERT INTO NVTX_EVENTS VALUES(100,200,59,16777217,NULL,'parent')")
    request=analysis_request({'path':native.name},bundle_version=3)
    bundle=build_sqlite(source,tmp_path/'bundle',analysis_request=request,
        source={'capture':native.name,'sha256':hashlib.sha256(native.read_bytes()).hexdigest(),'size_bytes':native.stat().st_size})
    return native,bundle,request,json.loads((bundle/'manifest.json').read_text())


def test_reuse_keeps_telemetry_nonfatal(completed):
    from ovperf.profile_common import completed_bundle_matches
    native,bundle,request,_=completed
    def telemetry(_event):
        raise RuntimeError('telemetry unavailable')
    assert completed_bundle_matches(native,bundle,request,progress_observer=telemetry)


def test_reuse_preserves_control_errors_exact(completed):
    from ovperf.profile_common import completed_bundle_matches
    native,bundle,request,_=completed
    error=FileNotFoundError('lease control failed')
    calls=0
    def check():
        nonlocal calls
        calls+=1
        if calls==3: raise error
    with pytest.raises(FileNotFoundError) as caught:
        completed_bundle_matches(native,bundle,request,check=check)
    assert caught.value is error


def test_publisher_and_concurrent_reuse_use_isolated_validation(completed,tmp_path,monkeypatch):
    publisher_validate = pytest.importorskip("ovperf_publisher.hot_path_v3").validate_bundle
    from ovperf.profile_common import completed_bundle_matches
    native,bundle,request,manifest=completed
    monkeypatch.setenv('OVPERF_PROFILE_VALIDATION_WORKERS','2')
    calls=0
    error=RuntimeError('cancel this validation')
    def check():
        nonlocal calls
        calls+=1
        if calls==4: raise error
    with ThreadPoolExecutor(2) as pool:
        cancelled=pool.submit(validation.validate_bundle,bundle,manifest,progress=check,temp_dir=tmp_path)
        good=pool.submit(publisher_validate,bundle,manifest,temp_dir=tmp_path)
        with pytest.raises(RuntimeError) as caught: cancelled.result()
        assert caught.value is error
        assert good.result()
    assert completed_bundle_matches(native,bundle,request)
    assert not list(tmp_path.glob('.ovperf-sqlite-*'))
