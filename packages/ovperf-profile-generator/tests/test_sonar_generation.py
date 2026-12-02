# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generation contracts retained while addressing scanner findings."""

import json
import sqlite3

import pytest

from ovperf import hot_path as legacy
from ovperf import hot_path_v3 as v3


@pytest.mark.parametrize('error_type', [ValueError, KeyboardInterrupt, SystemExit])
def test_sqlite_watchdog_retains_the_original_callback_exception(tmp_path, error_type):
    error = error_type('cancel generation')

    def fail(_phase):
        raise error

    store = v3.Store(tmp_path / 'scratch.sqlite', {}, {}, fail)
    try:
        store.db.set_progress_handler(store.watchdog, 1)
        with pytest.raises(sqlite3.OperationalError, match='interrupted'):
            store.db.execute('SELECT count(*) FROM records').fetchone()
        assert store.sql_error[1] is error
        assert store.sql_error[2].tb_next.tb_frame.f_code.co_name == "fail"
    finally:
        store.db.set_progress_handler(None, 0)
        store.db.close()


def test_tagged_group_identity_keeps_legacy_equivalence_classes():
    tagged = legacy._window_group_key({'group_id': 7, 'label': 'ignored'})
    fallback = legacy._window_group_key({'label': 'group_id', 'mode': '7'})
    assert tagged == ('group_id', '7')
    assert tagged != fallback
    assert len(tagged) == len(fallback)
    assert legacy._window_group_key({'group_id': '7', 'mode': 'different'}) == tagged
    assert legacy._window_group_key({'label': 'group_id', 'mode': '7', 'cohort': 'unclassified'}) == fallback
    for field in ('label', 'mode', 'cohort', 'cohort_inferred', 'process', 'global_tid', 'domain', 'domain_identity'):
        assert legacy._window_group_key({'label': 'group_id', 'mode': '7', field: 'different'}) != fallback


@pytest.mark.parametrize('missing,extra', [(False, False), (False, True), (True, False), (True, True)],
                         ids=['equal', 'superset', 'missing', 'incomparable'])
def test_nvtx_schema_requires_all_columns_even_with_unrelated_columns(tmp_path, missing, extra):
    columns = {'start': 10, 'end': 20, 'eventType': 59, 'globalTid': 16777217, 'textId': None}
    if missing:
        del columns['textId']
    if extra:
        columns['unrelated'] = 7
    capture = tmp_path / 'capture.sqlite'
    with sqlite3.connect(capture) as db:
        db.execute('CREATE TABLE NVTX_EVENTS(' + ','.join(f'"{name}" INTEGER' for name in columns) + ')')
        db.execute('INSERT INTO NVTX_EVENTS VALUES(' + ','.join('?' for _ in columns) + ')', tuple(columns.values()))
    if missing:
        with pytest.raises(legacy.HotPathError, match='^unsupported NVTX_EVENTS schema$'):
            legacy.extract_sqlite(capture, source={})
    else:
        result = legacy.extract_sqlite(capture, source={})
        assert len(result['events']) == 1
        assert result['events'][0]['start_ns'] == '10'


@pytest.mark.parametrize('ordered', [False, True])
def test_page_encoding_matches_canonical_bytes_for_nonuniform_and_unicode_rows(ordered):
    rows = [{'id': 'α', 'value': '<&>\u2028', 'extra': 1}, {'id': 'β', 'value': -0.0}]
    payload = {'id': 'page', 'kind': 'events', 'schema': v3.PAGE_SCHEMA, 'entries': rows}
    content, decoded_size = v3._encode_page(payload, ordered_entries=ordered)
    assert content == v3.script(payload)
    assert decoded_size is None


@pytest.mark.parametrize('workers', ['1', '2'])
def test_page_registration_keeps_each_lane_and_record_kind(tmp_path, monkeypatch, workers):
    database = tmp_path / 'capture.sqlite'
    with sqlite3.connect(database) as db:
        db.executescript('''
            CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,
                globalTid INTEGER,textId INTEGER,domainId INTEGER,text TEXT,eventId INTEGER PRIMARY KEY);
            INSERT INTO NVTX_EVENTS VALUES
                (10,90,59,16777217,NULL,0,'first lane',1),
                (20,80,59,16777218,NULL,0,'second lane',2);
            CREATE TABLE COMPOSITE_EVENTS(id INTEGER PRIMARY KEY,start INTEGER,globalTid INTEGER,cpuCycles INTEGER);
            INSERT INTO COMPOSITE_EVENTS VALUES(1,30,16777217,1),(2,40,16777218,1);
            CREATE TABLE PROCESSES(globalPid INTEGER,pid INTEGER,name TEXT);
            INSERT INTO PROCESSES VALUES(16777216,1,'python');
            CREATE TABLE StringIds(id INTEGER PRIMARY KEY,value TEXT);
            INSERT INTO StringIds VALUES(1,'function'),(2,'module.so');
            CREATE TABLE SAMPLING_CALLCHAINS(id INTEGER,stackDepth INTEGER,symbol INTEGER,module INTEGER);
            INSERT INTO SAMPLING_CALLCHAINS VALUES(1,0,1,2),(2,0,1,2);
        ''')
    monkeypatch.setenv('OVPERF_PROFILE_GENERATOR_WORKERS', workers)
    monkeypatch.setattr(v3, 'PAGE_ROWS', 1)
    bundle = v3._build_sqlite(database, tmp_path / 'bundle', options=v3._SQLiteBuildOptions(source={},
                              process='16777216', start_ns=0, end_ns=100))
    manifest = json.loads((bundle / 'manifest.json').read_text())
    [window] = v3.read_directory(bundle, manifest['catalog']['windows'])
    descriptor = window['detail_index']
    index = v3.load_page(bundle, {**descriptor, 'id': descriptor['resource_id']})
    pairs = set()
    for page in v3.read_directory(bundle, index['pages']):
        pairs.add((page['lane_id'], page['record_kind']))
        for record in v3.load_page(bundle, page)['entries']:
            assert record['lane_id'] == page['lane_id']
    assert pairs == {(lane, kind) for lane in ('16777217', '16777218')
                     for kind in ('events', 'samples', 'support_bands')}
