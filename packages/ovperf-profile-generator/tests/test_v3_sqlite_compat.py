# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep v3 lookup identities stable across supported SQLite runtimes."""
import json
import sqlite3
from pathlib import Path

import pytest

from ovperf import hot_path_v3


@pytest.mark.parametrize('method', ['cursor', 'execute', 'executemany', 'executescript'])
def test_scratch_close_finalizes_retained_reused_cursor(tmp_path,method):
    from ovperf.profile_common import _ClosingSQLiteConnection
    path=tmp_path/'scratch.sqlite'
    db=sqlite3.connect(path,factory=_ClosingSQLiteConnection)
    db.executescript('CREATE TABLE rows(n); INSERT INTO rows VALUES(1),(2),(3);')
    if method=='cursor': cursor=db.cursor()
    elif method=='execute': cursor=db.execute('INSERT INTO rows VALUES(4)')
    elif method=='executemany': cursor=db.executemany('INSERT INTO rows VALUES(?)',[(4,)])
    else: cursor=db.executescript('INSERT INTO rows VALUES(4);')
    cursor.execute('SELECT * FROM rows')
    assert cursor.fetchone()==(1,)
    db.close()
    db.close()
    # Keep the unfinished cursor alive while checking physical file release.
    with pytest.raises(sqlite3.ProgrammingError): cursor.fetchone()
    if Path('/proc/self/fd').is_dir():
        assert not any(str(path) in str(fd.readlink()) for fd in Path('/proc/self/fd').iterdir() if fd.exists())


def test_zone_keys_are_text_in_completed_v3_bundle(tmp_path):
    capture = tmp_path / "capture.sqlite"
    with sqlite3.connect(capture) as db:
        db.executescript('''
            CREATE TABLE NVTX_EVENTS(start INTEGER, "end" INTEGER, eventType INTEGER,
                globalTid INTEGER, textId INTEGER, domainId INTEGER, text TEXT,
                eventId INTEGER PRIMARY KEY);
            CREATE TABLE COMPOSITE_EVENTS(id INTEGER PRIMARY KEY, start INTEGER,
                globalTid INTEGER, cpuCycles INTEGER);
            CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE PROCESSES(globalPid INTEGER, pid INTEGER, name TEXT);
            INSERT INTO PROCESSES VALUES(16777216, 1, 'python');
        ''')
        db.executemany("INSERT INTO NVTX_EVENTS VALUES(?,?,?,?,?,?,?,?)", [
            (100, 200, 59, 16777217, None, 0, 'step "α"', 1),
            (110, 120, 59, 16777217, None, 0, "work", 2),
            (210, 250, 59, 16777217, None, 0, 'step "α"', 3),
        ])
    bundle = hot_path_v3.build_sqlite(capture, tmp_path / "bundle",
        source={"sha256": "a" * 64}, process="16777216", start_ns=100, end_ns=300)
    manifest = json.loads((bundle / "manifest.json").read_text())
    [window] = hot_path_v3.read_directory(bundle, manifest["catalog"]["windows"])
    zones = list(hot_path_v3.read_directory(bundle, window["zone_data"]))
    assert len(zones) == 2
    assert all(isinstance(zone["key"], str) for zone in zones)
    assert all(json.loads(zone["key"])[0] == zone["label"] for zone in zones)
    assert sorted(zone["count"] for zone in zones) == [1, 2]
    assert hot_path_v3.validate_bundle(bundle, manifest)
