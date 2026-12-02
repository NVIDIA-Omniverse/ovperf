# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validation retains ASCII integer syntax and consumes every support page."""

import json
import sqlite3

import pytest

from ovperf.profile_validation_v2 import _hot_path_v2_integer
from ovperf.profile_validation_v3 import _support_cell_count
from ovperf import profile_validation_v3
from ovperf import hot_path


@pytest.mark.parametrize("value,expected", [
    ("0", 0), ("-12", -12), ("001", 1), (12, 12),
    (True, None), ("١٢", None), ("１２", None), ("+12", None), ("12\n", None),
])
def test_v2_integers_keep_ascii_wire_syntax(value, expected):
    assert _hot_path_v2_integer(value) == expected


def test_support_closure_rejects_repeated_page_after_consuming_first():
    descriptor = {"id": "cell", "count": 2, "record_count": 2}
    directory = {"schema": "ovperf-hot-path-directory-v3", "count": 4,
                 "pages": [descriptor, descriptor]}
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE cell_pages(id TEXT, payload TEXT, seen INTEGER)")
        db.execute("INSERT INTO cell_pages VALUES(?,?,0)",
                   ("cell", json.dumps(descriptor, sort_keys=True)))
        with pytest.raises(ValueError, match="unregistered or repeated support page"):
            _support_cell_count(db, directory, lambda _: pytest.fail("unexpected directory page"))
        assert db.execute("SELECT seen FROM cell_pages").fetchone() == (1,)


@pytest.mark.parametrize("bound", ["start_ns", "end_ns"])
def test_empty_evidence_page_still_rejects_malformed_bounds(monkeypatch, bound):
    descriptor = {"id": "page", "record_kind": "samples", "record_count": 0,
                  "start_ns": "10", "end_ns": "20", bound: "bad"}
    payload = {"schema": "ovperf-hot-path-page-v3", "kind": "samples", "entries": []}
    monkeypatch.setattr(profile_validation_v3, "_read_checked_page", lambda *args, **kwargs: (payload, 0, 0))
    with pytest.raises(ValueError):
        profile_validation_v3._check_evidence_page((("unused", descriptor, [], False), 0, 30, {}, 1))


@pytest.mark.parametrize("state", ["missing", "malformed"])
def test_sqlite_failures_retain_the_public_error_and_original_cause(tmp_path, state):
    database = tmp_path / "capture.sqlite"
    if state == "malformed":
        database.write_bytes(b"not a SQLite database")
    action = "open" if state == "missing" else "read"
    with pytest.raises(hot_path.HotPathError, match=f"cannot {action} SQLite export") as error:
        hot_path.extract_sqlite(database, source={})
    assert isinstance(error.value.__cause__, sqlite3.Error)


def test_capture_outside_report_root_retains_the_public_error_and_cause(tmp_path):
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"capture")
    root = tmp_path / "reports"
    root.mkdir()
    with pytest.raises(hot_path.HotPathError, match="capture must be a regular file inside the report root") as error:
        hot_path.generate_hot_path_bundle(report, report_root=root, bundle_version=2)
    assert isinstance(error.value.__cause__, ValueError)


def test_zone_batch_cursor_advances_between_emissions():
    writer = hot_path._BundleContents(batch_index=0, reserved_payload_ids=set())
    stems = []
    writer._write_sidecar = lambda stem, detail, descriptor: stems.append(stem)
    for expected in range(1, 5):
        writer._emit_batch([(expected, {}, {})])
        assert writer.batch_index == expected
    assert stems == [f"zones-batch-{index:04d}" for index in range(1, 5)]
