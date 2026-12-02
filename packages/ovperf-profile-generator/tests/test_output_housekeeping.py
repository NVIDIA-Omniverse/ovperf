# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Locks, interrupted-output cleanup, capture paths and process selection."""

import os
import sqlite3
import sys

import pytest

from ovperf import hot_path, profile_common, profile_generator


def _lock_root(tmp_path, monkeypatch):
    monkeypatch.setattr(profile_common.tempfile, "gettempdir", lambda: str(tmp_path))
    return tmp_path / f"ovperf-hot-path-locks-{getattr(os, 'getuid', lambda: 'user')()}"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX ownership and modes")
def test_a_shared_lock_folder_others_can_write_is_refused(tmp_path, monkeypatch):
    root = _lock_root(tmp_path, monkeypatch)
    root.mkdir()
    root.chmod(0o777)
    with pytest.raises(RuntimeError, match="not a private folder"):
        with profile_common._bundle_lock(tmp_path / "bundle"):
            pass


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX links")
def test_a_planted_lock_file_link_is_not_followed(tmp_path, monkeypatch):
    root = _lock_root(tmp_path, monkeypatch)
    with profile_common._bundle_lock(tmp_path / "bundle"):
        pass
    (lock,) = root.iterdir()
    lock.unlink()
    target = tmp_path / "victim"
    lock.symlink_to(target)
    with pytest.raises(OSError):
        with profile_common._bundle_lock(tmp_path / "bundle"):
            pass
    assert not target.exists()


def test_cleanup_treats_the_output_name_literally(tmp_path, monkeypatch):
    _lock_root(tmp_path, monkeypatch)
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    own_backup = outputs / ".run[1].nsys-rep.hot-path.backup-0"
    own_backup.mkdir()
    (own_backup / "index.html").write_text("previous")
    neighbor_stage = outputs / ".run1.nsys-rep.hot-path.tmp-0"
    neighbor_stage.mkdir()
    profile_common._clean_interrupted_output(outputs / "run[1].nsys-rep.hot-path")
    assert (outputs / "run[1].nsys-rep.hot-path" / "index.html").read_text() == "previous"
    assert neighbor_stage.is_dir()


def test_a_symbolic_link_capture_is_named_as_such(tmp_path):
    capture = tmp_path / "run-42.nsys-rep"
    capture.write_bytes(b"native")
    (tmp_path / "latest.nsys-rep").symlink_to(capture)
    with pytest.raises(hot_path.HotPathError, match="not a symbolic link"):
        profile_generator.generate_bundle(tmp_path / "latest.nsys-rep", nsys="nsys", bundle_version=2)
    with pytest.raises(hot_path.HotPathError, match="report not found"):
        profile_generator.generate_bundle(tmp_path / "missing.nsys-rep", nsys="nsys", bundle_version=2)


def test_an_exact_pid_wins_over_names_containing_its_digits():
    db = sqlite3.connect(":memory:")
    db.executescript("""CREATE TABLE PROCESSES(globalPid INTEGER, pid INTEGER, name TEXT);
        INSERT INTO PROCESSES VALUES(100, 7, '/usr/bin/app'), (200, 9, '/usr/bin/python3.7');""")
    tables = {"processes": "PROCESSES"}
    assert hot_path._selected_processes(db, tables, "7")[1] == {100}
    assert hot_path._selected_processes(db, tables, "python")[1] == {200}
    with pytest.raises(hot_path.HotPathError, match="ambiguous"):
        hot_path._selected_processes(db, tables, "/usr/bin/")


@pytest.mark.parametrize(("text", "expected"), [
    ("fetch https://user:secret@symbols.example.com/x?sig=abc#frag failed",
     "fetch https://<credentials>@symbols.example.com/x?<redacted> failed"),
    ("token in https://example.com?token=abc", "token in https://example.com?<redacted>"),
    ("See https://example.test/a/b.", "See https://example.test/a/b."),
    ("fetch https://user:pa'ss@h.example/x?sig=abc failed",
     "fetch https://<credentials>@h.example/x?<redacted> failed"),
    ("fetch https://h.example/x?sig=ab'cd&token=xyz failed", "fetch https://h.example/x?<redacted> failed"),
    ("fetch https://h.example/x#frag'secret failed", "fetch https://h.example/x#<redacted> failed"),
    ("fetch 'https://u:s@h.example/x?sig=1' failed", "fetch 'https://<credentials>@h.example/x?<redacted>' failed"),
    ("token in https://example.com?token=abc.", "token in https://example.com?<redacted>."),
])
def test_diagnostic_urls_lose_credentials_and_queries(text, expected):
    assert hot_path._safe_diagnostic_text(text) == expected
    # Redacted text stays as it is, so bundles written with it remain reusable.
    assert hot_path._safe_diagnostic_text(expected) == expected
