# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Atomic relink writes do not follow predictable temporary-file symlinks."""
import os
from pathlib import Path
import stat

import pytest

from ovperf.multinode import relink


def test_atomic_write_does_not_follow_old_partial_symlink(tmp_path):
    destination = tmp_path / "timeline.json"
    destination.write_text("old timeline")
    unrelated = tmp_path / "unrelated.json"
    unrelated.write_text("unrelated data")
    partial = tmp_path / ".timeline.json.partial"
    partial.symlink_to(unrelated)

    relink._write(destination, "new timeline")

    assert unrelated.read_text() == "unrelated data"
    assert destination.read_text() == "new timeline"
    assert not destination.is_symlink()
    assert partial.is_symlink()
    assert set(tmp_path.iterdir()) == {destination, unrelated, partial}


def test_atomic_write_cleans_up_when_replace_fails(tmp_path, monkeypatch):
    destination = tmp_path / "timeline.json"
    destination.write_text("old timeline")

    def fail_replace(source, target):
        source = Path(source)
        assert source.parent == destination.parent
        assert source.read_text() == "new timeline"
        assert not source.is_symlink()
        assert stat.S_IMODE(source.stat().st_mode) == stat.S_IMODE(destination.stat().st_mode)
        raise OSError("replace failed")

    monkeypatch.setattr(relink.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        relink._write(destination, "new timeline")
    assert destination.read_text() == "old timeline"
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize("mode", [0o644, 0o660, 0o600])
def test_atomic_write_preserves_destination_mode(tmp_path, mode):
    destination = tmp_path / "timeline.json"
    destination.write_text("old timeline")
    destination.chmod(mode)

    relink._write(destination, "new timeline")

    assert destination.read_text() == "new timeline"
    assert stat.S_IMODE(destination.stat().st_mode) == mode


def test_mode_update_failure_preserves_destination_and_cleans_up(tmp_path, monkeypatch):
    destination = tmp_path / "timeline.json"
    destination.write_text("old timeline")
    destination.chmod(0o640)

    def fail_chmod(path, mode):
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        raise OSError("mode update failed")

    monkeypatch.setattr(relink.os, "chmod", fail_chmod)
    with pytest.raises(OSError, match="mode update failed"):
        relink._write(destination, "new timeline")
    assert destination.read_text() == "old timeline"
    assert stat.S_IMODE(destination.stat().st_mode) == 0o640
    assert list(tmp_path.iterdir()) == [destination]


def test_atomic_write_does_not_take_permissions_from_a_symlink(tmp_path):
    unrelated = tmp_path / "unrelated.json"
    unrelated.write_text("unrelated data")
    destination = tmp_path / "timeline.json"
    destination.symlink_to(unrelated)

    with pytest.raises(OSError, match="not a regular file"):
        relink._write(destination, "new timeline")

    assert destination.is_symlink()
    assert unrelated.read_text() == "unrelated data"
    assert set(tmp_path.iterdir()) == {destination, unrelated}


@pytest.mark.parametrize("timeline_mode", [0o644, 0o660, 0o600])
def test_publication_preserves_modes_and_new_chunks_use_timeline_mode(tmp_path, timeline_mode):
    base = tmp_path / "artifacts/test"
    base.mkdir(parents=True)
    timeline = base / "demo-timeline-1.json"
    timeline.write_text("{}")
    timeline.chmod(timeline_mode)
    existing = base / "demo-spans-1-1.json"
    existing.write_text("{}")
    existing.chmod(0o640)
    report = tmp_path / "ovperf-report.json"
    report.write_text('{"tests": [{"artifacts": [{"path": "artifacts/test/demo-timeline-1.json"}]}]}')
    report.chmod(0o664)

    relink._publish(timeline, "demo", "1", {}, {existing.name: "{}", "demo-spans-1-2.json": "{}"})

    assert stat.S_IMODE(timeline.stat().st_mode) == timeline_mode
    assert stat.S_IMODE(existing.stat().st_mode) == 0o640
    assert stat.S_IMODE((base / "demo-spans-1-2.json").stat().st_mode) == timeline_mode
    assert stat.S_IMODE(report.stat().st_mode) == 0o664


def test_atomic_write_cleans_up_on_encoding_failure(tmp_path):
    destination = tmp_path / "timeline.json"
    destination.write_text("old timeline")
    with pytest.raises(UnicodeEncodeError):
        relink._write(destination, "\ud800")
    assert destination.read_text() == "old timeline"
    assert list(tmp_path.iterdir()) == [destination]


def test_failed_timeline_publication_keeps_report_and_stale_chunks(tmp_path, monkeypatch):
    base = tmp_path / "artifacts/test"
    base.mkdir(parents=True)
    destination = base / "demo-timeline-1.json"
    destination.write_text("old timeline")
    stale = base / "demo-spans-1-9.json"
    stale.write_text("old chunk")
    report = tmp_path / "ovperf-report.json"
    report.write_text("old report")
    replace = os.replace

    def fail_timeline(source, target):
        if target == destination:
            assert (base / "demo-spans-1-1.json").read_text() == "new chunk"
            raise OSError("timeline publication failed")
        replace(source, target)

    monkeypatch.setattr(relink.os, "replace", fail_timeline)
    with pytest.raises(OSError, match="timeline publication failed"):
        relink._publish(destination, "demo", "1", {}, {"demo-spans-1-1.json": "new chunk"})
    assert destination.read_text() == "old timeline"
    assert stale.read_text() == "old chunk"
    assert report.read_text() == "old report"
    assert not list(base.glob(".*.partial"))


@pytest.mark.skipif(os.name == "nt", reason="POSIX file permissions")
@pytest.mark.parametrize("umask,expected", [(0o077, 0o600), (0o027, 0o640), (0o022, 0o644)])
def test_a_new_file_gets_the_mode_the_umask_allows(tmp_path, umask, expected):
    previous = os.umask(umask)
    try:
        relink._write(tmp_path / "new.json", "{}")
    finally:
        os.umask(previous)
    assert stat.S_IMODE((tmp_path / "new.json").stat().st_mode) == expected


def test_the_atomic_write_needs_no_descriptor_chmod(tmp_path, monkeypatch):
    """os.fchmod is missing on Windows before Python 3.13."""
    monkeypatch.delattr(relink.os, "fchmod", raising=False)
    destination = tmp_path / "timeline.json"
    destination.write_text("old timeline")
    relink._write(destination, "new timeline")
    relink._write(tmp_path / "new.json", "{}")
    assert destination.read_text() == "new timeline" and (tmp_path / "new.json").read_text() == "{}"
