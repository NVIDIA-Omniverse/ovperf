# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import pytest

from ovperf.report import (
    datetime_to_utc_iso,
    parse_report_timestamp,
    utc_now_iso,
    write_json,
)


def test_datetime_to_utc_iso_normalizes_offsets_to_z() -> None:
    value = datetime(2026, 5, 14, 10, 1, tzinfo=timezone(timedelta(hours=10)))

    assert datetime_to_utc_iso(value) == "2026-05-14T00:01:00Z"


def test_datetime_to_utc_iso_treats_naive_datetimes_as_utc() -> None:
    value = datetime(2026, 5, 14, 0, 1)

    assert datetime_to_utc_iso(value) == "2026-05-14T00:01:00Z"


def test_parse_report_timestamp_returns_utc_datetime() -> None:
    parsed = parse_report_timestamp("2026-05-14T10:01:00+10:00")

    assert parsed == datetime(2026, 5, 14, 0, 1, tzinfo=timezone.utc)


def test_utc_now_iso_is_canonical_utc() -> None:
    value = utc_now_iso()

    assert value.endswith("Z")
    assert parse_report_timestamp(value).tzinfo == timezone.utc


def test_write_json_leaves_the_previous_file_intact_when_the_write_fails(
    tmp_path: Path,
) -> None:
    # A plain write_text truncates first and fills after, so a process killed
    # mid-write — or a full disk — replaces a readable file with a zero-byte
    # one. For a service run's metadata.json that is unrecoverable: retention
    # decides what it may delete by parsing that file, so an unparseable one
    # strands the run's whole payload on disk permanently.
    path = tmp_path / "metadata.json"
    write_json(path, {"run": {"state": "passed"}})

    real_open = Path.open

    class _HandleThatCannotWrite:
        """Opens for real — truncating the target — then fails on write."""

        def __init__(self, handle) -> None:
            self._handle = handle

        def __enter__(self):
            self._handle.__enter__()
            return self

        def __exit__(self, *exc_info):
            return self._handle.__exit__(*exc_info)

        def write(self, _data):
            raise OSError(28, "No space left on device")

    def open_failing_writes(self, *args, **kwargs):
        handle = real_open(self, *args, **kwargs)
        mode = kwargs.get("mode", args[0] if args else "r")
        return _HandleThatCannotWrite(handle) if mode in {"w", "x"} else handle

    with mock.patch.object(Path, "open", open_failing_writes):
        with pytest.raises(OSError):
            write_json(path, {"run": {"state": "failed"}})

    # The old contents survive, still parseable.
    assert json.loads(path.read_text(encoding="utf-8")) == {"run": {"state": "passed"}}
    # And no temp file is left behind as litter.
    assert [p.name for p in tmp_path.iterdir()] == ["metadata.json"]


def test_write_json_does_not_need_fchmod_on_windows(tmp_path: Path) -> None:
    class _WindowsOs:
        """The real os module as Windows presents it: its own name, and no fchmod."""

        name = "nt"

        def __getattr__(self, attribute):
            if attribute == "fchmod":
                raise AttributeError(attribute)
            return getattr(os, attribute)

    path = tmp_path / "metadata.json"
    with mock.patch("ovperf.report.os", _WindowsOs()):
        write_json(path, {"a": 1})

    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1}


def test_write_json_replaces_contents_and_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "metadata.json"
    write_json(path, {"b": 2, "a": 1})
    write_json(path, {"a": 3})

    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 3}
    assert [p.name for p in path.parent.iterdir()] == ["metadata.json"]


def test_write_json_does_not_follow_a_predictable_temporary_symlink(tmp_path: Path) -> None:
    path = tmp_path / "metadata.json"
    victim = tmp_path / "unrelated.json"
    victim.write_text("retain me")
    planted = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    planted.symlink_to(victim)

    write_json(path, {"b": 2, "a": 1})

    assert victim.read_text() == "retain me"
    assert planted.is_symlink()
    assert path.read_text() == '{\n  "a": 1,\n  "b": 2\n}\n'


def test_write_json_cleans_up_after_replace_failure(tmp_path: Path) -> None:
    path = tmp_path / "metadata.json"
    path.write_text("retain me")
    with mock.patch("ovperf.report.os.replace", side_effect=OSError("rename failed")):
        with pytest.raises(OSError, match="rename failed"):
            write_json(path, {"new": True})
    assert path.read_text() == "retain me"
    assert list(tmp_path.iterdir()) == [path]


def test_write_json_refuses_a_preexisting_file_in_the_temp_directory(tmp_path: Path) -> None:
    report = tmp_path / "report.json"
    report.write_text("previous report")
    victim = tmp_path / "victim"
    victim.write_text("retain me")
    real_open = Path.open

    def plant_link_before_open(path, *args, **kwargs):
        if path.name == "payload":
            path.symlink_to(victim)
        return real_open(path, *args, **kwargs)

    with mock.patch.object(Path, "open", plant_link_before_open), pytest.raises(FileExistsError):
        write_json(report, {"new": True})

    assert victim.read_text() == "retain me"
    assert report.read_text() == "previous report"
    assert set(tmp_path.iterdir()) == {report, victim}


@pytest.mark.skipif(os.name == "nt", reason="POSIX umask permissions")
def test_write_json_preserves_normal_file_creation_permissions(tmp_path: Path) -> None:
    ordinary = tmp_path / "ordinary.json"
    ordinary.write_text("ordinary")
    path = tmp_path / "report.json"
    write_json(path, {"new": True})
    assert path.stat().st_mode & 0o777 == ordinary.stat().st_mode & 0o777


def test_write_json_replaces_destination_symlink_without_changing_its_target(tmp_path: Path) -> None:
    victim = tmp_path / "unrelated.json"
    victim.write_text("retain me")
    path = tmp_path / "report.json"
    path.symlink_to(victim)
    write_json(path, {"new": True})
    assert not path.is_symlink()
    assert victim.read_text() == "retain me"
    assert json.loads(path.read_text()) == {"new": True}


def test_write_json_writes_non_finite_numbers_as_null(tmp_path: Path) -> None:
    path = tmp_path / "report.json"

    write_json(path, {"metrics": [{"value": float("nan")}, {"value": float("inf")}, {"value": 1.5}]})

    def reject(constant):
        raise ValueError(constant)

    payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)
    assert [metric["value"] for metric in payload["metrics"]] == [None, None, 1.5]


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_write_json_keeps_the_mode_of_the_file_it_replaces(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    path.write_text("{}", encoding="utf-8")
    path.chmod(0o600)

    write_json(path, {"updated": True})

    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert json.loads(path.read_text(encoding="utf-8")) == {"updated": True}


def test_history_file_name_stays_in_the_history_folder(tmp_path: Path) -> None:
    from ovperf.report import history_report_path

    path = history_report_path(tmp_path, {"created_at": "2026-11-20T00:00:00Z", "commit_sha": "../../../../x"})

    assert path.parent == tmp_path
