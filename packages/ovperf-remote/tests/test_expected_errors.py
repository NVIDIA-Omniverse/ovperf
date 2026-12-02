# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Expected input and output problems end with one line, not a traceback."""

import os
import sys

import pytest

from ovperf import remote, remote_cli


def test_unwritable_report_folder_is_one_error_line(tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("not a folder", encoding="utf-8")

    with pytest.raises(SystemExit) as raised:
        remote_cli._require_writable_folder(blocker / "report", "--report-dir")

    assert raised.value.code == 2
    err = capsys.readouterr().err.strip()
    assert err.startswith("ovperf-remote: error: --report-dir")
    assert len(err.splitlines()) == 1


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs a non-root POSIX user")
def test_history_copy_that_cannot_be_written_is_a_warning(tmp_path, capsys):
    history = tmp_path / "history"
    history.mkdir()
    history.chmod(0o500)
    report = tmp_path / "report" / "ovperf-report.json"
    report.parent.mkdir()
    try:
        remote._write_aggregate_report(report, {"created_at": "2026-01-01T00:00:00Z", "commit_sha": None},
                                       history_dir=history)
    finally:
        history.chmod(0o700)

    assert report.is_file()
    err = capsys.readouterr().err
    assert "warning: history copy not written" in err
    assert "Traceback" not in err
