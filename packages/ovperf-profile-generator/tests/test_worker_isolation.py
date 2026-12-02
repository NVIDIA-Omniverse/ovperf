# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The generation worker never imports modules from the caller's working folder."""

import math
import os
import sys

import pytest

from ovperf import profile_process


def _plant(folder, marker):
    folder.mkdir()
    for name in ("psutil", "json", "pathlib"):
        (folder / f"{name}.py").write_text(f"open({str(marker)!r}, 'a').write({name!r} + '\\n')\n")
    (folder / "ovperf").mkdir()
    (folder / "ovperf" / "profile_process.py").write_text(f"open({str(marker)!r}, 'a').write('ovperf\\n')\n")


def test_worker_ignores_modules_planted_in_the_working_folder(tmp_path, monkeypatch):
    marker = tmp_path / "imported.txt"
    work = tmp_path / "work"
    _plant(work, marker)
    monkeypatch.chdir(work)
    monkeypatch.setenv("PYTHONPATH", str(work))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    assert profile_process.run(math.factorial, (5,), {}, temp_dir=scratch) == 120
    assert not marker.exists()
    assert list(scratch.iterdir()) == []


def test_worker_import_path_keeps_the_callers_other_roots_only(tmp_path, monkeypatch):
    work, extra = tmp_path / "work", tmp_path / "extra"
    work.mkdir()
    extra.mkdir()
    (tmp_path / "link").symlink_to(work)
    monkeypatch.chdir(work)
    monkeypatch.setattr(sys, "path", ["", ".", "relative", str(work), str(tmp_path / "link"), str(extra), str(extra)])
    assert profile_process._worker_import_path() == [str(extra)]


def test_worker_start_failure_reports_the_workers_own_message(tmp_path, monkeypatch):
    without_package = [entry for entry in sys.path
                       if entry and not os.path.isdir(os.path.join(entry, "ovperf"))]
    monkeypatch.setattr(profile_process, "_worker_import_path", lambda: without_package)
    with pytest.raises(RuntimeError, match="No module named 'ovperf"):
        profile_process.run(math.factorial, (5,), {}, temp_dir=tmp_path)
