# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Workspace sync never empties a folder that ovperf did not create."""

import io
import os
import shutil
import subprocess
import sys
import tarfile

import pytest

from ovperf import remote

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("sh") is None, reason="needs a POSIX shell"
)


def _archive(files):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(f"./{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return stream.getvalue()


def _sync(home, workdir, files):
    script = remote._remote_workspace_sync_script(str(workdir), owned_marker=True)
    return subprocess.run(["sh", "-c", script], input=_archive(files), capture_output=True, timeout=60,
                          env={"HOME": str(home), "PATH": os.environ.get("PATH", "/usr/bin:/bin")})


@pytest.fixture
def home(tmp_path):
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    return home


def test_existing_folder_with_user_files_is_refused_and_kept(home):
    workdir = home / "projects" / "important"
    workdir.mkdir(parents=True)
    (workdir / "notes.txt").write_text("user data", encoding="utf-8")

    completed = _sync(home, workdir, {"pyproject.toml": ""})

    assert completed.returncode == 17
    assert b"ovperf did not create it" in completed.stderr
    assert (workdir / "notes.txt").read_text(encoding="utf-8") == "user data"
    assert not (workdir / "pyproject.toml").exists()


def test_new_folder_is_marked_and_reused_by_later_syncs(home):
    workdir = home / ".ovperf" / "workspace-run-1-w"

    first = _sync(home, workdir, {"pyproject.toml": "", "old.py": ""})
    second = _sync(home, workdir, {"pyproject.toml": "", "new.py": ""})

    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert sorted(path.name for path in workdir.iterdir()) == [remote.WORKSPACE_OWNER_MARKER, "new.py",
                                                                "pyproject.toml"]
