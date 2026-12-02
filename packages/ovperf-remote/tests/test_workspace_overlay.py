# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import tarfile

import pytest

from ovperf import remote


@pytest.mark.parametrize("archive_options", [{}, {"link_free": True}, {"horde": True}],
                         ids=["plain", "link-free", "horde"])
def test_workspace_overlay_hashes_files_without_file_digest(tmp_path, monkeypatch, capsys, archive_options):
    monkeypatch.delattr(hashlib, "file_digest", raising=False)
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "config.json").write_bytes(b"old")
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    payload = b"overlay content\n" * 10000
    (overlay / "config.json").write_bytes(payload)
    monkeypatch.setenv(remote.WORKSPACE_OVERLAY_DIR_ENV, str(overlay))
    monkeypatch.setenv(remote.WORKSPACE_OVERLAY_COMMIT_ENV, "a" * 40)
    archive_path = tmp_path / "workspace.tar.gz"

    remote._create_workspace_archive(root, archive_path, **archive_options)

    with tarfile.open(archive_path) as archive:
        copies = [member for member in archive if member.name == "./config.json"]
        assert len(copies) == 2
        assert archive.extractfile(copies[-1]).read() == payload
    record = json.loads((tmp_path / remote.WORKSPACE_OVERLAY_RECORD).read_text())
    assert record == {
        "overlay_dir": str(overlay),
        "commit_sha": "a" * 40,
        "files": [{"path": "config.json", "sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)}],
        "skipped": [],
    }
    assert "1 file(s)" in capsys.readouterr().out


@pytest.mark.parametrize("archive_options", [{}, {"link_free": True}, {"horde": True}],
                         ids=["plain", "link-free", "horde"])
def test_legacy_missing_capture_rejects_a_new_archive_before_creating_files(tmp_path, monkeypatch, archive_options):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "config.json").write_text("current tree must not substitute admitted files")
    monkeypatch.setenv("OVPERF_WORKSPACE_CAPTURE_MISSING", "1")
    archive_path = tmp_path / "workspace.tar.gz"
    with pytest.raises(OSError, match="workspace selection recovery.*capture evidence"):
        remote._create_workspace_archive(root, archive_path, **archive_options)
    assert not archive_path.exists()
    assert not (tmp_path / remote.WORKSPACE_OVERLAY_RECORD).exists()


def test_missing_capture_does_not_prevent_detached_render_reattach(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setenv("OVPERF_WORKSPACE_CAPTURE_MISSING", "1")
    attempt = SimpleNamespace(reattach=True, config=SimpleNamespace(remote_shell=None))
    assert remote._RemoteHostAttempt._sync_workspace(attempt) is None
    assert attempt.workspace_sync.returncode == 0
