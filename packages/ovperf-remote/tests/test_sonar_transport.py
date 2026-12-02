# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import tarfile

import pytest

from ovperf import remote


@pytest.mark.parametrize("output", ["", "C:/one.tar.gz\nC:/two.tar.gz", "../unsafe.tar.gz"])
def test_windows_collector_archive_rejects_ambiguous_or_unsafe_output(output):
    with pytest.raises(ValueError):
        remote._windows_collector_archive_path(output)


def test_windows_collector_archive_preserves_one_valid_path():
    assert remote._windows_collector_archive_path("\n C:/reports/result.tar.gz \n") == "C:/reports/result.tar.gz"


def test_collected_archive_is_removed_only_after_successful_extraction(tmp_path):
    archive_path = tmp_path / "report.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        info = tarfile.TarInfo("report.json")
        info.size = 2
        archive.addfile(info, io.BytesIO(b"{}"))
    destination = tmp_path / "extracted"
    assert remote._extract_collected_report_archive(archive_path, destination) is None
    assert (destination / "report.json").read_bytes() == b"{}"
    assert not archive_path.exists()


def test_collected_archive_is_retained_when_extraction_fails(tmp_path):
    archive_path = tmp_path / "report.tar.gz"
    archive_path.write_bytes(b"invalid")
    with pytest.raises(tarfile.TarError):
        remote._extract_collected_report_archive(archive_path, tmp_path / "extracted")
    assert archive_path.read_bytes() == b"invalid"


@pytest.mark.parametrize("output", ["", "null", "[]", "{}", "broken JSON"])
def test_hardware_fingerprint_rejects_invalid_payloads(output):
    assert remote._hardware_fingerprint_from_output(output, ()) is None


@pytest.mark.parametrize("payload_name", ["_codex_auth_archive_payload", "_claude_auth_archive_payload", "_opencode_auth_archive_payload"])
def test_auth_archives_are_created_from_local_files_without_escaping_names(tmp_path, monkeypatch, payload_name):
    monkeypatch.setenv("HOME", str(tmp_path))
    source = tmp_path / "auth.json"
    source.write_text("{}")
    payload = getattr(remote, payload_name)((source,))
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for info in archive.getmembers():
            assert not info.name.startswith("/")
            assert ".." not in info.name.split("/")
            assert info.mode == 0o600
            assert archive.extractfile(info).read() == b"{}"


def test_dotenv_failure_preserves_each_grouped_auth_upload_result(tmp_path):
    attempt = remote._RemoteHostAttempt(
        config=remote.RemoteRunConfig(hosts=("host",), report_dir=tmp_path),
        host="host", run_name="worker", artifact_run_name=None,
        isolate_remote_workdir=False, run_id="run", report_dir=tmp_path,
        pytest_args=(), steps=(), deadline_handshake=False,
    )
    attempt.remote_workdir = "/workspace"
    attempt.remote_report_dir = "/reports"
    attempt.command_path = attempt.metadata_dir / "remote-command.json"
    attempt.remote_commands = (("ovperf", "test.py"),)
    attempt.ssh_command = ("ssh", "host", "run")
    attempt.workspace_sync = remote.RemoteWorkspaceSyncResult(
        ("sync",), 0, "workspace.tar.gz", "sync-out.txt", "sync-err.txt",
    )
    attempt.preflight = remote.RemotePreflightResult(
        ("preflight",), 0, "preflight.sh", "preflight-out.txt", "preflight-err.txt",
    )
    attempt.codex_auth_upload = remote.RemoteCodexAuthUploadResult(
        ("codex-upload",), 0, "codex-err.txt",
    )
    attempt.claude_auth_upload = remote.RemoteClaudeAuthUploadResult(
        ("claude-upload",), 0, "claude-err.txt",
    )
    attempt.opencode_auth_upload = remote.RemoteOpencodeAuthUploadResult(
        ("opencode-upload",), 0, "opencode-err.txt",
    )
    attempt.dotenv_upload = remote.RemoteDotenvUploadResult(
        ("dotenv-upload",), 23, "dotenv-err.txt", connection_lost=True,
        remote_cleanup_confirmed=False, failed_phase="dotenv_upload",
    )

    result = attempt._dotenv_failure()

    expected = {
        "outcome": "failed", "exitstatus": 23,
        "codex_auth_upload_command": ["codex-upload"],
        "codex_auth_upload_stderr_path": "codex-err.txt",
        "claude_auth_upload_command": ["claude-upload"],
        "claude_auth_upload_stderr_path": "claude-err.txt",
        "opencode_auth_upload_command": ["opencode-upload"],
        "opencode_auth_upload_stderr_path": "opencode-err.txt",
        "dotenv_upload_command": ["dotenv-upload"],
        "dotenv_upload_stderr_path": "dotenv-err.txt",
        "connection_lost": True, "remote_cleanup_confirmed": False,
        "failed_phase": "dotenv_upload",
        "errors": ["remote dotenv upload exited with 23"],
    }
    assert {key: result[key] for key in expected} == expected
    assert (tmp_path / result["stdout_path"]).read_text() == ""
    assert (tmp_path / result["stderr_path"]).read_text() == ""
