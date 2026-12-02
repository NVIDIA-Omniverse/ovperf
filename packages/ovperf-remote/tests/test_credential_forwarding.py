# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Login and .env files reach a worker only when the user names them."""

import os
import shutil
import stat
import subprocess
import sys

import pytest

from ovperf import remote, remote_cli


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    for relative, text in {
        ".codex/auth.json": '{"token": "synthetic"}',
        ".claude/.credentials.json": '{"token": "synthetic"}',
        ".local/share/opencode/auth.json": '{"token": "synthetic"}',
    }.items():
        path = home / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("TOKEN=synthetic\n", encoding="utf-8")
    (project / "pyproject.toml").write_text("[project]\nname = 'bench'\n", encoding="utf-8")
    monkeypatch.chdir(project)
    monkeypatch.setenv("HOME", str(home))
    return {"HOME": str(home), "OVPERF_SSH_HOSTS": "user@worker.example.com", "project": project}


def _files(args):
    return {kind: getattr(args, f"remote_{kind}_files")
            for kind in ("dotenv", "codex_auth", "claude_auth", "opencode_auth")}


def test_nothing_is_forwarded_unless_named(home):
    env = {key: value for key, value in home.items() if key != "project"}

    args, _ = remote_cli._parse_args(["--executor-type", "ssh"], env=env)

    assert _files(args) == {"dotenv": [], "codex_auth": [], "claude_auth": [], "opencode_auth": []}


def test_auto_opts_back_in_to_discovery(home):
    env = {key: value for key, value in home.items() if key != "project"}
    env.update({f"OVPERF_REMOTE_{kind}_FILES": "auto" for kind in ("DOTENV", "CODEX_AUTH", "CLAUDE_AUTH", "OPENCODE_AUTH")})

    args, _ = remote_cli._parse_args(["--executor-type", "ssh"], env=env)

    files = _files(args)
    assert files["dotenv"] == [home["project"].resolve() / ".env"]
    assert [path.name for path in files["codex_auth"]] == ["auth.json"]
    assert [path.name for path in files["claude_auth"]] == [".credentials.json"]
    assert [path.name for path in files["opencode_auth"]] == ["auth.json"]


def test_named_files_are_forwarded(home, tmp_path):
    env = {key: value for key, value in home.items() if key != "project"}
    named = tmp_path / "worker.env"
    named.write_text("A=1\n", encoding="utf-8")

    args, _ = remote_cli._parse_args(["--executor-type", "ssh", "--remote-dotenv-file", str(named)], env=env)

    assert args.remote_dotenv_files == [named.resolve()]
    assert args.remote_codex_auth_files == []


def test_dotenv_discovery_reads_only_the_working_folder(tmp_path):
    work = tmp_path / "work"
    # Any sibling folder, including one named in the sibling list (which must
    # stay empty), is never searched.
    siblings = [tmp_path / name for name in ("some-sibling-repository", *remote.DEFAULT_REMOTE_DOTENV_SIBLINGS)]
    for folder in (work, *siblings):
        folder.mkdir()
        (folder / ".env").write_text("A=1\n", encoding="utf-8")

    assert remote.DEFAULT_REMOTE_DOTENV_SIBLINGS == ()
    assert remote.discover_default_dotenv_files(work) == ((work / ".env").resolve(),)


def test_dotenv_discovery_fails_this_test_with_a_sibling_list(tmp_path, monkeypatch):
    # The check above must catch a sibling list coming back.
    monkeypatch.setattr(remote, "DEFAULT_REMOTE_DOTENV_SIBLINGS", ("bench-config",))

    with pytest.raises(AssertionError):
        test_dotenv_discovery_reads_only_the_working_folder(tmp_path)


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("sh") is None, reason="needs a POSIX shell")
def test_claude_upload_leaves_the_workers_own_files_alone(tmp_path, monkeypatch):
    local_home = tmp_path / "local"
    credentials = local_home / ".claude" / ".credentials.json"
    credentials.parent.mkdir(parents=True)
    credentials.write_text('{"token": "synthetic"}', encoding="utf-8")
    monkeypatch.setenv("HOME", str(local_home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    payload = remote._claude_auth_archive_payload([credentials])
    worker_home = tmp_path / "worker"
    own = {".claude/.credentials.json": ('{"token": "worker-own"}', 0o600), ".claude/settings.json": ("{}", 0o644),
           ".claude/hooks/on-start.sh": ("#!/bin/sh\n", 0o755)}
    for relative, (text, mode) in own.items():
        path = worker_home / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        path.chmod(mode)
    worker_home.chmod(0o700)
    # The upload goes to the run's private folder, never to the account's ~/.claude.
    agent_home = worker_home / ".ovperf" / "runs" / "run-1" / ".agent-home"
    script = remote._agent_home_upload_script(str(agent_home), remote._remote_claude_auth_upload_script(str(agent_home)))

    completed = subprocess.run(["sh", "-c", script], input=payload,
                               env={"HOME": str(worker_home), "PATH": os.environ.get("PATH", "/usr/bin:/bin")},
                               capture_output=True, timeout=60)

    assert completed.returncode == 0, completed.stderr
    for relative, (text, mode) in own.items():
        assert (worker_home / relative).read_text(encoding="utf-8") == text
        assert stat.S_IMODE((worker_home / relative).stat().st_mode) == mode
    uploaded = agent_home / "claude" / ".credentials.json"
    assert uploaded.read_text(encoding="utf-8") == '{"token": "synthetic"}'
    assert stat.S_IMODE(uploaded.stat().st_mode) == 0o600
    assert stat.S_IMODE(agent_home.stat().st_mode) == 0o700


def test_auto_dotenv_without_ssh_hosts_says_it_uploads_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("A=1\n", encoding="utf-8")

    args, _ = remote_cli._parse_args(["--executor-type", "dummy"], env={"OVPERF_REMOTE_DOTENV_FILES": "auto"})

    assert args.remote_dotenv_files == []
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "OVPERF_REMOTE_DOTENV_FILES=auto" in err[0] and "SSH hosts" in err[0]
