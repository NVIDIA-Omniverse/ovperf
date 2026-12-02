# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import pytest

from ovperf import remote


pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX worker storage guards")


@pytest.fixture
def tmp_path():
    # Security tests need a private base even when pytest's basetemp is shared.
    with tempfile.TemporaryDirectory(prefix="ovperf-storage-") as directory:
        yield Path(directory)


@pytest.fixture
def project_root():
    with tempfile.TemporaryDirectory(prefix=".ovperf-storage-", dir=Path(__file__).parent) as directory:
        yield Path(directory)


@pytest.mark.parametrize("prefix", ["..", ".", "../outside", "/", "ovperf/../../outside", "a\\b", "a\x00b"])
def test_cleanup_rejects_unsafe_prefix(tmp_path, prefix):
    root = tmp_path / "tmp"
    root.mkdir()
    with pytest.raises(ValueError, match="prefix"):
        remote._remote_tmp_cleanup_script((prefix,), root=str(root))


def test_cleanup_preserves_symlinks_and_external_sentinel(tmp_path):
    root = tmp_path / "tmp"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "keep"
    sentinel.write_text("keep")
    link = root / "ovperf-link"
    link.symlink_to(outside, target_is_directory=True)
    subprocess.run(["sh", "-c", remote._remote_tmp_cleanup_script(("ovperf",), root=str(root))], check=True)
    assert link.is_symlink()
    assert sentinel.read_text() == "keep"


def test_cleanup_rejects_symlink_root(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "ovperf-keep"
    sentinel.write_text("keep")
    root = tmp_path / "link"
    root.symlink_to(outside, target_is_directory=True)
    subprocess.run(["sh", "-c", remote._remote_tmp_cleanup_script(("ovperf",), root=str(root))], check=True)
    assert sentinel.read_text() == "keep"


@pytest.mark.parametrize("suffix", ["", "/nested"])
def test_workspace_sync_rejects_symlink_before_deleting_external_files(tmp_path, suffix):
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "keep"
    sentinel.write_text("keep")
    link = tmp_path / "workspace"
    link.symlink_to(outside, target_is_directory=True)
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        info = tarfile.TarInfo("pyproject.toml")
        info.size = 1
        archive.addfile(info, io.BytesIO(b"x"))
    result = subprocess.run(["sh", "-c", remote._remote_workspace_sync_script(str(link) + suffix)], input=payload.getvalue(), capture_output=True)
    assert result.returncode != 0
    assert b"unsafe remote directory symlink" in result.stderr
    assert sentinel.read_text() == "keep"


def test_temp_environment_rejects_symlink_report_root(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    report = tmp_path / "report"
    report.symlink_to(outside, target_is_directory=True)
    result = subprocess.run(["sh", "-c", remote._remote_temp_environment_command(str(report))], capture_output=True)
    assert result.returncode != 0
    assert b"unsafe remote directory symlink" in result.stderr
    assert list(outside.iterdir()) == []


def test_workspace_sync_creates_private_directory_and_preserves_layout(tmp_path):
    workdir = tmp_path / "ovperf-workspace"
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        info = tarfile.TarInfo("pyproject.toml")
        info.size = 1
        archive.addfile(info, io.BytesIO(b"x"))
    result = subprocess.run(["sh", "-c", remote._remote_workspace_sync_script(str(workdir))], input=payload.getvalue(), capture_output=True)
    assert result.returncode == 0, result.stderr
    assert (workdir / "pyproject.toml").read_text() == "x"
    assert workdir.stat().st_mode & 0o777 == 0o700


def test_cleanup_keeps_glob_characters_literal(tmp_path):
    (tmp_path / "ovperf*literal").write_text("remove")
    sentinel = tmp_path / "ovperf-other"
    sentinel.write_text("keep")
    subprocess.run(["sh", "-c", remote._remote_tmp_cleanup_script(("ovperf*",), root=str(tmp_path))], check=True)
    assert not (tmp_path / "ovperf*literal").exists()
    assert sentinel.read_text() == "keep"


def test_detached_launch_rejects_symlink_report_before_writing_state(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    report = tmp_path / "report"
    report.symlink_to(outside, target_is_directory=True)
    script = remote._remote_detached_launch_script("exit 0", str(report))
    result = subprocess.run(["sh", "-c", script], capture_output=True)
    assert result.returncode != 0
    assert b"unsafe remote directory symlink" in result.stderr
    assert list(outside.iterdir()) == []


def test_dotenv_upload_does_not_truncate_symlink_target(tmp_path, monkeypatch):
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    outside = tmp_path / "outside"
    outside.write_text("keep")
    dotenv = private / "ovperf-remote.env"
    dotenv.symlink_to(outside)
    def local_upload(command, **kwargs):
        return subprocess.run(["sh", "-c", command[-1]], input=kwargs["input"], text=True, capture_output=True)
    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess", local_upload)
    result = remote._upload_remote_dotenv(
        config=remote.RemoteRunConfig(hosts=("unused",), report_dir=tmp_path),
        host="unused", payload="SECRET=value", remote_dotenv_path=str(dotenv),
        report_dir=tmp_path, metadata_dir=tmp_path,
    )
    assert result.returncode != 0
    assert outside.read_text() == "keep"


def test_workspace_sync_refuses_foreign_owned_target_before_deleting(tmp_path, monkeypatch):
    target = tmp_path / "workspace"
    target.mkdir()
    sentinel = target / "keep"
    sentinel.write_text("keep")
    inode = target.stat().st_ino
    original = os.fstat
    def foreign_owner(fd):
        status = original(fd)
        if status.st_ino == inode:
            fields = list(status)
            fields[4] = os.getuid() + 1
            return os.stat_result(fields)
        return status
    monkeypatch.setattr(os, "fstat", foreign_owner)
    monkeypatch.setattr(sys, "argv", ["-c", str(target)])
    parts = shlex.split(remote._remote_directory_guard_command(str(target)))
    source = parts[parts.index("-c") + 1]
    with pytest.raises(ValueError, match="foreign-owned"):
        exec(source, {})
    assert sentinel.read_text() == "keep"


def test_cleanup_skips_foreign_owned_target(tmp_path, monkeypatch):
    target = tmp_path / "ovperf-foreign"
    target.mkdir()
    sentinel = target / "keep"
    sentinel.write_text("keep")
    original = os.stat
    def foreign_owner(path, **kwargs):
        status = original(path, **kwargs)
        if path == target.name:
            fields = list(status)
            fields[4] = os.getuid() + 1
            return os.stat_result(fields)
        return status
    parts = shlex.split(remote._remote_tmp_cleanup_script(("ovperf",), root=str(tmp_path)))
    source = parts[parts.index("-c") + 1]
    monkeypatch.setattr(sys, "argv", ["-c", str(tmp_path), "ovperf"])
    monkeypatch.setattr(os, "stat", foreign_owner)
    previous = os.open(".", os.O_RDONLY)
    try:
        exec(source, {})
    finally:
        os.fchdir(previous)
        os.close(previous)
    assert sentinel.read_text() == "keep"


@pytest.mark.parametrize("name", ["run.sh", "pid", "status", "log"])
@pytest.mark.parametrize("link_type", ["symlink", "hardlink"])
def test_detached_launch_refuses_linked_state_files(tmp_path, name, link_type):
    report = tmp_path / "report"
    state = report / remote._DETACHED_RUN_SUBDIR
    state.mkdir(parents=True, mode=0o700)
    sentinel = tmp_path / "outside"
    sentinel.write_text("keep")
    if link_type == "symlink":
        (state / name).symlink_to(sentinel)
    else:
        os.link(sentinel, state / name)
    result = subprocess.run(["sh", "-c", remote._remote_detached_launch_script("exit 0", str(report))], capture_output=True)
    assert result.returncode != 0
    assert sentinel.read_text() == "keep"


def test_invalid_cleanup_override_does_not_break_completed_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess", lambda *a, **kw: pytest.fail("unsafe cleanup dispatched"))
    remote._cleanup_remote_tmp(
        remote.RemoteRunConfig(hosts=("unused",), report_dir=tmp_path),
        [remote.WorkerRun(host="unused", run_name="unused", transport="ssh")],
        env={remote.REMOTE_TMP_CLEANUP_PREFIXES_ENV: "../outside"},
    )
    assert "unsafe remote cleanup prefix" in capsys.readouterr().err


def test_dotenv_upload_refuses_fifo_without_waiting_for_a_reader(tmp_path, monkeypatch):
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    dotenv = private / "worker.env"
    os.mkfifo(dotenv)
    def local_upload(command, **kwargs):
        source = next(token for token in shlex.split(command[-1]) if token.startswith("import os, shutil, stat, sys"))
        return subprocess.run([sys.executable, "-c", source, str(dotenv)], input=kwargs["input"], text=True, capture_output=True, timeout=2)
    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess", local_upload)
    result = remote._upload_remote_dotenv(
        config=remote.RemoteRunConfig(hosts=("unused",), report_dir=tmp_path),
        host="unused", payload="SECRET=value", remote_dotenv_path=str(dotenv),
        report_dir=tmp_path, metadata_dir=tmp_path,
    )
    assert result.returncode not in (0, 124)


@pytest.mark.parametrize("link_chain", [False, True])
def test_workspace_sync_accepts_verified_symlinked_home(tmp_path, monkeypatch, link_chain):
    home = tmp_path / "real-home"
    home.mkdir(mode=0o700)
    alias = tmp_path / "home"
    target = home
    if link_chain:
        target = tmp_path / "middle"
        target.symlink_to(home.name, target_is_directory=True)
    alias.symlink_to(target.name, target_is_directory=True)
    monkeypatch.setenv("HOME", str(alias))
    workdir = remote._default_remote_workdir(run_id="run", run_name="worker", remote_home=str(alias))
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        info = tarfile.TarInfo("pyproject.toml")
        info.size = 1
        archive.addfile(info, io.BytesIO(b"x"))
    result = subprocess.run(["sh", "-c", remote._remote_workspace_sync_script(workdir)], input=payload.getvalue(), capture_output=True)
    assert result.returncode == 0, result.stderr
    assert (home / ".ovperf/workspace-run-worker/pyproject.toml").read_text() == "x"


@pytest.mark.parametrize("mode", [0o775, 0o2775])
@pytest.mark.parametrize("canonical_override", [False, True])
def test_directory_guard_accepts_group_writable_home(tmp_path, monkeypatch, mode, canonical_override):
    home = tmp_path / "home"
    home.mkdir()
    home.chmod(mode)
    alias = tmp_path / "alias"
    alias.symlink_to(home, target_is_directory=True)
    monkeypatch.setenv("HOME", str(alias if canonical_override else home))
    workdir = home / ".ovperf/workspace"
    result = subprocess.run(["sh", "-c", remote._remote_directory_guard_command(str(workdir))], capture_output=True)
    assert result.returncode == 0, result.stderr
    assert workdir.stat().st_mode & 0o777 == 0o700


def test_directory_guard_trusts_world_writable_ancestors_of_home_only(tmp_path, monkeypatch):
    # GTL's task scratchpad: a root-owned 0777 "data" directory above the task's HOME (data/home).
    data = tmp_path / "data"
    data.mkdir()
    data.chmod(0o777)
    home = data / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    workdir = home / ".ovperf/workspace"
    result = subprocess.run(["sh", "-c", remote._remote_directory_guard_command(str(workdir))], capture_output=True)
    assert result.returncode == 0, result.stderr
    assert workdir.stat().st_mode & 0o777 == 0o700
    # Below HOME the rule holds: a world-writable directory on the way to the workspace is still refused, by name.
    shared = home / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    result = subprocess.run(["sh", "-c", remote._remote_directory_guard_command(str(shared / "workspace"))], capture_output=True)
    assert result.returncode != 0
    assert b"writable remote directory: " in result.stderr and b"/data/home/shared (uid " in result.stderr
    assert b"mode 0o777" in result.stderr and b"HOME=" + str(home).encode() in result.stderr
    # And a world-writable directory outside HOME is refused as before.
    outside = tmp_path / "outside"
    outside.mkdir()
    outside.chmod(0o777)
    result = subprocess.run(["sh", "-c", remote._remote_directory_guard_command(str(outside / "workspace"))], capture_output=True)
    assert result.returncode != 0 and b"writable remote directory: " in result.stderr


@pytest.mark.parametrize("mode", [0o775, 0o2775])
def test_directory_guard_preserves_group_project_override(project_root, mode):
    project = project_root / "project"
    project.mkdir()
    project.chmod(mode)
    workdir = project / "workspace"
    result = subprocess.run(["sh", "-c", remote._remote_directory_guard_command(str(workdir))], capture_output=True)
    assert result.returncode == 0, result.stderr
    assert workdir.stat().st_mode & 0o777 == 0o700


def test_directory_guard_accepts_trusted_project_symlink_ancestor(project_root):
    project = project_root / "real"
    project.mkdir()
    alias = project_root / "alias"
    alias.symlink_to(project, target_is_directory=True)
    workdir = alias / "workspace"
    result = subprocess.run(["sh", "-c", remote._remote_directory_guard_command(str(workdir))], capture_output=True)
    assert result.returncode == 0, result.stderr
    assert (project / "workspace").is_dir()


def test_directory_guard_rejects_home_alias_as_destructive_leaf(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(home, target_is_directory=True)
    sentinel = home / "keep"
    sentinel.write_text("keep")
    monkeypatch.setenv("HOME", str(alias))
    result = subprocess.run(["sh", "-c", remote._remote_workspace_sync_script(str(home))], capture_output=True)
    assert result.returncode != 0
    assert b"unsafe remote directory" in result.stderr
    assert sentinel.read_text() == "keep"


def test_directory_guard_rejects_symlink_in_group_writable_parent(project_root, monkeypatch):
    real_home = project_root / "real-home"
    real_home.mkdir()
    parent = project_root / "group"
    parent.mkdir()
    parent.chmod(0o775)
    alias = parent / "home"
    alias.symlink_to(real_home, target_is_directory=True)
    monkeypatch.setenv("HOME", str(alias))
    result = subprocess.run(["sh", "-c", remote._remote_directory_guard_command(str(alias / ".ovperf/workspace"))], capture_output=True)
    assert result.returncode != 0
    assert b"unsafe remote directory symlink" in result.stderr
    assert list(real_home.iterdir()) == []


def test_directory_guard_revalidates_trusted_symlink_target_chain(project_root, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "keep"
    sentinel.write_text("keep")
    unsafe_alias = tmp_path / "unsafe"
    unsafe_alias.symlink_to(outside, target_is_directory=True)
    trusted_alias = project_root / "alias"
    trusted_alias.symlink_to(unsafe_alias, target_is_directory=True)
    result = subprocess.run(["sh", "-c", remote._remote_directory_guard_command(str(trusted_alias / "workspace"))], capture_output=True)
    assert result.returncode != 0
    assert b"unsafe remote directory symlink" in result.stderr
    assert sorted(path.name for path in outside.iterdir()) == ["keep"]
