# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile

import pytest

from ovperf import remote


pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Linux GTL paths")


@pytest.fixture
def worker(tmp_path, monkeypatch):
    roots = []
    with tempfile.TemporaryDirectory(prefix="ovperf-test-gtl-") as directory:
        base = Path(directory)
        home = base / "task-data" / "home"
        home.mkdir(parents=True)
        # Model the writable platform ancestor above HOME; guards trust this layout.
        home.parent.chmod(0o777)
        monkeypatch.setenv("HOME", str(home))
        executable = base / "bin"
        executable.mkdir()
        (executable / "python3").symlink_to(sys.executable)
        monkeypatch.setenv("PATH", str(executable) + os.pathsep + os.environ["PATH"])

        def ssh(command, **kwargs):
            result = subprocess.run(["sh", "-c", command[-1]], cwd=home, capture_output=True, text=True)
            if result.stdout.strip().startswith("/tmp/ovperf-gtl-"):
                roots.append(Path(result.stdout.strip()))
            return remote.RemoteCommandResult(
                command=command, returncode=result.returncode, duration=0,
                stdout=result.stdout, stderr=result.stderr,
            )

        monkeypatch.setattr(remote, "_run_ssh_command", ssh)
        try:
            yield base, home, roots
        finally:
            for root in roots:
                shutil.rmtree(root)


def attempt(tmp_path, **config):
    config.setdefault("executor_type", "gtl")
    return remote._RemoteHostAttempt(
        config=remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path, **config),
        host="worker", run_name="worker", artifact_run_name="worker-2",
        isolate_remote_workdir=True, run_id="run", report_dir=tmp_path,
        pytest_args=(), steps=None, deadline_handshake=False,
    )


def shell(script, **kwargs):
    return subprocess.run(["sh", "-c", script], capture_output=True, **kwargs)


@pytest.mark.parametrize("explicit", [False, True])
def test_gtl_defaults_sync_collect_and_cleanup_with_writable_home_ancestor(worker, tmp_path, explicit):
    base, home, roots = worker
    old_workdir = remote._default_remote_workdir(run_id="run", run_name="worker-2", remote_home=str(home))
    # The guard supports legacy HOME layouts, while GTL defaults still choose a
    # private root. Writable components below HOME remain forbidden (covered by
    # test_directory_guard_trusts_world_writable_ancestors_of_home_only).
    accepted = shell(remote._remote_directory_guard_command(old_workdir))
    assert accepted.returncode == 0, accepted.stderr.decode()
    assert stat.S_IMODE(Path(old_workdir).stat().st_mode) == 0o700
    config = {}
    if explicit:
        root = base / "explicit-private"
        root.mkdir(mode=0o700)
        config = dict(remote_workdir=str(root / ".ovperf/workspace"),
                      remote_report_root=str(root / ".ovperf/runs"))
    host = attempt(tmp_path, **config)
    host._prepare_paths()
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        info = tarfile.TarInfo("pyproject.toml")
        info.size = 1
        archive.addfile(info, io.BytesIO(b"x"))

    synced = shell(remote._remote_workspace_sync_script(host.remote_workdir), input=payload.getvalue())

    assert synced.returncode == 0, synced.stderr.decode()
    assert len(roots) == (0 if explicit else 1)
    if not explicit:
        root = roots[0]
    assert root.stat().st_uid == os.getuid()
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert Path(host.remote_workdir).is_relative_to(root)
    assert Path(host.remote_report_dir).is_relative_to(root)
    assert Path(host.remote_workdir, "pyproject.toml").read_bytes() == b"x"
    setup = shell(remote._remote_temp_environment_command(host.remote_report_dir))
    assert setup.returncode == 0, setup.stderr.decode()
    report = {"tests": [{"outcome": "passed"}]}
    Path(host.remote_report_dir, "ovperf-report.json").write_text(json.dumps(report))
    collected = shell(remote._remote_report_archive_script(host.remote_report_dir))
    assert collected.returncode == 0, collected.stderr.decode()
    archive_path = tmp_path / "collected.tar.gz"
    archive_path.write_bytes(collected.stdout)
    destination = tmp_path / "collected"
    assert remote._extract_collected_report_archive(archive_path, destination) is None
    assert json.loads((destination / "ovperf-report.json").read_text()) == report
    sentinel = base / "external-sentinel"
    sentinel.write_text("keep")
    (root / ".ovperf-external").symlink_to(base, target_is_directory=True)
    cleaned = shell(remote._remote_tmp_cleanup_script((".ovperf",), root=str(root)))
    assert cleaned.returncode == 0
    assert not Path(host.remote_workdir).exists()
    assert not Path(host.remote_report_dir).exists()
    assert sentinel.read_text() == "keep"
    assert (root / ".ovperf-external").is_symlink()
    assert stat.S_IMODE(home.parent.stat().st_mode) == 0o777


@pytest.mark.parametrize("work_override,report_override", [(False, False), (True, False), (False, True), (True, True)])
def test_gtl_preserves_each_explicit_override(worker, tmp_path, work_override, report_override):
    base, home, roots = worker
    workdir = str(base / "explicit-work")
    report_root = str(base / "explicit-reports")
    config = {}
    if work_override:
        config["remote_workdir"] = workdir
    if report_override:
        config["remote_report_root"] = report_root
    host = attempt(tmp_path, **config)
    host._prepare_paths()
    assert len(roots) == (0 if work_override and report_override else 1)
    if work_override:
        assert host.remote_workdir == workdir + "/worker-2"
    else:
        assert host.remote_workdir == str(roots[0] / ".ovperf/workspace-run-worker-2")
    if report_override:
        assert host.remote_report_dir == report_root + "/run/worker-2"
    else:
        assert host.remote_report_dir == str(roots[0] / ".ovperf/runs/run/worker-2")


@pytest.mark.parametrize("target", ["remote_workdir", "remote_report_dir"])
@pytest.mark.parametrize("hostile", ["symlink", "writable"])
def test_gtl_guard_rejects_hostile_selected_paths(worker, tmp_path, target, hostile):
    base, home, roots = worker
    host = attempt(tmp_path)
    host._prepare_paths()
    path = Path(getattr(host, target))
    path.parent.mkdir(parents=True)
    sentinel = base / "external-sentinel"
    sentinel.write_text("keep")
    if hostile == "symlink":
        path.symlink_to(base, target_is_directory=True)
    else:
        path.mkdir()
        path.chmod(0o777)
    script = (remote._remote_workspace_sync_script(str(path)) if target == "remote_workdir"
              else remote._remote_temp_environment_command(str(path)))
    rejected = shell(script)
    assert rejected.returncode != 0
    assert (b"unsafe remote directory symlink" if hostile == "symlink"
            else b"writable remote directory") in rejected.stderr
    assert sentinel.read_text() == "keep"


@pytest.mark.parametrize("returncode,stdout", [(1, ""), (0, "/tmp/unrelated"), (0, "/tmp/ovperf-gtl-valid\nextra")])
def test_gtl_private_root_creation_fails_closed(tmp_path, monkeypatch, returncode, stdout):
    monkeypatch.setattr(remote, "_run_ssh_command", lambda command, **kwargs:
                        remote.RemoteCommandResult(command=command, returncode=returncode, duration=0, stdout=stdout, stderr=""))
    with pytest.raises(RuntimeError, match="GTL private root"):
        attempt(tmp_path)._prepare_paths()


def test_gtl_reattach_preserves_manifest_without_creating_root(tmp_path, monkeypatch):
    monkeypatch.setattr(remote, "_run_ssh_command", lambda *args, **kwargs: pytest.fail("reattach must not run setup"))
    paths = dict(remote_workdir="/original/work", remote_report_dir="/original/report",
                 remote_temp_dir="/original/tmp", remote_uv_cache_dir="/original/uv")
    monkeypatch.setattr(remote, "_read_persisted_remote_command", lambda *args: paths)
    host = attempt(tmp_path, reattach=True)
    host._prepare_paths()
    assert all(getattr(host, name) == path for name, path in paths.items())


@pytest.mark.parametrize("executor", ["ssh", "horde"])
def test_other_linux_executors_keep_home_defaults(worker, tmp_path, executor):
    base, home, roots = worker
    host = attempt(tmp_path, executor_type=executor)
    host._prepare_paths()
    assert not roots
    assert host.remote_workdir == str(home / ".ovperf/workspace-run-worker-2")
    assert host.remote_report_dir == str(home / ".ovperf/runs/run/worker-2")


def test_gtl_attempts_receive_distinct_private_roots(worker, tmp_path):
    first, second = attempt(tmp_path), attempt(tmp_path)
    first._prepare_paths()
    second._prepare_paths()
    assert first.remote_home != second.remote_home


def test_gtl_empty_workspace_override_still_uses_private_default(worker, tmp_path):
    base, home, roots = worker
    host = attempt(tmp_path, remote_workdir="", remote_report_root=str(base / "explicit-reports"))
    host._prepare_paths()
    assert len(roots) == 1
    assert Path(host.remote_workdir).is_relative_to(roots[0])


def test_gtl_private_root_ignores_home_module_shadowing(worker, tmp_path):
    base, home, roots = worker
    (home / "tempfile.py").write_text("raise RuntimeError('untrusted tempfile module')")
    host = attempt(tmp_path)
    host._prepare_paths()
    assert len(roots) == 1
    assert Path(host.remote_workdir).is_relative_to(roots[0])
