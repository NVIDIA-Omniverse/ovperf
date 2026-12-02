# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""When an SSH run ends, only the folders it created on the worker go."""

import os
import shlex
import shutil
import subprocess
import sys

import pytest

from ovperf import remote

posix_only = pytest.mark.skipif(sys.platform == "win32" or shutil.which("sh") is None, reason="needs a POSIX shell")


def _tree(root, *relatives):
    for relative in relatives:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")


def _job_result(home, run_id, name, outcome="passed"):
    report = home / ".ovperf" / "runs" / run_id / name
    return {
        "outcome": outcome,
        "remote_report": {"tests": []} if outcome == "passed" else None,
        "remote_workdir": str(home / ".ovperf" / f"workspace-{run_id}-{name}"),
        "remote_report_dir": str(report),
        "remote_temp_dir": str(report / "tmp"),
        "remote_uv_cache_dir": str(report / "uv-cache"),
    }


def _job(name="worker"):
    return remote.WorkerJob(worker=remote.WorkerRun(host="user@worker", run_name=name, transport="ssh"),
                            assigned_nodeids=("tests/test_a.py::test_a",), pytest_args=(), assignment_index=1)


def _release(monkeypatch, tmp_path, results, config=None):
    """Run SshExecutor.run_job for each result, release, and return the remote scripts it sent."""
    sent = []
    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess",
                        lambda command, **kwargs: sent.append(command[-1]) or subprocess.CompletedProcess(command, 0, "", ""))
    config = config or remote.RemoteRunConfig(hosts=("user@worker",), report_dir=tmp_path, include_localhost=False)
    executor = remote.SshExecutor()
    executor.acquire(config)
    for result in results:
        monkeypatch.setattr(executor, "_run_remote_job", lambda job, result=result, **kwargs: dict(result))
        executor.run_job(_job(), config=config, report_dir=tmp_path, run_id="ovperf-run-1")
    executor.release([_job().worker], config=config)
    return sent


@posix_only
def test_run_removes_only_its_own_folders(tmp_path, monkeypatch):
    home = tmp_path / "home"
    passed = _job_result(home, "ovperf-run-1", "w1")
    failed = _job_result(home, "ovperf-run-1", "w2", outcome="failed")
    _tree(home, ".ovperf/workspace-ovperf-run-1-w1/pyproject.toml", ".ovperf/runs/ovperf-run-1/w1/ovperf-report.json",
          ".ovperf/runs/ovperf-run-1/w1/tmp/t", ".ovperf/runs/ovperf-run-1/w1/uv-cache/c",
          ".ovperf/workspace-ovperf-run-1-w2/pyproject.toml", ".ovperf/runs/ovperf-run-1/w2/stdout.txt",
          ".ovperf/runs/ovperf-run-1/w2/tmp/t", ".ovperf/runs/ovperf-run-1/w2/uv-cache/c",
          ".ovperf/workspace-ovperf-run-2-w1/pyproject.toml", ".ovperf/runs/ovperf-run-2/w1/tmp/t",
          "tmp/claude-test/state", "tmp/pip-test")

    scripts = _release(monkeypatch, tmp_path, [passed, failed])
    assert len(scripts) == 1
    subprocess.run(["sh", "-c", scripts[0]], check=True, env={"HOME": str(home), "PATH": os.environ["PATH"]})

    remaining = sorted(str(path.relative_to(home)) for path in home.rglob("*") if path.is_file())
    assert remaining == [
        ".ovperf/runs/ovperf-run-1/w2/stdout.txt",
        ".ovperf/runs/ovperf-run-2/w1/tmp/t",
        ".ovperf/workspace-ovperf-run-1-w2/pyproject.toml",
        ".ovperf/workspace-ovperf-run-2-w1/pyproject.toml",
        "tmp/claude-test/state",
        "tmp/pip-test",
    ]


def test_default_release_sends_no_tmp_prefix_sweep(tmp_path, monkeypatch):
    monkeypatch.delenv(remote.REMOTE_TMP_CLEANUP_PREFIXES_ENV, raising=False)

    scripts = _release(monkeypatch, tmp_path, [])

    assert scripts == []


def test_user_named_workdir_is_kept(tmp_path, monkeypatch):
    home = tmp_path / "home"
    result = _job_result(home, "ovperf-run-1", "w1")
    result["remote_workdir"] = str(home / "projects" / "mine")
    config = remote.RemoteRunConfig(hosts=("user@worker",), report_dir=tmp_path, include_localhost=False,
                                    remote_workdir=str(home / "projects" / "mine"))

    scripts = _release(monkeypatch, tmp_path, [result], config=config)

    assert str(home / "projects" / "mine") not in shlex.split(scripts[0].split(";")[0])


def test_cleanup_off_keeps_scratch(tmp_path, monkeypatch):
    monkeypatch.setenv(remote.REMOTE_TMP_CLEANUP_ENV, "0")

    assert _release(monkeypatch, tmp_path, [_job_result(tmp_path, "ovperf-run-1", "w1")]) == []


def _with_credentials(home, name="w1"):
    """A job that uploaded a .env, in a run that uploaded named agent login files."""
    result = _job_result(home, "ovperf-run-1", name)
    result["dotenv_upload_command"] = ["ssh", "user@worker", "upload"]
    result["remote_agent_home_dir"] = str(home / ".ovperf" / "runs" / "ovperf-run-1" / ".agent-home")
    return result


@posix_only
def test_cleanup_off_still_removes_the_folders_with_credentials(tmp_path, monkeypatch):
    # OVPERF_REMOTE_TMP_CLEANUP=0 keeps scratch for diagnosis; login and .env files never stay.
    monkeypatch.setenv(remote.REMOTE_TMP_CLEANUP_ENV, "0")
    home = tmp_path / "home"
    _tree(home, ".ovperf/runs/ovperf-run-1/.agent-home/codex/auth.json",
          ".ovperf/runs/ovperf-run-1/.agent-home/bin/opencode", ".ovperf/runs/ovperf-run-1/.w1-private/ovperf-remote.env",
          ".ovperf/runs/ovperf-run-1/w1/tmp/t", ".ovperf/runs/ovperf-run-1/w1/ovperf-report.json",
          ".ovperf/workspace-ovperf-run-1-w1/pyproject.toml", ".ovperf/runs/ovperf-run-2/.agent-home/codex/auth.json",
          ".codex/auth.json")

    scripts = _release(monkeypatch, tmp_path, [_with_credentials(home)])
    assert len(scripts) == 1
    subprocess.run(["sh", "-c", scripts[0]], check=True, env={"HOME": str(home), "PATH": os.environ["PATH"]})

    remaining = sorted(str(path.relative_to(home)) for path in home.rglob("*") if path.is_file())
    assert remaining == [
        ".codex/auth.json",
        ".ovperf/runs/ovperf-run-1/w1/ovperf-report.json",
        ".ovperf/runs/ovperf-run-1/w1/tmp/t",
        ".ovperf/runs/ovperf-run-2/.agent-home/codex/auth.json",
        ".ovperf/workspace-ovperf-run-1-w1/pyproject.toml",
    ]


@posix_only
def test_credential_folders_go_first_and_the_emptied_run_folder_with_the_scratch(tmp_path, monkeypatch):
    home = tmp_path / "home"
    _tree(home, ".ovperf/runs/ovperf-run-1/.agent-home/claude/.credentials.json",
          ".ovperf/runs/ovperf-run-1/.w1-private/ovperf-remote.env", ".ovperf/runs/ovperf-run-1/w1/tmp/t",
          ".ovperf/runs/ovperf-run-1/w1/uv-cache/c", ".ovperf/runs/ovperf-run-1/w1/ovperf-report.json",
          ".ovperf/workspace-ovperf-run-1-w1/pyproject.toml")

    scripts = _release(monkeypatch, tmp_path, [_with_credentials(home)])
    assert len(scripts) == 2
    assert ".agent-home" in scripts[0] and ".agent-home" not in scripts[1]
    for script in scripts:
        subprocess.run(["sh", "-c", script], check=True, env={"HOME": str(home), "PATH": os.environ["PATH"]})

    assert not (home / ".ovperf" / "runs" / "ovperf-run-1").exists()
    assert not (home / ".ovperf" / "workspace-ovperf-run-1-w1").exists()


def test_cleanup_script_refuses_relative_or_parent_paths():
    with pytest.raises(ValueError):
        remote._remote_owned_cleanup_script(["relative/path"])
    with pytest.raises(ValueError):
        remote._remote_owned_cleanup_script(["/home/u/../etc"])


def test_only_the_run_folder_is_removed_when_empty_never_a_named_workdir(tmp_path, monkeypatch):
    home = tmp_path / "home"
    named = home / "ovperf-bench"
    result = _job_result(home, "ovperf-run-1", "w1")
    # A second job on a host gets its own folder inside the named workdir.
    result["remote_workdir"] = str(named / "w1-2")
    config = remote.RemoteRunConfig(hosts=("user@worker",), report_dir=tmp_path, include_localhost=False,
                                    remote_workdir=str(named))
    sent = []
    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess",
                        lambda command, **kwargs: sent.append(command[-1]) or subprocess.CompletedProcess(command, 0, "", ""))
    executor = remote.SshExecutor()
    executor.acquire(config)
    monkeypatch.setattr(executor, "_run_remote_job", lambda job, **kwargs: dict(result))
    isolated = remote.WorkerJob(worker=_job().worker, assigned_nodeids=("tests/test_a.py::test_a",), pytest_args=(),
                                assignment_index=2, isolate_remote_workdir=True)
    executor.run_job(isolated, config=config, report_dir=tmp_path, run_id="ovperf-run-1")
    executor.release([isolated.worker], config=config)

    assert f"rmdir {home / '.ovperf' / 'runs' / 'ovperf-run-1'}" in sent[0]
    assert f"rmdir {named} " not in sent[0] and not sent[0].endswith(f"rmdir {named}")
    assert str(named / "w1-2") in sent[0]


@posix_only
@pytest.mark.parametrize("outcome", ["failed", "passed"])
def test_each_jobs_private_folder_goes_whatever_the_outcome(tmp_path, monkeypatch, outcome):
    # A job whose launch failed after the .env upload leaves the file in its
    # private folder; the end of the run removes it.
    home = tmp_path / "home"
    result = _job_result(home, "ovperf-run-1", "w1", outcome=outcome)
    _tree(home, ".ovperf/runs/ovperf-run-1/.w1-private/ovperf-remote.env", ".ovperf/runs/ovperf-run-1/w1/stdout.txt")

    scripts = _release(monkeypatch, tmp_path, [result])
    subprocess.run(["sh", "-c", scripts[0]], check=True, env={"HOME": str(home), "PATH": os.environ["PATH"]})

    assert not (home / ".ovperf/runs/ovperf-run-1/.w1-private").exists()
    assert (home / ".ovperf/runs/ovperf-run-1/w1").exists() is (outcome == "failed")
