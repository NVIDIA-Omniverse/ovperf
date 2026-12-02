# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helper programs run on workers never import modules from their working folder."""

import os
import shutil
import subprocess
import sys

import pytest

from ovperf import remote


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("python3") is None, reason="needs python3")
def test_cleanup_helper_ignores_a_planted_module_in_its_working_folder(tmp_path):
    work = tmp_path / "work"
    work.mkdir(mode=0o700)
    marker = tmp_path / "planted"
    # shutil is not loaded at interpreter start, so only -I keeps this file out.
    (work / "shutil.py").write_text(f"open({str(marker)!r}, 'w').close()\nraise SystemExit(9)\n", encoding="utf-8")
    target = tmp_path / "owned"
    target.mkdir()

    completed = subprocess.run(["sh", "-c", remote._remote_owned_cleanup_script([str(target)])], cwd=work,
                               capture_output=True, env={"HOME": str(tmp_path / "home"), "PATH": os.environ["PATH"]})

    assert completed.returncode == 0, completed.stderr
    assert not target.exists()
    assert not marker.exists()


@pytest.mark.parametrize("command", [
    remote._remote_state_file_guard_command("/tmp/x"),
    remote._remote_directory_guard_command("/tmp/x"),
    remote._remote_tmp_cleanup_script(("ovperf",)),
    remote._remote_owned_cleanup_script(["/tmp/x"]),
])
def test_helper_commands_use_isolated_python(command):
    assert command.startswith("python3 -I -c ")


def test_windows_collector_runs_isolated_python(tmp_path, monkeypatch):
    seen = {}

    def fake_run(command, *, timeout, input_text=None):
        seen["command"] = command[-1]
        return remote.RemoteCommandResult(tuple(command), 1, 0.1, "", "collector failed")

    monkeypatch.setattr(remote, "_run_ssh_command", fake_run)
    monkeypatch.setattr(remote, "_run_powershell_operation",
                        lambda config, **kwargs: remote.RemoteCommandResult(("ssh",), 0, 0.1, "", ""))
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path, executor_type="gtl",
                                    remote_shell="powershell", include_localhost=False)
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()

    remote._collect_remote_report(config=config, host="worker", remote_report_dir="C:/runs/r/worker",
                                  remote_workdir="C:/work/r-worker", report_dir=tmp_path,
                                  destination=tmp_path / "destination", metadata_dir=metadata_dir)

    # The workspace is the collector's working folder; -I keeps its modules out.
    assert seen["command"] == remote._windows_remote_uv_command(
        "--directory", "C:/work/r-worker", "run", "--no-project", "python", "-I", "-")


def test_windows_deadline_helper_runs_isolated_python():
    assert "uv run --no-project python -I -c " in remote._remote_job_ready_handshake_windows(10.0)


def test_windows_hardware_probe_runs_isolated_python(tmp_path, monkeypatch):
    seen = {}

    def fake_run(command, *, timeout, input_text=None):
        seen["command"] = command[-1]
        return remote.RemoteCommandResult(tuple(command), 1, 0.1, "", "")

    monkeypatch.setattr(remote, "_run_ssh_command", fake_run)
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path, executor_type="gtl",
                                    remote_shell="powershell", include_localhost=False)

    remote._probe_remote_hardware_fingerprint(config, "worker")

    assert seen["command"] == remote._windows_remote_uv_command("run", "--no-project", "python", "-I", "-")


def test_hardware_probe_through_a_callers_runner_runs_isolated_python():
    seen = []

    def run(argv, source):
        seen.append(argv)
        return remote.RemoteCommandResult(tuple(argv), 1, 0.0, "", "")

    remote._probe_remote_hardware_fingerprint(run=run, python="/opt/python3")

    assert seen == [["/opt/python3", "-I", "-"]]
