# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SSH command output handling and probe time limits."""

import shutil
import sys

import pytest

from ovperf import remote


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("sh") is None, reason="needs a POSIX shell")
def test_output_that_is_not_utf8_does_not_stop_the_reader():
    result = remote._run_ssh_command(
        ["sh", "-c", "printf 'before \\377\\376\\n'; printf 'after\\n'"], timeout=30, echo=False, track=False,
    )

    assert result.returncode == 0
    assert "after" in result.stdout


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("sh") is None, reason="needs a POSIX shell")
def test_quiet_console_captures_output_without_printing_it(capsys):
    with remote._quiet_ssh_console():
        quiet = remote._run_ssh_command(["sh", "-c", "printf 'probe-output\\n'"], timeout=30, track=False)
    loud = remote._run_ssh_command(["sh", "-c", "printf 'run-output\\n'"], timeout=30, track=False)

    out = capsys.readouterr().out
    assert "probe-output" in quiet.stdout and "probe-output" not in out
    assert "run-output" in loud.stdout and "run-output" in out


@pytest.mark.parametrize("probe", ["home", "hardware"])
def test_probes_use_the_collect_timeout_and_stay_off_the_console(tmp_path, monkeypatch, probe):
    seen = []

    def fake_run(command, *, timeout, input_text=None):
        # The call shape stays (command, timeout, input_text) for existing test doubles.
        seen.append({"timeout": timeout, "quiet": getattr(remote._SSH_CONSOLE, "quiet", False)})
        return remote.RemoteCommandResult(command=tuple(command), returncode=1, duration=0.0, stdout="", stderr="")

    monkeypatch.setattr(remote, "_run_ssh_command", fake_run)
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path, ssh_timeout_seconds=14400,
                                    ssh_collect_timeout_seconds=30)

    if probe == "home":
        remote._probe_remote_home(config, "worker")
    else:
        remote._probe_remote_hardware_fingerprint(config, "worker")

    assert seen[0]["timeout"] == 30
    assert seen[0]["quiet"] is True
    assert getattr(remote._SSH_CONSOLE, "quiet", False) is False
