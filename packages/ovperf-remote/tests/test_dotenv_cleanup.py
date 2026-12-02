# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An uploaded .env does not stay on the worker when its job never starts."""

import pytest

from ovperf import remote


def _attempt(tmp_path, *, uploaded):
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path)
    attempt = remote._RemoteHostAttempt(
        config=config, host="worker", run_name="worker", artifact_run_name=None, isolate_remote_workdir=False,
        run_id="run-1", report_dir=tmp_path, pytest_args=(), steps=None, deadline_handshake=True,
    )
    attempt.remote_dotenv_path = "/home/u/.ovperf/runs/run-1/.worker-private/ovperf-remote.env"
    attempt.dotenv_upload = remote.RemoteDotenvUploadResult(
        command=("ssh", "worker", "upload") if uploaded else (), returncode=0, stderr_path=None)
    return attempt


def test_failed_launch_preparation_removes_the_uploaded_dotenv(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(remote, "_run_ssh_command", lambda command, **kwargs: sent.append(command[-1]))
    attempt = _attempt(tmp_path, uploaded=True)
    monkeypatch.setattr(attempt, "_prepare_command", lambda: (_ for _ in ()).throw(ValueError("budget")))

    with pytest.raises(ValueError, match="budget"):
        attempt._prepare_after_upload()

    assert len(sent) == 1
    assert "rm -f -- /home/u/.ovperf/runs/run-1/.worker-private/ovperf-remote.env" in sent[0]


def test_nothing_is_removed_when_no_dotenv_was_uploaded(tmp_path, monkeypatch):
    monkeypatch.setattr(remote, "_run_ssh_command", lambda *args, **kwargs: pytest.fail("no upload, no cleanup"))
    attempt = _attempt(tmp_path, uploaded=False)

    attempt._remove_uploaded_dotenv()
