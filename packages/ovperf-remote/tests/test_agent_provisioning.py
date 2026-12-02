# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plain SSH benchmarks get no agent CLIs; login files go only where the user named them."""

import dataclasses

import pytest

from ovperf import remote
from ovperf.executors import StepName

PLAIN = "tests/test_render.py::test_cube"
# A node ID the transport's agentic-suite rule recognizes.
AGENTIC = f"tests/agentic/{remote._AGENTIC_NODEID_MARKERS[0]}::test_case"


def _job(nodeid, shared_setup=None):
    worker = remote.WorkerRun(host="worker", run_name="worker", transport="ssh")
    return remote.WorkerJob(worker=worker, assigned_nodeids=(nodeid,), pytest_args=("tests",),
                            assignment_index=1, shared_setup=shared_setup)


@pytest.mark.parametrize(("nodeid", "provision"), [(PLAIN, False), (AGENTIC, True)])
def test_ssh_executor_provisions_only_agentic_jobs(monkeypatch, tmp_path, nodeid, provision):
    seen = []
    monkeypatch.setattr(remote, "_run_remote_host", lambda **kwargs: seen.append(kwargs) or {"outcome": "passed"})
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path, include_localhost=False)

    remote.SshExecutor().run_job(_job(nodeid), config=config, report_dir=tmp_path, run_id="run-1")

    assert seen[0]["config"].agent_provisioning is provision
    # The decision travels in the config: _run_remote_host keeps its call shape.
    assert "steps" not in seen[0]


def _preflight_and_uploads(monkeypatch):
    preflights, uploads = [], []
    monkeypatch.setattr(remote, "_run_remote_preflight", lambda **kwargs: preflights.append(kwargs["install_agent_tools"])
                        or remote.RemotePreflightResult(command=("ssh",), returncode=0, script_path="", stdout_path="",
                                                        stderr_path=""))

    def upload(kind, result_type):
        def fake(*, config, **kwargs):
            uploads.append((kind, tuple(getattr(config, f"{kind}_auth_files"))))
            return result_type(command=(), returncode=0, stderr_path=None)
        return fake

    monkeypatch.setattr(remote, "_upload_remote_codex_auth", upload("codex", remote.RemoteCodexAuthUploadResult))
    monkeypatch.setattr(remote, "_upload_remote_claude_auth", upload("claude", remote.RemoteClaudeAuthUploadResult))
    monkeypatch.setattr(remote, "_upload_remote_opencode_auth",
                        upload("opencode", remote.RemoteOpencodeAuthUploadResult))
    return preflights, uploads


def test_plain_job_installs_no_agent_tools_but_uploads_the_named_logins(monkeypatch, tmp_path):
    preflights, uploads = _preflight_and_uploads(monkeypatch)
    named = tmp_path / "auth.json"
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path, codex_auth_files=(named,),
                                    agent_provisioning=False)
    gpu = remote.RemoteHostGpuPreflightSetupResult(attempts=(), reboot=None)

    result = remote._run_remote_host_shared_setup(
        config=config, host="worker", run_name="worker", remote_workdir="/w", remote_report_dir="/r",
        report_dir=tmp_path, metadata_dir=tmp_path, gpu_setup=gpu,
    )

    assert preflights == [False]
    assert uploads == [("codex", (named,)), ("claude", ()), ("opencode", ())]
    assert result.failure is None


def test_backend_without_provision_step_installs_and_uploads_nothing(monkeypatch, tmp_path):
    preflights, uploads = _preflight_and_uploads(monkeypatch)
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path,
                                    codex_auth_files=(tmp_path / "auth.json",))
    gpu = remote.RemoteHostGpuPreflightSetupResult(attempts=(), reboot=None)

    result = remote._run_remote_host_shared_setup(
        config=config, host="worker", run_name="worker", remote_workdir="/w", remote_report_dir="/r",
        report_dir=tmp_path, metadata_dir=tmp_path, gpu_setup=gpu,
        steps=(StepName.SYNC, StepName.RUN, StepName.COLLECT),
    )

    assert preflights == [False]
    assert uploads == []
    assert result.failure is None


def test_agentic_job_preflight_installs_agent_tools(monkeypatch, tmp_path):
    preflights = []
    # A failing preflight ends the setup before any login upload.
    monkeypatch.setattr(remote, "_run_remote_preflight", lambda **kwargs: preflights.append(kwargs["install_agent_tools"])
                        or remote.RemotePreflightResult(command=("ssh",), returncode=1, script_path="", stdout_path="",
                                                        stderr_path=""))
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path)
    gpu = remote.RemoteHostGpuPreflightSetupResult(attempts=(), reboot=None)

    remote._run_remote_host_shared_setup(
        config=config, host="worker", run_name="worker", remote_workdir="/w", remote_report_dir="/r",
        report_dir=tmp_path, metadata_dir=tmp_path, gpu_setup=gpu,
    )

    assert preflights == [True]


def test_host_setup_is_redone_with_provisioning_for_a_later_agentic_job(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(remote, "_run_remote_host_shared_setup",
                        lambda **kwargs: calls.append(kwargs["config"].agent_provisioning) or len(calls))
    shared = remote.RemoteHostSharedSetup()
    agentic = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path)
    plain = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path, agent_provisioning=False)
    common = dict(host="worker", run_name="worker", remote_workdir="/w", remote_report_dir="/r",
                  report_dir=tmp_path, metadata_dir=tmp_path, gpu_setup=None)

    with remote._remote_host_shared_setup_context(shared):
        first = remote._ensure_remote_host_shared_setup(config=plain, **common)
        second = remote._ensure_remote_host_shared_setup(config=agentic, **common)
        third = remote._ensure_remote_host_shared_setup(config=plain, **common)

    assert (first, second, third) == (1, 2, 2)
    assert calls == [False, True]


def test_config_keeps_its_positional_field_order():
    names = [field.name for field in dataclasses.fields(remote.RemoteRunConfig)]
    # New settings are keyword-only, so the fields that may be passed by position keep their order and their end.
    assert names[-2:] == ["ovphysx_sdk_selection", "github_sources"]
    for name in ("gpu_preflight_reboot", "agent_provisioning"):
        field = next(f for f in dataclasses.fields(remote.RemoteRunConfig) if f.name == name)
        assert field.kw_only
