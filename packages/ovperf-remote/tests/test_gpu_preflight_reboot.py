# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A failed GPU check reboots a worker only when reboot is on: when the user turns it on,
or by default for an executor that declares it books each worker for the run alone."""

import pytest

from ovperf import remote, remote_cli


def _preflight(*, returncode, failure_kind, reachable, reason):
    return remote.RemoteGpuPreflightResult(
        command=("ssh", "worker", "sh -s"),
        returncode=returncode,
        duration=0.1,
        script_path="remote-gpu-preflight.sh",
        stdout_path="gpu-preflight-stdout.txt",
        stderr_path="gpu-preflight-stderr.txt",
        failure_reason=reason,
        failure_kind=failure_kind,
        reachable=reachable,
        boot_id="boot-1" if reachable else None,
    )


MISSING_TOOL = dict(returncode=21, failure_kind="missing_tool", reachable=True, reason="nvidia-smi was not found")
SSH_FAILURE = dict(returncode=255, failure_kind="transport", reachable=False,
                   reason="SSH GPU preflight transport failed: Connection refused")


def _setup(monkeypatch, tmp_path, first, **config_options):
    reboots = []
    monkeypatch.setattr(remote, "_run_remote_gpu_preflight", lambda **kwargs: _preflight(**first))
    monkeypatch.setattr(remote, "_reboot_remote_host", lambda **kwargs: reboots.append(kwargs) or pytest.fail("rebooted"))
    monkeypatch.setattr(remote.time, "sleep", lambda seconds: pytest.fail("waited for a reboot"))
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path, **config_options)
    setup = remote._run_remote_host_gpu_preflight_setup(
        config=config, host="worker", run_name="worker", report_dir=tmp_path, metadata_dir=tmp_path,
    )
    return setup, reboots


@pytest.mark.parametrize("first", [MISSING_TOOL, SSH_FAILURE], ids=["gpu-check", "ssh-failure"])
def test_failed_gpu_check_sends_no_reboot_by_default(monkeypatch, tmp_path, first):
    setup, reboots = _setup(monkeypatch, tmp_path, first)

    assert reboots == []
    assert setup.reboot is None
    assert setup.recovery_exhausted is True
    assert len(setup.attempts) == 1


def test_ssh_failure_never_reboots_even_when_reboot_is_on(monkeypatch, tmp_path):
    setup, reboots = _setup(monkeypatch, tmp_path, SSH_FAILURE, gpu_preflight_reboot=True)

    assert reboots == []
    assert setup.reboot is None
    assert setup.last_transport_failure == SSH_FAILURE["reason"]


def test_worker_side_gpu_failure_reboots_only_when_turned_on(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(remote, "_recover_remote_host_gpu_preflight", lambda **kwargs: calls.append(kwargs) or "recovered")
    monkeypatch.setattr(remote, "_run_remote_gpu_preflight", lambda **kwargs: _preflight(**MISSING_TOOL))
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path, gpu_preflight_reboot=True)

    assert remote._run_remote_host_gpu_preflight_setup(
        config=config, host="worker", run_name="worker", report_dir=tmp_path, metadata_dir=tmp_path,
    ) == "recovered"
    assert len(calls) == 1


def test_failed_gpu_check_result_names_the_reason_without_a_reboot(monkeypatch, tmp_path):
    setup, _ = _setup(monkeypatch, tmp_path, MISSING_TOOL)

    result = remote._failed_remote_gpu_preflight_result(
        host="worker", run_name="worker", report_dir=tmp_path, local_host_dir=tmp_path,
        remote_workdir="/w", remote_report_dir="/r", gpu_setup=setup,
    )

    assert result["outcome"] == "failed"
    assert result["errors"] == ["remote GPU preflight failed: nvidia-smi was not found"]
    assert "gpu_preflight_reboot_command" not in result


@pytest.mark.parametrize(("env", "expected"), [({}, None), ({"OVPERF_REMOTE_GPU_PREFLIGHT_REBOOT": "1"}, True),
                                               ({"OVPERF_REMOTE_GPU_PREFLIGHT_REBOOT": "off"}, False)])
def test_cli_reboot_setting_is_left_to_the_executor_unless_set(env, expected):
    args, _ = remote_cli._parse_args(["--executor-type", "dummy"], env=env)

    assert args.gpu_preflight_reboot is expected
    args, _ = remote_cli._parse_args(["--executor-type", "dummy", "--gpu-preflight-reboot"], env=env)
    assert args.gpu_preflight_reboot is True
    args, _ = remote_cli._parse_args(["--executor-type", "dummy", "--no-gpu-preflight-reboot"], env=env)
    assert args.gpu_preflight_reboot is False


@pytest.mark.parametrize(("executor_type", "setting", "reboots"), [
    ("ssh", None, False),
    ("ssh", True, True),
    ("ssh", False, False),
    ("any-executor", None, False),
    ("any-executor", True, True),
])
def test_the_check_follows_the_setting_only_and_unset_means_off(executor_type, setting, reboots, tmp_path):
    # No executor name turns reboot on: a direct caller of the transport never reboots a machine by accident.
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path, executor_type=executor_type,
                                    gpu_preflight_reboot=setting)

    assert remote._gpu_preflight_reboot_allowed(config, _preflight(**MISSING_TOOL)) is reboots
    # An SSH failure never reboots, whatever the setting.
    assert remote._gpu_preflight_reboot_allowed(config, _preflight(**SSH_FAILURE)) is False


class _Executor:
    """An executor that records the configuration it is handed at acquire and acquires nothing."""

    steps = ()

    def __init__(self, name, **attributes):
        self.name = name
        self.acquired = []
        for attribute, value in attributes.items():
            setattr(self, attribute, value)

    def acquire(self, config):
        self.acquired.append(config.gpu_preflight_reboot)
        return ()

    def release(self, workers, *, config):
        return None


@pytest.mark.parametrize(("attributes", "setting", "handed"), [
    ({"gpu_preflight_reboot_default": True}, None, True),    # books each worker for the run alone
    ({"gpu_preflight_reboot_default": True}, False, False),  # the user's choice stays
    ({"gpu_preflight_reboot_default": False}, None, None),
    ({}, None, None),                                        # no attribute: off
    ({}, True, True),
])
def test_the_executor_that_runs_the_job_decides_the_default_before_it_acquires(
        attributes, setting, handed, tmp_path, monkeypatch):
    executor = _Executor("booking", **attributes)
    monkeypatch.setattr(remote, "get_executor", lambda name: executor)
    config = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, executor_type="booking",
                                    gpu_preflight_reboot=setting)

    # The run stops because this executor acquires no worker; what matters is what acquire was handed.
    with pytest.raises(ValueError, match="at least one"):
        remote.run_remote_perf_tests(config, [])

    assert executor.acquired == [handed]
    assert remote._gpu_preflight_reboot_enabled(
        remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, gpu_preflight_reboot=handed)) is bool(handed)
