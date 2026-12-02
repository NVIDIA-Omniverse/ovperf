# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import errno
import hashlib
import io
import json
import os
import shlex
import signal
import subprocess
import sys
import tarfile
import threading
import time
import types
from pathlib import Path

import pytest

pytest.importorskip("ovperf.remote", reason="these tests exercise ovperf-remote, which is not installed")

import ovperf.executors as backends  # noqa: E402
import ovperf.remote as remote  # noqa: E402
import ovperf.runner as runner  # noqa: E402

# Captured before the autouse fixture stubs it out, so the probe's own unit
# tests can exercise the real implementation.
_REAL_PROBE_REMOTE_HARDWARE_FINGERPRINT = remote._probe_remote_hardware_fingerprint


@pytest.fixture(autouse=True)
def _stable_remote_run_metadata(monkeypatch) -> None:
    # Off by default: the SSH hardware probe only fires for runs that fail
    # before producing a report. Tests that exercise it re-patch this.
    monkeypatch.setattr(
        remote,
        "_probe_remote_hardware_fingerprint",
        lambda config, host: None,
    )

    def fake_resolve_measured_git_metadata(
        measured_repo,
        *,
        fallback_root=None,
        commit_sha=None,
        branch=None,
        path=None,
        source=None,
    ):
        return remote.GitMetadata(
            repository=str(
                measured_repo or fallback_root or "git@example.com:ovperf.git"
            ),
            commit_sha=commit_sha or "abc123def4567890",
            source=source or "test",
            branch=branch or "main",
            path=str(path or fallback_root or "/repo"),
        )

    monkeypatch.setattr(
        remote,
        "resolve_measured_git_metadata",
        fake_resolve_measured_git_metadata,
    )


@pytest.fixture(autouse=True)
def _assignment_upload_succeeds(monkeypatch) -> None:
    # These tests fake the ssh transport. Each job's assignment upload is its
    # own ssh call; ovperf-remote's test_assignment_selection.py covers it.
    monkeypatch.setattr(
        remote,
        "_upload_remote_assignment",
        lambda **kwargs: remote.RemoteAssignmentUploadResult(
            command=("ssh", kwargs["host"], "assignment-upload"),
            returncode=0,
            stderr_path=None,
        ),
    )


def _collection_result(
    *nodeids: str,
    parallel: int | dict[str, int] = 1,
) -> remote.PytestCollectionResult:
    def collected_test(nodeid: str) -> remote.CollectedPytestTest:
        limit = parallel[nodeid] if isinstance(parallel, dict) else parallel
        return remote.CollectedPytestTest(nodeid=nodeid, parallel=limit)

    return remote.PytestCollectionResult(
        tests=tuple(collected_test(nodeid) for nodeid in nodeids),
        exitstatus=0,
        stdout="",
        stderr="",
    )


def _test_event_payloads(output: str) -> list[dict]:
    payloads = []
    for line in output.splitlines():
        start = line.find(remote.TEST_EVENT_PREFIX)
        if start < 0:
            continue
        payload_start = start + len(remote.TEST_EVENT_PREFIX)
        payload_end = line.rfind(remote.TEST_EVENT_SUFFIX)
        if payload_end < payload_start:
            continue
        payloads.append(json.loads(line[payload_start:payload_end]))
    return payloads


def _passed_worker_result(
    *,
    worker: remote.WorkerRun,
    report_dir,
    report_path,
    tests=None,
) -> dict:
    report = {
        "schema_version": 1,
        "exitstatus": 0,
        "hardware_fingerprint": {"hash": f"{worker.run_name}-hash"},
        "summary": {
            "total": len(tests or []),
            "passed": len(tests or []),
            "failed": 0,
            "skipped": 0,
        },
        "tests": tests or [],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report) + "\n", encoding="utf-8")
    return {
        "host": worker.host,
        "run_name": worker.run_name,
        "transport": worker.transport,
        "outcome": "passed",
        "exitstatus": 0,
        "duration": 0.1,
        "remote_workdir": None,
        "remote_report_dir": None,
        "local_report_dir": remote._report_path(report_dir, report_path.parent),
        "report_path": remote._report_path(report_dir, report_path),
        "stdout_path": None,
        "stderr_path": None,
        "command_path": None,
        "collect_stderr_path": None,
        "archive_path": None,
        "dotenv_upload_stderr_path": None,
        "remote_commands": [],
        "ssh_command": [],
        "collect_command": [],
        "dotenv_upload_command": [],
        "hardware_fingerprint": {"hash": f"{worker.run_name}-hash"},
        "errors": [],
        "remote_report": report,
    }


def _assigned_tests() -> list[dict]:
    # A faked worker's report: a job that passes lists exactly the tests it was assigned.
    return [{"nodeid": nodeid, "outcome": "passed"} for nodeid in remote._current_job_assignment()[0]]


_DELMIA_NODEIDS = {
    "n1": "tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia[n1]",
    "n64": "tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia[n64]",
    "n256": "tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia[n256]",
    "n1024": "tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia[n1024]",
    "n4096": "tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia[n4096]",
    "n8192": "tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia[n8192]",
    "n16384": "tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia[n16384]",
    "n32768": "tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia[n32768]",
}
_DELMIA_SCALES = tuple(_DELMIA_NODEIDS)
_DELMIA_PARITY_TOTALS = (1.25, 3.0, 5.51223, 22.44039, 161.60437, 645.0, 2578.0, 10312.0)
_DELMIA_EXPECTED_RATIOS = {
    "n1": 2.0,
    "n64": 4.0,
    "n256": 8.0,
    "n1024": 16.0,
    "n4096": 32.0,
    "n8192": 64.0,
    "n16384": 128.0,
    "n32768": 256.0,
}
_DELMIA_WRITE_MEAN = "ovphysx.delmia.ovstage.write.mean"
_DELMIA_SEAL_MEAN = "ovphysx.delmia.ovstage.seal.mean"
_DELMIA_DRAIN_MEAN = "ovphysx.delmia.ovstage.drain.mean"
_DELMIA_TENSOR_WRITE_MEAN = "ovphysx.delmia.tensor.write.mean"
_DELMIA_SCALING_EXPONENT = (
    "ovphysx.delmia.ovstage.seal_drain.incremental_scaling_exponent"
)
_DELMIA_SCALING_DESCRIPTION = (
    "Three-point incremental scaling exponent from same-worker OVStage "
    "seal-plus-drain means at n256, n1024, and n4096 (1=linear, 2=quadratic)."
)
_DELMIA_PARITY_RATIO = (
    "ovphysx.delmia.ovstage.control_write.tensor_parity_ratio"
)
_DELMIA_PARITY_RATIO_DESCRIPTION = (
    "Mean OVStage write-plus-seal-plus-drain cost divided by mean direct tensor "
    "write cost for the same body count (1=parity)."
)
_DELMIA_PARITY_FACTOR = (
    "ovphysx.delmia.ovstage.control_write.tensor_parity_factor"
)
_DELMIA_PARITY_FACTOR_DESCRIPTION = (
    "Geometric mean of same-worker OVStage control-write to direct tensor-write "
    "ratios at n64, n256, n1024, and n4096 (1=parity)."
)
_DELMIA_INSERTION_NODEIDS = {
    scale: (
        "tests/perf/ovlibs/ovphysx/test_delmia.py::"
        "test_ovphysx_delmia_ompe_104737_dynamic_insertion"
        f"[{scale}]"
    )
    for scale in ("c64", "c1280", "c3600")
}
_DELMIA_INSERTION_DURATION = (
    "ovphysx.delmia.ompe_104737.dynamic_insertion."
    "structural_ingestion.duration"
)
_DELMIA_INSERTION_RATIO_1280_64 = (
    "ovphysx.delmia.ompe_104737.dynamic_insertion.structural_ingestion."
    "c1280_over_c64.ratio"
)
_DELMIA_INSERTION_RATIO_3600_1280 = (
    "ovphysx.delmia.ompe_104737.dynamic_insertion.structural_ingestion."
    "c3600_over_c1280.ratio"
)
_DELMIA_INSERTION_EXPONENT = (
    "ovphysx.delmia.ompe_104737.dynamic_insertion.structural_ingestion."
    "log_log_scaling_exponent"
)
_DELMIA_INSERTION_DERIVED_METRICS = (
    _DELMIA_INSERTION_RATIO_1280_64,
    _DELMIA_INSERTION_RATIO_3600_1280,
    _DELMIA_INSERTION_EXPONENT,
)
_DELMIA_INSERTION_RATIO_1280_64_DESCRIPTION = (
    "Same-worker structural-ingestion duration ratio at c1280 over c64."
)
_DELMIA_INSERTION_RATIO_3600_1280_DESCRIPTION = (
    "Same-worker structural-ingestion duration ratio at c3600 over c1280."
)
_DELMIA_INSERTION_EXPONENT_DESCRIPTION = (
    "Three-point log-log scaling exponent from same-worker structural-ingestion "
    "durations at c64, c1280, and c3600."
)


def _delmia_worker_test(
    scale: str,
    total: float,
    *,
    outcome: str = "passed",
    gpu: bool = False,
) -> dict:
    half = total / 2
    write = 1.0
    tensor_write = (write + total) / _DELMIA_EXPECTED_RATIOS[scale]
    nodeid = _DELMIA_NODEIDS[scale]
    if gpu:
        nodeid = (
            "tests/perf/ovlibs/ovphysx/test_delmia_gpu.py::"
            f"test_ovphysx_delmia_gpu[{scale}]"
        )
    return {
        "nodeid": nodeid,
        "name": nodeid.split("::", 1)[1],
        "outcome": outcome,
        "duration": 0.1,
        "phases": [],
        "metrics": [
            {
                "name": _DELMIA_SEAL_MEAN,
                "value": half,
                "unit": "ms",
                "source": "test",
            },
            {
                "name": _DELMIA_DRAIN_MEAN,
                "value": half,
                "unit": "ms",
                "source": "test",
            },
            {
                "name": _DELMIA_WRITE_MEAN,
                "value": write,
                "unit": "ms",
                "source": "test",
            },
            {
                "name": _DELMIA_TENSOR_WRITE_MEAN,
                "value": tensor_write,
                "unit": "ms",
                "source": "test",
            },
            {
                "name": "existing.metric",
                "value": total,
                "unit": "ms",
                "source": "test",
            },
        ],
        "artifacts": [],
    }


def _flattened_delmia_tests(
    run_name: str,
    totals: tuple[float, ...] = (5.51223, 22.44039, 161.60437),
    *,
    scales: tuple[str, ...] = ("n256", "n1024", "n4096"),
    gpu: bool = False,
) -> list[dict]:
    tests = [
        _delmia_worker_test(scale, total, gpu=gpu)
        for scale, total in zip(scales, totals, strict=True)
    ]
    return remote._flatten_worker_tests(
        {"tests": tests},
        host=run_name,
        run_name=run_name,
        transport="ssh",
        artifact_prefix=run_name,
    )


def _flattened_delmia_parity_tests(run_name: str) -> list[dict]:
    return _flattened_delmia_tests(
        run_name,
        _DELMIA_PARITY_TOTALS,
        scales=_DELMIA_SCALES,
    )


def _delmia_insertion_worker_test(
    scale: str,
    duration: float,
    *,
    outcome: str = "passed",
    gpu: bool = False,
) -> dict:
    nodeid = _DELMIA_INSERTION_NODEIDS[scale]
    if gpu:
        nodeid = (
            "tests/perf/ovlibs/ovphysx/test_delmia_gpu.py::"
            f"test_ovphysx_delmia_ompe_104737_dynamic_insertion_gpu[{scale}]"
        )
    return {
        "nodeid": nodeid,
        "name": nodeid.split("::", 1)[1],
        "outcome": outcome,
        "duration": 0.1,
        "phases": [],
        "metrics": [
            {
                "name": _DELMIA_INSERTION_DURATION,
                "value": duration,
                "unit": "ms",
                "source": "test",
            },
            {
                "name": "existing.metric",
                "value": duration,
                "unit": "ms",
                "source": "test",
            },
        ],
        "artifacts": [],
    }


def _flattened_delmia_insertion_tests(
    run_name: str,
    durations: tuple[float, ...] = (2.0, 40.0, 112.5),
    *,
    gpu: bool = False,
) -> list[dict]:
    tests = [
        _delmia_insertion_worker_test(scale, duration, gpu=gpu)
        for scale, duration in zip(
            _DELMIA_INSERTION_NODEIDS,
            durations,
            strict=True,
        )
    ]
    return remote._flatten_worker_tests(
        {"tests": tests},
        host=run_name,
        run_name=run_name,
        transport="ssh",
        artifact_prefix=run_name,
    )


def test_prompt_tests_collect_parallel_limit_metadata() -> None:
    prompt_targets = (
        "tests/perf/test_omniperf_bootstrap_prompt.py::"
        "test_omniperf_bootstrap_isaacsim_prompt",
        "tests/perf/test_scene_optimization_prompt.py::"
        "test_digital_twin_scene_optimization_prompt",
    )

    for target in prompt_targets:
        collection = remote._collect_pytest_nodeids((target,))

        assert collection.exitstatus == 0, collection.stderr or collection.stdout
        assert collection.tests
        assert {test.parallel for test in collection.tests} == {5}


def test_collect_pytest_nodeids_rejects_invalid_parallel_marker(tmp_path) -> None:
    test_file = tmp_path / "test_invalid_parallel.py"
    test_file.write_text(
        "\n".join(
            [
                "import pytest",
                "",
                "@pytest.mark.parallel(0)",
                "def test_invalid_parallel():",
                "    pass",
                "",
            ]
        ),
        encoding="utf-8",
    )

    collection = remote._collect_pytest_nodeids((test_file.as_posix(),))

    assert collection.exitstatus != 0
    assert "parallel marker value must be a positive integer" in (
        collection.stderr + collection.stdout
    )


def test_collect_pytest_nodeids_does_not_leak_logging_handlers(tmp_path) -> None:
    # Importing a test module during collection can configure logging as a side
    # effect (e.g. logging.basicConfig() at import when no root handlers exist,
    # as tests/perf/_ovrtx_perf.py does). Collection redirects stderr to a
    # throwaway buffer, so a handler such an import binds to the current stderr
    # would outlive the buffer and then raise "I/O operation on closed file" on
    # every later log call. Collection must contain those side effects: the root
    # handler list is unchanged afterward.
    import logging

    test_file = tmp_path / "test_handler_at_import.py"
    # Add a root handler bound to the *current* sys.stderr at import time —
    # mirroring a module that configures logging while collection has redirected
    # stderr to a throwaway buffer that is later discarded.
    test_file.write_text(
        "\n".join(
            [
                "import logging, sys",
                "logging.getLogger().addHandler(logging.StreamHandler(sys.stderr))",
                "",
                "def test_noop():",
                "    pass",
                "",
            ]
        ),
        encoding="utf-8",
    )

    root_logger = logging.getLogger()
    handlers_before = root_logger.handlers[:]
    try:
        collection = remote._collect_pytest_nodeids((test_file.as_posix(),))

        assert collection.exitstatus == 0, collection.stderr or collection.stdout
        # No handler leaked from collection's import side effects: the handler
        # bound to the (now-gone) collection buffer must not remain on the root.
        assert root_logger.handlers == handlers_before
    finally:
        root_logger.handlers[:] = handlers_before


def test_workspace_archive_excludes_env_names(tmp_path, monkeypatch) -> None:
    root = tmp_path / "ws"
    (root / "scenes").mkdir(parents=True)
    (root / "scenes" / "big.usd").write_text("x", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "keep.py").write_text("y", encoding="utf-8")
    monkeypatch.setenv("OVPERF_WORKSPACE_EXCLUDE", "scenes")
    archive_path = tmp_path / "ws.tar.gz"

    remote._create_workspace_archive(root, archive_path)

    with tarfile.open(archive_path) as archive:
        names = archive.getnames()
    assert any(name.endswith("src/keep.py") for name in names)
    assert not any("scenes" in name for name in names)


def test_workspace_archive_always_excludes_s3_dirs(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("OVPERF_WORKSPACE_EXCLUDE", raising=False)
    root = tmp_path / "ws"
    (root / "tests" / "perf" / "scenes" / "_s3").mkdir(parents=True)
    (root / "tests" / "perf" / "scenes" / "_s3" / "big.usd").write_text(
        "x", encoding="utf-8"
    )
    (root / "src").mkdir()
    (root / "src" / "keep.py").write_text("y", encoding="utf-8")
    archive_path = tmp_path / "ws.tar.gz"

    remote._create_workspace_archive(root, archive_path)

    with tarfile.open(archive_path) as archive:
        names = archive.getnames()
    assert any(name.endswith("src/keep.py") for name in names)
    assert not any("_s3" in name for name in names)


def test_workspace_archive_git_repo_includes_only_tracked_files(tmp_path) -> None:
    # In a git checkout, ship only tracked files — so accumulated results dirs,
    # .venv, .git and other untracked bloat never balloon the upload archive.
    root = tmp_path / "repo"
    root.mkdir()

    def git(*args):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (root / "src").mkdir()
    (root / "src" / "keep.py").write_text("y", encoding="utf-8")
    (root / "vendor").mkdir()
    (root / "vendor" / "dep.whl").write_bytes(b"wheel")  # tracked path-dep => kept
    (root / ".gitignore").write_text(
        "ovperf-service-results/\n.venv-service/\n", encoding="utf-8"
    )
    git("add", "src/keep.py", "vendor/dep.whl", ".gitignore")
    git("commit", "-qm", "init")
    # Untracked / ignored bloat that must NOT be archived:
    (root / "ovperf-service-results").mkdir()
    (root / "ovperf-service-results" / "big.png").write_bytes(b"x" * 4096)
    (root / ".venv-service").mkdir()
    (root / ".venv-service" / "lib.so").write_bytes(b"y" * 4096)
    (root / "scratch.tmp").write_text("nope", encoding="utf-8")  # untracked

    archive_path = tmp_path / "ws.tar.gz"
    remote._create_workspace_archive(root, archive_path)

    with tarfile.open(archive_path) as archive:
        names = archive.getnames()
    assert any(name.endswith("src/keep.py") for name in names)
    assert any(name.endswith("vendor/dep.whl") for name in names)  # path-dep kept
    assert any(name.endswith(".gitignore") for name in names)
    assert not any("ovperf-service-results" in name for name in names)
    assert not any(".venv-service" in name for name in names)
    assert not any("scratch.tmp" in name for name in names)
    assert not any(".git/" in name for name in names)


@pytest.mark.parametrize(
    "stream, expected_rc",
    [
        (lambda *a, **k: types.SimpleNamespace(stdout="", stderr="", returncode=0), 0),
        (
            lambda *a, **k: (_ for _ in ()).throw(
                subprocess.TimeoutExpired(cmd="ssh", timeout=1)
            ),
            124,
        ),
    ],
    ids=["success", "timeout"],
)
def test_sync_remote_workspace_removes_archive_regardless_of_outcome(
    tmp_path, monkeypatch, stream, expected_rc
) -> None:
    # The workspace archive is a one-shot upload artifact. It must be deleted after
    # the sync attempt even when the sync FAILS, else a failed run leaves a
    # multi-GB tarball behind and eventually fills the results volume.
    metadata_dir = tmp_path / "meta"
    metadata_dir.mkdir()
    monkeypatch.setattr(
        remote, "_create_workspace_archive", lambda root, path: Path(path).write_bytes(b"x" * 100)
    )
    monkeypatch.setattr(remote, "_ssh_remote_command", lambda *a, **k: ["ssh", "host"])
    monkeypatch.setattr(remote, "_stream_archive_over_ssh", stream)

    result = remote._sync_remote_workspace(
        config=types.SimpleNamespace(ssh_collect_timeout_seconds=60.0),
        host="host",
        remote_workdir="/tmp/ws",
        report_dir=tmp_path,
        metadata_dir=metadata_dir,
    )

    assert result.returncode == expected_rc
    assert not (metadata_dir / "workspace.tar.gz").exists()


def test_ssh_target_command_matches_legacy_for_config_defaults() -> None:
    config = remote.RemoteRunConfig(
        hosts=("host-a",),
        report_dir=Path("reports"),
        ssh_command="ssh -F /tmp/ssh_config",
        ssh_options=("-oBatchMode=yes",),
    )

    command = remote._ssh_remote_command(
        config, host="user@host-a", remote_script="echo hi"
    )

    assert command == (
        "ssh",
        "-F",
        "/tmp/ssh_config",
        "-oBatchMode=yes",
        "user@host-a",
        "echo hi",
    )


def test_ssh_target_command_includes_per_target_connection_parameters() -> None:
    target = remote.SshTarget(
        host="10.0.0.5",
        options=("-oStrictHostKeyChecking=no",),
        port=4242,
        user="benchuser",
        identity_file="/tmp/key",
    )

    command = target.command("echo hi")

    assert command == (
        "ssh",
        "-oStrictHostKeyChecking=no",
        "-p",
        "4242",
        "-i",
        "/tmp/key",
        "benchuser@10.0.0.5",
        "echo hi",
    )


def test_ssh_target_command_rejects_empty_ssh_command() -> None:
    target = remote.SshTarget(host="host-a", ssh_command="   ")

    with pytest.raises(ValueError, match="ssh command must not be empty"):
        target.command("echo hi")


def test_ssh_target_command_rejects_invalid_host() -> None:
    target = remote.SshTarget(host="-bad-host")

    with pytest.raises(ValueError, match="must not start with"):
        target.command("echo hi")


def test_ssh_backend_enables_deadline_handshake_only_for_scene_optimization(
    tmp_path,
    monkeypatch,
) -> None:
    observed = []

    def fake_run_remote_host(**kwargs):
        observed.append(kwargs.get("deadline_handshake", False))
        return {"outcome": "passed"}

    monkeypatch.setattr(remote, "_run_remote_host", fake_run_remote_host)
    backend = remote.SshExecutor()
    worker = remote.WorkerRun(host="host-a", run_name="host-a", transport="ssh")
    config = remote.RemoteRunConfig(hosts=("host-a",), report_dir=tmp_path)

    for nodeid in (
        "tests/perf/test_scene_optimization_prompt.py::test_scene[opencode]",
        "tests/perf/test_scene_optimization_prompt.py::test_scene[codex]",
        "tests/perf/test_scene_optimization_prompt.py::test_scene[claude]",
        "tests/perf/test_sample.py::test_sample",
    ):
        backend.run_job(
            remote.WorkerJob(
                worker=worker,
                assigned_nodeids=(nodeid,),
                pytest_args=(nodeid,),
                assignment_index=1,
            ),
            config=config,
            report_dir=tmp_path,
            run_id="run-1",
        )

    assert observed == [True, True, True, False]


def test_ssh_backend_injects_agentic_group_for_agentic_nodeids(
    tmp_path, monkeypatch
) -> None:
    captured: list[str] = []

    def fake_run_remote_host(*, config, **kwargs):
        captured.append(config.remote_ovperf_command)
        return {"outcome": "passed"}

    monkeypatch.setattr(remote, "_run_remote_host", fake_run_remote_host)
    backend = remote.SshExecutor()
    worker = remote.WorkerRun(host="host-a", run_name="host-a", transport="ssh")
    config = remote.RemoteRunConfig(hosts=("host-a",), report_dir=tmp_path)

    for nodeid in (
        "tests/perf/test_scene_optimization_prompt.py::test_scene[codex]",
        "tests/perf/test_omniperf_bootstrap_prompt.py::test_bootstrap",
        "tests/perf/test_agentic_model_preflight.py::test_preflight",
    ):
        backend.run_job(
            remote.WorkerJob(
                worker=worker,
                assigned_nodeids=(nodeid,),
                pytest_args=(nodeid,),
                assignment_index=0,
            ),
            config=config,
            report_dir=tmp_path,
            run_id="run-1",
        )

    assert all("--group agentic" in cmd for cmd in captured)


def test_ssh_backend_omits_agentic_group_when_assigned_nodeids_are_non_agentic(
    tmp_path, monkeypatch
) -> None:
    captured: list[str] = []

    def fake_run_remote_host(*, config, **kwargs):
        captured.append(config.remote_ovperf_command)
        return {"outcome": "passed"}

    monkeypatch.setattr(remote, "_run_remote_host", fake_run_remote_host)
    backend = remote.SshExecutor()
    worker = remote.WorkerRun(host="host-a", run_name="host-a", transport="ssh")
    config = remote.RemoteRunConfig(hosts=("host-a",), report_dir=tmp_path)

    # assigned_nodeids is non-agentic; pytest_args contains a deselected agentic
    # node that must NOT trigger --group agentic injection
    backend.run_job(
        remote.WorkerJob(
            worker=worker,
            assigned_nodeids=("tests/perf/test_cube_stacks.py::test_fps",),
            pytest_args=(
                "--deselect",
                "tests/perf/test_scene_optimization_prompt.py::test_scene[codex]",
                "tests/perf/test_cube_stacks.py::test_fps",
            ),
            assignment_index=0,
        ),
        config=config,
        report_dir=tmp_path,
        run_id="run-1",
    )

    assert captured == [remote.DEFAULT_REMOTE_OVPERF_COMMAND]


def test_ssh_backend_custom_command_unchanged_for_agentic_nodeids(
    tmp_path, monkeypatch
) -> None:
    captured: list[str] = []

    def fake_run_remote_host(*, config, **kwargs):
        captured.append(config.remote_ovperf_command)
        return {"outcome": "passed"}

    monkeypatch.setattr(remote, "_run_remote_host", fake_run_remote_host)
    backend = remote.SshExecutor()
    worker = remote.WorkerRun(host="host-a", run_name="host-a", transport="ssh")
    custom_cmd = "python -m ovperf"
    config = remote.RemoteRunConfig(
        hosts=("host-a",), report_dir=tmp_path, remote_ovperf_command=custom_cmd
    )

    backend.run_job(
        remote.WorkerJob(
            worker=worker,
            assigned_nodeids=("tests/perf/test_scene_optimization_prompt.py::test_scene[codex]",),
            pytest_args=("tests/perf/test_scene_optimization_prompt.py::test_scene[codex]",),
            assignment_index=0,
        ),
        config=config,
        report_dir=tmp_path,
        run_id="run-1",
    )

    assert captured == [custom_cmd]


def test_ssh_backend_deadline_handshake_not_triggered_for_non_scene_agentic_suites(
    tmp_path, monkeypatch
) -> None:
    observed: list[bool] = []

    def fake_run_remote_host(**kwargs):
        observed.append(kwargs.get("deadline_handshake", False))
        return {"outcome": "passed"}

    monkeypatch.setattr(remote, "_run_remote_host", fake_run_remote_host)
    backend = remote.SshExecutor()
    worker = remote.WorkerRun(host="host-a", run_name="host-a", transport="ssh")
    config = remote.RemoteRunConfig(hosts=("host-a",), report_dir=tmp_path)

    for nodeid in (
        "tests/perf/test_omniperf_bootstrap_prompt.py::test_bootstrap[codex]",
        "tests/perf/test_agentic_model_preflight.py::test_preflight",
    ):
        backend.run_job(
            remote.WorkerJob(
                worker=worker,
                assigned_nodeids=(nodeid,),
                pytest_args=(nodeid,),
                assignment_index=0,
            ),
            config=config,
            report_dir=tmp_path,
            run_id="run-1",
        )

    assert observed == [False, False]


def test_dummy_backend_run_job_synthesizes_passed_tests(tmp_path) -> None:
    backend = remote.get_executor("dummy")
    job = remote.WorkerJob(
        worker=remote.WorkerRun(host="dummy", run_name="dummy", transport="local"),
        assigned_nodeids=("test_a", "test_b"),
        pytest_args=(),
        assignment_index=0,
    )
    config = remote.RemoteRunConfig(
        hosts=(), report_dir=tmp_path, executor_type="dummy"
    )

    result = backend.run_job(
        job, config=config, report_dir=tmp_path, run_id="run-id"
    )

    assert result["outcome"] == "passed"
    assert result["exitstatus"] == 0
    assert [t["nodeid"] for t in result["remote_report"]["tests"]] == [
        "test_a",
        "test_b",
    ]
    assert result["remote_report"]["summary"]["passed"] == 2


def test_run_remote_perf_tests_dummy_backend_produces_valid_report(tmp_path) -> None:
    test_file = tmp_path / "test_dummy_sample.py"
    test_file.write_text(
        "def test_alpha():\n    pass\n\n\ndef test_beta():\n    pass\n",
        encoding="utf-8",
    )
    report_dir = tmp_path / "report"
    config = remote.RemoteRunConfig(
        hosts=(),
        report_dir=report_dir,
        executor_type="dummy",
        history_dir=None,
        ovlib_versions={"ovrtx": "0.5.0.347966"},
    )

    exit_code = remote.run_remote_perf_tests(config, (str(test_file),))

    assert exit_code == 0
    payload = json.loads((report_dir / "ovperf-report.json").read_text())
    assert payload["summary"]["total"] == 2
    assert payload["summary"]["passed"] == 2
    assert {test["outcome"] for test in payload["tests"]} == {"passed"}
    assert payload["executor_type"] == "dummy"
    assert payload["mode"] == "dummy"
    assert payload["ovlib_versions"] == {"ovrtx": "0.5.0.347966"}


def test_local_run_report_records_backend(tmp_path, monkeypatch) -> None:
    test_file = tmp_path / "test_local_sample.py"
    test_file.write_text("def test_x():\n    pass\n", encoding="utf-8")
    report_dir = tmp_path / "report"
    monkeypatch.delenv("OVPERF_SSH_HOSTS", raising=False)
    monkeypatch.delenv("OVPERF_SSH_HOSTS_FILE", raising=False)

    exit_code = runner.run(
        [
            "--no-history",
            "--no-gpu",
            "--report-dir",
            str(report_dir),
            str(test_file),
        ]
    )

    assert exit_code == 0
    payload = json.loads((report_dir / "ovperf-report.json").read_text())
    assert payload["executor_type"] == "local"


@pytest.fixture
def _restore_executor_registry():
    saved = dict(backends._REGISTRY)
    try:
        yield
    finally:
        backends._REGISTRY.clear()
        backends._REGISTRY.update(saved)


def test_load_env_executors_registers_module_class(
    tmp_path, monkeypatch, _restore_executor_registry
) -> None:
    module_file = tmp_path / "ovperf_env_backend.py"
    module_file.write_text(
        "\n".join(
            [
                "class EnvBackend:",
                "    name = 'envtest'",
                "    steps = ()",
                "    def acquire(self, config):",
                "        return ()",
                "    def release(self, workers, *, config):",
                "        return None",
                "    def run_job(self, job, *, config, report_dir, run_id):",
                "        return {}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    backends.load_env_executors(
        {"OVPERF_EXECUTORS": "ovperf_env_backend:EnvBackend"}
    )

    assert "envtest" in backends.registered_executor_names()


def test_load_env_executors_rejects_bad_spec(_restore_executor_registry) -> None:
    with pytest.raises(backends.ExecutorLoadError):
        backends.load_env_executors({"OVPERF_EXECUTORS": "missing-colon"})

    with pytest.raises(backends.ExecutorLoadError):
        backends.load_env_executors({"OVPERF_EXECUTORS": "no.such.module:Backend"})


def test_load_entry_point_executors_registers(
    monkeypatch, _restore_executor_registry
) -> None:
    class EpBackend:
        name = "eptest"
        steps = ()

        def acquire(self, config):
            return ()

        def release(self, workers, *, config):
            return None

        def run_job(self, job, *, config, report_dir, run_id):
            return {}

    class FakeEntryPoint:
        name = "eptest"

        def load(self):
            return EpBackend

    def fake_entry_points(*, group):
        if group == backends.ENTRY_POINT_GROUP:
            return [FakeEntryPoint()]
        return []

    monkeypatch.setattr(
        backends.importlib.metadata, "entry_points", fake_entry_points
    )

    backends.load_entry_point_executors()

    assert "eptest" in backends.registered_executor_names()


def test_remote_shared_setup_skips_auth_uploads_for_render_only_steps(
    tmp_path, monkeypatch
) -> None:
    preflight_kwargs: dict[str, object] = {}

    def fake_run_remote_preflight(**kwargs):
        preflight_kwargs.update(kwargs)
        return remote.RemotePreflightResult(
            command=("preflight",),
            returncode=0,
            script_path="s",
            stdout_path="o",
            stderr_path="e",
        )

    monkeypatch.setattr(remote, "_run_remote_preflight", fake_run_remote_preflight)
    upload_calls: list[str] = []
    for name in (
        "_upload_remote_codex_auth",
        "_upload_remote_claude_auth",
        "_upload_remote_opencode_auth",
    ):
        monkeypatch.setattr(
            remote,
            name,
            lambda _name=name, **kwargs: upload_calls.append(_name),
        )
    config = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, executor_type="ssh")
    gpu_setup = remote.RemoteHostGpuPreflightSetupResult(attempts=(), reboot=None)

    result = remote._run_remote_host_shared_setup(
        config=config,
        host="render-host",
        run_name="render",
        remote_workdir="/tmp/work",
        remote_report_dir="/tmp/reports/render",
        report_dir=tmp_path,
        metadata_dir=tmp_path,
        gpu_setup=gpu_setup,
        steps=(remote.StepName.SYNC, remote.StepName.RUN, remote.StepName.COLLECT),
    )

    assert result.failure is None
    assert result.preflight.returncode == 0
    assert upload_calls == []
    assert result.codex_auth_upload.command == ()
    assert preflight_kwargs["install_agent_tools"] is False


def test_run_local_worker_exposes_worker_identity_to_test_events(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    for name in (
        remote.WORKER_HOST_ENV,
        remote.WORKER_RUN_NAME_ENV,
        remote.WORKER_TRANSPORT_ENV,
    ):
        monkeypatch.delenv(name, raising=False)

    observed_env = {}

    def fake_pytest_main(args, plugins):
        observed_env.update(
            {
                remote.WORKER_HOST_ENV: os.environ.get(remote.WORKER_HOST_ENV),
                remote.WORKER_RUN_NAME_ENV: os.environ.get(remote.WORKER_RUN_NAME_ENV),
                remote.WORKER_TRANSPORT_ENV: os.environ.get(remote.WORKER_TRANSPORT_ENV),
            }
        )
        from ovperf.plugin import _emit_worker_test_event

        _emit_worker_test_event(
            "started",
            "tests/perf/test_sample.py::test_local",
            name="test_local",
        )
        plugin = plugins[0]
        plugin.report_file.parent.mkdir(parents=True, exist_ok=True)
        plugin.report_file.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "exitstatus": 0,
                    "hardware_fingerprint": {"hash": "local-hash"},
                    "summary": {"total": 0, "passed": 0, "failed": 0, "skipped": 0},
                    "tests": [],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return 0

    monkeypatch.setattr(remote.pytest, "main", fake_pytest_main)
    worker = remote.WorkerRun(host="localhost", run_name="local", transport="local")

    result = remote._run_local_worker(
        config=remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=tmp_path / "results",
            gpu_enabled=False,
        ),
        worker=worker,
        report_dir=tmp_path / "results",
        pytest_args=("tests/perf/test_sample.py::test_local",),
    )

    output = capsys.readouterr().out
    assert result["outcome"] == "passed"
    assert observed_env == {
        remote.WORKER_HOST_ENV: "localhost",
        remote.WORKER_RUN_NAME_ENV: "local",
        remote.WORKER_TRANSPORT_ENV: "local",
    }
    assert '"host":"localhost"' in output
    assert '"transport":"local"' in output
    assert '"worker":"local"' in output
    assert os.environ.get(remote.WORKER_HOST_ENV) is None
    assert os.environ.get(remote.WORKER_RUN_NAME_ENV) is None
    assert os.environ.get(remote.WORKER_TRANSPORT_ENV) is None


_AUTO_BOOT_ID = object()


def _gpu_preflight_result(
    *,
    host: str,
    report_dir: Path,
    metadata_dir: Path,
    attempt: int = 1,
    returncode: int = 0,
    failure_reason: str | None = None,
    nvidia_smi_returncode: int | None = None,
    boot_id: str | None | object = _AUTO_BOOT_ID,
    failure_kind: str | None = None,
    reachable: bool = True,
    driver_diagnostics_path: str | None = None,
    driver_diagnostics_truncated: bool = False,
) -> remote.RemoteGpuPreflightResult:
    suffix = "" if attempt == 1 else f"-attempt-{attempt}"
    script_path = metadata_dir / f"remote-gpu-preflight{suffix}.sh"
    stdout_path = metadata_dir / f"gpu-preflight{suffix}-stdout.txt"
    stderr_path = metadata_dir / f"gpu-preflight{suffix}-stderr.txt"
    script_path.write_text(remote.REMOTE_GPU_PREFLIGHT_SCRIPT, encoding="utf-8")
    stdout_path.write_text(
        "0, NVIDIA Test GPU, 580.126.09\n" if returncode == 0 else "",
        encoding="utf-8",
    )
    stderr_path.write_text(
        f"{failure_reason or ''}\n" if returncode else "",
        encoding="utf-8",
    )
    if failure_kind is None and returncode:
        failure_kind = {
            21: "missing_tool",
            22: "native_failure",
            23: "no_gpu_rows",
            24: "missing_driver_info",
        }.get(returncode, "transport" if not reachable else "probe_failure")
    return remote.RemoteGpuPreflightResult(
        command=("ssh", host, "sh -s"),
        returncode=returncode,
        duration=0.25,
        script_path=remote._report_path(report_dir, script_path),
        stdout_path=remote._report_path(report_dir, stdout_path),
        stderr_path=remote._report_path(report_dir, stderr_path),
        failure_reason=failure_reason if returncode else None,
        nvidia_smi_returncode=(
            (0 if returncode == 0 else None)
            if nvidia_smi_returncode is None
            else nvidia_smi_returncode
        ),
        boot_id=f"boot-{attempt}" if boot_id is _AUTO_BOOT_ID else boot_id,
        failure_kind=failure_kind,
        reachable=reachable,
        driver_diagnostics_path=driver_diagnostics_path,
        driver_diagnostics_truncated=driver_diagnostics_truncated,
    )


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _gpu_failure(
    returncode: int,
    reason: str,
    boot_id: str | None,
    *,
    reachable: bool = True,
    native_status: int | None = None,
) -> dict[str, object]:
    result: dict[str, object] = {
        "returncode": returncode,
        "failure_reason": reason,
        "boot_id": boot_id,
        "reachable": reachable,
    }
    if native_status is not None:
        result["nvidia_smi_returncode"] = native_status
    return result


def _run_gpu_recovery_sequence(
    tmp_path: Path,
    monkeypatch,
    results: list[dict[str, object]],
    *,
    deadline: float = 31.0,
) -> tuple[
    remote.RemoteHostGpuPreflightSetupResult,
    _FakeClock,
    list[float],
    list[tuple[str, ...]],
]:
    report_dir = tmp_path / "results"
    metadata_dir = report_dir / "remotes" / "host-a" / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)
    clock = _FakeClock()
    timeouts: list[float] = []
    reboot_commands: list[tuple[str, ...]] = []

    def fake_run_remote_gpu_preflight(
        *,
        config,
        host,
        report_dir,
        metadata_dir,
        attempt,
    ):
        timeouts.append(config.ssh_collect_timeout_seconds)
        result_spec = dict(results[attempt - 1])
        runtime = float(result_spec.pop("runtime", 0.0))
        result = _gpu_preflight_result(
            host=host,
            report_dir=report_dir,
            metadata_dir=metadata_dir,
            attempt=attempt,
            **result_spec,
        )
        clock.now += runtime
        return result

    def fake_reboot_remote_host(*, config, host, report_dir, metadata_dir):
        command = remote._ssh_remote_command(
            config,
            host=host,
            remote_script="sudo reboot now",
        )
        reboot_commands.append(command)
        stdout_path = metadata_dir / "gpu-preflight-reboot-stdout.txt"
        stderr_path = metadata_dir / "gpu-preflight-reboot-stderr.txt"
        stdout_path.write_text("", encoding="utf-8")
        stderr_path.write_text("Connection closed\n", encoding="utf-8")
        return remote.RemoteRebootResult(
            command=command,
            returncode=255,
            duration=0.5,
            stdout_path=remote._report_path(report_dir, stdout_path),
            stderr_path=remote._report_path(report_dir, stderr_path),
        )

    monkeypatch.setattr(remote, "_run_remote_gpu_preflight", fake_run_remote_gpu_preflight)
    monkeypatch.setattr(remote, "_reboot_remote_host", fake_reboot_remote_host)
    # Service worker threads share Python's time module; keep fake time local.
    monkeypatch.setattr(remote, "time", types.SimpleNamespace(
        monotonic=clock.monotonic, sleep=clock.sleep,
        time=time.time, perf_counter=time.perf_counter,
    ))

    setup = remote._run_remote_host_gpu_preflight_setup(
        config=remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            ssh_command="ssh -F /tmp/recovery-config",
            ssh_options=("-oBatchMode=yes",),
            ssh_collect_timeout_seconds=deadline,
            gpu_preflight_reboot=True,
        ),
        host="host-a",
        run_name="host-a",
        report_dir=report_dir,
        metadata_dir=metadata_dir,
    )
    return setup, clock, timeouts, reboot_commands


@pytest.mark.parametrize(
    ("probes", "proof", "middle_kind", "last_transport", "last_gpu"),
    [
        pytest.param(
            [
                _gpu_failure(22, "native status 9", "boot-old", native_status=9),
                _gpu_failure(255, "Connection refused", None, reachable=False),
                {"boot_id": "boot-new"},
            ],
            "boot_id_changed",
            "transport",
            "Connection refused",
            "native status 9",
            id="ssh-refusal-then-recovery",
        ),
        pytest.param(
            [
                _gpu_failure(22, "native status 9", "boot-old", native_status=9),
                _gpu_failure(23, "nvidia-smi returned no GPU rows", "boot-new"),
                {"boot_id": "boot-new"},
            ],
            "boot_id_changed",
            "no_gpu_rows",
            None,
            "nvidia-smi returned no GPU rows",
            id="unhealthy-gpu-then-recovery",
        ),
        pytest.param(
            [
                _gpu_failure(24, "missing driver information", "boot-old"),
                {"boot_id": "boot-old"},
                {"boot_id": "boot-new"},
            ],
            "boot_id_changed",
            "boot_unconfirmed",
            None,
            "missing driver information",
            id="healthy-old-boot-then-changed-boot",
        ),
        pytest.param(
            [
                _gpu_failure(22, "native status 9", None, native_status=9),
                _gpu_failure(255, "Connection reset by peer", None, reachable=False),
                {"boot_id": None},
            ],
            "disconnect_reconnect",
            "transport",
            "Connection reset by peer",
            "native status 9",
            id="disconnect-reconnect-without-boot-id",
        ),
    ],
)
def test_gpu_recovery_polls_until_new_boot_and_gpu_are_healthy(
    tmp_path,
    monkeypatch,
    probes,
    proof,
    middle_kind,
    last_transport,
    last_gpu,
) -> None:
    setup, clock, timeouts, reboot_commands = _run_gpu_recovery_sequence(
        tmp_path,
        monkeypatch,
        probes,
    )

    assert setup.reboot_proof == proof
    assert setup.recovery_exhausted is False
    assert setup.quarantine_eligible is True
    assert setup.attempts[1].failure_kind == middle_kind
    assert setup.last_transport_failure == last_transport
    assert setup.last_gpu_failure == last_gpu
    assert clock.sleeps == [15.0]
    assert timeouts == [31.0, 10.0, 10.0]
    assert len(reboot_commands) == 1


def test_gpu_recovery_does_not_trust_changed_boot_id_without_reachability(
    tmp_path,
    monkeypatch,
) -> None:
    setup, _, _, _ = _run_gpu_recovery_sequence(
        tmp_path,
        monkeypatch,
        [
            _gpu_failure(22, "native status 9", "boot-old", native_status=9),
            _gpu_failure(255, "Connection reset", "boot-new", reachable=False),
        ],
        deadline=1.0,
    )

    assert setup.recovery_exhausted is True
    assert setup.reboot_proof is None


def test_gpu_recovery_exhausts_deadline_without_rebooting_twice(
    tmp_path,
    monkeypatch,
) -> None:
    setup, clock, timeouts, reboot_commands = _run_gpu_recovery_sequence(
        tmp_path,
        monkeypatch,
        [
            _gpu_failure(22, "native status 9", "boot-old", native_status=9),
            _gpu_failure(255, "Connection refused", None, reachable=False),
            _gpu_failure(23, "nvidia-smi returned no GPU rows", "boot-new"),
        ],
        deadline=16.0,
    )

    assert clock.sleeps == [15.0, 1.0]
    assert timeouts == [16.0, 10.0, 1.0]
    assert len(reboot_commands) == 1

    metadata = remote._public_remote_result(
        {**remote._gpu_preflight_metadata(gpu_setup=setup), "errors": []}
    )
    assert metadata["gpu_preflight_recovery_exhausted"] is True
    assert metadata["gpu_preflight_quarantine_eligible"] is True
    assert metadata["gpu_preflight_recovery_deadline_seconds"] == 16.0
    assert metadata["gpu_preflight_recovery_elapsed_seconds"] == 16.0
    assert metadata["gpu_preflight_reboot_wait_seconds"] == 16.0
    assert metadata["gpu_preflight_reboot_proof"] == "boot_id_changed"
    assert metadata["gpu_preflight_post_reboot_boot_id"] == "boot-new"
    assert metadata["gpu_preflight_last_transport_failure"] == "Connection refused"
    assert metadata["gpu_preflight_last_gpu_failure"] == (
        "nvidia-smi returned no GPU rows"
    )
    assert [attempt["failure_kind"] for attempt in metadata["gpu_preflight_attempts"]] == [
        "native_failure",
        "transport",
        "no_gpu_rows",
    ]


def test_gpu_recovery_rejects_healthy_probe_that_finishes_after_deadline(
    tmp_path,
    monkeypatch,
) -> None:
    setup, clock, timeouts, reboot_commands = _run_gpu_recovery_sequence(
        tmp_path,
        monkeypatch,
        [
            _gpu_failure(22, "native status 9", "boot-old", native_status=9),
            {"boot_id": "boot-new", "runtime": 6.0},
        ],
        deadline=5.0,
    )

    assert setup.recovery_exhausted is True
    assert setup.recovery_elapsed == 6.0
    assert len(setup.attempts) == 2
    assert setup.attempts[-1].failure_kind == "recovery_timeout"
    assert setup.attempts[-1].failure_reason
    assert clock.sleeps == []
    assert timeouts == [5.0, 5.0]
    assert len(reboot_commands) == 1


@pytest.mark.parametrize(
    ("first_returncode", "first_stdout", "first_kind", "expect_diagnostics"),
    [
        (
            21,
            "OVPERF_GPU_PREFLIGHT_REACHABLE=1\n"
            "OVPERF_GPU_PREFLIGHT_BOOT_ID=boot-old\n",
            "missing_tool",
            True,
        ),
    ],
    ids=("missing-tool-ineligible",),
)
def test_real_gpu_recovery_preserves_transport_contract_and_exhausts_old_boot(
    tmp_path,
    monkeypatch,
    first_returncode,
    first_stdout,
    first_kind,
    expect_diagnostics,
) -> None:
    report_dir = tmp_path / "results"
    metadata_dir = report_dir / "remotes" / "host-a" / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)
    clock = _FakeClock()
    calls = []
    probe_results = [
        _ssh_result(
            first_returncode,
            first_stdout,
            "first failure\n",
            duration=0.25,
        ),
        _ssh_result(
            stdout=(
                "OVPERF_GPU_PREFLIGHT_REACHABLE=1\n"
                "OVPERF_GPU_PREFLIGHT_BOOT_ID=boot-old\n"
                "OVPERF_GPU_PREFLIGHT_NVIDIA_SMI_STATUS=0\n"
            )
        ),
        _ssh_result(),
    ]

    def fake_run_ssh_command(command, *, timeout, input_text=None):
        calls.append((tuple(command), timeout, input_text))
        if input_text == remote.REMOTE_GPU_DIAGNOSTICS_SCRIPT:
            return _ssh_result(stdout="driver diagnostics\n", duration=0.5)
        if command[-1] == "sudo reboot now":
            return _ssh_result(255, stderr="Connection closed\n", duration=0.25)
        return probe_results.pop(0)

    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)
    monkeypatch.setattr(remote, "time", types.SimpleNamespace(
        monotonic=clock.monotonic, sleep=clock.sleep,
        time=time.time, perf_counter=time.perf_counter,
    ))
    setup = remote._run_remote_host_gpu_preflight_setup(
        config=remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            ssh_command="ssh -F /tmp/recovery-config",
            ssh_options=("-oBatchMode=yes",),
            ssh_collect_timeout_seconds=16.0,
            gpu_preflight_reboot=True,
        ),
        host="host-a",
        run_name="host-a",
        report_dir=report_dir,
        metadata_dir=metadata_dir,
    )

    metadata = remote._public_remote_result(
        {**remote._gpu_preflight_metadata(gpu_setup=setup), "errors": []}
    )
    assert setup.recovery_exhausted is True
    assert setup.reboot_proof is None
    assert setup.quarantine_eligible is False
    assert setup.attempts[0].failure_kind == first_kind
    assert (
        setup.attempts[0].driver_diagnostics_path is not None
    ) is expect_diagnostics
    assert [attempt.failure_kind for attempt in setup.attempts[1:]] == [
        "boot_unconfirmed",
        "transport",
    ]
    assert len(
        {
            (attempt.script_path, attempt.stdout_path, attempt.stderr_path)
            for attempt in setup.attempts
        }
    ) == 3
    assert metadata["gpu_preflight_recovery_exhausted"] is True
    assert metadata["gpu_preflight_quarantine_eligible"] is False
    assert metadata["gpu_preflight_last_transport_failure"]
    expected_initial_duration = 0.75 if expect_diagnostics else 0.25
    assert setup.attempts[0].duration == expected_initial_duration
    failed = remote._failed_remote_gpu_preflight_result(
        host="host-a",
        run_name="host-a",
        report_dir=report_dir,
        local_host_dir=report_dir / "remotes" / "host-a",
        remote_workdir="/repo",
        remote_report_dir="/reports",
        gpu_setup=setup,
    )
    assert failed["duration"] == expected_initial_duration + 0.25 + 16.0
    prefix = (
        "ssh",
        "-F",
        "/tmp/recovery-config",
        "-oBatchMode=yes",
        "host-a",
    )
    assert all(command[:5] == prefix for command, _, _ in calls)
    expected_timeouts = [16.0, 16.0, 10.0, 1.0]
    if expect_diagnostics:
        expected_timeouts.insert(1, 16.0)
    assert [timeout for _, timeout, _ in calls] == expected_timeouts
    assert clock.sleeps == [15.0, 1.0]
    assert probe_results == []


@pytest.mark.parametrize("gpu_preflight_reboot", [False, True], ids=("default", "reboot-on"))
def test_real_gpu_preflight_never_reboots_after_a_transport_failure(
    tmp_path,
    monkeypatch,
    gpu_preflight_reboot,
) -> None:
    report_dir = tmp_path / "results"
    metadata_dir = report_dir / "remotes" / "host-a" / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)
    calls = []

    def fake_run_ssh_command(command, *, timeout, input_text=None):
        calls.append(tuple(command))
        return _ssh_result(0, "", "first failure\n", duration=0.25)

    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)
    setup = remote._run_remote_host_gpu_preflight_setup(
        config=remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            ssh_collect_timeout_seconds=16.0,
            gpu_preflight_reboot=gpu_preflight_reboot,
        ),
        host="host-a",
        run_name="host-a",
        report_dir=report_dir,
        metadata_dir=metadata_dir,
    )

    assert [attempt.failure_kind for attempt in setup.attempts] == ["transport"]
    assert setup.reboot is None
    assert setup.recovery_exhausted is True
    assert setup.quarantine_eligible is False
    assert setup.last_transport_failure
    assert all(command[-1] != "sudo reboot now" for command in calls)
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("returncode", "failure_kind", "reachable", "native_status", "eligible"),
    [
        (22, "native_failure", True, 9, True),
        (23, "no_gpu_rows", True, 0, True),
        (24, "missing_driver_info", True, 0, True),
    ],
)
def test_gpu_preflight_quarantine_eligibility_uses_first_reachable_gpu_failure(
    tmp_path,
    returncode,
    failure_kind,
    reachable,
    native_status,
    eligible,
) -> None:
    report_dir = tmp_path / "results"
    metadata_dir = report_dir / "metadata"
    metadata_dir.mkdir(parents=True)
    result = _gpu_preflight_result(
        host="host-a",
        report_dir=report_dir,
        metadata_dir=metadata_dir,
        returncode=returncode,
        failure_reason="original failure",
        failure_kind=failure_kind,
        reachable=reachable,
        nvidia_smi_returncode=native_status,
        boot_id=None,
    )

    assert remote._gpu_preflight_quarantine_eligible(result) is eligible


def _patch_successful_gpu_preflight(monkeypatch) -> None:
    def fake_run_remote_gpu_preflight(
        *,
        config,
        host,
        report_dir,
        metadata_dir,
        attempt,
    ):
        return _gpu_preflight_result(
            host=host,
            report_dir=report_dir,
            metadata_dir=metadata_dir,
            attempt=attempt,
        )

    monkeypatch.setattr(
        remote,
        "_run_remote_gpu_preflight",
        fake_run_remote_gpu_preflight,
    )


def _patch_successful_tool_preflight(monkeypatch) -> None:
    def fake_run_remote_preflight(
        *,
        config,
        host,
        remote_workdir,
        remote_report_dir,
        report_dir,
        metadata_dir,
        install_agent_tools=True,
    ):
        script_path = metadata_dir / "remote-preflight.sh"
        stdout_path = metadata_dir / "preflight-stdout.txt"
        stderr_path = metadata_dir / "preflight-stderr.txt"
        script_path.write_text(remote.REMOTE_PREFLIGHT_SCRIPT, encoding="utf-8")
        stdout_path.write_text(
            f"codex-cli {remote.DEFAULT_REMOTE_CODEX_VERSION}\n",
            encoding="utf-8",
        )
        stderr_path.write_text("", encoding="utf-8")
        return remote.RemotePreflightResult(
            command=("ssh", host, "sh -s"),
            returncode=0,
            script_path=remote._report_path(report_dir, script_path),
            stdout_path=remote._report_path(report_dir, stdout_path),
            stderr_path=remote._report_path(report_dir, stderr_path),
        )

    monkeypatch.setattr(remote, "_run_remote_preflight", fake_run_remote_preflight)


def _patch_successful_preflight(monkeypatch) -> None:
    _patch_successful_gpu_preflight(monkeypatch)
    _patch_successful_tool_preflight(monkeypatch)


def _patch_successful_workspace_sync(monkeypatch) -> None:
    def fake_sync_remote_workspace(
        *,
        config,
        host,
        remote_workdir,
        report_dir,
        metadata_dir,
    ):
        archive_path = metadata_dir / "workspace.tar.gz"
        stdout_path = metadata_dir / "workspace-sync-stdout.txt"
        stderr_path = metadata_dir / "workspace-sync-stderr.txt"
        archive_path.write_bytes(b"fake workspace archive")
        stdout_path.write_text("", encoding="utf-8")
        stderr_path.write_text("", encoding="utf-8")
        return remote.RemoteWorkspaceSyncResult(
            command=("ssh", host, "tar"),
            returncode=0,
            archive_path=remote._report_path(report_dir, archive_path),
            stdout_path=remote._report_path(report_dir, stdout_path),
            stderr_path=remote._report_path(report_dir, stderr_path),
        )

    monkeypatch.setattr(remote, "_sync_remote_workspace", fake_sync_remote_workspace)
def test_discover_default_dotenv_files_ignores_sibling_folders(tmp_path) -> None:
    workdir = tmp_path / "ovperf"
    workdir.mkdir()
    current_dotenv = workdir / ".env"
    current_dotenv.write_text("OMNI_USER=current\n", encoding="utf-8")

    sibling_dotenvs = []
    for sibling_name in (
        "digitaltwin-performance-skill",
        "digital-twin-performance-skills",
    ):
        sibling = tmp_path / sibling_name
        sibling.mkdir()
        dotenv = sibling / ".env"
        dotenv.write_text(f"OMNI_USER={sibling_name}\n", encoding="utf-8")
        sibling_dotenvs.append(dotenv)

    assert sibling_dotenvs
    assert remote.discover_default_dotenv_files(workdir) == (current_dotenv.resolve(),)


def test_run_remote_perf_tests_collects_report_and_rewrites_artifacts(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    report_dir = tmp_path / "results"
    commands = []

    def fake_run_ssh_command(command, *, timeout):
        assert timeout == remote.DEFAULT_SSH_TIMEOUT_SECONDS
        commands.append(tuple(command))
        return remote.RemoteCommandResult(
            command=tuple(command),
            returncode=0,
            duration=0.25,
            stdout="remote stdout\n",
            stderr="remote stderr\n",
        )

    def fake_collect_remote_report(
        *,
        config,
        host,
        remote_report_dir,
        report_dir,
        destination,
        metadata_dir,
    ):
        artifact_path = destination / "artifacts" / "test_node" / "sample.txt"
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.write_text("artifact", encoding="utf-8")
        (destination / "ovperf-report.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "exitstatus": 0,
                    "hardware_fingerprint": {"hash": "abc123"},
                    "summary": {"total": 1, "passed": 1, "failed": 0, "skipped": 0},
                    "tests": [
                        {
                            "nodeid": "tests/perf/test_sample.py::test_case",
                            "name": "test_case",
                            "outcome": "passed",
                            "duration": 0.1,
                            "phases": [],
                            "metrics": [],
                            "artifacts": [
                                {
                                    "name": "sample",
                                    "path": "artifacts/test_node/sample.txt",
                                    "source": "test",
                                }
                            ],
                        }
                    ],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        collect_stderr = metadata_dir / "collect-stderr.txt"
        archive = metadata_dir / "remote-report.tar.gz"
        collect_stderr.write_text("", encoding="utf-8")
        archive.write_bytes(b"fake archive")
        return remote.RemoteCollectResult(
            command=("ssh", host, "tar"),
            returncode=0,
            stderr_path=remote._report_path(report_dir, collect_stderr),
            archive_path=remote._report_path(report_dir, archive),
            excluded_files_path="remotes/user_host-a/_ovperf_archive_excluded_files.tsv",
            excluded_files_count=1,
            excluded_files=(
                {
                    "reason": "too_large",
                    "size_bytes": remote.REMOTE_REPORT_ARCHIVE_MAX_FILE_BYTES + 1,
                    "path": "./logs/profile.stderr.log",
                },
            ),
        )

    def fake_run_local_worker(*, config, worker, report_dir, pytest_args):
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir / "local" / worker.run_name / "ovperf-report.json",
            tests=_assigned_tests(),
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(
            "tests/perf/test_sample.py::test_local",
            "tests/perf/test_sample.py::test_case",
        ),
    )
    monkeypatch.setattr(remote, "_run_local_worker", fake_run_local_worker)
    _patch_successful_workspace_sync(monkeypatch)
    _patch_successful_preflight(monkeypatch)
    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)
    monkeypatch.setattr(remote, "_probe_remote_home", lambda config, host: None)
    monkeypatch.setattr(remote, "_collect_remote_report", fake_collect_remote_report)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("user@host-a",),
            report_dir=report_dir,
            gpu_enabled=False,
            run_id="run-1",
        ),
        ["tests/perf/test_sample.py", "-k", "case"],
    )

    default_remote_workdir = (
        f"{remote.DEFAULT_REMOTE_WORKDIR_PREFIX}-run-1-user_host-a"
    )
    assert exit_code == 0
    assert commands[0][0] == "ssh"
    assert commands[0][1] == "user@host-a"
    assert f"cd {default_remote_workdir}" in commands[0][2]
    assert "uv run --no-dev --group perf ovperf" in commands[0][2]
    assert "OVPERF_WORKER_HOST=user@host-a" in commands[0][2]
    assert "OVPERF_WORKER_RUN_NAME=user_host-a" in commands[0][2]
    assert "OVPERF_WORKER_TRANSPORT=ssh" in commands[0][2]
    assert "--report-dir /tmp/ovperf-remote-runs/run-1/user_host-a" in commands[0][2]
    assert "--no-history" in commands[0][2]
    assert "--measured-commit abc123def4567890" in commands[0][2]
    assert "--no-gpu" in commands[0][2]
    assert "-- -p ovperf_remote_assignment tests/perf/test_sample.py -k case" in commands[0][2]
    output = capsys.readouterr().out
    assert "== ovperf SSH distribution enabled: local worker + 1 SSH host(s) ==" in output
    assert "== ovperf SSH hosts: user@host-a ==" in output
    assert "== ovperf collected 2 pytest test(s) for SSH distribution ==" in output
    assert "== ovperf assigned local worker: localhost (local), 1 test(s) ==" in output
    assert '"event":"queued"' in output
    assert '"nodeid":"tests/perf/test_sample.py::test_local"' in output
    assert '"nodeid":"tests/perf/test_sample.py::test_case"' in output
    assert '"queue_position":1' in output
    assert (
        "== ovperf assigned SSH worker: user@host-a (user_host-a), 1 test(s) =="
        in output
    )
    assert (
        "== ovperf launching SSH worker in background: user@host-a (user_host-a) =="
        in output
    )
    assert "== ovperf preparing SSH worker: user@host-a (user_host-a) ==" in output
    assert (
        "== ovperf syncing workspace to SSH worker: user@host-a "
        f"(user_host-a) -> {default_remote_workdir} =="
        in output
    )
    assert "== ovperf workspace sync completed for SSH worker: user@host-a, exit 0 ==" in output
    assert "== ovperf running SSH preflight: user@host-a (user_host-a) ==" in output
    assert "== ovperf SSH preflight completed: user@host-a, exit 0 ==" in output
    assert "== ovperf no dotenv upload needed for SSH worker: user@host-a (user_host-a) ==" in output
    assert "== ovperf running SSH command: user@host-a ==" in output
    assert "== ovperf SSH command line: ssh user@host-a" in output
    assert "== ovperf collecting SSH report: user@host-a ==" in output

    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert aggregate["schema_version"] == 2
    assert aggregate["mode"] == "ssh"
    assert aggregate["commit_sha"] == "abc123def4567890"
    # The aggregate reports the worker's hardware (the machine that ran the
    # tests), not the orchestrator's collect_hardware_fingerprint().
    assert aggregate["hardware_fingerprint"] == {"hash": "local-hash"}
    assert aggregate["distribution"]["workers"] == [
        {"host": "localhost", "run_name": "local", "transport": "local", "assigned": 1},
        {"host": "user@host-a", "run_name": "user_host-a", "transport": "ssh", "assigned": 1},
    ]
    assert aggregate["summary"] == {"total": 2, "passed": 2, "failed": 0, "skipped": 0}
    assert aggregate["remote_summary"] == {"total": 2, "passed": 2, "failed": 0, "skipped": 0}
    run = next(run for run in aggregate["remote_runs"] if run["transport"] == "ssh")
    assert run["host"] == "user@host-a"
    assert run["run_name"] == "user_host-a"
    assert run["remote_workdir"] == default_remote_workdir
    assert run["report_path"] == "remotes/user_host-a/ovperf-report.json"
    assert run["workspace_sync_archive_path"] == "remotes/user_host-a/_ovperf_remote/workspace.tar.gz"
    assert run["preflight_script_path"] == "remotes/user_host-a/_ovperf_remote/remote-preflight.sh"
    assert run["preflight_stdout_path"] == "remotes/user_host-a/_ovperf_remote/preflight-stdout.txt"
    assert run["hardware_fingerprint"] == {"hash": "abc123"}
    assert (
        run["archive_excluded_files_path"]
        == "remotes/user_host-a/_ovperf_archive_excluded_files.tsv"
    )
    assert run["archive_excluded_files_count"] == 1
    assert run["archive_excluded_files"] == [
        {
            "reason": "too_large",
            "size_bytes": remote.REMOTE_REPORT_ARCHIVE_MAX_FILE_BYTES + 1,
            "path": "./logs/profile.stderr.log",
        }
    ]
    assert (report_dir / run["stdout_path"]).read_text(encoding="utf-8") == "remote stdout\n"
    [test] = [test for test in aggregate["tests"] if test["worker_transport"] == "ssh"]
    assert test["nodeid"] == "user_host-a::tests/perf/test_sample.py::test_case"
    assert test["remote_host"] == "user@host-a"
    assert test["artifacts"][0]["path"] == "remotes/user_host-a/artifacts/test_node/sample.txt"
    assert (report_dir / test["artifacts"][0]["path"]).read_text(encoding="utf-8") == "artifact"


def test_run_remote_host_isolates_explicit_workdir_and_temp_cache_env(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    observed: dict[str, tuple[str, ...]] = {}

    def fake_run_ssh_command(command, *, timeout, input_text=None):
        observed["command"] = tuple(command)
        return remote.RemoteCommandResult(
            command=tuple(command),
            returncode=0,
            duration=0.25,
            stdout="remote stdout\n",
            stderr="",
        )

    def fake_collect_remote_report(
        *,
        config,
        host,
        remote_report_dir,
        report_dir,
        destination,
        metadata_dir,
    ):
        (destination / "ovperf-report.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "exitstatus": 0,
                    "summary": {"total": 0, "passed": 0, "failed": 0, "skipped": 0},
                    "tests": [],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return remote.RemoteCollectResult(
            command=("ssh", host, "tar"),
            returncode=0,
            stderr_path=None,
            archive_path=None,
        )

    _patch_successful_workspace_sync(monkeypatch)
    _patch_successful_tool_preflight(monkeypatch)
    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)
    monkeypatch.setattr(remote, "_collect_remote_report", fake_collect_remote_report)

    result = remote._run_remote_host(
        config=remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            remote_workdir="/repo",
            gpu_enabled=False,
            run_id="run-1",
        ),
        host="host-a",
        run_name="host-a",
        artifact_run_name="host-a-2",
        isolate_remote_workdir=True,
        run_id="run-1",
        report_dir=report_dir,
        pytest_args=("tests/perf/test_prompt.py::test_prompt[2]",),
    )

    assert result["outcome"] == "passed"
    assert result["local_report_dir"] == "remotes/host-a-2"
    assert result["remote_workdir"] == "/repo/host-a-2"
    assert result["remote_report_dir"] == "/tmp/ovperf-remote-runs/run-1/host-a-2"
    assert result["remote_temp_dir"] == "/tmp/ovperf-remote-runs/run-1/host-a-2/tmp"
    assert (
        result["remote_uv_cache_dir"]
        == "/tmp/ovperf-remote-runs/run-1/host-a-2/uv-cache"
    )
    command_metadata = json.loads(
        (report_dir / result["command_path"]).read_text(encoding="utf-8")
    )
    assert command_metadata["remote_workdir"] == result["remote_workdir"]
    assert command_metadata["remote_temp_dir"] == result["remote_temp_dir"]
    assert command_metadata["remote_uv_cache_dir"] == result["remote_uv_cache_dir"]
    remote_script = observed["command"][-1]
    assert "cd /repo/host-a-2" in remote_script
    assert (
        "mkdir -p /tmp/ovperf-remote-runs/run-1/host-a-2/tmp "
        "/tmp/ovperf-remote-runs/run-1/host-a-2/uv-cache"
    ) in remote_script
    assert (
        "export TMPDIR=/tmp/ovperf-remote-runs/run-1/host-a-2/tmp "
        "TEMP=/tmp/ovperf-remote-runs/run-1/host-a-2/tmp "
        "TMP=/tmp/ovperf-remote-runs/run-1/host-a-2/tmp "
        "UV_CACHE_DIR=/tmp/ovperf-remote-runs/run-1/host-a-2/uv-cache"
    ) in remote_script
    assert (
        'scene_optimizer_runtime_cache="${OVPERF_SCENE_OPTIMIZER_RUNTIME_CACHE_DIR:-'
        '$HOME/.cache/ovperf/scene-optimizer-runtime}"'
    ) in remote_script
    assert (
        'export OVPERF_SCENE_OPTIMIZER_RUNTIME_CACHE_DIR="$scene_optimizer_runtime_cache"'
    ) in remote_script


def test_remote_scene_optimizer_cache_is_stable_while_mutable_caches_are_unique() -> None:
    first = remote._remote_temp_environment_command("/runs/assignment-1")
    second = remote._remote_temp_environment_command("/runs/assignment-2")

    assert "/runs/assignment-1/tmp" in first
    assert "/runs/assignment-2/tmp" in second
    assert "/runs/assignment-1/uv-cache" in first
    assert "/runs/assignment-2/uv-cache" in second
    shared = (
        '${OVPERF_SCENE_OPTIMIZER_RUNTIME_CACHE_DIR:-'
        '$HOME/.cache/ovperf/scene-optimizer-runtime}'
    )
    assert shared in first
    assert shared in second


def test_run_remote_host_records_successful_gpu_preflight_metadata(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    commands = []

    def fake_run_ssh_command(command, *, timeout, input_text=None):
        commands.append(tuple(command))
        return remote.RemoteCommandResult(
            command=tuple(command),
            returncode=0,
            duration=0.25,
            stdout="remote stdout\n",
            stderr="",
        )

    def fake_collect_remote_report(
        *,
        config,
        host,
        remote_report_dir,
        report_dir,
        destination,
        metadata_dir,
    ):
        (destination / "ovperf-report.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "exitstatus": 0,
                    "hardware_fingerprint": {"hash": "abc123"},
                    "summary": {"total": 1, "passed": 1, "failed": 0, "skipped": 0},
                    "tests": [
                        {
                            "nodeid": "tests/perf/test_sample.py::test_case",
                            "name": "test_case",
                            "outcome": "passed",
                            "duration": 0.1,
                            "phases": [],
                            "metrics": [],
                            "artifacts": [],
                        }
                    ],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return remote.RemoteCollectResult(
            command=("ssh", host, "tar"),
            returncode=0,
            stderr_path=None,
            archive_path=None,
        )

    _patch_successful_workspace_sync(monkeypatch)
    _patch_successful_preflight(monkeypatch)
    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)
    monkeypatch.setattr(remote, "_probe_remote_home", lambda config, host: None)
    monkeypatch.setattr(remote, "_collect_remote_report", fake_collect_remote_report)

    result = remote._run_remote_host(
        config=remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            remote_workdir="/repo",
            run_id="run-1",
        ),
        host="host-a",
        run_name="host-a",
        run_id="run-1",
        report_dir=report_dir,
        pytest_args=("tests/perf/test_sample.py::test_case",),
    )

    assert result["outcome"] == "passed"
    assert commands == [tuple(result["ssh_command"])]
    assert "uv run --no-dev --group perf ovperf" in commands[0][-1]
    assert result["gpu_preflight_required"] is True
    assert result["gpu_preflight_returncode"] == 0
    assert result["gpu_preflight_failure_reason"] is None
    assert result["gpu_preflight_recovered_after_reboot"] is False
    assert result["gpu_preflight_attempts"] == [
        {
            "attempt": 1,
            "command": ["ssh", "host-a", "sh -s"],
            "returncode": 0,
            "duration": 0.25,
            "script_path": "remotes/host-a/_ovperf_remote/remote-gpu-preflight.sh",
            "stdout_path": "remotes/host-a/_ovperf_remote/gpu-preflight-stdout.txt",
            "stderr_path": "remotes/host-a/_ovperf_remote/gpu-preflight-stderr.txt",
            "failure_reason": None,
            "nvidia_smi_returncode": 0,
            "boot_id": "boot-1",
            "failure_kind": None,
            "reachable": True,
            "driver_diagnostics_path": None,
            "driver_diagnostics_truncated": False,
        }
    ]
    assert result["gpu_preflight_recovery_exhausted"] is False
    assert result["gpu_preflight_quarantine_eligible"] is False


def test_run_remote_host_reboots_after_gpu_preflight_failure_and_retries(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    observed: dict[str, object] = {"gpu_attempts": [], "waits": [], "commands": []}

    def fake_run_remote_gpu_preflight(
        *,
        config,
        host,
        report_dir,
        metadata_dir,
        attempt,
    ):
        observed["gpu_attempts"].append(attempt)
        if attempt == 1:
            return _gpu_preflight_result(
                host=host,
                report_dir=report_dir,
                metadata_dir=metadata_dir,
                attempt=attempt,
                returncode=21,
                failure_reason="nvidia-smi was not found",
            )
        return _gpu_preflight_result(
            host=host,
            report_dir=report_dir,
            metadata_dir=metadata_dir,
            attempt=attempt,
        )

    def fake_reboot_remote_host(*, config, host, report_dir, metadata_dir):
        stdout_path = metadata_dir / "gpu-preflight-reboot-stdout.txt"
        stderr_path = metadata_dir / "gpu-preflight-reboot-stderr.txt"
        stdout_path.write_text("", encoding="utf-8")
        stderr_path.write_text("Connection closed during reboot\n", encoding="utf-8")
        return remote.RemoteRebootResult(
            command=("ssh", host, "sudo reboot now"),
            returncode=255,
            duration=0.5,
            stdout_path=remote._report_path(report_dir, stdout_path),
            stderr_path=remote._report_path(report_dir, stderr_path),
        )

    def fake_run_ssh_command(command, *, timeout, input_text=None):
        observed["commands"].append(tuple(command))
        return remote.RemoteCommandResult(
            command=tuple(command),
            returncode=0,
            duration=0.25,
            stdout="remote stdout\n",
            stderr="",
        )

    def fake_collect_remote_report(
        *,
        config,
        host,
        remote_report_dir,
        report_dir,
        destination,
        metadata_dir,
    ):
        (destination / "ovperf-report.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "exitstatus": 0,
                    "summary": {"total": 0, "passed": 0, "failed": 0, "skipped": 0},
                    "tests": [],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return remote.RemoteCollectResult(
            command=("ssh", host, "tar"),
            returncode=0,
            stderr_path=None,
            archive_path=None,
        )

    monkeypatch.setattr(
        remote,
        "_run_remote_gpu_preflight",
        fake_run_remote_gpu_preflight,
    )
    monkeypatch.setattr(remote, "_reboot_remote_host", fake_reboot_remote_host)
    _patch_successful_workspace_sync(monkeypatch)
    _patch_successful_tool_preflight(monkeypatch)
    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)
    monkeypatch.setattr(remote, "_probe_remote_home", lambda config, host: None)
    monkeypatch.setattr(remote, "_collect_remote_report", fake_collect_remote_report)

    result = remote._run_remote_host(
        config=remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            remote_workdir="/repo",
            run_id="run-1",
            gpu_preflight_reboot=True,
        ),
        host="host-a",
        run_name="host-a",
        run_id="run-1",
        report_dir=report_dir,
        pytest_args=("tests/perf/test_sample.py::test_case",),
    )

    assert result["outcome"] == "passed"
    assert observed["gpu_attempts"] == [1, 2]
    assert observed["waits"] == []
    assert len(observed["commands"]) == 1
    assert result["gpu_preflight_recovered_after_reboot"] is True
    assert result["gpu_preflight_reboot_command"] == [
        "ssh",
        "host-a",
        "sudo reboot now",
    ]
    assert result["gpu_preflight_reboot_returncode"] == 255
    assert result["gpu_preflight_reboot_wait_seconds"] == 0.0
    assert result["gpu_preflight_reboot_proof"] == "boot_id_changed"
    assert result["gpu_preflight_recovery_exhausted"] is False
    assert result["gpu_preflight_quarantine_eligible"] is False
    assert [attempt["returncode"] for attempt in result["gpu_preflight_attempts"]] == [
        21,
        0,
    ]


def test_run_remote_perf_tests_fails_when_gpu_preflight_retry_fails(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    observed_waits = []
    observed_reboot_commands = []
    clock = _FakeClock()
    monkeypatch.setenv(remote.REMOTE_TMP_CLEANUP_ENV, "0")

    def fake_run_remote_gpu_preflight(
        *,
        config,
        host,
        report_dir,
        metadata_dir,
        attempt,
    ):
        return _gpu_preflight_result(
            host=host,
            report_dir=report_dir,
            metadata_dir=metadata_dir,
            attempt=attempt,
            returncode=21 if attempt == 1 else 24,
            failure_reason=(
                "nvidia-smi was not found"
                if attempt == 1
                else "nvidia-smi returned no GPU rows with driver information"
            ),
        )

    def fake_run_ssh_command(command, *, timeout, input_text=None):
        observed_reboot_commands.append(
            {
                "command": tuple(command),
                "timeout": timeout,
                "input_text": input_text,
            }
        )
        return remote.RemoteCommandResult(
            command=tuple(command),
            returncode=127,
            duration=0.1,
            stdout="",
            stderr="FileNotFoundError: ssh missing\n",
        )

    def fail_if_worker_continues(*args, **kwargs):
        raise AssertionError("worker should stop after exhausted GPU recovery")

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result("tests/perf/test_sample.py::test_case"),
    )
    monkeypatch.setattr(
        remote,
        "_run_remote_gpu_preflight",
        fake_run_remote_gpu_preflight,
    )
    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)
    monkeypatch.setattr(remote, "_probe_remote_home", lambda config, host: None)
    monkeypatch.setattr(remote, "time", types.SimpleNamespace(
        monotonic=clock.monotonic, sleep=clock.sleep,
        time=time.time, perf_counter=time.perf_counter,
    ))
    monkeypatch.setattr(remote, "_sync_remote_workspace", fail_if_worker_continues)
    monkeypatch.setattr(
        remote,
        "_probe_remote_hardware_fingerprint",
        fail_if_worker_continues,
    )

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            include_localhost=False,
            run_id="run-1",
            ssh_command="ssh -F /tmp/ssh_config",
            ssh_options=("-oBatchMode=yes",),
            ssh_collect_timeout_seconds=0.25,
            gpu_preflight_reboot=True,
        ),
        ["tests/perf/test_sample.py"],
    )

    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert exit_code == 1
    assert observed_reboot_commands == [
        {
            "command": (
                "ssh",
                "-F",
                "/tmp/ssh_config",
                "-oBatchMode=yes",
                "host-a",
                "sudo reboot now",
            ),
            "timeout": 0.25,
            "input_text": None,
        }
    ]
    observed_waits.extend(clock.sleeps)
    assert observed_waits == [0.25]
    assert aggregate["summary"] == {"total": 0, "passed": 0, "failed": 0, "skipped": 0}
    assert aggregate["remote_summary"] == {"total": 1, "passed": 0, "failed": 1, "skipped": 0}
    [run] = aggregate["remote_runs"]
    assert run["outcome"] == "failed"
    assert run["report_path"] is None
    assert run["remote_commands"] == []
    assert run["errors"] == [
        "remote GPU preflight failed after reboot: "
        "nvidia-smi returned no GPU rows with driver information"
    ]
    assert run["gpu_preflight_recovered_after_reboot"] is False
    assert run["gpu_preflight_reboot_command"] == [
        "ssh",
        "-F",
        "/tmp/ssh_config",
        "-oBatchMode=yes",
        "host-a",
        "sudo reboot now",
    ]
    assert run["gpu_preflight_reboot_returncode"] == 127
    assert run["gpu_preflight_reboot_duration"] == 0.1
    assert run["gpu_preflight_reboot_wait_seconds"] == 0.25
    assert run["gpu_preflight_recovery_exhausted"] is True
    assert run["gpu_preflight_quarantine_eligible"] is False
    assert run["gpu_preflight_reboot_stdout_path"] == (
        "remotes/host-a/_ovperf_remote/gpu-preflight-reboot-stdout.txt"
    )
    assert run["gpu_preflight_reboot_stderr_path"] == (
        "remotes/host-a/_ovperf_remote/gpu-preflight-reboot-stderr.txt"
    )
    assert (report_dir / run["gpu_preflight_reboot_stdout_path"]).read_text(
        encoding="utf-8"
    ) == ""
    assert (report_dir / run["gpu_preflight_reboot_stderr_path"]).read_text(
        encoding="utf-8"
    ) == "FileNotFoundError: ssh missing\n"
    assert [attempt["returncode"] for attempt in run["gpu_preflight_attempts"]] == [
        21,
        24,
    ]


def test_run_remote_perf_tests_skips_gpu_preflight_when_gpu_disabled(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"

    def fake_run_remote_gpu_preflight(**kwargs):
        raise AssertionError("GPU preflight should be skipped when --no-gpu is used")

    def fake_run_ssh_command(command, *, timeout, input_text=None):
        return remote.RemoteCommandResult(
            command=tuple(command),
            returncode=0,
            duration=0.25,
            stdout="",
            stderr="",
        )

    def fake_collect_remote_report(
        *,
        config,
        host,
        remote_report_dir,
        report_dir,
        destination,
        metadata_dir,
    ):
        (destination / "ovperf-report.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "exitstatus": 0,
                    "summary": {"total": 0, "passed": 0, "failed": 0, "skipped": 0},
                    "tests": _assigned_tests(),
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return remote.RemoteCollectResult(
            command=("ssh", host, "tar"),
            returncode=0,
            stderr_path=None,
            archive_path=None,
        )

    def fake_run_local_worker(*, config, worker, report_dir, pytest_args):
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir / "local" / worker.run_name / "ovperf-report.json",
            tests=_assigned_tests(),
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(
            "tests/perf/test_sample.py::test_local",
            "tests/perf/test_sample.py::test_remote",
        ),
    )
    monkeypatch.setattr(remote, "_run_remote_gpu_preflight", fake_run_remote_gpu_preflight)
    monkeypatch.setattr(remote, "_run_local_worker", fake_run_local_worker)
    _patch_successful_workspace_sync(monkeypatch)
    _patch_successful_tool_preflight(monkeypatch)
    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)
    monkeypatch.setattr(remote, "_collect_remote_report", fake_collect_remote_report)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            gpu_enabled=False,
            run_id="run-1",
        ),
        ["tests/perf/test_sample.py"],
    )

    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert exit_code == 0
    assert aggregate["remote_summary"] == {"total": 2, "passed": 2, "failed": 0, "skipped": 0}
    run = next(run for run in aggregate["remote_runs"] if run["transport"] == "ssh")
    assert "gpu_preflight_required" not in run
    assert next(run for run in aggregate["remote_runs"] if run["transport"] == "local")[
        "run_name"
    ] == "local"


def test_remote_gpu_preflight_script_rejects_empty_nvidia_smi_output(
    tmp_path,
) -> None:
    result = _run_gpu_preflight_script(
        tmp_path,
        "#!/bin/sh\nexit 0\n",
    )

    assert result.returncode == 23
    assert "nvidia-smi returned no GPU rows" in result.stderr


def test_remote_gpu_preflight_script_rejects_rows_missing_driver_information(
    tmp_path,
) -> None:
    result = _run_gpu_preflight_script(
        tmp_path,
        "#!/bin/sh\nprintf '0, NVIDIA Test GPU,   \\n'\n",
    )

    assert result.returncode == 24
    assert "no GPU rows with driver information" in result.stderr


def test_remote_gpu_preflight_script_preserves_native_exit_status_and_boot_id(
    tmp_path,
) -> None:
    result = _run_gpu_preflight_script(
        tmp_path,
        "#!/bin/sh\necho 'Unable to communicate with the NVIDIA driver' >&2\nexit 9\n",
    )

    assert result.returncode == 22
    assert "OVPERF_GPU_PREFLIGHT_REACHABLE=1" in result.stdout
    assert "OVPERF_GPU_PREFLIGHT_BOOT_ID=" in result.stdout
    assert "OVPERF_GPU_PREFLIGHT_NVIDIA_SMI_STATUS=9" in result.stdout
    assert "nvidia-smi exited with status 9" in result.stderr


def test_run_remote_gpu_preflight_preserves_native_failure_and_bounds_diagnostics(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    metadata_dir = report_dir / "remotes" / "host-a" / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)
    calls = []

    def fake_run_ssh_command(command, *, timeout, input_text=None):
        calls.append((tuple(command), timeout, input_text))
        if len(calls) == 1:
            return _ssh_result(
                22,
                (
                    "OVPERF_GPU_PREFLIGHT_REACHABLE=1\n"
                    "OVPERF_GPU_PREFLIGHT_BOOT_ID=boot-old\n"
                    "OVPERF_GPU_PREFLIGHT_NVIDIA_SMI_STATUS=9\n"
                ),
                "Unable to communicate with the NVIDIA driver\n",
                duration=0.25,
            )
        return _ssh_result(stdout="é" * 20_000, duration=0.5)

    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)
    result = remote._run_remote_gpu_preflight(
        config=remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            ssh_command="ssh -F /tmp/ssh-config",
            ssh_options=("-oBatchMode=yes",),
            ssh_collect_timeout_seconds=45.0,
        ),
        host="host-a",
        report_dir=report_dir,
        metadata_dir=metadata_dir,
        attempt=1,
    )

    assert result.returncode == 22
    assert result.failure_reason == "nvidia-smi exited with a non-zero status"
    assert result.failure_kind == "native_failure"
    assert result.reachable is True
    assert result.nvidia_smi_returncode == 9
    assert result.boot_id == "boot-old"
    assert result.duration == 0.75
    assert result.driver_diagnostics_truncated is True
    assert result.driver_diagnostics_path == (
        "remotes/host-a/_ovperf_remote/gpu-preflight-driver-diagnostics.txt"
    )
    diagnostic = report_dir / result.driver_diagnostics_path
    diagnostic_bytes = diagnostic.read_bytes()
    assert len(diagnostic_bytes) <= 32_000
    assert diagnostic_bytes.endswith(b"\n...[truncated by ovperf]\n")
    diagnostic_bytes.decode("utf-8")
    assert calls[0][0] == (
        "ssh",
        "-F",
        "/tmp/ssh-config",
        "-oBatchMode=yes",
        "host-a",
        "sh -s",
    )
    assert calls[1][0][:-1] == calls[0][0][:-1]


def test_run_remote_gpu_preflight_diagnostic_failure_preserves_original_error(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    metadata_dir = report_dir / "metadata"
    metadata_dir.mkdir(parents=True)
    results = iter(
        [
            _ssh_result(
                24,
                (
                    "OVPERF_GPU_PREFLIGHT_REACHABLE=1\n"
                    "OVPERF_GPU_PREFLIGHT_BOOT_ID=boot-old\n"
                    "OVPERF_GPU_PREFLIGHT_NVIDIA_SMI_STATUS=0\n"
                ),
                "nvidia-smi returned no GPU rows with driver information\n",
                duration=0.25,
            ),
            _ssh_result(
                1,
                "== NVIDIA kernel messages ==\nunavailable\n",
                "dmesg: read kernel buffer failed: Operation not permitted\n",
                duration=0.25,
            ),
        ]
    )
    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda command, *, timeout, input_text=None: next(results),
    )

    result = remote._run_remote_gpu_preflight(
        config=remote.RemoteRunConfig(hosts=("host-a",), report_dir=report_dir),
        host="host-a",
        report_dir=report_dir,
        metadata_dir=metadata_dir,
        attempt=1,
    )

    assert result.failure_reason == (
        "nvidia-smi returned no GPU rows with driver information"
    )
    diagnostic = (report_dir / result.driver_diagnostics_path).read_text(
        encoding="utf-8"
    )
    assert "unavailable" in diagnostic
    assert "diagnostics command exited with 1" in diagnostic


def test_remote_gpu_diagnostics_script_marks_unavailable_sources(tmp_path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uname = bin_dir / "uname"
    uname.write_text("#!/bin/sh\nexit 127\n", encoding="utf-8")
    uname.chmod(0o755)
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir.as_posix()}:{env.get('PATH', '')}"
    result = subprocess.run(
        ["/bin/sh"],
        input=remote.REMOTE_GPU_DIAGNOSTICS_SCRIPT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        check=False,
    )

    assert result.returncode == 0
    assert "== kernel version ==" in result.stdout
    assert "== NVIDIA driver version ==" in result.stdout
    assert "== loaded NVIDIA modules ==" in result.stdout
    assert "== NVIDIA PCI driver bindings ==" in result.stdout
    assert "== NVIDIA kernel messages ==" in result.stdout
    assert "unavailable" in result.stdout


def test_remote_gpu_diagnostics_script_bounds_output_before_transport(tmp_path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uname = bin_dir / "uname"
    uname.write_text(
        "#!/bin/sh\nhead -c 40000 /dev/zero | tr '\\0' x\n",
        encoding="utf-8",
    )
    uname.chmod(0o755)
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir.as_posix()}:{env.get('PATH', '')}"

    result = subprocess.run(
        ["/bin/sh"],
        input=remote.REMOTE_GPU_DIAGNOSTICS_SCRIPT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        check=False,
    )

    output = result.stdout.encode("utf-8")
    assert result.returncode == 0
    assert len(output) <= remote.REMOTE_GPU_DIAGNOSTIC_MAX_BYTES
    assert output.endswith(remote.REMOTE_GPU_DIAGNOSTIC_TRUNCATION_MARKER.encode())
    bounded, truncated = remote._bounded_gpu_diagnostics(result.stdout)
    assert bounded == result.stdout
    assert truncated is True


def test_remote_gpu_diagnostics_script_marks_removed_unicode_as_truncated(
    tmp_path,
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uname = bin_dir / "uname"
    uname.write_text("#!/bin/sh\nprintf 'caf\\303\\251\\n'\n", encoding="utf-8")
    uname.chmod(0o755)
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir.as_posix()}:{env.get('PATH', '')}"

    result = subprocess.run(
        ["/bin/sh"],
        input=remote.REMOTE_GPU_DIAGNOSTICS_SCRIPT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        check=False,
    )

    assert result.returncode == 0
    marker = remote.REMOTE_GPU_DIAGNOSTIC_TRUNCATION_MARKER
    assert result.stdout.isascii()
    assert "café" not in result.stdout
    assert result.stdout.endswith(marker)
    raw_bytes = len(result.stdout.removesuffix(marker).encode("utf-8")) + len(
        "é".encode("utf-8")
    )
    assert raw_bytes < remote.REMOTE_GPU_DIAGNOSTIC_MAX_BYTES
    bounded, truncated = remote._bounded_gpu_diagnostics(result.stdout)
    assert bounded == result.stdout
    assert truncated is True


@pytest.mark.parametrize(
    ("returncode", "stdout", "stderr", "reachable", "reason"),
    [
        (255, "", "Connection refused\n", False, "Connection refused"),
        (0, "", "", False, "reachability"),
        (
            255,
            "OVPERF_GPU_PREFLIGHT_REACHABLE=1\n",
            "Connection reset by peer\n",
            True,
            "Connection reset",
        ),
    ],
    ids=("refused", "zero-exit-no-marker", "post-marker-disconnect"),
)
def test_remote_gpu_preflight_transport_reachability_markers(
    tmp_path,
    monkeypatch,
    returncode,
    stdout,
    stderr,
    reachable,
    reason,
) -> None:
    report_dir = tmp_path / "results"
    metadata_dir = report_dir / "metadata"
    metadata_dir.mkdir(parents=True)
    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda command, *, timeout, input_text=None: _ssh_result(
            returncode, stdout, stderr, duration=0.25
        ),
    )

    result = remote._run_remote_gpu_preflight(
        config=remote.RemoteRunConfig(hosts=("host-a",), report_dir=report_dir),
        host="host-a",
        report_dir=report_dir,
        metadata_dir=metadata_dir,
        attempt=2,
    )

    assert result.reachable is reachable
    assert result.failure_kind == "transport"
    assert result.nvidia_smi_returncode is None
    assert result.boot_id is None
    assert reason in result.failure_reason


def test_reachable_noncanonical_probe_failure_does_not_prove_disconnect(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "parsed"
    metadata_dir = report_dir / "metadata"
    metadata_dir.mkdir(parents=True)
    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda command, *, timeout, input_text=None: _ssh_result(
            1,
            "OVPERF_GPU_PREFLIGHT_REACHABLE=1\n",
            "remote probe failed\n",
        ),
    )
    probe = remote._run_remote_gpu_preflight(
        config=remote.RemoteRunConfig(hosts=("host-a",), report_dir=report_dir),
        host="host-a",
        report_dir=report_dir,
        metadata_dir=metadata_dir,
        attempt=2,
    )

    assert probe.failure_kind == "probe_failure"
    assert "GPU preflight probe" in probe.failure_reason
    assert remote._gpu_preflight_quarantine_eligible(probe) is False
    setup, _, _, _ = _run_gpu_recovery_sequence(
        tmp_path,
        monkeypatch,
        [
            _gpu_failure(21, "nvidia-smi was not found", None),
            {
                "returncode": probe.returncode,
                "failure_reason": probe.failure_reason,
                "reachable": probe.reachable,
                "boot_id": probe.boot_id,
            },
            {"boot_id": None},
        ],
        deadline=16.0,
    )

    assert setup.recovery_exhausted is True
    assert setup.reboot_proof is None


def _run_gpu_preflight_script(
    tmp_path: Path,
    nvidia_smi_script: str,
) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    nvidia_smi = bin_dir / "nvidia-smi"
    nvidia_smi.write_text(nvidia_smi_script, encoding="utf-8")
    nvidia_smi.chmod(0o755)
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir.as_posix()}:{env.get('PATH', '')}"
    return subprocess.run(
        ["sh"],
        input=remote.REMOTE_GPU_PREFLIGHT_SCRIPT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        check=False,
    )


def test_run_remote_perf_tests_stops_when_collection_fails(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: remote.PytestCollectionResult(
            tests=(
                remote.CollectedPytestTest(
                    nodeid="tests/perf/test_sample.py::test_case",
                ),
            ),
            exitstatus=2,
            stdout="collection stdout\n",
            stderr="collection failed\n",
        ),
    )

    def fail_if_worker_starts(**kwargs):
        raise AssertionError("workers should not start after collection failure")

    monkeypatch.setattr(remote, "_run_local_worker", fail_if_worker_starts)
    monkeypatch.setattr(remote, "_run_remote_host", fail_if_worker_starts)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            run_id="run-1",
        ),
        ["tests/perf/test_sample.py"],
    )

    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert exit_code == 1
    assert aggregate["schema_version"] == 2
    assert aggregate["distribution"]["workers"] == [
        {"host": "localhost", "run_name": "local", "transport": "local", "assigned": 0},
        {"host": "host-a", "run_name": "host-a", "transport": "ssh", "assigned": 0},
    ]
    assert aggregate["summary"] == {"total": 0, "passed": 0, "failed": 0, "skipped": 0}
    assert aggregate["remote_summary"] == {"total": 1, "passed": 0, "failed": 1, "skipped": 0}
    assert aggregate["remote_runs"][0]["run_name"] == "collection"
    assert aggregate["remote_runs"][0]["errors"] == ["pytest collection exited with 2"]
    assert (report_dir / aggregate["remote_runs"][0]["stdout_path"]).read_text(
        encoding="utf-8"
    ) == "collection stdout\n"
    assert (report_dir / aggregate["remote_runs"][0]["stderr_path"]).read_text(
        encoding="utf-8"
    ) == "collection failed\n"


def test_run_remote_perf_tests_writes_schema_v2_metadata_and_history(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    history_dir = tmp_path / "history"

    def fake_run_local_worker(*, config, worker, report_dir, pytest_args):
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir / "local" / worker.run_name / "ovperf-report.json",
            tests=[
                {
                    "nodeid": "tests/perf/test_sample.py::test_case",
                    "name": "test_case",
                    "outcome": "passed",
                    "duration": 0.1,
                    "phases": [],
                    "metrics": [],
                    "artifacts": [],
                }
            ],
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result("tests/perf/test_sample.py::test_case"),
    )
    monkeypatch.setattr(remote, "_run_local_worker", fake_run_local_worker)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=(),
            report_dir=report_dir,
            measured_repo="git@example.com:measured.git",
            measured_commit="deadbeef1234567890",
            history_dir=history_dir,
            run_id="run-1",
        ),
        ["tests/perf/test_sample.py"],
    )

    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert exit_code == 0
    assert aggregate["schema_version"] == 2
    assert aggregate["commit_sha"] == "deadbeef1234567890"
    assert aggregate["measured_git"]["repository"] == "git@example.com:measured.git"
    assert aggregate["measured_git"]["commit_sha"] == "deadbeef1234567890"
    # The aggregate reports the worker's hardware (the machine that ran the
    # tests), not the orchestrator's collect_hardware_fingerprint().
    assert aggregate["hardware_fingerprint"] == {"hash": "local-hash"}
    assert aggregate["measured_repositories"] == [aggregate["measured_git"]]
    history_path = remote.Path(aggregate["history_path"])
    assert history_path.parent == history_dir.resolve()
    assert history_path.name.endswith("deadbeef1234.json")
    assert json.loads(history_path.read_text(encoding="utf-8")) == aggregate
    [test] = aggregate["tests"]
    assert test["commit_sha"] == "deadbeef1234567890"
    assert test["measured_git"] == aggregate["measured_git"]


def test_run_remote_perf_tests_appends_delmia_aggregate_metrics(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    worker = remote.WorkerRun(
        host="localhost",
        run_name="local",
        transport="local",
    )
    source_tests = [
        _delmia_worker_test(scale, total)
        for scale, total in zip(
            _DELMIA_SCALES,
            _DELMIA_PARITY_TOTALS,
            strict=True,
        )
    ]
    worker_result = _passed_worker_result(
        worker=worker,
        report_dir=report_dir,
        report_path=report_dir / "local" / "local" / "ovperf-report.json",
        tests=source_tests,
    )
    original_worker_tests = copy.deepcopy(worker_result["remote_report"]["tests"])
    nodeids = tuple(_DELMIA_NODEIDS[scale] for scale in _DELMIA_SCALES)

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(*nodeids),
    )
    monkeypatch.setattr(
        remote,
        "_run_worker_jobs",
        lambda *args, **kwargs: ([worker_result], {"local": nodeids}),
    )

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(hosts=(), report_dir=report_dir, run_id="run-1"),
        ["tests/perf/ovlibs/ovphysx/test_delmia.py"],
    )

    aggregate = json.loads((report_dir / "ovperf-report.json").read_text())
    rows = {test["remote_nodeid"]: test for test in aggregate["tests"]}
    exponent_metrics = {
        nodeid: [
            metric
            for metric in test["metrics"]
            if metric["name"] == _DELMIA_SCALING_EXPONENT
        ]
        for nodeid, test in rows.items()
    }
    assert exit_code == 0
    assert aggregate["summary"] == {
        "total": 8,
        "passed": 8,
        "failed": 0,
        "skipped": 0,
    }
    for scale in _DELMIA_SCALES:
        if scale != "n4096":
            assert exponent_metrics[_DELMIA_NODEIDS[scale]] == []
    [exponent] = exponent_metrics[_DELMIA_NODEIDS["n4096"]]
    assert exponent == {
        "name": _DELMIA_SCALING_EXPONENT,
        "value": pytest.approx(1.5196443855678168),
        "source": "ovperf",
        "description": _DELMIA_SCALING_DESCRIPTION,
    }
    assert "unit" not in exponent

    for scale, expected in _DELMIA_EXPECTED_RATIOS.items():
        [ratio] = [
            metric
            for metric in rows[_DELMIA_NODEIDS[scale]]["metrics"]
            if metric["name"] == _DELMIA_PARITY_RATIO
        ]
        assert ratio == {
            "name": _DELMIA_PARITY_RATIO,
            "value": pytest.approx(expected),
            "source": "ovperf",
            "description": _DELMIA_PARITY_RATIO_DESCRIPTION,
        }
        assert "unit" not in ratio

    for scale in _DELMIA_SCALES:
        if scale == "n4096":
            continue
        assert all(
            metric["name"] != _DELMIA_PARITY_FACTOR
            for metric in rows[_DELMIA_NODEIDS[scale]]["metrics"]
        )
    [factor] = [
        metric
        for metric in rows[_DELMIA_NODEIDS["n4096"]]["metrics"]
        if metric["name"] == _DELMIA_PARITY_FACTOR
    ]
    assert factor == {
        "name": _DELMIA_PARITY_FACTOR,
        "value": pytest.approx(11.313708498984761),
        "source": "ovperf",
        "description": _DELMIA_PARITY_FACTOR_DESCRIPTION,
    }
    assert "unit" not in factor
    assert worker_result["remote_report"]["tests"] == original_worker_tests


def test_run_remote_perf_tests_appends_delmia_ompe_104737_scaling_metrics(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    worker = remote.WorkerRun(
        host="localhost",
        run_name="local",
        transport="local",
    )
    source_tests = [
        _delmia_insertion_worker_test(scale, duration)
        for scale, duration in zip(
            _DELMIA_INSERTION_NODEIDS,
            (2.0, 40.0, 112.5),
            strict=True,
        )
    ]
    worker_result = _passed_worker_result(
        worker=worker,
        report_dir=report_dir,
        report_path=report_dir / "local" / "local" / "ovperf-report.json",
        tests=source_tests,
    )
    original_worker_tests = copy.deepcopy(worker_result["remote_report"]["tests"])
    nodeids = tuple(_DELMIA_INSERTION_NODEIDS.values())

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(*nodeids),
    )
    monkeypatch.setattr(
        remote,
        "_run_worker_jobs",
        lambda *args, **kwargs: ([worker_result], {"local": nodeids}),
    )

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(hosts=(), report_dir=report_dir, run_id="run-1"),
        [
            "tests/perf/ovlibs/ovphysx/test_delmia.py::"
            "test_ovphysx_delmia_ompe_104737_dynamic_insertion"
        ],
    )

    aggregate = json.loads((report_dir / "ovperf-report.json").read_text())
    rows = {test["remote_nodeid"]: test for test in aggregate["tests"]}
    assert exit_code == 0
    assert aggregate["summary"] == {
        "total": 3,
        "passed": 3,
        "failed": 0,
        "skipped": 0,
    }
    for source_test in source_tests:
        row = rows[source_test["nodeid"]]
        assert row["metrics"][: len(source_test["metrics"])] == source_test["metrics"]
    for scale in ("c64", "c1280"):
        assert all(
            metric["name"] not in _DELMIA_INSERTION_DERIVED_METRICS
            for metric in rows[_DELMIA_INSERTION_NODEIDS[scale]]["metrics"]
        )
    derived = rows[_DELMIA_INSERTION_NODEIDS["c3600"]]["metrics"][-3:]
    assert derived == [
        {
            "name": _DELMIA_INSERTION_RATIO_1280_64,
            "value": pytest.approx(20.0),
            "source": "ovperf",
            "description": _DELMIA_INSERTION_RATIO_1280_64_DESCRIPTION,
        },
        {
            "name": _DELMIA_INSERTION_RATIO_3600_1280,
            "value": pytest.approx(2.8125),
            "source": "ovperf",
            "description": _DELMIA_INSERTION_RATIO_3600_1280_DESCRIPTION,
        },
        {
            "name": _DELMIA_INSERTION_EXPONENT,
            "value": pytest.approx(1.0),
            "source": "ovperf",
            "description": _DELMIA_INSERTION_EXPONENT_DESCRIPTION,
        },
    ]
    assert all("unit" not in metric for metric in derived)
    assert worker_result["remote_report"]["tests"] == original_worker_tests


@pytest.mark.parametrize("missing_gpu_scale", (False, True))
def test_delmia_insertion_scaling_keeps_cpu_and_gpu_groups_separate(
    missing_gpu_scale,
) -> None:
    cpu = _flattened_delmia_insertion_tests("shared-worker")
    gpu = _flattened_delmia_insertion_tests(
        "shared-worker", (1.0, 400.0, 3164.0625), gpu=True
    )
    if missing_gpu_scale:
        gpu.pop(1)
    flattened = cpu + gpu
    original = copy.deepcopy(flattened)

    remote._append_delmia_insertion_scaling_metrics(flattened)

    expected_cpu = (20.0, 2.8125, 1.0)
    expected_gpu = None if missing_gpu_scale else (400.0, 7.91015625, 2.0)
    for group, expected in ((cpu, expected_cpu), (gpu, expected_gpu)):
        for row in group:
            derived = {
                metric["name"]: metric["value"]
                for metric in row["metrics"]
                if metric["name"] in _DELMIA_INSERTION_DERIVED_METRICS
            }
            if expected is not None and row is group[-1]:
                assert derived == {
                    _DELMIA_INSERTION_RATIO_1280_64: pytest.approx(expected[0]),
                    _DELMIA_INSERTION_RATIO_3600_1280: pytest.approx(expected[1]),
                    _DELMIA_INSERTION_EXPONENT: pytest.approx(expected[2]),
                }
            else:
                assert derived == {}
    for row, original_row in zip(flattened, original, strict=True):
        assert row["metrics"][: len(original_row["metrics"])] == original_row["metrics"]


@pytest.mark.parametrize("missing_gpu_scale", (False, True))
def test_delmia_scaling_and_parity_keep_cpu_and_gpu_groups_separate(
    missing_gpu_scale,
) -> None:
    cpu = _flattened_delmia_tests(
        "shared-worker", (0.5, 1.0, 4.0, 16.0, 64.0, 128.0, 256.0, 512.0),
        scales=_DELMIA_SCALES,
    )
    gpu = _flattened_delmia_tests(
        "shared-worker", (0.25, 1.0, 16.0, 256.0, 4096.0, 8192.0, 16384.0, 32768.0),
        scales=_DELMIA_SCALES, gpu=True,
    )
    for row in gpu:
        for metric in row["metrics"]:
            if metric["name"] == _DELMIA_TENSOR_WRITE_MEAN:
                metric["value"] /= 2
    if missing_gpu_scale:
        gpu.pop(3)  # CPU n1024 must not complete the GPU scaling/parity group.
    flattened = cpu + gpu
    original = copy.deepcopy(flattened)

    remote._append_delmia_incremental_scaling_exponents(flattened)
    remote._append_delmia_tensor_parity_metrics(flattened)

    derived_names = {
        _DELMIA_SCALING_EXPONENT, _DELMIA_PARITY_RATIO, _DELMIA_PARITY_FACTOR
    }
    for group, expected_ratios, expected_exponent, expected_factor in (
        (cpu, (2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0), 1.0, 11.313708498984761),
        (gpu, (4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0), 2.0, 22.627416997969522),
    ):
        for row in group:
            scale = row["remote_nodeid"].rsplit("[", 1)[1][:-1]
            expected = {
                _DELMIA_PARITY_RATIO: pytest.approx(
                    expected_ratios[_DELMIA_SCALES.index(scale)]
                )
            }
            if scale == "n4096" and (group is cpu or not missing_gpu_scale):
                expected[_DELMIA_SCALING_EXPONENT] = pytest.approx(expected_exponent)
                expected[_DELMIA_PARITY_FACTOR] = pytest.approx(expected_factor)
            assert {
                metric["name"]: metric["value"]
                for metric in row["metrics"]
                if metric["name"] in derived_names
            } == expected
    for row, original_row in zip(flattened, original, strict=True):
        assert {
            **row,
            "metrics": [
                metric for metric in row["metrics"]
                if metric["name"] not in derived_names
            ],
        } == original_row


@pytest.mark.parametrize(
    "case",
    (
        "missing_variant",
        "duplicate_variant",
        "failed_variant",
        "cross_worker",
        "missing_metric",
        "duplicate_metric",
        "boolean_metric",
        "non_numeric_metric",
        "non_finite_metric",
        "zero_metric",
        "negative_metric",
        "overflow_ratio",
        "underflow_ratio",
    ),
)
def test_delmia_ompe_104737_scaling_metrics_isolate_invalid_worker_group(
    case,
    tmp_path,
) -> None:
    invalid = _flattened_delmia_insertion_tests("invalid")

    def row(scale: str) -> dict:
        return next(
            test
            for test in invalid
            if test["remote_nodeid"] == _DELMIA_INSERTION_NODEIDS[scale]
        )

    def duration_metric(scale: str) -> dict:
        return next(
            metric
            for metric in row(scale)["metrics"]
            if metric["name"] == _DELMIA_INSERTION_DURATION
        )

    if case == "missing_variant":
        invalid.remove(row("c1280"))
    elif case == "duplicate_variant":
        invalid.append(copy.deepcopy(row("c1280")))
    elif case == "failed_variant":
        row("c1280")["outcome"] = "failed"
        row("c1280")["errors"] = ["existing test error"]
    elif case == "cross_worker":
        row("c3600")["worker_run_name"] = "other-worker"
    elif case == "missing_metric":
        row("c1280")["metrics"].remove(duration_metric("c1280"))
    elif case == "duplicate_metric":
        row("c1280")["metrics"].append(copy.deepcopy(duration_metric("c1280")))
    elif case == "boolean_metric":
        duration_metric("c1280")["value"] = True
    elif case == "non_numeric_metric":
        duration_metric("c1280")["value"] = "40.0"
    elif case == "non_finite_metric":
        duration_metric("c1280")["value"] = float("nan")
    elif case == "zero_metric":
        duration_metric("c1280")["value"] = 0.0
    elif case == "negative_metric":
        duration_metric("c1280")["value"] = -1.0
    elif case == "overflow_ratio":
        duration_metric("c64")["value"] = 1e-308
        duration_metric("c1280")["value"] = 1e308
    elif case == "underflow_ratio":
        duration_metric("c64")["value"] = 1e308
        duration_metric("c1280")["value"] = 5e-324

    valid = _flattened_delmia_insertion_tests("valid")
    flattened = invalid + valid
    original = json.dumps(flattened, sort_keys=True)
    run_git = remote.GitMetadata(
        repository="git@example.com:ovperf.git",
        commit_sha="abc123def4567890",
        source="test",
    )
    remote_result = _passed_worker_result(
        worker=remote.WorkerRun(
            host="localhost",
            run_name="local",
            transport="local",
        ),
        report_dir=tmp_path,
        report_path=tmp_path / "worker-report.json",
    )
    if case == "failed_variant":
        remote_result["outcome"] = "failed"
        remote_result["exitstatus"] = 1
        remote_result["errors"] = ["existing worker error"]
    payload_kwargs = {
        "run_id": "run-1",
        "collection": _collection_result(
            *(test["remote_nodeid"] for test in flattened)
        ),
        "worker_runs": (),
        "assignments": {},
        "remote_results": (remote_result,),
        "run_git": run_git,
    }
    before = remote._aggregate_report_payload(
        **payload_kwargs,
        flattened_tests=copy.deepcopy(flattened),
    )

    remote._append_delmia_insertion_scaling_metrics(flattened)

    after = remote._aggregate_report_payload(
        **payload_kwargs,
        flattened_tests=flattened,
    )
    assert after["summary"] == before["summary"]
    assert after["remote_summary"] == before["remote_summary"]
    assert after["remote_runs"] == before["remote_runs"]
    assert after["exitstatus"] == before["exitstatus"]
    assert [test["outcome"] for test in after["tests"]] == [
        test["outcome"] for test in before["tests"]
    ]
    assert all(
        metric["name"] not in _DELMIA_INSERTION_DERIVED_METRICS
        for test in invalid
        for metric in test["metrics"]
    )
    valid_c3600 = next(
        test
        for test in valid
        if test["remote_nodeid"] == _DELMIA_INSERTION_NODEIDS["c3600"]
    )
    assert [metric["name"] for metric in valid_c3600["metrics"][-3:]] == list(
        _DELMIA_INSERTION_DERIVED_METRICS
    )
    preserved = copy.deepcopy(flattened)
    for test in preserved:
        test["metrics"] = [
            metric
            for metric in test["metrics"]
            if metric["name"] not in _DELMIA_INSERTION_DERIVED_METRICS
        ]
    assert json.dumps(preserved, sort_keys=True) == original


@pytest.mark.parametrize(
    "case",
    (
        "missing_variant",
        "duplicate_variant",
        "failed_variant",
        "cross_worker",
        "near_match_nodeid",
        "empty_worker",
        "missing_mean",
        "duplicate_mean",
        "boolean_mean",
        "non_numeric_mean",
        "non_finite_mean",
        "non_finite_cost",
        "non_positive_control_cost",
        "non_positive_tensor_cost",
        "non_finite_ratio",
        "zero_ratio",
        "invalid_n1",
        "new_missing_variant_n8192",
        "new_missing_variant_n16384",
        "new_missing_variant_n32768",
        "new_duplicate_variant_n8192",
        "new_duplicate_variant_n16384",
        "new_duplicate_variant_n32768",
        "new_failed_variant_n8192",
        "new_failed_variant_n16384",
        "new_failed_variant_n32768",
        "new_invalid_variant_n8192",
        "new_invalid_variant_n16384",
        "new_invalid_variant_n32768",
        "balanced_extreme_ratios",
    ),
)
def test_delmia_tensor_parity_metrics_handle_isolated_inputs(case, tmp_path) -> None:
    invalid = _flattened_delmia_parity_tests("invalid")

    def row(scale: str) -> dict:
        return next(
            test
            for test in invalid
            if test["remote_nodeid"] == _DELMIA_NODEIDS[scale]
        )

    def metric(test: dict, name: str) -> dict:
        return next(item for item in test["metrics"] if item["name"] == name)

    target_scale = (
        case.rsplit("_", 1)[-1]
        if case.startswith("new_")
        else "n1" if case == "invalid_n1" else "n256"
    )
    target = row(target_scale)
    if case in ("missing_variant",) or case.startswith("new_missing_variant_"):
        invalid.remove(target)
    elif case in ("duplicate_variant",) or case.startswith("new_duplicate_variant_"):
        invalid.append(copy.deepcopy(target))
    elif case in ("failed_variant",) or case.startswith("new_failed_variant_"):
        target["outcome"] = "failed"
        target["errors"] = ["existing test error"]
    elif case == "cross_worker":
        row("n4096")["worker_run_name"] = "other-worker"
    elif case == "near_match_nodeid":
        target["remote_nodeid"] += "-near-match"
    elif case == "empty_worker":
        for test in invalid:
            test["worker_run_name"] = ""
    elif case == "missing_mean":
        target["metrics"].remove(metric(target, _DELMIA_WRITE_MEAN))
    elif case == "duplicate_mean":
        target["metrics"].append(
            copy.deepcopy(metric(target, _DELMIA_WRITE_MEAN))
        )
    elif case == "boolean_mean":
        metric(target, _DELMIA_WRITE_MEAN)["value"] = True
    elif case == "non_numeric_mean":
        metric(target, _DELMIA_WRITE_MEAN)["value"] = "1.0"
    elif case == "non_finite_mean":
        metric(target, _DELMIA_WRITE_MEAN)["value"] = float("nan")
    elif case == "non_finite_cost":
        for name in (_DELMIA_WRITE_MEAN, _DELMIA_SEAL_MEAN, _DELMIA_DRAIN_MEAN):
            metric(target, name)["value"] = 1e308
    elif case == "non_positive_control_cost":
        metric(target, _DELMIA_WRITE_MEAN)["value"] = -(
            _DELMIA_PARITY_TOTALS[2] + 1.0
        )
    elif case == "non_positive_tensor_cost":
        metric(target, _DELMIA_TENSOR_WRITE_MEAN)["value"] = 0.0
    elif case == "non_finite_ratio":
        metric(target, _DELMIA_WRITE_MEAN)["value"] = 1e308
        metric(target, _DELMIA_SEAL_MEAN)["value"] = 0.0
        metric(target, _DELMIA_DRAIN_MEAN)["value"] = 0.0
        metric(target, _DELMIA_TENSOR_WRITE_MEAN)["value"] = 1e-308
    elif case == "zero_ratio":
        metric(target, _DELMIA_WRITE_MEAN)["value"] = 5e-324
        metric(target, _DELMIA_SEAL_MEAN)["value"] = 0.0
        metric(target, _DELMIA_DRAIN_MEAN)["value"] = 0.0
        metric(target, _DELMIA_TENSOR_WRITE_MEAN)["value"] = 1e308
    elif case == "invalid_n1":
        metric(target, _DELMIA_TENSOR_WRITE_MEAN)["value"] = 0.0
    elif case.startswith("new_invalid_variant_"):
        metric(target, _DELMIA_TENSOR_WRITE_MEAN)["value"] = 0.0
    elif case == "balanced_extreme_ratios":
        for scale, ratio in zip(
            ("n64", "n256", "n1024", "n4096"),
            (1e300, 1e300, 1e-300, 1e-300),
            strict=True,
        ):
            scale_row = row(scale)
            control_cost = sum(
                metric(scale_row, name)["value"]
                for name in (
                    _DELMIA_WRITE_MEAN,
                    _DELMIA_SEAL_MEAN,
                    _DELMIA_DRAIN_MEAN,
                )
            )
            metric(scale_row, _DELMIA_TENSOR_WRITE_MEAN)["value"] = (
                control_cost / ratio
            )

    valid = _flattened_delmia_parity_tests("valid")
    flattened = invalid + valid
    original = json.dumps(flattened, sort_keys=True)
    run_git = remote.GitMetadata(
        repository="git@example.com:ovperf.git",
        commit_sha="abc123def4567890",
        source="test",
    )
    remote_result = _passed_worker_result(
        worker=remote.WorkerRun(
            host="localhost",
            run_name="local",
            transport="local",
        ),
        report_dir=tmp_path,
        report_path=tmp_path / "worker-report.json",
    )
    if case == "failed_variant" or case.startswith("new_failed_variant_"):
        remote_result["outcome"] = "failed"
        remote_result["exitstatus"] = 1
        remote_result["errors"] = ["existing worker error"]
    payload_kwargs = {
        "run_id": "run-1",
        "collection": _collection_result(
            *(test["remote_nodeid"] for test in flattened)
        ),
        "worker_runs": (),
        "assignments": {},
        "remote_results": (remote_result,),
        "run_git": run_git,
    }
    before = remote._aggregate_report_payload(
        **payload_kwargs,
        flattened_tests=copy.deepcopy(flattened),
    )

    remote._append_delmia_tensor_parity_metrics(flattened)

    after = remote._aggregate_report_payload(
        **payload_kwargs,
        flattened_tests=flattened,
    )
    assert after["summary"] == before["summary"]
    assert after["remote_summary"] == before["remote_summary"]
    assert after["remote_runs"] == before["remote_runs"]
    assert after["exitstatus"] == before["exitstatus"]
    assert [test["outcome"] for test in after["tests"]] == [
        test["outcome"] for test in before["tests"]
    ]

    preserved = copy.deepcopy(flattened)
    for test in preserved:
        test["metrics"] = [
            item
            for item in test["metrics"]
            if item["name"] not in (_DELMIA_PARITY_RATIO, _DELMIA_PARITY_FACTOR)
        ]
    assert json.dumps(preserved, sort_keys=True) == original

    invalid_ratios = {
        test["remote_nodeid"]
        for test in invalid
        if any(item["name"] == _DELMIA_PARITY_RATIO for item in test["metrics"])
    }
    if case == "empty_worker":
        expected_invalid_ratios = set()
    elif case in ("cross_worker", "balanced_extreme_ratios"):
        expected_invalid_ratios = set(_DELMIA_NODEIDS.values())
    elif case == "invalid_n1":
        expected_invalid_ratios = {
            _DELMIA_NODEIDS[scale] for scale in _DELMIA_SCALES if scale != "n1"
        }
    elif case.startswith("new_"):
        expected_invalid_ratios = {
            _DELMIA_NODEIDS[scale]
            for scale in _DELMIA_SCALES
            if scale != target_scale
        }
    else:
        expected_invalid_ratios = {
            _DELMIA_NODEIDS[scale] for scale in _DELMIA_SCALES if scale != "n256"
        }
    assert invalid_ratios == expected_invalid_ratios
    assert sum(
        item["name"] == _DELMIA_PARITY_FACTOR
        for test in invalid
        for item in test["metrics"]
    ) == (
        1
        if case == "invalid_n1"
        or case.startswith("new_")
        or case == "balanced_extreme_ratios"
        else 0
    )
    factor_excluded_nodeids = {
        _DELMIA_NODEIDS[scale] for scale in ("n1", "n8192", "n16384", "n32768")
    }
    for test in invalid:
        if test["remote_nodeid"] not in factor_excluded_nodeids:
            continue
        assert all(
            item["name"] != _DELMIA_PARITY_FACTOR
            for item in test["metrics"]
        )
    if case.startswith("new_"):
        [factor] = [
            item
            for item in row("n4096")["metrics"]
            if item["name"] == _DELMIA_PARITY_FACTOR
        ]
        assert factor == {
            "name": _DELMIA_PARITY_FACTOR,
            "value": pytest.approx(11.313708498984761),
            "source": "ovperf",
            "description": _DELMIA_PARITY_FACTOR_DESCRIPTION,
        }
        remote._append_delmia_incremental_scaling_exponents(invalid)
        [exponent] = [
            item
            for item in row("n4096")["metrics"]
            if item["name"] == _DELMIA_SCALING_EXPONENT
        ]
        assert exponent == {
            "name": _DELMIA_SCALING_EXPONENT,
            "value": pytest.approx(1.5196443855678168),
            "source": "ovperf",
            "description": _DELMIA_SCALING_DESCRIPTION,
        }
    if case == "balanced_extreme_ratios":
        [factor] = [
            item
            for item in row("n4096")["metrics"]
            if item["name"] == _DELMIA_PARITY_FACTOR
        ]
        assert factor["value"] == pytest.approx(1.0)
    assert sum(
        item["name"] == _DELMIA_PARITY_RATIO
        for test in valid
        for item in test["metrics"]
    ) == len(_DELMIA_SCALES)
    assert sum(
        item["name"] == _DELMIA_PARITY_FACTOR
        for test in valid
        for item in test["metrics"]
    ) == 1


@pytest.mark.parametrize(
    "case",
    (
        "missing_variant",
        "duplicate_variant",
        "failed_variant",
        "cross_worker",
        "near_match_nodeid",
        "empty_worker",
        "missing_mean",
        "duplicate_mean",
        "boolean_mean",
        "non_numeric_mean",
        "non_finite_mean",
        "non_finite_sum",
        "non_finite_delta",
        "zero_delta_low",
        "negative_delta_high",
    ),
)
def test_delmia_incremental_scaling_exponent_omits_invalid_worker_group(
    case,
    tmp_path,
) -> None:
    invalid = _flattened_delmia_parity_tests("invalid")

    def row(scale: str) -> dict:
        return next(
            test
            for test in invalid
            if test["remote_nodeid"] == _DELMIA_NODEIDS[scale]
        )

    def metric(test: dict, name: str) -> dict:
        return next(item for item in test["metrics"] if item["name"] == name)

    def set_total(scale: str, total: float) -> None:
        for name in (_DELMIA_SEAL_MEAN, _DELMIA_DRAIN_MEAN):
            metric(row(scale), name)["value"] = total / 2

    if case == "missing_variant":
        invalid.remove(row("n256"))
    elif case == "duplicate_variant":
        invalid.append(copy.deepcopy(row("n256")))
    elif case == "failed_variant":
        row("n256")["outcome"] = "failed"
        row("n256")["errors"] = ["existing test error"]
    elif case == "cross_worker":
        row("n4096")["worker_run_name"] = "other-worker"
    elif case == "near_match_nodeid":
        row("n256")["remote_nodeid"] += "-near-match"
    elif case == "empty_worker":
        for test in invalid:
            test["worker_run_name"] = ""
    elif case == "missing_mean":
        row("n256")["metrics"].remove(metric(row("n256"), _DELMIA_SEAL_MEAN))
    elif case == "duplicate_mean":
        row("n256")["metrics"].append(
            copy.deepcopy(metric(row("n256"), _DELMIA_SEAL_MEAN))
        )
    elif case == "boolean_mean":
        metric(row("n256"), _DELMIA_SEAL_MEAN)["value"] = True
    elif case == "non_numeric_mean":
        metric(row("n256"), _DELMIA_SEAL_MEAN)["value"] = "5.0"
    elif case == "non_finite_mean":
        metric(row("n256"), _DELMIA_SEAL_MEAN)["value"] = float("nan")
    elif case == "non_finite_sum":
        metric(row("n256"), _DELMIA_SEAL_MEAN)["value"] = 1e308
        metric(row("n256"), _DELMIA_DRAIN_MEAN)["value"] = 1e308
    elif case == "non_finite_delta":
        set_total("n256", -1e308)
        set_total("n1024", 1e308)
        set_total("n4096", 1e308)
    elif case == "zero_delta_low":
        set_total("n256", 5.0)
        set_total("n1024", 5.0)
        set_total("n4096", 10.0)
    elif case == "negative_delta_high":
        set_total("n256", 5.0)
        set_total("n1024", 10.0)
        set_total("n4096", 9.0)

    valid = _flattened_delmia_parity_tests("valid")
    flattened = invalid + valid
    invalid_before = json.dumps(invalid, sort_keys=True)
    valid_before = copy.deepcopy(valid)
    run_git = remote.GitMetadata(
        repository="git@example.com:ovperf.git",
        commit_sha="abc123def4567890",
        source="test",
    )
    remote_result = _passed_worker_result(
        worker=remote.WorkerRun(
            host="localhost",
            run_name="local",
            transport="local",
        ),
        report_dir=tmp_path,
        report_path=tmp_path / "worker-report.json",
    )
    if case == "failed_variant":
        remote_result["outcome"] = "failed"
        remote_result["exitstatus"] = 1
        remote_result["errors"] = ["existing worker error"]
    payload_kwargs = {
        "run_id": "run-1",
        "collection": _collection_result(
            *(test["remote_nodeid"] for test in flattened)
        ),
        "worker_runs": (),
        "assignments": {},
        "remote_results": (remote_result,),
        "run_git": run_git,
    }
    before = remote._aggregate_report_payload(
        **payload_kwargs,
        flattened_tests=copy.deepcopy(flattened),
    )

    remote._append_delmia_incremental_scaling_exponents(flattened)

    after = remote._aggregate_report_payload(
        **payload_kwargs,
        flattened_tests=flattened,
    )
    expected_exitstatus = 1 if case == "failed_variant" else 0
    assert before["exitstatus"] == expected_exitstatus
    assert after["exitstatus"] == expected_exitstatus
    assert after["summary"] == before["summary"]
    assert after["remote_summary"] == before["remote_summary"]
    assert after["remote_runs"] == before["remote_runs"]
    assert [test["outcome"] for test in after["tests"]] == [
        test["outcome"] for test in before["tests"]
    ]
    assert json.dumps(invalid, sort_keys=True) == invalid_before
    assert all(
        metric["name"] != _DELMIA_SCALING_EXPONENT
        for test in invalid
        for metric in test["metrics"]
    )
    valid_n4096 = next(
        test
        for test in valid
        if test["remote_nodeid"] == _DELMIA_NODEIDS["n4096"]
    )
    valid_n4096_before = next(
        test
        for test in valid_before
        if test["remote_nodeid"] == _DELMIA_NODEIDS["n4096"]
    )
    assert valid_n4096["metrics"][:-1] == valid_n4096_before["metrics"]
    assert valid_n4096["metrics"][-1]["name"] == _DELMIA_SCALING_EXPONENT
    for scale in ("n1", "n8192", "n16384", "n32768"):
        assert all(
            metric["name"] != _DELMIA_SCALING_EXPONENT
            for metric in next(
                test
                for test in valid
                if test["remote_nodeid"] == _DELMIA_NODEIDS[scale]
            )["metrics"]
        )


def test_run_remote_perf_tests_distributes_tests_across_local_and_ssh_hosts(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    observed_args = {}
    observed_assigned = {}

    def worker_test(nodeid):
        return {
            "nodeid": nodeid,
            "name": nodeid.rsplit("::", 1)[-1],
            "outcome": "passed",
            "duration": 0.1,
            "phases": [],
            "metrics": [],
            "artifacts": [],
        }

    def fake_run_local_worker(*, config, worker, report_dir, pytest_args):
        observed_args[worker.run_name] = tuple(pytest_args)
        observed_assigned[worker.run_name] = remote._current_job_assignment()[0]
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir / "local" / worker.run_name / "ovperf-report.json",
            tests=[worker_test("tests/perf/test_sample.py::test_a")],
        )

    def fake_run_remote_host(*, config, host, run_name, run_id, report_dir, pytest_args):
        observed_args[run_name] = tuple(pytest_args)
        observed_assigned[run_name] = remote._current_job_assignment()[0]
        worker = remote.WorkerRun(host=host, run_name=run_name, transport="ssh")
        suffix = "test_b" if host == "host-a" else "test_c"
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir / "remotes" / run_name / "ovperf-report.json",
            tests=[worker_test(f"tests/perf/test_sample.py::{suffix}")],
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(
            "tests/perf/test_sample.py::test_a",
            "tests/perf/test_sample.py::test_b",
            "tests/perf/test_sample.py::test_c",
        ),
    )
    monkeypatch.setattr(remote, "_run_local_worker", fake_run_local_worker)
    monkeypatch.setattr(remote, "_run_remote_host", fake_run_remote_host)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host-a", "host-b"),
            report_dir=report_dir,
            run_id="run-1",
        ),
        ["tests/perf/test_sample.py"],
    )

    assert exit_code == 0
    # Every job gets the run's own arguments; its test travels as the assignment.
    assert observed_args == {
        "local": ("tests/perf/test_sample.py",),
        "host-a": ("tests/perf/test_sample.py",),
        "host-b": ("tests/perf/test_sample.py",),
    }
    assert observed_assigned == {
        "local": ("tests/perf/test_sample.py::test_a",),
        "host-a": ("tests/perf/test_sample.py::test_b",),
        "host-b": ("tests/perf/test_sample.py::test_c",),
    }

    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert aggregate["summary"] == {"total": 3, "passed": 3, "failed": 0, "skipped": 0}
    assert aggregate["remote_summary"] == {"total": 3, "passed": 3, "failed": 0, "skipped": 0}
    assert aggregate["distribution"]["workers"] == [
        {"host": "localhost", "run_name": "local", "transport": "local", "assigned": 1},
        {"host": "host-a", "run_name": "host-a", "transport": "ssh", "assigned": 1},
        {"host": "host-b", "run_name": "host-b", "transport": "ssh", "assigned": 1},
    ]
    assert [test["worker_transport"] for test in aggregate["tests"]] == [
        "local",
        "ssh",
        "ssh",
    ]


def test_run_remote_perf_tests_can_skip_localhost_worker(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    report_dir = tmp_path / "results"
    test_a = "tests/perf/test_sample.py::test_a"
    test_b = "tests/perf/test_sample.py::test_b"
    nodeids = (test_a, test_b)
    observed_args: dict[str, list[tuple[str, ...]]] = {}

    def worker_test(nodeid):
        return {
            "nodeid": nodeid,
            "name": nodeid.rsplit("::", 1)[-1],
            "outcome": "passed",
            "duration": 0.1,
            "phases": [],
            "metrics": [],
            "artifacts": [],
        }

    def fail_if_local_worker_runs(**kwargs):
        raise AssertionError("local worker should not run")

    def selected_nodeids(pytest_args):
        return list(remote._current_job_assignment()[0])

    def fake_run_remote_host(
        *,
        config,
        host,
        run_name,
        run_id,
        report_dir,
        pytest_args,
        artifact_run_name=None,
    ):
        observed_args.setdefault(run_name, []).append(tuple(pytest_args))
        worker = remote.WorkerRun(host=host, run_name=run_name, transport="ssh")
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir
            / "remotes"
            / (artifact_run_name or run_name)
            / "ovperf-report.json",
            tests=[worker_test(nodeid) for nodeid in selected_nodeids(pytest_args)],
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(*nodeids),
    )
    monkeypatch.setattr(remote, "_run_local_worker", fail_if_local_worker_runs)
    monkeypatch.setattr(remote, "_run_remote_host", fake_run_remote_host)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            include_localhost=False,
            run_id="run-1",
        ),
        ["tests/perf/test_sample.py"],
    )

    assert exit_code == 0
    assert observed_args == {
        "host-a": [
            ("tests/perf/test_sample.py",),
            ("tests/perf/test_sample.py",),
        ]
    }
    output = capsys.readouterr().out
    assert "== ovperf SSH distribution enabled: 1 SSH host(s) (localhost disabled) ==" in output
    assert "== ovperf assigned local worker" not in output
    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert aggregate["summary"] == {"total": 2, "passed": 2, "failed": 0, "skipped": 0}
    assert aggregate["remote_summary"] == {"total": 1, "passed": 1, "failed": 0, "skipped": 0}
    assert aggregate["distribution"]["workers"] == [
        {"host": "host-a", "run_name": "host-a", "transport": "ssh", "assigned": 2},
    ]
    assert [test["worker_transport"] for test in aggregate["tests"]] == ["ssh", "ssh"]


def test_run_remote_perf_tests_runs_marked_prompt_tests_concurrently_on_one_ssh_host(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    nodeids = tuple(
        f"tests/perf/test_prompt.py::test_prompt[{index}]" for index in range(6)
    )
    first_batch_started = threading.Event()
    sixth_started = threading.Event()
    release_first = threading.Event()
    release_all = threading.Event()
    lock = threading.Lock()
    active: set[str] = set()
    started: list[str] = []
    observed_jobs: list[dict[str, object]] = []
    result: dict[str, int] = {}

    def selected_nodeids(pytest_args):
        return list(remote._current_job_assignment()[0])

    def worker_test(nodeid):
        return {
            "nodeid": nodeid,
            "name": nodeid.rsplit("::", 1)[-1],
            "outcome": "passed",
            "duration": 0.1,
            "phases": [],
            "metrics": [],
            "artifacts": [],
        }

    def fake_run_remote_host(
        *,
        config,
        host,
        run_name,
        run_id,
        report_dir,
        pytest_args,
        artifact_run_name=None,
        isolate_remote_workdir=False,
    ):
        [assigned] = selected_nodeids(pytest_args)
        with lock:
            active.add(assigned)
            started.append(assigned)
            start_position = len(started)
            observed_jobs.append(
                {
                    "assigned": assigned,
                    "artifact_run_name": artifact_run_name,
                    "isolate_remote_workdir": isolate_remote_workdir,
                    "active_count": len(active),
                }
            )
            if len(started) == 5:
                first_batch_started.set()
            if len(started) == 6:
                sixth_started.set()

        if start_position == 1:
            assert release_first.wait(timeout=2)
        else:
            assert release_all.wait(timeout=2)

        with lock:
            active.remove(assigned)
        worker = remote.WorkerRun(host=host, run_name=run_name, transport="ssh")
        artifact_name = artifact_run_name or run_name
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir / "remotes" / artifact_name / "ovperf-report.json",
            tests=[worker_test(assigned)],
        )

    def run_distribution():
        result["exit_code"] = remote.run_remote_perf_tests(
            remote.RemoteRunConfig(
                hosts=("host-a",),
                report_dir=report_dir,
                include_localhost=False,
                run_id="run-1",
            ),
            ["tests/perf/test_prompt.py"],
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(*nodeids, parallel=5),
    )
    monkeypatch.setattr(remote, "_run_remote_host", fake_run_remote_host)

    runner = threading.Thread(target=run_distribution)
    runner.start()
    try:
        assert first_batch_started.wait(timeout=2)
        with lock:
            assert started == list(nodeids[:5])
            assert max(job["active_count"] for job in observed_jobs) == 5
        assert not sixth_started.wait(timeout=0.1)

        release_first.set()
        assert sixth_started.wait(timeout=2)
        with lock:
            assert started == list(nodeids)
            assert max(job["active_count"] for job in observed_jobs) == 5
            assert len({job["artifact_run_name"] for job in observed_jobs}) == 6
    finally:
        release_first.set()
        release_all.set()
        runner.join(timeout=5)

    assert not runner.is_alive()
    assert result["exit_code"] == 0
    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert aggregate["distribution"]["workers"] == [
        {"host": "host-a", "run_name": "host-a", "transport": "ssh", "assigned": 6},
    ]
    assert aggregate["summary"] == {"total": 6, "passed": 6, "failed": 0, "skipped": 0}


def test_run_remote_perf_tests_keeps_unmarked_tests_serial_on_one_ssh_host(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    nodeids = (
        "tests/perf/test_sample.py::test_a",
        "tests/perf/test_sample.py::test_b",
    )
    first_started = threading.Event()
    second_started = threading.Event()
    release_first = threading.Event()
    lock = threading.Lock()
    active_count = 0
    max_active = 0
    result: dict[str, int] = {}

    def selected_nodeids(pytest_args):
        return list(remote._current_job_assignment()[0])

    def worker_test(nodeid):
        return {
            "nodeid": nodeid,
            "name": nodeid.rsplit("::", 1)[-1],
            "outcome": "passed",
            "duration": 0.1,
            "phases": [],
            "metrics": [],
            "artifacts": [],
        }

    def fake_run_remote_host(
        *,
        config,
        host,
        run_name,
        run_id,
        report_dir,
        pytest_args,
        artifact_run_name=None,
    ):
        nonlocal active_count, max_active
        [assigned] = selected_nodeids(pytest_args)
        with lock:
            active_count += 1
            max_active = max(max_active, active_count)
            is_first = assigned == nodeids[0]
            if is_first:
                first_started.set()
            else:
                second_started.set()

        if is_first:
            assert release_first.wait(timeout=2)

        with lock:
            active_count -= 1
        worker = remote.WorkerRun(host=host, run_name=run_name, transport="ssh")
        artifact_name = artifact_run_name or run_name
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir / "remotes" / artifact_name / "ovperf-report.json",
            tests=[worker_test(assigned)],
        )

    def run_distribution():
        result["exit_code"] = remote.run_remote_perf_tests(
            remote.RemoteRunConfig(
                hosts=("host-a",),
                report_dir=report_dir,
                include_localhost=False,
                run_id="run-1",
            ),
            ["tests/perf/test_sample.py"],
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(*nodeids),
    )
    monkeypatch.setattr(remote, "_run_remote_host", fake_run_remote_host)

    runner = threading.Thread(target=run_distribution)
    runner.start()
    try:
        assert first_started.wait(timeout=2)
        assert not second_started.wait(timeout=0.1)
        release_first.set()
    finally:
        release_first.set()
        runner.join(timeout=5)

    assert not runner.is_alive()
    assert second_started.is_set()
    assert max_active == 1
    assert result["exit_code"] == 0


def test_run_remote_perf_tests_runs_shared_host_setup_once_for_parallel_jobs(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    nodeids = (
        "tests/perf/test_prompt.py::test_prompt[0]",
        "tests/perf/test_prompt.py::test_prompt[1]",
    )
    counts = {
        "gpu_preflight": 0,
        "tool_preflight": 0,
        "codex_auth": 0,
        "claude_auth": 0,
        "opencode_auth": 0,
        "remote_command": 0,
    }

    def selected_nodeids(pytest_args):
        return list(remote._current_job_assignment()[0])

    def worker_test(nodeid):
        return {
            "nodeid": nodeid,
            "name": nodeid.rsplit("::", 1)[-1],
            "outcome": "passed",
            "duration": 0.1,
            "phases": [],
            "metrics": [],
            "artifacts": [],
        }

    def fake_run_remote_gpu_preflight(
        *,
        config,
        host,
        report_dir,
        metadata_dir,
        attempt,
    ):
        counts["gpu_preflight"] += 1
        return _gpu_preflight_result(
            host=host,
            report_dir=report_dir,
            metadata_dir=metadata_dir,
            attempt=attempt,
        )

    def fake_run_remote_preflight(
        *,
        config,
        host,
        remote_workdir,
        remote_report_dir,
        report_dir,
        metadata_dir,
        install_agent_tools=True,
    ):
        counts["tool_preflight"] += 1
        script_path = metadata_dir / "remote-preflight.sh"
        stdout_path = metadata_dir / "preflight-stdout.txt"
        stderr_path = metadata_dir / "preflight-stderr.txt"
        script_path.write_text(remote.REMOTE_PREFLIGHT_SCRIPT, encoding="utf-8")
        stdout_path.write_text("preflight ok\n", encoding="utf-8")
        stderr_path.write_text("", encoding="utf-8")
        return remote.RemotePreflightResult(
            command=("ssh", host, "sh -s"),
            returncode=0,
            script_path=remote._report_path(report_dir, script_path),
            stdout_path=remote._report_path(report_dir, stdout_path),
            stderr_path=remote._report_path(report_dir, stderr_path),
        )

    def fake_upload_remote_codex_auth(*, config, host, report_dir, metadata_dir, agent_home):
        counts["codex_auth"] += 1
        return remote.RemoteCodexAuthUploadResult(
            command=(),
            returncode=0,
            stderr_path=None,
        )

    def fake_upload_remote_claude_auth(*, config, host, report_dir, metadata_dir, agent_home):
        counts["claude_auth"] += 1
        return remote.RemoteClaudeAuthUploadResult(
            command=(),
            returncode=0,
            stderr_path=None,
        )

    def fake_upload_remote_opencode_auth(*, config, host, report_dir, metadata_dir, agent_home):
        counts["opencode_auth"] += 1
        return remote.RemoteOpencodeAuthUploadResult(
            command=(),
            returncode=0,
            stderr_path=None,
        )

    def fake_run_ssh_command(command, *, timeout, input_text=None):
        counts["remote_command"] += 1
        return remote.RemoteCommandResult(
            command=tuple(command),
            returncode=0,
            duration=0.1,
            stdout="remote stdout\n",
            stderr="",
        )

    def fake_collect_remote_report(
        *,
        config,
        host,
        remote_report_dir,
        report_dir,
        destination,
        metadata_dir,
    ):
        run_name = destination.name
        assigned = nodeids[0] if run_name == "host-a" else nodeids[1]
        (destination / "ovperf-report.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "exitstatus": 0,
                    "summary": {"total": 1, "passed": 1, "failed": 0, "skipped": 0},
                    "tests": [worker_test(assigned)],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return remote.RemoteCollectResult(
            command=("ssh", host, "tar"),
            returncode=0,
            stderr_path=None,
            archive_path=None,
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(*nodeids, parallel=5),
    )
    _patch_successful_workspace_sync(monkeypatch)
    monkeypatch.setattr(
        remote,
        "_run_remote_gpu_preflight",
        fake_run_remote_gpu_preflight,
    )
    monkeypatch.setattr(remote, "_run_remote_preflight", fake_run_remote_preflight)
    monkeypatch.setattr(remote, "_upload_remote_codex_auth", fake_upload_remote_codex_auth)
    monkeypatch.setattr(
        remote,
        "_upload_remote_claude_auth",
        fake_upload_remote_claude_auth,
    )
    monkeypatch.setattr(
        remote,
        "_upload_remote_opencode_auth",
        fake_upload_remote_opencode_auth,
    )
    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)
    monkeypatch.setattr(remote, "_probe_remote_home", lambda config, host: None)
    monkeypatch.setattr(remote, "_collect_remote_report", fake_collect_remote_report)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            include_localhost=False,
            run_id="run-1",
        ),
        ["tests/perf/test_prompt.py"],
    )

    assert exit_code == 0
    assert counts == {
        "gpu_preflight": 1,
        "tool_preflight": 1,
        "codex_auth": 1,
        "claude_auth": 1,
        "opencode_auth": 1,
        "remote_command": 2,
    }
    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert aggregate["summary"] == {"total": 2, "passed": 2, "failed": 0, "skipped": 0}


def test_run_remote_perf_tests_rejects_no_workers(tmp_path) -> None:
    with pytest.raises(ValueError, match="at least one local or SSH worker"):
        remote.run_remote_perf_tests(
            remote.RemoteRunConfig(
                hosts=(),
                report_dir=tmp_path / "results",
                include_localhost=False,
            ),
            ["tests/perf/test_sample.py"],
        )


def test_run_remote_perf_tests_assigns_prompt_tests_to_ssh_hosts(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    observed_args: dict[str, list[tuple[str, ...]]] = {}

    def worker_test(nodeid):
        return {
            "nodeid": nodeid,
            "name": nodeid.rsplit("::", 1)[-1],
            "outcome": "passed",
            "duration": 0.1,
            "phases": [],
            "metrics": [],
            "artifacts": [],
        }

    def fake_run_local_worker(*, config, worker, report_dir, pytest_args):
        observed_args.setdefault(worker.run_name, []).append(tuple(pytest_args))
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir / "local" / worker.run_name / "ovperf-report.json",
            tests=[worker_test(nodeid) for nodeid in assigned_nodeids(pytest_args)],
        )

    def fake_run_remote_host(
        *,
        config,
        host,
        run_name,
        run_id,
        report_dir,
        pytest_args,
        artifact_run_name=None,
        deadline_handshake=False,
    ):
        observed_args.setdefault(run_name, []).append(tuple(pytest_args))
        worker = remote.WorkerRun(host=host, run_name=run_name, transport="ssh")
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir
            / "remotes"
            / (artifact_run_name or run_name)
            / "ovperf-report.json",
            tests=[worker_test(nodeid) for nodeid in assigned_nodeids(pytest_args)],
        )

    prompt_a = (
        "tests/perf/test_omniperf_bootstrap_prompt.py::"
        "test_omniperf_bootstrap_isaacsim_prompt[gb300_03-codex-gpt-5.5]"
    )
    ovrtx = (
        "tests/perf/ovlibs/ovrtx/test_cube_stacks.py::"
        "test_ovrtx_render_cube_stacks"
    )
    prompt_b = (
        "tests/perf/test_scene_optimization_prompt.py::"
        "test_digital_twin_scene_optimization_prompt[gb300_03-codex-gpt-5.5]"
    )

    def assigned_nodeids(pytest_args):
        return list(remote._current_job_assignment()[0])

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(prompt_a, ovrtx, prompt_b),
    )
    monkeypatch.setattr(remote, "_run_local_worker", fake_run_local_worker)
    monkeypatch.setattr(remote, "_run_remote_host", fake_run_remote_host)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            run_id="run-1",
        ),
        ["tests/perf"],
    )

    assert exit_code == 0
    assert observed_args["local"] == [("tests/perf",)]
    assert observed_args["host-a"] == [("tests/perf",), ("tests/perf",)]
    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert [test["remote_nodeid"] for test in aggregate["tests"]] == [ovrtx, prompt_a, prompt_b]
    assert aggregate["distribution"]["strategy"] == "adaptive_with_ssh_affinity"
    assert aggregate["distribution"]["workers"] == [
        {"host": "localhost", "run_name": "local", "transport": "local", "assigned": 1},
        {"host": "host-a", "run_name": "host-a", "transport": "ssh", "assigned": 2},
    ]
    assert [test["worker_transport"] for test in aggregate["tests"]] == [
        "local",
        "ssh",
        "ssh",
    ]


def test_run_remote_perf_tests_launches_ssh_workers_before_local_worker(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    remote_started = threading.Event()
    release_remote = threading.Event()

    def worker_test(nodeid):
        return {
            "nodeid": nodeid,
            "name": nodeid.rsplit("::", 1)[-1],
            "outcome": "passed",
            "duration": 0.1,
            "phases": [],
            "metrics": [],
            "artifacts": [],
        }

    def fake_run_remote_host(*, config, host, run_name, run_id, report_dir, pytest_args):
        remote_started.set()
        assert release_remote.wait(timeout=2)
        worker = remote.WorkerRun(host=host, run_name=run_name, transport="ssh")
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir / "remotes" / run_name / "ovperf-report.json",
            tests=[worker_test("tests/perf/test_sample.py::test_remote")],
        )

    def fake_run_local_worker(*, config, worker, report_dir, pytest_args):
        assert threading.current_thread() is threading.main_thread()
        assert remote_started.wait(timeout=2)
        release_remote.set()
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir / "local" / worker.run_name / "ovperf-report.json",
            tests=[worker_test("tests/perf/test_sample.py::test_local")],
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(
            "tests/perf/test_sample.py::test_local",
            "tests/perf/test_sample.py::test_remote",
        ),
    )
    monkeypatch.setattr(remote, "_run_remote_host", fake_run_remote_host)
    monkeypatch.setattr(remote, "_run_local_worker", fake_run_local_worker)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            run_id="run-1",
        ),
        ["tests/perf/test_sample.py"],
    )

    assert exit_code == 0
    assert remote_started.is_set()
    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert aggregate["summary"] == {"total": 2, "passed": 2, "failed": 0, "skipped": 0}


def test_run_remote_perf_tests_reschedules_pending_tests_when_ssh_worker_is_available(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    report_dir = tmp_path / "results"
    test_a = "tests/perf/test_sample.py::test_a"
    test_b = "tests/perf/test_sample.py::test_b"
    test_c = "tests/perf/test_sample.py::test_c"
    nodeids = (test_a, test_b, test_c)
    remote_second_started = threading.Event()
    observed: dict[str, list[str]] = {}

    def selected_nodeids(pytest_args):
        return list(remote._current_job_assignment()[0])

    def worker_test(nodeid):
        return {
            "nodeid": nodeid,
            "name": nodeid.rsplit("::", 1)[-1],
            "outcome": "passed",
            "duration": 0.1,
            "phases": [],
            "metrics": [],
            "artifacts": [],
        }

    def fake_run_remote_host(
        *,
        config,
        host,
        run_name,
        run_id,
        report_dir,
        pytest_args,
        artifact_run_name=None,
    ):
        assigned = selected_nodeids(pytest_args)
        observed.setdefault(run_name, []).extend(assigned)
        if assigned == [test_c]:
            remote_second_started.set()
        worker = remote.WorkerRun(host=host, run_name=run_name, transport="ssh")
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir
            / "remotes"
            / (artifact_run_name or run_name)
            / "ovperf-report.json",
            tests=[worker_test(nodeid) for nodeid in assigned],
        )

    def fake_run_local_worker(*, config, worker, report_dir, pytest_args):
        assert threading.current_thread() is threading.main_thread()
        assigned = selected_nodeids(pytest_args)
        observed.setdefault(worker.run_name, []).extend(assigned)
        assert assigned == [test_a]
        assert remote_second_started.wait(timeout=2)
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir / "local" / worker.run_name / "ovperf-report.json",
            tests=[worker_test(nodeid) for nodeid in assigned],
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(*nodeids),
    )
    monkeypatch.setattr(remote, "_run_remote_host", fake_run_remote_host)
    monkeypatch.setattr(remote, "_run_local_worker", fake_run_local_worker)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            run_id="run-1",
        ),
        ["tests/perf/test_sample.py"],
    )

    assert exit_code == 0
    assert observed == {"local": [test_a], "host-a": [test_b, test_c]}
    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert aggregate["distribution"]["workers"] == [
        {"host": "localhost", "run_name": "local", "transport": "local", "assigned": 1},
        {"host": "host-a", "run_name": "host-a", "transport": "ssh", "assigned": 2},
    ]
    assert aggregate["remote_summary"] == {"total": 2, "passed": 2, "failed": 0, "skipped": 0}
    assert [test["worker_run_name"] for test in aggregate["tests"]] == [
        "local",
        "host-a",
        "host-a",
    ]
    output = capsys.readouterr().out
    pending_events = [
        event
        for event in _test_event_payloads(output)
        if event.get("event") == "pending"
    ]
    assert [event["nodeid"] for event in pending_events] == list(nodeids)
    assert [event["queue_position"] for event in pending_events] == [1, 2, 3]
    assert {event["worker"] for event in pending_events} == {"pending"}


def test_run_remote_perf_tests_rebases_merged_worker_report_artifacts(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    test_a = "tests/perf/test_sample.py::test_a"
    test_b = "tests/perf/test_sample.py::test_b"
    nodeids = (test_a, test_b)

    def selected_nodeids(pytest_args):
        return list(remote._current_job_assignment()[0])

    def worker_test(nodeid):
        artifact_name = nodeid.rsplit("::", 1)[-1]
        return {
            "nodeid": nodeid,
            "name": artifact_name,
            "outcome": "passed",
            "duration": 0.1,
            "phases": [],
            "metrics": [],
            "artifacts": [
                {
                    "name": "sample",
                    "path": f"artifacts/{artifact_name}/sample.txt",
                    "source": "test",
                }
            ],
        }

    def fake_run_remote_host(
        *,
        config,
        host,
        run_name,
        run_id,
        report_dir,
        pytest_args,
        artifact_run_name=None,
    ):
        assigned = selected_nodeids(pytest_args)
        worker = remote.WorkerRun(host=host, run_name=run_name, transport="ssh")
        artifact_dir = report_dir / "remotes" / (artifact_run_name or run_name)
        for nodeid in assigned:
            artifact_name = nodeid.rsplit("::", 1)[-1]
            artifact_path = artifact_dir / "artifacts" / artifact_name / "sample.txt"
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_text(artifact_name, encoding="utf-8")
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=artifact_dir / "ovperf-report.json",
            tests=[worker_test(nodeid) for nodeid in assigned],
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(*nodeids),
    )
    monkeypatch.setattr(remote, "_run_remote_host", fake_run_remote_host)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            include_localhost=False,
            run_id="run-1",
        ),
        ["tests/perf/test_sample.py"],
    )

    assert exit_code == 0
    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    run = aggregate["remote_runs"][0]
    assert run["report_path"] == "remotes/host-a/ovperf-report.json"
    assert [job["report_path"] for job in run["jobs"]] == [
        "remotes/host-a/ovperf-report.json",
        "remotes/host-a-2/ovperf-report.json",
    ]
    assert [job["artifact_run_name"] for job in run["jobs"]] == ["host-a", "host-a-2"]
    assert all("remote_report" not in job for job in run["jobs"])

    merged_report = json.loads((report_dir / run["report_path"]).read_text(encoding="utf-8"))
    merged_artifact_paths = [
        test["artifacts"][0]["path"] for test in merged_report["tests"]
    ]
    assert merged_artifact_paths == [
        "artifacts/test_a/sample.txt",
        "../host-a-2/artifacts/test_b/sample.txt",
    ]
    assert (
        report_dir / "remotes" / "host-a" / merged_artifact_paths[1]
    ).read_text(encoding="utf-8") == "test_b"
    assert [test["artifacts"][0]["path"] for test in aggregate["tests"]] == [
        "remotes/host-a/artifacts/test_a/sample.txt",
        "remotes/host-a-2/artifacts/test_b/sample.txt",
    ]


@pytest.mark.parametrize("first_state", ["failed", "unverified_native"])
def test_merged_worker_report_preserves_capture_attempt_bindings(tmp_path, first_state):
    pytest.importorskip("ovperf_publisher.db", reason="checks the reports with ovperf-publisher, which is not installed")
    from ovperf_publisher.db import capture_attempts_for_test, discover_capture_attempts, discover_nsys_captures

    worker = remote.WorkerRun(host="host", run_name="worker", transport="ssh")
    results = []
    sidecars = []
    sibling_state = "unverified_native" if first_state == "failed" else "failed"
    for index, state in enumerate((first_state, sibling_state), start=1):
        invocation = "worker" if index == 1 else "worker-2"
        owner = tmp_path / "remotes" / invocation
        nodeid = f"tests/test_sample.py::test_case[{index}]"
        native = ["ovperf-nsys.nsys-rep"] if state == "unverified_native" else []
        test = {"nodeid": nodeid, "outcome": "passed", "metrics": [{"name": "clean", "value": index}],
                "artifacts": [{"name": "nsys-report", "path": "nsys/captures/ovperf-nsys.nsys-rep"}] if native else []}
        result = _passed_worker_result(worker=worker, report_dir=tmp_path,
                                      report_path=owner / "ovperf-report.json", tests=[test])
        result["_artifact_run_name"] = invocation
        results.append((index, result))
        captures = owner / "nsys/captures"
        captures.mkdir(parents=True)
        if native:
            (captures / native[0]).write_bytes(b"native")
        sidecar = captures / "capture-evidence.json"
        sidecar.write_text(json.dumps({
            "schema": "ovperf-capture-evidence-v1", "capture_state": state,
            "profiler_exit_code": 0, "native_reports": native, "nodeids": [nodeid],
            "requested": {"nvtx": True}, "failure_reason": "importer_timeout" if not native else None,
            "owning_report_sha256": hashlib.sha256((owner / "ovperf-report.json").read_bytes()).hexdigest(),
        }))
        sidecars.append(sidecar)
    sibling_before = sidecars[1].read_bytes()

    merged = remote._merged_worker_results(
        (worker,), results_by_worker={"worker": results}, report_dir=tmp_path,
    )[0]

    attempts = discover_capture_attempts(tmp_path)
    assert [item["worker_run_name"] for item in attempts] == ["worker", "worker-2"]
    assert [item["state"] for item in attempts] == [first_state, sibling_state]
    assert [item["nodeids"] for item in attempts] == [[f"tests/test_sample.py::test_case[{i}]"] for i in (1, 2)]
    assert json.loads(sidecars[0].read_bytes())["owning_report_sha256"] == hashlib.sha256(
        (tmp_path / merged["report_path"]).read_bytes()).hexdigest()
    assert sidecars[1].read_bytes() == sibling_before
    valid_worker = "worker-2" if first_state == "failed" else "worker"
    assert [item["path"] for item in discover_nsys_captures(tmp_path)] == [
        f"remotes/{valid_worker}/nsys/captures/ovperf-nsys.nsys-rep"]
    flattened = [test for machine, report, prefix in remote._flattenable_worker_reports((worker,), merged)
                 for test in remote._flatten_worker_tests(report, host=machine.host, run_name=machine.run_name,
                     transport=machine.transport, artifact_prefix=prefix)]
    assert [capture_attempts_for_test(test, attempts)[0]["worker_run_name"] for test in flattened] == ["worker", "worker-2"]
    assert merged["remote_report"]["summary"] == {"total": 2, "passed": 2, "failed": 0, "skipped": 0}
    assert [test["metrics"] for test in merged["remote_report"]["tests"]] == [
        [{"name": "clean", "value": 1}], [{"name": "clean", "value": 2}]]


def test_merged_worker_report_does_not_rebind_foreign_or_symlink_capture_evidence(tmp_path):
    worker = remote.WorkerRun(host="host", run_name="worker", transport="ssh")
    results = []
    for index, invocation in enumerate(("worker", "worker-2"), start=1):
        result = _passed_worker_result(worker=worker, report_dir=tmp_path,
            report_path=tmp_path / "remotes" / invocation / "ovperf-report.json",
            tests=[{"nodeid": f"case{index}", "outcome": "passed", "artifacts": []}])
        result["_artifact_run_name"] = invocation
        results.append((index, result))
    captures = tmp_path / "remotes/worker/nsys/captures"
    captures.mkdir(parents=True)
    prior_hash = hashlib.sha256((tmp_path / "remotes/worker/ovperf-report.json").read_bytes()).hexdigest()
    evidence = {"schema": "ovperf-capture-evidence-v1", "capture_state": "failed", "profiler_exit_code": 0,
                "native_reports": [], "nodeids": ["case1"], "owning_report_sha256": prior_hash}
    foreign = captures / "foreign.capture-evidence.json"
    foreign.write_text(json.dumps({**evidence, "owning_report_sha256": "0" * 64}))
    wrong_node = captures / "other-test.capture-evidence.json"
    wrong_node.write_text(json.dumps({**evidence, "nodeids": ["case2"]}))
    target = tmp_path / "outside.capture-evidence.json"
    target.write_text(json.dumps(evidence))
    (captures / "linked.capture-evidence.json").symlink_to(target)
    before = {path: path.read_bytes() for path in (foreign, wrong_node, target)}

    remote._merged_worker_results((worker,), results_by_worker={"worker": results}, report_dir=tmp_path)

    assert {path: path.read_bytes() for path in before} == before


def test_run_remote_perf_tests_keeps_adaptive_artifact_names_unique_for_duplicate_hosts(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    test_a = "tests/perf/test_sample.py::test_a"
    test_b = "tests/perf/test_sample.py::test_b"
    test_c = "tests/perf/test_sample.py::test_c"
    nodeids = (test_a, test_b, test_c)
    host_first_done = threading.Event()
    host_second_started = threading.Event()
    observed: list[dict[str, object]] = []

    def selected_nodeids(pytest_args):
        return list(remote._current_job_assignment()[0])

    def worker_test(nodeid):
        return {
            "nodeid": nodeid,
            "name": nodeid.rsplit("::", 1)[-1],
            "outcome": "passed",
            "duration": 0.1,
            "phases": [],
            "metrics": [],
            "artifacts": [],
        }

    def fake_run_remote_host(
        *,
        config,
        host,
        run_name,
        run_id,
        report_dir,
        pytest_args,
        artifact_run_name=None,
    ):
        assigned = selected_nodeids(pytest_args)
        effective_artifact_run_name = artifact_run_name or run_name
        observed.append(
            {
                "run_name": run_name,
                "artifact_run_name": effective_artifact_run_name,
                "assigned": tuple(assigned),
            }
        )
        if run_name == "host" and assigned == [test_a]:
            host_first_done.set()
        if run_name == "host-2" and assigned == [test_b]:
            assert host_first_done.wait(timeout=2)
            assert host_second_started.wait(timeout=2)
        if run_name == "host" and assigned == [test_c]:
            host_second_started.set()
        worker = remote.WorkerRun(host=host, run_name=run_name, transport="ssh")
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir
            / "remotes"
            / effective_artifact_run_name
            / "ovperf-report.json",
            tests=[worker_test(nodeid) for nodeid in assigned],
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(*nodeids),
    )
    monkeypatch.setattr(remote, "_run_remote_host", fake_run_remote_host)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host", "host"),
            report_dir=report_dir,
            include_localhost=False,
            run_id="run-1",
        ),
        ["tests/perf/test_sample.py"],
    )

    assert exit_code == 0
    artifact_by_assignment = {
        (str(entry["run_name"]), entry["assigned"]): str(entry["artifact_run_name"])
        for entry in observed
    }
    assert artifact_by_assignment == {
        ("host", (test_a,)): "host",
        ("host-2", (test_b,)): "host-2",
        ("host", (test_c,)): "host-3",
    }
    assert len({entry["artifact_run_name"] for entry in observed}) == len(observed)

    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert aggregate["distribution"]["workers"] == [
        {"host": "host", "run_name": "host", "transport": "ssh", "assigned": 2},
        {"host": "host", "run_name": "host-2", "transport": "ssh", "assigned": 1},
    ]
    host_run = aggregate["remote_runs"][0]
    assert [job["artifact_run_name"] for job in host_run["jobs"]] == [
        "host",
        "host-3",
    ]
    assert [job["report_path"] for job in host_run["jobs"]] == [
        "remotes/host/ovperf-report.json",
        "remotes/host-3/ovperf-report.json",
    ]
    assert (report_dir / "remotes" / "host-2" / "ovperf-report.json").exists()
    assert (report_dir / "remotes" / "host-3" / "ovperf-report.json").exists()


def test_run_remote_perf_tests_stops_rescheduling_ssh_worker_after_infra_failure(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    test_a = "tests/perf/test_sample.py::test_a"
    test_b = "tests/perf/test_sample.py::test_b"
    test_c = "tests/perf/test_sample.py::test_c"
    test_d = "tests/perf/test_sample.py::test_d"
    nodeids = (test_a, test_b, test_c, test_d)
    bad_failed = threading.Event()
    bad_rescheduled = threading.Event()
    observed: dict[str, list[str]] = {}

    def selected_nodeids(pytest_args):
        return list(remote._current_job_assignment()[0])

    def worker_test(nodeid):
        return {
            "nodeid": nodeid,
            "name": nodeid.rsplit("::", 1)[-1],
            "outcome": "passed",
            "duration": 0.1,
            "phases": [],
            "metrics": [],
            "artifacts": [],
        }

    def fake_run_remote_host(
        *,
        config,
        host,
        run_name,
        run_id,
        report_dir,
        pytest_args,
        artifact_run_name=None,
    ):
        assigned = selected_nodeids(pytest_args)
        observed.setdefault(run_name, []).extend(assigned)
        if host == "bad":
            if assigned != [test_a]:
                bad_rescheduled.set()
            bad_failed.set()
            raise RuntimeError("simulated infrastructure failure")
        if assigned == [test_b]:
            assert bad_failed.wait(timeout=2)
            bad_rescheduled.wait(timeout=0.1)
        worker = remote.WorkerRun(host=host, run_name=run_name, transport="ssh")
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir
            / "remotes"
            / (artifact_run_name or run_name)
            / "ovperf-report.json",
            tests=[worker_test(nodeid) for nodeid in assigned],
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(*nodeids),
    )
    monkeypatch.setattr(remote, "_run_remote_host", fake_run_remote_host)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("bad", "good"),
            report_dir=report_dir,
            include_localhost=False,
            run_id="run-1",
        ),
        ["tests/perf/test_sample.py"],
    )

    assert exit_code == 1
    assert observed == {"bad": [test_a], "good": [test_b, test_c, test_d]}
    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert aggregate["distribution"]["workers"] == [
        {"host": "bad", "run_name": "bad", "transport": "ssh", "assigned": 1},
        {"host": "good", "run_name": "good", "transport": "ssh", "assigned": 3},
    ]
    assert aggregate["summary"] == {"total": 3, "passed": 3, "failed": 0, "skipped": 0}
    assert aggregate["remote_summary"] == {"total": 2, "passed": 1, "failed": 1, "skipped": 0}


def test_run_remote_perf_tests_stops_rescheduling_local_worker_after_infra_failure(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    test_a = "tests/perf/test_sample.py::test_a"
    test_b = "tests/perf/test_sample.py::test_b"
    test_c = "tests/perf/test_sample.py::test_c"
    nodeids = (test_a, test_b, test_c)
    local_failed = threading.Event()
    local_rescheduled = threading.Event()
    observed: dict[str, list[str]] = {}

    def selected_nodeids(pytest_args):
        return list(remote._current_job_assignment()[0])

    def worker_test(nodeid):
        return {
            "nodeid": nodeid,
            "name": nodeid.rsplit("::", 1)[-1],
            "outcome": "passed",
            "duration": 0.1,
            "phases": [],
            "metrics": [],
            "artifacts": [],
        }

    def fake_run_local_worker(*, config, worker, report_dir, pytest_args):
        assigned = selected_nodeids(pytest_args)
        observed.setdefault(worker.run_name, []).extend(assigned)
        if assigned != [test_a]:
            local_rescheduled.set()
        local_failed.set()
        raise RuntimeError("simulated local infrastructure failure")

    def fake_run_remote_host(
        *,
        config,
        host,
        run_name,
        run_id,
        report_dir,
        pytest_args,
        artifact_run_name=None,
    ):
        assigned = selected_nodeids(pytest_args)
        observed.setdefault(run_name, []).extend(assigned)
        if assigned == [test_b]:
            assert local_failed.wait(timeout=2)
        worker = remote.WorkerRun(host=host, run_name=run_name, transport="ssh")
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir
            / "remotes"
            / (artifact_run_name or run_name)
            / "ovperf-report.json",
            tests=[worker_test(nodeid) for nodeid in assigned],
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(*nodeids),
    )
    monkeypatch.setattr(remote, "_run_local_worker", fake_run_local_worker)
    monkeypatch.setattr(remote, "_run_remote_host", fake_run_remote_host)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            run_id="run-1",
        ),
        ["tests/perf/test_sample.py"],
    )

    assert exit_code == 1
    assert not local_rescheduled.is_set()
    assert observed == {"local": [test_a], "host-a": [test_b, test_c]}
    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert aggregate["distribution"]["workers"] == [
        {"host": "localhost", "run_name": "local", "transport": "local", "assigned": 1},
        {"host": "host-a", "run_name": "host-a", "transport": "ssh", "assigned": 2},
    ]
    assert aggregate["summary"] == {"total": 2, "passed": 2, "failed": 0, "skipped": 0}
    assert aggregate["remote_summary"] == {"total": 2, "passed": 1, "failed": 1, "skipped": 0}


def test_run_remote_perf_tests_reschedules_after_pytest_failure_with_report(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    test_a = "tests/perf/test_sample.py::test_a"
    test_b = "tests/perf/test_sample.py::test_b"
    nodeids = (test_a, test_b)
    observed: dict[str, list[str]] = {}

    def selected_nodeids(pytest_args):
        return list(remote._current_job_assignment()[0])

    def worker_test(nodeid, outcome):
        return {
            "nodeid": nodeid,
            "name": nodeid.rsplit("::", 1)[-1],
            "outcome": outcome,
            "duration": 0.1,
            "phases": [],
            "metrics": [],
            "artifacts": [],
        }

    def failed_pytest_result(*, worker, report_dir, report_path, tests):
        report = {
            "schema_version": 1,
            "exitstatus": 1,
            "hardware_fingerprint": {"hash": f"{worker.run_name}-hash"},
            "summary": {
                "total": len(tests),
                "passed": 0,
                "failed": len(tests),
                "skipped": 0,
            },
            "tests": tests,
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report) + "\n", encoding="utf-8")
        return {
            "host": worker.host,
            "run_name": worker.run_name,
            "transport": worker.transport,
            "outcome": "failed",
            "exitstatus": 1,
            "duration": 0.1,
            "remote_workdir": None,
            "remote_report_dir": None,
            "local_report_dir": remote._report_path(report_dir, report_path.parent),
            "report_path": remote._report_path(report_dir, report_path),
            "stdout_path": None,
            "stderr_path": None,
            "command_path": None,
            "collect_stderr_path": None,
            "archive_path": None,
            "codex_auth_upload_stderr_path": None,
            "claude_auth_upload_stderr_path": None,
            "opencode_auth_upload_stderr_path": None,
            "dotenv_upload_stderr_path": None,
            "remote_commands": [],
            "ssh_command": [],
            "collect_command": [],
            "codex_auth_upload_command": [],
            "claude_auth_upload_command": [],
            "opencode_auth_upload_command": [],
            "dotenv_upload_command": [],
            "hardware_fingerprint": {"hash": f"{worker.run_name}-hash"},
            "errors": [
                "remote ovperf report exitstatus is 1",
                f"remote ovperf report contains {len(tests)} failed test",
            ],
            "remote_report": report,
        }

    def fake_run_remote_host(
        *,
        config,
        host,
        run_name,
        run_id,
        report_dir,
        pytest_args,
        artifact_run_name=None,
    ):
        assigned = selected_nodeids(pytest_args)
        observed.setdefault(run_name, []).extend(assigned)
        worker = remote.WorkerRun(host=host, run_name=run_name, transport="ssh")
        report_path = (
            report_dir
            / "remotes"
            / (artifact_run_name or run_name)
            / "ovperf-report.json"
        )
        if assigned == [test_a]:
            return failed_pytest_result(
                worker=worker,
                report_dir=report_dir,
                report_path=report_path,
                tests=[worker_test(test_a, "failed")],
            )
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_path,
            tests=[worker_test(nodeid, "passed") for nodeid in assigned],
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(*nodeids),
    )
    monkeypatch.setattr(remote, "_run_remote_host", fake_run_remote_host)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            include_localhost=False,
            run_id="run-1",
        ),
        ["tests/perf/test_sample.py"],
    )

    assert exit_code == 1
    assert observed == {"host-a": [test_a, test_b]}
    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert aggregate["distribution"]["workers"] == [
        {"host": "host-a", "run_name": "host-a", "transport": "ssh", "assigned": 2},
    ]
    assert aggregate["summary"] == {"total": 2, "passed": 1, "failed": 1, "skipped": 0}
    assert aggregate["remote_summary"] == {"total": 1, "passed": 0, "failed": 1, "skipped": 0}


def test_run_worker_job_propagates_remote_shutdown(
    tmp_path,
    monkeypatch,
) -> None:
    def fake_run_local_worker(**kwargs):
        raise remote.RemoteShutdownRequested(130)

    monkeypatch.setattr(remote, "_run_local_worker", fake_run_local_worker)
    job = remote.WorkerJob(
        worker=remote.WorkerRun(
            host="localhost",
            run_name="local",
            transport="local",
        ),
        assigned_nodeids=("tests/perf/test_sample.py::test_local",),
        pytest_args=("tests/perf/test_sample.py::test_local",),
        assignment_index=1,
    )

    with pytest.raises(remote.RemoteShutdownRequested) as exc_info:
        remote._run_worker_job(
            job,
            config=remote.RemoteRunConfig(
                hosts=("host-a",),
                report_dir=tmp_path / "results",
            ),
            report_dir=tmp_path / "results",
            run_id="run-1",
        )

    assert exc_info.value.exit_code == 130


def test_run_worker_job_deletes_workspace_archive_on_failure(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"

    def _seed_archive() -> Path:
        path = (
            report_dir / "remotes" / "local" / "_ovperf_remote" / "workspace.tar.gz"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"tarball")
        return path

    job = remote.WorkerJob(
        worker=remote.WorkerRun(
            host="localhost",
            run_name="local",
            transport="ssh",
        ),
        assigned_nodeids=("tests/perf/test_sample.py::test_local",),
        pytest_args=("tests/perf/test_sample.py::test_local",),
        assignment_index=1,
    )
    config = remote.RemoteRunConfig(hosts=("host-a",), report_dir=report_dir)

    def _run(outcome: str | None, *, raise_exc: bool) -> None:
        class _Backend:
            def run_job(self, job, *, config, report_dir, run_id):
                if raise_exc:
                    raise RuntimeError("boom")
                report = {"tests": [{"nodeid": nodeid} for nodeid in job.assigned_nodeids]}
                return {"outcome": outcome, "remote_report": report}

        monkeypatch.setattr(remote, "get_executor", lambda name: _Backend())
        remote._run_worker_job(
            job, config=config, report_dir=report_dir, run_id="run-1"
        )

    # Failed outcome -> deleted.
    archive = _seed_archive()
    _run("failed", raise_exc=False)
    assert not archive.exists()

    # Passed outcome -> kept for debugging.
    archive = _seed_archive()
    _run("passed", raise_exc=False)
    assert archive.exists()

    # Exception at any point -> deleted.
    archive = _seed_archive()
    with pytest.raises(RuntimeError):
        _run(None, raise_exc=True)
    assert not archive.exists()


def test_run_remote_perf_tests_uploads_and_sources_dotenv(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "OMNI_USER=remote-user\n"
        "OMNI_PASS='secret value'\n"
        "NVIDIA_API_KEY='switchyard secret'\n"
        "UV_AUTH_LOGIN_USERNAME=artifact-user\n"
        "UV_AUTH_LOGIN_PASSWORD='artifact secret'\n",
        encoding="utf-8",
    )
    observed = {"order": []}

    def fake_upload_remote_dotenv(
        *,
        config,
        host,
        payload,
        remote_dotenv_path,
        report_dir,
        metadata_dir,
    ):
        observed["upload"] = {
            "host": host,
            "payload": payload,
            "remote_dotenv_path": remote_dotenv_path,
        }
        stderr_path = metadata_dir / "dotenv-upload-stderr.txt"
        stderr_path.write_text("", encoding="utf-8")
        return remote.RemoteDotenvUploadResult(
            command=("ssh", host, "cat"),
            returncode=0,
            stderr_path=remote._report_path(report_dir, stderr_path),
        )

    def fake_run_ssh_command(command, *, timeout):
        if "ovperf-remote.env" in command[-1]:
            observed["order"].append("run")
        observed["run_command"] = tuple(command)
        return remote.RemoteCommandResult(
            command=tuple(command),
            returncode=0,
            duration=0.1,
            stdout="",
            stderr="",
        )

    def fake_collect_remote_report(
        *,
        config,
        host,
        remote_report_dir,
        report_dir,
        destination,
        metadata_dir,
    ):
        observed["order"].append("collect")
        (destination / "ovperf-report.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "exitstatus": 0,
                    "summary": {"total": 0, "passed": 0, "failed": 0, "skipped": 0},
                    "tests": _assigned_tests(),
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return remote.RemoteCollectResult(
            command=("ssh", host, "tar"),
            returncode=0,
            stderr_path=None,
            archive_path=None,
        )

    def fake_run_local_worker(*, config, worker, report_dir, pytest_args):
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir / "local" / worker.run_name / "ovperf-report.json",
            tests=_assigned_tests(),
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(
            "tests/perf/test_sample.py::test_local",
            "tests/perf/test_sample.py::test_remote",
        ),
    )
    monkeypatch.setattr(remote, "_run_local_worker", fake_run_local_worker)
    _patch_successful_workspace_sync(monkeypatch)
    _patch_successful_preflight(monkeypatch)
    monkeypatch.setattr(remote, "_upload_remote_dotenv", fake_upload_remote_dotenv)
    monkeypatch.setattr(
        remote, "_cleanup_remote_agent_homes", lambda config, owned, **kwargs: observed.update(removed=dict(owned))
    )
    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)
    monkeypatch.setattr(remote, "_collect_remote_report", fake_collect_remote_report)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            remote_workdir="/repo",
            dotenv_files=(dotenv_file,),
            run_id="run-1",
        ),
        [],
    )

    assert exit_code == 0
    assert "OMNI_USER=remote-user" in observed["upload"]["payload"]
    assert "OMNI_PASS='secret value'" in observed["upload"]["payload"]
    assert "NVIDIA_API_KEY='switchyard secret'" in observed["upload"]["payload"]
    assert "UV_AUTH_LOGIN_USERNAME=artifact-user" in observed["upload"]["payload"]
    assert "UV_AUTH_LOGIN_PASSWORD='artifact secret'" in observed["upload"]["payload"]
    assert observed["upload"]["remote_dotenv_path"] == (
        "/tmp/ovperf-remote-runs/run-1/.host-a-private/ovperf-remote.env"
    )
    remote_script = observed["run_command"][-1]
    assert ". /tmp/ovperf-remote-runs/run-1/.host-a-private/ovperf-remote.env" in remote_script
    # ovperf.remote logs in to no package index, whatever the .env holds; an executor that needs a
    # login supplies it. Without an executor prelude the account's own uv credential store is kept.
    assert "uv auth login" not in remote_script
    assert "UV_CREDENTIALS_DIR" not in remote_script
    assert "&& { OVPERF_REMOTE_TOOLS_DIR=" in remote_script
    assert "$OVPERF_REMOTE_TOOLS_DIR/npm/bin" in remote_script
    assert "$OVPERF_REMOTE_TOOLS_DIR/node-current/bin" in remote_script
    assert "unset OVPERF_SSH_HOSTS OVPERF_SSH_HOSTS_FILE" in remote_script
    assert "export OVPERF_DISABLE_DOTENV_CONFIG=1" in remote_script
    assert "rm -f /tmp/ovperf-remote-runs/run-1/.host-a-private/ovperf-remote.env" in remote_script
    assert (
        "rmdir /tmp/ovperf-remote-runs/run-1/.host-a-private 2>/dev/null || true"
        in remote_script
    )
    assert "secret value" not in remote_script
    assert "switchyard secret" not in remote_script
    assert "artifact secret" not in remote_script
    assert observed["order"] == ["run", "collect"]
    # The folder that held the .env goes when the run ends, also with OVPERF_REMOTE_TMP_CLEANUP=0 (set for this suite).
    assert observed["removed"] == {"host-a": ["/tmp/ovperf-remote-runs/run-1/.host-a-private"]}
    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    run = next(run for run in aggregate["remote_runs"] if run["transport"] == "ssh")
    assert run["dotenv_upload_stderr_path"] == "remotes/host-a/_ovperf_remote/dotenv-upload-stderr.txt"
    assert run["dotenv_upload_command"] == ["ssh", "host-a", "cat"]


def test_run_remote_perf_tests_uploads_agent_auth_before_remote_command(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    codex_auth = tmp_path / "auth.json"
    codex_auth.write_text('{"token":"secret"}\n', encoding="utf-8")
    claude_auth = tmp_path / ".credentials.json"
    claude_auth.write_text('{"token":"secret"}\n', encoding="utf-8")
    opencode_auth = tmp_path / "opencode-auth.json"
    opencode_auth.write_text('{"nvidia-inference":{"token":"secret"}}\n', encoding="utf-8")
    observed = {"order": []}

    def fake_upload_remote_codex_auth(*, config, host, report_dir, metadata_dir, agent_home):
        assert agent_home == "/tmp/ovperf-remote-runs/run-1/.agent-home"
        observed["order"].append("codex-auth")
        observed["codex_auth_files"] = config.codex_auth_files
        stderr_path = metadata_dir / "codex-auth-upload-stderr.txt"
        stderr_path.write_text("", encoding="utf-8")
        return remote.RemoteCodexAuthUploadResult(
            command=("ssh", host, "tar -xzf -"),
            returncode=0,
            stderr_path=remote._report_path(report_dir, stderr_path),
        )

    def fake_upload_remote_claude_auth(*, config, host, report_dir, metadata_dir, agent_home):
        assert agent_home == "/tmp/ovperf-remote-runs/run-1/.agent-home"
        observed["order"].append("claude-auth")
        observed["claude_auth_files"] = config.claude_auth_files
        stderr_path = metadata_dir / "claude-auth-upload-stderr.txt"
        stderr_path.write_text("", encoding="utf-8")
        return remote.RemoteClaudeAuthUploadResult(
            command=("ssh", host, "tar -xzf - claude"),
            returncode=0,
            stderr_path=remote._report_path(report_dir, stderr_path),
        )

    def fake_upload_remote_opencode_auth(*, config, host, report_dir, metadata_dir, agent_home):
        assert agent_home == "/tmp/ovperf-remote-runs/run-1/.agent-home"
        observed["order"].append("opencode-auth")
        observed["opencode_auth_files"] = config.opencode_auth_files
        stderr_path = metadata_dir / "opencode-auth-upload-stderr.txt"
        stderr_path.write_text("", encoding="utf-8")
        return remote.RemoteOpencodeAuthUploadResult(
            command=("ssh", host, "tar -xzf - opencode"),
            returncode=0,
            stderr_path=remote._report_path(report_dir, stderr_path),
        )

    def fake_run_ssh_command(command, *, timeout):
        observed["order"].append("run")
        observed["run_command"] = tuple(command)
        return remote.RemoteCommandResult(
            command=tuple(command),
            returncode=0,
            duration=0.1,
            stdout="",
            stderr="",
        )

    def fake_collect_remote_report(
        *,
        config,
        host,
        remote_report_dir,
        report_dir,
        destination,
        metadata_dir,
    ):
        (destination / "ovperf-report.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "exitstatus": 0,
                    "summary": {"total": 0, "passed": 0, "failed": 0, "skipped": 0},
                    "tests": _assigned_tests(),
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return remote.RemoteCollectResult(
            command=("ssh", host, "tar"),
            returncode=0,
            stderr_path=None,
            archive_path=None,
        )

    def fake_run_local_worker(*, config, worker, report_dir, pytest_args):
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir / "local" / worker.run_name / "ovperf-report.json",
            tests=_assigned_tests(),
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(
            "tests/perf/test_sample.py::test_local",
            "tests/perf/test_prompt.py::test_codex_prompt",
        ),
    )
    monkeypatch.setattr(remote, "_run_local_worker", fake_run_local_worker)
    _patch_successful_workspace_sync(monkeypatch)
    _patch_successful_preflight(monkeypatch)
    monkeypatch.setattr(remote, "_upload_remote_codex_auth", fake_upload_remote_codex_auth)
    monkeypatch.setattr(remote, "_upload_remote_claude_auth", fake_upload_remote_claude_auth)
    monkeypatch.setattr(
        remote,
        "_upload_remote_opencode_auth",
        fake_upload_remote_opencode_auth,
    )
    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)
    monkeypatch.setattr(
        remote, "_cleanup_remote_agent_homes", lambda config, owned, **kwargs: observed.update(removed=dict(owned))
    )
    monkeypatch.setattr(remote, "_probe_remote_home", lambda config, host: None)
    monkeypatch.setattr(remote, "_collect_remote_report", fake_collect_remote_report)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            remote_workdir="/repo",
            codex_auth_files=(codex_auth,),
            claude_auth_files=(claude_auth,),
            opencode_auth_files=(opencode_auth,),
            run_id="run-1",
        ),
        [],
    )

    assert exit_code == 0
    assert observed["order"] == ["codex-auth", "claude-auth", "opencode-auth", "run"]
    assert observed["codex_auth_files"] == (codex_auth,)
    assert observed["claude_auth_files"] == (claude_auth,)
    assert observed["opencode_auth_files"] == (opencode_auth,)
    # The job's tools are pointed at the run's private folder; the account's own folders are not named.
    remote_script = observed["run_command"][-1]
    agent_home = "/tmp/ovperf-remote-runs/run-1/.agent-home"
    assert (
        f"export CODEX_HOME={agent_home}/codex CLAUDE_CONFIG_DIR={agent_home}/claude "
        f"OPENCODE_CONFIG_DIR={agent_home}/opencode-config && "
    ) in remote_script
    assert "export HOME" not in remote_script and "XDG_CONFIG_HOME=" not in remote_script
    assert "XDG_DATA_HOME=" not in remote_script
    # The run removes the folder when it ends, also with OVPERF_REMOTE_TMP_CLEANUP=0 (set for this suite).
    assert {host: set(paths) for host, paths in observed["removed"].items()} == {"host-a": {agent_home}}
    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    run = next(run for run in aggregate["remote_runs"] if run["transport"] == "ssh")
    assert run["codex_auth_upload_stderr_path"] == (
        "remotes/host-a/_ovperf_remote/codex-auth-upload-stderr.txt"
    )
    assert run["claude_auth_upload_stderr_path"] == (
        "remotes/host-a/_ovperf_remote/claude-auth-upload-stderr.txt"
    )
    assert run["opencode_auth_upload_stderr_path"] == (
        "remotes/host-a/_ovperf_remote/opencode-auth-upload-stderr.txt"
    )
    assert run["codex_auth_upload_command"] == ["ssh", "host-a", "tar -xzf -"]
    assert run["claude_auth_upload_command"] == ["ssh", "host-a", "tar -xzf - claude"]
    assert run["opencode_auth_upload_command"] == [
        "ssh",
        "host-a",
        "tar -xzf - opencode",
    ]
    command = json.loads(
        (report_dir / "remotes/host-a/_ovperf_remote/remote-command.json").read_text(
            encoding="utf-8"
        )
    )
    assert command["remote_agent_home_dir"] == run["remote_agent_home_dir"] == agent_home
    assert command["remote_codex_auth_source_paths"] == [codex_auth.as_posix()]
    assert command["ssh_codex_auth_upload_command"] == ["ssh", "host-a", "tar -xzf -"]
    assert command["remote_claude_auth_source_paths"] == [claude_auth.as_posix()]
    assert command["ssh_claude_auth_upload_command"] == ["ssh", "host-a", "tar -xzf - claude"]
    assert command["remote_opencode_auth_source_paths"] == [opencode_auth.as_posix()]
    assert command["ssh_opencode_auth_upload_command"] == [
        "ssh",
        "host-a",
        "tar -xzf - opencode",
    ]


def test_run_remote_perf_tests_fails_when_remote_report_failed(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"

    def fake_run_ssh_command(command, *, timeout):
        return remote.RemoteCommandResult(
            command=tuple(command),
            returncode=0,
            duration=0.1,
            stdout="",
            stderr="",
        )

    def fake_collect_remote_report(
        *,
        config,
        host,
        remote_report_dir,
        report_dir,
        destination,
        metadata_dir,
    ):
        (destination / "ovperf-report.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "exitstatus": 1,
                    "summary": {"total": 1, "passed": 0, "failed": 1, "skipped": 0},
                    "tests": [
                        {
                            "nodeid": "tests/perf/test_sample.py::test_case",
                            "name": "test_case",
                            "outcome": "failed",
                            "failure_reason": "OpenCode remote job deadline expired",
                            "duration": 0.1,
                            "phases": [],
                            "metrics": [],
                            "artifacts": [
                                {
                                    "name": name,
                                    "path": f"artifacts/test_node/{name}",
                                    "source": "test",
                                }
                                for name in (
                                    "switchyard_opencode_session_export.json",
                                    "switchyard_opencode_lifecycle.json",
                                    "optimization_report.json",
                                    "harness_remeasure.json",
                                )
                            ],
                        }
                    ],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return remote.RemoteCollectResult(
            command=("ssh", host, "tar"),
            returncode=0,
            stderr_path=None,
            archive_path=None,
        )

    def fake_run_local_worker(*, config, worker, report_dir, pytest_args):
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir / "local" / worker.run_name / "ovperf-report.json",
            tests=_assigned_tests(),
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(
            "tests/perf/test_sample.py::test_local",
            "tests/perf/test_sample.py::test_case",
        ),
    )
    monkeypatch.setattr(remote, "_run_local_worker", fake_run_local_worker)
    _patch_successful_workspace_sync(monkeypatch)
    _patch_successful_preflight(monkeypatch)
    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)
    monkeypatch.setattr(remote, "_collect_remote_report", fake_collect_remote_report)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            remote_workdir="/repo",
            run_id="run-1",
        ),
        [],
    )

    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert exit_code == 1
    assert aggregate["summary"] == {"total": 2, "passed": 1, "failed": 1, "skipped": 0}
    assert aggregate["remote_summary"] == {"total": 2, "passed": 1, "failed": 1, "skipped": 0}
    run = next(run for run in aggregate["remote_runs"] if run["transport"] == "ssh")
    assert run["outcome"] == "failed"
    assert run["errors"] == [
        "remote ovperf report exitstatus is 1",
        "remote ovperf report contains 1 failed test",
    ]
    [test] = [test for test in aggregate["tests"] if test["worker_transport"] == "ssh"]
    assert test["outcome"] == "failed"
    assert test["failure_reason"] == "OpenCode remote job deadline expired"
    assert [artifact["path"] for artifact in test["artifacts"]] == [
        "remotes/host-a/artifacts/test_node/switchyard_opencode_session_export.json",
        "remotes/host-a/artifacts/test_node/switchyard_opencode_lifecycle.json",
        "remotes/host-a/artifacts/test_node/optimization_report.json",
        "remotes/host-a/artifacts/test_node/harness_remeasure.json",
    ]


def test_run_remote_perf_tests_fails_when_report_is_missing(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"

    def fake_run_ssh_command(command, *, timeout):
        return remote.RemoteCommandResult(
            command=tuple(command),
            returncode=2,
            duration=0.1,
            stdout="",
            stderr="failed\n",
        )

    def fake_collect_remote_report(
        *,
        config,
        host,
        remote_report_dir,
        report_dir,
        destination,
        metadata_dir,
    ):
        collect_stderr = metadata_dir / "collect-stderr.txt"
        collect_stderr.write_text("missing\n", encoding="utf-8")
        return remote.RemoteCollectResult(
            command=("ssh", host, "tar"),
            returncode=1,
            stderr_path=remote._report_path(report_dir, collect_stderr),
            archive_path=None,
        )

    def fake_run_local_worker(*, config, worker, report_dir, pytest_args):
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir / "local" / worker.run_name / "ovperf-report.json",
            tests=_assigned_tests(),
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(
            "tests/perf/test_sample.py::test_local",
            "tests/perf/test_sample.py::test_remote",
        ),
    )
    monkeypatch.setattr(remote, "_run_local_worker", fake_run_local_worker)
    _patch_successful_workspace_sync(monkeypatch)
    _patch_successful_preflight(monkeypatch)
    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)
    monkeypatch.setattr(remote, "_collect_remote_report", fake_collect_remote_report)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            remote_workdir="/repo",
            run_id="run-1",
        ),
        [],
    )

    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert exit_code == 1
    assert aggregate["summary"] == {"total": 1, "passed": 1, "failed": 0, "skipped": 0}
    assert aggregate["remote_summary"] == {"total": 2, "passed": 1, "failed": 1, "skipped": 0}
    run = next(run for run in aggregate["remote_runs"] if run["transport"] == "ssh")
    assert run["outcome"] == "failed"
    assert run["report_path"] is None
    assert run["errors"] == [
        "remote ovperf exited with 2",
        "remote report collection exited with 1",
        f"No remote ovperf report found at {(report_dir / 'remotes' / 'host-a' / 'ovperf-report.json').as_posix()}",
    ]


def test_run_remote_perf_tests_fails_when_workspace_sync_fails(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"

    def fake_sync_remote_workspace(
        *,
        config,
        host,
        remote_workdir,
        report_dir,
        metadata_dir,
    ):
        archive_path = metadata_dir / "workspace.tar.gz"
        stdout_path = metadata_dir / "workspace-sync-stdout.txt"
        stderr_path = metadata_dir / "workspace-sync-stderr.txt"
        archive_path.write_bytes(b"fake workspace archive")
        stdout_path.write_text("", encoding="utf-8")
        stderr_path.write_text("tar: command not found\n", encoding="utf-8")
        return remote.RemoteWorkspaceSyncResult(
            command=("ssh", host, "tar"),
            returncode=127,
            archive_path=remote._report_path(report_dir, archive_path),
            stdout_path=remote._report_path(report_dir, stdout_path),
            stderr_path=remote._report_path(report_dir, stderr_path),
        )

    def fake_run_remote_preflight(**kwargs):
        raise AssertionError("preflight should not start after workspace sync failure")

    def fake_run_local_worker(*, config, worker, report_dir, pytest_args):
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir / "local" / worker.run_name / "ovperf-report.json",
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(
            "tests/perf/test_sample.py::test_local",
            "tests/perf/test_sample.py::test_remote",
        ),
    )
    monkeypatch.setattr(remote, "_run_local_worker", fake_run_local_worker)
    _patch_successful_gpu_preflight(monkeypatch)
    # Shared setup probes the remote $HOME over ssh before the sync it stubs
    # below; unstubbed, that is a real connection attempt to "host-a".
    monkeypatch.setattr(remote, "_probe_remote_home", lambda config, host: None)
    monkeypatch.setattr(remote, "_sync_remote_workspace", fake_sync_remote_workspace)
    monkeypatch.setattr(remote, "_run_remote_preflight", fake_run_remote_preflight)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            remote_workdir="/repo",
            run_id="run-1",
        ),
        [],
    )

    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert exit_code == 1
    run = next(run for run in aggregate["remote_runs"] if run["transport"] == "ssh")
    assert run["outcome"] == "failed"
    assert run["exitstatus"] == 127
    assert run["workspace_sync_archive_path"] == "remotes/host-a/_ovperf_remote/workspace.tar.gz"
    assert run["workspace_sync_stderr_path"] == "remotes/host-a/_ovperf_remote/workspace-sync-stderr.txt"
    assert run["errors"] == [
        "remote workspace sync exited with 127",
        "remote workspace sync stderr: tar: command not found",
    ]


def test_run_remote_perf_tests_fails_when_preflight_fails(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"

    def fake_run_remote_preflight(
        *,
        config,
        host,
        remote_workdir,
        remote_report_dir,
        report_dir,
        metadata_dir,
        install_agent_tools=True,
    ):
        script_path = metadata_dir / "remote-preflight.sh"
        stdout_path = metadata_dir / "preflight-stdout.txt"
        stderr_path = metadata_dir / "preflight-stderr.txt"
        script_path.write_text(remote.REMOTE_PREFLIGHT_SCRIPT, encoding="utf-8")
        stdout_path.write_text("", encoding="utf-8")
        stderr_path.write_text(
            "ovperf preflight: remote workdir is missing synced ovperf project: /repo/pyproject.toml\n",
            encoding="utf-8",
        )
        return remote.RemotePreflightResult(
            command=("ssh", host, "sh -s"),
            returncode=10,
            script_path=remote._report_path(report_dir, script_path),
            stdout_path=remote._report_path(report_dir, stdout_path),
            stderr_path=remote._report_path(report_dir, stderr_path),
        )

    def fake_run_ssh_command(command, *, timeout):
        raise AssertionError("remote ovperf should not start after preflight failure")

    def fake_run_local_worker(*, config, worker, report_dir, pytest_args):
        return _passed_worker_result(
            worker=worker,
            report_dir=report_dir,
            report_path=report_dir / "local" / worker.run_name / "ovperf-report.json",
            tests=_assigned_tests(),
        )

    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda pytest_args: _collection_result(
            "tests/perf/test_sample.py::test_local",
            "tests/perf/test_sample.py::test_remote",
        ),
    )
    monkeypatch.setattr(remote, "_run_local_worker", fake_run_local_worker)
    _patch_successful_gpu_preflight(monkeypatch)
    _patch_successful_workspace_sync(monkeypatch)
    monkeypatch.setattr(remote, "_run_remote_preflight", fake_run_remote_preflight)
    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)
    monkeypatch.setattr(remote, "_probe_remote_home", lambda config, host: None)

    exit_code = remote.run_remote_perf_tests(
        remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            remote_workdir="/repo",
            run_id="run-1",
        ),
        [],
    )

    aggregate = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    assert exit_code == 1
    assert aggregate["remote_summary"] == {"total": 2, "passed": 1, "failed": 1, "skipped": 0}
    run = next(run for run in aggregate["remote_runs"] if run["transport"] == "ssh")
    assert run["outcome"] == "failed"
    assert run["exitstatus"] == 10
    assert run["errors"] == ["remote preflight exited with 10"]
    assert run["preflight_script_path"] == "remotes/host-a/_ovperf_remote/remote-preflight.sh"
    assert run["preflight_stderr_path"] == "remotes/host-a/_ovperf_remote/preflight-stderr.txt"
    assert "missing synced ovperf project" in (
        report_dir / run["preflight_stderr_path"]
    ).read_text(encoding="utf-8")


def test_agentic_remote_auth_failure_stops_before_workload(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    _patch_successful_gpu_preflight(monkeypatch)
    _patch_successful_tool_preflight(monkeypatch)
    _patch_successful_workspace_sync(monkeypatch)
    monkeypatch.setattr(remote, "_probe_remote_home", lambda config, host: None)
    monkeypatch.setattr(remote, "_create_remote_gtl_private_root", lambda config, host: "/tmp/ovperf-gtl-test")

    def fake_upload_remote_codex_auth(*, host, report_dir, metadata_dir, **_kwargs):
        stderr_path = metadata_dir / "codex-auth-upload-stderr.txt"
        stderr_path.write_text("permission denied\n", encoding="utf-8")
        return remote.RemoteCodexAuthUploadResult(
            command=("ssh", host, "tar -xzf -"),
            returncode=23,
            stderr_path=remote._report_path(report_dir, stderr_path),
        )

    def must_not_run(*_args, **_kwargs):
        raise AssertionError("workload must not start after agent auth failure")

    monkeypatch.setattr(
        remote, "_upload_remote_codex_auth", fake_upload_remote_codex_auth
    )
    monkeypatch.setattr(remote, "_upload_remote_claude_auth", must_not_run)
    monkeypatch.setattr(remote, "_upload_remote_opencode_auth", must_not_run)
    monkeypatch.setattr(remote, "_upload_remote_dotenv", must_not_run)
    monkeypatch.setattr(remote, "_run_ssh_command", must_not_run)

    result = remote._run_remote_host_attempt(
        config=remote.RemoteRunConfig(
            hosts=(),
            report_dir=report_dir,
            executor_type="gtl",
            remote_workdir="/repo",
            run_id="run-1",
        ),
        host="benchuser@10.0.0.5",
        run_name="gtl-worker",
        run_id="run-1",
        report_dir=report_dir,
        pytest_args=("tests/perf/test_sample.py",),
        steps=(
            remote.StepName.PROVISION,
            remote.StepName.SYNC,
            remote.StepName.RUN,
            remote.StepName.COLLECT,
        ),
    )

    assert result["outcome"] == "failed"
    assert result["exitstatus"] == 23
    assert result["errors"] == ["remote Codex auth upload exited with 23"]
    assert result["remote_commands"] == []


def test_run_remote_preflight_sends_installer_script_over_ssh(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    report_dir = tmp_path / "results"
    metadata_dir = report_dir / "remotes" / "host-a" / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)
    observed = {}

    def fake_run_ssh_command(command, *, timeout, input_text=None):
        observed["command"] = tuple(command)
        observed["input_text"] = input_text
        observed["timeout"] = timeout
        return remote.RemoteCommandResult(
            command=tuple(command),
            returncode=0,
            duration=0.1,
            stdout=f"codex-cli {remote.DEFAULT_REMOTE_CODEX_VERSION}\n",
            stderr="",
        )

    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)

    result = remote._run_remote_preflight(
        config=remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            remote_workdir="/repo",
            ssh_command="ssh -F /tmp/ssh_config",
            ssh_options=("-oBatchMode=yes",),
            ssh_collect_timeout_seconds=0.25,
        ),
        host="host-a",
        remote_workdir="/repo",
        report_dir=report_dir,
        metadata_dir=metadata_dir,
    )

    assert observed["command"] == (
        "ssh",
        "-F",
        "/tmp/ssh_config",
        "-oBatchMode=yes",
        "host-a",
        (
            "sh -s -- /repo "
            f"{remote.DEFAULT_REMOTE_NODE_VERSION} "
            f"{remote.DEFAULT_REMOTE_CODEX_VERSION} "
            f"{remote.DEFAULT_REMOTE_CLAUDE_VERSION} "
            f"{remote.DEFAULT_REMOTE_OPENCODE_VERSION} "
            f"{remote.DEFAULT_REMOTE_PI_VERSION} "
            "true"
        ),
    )
    assert observed["input_text"] == remote.REMOTE_PREFLIGHT_SCRIPT
    assert observed["timeout"] == 0.25
    output = capsys.readouterr().out
    assert "== ovperf SSH preflight command line: ssh -F /tmp/ssh_config" in output
    assert result.returncode == 0
    assert result.script_path == "remotes/host-a/_ovperf_remote/remote-preflight.sh"
    assert (report_dir / result.script_path).read_text(encoding="utf-8") == remote.REMOTE_PREFLIGHT_SCRIPT
    assert (report_dir / result.stdout_path).read_text(encoding="utf-8") == (
        f"codex-cli {remote.DEFAULT_REMOTE_CODEX_VERSION}\n"
    )


def test_upload_remote_codex_auth_sends_private_archive(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    metadata_dir = report_dir / "remotes" / "host-a" / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)
    codex_home = tmp_path / "codex"
    codex_home.mkdir()
    auth_path = codex_home / "auth.json"
    config_path = codex_home / "config.toml"
    auth_path.write_text('{"token":"secret-token"}\n', encoding="utf-8")
    config_path.write_text("model = 'gpt-test'\n", encoding="utf-8")
    observed = {}

    def fake_run(command, **kwargs):
        observed["command"] = tuple(command)
        observed["input"] = kwargs["input"]
        observed["stdout"] = kwargs["stdout"]
        observed["timeout"] = kwargs["timeout"]
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=b"",
            stderr=b"",
        )

    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess", fake_run)

    result = remote._upload_remote_codex_auth(
        config=remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            ssh_command="ssh -F /tmp/ssh_config",
            ssh_options=("-oBatchMode=yes",),
            ssh_collect_timeout_seconds=0.25,
            codex_auth_files=(auth_path, config_path),
        ),
        host="host-a",
        report_dir=report_dir,
        metadata_dir=metadata_dir,
        agent_home="/r/run-1/.agent-home",
    )

    assert observed["command"] == (
        "ssh",
        "-F",
        "/tmp/ssh_config",
        "-oBatchMode=yes",
        "host-a",
        remote._agent_home_upload_script(
            "/r/run-1/.agent-home", remote._remote_codex_auth_upload_script("/r/run-1/.agent-home")
        ),
    )
    assert observed["stdout"] == subprocess.DEVNULL
    assert observed["timeout"] == 0.25
    with tarfile.open(fileobj=io.BytesIO(observed["input"]), mode="r:gz") as archive:
        members = {member.name: member for member in archive.getmembers()}
        assert set(members) == {"auth.json", "config.toml"}
        assert members["auth.json"].mode == 0o600
        assert members["config.toml"].mode == 0o600
        assert archive.extractfile("auth.json").read() == b'{"token":"secret-token"}\n'
        assert archive.extractfile("config.toml").read() == b"model = 'gpt-test'\n"
    assert result.returncode == 0
    assert result.stderr_path == "remotes/host-a/_ovperf_remote/codex-auth-upload-stderr.txt"
    assert (report_dir / result.stderr_path).read_text(encoding="utf-8") == ""


def test_upload_remote_claude_auth_sends_private_archive(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    metadata_dir = report_dir / "remotes" / "host-a" / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)
    claude_home = tmp_path / "home"
    claude_config_dir = claude_home / ".claude"
    claude_config_dir.mkdir(parents=True)
    credentials_path = claude_config_dir / ".credentials.json"
    settings_path = claude_config_dir / "settings.json"
    home_config_path = claude_home / ".claude.json"
    credentials_path.write_text('{"token":"secret-token"}\n', encoding="utf-8")
    settings_path.write_text('{"permissionMode":"acceptEdits"}\n', encoding="utf-8")
    home_config_path.write_text('{"projects":{}}\n', encoding="utf-8")
    observed = {}

    def fake_run(command, **kwargs):
        observed["command"] = tuple(command)
        observed["input"] = kwargs["input"]
        observed["stdout"] = kwargs["stdout"]
        observed["timeout"] = kwargs["timeout"]
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=b"",
            stderr=b"",
        )

    monkeypatch.setenv("HOME", str(claude_home))
    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess", fake_run)

    result = remote._upload_remote_claude_auth(
        config=remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            ssh_command="ssh -F /tmp/ssh_config",
            ssh_options=("-oBatchMode=yes",),
            ssh_collect_timeout_seconds=0.25,
            claude_auth_files=(
                credentials_path,
                settings_path,
                home_config_path,
            ),
        ),
        host="host-a",
        report_dir=report_dir,
        metadata_dir=metadata_dir,
        agent_home="/r/run-1/.agent-home",
    )

    assert observed["command"] == (
        "ssh",
        "-F",
        "/tmp/ssh_config",
        "-oBatchMode=yes",
        "host-a",
        remote._agent_home_upload_script(
            "/r/run-1/.agent-home", remote._remote_claude_auth_upload_script("/r/run-1/.agent-home")
        ),
    )
    assert observed["stdout"] == subprocess.DEVNULL
    assert observed["timeout"] == 0.25
    with tarfile.open(fileobj=io.BytesIO(observed["input"]), mode="r:gz") as archive:
        members = {member.name: member for member in archive.getmembers()}
        assert set(members) == {
            ".claude/.credentials.json",
            ".claude/settings.json",
            ".claude.json",
        }
        assert members[".claude/.credentials.json"].mode == 0o600
        assert members[".claude/settings.json"].mode == 0o600
        assert members[".claude.json"].mode == 0o600
        assert archive.extractfile(".claude/.credentials.json").read() == (
            b'{"token":"secret-token"}\n'
        )
        assert archive.extractfile(".claude/settings.json").read() == (
            b'{"permissionMode":"acceptEdits"}\n'
        )
        assert archive.extractfile(".claude.json").read() == b'{"projects":{}}\n'
    assert result.returncode == 0
    assert result.stderr_path == "remotes/host-a/_ovperf_remote/claude-auth-upload-stderr.txt"
    assert (report_dir / result.stderr_path).read_text(encoding="utf-8") == ""


def test_upload_remote_opencode_auth_sends_private_archive(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    metadata_dir = report_dir / "remotes" / "host-a" / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)
    opencode_config_root = tmp_path / "xdg-config"
    opencode_data_root = tmp_path / "xdg-data"
    opencode_config_dir = opencode_config_root / "opencode"
    opencode_data_dir = opencode_data_root / "opencode"
    opencode_config_dir.mkdir(parents=True)
    opencode_data_dir.mkdir(parents=True)
    config_path = opencode_config_dir / "opencode.json"
    tui_path = opencode_config_dir / "tui.json"
    auth_path = opencode_data_dir / "auth.json"
    explicit_config_path = tmp_path / "custom-opencode.json"
    explicit_tui_path = tmp_path / "custom-tui.json"
    config_path.write_text('{"model":"global"}\n', encoding="utf-8")
    tui_path.write_text('{"theme":"global"}\n', encoding="utf-8")
    explicit_config_path.write_text(
        '{"model":"nvidia-inference/test"}\n',
        encoding="utf-8",
    )
    explicit_tui_path.write_text('{"theme":"opencode"}\n', encoding="utf-8")
    auth_path.write_text(
        '{"nvidia-inference":{"token":"secret-token"}}\n',
        encoding="utf-8",
    )
    observed = {}

    def fake_run(command, **kwargs):
        observed["command"] = tuple(command)
        observed["input"] = kwargs["input"]
        observed["stdout"] = kwargs["stdout"]
        observed["timeout"] = kwargs["timeout"]
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=b"",
            stderr=b"",
        )

    monkeypatch.setenv("XDG_CONFIG_HOME", str(opencode_config_root))
    monkeypatch.setenv("XDG_DATA_HOME", str(opencode_data_root))
    monkeypatch.setenv("OPENCODE_CONFIG", str(explicit_config_path))
    monkeypatch.setenv("OPENCODE_TUI_CONFIG", str(explicit_tui_path))
    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess", fake_run)

    result = remote._upload_remote_opencode_auth(
        config=remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            ssh_command="ssh -F /tmp/ssh_config",
            ssh_options=("-oBatchMode=yes",),
            ssh_collect_timeout_seconds=0.25,
            opencode_auth_files=(
                config_path,
                tui_path,
                auth_path,
                explicit_config_path,
                explicit_tui_path,
            ),
        ),
        host="host-a",
        report_dir=report_dir,
        metadata_dir=metadata_dir,
        agent_home="/r/run-1/.agent-home",
    )

    assert observed["command"] == (
        "ssh",
        "-F",
        "/tmp/ssh_config",
        "-oBatchMode=yes",
        "host-a",
        remote._agent_home_upload_script(
            "/r/run-1/.agent-home", remote._remote_opencode_auth_upload_script("/r/run-1/.agent-home")
        ),
    )
    assert observed["stdout"] == subprocess.DEVNULL
    assert observed["timeout"] == 0.25
    with tarfile.open(fileobj=io.BytesIO(observed["input"]), mode="r:gz") as archive:
        members = {member.name: member for member in archive.getmembers()}
        assert set(members) == {
            ".config/opencode/opencode.json",
            ".config/opencode/tui.json",
            ".local/share/opencode/auth.json",
        }
        assert members[".config/opencode/opencode.json"].mode == 0o600
        assert members[".config/opencode/tui.json"].mode == 0o600
        assert members[".local/share/opencode/auth.json"].mode == 0o600
        assert archive.extractfile(".config/opencode/opencode.json").read() == (
            b'{"model":"nvidia-inference/test"}\n'
        )
        assert archive.extractfile(".config/opencode/tui.json").read() == (
            b'{"theme":"opencode"}\n'
        )
        assert archive.extractfile(".local/share/opencode/auth.json").read() == (
            b'{"nvidia-inference":{"token":"secret-token"}}\n'
        )
    assert result.returncode == 0
    assert result.stderr_path == "remotes/host-a/_ovperf_remote/opencode-auth-upload-stderr.txt"
    assert (report_dir / result.stderr_path).read_text(encoding="utf-8") == ""


def test_discover_default_claude_auth_files_includes_config_and_home_files(
    tmp_path,
) -> None:
    home = tmp_path / "home"
    claude_config_dir = tmp_path / "claude-config"
    claude_config_dir.mkdir(parents=True)
    home.mkdir()
    credentials_path = claude_config_dir / ".credentials.json"
    settings_path = claude_config_dir / "settings.json"
    home_config_path = home / ".claude.json"
    credentials_path.write_text('{"token":"secret"}\n', encoding="utf-8")
    settings_path.write_text('{"permissionMode":"acceptEdits"}\n', encoding="utf-8")
    home_config_path.write_text('{"projects":{}}\n', encoding="utf-8")

    assert remote.discover_default_claude_auth_files(
        {"HOME": str(home), "CLAUDE_CONFIG_DIR": str(claude_config_dir)}
    ) == (
        credentials_path.resolve(),
        settings_path.resolve(),
        home_config_path.resolve(),
    )


def test_discover_default_claude_auth_files_requires_credentials(
    tmp_path,
) -> None:
    home = tmp_path / "home"
    claude_config_dir = home / ".claude"
    claude_config_dir.mkdir(parents=True)
    home_config_path = home / ".claude.json"
    home_config_path.write_text('{"projects":{}}\n', encoding="utf-8")

    assert remote.discover_default_claude_auth_files({"HOME": str(home)}) == ()


def test_discover_default_opencode_auth_files_includes_config_and_data_files(
    tmp_path,
) -> None:
    config_root = tmp_path / "xdg-config"
    data_root = tmp_path / "xdg-data"
    config_dir = config_root / "opencode"
    data_dir = data_root / "opencode"
    config_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)
    explicit_config = tmp_path / "custom-opencode.json"
    explicit_tui = tmp_path / "custom-tui.json"
    config_path = config_dir / "opencode.json"
    configc_path = config_dir / "opencode.jsonc"
    tui_path = config_dir / "tui.json"
    auth_path = data_dir / "auth.json"
    explicit_config.write_text('{"model":"explicit"}\n', encoding="utf-8")
    explicit_tui.write_text('{"theme":"explicit"}\n', encoding="utf-8")
    config_path.write_text('{"model":"global"}\n', encoding="utf-8")
    configc_path.write_text('{"autoupdate":false}\n', encoding="utf-8")
    tui_path.write_text('{"theme":"opencode"}\n', encoding="utf-8")
    auth_path.write_text('{"token":"secret"}\n', encoding="utf-8")

    assert remote.discover_default_opencode_auth_files(
        {
            "XDG_CONFIG_HOME": str(config_root),
            "XDG_DATA_HOME": str(data_root),
            "OPENCODE_CONFIG": str(explicit_config),
            "OPENCODE_TUI_CONFIG": str(explicit_tui),
        }
    ) == (
        explicit_config.resolve(),
        explicit_tui.resolve(),
        config_path.resolve(),
        configc_path.resolve(),
        tui_path.resolve(),
        auth_path.resolve(),
    )


def test_sync_remote_workspace_creates_remote_workdir_and_uploads_archive(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    report_dir = tmp_path / "results"
    metadata_dir = report_dir / "remotes" / "host-a" / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)
    observed = {}

    def fake_create_workspace_archive(root, archive_path):
        observed["archive_root"] = root
        archive_path.write_bytes(b"workspace archive")

    def fake_stream(command, **kwargs):
        observed["command"] = tuple(command)
        observed["stdin"] = kwargs["archive_path"].read_bytes()
        observed["timeout"] = kwargs["timeout"]
        observed["host"] = kwargs["host"]
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=b"created\n",
            stderr=b"",
        )

    monkeypatch.setattr(remote, "_create_workspace_archive", fake_create_workspace_archive)
    monkeypatch.setattr(remote, "_stream_archive_over_ssh", fake_stream)

    result = remote._sync_remote_workspace(
        config=remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            remote_workdir="/repo",
            ssh_command="ssh -F /tmp/ssh_config",
            ssh_options=("-oBatchMode=yes",),
            ssh_collect_timeout_seconds=0.25,
        ),
        host="host-a",
        remote_workdir="/repo",
        report_dir=report_dir,
        metadata_dir=metadata_dir,
    )

    assert observed["archive_root"] == remote.Path.cwd().resolve()
    assert observed["stdin"] == b"workspace archive"
    assert observed["timeout"] == 0.25
    assert observed["command"] == (
        "ssh",
        "-F",
        "/tmp/ssh_config",
        "-oBatchMode=yes",
        "host-a",
        "workdir=/repo; required=/repo/pyproject.toml; "
        'case "$workdir" in ""|"/"|"."|"..") '
        'echo "ovperf workspace sync: refusing unsafe remote workdir: $workdir" >&2; '
        'exit 16;; esac; home_dir=${HOME:-}; '
        'if [ -n "$home_dir" ] && [ "$workdir" = "$home_dir" ]; then '
        'echo "ovperf workspace sync: refusing remote home as workdir: $workdir" >&2; '
        'exit 16; fi; '
        f'{remote._remote_directory_guard_command("/repo")} && '
        'umask 022 && mkdir -p "$workdir" && '
        '{ [ -e /repo/.ovperf-workspace ] || [ -z "$(ls -A "$workdir")" ] || '
        '{ echo "ovperf workspace sync: refusing to replace the files in $workdir: '
        'ovperf did not create it (no .ovperf-workspace marker); name a new or empty folder" >&2; '
        'exit 17; }; } && '
        'find "$workdir" -mindepth 1 -maxdepth 1 ! -name .ovperf-workspace -exec rm -rf -- {} + && '
        ': > /repo/.ovperf-workspace && '
        'tar -xzf - -C "$workdir" && test -f "$required"',
    )
    output = capsys.readouterr().out
    assert "== ovperf SSH workspace sync command line: ssh -F /tmp/ssh_config" in output
    assert result.returncode == 0
    assert result.archive_path == "remotes/host-a/_ovperf_remote/workspace.tar.gz"
    assert (report_dir / result.stdout_path).read_text(encoding="utf-8") == "created\n"


def test_sync_remote_workspace_does_not_upload_after_deadline(tmp_path, monkeypatch):
    report_dir = tmp_path / "results"
    metadata_dir = report_dir / "metadata"
    metadata_dir.mkdir(parents=True)
    archive = metadata_dir / "workspace.tar.gz"
    monkeypatch.setattr(remote, "_create_workspace_archive", lambda root, path: path.write_bytes(b"archive"))
    monkeypatch.setattr(remote, "_stream_archive_over_ssh", lambda *a, **kw: pytest.fail("expired upload started"))

    result = remote._sync_remote_workspace(
        config=remote.RemoteRunConfig(hosts=("host-a",), report_dir=report_dir),
        host="host-a", remote_workdir="/repo", report_dir=report_dir,
        metadata_dir=metadata_dir, deadline=time.monotonic() - 1,
    )

    assert result.returncode == 124
    assert not archive.exists()


def test_sync_remote_workspace_upload_uses_post_archive_budget(tmp_path, monkeypatch):
    report_dir = tmp_path / "results"
    metadata_dir = report_dir / "metadata"
    metadata_dir.mkdir(parents=True)
    clock = [10.0]
    monkeypatch.setattr(remote, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    def archive(root, path):
        path.write_bytes(b"archive")
        clock[0] = 12.0
    monkeypatch.setattr(remote, "_create_workspace_archive", archive)
    seen = []
    def upload(command, **kw):
        seen.append(kw["timeout"])
        return subprocess.CompletedProcess(command, 0, stdout=b"", stderr=b"")
    monkeypatch.setattr(remote, "_stream_archive_over_ssh", upload)

    result = remote._sync_remote_workspace(
        config=remote.RemoteRunConfig(hosts=("host-a",), report_dir=report_dir,
                                      ssh_collect_timeout_seconds=10),
        host="host-a", remote_workdir="/repo", report_dir=report_dir,
        metadata_dir=metadata_dir, deadline=15.0,
    )

    assert result.returncode == 0
    assert seen == [3.0]


def test_nonstaged_workspace_archive_failure_still_propagates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure = OSError("legacy archive failure")

    def fail_archive(*args: object, **kwargs: object) -> None:
        raise failure

    monkeypatch.setattr(remote, "_create_workspace_archive", fail_archive)
    monkeypatch.setattr(
        remote,
        "_stream_archive_over_ssh",
        lambda *args, **kwargs: pytest.fail("archive must not be uploaded"),
    )
    report_dir = tmp_path / "report"
    metadata_dir = report_dir / "remotes" / "host-a" / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)

    with pytest.raises(OSError) as caught:
        remote._sync_remote_workspace(
            config=remote.RemoteRunConfig(
                hosts=("host-a",),
                report_dir=report_dir,
            ),
            host="host-a",
            remote_workdir="relative/workspace",
            report_dir=report_dir,
            metadata_dir=metadata_dir,
        )

    assert caught.value is failure


def test_remote_run_config_preserves_legacy_positional_field_order(
    tmp_path: Path,
) -> None:
    config = remote.RemoteRunConfig(
        (),
        tmp_path,
        "dummy",
        {"opaque": True},
        False,
        tmp_path / "report.json",
        "/remote/workspace",
        "/remote/reports",
        "ovperf",
        "prelude",
        "ssh",
        ("-v",),
        1.0,
        2.0,
        (),
        (),
        (),
        (),
        False,
        3.0,
        "legacy-repository",
        "legacy-commit",
        tmp_path / "history",
        "legacy-run-id",
        "nsys",
        True,
        "pre-auth",
        True,
        True,
        {"ovrtx": "0.5.0.356313"},
    )

    assert config.measured_repo == "legacy-repository"
    assert config.measured_commit == "legacy-commit"
    assert config.history_dir == tmp_path / "history"
    assert config.run_id == "legacy-run-id"
    assert config.capture == "nsys"
    assert config.capture_gpu_metrics is True
    assert config.remote_pre_auth_prelude == "pre-auth"
    assert config.detached_run is True
    assert config.reattach is True
    assert config.ovlib_versions == {"ovrtx": "0.5.0.356313"}
    assert config.remote_shell is None
    assert not hasattr(config, "measured_workspace_source")
    assert not hasattr(config, "measured_branch")
    assert not hasattr(config, "measured_workspace_stage")


def test_nonstaged_relative_remote_workdir_remains_unchanged(tmp_path: Path) -> None:
    config = remote.RemoteRunConfig(
        hosts=("host-a",),
        report_dir=tmp_path / "report",
        remote_workdir="relative/workspace",
    )

    assert remote._remote_workdir(
        config,
        run_id="run-id",
        run_name="host-a",
    ) == "relative/workspace"


def test_stream_archive_over_ssh_reports_upload_progress(
    tmp_path, monkeypatch, capsys
) -> None:
    archive_path = tmp_path / "workspace.tar.gz"
    archive_path.write_bytes(b"x" * (3 * 1024))
    monkeypatch.setattr(remote, "WORKSPACE_SYNC_UPLOAD_CHUNK_BYTES", 1024)
    monkeypatch.setattr(remote, "WORKSPACE_SYNC_PROGRESS_INTERVAL_SECONDS", 0.0)
    sink = tmp_path / "received.bin"
    drain_code = (
        "import sys, pathlib\n"
        f"pathlib.Path({sink.as_posix()!r}).write_bytes(sys.stdin.buffer.read())\n"
    )

    completed = remote._stream_archive_over_ssh(
        [sys.executable, "-c", drain_code],
        archive_path=archive_path,
        timeout=30.0,
        host="host-a",
    )

    assert completed.returncode == 0
    assert sink.read_bytes() == b"x" * (3 * 1024)
    output = capsys.readouterr().out
    assert "== ovperf workspace archive uploading to SSH worker host-a:" in output
    assert "== ovperf workspace archive uploaded to SSH worker host-a:" in output
    assert "(100%)" in output


def test_remote_run_script_injects_env_prelude() -> None:
    kwargs = dict(
        worker_host="host-a",
        worker_run_name="host-a",
        remote_workdir="/repo",
        remote_report_dir="/repo/out",
        remote_commands=(("uv", "run", "ovperf"),),
    )

    with_prelude = remote._remote_run_script(
        remote_env_prelude='CREDS="$(fetch)" && eval "$CREDS"', **kwargs
    )
    # The prelude runs in the same shell, just before the ovperf command.
    assert 'CREDS="$(fetch)" && eval "$CREDS" && ' in with_prelude
    assert with_prelude.index("eval") < with_prelude.index("uv run ovperf")

    without_prelude = remote._remote_run_script(**kwargs)
    assert "eval" not in without_prelude


def test_remote_run_script_runs_pre_auth_without_dotenv(tmp_path) -> None:
    # No dotenv is shipped (e.g. the k8s service): the pre-auth prelude must still
    # run, ahead of the job's private uv credential folder (where the executor's own
    # login is then stored), and its exports must reach the ovperf command.
    out = tmp_path / "seen.txt"
    script = remote._remote_run_script(
        worker_host="worker",
        worker_run_name="worker",
        remote_workdir=str(tmp_path),
        remote_report_dir=str(tmp_path / "report"),
        remote_commands=(
            ("sh", "-c", f'printf %s "$UV_AUTH_LOGIN_USERNAME" > {shlex.quote(str(out))}'),
        ),
        remote_pre_auth_prelude="export UV_AUTH_LOGIN_USERNAME=fetched",
    )
    assert script.index("UV_AUTH_LOGIN_USERNAME=fetched") < script.index("export UV_CREDENTIALS_DIR")
    assert "uv auth login" not in script

    result = subprocess.run(("sh", "-c", script), capture_output=True, timeout=30)

    assert result.returncode == 0, result.stderr
    assert out.read_text() == "fetched"


def test_remote_run_deadline_bounds_setup_prelude_and_cleans_dotenv(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(remote.RUNTIME_CACHE_DIR_ENV, str(tmp_path / "scene-cache"))
    marker = tmp_path / "ran.txt"
    prelude_marker = tmp_path / "prelude.txt"
    dotenv = tmp_path / "secrets" / "worker.env"
    dotenv.parent.mkdir()
    dotenv.write_text("TEST_WORKER_ENV=1\n")
    script = remote._remote_run_script(
        worker_host="worker", worker_run_name="worker",
        remote_workdir=str(tmp_path), remote_report_dir=str(tmp_path / "report"),
        remote_commands=(("sh", "-c", f"touch {shlex.quote(str(marker))}"),),
        remote_env_prelude=f"touch {shlex.quote(str(prelude_marker))} && sleep 5", remote_dotenv_path=str(dotenv),
        deadline_epoch_seconds=int(time.time()) + 2,
    )

    started = time.monotonic()
    result = subprocess.run(("sh", "-c", script), capture_output=True, timeout=7)

    assert result.returncode == 124
    assert time.monotonic() - started < 4
    assert prelude_marker.exists()
    assert not marker.exists()
    assert not dotenv.exists()


def test_remote_run_deadline_sends_sigabrt_so_ovrtx_dumps(tmp_path, monkeypatch) -> None:
    # ovrtx's crash reporter writes its minidump on SIGABRT, not SIGTERM.
    monkeypatch.setenv(remote.RUNTIME_CACHE_DIR_ENV, str(tmp_path / "scene-cache"))
    received = tmp_path / "signal.txt"
    hang = (
        "import signal, sys, time\n"
        "def on(sig, _frame):\n"
        f"    open({str(received)!r}, 'w').write(signal.Signals(sig).name); sys.exit(1)\n"
        "signal.signal(signal.SIGABRT, on); signal.signal(signal.SIGTERM, on)\n"
        "time.sleep(30)\n"
    )
    script = remote._remote_run_script(
        worker_host="worker", worker_run_name="worker",
        remote_workdir=str(tmp_path), remote_report_dir=str(tmp_path / "report"),
        remote_commands=((sys.executable, "-c", hang),),
        deadline_epoch_seconds=int(time.time()) + 3,
    )

    result = subprocess.run(("sh", "-c", script), capture_output=True, timeout=20, check=False)

    assert result.returncode == 124
    assert received.read_text() == "SIGABRT"


def test_remote_job_ready_handshake_exports_monotonic_deadline() -> None:
    before = time.monotonic()
    inspect_environment = shlex.join(
        (
            sys.executable,
            "-c",
            (
                "import os; "
                f"print(os.environ[{remote.WORKER_JOB_DEADLINE_ENV!r}])"
            ),
        )
    )

    completed = subprocess.run(
        [
            "sh",
            "-c",
            f"{remote._remote_job_ready_handshake_command(5.0)} && {inspect_environment}",
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )

    marker, exported = completed.stdout.splitlines()
    assert marker.startswith(remote.REMOTE_JOB_READY_PREFIX)
    assert marker.removeprefix(remote.REMOTE_JOB_READY_PREFIX) == exported
    deadline = float(exported)
    assert before + 4.0 < deadline < time.monotonic() + 6.0


def test_remote_run_script_places_ready_handshake_before_workload() -> None:
    script = remote._remote_run_script(
        worker_host="host-a",
        worker_run_name="host-a",
        remote_workdir="/repo",
        remote_report_dir="/repo/out",
        remote_commands=(("uv", "run", "ovperf"),),
        remote_env_prelude="fetch-creds",
        remote_job_budget_seconds=120.0,
    )

    assert remote.WORKER_JOB_DEADLINE_ENV in script
    assert script.index("fetch-creds") < script.index(remote.REMOTE_JOB_READY_PREFIX)
    assert script.index(remote.REMOTE_JOB_READY_PREFIX) < script.index("uv run ovperf")


def test_create_workspace_archive_excludes_local_state_and_dotenv(tmp_path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname = 'sample'\n", encoding="utf-8")
    (root / ".env").write_text("SECRET=value\n", encoding="utf-8")
    (root / ".env.local").write_text("SECRET=local\n", encoding="utf-8")
    (root / ".env.example").write_text("EXAMPLE=\n", encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (root / ".venv").mkdir()
    (root / ".venv" / "ignored.txt").write_text("ignored\n", encoding="utf-8")
    (root / "isaacsim-venv").mkdir()
    (root / "isaacsim-venv" / "ignored.txt").write_text(
        "isaac sim env\n",
        encoding="utf-8",
    )
    (root / "pip-cache").mkdir()
    (root / "pip-cache" / "ignored.txt").write_text(
        "pip cache\n",
        encoding="utf-8",
    )
    (root / "uv-python").mkdir()
    (root / "uv-python" / "ignored.txt").write_text(
        "uv python\n",
        encoding="utf-8",
    )
    (root / "ovperf-results").mkdir()
    (root / "ovperf-results" / "ignored.txt").write_text(
        "local report\n",
        encoding="utf-8",
    )
    (root / "ovperf-service-results").mkdir()
    (root / "ovperf-service-results" / "ignored.txt").write_text(
        "service report\n",
        encoding="utf-8",
    )
    (root / "ovperf-service-results-archive").mkdir()
    (root / "ovperf-service-results-archive" / "ignored.txt").write_text(
        "archived service report\n",
        encoding="utf-8",
    )
    (root / "ovperf-report-json-backups").mkdir()
    (root / "ovperf-report-json-backups" / "ignored.txt").write_text(
        "backup report\n",
        encoding="utf-8",
    )
    (root / "perf-reports").mkdir()
    (root / "perf-reports" / "ignored.txt").write_text(
        "legacy report\n",
        encoding="utf-8",
    )
    (root / "src").mkdir()
    (root / "src" / "module.py").write_text("print('ok')\n", encoding="utf-8")
    metadata_dir = root / "ovperf-service-results" / "run" / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)
    archive_path = metadata_dir / "workspace.tar.gz"

    remote._create_workspace_archive(root, archive_path)

    with tarfile.open(archive_path, "r:gz") as archive:
        names = set(archive.getnames())

    assert "./pyproject.toml" in names
    assert "./src/module.py" in names
    assert "./.env.example" in names
    assert "./.env" not in names
    assert "./.env.local" not in names
    assert "./.git/config" not in names
    assert "./.venv/ignored.txt" not in names
    assert "./isaacsim-venv/ignored.txt" not in names
    assert "./pip-cache/ignored.txt" not in names
    assert "./uv-python/ignored.txt" not in names
    assert "./ovperf-results/ignored.txt" not in names
    assert "./ovperf-service-results/ignored.txt" not in names
    assert "./ovperf-service-results/run/_ovperf_remote/workspace.tar.gz" not in names
    assert "./ovperf-service-results-archive/ignored.txt" not in names
    assert "./ovperf-report-json-backups/ignored.txt" not in names
    assert "./perf-reports/ignored.txt" not in names


def test_remote_report_archive_script_excludes_runtime_cache_directories_and_usd_files(
    tmp_path,
) -> None:
    root = tmp_path / "remote report"
    (root / ".venv").mkdir(parents=True)
    (root / ".venv" / "huge.bin").write_text("venv\n", encoding="utf-8")
    (root / "nested_outputs" / ".venv").mkdir(parents=True)
    (root / "nested_outputs" / ".venv" / "huge.bin").write_text(
        "nested venv\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "test_prompt" / "isaacsim-venv").mkdir(parents=True)
    (root / "artifacts" / "test_prompt" / "isaacsim-venv" / "huge.bin").write_text(
        "isaac sim venv\n",
        encoding="utf-8",
    )
    (
        root
        / "artifacts"
        / "test_prompt"
        / "isaacsim-py310-uv-venv"
        / "huge.bin"
    ).parent.mkdir(parents=True)
    (
        root
        / "artifacts"
        / "test_prompt"
        / "isaacsim-py310-uv-venv"
        / "huge.bin"
    ).write_text("isaac sim uv venv\n", encoding="utf-8")
    (root / "artifacts" / "test_prompt" / "pip-cache").mkdir(parents=True)
    (root / "artifacts" / "test_prompt" / "pip-cache" / "huge.bin").write_text(
        "pip cache\n",
        encoding="utf-8",
    )
    (root / "tmp" / "pytest-of-user" / "pytest-0").mkdir(parents=True)
    pytest_temp_dir = root / "tmp" / "pytest-of-user" / "pytest-0" / "test_case0"
    pytest_temp_dir.mkdir()
    pytest_temp_symlink = (
        root / "tmp" / "pytest-of-user" / "pytest-0" / "test_casecurrent"
    )
    try:
        pytest_temp_symlink.symlink_to(pytest_temp_dir.resolve())
    except OSError:
        pytest.skip("symlinks are not available on this platform")
    switchyard_codex_tmp_link = (
        root
        / "artifacts"
        / "test_prompt"
        / "switchyard_codex_home"
        / "tmp"
        / "arg0"
        / "codex-arg0"
        / "apply_patch"
    )
    switchyard_codex_tmp_link.parent.mkdir(parents=True)
    try:
        switchyard_codex_tmp_link.symlink_to("/usr/local/bin/apply_patch")
    except OSError:
        pytest.skip("symlinks are not available on this platform")
    switchyard_codex_plugin_cache = (
        root
        / "artifacts"
        / "test_prompt"
        / "switchyard_codex_home"
        / ".tmp"
        / "plugins"
        / "cache.txt"
    )
    switchyard_codex_plugin_cache.parent.mkdir(parents=True)
    switchyard_codex_plugin_cache.write_text("plugin cache\n", encoding="utf-8")
    (root / "uv-cache" / "archive-v0").mkdir(parents=True)
    (root / "uv-cache" / "archive-v0" / "cached.py").write_text(
        "cached\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "test_prompt" / "uv-python").mkdir(parents=True)
    (root / "artifacts" / "test_prompt" / "uv-python" / "python").write_text(
        "uv managed python\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "test_prompt" / "xdg-cache").mkdir(parents=True)
    (root / "artifacts" / "test_prompt" / "xdg-cache" / "huge.bin").write_text(
        "xdg cache\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "test_prompt" / "xdg-data").mkdir(parents=True)
    (root / "artifacts" / "test_prompt" / "xdg-data" / "huge.bin").write_text(
        "xdg data\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "test_prompt" / "tmp-xdg-cache").mkdir(parents=True)
    (root / "artifacts" / "test_prompt" / "tmp-xdg-cache" / "huge.bin").write_text(
        "tmp xdg cache\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "test_prompt" / "tmp-xdg-data").mkdir(parents=True)
    (root / "artifacts" / "test_prompt" / "tmp-xdg-data" / "huge.bin").write_text(
        "tmp xdg data\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "test_prompt" / "isaacsim" / "extscache").mkdir(
        parents=True
    )
    (
        root / "artifacts" / "test_prompt" / "isaacsim" / "extscache" / "huge.bin"
    ).write_text("extension cache\n", encoding="utf-8")
    (root / "artifacts" / "test_prompt" / "nested_outputs" / "python").mkdir(
        parents=True
    )
    (
        root
        / "artifacts"
        / "test_prompt"
        / "nested_outputs"
        / "python"
        / "python3.12"
    ).write_text("embedded python\n", encoding="utf-8")
    (root / "artifacts" / "test_prompt" / "logs").mkdir(parents=True)
    (root / "artifacts" / "test_prompt" / "logs" / "profile.stderr.log").write_bytes(
        b"x" * (remote.REMOTE_REPORT_ARCHIVE_MAX_FILE_BYTES + 1)
    )
    (root / "logs").mkdir(parents=True)
    (root / "logs" / "profile.log").write_bytes(
        b"x" * (remote.REMOTE_REPORT_ARCHIVE_MAX_FILE_BYTES + 1)
    )
    (root / "runtime").mkdir(parents=True)
    (root / "runtime" / "huge.bin").write_text("runtime\n", encoding="utf-8")
    (root / "runtimes").mkdir(parents=True)
    (root / "runtimes" / "huge.bin").write_text("runtimes\n", encoding="utf-8")
    (root / "nested_outputs" / "runtime").mkdir(parents=True)
    (root / "nested_outputs" / "runtime" / "huge.bin").write_text(
        "nested runtime\n",
        encoding="utf-8",
    )
    (root / "nested_outputs" / "runtimes").mkdir(parents=True)
    (root / "nested_outputs" / "runtimes" / "huge.bin").write_text(
        "nested runtimes\n",
        encoding="utf-8",
    )
    (root / "deep" / "nested" / "runtime").mkdir(parents=True)
    (root / "deep" / "nested" / "runtime" / "huge.bin").write_text(
        "deep runtime\n",
        encoding="utf-8",
    )
    (root / "nested_outputs" / "keep").mkdir(parents=True)
    (root / "nested_outputs" / "keep" / "result.txt").write_text(
        "keep\n",
        encoding="utf-8",
    )
    unreadable_dir = root / "artifacts" / "test_prompt" / "isaacsim" / "screenshots"
    unreadable_dir.mkdir(parents=True)
    (unreadable_dir / "blocked.txt").write_text("blocked\n", encoding="utf-8")
    (root / "source.usd").write_text("usd\n", encoding="utf-8")
    (root / "nested_outputs" / "output.usdc").write_text(
        "usdc\n",
        encoding="utf-8",
    )
    (root / "deep" / "nested" / "output.usda").write_text(
        "usda\n",
        encoding="utf-8",
    )
    (root / "binary.so").write_text("shared object\n", encoding="utf-8")
    (root / "artifact.png").write_text("image\n", encoding="utf-8")
    # A declared render artifact under ./artifacts must survive even though it is
    # an image — extension excludes don't apply inside the artifacts dir.
    (root / "artifacts" / "test_prompt" / "ovrtx_final_render.png").write_text(
        "render\n",
        encoding="utf-8",
    )
    durable_artifacts = {
        "metrics.json": "{}\n",
        "session.jsonl": "{}\n",
        "switchyard_codex_nested_session_result.json": "{}\n",
        "switchyard_opencode_session_export.json": "{}\n",
        "switchyard_opencode_lifecycle.json": "{}\n",
        "switchyard_codex_long_transcript.txt": "agent transcript\n",
        "opencode_smoke_raw.ansi": "agent transcript\n",
        "nested_codex_smoke.tty": "agent transcript\n",
        "codex_last_message.txt": "final answer\n",
        "agent_stdout.txt": "agent stdout\n",
        "agent_stderr.txt": "agent stderr\n",
        "ovrtx_render_settings.txt": "# ===== /rtx =====\n",
        "final_render.exr": "render\n",
        "final_animation.gif": "render\n",
    }
    for name, payload in durable_artifacts.items():
        (root / "artifacts" / "test_prompt" / name).write_text(
            payload,
            encoding="utf-8",
        )
    nested_json_artifacts = {
        "optimization_report.json": "{}\n",
        "harness_remeasure.json": "{}\n",
    }
    for name, payload in nested_json_artifacts.items():
        (
            root / "artifacts" / "test_prompt" / "nested_outputs" / name
        ).write_text(payload, encoding="utf-8")
    (root / "artifacts" / "test_prompt" / "oversized_transcript.txt").write_bytes(
        b"x" * (remote.REMOTE_REPORT_ARCHIVE_MAX_FILE_BYTES + 1)
    )
    (root / "oversized_report.json").write_bytes(
        b"x" * (remote.REMOTE_REPORT_ARCHIVE_MAX_FILE_BYTES + 1)
    )
    (root / "artifacts" / "test_prompt" / "scratch.py").write_text(
        "print('temporary')\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "test_prompt" / "notes.txt").write_text(
        "not a transcript\n",
        encoding="utf-8",
    )
    newline_path = root / "artifacts" / "test_prompt" / "escape\npayload.py"
    newline_path.write_text("print('temporary')\n", encoding="utf-8")
    (root / "intermediate.py").write_text("print('temporary')\n", encoding="utf-8")
    (root / "nested_outputs" / "package.zip").write_text(
        "archive\n",
        encoding="utf-8",
    )

    try:
        unreadable_dir.chmod(0)
        completed = subprocess.run(
            remote._remote_report_archive_script(root.as_posix()),
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        with tarfile.open(fileobj=io.BytesIO(completed.stdout), mode="r:gz") as archive:
            names = set(archive.getnames())
            manifest_member = archive.extractfile(
                f"./{remote.REMOTE_REPORT_ARCHIVE_EXCLUDED_FILES_MANIFEST}"
            )
            assert manifest_member is not None
            manifest = manifest_member.read().decode("utf-8")
    finally:
        unreadable_dir.chmod(0o700)

    assert "./nested_outputs/keep/result.txt" in names
    assert f"./{remote.REMOTE_REPORT_ARCHIVE_EXCLUDED_FILES_MANIFEST}" in names
    assert "./.venv/huge.bin" not in names
    assert "./nested_outputs/.venv/huge.bin" not in names
    assert "./artifacts/test_prompt/isaacsim-venv/huge.bin" not in names
    assert "./artifacts/test_prompt/isaacsim-py310-uv-venv/huge.bin" not in names
    assert "./artifacts/test_prompt/pip-cache/huge.bin" not in names
    assert "./tmp/pytest-of-user/pytest-0/test_case0" not in names
    assert "./tmp/pytest-of-user/pytest-0/test_casecurrent" not in names
    assert (
        "./artifacts/test_prompt/switchyard_codex_home/tmp/arg0/"
        "codex-arg0/apply_patch"
    ) not in names
    assert (
        "./artifacts/test_prompt/switchyard_codex_home/.tmp/plugins/cache.txt"
        not in names
    )
    assert "./uv-cache/archive-v0/cached.py" not in names
    assert "./artifacts/test_prompt/uv-python/python" not in names
    assert "./artifacts/test_prompt/xdg-cache/huge.bin" not in names
    assert "./artifacts/test_prompt/xdg-data/huge.bin" not in names
    assert "./artifacts/test_prompt/tmp-xdg-cache/huge.bin" not in names
    assert "./artifacts/test_prompt/tmp-xdg-data/huge.bin" not in names
    assert "./artifacts/test_prompt/isaacsim/extscache/huge.bin" not in names
    assert "./artifacts/test_prompt/nested_outputs/python/python3.12" not in names
    assert "./artifacts/test_prompt/logs/profile.stderr.log" not in names
    assert "./logs/profile.log" not in names
    assert "./artifacts/test_prompt/isaacsim/screenshots/blocked.txt" not in names
    assert "./runtime/huge.bin" not in names
    assert "./runtimes/huge.bin" not in names
    assert "./nested_outputs/runtime/huge.bin" not in names
    assert "./nested_outputs/runtimes/huge.bin" not in names
    assert "./deep/nested/runtime/huge.bin" not in names
    assert "./source.usd" not in names
    assert "./nested_outputs/output.usdc" not in names
    assert "./deep/nested/output.usda" not in names
    assert "./binary.so" not in names
    assert "./artifact.png" not in names
    assert "./artifacts/test_prompt/ovrtx_final_render.png" in names
    for name in durable_artifacts:
        assert f"./artifacts/test_prompt/{name}" in names
    for name in nested_json_artifacts:
        assert f"./artifacts/test_prompt/nested_outputs/{name}" in names
    assert "./artifacts/test_prompt/oversized_transcript.txt" in names
    assert "./oversized_report.json" in names
    assert "./artifacts/test_prompt/scratch.py" not in names
    assert "./artifacts/test_prompt/notes.txt" not in names
    assert "./artifacts/test_prompt/escape\npayload.py" not in names
    assert "./intermediate.py" not in names
    assert "./nested_outputs/package.zip" not in names
    assert manifest.splitlines()[0] == "reason\tsize_bytes\tpath"
    assert (
        "too_large\t"
        f"{remote.REMOTE_REPORT_ARCHIVE_MAX_FILE_BYTES + 1}\t"
        "./logs/profile.log"
    ) in manifest
    assert (
        "unreadable\t0\t./artifacts/test_prompt/isaacsim/screenshots"
    ) in manifest


def test_upload_remote_dotenv_uses_tracked_ssh_subprocess(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    metadata_dir = report_dir / "remotes" / "host-a" / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)
    observed = {}

    def fake_run(command, **kwargs):
        observed["command"] = tuple(command)
        observed["input"] = kwargs["input"]
        observed["stdout"] = kwargs["stdout"]
        observed["text"] = kwargs["text"]
        observed["timeout"] = kwargs["timeout"]
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=None,
            stderr="",
        )

    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess", fake_run)

    result = remote._upload_remote_dotenv(
        config=remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            ssh_collect_timeout_seconds=0.25,
        ),
        host="host-a",
        payload="OMNI_USER=remote-user\n",
        remote_dotenv_path="/tmp/ovperf/.env",
        report_dir=report_dir,
        metadata_dir=metadata_dir,
    )

    assert observed["command"][:2] == ("ssh", "host-a")
    script = observed["command"][2]
    assert remote._remote_directory_guard_command("/tmp/ovperf") in script
    assert "os.O_NOFOLLOW" in script
    assert "chmod 600 /tmp/ovperf/.env" in script
    assert observed["input"] == "OMNI_USER=remote-user\n"
    assert observed["stdout"] == subprocess.DEVNULL
    assert observed["text"] is True
    assert observed["timeout"] == 0.25
    assert result.returncode == 0
    assert result.stderr_path == "remotes/host-a/_ovperf_remote/dotenv-upload-stderr.txt"


def test_remote_preflight_script_bootstraps_user_local_toolchain() -> None:
    assert 'tools_dir=${OVPERF_REMOTE_TOOLS_DIR:-"$HOME/.local/share/ovperf/tools"}' in (
        remote.REMOTE_PREFLIGHT_SCRIPT
    )
    assert "https://astral.sh/uv/install.sh" in remote.REMOTE_PREFLIGHT_SCRIPT
    assert 'UV_INSTALL_DIR="$local_bin"' in remote.REMOTE_PREFLIGHT_SCRIPT
    assert "https://nodejs.org/dist/$node_version/$node_archive" in remote.REMOTE_PREFLIGHT_SCRIPT


def test_remote_preflight_script_installs_pinned_codex_user_locally() -> None:
    assert (
        f"codex_version=${{3:-{remote.DEFAULT_REMOTE_CODEX_VERSION}}}"
        in remote.REMOTE_PREFLIGHT_SCRIPT
    )
    assert 'npm install -g --prefix "$npm_prefix" "@openai/codex@$codex_version"' in (
        remote.REMOTE_PREFLIGHT_SCRIPT
    )
    assert 'ln -sfn "$npm_prefix/bin/codex" "$local_bin/codex"' in remote.REMOTE_PREFLIGHT_SCRIPT
    assert "existing codex failed version check" in remote.REMOTE_PREFLIGHT_SCRIPT
    assert "existing codex version does not match" in remote.REMOTE_PREFLIGHT_SCRIPT
    assert "codex version mismatch after install" in remote.REMOTE_PREFLIGHT_SCRIPT


def test_remote_preflight_script_installs_pinned_claude_user_locally() -> None:
    assert (
        'npm install -g --prefix "$npm_prefix" "@anthropic-ai/claude-code@$claude_version"'
        in remote.REMOTE_PREFLIGHT_SCRIPT
    )
    assert 'ln -sfn "$npm_prefix/bin/claude" "$local_bin/claude"' in remote.REMOTE_PREFLIGHT_SCRIPT
    assert "existing claude failed version check" in remote.REMOTE_PREFLIGHT_SCRIPT
    assert "existing claude version does not match" in remote.REMOTE_PREFLIGHT_SCRIPT
    assert "claude version mismatch after install" in remote.REMOTE_PREFLIGHT_SCRIPT


def test_remote_preflight_script_installs_opencode_user_locally() -> None:
    assert 'npm install -g --prefix "$npm_prefix" "opencode-ai@$opencode_version"' in (
        remote.REMOTE_PREFLIGHT_SCRIPT
    )
    assert 'ln -sfn "$npm_prefix/bin/opencode" "$local_bin/opencode"' in remote.REMOTE_PREFLIGHT_SCRIPT
    assert "existing opencode failed version check" in remote.REMOTE_PREFLIGHT_SCRIPT
    assert "refreshing opencode latest install" in remote.REMOTE_PREFLIGHT_SCRIPT
    assert "opencode version mismatch after install" in remote.REMOTE_PREFLIGHT_SCRIPT


def test_remote_preflight_script_installs_pinned_pi_user_locally() -> None:
    assert remote.DEFAULT_REMOTE_PI_VERSION == "0.84.2"
    assert (
        f"pi_version=${{6:-{remote.DEFAULT_REMOTE_PI_VERSION}}}"
        in remote.REMOTE_PREFLIGHT_SCRIPT
    )
    assert 'npm install -g --prefix "$npm_prefix" "@earendil-works/pi-coding-agent@$pi_version"' in (
        remote.REMOTE_PREFLIGHT_SCRIPT
    )
    assert 'ln -sfn "$npm_prefix/bin/pi" "$local_bin/pi"' in remote.REMOTE_PREFLIGHT_SCRIPT
    assert "existing pi failed version check" in remote.REMOTE_PREFLIGHT_SCRIPT
    assert "existing pi version does not match" in remote.REMOTE_PREFLIGHT_SCRIPT
    assert "pi is unavailable after install" in remote.REMOTE_PREFLIGHT_SCRIPT
    assert "pi failed version check after install" in remote.REMOTE_PREFLIGHT_SCRIPT
    assert "pi version mismatch after install" in remote.REMOTE_PREFLIGHT_SCRIPT


def test_remote_preflight_script_reuses_complete_existing_toolchain() -> None:
    assert (
        'if [ "$codex_ready" = true ] && [ "$claude_ready" = true ] && '
        '[ "$opencode_ready" = true ] && [ "$pi_ready" = true ]; then'
        in remote.REMOTE_PREFLIGHT_SCRIPT
    )


def test_remote_codex_pin_supports_non_tmp_sibling_add_dir() -> None:
    assert tuple(map(int, remote.DEFAULT_REMOTE_CODEX_VERSION.split("."))) >= (
        0,
        146,
        1,
    )


def test_remote_preflight_script_gates_agent_cli_install() -> None:
    assert "install_agent_tools=${7:-true}" in remote.REMOTE_PREFLIGHT_SCRIPT
    assert 'if [ "$install_agent_tools" != true ]; then' in remote.REMOTE_PREFLIGHT_SCRIPT
    assert (
        "ovperf preflight: skipping agent CLI tool install (not required for this run)"
        in remote.REMOTE_PREFLIGHT_SCRIPT
    )


def test_run_remote_preflight_render_only_skips_agent_cli_install(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    metadata_dir = report_dir / "remotes" / "host-a" / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)
    observed = {}

    def fake_run_ssh_command(command, *, timeout, input_text=None):
        observed["command"] = tuple(command)
        return remote.RemoteCommandResult(
            command=tuple(command),
            returncode=0,
            duration=0.1,
            stdout="",
            stderr="",
        )

    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)

    remote._run_remote_preflight(
        config=remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            remote_workdir="/repo",
            ssh_command="ssh",
            ssh_collect_timeout_seconds=0.25,
        ),
        host="host-a",
        remote_workdir="/repo",
        report_dir=report_dir,
        metadata_dir=metadata_dir,
        install_agent_tools=False,
    )

    assert observed["command"][-1] == (
        "sh -s -- /repo "
        f"{remote.DEFAULT_REMOTE_NODE_VERSION} "
        f"{remote.DEFAULT_REMOTE_CODEX_VERSION} "
        f"{remote.DEFAULT_REMOTE_CLAUDE_VERSION} "
        f"{remote.DEFAULT_REMOTE_OPENCODE_VERSION} "
        f"{remote.DEFAULT_REMOTE_PI_VERSION} "
        "false"
    )


def test_run_remote_perf_tests_rejects_hosts_that_look_like_options(tmp_path) -> None:
    with pytest.raises(ValueError, match="must not start with '-'"):
        remote.run_remote_perf_tests(
            remote.RemoteRunConfig(
                hosts=("-oProxyCommand=sh",),
                report_dir=tmp_path / "results",
            ),
            [],
        )


def test_run_ssh_command_times_out() -> None:
    result = remote._run_ssh_command(
        [
            sys.executable,
            "-u",
            "-c",
            "import time; print('started', flush=True); time.sleep(5)",
        ],
        timeout=0.5,
    )

    assert result.returncode == 124
    assert result.stdout == "started\n"
    assert "SSH command timed out after 0.5 seconds." in result.stderr


def test_run_ssh_command_times_out_before_late_ready_handshake() -> None:
    result = remote._run_ssh_command(
        [
            sys.executable,
            "-u",
            "-c",
            (
                "import time; time.sleep(1); "
                f"print({remote.REMOTE_JOB_READY_PREFIX!r} + '123', flush=True)"
            ),
        ],
        timeout=2.0,
        ready_marker=remote.REMOTE_JOB_READY_PREFIX,
        startup_timeout=0.05,
    )

    assert result.returncode == 124
    assert result.handshake_error == (
        "SSH ready handshake timed out after 0.05 seconds."
    )
    assert result.handshake_error in result.stderr


def test_run_ssh_command_ready_handshake_does_not_reset_total_timeout() -> None:
    result = remote._run_ssh_command(
        [
            sys.executable,
            "-u",
            "-c",
            (
                f"print({remote.REMOTE_JOB_READY_PREFIX!r} + '123', flush=True); "
                "import time; time.sleep(1)"
            ),
        ],
        timeout=0.1,
        ready_marker=remote.REMOTE_JOB_READY_PREFIX,
        startup_timeout=0.05,
    )

    assert result.returncode == 124
    assert result.handshake_error is None
    assert "SSH command timed out after 0.1 seconds." in result.stderr


def test_run_ssh_command_writes_stdin() -> None:
    result = remote._run_ssh_command(
        [
            sys.executable,
            "-u",
            "-c",
            "import sys; print(sys.stdin.read().upper(), end='')",
        ],
        timeout=1,
        input_text="hello remote\n",
    )

    assert result.returncode == 0
    assert result.stdout == "HELLO REMOTE\n"
    assert result.stderr == ""


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX signals")
def test_remote_signal_handler_terminates_active_ssh_command(tmp_path) -> None:
    pid_file = tmp_path / "ssh-command.pid"
    child_code = (
        "import os, pathlib, sys, time\n"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8')\n"
        "time.sleep(30)\n"
    )
    parent_code = (
        "from ovperf import remote\n"
        "import sys\n"
        "try:\n"
        "    with remote._remote_signal_handlers():\n"
        "        remote._run_ssh_command(\n"
        f"            [{sys.executable!r}, '-u', '-c', {child_code!r}, {pid_file.as_posix()!r}],\n"
        "            timeout=60,\n"
        "        )\n"
        "except remote.RemoteShutdownRequested as exc:\n"
        "    raise SystemExit(exc.exit_code)\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_code],
        cwd=Path(__file__).parents[4],
    )
    child_pid: int | None = None
    try:
        assert _wait_until(pid_file.exists)
        child_pid = int(pid_file.read_text(encoding="utf-8"))

        os.kill(parent.pid, signal.SIGTERM)
        parent.wait(timeout=10)

        assert parent.returncode == 128 + signal.SIGTERM
        assert _wait_until(lambda: not _pid_exists(child_pid))
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        _kill_pid(child_pid)


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX signals")
def test_remote_signal_handler_raises_on_every_signal_outside_teardown() -> None:
    # A raise swallowed en route (e.g. by in-process pytest.main) must not make
    # the run uninterruptible: outside teardown, every repeat signal raises.
    with remote._remote_signal_handlers():
        for _ in range(2):
            with pytest.raises(remote.RemoteShutdownRequested):
                signal.raise_signal(signal.SIGTERM)


def test_register_ssh_process_honors_detach_requested_before_registration(
    monkeypatch,
) -> None:
    process = object()
    terminated = []
    shutdown_was_set = remote._REMOTE_SHUTDOWN_REQUESTED.is_set()
    detach_was_set = remote._REMOTE_DETACH_REQUESTED.is_set()
    remote._REMOTE_SHUTDOWN_REQUESTED.clear()
    remote._REMOTE_DETACH_REQUESTED.set()
    monkeypatch.setattr(
        remote,
        "_terminate_process_tree",
        lambda candidate: terminated.append(candidate),
    )

    try:
        remote._register_ssh_process(process)
        assert terminated == [process]
    finally:
        remote._unregister_ssh_process(process)
        remote._REMOTE_SHUTDOWN_REQUESTED.clear()
        remote._REMOTE_DETACH_REQUESTED.clear()
        if shutdown_was_set:
            remote._REMOTE_SHUTDOWN_REQUESTED.set()
        if detach_was_set:
            remote._REMOTE_DETACH_REQUESTED.set()


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX signals")
def test_run_remote_perf_tests_release_survives_signal_during_teardown(
    monkeypatch, tmp_path
) -> None:
    # A signal interrupts acquire; a second one lands while backend.release()
    # is cancelling bookings (the double-SIGTERM incident). Release must run to
    # completion — aborting it leaves remote machines booked until the
    # scheduler's own task timeout — and the run exits with the signal code.
    released: list[bool] = []

    class SignalledBackend:
        def acquire(self, config):
            signal.raise_signal(signal.SIGTERM)
            raise AssertionError("first signal must interrupt acquire")

        def release(self, workers, *, config):
            signal.raise_signal(signal.SIGTERM)
            released.append(True)

    monkeypatch.setattr(remote, "get_executor", lambda name: SignalledBackend())
    config = remote.RemoteRunConfig(
        hosts=("host-a",), report_dir=tmp_path, executor_type="dummy"
    )

    exit_code = remote.run_remote_perf_tests(config, pytest_args=())

    assert exit_code == 128 + signal.SIGTERM
    assert released == [True]


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX signals")
def test_remote_signal_handler_terminates_workspace_sync_ssh_command(tmp_path) -> None:
    pid_file = tmp_path / "workspace-sync.pid"
    ready_file = tmp_path / "workspace-sync.ready"
    report_dir = tmp_path / "results"
    child_code = (
        "import os, pathlib, time\n"
        f"pathlib.Path({pid_file.as_posix()!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
        "time.sleep(30)\n"
    )
    parent_code = (
        "from ovperf import remote\n"
        "import shlex, sys, threading, time\n"
        "from pathlib import Path\n"
        f"pid_file = Path({pid_file.as_posix()!r})\n"
        f"ready_file = Path({ready_file.as_posix()!r})\n"
        f"report_dir = Path({report_dir.as_posix()!r})\n"
        "metadata_dir = report_dir / 'remotes' / 'host-a' / '_ovperf_remote'\n"
        "metadata_dir.mkdir(parents=True)\n"
        "remote._create_workspace_archive = lambda root, archive_path, **kwargs: "
        "archive_path.write_bytes(b'archive')\n"
        f"child_code = {child_code!r}\n"
        "ssh_command = f\"{sys.executable} -u -c {shlex.quote(child_code)}\"\n"
        "def run_sync():\n"
        "    remote._sync_remote_workspace(\n"
        "        config=remote.RemoteRunConfig(\n"
        "            hosts=('host-a',),\n"
        "            report_dir=report_dir,\n"
        "            ssh_command=ssh_command,\n"
        "            ssh_collect_timeout_seconds=60,\n"
        "        ),\n"
        "        host='host-a',\n"
        "        remote_workdir='/repo',\n"
        "        report_dir=report_dir,\n"
        "        metadata_dir=metadata_dir,\n"
        "    )\n"
        "try:\n"
        "    with remote._remote_signal_handlers():\n"
        "        thread = threading.Thread(target=run_sync, name='workspace-sync')\n"
        "        thread.start()\n"
        "        deadline = time.time() + 5\n"
        "        while not pid_file.exists() and time.time() < deadline:\n"
        "            time.sleep(0.05)\n"
        "        if not pid_file.exists():\n"
        "            raise RuntimeError('workspace sync subprocess did not start')\n"
        "        ready_file.write_text('ready', encoding='utf-8')\n"
        "        thread.join()\n"
        "except remote.RemoteShutdownRequested as exc:\n"
        "    raise SystemExit(exc.exit_code)\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_code],
        cwd=Path(__file__).parents[4],
    )
    child_pid: int | None = None
    try:
        assert _wait_until(ready_file.exists)
        child_pid = int(pid_file.read_text(encoding="utf-8"))

        os.kill(parent.pid, signal.SIGTERM)
        parent.wait(timeout=10)

        assert parent.returncode == 128 + signal.SIGTERM
        assert _wait_until(lambda: not _pid_exists(child_pid))
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        _kill_pid(child_pid)


def test_collect_remote_report_times_out(tmp_path, monkeypatch) -> None:
    report_dir = tmp_path / "results"
    destination = report_dir / "remotes" / "host-a"
    metadata_dir = destination / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)

    def fake_run(*args, **kwargs):
        assert kwargs["timeout"] == 0.25
        raise subprocess.TimeoutExpired(args[0], 0.25, stderr=b"stuck\n")

    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess", fake_run)

    result = remote._collect_remote_report(
        config=remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            ssh_collect_timeout_seconds=0.25,
        ),
        host="host-a",
        remote_report_dir="/tmp/remote-report",
        report_dir=report_dir,
        destination=destination,
        metadata_dir=metadata_dir,
    )

    assert result.returncode == 124
    assert result.stderr_path == "remotes/host-a/_ovperf_remote/collect-stderr.txt"
    stderr = (report_dir / result.stderr_path).read_text(encoding="utf-8")
    assert "stuck" in stderr
    assert "Remote report collection timed out after 0.25 seconds." in stderr


@pytest.mark.parametrize("prefix", ["", "remotes/worker/nsys", "remotes/worker [1]*?\\name"])
@pytest.mark.parametrize("version", ["0.125.0", "0.141.0-alpha.2"])
def test_report_archive_excludes_only_non_durable_daemon_runtime_links(
    tmp_path, prefix, version,
):
    root = tmp_path / "reports"
    report = root / prefix
    artifact = report / "artifacts/case"
    daemon = artifact / "switchyard_codex_home/packages/app-server-daemon"
    runtime = daemon / version
    runtime.mkdir(parents=True)
    (runtime / "codex").write_bytes(b"runtime executable")
    (runtime / "codex-current").symlink_to("codex")
    (runtime / "codex-missing").symlink_to("./missing-codex")
    (daemon / "current").symlink_to(version, target_is_directory=True)
    kept = {
        "ovperf-report.json": b'{"tests": []}',
        "artifacts/case/benchmark.json": b'{"value": 42}',
        "artifacts/case/profile.nsys-rep": b"native profile",
        "artifacts/case/derived_profile/bundle.json": b'{"profile": "derived"}',
        "artifacts/case/agent_transcript.txt": b"agent transcript",
        "artifacts/case/final_render.png": b"render bytes",
        f"{runtime.relative_to(report).as_posix()}/metrics.json": b'{"runtime": 1}',
        f"{runtime.relative_to(report).as_posix()}/diagnostic_transcript.txt": b"runtime diagnostic",
        f"{runtime.relative_to(report).as_posix()}/.hot-path/codex": b"hot path content",
    }
    for name, content in kept.items():
        path = report / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    durable_links = {
        runtime / "metrics-link.json": "metrics.json",
        runtime / ".hot-path/current": "codex",
        artifact / "durable-results": "derived_profile",
    }
    for path, target in durable_links.items():
        path.symlink_to(target)
    retained_links = (
        artifact / "unrelated-launcher",
        artifact / "my_switchyard_codex_home/packages/app-server-daemon/current",
        artifact / "switchyard_codex_home/packages/app-server-daemon-other/current",
        artifact / "switchyard_codex_home/extra/packages/app-server-daemon/current",
        report / "workspace/switchyard_codex_home/packages/app-server-daemon/current",
        root / "undeclared/artifacts/case/switchyard_codex_home/packages/app-server-daemon/current",
    )
    for path in retained_links:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to("missing")
    (artifact / "scratch.py").write_bytes(b"scratch")
    archive_path = tmp_path / "collected.tar.gz"
    with archive_path.open("wb") as output:
        subprocess.run(
            ["sh", "-c", remote._remote_report_archive_script(
                str(root), report_prefixes=(prefix,) if prefix else (),
            )],
            stdout=output, check=True,
        )
    with tarfile.open(archive_path) as archive:
        names = set(archive.getnames())
    excluded = (
        runtime / "codex", runtime / "codex-current", runtime / "codex-missing",
        daemon / "current", artifact / "scratch.py",
    )
    for path in excluded:
        assert f"./{path.relative_to(root).as_posix()}" not in names
    for path in (*durable_links, *retained_links):
        assert f"./{path.relative_to(root).as_posix()}" in names
    destination = tmp_path / "collected"
    remote._extract_tar_archive(archive_path, destination)
    for name, content in kept.items():
        assert (destination / prefix / name).read_bytes() == content
    for path, target in durable_links.items():
        copied = destination / path.relative_to(root)
        assert copied.is_symlink()
        assert os.readlink(copied) == target
    for path in retained_links:
        assert (destination / path.relative_to(root)).is_symlink()
    assert (destination / prefix / "artifacts/case/durable-results/bundle.json").read_bytes() == b'{"profile": "derived"}'


def test_report_archive_keeps_safe_extraction_for_durable_runtime_links(tmp_path):
    root = tmp_path / "reports"
    runtime = root / "artifacts/case/switchyard_codex_home/packages/app-server-daemon/version"
    runtime.mkdir(parents=True)
    (runtime / "metrics.json").symlink_to(tmp_path / "outside.json")
    archive_path = tmp_path / "collected.tar.gz"
    with archive_path.open("wb") as output:
        subprocess.run(
            ["sh", "-c", remote._remote_report_archive_script(str(root))],
            stdout=output, check=True,
        )
    with pytest.raises(tarfile.AbsoluteLinkError):
        remote._extract_tar_archive(archive_path, tmp_path / "collected")


def test_report_archive_preserves_exact_nested_report_rules(tmp_path):
    root = tmp_path / "reports"
    prefix = "remotes/worker [1]*?\\name"
    worker = root / prefix
    kept = {
        "artifacts/case/render.png": b"render",
        "artifacts/case/tmp/metrics.json": b"{}",
        "nsys/captures/a.nsys-rep": b"native",
    }
    dropped = ("artifacts/case/scratch.py", "artifacts/case/notes.txt", "outside.png")
    for name, content in {**kept, **dict.fromkeys(dropped, b"scratch")}.items():
        path = worker / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    for name in ("tmp", "uv-cache"):
        (worker / name).mkdir()
        (worker / name / "current").symlink_to(tmp_path)
    unrelated = root / "unrelated/artifacts/case/render.png"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_bytes(b"not a declared report artifact")
    archive_path = tmp_path / "collected.tar.gz"
    with archive_path.open("wb") as output:
        subprocess.run(
            ["sh", "-c", remote._remote_report_archive_script(str(root), report_prefixes=(prefix,))],
            stdout=output, check=True,
        )
    destination = tmp_path / "collected"
    remote._extract_tar_archive(archive_path, destination)
    for name, content in kept.items():
        assert (destination / prefix / name).read_bytes() == content
    for name in (*dropped, "tmp", "uv-cache"):
        assert not (destination / prefix / name).exists()
    assert not (destination / "unrelated/artifacts/case/render.png").exists()


@pytest.mark.parametrize("collector,prefix", [
    ("posix", ""), ("posix", "remotes/gpu [0]"), ("windows", ""),
])
def test_report_collection_retains_ovrtx_update_evidence(tmp_path, monkeypatch, collector, prefix):
    monkeypatch.setattr(remote, "REMOTE_REPORT_ARCHIVE_MAX_FILE_BYTES", 1024)
    root = tmp_path / "reports"
    report = root / prefix
    kept = {
        "artifacts/update/ovrtx.log": b"native log\r\n" + bytes(range(256)) * 8,
        "artifacts/update/motion.usda": b"#usda 1.0\n" + b"# generated motion\n" * 100,
        "artifacts/update/cuda-pool.usda": b"#usda 1.0\n" + b"# generated pool\n" * 100,
    }
    filtered = {
        "artifacts/update/unrelated.log": b"unrelated log",
        "artifacts/update/source.usda": b"unrelated scene",
        "artifacts/update/motion.usda.bak": b"unrelated backup",
        "artifacts/update/other-ovrtx.log": b"unrelated log",
        "artifacts/update/.worker-private/ovrtx.log": b"private log",
        "artifacts/update/uv-python/motion.usda": b"cached scene",
        "artifacts/update/.venv/cuda-pool.usda": b"runtime scene",
        "motion.usda": b"nonartifact scene",
        "outside.log": b"x" * 1025,
    }
    for name, content in {**kept, **filtered}.items():
        path = report / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    payload = {"tests": [{"nodeid": "ovrtx-update", "artifacts": [
        {"name": Path(name).name, "path": name} for name in kept
    ]}]}
    (report / "ovperf-report.json").write_text(json.dumps(payload), encoding="utf-8")
    archive_path = tmp_path / "collected.tar.gz"
    if collector == "posix":
        with archive_path.open("wb") as output:
            subprocess.run(
                ["sh", "-c", remote._remote_report_archive_script(
                    str(root), report_prefixes=(prefix,) if prefix else (),
                )],
                stdout=output, check=True,
            )
    else:
        completed = subprocess.run(
            [sys.executable, "-c", remote._collection_script_python(str(root))],
            capture_output=True, text=True, check=True,
        )
        archive_path = Path(completed.stdout.strip())
    try:
        destination = tmp_path / "collected"
        remote._extract_tar_archive(archive_path, destination)
        received = destination / prefix
        report_payload = json.loads((received / "ovperf-report.json").read_text(encoding="utf-8"))
        for artifact in report_payload["tests"][0]["artifacts"]:
            assert (received / artifact["path"]).read_bytes() == kept[artifact["path"]]
        for name in filtered:
            assert not (received / name).exists()
    finally:
        archive_path.unlink(missing_ok=True)


@pytest.mark.parametrize("prefix", ["", ".", "../outside", "/absolute"])
def test_report_archive_rejects_unsafe_nested_report_prefix(prefix):
    with pytest.raises(ValueError, match="report prefix"):
        remote._remote_report_archive_script("/report", report_prefixes=(prefix,))


def test_collect_remote_report_uses_filtered_archive_script(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    destination = report_dir / "remotes" / "host-a"
    metadata_dir = destination / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)
    observed = {}

    def fake_run(command, **kwargs):
        observed["command"] = tuple(command)
        payload = b'{"schema_version": 2, "tests": []}\n'
        skipped_payload = (
            "reason\tsize_bytes\tpath\n"
            f"too_large\t{remote.REMOTE_REPORT_ARCHIVE_MAX_FILE_BYTES + 1}\t"
            "./logs/profile.stderr.log\n"
        ).encode("utf-8")
        with tarfile.open(fileobj=kwargs["stdout"], mode="w:gz") as archive:
            info = tarfile.TarInfo("./ovperf-report.json")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
            skipped_info = tarfile.TarInfo(
                f"./{remote.REMOTE_REPORT_ARCHIVE_EXCLUDED_FILES_MANIFEST}"
            )
            skipped_info.size = len(skipped_payload)
            archive.addfile(skipped_info, io.BytesIO(skipped_payload))
        return subprocess.CompletedProcess(command, 0, stderr=b"")

    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess", fake_run)
    remote_report_dir = "/tmp/remote-report"

    result = remote._collect_remote_report(
        config=remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            ssh_command="ssh -F /tmp/ssh_config",
            ssh_options=("-oBatchMode=yes",),
            ssh_collect_timeout_seconds=0.25,
        ),
        host="host-a",
        remote_report_dir=remote_report_dir,
        report_dir=report_dir,
        destination=destination,
        metadata_dir=metadata_dir,
    )

    assert observed["command"] == (
        "ssh",
        "-F",
        "/tmp/ssh_config",
        "-oBatchMode=yes",
        "host-a",
        remote._remote_report_archive_script(remote_report_dir),
    )
    script = observed["command"][-1]
    assert "--exclude=./runtime" in script
    assert "--exclude=./.venv" in script
    assert "--exclude='./.venv/*'" in script
    assert "--exclude='*/.venv'" in script
    assert "--exclude='*/.venv/*'" in script
    assert "--exclude=./isaacsim-venv" in script
    assert "--exclude='./isaacsim-venv/*'" in script
    assert "--exclude='*/isaacsim-venv'" in script
    assert "--exclude='*/isaacsim-venv/*'" in script
    assert "--exclude=./isaacsim-py310-uv-venv" in script
    assert "--exclude='./isaacsim-py310-uv-venv/*'" in script
    assert "--exclude='*/isaacsim-py310-uv-venv'" in script
    assert "--exclude='*/isaacsim-py310-uv-venv/*'" in script
    assert "--exclude=./pip-cache" in script
    assert "--exclude='./pip-cache/*'" in script
    assert "--exclude='*/pip-cache'" in script
    assert "--exclude='*/pip-cache/*'" in script
    assert "--exclude=./tmp" in script
    assert "--exclude='./tmp/*'" in script
    assert "--exclude=./uv-cache" in script
    assert "--exclude='./uv-cache/*'" in script
    assert "--exclude=./uv-python" in script
    assert "--exclude='./uv-python/*'" in script
    assert "--exclude='*/uv-python'" in script
    assert "--exclude='*/uv-python/*'" in script
    assert "--exclude='./runtime/*'" in script
    assert "--exclude='*/runtime'" in script
    assert "--exclude='*/runtime/*'" in script
    assert "--exclude=./runtimes" in script
    assert "--exclude='./runtimes/*'" in script
    assert "--exclude='*/runtimes'" in script
    assert "--exclude='*/runtimes/*'" in script
    assert "--exclude=./xdg-cache" in script
    assert "--exclude='./xdg-cache/*'" in script
    assert "--exclude='*/xdg-cache'" in script
    assert "--exclude='*/xdg-cache/*'" in script
    assert "--exclude=./xdg-data" in script
    assert "--exclude='./xdg-data/*'" in script
    assert "--exclude='*/xdg-data'" in script
    assert "--exclude='*/xdg-data/*'" in script
    assert "--exclude=./tmp-xdg-cache" in script
    assert "--exclude='./tmp-xdg-cache/*'" in script
    assert "--exclude='*/tmp-xdg-cache'" in script
    assert "--exclude='*/tmp-xdg-cache/*'" in script
    assert "--exclude=./tmp-xdg-data" in script
    assert "--exclude='./tmp-xdg-data/*'" in script
    assert "--exclude='*/tmp-xdg-data'" in script
    assert "--exclude='*/tmp-xdg-data/*'" in script
    assert "--exclude='*/extscache'" in script
    assert "--exclude='*/extscache/*'" in script
    assert "--exclude='*/nested_outputs/python'" in script
    assert "--exclude='*/nested_outputs/python/*'" in script
    assert f"-size +{remote.REMOTE_REPORT_ARCHIVE_MAX_FILE_BYTES}c" in script
    assert remote.REMOTE_REPORT_ARCHIVE_EXCLUDED_FILES_MANIFEST in script
    assert '--exclude-from="$exclude_file"' in script
    assert "--ignore-failed-read" in script
    # Extension excludes prune ./artifacts; its separate allowlist keeps renders.
    assert "-path ./artifacts -prune" in script
    assert "-name '*.so'" in script
    assert "-name '*.so.*'" in script
    assert "-name '*.png'" in script
    assert "-name '*.zip'" in script
    assert "-name '*.usd'" in script
    assert "-name '*.usdc'" in script
    assert "-name '*.usda'" in script
    assert "--exclude='*.png'" not in script
    assert result.returncode == 0
    assert result.archive_path is None
    assert (destination / "ovperf-report.json").is_file()
    assert not (metadata_dir / "remote-report.tar.gz").exists()
    assert (
        result.excluded_files_path
        == f"remotes/host-a/{remote.REMOTE_REPORT_ARCHIVE_EXCLUDED_FILES_MANIFEST}"
    )
    assert result.excluded_files_count == 1
    assert result.excluded_files == (
        {
            "reason": "too_large",
            "size_bytes": remote.REMOTE_REPORT_ARCHIVE_MAX_FILE_BYTES + 1,
            "path": "./logs/profile.stderr.log",
        },
    )


def test_collect_remote_report_warns_when_transport_archive_cannot_be_removed(
    tmp_path,
    monkeypatch,
) -> None:
    report_dir = tmp_path / "results"
    destination = report_dir / "remotes" / "host-a"
    metadata_dir = destination / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)

    def fake_run(command, **kwargs):
        payload = b'{"schema_version": 2, "tests": []}\n'
        with tarfile.open(fileobj=kwargs["stdout"], mode="w:gz") as archive:
            info = tarfile.TarInfo("./ovperf-report.json")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        return subprocess.CompletedProcess(command, 0, stderr=b"")

    original_unlink = Path.unlink

    def fail_transport_unlink(path, *args, **kwargs):
        if path.name == "remote-report.tar.gz":
            raise OSError("read-only filesystem")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess", fake_run)
    monkeypatch.setattr(Path, "unlink", fail_transport_unlink)

    result = remote._collect_remote_report(
        config=remote.RemoteRunConfig(hosts=("host-a",), report_dir=report_dir),
        host="host-a",
        remote_report_dir="/tmp/remote-report",
        report_dir=report_dir,
        destination=destination,
        metadata_dir=metadata_dir,
    )

    assert result.returncode == 0
    assert result.archive_path == "remotes/host-a/_ovperf_remote/remote-report.tar.gz"
    stderr = (metadata_dir / "collect-stderr.txt").read_text(encoding="utf-8")
    assert "Could not remove extracted remote report archive" in stderr
    assert "read-only filesystem" in stderr


def _wait_until(predicate, *, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return bool(predicate())


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _kill_pid(pid: int | None) -> None:
    if pid is None:
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return


def test_remote_tmp_cleanup_script_removes_only_matching_prefixes(tmp_path) -> None:
    root = tmp_path / "tmp"
    (root / "ovperf-remote-workspace").mkdir(parents=True)
    (root / "ovperf-remote-workspace" / "f").write_text("x", encoding="utf-8")
    (root / "codex-abc123").mkdir()
    (root / "claude-x").mkdir()
    (root / "uv-cache-ovperf").mkdir()  # must survive: not matched by "ovperf*"
    (root / "unrelated").mkdir()

    script = remote._remote_tmp_cleanup_script(
        ("ovperf", "codex", "claude", "pip"), root=str(root)
    )
    subprocess.run(["bash", "-c", script], check=True)

    assert sorted(p.name for p in root.iterdir()) == ["unrelated", "uv-cache-ovperf"]


def test_remote_tmp_cleanup_script_guards_against_empty_prefix(tmp_path) -> None:
    sentinel = tmp_path / "keep"
    sentinel.write_text("keep")
    script = remote._remote_tmp_cleanup_script(("",), root=str(tmp_path))
    subprocess.run(["sh", "-c", script], check=True)
    assert sentinel.read_text() == "keep"


def test_remote_tmp_cleanup_enabled_defaults_on_and_respects_env() -> None:
    assert remote._remote_tmp_cleanup_enabled({}) is True
    assert remote._remote_tmp_cleanup_enabled({remote.REMOTE_TMP_CLEANUP_ENV: "0"}) is False
    assert remote._remote_tmp_cleanup_enabled({remote.REMOTE_TMP_CLEANUP_ENV: "false"}) is False
    assert remote._remote_tmp_cleanup_enabled({remote.REMOTE_TMP_CLEANUP_ENV: "1"}) is True


def test_remote_tmp_cleanup_prefixes_default_and_override() -> None:
    assert remote._remote_tmp_cleanup_prefixes({}) == remote.DEFAULT_REMOTE_TMP_CLEANUP_PREFIXES
    assert remote._remote_tmp_cleanup_prefixes(
        {remote.REMOTE_TMP_CLEANUP_PREFIXES_ENV: "foo, bar  baz"}
    ) == ("foo", "bar", "baz")


def _ssh_result(
    returncode: int = 0,
    stdout: str = "",
    stderr: str = "",
    *,
    duration: float = 0.0,
):
    return remote.RemoteCommandResult(
        command=("ssh",),
        returncode=returncode,
        duration=duration,
        stdout=stdout,
        stderr=stderr,
    )


def test_probe_remote_home_returns_absolute_home(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        remote, "_run_ssh_command", lambda command, **kwargs: _ssh_result(0, "/home/benchuser\n")
    )
    config = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path)
    assert remote._probe_remote_home(config, "user@host-a") == "/home/benchuser"


def test_probe_remote_home_none_on_failure_or_nonabsolute(tmp_path, monkeypatch) -> None:
    config = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path)

    monkeypatch.setattr(
        remote, "_run_ssh_command", lambda command, **kwargs: _ssh_result(1, "/home/x")
    )
    assert remote._probe_remote_home(config, "h") is None

    monkeypatch.setattr(
        remote, "_run_ssh_command", lambda command, **kwargs: _ssh_result(0, "not-a-path")
    )
    assert remote._probe_remote_home(config, "h") is None

    def _raise(command, **kwargs):
        raise OSError("ssh missing")

    monkeypatch.setattr(remote, "_run_ssh_command", _raise)
    assert remote._probe_remote_home(config, "h") is None


def test_probe_remote_windows_temp_returns_user_temp(tmp_path, monkeypatch) -> None:
    captured = {}

    def fake_run(command, **_kwargs):
        captured["command"] = tuple(command)
        return _ssh_result(0, "C:\\Users\\benchuser\\AppData\\Local\\Temp\r\n")

    monkeypatch.setattr(remote, "_run_ssh_command", fake_run)
    config = remote.RemoteRunConfig(
        hosts=(), report_dir=tmp_path, remote_shell="powershell"
    )

    assert remote._probe_remote_windows_temp(config, "worker") == (
        "C:/Users/benchuser/AppData/Local/Temp"
    )
    assert captured["command"][-1] == "cmd.exe /d /c echo %TEMP%"

    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda command, **_kwargs: _ssh_result(0, "C:\\Users\\bad&path\r\n"),
    )
    assert remote._probe_remote_windows_temp(config, "worker") is None


def test_default_remote_workdir_bases_under_home_when_probed() -> None:
    assert (
        remote._default_remote_workdir(run_id="run-1", run_name="host-a")
        == f"{remote.DEFAULT_REMOTE_WORKDIR_PREFIX}-run-1-host-a"
    )
    assert (
        remote._default_remote_workdir(
            run_id="run-1", run_name="host-a", remote_home="/home/x"
        )
        == "/home/x/.ovperf/workspace-run-1-host-a"
    )

    assert (
        remote._default_remote_workdir(
            run_id="run-1",
            run_name="host-a",
            remote_home="C:/Users/benchuser/AppData/Local/Temp",
            remote_shell="powershell",
        )
        == "C:/Users/benchuser/AppData/Local/Temp/ovperf/workspace-run-1-host-a"
    )
    with pytest.raises(ValueError, match="requires a user TEMP path"):
        remote._default_remote_workdir(
            run_id="run-1", run_name="host-a", remote_shell="powershell"
        )


@pytest.mark.parametrize(
    "remote_report_root",
    (remote.DEFAULT_REMOTE_REPORT_ROOT, "C:/ovperf-remote-runs"),
)
def test_windows_attempt_bases_default_and_legacy_paths_under_user_temp(
    tmp_path, monkeypatch, remote_report_root
) -> None:
    observed = {}

    monkeypatch.setattr(
        remote,
        "_probe_remote_windows_temp",
        lambda config, host: "C:/Users/benchuser/AppData/Local/Temp",
    )
    monkeypatch.setattr(
        remote,
        "_ensure_remote_host_gpu_preflight_setup",
        lambda **_kwargs: remote.RemoteHostGpuPreflightSetupResult(
            attempts=(), reboot=None
        ),
    )

    def fake_sync(**kwargs):
        observed.update(kwargs)
        return remote.RemoteWorkspaceSyncResult(
            command=("scp", "workspace"),
            returncode=1,
            archive_path=None,
            stdout_path="",
            stderr_path="",
            failed_phase="workspace_upload",
        )

    monkeypatch.setattr(remote, "_sync_remote_workspace", fake_sync)
    config = remote.RemoteRunConfig(
        hosts=("worker",),
        report_dir=tmp_path,
        executor_type="gtl",
        remote_shell="powershell",
        remote_report_root=remote_report_root,
        include_localhost=False,
    )

    result = remote._run_remote_host_attempt(
        config=config,
        host="worker",
        run_name="worker",
        run_id="run",
        report_dir=tmp_path,
        pytest_args=("tests/test_sample.py::test_case",),
    )

    assert observed["remote_workdir"] == (
        "C:/Users/benchuser/AppData/Local/Temp/ovperf/workspace-run-worker"
    )
    assert observed["remote_report_dir"] == (
        "C:/Users/benchuser/AppData/Local/Temp/ovperf/runs/run/worker"
    )
    assert observed["config"].remote_report_root == (
        "C:/Users/benchuser/AppData/Local/Temp/ovperf/runs"
    )
    assert result["failed_phase"] == "workspace_upload"


def test_remote_workdir_home_default_vs_explicit_override(tmp_path) -> None:
    default_config = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path)
    assert (
        remote._remote_workdir(
            default_config, run_id="run-1", run_name="host-a", remote_home="/home/x"
        )
        == "/home/x/.ovperf/workspace-run-1-host-a"
    )
    # An explicit remote_workdir override is respected, not rebased under $HOME.
    override_config = remote.RemoteRunConfig(
        hosts=(), report_dir=tmp_path, remote_workdir="/custom/wd"
    )
    assert (
        remote._remote_workdir(
            override_config, run_id="run-1", run_name="host-a", remote_home="/home/x"
        )
        == "/custom/wd"
    )


def test_report_paths_follow_home_based_report_root(tmp_path) -> None:
    # Once the report root is rebased under $HOME, the report dir + dotenv (and
    # the TMPDIR/uv-cache derived from the report dir) follow.
    config = remote.RemoteRunConfig(
        hosts=(), report_dir=tmp_path, remote_report_root="/home/x/.ovperf/runs"
    )
    assert (
        remote._remote_report_dir(config, run_id="run-1", run_name="host-a")
        == "/home/x/.ovperf/runs/run-1/host-a"
    )
    assert (
        remote._remote_dotenv_path(config, run_id="run-1", run_name="host-a")
        == "/home/x/.ovperf/runs/run-1/.host-a-private/ovperf-remote.env"
    )


def test_run_remote_host_bases_paths_under_probed_home(tmp_path, monkeypatch) -> None:
    # With $HOME probed and no explicit overrides, both roots rebase under
    # <home>/.ovperf (workspace + report dir/dotenv/tmp/uv-cache), off /tmp.
    report_dir = tmp_path / "results"
    observed = {}

    def fake_run_ssh_command(command, *, timeout, input_text=None):
        observed["command"] = tuple(command)
        return remote.RemoteCommandResult(
            command=tuple(command),
            returncode=0,
            duration=0.1,
            stdout="remote stdout\n",
            stderr="",
        )

    def fake_collect_remote_report(
        *, config, host, remote_report_dir, report_dir, destination, metadata_dir
    ):
        (destination / "ovperf-report.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "exitstatus": 0,
                    "summary": {"total": 1, "passed": 1, "failed": 0, "skipped": 0},
                    "tests": [],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return remote.RemoteCollectResult(
            command=("ssh", host, "tar"), returncode=0, stderr_path=None, archive_path=None
        )

    _patch_successful_workspace_sync(monkeypatch)
    _patch_successful_preflight(monkeypatch)
    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)
    monkeypatch.setattr(remote, "_probe_remote_home", lambda config, host: "/home/probe")
    monkeypatch.setattr(remote, "_collect_remote_report", fake_collect_remote_report)

    result = remote._run_remote_host(
        config=remote.RemoteRunConfig(
            hosts=("host-a",),
            report_dir=report_dir,
            gpu_enabled=False,
            run_id="run-1",
        ),
        host="host-a",
        run_name="host-a",
        run_id="run-1",
        report_dir=report_dir,
        pytest_args=("tests/perf/test_sample.py::test_case",),
    )

    assert result["remote_workdir"] == "/home/probe/.ovperf/workspace-run-1-host-a"
    assert result["remote_report_dir"] == "/home/probe/.ovperf/runs/run-1/host-a"
    assert result["remote_temp_dir"] == "/home/probe/.ovperf/runs/run-1/host-a/tmp"
    remote_script = observed["command"][-1]
    assert "cd /home/probe/.ovperf/workspace-run-1-host-a" in remote_script
    assert "/tmp/ovperf-remote-" not in remote_script


def test_remote_worker_environment_stamps_launcher_build(monkeypatch) -> None:
    from ovperf.git_metadata import OvperfBuild

    # The worker has no .git, so the launcher's build identity is stamped into
    # the worker environment for the ovperf process to report and record.
    remote._launcher_build_assignments.cache_clear()
    monkeypatch.setattr(
        remote,
        "resolve_ovperf_build",
        lambda: OvperfBuild(version="2.0.0", commit_sha="f" * 40, dirty=True, source="git"),
    )
    try:
        command = remote._remote_worker_environment_command(
            worker_host="host-a", worker_run_name="run-1"
        )
    finally:
        remote._launcher_build_assignments.cache_clear()

    assert f"{remote.WORKER_HOST_ENV}=host-a" in command
    assert f"{remote.BUILD_VERSION_ENV}=2.0.0" in command
    assert f"{remote.BUILD_COMMIT_ENV}={'f' * 40}" in command
    assert f"{remote.BUILD_DIRTY_ENV}=1" in command


def test_remote_worker_environment_omits_build_when_unresolved(monkeypatch) -> None:
    from ovperf.git_metadata import OvperfBuild

    remote._launcher_build_assignments.cache_clear()
    monkeypatch.setattr(
        remote,
        "resolve_ovperf_build",
        lambda: OvperfBuild(version=None, commit_sha=None, dirty=None, source="unknown"),
    )
    try:
        command = remote._remote_worker_environment_command(
            worker_host="host-a", worker_run_name="run-1"
        )
    finally:
        remote._launcher_build_assignments.cache_clear()

    assert remote.BUILD_VERSION_ENV not in command
    assert remote.BUILD_COMMIT_ENV not in command
    assert remote.BUILD_DIRTY_ENV not in command


def test_probe_remote_hardware_fingerprint_parses_target_json(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_run_ssh_command(command, *, timeout, input_text=None):
        captured["command"] = tuple(command)
        return remote.RemoteCommandResult(
            command=tuple(command),
            returncode=0,
            duration=0.1,
            stdout=json.dumps({"hash": "target-hash", "details": {"cpu": {}}}) + "\n",
            stderr="",
        )

    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)

    fingerprint = _REAL_PROBE_REMOTE_HARDWARE_FINGERPRINT(
        remote.RemoteRunConfig(hosts=("host-a",), report_dir=Path(".")),
        "host-a",
    )

    assert fingerprint == {"hash": "target-hash", "details": {"cpu": {}}}
    # Runs the collection on the target over ssh.
    assert "python3" in captured["command"][-1]
    assert "base64 -d" in captured["command"][-1]


def test_probe_remote_hardware_fingerprint_is_best_effort(monkeypatch) -> None:
    def fake_run_ssh_command(command, *, timeout, input_text=None):
        return remote.RemoteCommandResult(
            command=tuple(command),
            returncode=0,
            duration=0.1,
            stdout="not json at all\n",
            stderr="",
        )

    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)

    fingerprint = _REAL_PROBE_REMOTE_HARDWARE_FINGERPRINT(
        remote.RemoteRunConfig(hosts=("host-a",), report_dir=Path(".")),
        "host-a",
    )

    assert fingerprint is None


def test_probe_remote_hardware_fingerprint_handles_ssh_failure(monkeypatch) -> None:
    def fake_run_ssh_command(command, *, timeout, input_text=None):
        return remote.RemoteCommandResult(
            command=tuple(command),
            returncode=255,
            duration=0.1,
            stdout="",
            stderr="ssh: connect failed\n",
        )

    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh_command)

    fingerprint = _REAL_PROBE_REMOTE_HARDWARE_FINGERPRINT(
        remote.RemoteRunConfig(hosts=("host-a",), report_dir=Path(".")),
        "host-a",
    )

    assert fingerprint is None


def test_aggregate_hardware_fingerprint_uses_first_worker_report() -> None:
    aggregate = remote._aggregate_hardware_fingerprint(
        [
            {"hardware_fingerprint": None},
            {"hardware_fingerprint": {"hash": "worker-b"}},
            {"hardware_fingerprint": {"hash": "worker-c"}},
        ]
    )

    assert aggregate == {"hash": "worker-b"}


def test_aggregate_hardware_fingerprint_marks_unknown_never_orchestrator() -> None:
    # No worker reported hardware: record an explicit unknown marker rather than
    # falling back to the orchestrator's (e.g. GTL server) hardware.
    aggregate = remote._aggregate_hardware_fingerprint(
        [{"hardware_fingerprint": None}, {"hardware_fingerprint": {}}]
    )

    assert aggregate["unknown"] is True
    assert aggregate["title"] == "Unknown hardware"
    assert remote.hardware_module.hardware_fingerprint_title(aggregate) == (
        "Unknown hardware"
    )


def test_run_remote_host_stamps_target_hardware_when_run_fails(
    tmp_path, monkeypatch
) -> None:
    report_dir = tmp_path / "results"

    def fake_attempt(**kwargs):
        # A setup failure before the worker writes a report.
        return {
            "host": "host-a",
            "run_name": "host-a",
            "outcome": "failed",
            "hardware_fingerprint": None,
        }

    monkeypatch.setattr(remote, "_run_remote_host_attempt", fake_attempt)
    monkeypatch.setattr(
        remote,
        "_probe_remote_hardware_fingerprint",
        lambda config, host: {"hash": "target-hash"},
    )

    result = remote._run_remote_host(
        config=remote.RemoteRunConfig(hosts=("host-a",), report_dir=report_dir),
        host="host-a",
        run_name="host-a",
        run_id="run-1",
        report_dir=report_dir,
        pytest_args=(),
    )

    # The booked machine's hardware, not the orchestrator's fallback.
    assert result["hardware_fingerprint"] == {"hash": "target-hash"}


def test_run_remote_host_keeps_worker_reported_hardware_on_success(
    tmp_path, monkeypatch
) -> None:
    report_dir = tmp_path / "results"

    def fake_attempt(**kwargs):
        return {
            "host": "host-a",
            "run_name": "host-a",
            "outcome": "passed",
            "hardware_fingerprint": {"hash": "worker-reported"},
        }

    def fail_if_probed(config, host):
        raise AssertionError("probe must not run when the worker reported hardware")

    monkeypatch.setattr(remote, "_run_remote_host_attempt", fake_attempt)
    monkeypatch.setattr(remote, "_probe_remote_hardware_fingerprint", fail_if_probed)

    result = remote._run_remote_host(
        config=remote.RemoteRunConfig(hosts=("host-a",), report_dir=report_dir),
        host="host-a",
        run_name="host-a",
        run_id="run-1",
        report_dir=report_dir,
        pytest_args=(),
    )

    assert result["hardware_fingerprint"] == {"hash": "worker-reported"}


def test_remote_ovperf_command_propagates_capture(tmp_path) -> None:
    cfg = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, executor_type="gtl")
    cmd = remote._remote_ovperf_command(
        cfg,
        remote_report_dir="/remote/rep",
        pytest_args=("node::id",),
        capture="nsys",
    )
    assert "--capture" in cmd
    assert cmd[cmd.index("--capture") + 1] == "nsys"
    # capture flag precedes the pytest args separator
    assert cmd.index("--capture") < cmd.index("--")


def test_remote_ovperf_command_omits_capture_by_default(tmp_path) -> None:
    cfg = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, executor_type="gtl")
    cmd = remote._remote_ovperf_command(
        cfg, remote_report_dir="/remote/rep", pytest_args=("node::id",)
    )
    assert "--capture" not in cmd


def test_remote_ovperf_phases_forward_canonical_ovlib_versions(tmp_path) -> None:
    cfg = remote.RemoteRunConfig(
        hosts=(),
        report_dir=tmp_path,
        executor_type="gtl",
        capture="nsys",
        ovlib_versions={
            "ovstage": "0.1.0.346039",
            "ovrtx": "0.4.0.346409",
        },
    )

    phases = remote._remote_ovperf_phases(
        cfg, remote_report_dir="/remote/rep", pytest_args=("node::id",)
    )

    assert len(phases) == 2
    for phase in phases:
        index = phase.index("--ovlib-versions")
        assert phase[index + 1] == (
            '{"ovrtx":"0.4.0.346409","ovstage":"0.1.0.346039"}'
        )
        assert index < phase.index("--")


def test_remote_ovperf_phases_bench_only_without_capture(tmp_path) -> None:
    cfg = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, executor_type="gtl")
    phases = remote._remote_ovperf_phases(
        cfg, remote_report_dir="/remote/rep", pytest_args=("node::id",)
    )
    assert len(phases) == 1
    (bench,) = phases
    assert "--capture" not in bench


def test_remote_ovperf_phases_adds_explicit_capture_pass(tmp_path) -> None:
    cfg = remote.RemoteRunConfig(
        hosts=(), report_dir=tmp_path, executor_type="gtl", capture="nsys"
    )
    phases = remote._remote_ovperf_phases(
        cfg, remote_report_dir="/remote/rep", pytest_args=("node::id",)
    )
    # A clean benchmark pass first, then the explicit capture pass.
    assert len(phases) == 2
    bench, capture = phases
    assert "--capture" not in bench
    assert "--capture" in capture
    assert capture[capture.index("--capture") + 1] == "nsys"
    # Both passes target the same report dir; the capture pass self-nests its
    # Nsight output under nsys/, so the clean benchmark numbers survive.
    assert bench.count("/remote/rep") == 1
    assert capture.count("/remote/rep") == 1


def test_remote_capture_defers_ovstage_symbol_selection_to_worker(tmp_path) -> None:
    cfg = remote.RemoteRunConfig(
        hosts=(), report_dir=tmp_path, executor_type="gtl", capture="nsys"
    )

    bench, capture = remote._remote_ovperf_phases(
        cfg, remote_report_dir="/remote/rep", pytest_args=("node::id",)
    )

    assert "--capture" not in bench
    assert capture[capture.index("--capture") + 1] == "nsys"
    assert not any("debug-symbols" in argument for argument in (*bench, *capture))


def test_remote_ovperf_phases_capture_carries_gpu_metrics_flag(tmp_path) -> None:
    cfg = remote.RemoteRunConfig(
        hosts=(),
        report_dir=tmp_path,
        executor_type="gtl",
        capture="nsys",
        capture_gpu_metrics=True,
    )
    bench, capture = remote._remote_ovperf_phases(
        cfg, remote_report_dir="/remote/rep", pytest_args=("node::id",)
    )
    # Only the capture phase runs under sudo for GPU hardware metrics; the
    # clean benchmark pass stays unprivileged.
    assert "--capture-gpu-metrics" not in bench
    assert "--capture-gpu-metrics" in capture


def test_remote_ovperf_phases_omit_gpu_metrics_by_default(tmp_path) -> None:
    cfg = remote.RemoteRunConfig(
        hosts=(), report_dir=tmp_path, executor_type="gtl", capture="nsys"
    )
    for phase in remote._remote_ovperf_phases(
        cfg, remote_report_dir="/remote/rep", pytest_args=("node::id",)
    ):
        assert "--capture-gpu-metrics" not in phase


@pytest.mark.parametrize("mode", ["nsys", "nsys-split"])
@pytest.mark.parametrize("flag, enabled", [("--capture-cpu-sampling", True), ("--no-capture-cpu-sampling", False)])
def test_remote_cpu_sampling_override_applies_only_to_capture(tmp_path, mode, flag, enabled) -> None:
    from ovperf import remote_cli

    args, pytest_args = remote_cli._parse_args(["--capture", mode, flag, "node::id"], env={})
    assert args.capture_cpu_sampling is enabled
    assert pytest_args == ["node::id"]
    cfg = remote.RemoteRunConfig(
        hosts=(), report_dir=tmp_path, capture=mode,
        capture_cpu_sampling=args.capture_cpu_sampling,
    )
    bench, capture = remote._remote_ovperf_phases(
        cfg, remote_report_dir="/remote/rep", pytest_args=pytest_args,
    )
    assert flag not in bench
    assert capture.index(flag) < capture.index("--")


def test_remote_run_script_runs_capture_phase_with_worker_env() -> None:
    bench = ("uv", "run", "ovperf", "t.py")
    capture = ("uv", "run", "ovperf", "t.py", "--capture", "nsys")
    script = remote._remote_run_script(
        worker_host="host-a",
        worker_run_name="host-a",
        remote_workdir="/repo",
        remote_report_dir="/repo/out",
        remote_commands=(bench, capture),
    )

    worker_env = remote._remote_worker_environment_command(
        worker_host="host-a", worker_run_name="host-a"
    )
    # Each phase carries the worker-identity env and bench precedes capture.
    assert script.count(worker_env) == 2
    assert script.index(shlex.join(bench)) < script.index(shlex.join(capture))


def _run_phases_fragment(fragment: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["sh", "-c", fragment], capture_output=True, text=True, timeout=30
    )


def test_remote_phases_command_single_phase_is_the_plain_command() -> None:
    fragment = remote._remote_phases_command("A=1", (("echo", "run"),))
    assert fragment == "A=1 echo run"


def test_remote_phases_command_runs_capture_after_failed_bench(tmp_path) -> None:
    # The capture pass is most valuable exactly when the benchmark regressed:
    # a failing bench must not skip it, and the run reports the bench failure.
    log = tmp_path / "phases.log"
    bench = ("sh", "-c", f"echo bench >> {shlex.quote(str(log))}; exit 3")
    capture = ("sh", "-c", f"echo capture >> {shlex.quote(str(log))}; exit 5")

    result = _run_phases_fragment(
        remote._remote_phases_command("OVPERF_PHASE_TEST=1", (bench, capture))
    )

    assert log.read_text(encoding="utf-8").split() == ["bench", "capture"]
    assert result.returncode == 3


def test_remote_phases_command_reports_capture_failure_after_green_bench(
    tmp_path,
) -> None:
    # The operator explicitly asked for a capture; losing it must fail loudly.
    log = tmp_path / "phases.log"
    bench = ("sh", "-c", f"echo bench >> {shlex.quote(str(log))}")
    capture = ("sh", "-c", f"echo capture >> {shlex.quote(str(log))}; exit 5")

    result = _run_phases_fragment(
        remote._remote_phases_command("OVPERF_PHASE_TEST=1", (bench, capture))
    )

    assert log.read_text(encoding="utf-8").split() == ["bench", "capture"]
    assert result.returncode == 5


def test_remote_phases_stop_at_lease_deadline_after_green_bench(tmp_path) -> None:
    benchmark = tmp_path / "benchmark.txt"
    capture = tmp_path / "capture.txt"
    bench = ("sh", "-c", f"echo passed > {shlex.quote(str(benchmark))}")
    profile = ("sh", "-c", f"sleep 3; echo captured > {shlex.quote(str(capture))}")

    result = _run_phases_fragment(
        remote._remote_phases_command(
            "OVPERF_PHASE_TEST=1", (bench, profile),
            deadline_epoch_seconds=int(time.time()) + 2,
        )
    )

    assert result.returncode == 124
    assert benchmark.read_text().strip() == "passed"
    assert not capture.exists()


def test_remote_phases_command_exits_zero_when_all_phases_pass(tmp_path) -> None:
    log = tmp_path / "phases.log"
    bench = ("sh", "-c", f"echo bench >> {shlex.quote(str(log))}")
    capture = ("sh", "-c", f"echo capture >> {shlex.quote(str(log))}")

    result = _run_phases_fragment(
        remote._remote_phases_command("OVPERF_PHASE_TEST=1", (bench, capture))
    )

    assert log.read_text(encoding="utf-8").split() == ["bench", "capture"]
    assert result.returncode == 0


def test_report_archive_script_keeps_nsys_capture_over_size_cap() -> None:
    # A remote --capture run's .nsys-rep routinely exceeds the generic per-file
    # size cap; it must be exempted so the capture is actually collected back.
    assert "*.nsys-rep" in remote.REMOTE_REPORT_ARTIFACT_KEEP_PATTERNS
    script = remote._remote_report_archive_script("/remote/rep")
    assert "-name '*.nsys-rep'" in script


def test_teardown_backend_detaches_vs_releases() -> None:
    # The teardown finally keeps the booking (backend.detach) when a detach was
    # requested and the backend supports it, else releases. A backend without a
    # detach() releases on both paths.
    class _Backend:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def detach(self, workers, *, config) -> None:
            self.calls.append("detach")

        def release(self, workers, *, config) -> None:
            self.calls.append("release")

    class _NoDetach:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def release(self, workers, *, config) -> None:
            self.calls.append("release")

    remote._REMOTE_DETACH_REQUESTED.clear()
    normal = _Backend()
    remote._teardown_executor(normal, [], config=None)
    assert normal.calls == ["release"]

    remote._REMOTE_DETACH_REQUESTED.set()
    try:
        detaching = _Backend()
        remote._teardown_executor(detaching, [], config=None)
        assert detaching.calls == ["detach"]

        no_detach = _NoDetach()
        remote._teardown_executor(no_detach, [], config=None)
        assert no_detach.calls == ["release"]
    finally:
        remote._REMOTE_DETACH_REQUESTED.clear()


def _detached_poll_bytes(
    *, log: bytes = b"", status: str = "NONE", logsize: int = 0, alive: int = 1
) -> bytes:
    return log + (
        f"\x1eOVPERF_DETACHED_CTRL status={status} logsize={logsize} alive={alive}\n"
    ).encode()


class _FakePolls:
    """Serve a scripted list of poll stdout blobs, then repeat the last one."""

    def __init__(self, blobs: list[bytes]) -> None:
        self._blobs = blobs
        self.calls = 0

    def __call__(self, command, *, timeout, text=False, **kwargs):
        idx = min(self.calls, len(self._blobs) - 1)
        self.calls += 1
        return types.SimpleNamespace(stdout=self._blobs[idx], returncode=0)


def test_remote_detached_launch_script_wraps_body_idempotently() -> None:
    script = remote._remote_run_script(
        worker_host="h",
        worker_run_name="r",
        remote_workdir="/work",
        remote_report_dir="/rep",
        remote_commands=[["ovperf"]],
        detached=True,
    )
    # The idempotent guard, the detached session launch, and the pid/status
    # bookkeeping must all be present.
    assert "/rep/.ovperf_run" in script
    assert 'if [ ! -f "$run_dir/status" ]' in script
    assert "kill -0" in script
    assert "setsid sh -c" in script
    assert 'echo $$ > "$d/pid"' in script
    assert 'echo $? > "$d/status"' in script
    # The backgrounded setsid must detach all three std fds from the ssh
    # channel, or the launching ssh blocks until the render exits (times out).
    assert '"$run_dir" "$run_umask" </dev/null >/dev/null 2>&1 &' in script
    assert "OVPERF_RUN_EOF" in script
    # Non-detached returns the raw inline body (historical behavior); the
    # detached script embeds that exact body inside the heredoc.
    inline = remote._remote_run_script(
        worker_host="h",
        worker_run_name="r",
        remote_workdir="/work",
        remote_report_dir="/rep",
        remote_commands=[["ovperf"]],
    )
    assert "setsid" not in inline
    assert inline in script


def test_run_detached_ssh_job_streams_and_returns_status(monkeypatch) -> None:
    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda command, **kw: remote.RemoteCommandResult(
            command=tuple(command), returncode=0, duration=0.0, stdout="", stderr=""
        ),
    )
    monkeypatch.setattr(
        remote, "_ssh_remote_command", lambda config, *, host, remote_script: ("ssh",)
    )
    polls = _FakePolls(
        [
            _detached_poll_bytes(log=b"hello ", logsize=6, alive=1),
            _detached_poll_bytes(log=b"world", status="0", logsize=11, alive=0),
        ]
    )
    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess", polls)
    result = remote._run_detached_ssh_job(
        remote.RemoteRunConfig(hosts=("h",), report_dir=Path("/tmp")),
        host="h",
        launch_command=("ssh", "launch"),
        remote_report_dir="/rep",
        timeout=60.0,
        sleep=lambda _s: None,
    )
    assert result.returncode == 0
    assert result.stdout == "hello world"


def test_run_detached_ssh_job_detects_crash_without_status(monkeypatch) -> None:
    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda command, **kw: remote.RemoteCommandResult(
            command=tuple(command), returncode=0, duration=0.0, stdout="", stderr=""
        ),
    )
    monkeypatch.setattr(
        remote, "_ssh_remote_command", lambda config, *, host, remote_script: ("ssh",)
    )
    polls = _FakePolls(
        [
            _detached_poll_bytes(logsize=0, alive=1),
            _detached_poll_bytes(logsize=0, alive=0),
            _detached_poll_bytes(logsize=0, alive=0),
        ]
    )
    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess", polls)
    result = remote._run_detached_ssh_job(
        remote.RemoteRunConfig(hosts=("h",), report_dir=Path("/tmp")),
        host="h",
        launch_command=("ssh", "launch"),
        remote_report_dir="/rep",
        timeout=60.0,
        sleep=lambda _s: None,
    )
    assert result.returncode == 1
    assert "without recording a status" in result.stderr


def test_run_detached_ssh_job_times_out(monkeypatch) -> None:
    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda command, **kw: remote.RemoteCommandResult(
            command=tuple(command), returncode=0, duration=0.0, stdout="", stderr=""
        ),
    )
    monkeypatch.setattr(
        remote, "_ssh_remote_command", lambda config, *, host, remote_script: ("ssh",)
    )
    polls = _FakePolls([_detached_poll_bytes(logsize=0, alive=1)])
    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess", polls)
    result = remote._run_detached_ssh_job(
        remote.RemoteRunConfig(hosts=("h",), report_dir=Path("/tmp")),
        host="h",
        launch_command=("ssh", "launch"),
        remote_report_dir="/rep",
        timeout=0.0,
        sleep=lambda _s: None,
    )
    assert result.returncode == 124
    assert "timed out" in result.stderr


def test_run_detached_ssh_job_launch_failure_short_circuits(monkeypatch) -> None:
    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda command, **kw: remote.RemoteCommandResult(
            command=tuple(command),
            returncode=255,
            duration=0.0,
            stdout="",
            stderr="ssh: connect refused",
        ),
    )
    called = {"polled": False}

    def _never_poll(*a, **k):
        called["polled"] = True
        raise AssertionError("must not poll after a failed launch")

    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess", _never_poll)
    result = remote._run_detached_ssh_job(
        remote.RemoteRunConfig(hosts=("h",), report_dir=Path("/tmp")),
        host="h",
        launch_command=("ssh", "launch"),
        remote_report_dir="/rep",
        timeout=60.0,
        sleep=lambda _s: None,
    )
    assert result.returncode == 255
    assert called["polled"] is False
    assert "detached remote launch failed" in result.stderr


def test_run_remote_host_attempt_reattach_skips_setup(tmp_path, monkeypatch) -> None:
    class _Sentinel(Exception):
        pass

    def _boom(*_a, **_k):
        raise AssertionError("remote setup must be skipped on reattach")

    # Any remote setup call on the reattach path would clobber the live render.
    monkeypatch.setattr(remote, "_probe_remote_home", lambda *a, **k: None)
    monkeypatch.setattr(remote, "_ensure_remote_host_gpu_preflight_setup", _boom)
    monkeypatch.setattr(remote, "_sync_remote_workspace", _boom)
    monkeypatch.setattr(remote, "_ensure_remote_host_shared_setup", _boom)
    monkeypatch.setattr(remote, "_upload_remote_dotenv", _boom)

    captured = {}

    def _fake_detached(config, *, host, launch_command, remote_report_dir, timeout, launch):
        captured["launch"] = launch
        raise _Sentinel()  # short-circuit before COLLECT

    monkeypatch.setattr(remote, "_run_detached_ssh_job", _fake_detached)
    metadata_dir = tmp_path / "remotes" / "w" / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)
    (metadata_dir / "remote-command.json").write_text(json.dumps({
        "remote_workdir": "/orig/workdir",
        "remote_report_dir": "/orig/report",
        "remote_temp_dir": "/orig/tmp",
        "remote_uv_cache_dir": "/orig/uv",
    }), encoding="utf-8")

    config = remote.RemoteRunConfig(
        hosts=("h",),
        report_dir=tmp_path,
        executor_type="gtl",
        detached_run=True,
        reattach=True,
    )
    with pytest.raises(_Sentinel):
        remote._run_remote_host_attempt(
            config=config,
            host="h",
            run_name="w",
            run_id="r",
            report_dir=tmp_path,
            pytest_args=(),
        )
    # Reattach polls the already-running render rather than relaunching it.
    assert captured["launch"] is False


def test_run_detached_ssh_job_reattach_absent_target_fails_fast(monkeypatch) -> None:
    # Reattach (launch=False) to a render that already died without writing a
    # status: every poll reports alive=0/status=NONE. This must trip the bounded
    # crash-strike fallback in a few polls, NOT wait out the whole render timeout
    # (which would delay the leak-safe cancel by hours).
    monkeypatch.setattr(
        remote, "_ssh_remote_command", lambda config, *, host, remote_script: ("ssh",)
    )
    polls = _FakePolls([_detached_poll_bytes(logsize=0, alive=0)])
    monkeypatch.setattr(remote, "_run_tracked_ssh_subprocess", polls)
    result = remote._run_detached_ssh_job(
        remote.RemoteRunConfig(hosts=("h",), report_dir=Path("/tmp")),
        host="h",
        launch_command=("ssh", "launch"),
        remote_report_dir="/rep",
        timeout=3600.0,  # long: the fast-fail must not depend on the timeout
        launch=False,
        sleep=lambda _s: None,
    )
    assert result.returncode == 1
    assert "without recording a status" in result.stderr
    # Bounded: failed within a strike or two, not by exhausting the deadline.
    assert polls.calls <= remote._DETACHED_DEATH_STRIKES + 1


def test_run_remote_host_attempt_reattach_uses_persisted_remote_paths(
    tmp_path, monkeypatch
) -> None:
    # reattach must poll the ORIGINAL remote dir from remote-command.json, not a
    # freshly-derived path (which embeds a new per-invocation uuid).
    def _boom(*_a, **_k):
        raise AssertionError("remote setup must be skipped on reattach")

    monkeypatch.setattr(remote, "_probe_remote_home", lambda *a, **k: None)
    monkeypatch.setattr(remote, "_ensure_remote_host_gpu_preflight_setup", _boom)
    monkeypatch.setattr(remote, "_sync_remote_workspace", _boom)
    monkeypatch.setattr(remote, "_ensure_remote_host_shared_setup", _boom)
    monkeypatch.setattr(remote, "_upload_remote_dotenv", _boom)

    md = tmp_path / "remotes" / "w" / "_ovperf_remote"
    md.mkdir(parents=True)
    (md / "remote-command.json").write_text(
        json.dumps(
            {
                "remote_workdir": "/orig/workdir",
                "remote_report_dir": "/orig/report",
                "remote_temp_dir": "/orig/tmp",
                "remote_uv_cache_dir": "/orig/uv",
            }
        ),
        encoding="utf-8",
    )

    captured = {}

    class _Sentinel(Exception):
        pass

    def _fake_detached(config, *, host, launch_command, remote_report_dir, timeout, launch):
        captured["remote_report_dir"] = remote_report_dir
        raise _Sentinel()

    monkeypatch.setattr(remote, "_run_detached_ssh_job", _fake_detached)

    config = remote.RemoteRunConfig(
        hosts=("h",),
        report_dir=tmp_path,
        executor_type="gtl",
        detached_run=True,
        reattach=True,
    )
    with pytest.raises(_Sentinel):
        remote._run_remote_host_attempt(
            config=config,
            host="h",
            run_name="w",
            run_id="r",
            report_dir=tmp_path,
            pytest_args=(),
        )
    assert captured["remote_report_dir"] == "/orig/report"


@pytest.mark.parametrize("artifact_run_name", ("w-2", "w-3"))
def test_run_remote_host_attempt_reattach_prefers_state_root_manifest(
    tmp_path, monkeypatch, artifact_run_name
) -> None:
    # The detach ack persists a manifest for each active assignment under the
    # state root; reattach must use the exact artifact even when the report-dir
    # copy of
    # remote-command.json did not survive the restart.
    def _boom(*_a, **_k):
        raise AssertionError("remote setup must be skipped on reattach")

    monkeypatch.setattr(remote, "_probe_remote_home", lambda *a, **k: None)
    monkeypatch.setattr(remote, "_ensure_remote_host_gpu_preflight_setup", _boom)
    monkeypatch.setattr(remote, "_sync_remote_workspace", _boom)
    monkeypatch.setattr(remote, "_ensure_remote_host_shared_setup", _boom)
    monkeypatch.setattr(remote, "_upload_remote_dotenv", _boom)

    state_dir = tmp_path / "state" / "runs" / "r"
    manifest_dir = state_dir / "reattach-manifests"
    manifest_dir.mkdir(parents=True)
    (manifest_dir / f"{artifact_run_name}.json").write_text(
        json.dumps(
            {
                "remote_workdir": "/orig/workdir",
                "remote_report_dir": f"/orig/{artifact_run_name}",
                "remote_temp_dir": "/orig/tmp",
                "remote_uv_cache_dir": "/orig/uv",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(
        "OVPERF_GTL_JOURNAL_PATH", str(state_dir / "gtl-journal.json")
    )
    # No report-dir remote-command.json: only the state-root manifest exists.

    captured = {}

    class _Sentinel(Exception):
        pass

    def _fake_detached(config, *, host, launch_command, remote_report_dir, timeout, launch):
        captured["remote_report_dir"] = remote_report_dir
        raise _Sentinel()

    monkeypatch.setattr(remote, "_run_detached_ssh_job", _fake_detached)

    config = remote.RemoteRunConfig(
        hosts=("h",),
        report_dir=tmp_path,
        executor_type="gtl",
        detached_run=True,
        reattach=True,
    )
    with pytest.raises(_Sentinel):
        remote._run_remote_host_attempt(
            config=config,
            host="h",
            run_name="w",
            artifact_run_name=artifact_run_name,
            isolate_remote_workdir=True,
            run_id="r",
            report_dir=tmp_path,
            pytest_args=(),
        )
    assert captured["remote_report_dir"] == f"/orig/{artifact_run_name}"


def test_gtl_reattach_rejects_missing_exact_manifest(tmp_path, monkeypatch) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    monkeypatch.setenv(
        "OVPERF_GTL_JOURNAL_PATH", str(state_dir / "gtl-journal.json")
    )
    metadata_dir = tmp_path / "remotes" / "w-2" / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)
    stale_manifest = {
        "remote_workdir": "/stale/workdir",
        "remote_report_dir": "/stale/report",
        "remote_temp_dir": "/stale/tmp",
        "remote_uv_cache_dir": "/stale/uv",
    }
    (state_dir / "reattach-manifest.json").write_text(json.dumps(stale_manifest))
    (metadata_dir / "remote-command.json").write_text(json.dumps(stale_manifest))
    monkeypatch.setattr(
        remote, "_probe_remote_home",
        lambda *_a, **_k: pytest.fail("reattach must not probe remote home"),
    )
    monkeypatch.setattr(
        remote, "_run_detached_ssh_job",
        lambda *_a, **_k: pytest.fail("reattach must not poll a stale path"),
    )
    config = remote.RemoteRunConfig(
        hosts=("h",), report_dir=tmp_path, executor_type="gtl",
        detached_run=True, reattach=True,
    )
    with pytest.raises(RuntimeError, match="missing remote command manifest"):
        remote._run_remote_host_attempt(
            config=config, host="h", run_name="w", artifact_run_name="w-2",
            isolate_remote_workdir=True, run_id="r", report_dir=tmp_path,
            pytest_args=(),
        )


def test_run_remote_host_attempt_reattach_continuation_runs_full_setup(
    tmp_path, monkeypatch
) -> None:
    # A reattached run that continues its pending queue dispatches NEW worker
    # attempts (artifact_run_name "<worker>-2", …) into fresh isolated
    # workspaces. Those attempts must NOT inherit the resumed attempt's
    # setup-skip: their workspace was never synced, so skipping setup makes the
    # remote run.sh cd into a nonexistent dir and exit 1 (prod run
    # 20260909T115729Z-c434e494). Only the first assignment (the detached
    # render itself) skips setup.
    setup_calls: list[str] = []

    monkeypatch.setattr(remote, "_probe_remote_home", lambda *a, **k: None)
    monkeypatch.setattr(remote, "_create_remote_gtl_private_root", lambda *a, **k: "/tmp/ovperf-gtl-test")
    monkeypatch.setattr(
        remote,
        "_ensure_remote_host_gpu_preflight_setup",
        lambda *a, **k: setup_calls.append("gpu")
        or remote._REATTACH_SKIPPED_GPU_SETUP,
    )
    monkeypatch.setattr(
        remote,
        "_sync_remote_workspace",
        lambda *a, **k: setup_calls.append("sync")
        or remote._REATTACH_SKIPPED_WORKSPACE_SYNC,
    )
    monkeypatch.setattr(
        remote,
        "_ensure_remote_host_shared_setup",
        lambda *a, **k: setup_calls.append("host_setup")
        or remote._REATTACH_SKIPPED_HOST_SETUP,
    )
    monkeypatch.setattr(
        remote,
        "_upload_remote_dotenv",
        lambda *a, **k: setup_calls.append("dotenv")
        or remote._REATTACH_SKIPPED_DOTENV,
    )

    captured = {}

    class _Sentinel(Exception):
        pass

    def _fake_detached(config, *, host, launch_command, remote_report_dir, timeout, launch):
        captured["launch"] = launch
        raise _Sentinel()

    monkeypatch.setattr(remote, "_run_detached_ssh_job", _fake_detached)

    config = remote.RemoteRunConfig(
        hosts=("h",),
        report_dir=tmp_path,
        executor_type="gtl",
        detached_run=True,
        reattach=False,
    )
    with pytest.raises(_Sentinel):
        remote._run_remote_host_attempt(
            config=config,
            host="h",
            run_name="w",
            artifact_run_name="w-2",
            isolate_remote_workdir=True,
            run_id="r",
            report_dir=tmp_path,
            pytest_args=(),
        )
    assert setup_calls == ["gpu", "sync", "host_setup", "dotenv"]
    # The continuation attempt launches its own detached render; only the
    # resumed attempt polls with launch=False.
    assert captured["launch"] is True


def test_reattach_continuation_populates_shared_host_setup_once(
    tmp_path, monkeypatch
) -> None:
    # The resumed attempt returns the skip stub WITHOUT touching the per-host
    # shared-setup cache, so the first continuation attempt performs the real
    # host setup (venv build etc.) exactly once and later attempts reuse it.
    real_setups: list[str] = []

    monkeypatch.setattr(remote, "_probe_remote_home", lambda *a, **k: None)
    monkeypatch.setattr(remote, "_create_remote_gtl_private_root", lambda *a, **k: "/tmp/ovperf-gtl-test")
    monkeypatch.setattr(
        remote,
        "_ensure_remote_host_gpu_preflight_setup",
        lambda *a, **k: remote._REATTACH_SKIPPED_GPU_SETUP,
    )
    monkeypatch.setattr(
        remote,
        "_sync_remote_workspace",
        lambda *a, **k: remote._REATTACH_SKIPPED_WORKSPACE_SYNC,
    )
    monkeypatch.setattr(
        remote,
        "_upload_remote_dotenv",
        lambda *a, **k: remote._REATTACH_SKIPPED_DOTENV,
    )
    monkeypatch.setattr(
        remote,
        "_run_remote_host_shared_setup",
        lambda **k: real_setups.append(k["run_name"])
        or remote._REATTACH_SKIPPED_HOST_SETUP,
    )

    class _Sentinel(Exception):
        pass

    def _fake_detached(config, *, host, launch_command, remote_report_dir, timeout, launch):
        raise _Sentinel()

    monkeypatch.setattr(remote, "_run_detached_ssh_job", _fake_detached)

    metadata_dir = tmp_path / "remotes" / "w" / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)
    (metadata_dir / "remote-command.json").write_text(json.dumps({
        "remote_workdir": "/orig/workdir",
        "remote_report_dir": "/orig/report",
        "remote_temp_dir": "/orig/tmp",
        "remote_uv_cache_dir": "/orig/uv",
    }), encoding="utf-8")
    shared = remote.RemoteHostSharedSetup()
    with remote._remote_host_shared_setup_context(shared):
        for artifact_run_name in (None, "w-2", "w-3"):
            attempt_config = remote.RemoteRunConfig(
                hosts=("h",), report_dir=tmp_path, executor_type="gtl",
                detached_run=True, reattach=artifact_run_name is None,
            )
            with pytest.raises(_Sentinel):
                remote._run_remote_host_attempt(
                    config=attempt_config,
                    host="h",
                    run_name="w",
                    artifact_run_name=artifact_run_name,
                    isolate_remote_workdir=artifact_run_name is not None,
                    run_id="r",
                    report_dir=tmp_path,
                    pytest_args=(),
                )
    # Resumed attempt (None) skipped setup entirely; "w-2" ran the real shared
    # setup and populated the cache; "w-3" reused the cached result.
    assert real_setups == ["w"]
    assert shared.result is remote._REATTACH_SKIPPED_HOST_SETUP


def test_reattached_run_drains_pending_queue_end_to_end(
    tmp_path, monkeypatch
) -> None:
    # Regression for prod run 20260909T115729Z-c434e494: a reattached run
    # collected the detached test, then dispatched the next pending test with
    # reattach semantics — no workspace sync — so the remote run.sh cd'd into a
    # nonexistent workspace and exited 1, and the run failed with tests never
    # dispatched. The full distributor + host-attempt path must instead drain
    # the whole queue: the resumed attempt polls without setup, every later
    # attempt does a full setup and launches, and all tests produce results.
    monkeypatch.delenv("OVPERF_GTL_JOURNAL_PATH", raising=False)
    monkeypatch.setattr(remote, "_probe_remote_home", lambda *a, **k: None)

    setup_calls: list[tuple[str, str]] = []  # (phase, artifact attempt name)

    def _record(phase):
        def _inner(*_a, **k):
            # The attempt identity is the remotes/<attempt> dir the metadata
            # lands in (run_name is the worker name for every attempt).
            name = k["metadata_dir"].parent.name
            setup_calls.append((phase, name))
            return {
                "gpu": remote._REATTACH_SKIPPED_GPU_SETUP,
                "sync": remote._REATTACH_SKIPPED_WORKSPACE_SYNC,
                "host_setup": remote._REATTACH_SKIPPED_HOST_SETUP,
                "dotenv": remote._REATTACH_SKIPPED_DOTENV,
            }[phase]

        return _inner

    monkeypatch.setattr(
        remote, "_ensure_remote_host_gpu_preflight_setup", _record("gpu")
    )
    monkeypatch.setattr(remote, "_sync_remote_workspace", _record("sync"))
    monkeypatch.setattr(
        remote, "_ensure_remote_host_shared_setup", _record("host_setup")
    )
    monkeypatch.setattr(remote, "_upload_remote_dotenv", _record("dotenv"))

    launches: list[bool] = []

    def _fake_detached(config, *, host, launch_command, remote_report_dir, timeout, launch):
        launches.append(launch)
        return remote.RemoteCommandResult(
            command=("ssh",), returncode=0, duration=1.0, stdout="", stderr=""
        )

    monkeypatch.setattr(remote, "_run_detached_ssh_job", _fake_detached)

    collected_names: list[str] = []

    def _fake_collect(*, config, host, remote_report_dir, report_dir, destination, metadata_dir, **_k):
        [nodeid] = remote._current_job_assignment()[0]
        collected_names.append(destination.name)
        (destination / "ovperf-report.json").write_text(
            json.dumps(
                {
                    "exitstatus": 0,
                    "summary": {"total": 1, "passed": 1, "failed": 0, "skipped": 0},
                    "tests": [
                        {
                            "nodeid": nodeid,
                            "name": nodeid.rsplit("::", 1)[-1],
                            "outcome": "passed",
                            "duration": 0.1,
                            "phases": [],
                            "metrics": [],
                            "artifacts": [],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return remote.RemoteCollectResult(
            command=("ssh",), returncode=0, stderr_path=None, archive_path=None
        )

    monkeypatch.setattr(remote, "_collect_remote_report", _fake_collect)

    # The ssh executor with detached_run+reattach set exercises the same
    # _run_remote_host_attempt path the GTL reattach child uses, without the
    # GTL executor's booking/credential machinery.
    config = remote.RemoteRunConfig(
        hosts=("h",),
        report_dir=tmp_path,
        include_localhost=False,
        detached_run=True,
        reattach=True,
    )
    metadata_dir = tmp_path / "remotes" / "w" / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)
    (metadata_dir / "remote-command.json").write_text(json.dumps({
        "remote_workdir": "/orig/workdir",
        "remote_report_dir": "/orig/report",
        "remote_temp_dir": "/orig/tmp",
        "remote_uv_cache_dir": "/orig/uv",
    }), encoding="utf-8")
    worker = remote.WorkerRun(host="h", run_name="w", transport="ssh")
    results, assignments = remote._run_worker_jobs(
        (worker,),
        collected_tests=(
            remote.CollectedPytestTest(nodeid="tests/perf/test_sample.py::test_a"),
            remote.CollectedPytestTest(nodeid="tests/perf/test_sample.py::test_b"),
            remote.CollectedPytestTest(nodeid="tests/perf/test_sample.py::test_c"),
        ),
        pytest_args=("tests/perf/test_sample.py",),
        config=config,
        report_dir=tmp_path,
        run_id="r",
    )

    # All three tests were dispatched and produced collected reports.
    assert assignments["w"] == (
        "tests/perf/test_sample.py::test_a",
        "tests/perf/test_sample.py::test_b",
        "tests/perf/test_sample.py::test_c",
    )
    assert sorted(collected_names) == ["w", "w-2", "w-3"]
    # The resumed attempt polled (launch=False); the continuations launched.
    assert sorted(launches) == [False, True, True]
    # No setup phase ran for the resumed attempt "w"; each continuation ran the
    # full pipeline.
    assert [c for c in setup_calls if c[1] == "w"] == []
    for attempt in ("w-2", "w-3"):
        assert [phase for phase, name in setup_calls if name == attempt] == [
            "gpu",
            "sync",
            "host_setup",
            "dotenv",
        ]
    # And every result is a pass — no attempt failed for lack of a workspace.
    assert all(r.get("outcome") == "passed" for r in results)


def test_empty_worker_results_merge_returns_a_row(tmp_path):
    worker = remote.WorkerRun(host="h", run_name="w", transport="ssh")
    merged = remote._merged_worker_results(
        (worker,), results_by_worker={"w": []}, report_dir=tmp_path
    )
    assert merged  # sanity: helper callable with empty results


def test_gtl_checkpoint_exists_before_acquire(tmp_path, monkeypatch) -> None:
    journal = tmp_path / "state" / "gtl-journal.json"
    monkeypatch.setenv("OVPERF_GTL_JOURNAL_PATH", str(journal))
    monkeypatch.delenv("OVPERF_GTL_REATTACH", raising=False)
    config = remote.RemoteRunConfig(
        hosts=(), report_dir=tmp_path / "report", executor_type="gtl", run_id="early-run"
    )
    worker = remote.WorkerRun(host="host", run_name="worker", transport="ssh")
    actions = []

    class Executor:
        def acquire(self, _config):
            checkpoint = remote._load_gtl_queue_state(journal.parent / "queue-state.json")
            assert checkpoint["run_id"] == "early-run"
            assert checkpoint["collection"] is None
            assert checkpoint["attempts"] == []
            return (worker,)

        def release(self, _workers, *, config):
            actions.append("release")

        def detach(self, _workers, *, config):
            checkpoint = remote._load_gtl_queue_state(journal.parent / "queue-state.json")
            assert checkpoint["collection"] is None
            actions.append("detach")

    monkeypatch.setattr(remote, "get_executor", lambda _name: Executor())
    def interrupted_collection(_args):
        remote._REMOTE_DETACH_REQUESTED.set()
        raise remote.RemoteDetachRequested(75)

    monkeypatch.setattr(remote, "_collect_pytest_nodeids", interrupted_collection)
    try:
        with pytest.raises(remote.RemoteDetachRequested):
            remote._run_remote_perf_tests(config, ())
    finally:
        remote._REMOTE_DETACH_REQUESTED.clear()
    assert actions == ["detach"]


def test_gtl_reattach_before_collection_adopts_fresh_queue(tmp_path, monkeypatch) -> None:
    journal = tmp_path / "state" / "gtl-journal.json"
    journal.parent.mkdir()
    (journal.parent / "queue-state.json").write_text(json.dumps({
        "schema_version": 2, "run_id": "early-run", "collection": None,
    }), encoding="utf-8")
    monkeypatch.setenv("OVPERF_GTL_JOURNAL_PATH", str(journal))
    monkeypatch.setenv("OVPERF_GTL_REATTACH", "1")
    worker = remote.WorkerRun(host="host", run_name="worker", transport="ssh")
    tests = (remote.CollectedPytestTest("test_1"), remote.CollectedPytestTest("test_2"))
    launched = []

    class Executor:
        def run_job(self, job, **_kwargs):
            launched.append((job.assigned_nodeids[0], job.reattach))
            return {
                "host": worker.host, "run_name": worker.run_name, "transport": "ssh",
                "outcome": "passed", "exitstatus": 0, "duration": 1.0, "errors": [],
                "local_report_dir": f"remotes/{job.artifact_run_name}",
                "remote_report": {"tests": [{"nodeid": job.assigned_nodeids[0], "outcome": "passed"}]},
            }

    monkeypatch.setattr(remote, "get_executor", lambda _name: Executor())
    config = remote.RemoteRunConfig(
        hosts=(), report_dir=tmp_path / "report", executor_type="gtl"
    )
    results, _assignments = remote._run_worker_jobs(
        (worker,), collected_tests=tests, pytest_args=(), config=config,
        report_dir=config.report_dir, run_id="early-run",
    )
    assert launched == [("test_1", False), ("test_2", False)]
    assert len(results[0]["remote_report"]["tests"]) == 2
    saved = remote._load_gtl_queue_state(journal.parent / "queue-state.json")
    assert [item["nodeid"] for item in saved["collection"]] == ["test_1", "test_2"]
    assert len(saved["attempts"]) == 2


@pytest.mark.parametrize("attempt_count,sidecar_present", [(1, False), (0, True)])
def test_gtl_inconsistent_attempt_sidecars_fail_closed(
    tmp_path, attempt_count, sidecar_present
) -> None:
    checkpoint = tmp_path / "queue-state.json"
    checkpoint.write_text(json.dumps({
        "schema_version": 2, "run_id": "run",
        "collection": [{"nodeid": "test_1", "parallel": 1}],
    }), encoding="utf-8")
    attempt_dir = tmp_path / "queue-state.d"
    attempt_dir.mkdir()
    (attempt_dir / "attempt-count").write_text(
        json.dumps({"attempt_count": attempt_count}), encoding="utf-8"
    )
    if sidecar_present:
        (attempt_dir / "worker.json").write_text(json.dumps({
            "worker_run_name": "worker", "nodeid": "test_1", "assignment_index": 1,
            "artifact_run_name": "worker", "parallel_limit": 1,
            "isolate_remote_workdir": False, "state": "active",
        }), encoding="utf-8")
    with pytest.raises(ValueError, match="attempt count"):
        remote._load_gtl_queue_state(checkpoint)


@pytest.mark.parametrize("collection_exitstatus", [0, 2])
def test_gtl_hard_failure_keeps_completed_measurements(
    tmp_path, monkeypatch, collection_exitstatus
) -> None:
    journal = tmp_path / "state" / "gtl-journal.json"
    monkeypatch.setenv("OVPERF_GTL_JOURNAL_PATH", str(journal))
    monkeypatch.setenv("OVPERF_GTL_REATTACH", "1")
    worker = remote.WorkerRun(host="host", run_name="worker", transport="ssh")
    nodeid = "tests/perf/test_sample.py::test_1"
    report_dir = tmp_path / "report"
    result = _passed_worker_result(
        worker=worker, report_dir=report_dir,
        report_path=report_dir / "remotes" / "worker" / "ovperf-report.json",
        tests=[{"nodeid": nodeid, "outcome": "passed"}],
    )
    journal.parent.mkdir()
    (journal.parent / "queue-state.json").write_text(json.dumps({
        "schema_version": 2, "run_id": "original-run",
        "collection": [
            {"nodeid": nodeid, "parallel": 1},
            {"nodeid": "tests/perf/test_sample.py::test_removed", "parallel": 1},
        ],
    }), encoding="utf-8")
    attempt_dir = journal.parent / "queue-state.d"
    attempt_dir.mkdir()
    (attempt_dir / "worker.json").write_text(json.dumps({
        "worker_run_name": "worker", "nodeid": nodeid, "assignment_index": 1,
        "artifact_run_name": "worker", "parallel_limit": 1,
        "isolate_remote_workdir": False, "state": "completed", "result": result,
    }), encoding="utf-8")
    (attempt_dir / "attempt-count").write_text(
        json.dumps({"attempt_count": 1}), encoding="utf-8"
    )

    class Executor:
        def acquire(self, _config):
            return (worker,)

        def release(self, _workers, *, config):
            assert (report_dir / "ovperf-report.json").is_file()

        def run_job(self, *_args, **_kwargs):
            pytest.fail("collection failure must not relaunch work")

    monkeypatch.setattr(remote, "get_executor", lambda _name: Executor())
    monkeypatch.setattr(remote, "_collect_pytest_nodeids", lambda _args: remote.PytestCollectionResult(
        tests=(remote.CollectedPytestTest(nodeid),) if collection_exitstatus == 0 else (),
        exitstatus=collection_exitstatus, stdout="", stderr="collection error",
    ))
    config = remote.RemoteRunConfig(
        hosts=(), report_dir=report_dir, executor_type="gtl", run_id="original-run"
    )
    assert remote._run_remote_perf_tests(config, ()) == 1
    aggregate = json.loads((report_dir / "ovperf-report.json").read_text())
    assert aggregate["exitstatus"] == 1
    assert [test["nodeid"] for test in aggregate["tests"]] == [f"worker::{nodeid}"]


def test_gtl_result_checkpoint_failure_keeps_running_and_prevents_detach(
    tmp_path, monkeypatch
) -> None:
    journal = tmp_path / "state" / "gtl-journal.json"
    monkeypatch.setenv("OVPERF_GTL_JOURNAL_PATH", str(journal))
    monkeypatch.delenv("OVPERF_GTL_REATTACH", raising=False)
    worker = remote.WorkerRun(host="host", run_name="worker", transport="ssh")
    tests = tuple(remote.CollectedPytestTest(f"test_{index}") for index in (1, 2))
    config = remote.RemoteRunConfig(
        hosts=(), report_dir=tmp_path / "report", executor_type="gtl"
    )
    launched = []

    class Executor:
        def run_job(self, job, **_kwargs):
            launched.append(job.assigned_nodeids[0])
            return {
                "host": worker.host, "run_name": worker.run_name, "transport": "ssh",
                "outcome": "passed", "exitstatus": 0, "duration": 1.0, "errors": [],
                "local_report_dir": f"remotes/{job.artifact_run_name}",
                "remote_report": {"tests": [{"nodeid": job.assigned_nodeids[0], "outcome": "passed"}]},
            }

    monkeypatch.setattr(remote, "get_executor", lambda _name: Executor())
    original_replace = remote.os.replace
    failed_writes = []

    def replace(src, dst):
        if Path(dst).name == "worker.json" and json.loads(Path(src).read_text())["state"] == "completed":
            failed_writes.append(str(dst))
            raise OSError(errno.ENOSPC, "no space left")
        return original_replace(src, dst)

    monkeypatch.setattr(remote.os, "replace", replace)
    checkpoint_health = [True]
    results, _assignments = remote._run_worker_jobs(
        (worker,), collected_tests=tests, pytest_args=(), config=config,
        report_dir=config.report_dir, run_id="run", checkpoint_health=checkpoint_health,
    )
    assert len(failed_writes) == 1
    assert checkpoint_health == [False]
    assert launched == [test.nodeid for test in tests]
    assert [test["nodeid"] for test in results[0]["remote_report"]["tests"]] == launched

    actions = []
    executor = types.SimpleNamespace(
        detach=lambda *_args, **_kwargs: actions.append("detach"),
        release=lambda *_args, **_kwargs: actions.append("release"),
    )
    remote._REMOTE_DETACH_REQUESTED.set()
    try:
        remote._teardown_executor(
            executor, (worker,), config=config, allow_detach=checkpoint_health[0]
        )
    finally:
        remote._REMOTE_DETACH_REQUESTED.clear()
    assert actions == ["release"]


def test_gtl_reattach_resumes_active_assignment_and_keeps_completed_result(tmp_path, monkeypatch) -> None:
    journal = tmp_path / "state" / "gtl-journal.json"
    monkeypatch.setenv("OVPERF_GTL_JOURNAL_PATH", str(journal))
    monkeypatch.delenv("OVPERF_GTL_REATTACH", raising=False)
    worker = remote.WorkerRun(host="host", run_name="worker", transport="ssh")
    tests = tuple(
        remote.CollectedPytestTest(nodeid=f"tests/perf/test_sample.py::test_{index}")
        for index in range(1, 4)
    )
    config = remote.RemoteRunConfig(
        hosts=(), report_dir=tmp_path / "report", executor_type="gtl"
    )

    def passed(job):
        nodeid = job.assigned_nodeids[0]
        return {
            "host": worker.host, "run_name": worker.run_name, "transport": "ssh",
            "outcome": "passed", "exitstatus": 0, "duration": 1.0, "errors": [],
            "local_report_dir": f"remotes/{job.artifact_run_name}",
            "remote_report": {"tests": [{"nodeid": nodeid, "outcome": "passed"}]},
        }

    second_started = threading.Event()
    finish_detach = threading.Event()

    class OriginalExecutor:
        def run_job(self, job, **_kwargs):
            if job.assignment_index == 2:
                second_started.set()
                assert finish_detach.wait(5)
                return {"outcome": "failed", "connection_lost": True}
            return passed(job)

    monkeypatch.setattr(remote, "get_executor", lambda _name: OriginalExecutor())
    finished = []
    thread = threading.Thread(
        target=lambda: finished.append(remote._run_worker_jobs(
            (worker,), collected_tests=tests, pytest_args=("tests/perf/test_sample.py",),
            config=config, report_dir=config.report_dir, run_id="original-run",
        ))
    )
    thread.start()
    assert second_started.wait(5)
    try:
        remote._REMOTE_DETACH_REQUESTED.set()
        finish_detach.set()
        thread.join(5)
        assert not thread.is_alive()
        state = remote._load_gtl_queue_state(journal.parent / "queue-state.json")
        assert state["run_id"] == "original-run"
        assert [(attempt["assignment_index"], attempt["state"]) for attempt in state["attempts"]] == [
            (1, "completed"), (2, "active")
        ]
        assert state["attempts"][0]["result"]["remote_report"]["tests"][0]["nodeid"] == tests[0].nodeid
    finally:
        remote._REMOTE_DETACH_REQUESTED.clear()
        finish_detach.set()
        thread.join(5)

    resumed = []

    class ResumedExecutor:
        def run_job(self, job, **_kwargs):
            resumed.append((job.assignment_index, job.artifact_run_name, job.reattach))
            return passed(job)

    monkeypatch.setattr(remote, "get_executor", lambda _name: ResumedExecutor())
    monkeypatch.setenv("OVPERF_GTL_REATTACH", "1")
    changed_tests = (tests[2], remote.CollectedPytestTest(tests[1].nodeid, parallel=2), tests[0],
                     remote.CollectedPytestTest(nodeid="tests/perf/test_sample.py::test_4"))
    results, assignments = remote._run_worker_jobs(
        (worker,), collected_tests=changed_tests, pytest_args=("tests/perf/test_sample.py",),
        config=config, report_dir=config.report_dir, run_id="original-run",
    )
    assert resumed == [(2, "worker-2", True), (3, "worker-3", False), (4, "worker-4", False)]
    assert assignments[worker.run_name] == tuple(test.nodeid for test in tests) + (changed_tests[3].nodeid,)
    assert [test["nodeid"] for test in results[0]["remote_report"]["tests"]] == [
        test.nodeid for test in tests
    ] + [changed_tests[3].nodeid]


def test_gtl_reattach_rejects_malformed_attempt_identity(tmp_path, monkeypatch) -> None:
    journal = tmp_path / "state" / "gtl-journal.json"
    monkeypatch.setenv("OVPERF_GTL_JOURNAL_PATH", str(journal))
    monkeypatch.delenv("OVPERF_GTL_REATTACH", raising=False)
    worker = remote.WorkerRun(host="host", run_name="worker", transport="ssh")
    tests = tuple(
        remote.CollectedPytestTest(nodeid=f"tests/perf/test_sample.py::test_{index}")
        for index in range(1, 4)
    )
    config = remote.RemoteRunConfig(
        hosts=(), report_dir=tmp_path / "report", executor_type="gtl"
    )

    def passed(job):
        nodeid = job.assigned_nodeids[0]
        return {
            "host": worker.host, "run_name": worker.run_name, "transport": "ssh",
            "outcome": "passed", "exitstatus": 0, "duration": 1.0, "errors": [],
            "local_report_dir": f"remotes/{job.artifact_run_name}",
            "remote_report": {"tests": [{"nodeid": nodeid, "outcome": "passed"}]},
        }

    second_started = threading.Event()
    finish_detach = threading.Event()

    class OriginalExecutor:
        def run_job(self, job, **_kwargs):
            if job.assignment_index == 2:
                second_started.set()
                assert finish_detach.wait(5)
                return {"outcome": "failed", "connection_lost": True}
            return passed(job)

    monkeypatch.setattr(remote, "get_executor", lambda _name: OriginalExecutor())
    finished = []
    thread = threading.Thread(
        target=lambda: finished.append(remote._run_worker_jobs(
            (worker,), collected_tests=tests, pytest_args=("tests/perf/test_sample.py",),
            config=config, report_dir=config.report_dir, run_id="original-run",
        ))
    )
    thread.start()
    assert second_started.wait(5)
    try:
        remote._REMOTE_DETACH_REQUESTED.set()
        finish_detach.set()
        thread.join(5)
        assert not thread.is_alive()
        state = remote._load_gtl_queue_state(journal.parent / "queue-state.json")
        assert state["run_id"] == "original-run"
        assert [(attempt["assignment_index"], attempt["state"]) for attempt in state["attempts"]] == [
            (1, "completed"), (2, "active")
        ]
        assert state["attempts"][0]["result"]["remote_report"]["tests"][0]["nodeid"] == tests[0].nodeid
    finally:
        remote._REMOTE_DETACH_REQUESTED.clear()
        finish_detach.set()
        thread.join(5)

    resumed = []

    class ResumedExecutor:
        def run_job(self, job, **_kwargs):
            resumed.append((job.assignment_index, job.artifact_run_name, job.reattach))
            return passed(job)

    monkeypatch.setattr(remote, "get_executor", lambda _name: ResumedExecutor())
    monkeypatch.setenv("OVPERF_GTL_REATTACH", "1")
    changed_tests = (tests[2], remote.CollectedPytestTest(tests[1].nodeid, parallel=2), tests[0],
                     remote.CollectedPytestTest(nodeid="tests/perf/test_sample.py::test_4"))
    results, assignments = remote._run_worker_jobs(
        (worker,), collected_tests=changed_tests, pytest_args=("tests/perf/test_sample.py",),
        config=config, report_dir=config.report_dir, run_id="original-run",
    )
    remote._load_gtl_queue_state(journal.parent / "queue-state.json")

    attempt_path = journal.parent / "queue-state.d" / "worker.json"
    malformed = json.loads(attempt_path.read_text())
    assert malformed["worker_run_name"] == worker.run_name
    malformed["worker_run_name"] = []
    attempt_path.write_text(json.dumps(malformed), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid attempt"):
        remote._run_worker_jobs(
            (worker,), collected_tests=changed_tests, pytest_args=("tests/perf/test_sample.py",),
            config=config, report_dir=config.report_dir, run_id="original-run",
        )


def _windows_remote_config(
    tmp_path: Path,
    *,
    windows_power_plan: str | None = None,
) -> remote.RemoteRunConfig:
    return remote.RemoteRunConfig(
        hosts=("worker",),
        report_dir=tmp_path,
        executor_type="gtl",
        remote_shell="powershell",
        include_localhost=False,
        remote_workdir="C:/Users/benchuser/AppData/Local/Temp/ovperf/workspace",
        remote_report_root="C:/Users/benchuser/AppData/Local/Temp/ovperf/runs",
        windows_power_plan=windows_power_plan,
    )


def test_windows_preflight_bootstraps_user_local_uv_without_profile_mutation() -> None:
    script = remote._remote_preflight_script_windows(
        "C:/ovperf-remote-workspace-r-worker"
    )

    assert remote.WINDOWS_REMOTE_UV_INSTALLER_URL in script
    assert "UV_UNMANAGED_INSTALL" in script
    assert "UV_NO_MODIFY_PATH" in script
    assert ".local\\bin" in script
    assert "uv.exe" in script
    assert "UseBasicParsing = $true" in script
    assert "Invoke-WebRequest @ovperfDownloadParameters" in script
    assert "[Net.SecurityProtocolType]::Tls12" in script
    assert "Remove-Item -LiteralPath $ovperfInstallerRoot" in script
    assert "Invoke-Expression" not in script
    assert "Set-Content" not in script
    assert script.index("pyproject.toml") < script.index("Invoke-WebRequest")


def test_windows_preflight_runs_through_file_launcher_and_records_output(
    tmp_path, monkeypatch
) -> None:
    config = _windows_remote_config(tmp_path)
    metadata_dir = tmp_path / "remotes" / "worker" / "_ovperf_remote"
    metadata_dir.mkdir(parents=True)
    captured = {}

    def fake_operation(config, **kwargs):
        captured.update(kwargs)
        return remote.RemoteCommandResult(
            ("ssh", "worker", "powershell", "-File"),
            0,
            0.1,
            "uv 0.12.3\n",
            "",
        )

    monkeypatch.setattr(remote, "_run_powershell_operation", fake_operation)
    result = remote._run_remote_preflight(
        config=config,
        host="worker",
        remote_workdir="C:/ovperf-remote-workspace-r-worker",
        remote_report_dir="C:/ovperf-remote-runs/r/worker",
        report_dir=tmp_path,
        metadata_dir=metadata_dir,
    )

    assert captured["operation_root"] == "C:/ovperf-remote-runs/r/worker"
    assert captured["phase"] == "preflight"
    assert captured["remote_script"] == remote._remote_preflight_script_windows(
        "C:/ovperf-remote-workspace-r-worker"
    )
    assert result.returncode == 0
    assert result.script_path.endswith("remote-preflight.ps1")
    assert (metadata_dir / "preflight-stdout.txt").read_text() == "uv 0.12.3\n"
    assert not (metadata_dir / "remote-preflight.ps1").read_bytes().startswith(
        b"\xef\xbb\xbf"
    )


def test_windows_preflight_unconfirmed_cleanup_fails_shared_setup(
    tmp_path, monkeypatch
) -> None:
    config = _windows_remote_config(tmp_path)

    monkeypatch.setattr(
        remote,
        "_run_remote_preflight",
        lambda **_kwargs: remote.RemotePreflightResult(
            command=("ssh",),
            returncode=0,
            script_path="preflight.ps1",
            stdout_path="stdout.txt",
            stderr_path="stderr.txt",
            connection_lost=True,
            remote_cleanup_confirmed=False,
            failed_phase="preflight.launcher_cleanup",
        ),
    )
    result = remote._run_remote_host_shared_setup(
        config=config,
        host="worker",
        run_name="worker",
        remote_workdir="C:/ovperf-remote-workspace-r-worker",
        remote_report_dir="C:/ovperf-remote-runs/r/worker",
        report_dir=tmp_path,
        metadata_dir=tmp_path,
        gpu_setup=remote.RemoteHostGpuPreflightSetupResult(attempts=(), reboot=None),
        steps=(remote.StepName.SYNC, remote.StepName.RUN, remote.StepName.COLLECT),
    )

    assert result.failure == "preflight"
    assert result.preflight.remote_cleanup_confirmed is False
    failed = remote._failed_remote_preflight_result(
        host="worker",
        run_name="worker",
        report_dir=tmp_path,
        local_host_dir=tmp_path / "remotes" / "worker",
        remote_workdir="C:/ovperf-remote-workspace-r-worker",
        remote_report_dir="C:/ovperf-remote-runs/r/worker",
        workspace_sync=remote.RemoteWorkspaceSyncResult(
            command=("scp",),
            returncode=0,
            archive_path=None,
            stdout_path="sync-stdout.txt",
            stderr_path="sync-stderr.txt",
        ),
        preflight=result.preflight,
    )
    assert failed["exitstatus"] == 1
    assert failed["connection_lost"] is True
    assert failed["remote_cleanup_confirmed"] is False
    assert failed["failed_phase"] == "preflight.launcher_cleanup"
    assert failed["errors"] == ["remote preflight cleanup was not confirmed"]



def test_remote_shell_rejects_direct_windows_ssh_before_transport(tmp_path) -> None:
    config = remote.RemoteRunConfig(
        hosts=("worker",),
        report_dir=tmp_path,
        executor_type="ssh",
        remote_shell="powershell",
    )
    with pytest.raises(ValueError, match="server-side process supervisor"):
        remote._validate_remote_shell(config)


def test_windows_power_plan_remote_config_validation(tmp_path) -> None:
    valid = remote.RemoteRunConfig(
        hosts=("worker",),
        report_dir=tmp_path,
        executor_type="gtl",
        remote_shell="powershell",
        windows_power_plan="high_performance",
    )
    remote._validate_remote_shell(valid)

    with pytest.raises(ValueError, match="requires remote_shell='powershell'"):
        remote._validate_remote_shell(
            remote.RemoteRunConfig(
                hosts=("worker",),
                report_dir=tmp_path,
                executor_type="gtl",
                windows_power_plan="high_performance",
            )
        )
    with pytest.raises(ValueError, match="None or 'high_performance'"):
        remote._validate_remote_shell(
            remote.RemoteRunConfig(
                hosts=("worker",),
                report_dir=tmp_path,
                executor_type="gtl",
                remote_shell="powershell",
                windows_power_plan="balanced",
            )
        )
    with pytest.raises(ValueError, match="must be a string or None"):
        remote._validate_remote_shell(
            remote.RemoteRunConfig(
                hosts=("worker",),
                report_dir=tmp_path,
                executor_type="gtl",
                remote_shell="powershell",
                windows_power_plan=42,  # type: ignore[arg-type]
            )
        )


def test_remote_shell_rejects_unknown_shell(tmp_path) -> None:
    config = remote.RemoteRunConfig(
        hosts=("worker",),
        report_dir=tmp_path,
        executor_type="gtl",
        remote_shell="cmd",
    )
    with pytest.raises(ValueError, match="None or 'powershell'"):
        remote._validate_remote_shell(config)


def test_gtl_scp_command_translates_port_and_preserves_key_options() -> None:
    target = remote.SshTarget(
        host="10.0.0.7",
        ssh_command="/usr/bin/ssh",
        options=(
            "-p", "4242", "-i", "/tmp/key",
            "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes",
        ),
        user="benchuser",
    )
    upload = target.scp_command(
        "C:/ovperf-remote-runs/file.txt", "/tmp/file.txt", upload=True
    )
    download = target.scp_command(
        "C:/ovperf-remote-runs/file.txt", "/tmp/file.txt", upload=False
    )
    assert upload[0] == "/usr/bin/scp"
    assert "-P" in upload and upload[upload.index("-P") + 1] == "4242"
    assert "-p" not in upload
    assert "-i" in upload and "/tmp/key" in upload
    assert upload[-2:] == (
        "/tmp/file.txt", "benchuser@10.0.0.7:C:/ovperf-remote-runs/file.txt"
    )
    assert download[-2:] == (
        "benchuser@10.0.0.7:C:/ovperf-remote-runs/file.txt", "/tmp/file.txt"
    )
    assert "sshpass" not in " ".join(upload).lower()


def test_powershell_launcher_is_no_bom_utf8_and_uses_file_transport(
    tmp_path, monkeypatch
) -> None:
    config = _windows_remote_config(tmp_path)
    captured = {}
    ssh_results = iter(
        [
            remote.RemoteCommandResult(("ssh",), 0, 0.0, "", ""),
            remote.RemoteCommandResult(
                ("ssh",), 0, 0.1, "üß東\n", "native stderr\n"
            ),
            remote.RemoteCommandResult(("ssh",), 0, 0.0, "", ""),
        ]
    )

    def fake_run_ssh(command, *, timeout, **kwargs):
        captured.setdefault("ssh", []).append((tuple(command), kwargs))
        return next(ssh_results)

    def fake_scp(command, *, timeout, phase):
        source = Path(command[-2])
        launcher = source.read_bytes()
        captured["launcher"] = launcher
        captured["scp"] = (tuple(command), phase)
        return remote.RemoteCommandResult(
            tuple(command), 0, 0.0, "", "", failed_phase=None
        )

    monkeypatch.setattr(remote, "_run_ssh_command", fake_run_ssh)
    monkeypatch.setattr(remote, "_run_scp_command", fake_scp)
    script = "foreach ($n in 1..2) { Write-Output $n }"
    result = remote._run_powershell_operation(
        config,
        host="worker",
        remote_script=script,
        operation_root="C:/ovperf-remote-runs/run/worker",
        phase="test",
        timeout=30,
    )

    assert result.returncode == 0
    assert result.stdout == "üß東\n"
    assert result.stderr == "native stderr\n"
    assert not captured["launcher"].startswith(b"\xef\xbb\xbf")
    assert captured["launcher"].decode("utf-8") == remote._POWERSHELL_LAUNCHER
    run_command, run_kwargs = captured["ssh"][1]
    command_line = " ".join(run_command)
    assert "-File" in command_line
    assert "-Command" not in command_line
    assert "-EncodedCommand" not in command_line
    assert run_kwargs["input_text"] == script


def test_windows_cmd_path_rejects_metacharacters_and_traversal() -> None:
    assert remote._cmd_windows_path("C:/ovperf-runs/run/file.ps1") == (
        '"C:\\ovperf-runs\\run\\file.ps1"'
    )
    for value in (
        "C:/ovperf-runs/../secret",
        "C:/ovperf-runs/run&whoami",
        "C:\\ovperf-runs\\run",
        "/tmp/not-windows",
    ):
        with pytest.raises(ValueError, match="unsafe Windows transport path"):
            remote._cmd_windows_path(value)


def test_windows_mkdir_renders_gtl_temp_path_for_cmd_builtins() -> None:
    canonical = "C:/GCN/data/scratchpad/task_gtl_108438231/data/tmp/ovperf"

    assert remote._windows_mkdir_command(canonical) == (
        'cmd.exe /d /c if not exist '
        '"C:\\GCN\\data\\scratchpad\\task_gtl_108438231\\data\\tmp\\ovperf" '
        'mkdir "C:\\GCN\\data\\scratchpad\\task_gtl_108438231\\data\\tmp\\ovperf"'
    )
    assert canonical == "C:/GCN/data/scratchpad/task_gtl_108438231/data/tmp/ovperf"


def test_windows_run_script_uses_run_private_auth_and_connected_cleanup(
    monkeypatch,
) -> None:
    monkeypatch.setattr(remote, "_launcher_build_assignments", lambda: ())
    dotenv = "C:/ovperf-remote-runs/r/.worker-private/ovperf-remote.env"
    script = remote._remote_run_script_windows(
        worker_host="host",
        worker_run_name="worker",
        remote_workdir="C:/ovperf-remote-workspace-r-worker",
        remote_report_dir="C:/ovperf-remote-runs/r/worker",
        remote_commands=(
            ("uv", "run", "--no-dev", "--group", "perf", "ovperf", "-q"),
        ),
        remote_pre_auth_prelude="$env:UV_AUTH_LOGIN_USERNAME = 'user'",
        remote_env_prelude="$env:AWS_ACCESS_KEY_ID = 'id'",
        remote_dotenv_path=dotenv,
    )
    assert "Invoke-Expression" not in script
    assert "2>&1" not in script
    assert ".local\\bin" in script
    assert "$env:PATH" in script
    assert "preflight uv.exe is unavailable" in script
    # The private credential store is set for the pre-auth step; the login itself is the executor's.
    assert "'auth' 'login'" not in script and "--password" not in script
    assert "UV_CREDENTIALS_DIR" in script
    assert "C:/ovperf-remote-runs/r/.worker-private/uv-credentials" in script
    assert "'--env-file'" in script and dotenv in script
    assert "'--no-dev' '--group' 'perf'" in script
    assert "Remove-Item Env:UV_AUTH_LOGIN_PASSWORD" in script
    assert remote.WINDOWS_PRIVATE_CLEANUP_MARKER in script
    assert "finally" in script


def test_windows_run_script_applies_and_restores_high_performance_first(
    monkeypatch,
) -> None:
    monkeypatch.setattr(remote, "_launcher_build_assignments", lambda: ())
    scene_setup = "$env:OVPERF_SCENE_CACHE_DIR = 'D:\\ov_perf_scenes'"
    credential_setup = "$env:AWS_ACCESS_KEY_ID = 'placeholder'"
    script = remote._remote_run_script_windows(
        worker_host="host",
        worker_run_name="worker",
        remote_workdir="C:/temp/ovperf/workspace",
        remote_report_dir="C:/temp/ovperf/runs/r/worker",
        remote_commands=(("uv", "run", "ovperf", "-q"),),
        remote_pre_auth_prelude=scene_setup,
        remote_env_prelude=credential_setup,
        windows_power_plan="high_performance",
    )

    assert "powercfg /getactivescheme" in script
    assert "& powercfg /setactive SCHEME_MIN" in script
    assert remote.WINDOWS_HIGH_PERFORMANCE_SCHEME_GUID in script
    assert "& powercfg /setactive $ovperfPowerPlanSavedGuid" in script
    assert "$LASTEXITCODE" in script
    assert script.index("$ovperfPowerPlanSavedGuid = Get-") < script.index(
        "& powercfg /setactive SCHEME_MIN"
    )
    assert script.index("& powercfg /setactive SCHEME_MIN") < script.index(
        scene_setup
    )
    assert script.index(scene_setup) < script.index(credential_setup)
    assert script.index(credential_setup) < script.index("'uv' 'run' 'ovperf'")
    assert script.index("'uv' 'run' 'ovperf'") < script.index(
        "& powercfg /setactive $ovperfPowerPlanSavedGuid"
    )
    assert "$ovperfStatus -eq 0 -and $ovperfCleanupStatus -ne 0" in script
    assert remote.WINDOWS_POWER_PLAN_SAVED_MARKER in script
    assert remote.WINDOWS_POWER_PLAN_ACTIVE_MARKER in script
    assert remote.WINDOWS_POWER_PLAN_RESTORED_MARKER in script
    for forbidden in (
        "/duplicatescheme",
        "SUB_PROCESSOR",
        "Ultimate Performance",
        "Set-ItemProperty",
        "Start-Process",
    ):
        assert forbidden not in script


def test_windows_run_script_omits_powercfg_without_requested_plan(monkeypatch) -> None:
    monkeypatch.setattr(remote, "_launcher_build_assignments", lambda: ())
    script = remote._remote_run_script_windows(
        worker_host="host",
        worker_run_name="worker",
        remote_workdir="C:/temp/ovperf/workspace",
        remote_report_dir="C:/temp/ovperf/runs/r/worker",
        remote_commands=(("uv", "run", "ovperf", "-q"),),
    )

    assert "powercfg" not in script.lower()
    assert "ovperfPowerPlan" not in script


def test_windows_power_plan_metadata_is_locale_independent_and_loss_aware() -> None:
    saved = "381b4222-f694-41f0-9685-ff5bb260df2e"
    stderr = "\r\n".join(
        (
            "localized display names are ignored",
            remote.WINDOWS_POWER_PLAN_SAVED_MARKER + saved.upper(),
            remote.WINDOWS_POWER_PLAN_ACTIVE_MARKER
            + remote.WINDOWS_HIGH_PERFORMANCE_SCHEME_GUID.upper(),
            remote.WINDOWS_POWER_PLAN_RESTORED_MARKER + saved,
        )
    )

    metadata = remote._windows_power_plan_result_metadata(
        requested="high_performance",
        stderr=stderr,
        connection_lost=False,
    )
    assert metadata == {
        "requested": "high_performance",
        "saved_guid": saved,
        "active_guid": remote.WINDOWS_HIGH_PERFORMANCE_SCHEME_GUID,
        "restored_guid": saved,
        "cleanup_confirmed": True,
    }
    disconnected = remote._windows_power_plan_result_metadata(
        requested="high_performance",
        stderr=stderr,
        connection_lost=True,
    )
    assert disconnected is not None
    assert disconnected["cleanup_confirmed"] is False
    activation_failed_but_restored = remote._windows_power_plan_result_metadata(
        requested="high_performance",
        stderr=stderr.replace(
            remote.WINDOWS_POWER_PLAN_ACTIVE_MARKER
            + remote.WINDOWS_HIGH_PERFORMANCE_SCHEME_GUID.upper(),
            "activation failed",
        ),
        connection_lost=False,
    )
    assert activation_failed_but_restored is not None
    assert activation_failed_but_restored["active_guid"] is None
    assert activation_failed_but_restored["cleanup_confirmed"] is True
    restore_failed = remote._windows_power_plan_result_metadata(
        requested="high_performance",
        stderr=stderr.replace(
            remote.WINDOWS_POWER_PLAN_RESTORED_MARKER + saved,
            "restore failed",
        ),
        connection_lost=False,
    )
    assert restore_failed is not None
    assert restore_failed["restored_guid"] is None
    assert restore_failed["cleanup_confirmed"] is False
    assert remote._windows_power_plan_result_metadata(
        requested=None,
        stderr=stderr,
        connection_lost=False,
    ) is None


def test_windows_phases_preserve_first_failure_and_run_later_phases() -> None:
    script = remote._remote_phases_command_windows(
        {remote.WORKER_HOST_ENV: "host"},
        (("tool", "first"), ("tool", "second")),
    )
    assert script.count("$ovperfPhaseStatus = 0") == 2
    assert script.count("if ($ovperfPhaseStatus -ne 0") == 2
    assert "$ovperfRunStatus = $ovperfPhaseStatus" in script
    assert script.index("'first'") < script.index("'second'")


def test_windows_phases_preserve_embedded_quotes_in_native_argv() -> None:
    script = remote._remote_phases_command_windows(
        {remote.WORKER_HOST_ENV: "host"},
        (
            (
                "uv",
                "run",
                "ovperf",
                "--ovlib-versions",
                '{"ovrtx":"==0.5.0.356313"}',
            ),
        ),
    )

    assert (
        r"'--ovlib-versions' '{\"ovrtx\":\"==0.5.0.356313\"}'"
        in script
    )


def test_powershell_native_argument_preserves_backslashes_before_quotes() -> None:
    assert remote._powershell_native_argument("plain value") == "'plain value'"
    assert remote._powershell_native_argument('before\\"after') == (
        r"'before\\\"after'"
    )


def test_windows_collection_script_excludes_private_tree_and_writes_no_bom(
    tmp_path,
) -> None:
    report_root = tmp_path / "report"
    report_root.mkdir()
    (report_root / "ovperf-report.json").write_text(
        '{"exitstatus": 0}\n', encoding="utf-8"
    )
    private = report_root / ".worker-private"
    private.mkdir()
    (private / "ovperf-remote.env").write_text("SECRET=value", encoding="utf-8")
    script = remote._collection_script_python(str(report_root))
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    assert len(lines) == 1
    archive_path = Path(lines[0])
    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            names = archive.getnames()
            manifest = archive.extractfile(
                remote.REMOTE_REPORT_ARCHIVE_EXCLUDED_FILES_MANIFEST
            )
            assert manifest is not None
            manifest_bytes = manifest.read()
        assert "ovperf-report.json" in names
        assert not any(".worker-private" in name for name in names)
        assert b"SECRET=value" not in manifest_bytes
        assert manifest_bytes.startswith(b"reason\tsize_bytes\tpath\n")
        assert not manifest_bytes.startswith(b"\xef\xbb\xbf")
    finally:
        archive_path.unlink(missing_ok=True)


@pytest.mark.parametrize("collector", ["posix", "windows"])
def test_report_collection_retains_qdstrm_only_under_existing_size_cap(tmp_path, collector):
    root = tmp_path / "report"
    captures = root / "nsys/captures"
    captures.mkdir(parents=True)
    sizes = {
        "small.qdstrm": 1,
        "at-cap.qdstrm": remote.REMOTE_REPORT_ARCHIVE_MAX_FILE_BYTES,
        "over-cap.qdstrm": remote.REMOTE_REPORT_ARCHIVE_MAX_FILE_BYTES + 1,
    }
    for name, size in sizes.items():
        with (captures / name).open("wb") as source:
            source.truncate(size)
    archive_path = tmp_path / "collected.tar.gz"
    if collector == "posix":
        with archive_path.open("wb") as output:
            subprocess.run(
                ["sh", "-c", remote._remote_report_archive_script(str(root))],
                stdout=output, check=True,
            )
    else:
        completed = subprocess.run(
            [sys.executable, "-c", remote._collection_script_python(str(root))],
            capture_output=True, text=True, check=True,
        )
        archive_path = Path(completed.stdout.strip())
    try:
        destination = tmp_path / "received"
        remote._extract_tar_archive(archive_path, destination)
        assert (destination / "nsys/captures/small.qdstrm").stat().st_size == 1
        assert (destination / "nsys/captures/at-cap.qdstrm").stat().st_size == sizes["at-cap.qdstrm"]
        assert not (destination / "nsys/captures/over-cap.qdstrm").exists()
        exclusions = remote._read_remote_archive_excluded_files_manifest(
            destination / remote.REMOTE_REPORT_ARCHIVE_EXCLUDED_FILES_MANIFEST
        )
        assert any(
            item["reason"] == "too_large"
            and item["size_bytes"] == sizes["over-cap.qdstrm"]
            and item["path"].removeprefix("./") == "nsys/captures/over-cap.qdstrm"
            for item in exclusions
        )
        assert "*.qdstrm" not in remote.REMOTE_REPORT_ARTIFACT_KEEP_PATTERNS
    finally:
        archive_path.unlink(missing_ok=True)


@pytest.mark.parametrize("collector", ["posix", "windows"])
def test_report_collection_excludes_private_and_symlink_qdstrm(tmp_path, collector):
    root = tmp_path / "report"
    captures = root / "nsys/captures"
    captures.mkdir(parents=True)
    private = captures / ".worker-private"
    private.mkdir()
    (private / "secret.qdstrm").write_bytes(b"private source")
    external = tmp_path / "external.qdstrm"
    external.write_bytes(b"external source")
    (captures / "linked.qdstrm").symlink_to(external)
    archive_path = tmp_path / "collected.tar.gz"
    if collector == "posix":
        with archive_path.open("wb") as output:
            subprocess.run(
                ["sh", "-c", remote._remote_report_archive_script(str(root))],
                stdout=output, check=True,
            )
    else:
        completed = subprocess.run(
            [sys.executable, "-c", remote._collection_script_python(str(root))],
            capture_output=True, text=True, check=True,
        )
        archive_path = Path(completed.stdout.strip())
    try:
        with tarfile.open(archive_path) as archive:
            names = archive.getnames()
            manifest = archive.extractfile(
                next(name for name in names if name.endswith(remote.REMOTE_REPORT_ARCHIVE_EXCLUDED_FILES_MANIFEST))
            ).read().decode("utf-8")
        assert not any(".worker-private" in name for name in names)
        assert not any(name.endswith("linked.qdstrm") for name in names)
        assert "secret.qdstrm" not in manifest
        assert "symlink\t0\t" in manifest
        assert "linked.qdstrm" in manifest
        remote._extract_tar_archive(archive_path, tmp_path / "received")
    finally:
        archive_path.unlink(missing_ok=True)


@pytest.mark.parametrize("prefix", ["remotes/worker-3", "local/worker-3"])
def test_flatten_worker_tests_preserves_artifact_free_invocation_identity(prefix):
    original = {"tests": [{"nodeid": "case", "outcome": "passed", "artifacts": []}]}
    test = remote._flatten_worker_tests(
        original, host="host", run_name="worker", transport="ssh",
        artifact_prefix=prefix,
    )[0]
    assert test["artifact_run_name"] == "worker-3"
    assert test["remote_run_name"] == test["worker_run_name"] == "worker"
    assert test["nodeid"] == "worker::case"
    assert test["remote_nodeid"] == "case"
    assert "artifact_run_name" not in original["tests"][0]


@pytest.mark.parametrize("prefix", ["worker", "other/worker-3", "remotes/..", "remotes/.worker-private"])
def test_flatten_worker_tests_does_not_infer_invocation_from_unowned_prefix(prefix):
    test = remote._flatten_worker_tests(
        {"tests": [{"nodeid": "case", "artifacts": []}]},
        host="host", run_name="worker", transport="ssh", artifact_prefix=prefix,
    )[0]
    assert "artifact_run_name" not in test


def test_windows_hardware_probe_uses_uv_python_stdin(tmp_path, monkeypatch) -> None:
    config = _windows_remote_config(tmp_path)
    captured = {}

    def fake_run(command, *, timeout, input_text=None, **_kwargs):
        captured["command"] = tuple(command)
        captured["input_text"] = input_text
        return remote.RemoteCommandResult(
            tuple(command),
            0,
            0.0,
            json.dumps({"details": {"memory": {"total_bytes": 123}}}),
            "",
        )

    monkeypatch.setattr(remote, "_run_ssh_command", fake_run)
    result = _REAL_PROBE_REMOTE_HARDWARE_FINGERPRINT(config, "worker")
    assert result == {"details": {"memory": {"total_bytes": 123}}}
    remote_command = captured["command"][-1]
    assert remote_command == remote._windows_remote_uv_command(
        "run", "--no-project", "python", "-I", "-"
    )
    assert remote_command.startswith('cmd.exe /d /s /c ""%USERPROFILE%')
    assert "base64" not in remote_command
    assert "collect_hardware_fingerprint" in captured["input_text"]


def test_connection_lost_worker_is_never_scheduled_again() -> None:
    assert not remote._worker_result_allows_more_jobs(
        {
            "outcome": "failed",
            "remote_report": {"diagnostic": True},
            "connection_lost": True,
        }
    )
    assert remote._worker_result_allows_more_jobs(
        {"outcome": "failed", "remote_report": {"diagnostic": True}}
    )


def test_windows_disconnect_fixture_stops_worker_and_releases_live_child(
    tmp_path, monkeypatch
) -> None:
    state = {
        "child_alive": True,
        "jobs": [],
        "release_called": False,
        "release_saw_live_child": False,
    }

    class DisconnectBackend:
        def acquire(self, config):
            return (
                remote.WorkerRun(
                    host="windows-worker",
                    run_name="windows-worker",
                    transport="ssh",
                ),
            )

        def run_job(self, job, *, config, report_dir, run_id):
            state["jobs"].append(job.assigned_nodeids)
            assert state["child_alive"] is True
            return {
                "host": job.worker.host,
                "run_name": job.worker.run_name,
                "transport": job.worker.transport,
                "outcome": "failed",
                "exitstatus": 255,
                "duration": 0.0,
                "errors": ["simulated SSH channel loss"],
                "remote_report": None,
                "hardware_fingerprint": None,
                "connection_lost": True,
                "remote_cleanup_confirmed": False,
                "failed_phase": "run",
            }

        def release(self, workers, *, config):
            state["release_called"] = True
            state["release_saw_live_child"] = state["child_alive"]
            state["child_alive"] = False

    monkeypatch.setattr(remote, "get_executor", lambda _name: DisconnectBackend())
    monkeypatch.setattr(
        remote,
        "_collect_pytest_nodeids",
        lambda _args: _collection_result(
            "tests/test_sample.py::test_first",
            "tests/test_sample.py::test_second",
        ),
    )
    config = remote.RemoteRunConfig(
        hosts=(),
        report_dir=tmp_path / "report",
        executor_type="gtl",
        remote_shell="powershell",
        history_dir=None,
    )

    exit_code = remote.run_remote_perf_tests(config, pytest_args=())

    assert exit_code == 1
    assert state["jobs"] == [("tests/test_sample.py::test_first",)]
    assert state["release_called"] is True
    assert state["release_saw_live_child"] is True
    assert state["child_alive"] is False


def test_windows_attempt_fails_closed_when_workspace_cleanup_loses_transport(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        remote,
        "_sync_remote_workspace",
        lambda **_kwargs: remote.RemoteWorkspaceSyncResult(
            command=("ssh", "extract"),
            returncode=0,
            archive_path=None,
            stdout_path="",
            stderr_path="",
            connection_lost=True,
            remote_cleanup_confirmed=False,
            failed_phase="workspace_extract.launcher_cleanup",
        ),
    )
    monkeypatch.setattr(
        remote,
        "_ensure_remote_host_shared_setup",
        lambda **_kwargs: pytest.fail(
            "workspace cleanup loss must stop before host setup"
        ),
    )

    result = remote._run_remote_host_attempt(
        config=_windows_remote_config(tmp_path),
        host="worker",
        run_name="worker",
        run_id="run",
        report_dir=tmp_path,
        pytest_args=("tests/test_sample.py::test_case",),
    )

    assert result["outcome"] == "failed"
    assert result["exitstatus"] == 255
    assert result["connection_lost"] is True
    assert result["remote_cleanup_confirmed"] is False
    assert result["failed_phase"] == "workspace_extract.launcher_cleanup"
    assert result["remote_report"] is None
    assert any("lost transport" in error for error in result["errors"])


def test_windows_report_collection_uses_direct_uv_command_and_scp_pull(
    tmp_path, monkeypatch
) -> None:
    config = _windows_remote_config(tmp_path)
    metadata_dir = tmp_path / "metadata"
    destination = tmp_path / "destination"
    metadata_dir.mkdir()
    captured = {}

    def must_not_dispatch(*_args, **_kwargs):
        raise AssertionError("Windows collector must bypass _ssh_remote_command")

    def fake_run(command, *, timeout, input_text=None, **_kwargs):
        captured["collector_command"] = tuple(command)
        captured["collector_script"] = input_text
        return remote.RemoteCommandResult(
            tuple(command), 0, 0.1, "C:/Temp/ovperf-report-1.tar.gz\r\n", ""
        )

    def fake_scp(command, *, timeout, phase):
        captured["scp_command"] = tuple(command)
        captured["scp_phase"] = phase
        local_archive = Path(command[-1])
        payload = b'{"exitstatus": 0}\n'
        with tarfile.open(local_archive, "w:gz") as archive:
            info = tarfile.TarInfo("ovperf-report.json")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        return remote.RemoteCommandResult(tuple(command), 0, 0.1, "", "")

    def fake_cleanup(config, **kwargs):
        captured["cleanup_script"] = kwargs["remote_script"]
        return remote.RemoteCommandResult(("ssh", "cleanup"), 0, 0.1, "", "")

    monkeypatch.setattr(remote, "_ssh_remote_command", must_not_dispatch)
    monkeypatch.setattr(remote, "_run_ssh_command", fake_run)
    monkeypatch.setattr(remote, "_run_scp_command", fake_scp)
    monkeypatch.setattr(remote, "_run_powershell_operation", fake_cleanup)

    result = remote._collect_remote_report(
        config=config,
        host="worker",
        remote_report_dir="C:/ovperf-remote-runs/r/worker",
        remote_workdir="C:/ovperf-remote-workspace-r-worker",
        report_dir=tmp_path,
        destination=destination,
        metadata_dir=metadata_dir,
    )

    assert result.returncode == 0
    remote_command = captured["collector_command"][-1]
    assert remote_command == remote._windows_remote_uv_command(
        "--directory",
        "C:/ovperf-remote-workspace-r-worker",
        "run",
        "--no-project",
        "python",
        "-I",
        "-",
    )
    assert captured["collector_script"] == remote._collection_script_python(
        "C:/ovperf-remote-runs/r/worker"
    )
    assert captured["scp_phase"] == "collect_download"
    assert captured["scp_command"][-2].endswith(":C:/Temp/ovperf-report-1.tar.gz")
    assert json.loads((destination / "ovperf-report.json").read_text()) == {
        "exitstatus": 0
    }
    assert "Remove-Item" in captured["cleanup_script"]


def test_windows_dotenv_upload_keeps_secret_out_of_argv_and_removes_local_temp(
    tmp_path, monkeypatch
) -> None:
    config = _windows_remote_config(tmp_path)
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    captured = {}

    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda command, **_kwargs: remote.RemoteCommandResult(
            tuple(command), 0, 0.0, "", ""
        ),
    )

    def fake_scp(command, *, timeout, phase):
        local_path = Path(command[-2])
        captured["command"] = tuple(command)
        captured["local_path"] = local_path
        if os.name != "nt":
            assert local_path.stat().st_mode & 0o077 == 0
        captured["bytes"] = local_path.read_bytes()
        return remote.RemoteCommandResult(tuple(command), 0, 0.0, "", "")

    monkeypatch.setattr(remote, "_run_scp_command", fake_scp)
    secret = "UV_AUTH_LOGIN_PASSWORD=do-not-log-東\n"
    result = remote._upload_remote_dotenv(
        config=config,
        host="worker",
        payload=secret,
        remote_dotenv_path=(
            "C:/ovperf-remote-runs/r/.worker-private/ovperf-remote.env"
        ),
        report_dir=tmp_path,
        metadata_dir=metadata,
    )

    assert result.returncode == 0
    assert captured["bytes"] == secret.encode("utf-8")
    assert not captured["bytes"].startswith(b"\xef\xbb\xbf")
    assert "do-not-log" not in " ".join(captured["command"])
    assert not captured["local_path"].parent.exists()


def test_windows_launcher_upload_loss_skips_remote_cleanup(tmp_path, monkeypatch) -> None:
    config = _windows_remote_config(tmp_path)
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(tuple(command))
        return remote.RemoteCommandResult(tuple(command), 0, 0.0, "", "")

    monkeypatch.setattr(remote, "_run_ssh_command", fake_run)
    monkeypatch.setattr(
        remote,
        "_run_scp_command",
        lambda command, **_kwargs: remote.RemoteCommandResult(
            tuple(command),
            255,
            0.1,
            "",
            "connection lost",
            connection_lost=True,
            remote_cleanup_confirmed=False,
            failed_phase="run.launcher_upload",
        ),
    )

    result = remote._run_powershell_operation(
        config,
        host="worker",
        remote_script="Write-Output 'never'",
        operation_root="C:/ovperf-remote-runs/r/worker",
        phase="run",
        timeout=30,
    )

    assert result.returncode == 255
    assert result.connection_lost is True
    assert result.remote_cleanup_confirmed is False
    assert result.failed_phase == "run.launcher_upload"
    assert len(calls) == 1  # bootstrap only; no run or cleanup after channel loss


def test_scp_command_translates_nondefault_target_port() -> None:
    target = remote.SshTarget(
        host="worker",
        port=2222,
        identity_file="C:/keys/worker-key",
        user="benchuser",
    )

    command = target.scp_command("C:/remote/report.tar.gz", "/tmp/report.tar.gz", upload=False)

    assert command[:5] == ("scp", "-P", "2222", "-i", "C:/keys/worker-key")
    assert "-p" not in command
    assert command[-2:] == (
        "benchuser@worker:C:/remote/report.tar.gz",
        "/tmp/report.tar.gz",
    )


def test_windows_workspace_archive_materializes_hardlinks_and_omits_symlinks(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    original = root / "required.txt"
    original.write_text("required", encoding="utf-8")
    hardlink = root / "required-copy.txt"
    os.link(original, hardlink)
    symlink = root / "unsupported-link.txt"
    try:
        symlink.symlink_to(original.name)
    except OSError:
        pytest.skip("symlinks are not available on this platform")
    monkeypatch.setattr(
        remote,
        "_git_tracked_files",
        lambda _root: [original.name, hardlink.name, symlink.name],
    )
    archive_path = tmp_path / "workspace.tar.gz"

    remote._create_workspace_archive(root, archive_path, link_free=True)

    with tarfile.open(archive_path, "r:gz") as archive:
        members = {member.name.removeprefix("./"): member for member in archive}
    assert set(members) == {original.name, hardlink.name}
    assert all(member.isfile() for member in members.values())
    assert not any(member.issym() or member.islnk() for member in members.values())


def test_windows_workspace_sync_keeps_tar_failure_and_removes_local_archive(
    tmp_path, monkeypatch
) -> None:
    config = _windows_remote_config(tmp_path)
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    captured = {}
    events = []

    def fake_create(_root, archive_path, *, link_free=False):
        events.append("archive")
        captured["link_free"] = link_free
        Path(archive_path).write_bytes(b"archive")

    def fake_scp(command, **_kwargs):
        events.append("scp")
        return remote.RemoteCommandResult(tuple(command), 0, 0.1, "", "")

    def fake_ssh(command, **_kwargs):
        events.append(command[-1])
        return remote.RemoteCommandResult(tuple(command), 0, 0.1, "", "")

    def fake_operation(_config, **kwargs):
        captured["script"] = kwargs["remote_script"]
        return remote.RemoteCommandResult(
            ("ssh", "powershell"), 1, 0.1, "", "tar failed"
        )

    monkeypatch.setattr(remote, "_create_workspace_archive", fake_create)
    monkeypatch.setattr(remote, "_run_scp_command", fake_scp)
    monkeypatch.setattr(remote, "_run_powershell_operation", fake_operation)
    monkeypatch.setattr(remote, "_run_ssh_command", fake_ssh)

    result = remote._sync_remote_workspace(
        config=config,
        host="worker",
        remote_workdir="C:/Users/benchuser/AppData/Local/Temp/ovperf/workspace-r-worker",
        remote_report_dir="C:/Users/benchuser/AppData/Local/Temp/ovperf/runs/r/worker",
        report_dir=tmp_path,
        metadata_dir=metadata,
    )

    assert result.returncode == 1
    assert events[:3] == [
        (
            'cmd.exe /d /c if not exist '
            '"C:\\Users\\benchuser\\AppData\\Local\\Temp\\ovperf" '
            'mkdir "C:\\Users\\benchuser\\AppData\\Local\\Temp\\ovperf"'
        ),
        "archive",
        "scp",
    ]
    assert captured["link_free"] is True
    assert "& tar -xzf $archive -C $workdir" in captured["script"]
    assert not (metadata / "workspace.tar.gz").exists()


def test_windows_workspace_sync_stops_when_upload_parent_is_not_writable(
    tmp_path, monkeypatch
) -> None:
    config = _windows_remote_config(tmp_path)
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda command, **_kwargs: remote.RemoteCommandResult(
            tuple(command), 1, 0.0, "", "Access is denied."
        ),
    )
    monkeypatch.setattr(
        remote,
        "_create_workspace_archive",
        lambda *_args, **_kwargs: pytest.fail(
            "parent failure must stop before archive creation"
        ),
    )
    monkeypatch.setattr(
        remote,
        "_run_scp_command",
        lambda *_args, **_kwargs: pytest.fail("parent failure must stop before SCP"),
    )

    result = remote._sync_remote_workspace_windows(
        config=config,
        host="worker",
        remote_workdir="C:/Users/benchuser/AppData/Local/Temp/ovperf/workspace-r-worker",
        remote_report_dir="C:/Users/benchuser/AppData/Local/Temp/ovperf/runs/r/worker",
        report_dir=tmp_path,
        metadata_dir=metadata,
    )

    assert result.returncode == 1
    assert result.failed_phase == "workspace_upload_parent"
    assert result.connection_lost is False
    assert result.remote_cleanup_confirmed is True
    assert result.archive_path is None
    assert (metadata / "workspace-sync-stderr.txt").read_text() == "Access is denied."


def test_windows_scratch_cleanup_removes_only_job_workspace_and_report(
    tmp_path, monkeypatch
) -> None:
    commands = []

    def fake_run(command, **_kwargs):
        commands.append(tuple(command))
        return remote.RemoteCommandResult(tuple(command), 0, 0.0, "", "")

    monkeypatch.setattr(remote, "_run_ssh_command", fake_run)
    results = remote._cleanup_remote_windows_scratch(
        _windows_remote_config(tmp_path),
        host="worker",
        remote_workdir="C:/Users/benchuser/AppData/Local/Temp/ovperf/workspace-r-worker",
        remote_report_dir="C:/Users/benchuser/AppData/Local/Temp/ovperf/runs/r/worker",
    )

    assert len(results) == 2
    assert commands[0][-1] == (
        'cmd.exe /d /c if exist "C:\\Users\\benchuser\\AppData\\Local\\Temp\\'
        'ovperf\\workspace-r-worker" rmdir /s /q "C:\\Users\\benchuser\\AppData\\'
        'Local\\Temp\\ovperf\\workspace-r-worker"'
    )
    assert commands[1][-1].endswith(
        'rmdir /s /q "C:\\Users\\benchuser\\AppData\\Local\\Temp\\ovperf\\runs\\r\\worker"'
    )


def test_windows_dotenv_upload_failure_removes_remote_private_dir(
    tmp_path, monkeypatch
) -> None:
    config = _windows_remote_config(tmp_path)
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    ssh_commands = []

    def fake_ssh(command, **_kwargs):
        ssh_commands.append(tuple(command))
        return remote.RemoteCommandResult(tuple(command), 0, 0.0, "", "")

    monkeypatch.setattr(remote, "_run_ssh_command", fake_ssh)
    monkeypatch.setattr(
        remote,
        "_run_scp_command",
        lambda command, **_kwargs: remote.RemoteCommandResult(
            tuple(command), 1, 0.0, "", "upload failed"
        ),
    )

    result = remote._upload_remote_dotenv_windows(
        config=config,
        host="worker",
        payload="TOKEN=do-not-log\n",
        remote_dotenv_path=(
            "C:/ovperf-remote-runs/r/.worker-private/ovperf-remote.env"
        ),
        report_dir=tmp_path,
        metadata_dir=metadata,
    )

    assert result.returncode == 1
    assert len(ssh_commands) == 2
    assert "mkdir" in ssh_commands[0][-1]
    assert "rmdir /s /q" in ssh_commands[1][-1]
    assert "do-not-log" not in repr(ssh_commands)


@pytest.mark.parametrize(
    ("returncode", "stdout"),
    [(1, ""), (0, ""), (0, "not-json")],
)
def test_windows_hardware_probe_failures_remain_best_effort(
    tmp_path, monkeypatch, returncode, stdout
) -> None:
    config = _windows_remote_config(tmp_path)
    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda command, **_kwargs: remote.RemoteCommandResult(
            tuple(command), returncode, 0.0, stdout, ""
        ),
    )

    assert _REAL_PROBE_REMOTE_HARDWARE_FINGERPRINT(config, "worker") is None


@pytest.mark.parametrize("stdout", ["", "C:/one.tar.gz\nC:/two.tar.gz\n"])
def test_windows_collector_rejects_ambiguous_archive_path_output(
    tmp_path, monkeypatch, stdout
) -> None:
    config = _windows_remote_config(tmp_path)
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda command, **_kwargs: remote.RemoteCommandResult(
            tuple(command), 0, 0.0, stdout, ""
        ),
    )
    monkeypatch.setattr(
        remote,
        "_run_scp_command",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("ambiguous collector output must not be downloaded")
        ),
    )

    result = remote._collect_remote_report_windows(
        config=config,
        host="worker",
        remote_report_dir="C:/ovperf-remote-runs/r/worker",
        remote_workdir="C:/ovperf-remote-workspace-r-worker",
        report_dir=tmp_path,
        destination=tmp_path / "destination",
        metadata_dir=metadata,
    )

    assert result.returncode == 1
    assert result.failed_phase == "collect_parse"
    assert result.remote_cleanup_confirmed is False


def test_windows_collector_cleans_remote_archive_after_local_extraction_failure(
    tmp_path, monkeypatch
) -> None:
    config = _windows_remote_config(tmp_path)
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    cleaned = []
    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda command, **_kwargs: remote.RemoteCommandResult(
            tuple(command), 0, 0.0, "C:/Temp/report.tar.gz\r\n", ""
        ),
    )

    def fake_scp(command, **_kwargs):
        Path(command[-1]).write_bytes(b"not a tar archive")
        return remote.RemoteCommandResult(tuple(command), 0, 0.0, "", "")

    def fake_cleanup(_config, **kwargs):
        cleaned.append(kwargs["remote_script"])
        return remote.RemoteCommandResult(("ssh", "cleanup"), 0, 0.0, "", "")

    monkeypatch.setattr(remote, "_run_scp_command", fake_scp)
    monkeypatch.setattr(remote, "_run_powershell_operation", fake_cleanup)

    result = remote._collect_remote_report_windows(
        config=config,
        host="worker",
        remote_report_dir="C:/ovperf-remote-runs/r/worker",
        remote_workdir="C:/ovperf-remote-workspace-r-worker",
        report_dir=tmp_path,
        destination=tmp_path / "destination",
        metadata_dir=metadata,
    )

    assert result.returncode == 1
    assert result.failed_phase == "collect_extract"
    assert len(cleaned) == 1
    assert "C:/Temp/report.tar.gz" in cleaned[0]


def test_windows_collector_retains_local_report_when_final_cleanup_loses_transport(
    tmp_path, monkeypatch
) -> None:
    config = _windows_remote_config(tmp_path)
    metadata = tmp_path / "metadata"
    destination = tmp_path / "destination"
    metadata.mkdir()
    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda command, **_kwargs: remote.RemoteCommandResult(
            tuple(command), 0, 0.0, "C:/Temp/report.tar.gz\r\n", ""
        ),
    )

    def fake_scp(command, **_kwargs):
        payload = b'{"exitstatus": 0}\n'
        with tarfile.open(command[-1], "w:gz") as archive:
            info = tarfile.TarInfo("ovperf-report.json")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        return remote.RemoteCommandResult(tuple(command), 0, 0.0, "", "")

    monkeypatch.setattr(remote, "_run_scp_command", fake_scp)
    monkeypatch.setattr(
        remote,
        "_run_powershell_operation",
        lambda *_args, **_kwargs: remote.RemoteCommandResult(
            ("ssh", "cleanup"),
            255,
            0.0,
            "",
            "connection lost",
            connection_lost=True,
            remote_cleanup_confirmed=False,
            failed_phase="collect_cleanup",
        ),
    )

    result = remote._collect_remote_report_windows(
        config=config,
        host="worker",
        remote_report_dir="C:/ovperf-remote-runs/r/worker",
        remote_workdir="C:/ovperf-remote-workspace-r-worker",
        report_dir=tmp_path,
        destination=destination,
        metadata_dir=metadata,
    )

    assert result.returncode == 255
    assert result.connection_lost is True
    assert result.remote_cleanup_confirmed is False
    assert json.loads((destination / "ovperf-report.json").read_text()) == {
        "exitstatus": 0
    }


def test_windows_launcher_bootstrap_failure_stops_before_upload(
    tmp_path, monkeypatch
) -> None:
    config = _windows_remote_config(tmp_path)
    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda command, **_kwargs: remote.RemoteCommandResult(
            tuple(command), 1, 0.0, "", "mkdir failed"
        ),
    )
    monkeypatch.setattr(
        remote,
        "_run_scp_command",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("bootstrap failure must stop before upload")
        ),
    )

    result = remote._run_powershell_operation(
        config,
        host="worker",
        remote_script="Write-Output 'never'",
        operation_root="C:/ovperf-remote-runs/r/worker",
        phase="run",
        timeout=30,
    )

    assert result.returncode == 1
    assert result.connection_lost is False
    assert result.failed_phase == "run.launcher_bootstrap"


def test_windows_launcher_upload_failure_attempts_direct_connected_cleanup(
    tmp_path, monkeypatch
) -> None:
    config = _windows_remote_config(tmp_path)
    ssh_commands = []

    def fake_ssh(command, **_kwargs):
        ssh_commands.append(tuple(command))
        return remote.RemoteCommandResult(tuple(command), 0, 0.0, "", "")

    monkeypatch.setattr(remote, "_run_ssh_command", fake_ssh)
    monkeypatch.setattr(
        remote,
        "_run_scp_command",
        lambda command, **_kwargs: remote.RemoteCommandResult(
            tuple(command), 1, 0.0, "", "upload failed"
        ),
    )

    result = remote._run_powershell_operation(
        config,
        host="worker",
        remote_script="Write-Output 'never'",
        operation_root="C:/ovperf-remote-runs/r/worker",
        phase="run",
        timeout=30,
    )

    assert result.returncode == 1
    assert result.connection_lost is False
    assert result.remote_cleanup_confirmed is True
    assert len(ssh_commands) == 2
    assert "mkdir" in ssh_commands[0][-1]
    assert "del /f /q" in ssh_commands[1][-1]


def _patch_windows_attempt_setup(monkeypatch) -> None:
    monkeypatch.setattr(
        remote,
        "_sync_remote_workspace",
        lambda **_kwargs: remote.RemoteWorkspaceSyncResult(
            command=("scp", "workspace"),
            returncode=0,
            archive_path=None,
            stdout_path="",
            stderr_path="",
        ),
    )
    monkeypatch.setattr(
        remote,
        "_run_remote_preflight",
        lambda **_kwargs: remote.RemotePreflightResult(
            command=("ssh", "preflight"),
            returncode=0,
            script_path="preflight.ps1",
            stdout_path="preflight-stdout.txt",
            stderr_path="preflight-stderr.txt",
        ),
    )

    monkeypatch.setattr(
        remote,
        "_cleanup_remote_windows_scratch",
        lambda *_args, **_kwargs: (
            remote.RemoteCommandResult(("ssh", "cleanup-workdir"), 0, 0.0, "", ""),
            remote.RemoteCommandResult(("ssh", "cleanup-report"), 0, 0.0, "", ""),
        ),
    )


def test_windows_attempt_blocks_collection_when_private_cleanup_is_unconfirmed(
    tmp_path, monkeypatch
) -> None:
    _patch_windows_attempt_setup(monkeypatch)
    collect_calls = []
    monkeypatch.setattr(
        remote,
        "_run_powershell_operation",
        lambda *_args, **_kwargs: remote.RemoteCommandResult(
            ("ssh", "run"), 0, 0.1, "benchmark output", ""
        ),
    )
    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda command, **_kwargs: remote.RemoteCommandResult(
            tuple(command), 1, 0.0, "", "private cleanup failed"
        ),
    )
    monkeypatch.setattr(
        remote,
        "_collect_remote_report",
        lambda **kwargs: collect_calls.append(kwargs),
    )

    result = remote._run_remote_host_attempt(
        config=_windows_remote_config(tmp_path),
        host="worker",
        run_name="worker",
        run_id="run",
        report_dir=tmp_path,
        pytest_args=("tests/test_sample.py::test_case",),
    )

    assert collect_calls == []
    assert result["outcome"] == "failed"
    assert result["remote_report"] is None
    assert result["remote_cleanup_confirmed"] is False
    assert result["connection_lost"] is False
    assert result["failed_phase"] == "run.private_cleanup"
    assert any("collection skipped" in error.lower() for error in result["errors"])


def test_windows_attempt_run_connection_loss_skips_all_followup_remote_work(
    tmp_path, monkeypatch
) -> None:
    _patch_windows_attempt_setup(monkeypatch)
    monkeypatch.setattr(
        remote,
        "_run_powershell_operation",
        lambda *_args, **_kwargs: remote.RemoteCommandResult(
            ("ssh", "run"),
            255,
            0.1,
            "",
            "\n".join(
                (
                    remote.WINDOWS_POWER_PLAN_SAVED_MARKER
                    + "381b4222-f694-41f0-9685-ff5bb260df2e",
                    remote.WINDOWS_POWER_PLAN_ACTIVE_MARKER
                    + remote.WINDOWS_HIGH_PERFORMANCE_SCHEME_GUID,
                    "connection lost",
                )
            ),
            connection_lost=True,
            remote_cleanup_confirmed=False,
            failed_phase="run",
        ),
    )
    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("connection loss must suppress fallback cleanup")
        ),
    )
    monkeypatch.setattr(
        remote,
        "_collect_remote_report",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("connection loss must suppress collection")
        ),
    )

    result = remote._run_remote_host_attempt(
        config=_windows_remote_config(
            tmp_path, windows_power_plan="high_performance"
        ),
        host="worker",
        run_name="worker",
        run_id="run",
        report_dir=tmp_path,
        pytest_args=("tests/test_sample.py::test_case",),
    )

    assert result["outcome"] == "failed"
    assert result["remote_report"] is None
    assert result["connection_lost"] is True
    assert result["remote_cleanup_confirmed"] is False
    assert result["power_plan_cleanup_confirmed"] is False
    assert result["windows_power_plan"]["saved_guid"] == (
        "381b4222-f694-41f0-9685-ff5bb260df2e"
    )
    assert result["windows_power_plan"]["active_guid"] == (
        remote.WINDOWS_HIGH_PERFORMANCE_SCHEME_GUID
    )
    assert result["windows_power_plan"]["restored_guid"] is None
    assert result["failed_phase"] == "run"


def test_windows_workspace_sync_connection_loss_skips_direct_cleanup(
    tmp_path, monkeypatch
) -> None:
    config = _windows_remote_config(tmp_path)
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    monkeypatch.setattr(
        remote,
        "_create_workspace_archive",
        lambda _root, path, **_kwargs: Path(path).write_bytes(b"archive"),
    )
    monkeypatch.setattr(
        remote,
        "_run_scp_command",
        lambda command, **_kwargs: remote.RemoteCommandResult(
            tuple(command), 0, 0.0, "", ""
        ),
    )
    monkeypatch.setattr(
        remote,
        "_run_powershell_operation",
        lambda *_args, **_kwargs: remote.RemoteCommandResult(
            ("ssh", "extract"),
            255,
            0.0,
            "",
            "connection lost",
            connection_lost=True,
            remote_cleanup_confirmed=False,
            failed_phase="workspace_extract",
        ),
    )
    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("connection loss must suppress direct archive cleanup")
        ),
    )

    result = remote._sync_remote_workspace_windows(
        config=config,
        host="worker",
        remote_workdir="C:/ovperf-remote-workspace-r-worker",
        remote_report_dir="C:/ovperf-remote-runs/r/worker",
        report_dir=tmp_path,
        metadata_dir=metadata,
    )

    assert result.returncode == 255
    assert result.connection_lost is True
    assert result.remote_cleanup_confirmed is False
    assert result.failed_phase == "workspace_extract"
    assert not (metadata / "workspace.tar.gz").exists()


def test_windows_collector_connection_loss_stops_before_scp_pull(
    tmp_path, monkeypatch
) -> None:
    config = _windows_remote_config(tmp_path)
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    monkeypatch.setattr(
        remote,
        "_run_ssh_command",
        lambda command, **_kwargs: remote.RemoteCommandResult(
            tuple(command),
            255,
            0.0,
            "",
            "connection lost",
            connection_lost=True,
            remote_cleanup_confirmed=False,
            failed_phase="collect",
        ),
    )
    monkeypatch.setattr(
        remote,
        "_run_scp_command",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("collector connection loss must stop before SCP")
        ),
    )

    result = remote._collect_remote_report_windows(
        config=config,
        host="worker",
        remote_report_dir="C:/ovperf-remote-runs/r/worker",
        remote_workdir="C:/ovperf-remote-workspace-r-worker",
        report_dir=tmp_path,
        destination=tmp_path / "destination",
        metadata_dir=metadata,
    )

    assert result.returncode == 255
    assert result.connection_lost is True
    assert result.remote_cleanup_confirmed is False
    assert result.failed_phase == "collect"


def test_windows_connected_failed_run_collects_diagnostic_report(
    tmp_path, monkeypatch
) -> None:
    _patch_windows_attempt_setup(monkeypatch)
    monkeypatch.setattr(
        remote,
        "_run_powershell_operation",
        lambda *_args, **_kwargs: remote.RemoteCommandResult(
            ("ssh", "run"),
            37,
            0.1,
            "",
            "\n".join(
                (
                    remote.WINDOWS_POWER_PLAN_SAVED_MARKER
                    + "381b4222-f694-41f0-9685-ff5bb260df2e",
                    remote.WINDOWS_POWER_PLAN_ACTIVE_MARKER
                    + remote.WINDOWS_HIGH_PERFORMANCE_SCHEME_GUID,
                    remote.WINDOWS_POWER_PLAN_RESTORED_MARKER
                    + "381b4222-f694-41f0-9685-ff5bb260df2e",
                    remote.WINDOWS_PRIVATE_CLEANUP_MARKER,
                )
            ),
        ),
    )

    def fake_collect(**kwargs):
        destination = kwargs["destination"]
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "ovperf-report.json").write_text(
            json.dumps(
                {
                    "exitstatus": 37,
                    "summary": {"failed": 1},
                    "tests": [],
                }
            ),
            encoding="utf-8",
        )
        return remote.RemoteCollectResult(
            command=("scp", "report"),
            returncode=0,
            stderr_path=None,
            archive_path=None,
        )

    monkeypatch.setattr(remote, "_collect_remote_report", fake_collect)

    result = remote._run_remote_host_attempt(
        config=_windows_remote_config(
            tmp_path, windows_power_plan="high_performance"
        ),
        host="worker",
        run_name="worker",
        run_id="run",
        report_dir=tmp_path,
        pytest_args=("tests/test_sample.py::test_case",),
    )

    assert result["outcome"] == "failed"
    assert result["exitstatus"] == 37
    assert result["connection_lost"] is False
    assert result["remote_cleanup_confirmed"] is True
    assert result["power_plan_cleanup_confirmed"] is True
    assert result["windows_power_plan"] == {
        "requested": "high_performance",
        "saved_guid": "381b4222-f694-41f0-9685-ff5bb260df2e",
        "active_guid": remote.WINDOWS_HIGH_PERFORMANCE_SCHEME_GUID,
        "restored_guid": "381b4222-f694-41f0-9685-ff5bb260df2e",
        "cleanup_confirmed": True,
    }
    assert result["remote_report"]["exitstatus"] == 37
    assert result["collect_command"] == ["scp", "report"]


def test_inline_windows_fallback_does_not_erase_prior_cleanup_failure(tmp_path, monkeypatch):
    _patch_windows_attempt_setup(monkeypatch)
    monkeypatch.setattr(remote, '_run_powershell_operation', lambda *a, **kw:
        remote.RemoteCommandResult(('ssh', 'run'), 1, 0.1, '', '', remote_cleanup_confirmed=False))
    monkeypatch.setattr(remote, '_run_ssh_command', lambda command, **kw:
        remote.RemoteCommandResult(tuple(command), 0, 0.1, '', ''))
    monkeypatch.setattr(remote, '_collect_remote_report', lambda **kw: pytest.fail('unconfirmed cleanup collected'))
    result = remote._run_remote_host_attempt(config=_windows_remote_config(tmp_path), host='worker', run_name='worker',
        run_id='run', report_dir=tmp_path, pytest_args=('tests/test_sample.py::test_case',))
    assert not result['remote_cleanup_confirmed']

@pytest.mark.parametrize('detached', [False, True])
def test_linux_handoff_gate_does_not_change_inline_deadline_wrapper(tmp_path, monkeypatch, detached):
    _patch_windows_attempt_setup(monkeypatch)
    monkeypatch.setattr(remote, '_probe_remote_home', lambda *a: '/home/worker')
    monkeypatch.setattr(remote, '_ensure_remote_host_gpu_preflight_setup', lambda **kw: remote._REATTACH_SKIPPED_GPU_SETUP)
    monkeypatch.setattr(remote, '_ensure_remote_host_shared_setup', lambda **kw: remote._REATTACH_SKIPPED_HOST_SETUP)
    monkeypatch.setattr(remote, '_upload_remote_dotenv', lambda **kw: remote._REATTACH_SKIPPED_DOTENV)
    captured = {}
    class ScriptBuilt(Exception): pass
    def script(**kwargs):
        captured.update(kwargs)
        raise ScriptBuilt
    monkeypatch.setattr(remote, '_remote_run_script', script)
    config = remote.RemoteRunConfig(hosts=('worker',), report_dir=tmp_path, handoff_gate=object(), detached_run=detached)
    with pytest.raises(ScriptBuilt):
        remote._run_remote_host_attempt(config=config, host='worker', run_name='worker', run_id='run',
            report_dir=tmp_path, pytest_args=('tests/test_sample.py::test_case',))
    assert ('deadline_epoch_seconds' in captured) is detached


# --- workspace overlay --------------------------------------------------------


def _tar_members(archive_path):
    with tarfile.open(archive_path) as archive:
        return {member.name: archive.extractfile(member).read() if member.isfile() else None
                for member in archive.getmembers()}


def test_workspace_archive_overlays_service_files_after_the_tree(tmp_path, monkeypatch) -> None:
    root = tmp_path / "ws"
    (root / "tests" / "cfg").mkdir(parents=True)
    (root / "tests" / "cfg" / "a.json").write_text("tree", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "keep.py").write_text("y", encoding="utf-8")
    overlay = tmp_path / "overlay"
    (overlay / "tests" / "cfg").mkdir(parents=True)
    (overlay / "tests" / "cfg" / "a.json").write_text("reloaded", encoding="utf-8")
    (overlay / "tests" / "cfg" / "new.json").write_text("fresh", encoding="utf-8")
    (overlay / "tests" / "cfg" / "link.json").symlink_to(overlay / "tests" / "cfg" / "a.json")
    (overlay / "tests" / ".env").write_text("SECRET=1", encoding="utf-8")
    monkeypatch.setenv("OVPERF_WORKSPACE_OVERLAY_DIR", str(overlay))
    monkeypatch.setenv("OVPERF_WORKSPACE_OVERLAY_COMMIT", "a" * 40)
    archive_path = tmp_path / "meta" / "workspace.tar.gz"
    archive_path.parent.mkdir()

    remote._create_workspace_archive(root, archive_path)

    with tarfile.open(archive_path) as archive:
        names = [m.name for m in archive.getmembers()]
    # The tree's copy comes first, the overlay's last: extraction keeps the last.
    assert names.index("./tests/cfg/a.json") < len(names) - 1
    assert names.count("./tests/cfg/a.json") == 2
    assert "./tests/cfg/new.json" in names
    assert "./tests/cfg/link.json" not in names
    assert "./tests/.env" not in names
    extracted = tmp_path / "extract"
    extracted.mkdir()
    subprocess.run(["tar", "-xzf", str(archive_path), "-C", str(extracted)], check=True)
    assert (extracted / "tests" / "cfg" / "a.json").read_text() == "reloaded"
    assert (extracted / "tests" / "cfg" / "new.json").read_text() == "fresh"
    assert (extracted / "src" / "keep.py").read_text() == "y"
    record = json.loads((archive_path.parent / "workspace-overlay.json").read_text())
    assert record["commit_sha"] == "a" * 40
    assert [f["path"] for f in record["files"]] == ["tests/cfg/a.json", "tests/cfg/new.json"]
    assert record["files"][0]["sha256"] == hashlib.sha256(b"reloaded").hexdigest()
    assert {s["path"] for s in record["skipped"]} == {"tests/cfg/link.json", "tests/.env"}


def test_workspace_archive_overlay_applies_to_git_checkouts_too(tmp_path, monkeypatch) -> None:
    root = tmp_path / "repo"
    root.mkdir()

    def git(*args):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (root / "tests").mkdir()
    (root / "tests" / "a.json").write_text("tree", encoding="utf-8")
    git("add", "tests/a.json")
    git("commit", "-qm", "init")
    overlay = tmp_path / "overlay"
    (overlay / "tests").mkdir(parents=True)
    (overlay / "tests" / "a.json").write_text("reloaded", encoding="utf-8")
    monkeypatch.setenv("OVPERF_WORKSPACE_OVERLAY_DIR", str(overlay))
    archive_path = tmp_path / "ws.tar.gz"

    remote._create_workspace_archive(root, archive_path)

    extracted = tmp_path / "extract"
    extracted.mkdir()
    subprocess.run(["tar", "-xzf", str(archive_path), "-C", str(extracted)], check=True)
    assert (extracted / "tests" / "a.json").read_text() == "reloaded"
    assert (tmp_path / "workspace-overlay.json").exists()


def test_workspace_archive_without_overlay_writes_no_record(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("OVPERF_WORKSPACE_OVERLAY_DIR", raising=False)
    root = tmp_path / "ws"
    (root / "src").mkdir(parents=True)
    (root / "src" / "keep.py").write_text("y", encoding="utf-8")
    archive_path = tmp_path / "ws.tar.gz"
    remote._create_workspace_archive(root, archive_path)
    assert not (tmp_path / "workspace-overlay.json").exists()


def test_workspace_archive_reports_a_missing_overlay_dir(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("OVPERF_WORKSPACE_OVERLAY_DIR", str(tmp_path / "gone"))
    root = tmp_path / "ws"
    (root / "src").mkdir(parents=True)
    (root / "src" / "keep.py").write_text("y", encoding="utf-8")
    archive_path = tmp_path / "ws.tar.gz"
    remote._create_workspace_archive(root, archive_path)
    record = json.loads((tmp_path / "workspace-overlay.json").read_text())
    assert record["error"] == "overlay directory is missing" and record["files"] == []
    assert "is missing" in capsys.readouterr().out
