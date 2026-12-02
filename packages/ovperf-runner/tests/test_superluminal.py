# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from ovperf import runner
from ovperf.capture import CaptureSetupError


def _profiler(tmp_path: Path) -> Path:
    executable = tmp_path / "Program Files/Superluminal/Performance/SuperluminalCmd.exe"
    executable.parent.mkdir(parents=True, exist_ok=True)
    executable.write_bytes(b"test executable")
    return executable


def test_cli_accepts_superluminal_without_resolving_nsys(tmp_path, monkeypatch, windows_api):
    executable = _profiler(tmp_path)
    monkeypatch.setenv("OVPERF_CAPTURE_SUPERLUMINAL", str(executable))
    monkeypatch.setattr(
        runner, "resolve_capture_nsys", lambda *_: pytest.fail("Nsight was requested")
    )
    args, targets = runner._parse_args(["--capture", "superluminal", "tests/a.py::test_a"])
    assert args.capture_superluminal == str(executable.resolve())
    assert targets == ["tests/a.py::test_a"]


def test_command_preserves_windows_paths_and_target_arguments(tmp_path):
    from ovperf.superluminal import build_superluminal_command

    profiler = "C:/Program Files/Superluminal/Performance/SuperluminalCmd.exe"
    command = ["C:/build outputs/delmia.exe", "--scene", "C:/scene files/a.usda", "--gpu"]
    capture_path = tmp_path / "captures with spaces/a.etl"
    working_dir = tmp_path / "build outputs"
    assert build_superluminal_command(
        profiler, command, capture_path=capture_path, working_dir=working_dir
    ) == [
        profiler, "run", "windows", "--capture-path", str(capture_path),
        "--working-dir", str(working_dir), *command,
    ]


@pytest.fixture
def windows_api(monkeypatch):
    from ovperf import superluminal

    monkeypatch.setattr(superluminal, "sys", SimpleNamespace(platform="win32"))
    return superluminal


@pytest.mark.parametrize("source", ["override", "path", "program_files", "uppercase_program_files"])
def test_profiler_discovery(tmp_path, monkeypatch, windows_api, source):
    executable = _profiler(tmp_path)
    env = {"PATH": "", "ProgramFiles": str(tmp_path / "Program Files")}
    if source == "uppercase_program_files":
        env["PROGRAMFILES"] = env.pop("ProgramFiles")
    if source == "override":
        env[windows_api.CAPTURE_SUPERLUMINAL_ENV] = str(executable)
    monkeypatch.setattr(
        windows_api.shutil, "which",
        lambda name, **kwargs: str(executable) if source == "path" else None,
    )
    assert windows_api.resolve_capture_superluminal(base_env=env) == str(executable.resolve())


@pytest.mark.parametrize("kind", ["missing", "directory"])
def test_explicit_invalid_profiler_does_not_fall_back(tmp_path, windows_api, kind):
    _profiler(tmp_path)
    invalid = tmp_path / "invalid.exe"
    if kind == "directory":
        invalid.mkdir()
    with pytest.raises(CaptureSetupError, match="not a file"):
        windows_api.resolve_capture_superluminal(
            str(invalid),
            base_env={"ProgramFiles": str(tmp_path / "Program Files")},
        )


def test_profiler_rejects_unsupported_platform(tmp_path, monkeypatch, windows_api):
    monkeypatch.setattr(windows_api, "sys", SimpleNamespace(platform="linux"))
    with pytest.raises(CaptureSetupError, match="Windows"):
        windows_api.resolve_capture_superluminal(str(_profiler(tmp_path)), base_env={})


@pytest.mark.parametrize("flag", ["--capture-gpu-metrics", "--capture-cpu-sampling", "--no-capture-cpu-sampling"])
def test_superluminal_rejects_nsys_options(flag, capsys):
    with pytest.raises(SystemExit) as exc:
        runner._parse_args(["--capture", "superluminal", flag])
    assert exc.value.code == 2
    assert f"{flag} requires --capture nsys" in capsys.readouterr().err


def test_superluminal_cli_validates_executable_before_worker(tmp_path, monkeypatch, windows_api, capsys):
    monkeypatch.setenv(windows_api.CAPTURE_SUPERLUMINAL_ENV, str(tmp_path / "missing.exe"))
    monkeypatch.setattr(runner.subprocess, "run", lambda *_a, **_kw: pytest.fail("worker launched"))
    with pytest.raises(SystemExit) as exc:
        runner.run(["--capture", "superluminal"])
    assert exc.value.code == 2
    assert "not a file" in capsys.readouterr().err


def _configure_worker(tmp_path, monkeypatch, windows_api):
    executable = _profiler(tmp_path)
    monkeypatch.setenv(windows_api.CAPTURE_SUPERLUMINAL_ENV, str(executable))
    monkeypatch.setenv("OVPERF_DELMIA_KIT_ROOT", "C:/src/kit")
    monkeypatch.setenv("OVPERF_DELMIA_OVPHYSX_SDK_ROOT", "C:/native SDK")
    monkeypatch.delenv(windows_api.CAPTURE_SUPERLUMINAL_ACTIVE_ENV, raising=False)
    monkeypatch.setattr(runner, "_log_ovperf_build", lambda: None)
    monkeypatch.setattr(runner, "_run_local_pytest", lambda *_: pytest.fail("baseline ran"))
    return executable


def test_single_worker_has_capture_report_and_local_sdk_environment(
    tmp_path, monkeypatch, windows_api, caplog
):
    import os

    executable = _configure_worker(tmp_path, monkeypatch, windows_api)
    report_dir = tmp_path / "results"
    history_dir = tmp_path / "history"
    calls = []
    caplog.set_level("INFO", logger="ovperf.runner")

    def run_worker(command, *, env, check):
        assert check is False
        calls.append((command, env))
        capture_dir = Path(env[windows_api.CAPTURE_SUPERLUMINAL_DIR_ENV])
        (capture_dir / "delmia_n1.etl").write_bytes(b"captured data")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(runner.subprocess, "run", run_worker)
    assert runner.run([
        "--capture=superluminal", "--report-dir", str(report_dir),
        "--report-file", str(tmp_path / "baseline.json"),
        "--history-dir", str(history_dir), "tests/a.py::test_a", "--",
        "--capture=no", "--private=do-not-log",
    ]) == 0
    assert len(calls) == 1
    command, env = calls[0]
    assert command[:3] == runner._worker_command([])
    assert "--capture=superluminal" not in command
    assert "--report-file" not in command
    assert command[command.index("--report-dir") + 1] == str(report_dir / "superluminal")
    assert command[command.index("--history-dir") + 1] == str(history_dir / "superluminal")
    assert command[-3:] == ["--", "--capture=no", "--private=do-not-log"]
    assert env[windows_api.CAPTURE_SUPERLUMINAL_ENV] == str(executable.resolve())
    assert env[windows_api.CAPTURE_SUPERLUMINAL_ACTIVE_ENV] == "1"
    assert env[windows_api.CAPTURE_SUPERLUMINAL_DIR_ENV] == str(
        (report_dir / "superluminal/captures").resolve()
    )
    assert env["OVPERF_DELMIA_KIT_ROOT"] == "C:/src/kit"
    assert env["OVPERF_DELMIA_OVPHYSX_SDK_ROOT"] == "C:/native SDK"
    assert windows_api.CAPTURE_SUPERLUMINAL_ACTIVE_ENV not in os.environ
    assert "do-not-log" not in caplog.text


@pytest.mark.parametrize("capture_state", ["missing", "empty", "stale"])
def test_successful_worker_requires_new_nonempty_capture(
    tmp_path, monkeypatch, windows_api, capsys, capture_state
):
    _configure_worker(tmp_path, monkeypatch, windows_api)
    report_dir = tmp_path / "results"
    capture_dir = report_dir / "superluminal/captures"
    capture_dir.mkdir(parents=True)
    if capture_state == "stale":
        (capture_dir / "old.etl").write_bytes(b"old capture")

    def run_worker(command, **kwargs):
        if capture_state == "empty":
            (capture_dir / "new.etl").touch()
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(runner.subprocess, "run", run_worker)
    assert runner.run(["--capture", "superluminal", "--report-dir", str(report_dir)]) == 2
    assert "no new nonempty .etl" in capsys.readouterr().err


def test_capture_preserves_failed_worker_exit_status(tmp_path, monkeypatch, windows_api):
    _configure_worker(tmp_path, monkeypatch, windows_api)
    monkeypatch.setattr(
        runner.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 5)
    )
    assert runner.run([
        "--capture", "superluminal", "--no-history", "--report-dir", str(tmp_path / "results")
    ]) == 5


def test_worker_start_failure_reports_capture_error(tmp_path, monkeypatch, windows_api, capsys):
    _configure_worker(tmp_path, monkeypatch, windows_api)

    def fail_start(*_args, **_kwargs):
        raise OSError("worker start failed")

    monkeypatch.setattr(runner.subprocess, "run", fail_start)
    assert runner.run([
        "--capture", "superluminal", "--report-dir", str(tmp_path / "results")
    ]) == 2
    assert "worker start failed" in capsys.readouterr().err
