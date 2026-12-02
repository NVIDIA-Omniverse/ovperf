# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
import runpy
import shlex
import shutil
import stat
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import ovperf.capture as capture
import ovperf.git_metadata as git_metadata
import ovperf.ovlib_versions as ovlib_versions
import ovperf.plugin as plugin_module
import ovperf.runner as runner
from ovperf.runner import run

# Some tests exercise code of other ovperf packages, or the repository's own
# tests/perf suite; they skip when those are not installed or not present.
try:
    import ovperf.agentic_report as agentic_report_module
except ImportError:
    agentic_report_module = None
try:
    import ovperf.remote as remote_module
except ImportError:
    remote_module = None
needs_agentic = pytest.mark.skipif(agentic_report_module is None, reason="needs ovperf-agentic")
needs_remote = pytest.mark.skipif(remote_module is None, reason="needs ovperf-remote")


_PERF_DIR = Path(__file__).parent.parent.parent.parent / "tests" / "perf"
OVRTX_PERF_TEST = _PERF_DIR / "ovlibs" / "ovrtx" / "test_cube_stacks.py"
STAGES_PERF_TEST = _PERF_DIR / "ovlibs" / "ovrtx" / "test_ovrtx.py"
SCENE_OPTIMIZATION_PERF_TEST = _PERF_DIR / "test_scene_optimization_prompt.py"
OMNIPERF_BOOTSTRAP_PERF_TEST = _PERF_DIR / "test_omniperf_bootstrap_prompt.py"
AGENTIC_MODEL_PREFLIGHT_PERF_TEST = _PERF_DIR / "test_agentic_model_preflight.py"


def _load_module(name: str, path: Path):
    # Perf test modules import helpers kept at tests/perf. Add that root during
    # direct loads so nested modules resolve them without depending on pytest's
    # collection-time path munging.
    parent = str(_PERF_DIR)
    added = parent not in sys.path
    if added:
        sys.path.insert(0, parent)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if added:
            try:
                sys.path.remove(parent)
            except ValueError:
                pass
    return module


HAS_PERF_SUITE = OVRTX_PERF_TEST.is_file()
needs_perf_suite = pytest.mark.skipif(not HAS_PERF_SUITE, reason="needs the repository's tests/perf suite")
OVRTX_PERF_MODULE = _load_module("ovperf_test_ovrtx", OVRTX_PERF_TEST) if HAS_PERF_SUITE else None
OVRTX_VERSION_REQUIREMENT = (
    str(OVRTX_PERF_MODULE.OVRTX_VERSION_REQUIREMENT) if OVRTX_PERF_MODULE is not None else None
)


@pytest.fixture(autouse=True)
def nsys_python_support(monkeypatch):
    # Command tests assume current Nsight; negotiation tests restore the real probe.
    probe = capture._nsys_supports_python_sampling
    monkeypatch.setattr(capture, "_nsys_supports_python_sampling", lambda _: True)
    return probe


@pytest.fixture(autouse=True)
def stable_hardware_fingerprint(monkeypatch) -> None:
    fingerprint = {
        "fingerprint_format": "compact-v1",
        "fingerprint": (
            "cpu=test-cpu;"
            "gpu=test-gpu;"
            "os=test-os;"
            "ram=64.0gib;"
            "gov=performance;"
            "h=0123456789ab"
        ),
        "tags": {
            "cpu": "Test CPU",
            "gpu": "Test GPU",
            "os": "Test OS",
            "ram": "64.0GiB",
            "governor": "performance",
        },
        "hash": "0123456789ab",
        "details": {
            "cpu": {"model_name": "Test CPU", "max_frequency_khz": 4500000},
            "gpu": {
                "available": True,
                "source": "nvidia-smi",
                "error": None,
                "gpus": [{"name": "Test GPU"}],
            },
        },
    }
    monkeypatch.setattr(plugin_module, "collect_hardware_fingerprint", lambda: fingerprint)


def test_runner_treats_empty_argv_as_explicit_empty_sequence(tmp_path, monkeypatch) -> None:
    captured_args: list[str] = []
    _make_default_perf_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["embedder", "tests/test_runner.py"])
    monkeypatch.setattr(
        runner.pytest,
        "main",
        lambda pytest_args, plugins: captured_args.extend(pytest_args) or 0,
    )

    exit_code = runner.run([])

    assert exit_code == 0
    assert captured_args == ["tests/perf", *runner.DEFAULT_PYTEST_OPTIONS]


def test_main_exits_with_run_result(monkeypatch) -> None:
    monkeypatch.setattr(runner, "run", lambda argv: 17)

    with pytest.raises(SystemExit) as exc_info:
        runner.main(["--no-gpu"])

    assert exc_info.value.code == 17


@needs_perf_suite
def test_ovrtx_rgba_from_mapped_render_var_uses_public_dlpack() -> None:
    import numpy as np

    ovrtx_perf = sys.modules["_ovrtx_perf"]
    pixels = np.arange(2 * 3 * 4, dtype=np.uint8).reshape((2, 3, 4))

    class _Mapping:
        def __dlpack__(self, **kwargs):
            return pixels.__dlpack__(**kwargs)

        def __dlpack_device__(self):
            return pixels.__dlpack_device__()

    width, height, rgba = ovrtx_perf._rgba_from_mapped_render_var(_Mapping())

    assert (width, height) == (3, 2)
    assert rgba == pixels.tobytes(order="C")


@needs_perf_suite
def test_ovrtx_rgba_from_legacy_to_bytes_copies_uint8_pixels() -> None:
    ovrtx_perf = sys.modules["_ovrtx_perf"]

    class _DType:
        bits = 8
        lanes = 1
        code = SimpleNamespace(value=1)

    class _Tensor:
        shape = (2, 3, 4)
        dtype = _DType()

        def to_bytes(self):
            return bytes(range(2 * 3 * 4))

    class _Mapping:
        tensor = _Tensor()

    width, height, rgba = ovrtx_perf._rgba_from_mapped_render_var(_Mapping())

    assert (width, height) == (3, 2)
    assert rgba == bytes(range(2 * 3 * 4))


@needs_perf_suite
def test_ovrtx_rgba_from_dlpack_copies_uint8_pixels() -> None:
    import numpy as np

    ovrtx_perf = sys.modules["_ovrtx_perf"]
    pixels = np.arange(2 * 3 * 4, dtype=np.uint8).reshape((2, 3, 4))

    width, height, rgba = ovrtx_perf._rgba_from_tensor(pixels)

    assert (width, height) == (3, 2)
    assert rgba == pixels.tobytes(order="C")


@needs_perf_suite
def test_ovrtx_capture_accepts_packaged_cube_stack_render_var(monkeypatch) -> None:
    import numpy as np

    ovrtx_perf = sys.modules["_ovrtx_perf"]
    monkeypatch.setattr(ovrtx_perf, "_installed_ovrtx_dist_version", lambda: "0.5.0.358273")
    pixels = np.array([[[1, 2, 3, 255]]], dtype=np.uint8)

    class _Mapping:
        unmapped = False

        def __dlpack__(self, **kwargs):
            return pixels.__dlpack__(**kwargs)

        def __dlpack_device__(self):
            return pixels.__dlpack_device__()

        def unmap(self):
            self.unmapped = True

    mapping = _Mapping()

    class _RenderVar:
        def map(self, device):
            return mapping

    products = {
        "/Render/Product": SimpleNamespace(
            frames=[SimpleNamespace(render_vars={"/Render/Vars/LdrColor": _RenderVar()})]
        )
    }
    ovrtx = SimpleNamespace(Device=SimpleNamespace(CPU=object()))

    image = ovrtx_perf._capture_render_image(
        products,
        ovrtx,
        render_product="/Render/Product",
    )

    assert (image.width, image.height, image.rgba) == (1, 1, bytes((1, 2, 3, 255)))
    assert mapping.unmapped is True


def test_module_entrypoint_invokes_runner_main(monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(runner, "main", lambda: calls.append("called"))

    runpy.run_module("ovperf.__main__", run_name="__main__")

    assert calls == ["called"]


def test_runner_preserves_perf_default_with_pytest_options(tmp_path, monkeypatch) -> None:
    captured_args: list[str] = []
    _make_default_perf_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        runner.pytest,
        "main",
        lambda pytest_args, plugins: captured_args.extend(pytest_args) or 0,
    )

    exit_code = runner.run(["--no-gpu", "--", "-q", "-p", "no:cacheprovider"])

    assert exit_code == 0
    assert captured_args == [
        "tests/perf",
        "-ra",
        "--capture=no",
        "--log-cli-level=INFO",
        "-q",
        "-p",
        "no:cacheprovider",
    ]


@pytest.mark.parametrize("sampling_flags", [[], ["--no-capture-cpu-sampling"]])
def test_runner_nsys_capture_runs_single_profiled_worker(
    tmp_path,
    monkeypatch,
    sampling_flags,
) -> None:
    perf_dir = _make_default_perf_dir(tmp_path)
    (perf_dir / "ovlibs" / "ovrtx").mkdir(parents=True)
    (perf_dir / "ovlibs" / "ovstage").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    report_dir = tmp_path / "results"
    normal_report = tmp_path / "normal-report.json"
    normal_report.write_text("normal bench report", encoding="utf-8")
    nsys = tmp_path / "nsys"
    nsys.write_text("#!/bin/sh\n", encoding="utf-8")
    nsys.chmod(0o755)
    nsys_calls: list[tuple[list[str], dict[str, str]]] = []
    monkeypatch.setenv(git_metadata.BUILD_VERSION_ENV, "test")
    monkeypatch.setenv(git_metadata.BUILD_COMMIT_ENV, "0" * 40)
    monkeypatch.setenv("LD_PRELOAD", "/existing/runtime-preload.so")
    monkeypatch.setenv("PATH", str(nsys.parent))
    monkeypatch.delenv(runner.CAPTURE_NSYS_ENV, raising=False)

    def fake_run(cmd, **kwargs):
        assert kwargs.get("check") is False
        if "export" in cmd:
            # The metrics pass exports the report nsys wrote; this fake nsys
            # wrote none, and a failed export must not fail the capture.
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="no report")
        env = kwargs.get("env")
        assert env is not None
        assert cmd[:3] != runner._worker_command([])
        nsys_calls.append((list(cmd), dict(env)))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)

    exit_code = runner.run(
        [
            "--no-gpu",
            "--report-dir",
            str(report_dir),
            "--report-file",
            str(normal_report),
            "--capture",
            "nsys",
            *sampling_flags,
            "tests/perf/ovlibs/ovrtx/test_cube_stacks.py::test_ovrtx_render_cube_stacks",
            "tests/perf/ovlibs/ovstage/test_ovstage_rendering.py::test_ovstage_rendering",
            "--",
            "-q",
        ]
    )

    assert exit_code == 0
    assert len(nsys_calls) == 1
    assert normal_report.read_text(encoding="utf-8") == "normal bench report"
    cmd, env = nsys_calls[0]
    assert cmd[:4] == [str(nsys), "profile", "-t", "cuda,vulkan-annotations,nvtx"]
    assert ("--cpuctxsw=process-tree" in cmd) == (not sampling_flags)
    assert ("--resolve-symbols=true" in cmd) == (not sampling_flags)
    assert ("--sample=none" in cmd) == bool(sampling_flags)
    assert "--" in cmd
    worker = cmd[cmd.index("--") + 1 :]
    assert worker[:3] == runner._worker_command([])
    assert "--capture" not in worker
    assert "--no-capture-cpu-sampling" not in worker
    assert "--report-file" not in worker
    assert worker[worker.index("--report-dir") + 1] == str(report_dir / "nsys")
    assert "tests/perf/ovlibs/ovrtx/test_cube_stacks.py::test_ovrtx_render_cube_stacks" in worker
    assert "tests/perf/ovlibs/ovstage/test_ovstage_rendering.py::test_ovstage_rendering" in worker
    # NVTX is linked into current ovlibs. Capture preserves the caller's runtime
    # environment and enables the linked ovrtx NVTX backend from process start;
    # it does not discover/inject a dynamic plugin or shim.
    assert env["LD_PRELOAD"] == "/existing/runtime-preload.so"
    # ovrtx settings travel as tokens for the worker to queue through the
    # ovrtx.settings.apply_settings extension: ovrtx startup ignores
    # `OVRTX_<setting-path>` environment variables.
    assert env[capture.OVRTX_CAPTURE_SETTINGS_ENV] == (
        "--/app/profilerBackend=nvtx "
        "--/app/profileFromStart=true "
        "--/app/profilerMask=1 "
        "--/app/profilerNvtx/color=0xff7026db "
        # Silences the NVTX backend's per-zone mismatch warnings (tens of
        # thousands of lines per OVStage 0.2 capture pass); errors still print.
        "--/log/channels/carb.profiler-nvtx.plugin=error"
    )
    assert not any(name.startswith("OVRTX_app_") for name in env)
    # Standalone OVStage reads these two named controls itself; the generic
    # `OVSTAGE_<setting-path>` form no longer reaches it.
    assert env["OVSTAGE_PROFILER_BACKEND"] == "nvtx"
    assert env["OVSTAGE_PROFILER_CAPTURE_MASK"] == "1"
    assert not any(name.startswith("OVSTAGE_app_") for name in env)
    assert "OVCAPTURE_CONFIG" not in env
    assert env[capture.ARTIFACT_PATH_ENV] == str(
        (report_dir / "nsys" / "captures" / "ovperf-nsys.nsys-rep").resolve()
    )
    assert "--wait=primary" in cmd
    assert cmd.index("--wait=primary") < cmd.index("--")
    assert not (report_dir / "nsys" / "captures" / "ovcapture_shim.conf").exists()
    evidence = json.loads((report_dir / "nsys" / "captures" / "capture-evidence.json").read_text())
    assert evidence["requested"]["cpu_sampling"] is (not sampling_flags)
    assert evidence["requested"]["python_sampling"] is (not sampling_flags)
    assert evidence["observed"]["python_samples"] == "unknown"
    assert evidence["requested"]["nvtx"] is True
    assert evidence["observed"]["cpu_samples"] == "unknown"
    assert evidence["capture_state"] == "empty"


def test_capture_setup_failure_records_requested_capabilities(tmp_path, monkeypatch):
    _make_default_perf_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(git_metadata.BUILD_VERSION_ENV, "test")
    monkeypatch.setenv(git_metadata.BUILD_COMMIT_ENV, "0" * 40)

    def deny_setup(**_kwargs):
        raise capture.CaptureSetupError("permission denied by local policy")

    monkeypatch.setattr(runner, "resolve_capture_nsys", lambda _value: "/test/nsys")
    monkeypatch.setattr(runner, "prepare_nsys_capture", deny_setup)
    report_dir = tmp_path / "results"
    result = runner.run(["--no-gpu", "--report-dir", str(report_dir), "--capture", "nsys",
                         "tests/perf/test_gtl_smoke.py"])
    assert result == 2
    evidence = json.loads((report_dir / "nsys" / "captures" / "capture-evidence.json").read_text())
    assert evidence["capture_state"] == "setup_failed"
    assert evidence["requested"]["cpu_sampling"] is True
    assert evidence["observed"]["cpu_samples"] == "unknown"
    assert "permission denied" not in json.dumps(evidence)


def test_capture_setup_failure_binds_exact_existing_report(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.setenv(capture.COORDINATED_RUN_ENV, "worker-1")
    _make_default_perf_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(git_metadata.BUILD_VERSION_ENV, "test")
    monkeypatch.setenv(git_metadata.BUILD_COMMIT_ENV, "0" * 40)
    monkeypatch.setattr(runner, "resolve_capture_nsys", lambda _value: "/test/nsys")
    monkeypatch.setattr(runner, "prepare_nsys_capture", lambda **_kwargs:
                        (_ for _ in ()).throw(capture.CaptureSetupError("setup unavailable")))
    report_dir = tmp_path / "results"
    report_dir.mkdir()
    nodeid = "tests/perf/test_gtl_smoke.py::test_case[one]"
    report_bytes = json.dumps({"summary": {}, "tests": [{"nodeid": nodeid,
                           "outcome": "passed", "artifacts": []}]}).encode()
    (report_dir / "ovperf-report.json").write_bytes(report_bytes)
    assert runner.run(["--no-gpu", "--report-dir", str(report_dir), "--capture", "nsys", nodeid]) == 2
    evidence = json.loads((report_dir / "nsys/captures/capture-evidence.json").read_text())
    assert evidence["owning_report_sha256"] == hashlib.sha256(report_bytes).hexdigest()
    assert evidence["nodeids"] == [nodeid]


@pytest.mark.parametrize("coordinated", [False, True])
def test_capture_setup_failure_is_not_bound_to_a_report_left_in_the_capture_folder(
    tmp_path, monkeypatch, coordinated,
):
    # Nothing ran, so a report already in <report-dir>/nsys/ is an earlier run's.
    if coordinated:
        monkeypatch.setenv(capture.COORDINATED_RUN_ENV, "worker-1")
    else:
        monkeypatch.delenv(capture.COORDINATED_RUN_ENV, raising=False)
    _make_default_perf_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(git_metadata.BUILD_VERSION_ENV, "test")
    monkeypatch.setenv(git_metadata.BUILD_COMMIT_ENV, "0" * 40)
    monkeypatch.setattr(runner, "resolve_capture_nsys", lambda _value: "/test/nsys")
    monkeypatch.setattr(runner, "prepare_nsys_capture", lambda **_kwargs:
                        (_ for _ in ()).throw(capture.CaptureSetupError("setup unavailable")))
    report_dir = tmp_path / "results"
    earlier = report_dir / "nsys" / "ovperf-report.json"
    earlier.parent.mkdir(parents=True)
    earlier.write_text(json.dumps({"tests": [{"nodeid": "t.py::test_old", "outcome": "passed"}]}), encoding="utf-8")

    assert runner.run(["--no-gpu", "--report-dir", str(report_dir), "--capture", "nsys", "t.py::test_new"]) == 2

    evidence = json.loads((report_dir / "nsys/captures/capture-evidence.json").read_text())
    assert evidence["capture_state"] == "setup_failed"
    assert "owning_report_sha256" not in evidence and "nodeids" not in evidence


@pytest.mark.parametrize("rewrites_report", [False, True])
def test_standalone_capture_evidence_binds_only_a_report_the_attempt_wrote(
    tmp_path, monkeypatch, rewrites_report,
):
    monkeypatch.delenv(capture.COORDINATED_RUN_ENV, raising=False)
    perf_dir = _make_default_perf_dir(tmp_path)
    (perf_dir / "ovlibs" / "ovrtx").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    nsys = tmp_path / "nsys"
    nsys.write_text("#!/bin/sh\n", encoding="utf-8")
    nsys.chmod(0o755)
    monkeypatch.setenv(runner.CAPTURE_NSYS_ENV, str(nsys))
    report_dir = tmp_path / "results"
    nested = report_dir / "nsys" / "ovperf-report.json"
    nested.parent.mkdir(parents=True)
    nested.write_text(json.dumps({"tests": [{"nodeid": "earlier.py::test_old", "outcome": "passed"}]}), encoding="utf-8")
    new_report = json.dumps({"tests": [{"nodeid": "tests/perf/ovlibs/ovrtx/test_cube_stacks.py::test_x",
                                        "outcome": "failed"}]})

    class FakeSubprocess:
        @staticmethod
        def run(cmd, **kwargs):
            # The worker fails, after writing its report or before it.
            if rewrites_report:
                nested.write_text(new_report, encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(runner, "subprocess", FakeSubprocess)

    assert runner.run([
        "--no-gpu", "--report-dir", str(report_dir), "--capture", "nsys", "--no-capture-cpu-sampling",
        "tests/perf/ovlibs/ovrtx/test_cube_stacks.py",
    ]) == 1

    evidence = json.loads((report_dir / "nsys/captures/capture-evidence.json").read_text())
    if rewrites_report:
        assert evidence["owning_report_sha256"] == hashlib.sha256(new_report.encode()).hexdigest()
    else:
        assert "owning_report_sha256" not in evidence and "nodeids" not in evidence


@pytest.mark.parametrize("sampling_flags", [[], ["--no-capture-cpu-sampling"]])
def test_runner_nsys_split_capture_runs_unwrapped_worker(
    tmp_path,
    monkeypatch,
    capsys,
    caplog,
    sampling_flags,
) -> None:
    caplog.set_level("INFO", logger="ovperf.runner")
    perf_dir = _make_default_perf_dir(tmp_path)
    (perf_dir / "ovlibs" / "ovrtx").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    report_dir = tmp_path / "results"
    nsys = tmp_path / "nsys"
    nsys.write_text("#!/bin/sh\n", encoding="utf-8")
    nsys.chmod(0o755)
    calls: list[tuple[list[str], dict[str, str]]] = []
    monkeypatch.setenv(git_metadata.BUILD_VERSION_ENV, "test")
    monkeypatch.setenv(git_metadata.BUILD_COMMIT_ENV, "0" * 40)
    monkeypatch.setenv("PATH", str(nsys.parent))
    monkeypatch.delenv(runner.CAPTURE_NSYS_ENV, raising=False)

    def fake_run(cmd, **kwargs):
        assert kwargs.get("check") is False
        env = kwargs.get("env")
        assert env is not None
        calls.append((list(cmd), dict(env)))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)

    exit_code = runner.run(
        [
            "--no-gpu",
            "--report-dir",
            str(report_dir),
            "--capture",
            "nsys-split",
            *sampling_flags,
            "tests/perf/ovlibs/ovrtx/test_cube_stacks.py::test_ovrtx_render_cube_stacks",
            "--",
            "--private-argument=fake-split-capture-secret",
        ]
    )

    assert exit_code == 0
    assert len(calls) == 1
    cmd, env = calls[0]
    # The worker runs unwrapped: in split mode each phase subprocess wraps
    # itself, so a second nsys around the whole session would conflict.
    assert cmd[:3] == runner._worker_command([])
    assert "--capture" not in cmd
    assert "--no-capture-cpu-sampling" not in cmd
    assert "--private-argument=fake-split-capture-secret" in cmd
    assert "running split Nsight Systems capture pass" in caplog.text
    assert "fake-split-capture-secret" not in caplog.text
    capture_dir = report_dir / "nsys" / "captures"
    assert env[capture.CAPTURE_NSYS_SPLIT_ENV] == "1"
    assert env[capture.CAPTURE_NSYS_SPLIT_DIR_ENV] == str(capture_dir.resolve())
    prefix = shlex.split(env[capture.CAPTURE_NSYS_SPLIT_PREFIX_ENV])
    assert prefix[:4] == [str(nsys), "profile", "-t", "cuda,vulkan-annotations,nvtx"]
    assert ("--cpuctxsw=process-tree" in prefix) == (not sampling_flags)
    assert ("--resolve-symbols=true" in prefix) == (not sampling_flags)
    assert ("--sample=none" in prefix) == bool(sampling_flags)
    assert "-o" not in prefix and "--" not in prefix
    # No single artifact in split mode: the publisher's captures scan is the
    # source of truth, and the empty result must be loud, not a silent fallback.
    assert capture.ARTIFACT_PATH_ENV not in env
    assert env[capture.OVRTX_CAPTURE_SETTINGS_ENV]
    assert "produced no .nsys-rep" in capsys.readouterr().err
    evidence_text = (capture_dir / "capture-evidence.json").read_text()
    evidence = json.loads(evidence_text)
    assert evidence["requested"]["cpu_sampling"] is (not sampling_flags)
    assert evidence["capture_state"] == "empty"
    assert "fake-split-capture-secret" not in evidence_text


def test_prepare_nsys_split_capture_rejects_gpu_metrics(tmp_path) -> None:
    nsys = tmp_path / "nsys"
    nsys.write_text("#!/bin/sh\n", encoding="utf-8")
    nsys.chmod(0o755)
    with pytest.raises(capture.CaptureSetupError, match="nsys-split"):
        capture.prepare_nsys_split_capture(
            worker_command=["python"],
            capture_dir=tmp_path / "captures",
            nsys=str(nsys),
            base_env={},
            gpu_metrics=True,
        )


def test_runner_split_capture_rejects_gpu_metrics_flag() -> None:
    with pytest.raises(SystemExit):
        runner._parse_args(
            ["--capture", "nsys-split", "--capture-gpu-metrics", "tests/x.py::t"]
        )


def test_build_nsys_prefix_matches_full_command(tmp_path) -> None:
    # build_nsys_command must stay prefix + ["-o", base, "--", worker]: the
    # split contract hands the prefix alone to tests, and a drifting flag set
    # would make split captures measure something else than whole-run ones.
    base = tmp_path / "out"
    prefix = capture.build_nsys_prefix(cpu_sampling=True, cuda_flush_interval_ms=5000)
    assert "--flush-on-cudaprofilerstop=true" in prefix
    assert "--discard-environment=true" in prefix
    full = capture.build_nsys_command(
        ["python"], base, cpu_sampling=True, cuda_flush_interval_ms=5000
    )
    assert full == [*prefix, "-o", str(base), "--", "python"]


@pytest.mark.parametrize("split", [False, True])
def test_sampled_linux_capture_adds_prepared_ovstage_symbol_directory(
    tmp_path,
    monkeypatch,
    capsys,
    split,
) -> None:
    monkeypatch.setattr(capture, "_ovstage_in_use", lambda _env: True)  # an OVStage run
    symbol_dir = tmp_path / "OVStage symbols"
    symbol_dir.mkdir()
    calls = []

    def prepare(env, *, nsys):
        calls.append((dict(env), nsys))
        return SimpleNamespace(
            search_path=symbol_dir,
            build_id="00112233445566778899aabbccddeeff10213243",
            source="cache",
        )

    monkeypatch.setattr(capture, "prepare_ovstage_symbols", prepare, raising=False)
    monkeypatch.setattr(capture.sys, "platform", "linux")
    kwargs = {
        "worker_command": ["python", "-m", "ovperf"],
        "capture_dir": tmp_path / "captures",
        "nsys": sys.executable,
        "base_env": {"PRESERVED": "yes", "OVPERF_SYMBOL_SERVER_URL": "https://symbols.example.test/store"},
        "cpu_sampling": True,
    }
    if split:
        prepared = capture.prepare_nsys_split_capture(**kwargs)
        command = shlex.split(prepared.env[capture.CAPTURE_NSYS_SPLIT_PREFIX_ENV])
    else:
        prepared = capture.prepare_nsys_capture(
            **kwargs,
            output_base=tmp_path / "captures" / "ovperf-nsys",
        )
        command = prepared.command

    assert calls == [(kwargs["base_env"], sys.executable)]
    assert f"--debug-symbols={symbol_dir}" in command
    assert prepared.env["PRESERVED"] == "yes"
    diagnostic = capsys.readouterr().err
    assert "OVStage symbols prepared" in diagnostic
    assert "00112233445566778899aabbccddeeff10213243" in diagnostic
    assert "cache" in diagnostic


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize(
    ("platform", "cpu_sampling"),
    [("win32", True), ("linux", False)],
)
def test_capture_skips_automatic_symbol_work_when_not_applicable(
    tmp_path,
    monkeypatch,
    split,
    platform,
    cpu_sampling,
) -> None:
    monkeypatch.setattr(capture.sys, "platform", platform)
    monkeypatch.setattr(
        capture,
        "prepare_ovstage_symbols",
        lambda *_args, **_kwargs: pytest.fail("symbol preparation must be skipped"),
    )
    kwargs = {
        "worker_command": ["python"],
        "capture_dir": tmp_path / "captures",
        "nsys": sys.executable,
        "base_env": {},
        "cpu_sampling": cpu_sampling,
    }
    if split:
        prepared = capture.prepare_nsys_split_capture(**kwargs)
        command = shlex.split(prepared.env[capture.CAPTURE_NSYS_SPLIT_PREFIX_ENV])
    else:
        prepared = capture.prepare_nsys_capture(
            **kwargs,
            output_base=tmp_path / "captures" / "ovperf-nsys",
        )
        command = prepared.command

    assert not any(argument.startswith("--debug-symbols=") for argument in command)


@pytest.mark.parametrize("split", [False, True])
def test_symbol_preparation_failure_warns_and_keeps_capture_usable(
    tmp_path,
    monkeypatch,
    capsys,
    split,
) -> None:
    monkeypatch.setattr(capture, "_ovstage_in_use", lambda _env: True)  # an OVStage run
    monkeypatch.setattr(capture.sys, "platform", "linux")
    monkeypatch.setattr(
        capture,
        "prepare_ovstage_symbols",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            capture.SymbolPreparationError(
                "libovstage.so build ID 001122: symbol service returned 404"
            )
        ),
    )
    kwargs = {
        "worker_command": ["python"],
        "capture_dir": tmp_path / "captures",
        "nsys": sys.executable,
        "base_env": {"PRESERVED": "yes"},
        "cpu_sampling": True,
    }
    if split:
        prepared = capture.prepare_nsys_split_capture(**kwargs)
        command = shlex.split(prepared.env[capture.CAPTURE_NSYS_SPLIT_PREFIX_ENV])
    else:
        prepared = capture.prepare_nsys_capture(
            **kwargs,
            output_base=tmp_path / "captures" / "ovperf-nsys",
        )
        command = prepared.command

    diagnostic = capsys.readouterr().err
    assert "libovstage.so build ID 001122" in diagnostic
    assert "404" in diagnostic
    assert "DbgFileSearchPath" in diagnostic
    assert not any(argument.startswith("--debug-symbols=") for argument in command)
    assert prepared.env["PRESERVED"] == "yes"


def test_operator_symbol_directive_remains_authoritative(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setattr(capture, "_ovstage_in_use", lambda _env: True)  # an OVStage run
    directive = 'Keep=true DbgFileSearchPath="/operator/symbols"'
    monkeypatch.setattr(capture.sys, "platform", "linux")
    monkeypatch.setattr(
        capture,
        "prepare_ovstage_symbols",
        lambda *_args, **_kwargs: SimpleNamespace(
            search_path=Path("/operator/symbols"),
            build_id="001122",
            source="operator",
        ),
    )

    prepared = capture.prepare_nsys_capture(
        worker_command=["python"],
        capture_dir=tmp_path / "captures",
        output_base=tmp_path / "captures" / "ovperf-nsys",
        nsys=sys.executable,
        base_env={
            "NSYS_CONFIG_DIRECTIVES": directive,
            "DEBUGINFOD_URLS": "https://debuginfod.example.test",
        },
    )

    assert prepared.env["NSYS_CONFIG_DIRECTIVES"] == directive
    assert prepared.env["DEBUGINFOD_URLS"] == "https://debuginfod.example.test"
    assert not any(
        argument.startswith("--debug-symbols=") for argument in prepared.command
    )
    diagnostic = capsys.readouterr().err
    assert "using operator-managed OVStage symbols" in diagnostic
    assert "OVStage symbols prepared" not in diagnostic


def test_symbol_preparation_precedes_privilege_wrapping_and_survives_sudo(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(capture, "_ovstage_in_use", lambda _env: True)  # an OVStage run
    events = []
    symbol_dir = tmp_path / "symbols"
    symbol_dir.mkdir()
    monkeypatch.setattr(capture.sys, "platform", "linux")

    def prepare(*_args, **_kwargs):
        events.append("symbols")
        return SimpleNamespace(
            search_path=symbol_dir,
            build_id="001122",
            source="cache",
        )

    def sudo():
        events.append("sudo")
        return "/usr/bin/sudo"

    monkeypatch.setattr(capture, "prepare_ovstage_symbols", prepare)
    monkeypatch.setattr(capture, "resolve_capture_sudo", sudo)

    prepared = capture.prepare_nsys_capture(
        worker_command=["python"],
        capture_dir=tmp_path / "captures",
        output_base=tmp_path / "captures" / "ovperf-nsys",
        nsys=sys.executable,
        base_env={capture.CAPTURE_CPU_SAMPLING_SUDO_ENV: "1"},
    )

    capture.remove_privileged_env_file(prepared.env_file)
    assert events == ["symbols", "sudo"]
    assert prepared.command[:2] == ["/usr/bin/sudo", "-n"]
    assert f"--debug-symbols={symbol_dir}" in prepared.command


def _prepared_capture_env(tmp_path, base_env: dict[str, str]) -> dict[str, str]:
    nsys = tmp_path / "nsys"
    nsys.write_text("#!/bin/sh\n", encoding="utf-8")
    nsys.chmod(0o755)
    return capture.prepare_nsys_capture(
        worker_command=["python"],
        capture_dir=tmp_path / "captures",
        output_base=tmp_path / "captures" / "ovperf-nsys",
        nsys=str(nsys),
        base_env=base_env,
    ).env


def test_nsys_capture_preserves_native_nvtx_metadata_overrides(tmp_path) -> None:
    env = _prepared_capture_env(
        tmp_path,
        {
            capture.OVRTX_CAPTURE_SETTINGS_ENV: "--/app/profilerNvtx/color=0xff010203",
            "OVSTAGE_PROFILER_CAPTURE_MASK": "255",
        },
    )

    assert env[capture.OVRTX_CAPTURE_SETTINGS_ENV] == "--/app/profilerNvtx/color=0xff010203"
    assert env["OVSTAGE_PROFILER_CAPTURE_MASK"] == "255"
    assert env["OVSTAGE_PROFILER_BACKEND"] == "nvtx"


def test_nsys_capture_asks_the_collector_to_plot_its_series(tmp_path) -> None:
    # The profiled worker's collector mirrors its sampled series (CPU, memory,
    # GPU) onto the Nsight timeline; a value already in the environment wins.
    assert _prepared_capture_env(tmp_path, {})[capture.COLLECTOR_NVTX_COUNTERS_ENV] == "1"
    env = _prepared_capture_env(tmp_path, {capture.COLLECTOR_NVTX_COUNTERS_ENV: "0"})
    assert env[capture.COLLECTOR_NVTX_COUNTERS_ENV] == "0"


def test_nsys_capture_drops_ovstage_capture_mask_without_a_backend(tmp_path) -> None:
    # Standalone OVStage refuses to start on a capture mask with no backend, so
    # clearing the backend must clear the mask with it rather than kill the run.
    env = _prepared_capture_env(tmp_path, {"OVSTAGE_PROFILER_BACKEND": ""})

    assert env["OVSTAGE_PROFILER_BACKEND"] == ""
    assert "OVSTAGE_PROFILER_CAPTURE_MASK" not in env


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("path", "nsys executable was not found on PATH"),
        ("missing_env", "$OVPERF_CAPTURE_NSYS does not exist"),
        ("nonexec_env", "$OVPERF_CAPTURE_NSYS is not executable"),
    ],
)
def test_runner_nsys_capture_validates_nsys_before_launch(
    mode,
    expected,
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    if mode == "path":
        empty_bin = tmp_path / "empty-bin"
        empty_bin.mkdir()
        monkeypatch.delenv(runner.CAPTURE_NSYS_ENV, raising=False)
        monkeypatch.setenv("PATH", str(empty_bin))
    elif mode == "missing_env":
        monkeypatch.setenv(runner.CAPTURE_NSYS_ENV, str(tmp_path / "missing-nsys"))
    else:
        nsys = tmp_path / "not-executable-nsys"
        nsys.write_text("#!/bin/sh\n", encoding="utf-8")
        nsys.chmod(0o644)
        monkeypatch.setenv(runner.CAPTURE_NSYS_ENV, str(nsys))

    with pytest.raises(SystemExit) as exc_info:
        runner._parse_args(["--capture", "nsys"])

    assert exc_info.value.code == 2
    error = capsys.readouterr().err
    assert expected in error
    assert "Install Nsight Systems or set $OVPERF_CAPTURE_NSYS" in error


def test_runner_nsys_capture_skips_when_benchmark_pass_ran_no_tests(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setenv(capture.COORDINATED_RUN_ENV, "worker-1")
    # The remote backend runs the capture phase after the benchmark pass with
    # the same --report-dir. A session whose only tests skipped has nothing to
    # profile, so the capture pass exits cleanly without launching nsys.
    perf_dir = _make_default_perf_dir(tmp_path)
    (perf_dir / "ovlibs" / "ovrtx").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    nsys = tmp_path / "nsys"
    nsys.write_text("#!/bin/sh\n", encoding="utf-8")
    nsys.chmod(0o755)
    monkeypatch.setenv(runner.CAPTURE_NSYS_ENV, str(nsys))
    report_dir = tmp_path / "results"
    report_dir.mkdir()
    (report_dir / "ovperf-report.json").write_text(
        json.dumps(
            {
                "summary": {"total": 1, "passed": 0, "failed": 0, "skipped": 1},
                "tests": [{"nodeid": "t::a", "outcome": "skipped"}],
            }
        ),
        encoding="utf-8",
    )

    class FakeSubprocess:
        @staticmethod
        def run(*args, **kwargs):
            pytest.fail("capture worker must not launch when nothing ran")

    monkeypatch.setattr(runner, "subprocess", FakeSubprocess)

    exit_code = runner.run(
        [
            "--no-gpu",
            "--report-dir",
            str(report_dir),
            "--capture",
            "nsys",
            "tests/perf/ovlibs/ovrtx/test_cube_stacks.py",
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "capture skipped" in out


def test_standalone_capture_runs_beside_an_unrelated_skipped_report(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    # Without a coordinating backend, a report already in --report-dir may come
    # from any earlier run (the default folder is shared), so it must neither
    # skip the requested capture nor receive its metrics.
    monkeypatch.delenv(capture.COORDINATED_RUN_ENV, raising=False)
    perf_dir = _make_default_perf_dir(tmp_path)
    (perf_dir / "ovlibs" / "ovrtx").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    nsys = tmp_path / "nsys"
    nsys.write_text("#!/bin/sh\n", encoding="utf-8")
    nsys.chmod(0o755)
    monkeypatch.setenv(runner.CAPTURE_NSYS_ENV, str(nsys))
    report_dir = tmp_path / "results"
    report_dir.mkdir()
    old_report = report_dir / "ovperf-report.json"
    old_report.write_text(
        json.dumps({"tests": [{"nodeid": "earlier/test_old.py::test_old", "outcome": "skipped"}]}),
        encoding="utf-8",
    )
    old_bytes = old_report.read_bytes()
    launched: list[list[str]] = []

    class FakeSubprocess:
        @staticmethod
        def run(cmd, **kwargs):
            launched.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(runner, "subprocess", FakeSubprocess)

    exit_code = runner.run(
        [
            "--no-gpu",
            "--report-dir",
            str(report_dir),
            "--capture",
            "nsys",
            "--no-capture-cpu-sampling",
            "tests/perf/ovlibs/ovrtx/test_cube_stacks.py",
        ]
    )

    assert exit_code == 0
    assert "capture skipped" not in capsys.readouterr().out
    assert launched and launched[0][0] == str(nsys)
    assert old_report.read_bytes() == old_bytes


def test_standalone_capture_keeps_metrics_in_its_own_report(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(capture.COORDINATED_RUN_ENV, raising=False)
    report_dir = tmp_path / "results"
    (report_dir / "nsys").mkdir(parents=True)
    (report_dir / "ovperf-report.json").write_text("{}", encoding="utf-8")
    capture_report = report_dir / "nsys" / "ovperf-report.json"
    capture_report.write_text("{}", encoding="utf-8")

    assert runner._nsys_metric_targets(capture_report) == [capture_report]


def test_capture_benchmark_ran_tests_gate(tmp_path) -> None:
    report_path = tmp_path / "ovperf-report.json"

    def write(tests) -> None:
        report_path.write_text(json.dumps({"tests": tests}), encoding="utf-8")

    # No report / unreadable report: keep the explicit-capture contract.
    assert runner._capture_benchmark_ran_tests(tmp_path) is True
    report_path.write_text("{not json", encoding="utf-8")
    assert runner._capture_benchmark_ran_tests(tmp_path) is True
    # A pass or a failure means work happened — capture proceeds.
    write([{"outcome": "passed"}])
    assert runner._capture_benchmark_ran_tests(tmp_path) is True
    write([{"outcome": "failed"}, {"outcome": "skipped"}])
    assert runner._capture_benchmark_ran_tests(tmp_path) is True
    # Only skips (or nothing collected): nothing to profile.
    write([{"outcome": "skipped"}, {"outcome": "skipped"}])
    assert runner._capture_benchmark_ran_tests(tmp_path) is False
    write([])
    assert runner._capture_benchmark_ran_tests(tmp_path) is False


def test_nsys_capture_command_includes_gpu_metrics_when_requested(tmp_path) -> None:
    base = tmp_path / "ovperf-nsys"
    default = capture.build_nsys_command(["python"], base)
    metrics = capture.build_nsys_command(["python"], base, gpu_metrics=True)

    assert "--gpu-metrics-devices=all" not in default
    assert "--gpu-metrics-devices=all" in metrics
    # nsys option, not a workload argument
    assert metrics.index("--gpu-metrics-devices=all") < metrics.index("--")


def test_nsys_capture_records_cuda_memory_usage(tmp_path) -> None:
    base = tmp_path / "ovperf-nsys"
    default = capture.build_nsys_command(["python"], base)
    off = capture.build_nsys_command(["python"], base, cuda_memory_usage=False)

    # On by default: pinned-host allocations are invisible to nvidia-smi (not VRAM)
    # and to the CUDA-device totals, so this capture is the only place they appear.
    assert "--cuda-memory-usage=true" in default
    assert "--cuda-memory-usage=true" not in off
    # nsys option, not a workload argument
    assert default.index("--cuda-memory-usage=true") < default.index("--")


def test_nsys_capture_waits_only_for_primary_process(tmp_path) -> None:
    cmd = capture.build_nsys_command(["python"], tmp_path / "ovperf-nsys")

    assert "--wait=primary" in cmd
    assert cmd.index("--wait=primary") < cmd.index("--")


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_nsys_capture_samples_by_default_with_platform_unwinding(tmp_path, monkeypatch, platform) -> None:
    monkeypatch.setattr(capture, "sys", SimpleNamespace(platform=platform))
    base = tmp_path / "ovperf-nsys"
    default = capture.build_nsys_command(["python"], base)
    disabled = capture.build_nsys_command(["python"], base, cpu_sampling=False)

    assert default[default.index("-s") + 1] == "process-tree"
    assert "--cpuctxsw=process-tree" in default
    assert "--resolve-symbols=true" in default
    assert "--python-sampling=true" in default
    assert not any(option.startswith('--python-sampling') for option in disabled)
    assert ("dwarf" in default) == (platform == "linux")
    assert "--sample=none" not in default
    assert "--sample=none" in disabled and "--cpuctxsw=none" in disabled
    assert "-s" not in disabled and "-b" not in disabled


def test_nsys_capture_light_flushes_periodically(tmp_path) -> None:
    base = tmp_path / "ovperf-nsys"
    light = capture.build_nsys_command(["python"], base, cuda_flush_interval_ms=5000)
    # periodic flush so a late kill on a long render doesn't lose everything
    assert "--cuda-flush-interval=5000" in light
    assert light.index("--cuda-flush-interval=5000") < light.index("--")


def test_failed_python_capture_has_actionable_diagnostic(tmp_path):
    capture.write_capture_evidence(tmp_path, capture.build_nsys_prefix(), 1)
    evidence = json.loads((tmp_path / "capture-evidence.json").read_text())
    assert evidence['observed']['python_samples'] == 'unknown'
    assert '--python-sampling' in evidence['diagnostics'][0]
    assert '--no-capture-cpu-sampling' in evidence['diagnostics'][0]


@pytest.mark.parametrize('split', [False, True])
def test_older_nsys_keeps_native_capture_when_python_option_is_absent(tmp_path, split, monkeypatch, nsys_python_support):
    monkeypatch.setattr(capture, "_nsys_supports_python_sampling", nsys_python_support)
    executable = tmp_path/'old-nsys'
    executable.write_text('#!'+sys.executable+'\nimport sys\nassert sys.argv[1:] == ["profile", "--help"]\nprint("--sample --trace")\n')
    executable.chmod(0o755)
    prepare = capture.prepare_nsys_split_capture if split else capture.prepare_nsys_capture
    prepared = prepare(worker_command=['python'], capture_dir=tmp_path, nsys=str(executable),
                       base_env={}, **({} if split else {'output_base': tmp_path/'capture'}))
    command = shlex.split(prepared.env[capture.CAPTURE_NSYS_SPLIT_PREFIX_ENV]) if split else prepared.command
    assert '--cpuctxsw=process-tree' in command
    assert not any(option.startswith('--python-sampling') for option in command)
    (tmp_path/'capture.nsys-rep').write_bytes(b'native capture')
    capture.write_capture_evidence(tmp_path, command, 0)
    evidence = json.loads((tmp_path/'capture-evidence.json').read_text())
    assert evidence['requested']['python_sampling'] is True
    assert 'native' in evidence['diagnostics'][0]


def test_python_capability_probe_is_cached_and_opt_out_does_not_probe(monkeypatch, nsys_python_support):
    calls = []
    def help_result(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout='--python-sampling', stderr='')
    monkeypatch.setattr(capture, '_nsys_supports_python_sampling', nsys_python_support)
    monkeypatch.setattr(capture.subprocess, 'run', help_result)
    nsys_python_support.cache_clear()
    assert '--python-sampling=true' in capture.build_nsys_prefix(nsys='tested-nsys')
    assert '--python-sampling=true' in capture.build_nsys_prefix(nsys='tested-nsys')
    capture.build_nsys_prefix(nsys='unprobed-nsys', cpu_sampling=False)
    assert calls == [['tested-nsys', 'profile', '--help']]


def test_capture_light_enabled_reads_env() -> None:
    assert capture._capture_light_enabled({"OVPERF_CAPTURE_LIGHT": "1"})
    assert capture._capture_light_enabled({"OVPERF_CAPTURE_LIGHT": "true"})
    assert not capture._capture_light_enabled({"OVPERF_CAPTURE_LIGHT": "0"})
    assert not capture._capture_light_enabled({})


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("env, flag, enabled", [
    ({}, None, True),
    ({capture.CAPTURE_LIGHT_ENV: "1"}, None, True),
    ({capture.CAPTURE_CPU_SAMPLING_ENV: "0"}, None, False),
    ({capture.CAPTURE_CPU_SAMPLING_ENV: "false"}, None, False),
    ({capture.CAPTURE_CPU_SAMPLING_ENV: "1"}, None, True),
    ({capture.CAPTURE_CPU_SAMPLING_ENV: "0"}, True, True),
    ({capture.CAPTURE_CPU_SAMPLING_ENV: "1"}, False, False),
])
def test_capture_cpu_sampling_default_and_override_precedence(tmp_path, split, env, flag, enabled) -> None:
    worker = ["python", "-m", "ovperf"]
    prepare = capture.prepare_nsys_split_capture if split else capture.prepare_nsys_capture
    prepared = prepare(
        worker_command=worker, capture_dir=tmp_path, nsys=sys.executable,
        base_env=env, cpu_sampling=flag,
        **({} if split else {"output_base": tmp_path / "capture"}),
    )
    command = shlex.split(prepared.env[capture.CAPTURE_NSYS_SPLIT_PREFIX_ENV]) if split else prepared.command
    assert ("--cpuctxsw=process-tree" in command) is enabled
    assert ("--python-sampling=true" in command) is enabled
    assert ("--sample=none" in command) is not enabled


@pytest.mark.parametrize(
    "policy, sampling_env, cpu_sampling, privileged",
    [
        (None, None, None, False),
        ("0", None, None, False),
        ("false", None, True, False),
        ("1", "0", None, False),
        ("1", None, None, True),
        ("YES", None, True, True),
        (" on ", None, True, True),
        ("1", None, False, False),
    ],
)
def test_capture_cpu_sampling_sudo_env_only_elevates_enabled_sampling(
    tmp_path, monkeypatch, policy, sampling_env, cpu_sampling, privileged
) -> None:
    monkeypatch.setattr(capture, "resolve_capture_sudo", lambda: "/usr/bin/sudo")
    env = {} if policy is None else {capture.CAPTURE_CPU_SAMPLING_SUDO_ENV: policy}
    if sampling_env is not None:
        env[capture.CAPTURE_CPU_SAMPLING_ENV] = sampling_env

    prepared = capture.prepare_nsys_capture(
        worker_command=["python", "-m", "ovperf"],
        capture_dir=tmp_path,
        output_base=tmp_path / "capture",
        nsys=sys.executable,
        base_env=env,
        cpu_sampling=cpu_sampling,
    )

    try:
        assert prepared.privileged is privileged
        assert (prepared.command[:2] == ["/usr/bin/sudo", "-n"]) is privileged
        assert (prepared.env_file is not None) is privileged
    finally:
        capture.remove_privileged_env_file(prepared.env_file)


@pytest.mark.parametrize("cpu_sampling", [True, False])
def test_capture_gpu_metrics_privilege_is_independent_of_cpu_sampling(
    tmp_path, monkeypatch, cpu_sampling
) -> None:
    monkeypatch.setattr(capture, "resolve_capture_sudo", lambda: "/usr/bin/sudo")

    prepared = capture.prepare_nsys_capture(
        worker_command=["python", "-m", "ovperf"],
        capture_dir=tmp_path,
        output_base=tmp_path / "capture",
        nsys=sys.executable,
        base_env={capture.CAPTURE_CPU_SAMPLING_SUDO_ENV: "0"},
        gpu_metrics=True,
        cpu_sampling=cpu_sampling,
    )

    capture.remove_privileged_env_file(prepared.env_file)
    assert prepared.privileged is True
    assert "--gpu-metrics-devices=all" in prepared.command
    assert ("--sample=none" in prepared.command) is not cpu_sampling


def test_capture_cpu_sampling_sudo_policy_is_linux_only(tmp_path, monkeypatch) -> None:
    nsys = sys.executable
    monkeypatch.setattr(capture, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(
        capture,
        "resolve_capture_sudo",
        lambda: pytest.fail("sampling policy must not invoke sudo off Linux"),
    )

    prepared = capture.prepare_nsys_capture(
        worker_command=["python", "-m", "ovperf"],
        capture_dir=tmp_path,
        output_base=tmp_path / "capture",
        nsys=nsys,
        base_env={capture.CAPTURE_CPU_SAMPLING_SUDO_ENV: "1"},
    )

    assert prepared.privileged is False


def test_split_capture_does_not_inherit_sampling_sudo_policy(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        capture,
        "resolve_capture_sudo",
        lambda: pytest.fail("split capture must remain unprivileged"),
    )

    prepared = capture.prepare_nsys_split_capture(
        worker_command=["python", "-m", "ovperf"],
        capture_dir=tmp_path,
        nsys=sys.executable,
        base_env={capture.CAPTURE_CPU_SAMPLING_SUDO_ENV: "1"},
    )

    assert prepared.command == ["python", "-m", "ovperf"]


@pytest.mark.parametrize("flag, enabled", [("--capture-cpu-sampling", True), ("--no-capture-cpu-sampling", False)])
def test_capture_cpu_sampling_cli_is_not_forwarded_to_pytest(monkeypatch, flag, enabled) -> None:
    monkeypatch.setattr(runner, "resolve_capture_nsys", lambda _: sys.executable)
    argv = ["--capture", "nsys", flag, "tests/perf", "--", "-k", "x"]
    args, _ = runner._parse_args(argv)
    assert args.capture_cpu_sampling is enabled
    # The flag is the runner's, not the worker's: stripped from the pytest argv.
    stripped = runner._strip_capture_args(argv)
    assert stripped == ["tests/perf", "--", "-k", "x"]


def test_privileged_capture_keeps_environment_off_the_command_line(tmp_path, monkeypatch) -> None:
    secret = "synthetic-privileged-capture-secret"
    monkeypatch.setattr(capture, "resolve_capture_sudo", lambda: "/usr/bin/sudo")
    prepared = capture.prepare_nsys_capture(
        worker_command=["python", "-m", "ovperf"],
        capture_dir=tmp_path,
        output_base=tmp_path / "capture",
        nsys=sys.executable,
        base_env={"AWS_SECRET_ACCESS_KEY": secret, "PATH": "/opt/bin"},
        gpu_metrics=True,
    )
    try:
        assert prepared.privileged is True
        assert prepared.command[:2] == ["/usr/bin/sudo", "-n"]
        # Every local user can read command lines in the process list.
        assert all(secret not in part for part in prepared.command)
        assert prepared.env_file is not None
        if os.name == "posix":
            assert stat.S_IMODE(prepared.env_file.stat().st_mode) == 0o600
            assert stat.S_IMODE(prepared.env_file.parent.stat().st_mode) == 0o700
        environment = json.loads(prepared.env_file.read_text(encoding="utf-8"))
        assert environment["AWS_SECRET_ACCESS_KEY"] == secret
        assert environment["PATH"] == "/opt/bin"
        assert environment[capture.ARTIFACT_NAME_ENV] == "nsys-report"
    finally:
        capture.remove_privileged_env_file(prepared.env_file)
    assert not prepared.env_file.parent.exists()


@pytest.mark.skipif(os.name != "posix", reason="uses a shell-script stand-in for sudo")
def test_privileged_capture_command_hands_environment_to_the_command(tmp_path) -> None:
    # A stand-in for sudo: drop "-n" and run the rest as the same user.
    sudo = tmp_path / "sudo"
    sudo.write_text('#!/bin/sh\nshift\nexec "$@"\n', encoding="utf-8")
    sudo.chmod(0o755)
    env_file = capture.write_privileged_env_file(
        {"SYNTHETIC_TOKEN": "value-from-file", "PATH": os.environ.get("PATH", "")}
    )
    command = capture.privileged_capture_command(
        str(sudo),
        env_file,
        [sys.executable, "-c", "import os; print(os.environ['SYNTHETIC_TOKEN'])"],
    )
    assert all("value-from-file" not in part for part in command)

    completed = subprocess.run(
        command, capture_output=True, text=True, check=True, env={"PATH": "/usr/bin:/bin"}
    )

    assert completed.stdout.strip() == "value-from-file"
    assert not env_file.exists()
    capture.remove_privileged_env_file(env_file)
    assert not env_file.parent.exists()


def test_privileged_capture_command_rejects_an_environment_mapping() -> None:
    with pytest.raises(TypeError, match="write_privileged_env_file"):
        capture.privileged_capture_command("/usr/bin/sudo", {"PATH": "/opt/bin"}, ["/opt/nsys"])


def test_resolve_capture_sudo_requires_passwordless_sudo(monkeypatch) -> None:
    monkeypatch.setattr(capture.shutil, "which", lambda name: None)
    with pytest.raises(capture.CaptureSetupError, match="no sudo executable"):
        capture.resolve_capture_sudo()

    monkeypatch.setattr(capture.shutil, "which", lambda name: "/usr/bin/sudo")

    def fail_sudo_check(cmd, **kwargs):
        assert cmd == ["/usr/bin/sudo", "-n", "true"]
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="a password is required")

    monkeypatch.setattr(capture.subprocess, "run", fail_sudo_check)
    with pytest.raises(capture.CaptureSetupError, match="passwordless sudo"):
        capture.resolve_capture_sudo()


def test_runner_gpu_metrics_flag_requires_capture() -> None:
    with pytest.raises(SystemExit):
        runner._parse_args(["--capture-gpu-metrics"])


def test_strip_capture_args_removes_gpu_metrics_flag() -> None:
    stripped = runner._strip_capture_args(
        ["--capture", "nsys", "--capture-gpu-metrics", "tests/perf"]
    )
    assert stripped == ["tests/perf"]


@pytest.mark.skipif(os.name != "posix", reason="sudo and POSIX ownership")
@pytest.mark.parametrize(
    "capture_result, expected_exit_code",
    [(0, 0), (17, 17), (OSError("launch failed"), 2)],
)
def test_runner_gpu_metrics_capture_runs_privileged_and_restores_ownership(
    tmp_path,
    monkeypatch,
    caplog,
    capture_result,
    expected_exit_code,
) -> None:
    from ovperf.capture import PreparedNsysCapture

    caplog.set_level("INFO", logger="ovperf.runner")
    perf_dir = _make_default_perf_dir(tmp_path)
    (perf_dir / "ovlibs" / "ovrtx").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    nsys = tmp_path / "nsys"
    nsys.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    nsys.chmod(0o755)
    monkeypatch.setenv(runner.CAPTURE_NSYS_ENV, str(nsys))
    monkeypatch.setattr(runner, "resolve_capture_sudo", lambda: "/usr/bin/sudo")

    artifact = tmp_path / "results" / "nsys" / "captures" / "ovperf-nsys.nsys-rep"
    env_file = capture.write_privileged_env_file({"AWS_SECRET_ACCESS_KEY": "fake-privileged-capture-secret"})
    prepared = PreparedNsysCapture(
        command=capture.privileged_capture_command("/usr/bin/sudo", env_file, [str(nsys)]),
        env={},
        artifact_path=artifact,
        privileged=True,
        env_file=env_file,
    )
    unrelated = tmp_path / "results" / "someone-elses-result.json"
    unrelated.parent.mkdir(parents=True, exist_ok=True)
    unrelated.write_text("{}", encoding="utf-8")
    seen = {}

    def fake_prepare(**kwargs):
        seen["gpu_metrics"] = kwargs.get("gpu_metrics")
        return prepared

    monkeypatch.setattr(runner, "prepare_nsys_capture", fake_prepare)

    calls: list[list[str]] = []

    class FakeSubprocess:
        @staticmethod
        def run(cmd, **kwargs):
            calls.append(list(cmd))
            if len(calls) == 1:
                # The "privileged" run writes one file into the capture folder.
                (tmp_path / "results" / "nsys" / "ovperf-report.json").write_text("{}", encoding="utf-8")
            if len(calls) == 1 and isinstance(capture_result, OSError):
                raise capture_result
            return subprocess.CompletedProcess(cmd, capture_result if len(calls) == 1 else 0)

    monkeypatch.setattr(runner, "subprocess", FakeSubprocess)
    # Files the test creates belong to the test user; let that user stand in
    # for root so new files look like the privileged run's.
    monkeypatch.setattr(runner, "PRIVILEGED_RUN_UID", os.stat(tmp_path).st_uid)

    exit_code = runner.run(
        [
            "--no-gpu",
            "--report-dir",
            str(tmp_path / "results"),
            "--capture",
            "nsys",
            "--capture-gpu-metrics",
            "tests/perf/ovlibs/ovrtx/test_cube_stacks.py",
        ]
    )

    assert exit_code == expected_exit_code
    assert seen["gpu_metrics"] is True
    # The privileged capture ran, then ownership of the report dir was handed
    # back to the invoking user.
    assert calls[0] == prepared.command
    assert "running Nsight Systems capture" in caplog.text
    assert "fake-privileged-capture-secret" not in caplog.text
    assert not env_file.exists()
    # Ownership goes back only for what the privileged run created: never the
    # report folder as a whole, nor files that were already there.
    chowned = [path for call in calls[1:] for path in call[call.index("--") + 1:]]
    assert all(call[:3] == ["sudo", "-n", "chown"] for call in calls[1:])
    assert str(tmp_path / "results" / "nsys" / "ovperf-report.json") in chowned
    # (With the test user standing in for root, the runner's own evidence
    # rewrite also looks like the privileged run's.)
    assert all(path.startswith(str(tmp_path / "results" / "nsys" / "")) for path in chowned)
    assert str(tmp_path / "results") not in chowned
    assert str(unrelated) not in chowned


@pytest.mark.skipif(os.name != "posix", reason="sudo and POSIX ownership")
def test_restore_ownership_warns_when_chown_cannot_start(tmp_path, monkeypatch, capsys) -> None:
    def fail(*args, **kwargs):
        raise OSError("sudo disappeared")

    monkeypatch.setattr(runner.subprocess, "run", fail)
    monkeypatch.setattr(runner, "PRIVILEGED_RUN_UID", os.stat(tmp_path).st_uid)
    (tmp_path / "new.json").write_text("{}", encoding="utf-8")

    runner._restore_ownership_after_privileged_capture([tmp_path], {(os.stat(tmp_path).st_dev, os.stat(tmp_path).st_ino)})

    error = capsys.readouterr().err
    assert "could not restore ownership" in error
    assert "sudo disappeared" in error


@pytest.mark.skipif(os.name != "posix", reason="sudo, POSIX ownership and links")
def test_restore_ownership_changes_only_entries_the_capture_created(tmp_path, monkeypatch) -> None:
    report = tmp_path / "shared-results" / "nsys"
    history = tmp_path / "history" / "nsys"
    (report / "captures").mkdir(parents=True)
    earlier = report / "earlier-run.json"
    earlier.write_text("{}", encoding="utf-8")
    other_user = tmp_path / "shared-results" / "other-user.json"
    other_user.write_text("{}", encoding="utf-8")
    roots = runner._privileged_output_roots(report, history, report)
    monkeypatch.setattr(runner, "PRIVILEGED_RUN_UID", os.stat(tmp_path).st_uid)
    existing = runner._entry_identities(roots)
    # What the privileged run writes: a new artifacts tree, a capture file, a
    # history copy in a new folder, and a link that must not be followed.
    (report / "artifacts" / "test_a").mkdir(parents=True)
    (report / "artifacts" / "test_a" / "collector-summary.json").write_text("{}", encoding="utf-8")
    (report / "captures" / "ovperf-nsys.nsys-rep").write_bytes(b"capture")
    history.mkdir(parents=True)
    (history / "copy.json").write_text("{}", encoding="utf-8")
    (report / "link").symlink_to(other_user)
    calls: list[list[str]] = []

    def record(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(runner.subprocess, "run", record)

    runner._restore_ownership_after_privileged_capture(roots, existing)

    recursive = {path for call in calls if "-R" in call for path in call[call.index("--") + 1:]}
    single = {path for call in calls if "-R" not in call for path in call[call.index("--") + 1:]}
    assert all(call[:3] == ["sudo", "-n", "chown"] and "-h" in call for call in calls)
    assert recursive == {str(report / "artifacts"), str(history)}
    assert single == {str(report / "captures" / "ovperf-nsys.nsys-rep"), str(report / "link")}
    assert len(roots) == 2


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership")
def test_privileged_capture_selects_directory_with_reused_non_root_inode(tmp_path, monkeypatch) -> None:
    output = tmp_path / "artifacts"
    output.touch()
    original = output.lstat()
    privileged_uid = os.getuid()
    real_lstat = os.lstat

    def lstat(path, *args, **kwargs):
        info = real_lstat(path, *args, **kwargs)
        if os.fspath(path) != str(output):
            return info
        return SimpleNamespace(
            st_mode=info.st_mode,
            st_dev=original.st_dev,
            st_ino=original.st_ino,
            st_uid=privileged_uid if stat.S_ISDIR(info.st_mode) else privileged_uid + 1,
        )

    monkeypatch.setattr(runner, "PRIVILEGED_RUN_UID", privileged_uid)
    monkeypatch.setattr(runner.os, "lstat", lstat)
    existing = runner._entry_identities([tmp_path])

    output.unlink()
    output.mkdir()

    assert runner._created_by_privileged_run([tmp_path], existing) == ([str(output)], [])


@pytest.mark.skipif(os.name != "posix", reason="sudo and POSIX ownership")
def test_restore_ownership_leaves_new_files_of_other_users_alone(tmp_path, monkeypatch) -> None:
    # Another user may write into a shared capture folder while the capture
    # runs; only what the privileged run created (owned by root) goes back.
    report = tmp_path / "shared-results" / "nsys"
    report.mkdir(parents=True)
    roots = runner._privileged_output_roots(report)
    existing = runner._entry_identities(roots)
    by_root = report / "capture.json"
    by_root.write_text("{}", encoding="utf-8")
    by_other_user = report / "other-user.json"
    by_other_user.write_text("{}", encoding="utf-8")
    owners = {str(by_root): 0, str(by_other_user): os.getuid() + 4242}
    real_lstat = os.lstat

    def lstat(path, *args, **kwargs):
        info = real_lstat(path, *args, **kwargs)
        if os.fspath(path) not in owners:
            return info
        return SimpleNamespace(st_mode=info.st_mode, st_dev=info.st_dev, st_ino=info.st_ino,
                               st_uid=owners[os.fspath(path)])

    calls: list[list[str]] = []

    def record(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(runner.subprocess, "run", record)
    monkeypatch.setattr(runner.os, "lstat", lstat)

    runner._restore_ownership_after_privileged_capture(roots, existing)

    assert {path for call in calls for path in call[call.index("--") + 1:]} == {str(by_root)}


class _StoringDownloadClient:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def download_file(self, key, path, location=None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.body)


@pytest.mark.skipif(os.name != "posix", reason="sudo and POSIX ownership")
def test_privileged_capture_worker_uses_the_callers_asset_cache(tmp_path, monkeypatch) -> None:
    # The worker runs as root with the caller's HOME and XDG_CACHE_HOME: it must
    # take the caller's cache as given instead of refusing it for not being root's.
    import ovperf.assets as assets

    env = {"XDG_CACHE_HOME": str(tmp_path / "xdg"), "AWS_ACCESS_KEY_ID": "key", "AWS_SECRET_ACCESS_KEY": "secret"}
    download = assets.PerfAssetDownload(source_uri="s3://perf-bucket/assets/gb300.usd")
    cached = assets.download_perf_asset(download, env=env, client=_StoringDownloadClient(b"usd"))
    monkeypatch.setattr(capture, "resolve_capture_sudo", lambda: "/usr/bin/sudo")

    prepared = capture.prepare_nsys_capture(
        worker_command=["python"], capture_dir=tmp_path / "captures",
        output_base=tmp_path / "captures" / "ovperf-nsys", nsys=sys.executable,
        base_env=env, gpu_metrics=True, cpu_sampling=False,
    )
    worker_env = json.loads(prepared.env_file.read_text(encoding="utf-8"))
    capture.remove_privileged_env_file(prepared.env_file)
    monkeypatch.setattr(assets.os, "getuid", lambda: 0)

    hit = assets.download_perf_asset(download, env=worker_env, client=_StoringDownloadClient(b"other"))

    assert worker_env[assets.ASSET_CACHE_DIR_ENV] == str(tmp_path / "xdg" / "ovperf" / "assets")
    assert hit.cache_hit is True and hit.path == cached.path
    assert hit.path.read_bytes() == b"usd"


@pytest.mark.skipif(os.name != "posix", reason="sudo, POSIX ownership and links")
def test_privileged_capture_hands_back_what_it_adds_to_a_linked_asset_cache(tmp_path, monkeypatch) -> None:
    # A configured cache folder may be a link (to another disk); the worker
    # writes into the real folder, so that is the folder handed back.
    perf_dir = _make_default_perf_dir(tmp_path)
    (perf_dir / "ovlibs" / "ovrtx").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    nsys = tmp_path / "nsys"
    nsys.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    nsys.chmod(0o755)
    real_cache = tmp_path / "other-disk" / "assets"
    real_cache.mkdir(parents=True)
    linked_cache = tmp_path / "asset-cache"
    linked_cache.symlink_to(real_cache)
    monkeypatch.setenv(runner.CAPTURE_NSYS_ENV, str(nsys))
    monkeypatch.setenv("OVPERF_ASSET_CACHE_DIR", str(linked_cache))
    monkeypatch.setattr(runner, "resolve_capture_sudo", lambda: "/usr/bin/sudo")
    monkeypatch.setattr(capture, "resolve_capture_sudo", lambda: "/usr/bin/sudo")
    monkeypatch.setattr(runner, "PRIVILEGED_RUN_UID", os.stat(tmp_path).st_uid, raising=False)
    calls: list[list[str]] = []

    class FakeSubprocess:
        @staticmethod
        def run(cmd, **kwargs):
            calls.append(list(cmd))
            if len(calls) == 1:
                # The worker, as root, downloads an asset into the cache it was given.
                cache = Path(kwargs["env"]["OVPERF_ASSET_CACHE_DIR"])
                (cache / "s3" / "perf-bucket").mkdir(parents=True, exist_ok=True)
                (cache / "s3" / "perf-bucket" / "gb300.usd").write_bytes(b"usd")
            return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(runner, "subprocess", FakeSubprocess)

    exit_code = runner.run([
        "--no-gpu", "--report-dir", str(tmp_path / "results"), "--capture", "nsys",
        "--capture-gpu-metrics", "--no-capture-cpu-sampling",
        "tests/perf/ovlibs/ovrtx/test_cube_stacks.py",
    ])

    assert exit_code == 0
    recursive = {path for call in calls[1:] if "-R" in call for path in call[call.index("--") + 1:]}
    assert str(real_cache / "s3") in recursive


@pytest.mark.skipif(os.name != "posix", reason="sudo and POSIX ownership")
def test_privileged_capture_hands_back_what_it_adds_to_the_asset_cache(tmp_path, monkeypatch) -> None:
    perf_dir = _make_default_perf_dir(tmp_path)
    (perf_dir / "ovlibs" / "ovrtx").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    nsys = tmp_path / "nsys"
    nsys.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    nsys.chmod(0o755)
    monkeypatch.setenv(runner.CAPTURE_NSYS_ENV, str(nsys))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("OVPERF_ASSET_CACHE_DIR", raising=False)
    monkeypatch.setattr(runner, "resolve_capture_sudo", lambda: "/usr/bin/sudo")
    monkeypatch.setattr(capture, "resolve_capture_sudo", lambda: "/usr/bin/sudo")
    # The test user stands in for root (raising=False: only the hand-back reads it).
    monkeypatch.setattr(runner, "PRIVILEGED_RUN_UID", os.stat(tmp_path).st_uid, raising=False)
    default_cache = tmp_path / "xdg" / "ovperf" / "assets"
    calls: list[list[str]] = []

    class FakeSubprocess:
        @staticmethod
        def run(cmd, **kwargs):
            calls.append(list(cmd))
            if len(calls) == 1:
                # The worker, as root, downloads an asset into the cache it was given.
                cache = Path(kwargs["env"].get("OVPERF_ASSET_CACHE_DIR") or default_cache)
                (cache / "s3" / "perf-bucket").mkdir(parents=True, exist_ok=True)
                (cache / "s3" / "perf-bucket" / "gb300.usd").write_bytes(b"usd")
            return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(runner, "subprocess", FakeSubprocess)

    exit_code = runner.run([
        "--no-gpu", "--report-dir", str(tmp_path / "results"), "--capture", "nsys",
        "--capture-gpu-metrics", "--no-capture-cpu-sampling",
        "tests/perf/ovlibs/ovrtx/test_cube_stacks.py",
    ])

    assert exit_code == 0
    recursive = {path for call in calls[1:] if "-R" in call for path in call[call.index("--") + 1:]}
    assert str(default_cache / "s3") in recursive


@pytest.mark.parametrize(
    "collect_only_option",
    ["--collect-only", "--collectonly", "--co"],
)
def test_runner_rejects_collect_only_after_separator(
    collect_only_option,
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setattr(
        runner.pytest,
        "main",
        lambda _pytest_args, _plugins: pytest.fail("pytest should not start"),
    )

    with pytest.raises(SystemExit) as exc_info:
        runner.run(["--", collect_only_option])

    assert exc_info.value.code == 2
    assert (
        "ovperf does not support pytest collection-only mode"
        in capsys.readouterr().err
    )


def test_runner_rejects_direct_pytest_options_before_separator() -> None:
    with pytest.raises(SystemExit) as exc_info:
        runner._parse_args(["--collect-only"])

    assert exc_info.value.code == 2


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--measured-workspace-source", "/data/measured-workspace"),
        ("--measured-branch", "main"),
    ],
)
def test_runner_rejects_removed_measured_workspace_options(
    option: str,
    value: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        runner._parse_args([option, value])

    assert exc_info.value.code == 2
    assert option in capsys.readouterr().err


class _FakeCommandEntryPoint:
    def __init__(self, handler, *, value: str = "fake.module:handler", dist=None) -> None:
        self._handler = handler
        self.value = value
        self.dist = dist

    def load(self):
        return self._handler


def test_runner_help_documents_installed_subcommands(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        runner,
        "_command_entry_points",
        lambda: {name: _FakeCommandEntryPoint(lambda argv: 0) for name in ("dashboard", "report-backup", "service")},
    )
    with pytest.raises(SystemExit) as exc_info:
        runner._parse_args(["--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "ovperf <command> [command-option ...]" in output
    assert "commands:" in output
    assert "dashboard      Serve the ovperf report dashboard." in output
    assert "report-backup  Create or restore version-pinned report snapshots." in output
    assert "service        Run scheduled ovperf jobs with the service dashboard." in output
    assert "analyze" not in output
    assert "Use 'ovperf <command> --help' for command-specific options." in output
    assert "current local working directory path" not in output


def test_runner_help_advertises_only_what_is_installed(monkeypatch, capsys) -> None:
    monkeypatch.setattr(runner, "_command_entry_points", lambda: {})
    monkeypatch.setattr(runner, "_remote_execution_installed", lambda: False)
    with pytest.raises(SystemExit):
        runner._parse_args(["--help"])

    output = capsys.readouterr().out
    assert "commands:" not in output
    for name in ("analyze", "dashboard", "report-backup", "service", "remote_cli"):
        assert name not in output


def test_runner_lists_and_dispatches_a_third_party_command(monkeypatch, capsys) -> None:
    calls: list[list[str]] = []
    dist = SimpleNamespace(name="ovperf-hello", metadata={"Summary": "Say hello from a plugin."})

    def hello(argv):
        calls.append(list(argv))
        return 0

    monkeypatch.setattr(
        runner, "_command_entry_points", lambda: {"hello": _FakeCommandEntryPoint(hello, dist=dist)}
    )
    with pytest.raises(SystemExit):
        runner._parse_args(["--help"])
    assert "hello  Say hello from a plugin." in capsys.readouterr().out

    assert runner.run(["hello", "--name", "x"]) == 0
    assert calls == [["--name", "x"]]


def test_runner_reports_a_broken_command_plugin_in_one_line(monkeypatch, capsys) -> None:
    class Broken(_FakeCommandEntryPoint):
        def load(self):
            raise ModuleNotFoundError("No module named 'ovperf_missing'")

    monkeypatch.setattr(runner, "_command_entry_points", lambda: {"broken": Broken(None)})

    assert runner.run(["broken"]) == 2
    error = capsys.readouterr().err
    assert error.count("\n") == 1
    assert "could not load `ovperf broken`" in error


def test_runner_dispatches_installed_dashboard_command(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_dashboard(argv):
        calls.append(list(argv))
        return 23

    monkeypatch.setattr(
        runner,
        "_command_entry_points",
        lambda: {"dashboard": _FakeCommandEntryPoint(fake_dashboard)},
    )

    assert runner.run(["dashboard", "--port", "8765"]) == 23
    assert calls == [["--port", "8765"]]


def test_runner_dispatches_installed_report_backup_command(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_report_backup(argv):
        calls.append(list(argv))
        return 24

    monkeypatch.setattr(
        runner,
        "_command_entry_points",
        lambda: {"report-backup": _FakeCommandEntryPoint(fake_report_backup)},
    )

    assert runner.run(["report-backup", "create", "--source", "/reports"]) == 24
    assert calls == [["create", "--source", "/reports"]]


def test_runner_missing_operations_command_names_service_dashboard_package(
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setattr(runner, "_command_entry_points", lambda: {})

    assert runner.run(["dashboard"]) == 2
    assert "ovperf-service-dashboard" in capsys.readouterr().err


def test_runner_local_run_does_not_import_operations_modules(
    tmp_path,
    monkeypatch,
) -> None:
    captured_args: list[str] = []
    _make_default_perf_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        runner.pytest,
        "main",
        lambda pytest_args, plugins: captured_args.extend(pytest_args) or 0,
    )
    monkeypatch.setattr(runner, "_command_entry_points", lambda: {})
    operation_modules = {
        name: sys.modules.get(name)
        for name in ("ovperf.dashboard", "ovperf.report_backup", "ovperf.service")
    }
    try:
        for name in operation_modules:
            sys.modules.pop(name, None)

        assert runner.run(["--no-gpu"]) == 0

        assert "ovperf.dashboard" not in sys.modules
        assert "ovperf.service" not in sys.modules
    finally:
        for name, module in operation_modules.items():
            if module is not None:
                sys.modules[name] = module
    assert captured_args[0] == "tests/perf"


def test_runner_strips_double_dash_before_pytest_args(tmp_path, monkeypatch) -> None:
    captured_args: list[str] = []
    _make_default_perf_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        runner.pytest,
        "main",
        lambda pytest_args, plugins: captured_args.extend(pytest_args) or 0,
    )

    exit_code = runner.run(["--no-gpu", "--", "-q"])

    assert exit_code == 0
    assert captured_args == [
        "tests/perf",
        "-ra",
        "--capture=no",
        "--log-cli-level=INFO",
        "-q",
    ]


def test_runner_does_not_parse_ovperf_options_after_separator() -> None:
    args, pytest_args = runner._parse_args(
        ["--report-dir", "ovperf-results", "--", "--no-gpu", "-k", "sample"]
    )

    assert args.report_dir == "ovperf-results"
    assert args.no_gpu is False
    assert pytest_args == ["--no-gpu", "-k", "sample"]


def test_runner_combines_direct_and_separator_pytest_args(tmp_path, monkeypatch) -> None:
    captured_args: list[str] = []
    _make_default_perf_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        runner.pytest,
        "main",
        lambda pytest_args, plugins: captured_args.extend(pytest_args) or 0,
    )

    target = "tests/perf/test_sample.py"

    exit_code = runner.run([target, "--", "--maxfail=1"])

    assert exit_code == 0
    assert captured_args == [
        *runner.DEFAULT_PYTEST_OPTIONS,
        target,
        "--maxfail=1",
    ]


def test_runner_preserves_perf_default_with_pytest_option_value(tmp_path, monkeypatch) -> None:
    captured_args: list[str] = []
    _make_default_perf_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        runner.pytest,
        "main",
        lambda pytest_args, plugins: captured_args.extend(pytest_args) or 0,
    )

    exit_code = runner.run(
        [
            "--no-gpu",
            "--",
            "--log-auto-indent",
            "2",
            "-q",
            "-p",
            "no:cacheprovider",
        ]
    )

    assert exit_code == 0
    assert captured_args == [
        "tests/perf",
        "-ra",
        "--capture=no",
        "--log-cli-level=INFO",
        "--log-auto-indent",
        "2",
        "-q",
        "-p",
        "no:cacheprovider",
    ]


def test_runner_keeps_explicit_pytest_target(tmp_path, monkeypatch) -> None:
    captured_args: list[str] = []
    _make_default_perf_dir(tmp_path)
    selected_dir = tmp_path / "selected"
    selected_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        runner.pytest,
        "main",
        lambda pytest_args, plugins: captured_args.extend(pytest_args) or 0,
    )

    exit_code = runner.run(["--no-gpu", str(selected_dir), "--", "-q"])

    assert exit_code == 0
    assert captured_args == [
        "-ra",
        "--capture=no",
        "--log-cli-level=INFO",
        str(selected_dir),
        "-q",
    ]


def test_runner_omits_default_reporting_when_user_supplies_r(
    tmp_path, monkeypatch
) -> None:
    captured_args: list[str] = []
    _make_default_perf_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        runner.pytest,
        "main",
        lambda pytest_args, plugins: captured_args.extend(pytest_args) or 0,
    )

    exit_code = runner.run(["--no-gpu", "--", "-rf"])

    assert exit_code == 0
    assert "-ra" not in captured_args
    assert "-rf" in captured_args


def test_runner_rejects_collect_only_with_explicit_pytest_nodeid(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    _make_default_perf_dir(tmp_path)
    target = "tests/perf/test_sample.py::test_one_case"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        runner.pytest,
        "main",
        lambda _pytest_args, _plugins: pytest.fail("pytest should not start"),
    )

    with pytest.raises(SystemExit) as exc_info:
        runner.run([target, "--", "--collect-only"])

    assert exc_info.value.code == 2
    assert "list the tests with pytest's own --collect-only instead" in capsys.readouterr().err


def test_runner_respects_explicit_verbose_logging_overrides(tmp_path, monkeypatch) -> None:
    captured_args: list[str] = []
    _make_default_perf_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        runner.pytest,
        "main",
        lambda pytest_args, plugins: captured_args.extend(pytest_args) or 0,
    )

    exit_code = runner.run(
        [
            "--",
            "-v",
            "-s",
            "--log-cli-level",
            "DEBUG",
        ]
    )

    assert exit_code == 0
    assert captured_args == [
        "tests/perf",
        "-ra",
        "-v",
        "-s",
        "--log-cli-level",
        "DEBUG",
    ]


def test_runner_records_core_metrics_test_contributions_and_history(tmp_path, monkeypatch) -> None:
    # Nested pytest must import the temporary module afresh.
    monkeypatch.delitem(sys.modules, "test_sample", raising=False)
    measured_sha = "a" * 40
    measured_repo = "git@github.com:example-org/example-measured.git"

    def fake_git_run(args, **kwargs):
        if args[-1:] == ["--show-toplevel"]:
            return subprocess.CompletedProcess(args, 0, f"{tmp_path}\n", "")
        if args[-2:] == ["--abbrev-ref", "HEAD"]:
            return subprocess.CompletedProcess(args, 0, "main\n", "")
        if args[-1:] == ["HEAD"]:
            return subprocess.CompletedProcess(args, 0, f"{'b' * 40}\n", "")
        if args[-3:] == ["get-url", "origin"]:
            return subprocess.CompletedProcess(
                args,
                0,
                "git@github.com:example-org/example-project.git\n",
                "",
            )
        return subprocess.CompletedProcess(args, 1, "", "unexpected git command")

    monkeypatch.setattr(git_metadata.subprocess, "run", fake_git_run)
    perf_dir = tmp_path / "perf"
    perf_dir.mkdir()
    (perf_dir / "test_sample.py").write_text(
        """
def test_records_perf_data(perf_recorder):
    perf_recorder.record_metric("sample.items", 3, "items")
    perf_recorder.record_artifact(
        "sample-log",
        content="sample artifact",
        filename="sample.txt",
        mime_type="text/plain",
    )
""",
        encoding="utf-8",
    )

    report_dir = tmp_path / "results"
    history_dir = tmp_path / "perf-reports"
    exit_code = run(
        [
            "--report-dir",
            str(report_dir),
            "--history-dir",
            str(history_dir),
            "--no-gpu",
            "--measured-repo",
            measured_repo,
            "--measured-commit",
            measured_sha,
            str(perf_dir),
        ]
    )

    assert exit_code == 0
    report = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))

    assert report["schema_version"] == 2
    assert report["commit_sha"] == measured_sha
    assert report["measured_git"]["repository"] == measured_repo
    assert report["measured_git"]["commit_sha"] == measured_sha
    # The running ovperf build is recorded so each report self-identifies.
    assert set(report["ovperf_build"]) == {"version", "commit_sha", "dirty", "source"}
    assert report["summary"] == {"total": 1, "passed": 1, "failed": 0, "skipped": 0}
    assert report["hardware_fingerprint"]["fingerprint"] == (
        "cpu=test-cpu;"
        "gpu=test-gpu;"
        "os=test-os;"
        "ram=64.0gib;"
        "gov=performance;"
        "h=0123456789ab"
    )
    assert report["hardware_fingerprint"]["hash"] == "0123456789ab"

    [test] = report["tests"]
    assert test["commit_sha"] == measured_sha
    assert test["measured_git"]["repository"] == measured_repo

    [test] = report["tests"]
    metric_names = {metric["name"] for metric in test["metrics"]}
    assert "wall_time" in metric_names
    assert "cpu.process.total" in metric_names
    assert "cpu.process.utilization" in metric_names
    assert "process.memory.rss.available" in metric_names
    if Path("/proc/self/statm").is_file():
        assert "process.memory.rss.avg" in metric_names
        assert "process.memory.rss.max" in metric_names
    assert "gpu.enabled" in metric_names
    assert "sample.items" in metric_names

    [test] = report["tests"]
    assert test["artifacts"][0]["name"] == "sample-log"
    assert test["artifacts"][0]["source"] == "test"
    assert test["artifacts"][0]["mime_type"] == "text/plain"
    assert test["artifacts"][0]["path"].startswith("artifacts/")
    assert test["artifacts"][0]["path"].endswith("/sample.txt")
    assert (report_dir / test["artifacts"][0]["path"]).read_text(encoding="utf-8") == "sample artifact"

    history_path = Path(report["history_path"])
    assert history_path.parent == history_dir.resolve()
    assert history_path.name.endswith(f"{measured_sha[:12]}.json")
    history_report = json.loads(history_path.read_text(encoding="utf-8"))
    assert history_report["commit_sha"] == measured_sha


@needs_agentic
def test_optimization_report_metrics_capture_before_after_comparisons(tmp_path: Path) -> None:
    report_path = tmp_path / "gb300_03_optimization_report.json"
    report_path.write_text(
        json.dumps(
            {
                "metrics": [
                    {
                        "name": "cold_open_ms",
                        "before": 1230.9,
                        "after": 514.45,
                        "change_pct": -58.2,
                        "verdict": "improved",
                    },
                    {
                        "name": "mesh_count",
                        "before": 170171,
                        "after": 39084,
                        "change_pct": -77.03,
                        "verdict": "improved",
                    },
                    {
                        "name": "prim_count_authored",
                        "unit": "count",
                        "before": 222513,
                        "after": 208158,
                        "change_pct": -6.5,
                        "verdict": "improved",
                    },
                    {
                        "name": "file_size_bytes",
                        "unit": "bytes",
                        "before": 695600000,
                        "after": 259900000,
                        "change_pct": -62.6,
                        "verdict": "improved",
                    },
                    {
                        "name": "rtx_accel_struct_count",
                        "unit": "count",
                        "before": 170171,
                        "after": 13007,
                        "change_pct": -92.4,
                        "verdict": "improved",
                    },
                ],
                "metric_groups": [
                    {"id": "composition", "score": 8.0, "weight": 25},
                ],
                "validators": [{"name": "Asset Validator", "issues": 12}],
            }
        ),
        encoding="utf-8",
    )

    metrics = {
        metric.name: metric
        for metric in agentic_report_module._optimization_report_metrics(report_path)
    }

    assert metrics["optimization_report.cold_open_ms.before"].value == 1230.9
    assert metrics["optimization_report.cold_open_ms.before"].unit == "ms"
    assert metrics["optimization_report.cold_open_ms.after"].value == 514.45
    assert metrics["optimization_report.cold_open_ms.after"].unit == "ms"
    assert metrics["optimization_report.cold_open_ms.change_pct"].value == -58.2
    assert metrics["optimization_report.cold_open_ms.change_pct"].unit == "%"
    assert metrics["optimization_report.cold_open_ms.verdict"].value == "improved"
    assert metrics["optimization_report.mesh_count.before"].value == 170171
    assert metrics["optimization_report.mesh_count.after"].value == 39084
    assert metrics["optimization_report.mesh_count.change_pct"].value == -77.03
    assert (
        metrics["optimization_report.prim_count_authored.change_pct"].value
        == -6.5
    )
    assert metrics["optimization_report.prim_count.before"].value == 222513
    assert metrics["optimization_report.prim_count.before"].unit == "count"
    assert metrics["optimization_report.prim_count.change_pct"].value == -6.5
    assert (
        metrics["optimization_report.rtx_accel_struct_count.change_pct"].value
        == -92.4
    )
    assert metrics["optimization_report.file_size_bytes.before"].value == 695600000
    assert metrics["optimization_report.file_size_bytes.before"].unit == "bytes"
    assert metrics["optimization_report.file_size_mb.before"].value == 695.6
    assert metrics["optimization_report.file_size_mb.before"].unit == "MB"
    assert metrics["optimization_report.file_size_mb.after"].value == 259.9
    assert metrics["optimization_report.file_size_mb.change_pct"].value == -62.6
    assert metrics["optimization_report.file_size_mb.change_pct"].unit == "%"
    assert (
        metrics["optimization_report.rtxAccelStructCount.change_pct"].value
        == -92.4
    )
    assert "optimization_report.metrics.0.after" not in metrics

    assert metrics["optimization_report.metric_groups.0.score"].value == 8.0
    assert (
        metrics["optimization_report.metric_groups.composition.score"].value
        == 8.0
    )

    assert metrics["optimization_report.validators.0.issues"].value == 12
    assert (
        metrics["optimization_report.validators.Asset_Validator.issues"].value
        == 12
    )


@needs_agentic
@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(
            {
                "metrics": {
                    "prim_count": {
                        "before": 100,
                        "after": 70,
                    }
                }
            },
            id="keyed-metrics",
        ),
        pytest.param(
            {"before": {"prim_count": 100}, "after": {"prim_count": 70}},
            id="before-after",
        ),
        pytest.param(
            {
                "baseline": {"prim_count": 100},
                "optimized_reopened": {"prim_count": 70},
            },
            id="baseline-optimized-reopened",
        ),
        pytest.param(
            {
                "baseline_metrics": {"prim_count": 100},
                "optimized_metrics": {"prim_count": 70},
            },
            id="baseline-metrics-optimized-metrics",
        ),
        pytest.param(
            {"metrics": {"before": {"prim_count": 100}, "after": {"prim_count": 70}}},
            id="metrics-before-after",
        ),
        pytest.param(
            {"metrics": {"source": {"prim_count": 100}, "optimized": {"prim_count": 70}}},
            id="metrics-source-optimized",
        ),
        pytest.param(
            {"metrics": {"baseline": {"prim_count": 100}, "optimized": {"prim_count": 70}}},
            id="metrics-baseline-optimized",
        ),
        pytest.param(
            {"metrics": {"baseline": {"prim_count": 100}, "after": {"prim_count": 70}}},
            id="metrics-baseline-after",
        ),
        pytest.param(
            {
                "metrics": {
                    "baseline": {"prim_count": 100},
                    "optimized_reopened": {"prim_count": 70},
                }
            },
            id="metrics-baseline-optimized-reopened",
        ),
    ],
)
def test_optimization_report_metrics_normalize_non_list_comparisons(
    payload: dict[str, object],
) -> None:
    metrics = {
        metric.name: metric
        for metric in agentic_report_module._optimization_report_metrics_from_payload(
            payload,
            path=Path("optimization_report.json"),
        )
    }

    assert metrics["optimization_report.prim_count.before"].value == 100
    assert metrics["optimization_report.prim_count.after"].value == 70
    assert metrics["optimization_report.prim_count.change_pct"].value == pytest.approx(
        -30
    )


@needs_agentic
def test_optimization_report_metrics_expose_reported_prim_reduction() -> None:
    metrics = {
        metric.name: metric.value
        for metric in agentic_report_module._optimization_report_metrics_from_payload(
            {
                "baseline": {"prim_count": 222513},
                "optimized_reopened": {"prim_count": 23276},
            },
            path=Path("optimization_report.json"),
        )
    }

    assert metrics["optimization_report.prim_count.before"] == 222513
    assert metrics["optimization_report.prim_count.after"] == 23276
    assert metrics["optimization_report.prim_count.change_pct"] == pytest.approx(
        -89.54, abs=0.01
    )


@needs_agentic
def test_optimization_report_metrics_preserve_mixed_mapping_metrics() -> None:
    metrics = {
        metric.name: metric
        for metric in agentic_report_module._optimization_report_metrics_from_payload(
            {
                "metrics": {
                    "prim_count": {"before": 100, "after": 70},
                    "score": 8,
                }
            },
            path=Path("optimization_report.json"),
        )
    }

    assert metrics["optimization_report.prim_count.before"].value == 100
    assert metrics["optimization_report.metrics.score"].value == 8


@needs_agentic
def test_optimization_report_metrics_recompute_positive_mapping_change() -> None:
    metrics = {
        metric.name: metric.value
        for metric in agentic_report_module._optimization_report_metrics_from_payload(
            {
                "metrics": {
                    "prim_count": {
                        "before": 100,
                        "after": 120,
                        "change_pct": 999,
                    }
                }
            },
            path=Path("optimization_report.json"),
        )
    }

    assert metrics["optimization_report.prim_count.before"] == 100
    assert metrics["optimization_report.prim_count.after"] == 120
    assert metrics["optimization_report.prim_count.change_pct"] == pytest.approx(20)


@needs_agentic
@pytest.mark.parametrize(
    ("before", "after"),
    (
        pytest.param(True, 70, id="boolean-before"),
        pytest.param(100, True, id="boolean-after"),
        pytest.param(100, float("nan"), id="nan-after"),
        pytest.param(float("inf"), 70, id="infinite-before"),
        pytest.param(100, float("-inf"), id="infinite-after"),
        pytest.param("100", 70, id="string-before"),
        pytest.param(100, "70", id="string-after"),
        pytest.param({"value": 100}, 70, id="mapping-before"),
        pytest.param(100, {"value": 70}, id="mapping-after"),
        pytest.param([100], 70, id="list-before"),
        pytest.param(100, [70], id="list-after"),
    ),
)
def test_optimization_report_metrics_reject_invalid_comparisons(
    before: object,
    after: object,
) -> None:
    names = {
        metric.name
        for metric in agentic_report_module._optimization_report_metrics_from_payload(
            {
                "metrics": {
                    "mesh_count": {"before": 100, "after": 70},
                    "prim_count": {"before": before, "after": after},
                }
            },
            path=Path("optimization_report.json"),
        )
    }

    assert {
        "optimization_report.mesh_count.before",
        "optimization_report.mesh_count.after",
        "optimization_report.mesh_count.change_pct",
    } <= names
    assert not names & {
        "optimization_report.prim_count.before",
        "optimization_report.prim_count.after",
        "optimization_report.prim_count.change_pct",
    }


@needs_agentic
@pytest.mark.parametrize("enormous_side", ["before", "after"])
def test_optimization_report_metrics_ignore_enormous_comparison_integer(
    enormous_side: str,
) -> None:
    enormous = 10**400
    comparison = {"before": 100, "after": 70}
    comparison[enormous_side] = enormous
    metrics = {
        metric.name: metric
        for metric in agentic_report_module._optimization_report_metrics_from_payload(
            {
                "metrics": {
                    "mesh_count": {"before": 100, "after": 70},
                    "prim_count": comparison,
                }
            },
            path=Path("optimization_report.json"),
        )
    }

    assert {
        "optimization_report.mesh_count.before",
        "optimization_report.mesh_count.after",
        "optimization_report.mesh_count.change_pct",
    } <= metrics.keys()
    assert not metrics.keys() & {
        "optimization_report.prim_count.before",
        "optimization_report.prim_count.after",
        "optimization_report.prim_count.change_pct",
    }
    assert {
        side: metrics[f"optimization_report.metrics.prim_count.{side}"].value
        for side in ("before", "after")
    } == comparison


@needs_agentic
def test_optimization_report_metrics_omit_change_for_zero_baseline() -> None:
    metrics = {
        metric.name: metric
        for metric in agentic_report_module._optimization_report_metrics_from_payload(
            {
                "before": {"prim_count": 0},
                "after": {"prim_count": 70},
            },
            path=Path("optimization_report.json"),
        )
    }

    assert metrics["optimization_report.prim_count.before"].value == 0
    assert metrics["optimization_report.prim_count.after"].value == 70
    assert "optimization_report.prim_count.change_pct" not in metrics


@needs_agentic
@pytest.mark.parametrize(
    ("payload", "expected"),
    (
        pytest.param(
            {
                "operators": [
                    {
                        "operator": "computeExtents",
                        "order": 7,
                        "method": "SceneOptimizerCore.executeOperation",
                        "result": "completed",
                        "duration_ms": 1250,
                    }
                ]
            },
            {
                "duration_seconds": 1.25,
                "method": "SceneOptimizerCore.executeOperation",
                "name": "computeExtents",
                "order": 7,
                "result": "completed",
                "source_report": "legacy_optimization_report.json",
            },
            id="root-operators",
        ),
        pytest.param(
            {
                "operation_evidence": {
                    "operations": [{"operation": "deduplicateGeometry"}]
                }
            },
            {
                "name": "deduplicateGeometry",
                "order": 1,
                "source_report": "legacy_optimization_report.json",
            },
            id="operation-evidence",
        ),
        pytest.param(
            {"operations_run": [{"name": "optimizeMaterials"}]},
            {
                "name": "optimizeMaterials",
                "order": 1,
                "source_report": "legacy_optimization_report.json",
            },
            id="operations-run",
        ),
        pytest.param(
            {"operations_performed": [{"operator": "mergeMeshes"}]},
            {
                "name": "mergeMeshes",
                "order": 1,
                "source_report": "legacy_optimization_report.json",
            },
            id="operations-performed",
        ),
        pytest.param(
            {"operations_executed": [{"operation": "flattenMeshes"}]},
            {
                "name": "flattenMeshes",
                "order": 1,
                "source_report": "legacy_optimization_report.json",
            },
            id="operations-executed",
        ),
        pytest.param(
            {"operation_results": [{"name": "optimizeTransforms"}]},
            {
                "name": "optimizeTransforms",
                "order": 1,
                "source_report": "legacy_optimization_report.json",
            },
            id="operation-results",
        ),
        pytest.param(
            {"operation_chain": [{"operator": "saveLayer"}]},
            {
                "name": "saveLayer",
                "order": 1,
                "source_report": "legacy_optimization_report.json",
            },
            id="operation-chain",
        ),
    ),
)
def test_optimization_report_operators_normalize_legacy_containers(
    payload: dict[str, object],
    expected: dict[str, object],
) -> None:
    assert agentic_report_module._optimization_report_operators_from_payload(
        payload,
        path=Path("legacy_optimization_report.json"),
    ) == [expected]


@needs_agentic
@pytest.mark.parametrize(
    "payload",
    (
        pytest.param(
            {
                "operations": [],
                "operators": [{"name": "ignored-operator"}],
                "operations_run": [{"name": "ignored-fallback"}],
            },
            id="empty-root-operations",
        ),
        pytest.param(
            {
                "operations": [None, "invalid"],
                "operators": [{"name": "ignored-operator"}],
                "operations_run": [{"name": "ignored-fallback"}],
            },
            id="invalid-root-operations",
        ),
        pytest.param(
            {
                "operations": None,
                "operators": [],
                "operation_evidence": {"operations": [{"name": "ignored"}]},
            },
            id="empty-root-operators",
        ),
        pytest.param(
            {
                "operations": None,
                "operators": [None, "invalid"],
                "operation_evidence": {"operations": [{"name": "ignored"}]},
            },
            id="invalid-root-operators",
        ),
    ),
)
def test_optimization_report_root_lists_suppress_legacy_fallbacks(
    payload: dict[str, object],
) -> None:
    assert (
        agentic_report_module._optimization_report_operators_from_payload(
            payload,
            path=Path("legacy_optimization_report.json"),
        )
        == []
    )


@needs_agentic
@pytest.mark.parametrize("root_key", ("operations", "operators"))
def test_optimization_report_root_lists_keep_generated_names(root_key: str) -> None:
    assert agentic_report_module._optimization_report_operators_from_payload(
        {root_key: [None, {}]},
        path=Path("optimization_report.json"),
    ) == [
        {
            "name": "operation_2",
            "order": 2,
            "source_report": "optimization_report.json",
        }
    ]


@needs_agentic
@pytest.mark.parametrize(
    ("evidence_operations", "expected_name"),
    (
        pytest.param(
            [{"name": "operation-evidence"}],
            "operation-evidence",
            id="higher-eligible",
        ),
        pytest.param([], "first-eligible", id="empty"),
        pytest.param("not-a-list", "first-eligible", id="non-list"),
        pytest.param(
            [None, {}, {"name": "  "}],
            "first-eligible",
            id="no-recognized-identity",
        ),
    ),
)
def test_optimization_report_operators_use_first_eligible_legacy_fallback(
    evidence_operations: object,
    expected_name: str,
) -> None:
    operators = agentic_report_module._optimization_report_operators_from_payload(
        {
            "operation_evidence": {"operations": evidence_operations},
            "operations_run": [{"name": "first-eligible"}],
            "operations_performed": [{"name": "later-eligible"}],
        },
        path=Path("legacy_optimization_report.json"),
    )

    assert [operator["name"] for operator in operators] == [expected_name]


@needs_agentic
@pytest.mark.parametrize(
    ("first_key", "later_key"),
    (
        ("operations_run", "operations_performed"),
        ("operations_performed", "operations_executed"),
        ("operations_executed", "operation_results"),
        ("operation_results", "operation_chain"),
    ),
)
def test_optimization_report_operators_use_documented_legacy_precedence(
    first_key: str,
    later_key: str,
) -> None:
    operators = agentic_report_module._optimization_report_operators_from_payload(
        {
            first_key: [{"name": first_key}],
            later_key: [{"name": later_key}],
        },
        path=Path("legacy_optimization_report.json"),
    )

    assert [operator["name"] for operator in operators] == [first_key]


@needs_agentic
def test_optimization_report_operators_skip_malformed_legacy_entries() -> None:
    assert agentic_report_module._optimization_report_operators_from_payload(
        {
            "operation_results": [
                None,
                {},
                {"operator": "  "},
                {"operation": "flattenMeshes"},
                {"name": "saveLayer", "order": 12},
            ]
        },
        path=Path("legacy_optimization_report.json"),
    ) == [
        {
            "name": "flattenMeshes",
            "order": 4,
            "source_report": "legacy_optimization_report.json",
        },
        {
            "name": "saveLayer",
            "order": 12,
            "source_report": "legacy_optimization_report.json",
        },
    ]


@needs_agentic
def test_optimization_report_operators_preserve_enormous_integer_order() -> None:
    enormous_order = 10**400

    assert agentic_report_module._optimization_report_operators_from_payload(
        {"operation_results": [{"name": "saveLayer", "order": enormous_order}]},
        path=Path("legacy_optimization_report.json"),
    ) == [
        {
            "name": "saveLayer",
            "order": enormous_order,
            "source_report": "legacy_optimization_report.json",
        }
    ]


@needs_agentic
@pytest.mark.parametrize(
    "payload",
    (
        pytest.param([], id="non-dict"),
        pytest.param(
            {"operation_chain_recommendations": [{"name": "ignored"}]},
            id="suffixed-chain",
        ),
        pytest.param(
            {"nested": {"operation_chain": [{"name": "ignored"}]}},
            id="nested-chain",
        ),
        pytest.param(
            {"operation_chains": [{"name": "ignored"}]},
            id="plural-chain",
        ),
        pytest.param(
            {"operation_history": [{"name": "ignored"}]},
            id="unrelated-operation-prefix",
        ),
    ),
)
def test_optimization_report_operators_reject_fuzzy_legacy_containers(
    payload: object,
) -> None:
    assert (
        agentic_report_module._optimization_report_operators_from_payload(
            payload,
            path=Path("legacy_optimization_report.json"),
        )
        == []
    )


@needs_agentic
def test_optimization_report_operators_parse_common_timing_phrases() -> None:
    operators = agentic_report_module._optimization_report_operators_from_payload(
        {
            "operations": [
                {
                    "name": "computeExtents",
                    "result": "Computed extents for 170,171 mesh prims. Elapsed 1.277s.",
                },
                {
                    "name": "deduplicateGeometry",
                    "result": "Succeeded in 1.905 s.",
                },
                {
                    "name": "optimizeMaterials",
                    "result": "Completed successfully in 3.51s.",
                },
                {
                    "name": "exportStage",
                    "result": (
                        "/tmp/output.usdc; 260062215 bytes; "
                        "export_elapsed=10.082s"
                    ),
                },
                {
                    "name": "saveLayer",
                    "result": "Exported 118791639-byte optimized file in 5073.827 ms",
                },
            ]
        },
        path=Path("gb300_03_optimization_report.json"),
    )

    assert [operator["duration_seconds"] for operator in operators] == pytest.approx(
        [1.277, 1.905, 3.51, 10.082, 5.073827]
    )


def test_runner_does_not_register_agentic_or_codex_cli_options() -> None:
    args, pytest_args = runner._parse_args(
        ["--", "--agent-prompt", "prompt", "--codex-bin", "codex"]
    )

    assert not hasattr(args, "agent_prompt")
    assert not hasattr(args, "codex_bin")
    assert pytest_args == ["--agent-prompt", "prompt", "--codex-bin", "codex"]


def test_runner_parses_ovlib_versions_and_exports_exact_requirements(
    monkeypatch,
) -> None:
    monkeypatch.setenv("OVPERF_DISABLE_DOTENV_CONFIG", "1")
    for name in (
        "OVPERF_OVLIB_VERSIONS",
        "OVPERF_OVRTX_REQUIREMENT",
        "OVPERF_OVSTAGE_REQUIREMENT",
        "OVPERF_OVRTX_DISABLE_UPDATE_CHECK",
        "OVPERF_OVSTAGE_DISABLE_UPDATE_CHECK",
    ):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("OVPERF_OVRTX_REQUIREMENT", "ovrtx==0.4.0.346409")

    args, pytest_args = runner._parse_args(
        [
            "--ovlib-versions",
            '{"OVStage":"0.1.0.346039","ovrtx":"0.4.0.346409"}',
            "tests/perf",
        ]
    )

    assert args.ovlib_versions == {
        "ovstage": "0.1.0.346039",
        "ovrtx": "0.4.0.346409",
    }
    assert pytest_args == ["tests/perf"]
    assert os.environ["OVPERF_OVSTAGE_REQUIREMENT"] == "ovstage==0.1.0.346039"
    assert os.environ["OVPERF_OVRTX_REQUIREMENT"] == "ovrtx==0.4.0.346409"
    assert os.environ["OVPERF_OVRTX_DISABLE_UPDATE_CHECK"] == "1"
    assert os.environ["OVPERF_OVLIB_VERSIONS"] == (
        '{"ovrtx":"0.4.0.346409","ovstage":"0.1.0.346039"}'
    )


def test_runner_parses_ovlib_versions_with_specifier(monkeypatch) -> None:
    monkeypatch.setenv("OVPERF_DISABLE_DOTENV_CONFIG", "1")
    for name in (
        "OVPERF_OVLIB_VERSIONS",
        "OVPERF_OVSTAGE_REQUIREMENT",
        "OVPERF_OVSTAGE_DISABLE_UPDATE_CHECK",
    ):
        monkeypatch.setenv(name, "")

    runner._parse_args(
        ["--ovlib-versions", '{"ovstage":"~=0.1.0"}', "tests/perf"]
    )

    # A specifier resolves at install time, so blocked builds are excluded from
    # it here -- otherwise the newest build wins even when it is known-bad.
    exclusions = "".join(
        f",!={version}"
        for version in sorted(ovlib_versions.blocked_ovlib_versions("ovstage"))
    )
    assert os.environ["OVPERF_OVSTAGE_REQUIREMENT"] == "ovstage~=0.1.0" + exclusions
    assert exclusions, "expected at least one blocked ovstage build"


def test_runner_rejects_ovlib_versions_pinning_a_blocked_build(monkeypatch) -> None:
    monkeypatch.setenv("OVPERF_DISABLE_DOTENV_CONFIG", "1")
    blocked = next(iter(ovlib_versions.blocked_ovlib_versions("ovstage")))

    with pytest.raises(SystemExit):
        runner._parse_args(
            ["--ovlib-versions", json.dumps({"ovstage": blocked}), "tests/perf"]
        )


def test_runner_parses_ovlib_versions_with_index_source(monkeypatch) -> None:
    monkeypatch.setenv("OVPERF_DISABLE_DOTENV_CONFIG", "1")
    for name in (
        "OVPERF_OVLIB_VERSIONS",
        "OVPERF_OVRTX_REQUIREMENT",
        "OVPERF_OVRTX_DISABLE_UPDATE_CHECK",
        "OVPERF_OVRTX_INDEX_URL",
    ):
        monkeypatch.setenv(name, "")

    index_url = "https://index.example.com/simple"
    runner._parse_args(
        [
            "--ovlib-versions",
            json.dumps({"ovrtx": {"version": "0.5.0.347966", "source": index_url}}),
            "tests/perf",
        ]
    )

    assert os.environ["OVPERF_OVRTX_REQUIREMENT"] == "ovrtx==0.5.0.347966"
    assert os.environ["OVPERF_OVRTX_INDEX_URL"] == index_url


def test_runner_rejects_conflicting_ovlib_requirement(monkeypatch, capsys) -> None:
    monkeypatch.setenv("OVPERF_DISABLE_DOTENV_CONFIG", "1")
    monkeypatch.setenv("OVPERF_OVLIB_VERSIONS", "")
    monkeypatch.setenv("OVPERF_OVRTX_REQUIREMENT", "ovrtx==0.4.0.345857")

    with pytest.raises(SystemExit):
        runner._parse_args(
            ["--ovlib-versions", '{"ovrtx":"0.5.0.347966"}', "tests/perf"]
        )

    stderr = capsys.readouterr().err
    assert "OVPERF_OVRTX_REQUIREMENT" in stderr
    assert "conflicts" in stderr


def test_local_report_records_requested_ovlib_versions(monkeypatch, tmp_path) -> None:
    test_path = tmp_path / "test_pass.py"
    test_path.write_text("def test_pass():\n    pass\n", encoding="utf-8")
    report_dir = tmp_path / "report"
    monkeypatch.setenv("OVPERF_DISABLE_DOTENV_CONFIG", "1")
    for name in (
        "OVPERF_OVLIB_VERSIONS",
        "OVPERF_OVRTX_REQUIREMENT",
        "OVPERF_OVRTX_DISABLE_UPDATE_CHECK",
    ):
        monkeypatch.setenv(name, "")

    exit_code = runner.run(
        [
            "--no-gpu",
            "--no-history",
            "--report-dir",
            str(report_dir),
            "--ovlib-versions",
            '{"ovrtx":"0.4.0.346409"}',
            str(test_path),
            "--",
            "-q",
        ]
    )

    assert exit_code == 0
    report = json.loads(
        (report_dir / "ovperf-report.json").read_text(encoding="utf-8")
    )
    assert report["ovlib_versions"] == {"ovrtx": "0.4.0.346409"}


# The fake ovrtx dist metadata reports this full build; the module __version__
# (parametrized) may be coarser. The recorded version is the full dist build.
_FAKE_OVRTX_DIST_VERSION = "0.4.0.346409"


@needs_perf_suite
@pytest.mark.parametrize("module_version", ["0.4.0", "0.4.0.331676", "0.4.1"])
def test_ovrtx_perf_test_records_metadata_for_supported_0_4_versions(
    tmp_path,
    monkeypatch,
    module_version: str,
) -> None:
    exit_code, report, report_dir = _run_ovrtx_perf_with_fake_version(
        tmp_path,
        monkeypatch,
        module_version,
    )

    assert exit_code == 0
    assert report["summary"] == {"total": 2, "passed": 2, "failed": 0, "skipped": 0}

    tests_by_name = {test["name"]: test for test in report["tests"]}
    assert set(tests_by_name) == {
        "test_ovrtx_render_cube_stacks",
        "test_ovrtx[full_warehouse]",
    }
    _assert_ovrtx_render_test_report(
        tests_by_name["test_ovrtx_render_cube_stacks"],
        report_dir,
        version=_FAKE_OVRTX_DIST_VERSION,
        expected_frame_count=4000,
        expected_scene_suffix="tests/data/cube_stacks_scene.usda",
        expected_render_product="/Render/OmniverseKit/HydraTextures/ViewportTexture0",
    )
    _assert_ovrtx_render_test_report(
        tests_by_name["test_ovrtx[full_warehouse]"],
        report_dir,
        version=_FAKE_OVRTX_DIST_VERSION,
        expected_frame_count=20,
        expected_scene_suffix="Simple_Warehouse/full_warehouse_ovrtx_entry_point.usda",
        expected_render_product="/Ovperf/Render/Product",
    )


def _metric_value(test: dict, name: str) -> object:
    [metric] = [metric for metric in test["metrics"] if metric["name"] == name]
    return metric["value"]


def _assert_ovrtx_render_test_report(
    test: dict,
    report_dir: Path,
    *,
    version: str,
    expected_frame_count: int,
    expected_render_product: str,
    expected_scene_path: str | None = None,
    expected_scene_suffix: str | None = None,
) -> None:
    metrics = {metric["name"]: metric for metric in test["metrics"]}
    metric_names = set(metrics)
    assert "ovrtx.import" in metric_names
    assert _metric_value(test, "ovrtx.direct_s3") is (
        os.environ.get("OVPERF_OVRTX_DIRECT_S3", "").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    assert "ovrtx.scene_load.cold" in metric_names
    assert "ovrtx.scene_load.warm" in metric_names
    assert "ovrtx.render.average_fps_excluding_first" in metric_names
    assert "ovrtx.render.frame_count" in metric_names
    assert "ovrtx.render.frame_count_excluding_first" in metric_names
    assert "ovrtx.render.frame_time.average_excluding_first" in metric_names
    assert "ovrtx.render.frame_time.first" in metric_names
    if Path("/proc/self/statm").is_file():
        rss_window_available = _metric_value(
            test,
            "process.memory.rss.window.after_first_frame.available",
        )
        if rss_window_available:
            assert "process.memory.rss.window.after_first_frame.avg" in metric_names
            assert "process.memory.rss.window.after_first_frame.max" in metric_names
    # Warm pass now renders frames too, so its first-frame (a shader-cache hit)
    # and the load+first-frame composites are recorded alongside the cold ones.
    assert "ovrtx.render.frame_time.first_warm" in metric_names
    assert "ovrtx.scene_load.cold_to_first_frame" in metric_names
    assert "ovrtx.scene_load.warm_to_first_frame" in metric_names
    assert _metric_value(test, "ovrtx.render.frame_count") == expected_frame_count
    # Colour renders are timed as completed batches: min(1000, frames // 4) warmup
    # steps are not measured, and only the first-frame and batch-average frame
    # times are recorded (no per-frame or steady-state family).
    expected_warmup = min(1000, max(1, expected_frame_count // 4))
    expected_measured = expected_frame_count - expected_warmup
    assert _metric_value(test, "ovrtx.render.frame_count_excluding_first") == expected_measured
    assert _metric_value(test, "ovrtx.render.measurement_method") == "gpu_completed_batch_v1"
    assert _metric_value(test, "ovrtx.render.throughput.warmup_steps") == expected_warmup
    assert _metric_value(test, "ovrtx.render.throughput.completed_outputs") == expected_measured
    assert metrics["ovrtx.scene_load.cold"]["description"] == (
        "open_usd() wall time on a fresh renderer with cold caches "
        "(compiles/caches shaders)."
    )
    assert metrics["ovrtx.scene_load.warm"]["description"] == (
        "open_usd() wall time on a second fresh renderer reusing the on-disk "
        "shader cache."
    )
    frame_time_metric_names = [
        name for name in metric_names if name.startswith("ovrtx.render.frame_time.")
    ]
    assert set(frame_time_metric_names) == {
        "ovrtx.render.frame_time.first",
        "ovrtx.render.frame_time.first_warm",
        "ovrtx.render.frame_time.average_excluding_first",
    }

    [artifact] = [
        artifact
        for artifact in test["artifacts"]
        if artifact["name"] == "ovrtx-module-metadata"
    ]
    metadata = json.loads((report_dir / artifact["path"]).read_text(encoding="utf-8"))
    assert metadata["module_version"] == version
    assert metadata["package_source"] == "the configured package index"
    assert metadata["requested_version"] == OVRTX_VERSION_REQUIREMENT
    assert set(metadata) == {
        "module_file",
        "module_version",
        "package_requirement",
        "package_source",
        "requested_version",
    }

    # The ovrtx build is also surfaced as first-class report metadata.
    # The installed collector release is recorded on every test alongside the test's own tools.
    assert test["tool_versions"]["ovrtx"] == version
    assert set(test["tool_versions"]) <= {"ovrtx", "ovperf-collector"}
    assert _metric_value(test, "dependency.ovrtx.version") == version

    [render_artifact] = [
        artifact
        for artifact in test["artifacts"]
        if artifact["name"] == "ovrtx-render-metadata"
    ]
    render_metadata = json.loads((report_dir / render_artifact["path"]).read_text(encoding="utf-8"))
    assert render_metadata["frame_count"] == expected_frame_count
    assert render_metadata["frame_count_excluding_first"] == expected_measured
    assert "first_frame_time_ms" in render_metadata
    assert "average_frame_time_ms_excluding_first" in render_metadata
    assert "average_fps_excluding_first" in render_metadata
    assert render_metadata["image_height"] == 4
    assert render_metadata["image_width"] == 4
    assert render_metadata["image_validation"]["unique_sampled_rgb"] == 16
    # Submission intervals, not latencies, under the completed-batch method.
    assert len(render_metadata["submission_step_times_ms"]) == expected_frame_count
    assert "frame_times_ms" not in render_metadata
    assert render_metadata["render_product"] == expected_render_product
    assert render_metadata["render_var"] == "LdrColor"
    if expected_scene_path is not None:
        assert render_metadata["scene_path"] == expected_scene_path
    if expected_scene_suffix is not None:
        assert render_metadata["scene_path"].endswith(expected_scene_suffix)

    [image_artifact] = [
        artifact
        for artifact in test["artifacts"]
        if artifact["name"] == "ovrtx-final-render"
    ]
    image_bytes = (report_dir / image_artifact["path"]).read_bytes()
    assert image_artifact["mime_type"] == "image/png"
    assert image_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    [settings_artifact] = [
        artifact
        for artifact in test["artifacts"]
        if artifact["name"] == "ovrtx-render-settings"
    ]
    assert settings_artifact["mime_type"] == "text/plain"
    assert (report_dir / settings_artifact["path"]).read_text(encoding="utf-8") == (
        "# ===== /rtx =====\n/rtx/pathtracing/enabled = true\n"
    )


@needs_perf_suite
def test_ovrtx_perf_test_fails_for_wrong_minor_version(tmp_path, monkeypatch) -> None:
    # ~=0.6.0 is not an exact pin so OVRTX_REQUIRED_MAJOR_MINOR is None and the
    # version check is disabled. Pin it to (0, 4) here so _is_supported_ovrtx_version
    # still rejects "0.3.0" and the test exercises the shadowing-guard code path.
    import sys as _sys

    _ovrtx_perf = _sys.modules.get("_ovrtx_perf")
    if _ovrtx_perf is None:
        import _ovrtx_perf  # type: ignore[no-redef]
    monkeypatch.setattr(_ovrtx_perf, "OVRTX_REQUIRED_MAJOR_MINOR", (0, 4))
    monkeypatch.setattr(_ovrtx_perf, "OVRTX_VERSION_REQUIREMENT", "0.4.x")
    exit_code, report, _report_dir = _run_ovrtx_perf_with_fake_version(
        tmp_path,
        monkeypatch,
        "0.3.0",
    )

    assert exit_code == pytest.ExitCode.TESTS_FAILED
    assert report["summary"] == {"total": 2, "passed": 0, "failed": 2, "skipped": 0}

    for test in report["tests"]:
        metric_names = {metric["name"] for metric in test["metrics"]}
        assert "ovrtx.import" not in metric_names
        assert "ovrtx.scene_load.cold" not in metric_names
        assert "ovrtx.scene_load.warm" not in metric_names
        assert "ovrtx.render.average_fps_excluding_first" not in metric_names


def _run_ovrtx_perf_with_fake_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    version: str,
) -> tuple[int, dict, Path]:
    fake_package = tmp_path / "ovrtx"
    fake_package.mkdir()
    fake_scene = tmp_path / "tests" / "data" / "cube_stacks_scene.usda"
    fake_scene.parent.mkdir(parents=True)
    fake_scene.write_text("#usda 1.0\n", encoding="utf-8")

    # Stages group: a manifest in the (overridden) scenes dir plus a
    # pre-populated entry point in the (overridden) per-host scene cache. With
    # the entry point already present the resolver returns it without any S3
    # download, so no botocore stub is needed.
    scenes_dir = tmp_path / "scenes"
    warehouse_source = (
        "s3://omniverse-perf-test-content/runtime_perf/Simple_Warehouse/full_warehouse.usd"
    )
    warehouse_dir = scenes_dir / "stages"
    warehouse_dir.mkdir(parents=True)
    (warehouse_dir / "manifest.json").write_text(
        json.dumps(
            {"scenes": [{"name": "full_warehouse", "source": warehouse_source, "frame_count": 20, "tags": ["first"]}]}
        ),
        encoding="utf-8",
    )
    cache_dir = tmp_path / "scene-cache"
    warehouse_entry = (
        cache_dir
        / "omniverse-perf-test-content"
        / "runtime_perf"
        / "Simple_Warehouse"
        / "full_warehouse_ovrtx_entry_point.usda"
    )
    warehouse_entry.parent.mkdir(parents=True)
    warehouse_entry.write_text("#usda 1.0\n", encoding="utf-8")
    monkeypatch.setenv("OVPERF_SCENES_DIR", str(scenes_dir))
    monkeypatch.setenv("OVPERF_SCENE_CACHE_DIR", str(cache_dir))
    # Report a supported build from metadata so the install path is skipped;
    # the fake ovrtx package (prepended below) is what the single import then
    # resolves, exercising the imported-version check against `version`. Also
    # skip the best-effort update check so the nested run does no real uv resolve.
    ovrtx_perf = sys.modules.get("_ovrtx_perf")
    if ovrtx_perf is None:
        import _ovrtx_perf as ovrtx_perf
    monkeypatch.setattr(
        ovrtx_perf, "_installed_ovrtx_dist_version", lambda: _FAKE_OVRTX_DIST_VERSION
    )
    # The fake ovrtx package below has no native library, so it can't back the
    # ovrtx.settings.apply_settings extension that _create_renderer_or_skip
    # queues settings (e.g. eco mode) through before every renderer.
    monkeypatch.setattr(ovrtx_perf, "_apply_ovrtx_settings", lambda _tokens: None)
    monkeypatch.setattr(
        ovrtx_perf,
        "_dump_ovrtx_render_settings",
        lambda _renderer, _output_dir: (
            "# ===== /rtx =====\n/rtx/pathtracing/enabled = true\n"
        ),
    )
    monkeypatch.setenv("OVPERF_OVRTX_DISABLE_UPDATE_CHECK", "1")
    (fake_package / "__init__.py").write_text(
        f'''
from pathlib import Path
from types import SimpleNamespace

__version__ = "{version}"


class _Device:
    CPU = object()
    CUDA_ARRAY = object()


Device = _Device()


class _DType:
    bits = 8
    lanes = 1
    code = SimpleNamespace(value=1)


class _Tensor:
    shape = (4, 4, 4)
    dtype = _DType()

    def to_bytes(self):
        pixels = bytearray()
        for index in range(16):
            pixels.extend((index * 13 % 256, index * 29 % 256, index * 47 % 256, 255))
        return bytes(pixels)


class _Mapping:
    tensor = _Tensor()
    wait_event = object()

    def wait(self):
        pass

    def unmap(self):
        pass


class _RenderVar:
    def map(self, device, sync_stream=None):
        return _Mapping()


class Renderer:
    def __init__(self):
        self.stage_path = None
        self.steps = 0

    def open_usd(self, path):
        if not path.startswith(("s3://", "http://", "https://")) and not Path(path).is_file():
            raise FileNotFoundError(path)
        self.stage_path = path

    def step(self, render_products, delta_time):
        if self.stage_path is None:
            raise RuntimeError("open_usd must be called before step")
        self.steps += 1
        # Colour renders are timed as completed batches, which need each output
        # to carry an advancing, unconverged simulation-time window.
        frame = SimpleNamespace(
            start_time=(self.steps - 1) / 60.0,
            end_time=self.steps / 60.0,
            converged=False,
            render_vars={{"LdrColor": _RenderVar()}},
        )
        return {{
            render_product: SimpleNamespace(frames=[frame])
            for render_product in render_products
        }}
''',
        encoding="utf-8",
    )

    previous_module = sys.modules.pop("ovrtx", None)
    # The outer test session already imported these perf modules, building their
    # manifest-driven parametrization against the real scenes dir. Drop them so
    # the nested run re-imports them under OVPERF_SCENES_DIR/OVPERF_SCENE_CACHE_DIR
    # and picks up the fake manifest + entry point created above.
    perf_module_names = ("test_cube_stacks", "test_ovrtx")
    saved_perf_modules = {name: sys.modules.pop(name, None) for name in perf_module_names}
    monkeypatch.syspath_prepend(str(tmp_path))
    report_dir = tmp_path / "results"
    try:
        exit_code = run(
            [
                "--report-dir",
                str(report_dir),
                "--no-history",
                "--no-gpu",
                str(OVRTX_PERF_TEST),
                str(STAGES_PERF_TEST),
            ]
        )
    finally:
        sys.modules.pop("ovrtx", None)
        if previous_module is not None:
            sys.modules["ovrtx"] = previous_module
        for name, saved in saved_perf_modules.items():
            sys.modules.pop(name, None)
            if saved is not None:
                sys.modules[name] = saved

    report = json.loads((report_dir / "ovperf-report.json").read_text(encoding="utf-8"))
    return exit_code, report, report_dir


def _make_default_perf_dir(tmp_path: Path) -> Path:
    perf_dir = tmp_path / "tests" / "perf"
    perf_dir.mkdir(parents=True)
    return perf_dir


# --- _is_agentic_nodeid predicate (task 5.3) ---

@needs_remote
@pytest.mark.parametrize("nodeid", [
    "tests/perf/test_scene_optimization_prompt.py::test_run",
    "tests/perf/test_omniperf_bootstrap_prompt.py::test_run",
    "tests/perf/test_agentic_model_preflight.py::test_run",
])
def test_is_agentic_nodeid_true_for_all_agentic_suites(nodeid: str) -> None:
    assert remote_module._is_agentic_nodeid(nodeid) is True


@needs_remote
@pytest.mark.parametrize("nodeid", [
    "tests/perf/ovlibs/ovrtx/test_cube_stacks.py::test_run",
    "tests/perf/test_gtl_smoke.py::test_smoke",
    "tests/perf/ovlibs/ovrtx/test_ovrtx.py::test_run[scene0]",
])
def test_is_agentic_nodeid_false_for_non_agentic_suites(nodeid: str) -> None:
    assert remote_module._is_agentic_nodeid(nodeid) is False


# SCENE_OPTIMIZATION_NODEID_MARKER covers only scene-optimization, not the
# broader agentic set — so deadline_handshake is NOT triggered for
# test_omniperf_bootstrap_prompt or test_agentic_model_preflight.
@needs_remote
@pytest.mark.parametrize("nodeid", [
    "tests/perf/test_omniperf_bootstrap_prompt.py::test_run",
    "tests/perf/test_agentic_model_preflight.py::test_run",
])
def test_scene_optimization_marker_does_not_match_non_scene_agentic_suites(nodeid: str) -> None:
    assert remote_module._is_agentic_nodeid(nodeid) is True
    assert remote_module.SCENE_OPTIMIZATION_NODEID_MARKER not in nodeid


@needs_remote
def test_scene_optimization_marker_matches_scene_optimization_suite() -> None:
    nodeid = "tests/perf/test_scene_optimization_prompt.py::test_run"
    assert remote_module.SCENE_OPTIMIZATION_NODEID_MARKER in nodeid


def test_merge_nsys_metrics_tolerates_an_unreadable_capture(tmp_path, monkeypatch) -> None:
    def explode(*args, **kwargs):
        raise RuntimeError("nsys export failed")

    report = tmp_path / "ovperf-report.json"
    _report_with_frame_time(report, "tests/perf/x.py::test_a[isp]", 20.0)
    monkeypatch.setattr(runner, "export_sqlite", explode)
    # Warns and returns; a failed export must not raise out of the capture pass.
    runner._merge_nsys_metrics(tmp_path / "capture.nsys-rep", report, nsys="nsys")


def test_merge_nsys_metrics_skips_the_export_without_ovrtx_frames(tmp_path, monkeypatch) -> None:
    # An ovstage or Delmia capture has none of ovrtx's frame ranges, so exporting
    # its (possibly very large) report would cost time and disk for nothing.
    def must_not_export(*args, **kwargs):
        raise AssertionError("a capture without ovrtx frames must not be exported")

    report = tmp_path / "ovperf-report.json"
    report.write_text(
        json.dumps({"tests": [{"nodeid": "tests/perf/y.py::test_b", "metrics": [
            {"name": "ovstage.render.frame_time", "value": 5.0, "unit": "ms"}
        ]}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(runner, "export_sqlite", must_not_export)
    runner._merge_nsys_metrics(tmp_path / "capture.nsys-rep", report, nsys="nsys")


def test_nsys_metrics_also_target_the_authoritative_report(tmp_path, monkeypatch) -> None:
    # The capture pass nests under <report-dir>/nsys/, so the file the service
    # ingests is its sibling one level up. Metrics only in the nested report
    # never reach the dashboard.
    monkeypatch.setenv(capture.COORDINATED_RUN_ENV, "worker-1")
    report_dir = tmp_path / "results"
    (report_dir / "nsys").mkdir(parents=True)
    authoritative = report_dir / "ovperf-report.json"
    authoritative.write_text("{}", encoding="utf-8")
    capture_report = report_dir / "nsys" / "ovperf-report.json"
    capture_report.write_text("{}", encoding="utf-8")

    assert runner._nsys_metric_targets(capture_report) == [capture_report, authoritative]


def test_nsys_metrics_tolerate_a_missing_authoritative_report(tmp_path, monkeypatch) -> None:
    # A coordinated capture pass whose benchmark pass left no report has no
    # sibling clean report to merge into. (A standalone capture never merges
    # into one: test_standalone_capture_keeps_metrics_in_its_own_report.)
    monkeypatch.setenv(capture.COORDINATED_RUN_ENV, "worker-1")
    report_dir = tmp_path / "results"
    (report_dir / "nsys").mkdir(parents=True)
    capture_report = report_dir / "nsys" / "ovperf-report.json"
    capture_report.write_text("{}", encoding="utf-8")

    assert runner._nsys_metric_targets(capture_report) == [capture_report]


def _report_with_frame_time(path, nodeid, value_ms):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "tests": [
                    {
                        "nodeid": nodeid,
                        "metrics": [
                            {
                                "name": "ovrtx.render.frame_time.average_steady_state",
                                "value": value_ms,
                                "unit": "ms",
                                "source": "test",
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


def test_nsys_capture_traces_vulkan_annotations(tmp_path) -> None:
    # The annotations tracer keeps ovrtx's debug labels, which name the pipeline
    # stage a kernel ran in; plain vulkan would leave nothing to attribute to.
    cmd = capture.build_nsys_command(["python"], tmp_path / "ovperf-nsys")
    assert cmd[cmd.index("-t") + 1] == "cuda,vulkan-annotations,nvtx"


def test_capture_worker_does_not_import_the_working_folder(tmp_path) -> None:
    # A capture worker starts in the user's working folder; files there named
    # like installed modules must never replace them.
    marker = tmp_path / "imported"
    (tmp_path / "ovperf").mkdir()
    (tmp_path / "ovperf" / "__init__.py").write_text(
        f"open({str(marker)!r}, 'w').write('ovperf')\n", encoding="utf-8"
    )
    (tmp_path / "psutil.py").write_text(
        f"open({str(marker)!r}, 'w').write('psutil')\n", encoding="utf-8"
    )

    completed = subprocess.run(
        runner._worker_command(["--help"]),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Discover and run ovperf performance tests" in completed.stdout
    assert not marker.exists()


def test_skips_and_setup_failures_before_the_plugin_keep_their_outcome(tmp_path) -> None:
    project = tmp_path / "project"
    (project / "tests").mkdir(parents=True)
    (project / "tests" / "conftest.py").write_text(
        "import pytest\n\n"
        "def pytest_runtest_setup(item):\n"
        "    if item.name == 'test_setup_fails':\n"
        "        raise RuntimeError('synthetic setup failure')\n",
        encoding="utf-8",
    )
    (project / "tests" / "test_outcomes.py").write_text(
        "import pytest\n\n"
        "@pytest.mark.skipif(True, reason='synthetic skip reason')\n"
        "def test_skipped():\n    pass\n\n"
        "def test_setup_fails():\n    pass\n\n"
        "def test_passes():\n    pass\n",
        encoding="utf-8",
    )
    report_dir = tmp_path / "report"

    subprocess.run(
        runner._worker_command(
            ["--no-gpu", "--report-dir", str(report_dir), "--no-history", "tests", "--", "-p", "no:cacheprovider"]
        ),
        cwd=project, capture_output=True, text=True, check=False,
    )

    tests = {test["name"]: test for test in json.loads((report_dir / "ovperf-report.json").read_text())["tests"]}
    assert tests["test_skipped"]["outcome"] == "skipped"
    assert "synthetic skip reason" in tests["test_skipped"]["failure_reason"]
    assert tests["test_setup_fails"]["outcome"] == "failed"
    assert "synthetic setup failure" in tests["test_setup_fails"]["failure_reason"]
    assert tests["test_passes"]["outcome"] == "passed"


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_unwritable_report_folder_is_one_error_line(tmp_path, capsys) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    try:
        if os.access(locked, os.W_OK):
            pytest.skip("running with privileges that ignore folder permissions")
        assert runner.run(["--no-gpu", "--report-dir", str(locked / "out"), str(tmp_path)]) == 2
    finally:
        locked.chmod(0o755)
    error = capsys.readouterr().err
    assert error.count("\n") == 1
    assert "--report-dir" in error and "not a writable folder" in error


def test_capture_neither_checks_nor_creates_the_report_file_folder(tmp_path, monkeypatch) -> None:
    # Capture passes do not use --report-file (callers may still pass it), so
    # an unusable folder there must not stop the capture, and none is created.
    monkeypatch.delenv(capture.COORDINATED_RUN_ENV, raising=False)
    perf_dir = _make_default_perf_dir(tmp_path)
    (perf_dir / "ovlibs" / "ovrtx").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    nsys = tmp_path / "nsys"
    nsys.write_text("#!/bin/sh\n", encoding="utf-8")
    nsys.chmod(0o755)
    monkeypatch.setenv(runner.CAPTURE_NSYS_ENV, str(nsys))
    (tmp_path / "blocker").write_text("a file, not a folder", encoding="utf-8")
    launched: list[list[str]] = []

    class FakeSubprocess:
        @staticmethod
        def run(cmd, **kwargs):
            launched.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 7)

    monkeypatch.setattr(runner, "subprocess", FakeSubprocess)

    exit_codes = [
        runner.run([
            "--no-gpu", "--report-dir", str(tmp_path / "results"), "--capture", "nsys",
            "--no-capture-cpu-sampling", "--report-file", report_file,
            "tests/perf/ovlibs/ovrtx/test_cube_stacks.py",
        ])
        for report_file in ("blocker/r.json", "elsewhere/sub/r.json")
    ]

    assert exit_codes == [7, 7]
    assert len(launched) == 2
    assert not (tmp_path / "elsewhere").exists()


def test_generic_capture_skips_ovstage_symbol_preparation(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(capture.sys, "platform", "linux")
    monkeypatch.setattr(capture.metadata, "distributions", lambda **_kwargs: iter(()))
    monkeypatch.setattr(
        capture, "prepare_ovstage_symbols",
        lambda *_args, **_kwargs: pytest.fail("no OVStage in this run: nothing to prepare"),
    )

    capture.prepare_nsys_capture(
        worker_command=["python"], capture_dir=tmp_path / "captures",
        output_base=tmp_path / "captures" / "ovperf-nsys", nsys=sys.executable, base_env={},
    )

    assert "OVStage" not in capsys.readouterr().err


def test_selected_ovstage_still_prepares_symbols(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(capture.sys, "platform", "linux")
    monkeypatch.setattr(capture.metadata, "distributions", lambda **_kwargs: iter(()))
    calls = []
    monkeypatch.setattr(
        capture, "prepare_ovstage_symbols",
        lambda env, **_kwargs: calls.append(env) or (_ for _ in ()).throw(capture.SymbolPreparationError("none")),
    )

    capture.prepare_nsys_capture(
        worker_command=["python"], capture_dir=tmp_path / "captures",
        output_base=tmp_path / "captures" / "ovperf-nsys", nsys=sys.executable,
        base_env={"OVPERF_OVSTAGE_REQUIREMENT": "ovstage==0.3.0"},
    )

    assert len(calls) == 1


def test_nsys_export_is_bounded_and_leaves_no_database(tmp_path, monkeypatch) -> None:
    import ovperf.ovrtx_nsys_metrics as metrics_module

    artifact = tmp_path / "captures" / "ovperf-nsys.nsys-rep"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"capture")
    seen = {}

    def slow_export(command, **kwargs):
        seen["timeout"] = kwargs.get("timeout")
        raise subprocess.TimeoutExpired(command, kwargs.get("timeout"))

    monkeypatch.setattr(metrics_module.subprocess, "run", slow_export)
    monkeypatch.setenv(runner.NSYS_EXPORT_TIMEOUT_ENV, "12.5")

    assert runner._derive_nsys_metrics(artifact, nsys="nsys") == {}
    assert seen["timeout"] == 12.5

    def export(report, *, nsys, out, timeout):
        out.write_bytes(b"sqlite")
        return out

    monkeypatch.setattr(runner, "export_sqlite", export)
    monkeypatch.setattr(runner, "derive_metrics", lambda database: {"t::test": database.read_bytes()})

    assert runner._derive_nsys_metrics(artifact, nsys="nsys") == {"t::test": b"sqlite"}
    assert sorted(path.name for path in artifact.parent.iterdir()) == ["ovperf-nsys.nsys-rep"]
