# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the same installed-wheel contract on a Windows x64, Linux x64 or Linux
ARM64 host with NVIDIA GPUs.

It needs Python 3.11 or newer and, outside a Git checkout, --revision.
GPU discovery, skipped tests and incomplete matrix results are failures. Linux
fault injection and Nsight tests are not part of this contract. A caller can name test
files of a consumer of this package (--adapter-suite) that must pass with the
common suite, and the source directories they import from (--adapter-path).
Only the standard library is needed to inspect the result artifacts.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET

PLATFORMS = {
    "windows-x64": ("Windows", "x86_64"),
    "linux-x64": ("Linux", "x86_64"),
    "linux-arm64": ("Linux", "aarch64"),
}
COMMON_TESTS = (
    "test_api", "test_binding_discovery", "test_collection", "test_session",
    "test_metric_selection", "test_metric_rates", "test_status_selection",
    "test_export_formats", "test_retention", "test_gpu", "test_gpu_telemetry",
    "test_nvtx", "test_ov_api", "test_release_tools", "test_shutdown_latency",
    "test_unsupported_platform", "test_platform_gpu_contract", "test_concurrency",
)


def read_junit(path: Path, required_modules: set[str]) -> list[str]:
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise ValueError(f"Missing or invalid test report: {path}") from exc
    cases = list(root.iter("testcase"))
    if not cases:
        raise ValueError(f"No tests executed: {path}")
    ids = []
    modules = set()
    for case in cases:
        identifier = f"{case.get('classname', '')}::{case.get('name', '')}"
        if any(case.find(tag) is not None for tag in ("failure", "error", "skipped")):
            raise ValueError(f"Test did not pass: {identifier}")
        modules.update(case.get("classname", "").split("."))
        ids.append(identifier)
    if required_modules - modules:
        raise ValueError(f"Missing test modules: {sorted(required_modules - modules)}")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate test identifiers")
    return sorted(ids)


def validate_host(expected: str, count: int, system: str, machine: str, hardware: dict) -> None:
    arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine.lower(), machine.lower())
    if PLATFORMS.get(expected) != (system, arch):
        raise ValueError(f"Expected {expected}, found {system}/{machine}")
    devices = hardware.get("gpus", [])
    uuids = [device.get("uuid") for device in devices]
    if (not hardware.get("capability", {}).get("nvml") or len(devices) != count
            or not all(uuids) or len(set(uuids)) != count):
        raise ValueError(f"Expected {count} distinct physical GPUs with NVML, found {uuids}")


def compare_results(directory: Path) -> list[dict]:
    results = [json.loads(p.read_text(encoding="utf-8")) for p in directory.rglob("result.json")]
    expected = {(name, count) for name in PLATFORMS for count in (1, 2)}
    keys = [(item.get("platform"), item.get("gpus")) for item in results]
    if set(keys) != expected or len(keys) != len(expected):
        raise ValueError(f"Expected all six platform/GPU combinations, found {keys}")
    first = results[0]
    if not first.get("revision") or not first.get("tests"):
        raise ValueError("Missing revision or executed test identifiers")
    for result in results:
        if result.get("passed") is not True:
            raise ValueError(f"Unsuccessful platform: {result.get('platform')}")
        if result.get("revision") != first["revision"] or result.get("tests") != first["tests"]:
            raise ValueError("Platforms did not test the same revision and common test cases")
    return results


def run_validation(args) -> None:
    root = Path(__file__).resolve().parents[3]
    package = root / "packages/ovperf-collector"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Never leave a successful result from a previous attempt after a failure.
    (output / "result.json").unlink(missing_ok=True)
    env = dict(os.environ)
    for key in ("OVPC_LIBRARY", "PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"

    def run(command, name, *, environment=None):
        print(f"[{name}] {' '.join(map(str, command))}", flush=True)
        log = output / f"{name}.log"
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run(list(map(str, command)), cwd=root, env=environment or env,
                                    stdout=stream, stderr=subprocess.STDOUT)
        print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-18:]), flush=True)
        if result.returncode:
            raise RuntimeError(f"{name} exited {result.returncode}; see {log}")

    build = output / "native"
    run(["cmake", "-S", package, "-B", build, "-G", "Ninja", "-DOVPC_BUILD_BENCH=OFF"], "configure")
    run(["cmake", "--build", build, "--parallel", "2"], "build")
    native_env = {**env, "PATH": str(build) + os.pathsep + env["PATH"]}
    run(["ctest", "--test-dir", build, "--output-on-failure", "--no-tests=error",
         "--output-junit", output / "native.xml"], "native-tests", environment=native_env)
    native_ids = read_junit(output / "native.xml", set())
    common_native = {
        "cpp_selftest", "cpp_standalone", "cpp_library_example", "proc_status_selection", "metric_schedule",
        "cpp_counter_cache_race", "cpp_counter_concurrency", "shutdown_race", "hardware_info_race", "summary_race",
        *{f"collection_contract_{mode}" for mode in (
            "init", "ownership", "snapshots", "scopes", "scopes_full", "callbacks", "race", "restart_anchors"
        )},
    }
    if not common_native <= {name.split("::", 1)[1] for name in native_ids}:
        raise ValueError("The common C/C++ interface tests did not all execute")

    dist = output / "dist"
    run([sys.executable, "-m", "build", "--outdir", dist, package], "package")
    wheels = list(dist.glob("*.whl"))
    expected_tag = {"windows-x64": "win_amd64", "linux-x64": "linux_x86_64", "linux-arm64": "linux_aarch64"}[args.platform]
    if len(wheels) != 1 or not wheels[0].name.endswith(f"-py3-none-{expected_tag}.whl"):
        raise ValueError(f"Expected exactly one native {expected_tag} wheel: {wheels}")
    wheel_env = output / "wheel-env"
    run(["uv", "venv", "--clear", "--python", sys.executable, wheel_env], "clean-environment")
    python = wheel_env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run(["uv", "pip", "install", "--python", python, "--no-deps", wheels[0]], "wheel-install")
    import tomllib
    version = tomllib.loads((package / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    clean_env = dict(env)
    if os.name == "nt":
        clean_env["PATH"] = os.pathsep.join([str(Path(env["SYSTEMROOT"]) / "System32"), env["SYSTEMROOT"]])
    run([python, "-I", package / "tools/verify_installed_wheel.py", "--expected-version", version,
         "--output", output / "installed-wheel.json"], "installed-wheel", environment=clean_env)
    run([python, "-I", package / "tools/verify_native_sdk.py", "--work-dir", output / "installed-sdk"],
        "installed-sdk")
    run(["uv", "pip", "install", "--python", python, "pytest", "psutil", "pyarrow"], "test-dependencies")
    hardware_path = output / "hardware.json"
    # Diagnostic stderr belongs in the log, never in the structured payload.
    run([python, "-I", "-c",
         "import json,sys; from pathlib import Path; import ovperf_collector as pc; "
         "Path(sys.argv[1]).write_text(json.dumps(pc.hardware_info(), indent=2), encoding='utf-8')",
         hardware_path], "hardware")
    hardware = json.loads(hardware_path.read_text(encoding="utf-8"))
    validate_host(args.platform, args.gpus, platform.system(), platform.machine(), hardware)
    run([python, "-I", package / "tools/gpu_check.py"], "gpu-preflight")
    adapters = [path.resolve() for path in args.adapter_suite]
    test_env = dict(env)
    if args.adapter_path:
        test_env["PYTHONPATH"] = os.pathsep.join(str(path.resolve()) for path in args.adapter_path)
    suites = [package / "tests" / f"{name}.py" for name in COMMON_TESTS] + adapters
    run([python, "-m", "pytest", "-q", "--tb=short", "-o", "addopts=", "-o", "xfail_strict=true",
         "--junitxml", output / "common.xml", *suites], "common-tests", environment=test_env)
    tests = read_junit(output / "common.xml", {*COMMON_TESTS, *(path.stem for path in adapters)})
    revision = args.revision or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    result = {"platform": args.platform, "gpus": args.gpus, "passed": True,
              "revision": revision, "tests": tests, "native_tests": native_ids,
              "python": platform.python_version(), "hostname": platform.node(), "version": version}
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: {args.platform}, {args.gpus} GPU(s), {len(tests)} common tests", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--platform", choices=PLATFORMS)
    parser.add_argument("--gpus", type=int, choices=(1, 2))
    parser.add_argument("--output", type=Path, default=Path("collector-platform-results"))
    parser.add_argument("--revision", help="Explicit revision for source copies without Git metadata")
    parser.add_argument("--adapter-suite", type=Path, action="append", default=[],
                        help="A consumer's pytest file that must pass with the common suite (repeatable)")
    parser.add_argument("--adapter-path", type=Path, action="append", default=[],
                        help="A source directory the adapter suites import from (repeatable)")
    args = parser.parse_args()
    if args.compare:
        results = compare_results(args.compare)
        print(f"All {len(results)} platform/GPU combinations passed the same {len(results[0]['tests'])} tests")
    elif args.platform and args.gpus:
        run_validation(args)
    else:
        parser.error("specify --compare or both --platform and --gpus")


if __name__ == "__main__":
    main()
