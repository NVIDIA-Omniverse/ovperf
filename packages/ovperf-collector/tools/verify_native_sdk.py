# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile and run C/C++ consumers using only a relocated installed-wheel SDK."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess


def verify(package: Path, work: Path, generator: str | None = None, msvc: bool = False) -> None:
    package, work = package.resolve(), work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    relocated = work / "relocated package" / "ovperf_collector"
    if relocated.exists():
        shutil.rmtree(relocated)
    shutil.copytree(package, relocated)
    sdk = relocated / "sdk"
    if not (sdk / "lib/cmake/ovperf_collector/ovperf_collectorConfig.cmake").is_file():
        raise ValueError("Installed wheel does not contain the native SDK")
    source = Path(__file__).parent / "native_sdk_consumer"
    build = work / "consumer-build"
    command = ["cmake", "-S", str(source), "-B", str(build), f"-DCMAKE_PREFIX_PATH={sdk}",
               f"-DOVPC_EXPECT_PACKAGE_ROOT={relocated}", "-DCMAKE_BUILD_TYPE=Release"]
    if generator:
        command.extend(["-G", generator])
    if msvc:
        command.extend(["-A", "x64", "-DOVPC_REQUIRE_MSVC=ON"])
    environment = dict(os.environ)
    for name in ("OVPC_LIBRARY", "PYTHONPATH", "PYTHONHOME", "CC", "CXX"):
        environment.pop(name, None)
    for args in (command, ["cmake", "--build", str(build), "--config", "Release", "--parallel", "2"],
                 ["ctest", "--test-dir", str(build), "-C", "Release", "--output-on-failure", "--no-tests=error"]):
        subprocess.run(args, check=True, env=environment)
    report = json.loads((build / "sdk-c.json").read_text(encoding="utf-8"))
    if not report:
        raise ValueError("The native SDK consumer did not export a report")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--generator")
    parser.add_argument("--msvc", action="store_true")
    args = parser.parse_args()
    package = args.package_root
    if package is None:
        spec = importlib.util.find_spec("ovperf_collector")
        if spec is None or not spec.origin:
            parser.error("Install the collector wheel or specify --package-root")
        package = Path(spec.origin).parent
    verify(package, args.work_dir, args.generator, args.msvc)


if __name__ == "__main__":
    main()
