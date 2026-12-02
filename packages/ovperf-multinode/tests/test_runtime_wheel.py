# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Built existing distributions, normal dependencies, no editable checkout paths."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import zipfile

import pytest

ROOT = Path(__file__).parents[3]
# The host of the legacy symbol server default, as a SHA-256 digest: the check needs no internal host name here.
LEGACY_SYMBOL_HOST_SHA256 = "10d8b1b25585ac682a54f2d346eb3a19c4b84c5ad5d1f9d6749dbb2518682b38"


def command(argv, *, cwd, timeout=120):
    environment = {
        key: value for key, value in os.environ.items()
        if key not in ("PYTHONPATH", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")
    }
    result = subprocess.run(
        argv, cwd=cwd, env=environment, capture_output=True, text=True, timeout=timeout,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result


@pytest.fixture(scope="module")
def installed_runtime(tmp_path_factory):
    root = tmp_path_factory.mktemp("multinode-wheel")
    dist = root / "dist"
    for package in ("ovperf-collector", "ovperf-profile-generator", "ovperf-runner", "ovperf-remote", "ovperf-multinode"):
        command(["uv", "build", "--package", package, "--wheel", "--out-dir", str(dist)], cwd=ROOT)
    command(["uv", "venv", "--python", "3.13", str(root / "venv")], cwd=root)
    python = root / ("venv/Scripts/python.exe" if os.name == "nt" else "venv/bin/python")
    command(
        ["uv", "pip", "install", "--python", str(python), *map(str, sorted(dist.glob("*.whl")))],
        cwd=root,
    )
    return root, python


def test_wheels_do_not_reuse_legacy_runner_symbol_path(installed_runtime):
    root, _ = installed_runtime
    for wheel in (root / "dist").glob("*.whl"):
        with zipfile.ZipFile(wheel) as archive:
            # Uninstalling published runner 0.1.3 deletes this old shared path.
            assert "ovperf/ovstage_symbols.py" not in archive.namelist(), wheel.name
            if wheel.name.startswith("ovperf_profile_generator-"):
                assert "ovperf/ovstage_symbols/__init__.py" in archive.namelist()
                helper = archive.read("ovperf/ovstage_symbols/__init__.py")
                assert b"OVPERF_SYMBOL_SERVER_URL" in helper
            for name in archive.namelist():
                # The legacy symbol server default never ships: no symbols.<...> host in any file is that host.
                hosts = re.findall(rb"symbols(?:\.[a-z0-9-]+)+", archive.read(name).lower())
                assert LEGACY_SYMBOL_HOST_SHA256 not in {hashlib.sha256(host).hexdigest() for host in hosts}, (wheel.name, name)


def test_multinode_wheel_contains_shared_resources_and_no_benchmark_code(installed_runtime):
    root, python = installed_runtime
    command([str(python), "-I", "-c", """
import sys
from importlib import metadata, util
from importlib.resources import files
from ovperf.multinode.coordination import RunSession
from ovperf.ovstage_symbols import prepare_ovstage_symbols
from ovperf.profile_symbols import resolve_report
assert callable(prepare_ovstage_symbols) and callable(resolve_report)
# Coordination reuses ovperf.remote's SSH helpers; workload recipes stay outside.
assert 'ovperf.remote' in sys.modules and 'omni_simulation' not in sys.modules
installed = {dist.metadata['Name'] for dist in metadata.distributions()}
assert {'ovperf-multinode', 'ovperf-remote', 'ovperf-runner', 'ovperf-profile-generator', 'ovperf-collector', 'pytest'} <= installed
assert not {'ovperf-runtime', 'ovperf-workloads'} & installed
assert util.find_spec('ovperf.workloads') is None
assert util.find_spec('omni_simulation') is None
for name in ('_coordination_node.py', 'measurements.py', '_collector_launcher.c'):
    assert files('ovperf.multinode').joinpath(name).is_file()
assert util.find_spec('ovperf.runtime') is None
remote_files = {str(path).replace(chr(92), '/') for path in metadata.files('ovperf-remote')}
assert not any(path.endswith(('/coordination.py', '/_coordination_node.py', '/measurements.py', '/_collector_launcher.c')) for path in remote_files)
multinode_files = {str(path).replace(chr(92), '/') for path in metadata.files('ovperf-multinode')}
assert not any('/sil/' in path or '/workloads/' in path for path in remote_files | multinode_files)
"""], cwd=root)
