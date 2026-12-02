# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The installed package gives every sample's tests ``--multinode-config`` and its config fixture."""
from importlib.metadata import entry_points
import subprocess
import sys

RECIPE = """from ovperf.multinode.config import ConfigError

def load_config(path):
    if path.read_text() != "ok":
        raise ConfigError(f"{path.name}: not a config")
    return path.read_text()
"""
TEST = """def test_sample(demo_config):
    assert demo_config == "ok"
"""


def run(tmp_path, *args):
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:pqm", "-rs",
                           "--rootdir", str(tmp_path), str(tmp_path / "test_demo.py"), *args],
                          cwd=tmp_path, capture_output=True, text=True, timeout=120)


def test_the_option_is_registered_through_the_pytest11_entry_point():
    assert any(ep.value == "ovperf.multinode.pytest_plugin" for ep in entry_points(group="pytest11"))


def test_a_sample_conftest_is_one_fixture_line(tmp_path):
    (tmp_path / "demo_recipe.py").write_text(RECIPE)
    (tmp_path / "conftest.py").write_text('from ovperf.multinode.pytest_plugin import config_fixture\n\n'
                                          'demo_config = config_fixture("demo_config", "demo_recipe")\n')
    (tmp_path / "test_demo.py").write_text(TEST)
    (tmp_path / "good.json").write_text("ok")
    (tmp_path / "bad.json").write_text("no")
    skipped = run(tmp_path)
    assert skipped.returncode == 0 and "1 skipped" in skipped.stdout and "explicit --multinode-config" in skipped.stdout
    assert run(tmp_path, "--multinode-config", str(tmp_path / "good.json")).returncode == 0
    rejected = run(tmp_path, "--multinode-config", str(tmp_path / "bad.json"))
    assert rejected.returncode == 1 and "UsageError: bad.json: not a config" in rejected.stdout
