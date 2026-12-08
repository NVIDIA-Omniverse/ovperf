# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional build dependencies must not create skips in hardware-only runs."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest


@pytest.mark.parametrize("marker", ["gpu", "nsys"])
def test_hardware_selection_does_not_skip_unselected_distribution_tests(tmp_path, marker):
    shutil.copyfile(
        Path(__file__).with_name("test_build_distribution.py"),
        tmp_path / "test_build_distribution.py",
    )
    # Exercise pytest's real selection with setuptools absent, regardless of
    # whether the parent environment has the distribution build dependencies.
    (tmp_path / "conftest.py").write_text(
        "import sys\nsys.modules['setuptools'] = None\n", encoding="utf-8")
    (tmp_path / "test_selected.py").write_text(
        f"import pytest\n@pytest.mark.{marker}\ndef test_selected():\n    pass\n",
        encoding="utf-8",
    )
    configuration = tmp_path / "pytest.ini"
    configuration.write_text("[pytest]\nmarkers =\n    gpu\n    nsys\n", encoding="utf-8")
    report = tmp_path / "results.xml"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-c", str(configuration), "-m", marker,
         "-q", "-rs", f"--junitxml={report}"],
        cwd=tmp_path, text=True, capture_output=True, timeout=30,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": ""},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    suite = next(ET.parse(report).getroot().iter("testsuite"))
    assert int(suite.attrib["skipped"]) == 0, result.stdout
    assert int(suite.attrib["tests"]) == 1, result.stdout
