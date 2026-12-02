# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run under the target interpreter so unsupported syntax cannot hide in resources."""

from pathlib import Path

import pytest


@pytest.mark.parametrize("package", ["ovperf-remote", "ovperf-multinode"])
def test_package_sources_compile_with_running_interpreter(package):
    root = Path(__file__).parents[3] / "packages" / package / "src"
    for source in sorted(root.rglob("*.py")):
        compile(source.read_bytes(), str(source), "exec")
