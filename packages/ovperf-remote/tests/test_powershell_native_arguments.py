# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
import subprocess
import sys

import pytest

from ovperf import remote


@pytest.mark.parametrize("value", ["", "plain", "'", '"', '\\"', '\\\\"a"\\', '"""', "\\leading\\trailing\\"])
def test_native_argument_preserves_legacy_escaping(value):
    expected = re.sub(r'(\\*)"', lambda m: "\\" * (2 * len(m[1]) + 1) + '"', value)
    assert remote._powershell_native_argument(value) == remote._powershell_literal(expected)


def test_native_argument_handles_long_quote_free_backslashes():
    subprocess.run(
        [sys.executable, "-c", "from ovperf.remote import _powershell_native_argument as escape; "
         "value = '\\\\' * 100000; assert escape(value) == chr(39) + value + chr(39)"],
        check=True, timeout=2,
    )


