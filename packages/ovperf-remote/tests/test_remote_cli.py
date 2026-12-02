# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from ovperf.remote_cli import _parse_dotenv_line


@pytest.mark.parametrize("name", ["NAMEé", "NAME١", "NＡME", "1NAME"])
def test_dotenv_rejects_non_ascii_or_invalid_names(name):
    assert _parse_dotenv_line(f"{name}=value") is None


def test_dotenv_keeps_ascii_names_and_quoted_values():
    assert _parse_dotenv_line("export _NAME_1='some value' # comment") == ("_NAME_1", "some value")
