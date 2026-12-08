# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native JSON preserves values and the application's numeric locale."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest


def test_json_with_decimal_comma_locale():
    script = textwrap.dedent('''
        import locale
        import ovperf_collector as collector

        for name in ("en_DK.UTF-8", "en_DK.utf8", "de_DE.UTF-8", "fr_FR.UTF-8",
                     "German_Germany.1252", "French_France.1252"):
            try:
                locale.setlocale(locale.LC_NUMERIC, name)
            except locale.Error:
                continue
            if locale.localeconv()["decimal_point"] != ".":
                break
        else:
            raise SystemExit(77)
        original = locale.setlocale(locale.LC_NUMERIC)
        assert collector.init(gpu=False, gpm=False, nvtx=False, metrics={"*": False}) == collector.OK
        try:
            slot = collector.metric("locale.fraction")
            assert collector.start_collection() == collector.OK
            collector.record(slot, 1.5)
            assert collector.stop_collection() == collector.OK
            assert collector.summary()["locale.fraction"]["mean"] == 1.5
            series = next(s for s in collector.run()["series"] if s["name"] == "locale.fraction")
            assert series["v"] == [1.5]
            assert locale.setlocale(locale.LC_NUMERIC) == original
        finally:
            collector.shutdown()
    ''')
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    if result.returncode == 77:
        pytest.skip("no decimal-comma locale installed")
    assert result.returncode == 0, result.stdout + result.stderr
