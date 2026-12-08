# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures.

Every test that starts the sampler must stop it: the collector is process
global by design, so a leaked run makes the next test's init() a no-op and the
failure then lands somewhere unrelated.
"""

from __future__ import annotations

import pytest

import ovperf_collector


@pytest.fixture
def collector(request):
    """A running collector, torn down whatever the test does."""
    ovperf_collector.shutdown()
    assert ovperf_collector.init("pytest", sample_hz=50.0, **getattr(request, "param", {})) == ovperf_collector.OK
    try:
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        yield ovperf_collector
    finally:
        ovperf_collector.shutdown()


@pytest.fixture
def hardware():
    return ovperf_collector.hardware_info()
