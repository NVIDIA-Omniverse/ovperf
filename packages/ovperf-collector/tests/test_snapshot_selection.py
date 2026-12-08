# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A snapshot's selection lists the opt-in node CPU and MIG memory metrics only when they are enabled.

Every snapshot carries the selection. A reader that keeps snapshots parses and holds each entry, so two
entries that are disabled by default must not grow every default snapshot.
"""

from __future__ import annotations

import ovperf_collector as collector
import pytest

NODE = "cpu.node.utilization_ratio"
MIG = "gpu.mig.memory.used_bytes"
OPT_IN = {NODE, MIG}


def _selection(**kwargs) -> dict:
    collector.shutdown()
    assert collector.init(**kwargs) == collector.OK
    try:
        return collector.snapshot(mode="latest")["selection"]
    finally:
        collector.shutdown()


def _catalog() -> set[str]:
    return {entry["name"] for entry in collector.available_metrics()}


def test_the_opt_in_metrics_stay_in_the_catalog_and_disabled_by_default():
    catalog = {entry["name"]: entry for entry in collector.available_metrics()}
    assert OPT_IN <= set(catalog)
    assert not any(catalog[name]["default_enabled"] for name in OPT_IN)


@pytest.mark.parametrize("options", [{}, {"metrics": {}}, {"gpu": False}])
def test_a_default_snapshot_lists_every_other_catalog_metric(options):
    assert set(_selection(**options)) == _catalog() - OPT_IN


def test_an_enabled_opt_in_metric_is_listed_with_its_rate():
    selection = _selection(metrics={NODE: True, MIG: {"enabled": True, "hz": 5}})
    assert selection[NODE] == {"enabled": True, "hz": 10}
    assert selection[MIG] == {"enabled": True, "hz": 5}
    assert set(selection) == _catalog()


def test_enabling_one_opt_in_metric_lists_only_that_one():
    selection = _selection(gpu=False, metrics={NODE: True})
    assert selection[NODE]["enabled"] is True
    assert MIG not in selection


def test_a_rate_alone_does_not_list_an_opt_in_metric():
    assert NODE not in _selection(metrics={NODE: {"hz": 3}})


def test_the_mig_metric_stays_unlisted_without_gpu_sampling():
    assert MIG not in _selection(gpu=False, metrics={MIG: True})


def test_the_wildcard_lists_both_opt_in_metrics():
    selection = _selection(metrics={"*": True})
    assert all(selection[name]["enabled"] for name in OPT_IN)
