# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bundled YATP is independent of external packages; a damaged install still fails safely."""
import sys

import pytest

from ovperf.multinode import spans


@pytest.fixture
def no_yatp(monkeypatch):
    package = "ovperf.multinode._vendor.yatp"
    for name in [n for n in sys.modules if n == package or n.startswith(package + ".")] + [package]:
        monkeypatch.setitem(sys.modules, name, None)  # An import of it now fails, as if it were not installed.


def test_a_run_without_yatp_records_no_lanes_and_says_why(tmp_path, no_yatp):
    (tmp_path / "app").mkdir()
    (tmp_path / "app/app.stderr.log").write_text("[app-op] name=Tick sim_time_ns=0 mono_start_ns=10000000000 1.000 ms\n")
    shared = {"domain": "app", "reference": "app", "offset_ns": 0, "uncertainty_ns": 0, "basis": "reference host", "kind": "shared"}
    telemetry = {"window": {"start_s": 10.0, "end_s": 11.0}, "hosts": [{"id": "app", "alignment": shared}]}
    lanes, warnings = spans.span_document(tmp_path, {"app": ["app"]}, telemetry, {}, prefix="demo", repetition=1, write_chunk=None)
    assert lanes is None and warnings == [spans.YATP_MISSING]


def test_samples_measuring_yatp_spans_fail_early_without_it(no_yatp):
    assert not spans.yatp_available()
    with pytest.raises(ImportError, match="reinstall ovperf-multinode"):
        spans.require_yatp()
    with pytest.raises(ImportError, match="reinstall ovperf-multinode"):
        spans.yatp_spans("[app-op] name=Tick sim_time_ns=0 mono_start_ns=1 1.000 ms")


def test_relink_without_yatp_leaves_the_stored_lanes_alone(tmp_path, no_yatp, capsys):
    from ovperf.multinode import relink

    timeline, chunk = tmp_path / "demo-timeline-1.json", tmp_path / "demo-spans-1-1.json"
    timeline.write_text('{"spans": {"chunks": [{"artifact": "demo-spans-1-1.json"}]}}')
    chunk.write_text('{"spans": []}')
    with pytest.raises(ImportError, match="reinstall ovperf-multinode"):
        relink.relink(timeline, {"demo": object()})
    assert relink.main([str(tmp_path)], {"demo": object()}, "usage") == 1
    assert capsys.readouterr().err.strip() == spans.YATP_MISSING
    assert timeline.read_text() == '{"spans": {"chunks": [{"artifact": "demo-spans-1-1.json"}]}}' and chunk.is_file()


def test_bundled_yatp_works_without_external_yatp(monkeypatch):
    for name in ("yatp", "yatp.report", "yatp.links"):
        monkeypatch.setitem(sys.modules, name, None)
    assert spans.yatp_available()
    spans.require_yatp()
    records = spans.yatp_spans("[app-op] name=Tick sim_time_ns=0 mono_start_ns=1 1.000 ms")
    assert len(records) == 1 and records[0]["name"] == "Tick"
    assert spans._yatp("links").__name__ == "ovperf.multinode._vendor.yatp.links"


def test_bundled_yatp_files_match_the_recorded_source():
    assert spans.yatp_linker().endswith(" (vendored)")
