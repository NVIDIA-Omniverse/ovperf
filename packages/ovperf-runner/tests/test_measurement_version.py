# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

from ovperf.measurement_version import (
    MeasurementVersion,
    measurement_version_for,
    parse_changelog,
    validate,
)


def _tree(tmp_path, shared="", **per_library):
    libs = tmp_path / "perf" / "ovlibs"
    for name, text in per_library.items():
        (libs / name).mkdir(parents=True, exist_ok=True)
        (libs / name / "test_a.py").write_text("")
        if text is not None:
            (libs / name / "MEASUREMENT_CHANGELOG.md").write_text(text)
    if shared:
        (libs.parent / "MEASUREMENT_CHANGELOG.md").write_text(shared)
    return libs


def test_omni_simulation_samples_are_versioned_like_libraries(tmp_path):
    """tests/perf/omni_simulation/<sample>/ carries its own changelog, read with the shared one; validate covers both trees."""
    libs = _tree(tmp_path, shared="## ovrtx v1 -- Baseline\n", ovrtx="")
    sample = tmp_path / "perf" / "omni_simulation" / "my_sample"
    sample.mkdir(parents=True)
    (sample / "test_my_sample.py").write_text("")
    (sample / "MEASUREMENT_CHANGELOG.md").write_text("## my_sample v1 -- Baseline\n\n## my_sample v2 -- Changed\n")
    assert measurement_version_for(sample / "test_my_sample.py") == MeasurementVersion("my_sample", 2)
    assert measurement_version_for(tmp_path / "perf" / "test_elsewhere.py") is None
    assert validate(libs, sample.parent) == []
    (sample / "MEASUREMENT_CHANGELOG.md").write_text("## my_sample v2 -- Changed\n")
    assert validate(libs, sample.parent) == ["my_sample is missing versions v1", "my_sample has no v1 baseline entry"]


def test_parse_multi_library_heading_and_ignores_prose(tmp_path):
    path = tmp_path / "c.md"
    path.write_text("# Title\n\n## Notes\n\n## ovrtx v3, ovstage v2 — Shared change\n")
    entries = parse_changelog(path)
    assert [(e.library, e.version, e.title) for e in entries] == [
        ("ovrtx", 3, "Shared change"),
        ("ovstage", 2, "Shared change"),
    ]


@pytest.mark.parametrize("heading, expected", [
    ("## lib.name-1 v١, sil_sample v2 : Shared", [("lib.name-1", 1, "Shared"), ("sil_sample", 2, "Shared")]),
    ("## lib v1", [("lib", 1, "")]),
    ("## lib v1 ---–—: title", [("lib", 1, "title")]),
    ("## lib v1,", []),
    ("## lib v1 prose", []),
    ("## líb v1 -- title", []),
    ("### lib v1 -- title", []),
])
def test_heading_grammar_preserves_unicode_versions_and_ascii_library_names(tmp_path, heading, expected):
    path = tmp_path / "changelog.md"
    path.write_text(heading, encoding="utf-8")
    assert [(e.library, e.version, e.title) for e in parse_changelog(path)] == expected


def test_validate_reads_shared_changelog_once_across_duplicate_directories(tmp_path):
    libs = _tree(tmp_path, shared="## ovrtx v1 -- Baseline\n", ovrtx="")
    samples = libs.parent / "omni_simulation"
    samples.mkdir()
    assert validate(libs, samples, libs) == []


def test_malformed_heading_is_ignored_before_version_integer_conversion(tmp_path):
    path = tmp_path / "changelog.md"
    path.write_text("## lib v" + "1" * 5000 + " invalid trailing prose", encoding="utf-8")
    assert parse_changelog(path) == []


def test_long_heading_pair_list_is_parsed_or_rejected_as_a_whole(tmp_path):
    path = tmp_path / "changelog.md"
    versions = ", ".join(f"lib_{index} v1" for index in range(1000))
    path.write_text("## " + versions + " -- Shared", encoding="utf-8")
    assert len(parse_changelog(path)) == 1000
    path.write_text("## " + versions + " invalid trailing prose", encoding="utf-8")
    assert parse_changelog(path) == []


def test_version_is_highest_across_shared_and_library_files(tmp_path):
    libs = _tree(
        tmp_path,
        shared="## ovrtx v1, ovstage v1 -- Baseline\n## ovrtx v2, ovstage v2 -- Both\n",
        ovrtx="## ovrtx v3 -- Only ovrtx\n",
        ovstage=None,
    )
    assert measurement_version_for(libs / "ovrtx" / "test_a.py") == MeasurementVersion("ovrtx", 3)
    assert measurement_version_for(libs / "ovstage" / "test_a.py") == MeasurementVersion("ovstage", 2)


def test_library_without_entries_is_baseline_and_no_changelog_is_unversioned(tmp_path):
    libs = _tree(tmp_path, shared="## ovstage v1 -- Baseline\n", ovrtx=None)
    assert measurement_version_for(libs / "ovrtx" / "test_a.py") == MeasurementVersion("ovrtx", 1)
    bare = _tree(tmp_path / "other", ovrtx=None)
    assert measurement_version_for(bare / "ovrtx" / "test_a.py") is None
    assert measurement_version_for(tmp_path / "elsewhere.py") is None
    assert measurement_version_for(None) is None


def test_validate_flags_duplicate_versions(tmp_path):
    libs = _tree(
        tmp_path,
        shared="## ovrtx v1 -- Baseline\n## ovstage v2 -- No baseline\n",
        ovrtx="## ovrtx v3 -- Skipped v2\n## ovrtx v3 -- Again\n",
    )
    problems = validate(libs)
    assert "ovrtx v3 is defined 2 times" in problems


def test_validate_flags_version_gaps(tmp_path):
    libs = _tree(
        tmp_path,
        shared="## ovrtx v1 -- Baseline\n## ovstage v2 -- No baseline\n",
        ovrtx="## ovrtx v3 -- Skipped v2\n## ovrtx v3 -- Again\n",
    )
    problems = validate(libs)
    assert "ovrtx is missing versions v2" in problems


def test_validate_flags_missing_baseline(tmp_path):
    libs = _tree(
        tmp_path,
        shared="## ovrtx v1 -- Baseline\n## ovstage v2 -- No baseline\n",
        ovrtx="## ovrtx v3 -- Skipped v2\n## ovrtx v3 -- Again\n",
    )
    problems = validate(libs)
    assert "ovstage has no v1 baseline entry" in problems


def test_runner_version_is_read_from_the_packaged_changelog(tmp_path, monkeypatch):
    from ovperf import measurement_version as mv

    changelog = tmp_path / "MEASUREMENT_CHANGELOG.md"
    changelog.write_text("## runner v1 -- Baseline\n## runner v2 -- Window change\n")
    monkeypatch.setattr(mv, "RUNNER_CHANGELOG", changelog)
    assert mv.runner_version() == 2
    monkeypatch.setattr(mv, "RUNNER_CHANGELOG", tmp_path / "missing.md")
    assert mv.runner_version() == 1


def test_validate_covers_the_runner_changelog(tmp_path, monkeypatch):
    from ovperf import measurement_version as mv

    changelog = tmp_path / "MEASUREMENT_CHANGELOG.md"
    changelog.write_text("## runner v1 -- Baseline\n## runner v3 -- Skipped v2\n")
    monkeypatch.setattr(mv, "RUNNER_CHANGELOG", changelog)
    assert "runner is missing versions v2" in mv.validate(_tree(tmp_path, ovrtx=None))


def test_collector_version_reads_the_runners_collector_changelog(tmp_path, monkeypatch):
    from ovperf import measurement_version as mv

    changelog = tmp_path / "COLLECTOR_MEASUREMENT_CHANGELOG.md"
    monkeypatch.setattr(mv, "COLLECTOR_CHANGELOG", changelog)
    monkeypatch.setattr(mv, "_collector_installed", lambda: True)
    # No changelog entries yet: baseline.
    assert mv.collector_version() == 1
    changelog.write_text("## collector v1 -- Baseline\n## collector v2 -- New windowing\n")
    assert mv.collector_version() == 2


def test_collector_version_is_none_when_not_installed(monkeypatch):
    from ovperf import measurement_version as mv

    monkeypatch.setattr(mv, "_collector_installed", lambda: False)
    assert mv.collector_version() is None
