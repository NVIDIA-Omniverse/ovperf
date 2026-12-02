# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import pytest

from ovperf.recording import PerfRecorder, safe_name


def test_safe_name_uses_artifact_fallback_for_empty_result() -> None:
    assert safe_name("///") == "artifact"


def test_record_metric_rejects_empty_names(tmp_path) -> None:
    recorder = _recorder(tmp_path)

    with pytest.raises(ValueError, match="metric name"):
        recorder.record_metric("", 1)


def test_record_metric_rejects_non_scalar_values(tmp_path) -> None:
    recorder = _recorder(tmp_path)

    with pytest.raises(TypeError, match="JSON scalar"):
        recorder.record_metric("sample", {"not": "scalar"})


def test_record_artifact_writes_bytes_and_reports_relative_path(tmp_path) -> None:
    recorder = _recorder(tmp_path)

    artifact_path = recorder.record_artifact("binary/artifact", content=b"payload")

    assert artifact_path.read_bytes() == b"payload"
    assert recorder.artifacts[0].name == "binary/artifact"
    assert recorder.artifacts[0].path == "artifacts/test_node/binary_artifact.txt"


def test_record_artifact_accepts_existing_external_path(tmp_path) -> None:
    recorder = _recorder(tmp_path)
    external_path = tmp_path / "external.txt"
    external_path.write_text("external", encoding="utf-8")

    recorded_path = recorder.record_artifact("external", path=external_path)

    assert recorded_path == external_path.resolve()
    assert recorder.artifacts[0].path == external_path.resolve().as_posix()


def test_set_measured_repo_accepts_explicit_commit_metadata(tmp_path) -> None:
    recorder = _recorder(tmp_path)

    recorder.set_measured_repo(
        "example-org/example-project",
        commit_sha="e" * 40,
        branch="feature",
        path=tmp_path / "checkout",
        source="agentic_handoff",
    )

    assert recorder.measured_repo == "example-org/example-project"
    assert recorder.measured_commit_sha == "e" * 40
    assert recorder.measured_branch == "feature"
    assert recorder.measured_path == (tmp_path / "checkout").as_posix()
    assert recorder.measured_source == "agentic_handoff"


def test_record_artifact_rejects_empty_names(tmp_path) -> None:
    recorder = _recorder(tmp_path)

    with pytest.raises(ValueError, match="artifact name"):
        recorder.record_artifact("", content="content")


def test_record_artifact_requires_exactly_one_source(tmp_path) -> None:
    recorder = _recorder(tmp_path)

    with pytest.raises(ValueError, match="exactly one"):
        recorder.record_artifact("missing-source")
    with pytest.raises(ValueError, match="exactly one"):
        recorder.record_artifact("too-many-sources", path=tmp_path, content="content")


def test_record_artifact_rejects_missing_files(tmp_path) -> None:
    recorder = _recorder(tmp_path)

    with pytest.raises(FileNotFoundError):
        recorder.record_artifact("missing-file", path=tmp_path / "missing.txt")


def test_record_tool_version_collects_and_ignores_empty(tmp_path) -> None:
    recorder = _recorder(tmp_path)

    recorder.record_tool_version("ovrtx", "110.1.0.273788")
    recorder.record_tool_version("ignored", None)
    recorder.record_tool_version("", "1.0")

    assert recorder.tool_versions == {"ovrtx": "110.1.0.273788"}


def _recorder(tmp_path: Path) -> PerfRecorder:
    report_dir = tmp_path / "results"
    return PerfRecorder(
        nodeid="test/node",
        artifact_dir=report_dir / "artifacts" / "test_node",
        report_dir=report_dir,
    )


@pytest.mark.parametrize("filename", ["../escape.txt", "nested/../../escape.txt", "/tmp/absolute.txt"])
def test_record_artifact_keeps_files_inside_the_artifact_folder(tmp_path, filename) -> None:
    recorder = _recorder(tmp_path)

    with pytest.raises(ValueError, match="inside the test's artifact folder"):
        recorder.record_artifact("note", content="x", filename=filename)

    assert not (tmp_path / "escape.txt").exists()
    assert recorder.artifacts == []


@pytest.mark.parametrize("filename", [
    "/tmp/absolute.txt", "\\rooted.txt", "C:drive-relative.txt", "C:\\absolute.txt",
    "\\\\server\\share\\file.txt", "nested\\..\\..\\escape.txt",
])
def test_artifact_names_rooted_on_windows_are_refused(filename) -> None:
    # On Windows "/x" and "\\x" are neither absolute nor drive-qualified, yet
    # joining them to the artifact folder leaves it.
    from pathlib import PureWindowsPath

    from ovperf.recording import _artifact_relative_path

    with pytest.raises(ValueError, match="inside the test's artifact folder"):
        _artifact_relative_path(filename, PureWindowsPath)


def test_artifact_relative_path_keeps_nested_names() -> None:
    from pathlib import PurePosixPath, PureWindowsPath

    from ovperf.recording import _artifact_relative_path

    assert _artifact_relative_path("nested/note.txt", PureWindowsPath) == PureWindowsPath("nested", "note.txt")
    assert _artifact_relative_path("nested/note.txt", PurePosixPath) == PurePosixPath("nested", "note.txt")


def test_record_artifact_accepts_a_nested_relative_filename(tmp_path) -> None:
    recorder = _recorder(tmp_path)

    path = recorder.record_artifact("note", content="x", filename="nested/note.txt")

    assert path.read_text(encoding="utf-8") == "x"
