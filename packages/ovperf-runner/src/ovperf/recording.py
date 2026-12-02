# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path, PurePath

from ._text import clean_optional_text as _clean_optional_text
from .report import JsonScalar, PerfArtifact, PerfMetric


@lru_cache(maxsize=None)
def safe_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return name or "artifact"


def _artifact_relative_path(filename: str, path_type: type[PurePath] = Path) -> PurePath:
    """``filename`` as a path inside a test's artifact folder, else ValueError.

    Any anchored name is refused: an absolute path, a drive ("C:x"), a rooted
    name without a drive ("/x" or "\\x" on Windows) and a UNC share, as well
    as any ".." component. ``path_type`` lets tests check other platforms.
    """
    relative = path_type(filename)
    if relative.anchor or ".." in relative.parts:
        raise ValueError("artifact filename must be a relative path inside the test's artifact folder")
    return relative


class PerfRecorder:
    """Records test-provided metrics and artifacts."""

    def __init__(self, nodeid: str, artifact_dir: Path, report_dir: Path) -> None:
        self.nodeid = nodeid
        self.artifact_dir = artifact_dir
        self.report_dir = report_dir
        self.metrics: list[PerfMetric] = []
        self.artifacts: list[PerfArtifact] = []
        self.tool_versions: dict[str, str] = {}
        self.measured_repo: str | None = None
        self.measured_commit_sha: str | None = None
        self.measured_branch: str | None = None
        self.measured_path: str | None = None
        self.measured_source: str | None = None

    def set_measured_repo(
        self,
        repo: str | Path,
        *,
        commit_sha: str | None = None,
        branch: str | None = None,
        path: str | Path | None = None,
        source: str | None = None,
    ) -> None:
        repo_text = str(repo).strip()
        if not repo_text:
            raise ValueError("measured repo must not be empty")
        self.measured_repo = repo_text
        self.measured_commit_sha = _clean_optional_text(commit_sha)
        self.measured_branch = _clean_optional_text(branch)
        self.measured_path = _clean_optional_text(path)
        self.measured_source = _clean_optional_text(source)

    def record_metric(
        self,
        name: str,
        value: JsonScalar,
        unit: str | None = None,
        *,
        description: str | None = None,
    ) -> None:
        if not name:
            raise ValueError("metric name must not be empty")
        if not isinstance(value, str | int | float | bool) and value is not None:
            raise TypeError("metric value must be a JSON scalar")
        self.metrics.append(
            PerfMetric(
                name=name,
                value=value,
                unit=unit,
                source="test",
                description=description,
            )
        )

    def record_tool_version(self, name: str, version: str | None) -> None:
        """Record the version of a tool/dependency used by the test.

        Surfaced in the report as a per-test ``tool_versions`` map (e.g. the
        ovrtx build a render test ran against) so reports can show what produced
        the numbers. Ignored when name or version is empty.
        """
        if not name or not version:
            return
        self.tool_versions[name] = str(version)

    def record_artifact(
        self,
        name: str,
        *,
        path: str | Path | None = None,
        content: str | bytes | None = None,
        filename: str | None = None,
        mime_type: str | None = None,
        description: str | None = None,
    ) -> Path:
        if not name:
            raise ValueError("artifact name must not be empty")
        if (path is None) == (content is None):
            raise ValueError("provide exactly one of path or content")

        if content is not None:
            relative = _artifact_relative_path(filename) if filename else Path(f"{safe_name(name)}.txt")
            artifact_path = self.artifact_dir / relative
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                artifact_path.write_bytes(content)
            else:
                artifact_path.write_text(content, encoding="utf-8")
        else:
            artifact_path = Path(path).expanduser().resolve()
            if not artifact_path.exists():
                raise FileNotFoundError(artifact_path)

        self.artifacts.append(
            PerfArtifact(
                name=name,
                path=self._report_path(artifact_path),
                source="test",
                mime_type=mime_type,
                description=description,
            )
        )
        return artifact_path

    def _report_path(self, artifact_path: Path) -> str:
        try:
            return artifact_path.resolve().relative_to(self.report_dir.resolve()).as_posix()
        except ValueError:
            return artifact_path.as_posix()
