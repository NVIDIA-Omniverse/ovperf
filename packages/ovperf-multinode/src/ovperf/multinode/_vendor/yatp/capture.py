# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Atomic capture status publication; capture orchestration stays with callers."""

import json
import os
from pathlib import Path, PurePosixPath
import tempfile


def declared_artifact(capture_dir: Path, artifact):
    """Resolve only relative artifacts contained in their capture directory."""
    if not isinstance(artifact, dict) or not isinstance(artifact.get("path"), str):
        return None
    relative = PurePosixPath(artifact["path"])
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        return None
    resolved = (capture_dir / relative).resolve()
    if not resolved.is_relative_to(capture_dir.resolve()) or not resolved.is_file():
        return None
    return resolved


def write_capture(capture_dir: Path, *, id: str, title: str, state: str,
                  started_at: str, elapsed_s: float, latest_anchor=None,
                  latest_sim_time_ns=None, artifacts=(), completed_at=None,
                  error=None, live_view=None) -> Path:
    """Replace capture.json with caller-supplied state using an adjacent temp file.

    Use UTC ISO timestamps. Terminal states supply completed_at; failed also
    supplies a nonempty error. Artifact paths are relative to capture_dir.
    """
    capture_dir = Path(capture_dir)
    capture_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": "yatp-capture-v1", "id": id, "title": title, "state": state,
                "started_at": started_at, "elapsed_s": elapsed_s,
                "latest_anchor": latest_anchor, "latest_sim_time_ns": latest_sim_time_ns,
                "artifacts": list(artifacts)}
    if live_view is not None:
        manifest["live_view"] = live_view
    if state != "running":
        manifest["completed_at"] = completed_at
    if state == "failed":
        manifest["error"] = error
    return write_json(capture_dir / "capture.json", manifest)


def write_json(path: Path, data) -> Path:
    """Publish JSON through an adjacent temporary file and atomic replacement."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.stem}-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path
