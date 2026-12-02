# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_REPORT_DIR = Path("ovperf-results")
JsonScalar = str | int | float | bool | None


@dataclass(frozen=True)
class PerfMetric:
    name: str
    value: JsonScalar
    unit: str | None = None
    source: str = "test"
    description: str | None = None

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "name": self.name,
            "value": self.value,
            "source": self.source,
        }
        if self.unit:
            data["unit"] = self.unit
        if self.description:
            data["description"] = self.description
        return data


@dataclass(frozen=True)
class PerfArtifact:
    name: str
    path: str
    source: str = "test"
    mime_type: str | None = None
    description: str | None = None

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "name": self.name,
            "path": self.path,
            "source": self.source,
        }
        if self.mime_type:
            data["mime_type"] = self.mime_type
        if self.description:
            data["description"] = self.description
        return data


def datetime_to_utc_iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_report_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def utc_now_iso() -> str:
    return datetime_to_utc_iso(datetime.now(timezone.utc))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` as JSON to ``path``, atomically.

    A plain ``write_text`` truncates first and fills after, so a process killed
    mid-write — or a full disk — leaves a zero-byte or half-written file where a
    readable one used to be, and every reader that parses it (report collection,
    run retention) then fails on it. Writing a sibling temp file and renaming
    means readers see either the old bytes or the new ones.
    """
    _write_json_file(path, payload)


def _write_json_file(path: Path, payload: dict[str, Any]) -> os.stat_result:
    path.parent.mkdir(parents=True, exist_ok=True)
    # NaN and infinities are not JSON: strict readers reject the whole file.
    text = json.dumps(_finite(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"
    return _atomic_write_text(path, text)


def _finite(value: Any) -> Any:
    """``value`` with every non-finite float replaced by None (JSON null)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def _atomic_write_text(path: Path, text: str) -> os.stat_result:
    # A private sibling directory prevents planted temp symlinks and keeps file
    # permissions governed by umask for a new file; a file being replaced keeps
    # its own mode, so a report someone made private stays private.
    try:
        info = os.lstat(path)
        mode = stat.S_IMODE(info.st_mode) if stat.S_ISREG(info.st_mode) else None
    except OSError:
        mode = None
    with tempfile.TemporaryDirectory(prefix=".ovperf-", dir=path.parent) as directory:
        tmp = Path(directory) / "payload"
        with tmp.open("x", encoding="utf-8") as stream:
            stream.write(text)
        if mode is not None:
            os.chmod(tmp, mode)
        written = tmp.stat()
        os.replace(tmp, path)
        return written


def _history_binding(report: Path, history_dir: Path) -> Path:
    # The capture and benchmark processes share this directory through the CLI.
    # Reports from different output paths may share one history directory.
    primary = report.parent.resolve() / report.name
    key = hashlib.sha256(os.fsencode(os.path.normcase(primary))).hexdigest()
    return history_dir / f".ovperf-history-{key}"


def _file_identity(info: os.stat_result) -> list[int]:
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def write_report_copies(report: Path, payload: dict[str, Any], history: Path | None) -> None:
    """Record the producer-selected history name and the two files it wrote."""
    primary = _write_json_file(report, payload)
    if history is not None:
        copy = _write_json_file(history, payload)
        write_json(
            _history_binding(report, history.parent),
            {"name": history.name, "primary": _file_identity(primary), "copy": _file_identity(copy)},
        )


def recorded_history(report: Path, primary: os.stat_result, history_dir: Path | None) -> Path | None:
    """Find a history copy using the configured directory and writer's receipt."""
    if history_dir is None:
        return None
    try:
        binding = _history_binding(report, history_dir)
        info = binding.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 4096:
            return None
        with binding.open("rb") as stream:
            record = json.loads(stream.read(4096))
        if not isinstance(record, dict) or record.get("primary") != _file_identity(primary):
            return None
        name = record.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+\.json", name):
            return None
        history = history_dir.resolve() / name
        copy = history.lstat()
        if stat.S_ISREG(copy.st_mode) and record.get("copy") == _file_identity(copy):
            return history
    except (OSError, ValueError, RecursionError):
        pass
    return None


def history_report_path(history_dir: Path, payload: dict[str, Any]) -> Path:
    created_at = str(payload.get("created_at") or utc_now_iso())
    commit_sha = payload.get("commit_sha")
    # A commit label can be any text (--measured-commit); keep it one name.
    short_sha = _safe_path_part(str(commit_sha)[:12]) if commit_sha else "unknown"
    timestamp = _safe_path_part(created_at)
    return history_dir / f"{timestamp}-{short_sha}.json"


def _safe_path_part(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-")
    return name or "report"
