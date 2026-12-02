# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Windows sampling capture for benchmarks that launch a native subprocess."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

from .capture import CaptureSetupError


CAPTURE_SUPERLUMINAL_ENV = "OVPERF_CAPTURE_SUPERLUMINAL"
CAPTURE_SUPERLUMINAL_ACTIVE_ENV = "OVPERF_CAPTURE_SUPERLUMINAL_ACTIVE"
CAPTURE_SUPERLUMINAL_DIR_ENV = "OVPERF_CAPTURE_SUPERLUMINAL_DIR"


@dataclass(frozen=True)
class PreparedSuperluminalCapture:
    command: list[str]
    # The whole environment, credentials included: never part of repr().
    env: dict[str, str] = field(repr=False)
    capture_dir: Path


def resolve_capture_superluminal(
    profiler: str | None = None,
    *,
    base_env: Mapping[str, str] | None = None,
) -> str:
    if sys.platform != "win32":
        raise CaptureSetupError("--capture superluminal requires Windows.")
    env = os.environ if base_env is None else base_env
    candidate = profiler or env.get(CAPTURE_SUPERLUMINAL_ENV)
    if not candidate:
        candidate = shutil.which("SuperluminalCmd.exe", path=env.get("PATH", ""))
    if not candidate:
        candidate = str(
            Path(env.get("ProgramFiles") or env.get("PROGRAMFILES") or "C:/Program Files")
            / "Superluminal/Performance/SuperluminalCmd.exe"
        )
    executable = Path(candidate).expanduser().resolve()
    if not executable.is_file():
        raise CaptureSetupError(
            f"Superluminal executable is not a file: {executable}. "
            f"Set {CAPTURE_SUPERLUMINAL_ENV} to SuperluminalCmd.exe."
        )
    return str(executable)


def build_superluminal_command(
    profiler: str,
    command: Sequence[str],
    *,
    capture_path: Path,
    working_dir: Path,
) -> list[str]:
    """Keep target argv intact; Superluminal accepts no separating ``--``."""
    return [
        str(profiler), "run", "windows",
        "--capture-path", str(capture_path),
        "--working-dir", str(working_dir),
        *command,
    ]


def prepare_superluminal_capture(
    *,
    worker_command: Sequence[str],
    capture_dir: Path,
    profiler: str | None = None,
    base_env: Mapping[str, str] | None = None,
) -> PreparedSuperluminalCapture:
    """Export the native-subprocess contract without profiling the pytest worker."""
    env = dict(os.environ if base_env is None else base_env)
    executable = resolve_capture_superluminal(profiler, base_env=env)
    capture_dir = capture_dir.resolve()
    capture_dir.mkdir(parents=True, exist_ok=True)
    env[CAPTURE_SUPERLUMINAL_ENV] = executable
    env[CAPTURE_SUPERLUMINAL_ACTIVE_ENV] = "1"
    env[CAPTURE_SUPERLUMINAL_DIR_ENV] = str(capture_dir)
    return PreparedSuperluminalCapture(list(worker_command), env, capture_dir)


def superluminal_capture_snapshot(capture_dir: Path) -> dict[Path, tuple[int, int]]:
    """Track nonempty files so captures from a previous run cannot mask failure."""
    result = {}
    for path in capture_dir.rglob("*.etl"):
        if path.is_file():
            stat = path.stat()
            if stat.st_size:
                result[path] = (stat.st_mtime_ns, stat.st_size)
    return result
