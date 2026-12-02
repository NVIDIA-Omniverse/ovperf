# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measurement-method versions, read from the changelogs next to the tests.

A benchmark's numbers are only comparable with other numbers produced by the same
measurement method. Whenever a change alters what a metric means (a new timing
window, a different warmup, a redefined FPS), the affected library's measurement
version is bumped by adding an entry to a ``MEASUREMENT_CHANGELOG.md``. Each test
is stamped with its library's current version so the dashboard can filter to one,
several or all of them.

There are three levels. The **collector** (``ovperf-collector``, released on its
own and pinned by range) and the **runner** (this package: plugin, timing and
capture) each have a version that applies to every test. The collector's
changelog lives here, in the runner package, so it can be kept without touching
the collector package (it may move into the collector later); the release
actually installed is recorded separately as
a tool version. Each ovlib, and each sample under ``omni_simulation/``, has a
**library** version for changes in its benchmarks. A test carries all of them; a
change is recorded at the level that owns the code that changed::

    ovperf/COLLECTOR_MEASUREMENT_CHANGELOG.md        # collector level (ships with the runner)
    ovperf/MEASUREMENT_CHANGELOG.md                  # runner level (ships with the runner)
    <perf>/MEASUREMENT_CHANGELOG.md                  # test changes affecting several libraries
    <perf>/ovlibs/<library>/MEASUREMENT_CHANGELOG.md # test changes affecting one library
    <perf>/omni_simulation/<sample>/MEASUREMENT_CHANGELOG.md  # test changes affecting one sample

Entries are level-2 headings naming the version each library moves to::

    ## ovrtx v2 -- Completed-batch colour throughput
    ## ovrtx v3, ovstage v2 -- Shared warmup definition

The version is explicit rather than counted so reordering or merging entries can
never silently renumber history. Per library the numbers must be 1..N with no
gaps or repeats across all of that library's changelogs (:func:`validate`).
"""

from __future__ import annotations

import importlib.util
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

CHANGELOG_NAME = "MEASUREMENT_CHANGELOG.md"
LIBRARIES_DIR = "ovlibs"
# Directories whose children are versioned "libraries": the ovlibs and the omni-simulation samples
# (tests/perf/omni_simulation/<sample>, such as factory_sample, each a benchmark with its own measurement method).
LIBRARIES_DIRS = (LIBRARIES_DIR, "omni_simulation")

RUNNER = "runner"
COLLECTOR = "collector"
RUNNER_CHANGELOG = Path(__file__).with_name(CHANGELOG_NAME)
COLLECTOR_CHANGELOG = Path(__file__).with_name("COLLECTOR_" + CHANGELOG_NAME)

# Per-library baseline when no changelog entry exists. Version 1 is the
# measurement behaviour that predates versioning.
BASELINE_VERSION = 1

_PAIR = re.compile(r"(?P<library>[A-Za-z0-9_.-]+)\s+v(?P<version>\d+)")
_WHITESPACE = re.compile(r"\s*")


@dataclass(frozen=True)
class MeasurementVersion:
    library: str
    version: int


@dataclass(frozen=True)
class ChangelogEntry:
    library: str
    version: int
    title: str
    path: Path


def _parse_heading(line: str) -> tuple[list[tuple[str, str]], str] | None:
    if not line.startswith("##") or not line[2:3].isspace():
        return None
    position = _WHITESPACE.match(line, 2).end()
    versions = []
    while True:
        pair = _PAIR.match(line, position)
        if pair is None:
            return None
        versions.append((pair.group("library"), pair.group("version")))
        position = _WHITESPACE.match(line, pair.end()).end()
        if line[position:position + 1] != ",":
            break
        position = _WHITESPACE.match(line, position + 1).end()
    remaining = line[position:]
    if not remaining:
        return versions, ""
    if remaining[0] not in "-–—:":
        return None
    return versions, remaining.lstrip("-–—:").strip()


def parse_changelog(path: Path) -> list[ChangelogEntry]:
    """Entries in one changelog file; headings that are not entries are ignored."""
    entries: list[ChangelogEntry] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        heading = _parse_heading(line.strip())
        if heading is None:
            continue
        versions, title = heading
        for library, version in versions:
            entries.append(ChangelogEntry(library, int(version), title, path))
    return entries


def libraries_dir_for(test_path: Path) -> Path | None:
    """The ``ovlibs`` or ``omni_simulation`` directory containing ``test_path``, if any."""
    for parent in test_path.resolve().parents:
        if parent.name in LIBRARIES_DIRS:
            return parent
    return None


def library_for(test_path: Path) -> str | None:
    """``…/ovlibs/ovrtx/test_x.py`` -> ``ovrtx``, ``…/omni_simulation/my_sample/test_x.py`` ->
    ``my_sample``; None for tests outside both."""
    root = libraries_dir_for(test_path)
    if root is None:
        return None
    relative = test_path.resolve().relative_to(root)
    return relative.parts[0] if len(relative.parts) > 1 else None


def changelog_paths(libraries_dir: Path, library: str | None = None) -> list[Path]:
    """The shared changelog plus the library's own (or every library's)."""
    shared = libraries_dir.parent if libraries_dir.name in LIBRARIES_DIRS else libraries_dir
    candidates = [shared / CHANGELOG_NAME]
    if library is not None:
        candidates.append(libraries_dir / library / CHANGELOG_NAME)
    else:
        candidates.extend(sorted(libraries_dir.glob(f"*/{CHANGELOG_NAME}")))
    return [path for path in candidates if path.is_file()]


def current_version(libraries_dir: Path, library: str) -> int | None:
    """Highest version for ``library``; None when no changelog exists at all."""
    paths = changelog_paths(libraries_dir, library)
    if not paths:
        return None
    versions = [
        entry.version
        for path in paths
        for entry in parse_changelog(path)
        if entry.library == library
    ]
    return max(versions, default=BASELINE_VERSION)


def runner_version() -> int:
    """Version of the runner's own measurement method (highest ``runner v<N>``)."""
    if not RUNNER_CHANGELOG.is_file():
        return BASELINE_VERSION
    versions = [e.version for e in parse_changelog(RUNNER_CHANGELOG) if e.library == RUNNER]
    return max(versions, default=BASELINE_VERSION)


def _collector_installed() -> bool:
    try:
        return importlib.util.find_spec("ovperf_collector") is not None
    except (ImportError, ValueError):  # ValueError: a stand-in module with no __spec__
        return False


def collector_version() -> int | None:
    """Version of the collector's measurement method (highest ``collector v<N>``).

    None when no collector is installed. The changelog is kept in this package,
    not the collector's, so it describes the collector releases this runner supports.
    """
    if not _collector_installed():
        return None
    if not COLLECTOR_CHANGELOG.is_file():
        return BASELINE_VERSION
    versions = [e.version for e in parse_changelog(COLLECTOR_CHANGELOG) if e.library == COLLECTOR]
    return max(versions, default=BASELINE_VERSION)


def measurement_version_for(test_path: Path | str | None) -> MeasurementVersion | None:
    """The stamp for a test file, or None when it is not a versioned ovlib test."""
    if test_path is None:
        return None
    path = Path(test_path)
    root = libraries_dir_for(path)
    library = library_for(path)
    if root is None or library is None:
        return None
    version = current_version(root, library)
    return None if version is None else MeasurementVersion(library, version)


def _changelog_versions(libraries_dir: Path, more: tuple[Path, ...]) -> dict[str, dict[int, list[Path]]]:
    seen: dict[str, dict[int, list[Path]]] = {}
    paths: list[Path] = []
    for directory in (libraries_dir, *more):
        paths.extend(path for path in changelog_paths(directory) if path not in paths)
    for path in [*paths, RUNNER_CHANGELOG, COLLECTOR_CHANGELOG]:
        if path is None or not path.is_file():
            continue
        for entry in parse_changelog(path):
            seen.setdefault(entry.library, {}).setdefault(entry.version, []).append(path)
    return seen


def validate(libraries_dir: Path, *more: Path) -> list[str]:
    """Problems with the changelogs: per library, versions must be exactly 1..N once.
    Several library directories (``ovlibs`` and ``omni_simulation``) are checked together; a
    shared changelog they have in common is read once."""
    problems: list[str] = []
    for library, by_version in sorted(_changelog_versions(libraries_dir, more).items()):
        for version, paths in sorted(by_version.items()):
            if len(paths) > 1:
                problems.append(f"{library} v{version} is defined {len(paths)} times")
        expected = set(range(1, max(by_version) + 1))
        missing = sorted(expected - set(by_version))
        if missing:
            problems.append(f"{library} is missing versions {_fmt(missing)}")
        if 1 not in by_version:
            problems.append(f"{library} has no v1 baseline entry")
    return problems


def _fmt(values: Iterable[int]) -> str:
    return ", ".join(f"v{value}" for value in values)
