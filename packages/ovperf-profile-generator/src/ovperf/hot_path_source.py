# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private generation inputs and shared source validation; no browser lookups.

Native extraction stays disabled until it is validated against real captures.
Tests inject a location reader explicitly; production has no native reader.
"""
from __future__ import annotations

from collections.abc import Callable

import hashlib
import json
import re
from pathlib import Path

MAX_INPUT_BYTES = 8 * 1024**2
MAX_ENTRIES = 4096


def safe_path(value):
    return (isinstance(value, str) and 0 < len(value) <= 4096
            and not re.search(r"[\\\x00-\x1f\x7f:\ud800-\udfff]", value)
            and all(part not in ("", ".", "..") for part in value.split("/")))


def _hex(value, length=None):
    return (isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]+", value))
            and (len(value) == length if length else 2 <= len(value) <= 128 and len(value) % 2 == 0))


def _source_frame_eligible(frame):
    return not frame.get("unresolved") and not frame.get("special") and bool(frame.get("symbol"))


def _valid_source_position(file, line):
    return (isinstance(file, str) and len(file) <= 4096 and "\\" not in file
            and not any(part in (".", "..") for part in file.split("/"))
            and type(line) is int and 0 < line <= 2**53 - 1)


def _mapped_source_paths(module, file):
    paths = []
    for rule in module.get("path_rules", []):
        prefix, target = rule.get("from"), rule.get("to")
        if (isinstance(prefix, str) and prefix.endswith("/") and file.startswith(prefix)
                and isinstance(target, str) and (not target or safe_path(target.rstrip("/")))):
            paths.append(target.rstrip("/") + ("/" if target else "") + file[len(prefix):])
    return paths


class SourceAttribution:
    def __init__(self, payload, digest, evidence, size_bytes=0, *, location_reader: Callable | None = None):
        self._location_reader = location_reader
        self.payload, self.digest, self.evidence = payload, digest, evidence
        self.size_bytes = size_bytes
        self.source_modules = {}
        self.diagnostics = []
        self.modules = {}
        revisions = {}
        for module in payload["modules"]:
            build = module.get("build_id")
            if (not _hex(build) or not isinstance(module.get("module"), str)
                    or any(module.get(key) is not None and not isinstance(module[key], str)
                           for key in ("revision", "provenance", "debug"))
                    or not isinstance(module.get("path_rules", []), list)
                    or any(not isinstance(rule, dict) for rule in module.get("path_rules", []))):
                self.warn("Invalid source module identity; source links omitted.")
                continue
            revisions.setdefault(build, set()).add(module.get("revision"))
            self.modules.setdefault((module["module"], build), []).append(module)
        self.conflicts = {build for build, values in revisions.items() if len(values) != 1}

    def warn(self, text):
        # Fixed diagnostics only: compiler paths and private locators never escape.
        value = {"severity": 1, "timestamp_ns": None, "text": text}
        if value not in self.diagnostics:
            self.diagnostics.append(value)

    def _read_location(self, db, sample, depth, frame):
        if self._location_reader is None:
            return None
        return self._location_reader(self, db, sample, depth, frame)

    def attach(self, db, sample, depth, frame):
        if not _source_frame_eligible(frame):
            return
        location = self._read_location(db, sample, depth, frame)
        if not isinstance(location, dict):
            self.warn("Native source-location evidence unavailable; source links omitted.")
            return
        build = location.get("build_id")
        matches = self.modules.get((frame.get("module_identity"), build), []) if isinstance(build, str) else []
        if (len(matches) != 1 or build in self.conflicts
                or location.get("module") != frame.get("module_identity")
                or location.get("ip") != frame.get("ip")):
            self.warn("Source module/build evidence mismatched or ambiguous; source links omitted.")
            return
        module = matches[0]
        if module.get("debug") and (module["debug"] not in self.evidence or location.get("debug_build_id") != build):
            self.warn("Source debug build evidence mismatched; source links omitted.")
            return
        file, line = location.get("file"), location.get("line")
        if not _valid_source_position(file, line):
            self.warn("Invalid source path or line; source links omitted.")
            return
        paths = _mapped_source_paths(module, file)
        if len(paths) != 1 or not safe_path(paths[0]):
            self.warn("Source path mapping unavailable or ambiguous; source links omitted.")
            return
        revision = module.get("revision")
        if not _hex(revision, 40) or module.get("provenance") not in self.evidence:
            frame.update(file=paths[0], line=line)
            self.warn("Source revision provenance unavailable; source links omitted.")
            return
        if (location.get("kit_revision") != revision or location.get("kit_file") != paths[0]
                or type(location.get("kit_line_count")) is not int or line > location["kit_line_count"]):
            self.warn("Source file/line evidence mismatched; source links omitted.")
            return
        frame.update(file=paths[0], line=line, source_build_id=build)
        self.source_modules[build] = {"revision": revision}


def _source_evidence(payload, path, remaining):
    identities, evidence = {}, {}
    for name, entry in payload["evidence"].items():
        if not isinstance(entry, dict) or not _hex(entry.get("sha256"), 64) or not isinstance(entry.get("path"), str):
            raise ValueError("invalid source attribution evidence identity")
        file = path.parent / entry["path"]
        if file.is_symlink() or not file.is_file():
            raise ValueError("source attribution evidence missing or unsafe")
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            while chunk := stream.read(min(1024**2, max(0, remaining)) + 1):
                remaining -= len(chunk)
                if remaining < 0:
                    raise ValueError("source attribution evidence byte limit exceeded")
                digest.update(chunk)
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError("source attribution evidence content changed")
        identities[name] = {key: value for key, value in entry.items() if key != "path"}
        evidence[name] = file.resolve()
    return identities, evidence, remaining


def load(path, capture_sha256, *, expected=None, max_bytes=32 * 1024**3):
    """Freeze and verify explicit input; moving locators do not change identity."""
    if path is None:
        if expected is not None:
            raise ValueError("source attribution input missing for requested digest")
        return None
    try:
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise ValueError("source attribution input must be a regular file")
        with path.open("rb") as stream:
            raw = stream.read(min(MAX_INPUT_BYTES, max_bytes) + 1)
        if len(raw) > min(MAX_INPUT_BYTES, max_bytes):
            raise ValueError("source attribution input byte limit exceeded")
        payload = json.loads(raw)
        if (not isinstance(payload, dict) or payload.get("schema") != "ovperf-source-attribution-v1"
                or payload.get("capture_sha256") != capture_sha256 or not _hex(capture_sha256, 64)
                or not isinstance(payload.get("modules"), list)
                or not isinstance(payload.get("evidence"), dict)
                or len(payload["modules"]) > MAX_ENTRIES or len(payload["evidence"]) > MAX_ENTRIES
                or any(not isinstance(module, dict) for module in payload["modules"])):
            raise ValueError("invalid source attribution schema or capture identity")
        identities, evidence, remaining = _source_evidence(payload, path, max_bytes - len(raw))
        canonical = {**payload, "evidence": identities}
        digest = hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if expected is not None and digest != expected:
            raise ValueError("source attribution input digest changed")
        return SourceAttribution(payload, digest, evidence, max_bytes - remaining)
    except (OSError, UnicodeError, TypeError, KeyError) as exc:
        raise ValueError("source attribution input/evidence unavailable or invalid") from exc


def stage(path, capture_sha256, destination, *, expected, max_bytes):
    """Copy only declared private evidence, then verify the copied identities."""
    attribution = load(path, capture_sha256, expected=expected, max_bytes=max_bytes)
    if attribution is None:
        return None
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    entries = {}
    remaining = max_bytes
    for index, (name, source) in enumerate(attribution.evidence.items()):
        target = destination / f"evidence-{index}"
        with source.open("rb") as reader, target.open("xb") as writer:
            while chunk := reader.read(min(1024**2, max(0, remaining)) + 1):
                remaining -= len(chunk)
                if remaining < 0:
                    raise ValueError("source attribution evidence byte limit exceeded")
                writer.write(chunk)
        entries[name] = {**attribution.payload["evidence"][name], "path": target.name}
    staged = destination / "source-attribution.json"
    staged.write_text(json.dumps({**attribution.payload, "evidence": entries}), encoding="utf-8")
    load(staged, capture_sha256, expected=attribution.digest, max_bytes=max_bytes)
    return staged
