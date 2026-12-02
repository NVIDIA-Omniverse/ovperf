# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Carry one frozen native SDK and its exact wheel pair: its shape, and whether it fits a request.

ovperf does not choose the SDK. Whoever starts a run passes a selection that was frozen elsewhere
(``--ovphysx-sdk-selection``); ovperf checks its structure, hands the same selection to every pass and worker,
and records it. Where an SDK may come from is the benchmark suite's rule, checked there before anything is
downloaded, so this module names no host.

This module deliberately has no pytest or service dependency.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
import re
from urllib.parse import urlsplit

from ovperf.ovlib_versions import (
    OvlibVersionSpec, _SPECIFIER_PREFIX_RE, is_blocked_ovlib_version, parse_ovlib_versions,
)
from ovperf._retrieval import validate_retrieval_url


OVPHYSX_SDK_SELECTION_ENV = "OVPERF_OVPHYSX_SDK_SELECTION"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_SDK_SOURCES = ("legacy", "official")
_SCHEMA_FIELDS = ("schema_version", "schema_url", "schema_sha256")


@dataclass(frozen=True)
class NativeOvphysxSelection:
    ovlib_versions: dict[str, str]
    sdk_source: str
    sdk_version: str
    sdk_asset: str
    sdk_url: str
    sdk_sha256: str
    exclusions: tuple[str, ...] = ()
    schema_version: str | None = None
    schema_url: str | None = None
    schema_sha256: str | None = None
    wheel_index_url: str | None = None
    requested_versions: dict[str, OvlibVersionSpec] | None = None

    def to_json(self) -> str:
        values = {name: getattr(self, name) for name in self.__dataclass_fields__}
        return json.dumps({key: value for key, value in values.items() if value is not None and value != ()}, sort_keys=True, separators=(",", ":"))


def is_native_ovphysx_request(versions, pytest_args=(), env=None) -> bool:
    if set(versions or {}) != {"ovphysx", "ovstage"}:
        return False
    env = os.environ if env is None else env
    if env.get("OVPERF_OVPHYSX_SDK_BASE_URL", "").strip():
        return True
    targets = tuple("tests/perf/ovlibs/ovphysx/" + name for name in (
        "test_delmia.py", "test_delmia_gpu.py", "test_ovphysx_joint_control_instancing.py",
    ))
    return any(argument.split("::", 1)[0].replace("\\", "/").endswith(targets) for argument in pytest_args)


def _exact_pair(value: object) -> dict[str, str]:
    pair = parse_ovlib_versions(json.dumps(value))
    if set(pair) != {"ovphysx", "ovstage"}:
        raise ValueError("Native selection requires an exact OVPhysX/OVStage map")
    for name, version in pair.items():
        if not isinstance(version, str) or _SPECIFIER_PREFIX_RE.match(version) or is_blocked_ovlib_version(name, version):
            raise ValueError("Native selection requires unblocked exact wheel versions")
    return pair


def _plain_https_url(url: str) -> bool:
    parsed = urlsplit(url)
    return parsed.scheme == "https" and bool(parsed.netloc) and not (
        parsed.query or parsed.fragment or parsed.username or parsed.password)


def _asset_fields(source: str, version: str, asset: str, url: str, digest: str) -> None:
    if not _DIGEST.fullmatch(digest):
        raise ValueError("Native SDK selection requires a SHA-256 digest")
    if asset != f"ovphysx-linux-x86_64-{version}.tar.gz":
        raise ValueError("Native SDK asset must match its exact version and platform")
    if source not in _SDK_SOURCES:
        raise ValueError("Native SDK source is not recognised")
    if not _plain_https_url(url) or urlsplit(url).path.rsplit("/", 1)[-1] != asset:
        raise ValueError("Native SDK URL must be a plain HTTPS URL of its asset")


def _validate_wheel_index(url: str) -> str:
    validate_retrieval_url(url)
    parsed = urlsplit(url)
    if (
        not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment
        or parsed.path.endswith(".whl")
    ):
        raise ValueError("Native wheel index source must be HTTPS without credentials")
    return url


def _validate_wheel_source(frozen_index: str | None, versions: Mapping[str, OvlibVersionSpec]) -> None:
    # A selection frozen from the launcher's default index records none, and only the benchmark suite knows that
    # default. So a request that names an index is met only by a selection that records the same one.
    sources = {spec["source"] for spec in versions.values() if isinstance(spec, dict)}
    if len(sources) > 1:
        raise ValueError("Native wheel set mixes multiple package index sources")
    if sources and _validate_wheel_index(next(iter(sources))) != frozen_index:
        raise ValueError("Native selection conflicts with the requested wheel source")


def _validate_frozen_wheel_map(values: dict, versions: Mapping[str, OvlibVersionSpec]) -> None:
    plain = {name: spec["version"] if isinstance(spec, dict) else spec for name, spec in versions.items()}
    if _exact_pair(plain) != values["ovlib_versions"]:
        raise ValueError("Native SDK selection conflicts with the exact wheel map")
    _validate_wheel_source(values.get("wheel_index_url"), versions)


def _validate_schema_fields(version: object, url: object, digest: object) -> None:
    # All three or none. Which schema artifact is approved is the benchmark suite's rule.
    if version is None and url is None and digest is None:
        return
    if not (
        isinstance(version, str) and version and isinstance(url, str) and _plain_https_url(url)
        and isinstance(digest, str) and _DIGEST.fullmatch(digest)
    ):
        raise ValueError("Native schema selection requires a version, a plain HTTPS URL and a SHA-256 digest")


def _parse_selection_metadata(values: dict) -> None:
    exclusions = values.get("exclusions", [])
    if not isinstance(exclusions, list) or any(not isinstance(reason, str) or len(reason) > 300 or not re.fullmatch(r"[A-Za-z0-9 ._+():=<>!,-]+", reason) for reason in exclusions):
        raise ValueError("Native selection exclusions must contain sanitized reasons")
    values["exclusions"] = tuple(exclusions)
    _validate_schema_fields(*(values.get(name) for name in _SCHEMA_FIELDS))
    if values.get("requested_versions") is not None:
        values["requested_versions"] = parse_ovlib_versions(json.dumps(values["requested_versions"]))


def parse_native_ovphysx_selection(raw: str, versions: Mapping[str, OvlibVersionSpec] | None = None) -> NativeOvphysxSelection:
    try:
        values = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Native SDK selection must be valid JSON") from exc
    if not isinstance(values, dict) or set(values) - NativeOvphysxSelection.__dataclass_fields__.keys():
        raise ValueError("Native SDK selection has unknown fields")
    required = {"ovlib_versions", "sdk_source", "sdk_version", "sdk_asset", "sdk_url", "sdk_sha256"}
    if not required <= values.keys() or any(not isinstance(values[key], str) for key in required - {"ovlib_versions"}):
        raise ValueError("Native SDK selection is missing required fields")
    values["ovlib_versions"] = _exact_pair(values["ovlib_versions"])
    if values["sdk_version"] != values["ovlib_versions"]["ovphysx"]:
        raise ValueError("Native SDK version must match the exact wheel map")
    if values.get("wheel_index_url") is not None:
        _validate_wheel_index(values["wheel_index_url"])
    if versions is not None:
        _validate_frozen_wheel_map(values, versions)
    _asset_fields(*(values[key] for key in ("sdk_source", "sdk_version", "sdk_asset", "sdk_url", "sdk_sha256")))
    _parse_selection_metadata(values)
    selected = NativeOvphysxSelection(**values)
    if selected.requested_versions is not None:
        validate_native_selection_request(selected, selected.requested_versions)
    return selected


def validate_native_selection_request(selection: NativeOvphysxSelection, requested: Mapping[str, OvlibVersionSpec]) -> None:
    _validate_pair_request(selection.ovlib_versions, requested)
    _validate_wheel_source(selection.wheel_index_url, requested)


def _validate_pair_request(pair: Mapping[str, str], requested: Mapping[str, OvlibVersionSpec]) -> None:
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    requested = parse_ovlib_versions(json.dumps(dict(requested)))
    if set(requested) != {"ovphysx", "ovstage"}:
        raise ValueError("Native selection conflicts with the requested wheel map")
    for name, spec in requested.items():
        version = spec["version"] if isinstance(spec, dict) else spec
        if isinstance(spec, dict) and spec["source"].endswith(".whl"):
            raise ValueError("Native selection cannot verify requested direct wheel provenance")
        selected = pair[name]
        if _SPECIFIER_PREFIX_RE.match(version):
            allowed = Version(selected) in SpecifierSet(version)
        else:
            allowed = selected == version
        if not allowed or is_blocked_ovlib_version(name, selected):
            raise ValueError("Native selection conflicts with the requested wheel versions")


def resolve_native_ovphysx_selection(*_request: object, **_options: object) -> NativeOvphysxSelection:
    """Kept so that a caller which still asks ovperf to choose the SDK is told what to do instead."""
    raise ValueError(
        "ovperf does not choose the native OVPhysX SDK; pass a frozen selection with "
        f"--ovphysx-sdk-selection or ${OVPHYSX_SDK_SELECTION_ENV}"
    )
