# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import re
from collections.abc import Mapping, MutableMapping

from ._retrieval import redact_url, redact_urls, validate_retrieval_url


OVLIB_VERSIONS_ENV = "OVPERF_OVLIB_VERSIONS"

_DISTRIBUTION_PATTERN = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$"
)
_EXACT_VERSION_PATTERN = re.compile(
    r"^(?:[A-Za-z0-9]|[A-Za-z0-9][A-Za-z0-9.!+_-]*[A-Za-z0-9])$"
)
# Matches a PEP 440 version specifier prefix (e.g. "~=0.1.0", ">=0.1,<0.2").
_SPECIFIER_PREFIX_RE = re.compile(r"^(~=|==|!=|>=|<=|>|<)")
# A single exact clause ("==1.2.3" or "===1.2.3"), as opposed to a range or a
# wildcard such as "==1.2.*".
_EXACT_PIN_RE = re.compile(r"^\s*===?\s*([^\s,;*]+)\s*$")

# A version spec is either a plain version string (e.g. "0.4.0.346409") for
# index-based installs, or a dict with "version" and "source" (a wheel URL),
# or a PEP 440 specifier string (e.g. "~=0.1.0") for index-based installs.
OvlibVersionSpec = str | dict[str, str]

# Individual published builds that must never be installed, keyed by normalized
# distribution name. A blocked build is excluded from every version-specifier
# resolution (uv/pip get an explicit "!=" clause, so they resolve to the next
# newest instead), and an exact pin on one is rejected outright.
#
# ovstage 0.2.0.32781400216 is a bad publish -- its build number is two orders
# of magnitude larger than a real CI build number, so it sorts newest and wins
# every "~=0.2.0" / ">=0.0.0" resolution.
BLOCKED_OVLIB_VERSIONS: dict[str, frozenset[str]] = {
    "ovstage": frozenset({"0.2.0.32781400216"}),
}


def blocked_ovlib_versions(distribution: str) -> frozenset[str]:
    """Versions of `distribution` that must never be resolved or installed."""
    return BLOCKED_OVLIB_VERSIONS.get(
        normalize_distribution_name(distribution), frozenset()
    )


def is_blocked_ovlib_version(distribution: str, version: str | None) -> bool:
    """Whether ``version`` names a blocked build of ``distribution``.

    Versions compare as PEP 440 versions, so equivalent spellings (a trailing
    ``.0``, leading zeros, a ``v`` prefix) match too. Text that is not a valid
    version is not blocked.
    """
    if not version:
        return False
    blocked = blocked_ovlib_versions(distribution)
    if not blocked:
        return False
    if version in blocked:
        return True
    # Imported here so importing the runner needs nothing beyond pytest.
    from packaging.version import InvalidVersion, Version

    try:
        candidate = Version(version)
    except InvalidVersion:
        return False
    return any(candidate == Version(item) for item in blocked)


def with_blocked_exclusions(distribution: str, requirement: str) -> str:
    """Append a `!=` clause per blocked build of `distribution` to `requirement`.

    Only meaningful for specifier-based requirements. A wheel/URL requirement or
    an exact "==" pin is returned unchanged: exclusions can't widen an exact pin,
    and appending to one would corrupt the pinned version that callers read back
    out of the requirement. (An exact pin on a blocked build is rejected by
    `requirement_string`, not silently accepted here.) Idempotent, so a
    requirement that already carries the exclusions -- e.g. one exported into
    OVPERF_<DIST>_REQUIREMENT -- can be passed through again safely.
    """
    if "://" in requirement:
        return requirement
    specifier = requirement[len(distribution):] if requirement.startswith(distribution) else requirement
    if _EXACT_PIN_RE.match(specifier):
        return requirement
    clauses = [
        f"!={version}"
        for version in sorted(blocked_ovlib_versions(distribution))
        if f"!={version}" not in requirement
    ]
    return requirement + "".join(f",{clause}" for clause in clauses)


def requirement_string(distribution: str, spec: OvlibVersionSpec) -> str:
    """The pip/uv requirement for one distribution/spec pair.

    Wheel URL sources install directly; index URL sources and bare versions pin
    exactly (the index is resolved at install time); PEP 440 specifiers are
    passed through with blocked builds excluded.
    """
    if not isinstance(spec, dict) and _SPECIFIER_PREFIX_RE.match(spec):
        pin = _EXACT_PIN_RE.match(spec)
        # "===" is arbitrary equality: installers compare its text literally.
        literal = spec.lstrip().startswith("===")
        if pin and (
            pin.group(1) in blocked_ovlib_versions(distribution)
            if literal
            else is_blocked_ovlib_version(distribution, pin.group(1))
        ):
            raise ValueError(
                f"OV library version {distribution}=={pin.group(1)} is blocked and "
                f"cannot be installed (see BLOCKED_OVLIB_VERSIONS)"
            )
        return with_blocked_exclusions(distribution, f"{distribution}{spec}")
    version = spec["version"] if isinstance(spec, dict) else spec
    if is_blocked_ovlib_version(distribution, version):
        raise ValueError(
            f"OV library version {distribution}=={version} is blocked and "
            f"cannot be installed (see BLOCKED_OVLIB_VERSIONS)"
        )
    # A wheel URL installs directly; its "version" is a display label, but a
    # label naming a blocked build is still rejected above.
    if isinstance(spec, dict) and spec["source"].endswith(".whl"):
        return spec["source"]
    return f"{distribution}=={version}"


def normalize_distribution_name(name: str) -> str:
    """Return a PEP-503-style normalized distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _validate_version_string(raw_name: str, raw_version: object) -> str:
    if not isinstance(raw_version, str) or not _EXACT_VERSION_PATTERN.fullmatch(
        raw_version
    ):
        raise ValueError(
            f"OV library version for {raw_name!r} must be an exact version "
            f"without operators or whitespace: {raw_version!r}"
        )
    return raw_version


def _validate_version_or_specifier(raw_name: str, raw_version: object) -> str:
    """Accept either a bare version ("0.1.0") or a PEP 440 specifier ("~=0.1.0")."""
    if not isinstance(raw_version, str) or not raw_version.strip():
        raise ValueError(
            f"OV library version for {raw_name!r} must be a version string or "
            f"PEP 440 specifier: {raw_version!r}"
        )
    if _EXACT_VERSION_PATTERN.fullmatch(raw_version):
        return raw_version
    if _SPECIFIER_PREFIX_RE.match(raw_version):
        from packaging.specifiers import InvalidSpecifier, SpecifierSet

        try:
            if "\n" in raw_version or "\r" in raw_version:
                raise InvalidSpecifier(raw_version)
            SpecifierSet(raw_version)
        except InvalidSpecifier:
            raise ValueError(
                f"OV library version for {raw_name!r} is not a valid PEP 440 specifier: {raw_version!r}"
            ) from None
        return raw_version
    raise ValueError(
        f"OV library version for {raw_name!r} must be an exact version "
        f"(e.g. '0.1.0') or a PEP 440 specifier (e.g. '~=0.1.0'): {raw_version!r}"
    )


def _validate_url_spec(raw_name: str, raw_spec: Mapping) -> dict[str, str]:
    version = _validate_version_string(raw_name, raw_spec.get("version"))
    source = raw_spec.get("source")
    validate_retrieval_url(source)
    return {"version": version, "source": source}


def validate_ovlib_versions(value: object) -> dict[str, OvlibVersionSpec]:
    """Validate and canonicalize an exact distribution-to-version mapping."""
    if not isinstance(value, Mapping) or not value:
        raise ValueError("OV library versions must be a non-empty JSON object")

    normalized: dict[str, OvlibVersionSpec] = {}
    source_names: dict[str, str] = {}
    for raw_name, raw_spec in value.items():
        if not isinstance(raw_name, str) or not _DISTRIBUTION_PATTERN.fullmatch(
            raw_name
        ):
            raise ValueError(
                f"OV library distribution name must contain only letters, digits, "
                f"'.', '_' or '-': {raw_name!r}"
            )
        name = normalize_distribution_name(raw_name)
        previous = source_names.get(name)
        if previous is not None:
            raise ValueError(
                f"OV library distribution names {previous!r} and {raw_name!r} "
                f"both normalize to {name!r}"
            )
        if isinstance(raw_spec, Mapping):
            spec: OvlibVersionSpec = _validate_url_spec(raw_name, raw_spec)
        else:
            spec = _validate_version_or_specifier(raw_name, raw_spec)
        source_names[name] = raw_name
        normalized[name] = spec
    return dict(sorted(normalized.items()))


def parse_ovlib_versions(raw: str) -> dict[str, OvlibVersionSpec]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"OV library versions must be valid JSON: {exc}") from exc
    return validate_ovlib_versions(value)


def canonical_ovlib_versions_json(versions: Mapping[str, OvlibVersionSpec]) -> str:
    validated = validate_ovlib_versions(versions)
    return json.dumps(validated, sort_keys=True, separators=(",", ":"))


def requirement_env_name(distribution: str) -> str:
    normalized = normalize_distribution_name(distribution)
    return f"OVPERF_{normalized.replace('-', '_').upper()}_REQUIREMENT"


def update_check_env_name(distribution: str) -> str:
    normalized = normalize_distribution_name(distribution)
    return f"OVPERF_{normalized.replace('-', '_').upper()}_DISABLE_UPDATE_CHECK"


def index_url_env_name(distribution: str) -> str:
    normalized = normalize_distribution_name(distribution)
    return f"OVPERF_{normalized.replace('-', '_').upper()}_INDEX_URL"


def apply_ovlib_versions_environment(
    versions: Mapping[str, OvlibVersionSpec],
    *,
    source_env: Mapping[str, str],
    target_env: MutableMapping[str, str],
) -> dict[str, OvlibVersionSpec]:
    """Export exact requirements, rejecting conflicting pre-existing pins."""
    validated = validate_ovlib_versions(versions)
    canonical = canonical_ovlib_versions_json(validated)

    _validate_existing_mapping(source_env.get(OVLIB_VERSIONS_ENV), canonical)

    # Everything is checked before anything is exported, so a rejected request
    # leaves the target environment as it was. Errors never echo URL user info
    # or query values.
    assignments: dict[str, str] = {}
    for distribution, spec in validated.items():
        env_name = requirement_env_name(distribution)
        requirement = requirement_string(distribution, spec)
        existing = source_env.get(env_name)
        if existing and existing.strip() != requirement:
            # The existing value may be a direct reference ("name @ <url>").
            raise ValueError(
                f"${env_name}={redact_urls(existing.strip())!r} conflicts with requested "
                f"{redact_urls(requirement)!r}"
            )
        assignments[env_name] = requirement
        assignments[update_check_env_name(distribution)] = "1"
        # Index-URL sources need their index threaded to per-library installers.
        if isinstance(spec, dict) and not spec["source"].endswith(".whl"):
            index_env_name = index_url_env_name(distribution)
            existing_index = source_env.get(index_env_name)
            if existing_index and existing_index.strip() != spec["source"]:
                raise ValueError(
                    f"${index_env_name}={redact_urls(existing_index.strip())!r} conflicts with "
                    f"requested {redact_urls(spec['source'])!r}"
                )
            assignments[index_env_name] = spec["source"]
    target_env.update(assignments)
    target_env[OVLIB_VERSIONS_ENV] = canonical
    return validated


def redacted_ovlib_versions(versions: Mapping[str, OvlibVersionSpec]) -> dict[str, OvlibVersionSpec]:
    """``versions`` for reports: source URLs without user info or query values."""
    return {
        name: {**spec, "source": redact_url(spec["source"])} if isinstance(spec, dict) else spec
        for name, spec in versions.items()
    }


def _validate_existing_mapping(existing_mapping: str | None, canonical: str) -> None:
    if existing_mapping:
        try:
            existing_canonical = canonical_ovlib_versions_json(
                parse_ovlib_versions(existing_mapping)
            )
        except ValueError as exc:
            raise ValueError(f"${OVLIB_VERSIONS_ENV} is invalid: {exc}") from exc
        if existing_canonical != canonical:
            raise ValueError(
                f"${OVLIB_VERSIONS_ENV} conflicts with --ovlib-versions"
            )
