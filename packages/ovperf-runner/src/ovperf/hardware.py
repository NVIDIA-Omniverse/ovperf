# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any


_HASH_LENGTH = 12
_FINGERPRINT_FORMAT = "compact-v1"
_HARDWARE_CONFIG_FORMAT = "soft-config-v1"
_COMMAND_TIMEOUT_SECONDS = 2.0
_MEMORY_CONFIG_BUCKET_GIB = 8
_GIB = 1024**3
_MIB_PER_GIB = 1024
_CPUINFO_PATH = Path("/proc/cpuinfo")
_MEMINFO_PATH = Path("/proc/meminfo")
_OS_RELEASE_PATH = Path("/etc/os-release")
_SYS_CPU_PATH = Path("/sys/devices/system/cpu")
_GPU_INSTANCE_ID_FIELDS = {"uuid", "serial", "serial_number"}
_GPU_TITLE_VENDOR_TOKENS = {"nvidia"}
_GPU_TITLE_SUFFIX_START_TOKENS = {
    "ada",
    "blackwell",
    "edition",
    "generation",
    "server",
}
_TITLE_TOKEN_OVERRIDES = {
    "amd": "AMD",
    "cpu": "CPU",
    "gpu": "GPU",
    "intel": "Intel",
    "linux": "Linux",
    "nvidia": "NVIDIA",
    "os": "OS",
    "ram": "RAM",
    "rtx": "RTX",
}
_UNKNOWN_TITLE_TOKENS = {"n/a", "none", "unknown", "unavailable"}
_UNKNOWN_HARDWARE_TITLE = "Unknown hardware"
_WINDOWS_HIGH_PERFORMANCE_SCHEME_GUID = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"
_WINDOWS_POWER_SCHEME_GUID_PATTERN = re.compile(
    r"(?i)(?<![0-9a-f])[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}(?![0-9a-f])"
)


def collect_hardware_fingerprint() -> dict[str, Any]:
    return build_hardware_fingerprint(_collect_hardware_details())


def unknown_hardware_fingerprint() -> dict[str, Any]:
    """A well-formed fingerprint marking hardware that could not be determined.

    A distributed run must never substitute the orchestrator's hardware for a
    worker's. When a worker's hardware cannot be obtained (it failed before
    producing a report and the direct probe also failed) the machine under test
    is recorded as explicitly unknown instead. Built from empty details so every
    field downstream code reads (hash, config identity, tags, ...) is present and
    all unknown runs group under a single bucket.
    """
    fingerprint = build_hardware_fingerprint(
        {"os": {}, "cpu": {}, "memory": {}, "gpu": {}}
    )
    fingerprint["title"] = _UNKNOWN_HARDWARE_TITLE
    fingerprint["hardware_config_title"] = _UNKNOWN_HARDWARE_TITLE
    fingerprint["unknown"] = True
    return fingerprint


def build_hardware_fingerprint(details: dict[str, Any]) -> dict[str, Any]:
    details = _sanitize_hardware_details(details)
    short_hash = _short_hash(details)
    tags = _hardware_tags(details)
    config_details = _hardware_config_details(details)
    config_hash = _short_hash(config_details)
    config_tags = _hardware_config_tags(details, config_details)
    fingerprint = _format_fingerprint(tags, short_hash)
    return {
        "fingerprint_format": _FINGERPRINT_FORMAT,
        "fingerprint": fingerprint,
        "title": _format_hardware_title(tags, short_hash),
        "hardware_config_format": _HARDWARE_CONFIG_FORMAT,
        "hardware_config_fingerprint": _format_hardware_config_fingerprint(
            config_tags,
            config_hash,
        ),
        "hardware_config_title": _format_hardware_title(config_tags, config_hash),
        "hardware_config_hash": config_hash,
        "tags": tags,
        "hash": short_hash,
        "details": details,
    }


def normalize_hardware_fingerprint(hardware: dict[str, Any]) -> dict[str, Any]:
    details = hardware.get("details")
    if not isinstance(details, dict):
        raise ValueError("hardware_fingerprint.details must be a dict")
    return build_hardware_fingerprint(details)


def add_hardware_config_identity(hardware: dict[str, Any]) -> dict[str, Any]:
    if _first_text(hardware.get("hardware_config_hash")):
        return hardware

    details = hardware.get("details")
    if not isinstance(details, dict):
        return hardware

    try:
        normalized = build_hardware_fingerprint(details)
    except (KeyError, TypeError, ValueError):
        return hardware
    for key in [
        "hardware_config_format",
        "hardware_config_fingerprint",
        "hardware_config_title",
        "hardware_config_hash",
    ]:
        hardware.setdefault(key, normalized[key])
    return hardware


def hardware_config_hash(hardware: dict[str, Any]) -> str | None:
    config_hash = _first_text(hardware.get("hardware_config_hash"))
    if config_hash:
        return config_hash

    details = hardware.get("details")
    if not isinstance(details, dict):
        return None
    try:
        return build_hardware_fingerprint(details)["hardware_config_hash"]
    except (KeyError, TypeError, ValueError):
        return None


def hardware_config_matches(candidate: dict[str, Any], registered: dict[str, Any]) -> bool:
    candidate_hash = hardware_config_hash(candidate)
    registered_hash = hardware_config_hash(registered)
    return bool(candidate_hash and registered_hash and candidate_hash == registered_hash)


def hardware_fingerprint_title(hardware: dict[str, Any]) -> str:
    title = _first_text(hardware.get("title"))
    if title:
        return title

    fields = _fingerprint_fields(hardware.get("fingerprint"))
    hash_value = fields.get("h") or hardware.get("hash")
    field_title = _hardware_title_from_values(
        fields.get("cpu"),
        fields.get("gpu"),
        fields.get("os"),
        hash_value,
    )
    if field_title:
        return field_title

    tags = hardware.get("tags")
    if isinstance(tags, dict):
        tag_title = _hardware_title_from_values(
            tags.get("cpu"),
            tags.get("gpu"),
            tags.get("os"),
            hash_value,
        )
        if tag_title:
            return tag_title

    return (
        _first_text(hardware.get("hash"), hardware.get("fingerprint"))
        or _UNKNOWN_HARDWARE_TITLE
    )


def _collect_hardware_details() -> dict[str, Any]:
    return {
        "os": _collect_os_details(),
        "cpu": _collect_cpu_details(),
        "memory": _collect_memory_details(),
        "gpu": _collect_gpu_details(),
    }


def _sanitize_hardware_details(details: dict[str, Any]) -> dict[str, Any]:
    sanitized = deepcopy(details)
    gpu = sanitized.get("gpu")
    if isinstance(gpu, dict):
        _sanitize_gpu_details(gpu)
    return sanitized


def _sanitize_gpu_details(gpu: dict[str, Any]) -> None:
    gpus = gpu.get("gpus")
    if isinstance(gpus, list):
        for entry in gpus:
            if isinstance(entry, dict):
                for field in _GPU_INSTANCE_ID_FIELDS:
                    entry.pop(field, None)
    error = gpu.get("error")
    if isinstance(error, str):
        gpu["error"] = _sanitize_gpu_error(error)


def _collect_os_details() -> dict[str, Any]:
    return {
        "system": _clean_optional(platform.system()),
        "release": _clean_optional(platform.release()),
        "version": _clean_optional(platform.version()),
        "machine": _clean_optional(platform.machine()),
        "processor": _clean_optional(platform.processor()),
        "os_release": _darwin_os_release() or _read_os_release(),
    }


def _collect_cpu_details() -> dict[str, Any]:
    lscpu = _read_lscpu()
    cpuinfo = _read_cpuinfo()
    first_cpu = cpuinfo[0] if cpuinfo else {}
    sysfs_frequency = _read_sysfs_cpu_frequency()
    sysfs_physical_count = _physical_cpu_count_from_sysfs()

    flags = _split_flags(
        " ".join(
            value
            for value in [
                *_lscpu_values(lscpu, "Flags"),
                *_lscpu_values(lscpu, "Features"),
                *(entry.get("flags") or "" for entry in cpuinfo),
                *(entry.get("Features") or "" for entry in cpuinfo),
            ]
            if _first_text(value)
        )
    )

    model_names = _unique_texts(
        [
            *_lscpu_values(lscpu, "Model name"),
            *(entry.get("model name") or entry.get("Hardware") for entry in cpuinfo),
        ]
    )
    vendor_ids = _unique_texts(
        [*_lscpu_values(lscpu, "Vendor ID"), *(entry.get("vendor_id") for entry in cpuinfo)]
    )
    cpu_families = _unique_texts(
        [*_lscpu_values(lscpu, "CPU family"), *(entry.get("cpu family") for entry in cpuinfo)]
    )
    models = _unique_texts(
        [*_lscpu_values(lscpu, "Model"), *(entry.get("model") for entry in cpuinfo)]
    )
    steppings = _unique_texts(
        [*_lscpu_values(lscpu, "Stepping"), *(entry.get("stepping") for entry in cpuinfo)]
    )

    max_frequencies_khz = _unique_ints(
        _mhz_values_to_khz(_lscpu_values(lscpu, "CPU max MHz"))
        or sysfs_frequency["max_frequencies_khz"]
    )
    min_frequencies_khz = _unique_ints(
        _mhz_values_to_khz(_lscpu_values(lscpu, "CPU min MHz"))
        or sysfs_frequency["min_frequencies_khz"]
    )

    details = {
        "architecture": _clean_optional(
            _lscpu_first_text(lscpu, "Architecture"), platform.machine()
        ),
        "model_name": _cpu_model_label(model_names) or _clean_optional(platform.processor()),
        "model_names": model_names,
        "vendor_id": _first_text(*vendor_ids),
        "vendor_ids": vendor_ids,
        "cpu_family": _first_text(*cpu_families),
        "cpu_families": cpu_families,
        "model": _first_text(*models),
        "models": models,
        "stepping": _first_text(*steppings),
        "steppings": steppings,
        "microcode": _clean_optional(first_cpu.get("microcode")),
        "logical_count": _int_from_text(_lscpu_first_text(lscpu, "CPU(s)")) or os.cpu_count(),
        "physical_count": (
            sysfs_physical_count
            or _physical_cpu_count_from_lscpu(lscpu)
            or _windows_physical_cpu_count()
        ),
        "max_frequency_khz": max(max_frequencies_khz) if max_frequencies_khz else None,
        "max_frequencies_khz": max_frequencies_khz,
        "min_frequency_khz": min(min_frequencies_khz) if min_frequencies_khz else None,
        "min_frequencies_khz": min_frequencies_khz,
        "governors": _read_sysfs_values("scaling_governor"),
        "drivers": _read_sysfs_values("scaling_driver"),
        "flags": flags,
    }
    active_power_plan, active_power_scheme_guid = _windows_active_power_plan()
    if active_power_scheme_guid is not None:
        details["active_power_plan"] = active_power_plan
        details["active_power_scheme_guid"] = active_power_scheme_guid
    details.update(_darwin_cpu_details())
    return details


def _collect_memory_details() -> dict[str, Any]:
    return {
        "total_bytes": (
            _read_meminfo_total_bytes()
            or _sysconf_memory_total_bytes()
            or _windows_total_memory_bytes()
        ),
    }


def _collect_gpu_details() -> dict[str, Any]:
    # The remote bootstrap sends this module to system Python before ovperf
    # is installed. Keep the collector import lazy so CPU/OS identity remains
    # available there; absent GPU observations must remain unknown.
    details: dict[str, Any] = {
        "available": False, "source": "ovperf-collector", "error": None, "gpus": [],
    }
    try:
        import ovperf_collector as ovpc
    except ImportError:
        details["error"] = "ovperf-collector is not installed"
        return details
    if not ovpc.SUPPORTED:
        details["error"] = "ovperf-collector does not support this platform"
        return details
    try:
        snapshot = ovpc.hardware_info()
    except Exception as exc:  # pragma: no cover - native library load failure
        details["error"] = f"ovperf-collector hardware query failed: {type(exc).__name__}"
        return details
    driver = _clean_optional((snapshot.get("software") or {}).get("driver"))
    gpus: list[dict[str, Any]] = []
    for entry in snapshot.get("gpus") or []:
        if not isinstance(entry, dict):
            continue
        memory_bytes = _int_from_text(entry.get("total_memory_bytes"))
        gpus.append(
            {
                "index": _int_from_text(entry.get("index")),
                "name": _clean_optional(entry.get("name")),
                "driver_version": driver,
                "memory_total_mib": memory_bytes // (1024 * 1024) if memory_bytes else None,
            }
        )
    details.update(
        available=bool(gpus), gpus=gpus,
        error=None if gpus else (
            "ovperf-collector found no GPUs" if platform.system() == "Darwin"
            else "ovperf-collector found no NVIDIA GPUs"
        ),
    )
    return details


def _sanitize_gpu_error(error: str) -> str:
    if not error:
        return error
    if error in {
        "ovperf-collector is not installed",
        "ovperf-collector does not support this platform",
        "ovperf-collector found no NVIDIA GPUs",
        "ovperf-collector found no GPUs",
        "nvidia-smi was not found",
        "nvidia-smi returned no GPU rows",
        "nvidia-smi timed out",
    }:
        return error
    if re.fullmatch(r"ovperf-collector hardware query failed: [A-Za-z_](?a:\w)*", error):
        return error
    # Historical fingerprints still contain subprocess probe errors.
    match = re.search(r"returned non-zero exit status (\d+)", error)
    if match:
        return f"nvidia-smi exited with status {match.group(1)}"
    if "timed out" in error.lower():
        return "nvidia-smi timed out"
    if error.startswith("nvidia-smi exited with status "):
        return error
    if error.startswith("nvidia-smi failed: "):
        return error
    return "nvidia-smi failed"


def _hardware_config_details(details: dict[str, Any]) -> dict[str, Any]:
    cpu = details.get("cpu", {})
    gpu = details.get("gpu", {})
    memory = details.get("memory", {})
    os_details = details.get("os", {})
    os_release = os_details.get("os_release", {}) if isinstance(os_details, dict) else {}
    cpu_details = cpu if isinstance(cpu, dict) else {}
    os_values = os_details if isinstance(os_details, dict) else {}
    os_release_values = os_release if isinstance(os_release, dict) else {}

    return {
        "cpu": {
            "architecture": _clean_optional(cpu_details.get("architecture")),
            "model_name": _clean_optional(cpu_details.get("model_name")),
            "model_names": _unique_texts(cpu_details.get("model_names", [])),
            "vendor_id": _clean_optional(cpu_details.get("vendor_id")),
            "logical_count": cpu_details.get("logical_count"),
            "physical_count": cpu_details.get("physical_count"),
        },
        "gpu": _hardware_config_gpu_details(gpu if isinstance(gpu, dict) else {}),
        "memory": {
            "total_gib": _memory_config_total_gib(
                memory.get("total_bytes") if isinstance(memory, dict) else None,
                exact=_clean_optional(os_values.get("system")) == "Darwin",
            ),
        },
        "os": {
            "system": _clean_optional(os_values.get("system")),
            "machine": _clean_optional(os_values.get("machine")),
            "id": _clean_optional(os_release_values.get("id")),
            "version_id": _config_os_version_id(os_release_values, _clean_optional(os_values.get("system"))),
            "name": _clean_optional(os_release_values.get("name")),
        },
    }


def _config_os_version_id(os_release: dict[str, Any], system: str | None) -> str | None:
    version_id = _clean_optional(os_release.get("version_id"))
    # A macOS point update changes the product version every few weeks. The
    # major version is the release, as VERSION_ID is on a Linux distribution.
    if version_id and system == "Darwin" and _clean_optional(os_release.get("id")) == "macos":
        parts = version_id.split(".")
        # Before macOS 11 the release was the second number (10.14, 10.15).
        return ".".join(parts[:2]) if parts[0] == "10" else parts[0]
    return version_id


def _hardware_config_gpu_details(gpu: dict[str, Any]) -> dict[str, Any]:
    gpus = gpu.get("gpus", [])
    config_gpus: list[dict[str, Any]] = []
    if isinstance(gpus, list):
        for entry in gpus:
            if not isinstance(entry, dict):
                continue
            config_gpus.append(
                {
                    "name": _clean_optional(entry.get("name")),
                    "memory_total_gib": _gpu_memory_config_gib(entry.get("memory_total_mib")),
                }
            )

    return {
        "available": bool(gpu.get("available") and config_gpus),
        "gpus": sorted(config_gpus, key=lambda entry: json.dumps(entry, sort_keys=True)),
    }


def _hardware_config_tags(
    details: dict[str, Any],
    config_details: dict[str, Any],
) -> dict[str, str]:
    tags = _hardware_tags(details)
    return {
        "cpu": tags["cpu"],
        "gpu": _hardware_config_gpu_tag(config_details["gpu"]),
        "os": _hardware_config_os_tag(config_details["os"], tags["os"]),
        "ram": _hardware_config_ram_tag(config_details["memory"].get("total_gib")),
        "governor": "config",
    }


def _format_hardware_config_fingerprint(tags: dict[str, str], config_hash: str) -> str:
    return (
        f"cpu={_compact_tag(tags['cpu'])};"
        f"gpu={_compact_tag(tags['gpu'])};"
        f"os={_compact_tag(tags['os'])};"
        f"ram={_compact_tag(tags['ram'])};"
        f"h={config_hash}"
    )


def _hardware_config_gpu_tag(gpu: dict[str, Any]) -> str:
    gpus = gpu.get("gpus", [])
    names = [_hardware_config_gpu_name(entry) for entry in gpus if isinstance(entry, dict)]
    names = [name for name in names if name]
    if not names:
        return "unavailable" if not gpu.get("available") else "unknown"

    unique_names = sorted(set(names))
    if len(unique_names) == 1:
        if len(names) == 1:
            return unique_names[0]
        return f"{len(names)}x {unique_names[0]}"
    return f"{len(names)}x " + " + ".join(unique_names)


def _hardware_config_gpu_name(entry: dict[str, Any]) -> str:
    name = _clean_optional(entry.get("name"))
    if not name:
        return ""
    memory_gib = entry.get("memory_total_gib")
    if isinstance(memory_gib, int) and memory_gib > 0:
        return f"{name} {memory_gib}GiB"
    return name


def _hardware_config_os_tag(os_config: dict[str, Any], fallback: str) -> str:
    os_id = _first_text(os_config.get("id"), os_config.get("name"))
    version_id = _first_text(os_config.get("version_id"))
    if os_id and version_id:
        return _tag_text(f"{os_id} {version_id}")
    return fallback


def _hardware_config_ram_tag(total_gib: Any) -> str:
    if isinstance(total_gib, int) and total_gib > 0:
        return f"{total_gib}GiB"
    return "unknown"


def _memory_config_total_gib(total_bytes: Any, *, exact: bool = False) -> int | None:
    if not isinstance(total_bytes, int) or total_bytes <= 0:
        return None
    total_gib = total_bytes / _GIB
    if exact:
        # macOS reports the installed capacity, with no kernel reservation to
        # absorb: 18 and 36 GiB Macs must not read as 24 and 40.
        return max(1, round(total_gib))
    # Bucket near common installed RAM capacities so MemTotal reservation jitter
    # does not split otherwise identical hardware configurations.
    bucket_count = max(
        1,
        int(
            (total_gib + _MEMORY_CONFIG_BUCKET_GIB - 1)
            // _MEMORY_CONFIG_BUCKET_GIB
        ),
    )
    return bucket_count * _MEMORY_CONFIG_BUCKET_GIB


def _gpu_memory_config_gib(total_mib: Any) -> int | None:
    if not isinstance(total_mib, int) or total_mib <= 0:
        return None
    return int((total_mib / _MIB_PER_GIB) + 0.5)


def _hardware_tags(details: dict[str, Any]) -> dict[str, str]:
    return {
        "cpu": _tag_text(details["cpu"].get("model_name") or details["cpu"].get("architecture")),
        "gpu": _gpu_tag(details["gpu"]),
        "os": _os_tag(details["os"]),
        "ram": _ram_tag(details["memory"].get("total_bytes")),
        "governor": _governor_tag(details["cpu"].get("governors", [])),
    }


def _format_fingerprint(tags: dict[str, str], short_hash: str) -> str:
    return (
        f"cpu={_compact_tag(tags['cpu'])};"
        f"gpu={_compact_tag(tags['gpu'])};"
        f"os={_compact_tag(tags['os'])};"
        f"ram={_compact_tag(tags['ram'])};"
        f"gov={_compact_tag(tags['governor'])};"
        f"h={short_hash}"
    )


def _format_hardware_title(tags: dict[str, str], short_hash: str) -> str:
    return _hardware_title_from_values(
        tags.get("cpu"),
        tags.get("gpu"),
        tags.get("os"),
        short_hash,
    )


def _hardware_title_from_values(
    cpu: Any,
    gpu: Any,
    os_value: Any,
    hash_value: Any,
) -> str:
    cpu_title = _cpu_title(cpu)
    gpu_title = _gpu_title(gpu)
    os_title = _os_title(os_value)
    parts = [
        cpu_title,
        # Apple silicon names its CPU and GPU alike ("Apple M3 Pro").
        "" if os_title == "macOS" and gpu_title == cpu_title else gpu_title,
        os_title,
        _hash_title(hash_value),
    ]
    return "-".join(part for part in parts if part)


def _fingerprint_fields(fingerprint: Any) -> dict[str, str]:
    text = _first_text(fingerprint)
    if not text:
        return {}

    fields: dict[str, str] = {}
    for segment in text.split(";"):
        key, separator, value = segment.partition("=")
        if separator and key:
            fields[key.strip()] = value.strip()
    return fields


def _cpu_title(value: Any) -> str:
    tokens = _hardware_title_tokens(value)
    if _is_unknown_title(tokens):
        return ""

    for index, token in enumerate(tokens):
        if token == "processor" and index > 0:
            tokens = tokens[:index]
            break
        if token == "core" and index > 0:
            start = index - 1 if tokens[index - 1].isdigit() else index
            if start > 0:
                tokens = tokens[:start]
                break
    return _join_title_tokens(tokens)


def _gpu_title(value: Any) -> str:
    tokens = _hardware_title_tokens(value)
    if _is_unknown_title(tokens):
        return ""

    vendor_index = 1 if tokens and re.fullmatch(r"\d+x", tokens[0]) else 0
    if len(tokens) > vendor_index and tokens[vendor_index] in _GPU_TITLE_VENDOR_TOKENS:
        tokens = [*tokens[:vendor_index], *tokens[vendor_index + 1 :]]

    suffix_index = next(
        (
            index
            for index, token in enumerate(tokens)
            if index > 0 and token in _GPU_TITLE_SUFFIX_START_TOKENS
        ),
        None,
    )
    if suffix_index is not None:
        tokens = tokens[:suffix_index]
    return _join_title_tokens(tokens)


def _os_title(value: Any) -> str:
    tokens = _hardware_title_tokens(value)
    if _is_unknown_title(tokens):
        return ""
    if "linux" in tokens:
        return "Linux"
    if "windows" in tokens:
        return "Windows"
    if "darwin" in tokens or "macos" in tokens:
        return "macOS"
    if "ubuntu" in tokens:
        return "Ubuntu"
    return _join_title_tokens(tokens[:2])


def _hash_title(value: Any) -> str:
    text = _first_text(value)
    if not text:
        return ""
    compact = re.sub(r"[^A-Za-z0-9]+", "", text)
    return compact[:_HASH_LENGTH]


def _hardware_title_tokens(value: Any) -> list[str]:
    text = _first_text(value)
    if not text:
        return []
    return [token for token in re.split(r"[^a-z0-9]+", text.lower()) if token]


def _is_unknown_title(tokens: list[str]) -> bool:
    return not tokens or "-".join(tokens) in _UNKNOWN_TITLE_TOKENS


def _join_title_tokens(tokens: list[str]) -> str:
    return "-".join(_title_token(token) for token in tokens if token)


def _title_token(token: str) -> str:
    if token in _TITLE_TOKEN_OVERRIDES:
        return _TITLE_TOKEN_OVERRIDES[token]
    if re.fullmatch(r"\d+x", token):
        return token
    digit_prefix = re.fullmatch(r"(\d+)([a-z]+)", token)
    if digit_prefix:
        return digit_prefix.group(1) + digit_prefix.group(2).upper()
    if re.fullmatch(r"[a-z]+\d+(?:[a-z][a-z0-9]*)?", token):
        return token.upper()
    return token[:1].upper() + token[1:]


def _short_hash(details: dict[str, Any]) -> str:
    canonical = json.dumps(details, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:_HASH_LENGTH]


def _gpu_tag(gpu: dict[str, Any]) -> str:
    gpus = gpu.get("gpus", [])
    names = [_tag_text(entry.get("name")) for entry in gpus if entry.get("name")]
    if not names:
        return "unavailable" if not gpu.get("available") else "unknown"

    unique_names = sorted(set(names))
    if len(unique_names) == 1:
        if len(names) == 1:
            return unique_names[0]
        return f"{len(names)}x {unique_names[0]}"
    return f"{len(names)}x " + " + ".join(unique_names)


def _os_tag(os_details: dict[str, Any]) -> str:
    os_release = os_details.get("os_release", {})
    pretty_name = _clean_optional(os_release.get("pretty_name"))
    kernel = _clean_optional(
        " ".join(
            value
            for value in [
                _clean_optional(os_details.get("system")),
                _clean_optional(os_details.get("release")),
            ]
            if value
        )
    )
    if pretty_name and kernel:
        return _tag_text(f"{pretty_name} ({kernel})")
    return _tag_text(pretty_name or kernel)


def _ram_tag(total_bytes: Any) -> str:
    if not isinstance(total_bytes, int) or total_bytes <= 0:
        return "unknown"
    return f"{total_bytes / (1024**3):.1f}GiB"


def _governor_tag(governors: list[str]) -> str:
    if not governors:
        return "unknown"
    if len(governors) == 1:
        return _tag_text(governors[0])
    return "mixed(" + ",".join(_tag_text(governor) for governor in governors) + ")"


def _read_os_release() -> dict[str, str]:
    values = _read_key_value_file(_OS_RELEASE_PATH, separator="=")
    return {
        "pretty_name": values.get("PRETTY_NAME"),
        "name": values.get("NAME"),
        "version_id": values.get("VERSION_ID"),
        "id": values.get("ID"),
    }


def _read_lscpu() -> dict[str, list[str]]:
    if not shutil.which("lscpu"):
        return {}
    try:
        completed = subprocess.run(
            ["lscpu"],
            check=True,
            capture_output=True,
            text=True,
            timeout=_COMMAND_TIMEOUT_SECONDS,
            # Field names are translated in other locales and would not parse,
            # changing the fingerprint of the same machine.
            env={**os.environ, "LC_ALL": "C"},
        )
    except Exception:  # pragma: no cover - depends on host tooling
        return {}
    return _parse_key_value_line_lists(completed.stdout.splitlines(), separator=":")


def _read_cpuinfo() -> list[dict[str, str]]:
    if not _CPUINFO_PATH.exists():
        return []

    blocks = _CPUINFO_PATH.read_text(encoding="utf-8", errors="replace").strip().split("\n\n")
    return [_parse_key_value_lines(block.splitlines(), separator=":") for block in blocks if block.strip()]


def _read_meminfo_total_bytes() -> int | None:
    values = _read_key_value_file(_MEMINFO_PATH, separator=":")
    total = values.get("MemTotal")
    if not total:
        return None
    match = re.search(r"(\d+)", total)
    if not match:
        return None
    return int(match.group(1)) * 1024


def _sysconf_memory_total_bytes() -> int | None:
    if not hasattr(os, "sysconf"):
        return None
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError):
        return None
    if not isinstance(pages, int) or not isinstance(page_size, int):
        return None
    return pages * page_size



def _darwin_libc() -> Any:
    return ctypes.CDLL(None)


def _darwin_sysctl(name: str) -> bytes | None:
    """One sysctl value on macOS; None on another system or when it is absent."""
    if platform.system() != "Darwin":
        return None
    try:
        function = _darwin_libc().sysctlbyname
        function.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        function.restype = ctypes.c_int
        key = name.encode("ascii")
        size = ctypes.c_size_t(0)
        if function(key, None, ctypes.byref(size), None, 0) != 0 or not size.value:
            return None
        buffer = ctypes.create_string_buffer(size.value)
        if function(key, buffer, ctypes.byref(size), None, 0) != 0:
            return None
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    return buffer.raw[: size.value]


def _darwin_sysctl_text(name: str) -> str | None:
    value = _darwin_sysctl(name)
    if value is None:
        return None
    return _clean_optional(value.split(b"\0", 1)[0].decode("utf-8", "replace"))


def _darwin_sysctl_count(name: str) -> int | None:
    value = _darwin_sysctl(name)
    if value is None or len(value) not in (4, 8):
        return None
    count = int.from_bytes(value, "little", signed=True)
    return count if count > 0 else None


def _darwin_os_release() -> dict[str, str | None] | None:
    """The macOS release in the shape of /etc/os-release, which a Mac lacks."""
    if platform.system() != "Darwin":
        return None
    # platform.mac_ver() can report 10.16 from a Python built against an old SDK.
    version = _darwin_sysctl_text("kern.osproductversion") or _clean_optional(platform.mac_ver()[0])
    if not version:
        return None
    return {
        "pretty_name": f"macOS {version}",
        "name": "macOS",
        "version_id": version,
        "id": "macos",
    }


def _darwin_cpu_details() -> dict[str, Any]:
    """CPU identity from sysctl; a Mac has no lscpu, /proc/cpuinfo or sysfs."""
    if platform.system() != "Darwin":
        return {}
    details: dict[str, Any] = {}
    model = _darwin_sysctl_text("machdep.cpu.brand_string")
    if model:
        details["model_name"] = model
        details["model_names"] = [model]
    vendor = _darwin_sysctl_text("machdep.cpu.vendor")  # Intel Macs only
    if vendor:
        details["vendor_id"] = vendor
        details["vendor_ids"] = [vendor]
    physical_count = _darwin_sysctl_count("hw.physicalcpu")
    if physical_count:
        details["physical_count"] = physical_count
    # Apple silicon mixes performance and efficiency cores; level 0 is the fastest.
    core_types = []
    for level in range(_darwin_sysctl_count("hw.nperflevels") or 0):
        name = _darwin_sysctl_text(f"hw.perflevel{level}.name")
        physical = _darwin_sysctl_count(f"hw.perflevel{level}.physicalcpu")
        if name and physical:
            core_types.append(
                {
                    "name": name,
                    "physical_count": physical,
                    "logical_count": _darwin_sysctl_count(f"hw.perflevel{level}.logicalcpu"),
                }
            )
    if core_types:
        details["core_types"] = core_types
    return details


class _WindowsMemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def _windows_kernel32() -> Any:
    return ctypes.WinDLL("kernel32", use_last_error=True)


def _windows_active_power_plan() -> tuple[str | None, str | None]:
    if platform.system() != "Windows":
        return None, None
    try:
        completed = subprocess.run(
            ["powercfg", "/getactivescheme"],
            check=False,
            capture_output=True,
            text=True,
            timeout=_COMMAND_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None, None
    if completed.returncode != 0:
        return None, None
    matches = _WINDOWS_POWER_SCHEME_GUID_PATTERN.findall(completed.stdout)
    if len(matches) != 1:
        return None, None
    guid = matches[0].lower()
    plan = (
        "high_performance"
        if guid == _WINDOWS_HIGH_PERFORMANCE_SCHEME_GUID
        else "other"
    )
    return plan, guid


def _windows_total_memory_bytes() -> int | None:
    if platform.system() != "Windows":
        return None
    try:
        kernel32 = _windows_kernel32()
        status = _WindowsMemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        function = kernel32.GlobalMemoryStatusEx
        function.argtypes = [ctypes.POINTER(_WindowsMemoryStatusEx)]
        function.restype = ctypes.c_int
        if not function(ctypes.byref(status)):
            return None
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    return int(status.ullTotalPhys) or None


_WINDOWS_RELATION_PROCESSOR_CORE = 0
_WINDOWS_ERROR_INSUFFICIENT_BUFFER = 122


def _windows_physical_cpu_count() -> int | None:
    if platform.system() != "Windows":
        return None
    try:
        kernel32 = _windows_kernel32()
        function = kernel32.GetLogicalProcessorInformationEx
        function.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        function.restype = ctypes.c_int
        length = ctypes.c_uint32(0)
        ctypes.set_last_error(0)
        first = function(
            _WINDOWS_RELATION_PROCESSOR_CORE,
            None,
            ctypes.byref(length),
        )
        if (
            first
            or ctypes.get_last_error() != _WINDOWS_ERROR_INSUFFICIENT_BUFFER
            or length.value < 8
        ):
            return None
        buffer = ctypes.create_string_buffer(length.value)
        if not function(
            _WINDOWS_RELATION_PROCESSOR_CORE,
            buffer,
            ctypes.byref(length),
        ):
            return None
    except (AttributeError, OSError, TypeError, ValueError):
        return None

    record_count = 0
    offset = 0
    raw = buffer.raw[: length.value]
    while offset + 8 <= len(raw):
        relationship = int.from_bytes(raw[offset : offset + 4], "little")
        record_size = int.from_bytes(raw[offset + 4 : offset + 8], "little")
        if record_size < 8 or offset + record_size > len(raw):
            return None
        if relationship == _WINDOWS_RELATION_PROCESSOR_CORE:
            record_count += 1
        offset += record_size
    if offset != len(raw):
        return None
    return record_count or None



def _read_sysfs_cpu_frequency() -> dict[str, Any]:
    max_frequencies_khz = _unique_ints(_read_sysfs_ints("cpuinfo_max_freq"))
    min_frequencies_khz = _unique_ints(_read_sysfs_ints("cpuinfo_min_freq"))
    return {
        "max_frequency_khz": max(max_frequencies_khz) if max_frequencies_khz else None,
        "max_frequencies_khz": max_frequencies_khz,
        "min_frequency_khz": min(min_frequencies_khz) if min_frequencies_khz else None,
        "min_frequencies_khz": min_frequencies_khz,
    }


def _read_sysfs_ints(filename: str) -> list[int]:
    values: list[int] = []
    for path in _SYS_CPU_PATH.glob(f"cpu*/cpufreq/{filename}"):
        try:
            values.append(int(path.read_text(encoding="utf-8").strip()))
        except (OSError, ValueError):
            continue
    return values


def _read_sysfs_values(filename: str) -> list[str]:
    values: set[str] = set()
    for path in _SYS_CPU_PATH.glob(f"cpu*/cpufreq/{filename}"):
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if value:
            values.add(value)
    return sorted(values)


def _physical_cpu_count_from_lscpu(lscpu: dict[str, list[str]]) -> int | None:
    cores_per_socket_values = _positive_ints_from_texts(
        _lscpu_values(lscpu, "Core(s) per socket")
    )
    socket_values = _positive_ints_from_texts(_lscpu_values(lscpu, "Socket(s)"))
    topology_count = _physical_cpu_count_from_lscpu_topology(
        cores_per_socket_values,
        socket_values,
    )

    logical_count = _int_from_text(_lscpu_first_text(lscpu, "CPU(s)"))
    thread_counts = set(
        _positive_ints_from_texts(_lscpu_values(lscpu, "Thread(s) per core"))
    )
    thread_count = next(iter(thread_counts)) if len(thread_counts) == 1 else None
    logical_count_from_threads = (
        logical_count // thread_count if logical_count and thread_count else None
    )

    return topology_count or logical_count_from_threads


def _physical_cpu_count_from_lscpu_topology(
    cores_per_socket_values: list[int],
    socket_values: list[int],
) -> int | None:
    if not cores_per_socket_values or not socket_values:
        return None

    if len(cores_per_socket_values) == len(socket_values):
        return sum(
            cores_per_socket * sockets
            for cores_per_socket, sockets in zip(
                cores_per_socket_values,
                socket_values,
                strict=True,
            )
        )
    if len(socket_values) == 1:
        return sum(cores_per_socket_values) * socket_values[0]
    if len(cores_per_socket_values) == 1:
        return cores_per_socket_values[0] * sum(socket_values)
    return None


def _physical_cpu_count_from_sysfs() -> int | None:
    cores: set[tuple[str, str]] = set()
    for topology in _SYS_CPU_PATH.glob("cpu*/topology"):
        package_id = _read_optional_text(topology / "physical_package_id")
        core_id = _read_optional_text(topology / "core_id")
        if package_id is not None and core_id is not None:
            cores.add((package_id, core_id))
    return len(cores) or None


def _read_key_value_file(path: Path, *, separator: str) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        return _parse_key_value_lines(
            path.read_text(encoding="utf-8", errors="replace").splitlines(),
            separator=separator,
        )
    except OSError:
        return {}


def _parse_key_value_lines(lines: list[str], *, separator: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in lines:
        if separator not in line:
            continue
        key, value = line.split(separator, 1)
        values[key.strip()] = _strip_quotes(value.strip())
    return values


def _parse_key_value_line_lists(lines: list[str], *, separator: str) -> dict[str, list[str]]:
    values: dict[str, list[str]] = {}
    for line in lines:
        if separator not in line:
            continue
        key, value = line.split(separator, 1)
        values.setdefault(key.strip(), []).append(_strip_quotes(value.strip()))
    return values


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _read_optional_text(path: Path) -> str | None:
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return value or None


def _clean_optional(*values: Any) -> str | None:
    value = _first_text(*values)
    return _tag_text(value) if value else None


def _first_text(*values: Any) -> str | None:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return None


def _tag_text(value: Any) -> str:
    text = _first_text(value) or "unknown"
    return re.sub(r"\s+", " ", text).strip().replace(";", ",")


def _compact_tag(value: Any) -> str:
    text = _tag_text(value).lower()
    text = "+".join(part.strip() for part in text.split("+"))
    text = re.sub(r"[^a-z0-9._+-]+", "-", text)
    return text.strip("-") or "unknown"


def _unique_texts(values: Any) -> list[str]:
    return sorted({_tag_text(value) for value in values if _first_text(value)})


def _unique_ints(values: Any) -> list[int]:
    return sorted({value for value in values if isinstance(value, int)})


def _positive_ints_from_texts(values: Any) -> list[int]:
    ints: list[int] = []
    for value in values:
        parsed = _int_from_text(value)
        if parsed is not None and parsed > 0:
            ints.append(parsed)
    return ints


def _lscpu_values(lscpu: dict[str, list[str]], key: str) -> list[str]:
    return lscpu.get(key, [])


def _lscpu_first_text(lscpu: dict[str, list[str]], key: str) -> str | None:
    return _first_text(*_lscpu_values(lscpu, key))


def _cpu_model_label(model_names: list[str]) -> str | None:
    if not model_names:
        return None
    return " + ".join(model_names)


def _split_flags(value: str | None) -> list[str]:
    if not value:
        return []
    return sorted(set(value.split()))


def _int_from_text(value: Any) -> int | None:
    if value is None:
        return None
    match = re.search(r"-?\d+", str(value))
    if not match:
        return None
    return int(match.group(0))


def _mhz_to_khz(value: Any) -> int | None:
    if value is None:
        return None
    match = re.search(r"\d+(?:\.\d+)?", str(value))
    if not match:
        return None
    return int(round(float(match.group(0)) * 1000))


def _mhz_values_to_khz(values: Any) -> list[int]:
    frequencies: list[int] = []
    for value in values:
        frequency = _mhz_to_khz(value)
        if frequency is not None:
            frequencies.append(frequency)
    return frequencies
