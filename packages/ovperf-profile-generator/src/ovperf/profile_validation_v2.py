# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inert profile bundle validation shared by generation and publication."""
from __future__ import annotations
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from .profile_validation_v3 import valid_collector_record
from .profile_common import valid_collector_coverage

_HOT_PATH_V2_INDEX_SCHEMA = "ovperf-hot-path-window-index-v2"


_HOT_PATH_V2_PAGE_SCHEMA = "ovperf-hot-path-window-page-v2"


_HOT_PATH_V2_IDENTITIES_SCHEMA = "ovperf-hot-path-window-identities-v2"


_HOT_PATH_V2_RESOURCE_MAX_BYTES = 8 * 1024 * 1024


def _bundle_resource(bundle: Path, value: Any) -> Path | None:
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or "\0" in value
        or re.match(r"^[A-Za-z]:", value)
    ):
        return None
    relative = PurePosixPath(value)
    if (
        relative.is_absolute()
        or relative.as_posix() != value
        or ".." in relative.parts
    ):
        return None
    path = bundle.joinpath(*relative.parts)
    try:
        path.resolve(strict=True).relative_to(bundle.resolve(strict=True))
    except (OSError, ValueError):
        return None
    return path if path.is_file() and not path.is_symlink() else None


def _hot_path_v2_integer(value: Any) -> int | None:
    if type(value) is int:
        return value
    if isinstance(value, str) and re.fullmatch(r"-?(?a:\d)+", value):
        return int(value)
    return None


def _hot_path_v2_count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _hot_path_v2_identity_prefix(value: str) -> str:
    result = 2_166_136_261
    for byte in value.encode("utf-8"):
        result = ((result ^ byte) * 16_777_619) & 0xFFFFFFFF
    return f"{result:08x}"[:2]


def _hot_path_v2_lane_id(record: Mapping[str, Any]) -> str:
    start = str(record.get("global_tid") or "unknown")
    end = str(record.get("end_global_tid") or start)
    if record.get("nesting") == "async" and end != start:
        domain = str(
            record.get("domain_identity") or record.get("domain") or "unknown"
        )
        identity = str(
            record.get("range_id")
            or record.get("source_id")
            or record.get("id")
            or "unknown"
        )
        return f"async:{domain}:{identity}:{start}→{end}"
    return start


def _hot_path_v2_jsonp(
    bundle: Path,
    declared: set[str],
    relative: Any,
    callback: str,
) -> tuple[Mapping[str, Any], int] | None:
    if not isinstance(relative, str) or relative not in declared:
        return None
    resource = _bundle_resource(bundle, relative)
    if resource is None:
        return None
    try:
        raw = resource.read_bytes()
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    prefix = f"{callback}("
    if (
        not text.startswith(prefix)
        or not text.endswith(");\n")
        or len(raw) > _HOT_PATH_V2_RESOURCE_MAX_BYTES
    ):
        return None
    try:
        payload = json.loads(text[len(prefix) : -3])
    except json.JSONDecodeError:
        return None
    return (payload, len(raw)) if isinstance(payload, Mapping) else None


def _validate_hot_path_v2_bundle(
    bundle: Path, manifest: Mapping[str, Any]
) -> bool:
    """Validate indexed v2 resources as inert, exact JSONP-wrapped JSON."""

    try:
        resources = manifest.get("resources")
        if (
            not isinstance(resources, list)
            or any(not isinstance(item, str) for item in resources)
            or len(resources) != len(set(resources))
        ):
            return False
        declared = set(resources)
        windows = manifest.get("windows")
        if windows is None:
            return True
        if not isinstance(windows, list):
            return False
        return all(
            _validate_hot_path_v2_window(bundle, declared, window)
            for window in windows
        )
    except (KeyError, TypeError, ValueError, OSError, OverflowError):
        return False


def _v2_window_identity(window, descriptor):
    window_id = window.get("id")
    window_start = _hot_path_v2_integer(window.get("start_ns"))
    window_end = _hot_path_v2_integer(window.get("end_ns"))
    if (
        not isinstance(window_id, str)
        or not window_id
        or window_start is None
        or window_end is None
        or window_end <= window_start
        or descriptor.get("id") != window_id
    ):
        return None
    return window_id, window_start, window_end


def _v2_window_index(bundle, declared, descriptor, identity):
    window_id, window_start, window_end = identity
    counts = {
        name: _hot_path_v2_count(descriptor.get(name))
        for name in (
            "page_count",
            "lane_count",
            "identity_shard_count",
            "record_count",
        )
    }
    if any(value is None for value in counts.values()):
        return None
    index_result = _hot_path_v2_jsonp(
        bundle,
        declared,
        descriptor.get("data_path"),
        "globalThis.OVPERF_HOT_PATH_INDEX",
    )
    if index_result is None:
        return None
    index, _ = index_result
    lanes = index.get("lanes")
    pages = index.get("pages")
    shards = index.get("identity_shards")
    header = index.get("header")
    index_start = _hot_path_v2_integer(index.get("start_ns"))
    index_end = _hot_path_v2_integer(index.get("end_ns"))
    index_count = _hot_path_v2_count(index.get("record_count"))
    if (
        index.get("schema") != _HOT_PATH_V2_INDEX_SCHEMA
        or index.get("window_id") != window_id
        or index_start != window_start
        or index_end != window_end
        or not isinstance(header, Mapping)
        or header.get("id") != window_id
        or not isinstance(lanes, list)
        or not isinstance(pages, list)
        or not isinstance(shards, list)
        or counts["lane_count"] != len(lanes)
        or counts["page_count"] != len(pages)
        or counts["identity_shard_count"] != len(shards)
        or counts["record_count"] != index_count
    ):
        return None
    return index


def _v2_collector_series(index):
    collector_series = index.get("collector_series", [])
    if not isinstance(collector_series, list):
        return None
    series_by_id = {}
    for series in collector_series:
        if (not isinstance(series, dict) or not isinstance(series.get("id"), str)
            or series["id"] != series.get("series_id") or series["id"] in series_by_id
            or not isinstance(series.get("lane_id"), str)):
            return None
        series_by_id[series["id"]] = series
    return series_by_id


def _v2_lane_counts(lanes):
    lane_counts: dict[str, list[int]] = {}
    for lane in lanes:
        if not isinstance(lane, Mapping):
            return None
        lane_id = lane.get("id")
        event_count = _hot_path_v2_count(lane.get("event_count"))
        sample_count = _hot_path_v2_count(lane.get("sample_count"))
        collector_count = _hot_path_v2_count(lane.get("collector_metric_count", 0))
        if (
            not isinstance(lane_id, str)
            or not lane_id
            or lane_id in lane_counts
            or event_count is None
            or sample_count is None
            or collector_count is None
        ):
            return None
        lane_counts[lane_id] = [event_count, sample_count, collector_count, 0, 0, 0]
    return lane_counts


def _v2_page_metadata(page_descriptor, page_ids, lane_counts, paths, window_start, window_end):
    if not isinstance(page_descriptor, Mapping):
        return None
    page_id = page_descriptor.get("id")
    lane_id = page_descriptor.get("lane_id")
    path = page_descriptor.get("data_path")
    page_start = _hot_path_v2_integer(page_descriptor.get("start_ns"))
    page_end = _hot_path_v2_integer(page_descriptor.get("end_ns"))
    page_counts = [
        _hot_path_v2_count(page_descriptor.get(name, 0) if name == "collector_metric_count" else page_descriptor.get(name))
        for name in (
            "event_count",
            "sample_count",
            "support_band_count",
            "collector_metric_count",
            "record_count",
        )
    ]
    size = _hot_path_v2_count(page_descriptor.get("size_bytes"))
    if (
        not isinstance(page_id, str)
        or not page_id
        or page_id in page_ids
        or lane_id not in lane_counts
        or not isinstance(path, str)
        or path in paths
        or page_start is None
        or page_end is None
        or not (window_start <= page_start < page_end <= window_end)
        or any(value is None for value in page_counts)
        or page_counts[4] != sum(page_counts[:4])
        or size is None
        or size > _HOT_PATH_V2_RESOURCE_MAX_BYTES
    ):
        return None
    return page_id, lane_id, path, page_start, page_end, page_counts, size


def _v2_page_arrays(bundle, declared, metadata, window_id):
    page_id, lane_id, path, page_start, page_end, page_counts, size = metadata
    page_result = _hot_path_v2_jsonp(
        bundle, declared, path, "globalThis.OVPERF_HOT_PATH_PAGE"
    )
    if page_result is None or page_result[1] != size:
        return None
    page, _ = page_result
    arrays = [page.get(name) for name in ("events", "samples", "support_bands")]
    arrays.append(page.get("collector_metrics", []))
    if (
        page.get("schema") != _HOT_PATH_V2_PAGE_SCHEMA
        or page.get("id") != page_id
        or page.get("window_id") != window_id
        or page.get("lane_id") != lane_id
        or _hot_path_v2_integer(page.get("start_ns")) != page_start
        or _hot_path_v2_integer(page.get("end_ns")) != page_end
        or any(not isinstance(records, list) for records in arrays)
        or [len(records) for records in arrays] != page_counts[:4]
    ):
        return None
    return arrays


def _v2_record_bounds(record, kind, metadata, window_end, series_by_id, seen_series):
    page_id, lane_id, _path, page_start, page_end, _counts, _size = metadata
    if (
        not isinstance(record, Mapping)
        or record.get("page_id") != page_id
        or (record.get("lane_id") if kind == "collector_metric" else _hot_path_v2_lane_id(record)) != lane_id
    ):
        return None
    if kind == "collector_metric":
        if not valid_collector_record(record, series_by_id.get(record.get("series_id"))):
            return None
        seen_series.add(record["series_id"])
    if kind in {"sample", "collector_metric"}:
        timestamp = _hot_path_v2_integer(record.get("timestamp_ns"))
        if timestamp is None or not (page_start <= timestamp < page_end):
            return None
        return timestamp, min(window_end, timestamp + 1)
    start = _hot_path_v2_integer(record.get("start_ns"))
    end = _hot_path_v2_integer(record.get("end_ns"))
    if start is None or end is None or not (page_start <= start < end <= page_end):
        return None
    return start, end


def _v2_record_identity(record, kind, page_id, event_pages, parent_checks, remaining_identities):
    if kind == "support":
        return True
    record_id = record.get("id")
    if record_id is None:
        return False
    record_key = str(record_id)
    if kind == "event":
        if record_key in event_pages:
            return False
        event_pages[record_key] = page_id
        parent_id = record.get("parent_id")
        parent_page_id = record.get("parent_page_id")
        if parent_page_id is not None and not isinstance(
            parent_page_id, str
        ):
            return False
        parent_checks.append(
            (
                None if parent_id is None else str(parent_id),
                parent_page_id,
            )
        )
    identity = record.get("source_id", record.get("id"))
    if identity is not None:
        identity = str(identity)
        identity_key = (identity, kind)
        if identity_key in remaining_identities:
            return False
        remaining_identities[identity_key] = page_id
    return True


def _v2_record_checker(window_end, series_by_id, seen_series, event_pages, parent_checks, remaining_identities):
    def check(record, kind, metadata):
        bounds = _v2_record_bounds(record, kind, metadata, window_end, series_by_id, seen_series)
        if bounds is None:
            return None
        if not _v2_record_identity(record, kind, metadata[0], event_pages, parent_checks, remaining_identities):
            return None
        return bounds
    return check


def _v2_page_records(arrays, metadata, check_record):
    _page_id, _lane_id, _path, page_start, page_end, _counts, _size = metadata
    record_bounds = []
    for kind, records in zip(("event", "sample", "support", "collector_metric"), arrays, strict=True):
        for record in records:
            bounds = check_record(record, kind, metadata)
            if bounds is None:
                return False
            record_bounds.append(bounds)
    if (
        not record_bounds
        or min(start for start, _end in record_bounds) != page_start
        or max(end for _start, end in record_bounds) != page_end
    ):
        return False
    return True


def _v2_window_pages(bundle, declared, descriptor, index, identity, lane_counts, check_record):
    window_id, window_start, window_end = identity
    page_ids = set()
    paths = {str(descriptor.get("data_path"))}
    observed_records = 0
    for page_descriptor in index["pages"]:
        metadata = _v2_page_metadata(page_descriptor, page_ids, lane_counts, paths, window_start, window_end)
        if metadata is None:
            return None
        arrays = _v2_page_arrays(bundle, declared, metadata, window_id)
        if arrays is None:
            return None
        page_id, lane_id, path, _start, _end, page_counts, _size = metadata
        page_ids.add(page_id)
        paths.add(path)
        lane_counts[str(lane_id)][3] += page_counts[0]
        lane_counts[str(lane_id)][4] += page_counts[1]
        lane_counts[str(lane_id)][5] += page_counts[3]
        observed_records += page_counts[0] + page_counts[1] + page_counts[3]
        if not _v2_page_records(arrays, metadata, check_record):
            return None
    return observed_records, page_ids, paths


def _v2_window_coverage(window, header, window_id, series_by_id, lane_counts, seen_series):
    if seen_series != set(series_by_id) or any(values[:3] != values[3:] for values in lane_counts.values()):
        return False
    metric_count = sum(values[2] for values in lane_counts.values())
    for owner in (window, header):
        if "collector_coverage" in owner and not valid_collector_coverage(
            owner["collector_coverage"], window_id, metric_count, series_by_id.values()
        ):
            return False
    return True


def _v2_parent_pages(event_pages, parent_checks):
    for parent_id, parent_page_id in parent_checks:
        expected_parent_page = (
            event_pages.get(parent_id) if parent_id is not None else None
        )
        if parent_page_id != expected_parent_page:
            return False
    return True


def _v2_shard_metadata(shard_descriptor, shard_ids, prefixes, paths):
    if not isinstance(shard_descriptor, Mapping):
        return None
    shard_id = shard_descriptor.get("id")
    prefix = shard_descriptor.get("prefix")
    path = shard_descriptor.get("data_path")
    entry_count = _hot_path_v2_count(shard_descriptor.get("entry_count"))
    size = _hot_path_v2_count(shard_descriptor.get("size_bytes"))
    if (
        not isinstance(shard_id, str)
        or not shard_id
        or shard_id in shard_ids
        or not isinstance(prefix, str)
        or not re.fullmatch(r"[0-9a-f]{2}", prefix)
        or prefix in prefixes
        or not isinstance(path, str)
        or path in paths
        or entry_count is None
        or size is None
        or size > _HOT_PATH_V2_RESOURCE_MAX_BYTES
    ):
        return None
    return shard_id, prefix, path, entry_count, size


def _v2_shard_entries(bundle, declared, metadata, window_id):
    shard_id, prefix, path, entry_count, size = metadata
    shard_result = _hot_path_v2_jsonp(
        bundle, declared, path, "globalThis.OVPERF_HOT_PATH_IDENTITIES"
    )
    if shard_result is None or shard_result[1] != size:
        return None
    shard, _ = shard_result
    entries = shard.get("entries")
    if (
        shard.get("schema") != _HOT_PATH_V2_IDENTITIES_SCHEMA
        or shard.get("id") != shard_id
        or shard.get("window_id") != window_id
        or shard.get("prefix") != prefix
        or not isinstance(entries, list)
        or len(entries) != entry_count
    ):
        return None
    return entries


def _v2_match_shard(entries, prefix, page_ids, remaining_identities):
    for entry in entries:
        if (
            not isinstance(entry, list)
            or len(entry) != 3
            or any(not isinstance(value, str) for value in entry)
        ):
            return False
        identity, page_id, kind = entry
        identity_key = (identity, kind)
        if (
            _hot_path_v2_identity_prefix(identity) != prefix
            or page_id not in page_ids
            or kind not in {"event", "sample", "collector_metric"}
            or remaining_identities.get(identity_key) != page_id
        ):
            return False
        remaining_identities.pop(identity_key)
    return True


def _v2_window_shards(bundle, declared, index, window_id, page_ids, paths, remaining_identities):
    shard_ids, prefixes = set(), set()
    for shard_descriptor in index["identity_shards"]:
        metadata = _v2_shard_metadata(shard_descriptor, shard_ids, prefixes, paths)
        if metadata is None:
            return False
        entries = _v2_shard_entries(bundle, declared, metadata, window_id)
        if entries is None:
            return False
        shard_id, prefix, path, _count, _size = metadata
        if not _v2_match_shard(entries, prefix, page_ids, remaining_identities):
            return False
        shard_ids.add(shard_id)
        prefixes.add(prefix)
        paths.add(path)
    return not remaining_identities


def _validate_hot_path_v2_window(bundle: Path, declared: set[str], window: Any) -> bool:
    if not isinstance(window, Mapping):
        return False
    descriptor = window.get("detail_index")
    if descriptor is None:
        return window.get("detail_available") is not True and "collector_coverage" not in window
    if not isinstance(descriptor, Mapping) or window.get("detail_available") is False:
        return False
    identity = _v2_window_identity(window, descriptor)
    if identity is None:
        return False
    index = _v2_window_index(bundle, declared, descriptor, identity)
    if index is None:
        return False
    series_by_id = _v2_collector_series(index)
    if series_by_id is None:
        return False
    lane_counts = _v2_lane_counts(index["lanes"])
    if lane_counts is None:
        return False
    seen_series, event_pages, remaining_identities, parent_checks = set(), {}, {}, []
    check_record = _v2_record_checker(identity[2], series_by_id, seen_series, event_pages, parent_checks, remaining_identities)
    pages = _v2_window_pages(bundle, declared, descriptor, index, identity, lane_counts, check_record)
    if pages is None:
        return False
    observed_records, page_ids, paths = pages
    if observed_records != _hot_path_v2_count(index.get("record_count")):
        return False
    if not _v2_window_coverage(window, index["header"], identity[0], series_by_id, lane_counts, seen_series):
        return False
    if not _v2_parent_pages(event_pages, parent_checks):
        return False
    del check_record, event_pages, parent_checks
    return _v2_window_shards(bundle, declared, index, identity[0], page_ids, paths, remaining_identities)
