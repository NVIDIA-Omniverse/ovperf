# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stream recorded collector scalar doubles from an Nsight SQLite export.

Qualified with Nsight Systems 2026.5.1 / export schema 3.31.0. GenericCounters
is the recorded NVTX counter source name, not a source-group enum value. Its
numeric IDs are opaque.
The generic export omits counter units and direct domain links. Documented
collector units are labeled fallbacks; ambiguous domain/device links stay null.
"""
from __future__ import annotations

from functools import lru_cache
import json
import math
import re


# The ovperf collector's metric definitions, without a runtime
# dependency on the collector/native library. These are definitions, not rates
# or evidence that a generic GPU ratio used one particular sampling backend.
_METRICS = (
    (r"cpu\.(process|system|cgroup)\.utilization_ratio", "ratio"),
    (r"cpu\.(process|children)\.(user|system)_s", "s"),
    (r"cpu\.frequency_mhz\.(min|mean|max|core(?a:\d+))", "MHz"),
    (r"process\.memory\.(rss|rss_anon|rss_file|rss_shmem|peak_rss)_bytes", "B"),
    (r"process\.io\.(read|write|rchar|wchar)_bytes", "B"),
    (r"process\.tree\.rss_bytes", "B"),
    (r"process\.(tree\.process|threads)_count", "count"),
    (r"system\.memory\.available_bytes", "B"),
    (r"scope\..+\.duration_ms|rate\..+\.interval_ms", "ms"),
)
_GPU_METRICS = (
    (r"(nvml_)?(memory_)?utilization_ratio|sm_occupancy_ratio|graphics_util_ratio|dram_bw_util_ratio", "ratio"),
    (r"memory\.(used|reserved|attributed|residual)_bytes|process\.pid(?a:\d+)\.memory_bytes", "B"),
    (r"process\.pid(?a:\d+)\.active_count|process\.observed_count", "count"),
    (r"process\.(query_status|complete|compute_status|graphics_status)_code|.+\.nvml_status_code", "code"),
    (r"clock_sm_mhz", "MHz"),
    (r"clock_events\.reasons_mask", "bitmask"),
    (r"clock_events\.(sw_power_cap|sync_boost|sw_thermal|hw_thermal|hw_power_brake)_s", "s"),
    (r"(memory\.)?temperature_c", "degC"),
)


def _metric_scope(name):
    if name.startswith(("cpu.system.", "cpu.frequency_", "system.")):
        return "host"
    if name.startswith("cpu.cgroup."):
        return "cgroup"
    if name.startswith(("process.tree.", "cpu.children.")):
        return "process-tree"
    return "process"


def _gpu_source(suffix):
    if suffix.startswith("nvml_"):
        return "NVML"
    if suffix in {"utilization_ratio", "memory_utilization_ratio"}:
        return "unknown-or-mixed"
    return None


def _metric(name):
    for pattern, unit in _METRICS:
        if re.fullmatch(pattern, name):
            return unit, _metric_scope(name), None, None
    for pattern, unit in _GPU_METRICS:
        match = re.fullmatch(r"gpu\.((?a:\d+))\.((?:" + pattern + r"))", name)
        if match:
            suffix = match[2]
            source = _gpu_source(suffix)
            scope = "device-process" if re.match(r"process\.pid(?a:\d+)\.", suffix) else "device"
            return unit, scope, match[1], source
    return None


def _integer(value):
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("Invalid integer or broken generic-event reference.")
    return value


def series_descriptor(record):
    """Return bounded catalog metadata without retaining an arbitrary sample."""
    return {"id": record["series_id"], **{
        key: value for key, value in record.items()
        if key not in {"id", "source_id", "generic_event_id", "timestamp_ns", "value"}}}


def _collector_manifest_devices(manifest, device_index):
    entries = manifest["devices"]
    if not isinstance(entries, list):
        raise ValueError("Invalid collector device manifest.")
    for entry in entries:
        if entry.get("series_prefix") != f"gpu.{device_index}":
            continue
        candidate = {"index": device_index,
                     "nvml_index": str(_integer(entry["nvml_index"])),
                     "uuid": entry.get("uuid"), "pci_bus_id": entry.get("pci_bus_id")}
        if any(v is not None and not isinstance(v, str) for v in candidate.values()):
            raise ValueError("Invalid device identity.")
        yield candidate


def _collector_device(manifests, domain, device, device_index, diagnostics, tick):
    mapping = None
    if len(manifests) != 1:
        return domain, device
    for row in manifests:
        if tick:
            tick()
        # shortcut: manifests are capped at 1 MiB; extend the bundle resource contract for larger metadata.
        if len(row[0]) > 1024 * 1024:
            raise RuntimeError("Collector device manifest exceeds 1 MiB.")
        try:
            manifest = json.loads(row[0].split(":", 1)[1])
            for candidate in _collector_manifest_devices(manifest, device_index):
                if mapping is not None and mapping != candidate:
                    return domain, device
                mapping = candidate
        except (ValueError, TypeError, KeyError, AttributeError):
            diagnostics["rejected"] += 1
            diagnostics["reason"] = "Invalid collector device manifest; mapping remains unknown."
            return domain, device
    return domain, mapping or device


def _collector_sample(row, selected, lower, upper):
    event, timestamp, tid, type_id, source, field, value, name, _source_name, field_ref, field_type, size, field_name, offset = row
    event, timestamp, type_id, source, field = map(_integer, (event,timestamp,type_id,source,field))
    pid = (_integer(tid) >> 24) << 24 if tid is not None else None
    if (selected is not None and pid is not None and pid not in selected
            or lower is not None and timestamp < lower
            or upper is not None and timestamp >= upper):
        return None
    if field_ref is None or field_name is None:
        raise ValueError("Broken collector field reference.")
    if field_type != "Double" or size != 8 or offset != 0 or field_name != name:
        raise ValueError("Unsupported collector scalar field; expected a recorded double.")
    if not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError("Invalid non-finite or missing collector sample.")
    return event, timestamp, type_id, source, field, pid


def _collector_record(row, sample, metric, source_sha256, context):
    event, timestamp, type_id, source, field, pid = sample
    value, name, source_name, field_type = row[6], row[7], row[8], row[10]
    unit, scope, device_index, utilization_source = metric
    domain, device = context(name, pid, device_index)
    series = f"collector:{source_sha256}:{source}:{type_id}:{field}:{pid if pid is not None else 'unknown'}"
    source_id = f"GENERIC_EVENTS:{event}:{field}"
    record = {
        "id": f"{source_sha256}:{source_id}", "source_id": source_id,
        "generic_event_id": str(event), "series_id": series, "lane_id": series,
        "timestamp_ns": str(timestamp), "value": value, "label": name, "metric_name": name,
        "unit": unit, "unit_source": "collector-definition" if unit else "unknown",
        "source_ref": str(source), "type_ref": str(type_id), "field_ref": str(field),
        "global_pid": str(pid) if pid is not None else None,
        "process_id": str((pid >> 24) & 0xFFFFFF) if pid is not None else None,
        "measurement_scope": scope, "domain": domain, "device": device,
        "sampling_interval_ns": None, "utilization_source": utilization_source,
        "provenance": {"source_table": "GENERIC_EVENTS", "source_name": source_name,
                       "field_type": field_type, "unit": "collector-definition",
                       "domain": "unique recorded counter group/process" if domain else "unknown"},
    }
    return record


def _collector_schema(db, tables, diagnostics):
    required = {
        "GENERIC_EVENTS": {"genericEventId", "timestamp", "typeId"},
        "GENERIC_EVENT_DATA": {"genericEventId", "fieldIdx", "doubleVal"},
        "GENERIC_EVENT_TYPES": {"typeId", "sourceId", "nameId"},
        "GENERIC_EVENT_SOURCES": {"sourceId", "nameId"},
        "GENERIC_EVENT_TYPE_FIELDS": {"typeId", "fieldIdx", "fieldNameId", "type", "size", "offset"},
        "ENUM_NSYS_GENERIC_EVENT_FIELD_TYPE": {"id", "name"},
        "StringIds": {"id", "value"},
    }

    def supports(table, columns):
        return table.lower() in tables and set(columns) <= {
            row[1] for row in db.execute(f'PRAGMA table_info("{table}")')}

    for table, columns in required.items():
        if not supports(table, columns):
            diagnostics.update(state="unsupported", reason=f"Unsupported collector export schema: {table}.")
            return

    return supports


def _collector_context(db, supports, diagnostics, tick):
    # Optional native metadata is used only when its documented references
    # identify exactly one domain for the metric and emitting process.
    has_nvtx = supports("NVTX_EVENTS", {"domainId", "globalTid", "text", "textId"})
    has_domains = all(supports(table, cols) for table, cols in {
        "NVTX_COUNTER_GROUPS": {"domainId", "name"},
        "NVTX_EVENTS": {"domainId", "globalTid", "eventType", "text", "textId"},
        "ENUM_NSYS_EVENT_TYPE": {"id", "name"},
    }.items())

    @lru_cache(maxsize=128)
    def device_manifests(pid, domain_id):
        return db.execute("""
            SELECT COALESCE(e.text,s.value) FROM NVTX_EVENTS e
            LEFT JOIN StringIds s ON s.id=e.textId
            WHERE ((e.globalTid >> 24) << 24)=? AND (? IS NULL OR e.domainId=?)
              AND COALESCE(e.text,s.value) LIKE 'ovperf_collector.gpu_devices:%'
            LIMIT 2
        """, (pid, domain_id, domain_id)).fetchall()

    @lru_cache(maxsize=4096)
    def context(name, pid, device_index):
        device = ({"index": device_index, "nvml_index": None, "uuid": None, "pci_bus_id": None}
                  if device_index is not None else None)
        if not has_nvtx or pid is None:
            return None, device
        domains = db.execute("""
            SELECT DISTINCT g.domainId, COALESCE(e.text,s.value)
            FROM NVTX_COUNTER_GROUPS g
            JOIN NVTX_EVENTS e ON e.domainId=g.domainId
            JOIN ENUM_NSYS_EVENT_TYPE t ON t.id=e.eventType AND t.name='NvtxDomainCreate'
            LEFT JOIN StringIds s ON s.id=e.textId
            WHERE g.name=? AND ((e.globalTid >> 24) << 24)=? LIMIT 2
        """, (name, pid)).fetchall() if has_domains else []
        domain_id, domain = domains[0] if len(domains) == 1 else (None, None)
        if device is None:
            return domain, device
        return _collector_device(device_manifests(pid, domain_id), domain, device, device_index, diagnostics, tick)
    return context


def _collector_diagnostic_state(diagnostics, seen):
    if diagnostics["rejected"]:
        diagnostics["state"] = "partial"
    elif diagnostics["count"]:
        diagnostics["state"] = "available"
    elif seen:
        diagnostics.update(state="empty", reason="No collector samples in the selected process/time scope.")
    else:
        diagnostics.update(state="absent", reason="No recognized collector scalar counters were recorded.")


def _collector_row_metric(row):
    if row[8] != "GenericCounters" or not isinstance(row[7], str):
        return None
    return _metric(row[7])


def _collector_tables_present(tables):
    return "generic_events" in tables or "generic_event_data" in tables


def iter_collector(db, source_sha256, diagnostics, *, selected_global_pids=None,
                   start_ns=None, end_ns=None, tick=None):
    """Yield independent observations; finalize diagnostics when exhausted.

    The caller owns the read-only connection, output/resource accounting and
    atomic publication. SQLite integrity and caller budget errors propagate.
    Only per-row format errors become counted partial extraction diagnostics.
    """
    diagnostics.update(state="absent", count=0, rejected=0, reason=None)
    tables = {row[0].lower() for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not _collector_tables_present(tables):
        diagnostics["reason"] = "No generic counter tables; collection intent is unknown."
        return
    supports = _collector_schema(db, tables, diagnostics)
    if supports is None:
        return
    context = _collector_context(db, supports, diagnostics, tick)
    global_tid = "e.globalTid" if supports("GENERIC_EVENTS", {"globalTid"}) else "NULL"
    query = f"""
        SELECT e.genericEventId,e.timestamp,{global_tid},e.typeId,t.sourceId,
               d.fieldIdx,d.doubleVal,n.value,src.value,f.fieldIdx,ft.name,f.size,fn.value,f.offset
        FROM GENERIC_EVENTS e
        LEFT JOIN GENERIC_EVENT_DATA d ON d.genericEventId=e.genericEventId
        LEFT JOIN GENERIC_EVENT_TYPES t ON t.typeId=e.typeId
        LEFT JOIN GENERIC_EVENT_SOURCES s ON s.sourceId=t.sourceId
        LEFT JOIN StringIds n ON n.id=t.nameId
        LEFT JOIN StringIds src ON src.id=s.nameId
        LEFT JOIN GENERIC_EVENT_TYPE_FIELDS f ON f.typeId=e.typeId AND f.fieldIdx=d.fieldIdx
        LEFT JOIN ENUM_NSYS_GENERIC_EVENT_FIELD_TYPE ft ON ft.id=f.type
        LEFT JOIN StringIds fn ON fn.id=f.fieldNameId
    """
    selected = None if selected_global_pids is None else {int(pid) for pid in selected_global_pids}
    lower, upper = (int(start_ns) if start_ns is not None else None,
                    int(end_ns) if end_ns is not None else None)
    seen = False
    for row in db.execute(query):
        if tick:
            tick()
        try:
            metric = _collector_row_metric(row)
            if metric is None:
                continue
            seen = True
            sample = _collector_sample(row, selected, lower, upper)
            if sample is None:
                continue
        except (ValueError, TypeError) as exc:
            diagnostics["rejected"] += 1
            diagnostics["reason"] = str(exc)
            continue
        record = _collector_record(row, sample, metric, source_sha256, context)
        diagnostics["count"] += 1
        yield record
    _collector_diagnostic_state(diagnostics, seen)
