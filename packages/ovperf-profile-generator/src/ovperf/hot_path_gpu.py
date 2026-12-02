# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recorded GPU adapters for the Nsight Systems SQLite export schema.

Schema source: https://docs.nvidia.com/nsight-systems/AnalysisGuide/#sqlite-schema-reference
CPU API spans are association metadata, never device execution. Missing fields
and ambiguous correlations stay explicit; no association uses temporal overlap.
"""
from __future__ import annotations

from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import sqlite3

from .hot_path_v3 import _columns, _quote, _tables, _sqlite_cache_mib
from .profile_common import _fast_json_writer, _json_loads


def _integer(value, field):
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"malformed GPU {field}: expected an integer")
    return value


def _pid(tid):
    return str((_integer(tid, "globalTid") >> 24) << 24) if tid is not None else None


def _text_id(value):
    return str(_integer(value, "identifier")) if value is not None else None


CUDA_API_MIN_DURATION_NS = 100_000
_SYNC_APIS = frozenset({"cudaEventSynchronize", "cudaStreamSynchronize",
    "cudaDeviceSynchronize", "cuEventSynchronize", "cuStreamSynchronize",
    "cuCtxSynchronize"})


def synchronization_api(name):
    name = name or ""
    base = name.partition("_")[0]
    return base in _SYNC_APIS and re.fullmatch(r"(?:_(?:v\d+|ptsz|ptds))*", name[len(base):]) is not None


def _cuda_api_record(row, name, selected, label, policy):
    start, end = _integer(row["start"], "host start"), _integer(row["end"], "host end")
    if end < start:
        raise ValueError("malformed GPU host interval (CUDA API)")
    pid = _pid(row["globalTid"])
    if not selected(pid, start, end):
        return None
    title = label(row["nameId"])
    sync = synchronization_api(title)
    if end == start or end - start < CUDA_API_MIN_DURATION_NS and not sync:
        policy["omitted_short_calls"] += 1
        return None
    identity = f"{name}:{row['_source_rowid']}"

    return {"id": identity, "source_id": identity, "source_table": name,
        "process": pid, "global_tid": str(row["globalTid"]),
        "lane_id": str(row["globalTid"]), "start_ns": str(start), "end_ns": str(end),
        "label": title or "Unresolved CUDA API", "name_resolved": title is not None,
        "synchronization": sync, "context_id": _text_id(row.get("contextId")),
        "correlation_id": _text_id(row.get("correlationId")),
        "stack_reference": _text_id(row.get("callchainId")),
        "api_backtrace": "not-exported", "measurement": "host-api-elapsed"}

def _ingest_cuda_apis(store, supported, capabilities, rows, selected, label, emit):
    for name in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        capability = "cuda_api_" + name.rsplit("_", 1)[-1].lower()
        table = supported(name, {"start", "end", "globalTid", "nameId"}, capability)
        policy = capabilities[capability]
        policy.update(min_duration_ns=str(CUDA_API_MIN_DURATION_NS),
                      retain_synchronization=True, omitted_short_calls=0)
        if table is None:
            continue
        for source_row in rows(table):
            row = dict(source_row)
            if row["_source_rowid"] % 2048 == 0:
                store.tick("gpu-extraction")
            record = _cuda_api_record(row, name, selected, label, policy)
            if record is None:
                continue
            emit("cuda_api", record, capability)


def _gpu_host_json(host, writer):
    # This private payload contains only exact strings and None constructed
    # below. Its spelling is not published; associations are canonicalized
    # by Store.insert. Preserve stdlib handling of unusual Unicode.
    if writer is not None:
        try:
            return writer(host).decode('utf-8')
        except (ValueError, TypeError):
            pass
    return json.dumps(host)


def _gpu_host_record(row, name, api, label, writer):
    start, end = _integer(row["start"], "host start"), _integer(row["end"], "host end")
    if end < start:
        raise ValueError("malformed GPU host interval")
    identity = f"{name}:{row.get('id', row['_source_rowid'])}"
    host = {"source_id": identity, "global_tid": str(row["globalTid"]),
            "start_ns": str(start), "end_ns": str(end), "label": label(row["nameId"]),
            "interface_address": _text_id(row.get("interfaceAddress"))}
    corr = _integer(row["correlationId"], "correlationId")
    last = row.get("endCorrelationId")
    host_row = (api, _pid(row["globalTid"]), _text_id(row.get("contextId")),
                corr, _integer(last, "endCorrelationId") if last is not None else corr,
                _gpu_host_json(host, writer))
    return host_row


def _flush_gpu_hosts(store, host_rows):
    if host_rows:
        store.db.executemany('INSERT INTO gpu_hosts VALUES(?,?,?,?,?,?)', host_rows)
        host_rows.clear()
    return 0


def _stage_gpu_host(store, host_row, host_rows, host_bytes, batch_hosts):
    if batch_hosts:
        # Bound both row count and Python string storage; a single
        # oversized row is written immediately, never accumulated.
        width = 512 + 4 * sum(len(value) for value in host_row if isinstance(value, str))
        if host_rows and host_bytes + width > 1024**2:
            host_bytes = _flush_gpu_hosts(store, host_rows)
        host_rows.append(host_row)
        host_bytes += width
        if len(host_rows) >= 256 or host_bytes >= 1024**2:
            host_bytes = _flush_gpu_hosts(store, host_rows)
    else:
        store.db.execute('INSERT INTO gpu_hosts VALUES(?,?,?,?,?,?)', host_row)
    return host_bytes


def _ingest_gpu_hosts(store, db, tables, rows, label, batch_hosts, writer):
    lookup_index = 'CREATE INDEX gpu_host_lookup ON gpu_hosts(api,pid,corr,last_corr,context)'
    host_rows = []
    host_bytes = 0


    for api, name in (("cuda", "CUPTI_ACTIVITY_KIND_RUNTIME"), ("vulkan", "VULKAN_API")):
        table = tables.get(name.lower())
        required = {"start", "end", "globalTid", "correlationId", "nameId"}
        if table is None or not required <= _columns(db, table):
            continue
        for row in rows(table):
            row = dict(row)
            if row["correlationId"] is None or row["globalTid"] is None:
                continue
            host_row = _gpu_host_record(row, name, api, label, writer)
            host_bytes = _stage_gpu_host(store, host_row, host_rows, host_bytes, batch_hosts)
            if row["_source_rowid"] % 2048 == 0:
                store.tick("gpu-extraction")

    if batch_hosts:
        _flush_gpu_hosts(store, host_rows)
        store.db.execute(lookup_index)


def _index_vulkan_ranges(store):
    vulkan_ranges=False
    if store.db.execute("SELECT 1 FROM gpu_hosts WHERE api='vulkan' LIMIT 1").fetchone():
        try:
            store.db.execute('CREATE VIRTUAL TABLE gpu_host_ranges USING rtree(n,corr_min,corr_max)')
        except sqlite3.OperationalError as exc:
            if 'no such module: rtree' not in str(exc): raise
        else:
            # Preserve the original behavior for atypical backwards host
            # ranges, including queries whose own correlation is reversed.
            if not store.db.execute("SELECT 1 FROM gpu_hosts WHERE api='vulkan' AND corr>last_corr LIMIT 1").fetchone():
                store.db.execute("INSERT INTO gpu_host_ranges SELECT rowid,corr,last_corr FROM gpu_hosts WHERE api='vulkan'")
                vulkan_ranges=True

    return vulkan_ranges


def _decorate_gpu_activity(record, row, kind, vulkan, text, graph_id, queue):
    if vulkan:
        record.update(debug_label=text, queue_identity="recorded" if queue else "unavailable",
                      event_class=_text_id(row.get("eventClass")))
    if kind == "cuda_graph":
        record.update(graph_id=graph_id, graph_exec_id=_text_id(row.get("graphExecId")),
                      label=f"CUDA graph {graph_id}" if graph_id is not None else "CUDA graph",
                      name_resolved=False, node_detail="not-exported")
    if row.get("bytes") is not None:
        count = _integer(row["bytes"], "bytes")
        if count < 0:
            raise ValueError("malformed GPU activity byte count")
        record["byte_count"] = str(count)


def _gpu_activity_labels(row, name, kind, label, link):
    vulkan = kind == "vulkan_workload"
    host = link.get("host", {})
    queue = host.get("interface_address") if vulkan and host.get("label") in {"vkQueueSubmit", "vkQueueSubmit2", "vkQueueSubmit2KHR"} else None
    identity = f"{name}:{row['_source_rowid']}"
    text = label(row.get("textId")) if vulkan else None
    title = text or label(row.get("demangledName", row.get("shortName", row.get("nameId"))))
    graph_id = _text_id(row.get("graphId")) if kind == "cuda_graph" else None
    return queue, identity, text, title, graph_id


def _gpu_activity_record(row, name, kind, pid, label, association):
    vulkan = kind == "vulkan_workload"
    start, end = row["start"], row["end"]
    device = _text_id(row.get("gpu" if vulkan else "deviceId"))
    context, stream = _text_id(row.get("contextId")), _text_id(row.get("streamId"))
    api = "vulkan" if vulkan else "cuda"
    link = association(api, pid, context, row.get("correlationId"), row.get("endCorrelationId"))
    queue, identity, text, title, graph_id = _gpu_activity_labels(row, name, kind, label, link)
    record = {"id": identity, "source_id": identity, "source_table": name,
              "api": api, "activity_kind": kind, "device_id": device, "process": pid,
              "context_id": context, "stream_id": stream, "queue_id": queue,
              "lane_id": json.dumps([api, device, pid, context, queue if vulkan else stream], separators=(",", ":")),
              "start_ns": str(start), "end_ns": str(end), "label": title or kind.replace("_", " "),
              "name_resolved": title is not None, "correlation_id": _text_id(row.get("correlationId")),
              "end_correlation_id": _text_id(row.get("endCorrelationId")), "association": link}
    _decorate_gpu_activity(record, row, kind, vulkan, text, graph_id, queue)
    return record


def _gpu_activity_columns(kind):
    vulkan = kind == "vulkan_workload"
    required = {"start", "end", "nameId", "gpu", "contextId"} if vulkan else {"start", "end", "deviceId", "contextId", "streamId"}
    if kind == "cuda_graph":
        required |= {"globalPid", "graphId", "correlationId"}
    return required


def _ingest_gpu_activities(supported, rows, selected, label, association, emit):
    for name, kind in (("CUPTI_ACTIVITY_KIND_KERNEL", "cuda_kernel"),
                       ("CUPTI_ACTIVITY_KIND_GRAPH_TRACE", "cuda_graph"),
                       ("CUPTI_ACTIVITY_KIND_MEMCPY", "cuda_copy"),
                       ("CUPTI_ACTIVITY_KIND_MEMSET", "cuda_set"),
                       ("VULKAN_WORKLOAD", "vulkan_workload")):
        vulkan = kind == "vulkan_workload"
        required = _gpu_activity_columns(kind)
        table = supported(name, required, kind)
        if table is None:
            continue
        for source_row in rows(table):
            row = dict(source_row)
            start, end = _integer(row["start"], "start"), _integer(row["end"], "end")
            if end <= start:
                raise ValueError(f"malformed GPU interval in {name}:{row['_source_rowid']}: start={start}, end={end}")
            pid = _pid(row.get("globalTid")) if vulkan else _text_id(row.get("globalPid"))
            if not selected(pid, start, end):
                continue
            record = _gpu_activity_record(row, name, kind, pid, label, association)
            emit("gpu_activities", record, kind)


def _gpu_memory_operation(db, enum, row):
    operation = None
    if enum and {"id", "name"} <= _columns(db, enum):
        found = db.execute(f"SELECT name FROM {_quote(enum)} WHERE id=?", (row["memoryOperationType"],)).fetchone()
        operation = found[0] if found else None
    return operation


def _ingest_gpu_memory(supported, tables, rows, selected, db, emit):
    name = "CUDA_GPU_MEMORY_USAGE_EVENTS"
    table = supported(name, {"start", "globalPid", "deviceId", "contextId", "address", "bytes", "memoryOperationType"}, "memory")
    enum = tables.get("enum_cuda_dev_mem_event_oper")
    if table:
        for source_row in rows(table):
            row = dict(source_row)
            ts, count = _integer(row["start"], "memory timestamp"), _integer(row["bytes"], "bytes")
            if count < 0:
                raise ValueError("malformed GPU memory byte count")
            pid = _text_id(row["globalPid"])
            if not selected(pid, ts, ts + 1):
                continue
            operation = _gpu_memory_operation(db, enum, row)
            direction = {"allocation": 1, "deallocation": -1}.get(str(operation).lower())
            identity = f"{name}:{row['_source_rowid']}"
            device = _text_id(row["deviceId"])
            emit("gpu_memory", {"id": identity, "source_id": identity, "source_table": name,
                 "timestamp_ns": str(ts), "process": pid, "device_id": device,
                 "context_id": _text_id(row["contextId"]), "address": _text_id(row["address"]),
                 "lane_id": json.dumps(["memory", device, pid]), "label": operation or "Memory operation",
                 "operation": operation, "operation_id": _text_id(row["memoryOperationType"]),
                 "unit": "B", "byte_count": str(count), "delta_bytes": str(count * direction) if direction else None,
                 "baseline": "unknown", "ownership": "process"}, "memory")


def _gpu_metric_record(row, previous, ts, value, series):
    unit_match = re.search(r"\[([^\[\]]+)\]$", row["metricName"])
    unit = unit_match[1] if unit_match else None
    identity = f"GPU_METRICS:{row['_source_rowid']}"
    return {"id": identity, "source_id": identity, "source_table": "GPU_METRICS",
         "timestamp_ns": str(ts), "value": value, "unit": unit, "label": row["metricName"],
         "metric_id": str(row["metricId"]), "metric_type_id": str(row["typeId"]),
         "device_id": None, "device_source_id": str(row["sourceId"]), "process": None,
         "lane_id": "metric:" + series, "ownership": "device-wide",
         "sampling_interval_ns": None, "observed_spacing_ns": str(ts - previous[0]) if previous else None,
         "interpolation": "none", "device_mapping": "recorded generic source; device index unavailable"}


def _gpu_metric_value(row):
    ts = _integer(row["timestamp"], "metric timestamp")
    value = row["value"]
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("malformed GPU metric value")
    if row["sourceId"] is None or row["metricName"] is None:
        raise ValueError("malformed GPU metric descriptor reference")
    return ts, value


def _ingest_gpu_metrics(supported, tables, db, selected, store, emit, capabilities):
    table = supported("GPU_METRICS", {"timestamp", "typeId", "metricId", "value"}, "metrics")
    meta = tables.get("target_info_gpu_metrics")
    if table and (meta is None or not {"typeId", "metricId", "sourceId", "metricName"} <= _columns(db, meta)):
        capabilities["metrics"].update(state="unsupported", reason="Recorded metric descriptions are unavailable.")
        table = None
    if table:
        sql = (f"SELECT g.rowid AS _source_rowid,g.*,m.sourceId,m.metricName FROM {_quote(table)} g "
               f"LEFT JOIN {_quote(meta)} m ON g.typeId=m.typeId AND g.metricId=m.metricId "
               "ORDER BY g.typeId,g.metricId,g.timestamp,g.rowid")
        for row in db.execute(sql):
            ts, value = _gpu_metric_value(row)
            if not selected(None, ts, ts + 1, device_wide=True):
                continue
            series = json.dumps([row["sourceId"], row["typeId"], row["metricId"]])
            previous = store.db.execute("SELECT ts FROM gpu_metric_previous WHERE series=?", (series,)).fetchone()
            store.db.execute("INSERT OR REPLACE INTO gpu_metric_previous VALUES(?,?)", (series, ts))
            emit("gpu_metrics", _gpu_metric_record(row, previous, ts, value, series), "metrics")


def _gpu_association_query(api, pid, context, corr, last, vulkan_ranges):
    if pid is None or corr is None:
        return {"state": "unmatched", "reason": "Missing recorded process/correlation identity."}
    corr = _integer(corr, "correlationId")
    last = corr if last is None else _integer(last, "endCorrelationId")
    # CUDA correlations are exact IDs. Range matching belongs to Vulkan
    # and would scan every preceding runtime call for each CUDA activity.
    predicate = "corr<=? AND last_corr>=?" if api == "vulkan" else "corr=? AND last_corr=?"
    sql = "SELECT payload,context FROM gpu_hosts WHERE api=? AND pid=? AND " + predicate
    params = [api, pid, corr, last]
    if api == "vulkan" and vulkan_ranges:
        sql = ("SELECT payload,context FROM gpu_host_ranges bounds CROSS JOIN gpu_hosts "
               "ON gpu_hosts.rowid=bounds.n WHERE bounds.corr_min<=? AND bounds.corr_max>=? "
               "AND api=? AND pid=? AND " + predicate)
        params = [corr,last,*params]
    if api == "vulkan":
        if context is None:
            return {"state": "unmatched", "reason": "Missing recorded Vulkan context."}
        sql += " AND context=?"
        params.append(context)
    elif context is not None:
        # Older CUDA runtime schemas omit context. A recorded context,
        # however, must never contradict the device activity's owner.
        sql += " AND (context IS NULL OR context=?)"
        params.append(context)
    return sql, params


def _gpu_association(store, sql, params, context, batch_hosts):
    matches = store.db.execute(sql + " LIMIT 2", params).fetchall()
    if len(matches) == 1:
        basis = ("recorded process/context/correlation" if context is not None and matches[0][1] is not None
                 else "recorded process/correlation; context unavailable")
        return {"state": "matched", "basis": basis, "host": (_json_loads(matches[0][0]) if batch_hosts else json.loads(matches[0][0]))}
    return {"state": "ambiguous" if matches else "unmatched", "reason": "No unique recorded host association."}


def _gpu_supported_table(db, tables, capabilities, name, columns, capability):
    table = tables.get(name.lower())
    state = "absent" if table is None else "unsupported"
    capabilities[capability] = {"state": state, "count": 0, "source_table": name}
    if table is None:
        capabilities[capability]["reason"] = "No recorded table; collection intent is unknown."
        return None
    if not set(columns) <= _columns(db, table):
        capabilities[capability]["reason"] = "Export schema lacks required fields."
        return None
    capabilities[capability]["state"] = "empty"
    return table


def _gpu_selected(pid, start, end, pids, lower, upper, device_wide=False):
    return ((pids is None or device_wide or pid is not None and int(pid) in pids)
            and (lower is None or end > int(lower)) and (upper is None or start < int(upper)))


def ingest_gpu(store, sqlite_path):
    """Stream supported rows into the bounded v3 working database."""
    cache=_sqlite_cache_mib(8)
    db = sqlite3.connect(Path(sqlite_path).resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    db.execute(f"PRAGMA cache_size={-cache*1024}")
    db.execute("PRAGMA temp_store=FILE")
    tables = _tables(db)
    capabilities = store.metadata.setdefault("capabilities", {}).setdefault("gpu", {})
    pids = getattr(store, "selected_global_pids", None)
    lower, upper = store.scope.get("start_ns"), store.scope.get("end_ns")

    @lru_cache(maxsize=4096)
    def label(identity):
        if identity is None or "stringids" not in tables:
            return None
        row = db.execute(f"SELECT value FROM {_quote(tables['stringids'])} WHERE id=?", (identity,)).fetchone()
        return str(row[0]) if row else None

    def supported(name, columns, capability):
        return _gpu_supported_table(db, tables, capabilities, name, columns, capability)
    def selected(pid, start, end, *, device_wide=False):
        return _gpu_selected(pid, start, end, pids, lower, upper, device_wide)
    def emit(kind, record, capability):
        record["source_sha256"] = store.source.get("sha256")
        store.insert(kind, record)
        capabilities[capability]["count"] += 1
        capabilities[capability]["state"] = "recorded"
        if capabilities[capability]["count"] % 2048 == 0:
            store.tick("gpu-extraction")

    def rows(table):
        return db.execute(f"SELECT rowid AS _source_rowid, * FROM {_quote(table)}")

    store.db.executescript("""
        CREATE TABLE gpu_hosts(api TEXT,pid TEXT,context TEXT,corr INTEGER,last_corr INTEGER,payload TEXT);
        CREATE TABLE gpu_metric_previous(series TEXT PRIMARY KEY,ts INTEGER);
    """)
    batch_hosts = os.environ.get('OVPERF_PROFILE_GPU_HOST_BATCHES') == '1'
    lookup_index = 'CREATE INDEX gpu_host_lookup ON gpu_hosts(api,pid,corr,last_corr,context)'
    if not batch_hosts:
        store.db.execute(lookup_index)
    writer = (_fast_json_writer() if batch_hosts and
              os.environ.get('OVPERF_PROFILE_FAST_JSON') == '1' else None)
    try:
        _ingest_cuda_apis(store, supported, capabilities, rows, selected, label, emit)
        _ingest_gpu_hosts(store, db, tables, rows, label, batch_hosts, writer)
        # Vulkan uses correlation intervals; a B-tree range on corr would
        # repeatedly scan preceding host calls. Use outward-rounded candidates
        # followed by the original exact integer/ownership predicates.
        vulkan_ranges = _index_vulkan_ranges(store)
        def association(api, pid, context, corr, last=None):
            query = _gpu_association_query(api, pid, context, corr, last, vulkan_ranges)
            if isinstance(query, dict):
                return query
            sql, params = query
            return _gpu_association(store, sql, params, context, batch_hosts)

        _ingest_gpu_activities(supported, rows, selected, label, association, emit)
        _ingest_gpu_memory(supported, tables, rows, selected, db, emit)
        _ingest_gpu_metrics(supported, tables, db, selected, store, emit, capabilities)
        if getattr(store,'_release_scratch_indexes',False):
            # Association payloads are embedded in their completed records.
            # Reuse staging pages before later indexes/selection allocate more.
            store.db.execute('DROP TABLE IF EXISTS gpu_host_ranges')
            store.db.execute('DROP TABLE gpu_hosts')
            store.db.execute('DROP TABLE gpu_metric_previous')
        store.db.commit()
        store.tick("gpu-extraction")
    finally:
        db.close()
