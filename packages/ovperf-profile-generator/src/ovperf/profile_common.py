# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared profile request, resource limits, locking and completion checks."""
from __future__ import annotations
import glob
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, Mapping
from weakref import WeakSet
import psutil

SCHEMA = "ovperf-hot-path-v2"


STATUS_SCHEMA = "ovperf-hot-path-analysis-v1"


GENERATOR_VERSION = "2026.10.25.1"


def collector_coverage(window_id, metric_count, series):
    """Describe final retained evidence using the viewer's default families."""
    families = set()
    for item in series:
        name = item.get("metric_name", "")
        if re.fullmatch(r"cpu\.(process|system|cgroup)\.utilization_ratio", name):
            families.add("cpu")
        elif re.fullmatch(r"gpu\.(?a:\d+)\.(nvml_)?utilization_ratio", name):
            families.add("gpu")
    return {"window_id": window_id, "metric_count": metric_count,
            "default_families": sorted(families)}


def valid_collector_coverage(hint, window_id, metric_count, series):
    return (isinstance(hint, dict) and type(hint.get("metric_count")) is int
            and hint == collector_coverage(window_id, metric_count, series))


DEFAULT_MAX_SECONDS = 3_600


DEFAULT_MAX_MEMORY_BYTES = 16 * 1024**3


DEFAULT_MAX_OUTPUT_BYTES = 4 * 1024**3


DEFAULT_MAX_TEMP_BYTES = 64 * 1024**3


class _ClosingSQLiteConnection(sqlite3.Connection):
    """Release scratch files even when tracebacks retain unfinished cursors."""

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._cursors=WeakSet()

    def cursor(self,*args,**kwargs):
        cursor=super().cursor(*args,**kwargs)
        self._cursors.add(cursor)
        return cursor

    def execute(self,*args,**kwargs):
        return self.cursor().execute(*args,**kwargs)

    def executemany(self,*args,**kwargs):
        return self.cursor().executemany(*args,**kwargs)

    def executescript(self,*args,**kwargs):
        return self.cursor().executescript(*args,**kwargs)

    def close(self):
        cursors = list(self._cursors)  # Closing a cursor can remove it from the WeakSet.
        for cursor in cursors: cursor.close()
        self._cursors.clear()
        super().close()


@lru_cache(maxsize=1)
def _fast_json_reader():
    try:
        import msgspec
    except ImportError:
        raise ValueError('OVPERF_PROFILE_FAST_JSON requires ovperf-profile-generator[fast-json]') from None
    return msgspec.json.decode,msgspec.DecodeError


@lru_cache(maxsize=1)
def _fast_json_writer():
    _fast_json_reader()  # Reuse the explicit optional-dependency error.
    import msgspec
    return msgspec.json.encode


_JSON_SCALARS=frozenset((str,int,bool,type(None)))


def _fast_json_compatible(value):
    """Only exact JSON scalar trees have matching stdlib/msgspec spelling."""
    kind=type(value)
    if kind in _JSON_SCALARS: return True
    if kind is list:
        return all(type(item) in _JSON_SCALARS or _fast_json_compatible(item) for item in value)
    if kind is dict:
        return all(type(key) is str and (type(item) in _JSON_SCALARS or _fast_json_compatible(item)) for key,item in value.items())
    # Floats (including negative zero/nonfinite), subclasses and other JSON
    # coercions keep the reference encoder. Bound deeply nested/cyclic trees
    # through the same fallback rather than changing their failure behavior.
    return False


def _json_encode(value,*,as_bytes):
    """Share the strict fast-path proof without changing text fallback behavior."""
    raw=None
    if os.environ.get('OVPERF_PROFILE_FAST_JSON')=='1':
        try:
            if _fast_json_compatible(value): raw=_fast_json_writer()(value,order='sorted')
        except (ValueError,TypeError,RecursionError):
            pass
    if raw is not None:
        return raw if as_bytes else raw.decode('utf-8')
    text=json.dumps(value,ensure_ascii=False,separators=(',',':'),sort_keys=True)
    return text.encode() if as_bytes else text


def _json_bytes(value):
    return _json_encode(value,as_bytes=True)


def _json_text(value):
    return _json_encode(value,as_bytes=False)


def _safe_json_bytes(value):
    """Canonical UTF-8 JSONP bytes shared by generation and validation."""
    return _escape_json_bytes(_json_bytes(value))


def _escape_json_bytes(raw):
    return (raw.replace(b'<',b'\\u003c').replace(b'>',b'\\u003e').replace(b'&',b'\\u0026')
            .replace(b'\xe2\x80\xa8',b'\\u2028').replace(b'\xe2\x80\xa9',b'\\u2029'))


def _json_loads(data,*,utf8_only=False):
    """Optional exact-value fast decoding, with standard JSON compatibility."""
    def standard():
        value=data.decode('utf-8') if utf8_only and isinstance(data,(bytes,bytearray)) else data
        return json.loads(value)
    if os.environ.get('OVPERF_PROFILE_FAST_JSON')!='1' or not isinstance(data,(str,bytes,bytearray)):
        return standard()
    decoder,error=_fast_json_reader()
    try:
        return decoder(data)
    except (error,UnicodeError):
        # Preserve the existing parser's nonfinite, BOM, surrogate and numeric
        # range behavior. Compressed page bodies still require strict UTF-8.
        return standard()


def collector_readers_ready() -> bool:
    return set(os.environ.get("OVPERF_HOT_PATH_COLLECTOR_READERS", "").split(",")) == {"ovperf", "dashboard-agent"}


def _canonical(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _canonical(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _context_references(record):
    references = []
    for raw in record.get("references") or []:
        if not isinstance(raw, Mapping):
            continue
        reference = {
            key: raw.get(key)
            for key in (
                "nodeid",
                "worker_run_name",
                "artifact_name",
                "render_first_firing_step_index",
                "render_warmup_frames",
            )
            if raw.get(key) is not None
        }
        if reference:
            references.append(reference)
    references.sort(
        key=lambda item: tuple(str(item.get(key) or "") for key in sorted(item))
    )

    return references


def _recorded_context_int(record, references, field):
    value = record.get(field)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    owners = {
        (item.get("nodeid"), item.get("worker_run_name"))
        for item in references
    }
    values = {
        item[field]
        for item in references
        if isinstance(item.get(field), int)
        and not isinstance(item.get(field), bool)
        and item[field] >= 0
    }
    return (
        next(iter(values))
        if len(owners) == 1
        and next(iter(owners))[0] is not None
        and len(values) == 1
        else None
    )


def _context(record: Mapping[str, Any]) -> dict[str, Any]:
    digest = record.get("source_attribution_sha256")
    if digest is not None and (not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None):
        raise ValueError("invalid source attribution digest")
    references = _context_references(record)
    def unique(field: str) -> str | None:
        values = {str(item[field]) for item in references if item.get(field) is not None}
        return next(iter(values)) if len(values) == 1 else None

    worker = record.get("worker") or record.get("worker_run_name") or unique(
        "worker_run_name"
    )
    artifact_names = {
        str(item["artifact_name"])
        for item in references
        if item.get("artifact_name") is not None
    }
    cache_pass = record.get("cache_pass")
    if cache_pass is None:
        passes = {
            name.removeprefix("nsys-report-")
            for name in artifact_names
            if name in {"nsys-report-cold", "nsys-report-warm"}
        }
        cache_pass = next(iter(passes)) if len(passes) == 1 else None

    return {
        "capture": record.get("path") or record.get("capture"),
        "source_attribution_sha256": record.get("source_attribution_sha256"),
        "invocation": record.get("invocation") or record.get("invocation_id") or worker,
        "test": record.get("test") or record.get("test_id") or unique("nodeid"),
        "workload": record.get("workload") or record.get("workload_id"),
        "worker": worker,
        "cache_pass": cache_pass,
        "render_first_firing_step_index": _recorded_context_int(
            record, references, "render_first_firing_step_index"
        ),
        "render_warmup_frames": _recorded_context_int(record, references, "render_warmup_frames"),
        "worker_run_name": record.get("worker_run_name"),
        "references": references,
    }


def _validate_boundary_selector(
    start_ns: int | None,
    end_ns: int | None,
    boundary_domain: str | None,
    boundary_range: str | None,
) -> None:
    if (boundary_domain is None) != (boundary_range is None):
        raise ValueError("boundary domain and range must be provided together")
    if boundary_domain is not None and (not boundary_domain or not boundary_range):
        raise ValueError("boundary domain and range must be non-empty")
    if boundary_domain is not None and (start_ns is not None or end_ns is not None):
        raise ValueError("explicit time window and boundary selector cannot be combined")


def _validate_count_limits(
    max_events: int | None, max_samples: int | None, max_windows: int | None
) -> None:
    if (
        (max_events is not None and max_events < 1)
        or (max_samples is not None and max_samples < 1)
        or (max_windows is not None and max_windows < 1)
    ):
        raise ValueError("event, sample, and window limits must be positive")


def _safe_process_selector(process: str | int | None) -> str | None:
    if process is None:
        return None
    text = str(process)
    if (
        "/" not in text
        and "\\" not in text
        and not text.lower().startswith("file:")
    ):
        return f"literal:{text}"
    name = re.split(r"[/\\]+", text.rstrip("/\\"))[-1] or "process"
    fingerprint = hashlib.sha256(text.encode()).hexdigest()
    return f"path:{name}#sha256:{fingerprint}"


def generation_caps(bundle_version, max_samples, max_windows):
    if type(bundle_version) is not int or bundle_version not in (2, 3):
        raise ValueError("unsupported bundle version")
    if bundle_version == 2:
        return (250_000 if max_samples is None else max_samples,
                2_000 if max_windows is None else max_windows)
    return max_samples, max_windows


WINDOW_RETENTION_POLICIES = ('legacy', 'median-neighbors-v1')


def validate_window_retention(value, bundle_version=3):
    if value not in WINDOW_RETENTION_POLICIES or value != 'legacy' and bundle_version != 3:
        raise ValueError('window retention requires a supported policy and V3 for median-neighbors-v1')
    return value


def validate_representation_request(request):
    from .profile_compact import POLICY, CAPABILITIES
    from .hot_path_v3 import VERSION
    if 'representation_policy' not in request:
        if 'representation_capabilities' in request: raise ValueError('representation identity missing')
        return
    if (request['representation_policy'] != POLICY
            or request.get('window_retention') != 'median-neighbors-v1'
            or request.get('generator_version') != VERSION
            or request.get('representation_capabilities') != ['representative-context-v1', *CAPABILITIES]):
        raise ValueError('frozen representation/generator identity mismatch')


def analysis_request(
    record: Mapping[str, Any],
    *,
    process: str | int | None = None,
    start_ns: int | None = None,
    end_ns: int | None = None,
    max_events: int | None = None,
    max_samples: int | None = None,
    max_windows: int | None = None,
    bundle_version: int = 3,
    boundary_domain: str | None = None,
    boundary_range: str | None = None,
    ai_policy: dict | None = None,
    window_retention: str = 'legacy',
    representation_policy: str = 'auto',
) -> dict[str, Any]:
    """Return the canonical inputs that make a generated bundle reusable.

    An analysis policy is recorded only when the caller passes one; it is
    recorded as given, after a check of its shape.
    """

    validate_window_retention(window_retention, bundle_version)
    from .profile_compact import POLICY, CAPABILITIES
    if representation_policy == 'auto':
        representation_policy = POLICY if window_retention != 'legacy' else 'legacy'
    if representation_policy not in ('legacy', POLICY) or representation_policy == POLICY and window_retention == 'legacy':
        raise ValueError('invalid profile representation policy')
    representation = {}
    if representation_policy == POLICY:
        from .hot_path_v3 import VERSION
        representation = {'representation_policy': POLICY, 'generator_version': VERSION,
                          'representation_capabilities': ['representative-context-v1', *CAPABILITIES]}
    _validate_boundary_selector(start_ns, end_ns, boundary_domain, boundary_range)
    max_samples, max_windows = generation_caps(bundle_version, max_samples, max_windows)
    _validate_count_limits(max_events, max_samples, max_windows)
    from .profile_ai_contract import PROMPT_REVISION, recorded_policy
    return _canonical(
        {
            "ai_prompt_revision": PROMPT_REVISION,
            **({"ai_policy": recorded_policy(ai_policy)} if ai_policy is not None else {}),
            **({'window_retention': window_retention} if window_retention != 'legacy' else {}),
            **representation,
            **({"bundle_version": 3} if bundle_version == 3 else {}),
            "scope": {
                "process": _safe_process_selector(process),
                "start_ns": str(start_ns) if start_ns is not None else None,
                "end_ns": str(end_ns) if end_ns is not None else None,
                "max_events": max_events,
                "max_samples": max_samples,
                "max_windows": max_windows,
            },
            "boundary": {
                "domain": boundary_domain,
                "range": boundary_range,
            },
            "context": _context(record),
        }
    )


def _observe_delivery(observer, **event):
    if observer is None:
        return
    item = event.get('current_item')
    if item is not None and (not isinstance(item, str) or len(item) > 1000 or '\\' in item
            or any(ord(char) < 32 for char in item) or PurePosixPath(item).is_absolute()
            or '..' in PurePosixPath(item).parts or re.match(r'^[A-Za-z]:', item)):
        event['current_item'] = None
    try:
        observer(event)
    except Exception:
        pass  # Optional visibility cannot change validation, copying or cancellation.


def coalesce_delivery_observer(observer, *, interval=.5):
    """Sample file activity before expensive model updates; flush on producer exit."""
    lock = threading.RLock()
    pending = None
    last_key = None
    last_at = -float('inf')

    def flush():
        nonlocal pending, last_at
        with lock:
            if pending is not None:
                event, pending = pending, None
                last_at = time.monotonic()
                _observe_delivery(observer, **event)

    def observe(event):
        nonlocal pending, last_key
        with lock:
            operation = event.get('operation')
            # Per-file hash/validation and copy/install switches are still one
            # batch operation. Filenames and counters must not defeat sampling.
            if operation in {'hash', 'validate_bundle', 'validate_result'}:
                operation = 'validation'
            elif operation in {'copy', 'install_bundle'}:
                operation = 'local_registration'
            key = (event.get('stage'), operation, event.get('state'), event.get('reason'))
            if key != last_key:
                flush()
            pending = dict(event)
            if key != last_key or time.monotonic() - last_at >= interval:
                last_key = key
                flush()

    observe.flush = flush
    return observe


def _sha256(path: Path, *, progress_observer=None, current_item=None, check=None) -> str:
    digest = hashlib.sha256()
    completed = 0
    event = {'stage': 'validation', 'operation': 'hash', 'state': 'active',
             'current_item': current_item or path.name, 'representation': 'file_contents',
             'completed_items': None, 'total_items': None, 'unit': 'bytes',
             'completed_bytes': 0, 'total_bytes': path.stat().st_size if progress_observer is not None else None}
    _observe_delivery(progress_observer, **event)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            if check is not None: check()
            digest.update(chunk)
            if progress_observer is not None:
                completed += len(chunk)
                _observe_delivery(progress_observer, **{**event, 'completed_bytes': completed})
    return digest.hexdigest()


def copyfile_with_progress(source, target, *, progress_observer=None, current_item=None, copy_metadata=True):
    """copytree-compatible copy2, with optional activity before atomic installation."""
    if progress_observer is None:
        return (shutil.copy2 if copy_metadata else shutil.copyfile)(source, target)
    source, target = Path(source), Path(target)
    try:
        same_file = os.path.samefile(source, target)
    except OSError:
        same_file = False
    if same_file:
        raise shutil.SameFileError(f'{source!s} and {target!s} are the same file')
    for path in (source, target):
        try:
            info = path.stat()
        except OSError:
            continue
        if stat.S_ISFIFO(info.st_mode):
            raise shutil.SpecialFileError(f'{path!s} is a named pipe')
    completed = 0
    event = {'stage': 'local_registration', 'operation': 'copy', 'state': 'active',
             'current_item': current_item or source.name, 'representation': 'file_contents',
             'completed_items': None, 'total_items': None, 'unit': 'bytes',
             'completed_bytes': 0, 'total_bytes': source.stat().st_size}
    _observe_delivery(progress_observer, **event)
    with source.open('rb') as incoming, target.open('wb') as outgoing:
        for chunk in iter(lambda: incoming.read(1024 * 1024), b''):
            outgoing.write(chunk)
            completed += len(chunk)
            _observe_delivery(progress_observer, **{**event, 'completed_bytes': completed})
    if copy_metadata:
        shutil.copystat(source, target)
    return target


def _safe_bundle_resource(bundle: Path, value: Any) -> Path | None:
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or "\0" in value
        or re.match(r"^[A-Za-z]:", value)
    ):
        return None
    relative = PurePosixPath(value)
    if relative.is_absolute() or relative.as_posix() != value or ".." in relative.parts:
        return None
    path = bundle.joinpath(*relative.parts)
    try:
        path.resolve(strict=True).relative_to(bundle.resolve(strict=True))
    except (OSError, ValueError):
        return None
    return path if path.is_file() and not path.is_symlink() else None


def completed_bundle_matches(
    capture: Path,
    bundle: Path,
    request: Mapping[str, Any],
    *,
    progress_observer=None, check=None, max_seconds=DEFAULT_MAX_SECONDS,
    max_memory_bytes=DEFAULT_MAX_MEMORY_BYTES, max_temp_bytes=DEFAULT_MAX_TEMP_BYTES,
) -> bool:
    """Validate a completed bundle and all inputs that affect its meaning."""
    deadline=time.monotonic()+max_seconds
    control_error=None
    def control():
        nonlocal control_error
        if check is not None:
            try: check()
            except BaseException as exc:
                control_error=exc
                raise
        if time.monotonic()>=deadline: raise ValueError('processing-time limit exceeded during bundle validation')
    control()
    event = {'stage': 'validation', 'operation': 'validate_bundle', 'current_item': capture.name,
             'representation': 'file_contents', 'completed_items': 0, 'total_items': 1}
    _observe_delivery(progress_observer, **event, state='active')
    try:
        matches = _completed_bundle_matches(capture, bundle, request, progress_observer=progress_observer,
            check=control, deadline=deadline, max_memory_bytes=max_memory_bytes,max_temp_bytes=max_temp_bytes)
        if control_error is not None: raise control_error
    except BaseException:
        _observe_delivery(progress_observer, **event, state='failed')
        raise
    _observe_delivery(progress_observer, **{**event, 'completed_items': int(matches)},
                      state='completed' if matches else 'failed')
    return matches


def _bundle_resources_match(bundle, integrity, progress_observer, check):
    try:
        for relative, expected in integrity.items():
            resource = _safe_bundle_resource(bundle, relative)
            if (
                resource is None
                or not isinstance(expected, dict)
                or type(expected.get("size_bytes")) is not int
                or not isinstance(expected.get("sha256"), str)
                or resource.stat().st_size != expected["size_bytes"]
                or _sha256(resource, progress_observer=progress_observer, current_item=relative,check=check) != expected["sha256"]
            ):
                return False
    except FileNotFoundError:
        return False
    return True


def _valid_bundle_resource_catalog(resources, integrity, source, complete_source, request_context):
    if (
        not isinstance(resources, list)
        or any(not isinstance(item, str) for item in resources)
        or len(resources) != len(set(resources))
        or not isinstance(integrity, dict)
        or set(integrity) != set(resources) - {"complete.json"}
        or not isinstance(source, Mapping)
        or not isinstance(complete_source, Mapping)
        or not isinstance(request_context, Mapping)
    ):
        return False
    return True


def _read_completed_inputs(capture, bundle, request, progress_observer, check):
    try:
        validate_window_retention(request.get('window_retention','legacy'), request.get('bundle_version',2))
    except ValueError:
        return None
    if bundle.is_symlink():
        return None
    manifest_path = bundle / "manifest.json"
    complete_path = bundle / "complete.json"
    if manifest_path.is_symlink() or complete_path.is_symlink():
        return None
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        source_hash = _sha256(capture,progress_observer=progress_observer,check=check)
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict) or not isinstance(complete, dict):
        return None
    return manifest_bytes, manifest, complete, source_hash


def _saved_analysis_matches(manifest):
    if "ai_analysis" in manifest:
        from .profile_ai_contract import valid_saved
        if not valid_saved(manifest["ai_analysis"], manifest):
            return False
    return True


def _completed_validation_progress(check, progress_observer, current_item):
    def progress():
        if check is not None: check()
        _observe_delivery(progress_observer,stage="validation",state="active",operation="validate_bundle",current_item=current_item)
    return progress


def _completed_bundle_matches(capture, bundle, request, *, progress_observer=None,check=None,deadline=None,
                              max_memory_bytes=DEFAULT_MAX_MEMORY_BYTES,max_temp_bytes=DEFAULT_MAX_TEMP_BYTES):
    inputs = _read_completed_inputs(capture, bundle, request, progress_observer, check)
    if inputs is None:
        return False
    manifest_bytes, manifest, complete, source_hash = inputs
    is_v3 = request.get("bundle_version") == 3
    if is_v3:
        from .hot_path_v3 import SCHEMA as requested_schema, VERSION as requested_version
    else:
        requested_schema, requested_version = SCHEMA, GENERATOR_VERSION
    resources = complete.get("resources") if is_v3 else manifest.get("resources")
    source = manifest.get("source")
    complete_source = complete.get("source")
    request_context = request.get("context")
    integrity = complete.get("resource_integrity")
    if not _valid_bundle_resource_catalog(resources, integrity, source, complete_source, request_context):
        return False
    if not _bundle_resources_match(bundle, integrity, progress_observer, check):
        return False
    try:
        capture_size = capture.stat().st_size
    except FileNotFoundError:
        return False
    requested_capture = request_context.get("capture")
    matches = bool(
        manifest.get("schema") == complete.get("schema") == requested_schema
        and manifest.get("generator_version")
        == complete.get("generator_version")
        == requested_version
        and manifest.get("analysis_request")
        == complete.get("analysis_request")
        == _canonical(request)
        and source.get("sha256") == source_hash
        and source.get("size_bytes") == capture_size
        and (requested_capture is None or source.get("capture") == requested_capture)
        and complete_source.get("sha256") == source_hash
        and complete.get("manifest_sha256")
        == hashlib.sha256(manifest_bytes).hexdigest()
        and complete.get("resources") == resources
        and all(_safe_bundle_resource(bundle, item) is not None for item in resources)
    )
    if not matches:
        return False
    if not _saved_analysis_matches(manifest):
        return False
    if is_v3:
        from .hot_path_v3 import validate_bundle
        return validate_bundle(bundle, manifest,
            progress=_completed_validation_progress(check, progress_observer, capture.name),
            max_seconds=max(0,deadline-time.monotonic()),
            max_memory_bytes=max_memory_bytes,max_temp_bytes=max_temp_bytes)
    if bool(manifest.get("collector_readers_ready")) != collector_readers_ready():
        return False
    from .profile_validation_v2 import _validate_hot_path_v2_bundle

    return _validate_hot_path_v2_bundle(bundle, manifest)


def _require_private_directory(path: Path) -> None:
    """Refuse a shared-temp folder that is a link, or that another user owns or can write."""
    if os.name == "nt":
        return
    info = os.lstat(path)
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
        raise RuntimeError(
            f"lock folder {path} is not a private folder of this user; remove it or set TMPDIR"
        )


@contextmanager
def _bundle_lock(bundle: Path):
    """Serialize generators and recovery for one bundle across processes."""

    lock_root = Path(tempfile.gettempdir()) / (
        f"ovperf-hot-path-locks-{getattr(os, 'getuid', lambda: 'user')()}"
    )
    lock_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    _require_private_directory(lock_root)
    key = hashlib.sha256(os.fsencode(str(bundle.resolve(strict=False)))).hexdigest()
    descriptor = os.open(lock_root / f"{key}.lock",
                         os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(descriptor, "a+b") as stream:
        if os.name == "nt":
            import errno
            import msvcrt

            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"\0")
                stream.flush()
            stream.seek(0)
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in {errno.EACCES, errno.EDEADLK}:
                        raise
                    time.sleep(0.05)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _clean_interrupted_output(bundle: Path) -> None:
    """Remove child stages and restore an atomic-swap backup when necessary."""

    with _bundle_lock(bundle):
        parent = bundle.parent
        name = glob.escape(bundle.name)  # Names such as run[1] are literal text.
        backups = sorted(parent.glob(f".{name}.backup-*"))
        if not bundle.exists() and backups:
            os.replace(backups[-1], bundle)
            backups = backups[:-1]
        for candidate in [
            *parent.glob(f".{name}.tmp-*"),
            *parent.glob(f".{name}.export-*"),
            *parent.glob(f".{name}.sqlite-*"),
            *backups,
        ]:
            if candidate.is_dir() and not candidate.is_symlink():
                shutil.rmtree(candidate, ignore_errors=True)


def _append_linux_children(parent, threads, processes, seen):
    for thread in threads:
        try:
            children=Path(f'/proc/{parent.pid}/task/{thread}/children').read_text(encoding='ascii').split()
        except FileNotFoundError:
            continue  # A thread exited while enumerating its children.
        for child_id in children:
            pid=int(child_id)
            if pid in seen: continue
            try:
                child=psutil.Process(pid)
                if child.ppid()!=parent.pid: continue
            except psutil.NoSuchProcess:
                continue
            seen.add(pid)
            processes.append(child)


def _linux_process_tree(root):
    """Enumerate kernel child lists for every thread, without scanning all PIDs."""
    processes,seen,index=[root],{root.pid},0
    while index<len(processes):
        parent=processes[index]
        index+=1
        try:
            threads=os.listdir(f'/proc/{parent.pid}/task')
        except FileNotFoundError:
            # Linux can hide task directories after the main thread exits
            # while other threads/children remain alive. Retain complete
            # portable accounting in that case; only exited processes vanish.
            if parent.is_running(): return [root,*root.children(recursive=True)]
            continue
        _append_linux_children(parent, threads, processes, seen)
    return processes


def _process_tree_rss(pid: int) -> int:
    try:
        root = psutil.Process(pid)
        # Linux exposes per-thread child lists. Include all threads so a
        # subprocess launched by a worker thread is never missed. Other
        # platforms/kernels retain psutil's existing portable enumeration.
        processes = (_linux_process_tree(root)
            if sys.platform.startswith('linux') and Path('/proc/thread-self/children').is_file()
            else [root, *root.children(recursive=True)])
    except psutil.NoSuchProcess:
        return 0
    except (psutil.AccessDenied, OSError, ValueError) as exc:
        raise RuntimeError("cannot verify resident-memory usage") from exc
    total = 0
    for process in processes:
        try:
            total += process.memory_info().rss
        except psutil.NoSuchProcess:
            continue
        except (psutil.AccessDenied, OSError) as exc:
            raise RuntimeError("cannot verify resident-memory usage") from exc
    return total


def _terminate_process_tree(process: subprocess.Popen[Any]) -> None:
    try:
        descendants = psutil.Process(process.pid).children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
        descendants = []
    try:
        for descendant in reversed(descendants):
            try:
                descendant.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                pass
    finally:
        if os.name == "nt":
            process.kill()
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def sync_file(path: Path) -> None:
    """Persist the file and its containing directory before external side effects."""
    with path.open('rb') as stream:
        os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _capture_progress_path(root: Path, capture: str) -> Path:
    key = hashlib.sha256(capture.encode()).hexdigest()
    return root / ".profile-progress" / (key + ".json")


class _ByteCache:
    """Bounded byte/string memoization; eviction changes cost, never records."""
    def __init__(self,maximum=8*1024**2):
        self.maximum,self.bytes=maximum,0
        self.entries=OrderedDict()

    def get(self,key):
        entry=self.entries.get(key)
        if entry is None: return None
        self.entries.move_to_end(key)
        return entry[0]

    def put(self,key,value,*,size=None):
        size=len(key)+len(value)+256 if size is None else size
        if size>self.maximum: return
        previous=self.entries.pop(key,None)
        if previous is not None: self.bytes-=previous[1]
        while self.entries and (self.bytes+size>self.maximum or len(self.entries)>=4096):
            _,(_,width)=self.entries.popitem(last=False)
            self.bytes-=width
        self.entries[key]=(value,size)
        self.bytes+=size
