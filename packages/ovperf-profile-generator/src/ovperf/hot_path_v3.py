# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded SQLite-backed extraction and static v3 catalogs.

Only a page of decoded records is retained. The export, working tables and
publication stage remain inside the caller's ordinary generation watchdog.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
from types import SimpleNamespace

import base64
import gzip
import hashlib
import heapq
import json
import marshal
import os
import re
import sqlite3
import sys
import tempfile
import time
import zlib
from importlib import resources
from functools import lru_cache
from contextlib import closing, contextmanager, suppress
from collections import deque
from itertools import islice
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, TimeoutError as FutureTimeout
from multiprocessing import get_context
from .profile_common import DEFAULT_MAX_SECONDS, DEFAULT_MAX_MEMORY_BYTES, DEFAULT_MAX_TEMP_BYTES, DEFAULT_MAX_OUTPUT_BYTES, _ByteCache, _json_loads, _json_text, _safe_json_bytes, _escape_json_bytes, _fast_json_writer
from .profile_process import _USAGE_SAMPLE_SECONDS, _scratch_check_after
from pathlib import Path
from typing import Any, Iterable, NamedTuple

_SQLITE_READ_ONLY = '?mode=ro'
_SQL_AND = ' AND '
_SQL_NONE = "'None'"
_SQL_SELECT = 'SELECT '
_RECORD_ORDER = ' ORDER BY r.start,r.end,r.n'
_PYTEST_RANGE_PATTERN = '(?:^|[/\\\\])[^/\\\\]+\\.py::'
_ITERATION_SUFFIX = '.iteration'
_TOTAL_SUFFIX = '.total'
_DELMIA_PREFIX = 'ovphysx.delmia.'
_UPDATE_WINDOW = "UPDATE catalog SET payload=? WHERE kind='windows' AND id=?"

SCHEMA = 'ovperf-hot-path-v3'
PAGE_SCHEMA = 'ovperf-hot-path-page-v3'
DIRECTORY_SCHEMA = 'ovperf-hot-path-directory-v3'
INDEX_SCHEMA = 'ovperf-hot-path-window-index-v3'
CALLBACK = 'globalThis.OVPERF_HOT_PATH_V3'
VERSION = '2026.10.25.1'
PAGE_BYTES = 8 * 1024**2
PAGE_ROWS = 2048
DIRECTORY_FANOUT = 128
REQUIRED = ['paged-catalog-v1', 'indexed-records-v3', 'columnar-entries-v1', 'gzip-json-v1']


def encoded(value):
    return _json_text(value)


def safe_json(value):
    return _safe_json_bytes(value)


def script(value):
    return (CALLBACK + '(').encode() + safe_json(value) + b');\n'


def sha(content):
    return hashlib.sha256(content).hexdigest()


def check_representation_policy(representation_policy='auto'):
    from .profile_compact import POLICY
    if representation_policy not in ('auto', 'legacy', POLICY): raise ValueError('unknown representation policy')


def activate(window_retention='legacy', representation_policy='auto'):
    """Require the hosted-reader acknowledgements for bundles a service publishes.

    Local generation skips this: its bundle carries the viewer of the same
    release, which reads every capability this generator writes.
    """
    from .profile_compact import CAPABILITIES
    check_representation_policy(representation_policy)
    if window_retention != 'legacy' and representation_policy != 'legacy':
        required={reader+':'+capability for reader in ('ovperf','dashboard-agent') for capability in CAPABILITIES}
        if not required <= set(os.environ.get('OVPERF_PROFILE_REPRESENTATION_READERS','').split(',')):
            raise ValueError('compact profile generation requires qualified reader builds for inline-zone-evolution-v1 and sample-stack-support-v1; OVPERF_PROFILE_REPRESENTATION_READERS must acknowledge each reader:capability')
    if set(os.environ.get('OVPERF_HOT_PATH_V3_READERS', '').split(',')) != {'ovperf', 'dashboard-agent'}:
        raise ValueError('v3 writer requires verified ovperf and dashboard-agent readers; '
                         'set OVPERF_HOT_PATH_V3_READERS=ovperf,dashboard-agent after deployment verification')
    if window_retention != 'legacy' and set(os.environ.get('OVPERF_PROFILE_CONTEXT_READERS','').split(',')) != {'ovperf','dashboard-agent'}:
        raise ValueError('representative-context-v1 requires verified context readers; set '
                         'OVPERF_PROFILE_CONTEXT_READERS=ovperf,dashboard-agent after reader qualification')


@contextmanager
def progress_status(path,capture,scope,limits):
    from .profile_common import _atomic_json, _process_tree_rss, STATUS_SCHEMA
    started=time.monotonic()
    current={'capture':capture,'scope':scope,'limits':limits,'phase':'export','status':'running',
             'rss_bytes':_process_tree_rss(os.getpid()),'elapsed_seconds':0}
    phases={}
    last_write=0
    def record(usage):
        nonlocal last_write
        previous_phase = current['phase']
        current.update(usage)
        current['scope']=scope
        current['elapsed_seconds']=time.monotonic()-started
        phase=current['phase']
        phases[phase]={key:max(value,phases.get(phase,{}).get(key,0)) for key,value in current.items()
                       if key in ('elapsed_seconds','rss_bytes','temp_bytes','output_bytes') and isinstance(value,(int,float))}
        if time.monotonic()-last_write<1 and current['status']=='running' and phase==previous_phase: return
        last_write=time.monotonic()
        try: status=_json_loads(path.read_text()) if path.exists() else {'schema':STATUS_SCHEMA}
        except (OSError,ValueError): status={'schema':STATUS_SCHEMA}
        status['active_analysis']={**current,'phase_usage':phases}
        _atomic_json(path,status)
    record({})
    try:
        yield record
    except BaseException as exc:
        record({'status':'failed','error':str(exc)[:1000]})
        raise
    else:
        record({'status':'ready'})


class _NestingStack:
    """Keep ordinary NVTX ancestry in a bounded tail; spill deep prefixes."""
    def __init__(self, db, flush, maximum=1024**2, entries=1024):
        self.db,self.flush,self.maximum,self.maximum_entries=db,flush,maximum,entries
        self.tail=deque()
        self.bytes=self.depth=0

    def reset(self):
        self.tail.clear()
        self.bytes=self.depth=0
        self.db.execute('DELETE FROM stack')

    def peek(self):
        if self.tail: return self.tail[-1][0]
        # Ancestor depth updates may still be buffered when it has spilled.
        self.flush()
        return dict(self.db.execute('SELECT s.*,r.id,r.depth AS record_depth FROM stack s '
            'JOIN records r ON r.n=s.n WHERE s.depth=?',(self.depth,)).fetchone())

    def pop(self):
        if self.tail:
            _,size=self.tail.pop()
            self.bytes-=size
        else:
            self.db.execute('DELETE FROM stack WHERE depth=?',(self.depth,))
        self.depth-=1

    def push(self, entry, *, owned=False):
        self.depth+=1
        # Only fresh private dictionaries may be transferred without copying.
        if owned: entry['depth']=self.depth
        else: entry={**entry,'depth':self.depth}
        size=512+4*(len(entry['id'])+len(entry['parent'] or ''))
        self.tail.append((entry,size))
        self.bytes+=size
        while self.bytes>self.maximum or len(self.tail)>self.maximum_entries:
            value,width=self.tail.popleft()
            self.bytes-=width
            self.db.execute('INSERT INTO stack VALUES(?,?,?,?,?)',
                tuple(value[key] for key in ('depth','n','start','end','parent')))


def _serialized_page(payload,entries):
    """Assemble canonical JSONP from already escaped bounded entry bytes."""
    return (CALLBACK+'({').encode()+b','.join(
        safe_json(field)+b':'+(b'['+b','.join(entries)+b']'
            if field=='entries' else safe_json(payload[field]))
        for field in sorted(payload))+b'});\n'


def _object_column_content(payload, rows, ordered_entries, content):
    decoded_size=None
    fields=sorted(rows[0]);field_set=set(fields)
    field_order=tuple(fields)
    uniform=(all(tuple(row)==field_order for row in rows) if ordered_entries
             else all(set(row)==field_set for row in rows))
    if uniform:
        columns=([list(row.values()) for row in rows] if ordered_entries
                 else [[row[field] for field in fields] for row in rows])
        compact=script({**payload,'fields':fields,'entries':columns})
        if len(compact)<len(content): decoded_size,content=len(content),compact
    return decoded_size,content


def _encode_page(payload, serialized_entries=None, *, ordered_entries=False,raw_columns=None,column_entries=None,expanded_entry_size=None):
    identity=payload['id']
    if expanded_entry_size is not None:
        return _encode_column_page(payload,column_entries,expanded_entry_size)
    if serialized_entries is None:
        content = script(payload)
    else:
        # Reuse bounded, escaped row bytes from page sizing. Metadata keeps
        # canonical key order, so this is byte-identical to script(payload).
        content=_serialized_page(payload,serialized_entries)

    if len(content) > PAGE_BYTES:
        raise ValueError('serialized record/page limit exceeded (8 MiB)')
    decoded_size=None
    rows=payload.get('entries')
    if column_entries is not None:
        fields,columns=column_entries
        if serialized_entries is None or len(columns)!=len(serialized_entries):
            raise ValueError('column row count mismatch or missing serialized rows')
        compact=_serialized_page({**payload,'fields':list(fields)},columns)
        if len(compact)<len(content): decoded_size,content=len(content),compact
    elif raw_columns is not None:
        fields,columns=raw_columns
        compact=(CALLBACK+'(').encode()+_escape_json_bytes(_fast_json_writer()(
            {**payload,'fields':fields,'entries':columns},order='sorted'))+b');\n'
        if len(compact)<len(content): decoded_size,content=len(content),compact
    elif payload.get('kind') in ('events','identities') and rows:
        decoded_size,content=_object_column_content(payload,rows,ordered_entries,content)
    return _compress_page(content,identity,decoded_size)


def _compress_page(content,identity,decoded_size):
    # Compress only when the wire saving is meaningful. Page boundaries and
    # budgets always use expanded records, never the compressed byte count.
    if len(content) >= 64 * 1024:
        raw = content[len((CALLBACK + '(').encode()):-3]
        packed = script({'id': identity, 'encoding': 'gzip-json-v1',
                         'uncompressed_size_bytes': len(raw),
                         'data': base64.b64encode(gzip.compress(raw, compresslevel=1, mtime=0)).decode('ascii')})
        if len(packed) < len(content) * 0.9:
            decoded_size = decoded_size or len(content)
            content = packed
    return content,decoded_size


@lru_cache(maxsize=128)
def _column_name_width(fields):
    return sum(len(safe_json(field))+1 for field in fields)


def _encode_column_page(payload,column_entries,expanded_entry_size):
    if column_entries is None or type(expanded_entry_size) is not int or expanded_entry_size<0:
        raise ValueError('invalid expanded column size')
    fields,columns=column_entries
    if payload.get('kind') not in ('events','identities') or not fields or not columns:
        raise ValueError('unexpected column row kind or empty columns')
    # Array/object delimiters and commas have equal widths. Only the repeated
    # canonical field names and colons differ for these proven scalar rows.
    expected=sum(map(len,columns))+len(columns)*_column_name_width(tuple(fields))
    if expected!=expanded_entry_size:raise ValueError('expanded column size mismatch')
    metadata={**payload,'entries':[]}
    expanded_size=len(_serialized_page(metadata,[]))+expanded_entry_size+len(columns)-1
    if expanded_size>PAGE_BYTES:raise ValueError('serialized record/page limit exceeded (8 MiB)')
    content=_serialized_page({**metadata,'fields':list(fields)},columns)
    decoded_size=expanded_size
    if len(content)>=expanded_size:
        # Singleton tails usually have smaller object encoding. Reconstruct
        # only those bounded rows, retaining the canonical reference bytes.
        rows=[safe_json(dict(zip(fields,_json_loads(raw,utf8_only=True)))) for raw in columns]
        content=_serialized_page(metadata,rows)
        if len(content)!=expanded_size:raise ValueError('canonical column object size mismatch')
        decoded_size=None
    return _compress_page(content,payload['id'],decoded_size)


@lru_cache(maxsize=1)
def _raw_column_decoder():
    import msgspec
    return msgspec.json.Decoder(dict[str,msgspec.Raw]).decode


def _encode_serialized_page(payload,serialized_entries,column_entries=None,expanded_entry_size=None):
    if expanded_entry_size is not None:
        return _encode_column_page(payload,column_entries,expanded_entry_size)
    if column_entries is not None:
        if payload.get('kind') not in ('events','identities'): raise ValueError('unexpected column row kind')
        return _encode_page({**payload,'entries':[]},serialized_entries,column_entries=column_entries)
    # Only canonical bytes produced by this writer enter this private path.
    # Raw value slices preserve float/int spelling and JSONP escapes; field
    # names still decode and uniformity is checked. No Raw values are external.
    if (os.environ.get('OVPERF_PROFILE_FAST_JSON')=='1' and serialized_entries
        and payload.get('kind') in ('events','identities')
        and set(payload)<= {'schema','kind','id','entries'}
        and all(isinstance(payload.get(key),str) for key in ('schema','kind','id'))):
        try:
            decode=_raw_column_decoder()
            rows=[decode(raw) for raw in serialized_entries]
            fields=sorted(rows[0]);names=set(fields)
            if fields and all(row.keys()==names for row in rows):
                return _encode_page({**payload,'entries':[]},serialized_entries,
                    raw_columns=(fields,[[row[field] for field in fields] for row in rows]))
        except (ValueError,TypeError):
            # Legacy nonfinite values and any unsupported reader case retain
            # the same canonical decoded-row encoder and failure behavior.
            pass
    # Noncolumnar pages can concatenate the exact prepared bytes directly.
    rows=([_json_loads(raw,utf8_only=True) for raw in serialized_entries]
          if payload.get('kind') in ('events','identities') else [])
    return _encode_page({**payload,'entries':rows},serialized_entries,ordered_entries=True)


def _missing_event_metadata():
    raise ValueError('missing scratch NVTX metadata')


def _sql_json_object(fields):
    return 'json_object('+','.join("'"+key+"',"+value for key,value in sorted(fields.items()))+')'


def _sql_json_array(fields):
    return 'json_array('+','.join(value for key,value in sorted(fields.items()))+')'


def _support_template(depth,frame,prefix,complete):
    """Cache the immutable fragments of one canonical support depth."""
    number=str(depth).encode()
    return (b'{"depth":'+number+b',"end_ns":',
            b',"frame":'+safe_json(frame)+b',"global_tid":',
            b',"prefix":'+safe_json(prefix)+b',"prefix_complete":'+safe_json(complete),number)


class _PreparedRow(NamedTuple):
    record: dict
    raw: bytes


class _SerializedRow(NamedTuple):
    # Callbacks need only key/bounds/identity facts. Evidence stays losslessly
    # in raw; noncolumnar encoders do not need to reconstruct full objects.
    record: dict
    raw: bytes
    fields: tuple | None = None
    columns: bytes | None = None


class _ColumnRow(_SerializedRow):
    """Known scalar columns; full canonical objects materialize only on demand."""
    __slots__=()

    @property
    def raw(self):
        return safe_json(dict(zip(self.fields,_json_loads(self.columns,utf8_only=True))))

    @property
    def raw_size(self):
        return len(self.columns)+_column_name_width(self.fields)


class _ColumnBatch(NamedTuple):
    fields: tuple
    entries: list  # Ordered (identity or event facts, escaped column-array bytes).


class _IdentityFacts:
    """Only endpoint keys are needed for a proved identity leaf."""
    def __init__(self,entries): self.entries=entries
    def __len__(self): return len(self.entries)
    def __getitem__(self,index): return {'id':self.entries[index][0]}
    def __iter__(self): return ({'id':identity} for identity,columns in self.entries)


class _DirectoryWriter:
    """Per-directory buffers; Pages retains executor and output ownership."""

    def __init__(self, pages, kind, rows, key, on_page):
        self.pages, self.kind, self.rows, self.key, self.on_page = (pages, kind, rows, key, on_page)
        self.pending, self.serialized, self.size, self.levels, self.total = ([], [], 0, [[]], 0)
        self.reconstruct = False
        self.column_fields, self.column_rows, self.columnar = (None, [], True)
        self.envelope_width = len((CALLBACK + '();\n').encode()) + 1
        self.jobs = deque()
        self.batched = self.kind == 'identities' and os.environ.get('OVPERF_PROFILE_COLUMN_BATCHES') == '1' or (self.kind == 'events' and os.environ.get('OVPERF_PROFILE_NATIVE_BATCHES') == '1')

    def _bounds(self, descriptor, rows):
        if rows and all(('start_ns' in row and 'end_ns' in row for row in rows)):
            descriptor.update(start_ns=str(min((int(row['start_ns']) for row in rows))), end_ns=str(max((int(row['end_ns']) for row in rows))))
        return descriptor

    def _promote(self, level):
        part = self.levels[level]
        self.levels[level] = []
        count = sum((row['count'] for row in part))
        field = 'pages' if level == 0 else 'directory_pages'
        descriptor = self._bounds(self.pages.page({'schema': DIRECTORY_SCHEMA, 'directory': {'schema': DIRECTORY_SCHEMA, 'count': count, field: part}}, count, part[0]['first_key'], part[-1]['last_key']), part)
        self._push(level + 1, descriptor)

    def _push(self, level, descriptor):
        if level == len(self.levels):
            self.levels.append([])
        self.levels[level].append(descriptor)
        if len(self.levels[level]) == DIRECTORY_FANOUT:
            self._promote(level)

    def _finish_one(self):
        task, entries, first, last = self.jobs.popleft()
        descriptor = self._bounds(self.pages._await_page(task, len(entries), first, last), entries)
        if self.on_page is not None:
            self.on_page(descriptor, entries)
        self._push(0, descriptor)

    def _submit(self, entries, raw_entries, columns, expanded, reconstruct=False):
        self.total += len(entries)
        payload = {'schema': PAGE_SCHEMA, 'kind': self.kind, 'entries': entries}
        first, last = (self.key(entries[0]), self.key(entries[-1]))
        if self.pages.workers == 1:
            if reconstruct and columns is None and (self.kind in ('events', 'identities')):
                payload['entries'] = [_json_loads(raw, utf8_only=True) for raw in raw_entries]
            descriptor = self._bounds(self.pages.page(payload, len(entries), first, last, serialized_entries=raw_entries, column_entries=columns, expanded_entry_size=expanded), entries)
            if self.on_page is not None:
                self.on_page(descriptor, entries)
            self._push(0, descriptor)
        else:
            # Drain the fanout before assigning IDs to the next leaf.
            if len(self.levels[0]) + len(self.jobs) == DIRECTORY_FANOUT:
                while self.jobs:
                    self._finish_one()
            self.jobs.append((self.pages._submit_page(payload, raw_entries, columns, expanded), entries, first, last))
            if len(self.jobs) >= self.pages.workers:
                self._finish_one()

    def _flush(self):
        if self.pending:
            columns = (self.column_fields, self.column_rows) if self.columnar and self.column_fields else None
            only_columns = columns is not None and all((isinstance(row, _ColumnRow) for row in self.serialized))
            expanded = sum((row.raw_size for row in self.serialized)) if only_columns else None
            raw_entries = None if only_columns else [row.raw if isinstance(row, _ColumnRow) else row for row in self.serialized]
            self._submit(self.pending, raw_entries, columns, expanded, self.reconstruct)
            self.pending, self.serialized, self.size = ([], [], 0)
            self.reconstruct = False
            self.column_fields, self.column_rows, self.columnar = (None, [], True)

    def _batch_columns_eligible(self, fields, entries):
        return (self.kind == 'events' or (self.kind == 'identities' and self.on_page is None)) and (not self.pending) and (len(entries) == PAGE_ROWS) and fields and (tuple(sorted(fields)) == fields) and (len(set(fields)) == len(fields))

    def _try_submit_batch(self, fields, entries):
        if not self._batch_columns_eligible(fields,entries):
            return False
        columns = [column for identity, column in entries]
        expanded = sum(map(len, columns)) + len(columns) * _column_name_width(fields)
        if expanded + len(columns) * self.envelope_width <= PAGE_BYTES - 2048:
            facts = [fact if isinstance(fact, dict) else {'id': fact} for fact, column in entries] if self.kind == 'events' else _IdentityFacts(entries)
            self._submit(facts, None, (fields, columns), expanded)
            return True
        return False

    def _individual_rows(self):
        for value in self.rows:
            if not isinstance(value, _ColumnBatch):
                yield value
                continue
            fields, entries = value
            if not entries:
                continue
            if self._try_submit_batch(fields,entries):
                continue
            for identity, column in entries:
                yield _ColumnRow(identity if isinstance(identity, dict) else {'id': identity}, None, fields, column)

    def _prepare_row(self, row):
        compact = isinstance(row, _SerializedRow)
        fields = columns = None
        if isinstance(row, _SerializedRow):
            fields, columns = (row.fields, row.columns)
        if isinstance(row, _ColumnRow):
            row, raw = (row.record, row)
        elif isinstance(row, (_PreparedRow, _SerializedRow)):
            row, raw = (row.record, row.raw)
        else:
            raw = safe_json(row)
        width = (raw.raw_size if isinstance(raw, _ColumnRow) else len(raw)) + self.envelope_width
        return row,raw,width,compact,fields,columns

    def _add_columns(self, fields, columns):
        if fields is None or columns is None or (self.column_fields is not None and fields != self.column_fields) or (self.column_fields is None and (tuple(sorted(fields)) != fields or len(set(fields)) != len(fields))):
            self.columnar = False
            self.column_rows = []
        else:
            self.column_fields = fields
            self.column_rows.append(columns)

    def _append(self, row):
        row,raw,width,compact,fields,columns=self._prepare_row(row)
        if self.pending and (self.size + width > PAGE_BYTES - 2048 or len(self.pending) >= PAGE_ROWS):
            self._flush()
        self.reconstruct = self.reconstruct or compact
        if self.columnar:
            self._add_columns(fields,columns)
        self.pending.append(row)
        self.serialized.append(raw)
        self.size += width

    def run(self):
        for row in self._individual_rows() if self.batched else self.rows:
            self._append(row)
        self._flush()
        while self.jobs:
            self._finish_one()
        # Promote a partial tail only when a higher level already exists.
        level = 0
        while level < len(self.levels) - 1:
            if self.levels[level]:
                self._promote(level)
            level += 1
        while len(self.levels) > 1 and (not self.levels[-1]):
            self.levels.pop()
        return {'schema': DIRECTORY_SCHEMA, 'count': self.total, 'pages' if len(self.levels) == 1 else 'directory_pages': self.levels[-1]}


class Pages:
    def __init__(self, root, maximum, tick):
        self.root, self.maximum, self.tick = root, maximum, tick
        self.workers=int(os.environ.get('OVPERF_PROFILE_GENERATOR_WORKERS','1'))
        if not 1<=self.workers<=8: raise ValueError('page workers must be between 1 and 8')
        self.executor_kind=os.environ.get('OVPERF_PROFILE_PAGE_EXECUTOR','process')
        if self.executor_kind not in ('process','thread'):
            raise ValueError('page executor must be process or thread')
        self._executor=None
        self.bytes = 0
        self.number = 0
        self.integrity = {}
        (root / 'pages').mkdir()

    def write(self, path, content):
        self.tick('output')
        self.bytes += len(content)
        if self.bytes > self.maximum:
            raise ValueError(f'output-size limit exceeded ({self.bytes} > {self.maximum})')
        (self.root / path).write_bytes(content)
        self.integrity[path] = {'size_bytes': len(content), 'sha256': sha(content)}

    def page(self, payload, count, first='', last='', serialized_entries=None,column_entries=None,expanded_entry_size=None):
        self.number += 1
        identity = f'page-{self.number:09d}'
        payload = {**payload, 'id': identity}
        content,decoded_size=_encode_page(payload,serialized_entries,column_entries=column_entries,expanded_entry_size=expanded_entry_size)
        return self._finish_page(identity,(content,decoded_size),count,first,last)

    def _finish_page(self,identity,result,count,first,last):
        content,decoded_size=result
        path = f'pages/{identity}.js'
        self.write(path, content)
        return {'id': identity, 'data_path': path, **self.integrity[path],
                'count': count, 'first_key': first, 'last_key': last,
                **({'decoded_size_bytes':decoded_size} if decoded_size is not None else {})}

    def _submit_page(self,payload,serialized_entries,column_entries=None,expanded_entry_size=None):
        if self._executor is None:
            self._executor=(ThreadPoolExecutor(max_workers=self.workers) if self.executor_kind=='thread'
                else ProcessPoolExecutor(max_workers=self.workers,mp_context=get_context('spawn')))
        self.number+=1
        identity=f'page-{self.number:09d}'
        return identity,self._executor.submit(_encode_serialized_page,
            {**{key:value for key,value in payload.items() if key!='entries'},'id':identity},serialized_entries,column_entries,expanded_entry_size)

    def _await_page(self,task,count,first,last):
        identity,future=task
        while True:
            try: result=future.result(timeout=0.2);break
            except FutureTimeout:
                if future.done(): raise
                self.tick('output')
        return self._finish_page(identity,result,count,first,last)

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(wait=True,cancel_futures=True)
            self._executor=None

    def stack_directory(self, kind, rows, on_page):
        from .profile_compact import pack_pages
        def leaves():
            for payload in pack_pages(kind, rows):
                entries = payload['entries']
                descriptor = self.page(payload, len(entries), entries[0]['id'], entries[-1]['id'])
                descriptor.update({key: payload[key] for key in
                    ('logical_sample_count', 'logical_support_count', 'frame_count', 'stack_count')})
                on_page(descriptor, entries, payload)
                yield descriptor
        return self.page_directory(leaves())

    def page_directory(self, descriptors):
        levels, total = [[]], 0
        def push(level, descriptor):
            if level == len(levels): levels.append([])
            levels[level].append(descriptor)
            if len(levels[level]) == DIRECTORY_FANOUT: promote(level)
        def promote(level):
            children, levels[level] = levels[level], []
            count = sum(d['count'] for d in children)
            directory = {'schema': DIRECTORY_SCHEMA, 'count': count,
                         'pages' if level == 0 else 'directory_pages': children}
            push(level + 1, self.page({'schema': DIRECTORY_SCHEMA, 'directory': directory},
                 count, children[0]['first_key'], children[-1]['last_key']))
        for descriptor in descriptors:
            push(0, descriptor)
            total += descriptor['count']
        level = 0
        while level < len(levels)-1:
            if levels[level]: promote(level)
            level += 1
        return {'schema': DIRECTORY_SCHEMA, 'count': total,
                'pages' if len(levels) == 1 else 'directory_pages': levels[-1]}

    def directory(self, kind, rows, key=lambda row: str(row['id']), on_page=None):
        return _DirectoryWriter(self,kind,rows,key,on_page).run()


def load_page(root, descriptor):
    from .profile_common import _safe_bundle_resource
    path = _safe_bundle_resource(Path(root), descriptor['data_path'])
    if path is None or path.stat().st_size > PAGE_BYTES:
        raise ValueError('invalid v3 resource path or size')
    content = path.read_bytes()
    if len(content) != descriptor['size_bytes'] or sha(content) != descriptor['sha256']:
        raise ValueError('v3 resource integrity failure')
    prefix = (CALLBACK + '(').encode()
    if not content.startswith(prefix) or not content.endswith(b');\n'):
        raise ValueError('invalid v3 JSONP envelope')
    payload = _json_loads(content[len(prefix):-3])
    if payload.get('id') != descriptor['id']:
        raise ValueError('v3 resource identity mismatch')
    from .profile_validation_v3 import decode_page
    return decode_page(payload,descriptor)


def _retain_overview_event(largest,candidate):
    if len(largest)<128: heapq.heappush(largest,candidate)
    elif candidate>largest[0]: heapq.heapreplace(largest,candidate)


def _update_overview_bins(begin,finish,start,span,count,bins):
    bin_starts,bin_ends,events,coverage,previous=bins
    first=min(count-1,(begin-start)*count//span)
    last=min(count-1,(finish-1-start)*count//span)
    for index in range(first,last+1):
        left=max(begin,bin_starts[index])
        right=min(finish,bin_ends[index])
        events[index]+=1
        coverage[index]+=max(0,right-max(left,previous[index] if previous[index] is not None else left))
        previous[index]=max(previous[index] or right,right)


def _identity_rows(rows, batched):
    names=('data_path','id','kind','page_id','source_id')
    if batched:
        while True:
            block=list(islice(rows,PAGE_ROWS))
            if not block: return
            if all(raw is None for identity,raw,columns in block):
                yield _ColumnBatch(names,[(identity,_escape_json_bytes(columns.encode('utf-8')))
                    for identity,raw,columns in block])
            else:
                for identity,raw,columns in block:
                    yield _identity_record(identity,raw,columns,names)
        return
    for identity,raw,columns in rows:
        yield _identity_record(identity,raw,columns,names)


def _identity_record(identity,raw,columns,names):
    column_bytes=_escape_json_bytes(columns.encode('utf-8'))
    if raw is None:
        return _ColumnRow({'id':identity},None,names,column_bytes)
    return _SerializedRow({'id':identity},_escape_json_bytes(raw.encode('utf-8')),names,column_bytes)


def _catalog_record(prepared, number):
    if isinstance(prepared,(_PreparedRow,_SerializedRow)):
        facts={**prepared.record,'_scratch_n':number}
        if isinstance(prepared,_ColumnRow):
            prepared=_ColumnRow(facts,None,prepared.fields,prepared.columns)
        elif isinstance(prepared,_SerializedRow):
            prepared=_SerializedRow(facts,prepared.raw,prepared.fields,prepared.columns)
        else:
            prepared=_SerializedRow(facts,prepared.raw)
    else:
        raw=safe_json(prepared)
        prepared=_SerializedRow({**prepared,'_scratch_n':number},raw)
    return prepared


def _lane_metadata(lane,kind,evidence,window):
    gpu = kind.startswith('gpu_')
    label = evidence.get('lane_label') or evidence.get('thread_name')
    if not label:
        label = (f"GPU {evidence.get('device_id', evidence.get('device_source_id', 'unknown'))} {lane}"
                 if gpu else f'Thread {lane}')
    return {'id':lane,'label':label,'kind':kind if gpu else 'thread',
            'global_tid':evidence.get('global_tid'),'process':window.get('process'),
            'event_count':0,'sample_count':0,'expanded':lane==window.get('global_tid')}


def _directory_descriptor_rows(root, directory, descriptor, depth):
    payload = load_page(root, descriptor)
    if 'directory_pages' in directory:
        rows = read_directory(root, payload['directory'], depth=depth + 1)
    else:
        if payload.get('schema') != PAGE_SCHEMA or not isinstance(payload.get('entries'), list):
            raise ValueError('invalid v3 catalog page')
        rows = payload['entries']
    return rows


def read_directory(root, directory, *, depth=0):
    if depth > 16 or directory.get('schema') != DIRECTORY_SCHEMA:
        raise ValueError('invalid v3 directory')
    count = 0
    if ('pages' in directory) == ('directory_pages' in directory):
        raise ValueError('invalid v3 directory children')
    descriptors = directory.get('pages', directory.get('directory_pages'))
    if not isinstance(descriptors, list) or len(descriptors) > DIRECTORY_FANOUT:
        raise ValueError('invalid v3 directory fanout')
    for descriptor in descriptors:
        rows = _directory_descriptor_rows(root, directory, descriptor, depth)
        page_count = 0
        for row in rows:
            page_count += 1
            yield row
        if page_count != descriptor['count']:
            raise ValueError('v3 page count mismatch')
        count += page_count
    if count != directory['count']:
        raise ValueError('v3 directory count mismatch')


def _sqlite_cache_mib(default):
    value=int(os.environ.get('OVPERF_PROFILE_SQLITE_CACHE_MIB',str(default)))
    if not 1<=value<=1024: raise ValueError('SQLite cache must be between 1 and 1024 MiB per connection')
    return value

def _connection(path):
    from .profile_common import _ClosingSQLiteConnection
    cache=_sqlite_cache_mib(16)
    db = sqlite3.connect(path,uri=True,factory=_ClosingSQLiteConnection)
    try:
        db.row_factory = sqlite3.Row
        db.execute(f'PRAGMA cache_size={-cache * 1024}')
        db.execute('PRAGMA temp_store=FILE')
        class ExactSum:
            def __init__(self): self.total,self.null=0,False
            def step(self,value):
                if value is None: self.null=True
                else: self.total+=int(value)
            def finalize(self): return None if self.null else str(self.total)
        db.create_aggregate('exact_sum',1,ExactSum)
        return db
    except BaseException:
        with suppress(Exception): db.close()
        raise


def _close_scratch(db):
    db.set_progress_handler(None,0)
    db.close()


def _tables(db):
    return {row[0].lower(): row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _quote(name):
    return '"' + name.replace('"', '""') + '"'


def _columns(db, name):
    return {row[1] for row in db.execute('PRAGMA table_info(' + _quote(name) + ')')}


def _count_limit(count, limit, name):
    if limit is not None and count > limit:
        raise ValueError(f'{name} limit exceeded ({count} > {limit}); narrow the explicit scope')


def _group_id(window,source):
    identity={field:window.get(field) for field in ('invocation','test','workload','worker','process','global_tid','domain','domain_identity','presentation_stream','kind','mode','boundary_identity','cache_pass','cohort','cohort_inferred')}
    identity['capture']=f"{source.get('capture') or ''}:{source.get('sha256') or ''}"
    return 'group:'+sha(encoded(identity).encode())


class _SupportCells:
    """Per-stream scratch state for byte-identical support frame emission."""

    def __init__(self, store, window, rows, *, prepare=False, compact=False):
        self.store = store
        self.window = window
        self.rows = rows
        self.prepare = prepare
        self.compact = compact

    def _build_templates(self):
        self.templates = []
        self.template_bytes = len(self.row['stack'] or '') + 512
        for self.depth, self.frame in enumerate(self.sample['frames']):
            self.prefix.append(self.frame['identity'])
            self.complete = self.complete and self.frame.get('complete', True)
            self.template = _support_template(self.depth, self.frame, self.prefix, self.complete)
            self.template_bytes += sum(map(len, self.template)) + 256
            if self.template_bytes > self.store._support_templates.maximum:
                self.templates = None
                break
            self.templates.append(self.template)
        if self.row['stack'] is not None and self.templates is not None:
            self.store._support_templates.put(self.row['stack'], self.templates, size=self.template_bytes)
        self.prefix = []
        self.complete = True

    def _prepare_scalars(self):
        self.start_text, self.end_text = (str(self.left), str(self.right))
        self.end_raw, self.start_raw = (safe_json(self.end_text), safe_json(self.start_text))
        self.tid_raw, self.kind_raw = (safe_json(self.sample['global_tid']), safe_json(self.sample.get('kind', 'periodic-cpu')))
        self.lane_raw, self.samples_raw = (safe_json(self.row['lane']), safe_json([self.sample['id']]))
        self.middle = b',"kind":' + self.kind_raw + b',"lane_id":' + self.lane_raw
        self.sample_tail = b',"sample_ids":' + self.samples_raw + b',"source_id":'
        self.time_tail = b',"start_ns":' + self.start_raw + b'}'

    def _prepare_identity(self):
        self.id_prefix = None
        if self.prepare and self.window_raw is not None and (type(self.sample['id']) is str):
            self.sample_id_raw = self.samples_raw[1:-1]
            self.id_prefix = b'"support:' + self.window_raw + b':' + self.sample_id_raw[1:-1] + b':'
        self.identity_base = f"support:{self.window['id']}:{self.sample['id']}:"

    def _prepared_frame(self):
        self.head, self.frame_part, self.prefix_part, self.depth_raw = self.templates[self.depth] if self.templates is not None else _support_template(self.depth, self.frame, self.prefix, self.complete)
        self.id_raw = self.id_prefix + self.depth_raw + b'"' if self.id_prefix is not None else safe_json(self.identity)
        self.raw = b''.join((self.head, self.end_raw, self.frame_part, self.tid_raw, b',"id":', self.id_raw, self.middle, self.prefix_part, self.sample_tail, self.id_raw, self.time_tail))
        if self.compact:
            return _SerializedRow({'id': self.identity, 'source_id': self.identity, 'start_ns': self.left if type(self.left) is int else self.start_text, 'end_ns': self.right if type(self.right) is int else self.end_text, **({'_scratch_sample': self.row['n'], '_scratch_depth': str(self.depth)} if self.store._compact_catalog else {})}, self.raw)
        else:
            return _PreparedRow(self.band, self.raw)

    def _frame_rows(self):
        for self.depth in range(self.frame_count):
            self.frame = None if self.reused else self.frames[self.depth]
            if not self.compact or self.templates is None:
                self.prefix.append(self.frame['identity'])
                self.complete = self.complete and self.frame.get('complete', True)
            self.identity = self.identity_base + str(self.depth)
            if not self.compact:
                self.band = {'id': self.identity, 'source_id': self.identity, 'global_tid': self.sample['global_tid'], 'lane_id': self.row['lane'], 'kind': self.sample.get('kind', 'periodic-cpu'), 'start_ns': str(self.left), 'end_ns': str(self.right), 'depth': self.depth, 'prefix': list(self.prefix), 'prefix_complete': self.complete, 'frame': self.frame, 'sample_ids': [self.sample['id']]}
            if self.prepare:
                yield self._prepared_frame()
            else:
                yield self.band


    def _row_bands(self, row):
        self.row=row
        self.templates = self.store._support_templates.get(self.row['stack']) if self.prepare and self.row['stack'] is not None else None
        # Cached templates contain every frame; compact hits need only sample scalars.
        self.reused = self.compact and self.templates is not None
        self.sample = _json_loads(self.row['payload']) if self.reused else self.store.record(self.row)
        self.frames = () if self.reused else self.sample['frames']
        self.frame_count = len(self.templates) if self.reused else len(self.frames)
        self.left, self.right = (self.row['left'], self.row['right'])
        self.prefix = []
        self.complete = True
        if self.prepare and self.templates is None:
            self._build_templates()
        if self.prepare:
            self._prepare_scalars()
        self._prepare_identity()
        yield from self._frame_rows()

    def run(self):
        self.compact = self.compact and self.prepare
        self.window_raw = safe_json(self.window['id'])[1:-1] if self.prepare and type(self.window['id']) is str else None
        for self.row in self.rows:
            yield from self._row_bands(self.row)


def _read_unwind_name(source, table, columns, identity):
    if identity is None or not {'id', 'name'} <= columns:
        return None
    label_column = 'coalesce(label,name)' if 'label' in columns else 'name'
    row = source.execute(f'SELECT {label_column} FROM {_quote(table)} WHERE id=?', (identity,)).fetchone()
    return row[0] if row else None


class _SQLiteIngest:
    """Read one export while Store owns scratch data and progress callbacks."""

    def __init__(self, store, path):
        self.store = store
        self.path = path

    def _included(self, tid, start, end):
        return (self.selected is None or (tid is not None and self.old._global_pid(int(tid)) in self.selected)) and (self.lower is None or end > self.lower) and (self.upper is None or start < self.upper)

    def _scope_sql(self, start, end, tid):
        clauses = []
        parameters = []
        if self.selected is not None:
            clauses.append('((' + tid + ' >> 24) << 24) IN (' + ','.join(('?' for _ in self.selected)) + ')')
            parameters.extend(sorted(self.selected))
        if self.lower is not None:
            clauses.append(end + '>?')
            parameters.append(self.lower)
        if self.upper is not None:
            clauses.append(start + '<?')
            parameters.append(self.upper)
        return (_SQL_AND + _SQL_AND.join(clauses) if clauses else '', parameters)

    def _text(self, value, default='NULL'):
        return f"CASE typeof({value}) WHEN 'null' THEN {default} WHEN 'text' THEN {value} WHEN 'integer' THEN CAST({value} AS TEXT) ELSE profile_text({value}) END"

    def _integer(self, value):
        return f"CASE typeof({value}) WHEN 'integer' THEN {value} ELSE profile_integer({value}) END"


    def _indexed_id(self, name):
        indexes = list(self.source.execute('PRAGMA index_list(' + _quote(name) + ')'))
        if any(((info := list(self.source.execute('PRAGMA index_info(' + _quote(index[1]) + ')'))) and info[0][2] == 'id' and (not index[4]) for index in indexes)):
            return True
        columns = list(self.source.execute('PRAGMA table_info(' + _quote(name) + ')'))
        primary = [column for column in columns if column[5]]
        return len(primary) == 1 and primary[0][1] == 'id' and (primary[0][2].upper() == 'INTEGER')

    def _source_metadata(self):
        with self.store.timed('source_metadata'):
            self.tables = _tables(self.source)
            self.processes, self.selected = self.old._selected_processes(self.source, self.tables, self.store.scope.get('process'))
            self.store.selected_global_pids = self.selected
            self.store.metadata = {'processes': self.processes, 'source': dict(self.store.source), 'sampling': {}, 'diagnostics': [], 'capabilities': {}, 'exclusions': {'invalid_nvtx_events': 0, 'incomplete_nvtx_events': 0, 'scheduling_events': 0}}
            self.capture = self.old._metadata(self.source, self.tables, 'meta_data_capture')
            self.export = self.old._metadata(self.source, self.tables, 'meta_data_export')
            self.store.metadata['source'].update(export_schema=self.export.get('EXPORT_SCHEMA_VERSION'), export_product=self.export.get('EXPORT_PRODUCT_VERSION'), capture_settings=self.old._safe_capture_metadata(self.capture), capture_bounds=self.old._capture_bounds(self.source, self.tables))
            self.period = next((value for key, value in self.capture.items() if key.lower() == 'cpusamplingperiod' or key.lower().endswith(':sampling_period')), None)
            self.unit = next((value for key, value in self.capture.items() if key.lower() == 'cpusamplingperiodunit'), None)
            if self.unit is None and any((key.lower().endswith(':sampling_period') for key in self.capture)):
                self.unit = 'cycles'
            self.store.metadata['sampling'] = {'period': self.period, 'unit': self.unit}
            self.thread_names = self.old._thread_names(self.source, self.tables)

    def _prepare_nvtx_source(self):
        self.columns = _columns(self.source, self.table)
        if not {'start', 'end', 'eventType', 'globalTid', 'textId'} <= self.columns:
            raise ValueError('unsupported NVTX_EVENTS schema')
        self.col = lambda name, columns=self.columns: 'e.' + _quote(name) if name in columns else 'NULL'
        self.strings = self.tables.get('stringids')
        self.join = f' LEFT JOIN {_quote(self.strings)} s ON s.id=e.textId' if self.strings else ''
        self.label = 'coalesce(' + self.col('text') + ",s.value,'[Unnamed NVTX range]')" if self.strings else 'coalesce(' + self.col('text') + ", '[Unnamed NVTX range]')"
        self.identity = self.col('eventId') if 'eventId' in self.columns else 'e.rowid'
        self.store.db.execute('CREATE TABLE domains(id TEXT PRIMARY KEY,label TEXT)')
        with self.store.timed('nvtx_domains'):
            for self.domain, self.name in self.source.execute(f"SELECT {self.col('domainId')},{self.label} FROM {_quote(self.table)} e{self.join} WHERE e.eventType=75"):
                if self.domain is not None:
                    self.store.db.execute('INSERT OR REPLACE INTO domains VALUES(?,?)', (str(self.domain), self.name))
        self.scoped, self.parameters = self._scope_sql('e.start', 'CASE WHEN e."end" IS NULL OR e."end"<=e.start THEN e.start+1 ELSE e."end" END', 'e.globalTid')
        self.store.db.create_function('profile_text', 1, lambda value: str(value))
        self.store.db.create_function('profile_integer', 1, lambda value: int(str(value)))
        self.store.db.create_function('profile_pid', 1, lambda value: str(int(value) // (1 << 24) * (1 << 24)))
        self.store.db.execute('CREATE TEMP TABLE nvtx_threads(tid INTEGER,name TEXT)')
        self.store.db.executemany('INSERT INTO nvtx_threads VALUES(?,?)', ((tid, encoded(name)) for tid, name in self.thread_names.items()))
        self.store.db.execute('CREATE INDEX nvtx_thread_id ON nvtx_threads(tid)')
        self.store.db.execute('ATTACH DATABASE ? AS nvtx_capture', (Path(self.path).resolve().as_uri() + _SQLITE_READ_ONLY,))

    def _copy_nvtx_events(self):
        self.stats = self.store.db.execute(f"""SELECT coalesce(sum({self.valid}),0),coalesce(sum(NOT ({self.valid})),0),coalesce(sum(e."end" IS NULL),0),coalesce(sum(e.start IS NULL),0), coalesce(sum(typeof(e.eventType)!='integer'),0), {self.metadata_types} {self.source_from} {self.condition}""", self.parameters).fetchone()
        if self.stats[3]:
            raise ValueError('invalid NVTX start timestamp')
        self.store._sql_event_emission = not self.store._custom_events and (not self.stats[4]) and all((type(name) in (str, type(None)) for name in self.thread_names.values()))
        self.count = self.stats[0]
        _count_limit(self.count, self.store.scope.get('max_events'), 'event')
        self.store.metadata['exclusions']['invalid_nvtx_events'] += self.stats[1]
        self.store.metadata['exclusions']['incomplete_nvtx_events'] += self.stats[2]
        self.tid = self.col('globalTid')
        self.domain = self.col('domainId')
        self.end_tid = self.col('endGlobalTid')
        self.pid = f"CASE WHEN {self.tid} IS NULL THEN NULL WHEN typeof({self.tid})='integer' AND {self.tid}>=0 THEN CAST(({self.tid}/16777216)*16777216 AS TEXT) ELSE profile_pid({self.tid}) END"
        self.payload = {'source_id': self._text(self.identity, _SQL_NONE), 'source_table': '?', 'domain': 'd.label', 'global_tid': self._text(self.tid), 'thread_name': 'json(t.name)', 'event_type': self.col('eventType'), 'range_id': self._text(self.col('rangeId')), 'end_global_tid': self._text(self.end_tid)}
        self.object_sql = _sql_json_object(self.payload)
        self.event_id = self._text(self.identity, _SQL_NONE)
        self.lane = self._text(self.tid, "'unknown'")
        self.domain_id = self._text(self.domain, "'unknown'")
        self.domain_key = self._text(self.domain, _SQL_NONE)
        self.start_value = self._integer('e.start')
        self.end_value = self._integer('e."end"')
        self.different = f"{self.tid} IS NULL OR {self.tid}!={self.end_tid} OR (typeof({self.tid})!=typeof({self.end_tid}) AND NOT (typeof({self.tid}) IN ('integer','real') AND typeof({self.end_tid}) IN ('integer','real')))"
        self.extra_join = f' LEFT JOIN domains d ON d.id={self.domain_key} LEFT JOIN nvtx_threads t ON t.tid IS {self.tid} '
        self.copy_parameters = (self.table, *self.parameters)
        self.store._compact_events_active = self.store._compact_event_storage and self.store._sql_event_emission and (not self.stats[5])
        if self.store._compact_events_active:
            self.dimensions = f'{self.tid} AS globalTid,{self.domain} AS domainId,e.eventType AS eventType,{self.end_tid} AS endGlobalTid'
            self.shared = {key: value for key, value in self.payload.items() if key != 'source_id'}
            self.shared['range_id'] = 'NULL'
            with self.store.timed('nvtx_metadata'):
                self.store.db.execute(f'INSERT INTO event_metadata(tid,domain_id,event_type,end_tid,payload) SELECT e.globalTid,e.domainId,e.eventType,e.endGlobalTid,{_sql_json_object(self.shared)} FROM (SELECT DISTINCT {self.dimensions} FROM nvtx_capture.{_quote(self.table)} e {self.condition} AND {self.valid}) e LEFT JOIN domains d ON d.id={self.domain_key} LEFT JOIN nvtx_threads t ON t.tid IS e.globalTid', (self.table, *self.parameters))
                self.store.db.execute('UPDATE event_metadata SET ' + ','.join((key + "=json_extract(payload,'$." + key + "')" for key in ('domain', 'global_tid', 'thread_name', 'end_global_tid', 'source_table'))))
            self.marker = {'_scratch_event': 'coalesce(m.n,profile_missing_event_metadata())'}
            self.object_sql = f"CASE WHEN {self.col('rangeId')} IS NULL THEN {_sql_json_object(self.marker)} ELSE {_sql_json_object({**self.marker, 'range_id': self._text(self.col('rangeId'))})} END"
            self.extra_join = f' LEFT JOIN event_metadata m ON m.tid IS {self.tid} AND m.domain_id IS {self.domain} AND m.event_type IS e.eventType AND m.end_tid IS {self.end_tid} '
            self.copy_parameters = self.parameters
        self.store.db.execute(self.store._INSERT_RECORD.replace('VALUES(?,?,?,?,?,?,?,?,?,?,?)', '') + f"SELECT 'nvtx:'||{self.event_id},'events',{self.pid},{self.lane},{self.start_value},{self.end_value},NULL,CASE WHEN {self.end_tid} IS NOT NULL AND ({self.different}) THEN 'async' WHEN {self.domain} IS NULL THEN 'unknown' ELSE 'inferred' END,{self.domain_id},{self._text(self.label)},{self.object_sql} {self.source_from} " + self.extra_join + f'{self.condition} AND {self.valid} ORDER BY e.start,{self.identity}', self.copy_parameters)

    def _nvtx_events(self):
        self.table = self.tables.get('nvtx_events')
        self.count = 0
        if self.table:
            self._prepare_nvtx_source()
            try:
                self.join = f' LEFT JOIN nvtx_capture.{_quote(self.strings)} s ON s.id=e.textId' if self.strings else ''
                self.source_from = f'FROM nvtx_capture.{_quote(self.table)} e{self.join}'
                self.condition = f'WHERE e.eventType IN (59,60){self.scoped}'
                self.valid = 'e."end" IS NOT NULL AND e."end">e.start'
                self.metadata_types = f"coalesce(sum(typeof({self.col('globalTid')}) NOT IN ('integer','null') OR typeof({self.col('domainId')}) NOT IN ('integer','null') OR typeof({self.col('endGlobalTid')}) NOT IN ('integer','null')),0)" if self.store._compact_event_storage else '0'
                with self.store.timed('nvtx_ranges'):
                    self._copy_nvtx_events()
            finally:
                self.store.db.commit()
                self.store.db.execute('DETACH DATABASE nvtx_capture')
                self.store.db.execute('DROP TABLE nvtx_threads')

    def _stage_native_chains(self):
        self.store.db.execute('ATTACH DATABASE ? AS native_export', (Path(self.path).resolve().as_uri() + _SQLITE_READ_ONLY,))
        self.store.db.execute('CREATE TABLE native_sample_ids(id INTEGER PRIMARY KEY)')
        self.clauses = ['cpuCycles=1']
        self.parameters = []
        if self.lower is not None:
            self.clauses.append('start>=?')
            self.parameters.append(self.lower)
        if self.upper is not None:
            self.clauses.append('start<?')
            self.parameters.append(self.upper)
        if self.selected is not None:
            self.clauses.append('((globalTid >> 24) << 24) IN (' + ','.join(('?' for _ in self.selected)) + ')')
            self.parameters.extend(sorted(self.selected))
        self.store.db.execute('INSERT OR IGNORE INTO native_sample_ids SELECT id FROM native_export.' + _quote(self.table) + ' WHERE ' + _SQL_AND.join(self.clauses), self.parameters)
        self.store.db.execute('CREATE TABLE callchain_frames(sample INTEGER,depth INTEGER,symbol INTEGER,module INTEGER,unresolved INTEGER,special INTEGER,ip INTEGER,unwind INTEGER)')
        self.opt = lambda key, columns=self.cc: 'c.' + _quote(key) if key in columns else 'NULL'
        self.query = f"SELECT c.id,c.stackDepth,c.symbol,c.module,{self.opt('unresolved')},{self.opt('specialEntry')},{self.opt('originalIP')},{self.opt('unwindMethod')} FROM native_export.{_quote(self.chains)} c CROSS JOIN native_sample_ids eligible ON eligible.id=c.id"
        self.store.db.execute('INSERT INTO callchain_frames ' + self.query)
        self.store.db.execute('CREATE INDEX callchain_sample ON callchain_frames(sample,depth DESC)')
        self.store.db.execute('CREATE TABLE frame_strings(id INTEGER PRIMARY KEY,value TEXT)')
        self.store.db.execute('INSERT INTO frame_strings SELECT id,value FROM native_export.' + _quote(self.strings))

    def _native_stack_query(self):
        self.sql = 'SELECT s.value,m.value,c.unresolved,c.special,c.ip,c.unwind,c.depth FROM callchain_frames c LEFT JOIN frame_strings s ON s.id=c.symbol LEFT JOIN frame_strings m ON m.id=c.module WHERE c.sample=? ORDER BY c.depth DESC'
        self.frame_db = self.store.db
        if self.direct_chains:
            self.opt = lambda key, columns=self.cc: 'c.' + _quote(key) if key in columns else 'NULL'
            self.sql = f"SELECT s.value,m.value,{self.opt('unresolved')},{self.opt('specialEntry')},{self.opt('originalIP')},{self.opt('unwindMethod')},c.stackDepth FROM {_quote(self.chains)} c LEFT JOIN {_quote(self.strings)} s ON s.id=c.symbol LEFT JOIN {_quote(self.strings)} m ON m.id=c.module WHERE c.id=? ORDER BY c.stackDepth DESC"
            self.frame_db = self.source

    def _prepare_native_stacks(self):
        self.chains = self.tables.get('sampling_callchains')
        self.cc = _columns(self.source, self.chains) if self.chains else set()
        self.strings = self.tables.get('stringids')
        self.unwind_table = self.tables.get('enum_stack_unwind_method')
        self.unwind_columns = _columns(self.source, self.unwind_table) if self.unwind_table else set()
        self._unwind_name = lru_cache(maxsize=64)(lambda identity, source=self.source, table=self.unwind_table, columns=self.unwind_columns: _read_unwind_name(source,table,columns,identity))
        self.indexed_chains = bool(self.chains and self.strings and ({'id', 'symbol', 'module', 'stackDepth'} <= self.cc))
        self.direct_chains = bool(self.indexed_chains and self._indexed_id(self.chains) and self._indexed_id(self.strings))
        self.staged_chains = self.indexed_chains and (not self.direct_chains)
        with self.store.timed('native_staging'):
            if self.staged_chains:
                self._stage_native_chains()
            self.scoped, self.parameters = self._scope_sql('start', 'start+1', 'globalTid')
        self._native_stack_query()
        self.native_frames = _ByteCache()
        self.cache_frames = self.store.source_attribution is None and os.environ.get('OVPERF_PROFILE_NATIVE_FRAME_CACHE', '1') == '1'

    def _record_native_sample(self):
        self.resolved = sum((bool(frame.get('symbol') and frame['symbol'] != '?' and (not frame['unresolved']) and (not frame['special'])) for frame in self.frames))
        self.complete = bool(self.frames) and self.resolved == len(self.frames)
        self.recorded['cpu_samples'] += 1
        self.recorded['resolved_stacks' if self.complete else 'unresolved_stacks'] += 1
        if not self.complete:
            self.recorded['partial_stacks' if self.resolved else 'unknown_stacks'] += 1
        self.sample = {'id': f'sample:{self.sid}', 'source_id': str(self.sid), 'source_table': self.table, 'timestamp_ns': str(self.start), 'global_tid': str(self.tid) if self.tid is not None else None, 'thread_name': self.thread_names.get(self.tid), 'kind': 'periodic-cpu', 'frames': self.frames}
        self.store.insert('samples', self.sample)
        self.old._sample_source_counts((self.sample,), self.sample_sources)

    def _create_native_frame(self):
        self.address = self.old._hex_ip(self.ip)
        if self.special:
            self.identity = f'special:{self.symbol or self.address}'
        elif self.symbol and self.symbol != '?' and (not self.unresolved):
            self.identity = f"symbol:{self.module or ''}\x00{self.symbol}"
        else:
            self.identity = f"ip:{self.module or ''}\x00{self.address}"
        self.frame = {'identity': self.identity, 'symbol': self.symbol, 'module': self.old._clean_module(self.module), 'module_identity': self.module, 'ip': self.address, 'unresolved': bool(self.unresolved), 'special': bool(self.special), 'complete': not self.special}
        self.frame['unwind_method_id'] = str(self.unwind_id) if self.unwind_id is not None else None
        self.frame['unwind_method'] = self._unwind_name(self.unwind_id)
        if self.store.source_attribution is not None:
            self.store.source_attribution.attach(self.source, self.sid, self.depth, self.frame)
        self.frame['label'] = self.old.format_stack_frame(self.frame)
        self.width = len(encoded(self.frame).encode())

    def _native_frame(self):
        self.ordinary = self.cache_frames and (self.symbol is None or type(self.symbol) is str) and (self.module is None or type(self.module) is str) and (self.ip is None or type(self.ip) is int) and (self.unwind_id is None or type(self.unwind_id) is int)
        self.key = (self.symbol, self.module, bool(self.unresolved), bool(self.special), self.ip, self.unwind_id) if self.ordinary else None
        self.cached = self.native_frames.get(self.key) if self.ordinary else None
        if self.cached is None:
            self._create_native_frame()
            if self.ordinary:
                self.native_frames.put(self.key, (self.frame, self.width), size=self.width * 3 + 1024 + sum((len(value) * 4 for value in (self.symbol, self.module, self.ip, self.unwind_id) if isinstance(value, (str, bytes)))))
        else:
            self.frame, self.width = self.cached
            self.frame = dict(self.frame)

    def _load_native_stack(self):
        self.frame_bytes = 0
        for self.symbol, self.module, self.unresolved, self.special, self.ip, self.unwind_id, self.depth in self.frame_db.execute(self.sql, (self.sid,)):
            self._native_frame()
            self.frame_bytes += self.width
            if self.frame_bytes > PAGE_BYTES // 2:
                raise ValueError('single sample stack record limit exceeded (8 MiB page)')
            self.frames.append(self.frame)

    def _accept_native_sample(self):
        self.count += 1
        _count_limit(self.count, self.store.scope.get('max_samples'), 'sample')
        if self.count % 4096 == 0:
            self.store.tick('extraction')
        self.frames = []
        if self.indexed_chains:
            self._load_native_stack()
        self._record_native_sample()

    def _native_samples(self):
        self.count = 0
        self.indexed_chains = False
        self.staged_chains = False
        self.sample_sources = self.old._sample_source_counts(())
        self.table = self.tables.get('composite_events')
        if self.table and {'id', 'start', 'globalTid', 'cpuCycles'} <= _columns(self.source, self.table):
            self._prepare_native_stacks()
            with self.store.timed('native_samples'):
                for self.sid, self.start, self.tid, self.cycles in self.source.execute(f'SELECT id,start,globalTid,cpuCycles FROM {_quote(self.table)} WHERE 1=1{self.scoped} ORDER BY start,id', self.parameters):
                    if not self._included(self.tid, self.start, self.start + 1):
                        continue
                    if self.cycles != 1:
                        self.store.metadata['exclusions']['scheduling_events'] += 1
                        continue
                    self._accept_native_sample()
    def _python_samples(self):
        self.missing_python_payload = False
        with self.store.timed('python_samples'):
            for self.sample in self.old._iter_python_samples(self.source, self.tables, self.selected, self.lower, self.upper, self.thread_names):
                self.count += 1
                _count_limit(self.count, self.store.scope.get('max_samples'), 'sample')
                if self.count % 4096 == 0:
                    self.store.tick('extraction')
                self.sample.pop('timestamp', None)
                self.missing_python_payload |= bool(self.sample.get('stack_diagnostic'))
                self.store.insert('samples', self.sample)
                self.old._sample_source_counts((self.sample,), self.sample_sources)
        self.store.metadata['capabilities']['sample_sources'] = self.sample_sources
        self.store.metadata['capabilities']['python_sampling'] = bool(self.sample_sources['periodic-python']['eligible_samples'])

    def _collector_metrics(self):
        from .hot_path_collector import iter_collector
        self.iter_collector = iter_collector
        self.collector_diagnostics = {'schema': 'collector-metrics-v1'}
        self.collector_diagnostics['extraction_scope'] = {'selected_global_pids': None if self.selected is None else [str(pid) for pid in sorted(self.selected)], 'start_ns': str(self.lower) if self.lower is not None else None, 'end_ns': str(self.upper) if self.upper is not None else None}
        with self.store.timed('collector_metrics'):
            for self.metric in self.iter_collector(self.source, self.store.source.get('sha256'), self.collector_diagnostics, selected_global_pids=self.selected, start_ns=self.lower, end_ns=self.upper, tick=lambda: self.store.tick('extraction')):
                self.store.insert('collector_metrics', self.metric)
        self.store.metadata['capabilities']['collector_metrics'] = self.collector_diagnostics

    def _capture_diagnostics(self):
        self.table = self.tables.get('diagnostic_event')
        if self.table and {'timestamp', 'severity', 'text'} <= _columns(self.source, self.table):
            for self.index, (self.timestamp, self.severity, self._text) in enumerate(self.source.execute(f'SELECT timestamp,severity,text FROM {_quote(self.table)} ORDER BY timestamp')):
                if self.index >= self.old._MAX_DIAGNOSTICS:
                    raise ValueError('diagnostic limit exceeded')
                self.store.metadata['diagnostics'].append({'timestamp_ns': str(self.timestamp), 'severity': int(self.severity), 'text': self.old._safe_diagnostic_text(self._text)})

    def _insert_present_record(self):
        self.pid = str(self.old._global_pid(self.tid_value)) if self.tid_value is not None else None
        self.stream_value = str(self.stream_value) if self.stream_value is not None else 'thread-default'
        self.identity = f"{self.prefix}:{self.tid_value or ''}:{self.stream_value}:{self.start}"
        self.payload = {'id': self.identity, 'label': 'Present', 'global_tid': str(self.tid_value) if self.tid_value is not None else None, 'presentation_stream': self.stream_value, 'source': self.table}
        self.store.db.execute('INSERT INTO presents VALUES(?,?,?,?,?)', (self.identity, self.start, self.end, self.pid, encoded(self.payload)))

    def _capture_present_table(self):
        self.table = self.tables.get(self.table_key)
        if not self.table:
            return
        self.columns = _columns(self.source, self.table)
        if not {'start', self.marker} <= self.columns:
            return
        self.stream = next((name for name in ('swapChain', 'swapchain', 'swapChainAddress', 'presentId', 'context', 'queue') if name in self.columns), None)
        if self.stream is None:
            return
        self.tid = 'globalTid' if 'globalTid' in self.columns else 'NULL'
        self.predicate = 'present=1'
        if self.marker == 'taskName':
            self.predicate = "CAST(taskName AS TEXT)='Present'"
            if 'stringids' in self.tables:
                self.predicate += f" OR taskName IN (SELECT id FROM {_quote(self.tables['stringids'])} WHERE value='Present')"
        self.query = f'SELECT start,lead(start) OVER(PARTITION BY {self.tid},{_quote(self.stream)} ORDER BY start),{self.tid},{_quote(self.stream)} FROM {_quote(self.table)} WHERE {self.predicate} ORDER BY {self.tid},{_quote(self.stream)},start'
        for self.start, self.end, self.tid_value, self.stream_value in self.source.execute(self.query):
            if self.end is None or self.start >= self.end or (not self._included(self.tid_value, self.start, self.end)):
                continue
            self._insert_present_record()
    def _capture_presents(self):
        for self.table_key, self.marker, self.prefix in (('etw_events_deprecated_table', 'taskName', 'present-etw'), ('wddm_queue_packet_start_events', 'present', 'present-wddm')):
            if self.store.db.execute('SELECT 1 FROM presents LIMIT 1').fetchone():
                break
            self._capture_present_table()
    def _diagnostics_and_presents(self):
        with self.store.timed('diagnostics_and_presents'):
            self._capture_diagnostics()
            self._capture_presents()
            self.store.metadata['capabilities']['present'] = bool(self.store.db.execute('SELECT 1 FROM presents LIMIT 1').fetchone())

    def run(self):
        from . import hot_path as old
        self.old = old
        self.cache = _sqlite_cache_mib(2)
        self.source = sqlite3.connect(Path(self.path).resolve().as_uri() + _SQLITE_READ_ONLY, uri=True)
        self.source.execute(f'PRAGMA cache_size={-self.cache * 1024}')
        self.source.set_progress_handler(self.store.watchdog, 20000)
        try:
            self._source_metadata()
            self.lower, self.upper = (self.store.scope.get('start_ns'), self.store.scope.get('end_ns'))
            self._nvtx_events()
            self.store.metadata['capabilities']['nvtx'] = bool(self.table)
            self.store.metadata['capabilities']['observed_nvtx_records'] = self.count
            self.recorded = {'scope': 'selected-extraction', 'nvtx_ranges': self.count, 'cpu_samples': 0, 'resolved_stacks': 0, 'unresolved_stacks': 0, 'partial_stacks': 0, 'unknown_stacks': 0}
            self.store.metadata['capabilities']['recorded'] = self.recorded
            self._native_samples()
            self.store.metadata['capabilities']['cpu_samples'] = bool(self.count)
            self.store.metadata['capabilities']['cpu_sampling'] = self.old._has_periodic_samples(self.source, self.tables)
            self.store.metadata['capabilities']['cpu_stacks'] = bool(self.store.metadata['capabilities']['cpu_sampling'] and self.tables.get('sampling_callchains'))
            if self.staged_chains:
                for self.staging in ('callchain_frames', 'frame_strings', 'native_sample_ids'):
                    self.store.db.execute('DROP TABLE ' + self.staging)
            self._python_samples()
            self._collector_metrics()
            if self.missing_python_payload:
                self.store.metadata['diagnostics'].append({'severity': 2, 'text': 'Python source stacks are unavailable or incomplete in this scope. Capture with --python-sampling=true and export with --include-json=true on a supported Nsight/CPython release; native frames cannot recover Python stacks.'})
            self._diagnostics_and_presents()
            with self.store.timed('extraction_commit'):
                self.store.db.commit()
        finally:
            self.source.close()


class _BoundaryBuilder:
    """Preserve source ordering while deriving recorded boundary scopes."""

    def __init__(self, store):
        self.store = store

    def _cohort_owner(self, best, candidate, text, record):
        cohort = next((name for name in ('setup', 'binding', 'warmup', 'measured', 'teardown') if text == name or text.endswith('.' + name)), None)
        if cohort and candidate['domain'] == record.get('domain_identity'):
            rank = (candidate['end'] - candidate['start'], cohort)
            if best is None or rank < best:
                best = rank
        return best

    def _worker_owner(self, worker_best, candidate, text, window):
        worker = re.match('^worker\\[([^]]+)\\](?:\\s|$)', text)
        if worker:
            rank = (candidate['end'] - candidate['start'], candidate['id'])
            if worker_best is None or rank < worker_best:
                worker_best = rank
                window['worker'], window['ownership_source'] = (worker.group(1), 'worker-range')
        return worker_best

    def _cache_pass_owner(self, pass_best, candidate, text, window):
        if text in ('cold_pass', 'warm_pass'):
            rank = (candidate['end'] - candidate['start'], candidate['id'])
            if pass_best is None or rank < pass_best:
                pass_best = rank
                window['cache_pass'] = text.removesuffix('_pass')
        return pass_best

    def _test_owner(self, test_best, candidate, window):
        if self.store.scope.get('window_retention') == 'median-neighbors-v1' and re.search(_PYTEST_RANGE_PATTERN, candidate['label']):
            rank = (candidate['end'] - candidate['start'], candidate['id'])
            if test_best is None or rank < test_best:
                test_best = rank
                window['test'], window['ownership_source'] = (candidate['label'], 'test-range')
        return test_best

    def _window_ownership(self, window, record, start, end, pid):
        best = None
        worker_best = pass_best = test_best = None
        for candidate in self.store.overlap(start, end, pid, " AND r.kind='events' AND r.lane=? AND r.start<=? AND r.end>=?", (record['global_tid'], start, end)):
            text = candidate['label'].lower()
            best=self._cohort_owner(best,candidate,text,record)
            worker_best=self._worker_owner(worker_best,candidate,text,window)
            pass_best=self._cache_pass_owner(pass_best,candidate,text,window)
            test_best=self._test_owner(test_best,candidate,window)
        if best:
            window['cohort'], window['cohort_inferred'] = (best[1], False)

    def _add(self, record, kind, mode, rule, start, end, pid, **overrides):
        self.ordinal += 1
        _count_limit(self.ordinal, self.store.scope.get('max_windows'), 'window')
        label = record.get('label', 'Observed process interval')
        label_identity = re.sub('\\.i(?:0|[1-9](?a:\\d)*)\\.(?=iteration$|total$)', '.i*.', label) if rule == 'joint-control-marker' else label
        occurrence = record.get('id', f'interval:{pid}:{start}:{end}')
        window = {**self.normalized, 'id': 'window:' + sha(occurrence.encode()), 'occurrence_id': occurrence, 'label': label, 'kind': kind, 'mode': mode, 'boundary_rule': rule, 'boundary_source': record.get('id', 'observed'), 'boundary_identity': f"nvtx:{record.get('domain_identity')}:{label_identity}" if record.get('id') else rule, 'start_ns': str(start), 'end_ns': str(end), 'process': pid, 'global_tid': record.get('global_tid'), 'domain': record.get('domain'), 'domain_identity': record.get('domain_identity'), 'cohort': 'unclassified', 'cohort_inferred': True, 'warnings': [], 'subwindows': [], 'ownership_source': 'source-context' if any(self.normalized.values()) else 'unknown', 'ordinal': self.ordinal}
        if record.get('global_tid') is not None:
            self._window_ownership(window,record,start,end,pid)
        if window.get('cache_pass') is None and window.get('worker') in ('cold', 'warm'):
            window['cache_pass'] = window['worker']
        window.update(overrides)
        window['group_id'] = _group_id(window, self.store.source)
        self.store.db.execute('INSERT INTO windows(id,group_id,start,end,pid,ordinal,payload) VALUES(?,?,?,?,?,?,?)', (window['id'], window['group_id'], start, end, pid, self.ordinal, encoded(window)))

    def _gap_fragments(self, left, right):
        self.store.db.execute('CREATE TABLE IF NOT EXISTS fragments(start INTEGER,end INTEGER)')
        self.store.db.execute('DELETE FROM fragments')
        sample_first = sample_last = None
        for evidence in self.store.overlap(left, right, self.pid, " AND r.kind IN ('events','samples') AND r.id NOT IN (SELECT id FROM boundary_context)"):
            if evidence['kind'] == 'samples':
                sample_first = evidence['start'] if sample_first is None else min(sample_first, evidence['start'])
                sample_last = evidence['end'] if sample_last is None else max(sample_last, evidence['end'])
                continue
            a, b = (max(left, evidence['start']), min(right, evidence['end']))
            self.store.db.execute('INSERT INTO fragments VALUES(?,?)', (a, b))
        if sample_first is not None:
            self.store.db.execute('INSERT INTO fragments VALUES(?,?)', (sample_first, sample_last))

    def _gap(self, left, right):
        self._gap_fragments(left,right)
        merged = None
        for a, b in self.store.db.execute('SELECT start,end FROM fragments ORDER BY start,end'):
            if merged and a > merged[1]:
                self._add({}, 'interval', 'time-window', 'process-interval-fallback', *merged, self.pid)
                merged = None
            merged = (a, b) if merged is None else (merged[0], max(merged[1], b))
        if merged:
            self._add({}, 'interval', 'time-window', 'process-interval-fallback', *merged, self.pid)

    def _source_context(self):
        self.context = dict(self.store.source.get('context') or {})
        self.refs = self.context.get('references') or []
        self.aliases = {'invocation': ('invocation', 'invocation_id'), 'test': ('test', 'test_id', 'nodeid'), 'workload': ('workload', 'workload_id'), 'worker': ('worker', 'worker_id', 'worker_run_name'), 'cache_pass': ('cache_pass',)}
        self.normalized = {key: next((str(self.context[name]) for name in names if self.context.get(name) is not None), None) for key, names in self.aliases.items()}
        for self.key, self.field in (('test', 'nodeid'), ('worker', 'worker_run_name')):
            self.values = {str(row[self.field]) for row in self.refs if row.get(self.field) is not None}
            if self.normalized[self.key] is None and len(self.values) == 1:
                self.normalized[self.key] = next(iter(self.values))
        self.normalized['invocation'] = self.normalized['invocation'] or self.normalized['worker']
        self.ordinal = 0

    def _explicit_kind(self):
        self.kind, self.mode, self.rule = ('interval', 'explicit-range', 'explicit-domain-range')
        if self.label.endswith((_ITERATION_SUFFIX, _TOTAL_SUFFIX)):
            self.kind = 'iteration'
        elif self.label.split('.')[-1] in ('first_frame', 'fps_frame'):
            self.kind = 'frame'
        elif re.search(_PYTEST_RANGE_PATTERN, self.record['label']):
            self.kind = 'test'

    def _delmia_kind(self):
        self.kind = 'iteration'
        if self.label.endswith(_ITERATION_SUFFIX):
            self.mode, self.rule = ('delmia-iteration', 'delmia-marker')
        else:
            self.enclosing = next((r for r in self.store.overlap(self.row['start'], self.row['end'], self.row['pid'], " AND r.kind='events' AND r.lane=? AND r.domain=? AND r.start<=? AND r.end>=?", (self.row['lane'], self.row['domain'], self.row['start'], self.row['end'])) if r['label'].lower().startswith(_DELMIA_PREFIX) and r['label'].lower().endswith(_ITERATION_SUFFIX)), None)
            self.mode = 'delmia-total' if self.enclosing else 'delmia-total-fallback'
            self.rule = 'delmia-total-alternate' if self.enclosing else 'delmia-total-fallback'

    def _joint_kind(self):
        self.kind, self.mode, self.rule = ('iteration', 'joint-control-' + self.label.split('.')[-1], 'joint-control-marker')
        if self.label.endswith(_TOTAL_SUFFIX):
            self.enclosing = next((r for r in self.store.overlap(self.row['start'], self.row['end'], self.row['pid'], " AND r.kind='events' AND r.lane=? AND r.domain=? AND r.start<=? AND r.end>=?", (self.row['lane'], self.row['domain'], self.row['start'], self.row['end'])) if r['label'] == self.record['label'].removesuffix(_TOTAL_SUFFIX) + _ITERATION_SUFFIX), None)
            if self.enclosing is None:
                self.mode = 'joint-control-total-fallback'

    def _record_boundary(self):
        self.record = self.store.record(self.row)
        self.label = self.record['label'].lower()
        self.kind = self.mode = self.rule = None
        if self.selector != (None, None):
            if (self.record.get('domain'), self.record['label']) != self.selector:
                return
            self._explicit_kind()
        elif self.label.startswith(_DELMIA_PREFIX) and self.label.endswith((_ITERATION_SUFFIX, _TOTAL_SUFFIX)):
            self._delmia_kind()
        elif self.old._JOINT_CONTROL_MARKER.fullmatch(self.record['label']):
            self._joint_kind()
        elif self.label.split('.')[-1] in ('first_frame', 'fps_frame'):
            self.kind, self.mode, self.rule = ('frame', 'render-nvtx', 'render-marker')
        elif re.search(_PYTEST_RANGE_PATTERN, self.record['label']):
            self.kind, self.mode, self.rule = ('test', 'test-range', 'pytest-nodeid')
        if self.kind:
            self.extra = {'test': self.record['label'], 'ownership_source': 'test-range'} if self.kind == 'test' else {}
            self._add(self.record, self.kind, self.mode, self.rule, self.row['start'], self.row['end'], self.row['pid'], **self.extra)

    def _native_boundaries(self):
        if self.lower is None and self.upper is None:
            self.candidates = " AND (label LIKE 'ovphysx.delmia.%' OR label LIKE 'ovphysx.joint_control.%' OR label LIKE '%first_frame' OR label LIKE '%fps_frame' OR label LIKE '%.py::%')" if self.selector == (None, None) else ''
            for self.row in self.store.db.execute("SELECT * FROM records WHERE kind='events' AND nesting IN ('recorded','inferred')" + self.candidates + ' ORDER BY start,end,n'):
                self._record_boundary()
            if self.selector == (None, None):
                for self.row in self.store.db.execute('SELECT * FROM presents ORDER BY start,end,id'):
                    self.record = self.store.record(self.row)
                    self._add(self.record, 'frame', 'render-present', 'present-interval', self.row['start'], self.row['end'], self.row['pid'], presentation_stream=self.record['presentation_stream'], boundary_source=self.record['source'], boundary_identity=f"present:{self.record['source']}:{self.record['presentation_stream']}", warnings=['Present-to-Present is a CPU presentation interval, not measured GPU execution time.'])

    def _uncovered_process_intervals(self):
        self.start, self.end = self.cpu
        self.store.db.execute('CREATE TABLE IF NOT EXISTS boundary_context(id TEXT PRIMARY KEY)')
        self.store.db.execute("WITH RECURSIVE ancestors(id) AS (\n                    SELECT json_extract(payload,'$.boundary_source') FROM windows\n                    UNION SELECT r.parent FROM records r JOIN ancestors a ON a.id=r.id WHERE r.parent IS NOT NULL)\n                    INSERT OR IGNORE INTO boundary_context SELECT id FROM ancestors")
        self.cursor = self.start
        for self.left, self.right in self.store.db.execute('SELECT start,end FROM windows WHERE pid IS ? ORDER BY start,end', (self.pid,)):
            if self.left > self.cursor:
                self._gap(self.cursor, self.left)
            self.cursor = max(self.cursor, self.right)
        if self.cursor < self.end:
            self._gap(self.cursor, self.end)

    def _process_fallback(self):
        if self.lower is not None or self.upper is not None:
            self.start, self.end = (self.lower if self.lower is not None else self.start, self.upper if self.upper is not None else self.end)
            self._add({'label': 'Requested time window (subset)'}, 'interval', 'time-window', 'explicit-time', self.start, self.end, self.pid, warnings=['This viewer contains an explicitly requested subset.'])
            return
        self.cpu = self.store.db.execute("SELECT min(start),max(end) FROM records WHERE pid IS ? AND kind IN ('events','samples')", (self.pid,)).fetchone()
        if self.cpu[0] is None:
            self._add({'label': 'Recorded GPU capture interval'}, 'interval', 'time-window', 'process-interval-fallback', self.start, self.end, self.pid, **{'ownership_scope': 'device-wide'} if self.pid is None else {})
        else:
            self._uncovered_process_intervals()
    def _classify_warmup_occurrence(self):
        if self.index < self.first:
            return
        self.window = _json_loads(self.row['payload'])
        self.window.update(cohort='warmup' if self.index < self.first + self.warmup else 'measured', cohort_inferred=False)
        self.window['group_id'] = _group_id(self.window, self.store.source)
        self.store.db.execute('UPDATE windows SET group_id=?,payload=? WHERE id=?', (self.window['group_id'], encoded(self.window), self.row['id']))

    def _render_warmup(self):
        self.warmup = self.context.get('render_warmup_frames')
        self.first = self.context.get('render_first_firing_step_index', 0)
        if type(self.warmup) is int and self.warmup >= 0 and (type(self.first) is int) and (self.first >= 0):
            self.condition = "json_extract(payload,'$.mode')='render-nvtx' AND json_extract(payload,'$.label')='fps_frame' AND json_extract(payload,'$.cache_pass')='cold'"
            self.partitions = self.store.db.execute("SELECT count(*) FROM (SELECT pid,json_extract(payload,'$.global_tid'),json_extract(payload,'$.domain_identity'),json_extract(payload,'$.worker') FROM windows WHERE " + self.condition + ' GROUP BY 1,2,3,4)').fetchone()[0]
            self.count, self.classified = self.store.db.execute("SELECT count(*),sum(json_extract(payload,'$.cohort_inferred')=0) FROM windows WHERE " + self.condition).fetchone()
            if self.partitions == 1 and self.first + self.warmup <= self.count and (not self.classified):
                for self.index, self.row in enumerate(self.store.db.execute('SELECT id,payload FROM windows WHERE ' + self.condition + ' ORDER BY start,end,ordinal')):
                    self._classify_warmup_occurrence()
    def run(self):
        self.store.phase = 'boundaries'
        self.store.tick('boundaries')
        from . import hot_path as old
        self.old = old
        self._source_context()
        self.lower, self.upper = (self.store.scope.get('start_ns'), self.store.scope.get('end_ns'))
        self.selector = (self.store.scope.get('boundary_domain'), self.store.scope.get('boundary_range'))
        self._native_boundaries()
        for self.pid, self.start, self.end in self.store.db.execute("SELECT pid,min(start),max(end) FROM records WHERE kind!='collector_metrics' GROUP BY pid"):
            if self.selector != (None, None):
                break
            self._process_fallback()
        self._render_warmup()
        from .profile_retention import representative
        self.representative = representative
        for self.group, in self.store.db.execute('SELECT DISTINCT group_id FROM windows'):
            self.chosen, self._, self._, self._ = self.representative(self.store.db, self.group)
            self.store.db.execute('UPDATE windows SET retained=1,representative=1 WHERE id=?', (self.chosen,))
        for self.window_id, self.chronology, self.payload in self.store.db.execute('SELECT id,row_number() OVER(ORDER BY start,end,ordinal),payload FROM windows'):
            self.window = _json_loads(self.payload)
            self.window['ordinal'] = self.chronology
            self.store.db.execute('UPDATE windows SET payload=? WHERE id=?', (encoded(self.window), self.window_id))
        if self.store.scope.get('window_retention') == 'median-neighbors-v1':
            from .profile_retention import select_contexts, index_owners
            self.select_contexts = select_contexts
            self.index_owners = index_owners
            self.index_owners(self.store)
            self.select_contexts(self.store)
        self.store.db.commit()


class _ProfileBundleWriter:
    """Share per-window catalog and group-summary emission state."""

    def __init__(self, store, pages):
        self.store = store
        self.pages = pages

    def _children(self):
        for child_row in self.store.db.execute(self.query, (self.invocation, self.test)):
            child = _json_loads(child_row['payload'])
            child['parent_scope_id'] = self.parent['id']
            self.store.db.execute(_UPDATE_WINDOW, (encoded(child), child['id']))
            yield child

    def _quantile(self, index):
        return self.store.db.execute('SELECT end-start FROM windows WHERE group_id=? ORDER BY end-start,start,ordinal LIMIT 1 OFFSET ?', (self.group, index)).fetchone()[0]

    def _value(self, offset):
        return int(self.store.db.execute('SELECT inclusive FROM group_zones WHERE group_id=? AND key=? ORDER BY length(inclusive),inclusive LIMIT 1 OFFSET ?', (self.group, self.key, offset)).fetchone()[0])

    def _evolution(self):
        for occurrence in self.store.db.execute('SELECT z.window_id,z.ordinal,z.inclusive,w.start,w.end FROM group_zones z JOIN windows w ON w.id=z.window_id WHERE z.group_id=? AND z.key=? ORDER BY z.ordinal', (self.group, self.key)):
            yield {'window_id': occurrence['window_id'], 'ordinal': occurrence['ordinal'], 'inclusive_ns': occurrence['inclusive'], 'start_ns': str(occurrence['start']), 'end_ns': str(occurrence['end'])}

    def _register_resource(self, lane, kind, descriptor, records, payload):
        resource = {**descriptor, 'lane_id': lane, 'record_kind': kind, 'record_count': len(records)}
        if payload is not None:
            resource['logical_record_count'] = payload['logical_sample_count'] + payload['logical_support_count']
        if not {'start_ns', 'end_ns'} <= descriptor.keys() or any(('timestamp_ns' in r for r in records)):
            times = [(int(r.get('start_ns', r.get('timestamp_ns'))), int(r.get('end_ns', int(r.get('timestamp_ns', '0')) + 1))) for r in records]
            resource.update(start_ns=str(min((t[0] for t in times))), end_ns=str(max((t[1] for t in times))))
        self.store.db.execute('INSERT INTO resources VALUES(?,?)', (descriptor['id'], encoded(resource)))
        if kind == 'support_cells':
            for offset, record in enumerate(records):
                locator = {'id': record['sample_id'], 'sample_id': record['sample_id'], 'page_id': descriptor['id'], 'row': offset, 'depth_count': len(self.frames(payload, record))}
                self.store.db.execute('INSERT INTO support_locators VALUES(?,?)', (locator['id'], encoded(locator)))
            return
        page_n = self.store.db.execute('INSERT INTO identity_pages(id,path,kind) VALUES(?,?,?)', (descriptor['id'], descriptor['data_path'], kind)).lastrowid
        if self.store._compact_catalog:
            if kind == 'support_bands':
                self.store.db.executemany('INSERT INTO support_membership VALUES(?,?,?)', ((r['_scratch_sample'], r['_scratch_depth'], page_n) for r in records))
            else:
                self.store.db.executemany('INSERT INTO record_membership VALUES(?,?)', ((r['_scratch_n'], page_n) for r in records))
        else:
            self.store.db.executemany('INSERT INTO identity_catalog VALUES(?,?,?)', ((record['id'], None if record['source_id'] == record['id'] else record['source_id'], page_n) for record in records))

    def _lane_metadata(self):
        self.lane_row = self.store.db.execute("SELECT payload FROM catalog WHERE kind='lanes' AND id=?", (self.lane,)).fetchone()
        self.first = self.store._first_lane_record(self.lane, 'samples' if self.kind in ('support_bands', 'support_cells') else self.kind)
        self.evidence = self.store.record(self.first) if self.kind == 'events' and self.store._compact_events_active else _json_loads(self.first['payload'])
        if self.lane_row:
            self.lane_info = _json_loads(self.lane_row[0])
        else:
            self.lane_info = _lane_metadata(self.lane, self.kind, self.evidence, self.selection_window)
        self.count_key = {'events': 'event_count', 'samples': 'sample_count', 'support_cells': 'support_bands_count'}.get(self.kind, self.kind + '_count')
        self.lane_info[self.count_key] = self.count
        if self.kind == 'collector_metrics':
            from .hot_path_collector import series_descriptor
            self.series_descriptor = series_descriptor
            self.series = self.series_descriptor(self.evidence)
            self.store.db.execute("INSERT INTO catalog VALUES('collector_series',?,?)", (self.series['id'], encoded(self.series)))
            self.lane_info.update(kind=self.kind, label=self.evidence['label'], process=self.evidence.get('global_pid'), expanded=False)
        if 'overview' not in self.lane_info:
            with self.store.timed('lane_overviews'):
                self.lane_info['overview'] = self.store.overview(self.selection_window, self.lane)
        self.store.db.execute("INSERT OR REPLACE INTO catalog VALUES('lanes',?,?)", (self.lane, encoded(self.lane_info)))

    def _lane_pages(self):
        def register_page(descriptor, records, payload=None, *, lane=self.lane, kind=self.kind):
            self._register_resource(lane,kind,descriptor,records,payload)
        if self.kind == 'support_cells':
            self.rows = self.store.support_cells(self.selection_window, self.lane)
        elif self.compact and self.kind == 'samples':
            self.rows = self.store.detail_rows(self.kind, self.lane)
        elif self.kind == 'support_bands':
            self.rows = self.store.support(self.selection_window, self.lane, prepare=True, compact=True)
        else:
            self.rows = self.store.detail_rows(self.kind, self.lane, prepare=True)
        with self.store.timed('support_pages' if self.kind == 'support_bands' else 'detail_pages'):
            self.directory = self.pages.stack_directory(self.kind, self.rows, register_page) if self.compact and self.kind in ('samples', 'support_cells') else self.pages.directory(self.kind, self.rows, on_page=register_page)
        if self.kind == 'support_cells':
            self.count = self.store.db.execute("SELECT coalesce(sum(json_extract(payload,'$.logical_record_count')),0) FROM resources WHERE json_extract(payload,'$.record_kind')='support_cells' AND json_extract(payload,'$.lane_id')=?", (self.lane,)).fetchone()[0]
            self.counts['support_bands'] += self.count
        if self.kind == 'support_bands':
            self.count = self.directory['count']
            self.counts[self.kind] += self.count
        self._lane_metadata()
    def _context_catalogs(self):
        with self.store.timed('identity_catalog_index'):
            if not self.store._compact_catalog:
                self.store.db.execute('CREATE UNIQUE INDEX identity_catalog_order ON identity_catalog(id)')
        self.lane_directory = self.pages.directory('lanes', (_json_loads(r[0]) for r in self.store.db.execute("SELECT payload FROM catalog WHERE kind='lanes' ORDER BY id")))
        self.page_directory = self.pages.directory('pages', (_json_loads(r[0]) for r in self.store.db.execute('SELECT payload FROM resources ORDER BY id')))
        with self.store.timed('identity_pages'):
            self.identity_directory = self.pages.directory('identities', self.store.identities(batched=os.environ.get('OVPERF_PROFILE_COLUMN_BATCHES') == '1'))
        self.index = {'schema': INDEX_SCHEMA, 'window_id': self.window['id'], 'start_ns': self.window['start_ns'], 'end_ns': self.window['end_ns'], 'header': {**self.window, 'events': [], 'samples': [], 'support_bands': [], 'collector_metrics': [], 'sample_summary': self.sample_summary, 'phase_budget': self.phase_budget}, 'lanes': self.lane_directory, 'pages': self.page_directory, 'identities': self.identity_directory, 'record_count': sum(self.counts.values()), 'coverage': 'retained'}
        if self.compact:
            self.cells = self.pages.page_directory((_json_loads(r[0]) for r in self.store.db.execute("SELECT payload FROM resources WHERE json_extract(payload,'$.record_kind')='support_cells' ORDER BY id")))
            self.locators = self.pages.directory('support-locators', (_json_loads(r[0]) for r in self.store.db.execute('SELECT payload FROM support_locators ORDER BY id')))
            self.index['support_lookup'] = {'layout': self.LAYOUT, 'emission_window_id': self.selection_window['id'], 'cells': self.cells, 'locators': self.locators, 'cell_count': self.locators['count'], 'logical_band_count': self.counts['support_bands']}
        if self.window.get('context'):
            self.evidence = self.store.db.execute('SELECT min(r.start),max(r.end) FROM selected s JOIN records r USING(n)').fetchone()
            self.index.update(evidence_start_ns=str(min(int(self.window['start_ns']), self.evidence[0]) if self.evidence[0] is not None else int(self.window['start_ns'])), evidence_end_ns=str(max(int(self.window['end_ns']), self.evidence[1]) if self.evidence[1] is not None else int(self.window['end_ns'])))
        if self.counts.get('collector_metrics'):
            self.has_collector_metrics = True
            self.index['collector_series'] = self.pages.directory('collector_series', (_json_loads(r[0]) for r in self.store.db.execute("SELECT payload FROM catalog WHERE kind='collector_series' ORDER BY id")))
        from .profile_common import collector_coverage
        self.collector_coverage = collector_coverage
        self.metric_count = self.store.db.execute("SELECT coalesce(sum(json_extract(payload,'$.record_count')),0) FROM resources WHERE json_extract(payload,'$.record_kind')='collector_metrics'").fetchone()[0]
        self.retained_collector = self.collector_coverage(self.window['id'], self.metric_count, (_json_loads(r[0]) for r in self.store.db.execute("SELECT payload FROM catalog WHERE kind='collector_series' ORDER BY id")))
        self.shared_context = self.context_id

    def _shared_context(self):
        self.selection_window = self.window
        if self.context_id is not None:
            self.owner = _json_loads(self.store.db.execute('SELECT payload FROM windows WHERE group_id=? AND representative=1', (self.context_id,)).fetchone()[0])
            self.selection_window = {**self.owner, 'start_ns': self.window['start_ns'], 'end_ns': self.window['end_ns'], 'statistics_scope': 'retained-context'}
        if self.store.scope.get('window_retention') == 'median-neighbors-v1':
            with self.store.timed('context_selection'):
                self.counts = self.store.select(self.selection_window)
        self.store.db.execute("INSERT OR IGNORE INTO retained_samples SELECT r.id,json_extract(r.payload,'$.kind') FROM selected s CROSS JOIN records r ON s.n=r.n WHERE r.kind='samples'")
        self.store.tick('index')
        with self.store.timed('sample_summary'):
            self.sample_summary, self.phase_budget = self.store.summary(self.selection_window, self.pages)
        self.store._context_detail = bool(self.window.get('context'))
        self.store._context_bounds = (int(self.window['start_ns']), int(self.window['end_ns']))
        self.counts['support_bands'] = 0
        self.store.db.execute('DELETE FROM resources')
        self.store.db.execute("DELETE FROM catalog WHERE kind IN ('lanes','collector_series')")
        self.store.db.execute('DROP INDEX IF EXISTS identity_catalog_order')
        self.store.db.execute('DELETE FROM identity_catalog')
        self.store.db.execute('DELETE FROM identity_pages')
        self.store.db.execute('DELETE FROM support_locators')
        if self.store._compact_catalog:
            self.store.db.execute('DELETE FROM record_membership')
            self.store.db.execute('DELETE FROM support_membership')
            self.store._identity_window = self.selection_window['id']
        self.kinds = [tuple(row) for row in self.store.db.execute('SELECT lane,kind,count FROM lane_first ORDER BY lane,kind' if self.store._lane_first_active else 'SELECT lane,kind,count(*) FROM selected CROSS JOIN records USING(n) GROUP BY lane,kind ORDER BY lane,kind')]
        self.kinds.extend([(lane, 'support_cells' if self.compact else 'support_bands', 0) for lane, kind, count in self.kinds if kind == 'samples'])
        for self.lane, self.kind, self.count in sorted(self.kinds):

            self._lane_pages()
        self._context_catalogs()
    def _retained_window(self):
        self.focal = self.window
        if self.window.get('context'):
            self.window = {**self.window, 'focal_start_ns': self.window['start_ns'], 'focal_end_ns': self.window['end_ns'], 'start_ns': self.window['context']['start_ns'], 'end_ns': self.window['context']['end_ns'], 'statistics_scope': 'retained-context', 'hot_path_scope': 'focal-occurrence'}
        self.context_id = (self.window.get('context') or {}).get('group_id')
        if self.context_id is None or self.context_id != self.shared_context:
            self._shared_context()
        self.focal['collector_coverage'] = self.window['collector_coverage'] = {**self.retained_collector, 'window_id': self.focal['id']}
        self.index = {**self.index, 'window_id': self.window['id'], 'header': {**self.window, 'events': [], 'samples': [], 'support_bands': [], 'collector_metrics': [], 'sample_summary': self.index['header']['sample_summary'], 'phase_budget': self.index['header']['phase_budget'], 'hot_path': self.store.hot_path(self.window, self.pages, self.index['header']['phase_budget'])}}
        self.descriptor = self.pages.page(self.index, self.index['record_count'])
        self.focal['detail_index'] = {**self.descriptor, 'id': self.window['id'], 'resource_id': self.descriptor['id'], 'record_count': self.index['record_count']}
        self.window = self.focal

    def _child_scopes(self):
        self.store.db.execute("CREATE INDEX catalog_scope ON catalog(kind,json_extract(payload,'$.kind'),json_extract(payload,'$.invocation'),json_extract(payload,'$.test'))")
        for self.row in self.store.db.execute("SELECT id,payload FROM catalog WHERE kind='windows' AND json_extract(payload,'$.kind')='test'"):
            self.parent = _json_loads(self.row['payload'])
            self.invocation, self.test = (self.parent.get('invocation'), self.parent.get('test'))
            if not self.invocation or not self.test:
                continue
            self.unique = self.store.db.execute("SELECT count(*) FROM catalog WHERE kind='windows' AND json_extract(payload,'$.kind')='test' AND json_extract(payload,'$.invocation')=? AND json_extract(payload,'$.test')=?", (self.invocation, self.test)).fetchone()[0]
            if self.unique != 1:
                continue
            self.query = "SELECT id,payload FROM catalog WHERE kind='windows' AND json_extract(payload,'$.kind')='frame' AND json_extract(payload,'$.invocation')=? AND json_extract(payload,'$.test')=? ORDER BY id"
            if not self.store.db.execute(self.query, (self.invocation, self.test)).fetchone():
                continue
            self.parent['child_scopes'] = self.pages.directory('windows', self._children())
            self.store.db.execute(_UPDATE_WINDOW, (encoded(self.parent), self.parent['id']))

    def _group_zones(self):
        for self.zone in self.store.db.execute('SELECT key,count(*) AS observed,sum(clipped) AS clipped,max(phase) AS phase FROM group_zones WHERE group_id=? GROUP BY key', (self.group,)):
            self.key, self.observed = (self.zone['key'], self.zone['observed'])
            self.identity = _json_loads(self.store.db.execute('SELECT payload FROM group_zones WHERE group_id=? AND key=? LIMIT 1', (self.group, self.key)).fetchone()[0])
            self.total = sum((int(r[0]) for r in self.store.db.execute('SELECT inclusive FROM group_zones WHERE group_id=? AND key=?', (self.group, self.key))))
            self.stats = {**self.identity, 'median_twice_ns': str(self._value((self.observed - 1) // 2) + self._value(self.observed // 2)), 'p95_ns': str(self._value((self.observed * 95 + 99) // 100 - 1)), 'p99_ns': str(self._value((self.observed * 99 + 99) // 100 - 1)), 'sum_ns': str(self.total), 'observed_count': self.observed, 'missing_count': self.count - self.observed, 'clipped_count': self.zone['clipped'], 'phase': bool(self.zone['phase'])}
            self.short = list(self._evolution()) if self.compact and self.observed <= 3 else None
            if self.short and len(safe_json(self.short)) <= 16 * 1024 and (len(safe_json({**self.stats, 'evolution_inline': self.short, 'rank': self.observed})) + 256 <= PAGE_BYTES):
                self.stats['evolution_inline'] = self.short
            else:
                self.stats['evolution'] = self.pages.directory('zone-evolution', self._evolution(), key=lambda r: f"{r['ordinal']:020d}")
            self.store.db.execute('INSERT INTO zone_statistics VALUES(?,?,?,?,?,?,?)', (self.group, self.key, self.stats['p95_ns'], self.stats['median_twice_ns'], self.stats['p99_ns'], self.stats['sum_ns'], encoded(self.stats)))

    def _write_group(self):
        self.representative = self.store.db.execute('SELECT id,payload FROM windows WHERE group_id=? AND representative=1', (self.group,)).fetchone()
        self.sample = _json_loads(self.representative['payload'])
        self.group_row = {field: self.sample.get(field) for field in ('label', 'kind', 'mode', 'cohort', 'process')}
        self.group_row.update(id=self.group, window_count=self.count, representative_window_id=self.representative['id'])
        self.group_row['representative_window'] = _json_loads(self.store.db.execute("SELECT payload FROM catalog WHERE kind='windows' AND id=?", (self.representative['id'],)).fetchone()[0])
        self.group_row['median_twice_ns'] = str(self._quantile((self.count - 1) // 2) + self._quantile(self.count // 2))
        self.group_row['p95_ns'] = str(self._quantile((self.count * 95 + 99) // 100 - 1))
        if self.store.scope.get('window_retention') == 'median-neighbors-v1':
            from .profile_retention import coverage
            self.coverage = coverage
            self.selected = self.coverage(self.store.db, self.group)
            self.group_row['coverage'] = self.selected or {'state': 'contextual' if self.sample.get('context') else 'not_applicable', 'reason': self.sample.get('retention_fallback'), 'statistics_scope': 'retained-context-intersection' if self.sample.get('context') else 'original-population', 'original_window_count': self.count, 'discarded_window_count': 0}
            if self.selected:
                self.group_row.update(median_twice_ns=self.selected['median_twice_ns'], p95_ns=self.selected['p95_ns'])
        self._group_zones()
        self.group_row['zone_rankings'] = {}
        for self.metric, self.column in (('p95', 'p95'), ('median', 'median'), ('p99', 'p99'), ('sum', 'total')):
            self.ranked = ({**_json_loads(r[0]), 'rank': rank} for rank, r in enumerate(self.store.db.execute(f'SELECT payload FROM zone_statistics WHERE group_id=? ORDER BY length({self.column}) DESC,{self.column} DESC,key', (self.group,)), 1))
            self.group_row['zone_rankings'][self.metric] = self.pages.directory('zone-summary', self.ranked, key=lambda r: f"{r['rank']:020d}")
        self.group_row['zone_summary'] = self.group_row['zone_rankings']['p95']
        self.group_row['windows'] = self.pages.directory('windows', (_json_loads(r[0]) for r in self.store.db.execute("SELECT c.payload FROM windows w JOIN catalog c ON c.kind='windows' AND c.id=w.id WHERE w.group_id=? ORDER BY w.start,w.end,w.ordinal", (self.group,))), key=lambda r: f"{r['ordinal']:020d}")
        self.store.db.execute("INSERT INTO catalog VALUES('groups',?,?)", (self.group, encoded(self.group_row)))

    def _catalog_manifest(self):
        for self.kind, self.counts in self.store.metadata['capabilities']['sample_sources'].items():
            self.counts['retained_samples'] = self.store.db.execute('SELECT count(*) FROM retained_samples WHERE source=?', (self.kind,)).fetchone()[0]
        self.required = list(REQUIRED)
        if self.store.scope.get('window_retention') == 'median-neighbors-v1':
            self.required.append('representative-context-v1')
        if self.compact:
            self.required.extend(self.CAPABILITIES)
        if self.has_collector_metrics:
            self.required.append('collector-metrics-v1')
        if self.store.metadata['capabilities'].get('python_sampling'):
            self.required.append('python-samples-v1')
        for self.kind, self.capability in (('gpu_activities', 'gpu-activities-v1'), ('gpu_metrics', 'gpu-metrics-v1'), ('gpu_memory', 'gpu-memory-v1'), ('cuda_api', 'cuda-api-spans-v1')):
            if self.store.db.execute('SELECT 1 FROM records WHERE kind=? LIMIT 1', (self.kind,)).fetchone():
                self.required.append(self.capability)
        from .profile_common import _safe_process_selector
        self._safe_process_selector = _safe_process_selector
        self.public_scope = {**self.store.scope, 'process': self._safe_process_selector(self.store.scope.get('process')), **{key: str(self.store.scope[key]) if self.store.scope.get(key) is not None else None for key in ('start_ns', 'end_ns')}}
        return {'schema': SCHEMA, 'generator_version': VERSION, 'required_capabilities': self.required, **self.store.metadata, 'scope': self.public_scope, 'default_window_id': self.default[0] if self.default else None, 'catalog': {'group_count': self.groups['count'], 'window_count': self.windows['count'], 'groups': self.groups, 'windows': self.windows}}

    def run(self):
        from .profile_compact import POLICY, LAYOUT, CAPABILITIES, frames
        self.POLICY = POLICY
        self.LAYOUT = LAYOUT
        self.CAPABILITIES = CAPABILITIES
        self.frames = frames
        self.compact = self.store.scope.get('representation_policy') == self.POLICY
        if self.compact:
            self.store._compact_catalog = False
        self.has_collector_metrics = False
        if self.store._compact_catalog:
            self.store.db.execute("CREATE INDEX support_sample_order ON records(id||':') WHERE kind='samples'")
        self.store.db.execute('CREATE TABLE retained_samples(id TEXT PRIMARY KEY,source TEXT)')
        self.shared_context = None
        for self.row, self.window in self.store.summarized_windows(self.pages):
            self.counts = self.window['evidence_counts']
            if self.row['retained']:
                self._retained_window()
            self.store.db.execute(_UPDATE_WINDOW, (encoded(self.window), self.window['id']))
        self._child_scopes()
        for self.group, self.count in self.store.db.execute('SELECT group_id,count(*) FROM windows GROUP BY group_id'):
            self._write_group()
        self.groups = self.pages.directory('groups', (_json_loads(r[0]) for r in self.store.db.execute("SELECT payload FROM catalog WHERE kind='groups' ORDER BY id")))
        self.windows = self.pages.directory('windows', (_json_loads(r[0]) for r in self.store.db.execute("SELECT payload FROM catalog WHERE kind='windows' ORDER BY id")))
        self.default = self.store.db.execute("SELECT w.id FROM windows w\n            JOIN catalog c ON c.kind='windows' AND c.id=w.id\n            JOIN catalog g ON g.kind='groups' AND g.id=w.group_id WHERE w.representative=1\n            ORDER BY (coalesce(json_extract(c.payload,'$.cohort')='measured',0)\n                      AND NOT coalesce(json_extract(c.payload,'$.cohort_inferred'),0)) DESC,\n                     coalesce(json_extract(c.payload,'$.kind') IN ('frame','iteration'),0) DESC,\n                     coalesce(json_extract(c.payload,'$.boundary_rule')='process-interval-fallback',0),\n                     coalesce(json_extract(c.payload,'$.mode') IN ('delmia-total','joint-control-total'),0),\n                     coalesce(json_extract(g.payload,'$.coverage.original_window_count'),json_extract(g.payload,'$.window_count')) DESC,\n                     w.start,CAST(json_extract(c.payload,'$.ordinal') AS INTEGER),w.group_id LIMIT 1").fetchone()
        return self._catalog_manifest()


class Store:
    def __init__(self, path, source, scope, tick, source_attribution=None):
        self.db = _connection(path)
        try:
            self._initialize(source,scope,tick,source_attribution)
        except BaseException:
            with suppress(Exception): self.db.close()
            raise

    def _initialize(self,source,scope,tick,source_attribution):
        self.source, self.scope, self.tick = source, scope, tick
        self.source_attribution = source_attribution
        self._stack_ids,self._stack_bytes,self._frame_objects=_ByteCache(),_ByteCache(),_ByteCache()
        self._support_templates=_ByteCache()
        self._escaped_stacks=_ByteCache()
        self._event_metadata=_ByteCache()
        self.db.executescript('''
        CREATE TABLE records(n INTEGER PRIMARY KEY, id TEXT UNIQUE, kind TEXT, pid TEXT, lane TEXT,
          start INTEGER,end INTEGER,parent TEXT,depth INTEGER DEFAULT 0,nesting TEXT,uncertain INTEGER DEFAULT 0,
          domain TEXT,label TEXT,payload TEXT);
        CREATE TABLE sample_stacks(id TEXT PRIMARY KEY,payload BLOB NOT NULL);
        CREATE TABLE event_metadata(n INTEGER PRIMARY KEY,tid INTEGER,domain_id INTEGER,event_type INTEGER,end_tid INTEGER,payload TEXT,domain TEXT,global_tid TEXT,thread_name TEXT,end_global_tid TEXT,source_table TEXT);
        CREATE INDEX event_metadata_lookup ON event_metadata(tid,domain_id,event_type,end_tid);
        CREATE TABLE stack(depth INTEGER PRIMARY KEY,n INTEGER,start INTEGER,end INTEGER,parent TEXT);
        CREATE TABLE windows(id TEXT PRIMARY KEY,group_id TEXT,start INTEGER,end INTEGER,pid TEXT,
          ordinal INTEGER,retained INTEGER DEFAULT 0,representative INTEGER DEFAULT 0,payload TEXT);
        CREATE INDEX group_duration ON windows(group_id,end-start,start,ordinal);
        CREATE INDEX window_time ON windows(pid,start,end);
        CREATE INDEX window_order ON windows(start,end,ordinal);
        CREATE TABLE selected(n INTEGER PRIMARY KEY,start INTEGER,end INTEGER,self INTEGER,phase INTEGER DEFAULT 0,zone_phase INTEGER DEFAULT 0);
        CREATE TABLE child_coverage(parent TEXT PRIMARY KEY,total INTEGER,bad INTEGER);
        CREATE TABLE zones(key TEXT PRIMARY KEY,payload TEXT,inclusive TEXT,self TEXT,count INTEGER,clipped INTEGER,phase INTEGER);
        CREATE TABLE group_zones(group_id TEXT,window_id TEXT,key TEXT,ordinal INTEGER,inclusive TEXT,payload TEXT,clipped INTEGER,phase INTEGER);
        CREATE INDEX group_zone_order ON group_zones(group_id,key,length(inclusive),inclusive);
        CREATE INDEX group_zone_evolution ON group_zones(group_id,key,ordinal);
        CREATE TABLE zone_statistics(group_id TEXT,key TEXT,p95 TEXT,median TEXT,p99 TEXT,total TEXT,payload TEXT,PRIMARY KEY(group_id,key));
        CREATE TABLE resources(id TEXT PRIMARY KEY,payload TEXT);
        CREATE TABLE catalog(kind TEXT,id TEXT,payload TEXT,PRIMARY KEY(kind,id));
        CREATE TABLE identity_catalog(id TEXT,source TEXT,page INTEGER);
        CREATE TABLE support_locators(id TEXT PRIMARY KEY,payload TEXT);
        CREATE TABLE lane_first(lane TEXT,kind TEXT,n INTEGER,count INTEGER,PRIMARY KEY(lane,kind));
        CREATE TABLE record_membership(n INTEGER PRIMARY KEY,page INTEGER);
        CREATE TABLE support_membership(sample INTEGER,depth TEXT,page INTEGER,PRIMARY KEY(sample,depth)) WITHOUT ROWID;
        CREATE TABLE identity_pages(n INTEGER PRIMARY KEY,id TEXT,path TEXT,kind TEXT);
        CREATE TABLE presents(id TEXT PRIMARY KEY,start INTEGER,end INTEGER,pid TEXT,payload TEXT);
        ''')
        self.metadata = {}
        self.origin, self.quantum = 0, 1
        self.sql_error=None
        self._custom_events=False
        self._sql_event_emission=False
        self._release_scratch_indexes=False
        self._lane_first_active=False
        self._compact_catalog=False
        self._compact_event_storage=False
        self._compact_events_active=False
        self._context_detail=False
        self.db.create_function('profile_missing_event_metadata',0,_missing_event_metadata)
        self.phase='extraction'
        self.timings={}
        self._active_timings={}
        self.db.set_progress_handler(self.watchdog,20000)

    @contextmanager
    def timed(self,name):
        started=time.monotonic()
        self._active_timings[name]=started
        try: yield
        finally:
            self._active_timings.pop(name,None)
            self.timings[name]=self.timings.get(name,0)+time.monotonic()-started

    def watchdog(self):
        try:
            self.tick(self.phase)
            return 0
        except BaseException:
            self.sql_error=sys.exc_info()
            return 1

    _INSERT_RECORD = ('INSERT INTO records(id,kind,pid,lane,start,end,parent,nesting,domain,label,payload) '
                      'VALUES(?,?,?,?,?,?,?,?,?,?,?)')

    def insert(self, kind, record):
        if kind=='events':
            self._custom_events=True
            self._sql_event_emission=False
        self.db.execute(self._INSERT_RECORD,self._record_values(kind,record))

    def _sample_payload(self, record):
        # Preserve exact frame data once; samples keep their own identities/times.
        frames=None
        try: key=b'm:'+marshal.dumps(record['frames'])
        except (ValueError,TypeError):
            frames=encoded(record['frames']).encode();key=b'j:'+frames
        identity=self._stack_ids.get(key)
        if identity is None:
            if frames is None: frames=encoded(record['frames']).encode()
            identity=sha(frames)
            self.db.execute('INSERT OR IGNORE INTO sample_stacks VALUES(?,?)',
                            (identity,zlib.compress(frames,1)))
            self._stack_ids.put(key,identity)
        payload={key:value for key,value in record.items() if key!='frames'}
        payload['_scratch_stack']=identity
        return payload

    def _record_values(self, kind, record):
        start = int(record.get('start_ns', record.get('timestamp_ns')))
        end = int(record.get('end_ns', start + 1))
        tid = record.get('global_tid')
        pid = str(int(tid) // (1 << 24) * (1 << 24)) if tid is not None else record.get('process')
        if kind == 'collector_metrics': pid = record.get('global_pid')
        lane = record.get('lane_id') or tid or 'unknown'
        record['lane_id'] = str(lane)
        payload=record
        if kind=='samples' and 'frames' in record:
            payload=self._sample_payload(record)
        if kind=='events':
            # Normalized scalar columns are the canonical copy. Avoid keeping
            # their long JSON keys and decimal timestamp strings a second time.
            payload={key:value for key,value in record.items() if key not in {
                'id','label','start_ns','end_ns','lane_id','domain_identity','nesting','parent_id'}}
            for key,value in (('original_start_ns',start),('original_end_ns',end)):
                if payload.get(key) is None or int(payload[key])==value: payload.pop(key,None)
        return (record['id'], kind, pid, str(lane), start, end, record.get('parent_id'),
                record.get('nesting'), record.get('domain_identity'),record.get('label'),encoded(payload))

    def _stack_data(self,stack):
        frames=self._stack_bytes.get(stack)
        if frames is None:
            payload=self.db.execute('SELECT payload FROM sample_stacks WHERE id=?',(stack,)).fetchone()
            if payload is None: raise ValueError('missing scratch sample stack')
            frames=zlib.decompress(payload[0])
            self._stack_bytes.put(stack,frames)
        return frames

    def _prepared_sample(self,row):
        record=_json_loads(row['payload'])
        stack=record.pop('_scratch_stack',None)
        if stack is None:
            return _PreparedRow(record,safe_json(record))
        frames=self._escaped_stacks.get(stack)
        if frames is None:
            # Canonicalize the reconstructed JSON values once per stack,
            # including unusual numeric/key normalization and JSONP escapes.
            frames=safe_json(_json_loads(self._stack_data(stack)))
            self._escaped_stacks.put(stack,frames)
        raw=b'{'+b','.join(safe_json(key)+b':'+(
            frames if key=='frames' else safe_json(record[key]))
            for key in sorted([*record,'frames']))+b'}'
        return _SerializedRow(record,raw)

    def record(self,row):
        record=_json_loads(row['payload'])
        stack=record.pop('_scratch_stack',None)
        if stack is not None:
            frames=self._stack_data(stack)
            # Marshal only locally decoded JSON values, never external bytes.
            # Its C decoder returns detached nested objects without reparsing
            # repeated frame strings; both byte caches have the same hard bound.
            objects=self._frame_objects.get(stack)
            if objects is None:
                objects=marshal.dumps(_json_loads(frames))
                self._frame_objects.put(stack,objects)
            record['frames']=marshal.loads(objects)
        try: kind=row['kind']
        except (KeyError,IndexError): kind=None
        if kind=='events':
            if self._compact_events_active and '_scratch_event' in record:
                metadata_id=record.pop('_scratch_event')
                shared=self._event_metadata.get(metadata_id)
                if shared is None:
                    metadata=self.db.execute('SELECT payload FROM event_metadata WHERE n=?',(metadata_id,)).fetchone()
                    if metadata is None: raise ValueError('missing scratch NVTX metadata')
                    shared=_json_loads(metadata[0])
                    self._event_metadata.put(metadata_id,shared,size=8*len(metadata[0])+1024)
                record={**shared,**record}
                record.setdefault('source_id',row['id'][5:])
            record.update(id=row['id'],label=row['label'],start_ns=str(row['start']),end_ns=str(row['end']),
                          lane_id=row['lane'],domain_identity=row['domain'],nesting=row['nesting'],parent_id=row['parent'])
            record.setdefault('original_start_ns',str(row['start']))
            record.setdefault('original_end_ns',str(row['end']))
        return record

    def ingest(self, path):
        return _SQLiteIngest(self, path).run()

    def _nesting_parent(self, stack, n, start, end):
        while stack.depth:
            top=stack.peek()
            if top['end']<=start: stack.pop()
            else: break
        while stack.depth:
            top=stack.peek()
            if top['end']>=end: break
            self.db.execute("UPDATE records SET nesting='ambiguous' WHERE n IN (?,?)",(top['n'],n))
            self.db.execute('UPDATE records SET uncertain=1 WHERE id=?',(top['parent'],))
            stack.pop()
        parent=None
        parent_depth=-1
        if stack.depth:
            top=stack.peek()
            if (top['start'],top['end'])==(start,end):
                self.db.execute("UPDATE records SET nesting='ambiguous' WHERE n IN (?,?)",(top['n'],n))
                self.db.execute('UPDATE records SET uncertain=1 WHERE n=?',(top['n'],))
            else:
                parent,parent_depth=top['id'],top['record_depth']
        return parent,parent_depth

    def _flush_parent_updates(self, pending, pending_bytes):
        if pending:
            self.db.executemany('UPDATE records SET parent=?,depth=? WHERE n=?',pending)
            pending.clear()
            pending_bytes=0
        return pending_bytes

    def index(self):
        self.phase='index'
        self.tick('index')
        # Build secondary indexes once after ingest, rather than maintaining
        # four trees per record. Parent links are derived below, so their index
        # is built after those updates too. UNIQUE(id) stays enforced on ingest.
        with self.timed("record_indexes"):
            self.db.execute('CREATE INDEX nesting_order ON records(kind,lane,domain,start,end DESC,n)')
        bounds = self.db.execute('SELECT min(start),max(end),min(end),max(start) FROM records').fetchone()
        self.origin = bounds[0] or 0
        self.quantum = max(1, ((bounds[1] or self.origin) - self.origin) // (1 << 29) + 1)
        self._all_overlap_bounds=bounds[2],bounds[3]
        self._intervals_ready=False
        pending=[]
        pending_bytes=0
        def flush_parents():
            nonlocal pending_bytes
            pending_bytes=self._flush_parent_updates(pending,pending_bytes)
        stack=_NestingStack(self.db,flush_parents)
        track=None
        with self.timed("nvtx_nesting"):
            cursor=self.db.execute("SELECT n,id,lane,domain,start,end FROM records WHERE kind='events' AND nesting='inferred' ORDER BY lane,domain,start,end DESC,n")
            cursor.row_factory=None
            for n,identity,lane,domain,start,end in cursor:
                key=lane,domain
                if key!=track:
                    stack.reset()
                    track=key
                parent,parent_depth=self._nesting_parent(stack,n,start,end)
                size=128+4*len(parent or '')
                if pending and pending_bytes+size>1024**2: flush_parents()
                pending.append((parent,parent_depth+1,n))
                pending_bytes+=size
                if len(pending)>=256 or pending_bytes>=1024**2: flush_parents()
                stack.push({'n':n,'start':start,'end':end,
                            'parent':parent,'id':identity,'record_depth':parent_depth+1},owned=True)
                if n%4096==0: self.tick('index')
            flush_parents()
        with self.timed("record_indexes"):
            self.db.execute('CREATE INDEX record_order ON records(lane,kind,start,end)')
            self.db.execute('CREATE INDEX record_parent ON records(parent,start,end) WHERE parent IS NOT NULL')
            self.db.execute("CREATE INDEX sample_time ON records(kind,pid,start) WHERE kind='samples'")
        self.db.commit()

    def _ensure_intervals(self):
        if self._intervals_ready: return
        with self.timed('interval_index'):
            self.db.execute('CREATE VIRTUAL TABLE intervals USING rtree_i32(n,lo,hi)')
            self.db.execute('INSERT INTO intervals SELECT n,(start-?)/?,(end-?)/? FROM records',
                            (self.origin,self.quantum,self.origin,self.quantum))
        self._intervals_ready=True

    def _overlap_query(self,start,end,pid=None,extra='',params=(),columns='r.*'):
        where = " AND (r.pid=? OR (r.pid IS NULL AND r.kind IN ('gpu_metrics','gpu_memory','collector_metrics')))" if pid is not None else ''
        earliest_end,latest_start=self._all_overlap_bounds
        if earliest_end is None or start<earliest_end and end>latest_start:
            # Every indexed record overlaps this time window. Scan once and
            # retain exact time/ownership predicates; an RTree cannot narrow it.
            values=[end,start]
            if pid is not None: values.append(pid)
            return (_SQL_SELECT+columns+' FROM records r WHERE r.start<? AND r.end>?'+where+extra+
                    _RECORD_ORDER,(*values,*params))
        self._ensure_intervals()
        values = [(end - self.origin) // self.quantum, (start - self.origin) // self.quantum,end,start]
        if pid is not None:
            values.append(pid)
        # CROSS JOIN fixes the driving table: SQLite must not choose a repeated
        # records-by-start prefix scan when kind/process predicates are present.
        return (_SQL_SELECT+columns+' FROM intervals i CROSS JOIN records r ON r.n=i.n '
                               'WHERE i.lo<=? AND i.hi>=? AND r.start<? AND r.end>?' + where + extra + _RECORD_ORDER,
                               (*values,*params))

    def overlap(self,start,end,pid=None,extra='',params=()):
        return self.db.execute(*self._overlap_query(start,end,pid,extra,params))

    def boundaries(self):
        return _BoundaryBuilder(self).run()

    def _expand_total_phases(self):
        for wrapper in self.db.execute("SELECT r.* FROM selected s CROSS JOIN records r ON r.n=s.n WHERE s.zone_phase=1 AND r.label LIKE '%.total' ORDER BY r.start,r.end DESC,r.n"):
            record=self.record(wrapper)
            children="SELECT r.* FROM records r JOIN selected s USING(n) WHERE r.parent=? AND r.nesting IN ('recorded','inferred')"
            expanded=False
            for child in self.db.execute(children,(wrapper['id'],)):
                payload=self.record(child)
                if all(payload.get(field)==record.get(field) for field in ('domain_identity','domain','global_tid')):
                    self.db.execute('UPDATE selected SET zone_phase=1 WHERE n=?',(child['n'],))
                    expanded=True
            if expanded: self.db.execute('UPDATE selected SET zone_phase=0 WHERE n=?',(wrapper['n'],))

    def _cache_lane_metadata(self):
        if (self._release_scratch_indexes and not self._lane_first_active
            and tuple(self.db.execute('SELECT count(*),sum(retained) FROM windows').fetchone())==(1,1)):
            with self.timed('lane_metadata_cache'):
                for lane,kind,count in self.db.execute('SELECT lane,kind,count(*) FROM selected CROSS JOIN records USING(n) GROUP BY lane,kind ORDER BY lane,kind'):
                    first=self._first_lane_record(lane,kind)
                    if first is None:raise ValueError('missing selected lane metadata')
                    self.db.execute('INSERT INTO lane_first VALUES(?,?,?,?)',(lane,kind,first['n'],count))
                self.db.execute('DROP INDEX nesting_order')
                self._lane_first_active=True

    def select(self, window):
        self.phase='summary'
        start,end,pid = int(window['start_ns']),int(window['end_ns']),window.get('process')
        self.db.execute('DELETE FROM selected')
        self.db.execute('DELETE FROM zones')
        self.db.execute("DELETE FROM records WHERE kind='support_bands'")
        extra=' AND r.pid IS NULL' if window.get('ownership_scope')=='device-wide' else ''
        query,args=self._overlap_query(start,end,pid,extra,columns='r.n,max(?,r.start),min(?,r.end)')
        with self.timed('selection_membership'):
            self.db.execute('INSERT INTO selected(n,start,end) '+query,(start,end,*args))
            if window.get('statistics_scope') == 'retained-context':
                # One hop via an unambiguous recorded launch identity. Do not
                # expand the interval and accidentally select unrelated work.
                self.db.execute("""INSERT OR IGNORE INTO selected(n,start,end)
                    SELECT n,start,end FROM records WHERE kind='gpu_activities'
                    AND (pid=? OR ? IS NULL)
                    AND json_extract(payload,'$.association.state')='matched'
                    AND CAST(json_extract(payload,'$.association.host.start_ns') AS INTEGER)>=?
                    AND CAST(json_extract(payload,'$.association.host.start_ns') AS INTEGER)<?""", (pid,pid,start,end))
            if window.get('context'):
                from .profile_retention import filter_owners
                filter_owners(self, window)
        self._cache_lane_metadata()
        boundary = window.get('boundary_source')
        boundary_exists=self.db.execute('SELECT 1 FROM records r JOIN selected s USING(n) WHERE r.id=?',(boundary,)).fetchone()
        if window.get('statistics_scope') == 'retained-context':
            boundary_exists = False  # Context phases are selected roots, not focal-only children.
        self.db.execute('DELETE FROM child_coverage')
        # Running maxima give exact unions even for overlapping recorded siblings.
        # Every intermediate row stays in SQLite's bounded file-backed workspace.
        with self.timed('child_coverage'):
            self.db.execute("""INSERT INTO child_coverage
                WITH children AS (
                  SELECT r.parent,s.start,s.end,
                         coalesce(r.nesting,'') IN ('unknown','async','ambiguous') AS bad,
                         max(CASE WHEN coalesce(r.nesting,'') NOT IN ('unknown','async','ambiguous') THEN s.end END)
                           OVER(PARTITION BY r.parent ORDER BY s.start,s.end,r.n
                                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS previous
                  FROM selected s CROSS JOIN records r ON r.n=s.n
                  WHERE r.kind='events' AND r.parent IS NOT NULL)
                SELECT parent,sum(CASE WHEN bad THEN 0 ELSE max(0,end-max(start,coalesce(previous,start))) END),max(bad)
                FROM children GROUP BY parent""")
            if window.get('context'):
                # Omitting a known child cannot turn its elapsed time into its
                # parent's self time. Preserve unknown self-time explicitly.
                self.db.execute('''INSERT INTO child_coverage(parent,total,bad)
                    SELECT parent,0,1 FROM ownership_excluded WHERE parent IS NOT NULL GROUP BY parent
                    ON CONFLICT(parent) DO UPDATE SET bad=1''')
        phase="coalesce(r.parent=?,0)" if boundary_exists else "ps.n IS NULL"
        parent_join='' if boundary_exists else (' LEFT JOIN records p ON p.id=r.parent'
            ' LEFT JOIN selected ps ON ps.n=p.n')
        with self.timed('self_times'):
            self.db.execute("""UPDATE selected SET (self,phase,zone_phase)=(
                SELECT CASE WHEN r.uncertain OR coalesce(c.bad,0) OR coalesce(r.nesting,'') IN ('unknown','async','ambiguous')
                            THEN NULL ELSE max(0,selected.end-selected.start-coalesce(c.total,0)) END,
                       coalesce(r.nesting,'') NOT IN ('unknown','async','ambiguous') AND """+phase+""",
                       coalesce(r.nesting,'') NOT IN ('unknown','async','ambiguous') AND """+phase+"""
                FROM records r LEFT JOIN child_coverage c ON c.parent=r.id"""+parent_join+""" WHERE r.n=selected.n)
                WHERE n IN(SELECT s.n FROM selected s CROSS JOIN records r ON r.n=s.n WHERE r.kind='events')""",
                (boundary,boundary) if boundary_exists else ())
        if window.get('statistics_scope') == 'retained-context':
            from .profile_retention import context_phases
            context_phases(self, window)
        self._expand_total_phases()
        # SQLite 3.37 can preserve json_array's JSON subtype across this CTE.
        # Force text for the lookup identity instead of embedding an array.
        counts=dict(self.db.execute('SELECT kind,sum(count) FROM lane_first GROUP BY kind' if self._lane_first_active
            else 'SELECT kind,count(*) FROM selected CROSS JOIN records USING(n) GROUP BY kind'))
        with self.timed('zone_totals'):
            self._zone_totals(end-start,counts.get('events',0))
        return counts


    def _event_sql(self):
        if self._compact_events_active and not self._custom_events:
            fields={key:'CASE WHEN em.n IS NULL THEN profile_missing_event_metadata() ELSE em.'+key+' END'
                for key in ('domain','global_tid','thread_name','event_type','end_global_tid','source_table')}
            fields.update(source_id='substr(r.id,6)',range_id="json_extract(r.payload,'$.range_id')")
            return fields," LEFT JOIN event_metadata em ON em.n=json_extract(r.payload,'$._scratch_event')"
        metadata='r.payload'
        join=''
        source="json_extract(r.payload,'$.source_id')"
        if self._compact_events_active:
            marker="json_extract(r.payload,'$._scratch_event')"
            join=' LEFT JOIN event_metadata em ON em.n='+marker
            metadata=("coalesce(em.payload,CASE WHEN "+marker+" IS NULL THEN r.payload "
                      "ELSE profile_missing_event_metadata() END)")
            source="CASE WHEN "+marker+" IS NULL THEN "+source+" ELSE substr(r.id,6) END"
        fields={key:"json_extract("+metadata+",'$."+key+"')" for key in
                ('domain','global_tid','thread_name','event_type','end_global_tid','source_table')}
        fields.update(source_id=source,range_id="json_extract(r.payload,'$.range_id')")
        return fields,join

    def _zone_totals(self,duration,event_count):
        event,metadata_join=self._event_sql()
        query=f"            WITH values_by_event AS (\n              SELECT r.label,{event['domain']} AS domain,r.domain AS domain_identity,\n                     {event['global_tid']} AS global_tid,\n                     {event['end_global_tid']} AS end_global_tid,\n                     {event['event_type']} AS event_type,r.nesting,\n                     s.end-s.start AS inclusive,s.self AS own,\n                     s.start!=r.start OR s.end!=r.end AS clipped,s.zone_phase AS phase\n              FROM selected s CROSS JOIN records r ON r.n=s.n{metadata_join} WHERE r.kind='events'),\n            keyed AS (\n              SELECT *,json_array(label,domain,domain_identity,global_tid,end_global_tid,event_type,nesting) AS key\n              FROM values_by_event)\n"
        payload="""json_object('key',key || '', 'label',label,'domain',domain,'domain_identity',domain_identity,
                     'global_tid',global_tid,'end_global_tid',end_global_tid,'event_type',event_type,'nesting',nesting)"""
        maximum=(1<<63)-1
        base=maximum//event_count if event_count else 0
        # Each clipped inclusive/self value is in [0,duration]. Split into two
        # integer limbs whose SUMs provably fit signed SQLite integers; combine
        # in Python once per zone, preserving arbitrarily large final totals.
        safe=(0<duration<=maximum and base>0 and event_count*(duration//base)<=maximum)
        if not safe or os.environ.get('OVPERF_PROFILE_BULK_SUMMARY','0')!='1':
            self.db.execute('INSERT INTO zones '+query+'SELECT key,'+payload+""",
                exact_sum(inclusive),exact_sum(own),count(*),sum(clipped),max(phase)
                FROM keyed GROUP BY key""")
            return
        rows=self.db.execute(query+'SELECT key,'+payload+f',\n            sum(inclusive%{base}),sum(inclusive/{base}),\n            sum(own%{base}),sum(own/{base}),count(*),sum(clipped),max(phase),count(own)=count(*)\n            FROM keyed GROUP BY key')
        pending=[]
        for key,value,low,high,own_low,own_high,count,clipped,phase,known in rows:
            pending.append((key,value,str(low+base*high),
                str(own_low+base*own_high) if known else None,count,clipped,phase))
            if len(pending)>=256:
                self.db.executemany('INSERT INTO zones VALUES(?,?,?,?,?,?,?)',pending);pending=[]
        if pending: self.db.executemany('INSERT INTO zones VALUES(?,?,?,?,?,?,?)',pending)

    def _detail_cursor(self, kind, lane=None):
        sql = ('SELECT r.n,r.kind,r.payload,r.id,r.label,r.start,r.end,r.lane,r.domain,r.nesting,r.parent,r.depth,'
               's.start AS cs,s.end AS ce,s.self FROM records r CROSS JOIN selected s ON s.n=r.n WHERE kind=?')
        args = [kind]
        if lane is not None:
            sql += ' AND lane=?'
            args.append(lane)
        return self.db.execute(sql+_RECORD_ORDER,args)

    def _prepared_event_query(self, lane):
        event,metadata_join=self._event_sql()
        fields={
            'clipped':"json(CASE WHEN s.start!=r.start OR s.end!=r.end THEN 'true' ELSE 'false' END)",
            'depth':'r.depth','domain':event['domain'],
            'domain_identity':'r.domain','end_global_tid':event['end_global_tid'],
            'end_ns':'CAST(s.end AS TEXT)','event_type':event['event_type'],
            'global_tid':event['global_tid'],'id':'r.id',
            'inclusive_ns':'CAST(s.end-s.start AS TEXT)','label':'r.label','lane_id':'r.lane',
            'nesting':'r.nesting','original_end_ns':'CAST(r.end AS TEXT)',
            'original_start_ns':'CAST(r.start AS TEXT)','parent_id':'r.parent',
            'range_id':event['range_id'],'self_ns':'CAST(s.self AS TEXT)',
            'source_id':event['source_id'],
            'source_table':event['source_table'],'start_ns':'CAST(s.start AS TEXT)',
            'thread_name':event['thread_name']}
        # SQLite already holds UTF-8 JSON; keep it as bytes instead of decoding
        # to a Python string and encoding the same column array again.
        columns_sql='CAST('+_sql_json_array(fields)+' AS BLOB)'
        names=tuple(sorted(fields))
        # Nonnegative selected integer bounds prove subtraction stays in the
        # signed SQLite range. Unusual/negative scopes keep the reference path.
        safe="s.start>=0 AND typeof(s.start)='integer' AND typeof(s.end)='integer' AND (s.self IS NULL OR typeof(s.self)='integer')"
        predicate="r.kind='events'";args=[]
        if lane is not None:predicate+=' AND r.lane=?';args.append(lane)
        query=(f"SELECT r.n,r.id,{event['source_id']} AS source_id,s.start,s.end,CASE WHEN "+safe+' THEN '+columns_sql+' END AS columns '
            'FROM records r CROSS JOIN selected s ON s.n=r.n'+metadata_join+' WHERE '+predicate+
            _RECORD_ORDER)
        return query,args,names

    def _unprepared_event(self, n):
        original=self.db.execute('SELECT r.*,s.start AS cs,s.end AS ce,s.self '
            'FROM records r JOIN selected s ON s.n=r.n WHERE r.n=?',(n,)).fetchone()
        record=self.detail_record(original)
        # The native shortcut still uses the original compact page
        # callback when an unusual interval needs full preparation.
        return (_SerializedRow({**record,'_scratch_n':n},safe_json(record))
            if self._compact_catalog else record)

    def _event_column(self, row, batched):
        n,identity,source_id,start,end,columns=row
        facts={'id':identity,'source_id':source_id,'start_ns':start,'end_ns':end,
            **({'_scratch_n':n} if self._compact_catalog else {})}
        column=_escape_json_bytes(columns)
        row_width=len(column)+1024+4*(len(identity)+len(source_id or '')) if batched else 0
        return facts,column,row_width

    def _prepared_events(self,lane):
        query,args,names=self._prepared_event_query(lane)
        batched=os.environ.get('OVPERF_PROFILE_NATIVE_BATCHES')=='1'
        cursor=self.db.execute(query,args)
        cursor.row_factory=None
        entries=[]
        width=0
        for row in cursor:
            n, _, _, _, _, columns = row
            if columns is None:
                if entries:
                    yield _ColumnBatch(names,entries)
                    entries=[];width=0
                yield self._unprepared_event(n)
                continue
            facts,column,row_width=self._event_column(row,batched)
            if not batched:
                yield _ColumnRow(facts,None,names,column)
                continue
            # Stream one source row at a time. Conservative storage accounting
            # also bounds oversized labels before the page-size proof is applied.
            if entries and width+row_width>PAGE_BYTES-2048:
                yield _ColumnBatch(names,entries)
                entries=[];width=0
            entries.append((facts,column));width+=row_width
            if len(entries)==PAGE_ROWS or width>=PAGE_BYTES-2048:
                yield _ColumnBatch(names,entries)
                entries=[];width=0
        if entries: yield _ColumnBatch(names,entries)

    def detail_rows(self, kind, lane=None, *, prepare=False):
        if prepare and kind=='events' and self._sql_event_emission and not self._context_detail:
            yield from self._prepared_events(lane)
            return
        for row in self._detail_cursor(kind,lane):
            prepared=self._prepared_sample(row) if prepare and kind=='samples' else self.detail_record(row)
            if prepare and self._compact_catalog:
                prepared=_catalog_record(prepared,row['n'])
            yield prepared

    def _context_event_detail(self, record, row):
        record.update(start_ns=str(row['start']), end_ns=str(row['end']),
                      inclusive_ns=str(row['end']-row['start']), clipped=False,
                      outside_context=row['start']!=row['cs'] or row['end']!=row['ce'])
        if record['outside_context']: record['self_ns']=None
        if row['parent'] and not self.db.execute('SELECT 1 FROM records r JOIN selected s USING(n) WHERE r.id=?', (row['parent'],)).fetchone():
            record.update(original_parent_id=row['parent'], parent_id=None,
                          parent_unavailable='excluded from retained ownership/context')

    def detail_record(self, row):
        record=self.record(row)
        if row['kind']=='events':
            record.update(start_ns=str(row['cs']),end_ns=str(row['ce']),inclusive_ns=str(row['ce']-row['cs']),
                          self_ns=str(row['self']) if row['self'] is not None else None,
                          clipped=row['start']!=row['cs'] or row['end']!=row['ce'],
                          parent_id=row['parent'],depth=row['depth'],nesting=row['nesting'])
            if self._context_detail:
                self._context_event_detail(record,row)
        if self._context_detail and row['kind'] in ('events','gpu_activities','cuda_api'):
            left, right = self._context_bounds
            record['outside_context'] = row['start'] < left or row['end'] > right
        return record

    def _sample_stat_rows(self, kind):
        for row in self.db.execute('SELECT * FROM sample_stats WHERE kind=? ORDER BY id',(kind,)):
            yield {**_json_loads(row['payload']),'inclusive':row['inclusive'],'self':row['self']}

    def summary(self,window,pages):
        from .hot_path import summarize_samples
        self.db.execute('CREATE TABLE IF NOT EXISTS sample_stats(kind TEXT,id TEXT,payload TEXT,inclusive INTEGER,self INTEGER,PRIMARY KEY(kind,id))')
        self.db.execute('DELETE FROM sample_stats')
        total=unknown=0
        # Summary contributions depend on exact frame contents, not individual
        # sample IDs/times. Weight each scratch stack once, ordered by its first
        # sample, to retain first-occurrence labels and metadata on conflicts.
        query="""WITH stacks AS (
            SELECT r.n,
              row_number() OVER(PARTITION BY json_extract(r.payload,'$._scratch_stack'),json_extract(r.payload,'$.frames') ORDER BY r.start,r.end,r.n) AS ordinal,
              count(*) OVER(PARTITION BY json_extract(r.payload,'$._scratch_stack'),json_extract(r.payload,'$.frames')) AS samples
            FROM records r CROSS JOIN selected s ON s.n=r.n
            WHERE r.kind='samples' AND json_extract(r.payload,'$.kind') IS NOT 'periodic-python')
            SELECT r.*,stacks.samples AS multiplicity FROM stacks CROSS JOIN records r ON r.n=stacks.n
            WHERE stacks.ordinal=1 ORDER BY r.start,r.end,r.n"""
        for row in self.db.execute(query):
            record=self.record(row)
            weight=row['multiplicity']
            total+=weight
            one=summarize_samples([record])
            unknown+=weight*one['unknown_leaf_samples']
            for kind in ('functions','modules'):
                for entry in one[kind]:
                    self.db.execute('INSERT INTO sample_stats VALUES(?,?,?,?,?) ON CONFLICT(kind,id) DO UPDATE SET inclusive=inclusive+excluded.inclusive,self=self+excluded.self',
                                    (kind,entry['identity'],encoded(entry),weight*entry['inclusive'],weight*entry['self']))
        result={'kind':'periodic-cpu','eligible_samples':total,'unknown_leaf_samples':unknown}
        for kind in ('functions','modules'):
            result[kind]=pages.directory(kind,self._sample_stat_rows(kind),key=lambda r:r['identity'])
        union=0
        previous=None
        for start,end in self.db.execute('SELECT start,end FROM selected WHERE phase=1 ORDER BY start,end'):
            union+=max(0,end-max(start,previous if previous is not None else start))
            previous=max(previous or end,end)
        duration=int(window['end_ns'])-int(window['start_ns'])
        def phases():
            for row in self.db.execute('SELECT r.id,r.label,s.start,s.end FROM selected s CROSS JOIN records r ON r.n=s.n WHERE phase=1 ORDER BY r.id'):
                yield {'id':row['id'],'label':row['label'],'inclusive_ns':str(row['end']-row['start'])}
        budget={'boundary_ns':str(duration),'recorded_union_ns':str(union),'uncovered_ns':str(max(0,duration-union)),
                'phases':pages.directory('phases',phases())}
        if window.get('statistics_scope') == 'retained-context':
            budget['statistics_scope'] = 'retained-context'
        return result,budget

    def _support_cursor(self,window,lane):
        """Emit exact midpoint support cells; splitting cells never bridges gaps."""
        lower,upper=int(window['start_ns']),int(window['end_ns'])
        query="""WITH neighbors AS (
          SELECT r.n,r.payload,r.id,r.start,r.lane,json_extract(r.payload,'$._scratch_stack') AS stack,
            lag(r.start) OVER(PARTITION BY json_extract(r.payload,'$.kind') ORDER BY r.start,r.id) AS previous,
            lead(r.start) OVER(PARTITION BY json_extract(r.payload,'$.kind') ORDER BY r.start,r.id) AS following
          FROM records r CROSS JOIN selected s ON r.n=s.n WHERE r.kind='samples' AND r.lane=?),
          cells AS (SELECT *,max(?,start-1000000,coalesce(previous+(start-previous)/2,?)) AS left,
                            min(?,start+1000000,coalesce(start+(following-start)/2,?)) AS right FROM neighbors)
          SELECT * FROM cells WHERE left<right ORDER BY left,right,start,id"""
        return self.db.execute(query,(lane,lower,lower,upper,upper))

    def support(self,window,lane,*,prepare=False,compact=False):
        yield from self._support_cells(window,self._support_cursor(window,lane),prepare=prepare,compact=compact)

    def support_cells(self, window, lane):
        for row in self._support_cursor(window, lane):
            sample = self.record(row)
            if sample['frames']:
                yield {'id': sample['id'], 'source_id': sample['source_id'], 'sample_id': sample['id'],
                       'timestamp_ns': sample['timestamp_ns'], 'kind': sample.get('kind', 'periodic-cpu'),
                       'global_tid': sample['global_tid'], 'lane_id': row['lane'],
                       'emission_window_id': window['id'], 'start_ns': str(row['left']),
                       'end_ns': str(row['right']), 'frames': sample['frames']}

    def _support_cells(self, window, rows, *, prepare=False, compact=False):
        return _SupportCells(self, window, rows, prepare=prepare, compact=compact).run()

    def _hot_path_child(self, parent):
        condition='r.parent=?' if parent else 's.phase=1'
        args=(parent,) if parent else ()
        joined='records r CROSS JOIN selected s ON s.n=r.n' if parent else 'selected s CROSS JOIN records r ON r.n=s.n'
        row=self.db.execute("SELECT r.id,s.self,s.end-s.start AS duration FROM "+joined+" "
            "WHERE r.kind='events' AND r.nesting IN ('recorded','inferred') AND "+condition+
            ' ORDER BY s.end-s.start DESC,s.start,r.n LIMIT 1',args).fetchone()
        return row

    def _hot_path_rows(self, window, boundary, parent, residual):
        ordinal=0
        if boundary and residual is None:
            yield {'id':f'unattributed:{parent}','ordinal':ordinal}
            return
        while True:
            row=self._hot_path_child(parent)
            if row is None:
                if not ordinal: yield {'id':f"unattributed:{window['boundary_source']}",'ordinal':ordinal}
                return
            if residual is not None and residual>=row['duration']:
                yield {'id':f"unattributed:{parent or window['boundary_source']}",'ordinal':ordinal}
                return
            yield {'id':row['id'],'ordinal':ordinal}
            ordinal+=1
            parent,residual=row['id'],row['self']

    def hot_path(self,window,pages,budget):
        boundary=self.db.execute('SELECT r.id,s.self FROM selected s CROSS JOIN records r ON r.n=s.n WHERE r.id=?',(window['boundary_source'],)).fetchone()
        parent=boundary['id'] if boundary else None
        residual=boundary['self'] if boundary else int(budget['uncovered_ns'])
        return pages.directory('hot_path',self._hot_path_rows(window,boundary,parent,residual),key=lambda r:f"{r['ordinal']:020d}")

    def overview(self,window,lane):
        start,end=int(window['start_ns']),int(window['end_ns'])
        span=end-start
        count=min(64,span)
        events,samples,coverage,previous=[0]*count,[0]*count,[0]*count,[None]*count
        sources={kind:[0]*count for kind in ('periodic-cpu','periodic-python')}
        # Reuse the density scan; retain bounded exact identities, never decode every payload.
        largest=[]
        bin_starts=[start+span*i//count for i in range(count)]
        bin_ends=[start+span*(i+1)//count for i in range(count)]
        minimum=max(1,span//1024)
        cursor=self.db.execute("SELECT r.n,r.kind,s.start,s.end,CASE WHEN r.kind='samples' THEN json_extract(r.payload,'$.kind') END AS source FROM records r CROSS JOIN selected s ON s.n=r.n WHERE lane=? AND r.kind IN ('samples','events','gpu_activities') ORDER BY s.start,s.end",(lane,))
        cursor.row_factory=None
        for identity,kind,begin,finish,source in cursor:
            if finish <= start or begin >= end: continue
            if kind=='samples':
                index=min(count-1,(begin-start)*count//span)
                samples[index]+=1
                sources[source or 'periodic-cpu'][index]+=1
            elif kind in ('events','gpu_activities'):
                duration=finish-begin
                if kind=='events' and duration>=minimum:
                    candidate=(duration,-identity,identity)
                    _retain_overview_event(largest,candidate)
                _update_overview_bins(begin,finish,start,span,count,(bin_starts,bin_ends,events,coverage,previous))
        prominent=[]
        for _,_,identity in sorted(largest,reverse=True):
            row=self.db.execute('SELECT r.*,s.start AS cs,s.end AS ce,s.self FROM records r JOIN selected s ON s.n=r.n WHERE r.n=?',(identity,)).fetchone()
            prominent.append(self.detail_record(row))
        return {'prominent_events':prominent,'prominent_event_limit':128,
                'prominent_min_duration_ns':str(minimum),
                'start_ns':str(start),'end_ns':str(end),'bin_count':count,'event_counts':events,
                'sample_counts':samples,'sample_counts_by_source':sources,'event_coverage_ns':[str(value) for value in coverage]}

    def window_rows(self, *, context_order=False):
        """Release each read cursor before per-window private index changes."""
        after=None
        keys=('detail_group,' if context_order else '')+'start,end,ordinal,rowid'
        query="SELECT rowid AS window_rowid,coalesce(json_extract(payload,'$.context.group_id'),id) AS detail_group,* FROM windows"
        while True:
            predicate=' WHERE (start,end,ordinal,rowid)>(?,?,?,?)' if after is not None else ''
            order=keys
            if after is not None and context_order:
                predicate=' WHERE detail_group=? AND (start,end,ordinal,rowid)>(?,?,?,?)'
                order='start,end,ordinal,rowid'
            row=self.db.execute(query+predicate+' ORDER BY '+order+' LIMIT 1',after or ()).fetchone()
            if row is None and after is not None and context_order:
                row=self.db.execute(query+' WHERE detail_group>? ORDER BY '+keys+' LIMIT 1',(after[0],)).fetchone()
            if row is None: return
            after=row['start'],row['end'],row['ordinal'],row['window_rowid']
            if context_order: after=(row['detail_group'],*after)
            yield row

    def identities(self,*,batched=False):
        """Emit canonical identities from legacy strings or compact references."""
        if not self._compact_catalog:
            fields={'data_path':'p.path','id':'i.id','kind':'p.kind','page_id':'p.id',
                    'source_id':'coalesce(i.source,i.id)'}
            ordinary=_SQL_AND.join("typeof("+value+")='text'" for value in fields.values())
            query=('SELECT i.id,CASE WHEN '+ordinary+' THEN NULL ELSE '+_sql_json_object(fields)+' END,'+_sql_json_array(fields)+
                ' FROM identity_catalog i JOIN identity_pages p ON p.n=i.page ORDER BY i.id')
            rows=self.db.execute(query)
        else:
            source,_=self._event_sql()
            sources="CASE WHEN r.kind='events' THEN "+source['source_id']+" ELSE json_extract(r.payload,'$.source_id') END"
            fields={'data_path':'p.path','id':'r.id','kind':'p.kind','page_id':'p.id','source_id':sources}
            query=('SELECT r.id,NULL,'+_sql_json_array(fields)+
                ' FROM records r CROSS JOIN record_membership c ON c.n=r.n '
                'CROSS JOIN identity_pages p ON p.n=c.page ORDER BY r.id')
            direct=self.db.execute(query)
            identity="'support:'||:window||':'||r.id||':'||c.depth"
            fields={**fields,'id':identity,'source_id':identity}
            query=(_SQL_SELECT+identity+',NULL,'+_sql_json_array(fields)+
                " FROM records r INDEXED BY support_sample_order CROSS JOIN support_membership c ON c.sample=r.n "
                "CROSS JOIN identity_pages p ON p.n=c.page WHERE r.kind='samples' ORDER BY r.id||':',c.depth")
            support=self.db.execute(query,{'window':self._identity_window})
            rows=heapq.merge(direct,support,key=lambda row:row[0])
        yield from _identity_rows(rows, batched)

    def _first_lane_record(self,lane,kind):
        if self._lane_first_active:
            return self.db.execute('SELECT records.* FROM lane_first f JOIN records ON records.n=f.n WHERE f.lane=? AND f.kind=?',(lane,kind)).fetchone()
        return self.db.execute('SELECT records.* FROM records INDEXED BY nesting_order CROSS JOIN selected USING(n) WHERE lane=? AND kind=? LIMIT 1',(lane,kind)).fetchone()

    def _total_subwindows(self, row, window):
        for child in self.overlap(row['start'],row['end'],row['pid'],
                " AND r.kind='events' AND r.lane=? AND r.domain=? AND r.start>=? AND r.end<=?",
                (window['global_tid'],window['domain_identity'],row['start'],row['end'])):
            label=child['label']
            joint=window['mode']=='joint-control-iteration'
            if (joint and label!=window['label'].removesuffix(_ITERATION_SUFFIX)+_TOTAL_SUFFIX
                or not joint and not (label.lower().startswith(_DELMIA_PREFIX) and label.lower().endswith(_TOTAL_SUFFIX))): continue
            record=self.record(child)
            yield {'id':f"{window['id']}-total-{record['source_id']}",'label':label,
                   'mode':'joint-control-total' if joint else 'delmia-total',
                   'start_ns':str(child['start']),'end_ns':str(child['end']),
                   'domain':record.get('domain'),'domain_identity':record.get('domain_identity'),
                   'boundary_source':record['id'],**({'boundary_rule':'joint-control-marker'} if joint else {})}

    def _window_zones(self):
        for zone in self.db.execute('SELECT * FROM zones ORDER BY key'):
            yield {**_json_loads(zone['payload']),'inclusive_ns':str(zone['inclusive']),
                   'self_ns':str(zone['self']) if zone['self'] is not None else None,
                   'count':zone['count'],'clipped_count':zone['clipped'],'phase':bool(zone['phase'])}

    def _remove_empty_context(self, row, window):
        self.db.execute('DELETE FROM windows WHERE id=?', (window['id'],))
        if row['representative'] and self.db.execute('SELECT 1 FROM windows WHERE group_id=?', (row['group_id'],)).fetchone():
            from .profile_retention import representative
            chosen, _, _, _ = representative(self.db, row['group_id'])
            self.db.execute('UPDATE windows SET representative=1 WHERE id=?', (chosen,))

    def _retention_coverage(self, row, window):
        from .profile_retention import coverage
        return coverage(self.db, row['group_id']) or {
            'state': 'contextual' if window.get('context') else 'not_applicable'}

    def summarized_windows(self, pages):
        for row in self.window_rows():
            self.tick('summary')
            window=_json_loads(row['payload'])
            if self.scope.get('window_retention') == 'median-neighbors-v1':
                window['retention_coverage'] = self._retention_coverage(row, window)
            if window['mode'] in ('delmia-iteration','joint-control-iteration'):
                window['subwindows']=pages.directory('subwindows',self._total_subwindows(row, window))
            with self.timed('selection'): counts=self.select(window)
            if window.get('statistics_scope') == 'retained-context-intersection' and not any(counts.values()):
                # Shared fallback intervals may contain only another recorded
                # owner's work. Remove the empty scope before publishing shards.
                self._remove_empty_context(row, window)
                continue
            window.update(event_count=counts.get('events',0),sample_count=counts.get('samples',0),
                          detail_available=bool(row['retained']),evidence_counts=counts)
            self.db.execute('INSERT INTO group_zones SELECT ?,?,key,?,inclusive,payload,clipped,phase FROM zones',(row['group_id'],window['id'],window['ordinal']))
            window['zone_data']=pages.directory('zones',self._window_zones(),key=lambda z:z['key'])
            window['zone_count']=window['zone_data']['count']
            self.db.execute("INSERT INTO catalog VALUES('windows',?,?)",(window['id'],encoded(window)))
            if self.scope.get('window_retention') != 'median-neighbors-v1':
                yield row,window
        if self.scope.get('window_retention') == 'median-neighbors-v1':
            # Summarize focal occurrences first, then select and emit each context once.
            self.db.execute("CREATE INDEX windows_detail_order ON windows(coalesce(json_extract(payload,'$.context.group_id'),id),start,end,ordinal)")
            for row in self.window_rows(context_order=True):
                yield row,_json_loads(self.db.execute("SELECT payload FROM catalog WHERE kind='windows' AND id=?",(row['id'],)).fetchone()[0])

    def write(self, pages):
        return _ProfileBundleWriter(self, pages).run()


def build_sqlite(sqlite_path, output, **options):
    """Generate in an owned process, preserving callbacks in the caller thread."""
    from .profile_process import run
    from .hot_path import _atomic_directory
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    before_commit=options.pop('before_commit',None)
    callbacks={name:options.pop(name) for name in ('progress','ai_analyzer')
               if options.get(name) is not None}
    if 'ai_analyzer' in callbacks:
        analyzer=callbacks['ai_analyzer']
        callbacks['ai_analyzer']=lambda manifest,windows: (analyzer(manifest,windows),manifest)
    def finish(staged,control):
        def check():
            if before_commit is not None: before_commit()
            control()
        def move(stage):
            stage.rmdir()  # Windows directory renames require an absent destination.
            os.replace(staged,stage)
        _atomic_directory(output,move,before_commit=check,
            max_output_bytes=options.get('max_output_bytes',DEFAULT_MAX_OUTPUT_BYTES),
            max_temp_bytes=options.get('max_temp_bytes',DEFAULT_MAX_TEMP_BYTES))
        return output
    options['_started']=time.monotonic()
    return run(_build_owned,(sqlite_path,),options,temp_dir=output.parent,
        callbacks=callbacks,scratch_argument='_scratch',finish=finish,prefix=f'.{output.name}.sqlite-',
        max_seconds=options.get('max_seconds',DEFAULT_MAX_SECONDS),
        max_memory_bytes=options.get('max_memory_bytes',DEFAULT_MAX_MEMORY_BYTES),
        max_temp_bytes=options.get('max_temp_bytes',DEFAULT_MAX_TEMP_BYTES))


def _build_owned(sqlite_path,*,_scratch,**options):
    if options.get('ai_analyzer') is not None:
        callback=options['ai_analyzer']
        def analyze(manifest,windows):
            result,updated=callback(manifest,windows)
            manifest.clear()
            manifest.update(updated)
            return result
        options['ai_analyzer']=analyze
    return _build_sqlite(sqlite_path,_scratch/'bundle',options=_SQLiteBuildOptions(_scratch=_scratch,**options))


class _SQLiteBundleBuilder(SimpleNamespace):
    """Share existing budgets and output state across private build phases."""

    def _check_time(self):
        now = time.monotonic()
        if now - self.started >= self.max_seconds:
            raise ValueError('processing-time limit exceeded')
        if now - self.started - self.ai_elapsed >= self.max_generation_seconds:
            raise ValueError('non-AI processing-time limit exceeded')

    def _sample_scratch(self):
        from .profile_process import temporary_bytes
        deadline = self.started + min(self.max_seconds, self.max_generation_seconds + self.ai_elapsed)
        started = time.monotonic()
        self.scratch_bytes = (temporary_bytes(self._scratch or self.scratch, os.getpid(),
                                              check=self._check_time, deadline=deadline)
                              + Path(self.sqlite_path).stat().st_size)
        self._check_time()
        self.next_scratch_check = _scratch_check_after(started)

    def _tick(self, phase, force=False):
        self._check_time()
        now = time.monotonic()
        sample_rss = force or now >= self.next_rss_check
        sample_scratch = force or now >= self.next_scratch_check
        if phase == self.last_phase and not sample_rss and not sample_scratch:
            return
        if sample_rss:
            self.next_rss_check = now + _USAGE_SAMPLE_SECONDS
            self.rss_bytes = self._process_tree_rss(os.getpid())
        if sample_scratch:
            self._sample_scratch()
        now = time.monotonic()
        if self.last_phase is not None:
            self.phase_seconds[self.last_phase] = self.phase_seconds.get(self.last_phase, 0) + now - self.last_tick
        self.last_tick = now
        self.last_phase = phase
        rss = self.rss_bytes
        disk = self.scratch_bytes + (self.writer.bytes if self.writer and self._scratch is None else 0)
        usage = {'phase': phase, 'elapsed_seconds': now - self.started, 'phase_seconds': self.phase_seconds.get(phase, 0), 'rss_bytes': rss, 'temp_bytes': disk, 'scope': self.scope, 'operation_seconds': {**self.store.timings, **{name: self.store.timings.get(name, 0) + now - start for name, start in self.store._active_timings.items()}}}
        if self.progress:
            self.progress(usage)
        self._check_time()
        if rss > self.max_memory_bytes:
            raise ValueError('resident-memory limit exceeded')
        if disk > self.max_temp_bytes:
            raise ValueError('temporary-disk limit exceeded')

    def _ai_windows(self, stage, manifest):
        for window in read_directory(stage, manifest['catalog']['windows']):
            if window.get('detail_available'):
                descriptor = window['detail_index']
                index = load_page(stage, {**descriptor, 'id': descriptor['resource_id']})
                samples = index['header']['sample_summary']

                def device_records(directory=index['pages']):
                    for page in read_directory(stage, directory):
                        if page.get('record_kind') == 'gpu_activities':
                            yield from load_page(stage, page)['entries']
                window = {**window, 'ai_context': window.get('context'), 'ai_samples': {**samples, 'functions': read_directory(stage, samples['functions'])}, 'ai_gpu': device_records()}
            yield (window, read_directory(stage, window['zone_data']))

    def _unlink_scratch(self):
        # Windows handle inspection can briefly retain a duplicate after close.
        retry_until = time.monotonic() + 1
        while True:
            self._check_time()
            try:
                (self.scratch / 'analysis.sqlite').unlink()
                return
            except PermissionError as exc:
                if getattr(exc, 'winerror', None) != 32:
                    raise
                self._tick('scratch_release', True)
                remaining = retry_until - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(.01, remaining))

    def _assemble(self, stage):
        self.stage_path = stage
        pages = Pages(stage, self.max_output_bytes, self._tick)
        self.writer = pages
        manifest = self.store.write(pages)
        with self.store.timed('scratch_release'):
            self.store.db.set_progress_handler(None, 0)
            self.store.db.commit()
            _close_scratch(self.store.db)
            self.store_closed = True
            self._unlink_scratch()
        manifest['viewer'] = {'detail_cache_mib': int(self.viewer_cache_mib)}
        manifest['analysis_request'] = self.analysis_request or {'scope': self.scope, 'bundle_version': 3, **({'window_retention': self.window_retention, 'representation_policy': self.POLICY, 'generator_version': VERSION, 'representation_capabilities': ['representative-context-v1', *self.CAPABILITIES]} if self.scope.get('representation_policy') == self.POLICY else {})}
        if self.ai_analyzer is not None:

            ai_started = time.monotonic()
            manifest['ai_analysis'] = self.ai_analyzer(manifest, self._ai_windows(stage,manifest))
            self.ai_elapsed += time.monotonic() - ai_started
        assets = resources.files('ovperf').joinpath('static').joinpath('pages')
        text = {}
        for name in ('hot-path.html', 'hot-path.css', 'hot-path.js'):
            text[name] = assets.joinpath(name).read_text(encoding='utf-8')
            pages.write('index.html' if name.endswith('.html') else name, text[name].encode())
        manifest_bytes = (encoded(manifest) + '\n').encode()
        pages.write('manifest.json', manifest_bytes)
        pages.write('manifest.js', ('globalThis.OVPERF_HOT_PATH_MANIFEST=' + self.old._safe_json(manifest) + ';\n' + 'globalThis.OVPERF_HOT_PATH_EXPORT_ASSETS=' + self.old._safe_json({'css': text['hot-path.css'], 'js': text['hot-path.js']}) + ';\n').encode())
        complete = {'schema': SCHEMA, 'generator_version': VERSION, 'source': {'sha256': self.source.get('sha256')}, 'analysis_request': manifest['analysis_request'], 'manifest_sha256': sha(manifest_bytes), 'resources': [*pages.integrity, 'complete.json'], 'resource_integrity': pages.integrity}
        complete_bytes = (encoded(complete) + '\n').encode()
        pages.write('complete.json', complete_bytes)
        from .profile_validation_v3 import _validate_bundle as validate_generated
        validation_error = [None]

        def validation_tick():
            try:
                self._tick('validation')
            except ValueError as exc:
                validation_error[0] = exc
                raise
        valid = validate_generated(stage, manifest, progress=validation_tick, temp_dir=self.scratch)
        if validation_error[0] is not None:
            raise validation_error[0]
        if not valid:
            raise ValueError('generated v3 bundle failed completion validation')
        registration = self.old._local_registration(self.source, manifest_bytes, complete_bytes)
        if registration is not None:
            pages.write('local-registration.json', (encoded(registration) + '\n').encode())
        self._tick('output', True)

    def _verify_commit(self):
        if self.before_commit is not None:
            self.before_commit()
        self._tick('output', True)

    def _validate_limits(self):
        self.validate_window_retention(self.window_retention)
        self.viewer_cache_mib = os.environ.get('OVPERF_PROFILE_VIEWER_CACHE_MIB', '256').strip()
        if self.viewer_cache_mib not in {'64', '128', '256', '512', '1024'}:
            raise ValueError('OVPERF_PROFILE_VIEWER_CACHE_MIB must be 64, 128, 256, 512 or 1024')
        for self.limit in (self.max_events, self.max_samples, self.max_windows):
            if self.limit is not None and (isinstance(self.limit, bool) or not isinstance(self.limit, int) or self.limit <= 0):
                raise ValueError('explicit count limits must be positive')
        if min(self.max_seconds, self.max_memory_bytes, self.max_output_bytes, self.max_temp_bytes) <= 0:
            raise ValueError('resource limits must be positive')
        self.old._validate_boundary_selector(self.start_ns, self.end_ns, self.boundary_domain, self.boundary_range)
        if self.start_ns is not None and self.end_ns is not None and (self.start_ns >= self.end_ns):
            raise ValueError('start must be less than end')

    def _representation_scope(self):
        self.scope = {'process': self.process, 'start_ns': self.start_ns, 'end_ns': self.end_ns, 'boundary_domain': self.boundary_domain, 'boundary_range': self.boundary_range, 'max_events': self.max_events, 'max_samples': self.max_samples, 'max_windows': self.max_windows}
        if self.window_retention != 'legacy':
            self.scope['window_retention'] = self.window_retention
        from .profile_compact import POLICY, CAPABILITIES
        self.POLICY = POLICY
        self.CAPABILITIES = CAPABILITIES
        if self.analysis_request is not None:
            self.representation = (self.analysis_request or {}).get('representation_policy', 'legacy')
        else:
            self.representation = self.POLICY if self.window_retention != 'legacy' else 'legacy'
        if self.representation not in ('legacy', self.POLICY) or (self.representation == self.POLICY and self.window_retention == 'legacy'):
            raise ValueError('invalid representation policy')
        if self.representation == self.POLICY:
            if self.analysis_request is not None and (self.analysis_request.get('generator_version') != VERSION or self.analysis_request.get('representation_capabilities') != ['representative-context-v1', *self.CAPABILITIES]):
                raise ValueError('frozen representation/generator identity mismatch')
            self.scope['representation_policy'] = self.POLICY

    def _ingest_source(self):
        self.journal = os.environ.get('OVPERF_PROFILE_SCRATCH_JOURNAL', 'delete')
        if self.journal not in ('delete', 'off'):
            raise ValueError('scratch journal must be delete or off')
        if self.journal == 'off':
            self.store.db.execute('PRAGMA journal_mode=OFF')
        self._tick('extraction', True)
        self.store.ingest(self.sqlite_path)
        if self.source_attribution is not None:
            self.store.metadata['source_modules'] = self.source_attribution.source_modules
            self.store.metadata['diagnostics'].extend(self.source_attribution.diagnostics)
        if self.augment:
            self.store._sql_event_emission = False
            self.augment(self.store, self.sqlite_path)
        else:
            from .hot_path_gpu import ingest_gpu
            self.ingest_gpu = ingest_gpu
            with self.store.timed('gpu_extraction'):
                self.ingest_gpu(self.store, self.sqlite_path)
        self.store.metadata['capabilities']['recorded']['gpu_activities'] = self.store.db.execute("SELECT count(*) FROM records WHERE kind='gpu_activities'").fetchone()[0]

    def run(self):
        """Generate v3 from an existing supported export; hosted-reader checks are the caller's."""
        from . import hot_path as old
        self.old = old
        from .profile_common import _process_tree_rss, validate_window_retention
        self._process_tree_rss = _process_tree_rss
        self.validate_window_retention = validate_window_retention
        self._validate_limits()
        self._representation_scope()
        self.output = Path(self.output)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.started = self._started if self._started is not None else time.monotonic()
        self.ai_elapsed = 0
        if self.max_generation_seconds is None:
            self.max_generation_seconds = self.max_seconds
        with tempfile.TemporaryDirectory(prefix='.hot-path-v3-', dir=self._scratch or self.output.parent) as self.temp:
            self.scratch = Path(self.temp)
            self.next_rss_check = self.next_scratch_check = -float('inf')
            self.last_phase = None
            self.stage_path = None
            self.store_closed = False
            self.writer = None
            self.phase_seconds = {}
            self.last_tick = self.started
            self.store = Store(self.scratch / 'analysis.sqlite', self.source, self.scope, self._tick, self.source_attribution)
            self.store._release_scratch_indexes = self.augment is None and os.environ.get('OVPERF_PROFILE_RELEASE_SCRATCH_INDEXES') == '1'
            self.store._compact_catalog = self.augment is None and os.environ.get('OVPERF_PROFILE_COMPACT_CATALOG') == '1'
            self.store._compact_event_storage = self.augment is None and os.environ.get('OVPERF_PROFILE_COMPACT_EVENTS') == '1'
            try:
                self._ingest_source()
                self.store.index()
                self.store.boundaries()
                self.old._atomic_directory(self.output, self._assemble, max_output_bytes=self.max_output_bytes, max_temp_bytes=self.max_temp_bytes, before_commit=self._verify_commit)
            except sqlite3.Error as exc:
                if self.store.sql_error is not None:
                    _, error, traceback = self.store.sql_error
                    self.store.sql_error = None
                    raise error.with_traceback(traceback) from exc
                raise ValueError(f'SQLite processing failed during {self.store.phase}: {exc}') from exc
            finally:
                if self.writer is not None:
                    self.writer.close()
                if not self.store_closed:
                    _close_scratch(self.store.db)
        return self.output


@dataclass(frozen=True, kw_only=True)
class _SQLiteBuildOptions:
    """Configuration shared by direct and owned SQLite generation."""

    source: dict[str, Any]
    process: str | int | None = None
    start_ns: int | None = None
    end_ns: int | None = None
    boundary_domain: str | None = None
    boundary_range: str | None = None
    max_events: int | None = None
    max_samples: int | None = None
    max_windows: int | None = None
    max_seconds: float = DEFAULT_MAX_SECONDS
    max_memory_bytes: int = DEFAULT_MAX_MEMORY_BYTES
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES
    max_temp_bytes: int = DEFAULT_MAX_TEMP_BYTES
    analysis_request: dict[str, Any] | None = None
    progress: Callable | None = None
    augment: Callable | None = None
    source_attribution: Any = None
    before_commit: Callable | None = None
    ai_analyzer: Callable | None = None
    max_generation_seconds: float | None = None
    window_retention: str = 'legacy'
    _scratch: Path | None = None
    _started: float | None = None


def _build_sqlite(sqlite_path, output, *, options: _SQLiteBuildOptions):
    """Generate v3 from an existing supported export; hosted-reader checks are the caller's."""
    return _SQLiteBundleBuilder(sqlite_path=sqlite_path, output=output, **vars(options)).run()


def validate_bundle(root,manifest,**options):
    from .profile_validation_v3 import validate_bundle as validate
    return validate(root,manifest,**options)
