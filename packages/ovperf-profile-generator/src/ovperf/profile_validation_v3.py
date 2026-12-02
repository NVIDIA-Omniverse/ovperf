# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inert v3 catalog validation; independent of the dashboard installation."""
from __future__ import annotations
from contextlib import closing
from collections import deque
import base64
import binascii
import hashlib
import zlib
import json
import math
import sqlite3
import sys
import tempfile
import time
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from itertools import islice
from functools import lru_cache
from .profile_parallel import ordered_map
from pathlib import Path
from .profile_common import _json_loads, _safe_json_bytes, _fast_json_writer, _escape_json_bytes
from .profile_common import valid_collector_coverage

SCHEMA='ovperf-hot-path-v3'
CAPABILITIES={'paged-catalog-v1','indexed-records-v3','gpu-activities-v1','gpu-metrics-v1','gpu-memory-v1','columnar-entries-v1','gzip-json-v1','python-samples-v1','collector-metrics-v1','cuda-api-spans-v1','representative-context-v1'}
from . import profile_compact as compact

_UNORDERED_DIRECTORY_KEY = 'unordered or duplicate directory key'
_COMPLETE_NAME = 'complete.json'
_WINDOW_PAYLOAD_SQL = 'SELECT payload FROM windows WHERE id=?'

CAPABILITIES.update(compact.CAPABILITIES)


def valid_collector_record(record, series):
    return (isinstance(series, dict) and isinstance(series.get('id'), str)
            and series.get('id') == record.get('series_id')
            and isinstance(record.get('lane_id'), str) and bool(record['lane_id'])
            and isinstance(record.get('timestamp_ns'), str)
            and type(record.get('value')) in (int, float) and math.isfinite(record['value'])
            and all(record.get(key) == value for key, value in series.items() if key != 'id'))


def _safe_json(value):
    return _safe_json_bytes(value).decode('utf-8')


def _page_size(payload):
    return len(b'globalThis.OVPERF_HOT_PATH_V3();\n')+len(_safe_json_bytes(payload))


@lru_cache(maxsize=1)
def _scalar_column_decoder():
    import msgspec
    return msgspec.json.Decoder(list[list[str | int | bool | None]]).decode


@lru_cache(maxsize=1)
def _typed_column_reader():
    import msgspec
    class ScalarColumnPage(msgspec.Struct,forbid_unknown_fields=True):
        id: str
        schema: str
        kind: str
        fields: list[str]
        entries: list[list[str | int | bool | None]]
    return msgspec.json.Decoder(ScalarColumnPage).decode,msgspec.structs.asdict



@lru_cache(maxsize=1)
def _support_fact_reader():
    import msgspec
    # Only compressed, standard support pages use this private projection.
    # Raw fields still undergo JSON syntax and whole-body UTF-8 validation;
    # they are not consumed by the existing support evidence checks.
    row=msgspec.defstruct('SupportFacts',[
        ('id',str),('source_id',str),('global_tid',str | None),
        ('lane_id',str),('kind',str),('start_ns',str),('end_ns',str),
        ('depth',int),('prefix',msgspec.Raw),('prefix_complete',bool),
        ('frame',msgspec.Raw),('sample_ids',msgspec.Raw)],forbid_unknown_fields=True)
    page=msgspec.defstruct('SupportFactPage',[
        ('id',str),('schema',str),('kind',str),('entries',list[row])],forbid_unknown_fields=True)
    return msgspec.json.Decoder(page).decode


def _support_facts(raw):
    raw.decode('utf-8')  # Also check strings skipped inside opaque nested fields.
    page=_support_fact_reader()(raw)
    if page.schema!='ovperf-hot-path-page-v3' or page.kind!='support_bands':
        raise ValueError('unexpected support page schema or kind')
    return {'id':page.id,'schema':page.schema,'kind':page.kind,
        'entries':[{'id':row.id,'source_id':row.source_id,'lane_id':row.lane_id,
                    'start_ns':row.start_ns,'end_ns':row.end_ns} for row in page.entries]}

def _read_page_payload(raw,*,project_support=False):
    # Prove ordinary scalar columns during the initial parse instead of
    # parsing their re-encoded arrays a second time. Unknown metadata, floats,
    # nested values and unsupported encodings retain the general reader.
    if os.environ.get('OVPERF_PROFILE_FAST_JSON')=='1':
        if project_support:
            try:return _support_facts(raw),False
            except (ValueError,TypeError,RecursionError):pass
        try:
            decode,to_dict=_typed_column_reader()
            return to_dict(decode(raw)),True
        except (ValueError,TypeError,RecursionError):
            pass
    return _json_loads(raw,utf8_only=True),False


def _columnar_page_size(payload,*,scalar_columns_proven=False):
    # Parsed column arrays contain ordinary JSON values. Prove the common
    # scalar-only case in C; strict decoding rejects floats (including 1.0 and
    # negative zero), nested values and out-of-range integers. Those cases
    # retain the canonical reference encoder and its exact spelling.
    if os.environ.get('OVPERF_PROFILE_FAST_JSON')=='1':
        try:
            raw=_fast_json_writer()(payload['entries'],order='sorted')
            # msgspec encodes nonfinite floats as null. Exact equality with
            # the original parsed arrays also rejects that lossy case.
            if not scalar_columns_proven and _scalar_column_decoder()(raw)!=payload['entries']:
                return _page_size(payload)
            return _page_size({**payload,'entries':[]})-2+len(_escape_json_bytes(raw))
        except (ValueError,TypeError,RecursionError):
            pass
    return _page_size(payload)


def decode_page(payload,descriptor,*,required_capabilities=None,compact_identities=False):
    """Losslessly expand one bounded page, accepting legacy object rows.

    The gzip envelope contains UTF-8 JSON, never executable source. Bound its
    expansion before parsing; then apply the existing columnar/object checks.
    """
    return _decode_page(payload,descriptor,required_capabilities=required_capabilities,
                        compact_identities=compact_identities)


def _inflate_page(payload,descriptor,required_capabilities,project_support):
    size=payload.get('uncompressed_size_bytes')
    decoded_size=descriptor.get('decoded_size_bytes')
    data=payload.get('data')
    if (payload.get('encoding')!='gzip-json-v1'
        or required_capabilities is not None and 'gzip-json-v1' not in required_capabilities
        or set(payload)!={'id','encoding','uncompressed_size_bytes','data'}
        or type(size) is not int or not 0<size<=8*1024**2
        or type(decoded_size) is not int or not size<decoded_size<=8*1024**2
        or not isinstance(data,str) or len(data)>8*1024**2):
        raise ValueError('invalid compressed page or decoded size')
    try:
        compressed=base64.b64decode(data,validate=True)
        if base64.b64encode(compressed).decode('ascii')!=data:
            raise ValueError('invalid compressed page base64')
        inflater=zlib.decompressobj(16+zlib.MAX_WBITS)
        raw=inflater.decompress(compressed,size+1)
        if (len(raw)!=size or not inflater.eof or inflater.unused_data or inflater.unconsumed_tail):
            raise ValueError('compressed page expansion size or stream mismatch')
        expanded,scalar_columns_proven=_read_page_payload(raw,project_support=project_support)
    except (binascii.Error,UnicodeError,zlib.error) as exc:
        raise ValueError('invalid compressed page data') from exc
    if (not isinstance(expanded,dict) or expanded.get('id')!=payload['id'] or 'encoding' in expanded):
        raise ValueError('invalid compressed page identity or nested encoding')
    return expanded,scalar_columns_proven,size,decoded_size


def _validate_layout(payload,required_capabilities):
    return compact.validate_page(payload,required_capabilities) if 'layout' in payload else payload


def _decode_page(payload,descriptor,*,required_capabilities=None,compact_identities=False,
                 scalar_columns_proven=False,project_support=False):
    if 'encoding' in payload:
        expanded,scalar_columns_proven,size,decoded_size=_inflate_page(
            payload,descriptor,required_capabilities,project_support)
        if 'fields' not in expanded:
            if size+len(b'globalThis.OVPERF_HOT_PATH_V3();\n')!=decoded_size:
                raise ValueError('decoded page size mismatch')
            return _validate_layout(expanded,required_capabilities)
        payload=expanded
    if 'fields' in payload and required_capabilities is not None and 'columnar-entries-v1' not in required_capabilities:
        raise ValueError('undeclared columnar encoding capability')
    if 'fields' not in payload:
        if 'decoded_size_bytes' in descriptor and descriptor['decoded_size_bytes']!=_page_size(payload):
            raise ValueError('decoded page size mismatch')
        return _validate_layout(payload,required_capabilities)
    return _decode_columnar_page(payload,descriptor,scalar_columns_proven,compact_identities)


def _decode_columnar_page(payload,descriptor,scalar_columns_proven,compact_identities):
    fields=payload['fields'];rows=payload.get('entries');size=descriptor.get('decoded_size_bytes')
    if (payload.get('schema')!='ovperf-hot-path-page-v3' or payload.get('kind') not in ('events','identities')
        or not isinstance(fields,list) or not fields or any(not isinstance(field,str) for field in fields)
        or len(fields)!=len(set(fields)) or not isinstance(rows,list) or len(rows)>2048
        or any(not isinstance(row,list) or len(row)!=len(fields) for row in rows)
        or type(size) is not int or not 0<size<=8*1024**2):
        raise ValueError('invalid columnar fields, rows or decoded size')
    expanded={key:value for key,value in payload.items() if key!='fields'}
    # Object and array delimiters/commas have equal widths. Compute repeated
    # field-name cost before allocating objects, including safe JSONP escapes.
    estimated=_columnar_page_size(expanded,scalar_columns_proven=scalar_columns_proven)+len(rows)*sum(len(_safe_json_bytes(field))+1 for field in fields)
    if estimated!=size or estimated>8*1024**2:
        raise ValueError('expanded page size mismatch or limit exceeded')
    if (compact_identities and payload.get('kind')=='identities'
        and not {'start_ns','end_ns'}&set(fields)):
        positions=[fields.index(key) if key in fields else None for key in
                   ('id','source_id','kind','page_id','data_path')]
        expanded['entries']=[tuple(row[position] if position is not None else None
                                   for position in positions) for row in rows]
    else:
        expanded['entries']=[dict(zip(fields,row)) for row in rows]
    return expanded


def _validate_identities(db, identities, total, *, compact=False,batches=False):
    """Merge sorted catalog identities with the unique indexed evidence stream.

    Directories already require strictly increasing IDs. Comparing all fields
    one-to-one rejects duplicates, omissions and mismatches without random
    lookups, record updates or a second capture-sized identity index.
    """
    expected=db.execute('SELECT r.id,coalesce(r.source,r.id),r.kind,p.id,p.path FROM records r '
        'JOIN record_pages p ON p.n=r.page ORDER BY r.id')
    identities=iter(identities)
    count=0
    while True:
        batch=next(identities,None) if batches else list(islice(identities,2048))
        if not batch: break
        if not compact:
            batch=[identity if isinstance(identity,tuple) else
                   (identity.get('id'),identity.get('source_id'),identity.get('kind'),
                    identity.get('page_id'),identity.get('data_path')) for identity in batch]
        # Evidence IDs/sources/kinds and registered page IDs/paths are strings.
        # Exact tuple equality against SQLite also rejects non-string JSON
        # values; compare a bounded batch in C rather than a Python row loop.
        if batch!=expected.fetchmany(len(batch)): return False
        count+=len(batch)
    return count==total and expected.fetchone() is None


def _index_records(db):
    """Enforce source uniqueness without indexing the shared ID twice."""
    db.execute('CREATE UNIQUE INDEX record_identity ON records(id)')
    db.execute('CREATE UNIQUE INDEX record_source_kind ON records(source,kind) WHERE source IS NOT NULL')
    # Shared source=id rows are already unique by ID. Explicit aliases must
    # also reject collisions with those rows, including cross-representation
    # duplicates. Different record kinds remain distinct as before.
    # An alias outside the complete indexed ID range cannot collide. Bounds
    # use the same SQLite BINARY ordering as the identity and source indexes.
    return db.execute("SELECT 1 FROM records r INDEXED BY record_source_kind "
        "CROSS JOIN records p ON p.id=r.source WHERE r.source IS NOT NULL "
        "AND r.source>=(SELECT min(id) FROM records) AND r.source<=(SELECT max(id) FROM records) "
        "AND p.source IS NULL AND p.kind=r.kind LIMIT 1").fetchone() is None



def _read_checked_page(job,*,project_support=False):
    """Read, hash and decode the same bounded bytes in an isolated worker."""
    from .profile_validation_v2 import _bundle_resource
    root,descriptor,required,compact=job
    path=_bundle_resource(Path(root),descriptor['data_path'])
    if path is None: raise ValueError('invalid path')
    started=time.monotonic()
    content=path.read_bytes()
    if len(content)!=descriptor['size_bytes'] or hashlib.sha256(content).hexdigest()!=descriptor['sha256']:
        raise ValueError('resource integrity failure')
    read_seconds=time.monotonic()-started
    started=time.monotonic()
    prefix=b'globalThis.OVPERF_HOT_PATH_V3('
    if not content.startswith(prefix) or not content.endswith(b');\n'): raise ValueError('invalid JSONP envelope')
    result,scalar_columns_proven=_read_page_payload(content[len(prefix):-3])
    if result.get('id')!=descriptor['id']: raise ValueError('wrong page identity')
    decoded=_decode_page(result,descriptor,required_capabilities=required,compact_identities=compact,
                         scalar_columns_proven=scalar_columns_proven,project_support=project_support)
    return decoded,read_seconds,time.monotonic()-started



def _identity_values(row,bounds):
    if isinstance(row,tuple): values=row
    elif isinstance(row,dict):
        values=tuple(row.get(key) for key in ('id','source_id','kind','page_id','data_path'))
        if bounds and 'start_ns' in row and 'end_ns' in row:
            start,end=int(row['start_ns']),int(row['end_ns'])
            if any(not lower<=start<end<=upper for lower,upper in bounds):
                raise ValueError('directory bounds hide a child resource')
    else: raise ValueError('invalid directory row')
    return values


def _check_identity_page(job):
    page_job,bounds=job
    descriptor=page_job[1]
    payload,read_seconds,decode_seconds=_read_checked_page(page_job)
    started=time.monotonic()
    if payload.get('schema')!='ovperf-hot-path-page-v3' or payload.get('kind')!='identities':
        raise ValueError('wrong identity page kind')
    entries=[];previous=None
    for row in payload['entries']:
        values=_identity_values(row,bounds)
        key=values[0]
        if not isinstance(key,str): raise ValueError('invalid directory key')
        if previous is not None and key<=previous: raise ValueError(_UNORDERED_DIRECTORY_KEY)
        previous=key;entries.append(values)
    if (len(entries)!=descriptor['count'] or not entries
        or entries[0][0]!=descriptor.get('first_key') or entries[-1][0]!=descriptor.get('last_key')):
        raise ValueError('identity page count or lookup bounds mismatch')
    return entries,read_seconds,decode_seconds,time.monotonic()-started

def _check_record_source(record,kind,required):
    if kind=='cuda_api':
        if (record.get('measurement')!='host-api-elapsed'
                or record.get('source_table') not in {'CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'}
                or record.get('api_backtrace')!='not-exported'
                or not isinstance(record.get('synchronization'),bool)
                or record.get('lane_id')!=record.get('global_tid')
                or str((int(record['global_tid']) >> 24) << 24)!=record.get('process')):
            raise ValueError('invalid CUDA host API record')
    if kind=='samples' and record.get('kind')=='periodic-python':
        _check_python_sample(record,required)


def _check_python_sample(record,required):
    if 'python-samples-v1' not in required or record.get('source_table')!='NVTX_EVENTS':
        raise ValueError('invalid Python sample source')
    if not record['id'].startswith('python-sample:'): raise ValueError('invalid Python sample identity')
    for frame in record.get('frames',[]):
        if frame.get('language')!='python' or not all(key in frame for key in ('file','line','symbol')):
            raise ValueError('invalid Python frame')

def _check_compact_descriptor(payload,descriptor,kind,required,normalized):
    if kind == 'support_cells' and not normalized: raise ValueError('undeclared support cell layout')
    if compact.LAYOUT in required and (kind=='support_bands' or kind=='samples' and not normalized):
        raise ValueError('incorrect compact evidence representation')
    logical = payload.get('logical_support_count') if kind == 'support_cells' else len(payload['entries'])
    if normalized and (type(descriptor.get('logical_record_count')) is not int or descriptor['logical_record_count'] != logical):
        raise ValueError('logical resource count mismatch')
    if normalized and (any(type(descriptor.get(key)) is not int or descriptor[key]!=payload[key] for key in
            ('frame_count','stack_count','logical_sample_count','logical_support_count'))
            or descriptor.get('first_key')!=payload['entries'][0]['id']
            or descriptor.get('last_key')!=payload['entries'][-1]['id']):
        raise ValueError('compact dictionary or endpoint descriptor mismatch')


def _check_evidence_header(payload,descriptor,kind,required):
    if kind not in {'events','samples','support_bands','support_cells','gpu_activities','gpu_metrics','gpu_memory','collector_metrics','cuda_api'}:
        raise ValueError('invalid record kind')
    capability={'gpu_activities':'gpu-activities-v1','gpu_metrics':'gpu-metrics-v1','gpu_memory':'gpu-memory-v1','collector_metrics':'collector-metrics-v1','cuda_api':'cuda-api-spans-v1'}.get(kind)
    if capability and capability not in required: raise ValueError('undeclared evidence capability')
    if payload.get('schema')!='ovperf-hot-path-page-v3' or payload.get('kind')!=kind:
        raise ValueError('wrong evidence page kind')
    if len(payload['entries'])!=descriptor['record_count']: raise ValueError('record count mismatch')
    normalized = payload.get('layout') == compact.LAYOUT
    _check_compact_descriptor(payload,descriptor,kind,required,normalized)
    return normalized


def _normalized_record_facts(payload,record,stack_facts,frame_values,kind,page_n,offset):
    key = record.get('stack_ref')
    if key is None or key not in stack_facts:
        value = compact.frames(payload,record)
        encoded = _safe_json_bytes(value)
        digest = hashlib.sha256(encoded).hexdigest()
        if frame_values.setdefault(digest,encoded) != encoded: raise ValueError('frame digest collision')
        proof = (value, digest)
        if key is not None: stack_facts[key] = proof
    else: value, _ = stack_facts[key]; proof = stack_facts[key]
    value, digest = proof
    fact=(record['id'],record['lane_id'],record['kind'],int(record['timestamp_ns']),
                  record['global_tid'],len(value),digest,record['source_id'],
                  int(record['start_ns']) if kind == 'support_cells' else None,
                  int(record['end_ns']) if kind == 'support_cells' else None,
                  record.get('emission_window_id'),page_n,offset)
    if kind == 'samples': record = {**record, 'frames': value}
    return record,fact


def _check_record_bounds(record,descriptor,window_start,window_end,required,kind,page_bounds):
    page_start,page_end=page_bounds
    if not isinstance(record['id'],str) or not isinstance(record['source_id'],str): raise ValueError('invalid record identity')
    start=int(record.get('start_ns',record.get('timestamp_ns')))
    end=int(record.get('end_ns',start+1))
    host = record.get('association', {}).get('host', {})
    deferred = ('representative-context-v1' in required and kind == 'gpu_activities'
                and record.get('association', {}).get('state') == 'matched'
                and window_start <= int(host.get('start_ns', window_end)) < window_end)
    if start>=end or (end<=window_start or start>=window_end) and not deferred: raise ValueError('record outside window')
    if not page_start<=start<end<=page_end: raise ValueError('record outside page')
    if record.get('page_id') is not None and record['page_id']!=descriptor['id']: raise ValueError('wrong record page')
    if 'original_start_ns' in record or 'original_end_ns' in record:
        if not int(record['original_start_ns'])<=start<end<=int(record['original_end_ns']): raise ValueError('invalid clipped record')
    if record.get('lane_id')!=descriptor['lane_id']: raise ValueError('wrong record lane')


def _check_evidence_page(job):
    page_job,window_start,window_end,series,page_n=job
    descriptor=page_job[1];required=page_job[2]
    kind=descriptor['record_kind']
    payload,read_seconds,decode_seconds=_read_checked_page(page_job,project_support=(kind=='support_bands'
        and os.environ.get('OVPERF_PROFILE_PROJECT_SUPPORT_VALIDATION')=='1'))
    started=time.monotonic()
    normalized=_check_evidence_header(payload,descriptor,kind,required)
    records=[];seen=set();facts=[];stack_facts={};frame_values={}
    page_bounds=int(descriptor['start_ns']),int(descriptor['end_ns'])
    for offset, record in enumerate(payload['entries']):
        if normalized:
            record,fact=_normalized_record_facts(payload,record,stack_facts,frame_values,kind,page_n,offset)
            facts.append(fact)
        _check_record_source(record,kind,required)
        if kind=='collector_metrics':
            entry=series.get(record.get('series_id'))
            if entry is None or not valid_collector_record(record,entry): raise ValueError('invalid collector record')
            seen.add(record['series_id'])
        _check_record_bounds(record,descriptor,window_start,window_end,required,kind,page_bounds)
        if kind != 'support_cells':
            records.append((record['id'],None if record['source_id']==record['id'] else record['source_id'],kind,page_n,record.get('parent_id')))
    return descriptor,records,seen,read_seconds,decode_seconds,time.monotonic()-started,page_n,facts,frame_values

def _check_support_stream(db,lookup,namespace,lower,upper):
    # Reconcile the complete selected sample population, including empty stacks
    # in neighbor arithmetic, without expanding its depth-sized identity set.
    expected=db.execute('''WITH neighbors AS (
        SELECT *,lag(ts) OVER(PARTITION BY lane,kind ORDER BY ts,id) AS previous,
                 lead(ts) OVER(PARTITION BY lane,kind ORDER BY ts,id) AS following FROM samples),
        intervals AS (SELECT *,max(?,ts-1000000,coalesce(previous+(ts-previous)/2,?)) AS left,
                              min(?,ts+1000000,coalesce(ts+(following-ts)/2,?)) AS right FROM neighbors)
        SELECT id,lane,kind,ts,tid,depth,frames,source,left,right FROM intervals
        WHERE depth>0 AND left<right ORDER BY lane,left,right,ts,id''',(lower,lower,upper,upper))
    actual=db.execute('SELECT id,lane,kind,ts,tid,depth,frames,source,start,end,namespace '
                      'FROM cells ORDER BY lane,page,position')
    count=logical=0
    while True:
        rows=expected.fetchmany(2048)
        if not rows: break
        if actual.fetchmany(len(rows)) != [(*row,namespace) for row in rows]:
            raise ValueError('support cells differ from selected sample cells')
        count+=len(rows)
        logical+=sum(row[5] for row in rows)
    if actual.fetchone() is not None: raise ValueError('extra support cells')
    if (type(lookup.get('cell_count')) is not int or lookup['cell_count']!=count
            or type(lookup.get('logical_band_count')) is not int or lookup['logical_band_count']!=logical):
        raise ValueError('support lookup count mismatch')
    return count


def _support_child_count(db,value,descriptor,page,depth):
    if 'directory_pages' in value:
        payload=page(descriptor)
        if payload.get('schema')!='ovperf-hot-path-directory-v3': raise ValueError('support directory schema')
        n=_support_cell_count(db,payload['directory'],page,depth+1)
    else:
        row=db.execute('SELECT payload,seen FROM cell_pages WHERE id=?',(descriptor['id'],)).fetchone()
        if row!=(json.dumps(descriptor,sort_keys=True),0): raise ValueError('unregistered or repeated support page')
        db.execute('UPDATE cell_pages SET seen=1 WHERE id=?',(descriptor['id'],))
        n=descriptor['record_count']
    return n


def _support_cell_count(db,value,page,depth=0):
    if (depth>16 or value.get('schema')!='ovperf-hot-path-directory-v3'
            or ('pages' in value)==('directory_pages' in value)):
        raise ValueError('invalid support directory')
    children=value.get('pages',value.get('directory_pages'))
    if not isinstance(children,list) or len(children)>128: raise ValueError('support directory fanout')
    total=0
    for descriptor in children:
        n=_support_child_count(db,value,descriptor,page,depth)
        if descriptor['count']!=n: raise ValueError('support page count')
        total+=n
    if type(value.get('count')) is not int or value['count']!=total: raise ValueError('support directory count')
    return total


def _check_support_locators(db,lookup,directory):
    expected=db.execute('SELECT c.id,p.id,c.position,c.depth FROM cells c '
                        'JOIN record_pages p ON c.page=p.n ORDER BY c.id')
    for locator in directory(lookup['locators'],'support-locators'):
        if (locator.get('sample_id')!=locator['id'] or type(locator.get('row')) is not int
                or type(locator.get('depth_count')) is not int
                or (locator['id'],locator.get('page_id'),locator['row'],locator['depth_count'])!=expected.fetchone()):
            raise ValueError('invalid support locator')
    if expected.fetchone() is not None: raise ValueError('missing support locator')


def _check_virtual_support_ids(db,namespace):
    # Virtual IDs are disjoint from ordinary evidence, including explicit aliases.
    prefix='support:'+namespace+':'
    for identity,source in db.execute('SELECT id,source FROM records WHERE substr(id,1,?)=? OR substr(source,1,?)=?',
                                     (len(prefix),prefix,len(prefix),prefix)):
        for candidate in (identity,source):
            if candidate is None or not candidate.startswith(prefix): continue
            try: sample,depth=compact.parse_support_id(candidate,namespace)
            except ValueError: continue
            row=db.execute('SELECT depth FROM cells WHERE id=?',(sample,)).fetchone()
            if row and depth<row[0]: raise ValueError('duplicate virtual support identity')


def _validate_support_lookup(db,index,lower,upper,directory,page):
    lookup=index['support_lookup']
    namespace=lookup['emission_window_id']
    if lookup.get('layout')!=compact.LAYOUT or not isinstance(namespace,str) or not namespace:
        raise ValueError('invalid support lookup')
    count=_check_support_stream(db,lookup,namespace,lower,upper)
    if _support_cell_count(db,lookup['cells'],page)!=count or db.execute('SELECT 1 FROM cell_pages WHERE seen=0').fetchone():
        raise ValueError('support page closure mismatch')
    _check_support_locators(db,lookup,directory)
    _check_virtual_support_ids(db,namespace)




def validate_bundle(root,manifest,*,progress=None,temp_dir=None,timings=None,**limits):
    from .profile_process import run
    valid, measured = run(_validate_owned, (Path(root), manifest), {},
        temp_dir=temp_dir if temp_dir is not None else Path(root).parent,
        check=progress, scratch_argument='temp_dir', **limits)
    if timings is not None:
        timings.update(measured)
    return valid


def _validate_owned(root,manifest,*,temp_dir):
    timings={}
    return _validate_bundle(root,manifest,temp_dir=temp_dir,timings=timings), timings


def _directory_key(kind):
    if kind in ('zone-evolution','hot_path'): return lambda row:f"{row['ordinal']:020d}"
    if kind=='zone-summary': return lambda row:f"{row['rank']:020d}"
    if kind=='zones': return lambda row:row['key']
    if kind in ('functions','modules'): return lambda row:row['identity']
    return lambda row:row['id']


def _directory_row(row,kind,key):
    compact=kind=='identities' and isinstance(row,tuple)
    if not compact and not isinstance(row,dict): raise ValueError('invalid directory row')
    row_key=row[0] if compact else key(row)
    if not isinstance(row_key,str): raise ValueError('invalid directory key')
    value=((row.get('id'),row.get('source_id'),row.get('kind'),row.get('page_id'),row.get('data_path'))
           if kind=='identities' and not compact else row)
    return row_key,value


def _check_directory_time(row,kind,descriptor):
    if 'start_ns' in descriptor or 'end_ns' in descriptor:
        lower,upper=int(descriptor['start_ns']),int(descriptor['end_ns'])
        if lower>=upper: raise ValueError('invalid directory time bounds')
        if not (kind=='identities' and isinstance(row,tuple)) and 'start_ns' in row and 'end_ns' in row and not lower<=int(row['start_ns'])<int(row['end_ns'])<=upper:
            raise ValueError('directory bounds hide a child resource')


def _directory_page(rows,descriptor,kind,key,previous):
    count=0
    first=last=None
    for row in rows:
        row_key,value=_directory_row(row,kind,key)
        if kind!='subwindows' and previous is not None and row_key<=previous:
            raise ValueError(_UNORDERED_DIRECTORY_KEY)
        previous=last=row_key
        if first is None: first=row_key
        _check_directory_time(row,kind,descriptor)
        count+=1
        yield value
    if count!=descriptor['count']: raise ValueError('page count mismatch')
    if not count or first!=descriptor.get('first_key') or last!=descriptor.get('last_key'):
        raise ValueError('directory lookup bounds mismatch')
    return count,previous


def _child_bounds(descriptor,bounds):
    if 'start_ns' not in descriptor and 'end_ns' not in descriptor: return bounds
    lower,upper=int(descriptor['start_ns']),int(descriptor['end_ns'])
    if lower>=upper: raise ValueError('invalid directory time bounds')
    return (*bounds,(lower,upper))


def _identity_page_chunks(descriptor,chunks,previous):
    count=0;first=last=None
    for entries in chunks:
        if previous is not None and entries[0][0]<=previous:
            raise ValueError(_UNORDERED_DIRECTORY_KEY)
        if first is None: first=entries[0][0]
        previous=last=entries[-1][0]
        count+=len(entries)
        yield entries
    if count!=descriptor['count']: raise ValueError('page count mismatch')
    if not count or first!=descriptor.get('first_key') or last!=descriptor.get('last_key'):
        raise ValueError('directory lookup bounds mismatch')
    return count,previous


class _BundlePages:
    def __init__(self,root,integrity,required,progress,executor,workers,timings):
        self.root=root
        self.integrity=integrity
        self.required=required
        self.progress=progress
        self.executor=executor
        self.workers=workers
        self.timings=timings
        self.verified=set()

    def measured(self,name,started):
        if self.timings is not None:
            self.timings[name]=self.timings.get(name,0)+time.monotonic()-started

    def page_job(self,descriptor,compact=False):
        if self.progress: self.progress()
        name=descriptor['data_path']
        if name not in self.integrity or descriptor['size_bytes']>8*1024**2 or any(descriptor[k]!=self.integrity[name][k] for k in ('size_bytes','sha256')):
            raise ValueError('unregistered resource or invalid descriptor')
        return str(self.root),descriptor,self.required,compact

    def loaded(self,descriptor,result):
        payload,read_seconds,decode_seconds=result
        self.verified.add(descriptor['data_path'])
        if self.timings is not None:
            self.timings['page_read_hash']=self.timings.get('page_read_hash',0)+read_seconds
            self.timings['page_decode']=self.timings.get('page_decode',0)+decode_seconds
        return payload

    def page(self,descriptor):
        return self.loaded(descriptor,_read_checked_page(self.page_job(descriptor)))

    def leaf_pages(self,descriptors,kind):
        jobs=(self.page_job(descriptor,kind=='identities') for descriptor in descriptors)
        results=(ordered_map(self.executor,_read_checked_page,jobs,maximum=self.workers,progress=self.progress)
                 if self.executor is not None else map(_read_checked_page,jobs))
        for descriptor,result in zip(descriptors,results):
            yield descriptor,self.loaded(descriptor,result)

    @staticmethod
    def directory_descriptors(value,depth):
        if (depth>16 or value.get('schema')!='ovperf-hot-path-directory-v3'
            or type(value.get('count')) is not int or value['count']<0
            or ('pages' in value)==('directory_pages' in value)): raise ValueError('invalid directory')
        descriptors=value.get('pages',value.get('directory_pages'))
        if not isinstance(descriptors,list) or len(descriptors)>128: raise ValueError('invalid directory fanout')
        return descriptors

    def directory(self,value,kind=None,depth=0,key=None):
        descriptors=self.directory_descriptors(value,depth)
        if key is None: key=_directory_key(kind)
        total=0
        previous=None
        decoded=(self.leaf_pages(descriptors,kind) if 'pages' in value
                 else ((descriptor,self.page(descriptor)) for descriptor in descriptors))
        for descriptor,result in decoded:
            rows=self.directory_rows(result,value,kind,depth,key)
            count,previous=yield from _directory_page(rows,descriptor,kind,key,previous)
            total+=count
        if total!=value['count']: raise ValueError('directory count mismatch')

    def directory_rows(self,result,value,kind,depth,key):
        if 'directory_pages' in value:
            if result.get('schema')!='ovperf-hot-path-directory-v3': raise ValueError('wrong directory page schema')
            return self.directory(result['directory'],kind,depth+1,key)
        if result.get('schema')!='ovperf-hot-path-page-v3' or kind is not None and result.get('kind')!=kind:
            raise ValueError('wrong page kind')
        return result['entries']

    def identity_batches(self,value,depth=0,bounds=()):
        descriptors=self.directory_descriptors(value,depth)
        total=0;previous=None
        children=(self.identity_leaves(descriptors,bounds) if 'pages' in value
                  else self.identity_branches(descriptors,depth,bounds))
        for descriptor,chunks in children:
            count,previous=yield from _identity_page_chunks(descriptor,chunks,previous)
            total+=count
        if total!=value['count']: raise ValueError('directory count mismatch')

    def identity_leaves(self,descriptors,bounds):
        jobs=((self.page_job(descriptor,True),_child_bounds(descriptor,bounds)) for descriptor in descriptors)
        results=(ordered_map(self.executor,_check_identity_page,jobs,maximum=self.workers,progress=self.progress)
                 if self.executor is not None else map(_check_identity_page,jobs))
        for descriptor,(entries,read_seconds,decode_seconds,check_seconds) in zip(descriptors,results):
            self.verified.add(descriptor['data_path'])
            if self.timings is not None:
                for name,seconds in (('page_read_hash',read_seconds),('page_decode',decode_seconds),('identity_checks',check_seconds)):
                    self.timings[name]=self.timings.get(name,0)+seconds
            yield descriptor,iter((entries,))

    def identity_branches(self,descriptors,depth,bounds):
        for descriptor in descriptors:
            payload=self.page(descriptor)
            if payload.get('schema')!='ovperf-hot-path-directory-v3': raise ValueError('wrong directory page schema')
            yield descriptor,self.identity_batches(payload['directory'],depth+1,_child_bounds(descriptor,bounds))


def _group_window_count(db,group,retained_context,directory):
    count=0
    for window in directory(group['windows'],'windows',key=lambda row:f"{row['ordinal']:020d}"):
        if db.execute('SELECT group_id FROM windows WHERE id=?',(window['id'],)).fetchone()!=(group['id'],): return None
        if retained_context and db.execute(_WINDOW_PAYLOAD_SQL,(window['id'],)).fetchone() != (json.dumps(window,sort_keys=True),): return None
        db.execute('INSERT INTO group_members VALUES(?)',(window['id'],))
        count+=1
    if count!=group['window_count']: return None
    return count


def _valid_group_coverage(group,count,directory):
    coverage = group['coverage']
    original = coverage['original_window_count']
    discarded = coverage['discarded_window_count']
    if type(original) is not int or type(discarded) is not int or discarded < 0 or original != count+discarded: return False
    if coverage['state'] == 'selected':
        rows = list(directory(group['windows'],'windows',key=lambda row:f"{row['ordinal']:020d}"))
        if (not 1 <= count <= 3 or coverage['statistics_scope'] != 'retained-occurrences'
            or coverage['boundary_statistics_scope'] != 'original-population'
            or coverage['representative_window_id'] != group['representative_window_id']
            or coverage['retained_window_ids'] != [w['id'] for w in rows]
            or count == 3 and rows[1]['id'] != group['representative_window_id']
            or count == 1 and original != 1
            or rows != sorted(rows,key=lambda w:(int(w['start_ns']),int(w['end_ns']),w['ordinal']))
            or int(coverage['start_ns']) != min(int(w['start_ns']) for w in rows)
            or int(coverage['end_ns']) != max(int(w['end_ns']) for w in rows)
            or any(not w['detail_available'] or w.get('context',{}).get('group_id') != group['id'] for w in rows)
            or any(w['context']['start_ns'] != coverage['start_ns'] or w['context']['end_ns'] != coverage['end_ns'] for w in rows)
            or group['median_twice_ns'] != coverage['median_twice_ns'] or group['p95_ns'] != coverage['p95_ns']): return False
    elif coverage['state'] not in ('contextual','not_applicable'): return False
    return True


def _valid_zone_history(db,zone,group,count,history):
    db.execute('DELETE FROM zone_values')
    total=0
    previous=-1
    for occurrence in history(zone):
        if (type(occurrence['ordinal']) is not int or occurrence['ordinal']<=previous
            or db.execute('SELECT group_id FROM windows WHERE id=?',(occurrence['window_id'],)).fetchone()!=(group['id'],)): return False
        previous=occurrence['ordinal']
        observed_window=json.loads(db.execute(_WINDOW_PAYLOAD_SQL,(occurrence['window_id'],)).fetchone()[0])
        if any(occurrence[key]!=observed_window[key] for key in ('ordinal','start_ns','end_ns')): return False
        value=int(occurrence['inclusive_ns'])
        if value<0: return False
        total+=value
        db.execute('INSERT INTO zone_values VALUES(?,?)',(occurrence['window_id'],str(value)))
    observed=db.execute('SELECT count(*) FROM zone_values').fetchone()[0]
    if (not observed or type(zone['observed_count']) is not int or type(zone['missing_count']) is not int
        or zone['observed_count']!=observed or zone['missing_count']!=count-observed
        or zone['sum_ns']!=str(total)): return False
    def quantile(offset):
        return int(db.execute('SELECT value FROM zone_values ORDER BY length(value),value LIMIT 1 OFFSET ?',(offset,)).fetchone()[0])
    if (zone['median_twice_ns']!=str(quantile((observed-1)//2)+quantile(observed//2))
        or zone['p95_ns']!=str(quantile((observed*95+99)//100-1))
        or zone['p99_ns']!=str(quantile((observed*99+99)//100-1))): return False
    return True


def _valid_zone_rankings(db,group,directory,canonical_zone):
    expected=db.execute('SELECT count(*) FROM zone_summaries').fetchone()[0]
    for metric,field in (('p95','p95_ns'),('p99','p99_ns'),('median','median_twice_ns'),('sum','sum_ns')):
        previous=None
        rank=0
        for zone in directory(group['zone_rankings'][metric],'zone-summary'):
            rank+=1
            value=int(zone[field])
            if (zone['rank']!=rank or previous is not None and value>previous
                or db.execute('SELECT payload FROM zone_summaries WHERE key=?',(zone['key'],)).fetchone()!=(canonical_zone(zone),)): return False
            previous=value
        if rank!=expected: return False

    return True


def _valid_group_zones(db,group,count,directory,history,canonical_zone):
    db.execute('DELETE FROM zone_summaries')
    if group.get('zone_summary')!=group.get('zone_rankings',{}).get('p95'): return False
    for zone in directory(group['zone_summary'],'zone-summary'):
        if not _valid_zone_history(db,zone,group,count,history): return False
        db.execute('INSERT INTO zone_summaries VALUES(?,?)',(zone['key'],canonical_zone(zone)))
    if not _valid_zone_rankings(db,group,directory,canonical_zone): return False

    return True


def _validate_groups(db,manifest,retained_context,directory,history,canonical_zone):
    group_count=0
    for group in directory(manifest['catalog']['groups'],'groups'):
        group_count+=1
        db.execute('INSERT INTO groups VALUES(?,?)',(group['id'],group['representative_window_id']))
        count=_group_window_count(db,group,retained_context,directory)
        if count is None: return None
        if retained_context and not _valid_group_coverage(group,count,directory): return None
        if not _valid_group_zones(db,group,count,directory,history,canonical_zone): return None

        if db.execute('SELECT group_id,retained FROM windows WHERE id=?',(group['representative_window_id'],)).fetchone()!=(group['id'],1): return None
        if group['representative_window'].get('id') != group['representative_window_id']: return None
        if retained_context and db.execute(_WINDOW_PAYLOAD_SQL,(group['representative_window_id'],)).fetchone() != (json.dumps(group['representative_window'],sort_keys=True),): return None
    return group_count


def _valid_window_summary(db,window,reader):
    directory=reader.directory
    if not isinstance(window['id'],str) or not window['id'] or int(window['end_ns'])<=int(window['start_ns']): return False
    db.execute('INSERT INTO windows VALUES(?,?,?,?)',(window['id'],window['group_id'],bool(window['detail_available']),json.dumps(window,sort_keys=True)))
    if sum(1 for _ in directory(window['zone_data'],'zones'))!=window['zone_count']: return False
    if isinstance(window.get('subwindows'),dict):
        deque(directory(window['subwindows'],'subwindows'),maxlen=0)
    if not window['detail_available']:
        if window.get('detail_index') is not None: return False
        if 'collector_coverage' in window: return False
        return True
    return True


def _valid_window_lanes(db,index,reader,compact_context):
    directory=reader.directory
    for lane in directory(index['lanes'],'lanes'):
        if not isinstance(lane['id'],str): return False
        if compact_context:
            for kind,n in db.execute('SELECT kind,n FROM lane_counts WHERE lane=?',(lane['id'],)):
                key={'events':'event_count','samples':'sample_count'}.get(kind,kind+'_count')
                if lane.get(key)!=n: return False
            db.execute('DELETE FROM lane_counts WHERE lane=?',(lane['id'],))
    if compact_context and db.execute('SELECT 1 FROM lane_counts LIMIT 1').fetchone(): return False
    return True


def _valid_window_sections(window,index,directory):
    for key,value in index.get('header',{}).get('sample_summary',{}).items():
        if key in ('functions','modules'):
            deque(directory(value,key),maxlen=0)
    budget=index.get('header',{}).get('phase_budget',{})
    if isinstance(budget.get('phases'),dict):
        deque(directory(budget['phases'],'phases'),maxlen=0)
    if isinstance(index.get('header',{}).get('hot_path'),dict):
        deque(directory(index['header']['hot_path'],'hot_path'),maxlen=0)
    if window.get('child_scopes'):
        for child in directory(window['child_scopes'],'windows'):
            if child.get('parent_scope_id')!=window['id'] or child.get('invocation')!=window.get('invocation') or child.get('test')!=window.get('test'): return False
    return True


def _valid_support_context(db,index,window,window_start,window_end,reader,compact_context):
    directory=reader.directory
    page=reader.page
    if compact_context:
        _validate_support_lookup(db,index,window_start,window_end,directory,page)
        namespace=index['support_lookup']['emission_window_id']
        if window.get('context'):
            owner=window['context']['group_id']
            db.execute('INSERT OR IGNORE INTO context_owners VALUES(?,?)',(owner,namespace))
            if db.execute('SELECT namespace FROM context_owners WHERE group_id=?',(owner,)).fetchone()!=(namespace,): return False
        elif namespace!=window['id']: return False
        # Equal-time samples retain source insertion order; only support neighbors sort IDs.
        if db.execute('''SELECT 1 FROM (SELECT ts,lag(ts) OVER(PARTITION BY lane ORDER BY page,position) AS previous FROM samples)
            WHERE ts<previous LIMIT 1''').fetchone(): return False
    elif 'support_lookup' in index: return False
    return True


def _valid_window_evidence(db,window,index,series,evidence,retained_context):
    total,_,evidence_start,evidence_end=evidence
    if total!=index['record_count'] or total!=window['detail_index']['record_count']: return False
    if retained_context and window.get('context'):
        if index.get('evidence_start_ns') != str(evidence_start) or index.get('evidence_end_ns') != str(evidence_end): return False
    if db.execute('SELECT 1 FROM collector_series WHERE seen=0 LIMIT 1').fetchone(): return False
    metric_count = db.execute("SELECT count(*) FROM records WHERE kind='collector_metrics'").fetchone()[0]
    for owner in (window, index['header']):
        if 'collector_coverage' in owner and not valid_collector_coverage(
                owner['collector_coverage'], window['id'], metric_count, series.values()): return False
    if db.execute('SELECT 1 FROM records r LEFT JOIN records p ON r.parent=p.id WHERE r.parent IS NOT NULL AND (p.id IS NULL OR p.id=r.id) LIMIT 1').fetchone(): return False
    return True


def _store_evidence_result(db,reader,result):
    descriptor,records,seen,read_seconds,decode_seconds,check_seconds,page_n,facts,frame_values=result
    verified=reader.verified
    timings=reader.timings
    measured=reader.measured
    verified.add(descriptor['data_path'])
    if timings is not None:
        for name,seconds in (('page_read_hash',read_seconds),('page_decode',decode_seconds),('record_checks',check_seconds)):
            timings[name]=timings.get(name,0)+seconds
    db.execute('INSERT INTO record_pages(n,id,path) VALUES(?,?,?)',
        (page_n,descriptor['id'],descriptor['data_path']))
    db.executemany('UPDATE collector_series SET seen=1 WHERE id=?',((identity,) for identity in seen))
    kind=descriptor['record_kind']
    db.execute('INSERT INTO lane_counts VALUES(?,?,?) ON CONFLICT(lane,kind) DO UPDATE SET n=n+excluded.n',
        (descriptor['lane_id'],'support_bands' if kind=='support_cells' else kind,
         descriptor.get('logical_record_count',len(records))))
    if facts:
        for digest,value in frame_values.items():
            db.execute('INSERT OR IGNORE INTO frame_values VALUES(?,?)',(digest,value))
            if db.execute('SELECT payload FROM frame_values WHERE digest=?',(digest,)).fetchone() != (value,): return None
        table = 'cells' if kind == 'support_cells' else 'samples'
        db.executemany('INSERT INTO '+table+' VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',facts)
    if kind == 'support_cells':
        db.execute('INSERT INTO cell_pages(id,payload) VALUES(?,?)',(descriptor['id'],json.dumps(descriptor,sort_keys=True)))
    started=time.monotonic()
    db.executemany('INSERT INTO records(id,source,kind,page,parent) VALUES(?,?,?,?,?)',records)
    measured('record_insert',started)
    return descriptor.get('logical_record_count',len(records)),len(records),int(descriptor['start_ns']),int(descriptor['end_ns'])


def _store_evidence_pages(db,index,bounds,reader,series):
    directory=reader.directory
    page_job=reader.page_job
    executor=reader.executor
    workers=reader.workers
    progress=reader.progress
    total=0;physical=0
    window_start,window_end=int(bounds['start_ns']),int(bounds['end_ns'])
    evidence_start,evidence_end=window_start,window_end
    jobs=((page_job(descriptor),window_start,window_end,series,page_n)
          for page_n,descriptor in enumerate(directory(index['pages'],'pages'),1))
    results=(ordered_map(executor,_check_evidence_page,jobs,maximum=workers,progress=progress)
             if executor is not None else map(_check_evidence_page,jobs))
    for result in results:
        counts=_store_evidence_result(db,reader,result)
        if counts is None: return None
        logical,n,start,end=counts
        total+=logical
        physical+=n
        evidence_start=min(evidence_start,start)
        evidence_end=max(evidence_end,end)
    return total,physical,evidence_start,evidence_end


def _load_window_series(db,index,reader):
    required=reader.required
    directory=reader.directory
    db.execute('DROP INDEX IF EXISTS record_identity')
    db.execute('DROP INDEX IF EXISTS record_source_kind')
    db.execute('DELETE FROM records')
    db.execute('DELETE FROM record_pages')
    db.execute('DELETE FROM collector_series')
    for name in ('samples', 'cells', 'cell_pages', 'frame_values', 'lane_counts'): db.execute('DELETE FROM '+name)
    if 'collector_series' in index:
        if 'collector-metrics-v1' not in required: return False
        for series in directory(index['collector_series'], 'collector_series'):
            if series.get('id') != series.get('series_id') or not isinstance(series.get('lane_id'), str): return False
            db.execute('INSERT INTO collector_series(id,payload) VALUES(?,?)', (series['id'], json.dumps(series)))
    return True


def _window_detail_index(window,reader,retained_context):
    page=reader.page
    descriptor=window['detail_index']
    index=page({**descriptor,'id':descriptor['resource_id']})
    bounds = window.get('context', window) if retained_context else window
    if (descriptor['id']!=window['id'] or index.get('schema')!='ovperf-hot-path-window-index-v3'
        or index['window_id']!=window['id'] or index['start_ns']!=bounds['start_ns'] or index['end_ns']!=bounds['end_ns']): return None
    if not int(bounds['start_ns']) <= int(window['start_ns']) < int(window['end_ns']) <= int(bounds['end_ns']): return None
    return index,bounds


def _valid_window_detail(db,window,reader,retained_context,compact_context):
    directory=reader.directory
    identity_batches=reader.identity_batches
    measured=reader.measured
    metadata=_window_detail_index(window,reader,retained_context)
    if metadata is None: return False
    index,bounds=metadata
    if not _load_window_series(db,index,reader): return False
    window_start,window_end=int(bounds['start_ns']),int(bounds['end_ns'])
    series={row[0]:_json_loads(row[1]) for row in db.execute('SELECT id,payload FROM collector_series')}
    evidence=_store_evidence_pages(db,index,bounds,reader,series)
    if evidence is None: return False
    total,physical,evidence_start,evidence_end=evidence
    # Bulk uniqueness indexes retain the original duplicate rejection.
    started=time.monotonic()
    if not _index_records(db): return False
    measured('record_indexes',started)
    if not _valid_window_evidence(db,window,index,series,(total,physical,evidence_start,evidence_end),retained_context): return False
    started=time.monotonic()
    if not _validate_identities(db,identity_batches(index['identities']),physical,compact=True,batches=True): return False
    if not _valid_support_context(db,index,window,window_start,window_end,reader,compact_context): return False
    measured('identities_including_decode',started)
    if not _valid_window_lanes(db,index,reader,compact_context): return False
    if not _valid_window_sections(window,index,directory): return False
    return True


def _validate_windows(db,manifest,reader,retained_context,compact_context):
    window_count=0
    for window in reader.directory(manifest['catalog']['windows'],'windows'):
        window_count+=1
        if not _valid_window_summary(db,window,reader): return None
        if window['detail_available'] and not _valid_window_detail(db,window,reader,retained_context,compact_context): return None
    return window_count


def _validation_progress(callback):
    error=[None]
    if callback is None: return None,None,error
    def progress():
        try: callback()
        except BaseException:
            error[0]=sys.exc_info()
            raise
    def sqlite_progress():
        try: callback()
        except BaseException:
            # The foreground boundary consumes both failure and traceback.
            error[0]=sys.exc_info()
            return 1
        return 0
    return progress,sqlite_progress,error


def _valid_recorded_counts(recorded):
    if recorded is not None:
        names=('cpu_samples','nvtx_ranges','resolved_stacks','unresolved_stacks','partial_stacks','unknown_stacks','gpu_activities')
        if (recorded.get('scope')!='selected-extraction' or any(type(recorded.get(key)) is not int or recorded[key]<0 for key in names)
            or recorded['cpu_samples']!=recorded['resolved_stacks']+recorded['unresolved_stacks']
            or recorded['unresolved_stacks']!=recorded['partial_stacks']+recorded['unknown_stacks']): return False
    return True


def _validated_manifest(root,manifest):
    complete=_json_loads((root/_COMPLETE_NAME).read_bytes())
    raw=(root/'manifest.json').read_bytes()
    required=manifest.get('required_capabilities')
    if (root.is_symlink() or (root/'manifest.json').is_symlink() or (root/_COMPLETE_NAME).is_symlink()
        or manifest.get('schema')!=SCHEMA or complete.get('schema')!=SCHEMA
        or complete.get('generator_version')!=manifest.get('generator_version')
        or complete.get('analysis_request')!=manifest.get('analysis_request')
        or complete.get('source',{}).get('sha256')!=manifest.get('source',{}).get('sha256')
        or hashlib.sha256(raw).hexdigest()!=complete.get('manifest_sha256') or _json_loads(raw)!=manifest
        or not isinstance(required,list) or not {'paged-catalog-v1','indexed-records-v3'}<=set(required)
        or not set(required)<=CAPABILITIES): return None
    recorded=manifest.get('capabilities',{}).get('recorded')
    retained_context = 'representative-context-v1' in required
    if retained_context != (manifest.get('scope',{}).get('window_retention') == 'median-neighbors-v1'): return None
    compact_context = manifest.get('scope',{}).get('representation_policy') == compact.POLICY
    representation=manifest.get('scope',{}).get('representation_policy')
    if representation not in (None,compact.POLICY) or manifest.get('analysis_request',{}).get('representation_policy')!=representation: return None
    if bool(set(compact.CAPABILITIES) & set(required)) != compact_context: return None
    if compact_context and (not retained_context or not set(compact.CAPABILITIES) <= set(required)): return None
    if compact_context:
        request=manifest.get('analysis_request',{})
        if (request.get('representation_policy')!=compact.POLICY
                or request.get('generator_version')!=manifest.get('generator_version')
                or request.get('representation_capabilities')!=['representative-context-v1',*compact.CAPABILITIES]): return None
    if not _valid_recorded_counts(recorded): return None
    return complete,required,retained_context,compact_context


def _zone_history(zone,directory,compact_context):
    if ('evolution' in zone)==('evolution_inline' in zone): raise ValueError('ambiguous zone history')
    if 'evolution_inline' in zone:
        rows=zone['evolution_inline']
        if (not compact_context or not isinstance(rows,list) or not 1<=len(rows)<=3
                or len(_safe_json_bytes(rows))>16*1024): raise ValueError('invalid inline history')
        yield from rows
    else:
        yield from directory(zone['evolution'],'zone-evolution')


def _canonical_zone(zone,history):
    value={key:val for key,val in zone.items() if key not in ('rank','evolution','evolution_inline')}
    digest=hashlib.sha256()
    for occurrence in history(zone): digest.update(_safe_json_bytes(occurrence)+b'\n')
    value['history_sha256']=digest.hexdigest()
    return json.dumps(value,sort_keys=True)


def _verify_unread_resources(reader):
    from .profile_common import _sha256
    from .profile_validation_v2 import _bundle_resource
    root=reader.root
    integrity=reader.integrity
    verified=reader.verified
    progress=reader.progress
    for name,info in integrity.items():
        if name in verified: continue
        if progress: progress()
        path=_bundle_resource(root,name)
        if path is None or path.stat().st_size!=info['size_bytes'] or _sha256(path)!=info['sha256']:
            return False
    return True


def _validate_catalog(manifest,reader,retained_context,compact_context,temp_dir,sqlite_progress):
    from .profile_common import _ClosingSQLiteConnection
    progress=reader.progress
    directory=reader.directory
    def history(zone):
        yield from _zone_history(zone,directory,compact_context)
    def canonical_zone(zone):
        return _canonical_zone(zone,history)
    with tempfile.TemporaryDirectory(prefix='ovperf-v3-validation-',dir=temp_dir) as temporary:
        with closing(sqlite3.connect(str(Path(temporary)/'identities.sqlite'),factory=_ClosingSQLiteConnection)) as db:
            db.execute('PRAGMA cache_size=-65536')
            db.execute('PRAGMA temp_store=FILE')
            if progress: db.set_progress_handler(sqlite_progress,20000)
            db.executescript('CREATE TABLE windows(id TEXT PRIMARY KEY,group_id TEXT,retained INTEGER,payload TEXT);'
                             'CREATE TABLE records(id TEXT,source TEXT,kind TEXT,page INTEGER,parent TEXT);'
                             'CREATE TABLE record_pages(n INTEGER PRIMARY KEY,id TEXT UNIQUE,path TEXT);'
                             'CREATE TABLE groups(id TEXT PRIMARY KEY,representative TEXT);'
                             'CREATE TABLE group_members(window_id TEXT PRIMARY KEY);'
                             'CREATE TABLE zone_values(window_id TEXT PRIMARY KEY,value TEXT);'
                             'CREATE TABLE zone_summaries(key TEXT PRIMARY KEY,payload TEXT);')
            db.execute('CREATE TABLE collector_series(id TEXT PRIMARY KEY,payload TEXT,seen INTEGER DEFAULT 0)')
            for name in ('samples', 'cells'):
                db.execute('CREATE TABLE '+name+'(id TEXT PRIMARY KEY,lane TEXT,kind TEXT,ts INTEGER,tid TEXT,depth INTEGER,frames TEXT,source TEXT,start INTEGER,end INTEGER,namespace TEXT,page INTEGER,position INTEGER)')
            db.execute('CREATE TABLE cell_pages(id TEXT PRIMARY KEY,payload TEXT,seen INTEGER DEFAULT 0)')
            db.execute('CREATE TABLE frame_values(digest TEXT PRIMARY KEY,payload BLOB)')
            db.execute('CREATE TABLE context_owners(group_id TEXT PRIMARY KEY,namespace TEXT)')
            db.execute('CREATE TABLE lane_counts(lane TEXT,kind TEXT,n INTEGER,PRIMARY KEY(lane,kind))')
            window_count=_validate_windows(db,manifest,reader,retained_context,compact_context)
            if window_count is None: return False
            group_count=_validate_groups(db,manifest,retained_context,directory,history,canonical_zone)
            if group_count is None: return False
            if window_count and db.execute('SELECT retained FROM windows WHERE id=?',(manifest.get('default_window_id'),)).fetchone() != (1,): return False
            if retained_context and window_count and not db.execute('SELECT 1 FROM groups WHERE representative=?',(manifest.get('default_window_id'),)).fetchone(): return False
            if not _verify_unread_resources(reader): return False
            return (not db.execute('SELECT 1 FROM context_owners c LEFT JOIN groups g ON c.group_id=g.id WHERE g.representative IS NULL OR g.representative!=c.namespace LIMIT 1').fetchone()
                    and window_count==manifest['catalog']['window_count'] and group_count==manifest['catalog']['group_count']
                    and db.execute('SELECT count(*) FROM group_members').fetchone()[0]==window_count
                    and not db.execute('SELECT 1 FROM windows w LEFT JOIN groups g ON w.group_id=g.id WHERE g.id IS NULL LIMIT 1').fetchone())

def _validation_failure(exc,progress_error):
    # Resource/cancellation failures are not evidence of a corrupt bundle.
    if progress_error[0] is not None:
        _, error, traceback = progress_error[0]
        progress_error[0] = None
        if error is exc: raise
        raise error.with_traceback(traceback) from exc
    if (isinstance(exc, BrokenProcessPool)
            or isinstance(exc, sqlite3.Error) and not isinstance(exc, sqlite3.IntegrityError)
            or isinstance(exc, OSError) and not isinstance(exc, FileNotFoundError)):
        raise
    return False

def _check_resource_sizes(root,complete,progress):
    from .profile_validation_v2 import _bundle_resource
    integrity=complete['resource_integrity']
    names=complete['resources']
    if not isinstance(names,list) or len(names)!=len(set(names)) or set(names)!={*integrity,_COMPLETE_NAME}: return False
    for name,info in integrity.items():
        if progress: progress()
        path=_bundle_resource(root,name)
        if (path is None or type(info['size_bytes']) is not int or path.stat().st_size!=info['size_bytes']
            ): return False
    return True


def _validate_bundle(root,manifest,*,progress=None,temp_dir=None,timings=None):
    progress,sqlite_progress,progress_error=_validation_progress(progress)
    executor=None
    try:
        if progress: progress()
        workers=int(os.environ.get('OVPERF_PROFILE_VALIDATION_WORKERS','1'))
        if not 1<=workers<=8: raise ValueError('validation workers must be between 1 and 8')
        if workers>1: executor=ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn'))
        root=Path(root)
        header=_validated_manifest(root,manifest)
        if header is None: return False
        complete,required,retained_context,compact_context=header
        integrity=complete['resource_integrity']
        if not _check_resource_sizes(root,complete,progress): return False
        reader=_BundlePages(root,integrity,required,progress,executor,workers,timings)
        return _validate_catalog(manifest,reader,retained_context,compact_context,temp_dir,sqlite_progress)
    except (OSError,ValueError,TypeError,KeyError,AttributeError,sqlite3.Error,OverflowError,BrokenProcessPool) as exc:
        return _validation_failure(exc,progress_error)
    finally:
        if executor is not None: executor.shutdown(wait=True,cancel_futures=True)
