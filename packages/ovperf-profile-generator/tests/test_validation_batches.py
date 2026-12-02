# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identity reconciliation retains corruption checks across batch boundaries."""
import sqlite3
import json
from ovperf import profile_validation_v3 as validation
import pytest
from ovperf.profile_validation_v3 import _validate_identities


def check(rows):
    with sqlite3.connect(':memory:') as db:
        db.executescript('CREATE TABLE records(id TEXT PRIMARY KEY,source TEXT,kind TEXT,page INTEGER,parent TEXT); CREATE TABLE record_pages(n INTEGER PRIMARY KEY,id TEXT,path TEXT);')
        db.execute("INSERT INTO record_pages VALUES(1,'page','pages/page.js')")
        db.executemany('INSERT INTO records(id,source,kind,page) VALUES(?,?,?,1)',
                       [(str(i),str(i),'events') for i in range(4)])
        return _validate_identities(db,rows,4)


def identities():
    return [{'id':str(i),'source_id':str(i),'kind':'events','page_id':'page','data_path':'pages/page.js'} for i in range(4)]


def test_identity_batches_accept_complete_evidence():
    assert check(identities())


@pytest.mark.parametrize('position',[1,2,3])
def test_identity_batches_reject_duplicates_within_and_across_batches(position):
    rows=identities();rows[position]=dict(rows[0])
    assert not check(rows)


@pytest.mark.parametrize('key,value',[('id','missing'),('source_id','wrong'),('kind','samples'),('page_id','wrong'),('data_path','wrong'),('source_id',0)])
def test_identity_batches_reject_mismatches_and_sqlite_type_coercion(key,value):
    rows=identities();rows[0][key]=value
    assert not check(rows)


def test_identity_batches_reject_missing_identity():
    assert not check(identities()[:-1])


def test_identity_stream_rejects_out_of_order_evidence():
    rows=identities();rows[0],rows[1]=rows[1],rows[0]
    assert not check(rows)


def test_identity_stream_reads_once_without_updates():
    with sqlite3.connect(':memory:') as db:
        db.executescript('CREATE TABLE records(id TEXT PRIMARY KEY,source TEXT,kind TEXT,page INTEGER); CREATE TABLE record_pages(n INTEGER PRIMARY KEY,id TEXT,path TEXT);')
        db.execute("INSERT INTO record_pages VALUES(1,'page','pages/page.js')")
        db.executemany('INSERT INTO records VALUES(?,?,?,1)',[(str(i),str(i),'events') for i in range(4)])
        statements=[];db.set_trace_callback(statements.append)
        assert _validate_identities(db,identities(),4)
        assert len(statements)==1 and statements[0].startswith('SELECT ')


def test_compact_source_identity_accepts_implicit_sources():
    with sqlite3.connect(':memory:') as db:
        db.executescript('CREATE TABLE records(id TEXT,source TEXT,kind TEXT,page INTEGER); CREATE TABLE record_pages(n INTEGER PRIMARY KEY,id TEXT,path TEXT);')
        db.execute("INSERT INTO record_pages VALUES(1,'page','pages/page.js')")
        db.executemany('INSERT INTO records VALUES(?,?,?,1)',[(str(i),None,'events') for i in range(4)])
        assert _validate_identities(db,identities(),4)


def test_compact_source_index_rejects_explicit_implicit_alias_collision():
    with sqlite3.connect(':memory:') as db:
        db.executescript('CREATE TABLE records(id TEXT,source TEXT,kind TEXT,page INTEGER); CREATE TABLE record_pages(n INTEGER PRIMARY KEY,id TEXT,path TEXT);')
        db.execute("INSERT INTO record_pages VALUES(1,'page','pages/page.js')")
        db.executemany('INSERT INTO records VALUES(?,?,?,1)',[(str(i),None,'events') for i in range(4)])
        db.execute('CREATE UNIQUE INDEX source_kind ON records(coalesce(source,id),kind)')
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("INSERT INTO records VALUES('other','0','events',1)")


@pytest.mark.parametrize('rows',[
    [('a',None,'events'),('b',None,'events')],
    [('a',None,'events'),('b','a','events')],
    [('a',None,'events'),('b','a','samples')],
    [('a','x','events'),('b','x','events')],
    [('a','x','events'),('b','x','samples')],
    [('a','x','events'),('x',None,'events')],
    [('a','x','events'),('x','y','events')],
    [('a',None,'events'),('a','different','samples')],
])
def test_partial_source_index_matches_complete_expression_index(rows):
    from ovperf.profile_validation_v3 import _index_records
    def check(index):
        with sqlite3.connect(':memory:') as db:
            db.execute('CREATE TABLE records(id TEXT,source TEXT,kind TEXT)')
            db.executemany('INSERT INTO records VALUES(?,?,?)',rows)
            try:
                if index:return _index_records(db)
                db.execute('CREATE UNIQUE INDEX record_identity ON records(id)')
                db.execute('CREATE UNIQUE INDEX source_kind ON records(coalesce(source,id),kind)')
                return True
            except sqlite3.IntegrityError:return False
    assert check(True)==check(False)


def test_partial_source_index_matches_randomized_complete_index():
    import random
    from ovperf.profile_validation_v3 import _index_records
    rng=random.Random(491)
    for _ in range(150):
        rows=[(str(i),rng.choice([None,None,str(rng.randrange(30))]),rng.choice(['events','samples'])) for i in range(30)]
        with sqlite3.connect(':memory:') as db:
            db.execute('CREATE TABLE records(id TEXT,source TEXT,kind TEXT)')
            db.executemany('INSERT INTO records VALUES(?,?,?)',rows)
            try:db.execute('CREATE UNIQUE INDEX reference ON records(coalesce(source,id),kind)');expected=True
            except sqlite3.IntegrityError:expected=False
            try:actual=_index_records(db)
            except sqlite3.IntegrityError:actual=False
            assert actual==expected


@pytest.mark.parametrize('values',[
    ['text:<λ>&\u2028\u2029\\"',True,17,None],
    [1.0,-0.0], [float('nan'),float('inf')], [[1,2]], [{'nested':1}], [1<<100]])
@pytest.mark.parametrize('extra_metadata',[False,True])
def test_typed_column_reader_retains_size_proofs_and_unusual_value_fallback(monkeypatch,values,extra_metadata):
    pytest.importorskip('msgspec')
    monkeypatch.setenv('OVPERF_PROFILE_FAST_JSON','1')
    payload={'id':'page','schema':'ovperf-hot-path-page-v3','kind':'events',
        'fields':[str(i) for i in range(len(values))],'entries':[values]}
    if extra_metadata:payload['extra']={'value':1.0}
    raw=json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode()
    ordinary=validation._json_loads(raw,utf8_only=True)
    parsed,proven=validation._read_page_payload(raw)
    assert validation._safe_json_bytes(parsed)==validation._safe_json_bytes(ordinary)
    if extra_metadata or any(type(v) not in (str,int,bool,type(None)) for v in values):assert not proven
    expanded={k:v for k,v in parsed.items() if k!='fields'}
    assert validation._columnar_page_size(expanded,scalar_columns_proven=proven)==validation._page_size(expanded)


@pytest.mark.parametrize('damage',[None,'lane','start','end','id_type','source_type',
    'original_bounds','parent','page','unknown_field','nan_frame','integer_time'])
def test_support_fact_projection_preserves_private_checks_and_public_rows(tmp_path,monkeypatch,damage):
    import hashlib
    from ovperf import hot_path_v3 as v3
    monkeypatch.setenv('OVPERF_PROFILE_FAST_JSON','1')
    rows=[{'id':f'support:{i}','source_id':f'support:{i}','global_tid':'16777217',
        'lane_id':'16777217','kind':'periodic-python','start_ns':str(10+i),'end_ns':str(11+i),
        'depth':0,'prefix':['f'],'prefix_complete':True,'frame':{'identity':'f','symbol':'<λ>&'+'x'*2000},
        'sample_ids':[str(i)]} for i in range(100)]
    row=rows[0]
    if damage=='lane':row['lane_id']='wrong'
    elif damage=='start':row['start_ns']='200'
    elif damage=='end':row['end_ns']='10'
    elif damage=='id_type':row['id']=1
    elif damage=='source_type':row['source_id']=1
    elif damage=='original_bounds':row.update(original_start_ns='20',original_end_ns='30')
    elif damage=='parent':row['parent_id']='unresolved-parent'
    elif damage=='page':row['page_id']='other-page'
    elif damage=='unknown_field':row['extra']={'nested':[1,2,3]}
    elif damage=='nan_frame':row['frame']['value']=float('nan')
    elif damage=='integer_time':row['start_ns']=10
    content,size=v3._encode_page({'id':'page','schema':v3.PAGE_SCHEMA,'kind':'support_bands','entries':rows})
    assert b'gzip-json-v1' in content
    descriptor={'id':'page','data_path':'page.js','size_bytes':len(content),'sha256':hashlib.sha256(content).hexdigest(),
        'decoded_size_bytes':size,'record_kind':'support_bands','record_count':100,'lane_id':'16777217','start_ns':'10','end_ns':'110'}
    (tmp_path/'page.js').write_bytes(content)
    required=list(validation.CAPABILITIES-set(validation.compact.CAPABILITIES))
    job=((str(tmp_path),descriptor,required,False),0,200,{},1)
    results=[]
    for enabled in ['0','1']:
        monkeypatch.setenv('OVPERF_PROFILE_PROJECT_SUPPORT_VALIDATION',enabled)
        try:
            result=validation._check_evidence_page(job)
            results.append(('valid',result[:3],result[-1]))
        except (ValueError,TypeError,KeyError):results.append(('invalid',))
    assert results[0]==results[1]
    expected_invalid=damage in ('lane','start','end','id_type','source_type','original_bounds','page')
    assert (results[0][0]=='invalid')==expected_invalid
    # The public/default checked reader must remain lossless even with the flag.
    full=validation._read_checked_page(job[0])[0]
    assert full['entries'][1]['frame']==rows[1]['frame']
    assert full['entries'][1]['prefix']==rows[1]['prefix']
    if damage=='parent':assert results[0][1][1][0][-1]=='unresolved-parent'


@pytest.mark.parametrize('damage',['utf8','json','deep'])
def test_projected_support_checks_all_nested_syntax_and_utf8(damage,monkeypatch):
    from ovperf import hot_path_v3 as v3
    monkeypatch.setenv('OVPERF_PROFILE_FAST_JSON','1')
    row={'id':'id','source_id':'id','global_tid':'tid','lane_id':'tid','kind':'periodic-cpu',
        'start_ns':'1','end_ns':'2','depth':0,'prefix':[],'prefix_complete':True,'frame':'nested','sample_ids':[]}
    raw=v3.safe_json({'id':'page','schema':v3.PAGE_SCHEMA,'kind':'support_bands','entries':[row]})
    value={'utf8':b'"\xff"','json':b'{"bad":]','deep':b'['*1500+b'0'+b']'*1500}[damage]
    raw=raw.replace(b'"frame":"nested"',b'"frame":'+value)
    results=[]
    for projected in [False,True]:
        try:validation._read_page_payload(raw,project_support=projected)
        except (ValueError,UnicodeError,RecursionError):results.append(False)
        else:results.append(True)
    assert results[0]==results[1]
    if damage!='deep':assert not results[0]


@pytest.mark.parametrize('rows,expected',[
    ([],True),
    ([('nvtx:1','1','events'),('support:1',None,'support_bands')],True),
    ([('a',None,'events'),('z','a','events')],False),
    ([('a','z','events'),('z',None,'events')],False),
    ([('a',None,'events'),('m',None,'events'),('z','m','events')],False),
    ([('a',None,'events'),('z','a','samples')],True),
    ([('middle','a','events'),('z','zzz','events')],True),
    ([('λ',None,'events'),('Ω','λ','events')],False),
    ([('a','source','events'),('z','source','events')],False),
    ([('a','source','events'),('z','source','samples')],True),
])
def test_alias_range_filter_keeps_all_uniqueness_and_collision_checks(rows,expected):
    import sqlite3
    results=[]
    for bounded in [False,True]:
        with sqlite3.connect(':memory:') as db:
            db.execute('CREATE TABLE records(id TEXT,source TEXT,kind TEXT,page INTEGER,parent TEXT)')
            db.executemany('INSERT INTO records VALUES(?,?,?,1,NULL)',rows)
            try:
                if bounded:valid=validation._index_records(db)
                else:
                    db.execute('CREATE UNIQUE INDEX record_identity ON records(id)')
                    db.execute('CREATE UNIQUE INDEX record_source_kind ON records(source,kind) WHERE source IS NOT NULL')
                    valid=db.execute('SELECT 1 FROM records r CROSS JOIN records p ON p.id=r.source '
                        'WHERE r.source IS NOT NULL AND p.source IS NULL AND p.kind=r.kind LIMIT 1').fetchone() is None
            except sqlite3.IntegrityError:valid=False
            results.append(valid)
    assert results==[expected,expected]
