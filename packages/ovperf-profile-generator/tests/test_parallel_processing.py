# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parallel private processing preserves evidence and fails closed."""
import hashlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from multiprocessing import get_context

import pytest

from ovperf import hot_path_v3 as v3
from ovperf import profile_validation_v3 as validation
from ovperf.profile_parallel import ordered_map


def test_full_parallel_generation_preserves_every_resource(tmp_path,monkeypatch):
    path=tmp_path/'capture.sqlite'
    with sqlite3.connect(path) as db:
        db.executescript("""CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,
            globalTid INTEGER,textId INTEGER,domainId INTEGER,text TEXT,eventId INTEGER PRIMARY KEY);
            CREATE TABLE COMPOSITE_EVENTS(id INTEGER PRIMARY KEY,start INTEGER,globalTid INTEGER,cpuCycles INTEGER);
            CREATE TABLE PROCESSES(globalPid INTEGER,pid INTEGER,name TEXT);
            INSERT INTO PROCESSES VALUES(16777216,1,'python');
            CREATE TABLE StringIds(id INTEGER PRIMARY KEY,value TEXT);
            CREATE TABLE SAMPLING_CALLCHAINS(id INTEGER,stackDepth INTEGER,symbol INTEGER,module INTEGER);
            INSERT INTO StringIds VALUES(1,'function <&λ'),(2,'/library.so');""")
        db.executemany('INSERT INTO NVTX_EVENTS VALUES(?,?,59,16777217,NULL,0,?,?)',
            [(1000+i,1000+i+max(1,600-i),f'event {i}',i) for i in range(600)])
        db.executemany('INSERT INTO COMPOSITE_EVENTS VALUES(?,?,16777217,1)',
            [(i,1100+i*3) for i in range(80)])
        db.executemany('INSERT INTO SAMPLING_CALLCHAINS VALUES(?,?,1,2)',
            [(i,depth) for i in range(80) for depth in range(24)])
    monkeypatch.setattr(v3,'PAGE_ROWS',17)
    resources=[]
    original=v3.Store.support
    def reference(self,window,lane,*,prepare=False,compact=False):
        return original(self,window,lane,prepare=prepare,compact=False)
    for preparation,encoding,checking in [(1,1,1),(4,1,4),(4,4,4)]:
        monkeypatch.setattr(v3.Store,'support',reference if preparation==1 else original)
        monkeypatch.setenv('OVPERF_PROFILE_GENERATOR_WORKERS',str(encoding))
        monkeypatch.setenv('OVPERF_PROFILE_VALIDATION_WORKERS',str(checking))
        bundle=v3._build_sqlite(path,tmp_path/f'bundle-{preparation}-{encoding}',options=v3._SQLiteBuildOptions(source={},
            process='16777216',start_ns=1000,end_ns=2000))
        manifest=json.loads((bundle/'manifest.json').read_text())
        assert validation.validate_bundle(bundle,manifest)
        resources.append(json.loads((bundle/'complete.json').read_text())['resource_integrity'])
    assert resources[0]==resources[1]==resources[2]


def test_private_identity_decoding_preserves_public_objects_and_all_fields(tmp_path):
    rows=[{'id':f'id-{i}','source_id':f'source-{i}','kind':'events',
           'page_id':'page', 'data_path':'pages/page.js','extra':'<λ&'} for i in range(600)]
    payload={'id':'identity','kind':'identities','schema':'ovperf-hot-path-page-v3','entries':rows}
    content,size=v3._encode_page(payload)
    descriptor={'id':'identity','data_path':'identity.js','sha256':hashlib.sha256(content).hexdigest(),
                'size_bytes':len(content),'decoded_size_bytes':size}
    (tmp_path/'identity.js').write_bytes(content)
    ordinary=validation._read_checked_page((str(tmp_path),descriptor,list(validation.CAPABILITIES),False))[0]
    compact=validation._read_checked_page((str(tmp_path),descriptor,list(validation.CAPABILITIES),True))[0]
    assert ordinary['entries']==rows
    assert compact['entries']==[tuple(row[key] for key in ('id','source_id','kind','page_id','data_path')) for row in rows]
    descriptor['decoded_size_bytes']+=1
    with pytest.raises(ValueError):
        validation._read_checked_page((str(tmp_path),descriptor,list(validation.CAPABILITIES),True))


def test_ordered_map_limits_prefetch_and_closes_pending_work():
    submitted=[]
    def inputs():
        for i in range(100): submitted.append(i);yield i
    with ThreadPoolExecutor(2) as executor:
        results=ordered_map(executor,int,inputs(),maximum=2)
        assert next(results)==0
        assert len(submitted)==2
        results.close()
        assert len(submitted)==2


def test_ordered_map_propagates_worker_timeout_exception():
    def fail(value):raise TimeoutError('actual worker failure')
    with ThreadPoolExecutor(1) as executor:
        with pytest.raises(TimeoutError,match='actual worker failure'):
            list(ordered_map(executor,fail,[1],maximum=1))


@pytest.mark.parametrize('damage',[None,'lane','source','time','parent_page','original','count','capability','python_frame'])
def test_parallel_record_checks_reject_semantic_corruption(tmp_path,damage):
    record={'id':'python-sample:1','source_id':'1','kind':'periodic-python',
        'source_table':'NVTX_EVENTS','lane_id':'thread','timestamp_ns':'10',
        'frames':[{'language':'python','file':'file.py','line':1,'symbol':'work'}]}
    required=list(validation.CAPABILITIES-set(validation.compact.CAPABILITIES))
    if damage=='lane':record['lane_id']='wrong'
    if damage=='source':record['source_id']=1
    if damage=='time':record['timestamp_ns']='40'
    if damage=='parent_page':record['page_id']='wrong'
    if damage=='original':record.update(original_start_ns='12',original_end_ns='20')
    if damage=='capability':required.remove('python-samples-v1')
    if damage=='python_frame':record['frames'][0].pop('file')
    content=v3.script({'id':'page','schema':v3.PAGE_SCHEMA,'kind':'samples','entries':[record]})
    (tmp_path/'page.js').write_bytes(content)
    descriptor={'id':'page','data_path':'page.js','size_bytes':len(content),'sha256':v3.sha(content),
        'record_kind':'samples','record_count':2 if damage=='count' else 1,
        'lane_id':'thread','start_ns':'5','end_ns':'20'}
    job=((str(tmp_path),descriptor,required,False),0,30,{},1)
    with ProcessPoolExecutor(1,mp_context=get_context('spawn')) as executor:
        if damage is None:
            assert len(list(ordered_map(executor,validation._check_evidence_page,[job],maximum=1)))==1
        else:
            with pytest.raises(ValueError):
                list(ordered_map(executor,validation._check_evidence_page,[job],maximum=1))


@pytest.mark.parametrize('duration,count',[(10000,100),((1<<63)-1,100),((1<<63),100),((1<<63)-1,3100000000)])
def test_native_zone_limb_sums_preserve_large_totals_and_unknown_self(tmp_path,monkeypatch,duration,count):
    import random
    randomizer=random.Random(17)
    store=v3.Store(tmp_path/'work.sqlite',{}, {},lambda phase:None)
    maximum=min(duration,(1<<63)-1)
    try:
        for i in range(100):
            width=randomizer.randrange(1,maximum)
            label='unknown' if i%3==0 else 'known'
            store.insert('events',{'id':str(i),'source_id':str(i),'global_tid':'16777217',
                'start_ns':'0','end_ns':str(width),'label':label,'nesting':'recorded'})
        store.db.execute("INSERT INTO selected(n,start,end,self,zone_phase) SELECT n,start,end,CASE WHEN n%7=0 AND label='unknown' THEN NULL ELSE (end-start)/2 END,n%3=0 FROM records")
        results=[]
        for mode in ['0','1']:
            monkeypatch.setenv('OVPERF_PROFILE_BULK_SUMMARY',mode)
            store.db.execute('DELETE FROM zones')
            store._zone_totals(duration,count)
            results.append([tuple(row) for row in store.db.execute('SELECT * FROM zones ORDER BY key')])
        assert results[0]==results[1]
        if duration==((1<<63)-1):
            assert max(int(row[2]) for row in results[1])>(1<<63)-1
        assert next(row[3] for row in results[1] if 'unknown' in row[0]) is None
    finally:
        store.db.rollback();store.db.execute("PRAGMA temp_store_directory=''");store.db.close()


@pytest.mark.parametrize('bounds',[(),((0,100),),((0,100),(20,30))])
def test_identity_worker_keeps_extra_time_field_and_ancestor_bounds_checks(tmp_path,bounds):
    rows=[{'id':f'{i:04d}','source_id':str(i),'kind':'events','page_id':'page',
        'data_path':'pages/page.js','start_ns':'10','end_ns':'40'} for i in range(4)]
    content,size=v3._encode_page({'id':'identities','schema':v3.PAGE_SCHEMA,'kind':'identities','entries':rows})
    descriptor={'id':'identities','data_path':'identity.js','size_bytes':len(content),'sha256':v3.sha(content),
        'count':4,'first_key':'0000','last_key':'0003',**({'decoded_size_bytes':size} if size is not None else {})}
    (tmp_path/'identity.js').write_bytes(content)
    job=((str(tmp_path),descriptor,list(validation.CAPABILITIES),True),bounds)
    if len(bounds)>1:
        with pytest.raises(ValueError,match='bounds hide'):validation._check_identity_page(job)
    else:
        entries,*_=validation._check_identity_page(job)
        assert entries==[tuple(row[key] for key in ('id','source_id','kind','page_id','data_path')) for row in rows]


@pytest.mark.parametrize('kind',['events','identities','samples','support_bands','gpu_activities'])
def test_raw_encoding_preserves_numeric_spelling_unicode_and_nonfinite_fallback(tmp_path,monkeypatch,kind):
    pytest.importorskip('msgspec');monkeypatch.setenv('OVPERF_PROFILE_FAST_JSON','1')
    values=[1.0,-0.0,float('nan'),float('inf'),1e20,1e-12,1<<100,
            {'nested':[None,True,False,'<&>λ\u2028']},'field name <&>']
    for value in values:
        rows=[{'id':str(i),'source_id':str(i),'value':value,'label':'<λ>&'} for i in range(300)]
        payload={'id':'page','schema':v3.PAGE_SCHEMA,'kind':kind,'entries':rows}
        serialized=[v3.safe_json(row) for row in rows]
        expected=v3._encode_page(payload,serialized)
        assert v3._encode_serialized_page({key:item for key,item in payload.items() if key!='entries'},serialized)==expected
    rows=[{'id':'a','extra':1},{'id':'b'}]
    payload={'id':'page','schema':v3.PAGE_SCHEMA,'kind':kind,'entries':rows}
    serialized=[v3.safe_json(row) for row in rows]
    assert v3._encode_serialized_page({k:v for k,v in payload.items() if k!='entries'},serialized)==v3._encode_page(payload,serialized)


def test_detail_order_uses_index_and_preserves_lane_metadata_source(tmp_path):
    store=v3.Store(tmp_path/'work.sqlite',{}, {},lambda phase:None)
    try:
        for i,(start,domain,name) in enumerate([(100,'z','earlier'),(200,'a','domain-first'),(200,'a','tie')]):
            store.insert('events',{'id':str(i),'source_id':str(i),'global_tid':'16777217',
                'start_ns':str(start),'end_ns':str(start+1),'domain_identity':domain,
                'thread_name':name,'nesting':'unknown'})
        store.index()
        store.db.execute('INSERT INTO selected(n,start,end) SELECT n,start,end FROM records')
        assert [row['id'] for row in store.detail_rows('events','16777217')]==['0','1','2']
        plan=' '.join(str(tuple(row)) for row in store.db.execute("EXPLAIN QUERY PLAN SELECT r.*,s.start AS cs,s.end AS ce,s.self FROM records r CROSS JOIN selected s ON s.n=r.n WHERE kind='events' AND lane='16777217' ORDER BY r.start,r.end,r.n"))
        assert 'USE TEMP B-TREE FOR ORDER BY' not in plan
        first=store.db.execute("SELECT payload FROM records INDEXED BY nesting_order CROSS JOIN selected USING(n) WHERE lane='16777217' AND kind='events' LIMIT 1").fetchone()[0]
        assert json.loads(first)['thread_name']=='domain-first'
    finally:
        store.db.rollback();store.db.execute("PRAGMA temp_store_directory=''");store.db.close()


@pytest.mark.parametrize('value',[1,1.0,-0.0,float('nan'),float('inf'),1<<100,
    None,True,'<λ>&\u2028',{'nested':[1]},[1,2]])
def test_column_size_scalar_proof_preserves_reference_and_rejects_wrong_sizes(value,monkeypatch):
    pytest.importorskip('msgspec')
    monkeypatch.setenv('OVPERF_PROFILE_FAST_JSON','1')
    payload={'schema':v3.PAGE_SCHEMA,'kind':'events','id':'page',
        'entries':[['event',value] for _ in range(30)],'extra':{'value':1.0}}
    assert validation._columnar_page_size(payload)==validation._page_size(payload)
    columnar={**payload,'fields':['id','value']}
    expanded={**payload,'entries':[{'id':'event','value':value} for _ in range(30)]}
    descriptor={'decoded_size_bytes':validation._page_size(expanded)}
    actual=validation.decode_page(columnar,descriptor)
    assert validation._page_size(actual)==descriptor['decoded_size_bytes']
    descriptor['decoded_size_bytes']+=1
    with pytest.raises(ValueError,match='size'):
        validation.decode_page(columnar,descriptor)


@pytest.mark.parametrize('cache_size',[1,8*1024**2])
def test_compact_support_skips_only_reconstruction_for_cached_complete_templates(tmp_path,monkeypatch,cache_size):
    from ovperf.profile_common import _ByteCache
    store=v3.Store(tmp_path/'support.sqlite',{}, {},lambda phase:None)
    store._support_templates=_ByteCache(cache_size)
    try:
        for i in range(6):
            frames=[{'identity':f'frame-{i%2}-{depth}','complete':depth!=1,
                'label':'<λ>&','extra':{'values':[1.0,-0.0]}} for depth in range(4)]
            store.insert('samples',{'id':str(i),'source_id':str(i),'kind':'periodic-python',
                'global_tid':'16777217','timestamp_ns':str(10+i*3),'frames':frames})
        store.db.execute('INSERT INTO selected(n,start,end) SELECT n,start,end FROM records')
        window={'id':'window','start_ns':'0','end_ns':'100'}
        reference=[v3.safe_json(row) for row in store.support(window,'16777217')]
        calls=[];original=store.record
        def record(row):calls.append(row['id']);return original(row)
        monkeypatch.setattr(store,'record',record)
        compact=list(store.support(window,'16777217',prepare=True,compact=True))
        assert [row.raw for row in compact]==reference
        assert calls==(['0','1'] if cache_size>1 else [str(i) for i in range(6)])
        assert store._support_templates.bytes<=cache_size
    finally:
        store.db.rollback();store.db.execute("PRAGMA temp_store_directory=''");store.db.close()


@pytest.mark.parametrize('fail_validation',[False,True])
def test_disposable_scratch_released_before_validation_and_failure_preserves_output(tmp_path,monkeypatch,fail_validation):
    path=tmp_path/'capture.sqlite'
    with sqlite3.connect(path) as db:
        db.executescript("""CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,
            globalTid INTEGER,textId INTEGER,domainId INTEGER,text TEXT,eventId INTEGER PRIMARY KEY);
            CREATE TABLE PROCESSES(globalPid INTEGER,pid INTEGER,name TEXT);
            INSERT INTO PROCESSES VALUES(16777216,1,'python');
            INSERT INTO NVTX_EVENTS VALUES(100,200,59,16777217,NULL,0,'parent',1),
                (110,190,59,16777217,NULL,0,'child',2);""")
    original_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    original=validation._validate_bundle
    def validate(root,manifest,**options):
        assert not (options['temp_dir']/'analysis.sqlite').exists()
        return False if fail_validation else original(root,manifest,**options)
    monkeypatch.setattr(validation,'_validate_bundle',validate)
    hashes=[]
    for mode in ['delete','off']:
        monkeypatch.setenv('OVPERF_PROFILE_SCRATCH_JOURNAL',mode)
        output=tmp_path/('bundle-'+mode);output.mkdir();(output/'index.html').write_text('previous valid view')
        if fail_validation:
            with pytest.raises(ValueError,match='completion validation'):
                v3._build_sqlite(path,output,options=v3._SQLiteBuildOptions(source={},process='16777216',start_ns=100,end_ns=200))
            assert (output/'index.html').read_text()=='previous valid view'
        else:
            v3._build_sqlite(path,output,options=v3._SQLiteBuildOptions(source={},process='16777216',start_ns=100,end_ns=200))
            hashes.append(json.loads((output/'complete.json').read_text())['resource_integrity'])
        assert not list(tmp_path.glob('.hot-path-v3-*'))
        assert hashlib.sha256(path.read_bytes()).hexdigest()==original_hash
    if not fail_validation:assert hashes[0]==hashes[1]


@pytest.mark.parametrize('failure',['transient','persistent','permission','cancel','time'])
def test_scratch_sharing_violation_keeps_cleanup_bounded_and_output_atomic(tmp_path,monkeypatch,failure):
    path=tmp_path/'capture.sqlite'
    with sqlite3.connect(path) as db:
        db.executescript("""CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,
            globalTid INTEGER,textId INTEGER,text TEXT);
            CREATE TABLE PROCESSES(globalPid INTEGER,pid INTEGER,name TEXT);
            INSERT INTO PROCESSES VALUES(16777216,1,'python');
            INSERT INTO NVTX_EVENTS VALUES(100,200,59,16777217,NULL,'parent');""")
    original_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    output=tmp_path/'bundle';output.mkdir();(output/'index.html').write_text('previous valid view')
    error=PermissionError('injected sharing violation')
    error.winerror=5 if failure=='permission' else 32
    cancelled=RuntimeError('owner cancelled scratch release')
    closed=[];attempts=[];validated=[];clock=[]
    close=v3._close_scratch
    def close_scratch(db):
        close(db)
        closed.append(db)
    monkeypatch.setattr(v3,'_close_scratch',close_scratch)
    unlink=Path.unlink
    def advance(seconds):clock[0]+=seconds
    def remove(scratch,*args,**kwargs):
        if scratch.name=='analysis.sqlite':
            with pytest.raises(sqlite3.ProgrammingError,match='closed'):
                closed[-1].execute('SELECT 1')
            attempts.append(scratch)
            if not clock:
                clock.append(v3.time.monotonic())
                monkeypatch.setattr(v3,'time',SimpleNamespace(monotonic=lambda:clock[0],sleep=advance))
                if failure=='time':advance(30)
            if failure!='transient' or len(attempts)<=2:raise error
        return unlink(scratch,*args,**kwargs)
    monkeypatch.setattr(Path,'unlink',remove)
    validate=validation._validate_bundle
    def check_validation(root,manifest,**options):
        assert not (options['temp_dir']/'analysis.sqlite').exists()
        validated.append(root)
        return validate(root,manifest,**options)
    monkeypatch.setattr(validation,'_validate_bundle',check_validation)
    def progress(usage):
        if failure=='cancel' and usage['phase']=='scratch_release':raise cancelled
    started=v3.time.monotonic()
    options=dict(source={},process='16777216',start_ns=100,end_ns=200,max_seconds=30,progress=progress)
    if failure=='transient':
        v3._build_sqlite(path,output,options=v3._SQLiteBuildOptions(**options))
        assert len(attempts)==3 and len(validated)==1
        assert (output/'complete.json').is_file()
    else:
        expected=RuntimeError if failure=='cancel' else ValueError if failure=='time' else PermissionError
        with pytest.raises(expected) as caught:v3._build_sqlite(path,output,options=v3._SQLiteBuildOptions(**options))
        if failure=='cancel':assert caught.value is cancelled
        elif failure=='time':assert 'processing-time limit' in str(caught.value)
        else:assert caught.value is error
        assert (output/'index.html').read_text()=='previous valid view'
        assert not validated
        if failure=='persistent':
            assert 1<len(attempts)<=102
            assert clock[0]-started<2
        else:assert len(attempts)==1
    assert hashlib.sha256(path.read_bytes()).hexdigest()==original_hash
    assert sorted(p.name for p in tmp_path.iterdir())==['bundle','capture.sqlite']


@pytest.mark.parametrize('cache_size',[1,8*1024**2])
@pytest.mark.parametrize('fast',[False,True])
def test_prepared_sample_pages_keep_frames_exact_and_cache_bounded(tmp_path,monkeypatch,cache_size,fast):
    from ovperf.profile_common import _ByteCache
    if fast:pytest.importorskip('msgspec')
    monkeypatch.setenv('OVPERF_PROFILE_FAST_JSON','1' if fast else '0')
    store=v3.Store(tmp_path/'samples.sqlite',{}, {},lambda phase:None)
    store._escaped_stacks=_ByteCache(cache_size)
    try:
        for i in range(6):
            frame={'identity':f'frame-{i%2}','complete':False,'label':'<λ>&\u2028',
                'values':[1.0,-0.0,float('nan'),float('inf'),1<<100,None],
                'integer_keys':{2:'two',10:'ten'},'nested':[{'value':'data'}]}
            store.insert('samples',{'id':str(i),'source_id':'source-'+str(i),'kind':'periodic-cpu',
                'global_tid':'16777217','timestamp_ns':str(10+i),'frames':[frame]})
        # Legacy sample payloads with inline frames retain their ordinary path.
        inline={'id':'inline','source_id':'inline','timestamp_ns':'30','lane_id':'16777217',
            'global_tid':'16777217','frames':[{'identity':'inline-frame'}]}
        store.db.execute(store._INSERT_RECORD,('inline','samples','16777216','16777217',30,31,None,None,None,None,v3.encoded(inline)))
        store.db.execute('INSERT INTO selected(n,start,end) SELECT n,start,end FROM records')
        reference=list(store.detail_rows('samples','16777217'))
        prepared=list(store.detail_rows('samples','16777217',prepare=True))
        assert [row.raw for row in prepared]==[v3.safe_json(row) for row in reference]
        assert store._escaped_stacks.bytes<=cache_size
        hashes=[]
        for name,rows in [('reference',reference),('prepared',prepared)]:
            (tmp_path/name).mkdir()
            pages=v3.Pages(tmp_path/name,8*1024**2,lambda phase:None)
            try:
                descriptor=pages.directory('samples',rows)
                hashes.append(pages.integrity)
                assert len(list(v3.read_directory(pages.root,descriptor)))==len(reference)
            finally:pages.close()
        assert hashes[0]==hashes[1]
    finally:
        store.db.rollback();store.db.execute("PRAGMA temp_store_directory=''");store.db.close()


@pytest.mark.parametrize('negative',[False,True])
@pytest.mark.parametrize('event_type',[59,59.0])
def test_native_sql_event_rows_preserve_clipping_text_and_custom_fallback(tmp_path,monkeypatch,negative,event_type):
    monkeypatch.setenv('OVPERF_PROFILE_NATIVE_BATCHES','0')
    path=tmp_path/'native.sqlite';tid=16777217
    with sqlite3.connect(path) as db:
        db.executescript("""CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType,
            globalTid INTEGER,endGlobalTid INTEGER,textId INTEGER,domainId INTEGER,text TEXT,eventId INTEGER);
            CREATE TABLE PROCESSES(globalPid INTEGER,pid INTEGER,name TEXT);
            INSERT INTO PROCESSES VALUES(16777216,1,'python');""")
        lower=-200 if negative else 0
        labels=['parent','child','<λ>&\u2028\u2029"\\'+''.join(chr(i) for i in range(32)),
            'async','unknown','literal \\u003c']
        data=[(lower-10,lower+200,event_type,tid,None,None,1,labels[0],1),
            (lower+10,lower+100,event_type,tid,None,None,1,labels[1],2),
            (lower+20,lower+30,event_type,tid,None,None,1,labels[2],3),
            (lower+40,lower+80,event_type,tid,tid+1,None,1,labels[3],4),
            (lower+60,lower+90,event_type,tid,None,None,None,labels[4],5),
            (lower+110,lower+150,event_type,tid,None,None,1,labels[5],6)]
        db.executemany('INSERT INTO NVTX_EVENTS VALUES(?,?,?,?,?,?,?,?,?)',data)
    store=v3.Store(tmp_path/'events.sqlite',{}, {'process':'16777216'},lambda phase:None)
    try:
        store.ingest(path);store.index()
        window={'id':'window','start_ns':str(lower),'end_ns':str(lower+160),'process':'16777216'}
        store.select(window)
        assert store._sql_event_emission==(type(event_type) is int)
        reference=[v3.safe_json(record) for record in store.detail_rows('events',str(tid))]
        prepared=list(store.detail_rows('events',str(tid),prepare=True))
        assert [record.raw if isinstance(record,(v3._SerializedRow,v3._PreparedRow)) else v3.safe_json(record)
                for record in prepared]==reference
        if not negative and type(event_type) is int:assert all(isinstance(r,v3._SerializedRow) for r in prepared)
        if negative:assert any(isinstance(r,dict) for r in prepared)
        store.insert('events',{'id':'custom','source_id':'custom','global_tid':str(tid),
            'start_ns':str(lower+120),'end_ns':str(lower+130),'label':'custom','attributes':{'value':1.0}})
        assert not store._sql_event_emission
    finally:
        store.db.rollback();store.db.execute("PRAGMA temp_store_directory=''");store.db.close()


def test_custom_augmentation_never_uses_native_schema_shortcut(tmp_path,monkeypatch):
    path=tmp_path/'capture.sqlite'
    with sqlite3.connect(path) as db:
        db.executescript("""CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,
            globalTid INTEGER,textId INTEGER,domainId INTEGER,text TEXT,eventId INTEGER PRIMARY KEY);
            INSERT INTO NVTX_EVENTS VALUES(100,200,59,16777217,NULL,0,'parent',1);""")
    def forbidden(self,lane):raise AssertionError('custom payload cannot use SQL shortcut')
    monkeypatch.setattr(v3.Store,'_prepared_events',forbidden)
    def augment(store,source):
        store.db.execute("UPDATE records SET payload=json_set(payload,'$.custom',1.5)")
    bundle=v3._build_sqlite(path,tmp_path/'bundle',options=v3._SQLiteBuildOptions(source={},start_ns=100,end_ns=200,augment=augment))
    assert validation.validate_bundle(bundle,json.loads((bundle/'manifest.json').read_text()))


@pytest.mark.parametrize('workers',[1,4])
def test_identity_sql_templates_preserve_aliases_order_and_page_bytes(tmp_path,monkeypatch,workers):
    monkeypatch.setenv('OVPERF_PROFILE_GENERATOR_WORKERS',str(workers))
    store=v3.Store(tmp_path/'identity.sqlite',{}, {},lambda phase:None)
    try:
        for i in range(150):
            page_id=f'page-{i:09d}';path=f'pages/{page_id}.js';kind='events' if i%2 else 'support_bands'
            page_n=store.db.execute('INSERT INTO identity_pages(id,path,kind) VALUES(?,?,?)',
                (page_id,path,kind)).lastrowid
            for j in range(24):
                identity=f'{j:04d}-{i:04d}-<λ>&\u2028\\"';source=None if j%2 else 'alias-'+identity
                store.db.execute('INSERT INTO identity_catalog VALUES(?,?,?)',(identity,source,page_n))
        store.db.execute('CREATE UNIQUE INDEX identity_catalog_order ON identity_catalog(id)')
        reference=[{'id':r['id'],'source_id':r['source'],'kind':r['kind'],
                    'page_id':r['page_id'],'data_path':r['path']}
            for r in store.db.execute('SELECT i.id,coalesce(i.source,i.id) AS source,p.kind,p.id AS page_id,p.path '
                'FROM identity_catalog i JOIN identity_pages p ON p.n=i.page ORDER BY i.id')]
        prepared=list(store.identities())
        assert [r.raw for r in prepared]==[v3.safe_json(r) for r in reference]
        assert all(r.record=={'id':expected['id']} for r,expected in zip(prepared,reference))
        hashes=[]
        for name,rows in [('reference',reference),('prepared',prepared)]:
            output=tmp_path/name;output.mkdir();pages=v3.Pages(output,8*1024**2,lambda phase:None)
            try:
                descriptor=pages.directory('identities',rows)
                assert list(v3.read_directory(output,descriptor))==reference
                hashes.append(pages.integrity)
            finally:pages.close()
        assert hashes[0]==hashes[1]
    finally:
        store.db.rollback();store.db.execute("PRAGMA temp_store_directory=''");store.db.close()


@pytest.mark.parametrize('boundary',[None,'nvtx:1','unselected-parent'])
@pytest.mark.parametrize('bounds',[(100,500),(175,400)])
def test_single_parent_join_preserves_self_and_phase_semantics(tmp_path,boundary,bounds):
    path=tmp_path/'capture.sqlite'
    with sqlite3.connect(path) as db:
        db.executescript("""CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,
            globalTid INTEGER,textId INTEGER,domainId INTEGER,text TEXT,eventId INTEGER PRIMARY KEY);
            INSERT INTO NVTX_EVENTS VALUES(100,500,59,16777217,NULL,0,'parent',1),
                (120,180,59,16777217,NULL,0,'left',2),
                (140,160,59,16777217,NULL,0,'nested',3),
                (175,225,59,16777217,NULL,0,'crossing',4),
                (250,350,59,16777217,NULL,0,'equal-a',5),
                (250,350,59,16777217,NULL,0,'equal-b',6),
                (270,310,59,16777217,NULL,0,'child',7),
                (320,370,59,16777217,NULL,NULL,'unknown',8);""")
    store=v3.Store(tmp_path/'work.sqlite',{}, {},lambda phase:None)
    try:
        store.ingest(path);store.index()
        # Missing parents retain the prior NOT EXISTS semantics, too.
        store.db.execute("UPDATE records SET parent='missing' WHERE id='nvtx:8'")
        window={'id':'window','start_ns':str(bounds[0]),'end_ns':str(bounds[1]),'boundary_source':boundary}
        store.select(window)
        selected={r[0] for r in store.db.execute('SELECT r.id FROM records r JOIN selected s USING(n)')}
        coverage={r[0]:(r[1],r[2]) for r in store.db.execute('SELECT parent,total,bad FROM child_coverage')}
        present=boundary in selected
        for row in store.db.execute('SELECT r.*,s.start AS cs,s.end AS ce,s.self,s.phase,s.zone_phase FROM records r JOIN selected s USING(n)'):
            total,bad=coverage.get(row['id'],(0,0))
            unknown=row['uncertain'] or bad or row['nesting'] in ('unknown','async','ambiguous')
            own=None if unknown else max(0,row['ce']-row['cs']-total)
            phase=int(row['nesting'] not in ('unknown','async','ambiguous') and
                (row['parent']==boundary if present else row['parent'] not in selected))
            assert (row['self'],row['phase'],row['zone_phase'])==(own,phase,phase)
    finally:
        store.db.rollback();store.db.execute("PRAGMA temp_store_directory=''");store.db.close()


@pytest.mark.parametrize('cache_size',[1,8*1024**2])
@pytest.mark.parametrize('fast',[False,True])
@pytest.mark.parametrize('window_id',['window:<λ>&\u2028\u2029"\\\n literal \\u003c',37])
def test_support_fragments_and_escaped_identity_components_preserve_every_byte(tmp_path,monkeypatch,cache_size,fast,window_id):
    from ovperf.profile_common import _ByteCache
    if fast:pytest.importorskip('msgspec')
    monkeypatch.setenv('OVPERF_PROFILE_FAST_JSON','1' if fast else '0')
    store=v3.Store(tmp_path/'support.sqlite',{}, {},lambda phase:None)
    store._support_templates=_ByteCache(cache_size)
    try:
        for i,identity in enumerate(['id:<λ>&\u2028\u2029"\\\n literal \\u003c',17,'ordinary']):
            frames=[{'identity':f'frame-{depth}','label':'<λ>&','complete':depth!=1,
                'values':[1.0,-0.0,float('nan'),float('inf'),1<<100]} for depth in range(12)]
            store.insert('samples',{'id':identity,'source_id':identity,'kind':'periodic-python',
                'global_tid':'16777217','timestamp_ns':str(10+i*3),'frames':frames})
        store.db.execute('INSERT INTO selected(n,start,end) SELECT n,start,end FROM records')
        window={'id':window_id,'start_ns':'0','end_ns':'100'}
        reference=[v3.safe_json(row) for row in store.support(window,'16777217')]
        for compact in [False,True]:
            prepared=list(store.support(window,'16777217',prepare=True,compact=compact))
            assert [row.raw for row in prepared]==reference
            assert store._support_templates.bytes<=cache_size
    finally:
        store.db.rollback();store.db.execute("PRAGMA temp_store_directory=''");store.db.close()


@pytest.mark.parametrize('domain',[1,None,1.0,'1'])
@pytest.mark.parametrize('event_type',[59,59.0])
def test_compact_native_metadata_restores_records_and_unusual_key_fallback(tmp_path,domain,event_type):
    path=tmp_path/'capture.sqlite'
    with sqlite3.connect(path) as db:
        db.executescript("""CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType,
            globalTid,endGlobalTid,textId INTEGER,domainId,text TEXT,rangeId,eventId);
            CREATE TABLE PROCESSES(globalPid INTEGER,pid INTEGER,name TEXT);
            INSERT INTO PROCESSES VALUES(16777216,1,'python');""")
        db.executemany('INSERT INTO NVTX_EVENTS VALUES(?,?,?,?,?,?,?,?,?,?)',[
            (0,1,75,16777217,None,None,domain,'domain:<λ>&',None,'domain'),
            (100,200,event_type,16777217,None,None,domain,'parent',None,'parent:<λ>&'),
            (110,190,event_type,16777217,None,None,domain,'nested','range:<λ>&','child'),
            (130,160,event_type,16777217,16777218,None,domain,'async',19.5,'async'),
            (140,150,event_type,None,None,None,domain,'unknown thread',None,None)])
    results=[]
    for compact in [False,True]:
        store=v3.Store(tmp_path/('work-'+str(compact)+'.sqlite'),{}, {},lambda phase:None)
        store._compact_event_storage=compact
        try:
            store.ingest(path);store.index()
            store.select({'id':'window','start_ns':'105','end_ns':'195'})
            expected=compact and type(event_type) is int and (domain is None or type(domain) is int)
            assert store._compact_events_active==expected
            records=list(store.detail_rows('events'))
            prepared=list(store.detail_rows('events',prepare=True))
            raw=[]
            for prepared_row in prepared:
                if isinstance(prepared_row,v3._ColumnBatch):
                    raw.extend(v3.safe_json(dict(zip(prepared_row.fields,json.loads(columns))))
                        for facts,columns in prepared_row.entries)
                else:
                    raw.append(prepared_row.raw if isinstance(prepared_row,(v3._PreparedRow,v3._SerializedRow))
                        else v3.safe_json(prepared_row))
            assert raw==[v3.safe_json(r) for r in records]
            results.append((raw,[tuple(r) for r in store.db.execute('SELECT * FROM zones ORDER BY key')]))
            if expected:
                row=store.db.execute("SELECT * FROM records WHERE id='nvtx:child'").fetchone()
                first=store.record(row);first['domain']='changed'
                assert store.record(row)['domain']!='changed'
                assert len(store._event_metadata.entries)<=4096
        finally:
            store.db.rollback();store.db.execute("PRAGMA temp_store_directory=''");store.db.close()
    assert results[0]==results[1]


def test_missing_compact_native_metadata_rejects_generation_and_preserves_output(tmp_path,monkeypatch):
    monkeypatch.setenv('OVPERF_PROFILE_COMPACT_EVENTS','1')
    path=tmp_path/'capture.sqlite'
    with sqlite3.connect(path) as db:
        db.executescript("""CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,
            globalTid INTEGER,textId INTEGER,domainId INTEGER,text TEXT,eventId INTEGER PRIMARY KEY);
            INSERT INTO NVTX_EVENTS VALUES(100,200,59,16777217,NULL,0,'parent',1);""")
    output=tmp_path/'bundle';output.mkdir();(output/'index.html').write_text('previous valid view')
    original=v3.Store.write
    def damaged(self,pages):
        assert self._compact_events_active
        self.db.execute('DELETE FROM event_metadata')
        return original(self,pages)
    monkeypatch.setattr(v3.Store,'write',damaged)
    with pytest.raises(ValueError,match='SQLite processing failed.*user-defined function'):
        v3._build_sqlite(path,output,options=v3._SQLiteBuildOptions(source={},start_ns=100,end_ns=200))
    assert (output/'index.html').read_text()=='previous valid view'
    assert not list(tmp_path.glob('.hot-path-v3-*'))


def test_compact_native_event_only_lanes_keep_thread_identity_and_bundle_hashes(tmp_path,monkeypatch):
    path=tmp_path/'capture.sqlite'
    with sqlite3.connect(path) as db:
        db.executescript("""CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,
            globalTid INTEGER,textId INTEGER,domainId INTEGER,text TEXT,eventId INTEGER PRIMARY KEY);
            INSERT INTO NVTX_EVENTS VALUES(100,300,59,16777217,NULL,0,'parent',1),
                (150,250,59,16777218,NULL,0,'other thread',2);""")
    hashes=[]
    for compact in ['0','1']:
        monkeypatch.setenv('OVPERF_PROFILE_COMPACT_EVENTS',compact)
        bundle=v3._build_sqlite(path,tmp_path/('bundle-'+compact),options=v3._SQLiteBuildOptions(source={},start_ns=100,end_ns=300))
        hashes.append(json.loads((bundle/'complete.json').read_text())['resource_integrity'])
    assert hashes[0]==hashes[1]


@pytest.mark.parametrize('workers',[1,4])
@pytest.mark.parametrize('fast',[False,True])
def test_direct_columns_keep_page_bytes_for_mixed_hints_and_small_tails(tmp_path,monkeypatch,workers,fast):
    if fast:pytest.importorskip('msgspec')
    monkeypatch.setenv('OVPERF_PROFILE_FAST_JSON','1' if fast else '0')
    monkeypatch.setenv('OVPERF_PROFILE_GENERATOR_WORKERS',str(workers))
    monkeypatch.setattr(v3,'PAGE_ROWS',2)
    records=[{'id':str(i),'source_id':'source:<λ>&\u2028\\"'+str(i),'kind':'events',
        'page_id':'source-page','data_path':'pages/source-page.js','extra':1.0} for i in range(7)]
    prepared=[]
    for i,record in enumerate(records):
        fields=tuple(sorted(record))
        if i in (2,5):fields=fields[::-1]
        row=v3._SerializedRow({'id':record['id']},v3.safe_json(record),fields,
                              v3.safe_json([record[key] for key in fields]))
        prepared.append(record if i==1 else row)
    hashes=[]
    for name,rows in [('reference',records),('prepared',prepared)]:
        output=tmp_path/name;output.mkdir();pages=v3.Pages(output,8*1024**2,lambda phase:None)
        try:
            descriptor=pages.directory('identities',rows)
            assert list(v3.read_directory(output,descriptor))==records
            hashes.append(pages.integrity)
        finally:pages.close()
    assert hashes[0]==hashes[1]


@pytest.mark.parametrize('workers',[1,4])
@pytest.mark.parametrize('compact_events',[False,True])
def test_compact_membership_preserves_complete_bundle_and_identity_order(tmp_path,monkeypatch,workers,compact_events):
    path=tmp_path/'capture.sqlite'
    with sqlite3.connect(path) as db:
        db.executescript("""CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,
            globalTid INTEGER,textId INTEGER,domainId INTEGER,text TEXT,eventId INTEGER PRIMARY KEY);
            INSERT INTO NVTX_EVENTS VALUES(100,900,59,16777217,NULL,0,'parent',1),
                (200,600,59,16777218,NULL,0,'other thread',2);
            CREATE TABLE COMPOSITE_EVENTS(id INTEGER PRIMARY KEY,start INTEGER,globalTid INTEGER,cpuCycles INTEGER);
            CREATE TABLE SAMPLING_CALLCHAINS(id INTEGER,stackDepth INTEGER,symbol INTEGER,module INTEGER);
            CREATE TABLE StringIds(id INTEGER PRIMARY KEY,value TEXT);
            INSERT INTO StringIds VALUES(1,'<λ>&function'),(2,'/lib.so');""")
        db.executemany('INSERT INTO COMPOSITE_EVENTS VALUES(?,?,16777217,1)',
            [(i,300+j*10) for j,i in enumerate([1,10,11,2,20,100])])
        db.executemany('INSERT INTO SAMPLING_CALLCHAINS VALUES(?,?,1,2)',
            [(i,depth) for i in [1,10,11,2,20,100] for depth in range(32)])
    monkeypatch.setattr(v3,'PAGE_ROWS',5)
    monkeypatch.setenv('OVPERF_PROFILE_GENERATOR_WORKERS',str(workers))
    monkeypatch.setenv('OVPERF_PROFILE_COMPACT_EVENTS','1' if compact_events else '0')
    hashes=[];plans=[]
    original=v3.Store.identities
    def inspect(self,**kwargs):
        if self._compact_catalog:
            assert self.db.execute('SELECT count(*) FROM identity_catalog').fetchone()[0]==0
            assert self.db.execute('SELECT count(*) FROM support_membership').fetchone()[0]==192
            plans.extend(r[3] for r in self.db.execute("EXPLAIN QUERY PLAN SELECT r.id,c.depth FROM records r INDEXED BY support_sample_order CROSS JOIN support_membership c ON c.sample=r.n WHERE r.kind='samples' ORDER BY r.id||':',c.depth"))
        return original(self,**kwargs)
    monkeypatch.setattr(v3.Store,'identities',inspect)
    for compact in ['0','1']:
        monkeypatch.setenv('OVPERF_PROFILE_COMPACT_CATALOG',compact)
        bundle=v3._build_sqlite(path,tmp_path/('bundle-'+compact),options=v3._SQLiteBuildOptions(source={},start_ns=100,end_ns=900))
        hashes.append(json.loads((bundle/'complete.json').read_text())['resource_integrity'])
    assert hashes[0]==hashes[1]
    assert any('support_sample_order' in plan for plan in plans)
    assert not any(plan=='USE TEMP B-TREE FOR ORDER BY' for plan in plans)


def test_compact_membership_keeps_escaped_ids_sources_and_lexical_depths(tmp_path):
    store=v3.Store(tmp_path/'work.sqlite',{}, {},lambda phase:None)
    try:
        store._compact_catalog=True;store._identity_window='window:<λ>&\u2028"\\'
        store.db.execute("CREATE INDEX support_sample_order ON records(id||':') WHERE kind='samples'")
        page=store.db.execute("INSERT INTO identity_pages VALUES(NULL,'page','pages/page.js','support_bands')").lastrowid
        reference=[]
        for identity in ['a','a0','a:','α','α0']:
            store.insert('samples',{'id':identity,'source_id':'source:'+identity,'timestamp_ns':'1','frames':[]})
            n=store.db.execute('SELECT n FROM records WHERE id=?',(identity,)).fetchone()[0]
            for depth in range(111):
                store.db.execute('INSERT INTO support_membership VALUES(?,?,?)',(n,str(depth),page))
                full=f"support:{store._identity_window}:{identity}:{depth}"
                reference.append({'id':full,'source_id':full,'data_path':'pages/page.js','page_id':'page','kind':'support_bands'})
        page=store.db.execute("INSERT INTO identity_pages VALUES(NULL,'direct','pages/direct.js','samples')").lastrowid
        store.db.execute('INSERT INTO record_membership SELECT n,? FROM records',(page,))
        reference.extend({'id':identity,'source_id':'source:'+identity,'data_path':'pages/direct.js','page_id':'direct','kind':'samples'} for identity in ['a','a0','a:','α','α0'])
        expected=sorted(reference,key=lambda r:r['id'])
        assert [row.raw for row in store.identities()]==[v3.safe_json(row) for row in expected]
    finally:
        store.db.rollback();store.db.execute("PRAGMA temp_store_directory=''");store.db.close()


def test_custom_augmentation_disables_compact_membership(tmp_path,monkeypatch):
    monkeypatch.setenv('OVPERF_PROFILE_COMPACT_CATALOG','1')
    path=tmp_path/'capture.sqlite'
    with sqlite3.connect(path) as db:
        db.executescript("CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,globalTid INTEGER,textId INTEGER,text TEXT); INSERT INTO NVTX_EVENTS VALUES(100,200,59,16777217,NULL,\'parent\');")
    def augment(store,sqlite):assert not store._compact_catalog
    v3._build_sqlite(path,tmp_path/'bundle',options=v3._SQLiteBuildOptions(source={},start_ns=100,end_ns=200,augment=augment))


@pytest.mark.parametrize('serialized',[None,[]])
def test_prepared_column_rows_require_matching_canonical_records(serialized):
    payload={'id':'page','kind':'identities','schema':v3.PAGE_SCHEMA,'entries':[]}
    with pytest.raises(ValueError,match='column row count mismatch'):
        v3._encode_page(payload,serialized,column_entries=(('id',),[b'["id"]']))


@pytest.mark.parametrize('executor',['process','thread'])
@pytest.mark.parametrize('workers',[1,4])
@pytest.mark.parametrize('mixed',[False,True])
def test_column_only_pages_preserve_reference_bytes_without_materializing_objects(tmp_path,monkeypatch,executor,workers,mixed):
    monkeypatch.setenv('OVPERF_PROFILE_PAGE_EXECUTOR',executor)
    monkeypatch.setenv('OVPERF_PROFILE_GENERATOR_WORKERS',str(workers))
    monkeypatch.setattr(v3,'PAGE_ROWS',2)
    rows=[{'id':str(i),'source_id':f'source:<λ>&\u2028"\\{i}',
        'kind':'events','page_id':'page','data_path':'pages/page.js'} for i in range(7)]
    prepared=[]
    for i,row in enumerate(rows):
        fields=tuple(sorted(row))
        if mixed and i in (2,3):fields=fields[::-1]
        prepared.append(row if mixed and i==1 else v3._ColumnRow({'id':row['id']},None,fields,v3.safe_json([row[key] for key in fields])))
    for row,expected in zip(prepared,rows):
        if isinstance(row,v3._ColumnRow):
            assert row.raw==v3.safe_json(expected)
            assert row.raw_size==len(row.raw)
    if not mixed:
        monkeypatch.setattr(v3._ColumnRow,'raw',property(lambda self:pytest.fail('proved pages must not materialize raw objects')))
    hashes=[]
    for name,values in [('reference',rows),('prepared',prepared)]:
        root=tmp_path/name;root.mkdir();pages=v3.Pages(root,8*1024**2,lambda phase:None)
        try:
            descriptor=pages.directory('identities',values)
            assert list(v3.read_directory(root,descriptor))==rows
            hashes.append(pages.integrity)
        finally:pages.close()
    assert hashes[0]==hashes[1]


def test_invalid_page_executor_rejects_before_work(tmp_path,monkeypatch):
    monkeypatch.setenv('OVPERF_PROFILE_PAGE_EXECUTOR','invalid')
    with pytest.raises(ValueError,match='page executor'):
        v3.Pages(tmp_path,1,lambda phase:None)


def test_column_only_expanded_size_is_checked():
    payload={'id':'page','kind':'identities','schema':v3.PAGE_SCHEMA,'entries':[]}
    fields=('id',);columns=[b'["id"]']
    with pytest.raises(ValueError,match='expanded column size mismatch'):
        v3._encode_column_page(payload,(fields,columns),0)


def test_column_only_record_page_limit_is_checked():
    payload={'id':'page','kind':'identities','schema':v3.PAGE_SCHEMA,'entries':[]}
    fields=('id',)
    columns=[v3.safe_json(['x'*(8*1024**2)])]
    with pytest.raises(ValueError,match='record/page limit'):
        v3._encode_column_page(payload,(fields,columns),len(columns[0])+v3._column_name_width(fields))


@pytest.mark.parametrize('multiple',[False,True])
def test_released_nesting_scratch_keeps_exact_lanes_and_all_resource_hashes(tmp_path,monkeypatch,multiple):
    path=tmp_path/'capture.sqlite'
    with sqlite3.connect(path) as db:
        db.executescript("""CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,
            globalTid INTEGER,textId INTEGER,domainId INTEGER,text TEXT,eventId INTEGER PRIMARY KEY);
            INSERT INTO NVTX_EVENTS VALUES(100,400,59,16777217,NULL,0,'parent',1),
                (110,350,59,16777217,NULL,1,'other domain',2),
                (150,250,59,16777218,NULL,0,'second thread',3);
            CREATE TABLE COMPOSITE_EVENTS(id INTEGER PRIMARY KEY,start INTEGER,globalTid INTEGER,cpuCycles INTEGER);
            INSERT INTO COMPOSITE_EVENTS VALUES(1,120,16777217,1),(2,200,16777218,1);
            CREATE TABLE SAMPLING_CALLCHAINS(id INTEGER,stackDepth INTEGER,symbol INTEGER,module INTEGER);
            CREATE TABLE StringIds(id INTEGER PRIMARY KEY,value TEXT);
            INSERT INTO StringIds VALUES(1,'function'),(2,'module');
            INSERT INTO SAMPLING_CALLCHAINS VALUES(1,0,1,2),(2,0,1,2);""")
        if multiple:
            db.execute("UPDATE NVTX_EVENTS SET text='ovphysx.delmia.measured.iteration' WHERE eventId=1")
            db.execute("INSERT INTO NVTX_EVENTS VALUES(500,700,59,16777217,NULL,0,'ovphysx.delmia.measured.iteration',4)")
    hashes=[];observed=[];original=v3.Store.write
    def inspect(self,pages):
        result=original(self,pages)
        exists=self.db.execute("SELECT count(*) FROM sqlite_master WHERE type='index' AND name='nesting_order'").fetchone()[0]
        observed.append((self._release_scratch_indexes,self._lane_first_active,exists))
        return result
    monkeypatch.setattr(v3.Store,'write',inspect)
    for enabled in ['0','1']:
        monkeypatch.setenv('OVPERF_PROFILE_RELEASE_SCRATCH_INDEXES',enabled)
        bundle=v3._build_sqlite(path,tmp_path/('bundle-'+enabled),options=v3._SQLiteBuildOptions(source={},**({} if multiple else {'start_ns':100,'end_ns':400})))
        hashes.append(json.loads((bundle/'complete.json').read_text())['resource_integrity'])
    assert hashes[0]==hashes[1]
    assert observed[0]==(False,False,1)
    assert observed[1]==(True,not multiple,int(multiple))


@pytest.mark.parametrize('second_fields',[('id',),('id','extra'),('extra','id'),('id','id')])
def test_column_layout_changes_within_page_keep_reference_bytes(tmp_path,monkeypatch,second_fields):
    monkeypatch.setenv('OVPERF_PROFILE_GENERATOR_WORKERS','1')
    monkeypatch.setenv('OVPERF_PROFILE_FAST_JSON','1')
    monkeypatch.setattr(v3,'PAGE_ROWS',10)
    first={'extra':'<λ>&','id':'1'}
    values={'extra':'<frame>','id':'2'}
    second=dict(zip(second_fields,[values[k] for k in second_fields]))
    prepared=[v3._ColumnRow({'id':'1'},None,tuple(sorted(first)),v3.safe_json([first[k] for k in sorted(first)])),
        v3._ColumnRow({'id':'2'},None,second_fields,v3.safe_json([values[k] for k in second_fields]))]
    maps=[]
    for label,rows in [('reference',[first,second]),('prepared',prepared)]:
        root=tmp_path/label;root.mkdir();pages=v3.Pages(root,8*1024**2,lambda phase:None)
        try:
            directory=pages.directory('identities',rows)
            assert list(v3.read_directory(root,directory))==[first,second]
            maps.append(pages.integrity)
        finally:pages.close()
    assert maps[0]==maps[1]


@pytest.mark.parametrize('kind',['identities','events'])
@pytest.mark.parametrize('executor',['process','thread'])
@pytest.mark.parametrize('workers',[1,4])
@pytest.mark.parametrize('shape',['full','partial','oversized','mixed','reversed','callback','empty'])
def test_bounded_column_batches_keep_exact_boundaries_directories_and_callbacks(tmp_path,monkeypatch,kind,executor,workers,shape):
    from itertools import islice
    monkeypatch.setenv('OVPERF_PROFILE_FAST_JSON','1')
    monkeypatch.setenv('OVPERF_PROFILE_GENERATOR_WORKERS',str(workers))
    monkeypatch.setenv('OVPERF_PROFILE_PAGE_EXECUTOR',executor)
    monkeypatch.setattr(v3,'PAGE_ROWS',3)
    monkeypatch.setattr(v3,'DIRECTORY_FANOUT',2)
    if shape=='oversized':monkeypatch.setattr(v3,'PAGE_BYTES',8192)
    rows=[{'id':str(i),'source_id':('x'*2800 if shape=='oversized' else '<λ>&\u2028')+str(i),
        'kind':'events','page_id':'page','data_path':'pages/page.js'} for i in range(20)] if shape!='empty' else []
    if kind=='events':
        rows=[{'id':r['id'],'source_id':r['source_id'],'start_ns':str(100+i),
               'end_ns':str(200+i),'depth':i%3,'parent_id':None} for i,r in enumerate(rows)]
    fields=tuple(sorted(rows[0])) if rows else ('id',)
    if shape=='reversed':fields=fields[::-1]
    facts=[({'id':row['id'],'source_id':row['source_id'],'start_ns':int(row['start_ns']),
             'end_ns':int(row['end_ns']),'_scratch_n':i} if kind=='events' else row['id'])
            for i,row in enumerate(rows)]
    pairs=[(fact,v3.safe_json([row[key] for key in fields])) for fact,row in zip(facts,rows)]
    reference=[v3._ColumnRow(identity if isinstance(identity,dict) else {'id':identity},None,fields,column) for identity,column in pairs]
    if shape=='mixed':reference[9]=rows[9]
    def batches():
        if shape=='empty':
            yield v3._ColumnBatch(fields,[])
            return
        position=0;cut=2 if shape=='partial' else 3
        while position<len(pairs):
            if shape=='mixed' and position==9:
                yield rows[9];position+=1;continue
            part=pairs[position:position+cut];position+=len(part)
            yield v3._ColumnBatch(fields,part)
    maps=[];callbacks=[]
    for name,values in [('reference',reference),('batched',batches())]:
        monkeypatch.setenv('OVPERF_PROFILE_COLUMN_BATCHES','1' if name=='batched' else '0')
        monkeypatch.setenv('OVPERF_PROFILE_NATIVE_BATCHES','1' if name=='batched' else '0')
        root=tmp_path/name;root.mkdir();pages=v3.Pages(root,64*1024**2,lambda phase:None);calls=[]
        def on_page(descriptor,records):calls.append((descriptor,[dict(row) for row in records]))
        try:
            directory=pages.directory(kind,values,on_page=on_page if shape=='callback' or kind=='events' else None)
            assert list(v3.read_directory(root,directory))==rows
            maps.append((directory,pages.integrity));callbacks.append(calls)
        finally:pages.close()
    assert maps[0]==maps[1]
    assert callbacks[0]==callbacks[1]


@pytest.mark.parametrize('compact',[False,True])
@pytest.mark.parametrize('shape',['ordinary','negative','large'])
def test_native_batch_producer_preserves_complete_evidence_and_scratch_membership(tmp_path,monkeypatch,compact,shape):
    monkeypatch.setenv('OVPERF_PROFILE_FAST_JSON','1')
    monkeypatch.setenv('OVPERF_PROFILE_GENERATOR_WORKERS','4')
    monkeypatch.setenv('OVPERF_PROFILE_PAGE_EXECUTOR','thread')
    monkeypatch.setenv('OVPERF_PROFILE_COMPACT_EVENTS','1' if compact else '0')
    monkeypatch.setenv('OVPERF_PROFILE_COMPACT_CATALOG','1' if compact else '0')
    monkeypatch.setattr(v3,'PAGE_ROWS',5)
    monkeypatch.setattr(v3,'DIRECTORY_FANOUT',2)
    path=tmp_path/'capture.sqlite'
    origin=-1000 if shape=='negative' else 1000
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE PROCESSES(globalPid INTEGER,pid INTEGER,name TEXT)')
        db.execute("INSERT INTO PROCESSES VALUES(16777216,1,'python')")
        db.execute('CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,globalTid INTEGER,textId INTEGER,domainId INTEGER,text TEXT,eventId INTEGER PRIMARY KEY)')
        db.executemany('INSERT INTO NVTX_EVENTS VALUES(?,?,59,16777217,NULL,0,?,?)',
            ((origin+i*20,origin+i*20+10,('雪'*1000000 if shape=='large' and i==9 else f'zone {i} <λ>&\u2028'),i) for i in range(40)))
    maps=[]
    for enabled in ['0','1']:
        monkeypatch.setenv('OVPERF_PROFILE_NATIVE_BATCHES',enabled)
        output=v3._build_sqlite(path,tmp_path/enabled,options=v3._SQLiteBuildOptions(source={'sha256':'a'*64},
            process='16777216',start_ns=origin,end_ns=origin+801,max_seconds=120,max_output_bytes=64*1024**2))
        complete=json.loads((output/'complete.json').read_text())
        maps.append(complete['resource_integrity'])
        manifest=json.loads((output/'manifest.json').read_text())
        assert v3.validate_bundle(output,manifest)
    assert maps[0]==maps[1]
