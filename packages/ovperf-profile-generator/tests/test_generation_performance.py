# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lossless streaming and hash-bound export reuse regressions."""
import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from ovperf import hot_path, hot_path_v3
from ovperf.profile_generator import generate_bundle


def test_streamed_support_preserves_lane_source_midpoints_and_gaps(tmp_path):
    store=hot_path_v3.Store(tmp_path/'work.sqlite',{}, {},lambda phase:None)
    base=(1<<63)-10_000_000
    frame={'identity':'f','label':'f','complete':False}
    rows=[('cpu-a',base+100,16777217,'periodic-cpu'),
          ('python-a',base+200,16777217,'periodic-python'),
          ('cpu-b',base+500,16777217,'periodic-cpu'),
          ('python-b',base+800,16777217,'periodic-python'),
          ('cpu-gap',base+4_000_000,16777217,'periodic-cpu'),
          ('other',base+300,16777218,'periodic-cpu')]
    try:
        for identity,ts,tid,kind in rows:
            store.insert('samples',{'id':identity,'source_id':identity,'global_tid':tid,
                'kind':kind,'timestamp_ns':str(ts),'frames':[frame]})
        store.db.execute('INSERT INTO selected(n,start,end) SELECT n,start,end FROM records')
        window={'id':'w','start_ns':str(base),'end_ns':str(base+5_000_000)}
        bands=list(store.support(window,'16777217'))
        by_sample={b['sample_ids'][0]:b for b in bands}
        assert set(by_sample)=={'cpu-a','cpu-b','cpu-gap','python-a','python-b'}
        assert by_sample['cpu-a']['end_ns']==str(base+300)
        assert by_sample['cpu-b']['start_ns']==str(base+300)
        assert by_sample['cpu-b']['end_ns']==str(base+1_000_500)
        assert by_sample['cpu-gap']['start_ns']==str(base+3_000_000)
        assert by_sample['python-a']['end_ns']==str(base+500)
        assert by_sample['python-b']['start_ns']==str(base+500)
        assert all(b['prefix']==['f'] and b['prefix_complete'] is False for b in bands)
        assert all(b['id']==f"support:w:{b['sample_ids'][0]}:0" for b in bands)
        assert not store.db.execute("SELECT 1 FROM records WHERE kind='support_bands'").fetchone()
    finally:
        store.db.execute("PRAGMA temp_store_directory=''")
        store.db.close()


def export_inputs(tmp_path):
    report=tmp_path/'capture.nsys-rep';report.write_bytes(b'native evidence')
    database=tmp_path/'capture.sqlite'
    with sqlite3.connect(database) as db:
        db.executescript('''CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,
            globalTid INTEGER,textId INTEGER,domainId INTEGER,text TEXT,eventId INTEGER PRIMARY KEY);
            CREATE TABLE StringIds(id INTEGER PRIMARY KEY,value TEXT);
            CREATE TABLE PROCESSES(globalPid INTEGER,pid INTEGER,name TEXT);
            INSERT INTO PROCESSES VALUES(16777216,1,'python');
            INSERT INTO NVTX_EVENTS VALUES(100,200,59,16777217,NULL,0,'work',1);''')
    metadata={'schema':'ovperf-nsys-sqlite-export-v1','include_json':True,
        'source_sha256':hashlib.sha256(report.read_bytes()).hexdigest(),
        'sqlite_sha256':hashlib.sha256(database.read_bytes()).hexdigest()}
    provenance=tmp_path/'export.json';provenance.write_text(json.dumps(metadata))
    return report,database,provenance,metadata


def test_reused_export_generates_valid_bundle_without_exporting(tmp_path,monkeypatch):
    report,database,provenance,metadata=export_inputs(tmp_path)
    monkeypatch.setenv('OVPERF_HOT_PATH_V3_READERS','ovperf,dashboard-agent')
    monkeypatch.setattr(hot_path,'_export_sqlite',lambda *a,**k:pytest.fail('duplicate export'))
    output=generate_bundle(report,bundle_version=3,sqlite_export=database,
        sqlite_export_provenance=provenance,process='16777216',start_ns=100,end_ns=300)
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['source']['sha256']==metadata['source_sha256']
    assert hot_path_v3.validate_bundle(output,manifest)
    assert hashlib.sha256(database.read_bytes()).hexdigest()==metadata['sqlite_sha256']


@pytest.mark.parametrize('damage',['source','export','json','pair'])
def test_reused_export_rejects_mismatched_provenance(tmp_path,monkeypatch,damage):
    report,database,provenance,metadata=export_inputs(tmp_path)
    monkeypatch.setenv('OVPERF_HOT_PATH_V3_READERS','ovperf,dashboard-agent')
    if damage=='source': metadata['source_sha256']='0'*64
    if damage=='export': metadata['sqlite_sha256']='0'*64
    if damage=='json': metadata['include_json']=False
    provenance.write_text(json.dumps(metadata))
    options={'sqlite_export':database,'sqlite_export_provenance':provenance}
    if damage=='pair': options.pop('sqlite_export_provenance')
    with pytest.raises(hot_path.HotPathError):
        hot_path.generate_hot_path_bundle(report,bundle_version=3,**options)
    assert not Path(str(report)+'.hot-path').exists()


def test_changed_reused_export_preserves_previous_completed_bundle(tmp_path,monkeypatch):
    report,database,provenance,_=export_inputs(tmp_path)
    monkeypatch.setenv('OVPERF_HOT_PATH_V3_READERS','ovperf,dashboard-agent')
    options=dict(bundle_version=3,sqlite_export=database,sqlite_export_provenance=provenance,
        process='16777216',start_ns=100,end_ns=300)
    output=generate_bundle(report,**options)
    original=(output/'complete.json').read_bytes()
    changed = False
    def changed_export(usage):
        nonlocal changed
        if usage['phase'] == 'output' and not changed:
            with database.open('ab') as source:source.write(b'changed-export')
            changed = True
    from contextlib import contextmanager
    progress_status = hot_path_v3.progress_status
    @contextmanager
    def observe(*args, **kwargs):
        with progress_status(*args, **kwargs) as progress:
            def callback(usage):
                progress(usage)
                changed_export(usage)
            yield callback
    monkeypatch.setattr(hot_path_v3,'progress_status',observe)
    with pytest.raises(ValueError,match='SQLite export changed during generation'):
        # Change the request so matching-bundle reuse cannot bypass the mutation.
        generate_bundle(report,**{**options,'end_ns':301})
    assert (output/'complete.json').read_bytes()==original


def test_sample_scratch_shares_lossless_stacks_without_changing_records(tmp_path):
    store=hot_path_v3.Store(tmp_path/'work.sqlite',{}, {},lambda phase:None)
    frames=[{'identity':f'frame-{i}','symbol':'function '+('λ'*200),
             'module_identity':'/private/build/'+('library/'*80),'label':str(i),
             'unresolved':False,'source':{'line':i}} for i in range(30)]
    try:
        for i in range(1000):
            store.insert('samples',{'id':str(i),'kind':'periodic-cpu','global_tid':16777217,
                         'timestamp_ns':str(i+1),'frames':frames})
        store.db.commit()
        assert store.db.execute('SELECT count(*) FROM sample_stacks').fetchone()[0]==1
        assert store.db.execute("SELECT count(*) FROM records WHERE json_extract(payload,'$.frames') IS NOT NULL").fetchone()[0]==0
        restored=[store.record(row) for row in store.db.execute('SELECT * FROM records ORDER BY n')]
        assert [r['timestamp_ns'] for r in restored]==[str(i+1) for i in range(1000)]
        assert all(r['frames']==frames and '_scratch_stack' not in r for r in restored)
        # Prevent silently reintroducing one large stack copy per sample.
        assert (tmp_path/'work.sqlite').stat().st_size < len(hot_path_v3.encoded(frames).encode())*1000//50
        assert frames[0]['source']=={'line':0}
    finally:
        store.db.execute("PRAGMA temp_store_directory=''");store.db.close()


@pytest.mark.parametrize('indexed',[False,True])
@pytest.mark.parametrize('strings_indexed',[False,True])
def test_native_scratch_scopes_samples_and_preserves_string_and_unwind_metadata(tmp_path,indexed,strings_indexed):
    report,database,_,_=export_inputs(tmp_path)
    with sqlite3.connect(database) as db:
        db.executescript('''
          CREATE TABLE COMPOSITE_EVENTS(id INTEGER,start INTEGER,globalTid INTEGER,cpuCycles INTEGER);
          CREATE TABLE SAMPLING_CALLCHAINS(id INTEGER,stackDepth INTEGER,symbol INTEGER,module INTEGER,
              unresolved INTEGER,specialEntry INTEGER,originalIP INTEGER,unwindMethod INTEGER);
          CREATE TABLE ENUM_STACK_UNWIND_METHOD(id INTEGER,name TEXT,label TEXT);
          INSERT INTO ENUM_STACK_UNWIND_METHOD VALUES(1,'dwarf','DWARF');
          INSERT INTO PROCESSES VALUES(33554432,2,'other');
          INSERT INTO StringIds VALUES(10,'native function'),(11,'/exact/build/libnative.so');
          INSERT INTO COMPOSITE_EVENTS VALUES(1,110,16777217,1),(2,120,33554433,1),
              (3,300,16777217,1),(4,130,16777217,0),(5,150,16777217,1);
        ''')
        # A large excluded stack must not be staged alongside the selected sample.
        db.executemany('INSERT INTO SAMPLING_CALLCHAINS VALUES(?,?,?,?,?,?,?,?)',
            [(1,0,10,11,0,0,4660,1),(5,0,10,11,0,0,4660,1)]+
            [(2,i,10,11,0,0,4660,1) for i in range(20000)]+
            [(3,0,10,11,0,0,9999,1),(4,0,10,11,0,0,8888,1)])
    if not strings_indexed:
        with sqlite3.connect(database) as db:
            db.executescript('ALTER TABLE StringIds RENAME TO prior_strings; CREATE TABLE StringIds(id INTEGER,value TEXT); INSERT INTO StringIds SELECT * FROM prior_strings; DROP TABLE prior_strings;')
    if indexed:
        with sqlite3.connect(database) as db:
            db.execute('CREATE UNIQUE INDEX chain_lookup ON SAMPLING_CALLCHAINS(id,stackDepth)')
    store=hot_path_v3.Store(tmp_path/'work.sqlite',{},
        {'process':'16777216','start_ns':100,'end_ns':200},lambda phase:None)
    queries=[];store.db.set_trace_callback(queries.append)
    try:
        store.ingest(database)
        samples=[store.record(r) for r in store.db.execute("SELECT * FROM records WHERE kind='samples' ORDER BY start")]
        assert [s['source_id'] for s in samples]==['1','5']
        assert store.metadata['exclusions']['scheduling_events']==1
        assert any('CREATE TABLE callchain_frames' in q for q in queries)==(not (indexed and strings_indexed))
        assert {'native_staging','native_samples','python_samples'}<=store.timings.keys()
        assert samples[0]['frames']==samples[1]['frames']
        frame=samples[0]['frames'][0]
        assert frame['symbol']=='native function' and frame['module_identity']=='/exact/build/libnative.so'
        assert frame['unwind_method']=='DWARF' and frame['ip']=='0x1234'
        assert store.db.execute('SELECT count(*) FROM sample_stacks').fetchone()[0]==1
        assert not {'callchain_frames','frame_strings','native_sample_ids'} & hot_path_v3._tables(store.db).keys()
        store.db.commit()
        assert (tmp_path/'work.sqlite').stat().st_size < 512*1024
    finally:
        store.db.execute("PRAGMA temp_store_directory=''");store.db.close()


@pytest.mark.parametrize('kind',['samples','events'])
def test_directory_reuses_escaped_rows_byte_identically(tmp_path,kind,monkeypatch):
    original=hot_path_v3.Pages.page
    def legacy(self,payload,count,first='',last='',serialized_entries=None,column_entries=None,expanded_entry_size=None):
        return original(self,payload,count,first,last)
    rows=[{'id':str(i),'label':'<script>& \u2028 λ','start_ns':str(i),'end_ns':str(i+1)} for i in range(10)]
    roots=[tmp_path/'optimized',tmp_path/'legacy']
    descriptors=[]
    for root in roots:
        root.mkdir()
        pages=hot_path_v3.Pages(root,10**7,lambda phase:None)
        descriptors.append(pages.directory(kind,rows))
        monkeypatch.setattr(hot_path_v3.Pages,'page',legacy)
    assert descriptors[0]==descriptors[1]
    assert {p.name:p.read_bytes() for p in (roots[0]/'pages').iterdir()}=={
        p.name:p.read_bytes() for p in (roots[1]/'pages').iterdir()}


def test_stack_cache_eviction_is_bounded():
    cache=hot_path_v3._ByteCache(maximum=1024)
    for i in range(100):
        cache.put(str(i),b'x'*100)
        assert cache.bytes<=1024
    assert cache.get('0') is None and cache.get('99')==b'x'*100
    cache.put('oversized',b'x'*2048)
    assert cache.get('oversized') is None


def test_stack_reconstruction_is_detached(tmp_path):
    store=hot_path_v3.Store(tmp_path/'work.sqlite',{}, {},lambda phase:None)
    try:
        store.insert('samples',{'id':'s','timestamp_ns':'1','frames':[{'identity':'frame','line':1}]})
        row=store.db.execute('SELECT * FROM records').fetchone()
        store.record(row)['frames'][0]['line']=999
        assert store.record(row)['frames'][0]['line']==1
        store._stack_ids=hot_path_v3._ByteCache(maximum=1)
        store._stack_bytes=hot_path_v3._ByteCache(maximum=1)
        assert store.record(row)['frames'][0]['line']==1
    finally:
        store.db.execute("PRAGMA temp_store_directory=''");store.db.close()


def test_python_frame_cache_keeps_incomplete_annotations_sample_local(tmp_path):
    with sqlite3.connect(tmp_path/'python.sqlite') as db:
        db.executescript("CREATE TABLE StringIds(id INTEGER PRIMARY KEY,value TEXT); CREATE TABLE NVTX_EVENTS(eventId INTEGER,start INTEGER,globalTid INTEGER,domainId INTEGER,eventType INTEGER,text TEXT,jsonText TEXT);")
        db.executemany('INSERT INTO StringIds VALUES(?,?)',[(1,'function'),(2,'file.py')])
        db.execute("INSERT INTO NVTX_EVENTS VALUES(0,0,16777217,1,75,'Python Periodic Sampling',NULL)")
        for i,count in enumerate([2,1]):
            raw=json.dumps({'Python Periodic Sampling':{'Frames count':count,'Frames':[{'Function':1,'File':2,'Line':3}]}})
            db.execute('INSERT INTO NVTX_EVENTS VALUES(?,?,16777217,1,34,NULL,?)',(i+1,100+i,raw))
        rows=list(hot_path._iter_python_samples(db,hot_path_v3._tables(db),None,None,None,{}))
    assert rows[0]['frames'][0]['complete'] is False
    assert rows[1]['frames'][0]['complete'] is True
    assert rows[0]['frames'][0] is not rows[1]['frames'][0]


@pytest.mark.parametrize('cache_bytes,cache_entries', [(1024**2,1024),(1024,1),(1,1)])
def test_nesting_cache_and_spill_preserve_ambiguity_and_parents(tmp_path,monkeypatch,cache_bytes,cache_entries):
    original=hot_path_v3._NestingStack
    stacks=[]
    def bounded(db,flush):
        stack=original(db,flush,maximum=cache_bytes,entries=cache_entries)
        stacks.append(stack)
        return stack
    monkeypatch.setattr(hot_path_v3,'_NestingStack',bounded)
    store=hot_path_v3.Store(tmp_path/'work.sqlite',{}, {},lambda phase:None)
    rows=[('root',0,100),('outer',1,9),('inner',2,8),('leaf',3,4),
          ('equal-a',10,20),('equal-b',10,20),('equal-child',11,12),
          ('cross-a',30,40),('cross-b',35,45)]
    try:
        for identity,start,end in rows:
            store.insert('events',{'id':identity,'source_id':identity,'global_tid':'16777217',
                'start_ns':str(start),'end_ns':str(end),'nesting':'inferred','domain_identity':'d'})
        store.index()
        observed={r['id']:(r['parent'],r['depth'],r['nesting'],r['uncertain'])
            for r in store.db.execute('SELECT * FROM records')}
        assert observed=={
            'root':(None,0,'inferred',1),'outer':('root',1,'inferred',0),
            'inner':('outer',2,'inferred',0),'leaf':('inner',3,'inferred',0),
            'equal-a':('root',1,'ambiguous',1),'equal-b':(None,0,'ambiguous',0),
            'equal-child':('equal-b',1,'inferred',0),
            'cross-a':('root',1,'ambiguous',0),'cross-b':('root',1,'ambiguous',0)}
        assert stacks[0].bytes<=cache_bytes
        assert len(stacks[0].tail)<=cache_entries
    finally:
        store.db.execute("PRAGMA temp_store_directory=''");store.db.close()


def test_keyset_window_iteration_preserves_tied_rows(tmp_path):
    store=hot_path_v3.Store(tmp_path/'work.sqlite',{}, {},lambda phase:None)
    try:
        for name in ['b','a','d','c']:
            store.db.execute('INSERT INTO windows(id,start,end,ordinal) VALUES(?,1,2,3)',(name,))
        expected=[r['id'] for r in store.db.execute('SELECT * FROM windows ORDER BY start,end,ordinal')]
        assert [r['id'] for r in store.window_rows()]==expected
    finally:
        store.db.execute("PRAGMA temp_store_directory=''");store.db.close()


@pytest.mark.parametrize('kind',['events','samples','identities'])
def test_parallel_pages_preserve_bytes_promotions_and_registration(tmp_path,monkeypatch,kind):
    monkeypatch.setattr(hot_path_v3,'PAGE_ROWS',2)
    monkeypatch.setattr(hot_path_v3,'DIRECTORY_FANOUT',2)
    rows=[{'id':f'{i:04d}','label':'<script>& \u2028 λ','start_ns':str(i),'end_ns':str(i+1)} for i in range(35)]
    outcomes=[]
    for workers in (1,4):
        monkeypatch.setenv('OVPERF_PROFILE_GENERATOR_WORKERS',str(workers))
        root=tmp_path/str(workers);root.mkdir()
        pages=hot_path_v3.Pages(root,10**7,lambda phase:None)
        registered=[]
        try:
            directory=pages.directory(kind,iter(rows),on_page=lambda d,r:registered.append((d,[x['id'] for x in r])))
            outcomes.append((directory,registered,pages.integrity,{p.name:p.read_bytes() for p in (root/'pages').iterdir()}))
        finally: pages.close()
        assert pages._executor is None
    assert outcomes[0]==outcomes[1]


def test_parallel_pages_apply_output_budget_and_close_workers(tmp_path,monkeypatch):
    monkeypatch.setenv('OVPERF_PROFILE_GENERATOR_WORKERS','2')
    pages=hot_path_v3.Pages(tmp_path,1,lambda phase:None)
    try:
        with pytest.raises(ValueError,match='output-size limit'):
            pages.directory('events',[{'id':'one'}])
    finally: pages.close()
    assert pages._executor is None


def test_binary_frame_cache_preserves_nested_values_and_detachment(tmp_path):
    store=hot_path_v3.Store(tmp_path/'work.sqlite',{}, {},lambda phase:None)
    frames=[{'identity':'frame','source':{'file':'λ.py','lines':[1,2]},'negative_zero':-0.0}]
    try:
        store.insert('samples',{'id':'s','timestamp_ns':'1','frames':frames})
        row=store.db.execute('SELECT * FROM records').fetchone()
        first=store.record(row);first['frames'][0]['source']['lines'].append(999)
        assert hot_path_v3.encoded(store.record(row)['frames'])==hot_path_v3.encoded(frames)
        store._frame_objects=hot_path_v3._ByteCache(maximum=1)
        assert hot_path_v3.encoded(store.record(row)['frames'])==hot_path_v3.encoded(frames)
        assert store._frame_objects.bytes<=1
    finally:
        store.db.execute("PRAGMA temp_store_directory=''");store.db.close()


@pytest.mark.parametrize('pid',[None,'16777216','33554432'])
@pytest.mark.parametrize('device_wide',[False,True])
def test_bulk_selection_matches_overlap_clipping_and_ownership(tmp_path,pid,device_wide):
    store=hot_path_v3.Store(tmp_path/'work.sqlite',{}, {},lambda phase:None)
    try:
        for name,tid,start,end in [('a','16777217',0,20),('b','33554433',20,30),('c','16777217',0,4)]:
            store.insert('events',{'id':name,'global_tid':tid,'label':name,'domain_identity':'domain',
                'start_ns':str(start),'end_ns':str(end),'nesting':'inferred'})
        store.insert('gpu_metrics',{'id':'metric','lane_id':'device','start_ns':'6','end_ns':'7'})
        store.index()
        extra=' AND r.pid IS NULL' if device_wide else ''
        expected=sorted((row['n'],max(5,row['start']),min(25,row['end'])) for row in store.overlap(5,25,pid,extra))
        statements=[];store.db.set_trace_callback(statements.append)
        store.select({'start_ns':'5','end_ns':'25','process':pid,'ownership_scope':'device-wide' if device_wide else 'process'})
        observed=[tuple(row) for row in store.db.execute('SELECT n,start,end FROM selected ORDER BY n')]
        assert observed==expected
        assert len([query for query in statements if query.startswith('INSERT INTO selected(')])==1
    finally:
        store.db.execute("PRAGMA temp_store_directory=''");store.db.close()



def test_whole_scope_overlap_skips_index_and_narrow_queries_build_it(tmp_path):
    store=hot_path_v3.Store(tmp_path/'work.sqlite',{}, {},lambda phase:None)
    try:
        for name,tid,start,end in [('a','16777217',-10,10),('b','33554433',5,20),('c','16777217',-20,30)]:
            store.insert('events',{'id':name,'global_tid':tid,'label':name,'domain_identity':'d',
                'start_ns':str(start),'end_ns':str(end),'nesting':'inferred'})
        store.index()
        assert 'intervals' not in hot_path_v3._tables(store.db)
        # All ranges overlap the window, including a range spanning its bounds.
        assert {r['id'] for r in store.overlap(-5,15)}=={'a','b','c'}
        assert {r['id'] for r in store.overlap(-5,15,'16777216')}=={'a','c'}
        assert 'intervals' not in hot_path_v3._tables(store.db)
        assert {r['id'] for r in store.overlap(10,15)}=={'b','c'}
        assert 'intervals' in hot_path_v3._tables(store.db)
        # Half-open overlap endpoints still exclude touching events.
        assert {r['id'] for r in store.overlap(20,30)}=={'c'}
        assert 'interval_index' in store.timings
    finally:
        store.db.rollback();store.db.execute("PRAGMA temp_store_directory=''");store.db.close()



def test_weighted_stack_summary_preserves_counts_and_first_metadata(tmp_path):
    store=hot_path_v3.Store(tmp_path/'work.sqlite',{}, {},lambda phase:None)
    frames=[{'identity':'root','label':'first root','module':'M'}, {'identity':'leaf','label':'leaf','module':'L'}]
    other=[{**frames[0],'label':'later root'},frames[1]]
    entries=[(frames,'periodic-cpu')]*3+[([],'periodic-cpu')]*2+[(other,'periodic-cpu')]*2+[(frames,'periodic-python')]*2
    try:
        for i,(stack,kind) in enumerate(entries):
            store.insert('samples',{'id':str(i),'source_id':str(i),'global_tid':'16777217','timestamp_ns':str(i+1),'kind':kind,'frames':stack})
        store.index();window={'start_ns':'0','end_ns':'100','process':'16777216'};store.select(window)
        root=tmp_path/'pages';root.mkdir();pages=hot_path_v3.Pages(root,10**7,lambda phase:None)
        try:result,_=store.summary(window,pages)
        finally:pages.close()
        assert result['eligible_samples']==7 and result['unknown_leaf_samples']==2
        functions={r['identity']:r for r in hot_path_v3.read_directory(root,result['functions'])}
        assert functions['root']['label']=='first root'
        assert (functions['root']['inclusive'],functions['root']['self'])==(5,0)
        assert (functions['leaf']['inclusive'],functions['leaf']['self'])==(5,5)
        assert (functions['[Unknown leaf]']['inclusive'],functions['[Unknown leaf]']['self'])==(2,2)
    finally:
        store.db.rollback();store.db.execute("PRAGMA temp_store_directory=''");store.db.close()


@pytest.mark.parametrize('cache_size',[1,8*1024**2])
@pytest.mark.parametrize('fast',[False,True])
def test_prepared_support_pages_preserve_exact_bytes_and_cache_eviction(tmp_path,monkeypatch,cache_size,fast):
    if fast:pytest.importorskip('msgspec');monkeypatch.setenv('OVPERF_PROFILE_FAST_JSON','1')
    from ovperf.profile_common import _ByteCache
    store=hot_path_v3.Store(tmp_path/'work.sqlite',{}, {},lambda phase:None)
    store._support_templates=_ByteCache(cache_size)
    frames=[{'identity':'first<&λ','label':'frame\u2028','complete':True},
            {'identity':'second','line':10,'float':-0.0,'complete':False}]
    try:
        for index in range(8):
            store.insert('samples',{'id':f'sample:{index}','source_id':str(index),
                'global_tid':16777217,'kind':'periodic-cpu' if index%2 else 'periodic-python',
                'timestamp_ns':str(100+index*17),'frames':frames if index%3 else frames[:1]})
        store.db.execute('INSERT INTO selected(n,start,end) SELECT n,start,end FROM records')
        window={'id':'window<&λ','start_ns':'90','end_ns':'240'}
        prepared=list(store.support(window,'16777217',prepare=True))
        ordinary=list(store.support(window,'16777217'))
        assert [row.record for row in prepared]==ordinary
        assert [row.raw for row in prepared]==[hot_path_v3.safe_json(row) for row in ordinary]
        assert store._support_templates.bytes<=cache_size
        writers=[]
        for name,rows,workers in [('reference',ordinary,'1'),('prepared',prepared,'4')]:
            monkeypatch.setenv('OVPERF_PROFILE_GENERATOR_WORKERS',workers)
            root=tmp_path/name;root.mkdir()
            pages=hot_path_v3.Pages(root,1024**2,lambda phase:None)
            try:
                directory=pages.directory('support_bands',rows)
                writers.append((directory,pages.integrity))
            finally:pages.close()
        assert writers[0]==writers[1]
    finally:
        store.db.rollback();store.db.execute("PRAGMA temp_store_directory=''");store.db.close()


@pytest.mark.parametrize('target',['unreferenced.js','hot-path.css'])
def test_single_read_validation_still_hashes_unreferenced_resources(tmp_path,monkeypatch,target):
    report,database,provenance,_=export_inputs(tmp_path)
    monkeypatch.setenv('OVPERF_HOT_PATH_V3_READERS','ovperf,dashboard-agent')
    bundle=generate_bundle(report,bundle_version=3,sqlite_export=database,
        sqlite_export_provenance=provenance,process='16777216',start_ns=100,end_ns=300)
    manifest=json.loads((bundle/'manifest.json').read_text())
    if target=='unreferenced.js':
        content=b'unreferenced data';(bundle/target).write_bytes(content)
        complete=json.loads((bundle/'complete.json').read_text())
        complete['resources'].append(target)
        complete['resource_integrity'][target]={'size_bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()}
        (bundle/'complete.json').write_text(json.dumps(complete))
    assert hot_path_v3.validate_bundle(bundle,manifest)
    content=(bundle/target).read_bytes()
    (bundle/target).write_bytes(bytes([content[0]^1])+content[1:])
    assert not hot_path_v3.validate_bundle(bundle,manifest)



def test_native_frame_cache_preserves_typed_ip_and_unwind_values(tmp_path,monkeypatch):
    report,database,_,_=export_inputs(tmp_path)
    with sqlite3.connect(database) as db:
        db.executescript("""CREATE TABLE COMPOSITE_EVENTS(id INTEGER PRIMARY KEY,start INTEGER,globalTid INTEGER,cpuCycles INTEGER);
            CREATE TABLE SAMPLING_CALLCHAINS(id INTEGER,stackDepth INTEGER,symbol INTEGER,module INTEGER,
                unresolved,specialEntry,originalIP,unwindMethod,PRIMARY KEY(id,stackDepth));
            INSERT INTO StringIds VALUES(10,'native λ'),(11,'/lib<&.so');""")
        for i,(ip,unwind) in enumerate([(4660,1),(4660.0,1.0),('4660','1'),(4660,1)]):
            db.execute('INSERT INTO COMPOSITE_EVENTS VALUES(?,?,16777217,1)',(i,110+i))
            db.executemany('INSERT INTO SAMPLING_CALLCHAINS VALUES(?,?,?,?,?,?,?,?)',
                           [(i,depth,10,11,0,0,ip,unwind) for depth in range(4)])
    results=[]
    for enabled in ['0','1']:
        monkeypatch.setenv('OVPERF_PROFILE_NATIVE_FRAME_CACHE',enabled)
        store=hot_path_v3.Store(tmp_path/('work-'+enabled+'.sqlite'),{},
            {'process':'16777216','start_ns':100,'end_ns':200},lambda phase:None)
        try:
            store.ingest(database)
            results.append((store.metadata,[store.record(row) for row in
                store.db.execute("SELECT * FROM records WHERE kind='samples' ORDER BY start")] ))
        finally:
            store.db.rollback();store.db.execute("PRAGMA temp_store_directory=''");store.db.close()
    assert results[0]==results[1]
    assert [r['frames'][0]['unwind_method_id'] for r in results[1][1]]==['1','1.0','1','1']


@pytest.mark.parametrize('span',[1,7,64,97,10000000000003])
@pytest.mark.parametrize('origin',[-100,0,2**62])
def test_overview_reuses_exact_integer_bin_edges(span,origin,tmp_path):
    from ovperf import hot_path_v3 as v3
    store=v3.Store(tmp_path/'scratch.sqlite',{}, {},lambda phase:None)
    try:
        store.insert('events',{'id':'event','source_id':'event','global_tid':'16777217',
            'start_ns':str(origin),'end_ns':str(origin+span),'domain_identity':'0',
            'nesting':'inferred','label':'<λ>&'})
        store.insert('samples',{'id':'sample','source_id':'sample','global_tid':'16777217',
            'timestamp_ns':str(origin+span//2),'kind':'periodic-python','frames':[]})
        store.db.execute('INSERT INTO selected(n,start,end) SELECT n,start,end FROM records')
        result=store.overview({'start_ns':str(origin),'end_ns':str(origin+span)},'16777217')
        count=min(64,span)
        assert result['event_counts']==[1]*count
        assert result['event_coverage_ns']==[str(span*(i+1)//count-span*i//count) for i in range(count)]
        assert sum(result['sample_counts'])==1
        assert result['sample_counts']==result['sample_counts_by_source']['periodic-python']
        assert not any(result['sample_counts_by_source']['periodic-cpu'])
        assert result['prominent_events'][0]['id']=='event'
    finally:
        store.db.rollback();store.db.execute("PRAGMA temp_store_directory=''");store.db.close()


def test_native_sql_byte_arrays_preserve_unicode_and_canonical_objects(tmp_path,monkeypatch):
    monkeypatch.setenv('OVPERF_PROFILE_NATIVE_BATCHES','0')
    import sqlite3
    from ovperf import hot_path_v3 as v3
    capture=tmp_path/'capture.sqlite'
    with sqlite3.connect(capture) as db:
        db.execute('CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,globalTid INTEGER,textId INTEGER,domainId INTEGER,text TEXT,eventId INTEGER PRIMARY KEY)')
        db.executemany('INSERT INTO NVTX_EVENTS VALUES(?,?,59,16777217,NULL,0,?,?)',[
            (10,100,'parent <λ>&\u2028"\\',1),(20,30,'child >λ< &\u2029',2)])
    store=v3.Store(tmp_path/'scratch.sqlite',{}, {},lambda phase:None)
    try:
        store._compact_event_storage=True;store.ingest(capture);store.index()
        store.select({'id':'window','start_ns':'10','end_ns':'100'})
        prepared=list(store._prepared_events('16777217'))
        reference=[store.detail_record(row) for row in store._detail_cursor('events','16777217')]
        assert len(prepared)==len(reference)==2
        for row,full in zip(prepared,reference):
            assert isinstance(row.columns,bytes)
            assert row.raw==v3.safe_json(full)
            assert v3._json_loads(row.columns,utf8_only=True)==[full[field] for field in row.fields]
    finally:
        store.db.rollback();store.db.execute("PRAGMA temp_store_directory=''");store.db.close()
