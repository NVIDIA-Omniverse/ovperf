# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import errno
import json
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from ovperf import profile_symbols as symbols
from ovperf.ovstage_symbols import PreparedOvstageSymbols, SymbolPreparationError


def database(path, resolved=False, mutation=None):
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE StringIds(id INTEGER PRIMARY KEY,value TEXT);
            INSERT INTO StringIds VALUES(1,'/original/libovstage.so'),(2,'/original/libovrtx.dylib.so'),
                (3,'0x1234'),(4,'0x5678'),(5,'ovstage::private_compact'),(6,'ovrtx::private_render');
            CREATE TABLE COMPOSITE_EVENTS(id INTEGER PRIMARY KEY,start INTEGER,globalTid INTEGER,cpuCycles INTEGER);
            INSERT INTO COMPOSITE_EVENTS VALUES(1,125,16777217,1),(2,130,16777217,1),(3,135,16777217,1);
            CREATE TABLE SAMPLING_CALLCHAINS(id INTEGER,stackDepth INTEGER,originalIP INTEGER,
                unresolved INTEGER,symbol INTEGER,module INTEGER);
            INSERT INTO SAMPLING_CALLCHAINS VALUES(1,0,4660,1,3,1),(2,0,22136,1,4,2),(3,0,9000,0,5,1);
            CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,eventType INTEGER,globalTid INTEGER,
                text TEXT,textId INTEGER,domainId INTEGER,eventId INTEGER PRIMARY KEY);
            INSERT INTO NVTX_EVENTS VALUES(100,200,59,16777217,'measured',NULL,1,1);
            CREATE TABLE PROCESSES(globalPid INTEGER,pid INTEGER,name TEXT);
            INSERT INTO PROCESSES VALUES(16777216,1,'python');
        """)
        if resolved:
            db.execute("UPDATE SAMPLING_CALLCHAINS SET unresolved=0,symbol=symbol+2 WHERE unresolved=1")
        if mutation:
            db.executescript(mutation)


@pytest.fixture
def native(tmp_path, monkeypatch):
    report = tmp_path / 'original.nsys-rep'
    report.write_bytes(b'original')
    runtimes = [tmp_path / name for name in ('libovstage.so', 'libovrtx.dylib.so')]
    for runtime in runtimes:
        runtime.write_bytes(b'exact-runtime')
    calls = []
    state = {'mutate': None, 'noop': False, 'fail': False, 'missing': None}

    def prepare(runtime, **kwargs):
        assert kwargs['nsys'] is None  # Resolver does not need capture-only flags.
        if state['missing'] == runtime.name:
            raise SymbolPreparationError('symbol server returned 404')
        stage = tmp_path / ('symbols-' + runtime.name)
        stage.mkdir(exist_ok=True)
        (stage / runtime.name).write_bytes(b'verified-debug-elf')
        return PreparedOvstageSymbols(stage, 'a' * 40, 'cache')

    def run(command, **kwargs):
        calls.append(command)
        assert 0 < kwargs['timeout'] <= 600
        if command[0] == 'ResolveSymbols':
            assert '--force' not in command and '--base-addr' not in command
            if state['fail']:
                raise subprocess.CalledProcessError(1, command)
            source = Path(command[command.index('--report') + 1])
            destination = Path(command[command.index('--output') + 1])
            directory = Path(command[command.index('--directories') + 1])
            modules = sorted(p.name for p in directory.iterdir())
            assert set(modules) <= {'libovstage.so', 'libovrtx.dylib.so'}
            destination.write_bytes(source.read_bytes() + b''.join(b'|' + m.encode() for m in modules))
        else:
            dest = Path(command[command.index('--output') + 1])
            content = Path(command[-1]).read_bytes()
            database(dest, resolved=False)
            if not state['noop']:
                with sqlite3.connect(dest) as db:
                    for module_id, module in [(1, b'libovstage.so'), (2, b'libovrtx.dylib.so')]:
                        if b'|' + module in content:
                            db.execute('UPDATE SAMPLING_CALLCHAINS SET unresolved=0,symbol=symbol+2 WHERE module=? AND unresolved=1', (module_id,))
            if content != b'original' and state['mutate']:
                with sqlite3.connect(dest) as db:
                    db.executescript(state['mutate'])

    monkeypatch.setattr(symbols, 'prepare_symbol_directory', prepare)
    monkeypatch.setattr(symbols.subprocess, 'run', run)
    monkeypatch.setattr(symbols, '_check_native_tools', lambda *args: None)  # Fake tool names above.
    return report, runtimes, calls, state


def resolve(native, tmp_path, **kwargs):
    report, runtimes, _, _ = native
    output = tmp_path / 'resolved.nsys-rep'
    result = symbols.resolve_report(report, output, runtimes=runtimes, resolver='ResolveSymbols', **kwargs)
    return output, result


def test_multiple_libraries_resolve_in_native_report_without_modifying_original(native, tmp_path):
    report, _, calls, _ = native
    output, result = resolve(native, tmp_path, resolver_process=':0:1:1')
    assert report.read_bytes() == b'original'
    assert result['newly_resolved_frames'] == 2
    assert result['unresolved_frames_after'] == 0
    assert all(lib['status'] == 'resolved' for lib in result['libraries'])
    assert result['source_sha256'] != result['resolved_sha256'] == symbols._sha256(output)
    native_calls = [c for c in calls if c[0] == 'ResolveSymbols']
    assert len(native_calls) == 1
    assert result["native_resolver_passes"] == 1
    assert all(c[c.index('--global-pid')+1] == ':0:1:1' for c in native_calls)


@pytest.mark.parametrize('explicit_env', [False, True])
def test_resolution_passes_symbol_server_configuration(native, tmp_path, monkeypatch, explicit_env):
    server = 'https://symbols.example.test/store'
    monkeypatch.setenv('OVPERF_SYMBOL_SERVER_URL', server)
    prepare = symbols.prepare_symbol_directory
    environments = []

    def configured_prepare(runtime, **kwargs):
        environments.append(kwargs['env'])
        return prepare(runtime, **kwargs)

    monkeypatch.setattr(symbols, 'prepare_symbol_directory', configured_prepare)
    kwargs = {'env': {'OVPERF_SYMBOL_SERVER_URL': server}} if explicit_env else {}
    resolve(native, tmp_path, **kwargs)
    assert len(environments) == 2
    assert all(env['OVPERF_SYMBOL_SERVER_URL'] == server for env in environments)


@pytest.mark.parametrize('mutation', [
    'UPDATE COMPOSITE_EVENTS SET start=start+1',
    'UPDATE SAMPLING_CALLCHAINS SET originalIP=originalIP+1',
    'UPDATE NVTX_EVENTS SET end=end+1',
    'DELETE FROM SAMPLING_CALLCHAINS WHERE id=1',
])
def test_changed_native_evidence_is_never_published(native, tmp_path, mutation):
    native[3]['mutate'] = mutation
    with pytest.raises(SymbolPreparationError, match='native evidence changed'):
        resolve(native, tmp_path)
    assert not (tmp_path / 'resolved.nsys-rep').exists()
    assert native[0].read_bytes() == b'original'


@pytest.mark.parametrize('mode', ['noop', 'fail'])
def test_noop_or_failed_resolver_cannot_claim_success(native, tmp_path, mode):
    native[3][mode] = True
    with pytest.raises(SymbolPreparationError):
        resolve(native, tmp_path)
    assert not (tmp_path / 'resolved.nsys-rep').exists()


def test_one_missing_library_keeps_other_resolved_symbols_and_explicit_status(native, tmp_path):
    native[3]['missing'] = 'libovrtx.dylib.so'
    _, result = resolve(native, tmp_path)
    assert result['newly_resolved_frames'] == result['unresolved_frames_after'] == 1
    assert result['libraries'][1]['status'] == 'unavailable'
    assert '404' in result['libraries'][1]['reason']


def test_existing_output_and_original_bundle_are_preserved(native, tmp_path):
    output = tmp_path / 'resolved.nsys-rep'
    output.write_bytes(b'previous')
    bundle = Path(str(output) + '.hot-path')
    bundle.mkdir()
    (bundle / 'keep').write_bytes(b'completed-viewer')
    with pytest.raises(SymbolPreparationError, match='already exists'):
        resolve(native, tmp_path)
    assert output.read_bytes() == b'previous'
    assert (bundle / 'keep').read_bytes() == b'completed-viewer'


def test_process_without_samples_is_rejected(tmp_path):
    path = tmp_path / 'capture.sqlite'
    database(path)
    with pytest.raises(SymbolPreparationError, match='no sampled frames'):
        symbols._evidence(path, 2, ['libovstage.so'])


def test_ambiguous_module_is_rejected(tmp_path):
    path = tmp_path / 'capture.sqlite'
    database(path)
    with sqlite3.connect(path) as db:
        db.executescript("INSERT INTO StringIds VALUES(7,'/another/libovstage.so');"
                         "INSERT INTO SAMPLING_CALLCHAINS VALUES(2,1,789,1,3,7)")
    with pytest.raises(SymbolPreparationError, match='ambiguous'):
        symbols._evidence(path, None, ['libovstage.so'])


def test_resolved_report_generates_completed_viewer_with_private_names(native, tmp_path, monkeypatch):
    from ovperf import hot_path, profile_generator, hot_path_v3
    output, result = resolve(native, tmp_path)
    exported = tmp_path / 'resolved.sqlite'
    database(exported, resolved=True)
    monkeypatch.setattr(hot_path, '_export_sqlite',
        lambda source, dest, nsys, **limits: shutil.copyfile(exported, dest))
    monkeypatch.setenv('OVPERF_HOT_PATH_V3_READERS', 'ovperf,dashboard-agent')
    bundle = profile_generator.generate_bundle(output, nsys='/nsys', process='16777216',
        start_ns=100, end_ns=200, bundle_version=3, max_seconds=60)
    manifest = json.loads((bundle / 'manifest.json').read_text())
    assert manifest['source']['sha256'] == result['resolved_sha256']
    assert hot_path_v3.validate_bundle(bundle, manifest)
    # All compressed resources participate in the normal viewer validation above.
    import base64, gzip
    resources = []
    for page in (bundle / 'pages').glob('*.js'):
        value = json.loads(page.read_text().split('(', 1)[1].rsplit(')', 1)[0])
        if value.get('encoding') == 'gzip-json-v1':
            value = json.loads(gzip.decompress(base64.b64decode(value['data'])))
        resources.append(json.dumps(value))
    content = '\n'.join(resources)
    assert 'ovstage::private_compact' in content and 'ovrtx::private_render' in content


def test_cli_unavailability_is_machine_readable_and_preserves_input(native, tmp_path, capsys):
    native[3]['fail'] = True
    assert symbols.main([str(native[0]), '--output', str(tmp_path/'resolved.nsys-rep'),
        '--runtime', str(native[1][0]), '--resolver', 'ResolveSymbols']) == 1
    assert json.loads(capsys.readouterr().out)['status'] == 'unavailable'
    assert native[0].read_bytes() == b'original'


@pytest.mark.parametrize("module", ["libovstage.so", "libovrtx.so", "libovrtx.dylib.so", "libovphysx.so", "libovxr.so", "libfabric.so", "libusdrt.so", "libcarb.tasking.plugin.so"])
def test_shared_store_stages_each_library_under_its_real_name(tmp_path, monkeypatch, module):
    import sys
    from ovperf import ovstage_symbols as store
    runtime = tmp_path / module
    runtime.write_bytes(b"runtime")
    cache = tmp_path / "cache"
    cached = cache / "objects" / ("a" * 40 + ".debug")
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"exact-symbols")
    monkeypatch.setattr(store.shutil, "which", lambda *a, **k: sys.executable)
    monkeypatch.setattr(store, "gnu_build_id", lambda *a, **k: "a" * 40)
    monkeypatch.setattr(store, "nsys_supports_debug_symbols", lambda *a: pytest.fail("capture probe"))
    prepared = store.prepare_symbol_directory(runtime, env={}, nsys=None, cache_root=cache)
    assert (prepared.search_path / module).read_bytes() == b"exact-symbols"
    assert (prepared.search_path / ".build-id" / "aa" / ("a" * 38 + ".debug")).is_file()
    if module != "libovstage.so":
        assert not (prepared.search_path / "libovstage.so").exists()


def test_resolution_never_regresses_an_existing_resolved_frame(native, tmp_path):
    native[3]['mutate'] = 'UPDATE SAMPLING_CALLCHAINS SET unresolved=1,symbol=3 WHERE id=3'
    with pytest.raises(SymbolPreparationError, match='lost their symbols'):
        resolve(native, tmp_path)
    assert not (tmp_path / 'resolved.nsys-rep').exists()


def test_cache_lock_obeys_postcapture_deadline(tmp_path):
    import fcntl, time
    from ovperf import ovstage_symbols as store
    path = tmp_path / 'locks' / ('a' * 40 + '.lock')
    path.parent.mkdir()
    with path.open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(SymbolPreparationError, match='lock exceeded'):
            with store._build_lock(tmp_path, 'a' * 40, time.monotonic() + 0.01):
                pytest.fail('entered locked cache')


def test_original_export_is_rejected_for_resolved_viewer(native, tmp_path):
    from ovperf import hot_path, profile_generator
    output, result = resolve(native, tmp_path)
    database_path = tmp_path / 'original.sqlite'
    database(database_path)
    provenance = tmp_path / 'original-export.json'
    provenance.write_text(json.dumps({
        'schema': 'ovperf-nsys-sqlite-export-v1',
        'source_sha256': result['source_sha256'],
        'sqlite_sha256': symbols._sha256(database_path), 'include_json': True,
    }))
    with pytest.raises(hot_path.HotPathError, match='provenance does not match'):
        profile_generator.generate_bundle(output, nsys='/nsys', bundle_version=2,
            sqlite_export=database_path, sqlite_export_provenance=provenance)
    assert not Path(str(output) + '.hot-path').exists()


def test_same_build_id_library_aliases_keep_independent_search_roots(tmp_path, monkeypatch):
    from ovperf import ovstage_symbols as store
    cached = tmp_path / 'debug'
    cached.write_bytes(b'exact-symbols')
    monkeypatch.setattr(store, 'gnu_build_id', lambda *a, **k: 'a' * 40)
    first = store._stage(tmp_path / 'cache', 'a' * 40, cached, 'readelf', 'libovrtx.so')
    second = store._stage(tmp_path / 'cache', 'a' * 40, cached, 'readelf', 'libovrtx.dylib.so')
    assert first != second
    assert (first / 'libovrtx.so').read_bytes() == b'exact-symbols'
    assert (second / 'libovrtx.dylib.so').read_bytes() == b'exact-symbols'


def test_structured_progress_identifies_exports_evidence_and_each_library(native, tmp_path):
    events = []
    _, result = resolve(native, tmp_path, progress=events.append)
    assert result['newly_resolved_frames'] == 2
    assert {e['schema'] for e in events} == {'ovperf-symbol-progress-v1'}
    starts = [e['phase'] for e in events if e['stage'] == 'native_tool_start']
    assert starts == ['before.export', 'resolve', 'after.export']
    assert {e['operation'] for e in events if e['stage'] == 'evidence_progress'} == {
        'selected_frames', 'sample_fingerprint', 'frame_fingerprint', 'event_fingerprint'}
    assert [e['module'] for e in events if e['stage'] == 'library_complete'] == [
        'libovstage.so', 'libovrtx.dylib.so']
    assert events[-1]['stage'] == 'complete'


def test_symbol_preparation_reserves_time_for_native_validation(native, tmp_path, monkeypatch):
    from types import SimpleNamespace
    clock = [0]
    monkeypatch.setattr(symbols, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    prepare = symbols.prepare_symbol_directory

    def slow_prepare(runtime, **kwargs):
        assert kwargs['deadline'] == 400
        value = prepare(runtime, **kwargs)
        clock[0] = 401
        return value

    monkeypatch.setattr(symbols, 'prepare_symbol_directory', slow_prepare)
    _, result = resolve(native, tmp_path)
    assert result['newly_resolved_frames'] == 1
    assert result['libraries'][1]['status'] == 'skipped'
    assert 'budget reserved' in result['libraries'][1]['reason']


def test_private_symbol_directory_falls_back_to_copy_across_filesystems(native, tmp_path, monkeypatch):
    import errno
    link = symbols.os.link

    def cross_device(source, destination):
        if Path(destination).parent.name == 'symbols':
            raise OSError(errno.EXDEV, 'cross-device link')
        return link(source, destination)

    monkeypatch.setattr(symbols.os, 'link', cross_device)
    _, result = resolve(native, tmp_path)
    assert result['newly_resolved_frames'] == 2


def test_module_filter_optimization_still_fingerprints_unrequested_frames(native, tmp_path):
    native[1].pop()  # Resolve OVStage only, but retain global evidence checks.
    native[3]['mutate'] = 'UPDATE SAMPLING_CALLCHAINS SET originalIP=originalIP+1 WHERE module=2'
    with pytest.raises(SymbolPreparationError, match='native evidence changed.*frame_digest'):
        resolve(native, tmp_path)
    assert not (tmp_path / 'resolved.nsys-rep').exists()


def test_export_local_ids_can_be_reassigned_without_changing_sample_identity(native, tmp_path):
    native[3]['mutate'] = (
        'UPDATE COMPOSITE_EVENTS SET id=100-id; '
        'UPDATE SAMPLING_CALLCHAINS SET id=100-id;')
    events = []
    _, result = resolve(native, tmp_path, progress=events.append)
    assert result['newly_resolved_frames'] == 2
    comparison = next(e for e in events if e['stage'] == 'evidence_comparison')
    assert comparison['export_ids_changed'] is True
    assert comparison['mismatches'] == []


@pytest.mark.parametrize('mutation', [
    'UPDATE COMPOSITE_EVENTS SET globalTid=globalTid+1',
    'UPDATE COMPOSITE_EVENTS SET cpuCycles=cpuCycles+1',
    'INSERT INTO COMPOSITE_EVENTS SELECT id+10,start,globalTid,cpuCycles FROM COMPOSITE_EVENTS',
    'UPDATE SAMPLING_CALLCHAINS SET id=CASE id WHEN 1 THEN 2 WHEN 2 THEN 1 ELSE id END',
])
def test_canonical_evidence_preserves_weights_multiplicity_and_stack_attribution(native, tmp_path, mutation):
    native[3]['mutate'] = mutation
    events = []
    with pytest.raises(SymbolPreparationError, match='native evidence changed'):
        resolve(native, tmp_path, progress=events.append)
    comparison = next(e for e in events if e['stage'] == 'evidence_comparison')
    assert comparison['mismatches']
    assert comparison['before']['count'] == 3
    assert not (tmp_path / 'resolved.nsys-rep').exists()


def test_additional_composite_fields_are_part_of_sample_identity(tmp_path):
    path = tmp_path / 'extra.sqlite'
    database(path)
    with sqlite3.connect(path) as db:
        db.execute('ALTER TABLE COMPOSITE_EVENTS ADD COLUMN cpu INTEGER')
        db.execute('ALTER TABLE COMPOSITE_EVENTS ADD COLUMN threadState INTEGER')
    before = symbols._evidence(path, None, ['libovstage.so'])
    with sqlite3.connect(path) as db:
        db.execute('UPDATE COMPOSITE_EVENTS SET cpu=3,threadState=2')
    after = symbols._evidence(path, None, ['libovstage.so'])
    assert before['sample_digest'] != after['sample_digest']
    assert before['frame_digest'] != after['frame_digest']


def test_same_timestamp_samples_keep_distinct_complete_callchains(tmp_path):
    path = tmp_path / 'same-time.sqlite'
    database(path)
    with sqlite3.connect(path) as db:
        db.execute('UPDATE COMPOSITE_EVENTS SET start=125')
    before = symbols._evidence(path, None, ['libovstage.so', 'libovrtx.dylib.so'])
    with sqlite3.connect(path) as db:
        db.executescript('UPDATE COMPOSITE_EVENTS SET id=100-id; '
                         'UPDATE SAMPLING_CALLCHAINS SET id=100-id;')
    after = symbols._evidence(path, None, ['libovstage.so', 'libovrtx.dylib.so'])
    assert before['sample_digest'] == after['sample_digest']
    assert before['frame_digest'] == after['frame_digest']
    assert before['frames'] == after['frames']
    assert len(before['frames']) == 3
    with sqlite3.connect(path) as db:
        db.execute('UPDATE SAMPLING_CALLCHAINS SET originalIP=originalIP+1 WHERE id=99')
    changed = symbols._evidence(path, None, ['libovstage.so', 'libovrtx.dylib.so'])
    assert changed['sample_digest'] == before['sample_digest']
    assert changed['frame_digest'] != before['frame_digest']


def _tool(directory, name, body="raise SystemExit(0)"):
    path = directory / name
    path.write_text(f"#!{sys.executable}\n{body}\n")
    path.chmod(0o755)
    return path


def _resolution_inputs(tmp_path):
    report = tmp_path / 'original.nsys-rep'
    report.write_bytes(b'original')
    runtime = tmp_path / 'libovstage.so'
    runtime.write_bytes(b'exact-runtime')
    tools = tmp_path / 'tools'
    tools.mkdir()
    return report, runtime, tools


@pytest.mark.skipif(sys.platform == 'win32', reason="runs extensionless scripts as native tools, which Windows cannot execute")
@pytest.mark.parametrize('missing', ['nsys', 'ResolveSymbols', 'readelf'])
def test_missing_native_tools_are_named_before_any_export(tmp_path, monkeypatch, missing):
    report, runtime, tools = _resolution_inputs(tmp_path)
    paths = {name: _tool(tools, name) for name in ('nsys', 'ResolveSymbols', 'readelf') if name != missing}
    monkeypatch.setattr(symbols.subprocess, 'run', lambda *a, **k: pytest.fail('a native tool started'))
    with pytest.raises(SymbolPreparationError, match=f'{missing} was not found'):
        symbols.resolve_report(report, tmp_path / 'resolved.nsys-rep', runtimes=[runtime],
                               resolver=paths.get('ResolveSymbols', tools / 'ResolveSymbols'),
                               nsys=paths.get('nsys', tools / 'nsys'), env={'PATH': str(tools)})
    assert sorted(p.name for p in tmp_path.iterdir()) == ['libovstage.so', 'original.nsys-rep', 'tools']


@pytest.mark.skipif(sys.platform == 'win32', reason="runs extensionless scripts as native tools, which Windows cannot execute")
def test_native_tool_failure_reports_status_and_last_output(tmp_path):
    report, runtime, tools = _resolution_inputs(tmp_path)
    _tool(tools, 'readelf')
    resolver = _tool(tools, 'ResolveSymbols')
    nsys = _tool(tools, 'nsys', "print('x' * 10000)\nprint('FINAL LINE', flush=True)\nraise SystemExit(3)")
    with pytest.raises(SymbolPreparationError) as caught:
        symbols.resolve_report(report, tmp_path / 'resolved.nsys-rep', runtimes=[runtime],
                               resolver=resolver, nsys=nsys, env={'PATH': str(tools)})
    message = str(caught.value)
    assert 'nsys failed (exited with status 3)' in message and message.endswith('FINAL LINE')


def test_resolved_report_is_copied_where_hard_links_are_unsupported(native, tmp_path, monkeypatch):
    import errno
    link = symbols.os.link

    def no_hard_links(source, destination):
        if Path(destination) == tmp_path / 'resolved.nsys-rep':
            raise OSError(errno.EPERM, 'hard links unsupported')
        return link(source, destination)

    monkeypatch.setattr(symbols.os, 'link', no_hard_links)
    output, result = resolve(native, tmp_path)
    assert result['status'] == 'resolved' and output.read_bytes().startswith(b'original')


def _copy_publication(tmp_path, monkeypatch, name='capture.resolved.nsys-rep'):
    """A 0600 resolved report and an output on a file system without hard links."""
    candidate = tmp_path / 'work' / 'resolved.nsys-rep'
    candidate.parent.mkdir()
    candidate.write_bytes(b'resolved report')
    candidate.chmod(0o600)
    output = tmp_path / 'outputs' / name
    output.parent.mkdir()
    link = symbols.os.link

    def no_hard_links(source, destination):
        if Path(destination) == output:
            raise OSError(errno.EPERM, 'hard links unsupported')
        return link(source, destination)

    monkeypatch.setattr(symbols.os, 'link', no_hard_links)
    return candidate, output


@pytest.mark.skipif(sys.platform == 'win32', reason='POSIX permission bits')
def test_copied_report_keeps_the_resolved_reports_private_mode(tmp_path, monkeypatch):
    candidate, output = _copy_publication(tmp_path, monkeypatch)
    previous = os.umask(0o022)
    try:
        symbols._publish_report(candidate, output)
    finally:
        os.umask(previous)
    assert output.read_bytes() == b'resolved report'
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    assert [path.name for path in output.parent.iterdir()] == [output.name]


def test_copied_report_appears_only_when_complete(tmp_path, monkeypatch):
    candidate, output = _copy_publication(tmp_path, monkeypatch)
    seen = []
    copy = symbols.shutil.copyfileobj

    def watched_copy(source, target, length=0):
        seen.append(output.exists())
        copy(source, target, length)
        seen.append(output.exists())

    monkeypatch.setattr(symbols.shutil, 'copyfileobj', watched_copy)
    symbols._publish_report(candidate, output)
    assert seen == [False, False]
    assert output.read_bytes() == b'resolved report'
    assert [path.name for path in output.parent.iterdir()] == [output.name]


@pytest.mark.skipif(sys.platform == 'win32', reason='Windows limits the whole path to 260 characters by default')
def test_copy_publication_accepts_a_long_output_name(tmp_path, monkeypatch):
    candidate, output = _copy_publication(tmp_path, monkeypatch, name='r' * 230 + '.nsys-rep')
    assert len(output.name.encode()) == 239
    symbols._publish_report(candidate, output)
    assert output.read_bytes() == b'resolved report'
    assert [path.name for path in output.parent.iterdir()] == [output.name]


def test_copy_publication_refuses_an_existing_output(tmp_path, monkeypatch):
    candidate, output = _copy_publication(tmp_path, monkeypatch)
    output.write_bytes(b'existing capture')
    with pytest.raises(FileExistsError):
        symbols._publish_report(candidate, output)
    assert output.read_bytes() == b'existing capture'
    assert [path.name for path in output.parent.iterdir()] == [output.name]


@pytest.mark.parametrize('failing', ['copy', 'publish'])
def test_failed_copy_publication_leaves_no_report_or_temporary_file(tmp_path, monkeypatch, failing):
    candidate, output = _copy_publication(tmp_path, monkeypatch)
    if failing == 'copy':
        def broken_copy(source, target, length=0):
            target.write(b'partial')
            raise OSError('disk full')
        monkeypatch.setattr(symbols.shutil, 'copyfileobj', broken_copy)
    else:
        replace = symbols.os.replace

        def broken_replace(source, destination):
            if Path(destination) == output:
                raise OSError('disk full')
            return replace(source, destination)
        monkeypatch.setattr(symbols.os, 'replace', broken_replace)
    with pytest.raises(OSError, match='disk full'):
        symbols._publish_report(candidate, output)
    assert list(output.parent.iterdir()) == []
