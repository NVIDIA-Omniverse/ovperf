# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

import pytest

from ovperf import hot_path, profile_generator


@pytest.mark.parametrize("failure", [None, "staging", "commit"])
def test_v3_publication_supports_windows_directory_rename_and_preserves_previous_bundle(tmp_path, monkeypatch, failure):
    from ovperf import hot_path_v3, profile_process

    output = tmp_path / "bundle"
    output.mkdir()
    (output / "previous").write_text("retain")
    staged = tmp_path / "owned" / "bundle"
    staged.mkdir(parents=True)
    (staged / "index.html").write_text("new bundle")
    replace = os.replace

    def windows_replace(source, destination):
        if Path(source) == staged and failure == "staging":
            raise OSError("staging failed")
        if Path(destination) == output and Path(source).name.startswith(".bundle.tmp-") and failure == "commit":
            raise OSError("commit failed")
        if Path(source).is_dir() and Path(destination).exists():
            raise PermissionError("Windows cannot replace an existing directory")
        return replace(source, destination)

    monkeypatch.setattr(hot_path_v3.os, "replace", windows_replace)
    monkeypatch.setattr(profile_process, "run", lambda *args, finish, **kwargs: finish(staged, lambda: None))
    if failure:
        with pytest.raises(OSError, match=f"{failure} failed"):
            hot_path_v3.build_sqlite(tmp_path / "fixture.sqlite", output)
        assert (output / "previous").read_text() == "retain"
    else:
        assert hot_path_v3.build_sqlite(tmp_path / "fixture.sqlite", output) == output
        assert (output / "index.html").read_text() == "new bundle"
        assert not (output / "previous").exists()
    assert not list(tmp_path.glob(".bundle.tmp-*"))
    assert not list(tmp_path.glob(".bundle.backup-*"))


_READER_SETTINGS = ("OVPERF_HOT_PATH_V3_READERS", "OVPERF_PROFILE_CONTEXT_READERS",
                    "OVPERF_PROFILE_REPRESENTATION_READERS", "OVPERF_HOT_PATH_COLLECTOR_READERS")


@pytest.mark.parametrize("retention", ["legacy", "median-neighbors-v1"])
def test_default_local_generation_needs_no_reader_settings(tmp_path, monkeypatch, retention):
    for name in _READER_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    _fixture_export(tmp_path, monkeypatch)
    bundle = profile_generator.generate_bundle(report, nsys="nsys", window_retention=retention)
    assert bundle == tmp_path / "capture.nsys-rep.hot-path"
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["schema"] == "ovperf-hot-path-v3"
    assert "dashboard-agent" not in (bundle / "manifest.json").read_text()


def _generate(entry, report, version, **options):
    if entry == "function":
        return profile_generator.generate_bundle(report, nsys="nsys", bundle_version=version, **options)
    assert not options
    assert profile_generator.main([str(report), "--nsys", "nsys", "--bundle-version", str(version)]) == 0
    return report.with_name(report.name + ".hot-path")


def _recorded_requests(bundle):
    return {name: json.loads((bundle / name).read_text())["analysis_request"]
            for name in ("manifest.json", "complete.json")}


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("entry", ["function", "command"])
def test_local_bundles_record_no_analysis_policy_and_are_reused(tmp_path, monkeypatch, entry, version):
    from ovperf.profile_common import analysis_request, completed_bundle_matches

    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    exports = []
    _fixture_export(tmp_path, monkeypatch, during_export=lambda: exports.append(1))
    bundle = _generate(entry, report, version)
    for name, request in _recorded_requests(bundle).items():
        assert "ai_policy" not in request and request["ai_prompt_revision"], name
    assert "ai_policy" not in (bundle / "manifest.js").read_text()
    # The generator's own request for this capture is the one its bundle records.
    assert completed_bundle_matches(report, bundle, analysis_request({"path": report.name}, bundle_version=version))
    assert _generate(entry, report, version) == bundle
    assert len(exports) == 1, "a completed local bundle is reused"


@pytest.mark.parametrize("version", [2, 3])
def test_bundle_recorded_with_a_policy_is_generated_again_without_one(tmp_path, monkeypatch, version):
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    exports = []
    _fixture_export(tmp_path, monkeypatch, during_export=lambda: exports.append(1))
    bundle = _generate("function", report, version, ai_policy=_POLICY)
    assert all(request["ai_policy"] == _POLICY for request in _recorded_requests(bundle).values())
    assert _POLICY["model"] in (bundle / "manifest.js").read_text()
    assert _generate("function", report, version, ai_policy=_POLICY) == bundle and len(exports) == 1
    # A run that passes no policy does not reuse it, and what it writes records none.
    assert _generate("function", report, version) == bundle and len(exports) == 2
    assert all("ai_policy" not in request for request in _recorded_requests(bundle).values())
    assert not any(_POLICY["model"] in (bundle / name).read_text()
                   for name in ("manifest.json", "manifest.js", "complete.json"))


def test_local_export_may_use_the_whole_time_limit(tmp_path, monkeypatch):
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    timeouts = []

    def export(source, destination, nsys, **limits):
        timeouts.append(limits["timeout"])
        raise RuntimeError("stop after the export starts")

    monkeypatch.setattr(hot_path, "_export_sqlite", export)
    with pytest.raises(RuntimeError, match="stop after"):
        profile_generator.generate_bundle(report, nsys="nsys", bundle_version=2, max_seconds=2400)
    assert 900 < timeouts[0] <= 2400


# A stand-in: the generator knows no real policy; it records what a caller passes.
_POLICY = {"harness": "example-harness", "model": "example/model-a", "requested_seconds": 600}


def _stand_in_analyzer(report, output, *, model=None, ai_policy=None, **options):
    """The analyzer package's entry point shares this command line; it stands in for it."""
    return hot_path.generate_hot_path_bundle(report, output, ai_policy=ai_policy or _POLICY,
                                             analyzer=lambda manifest, windows, **limits: None, **options)


def test_analyzer_export_keeps_the_fifteen_minute_cap(tmp_path, monkeypatch):
    monkeypatch.delenv("OVPERF_PROFILE_DEADLINE_EPOCH", raising=False)
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    timeouts = []

    def export(source, destination, nsys, **limits):
        timeouts.append(limits["timeout"])
        raise RuntimeError("stop after the export starts")

    monkeypatch.setattr(hot_path, "_export_sqlite", export)
    with pytest.raises(RuntimeError, match="stop after"):
        _stand_in_analyzer(report, None, nsys="nsys", bundle_version=2, max_seconds=5400)
    assert 0 < timeouts[0] <= 900


def test_analyzer_without_a_policy_is_refused_before_the_export(tmp_path, monkeypatch):
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    monkeypatch.setattr(hot_path, "_export_sqlite", lambda *args, **kwargs: pytest.fail("the export must not start"))
    with pytest.raises(hot_path.HotPathError, match="needs the caller's analysis policy"):
        hot_path.generate_hot_path_bundle(report, nsys="nsys", bundle_version=2,
                                          analyzer=lambda manifest, windows, **limits: None)
    with pytest.raises(ValueError, match="invalid analysis policy"):
        _stand_in_analyzer(report, None, nsys="nsys", bundle_version=2, ai_policy={"model": ["example/model-a"]})
    assert sorted(path.name for path in tmp_path.iterdir()) == ["capture.nsys-rep"]


def test_analyzer_command_passes_its_policy_option(tmp_path):
    seen = []

    def analyzer(report, output, **options):
        seen.append((options["model"], options["ai_policy"]))
        return output

    arguments = [str(tmp_path / "capture.nsys-rep"), "--output", str(tmp_path / "bundle")]
    assert hot_path.main([*arguments, "--model", "example/model-a", "--ai-policy-json", json.dumps(_POLICY)],
                         analyzer=analyzer) == 0
    assert hot_path.main(arguments, analyzer=analyzer) == 0
    assert seen == [("example/model-a", _POLICY), (None, None)]


def test_analyzer_command_keeps_usage_errors(tmp_path, capsys):
    missing = tmp_path / "missing.nsys-rep"
    with pytest.raises(SystemExit) as stopped:
        hot_path.main([str(missing), "--output", str(tmp_path / "bundle"), "--nsys", "nsys"],
                      analyzer=_stand_in_analyzer)
    error = capsys.readouterr().err
    assert stopped.value.code == 2 and error.startswith("usage: ovperf analyze ")
    assert "\novperf analyze: error: report not found: " in error


def _unrelated_folder(path):
    path.mkdir()
    (path / "notes.txt").write_text("keep")
    (path / "results").mkdir()
    (path / "results" / "run.csv").write_text("1,2")
    return path


def _unchanged(path):
    return ((path / "notes.txt").read_text() == "keep"
            and (path / "results" / "run.csv").read_text() == "1,2")


def test_generation_refuses_existing_unrelated_output_folder_before_export(tmp_path, monkeypatch):
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    output = _unrelated_folder(tmp_path / "results")

    def export(*args, **kwargs):
        raise AssertionError("the export must not start")

    monkeypatch.setattr(hot_path, "_export_sqlite", export)
    for version in (2, 3):
        with pytest.raises(hot_path.HotPathError, match="not a profile bundle"):
            profile_generator.generate_bundle(report, output, nsys=tmp_path / "nsys", bundle_version=version)
        assert _unchanged(output)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["capture.nsys-rep", "results"]


def _fixture_export(tmp_path, monkeypatch, during_export=None, diagnostic=None):
    database = tmp_path / "fixture.sqlite"
    with sqlite3.connect(database) as db:
        db.executescript("""
            CREATE TABLE NVTX_EVENTS(start INTEGER, end INTEGER, eventType INTEGER,
              globalTid INTEGER, textId INTEGER, domainId INTEGER, text TEXT, eventId INTEGER);
            CREATE TABLE StringIds(id INTEGER, value TEXT);
            INSERT INTO NVTX_EVENTS VALUES(100, 200, 60, 16777217, NULL, 1, 'measured loop', 1);
        """)
        if diagnostic is not None:
            db.execute("CREATE TABLE DIAGNOSTIC_EVENT(timestamp INTEGER, severity INTEGER, text TEXT)")
            db.execute("INSERT INTO DIAGNOSTIC_EVENT VALUES(150, 2, ?)", (diagnostic,))

    def export(source, destination, nsys, **limits):
        shutil.copyfile(database, destination)
        if during_export is not None:
            during_export()

    monkeypatch.setattr(hot_path, "_export_sqlite", export)


def test_generation_replaces_previous_bundles_and_empty_folders(tmp_path, monkeypatch):
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    _fixture_export(tmp_path, monkeypatch)
    previous = tmp_path / "previous.hot-path"
    (previous / "windows").mkdir(parents=True)
    (previous / "manifest.json").write_text('{"schema": "ovperf-hot-path-v2"}')
    (previous / "windows" / "stale.js").write_text("old")
    (previous / ".DS_Store").write_bytes(b"")
    damaged = tmp_path / "damaged.hot-path"
    (damaged / "pages").mkdir(parents=True)
    (damaged / "hot-path.js").write_text("const manifest = globalThis.OVPERF_HOT_PATH_MANIFEST;")
    (damaged / "manifest.json").write_text("truncated")
    (damaged / "pages" / "page-000000001.js").write_text("old")
    empty = tmp_path / "empty.hot-path"
    empty.mkdir()
    browsed = tmp_path / "browsed.hot-path"
    browsed.mkdir()
    (browsed / ".DS_Store").write_bytes(b"")
    for output in (previous, damaged, empty, browsed):
        assert profile_generator.generate_bundle(report, output, nsys="nsys", bundle_version=2) == output
        assert json.loads((output / "manifest.json").read_text())["schema"] == "ovperf-hot-path-v2"
    assert not (previous / "windows" / "stale.js").exists()
    assert not (damaged / "pages").exists()


def _run_in_this_process(function, args, options, *, temp_dir=None, callbacks=None,
                         scratch_argument=None, finish=None, prefix=".ovperf-sqlite-", **limits):
    """Stand-in for the worker process, so that a test's patches reach generation."""
    with tempfile.TemporaryDirectory(prefix=prefix, dir=temp_dir) as scratch:
        options = {**options, **(callbacks or {})}
        if scratch_argument:
            options[scratch_argument] = Path(scratch).resolve()
        result = function(*args, **options)
        return finish(result, lambda force=False: None) if finish is not None else result


@pytest.mark.parametrize("version", [2, 3])
def test_bundles_with_unredacted_diagnostics_are_generated_again(tmp_path, monkeypatch, version):
    from ovperf import profile_process

    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    exports = []
    _fixture_export(tmp_path, monkeypatch, during_export=lambda: exports.append(1),
                    diagnostic="fetch https://user:hunter2@symbols.example.com/x?sig=SIGNED failed")

    def secret_in(bundle):
        return [name for name in ("manifest.json", "manifest.js")
                if any(secret in (bundle / name).read_text() for secret in ("hunter2", "SIGNED"))]

    with monkeypatch.context() as earlier_release:
        # A release without redaction wrote the diagnostic as it was.
        earlier_release.setattr(hot_path, "_safe_diagnostic_text", str)
        earlier_release.setattr(profile_process, "run", _run_in_this_process)
        bundle = profile_generator.generate_bundle(report, nsys="nsys", bundle_version=version)
    assert secret_in(bundle) == ["manifest.json", "manifest.js"] and len(exports) == 1
    assert profile_generator.generate_bundle(report, nsys="nsys", bundle_version=version) == bundle
    assert len(exports) == 2, "the earlier bundle was reused"
    assert secret_in(bundle) == []
    profile_generator.generate_bundle(report, nsys="nsys", bundle_version=version)
    assert len(exports) == 2, "a redacted bundle is reused"


@pytest.mark.parametrize("boundary_range", ["/World/Frame", "https://user:secret@h.example/frame?sig=1"],
                         ids=["prim-path", "credential-url"])
def test_bundle_whose_boundary_selector_matched_nothing_is_reused(tmp_path, monkeypatch, boundary_range):
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    exports = []
    _fixture_export(tmp_path, monkeypatch, during_export=lambda: exports.append(1))
    options = dict(nsys="nsys", bundle_version=2, boundary_domain="App", boundary_range=boundary_range)
    for _ in range(3):
        bundle = profile_generator.generate_bundle(report, **options)
    (diagnostic,) = json.loads((bundle / "manifest.json").read_text())["diagnostics"]
    assert "matched no usable range" in diagnostic["text"] and "secret" not in diagnostic["text"]
    assert len(exports) == 1, "the completed bundle was generated again"


def test_same_named_captures_keep_separate_progress_records(tmp_path, monkeypatch):
    _fixture_export(tmp_path, monkeypatch)
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "capture.nsys-rep").write_bytes(f"native {name}".encode())
        profile_generator.generate_bundle(tmp_path / name / "capture.nsys-rep", tmp_path / "out" / name,
                                          nsys="nsys", bundle_version=2)
    records = [json.loads(path.read_text()) for path in (tmp_path / "out" / ".profile-progress").iterdir()]
    assert len(records) == 2
    assert all(record["active_analysis"]["capture"] == "capture.nsys-rep" for record in records)


def _files(path):
    return {item.relative_to(path).as_posix(): item.read_bytes() for item in path.rglob("*") if item.is_file()}


_BUNDLE_MANIFEST = '{"schema": "ovperf-hot-path-v3"}'


@pytest.mark.parametrize("layout", [
    {"index.html": "<h1>my site</h1>", "pages/about.html": "about me"},
    {"pages/todo.md": "todo"},
    {"index.html": "<h1>my site</h1>", "manifest.json": '{"name": "my site"}'},
    {"manifest.json": _BUNDLE_MANIFEST, "windows/notes.txt": "keep"},
    {"manifest.json": _BUNDLE_MANIFEST, "pages/drafts/page.js": "keep"},
    {"manifest.json": _BUNDLE_MANIFEST, "index.html/notes.txt": "keep"},
], ids=["site", "notes", "web-manifest", "file-in-windows", "subfolder-in-pages", "folder-named-like-a-file"])
def test_generation_refuses_folders_that_only_use_bundle_names(tmp_path, monkeypatch, layout):
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    output = tmp_path / "site"
    for name, text in layout.items():
        (output / name).parent.mkdir(parents=True, exist_ok=True)
        (output / name).write_text(text)
    before = _files(output)

    def export(*args, **kwargs):
        raise AssertionError("the export must not start")

    monkeypatch.setattr(hot_path, "_export_sqlite", export)
    for version in (2, 3):
        with pytest.raises(hot_path.HotPathError, match="not a profile bundle"):
            profile_generator.generate_bundle(report, output, nsys="nsys", bundle_version=version)
        assert _files(output) == before


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX links")
def test_generation_refuses_bundle_names_that_are_links(tmp_path, monkeypatch):
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "notes.js").write_text("keep")
    output = tmp_path / "bundle"
    output.mkdir()
    (output / "manifest.json").write_text(_BUNDLE_MANIFEST)
    (output / "windows").symlink_to(elsewhere, target_is_directory=True)
    monkeypatch.setattr(hot_path, "_export_sqlite", lambda *args, **kwargs: pytest.fail("the export must not start"))
    with pytest.raises(hot_path.HotPathError, match="not a profile bundle"):
        profile_generator.generate_bundle(report, output, nsys="nsys", bundle_version=2)
    assert (elsewhere / "notes.js").read_text() == "keep" and (output / "windows").is_symlink()


def test_generation_refuses_output_folder_that_gains_other_files_before_commit(tmp_path, monkeypatch):
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    output = tmp_path / "results"
    output.mkdir()
    _fixture_export(tmp_path, monkeypatch, during_export=lambda: (output / "notes.txt").write_text("keep"))
    with pytest.raises(hot_path.HotPathError, match="not a profile bundle"):
        profile_generator.generate_bundle(report, output, nsys="nsys", bundle_version=2)
    assert sorted(path.name for path in output.iterdir()) == ["notes.txt"]
    assert (output / "notes.txt").read_text() == "keep"


def test_cli_reports_existing_unrelated_output_folder(tmp_path, monkeypatch, capsys):
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    output = _unrelated_folder(tmp_path / "results")
    assert profile_generator.main([str(report), "--nsys", "nsys", "--bundle-version", "2", "--output", str(output)]) == 1
    assert "not a profile bundle" in capsys.readouterr().err
    assert _unchanged(output)


def _one_error_line(text, program):
    lines = text.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith(f"{program}: error: "), text
    assert "Traceback" not in text and "usage:" not in text
    return lines[0]


def test_cli_reports_runtime_failures_in_one_line(tmp_path, capsys):
    missing = tmp_path / "missing.nsys-rep"
    assert profile_generator.main([str(missing), "--nsys", "nsys"]) == 1
    assert "report not found" in _one_error_line(capsys.readouterr().err, "ovperf-profile-generator")
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    (tmp_path / "file").write_text("not a folder")
    output = tmp_path / "file" / "bundle"
    assert profile_generator.main([str(report), "--nsys", "nsys", "--bundle-version", "2", "--output", str(output)]) == 1
    _one_error_line(capsys.readouterr().err, "ovperf-profile-generator")
    with pytest.raises(SystemExit) as stopped:
        profile_generator.main([str(report), "--no-such-option"])
    assert stopped.value.code == 2 and "usage:" in capsys.readouterr().err
    with pytest.raises(SystemExit) as stopped:
        profile_generator.main([])
    error = capsys.readouterr().err
    assert stopped.value.code == 2 and "--report-dir" not in error and "capture" in error


@pytest.mark.parametrize("options", [
    ["--boundary-domain", "D"],
    ["--boundary-domain", "D", "--boundary-range", "R", "--start-ns", "5"],
    ["--window-retention", "median-neighbors-v1", "--bundle-version", "2"],
    ["--max-seconds", "0"],
    ["--max-windows", "-1"],
    ["--max-events", "0"],
    ["--start-ns", "10", "--end-ns", "5"],
    ["--start-ns", "5", "--end-ns", "5"],
    ["--sqlite-export", "export.sqlite"],
    ["--sqlite-export-provenance", "export.json"],
], ids=["boundary-domain-alone", "boundary-and-time-window", "retention-on-version-2",
        "no-time", "negative-windows", "no-events", "reversed-time-window", "empty-time-window",
        "export-without-provenance", "provenance-without-export"])
def test_cli_reports_invalid_option_values_as_usage_errors(tmp_path, monkeypatch, capsys, options):
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    monkeypatch.setattr(hot_path, "_export_sqlite", lambda *args, **kwargs: pytest.fail("the export must not start"))
    with pytest.raises(SystemExit) as stopped:
        profile_generator.main([str(report), "--nsys", "nsys", *options])
    assert stopped.value.code == 2 and "usage:" in capsys.readouterr().err
    assert sorted(path.name for path in tmp_path.iterdir()) == ["capture.nsys-rep"]


def test_profile_ui_cli_reports_failures_in_one_line(tmp_path, capsys):
    from ovperf import profile_ui

    assert profile_ui.run_cli(["validate", str(tmp_path / "missing")]) == 1
    _one_error_line(capsys.readouterr().err, "ovperf-profile-ui validate")
    (tmp_path / "file").write_text("not a folder")
    assert profile_ui.run_cli(["export", str(tmp_path / "file")]) == 1
    _one_error_line(capsys.readouterr().err, "ovperf-profile-ui export")
    assert (tmp_path / "file").read_text() == "not a folder"


def test_local_generation_reaches_export_without_service_modules(tmp_path, monkeypatch):
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    output = tmp_path / "bundle"
    output.mkdir()
    (output / "manifest.json").write_text('{"schema": "ovperf-hot-path-v2", "note": "retain"}')
    for name in ["ovperf.hot_path_gtl", "ovperf.hot_path_ai", "ovperf.hot_path_batch",
                 "ovperf_publisher", "ovperf_gtl_backend", "ovperf.dashboard_ask"]:
        monkeypatch.setitem(sys.modules, name, None)
    def export(source, destination, nsys, **limits):
        assert source == report and nsys == "/installed/nsys"
        assert 0 < limits["timeout"] <= 10  # Setup consumes the shared deadline.
        raise RuntimeError("export attempted")
    monkeypatch.setattr(hot_path, "_export_sqlite", export)
    with pytest.raises(RuntimeError, match="export attempted"):
        profile_generator.generate_bundle(report, output, nsys="/installed/nsys", max_seconds=10, bundle_version=2)
    assert report.read_bytes() == b"native"
    assert (output / "manifest.json").read_text() == '{"schema": "ovperf-hot-path-v2", "note": "retain"}'


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("readers_ready", [False, True])
def test_local_collector_bundle_without_service_modules(tmp_path, monkeypatch, version, readers_ready):
    import ovperf
    from ovperf import profile_common

    monkeypatch.setattr(ovperf, "__path__", [str(Path(hot_path.__file__).parent)])
    monkeypatch.delitem(sys.modules, "ovperf.hot_path_collector", raising=False)
    for name in ["ovperf.hot_path_gtl", "ovperf.hot_path_ai", "ovperf.hot_path_batch", "ovperf_publisher"]:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.delenv("OVPERF_HOT_PATH_V3_READERS", raising=False)
    monkeypatch.setenv("OVPERF_HOT_PATH_COLLECTOR_READERS", "ovperf,dashboard-agent" if readers_ready else "")
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    database = tmp_path / "fixture.sqlite"
    with sqlite3.connect(database) as db:
        db.executescript((Path(__file__).resolve().parent / "data/collector-schema.sql").read_text())
        db.executescript("""
            CREATE TABLE NVTX_EVENTS(start INTEGER, end INTEGER, eventType INTEGER,
                globalTid INTEGER, text TEXT, eventId INTEGER, textId INTEGER, domainId INTEGER);
            INSERT INTO NVTX_EVENTS VALUES(100,200,60,16777217,'scope',1,NULL,1);
            INSERT INTO GENERIC_EVENTS VALUES(1,150,149,100,16777217);
            INSERT INTO GENERIC_EVENT_DATA VALUES(1,0,0.25);
        """)
    monkeypatch.setattr(hot_path, "_export_sqlite", lambda source, destination, nsys, **limits: shutil.copyfile(database, destination))
    bundle = profile_generator.generate_bundle(report, nsys="/installed/nsys", start_ns=100, end_ns=200,
                                               bundle_version=version, max_seconds=30)
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["capabilities"]["collector_metrics"]["count"] == int(version == 3 or readers_ready)
    assert profile_common.completed_bundle_matches(report, bundle, manifest["analysis_request"])

    def export_again(*args, **kwargs):
        raise AssertionError("a completed local bundle is reused")

    monkeypatch.setattr(hot_path, "_export_sqlite", export_again)
    assert profile_generator.generate_bundle(report, nsys="/installed/nsys", start_ns=100, end_ns=200,
                                             bundle_version=version, max_seconds=30) == bundle


def test_local_cli_passes_scope_to_shared_exporter(tmp_path, monkeypatch):
    report = tmp_path / "capture.nsys-rep"
    def generate(source, output, **options):
        assert source == report
        assert (options["start_ns"], options["end_ns"]) == (100, 200)
        return tmp_path / "bundle"
    monkeypatch.setattr(hot_path, "generate_hot_path_bundle", generate)
    assert profile_generator.main([str(report), "--start-ns", "100", "--end-ns", "200"]) == 0


def test_module_command_generates_on_this_host(tmp_path, monkeypatch, capsys):
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    _fixture_export(tmp_path, monkeypatch)
    assert hot_path.main([str(report), "--nsys", "nsys", "--bundle-version", "2"]) == 0
    bundle = tmp_path / "capture.nsys-rep.hot-path"
    assert capsys.readouterr().out.strip() == str(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["schema"] == "ovperf-hot-path-v2" and "ai_analysis" not in manifest
    assert hot_path.main([str(tmp_path / "missing.nsys-rep")]) == 1
    assert "report not found" in _one_error_line(capsys.readouterr().err, "ovperf-profile-generator")


@pytest.mark.parametrize("option", [["--report-dir", "reports"], ["--skip"], ["--retry-ai"], ["--max-workers", "2"],
                                    ["--ai-policy-json", "{}"], ["--model", "example/model-a"]],
                         ids=["report-dir", "skip", "retry-ai", "max-workers", "ai-policy-json", "model"])
@pytest.mark.parametrize("command", [hot_path.main, profile_generator.main], ids=["module", "command"])
def test_local_commands_reject_options_of_other_commands(tmp_path, monkeypatch, capsys, command, option):
    report = tmp_path / "capture.nsys-rep"
    report.write_bytes(b"native")
    monkeypatch.setattr(hot_path, "_export_sqlite", lambda *args, **kwargs: pytest.fail("the export must not start"))
    with pytest.raises(SystemExit) as stopped:
        command([str(report), *option])
    error = capsys.readouterr().err
    assert stopped.value.code == 2 and "unrecognized arguments: " + option[0] in error
    assert error.startswith("usage: ovperf-profile-generator ")


def test_relative_imports_name_modules_of_this_package():
    """A module imported relatively must ship beside the importer; the built wheel is checked separately."""
    package = Path(hot_path.__file__).parent
    shipped = {path.stem for path in package.glob("*.py")} | {path.name for path in package.iterdir() if path.is_dir()}
    missing = []
    for path in sorted(package.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ImportFrom) or node.level != 1:
                continue
            names = [node.module.split(".")[0]] if node.module else [alias.name for alias in node.names]
            missing += [f"{path.name}:{node.lineno}: {name}" for name in names if name not in shipped]
    assert missing == []


def test_local_api_rejects_service_only_ai_retry(tmp_path):
    with pytest.raises(hot_path.HotPathError, match="AI analysis retries"):
        profile_generator.generate_bundle(tmp_path / "capture.nsys-rep", retry_ai=True)
