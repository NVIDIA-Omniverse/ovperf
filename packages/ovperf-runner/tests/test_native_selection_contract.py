# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the runner does with a frozen native SDK selection: check its shape, check it against the request, hand it
on and record it. Choosing an SDK, and the rules for where one may come from, belong to the benchmark suite."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ovperf import native_ovphysx_selection as native
from ovperf import runner


PAIR = {"ovphysx": "0.6.4.72118723", "ovstage": "0.2.1.385922"}
RANGE = {"ovphysx": ">=0.6.3,<1", "ovstage": ">=0"}
NATIVE_TARGET = "tests/perf/ovlibs/ovphysx/test_delmia.py"
ASSET = "ovphysx-linux-x86_64-0.6.4.72118723.tar.gz"
INDEX = "https://index.example/simple"
SELECTION = {
    "ovlib_versions": PAIR,
    "sdk_source": "official",
    "sdk_version": PAIR["ovphysx"],
    "sdk_asset": ASSET,
    "sdk_url": "https://github.com/NVIDIA-Omniverse/PhysX/releases/download/ovphysx-0.6.4/ovphysx-linux-x86_64-0.6.4.72118723.tar.gz",
    "sdk_sha256": "31d84861aff09187cf88f6a1dcf26136b17effae81670a9081a379bd82185b1c",
}
SCHEMA = {
    "schema_version": "1.2.3",
    "schema_url": "https://packages.example/schemas-1.2.3-py3-none-any.whl",
    "schema_sha256": "b" * 64,
}


@pytest.mark.parametrize("changes", [
    {},
    {"sdk_source": "legacy", "sdk_url": "https://sdk.example/archive/" + ASSET},
    SCHEMA,
    {"wheel_index_url": INDEX},
    {"exclusions": ["ovphysx 0.8.0 (official): no compatible complete wheel pair"]},
    {"requested_versions": RANGE},
], ids=["official", "legacy", "schema", "index", "exclusions", "request"])
def test_parse_accepts_a_well_formed_selection_from_any_host(changes):
    raw = {**SELECTION, **changes}
    assert json.loads(native.parse_native_ovphysx_selection(json.dumps(raw)).to_json()) == raw


@pytest.mark.parametrize("raw", ["not json", "[]", '"text"', None], ids=["text", "list", "string", "none"])
def test_parse_rejects_anything_but_a_json_object(raw):
    with pytest.raises(ValueError):
        native.parse_native_ovphysx_selection(raw)


@pytest.mark.parametrize("changes", [
    {"unknown": True},
    {"sdk_sha256": None},
    {"ovlib_versions": {**PAIR, "ovrtx": "1.0"}},
    {"ovlib_versions": {"ovphysx": PAIR["ovphysx"], "ovstage": ">=0.2"}},
    {"sdk_version": "0.6.3"},
    {"sdk_asset": "../escape.tar.gz"},
    {"sdk_asset": "ovphysx-windows-x86_64-0.6.4.72118723.zip"},
    {"sdk_sha256": "bad"},
    {"sdk_sha256": "A" * 64},
    {"sdk_source": "other"},
    {"sdk_url": "http://sdk.example/" + ASSET},
    {"sdk_url": "https://user:secret@sdk.example/" + ASSET},
    {"sdk_url": "https://sdk.example/" + ASSET + "?token=secret"},
    {"sdk_url": "https://sdk.example/" + ASSET + "#part"},
    {"sdk_url": "https://sdk.example/another.tar.gz"},
    {"sdk_url": "https:///" + ASSET},
    {"wheel_index_url": "https://user:secret@index.example/simple"},
    {"wheel_index_url": "file:///index"},
    {"wheel_index_url": "https://index.example/package.whl"},
    {"exclusions": "one reason"},
    {"exclusions": ["shell `text`"]},
    {"schema_version": SCHEMA["schema_version"]},
    {**SCHEMA, "schema_version": ""},
    {**SCHEMA, "schema_url": "http://packages.example/schemas.whl"},
    {**SCHEMA, "schema_sha256": "bad"},
    {**SCHEMA, "schema_sha256": 7},
    {"requested_versions": {"ovphysx": "0.6.3", "ovstage": ">=0.2"}},
], ids=[
    "unknown-field", "missing-field", "extra-library", "inexact-pair", "version-differs-from-pair",
    "asset-path", "asset-platform", "digest-length", "digest-case", "source-label", "url-http",
    "url-credentials", "url-query", "url-fragment", "url-other-file", "url-without-host",
    "index-credentials", "index-scheme", "index-wheel", "exclusions-type", "exclusions-text",
    "schema-partial", "schema-version", "schema-url", "schema-digest", "schema-digest-type", "request-unmet",
])
def test_parse_rejects_malformed_or_inconsistent_selection(changes):
    raw = {key: value for key, value in {**SELECTION, **changes}.items() if value is not None}
    with pytest.raises(ValueError):
        native.parse_native_ovphysx_selection(json.dumps(raw))


def test_request_validation_keeps_ranges_exact_pins_and_the_named_index():
    chosen = native.parse_native_ovphysx_selection(json.dumps(SELECTION))
    native.validate_native_selection_request(chosen, RANGE)
    native.validate_native_selection_request(chosen, PAIR)
    for unmet in (
        {"ovphysx": ">=0.7", "ovstage": ">=0"},
        {"ovphysx": "0.6.4", "ovstage": ">=0"},
        {"ovphysx": ">=0.6.3"},
        {"ovphysx": {"version": PAIR["ovphysx"], "source": "https://index.example/ovphysx.whl"}, "ovstage": ">=0"},
    ):
        with pytest.raises(ValueError):
            native.validate_native_selection_request(chosen, unmet)

    indexed_request = {"ovphysx": {"version": PAIR["ovphysx"], "source": INDEX}, "ovstage": ">=0"}
    indexed = native.parse_native_ovphysx_selection(json.dumps({**SELECTION, "wheel_index_url": INDEX}))
    native.validate_native_selection_request(indexed, indexed_request)
    native.validate_native_selection_request(indexed, RANGE)
    other_index = {**indexed_request, "ovphysx": {"version": PAIR["ovphysx"], "source": "https://other.example/simple"}}
    with pytest.raises(ValueError, match="wheel source"):
        native.validate_native_selection_request(indexed, other_index)
    # A selection that records no index was frozen from a default this package does not know.
    with pytest.raises(ValueError, match="wheel source"):
        native.validate_native_selection_request(chosen, indexed_request)
    with pytest.raises(ValueError, match="multiple package index"):
        native.validate_native_selection_request(indexed, {**indexed_request, "ovstage": {"version": PAIR["ovstage"], "source": "https://other.example/simple"}})


def test_exact_map_agreement_is_still_available_to_callers():
    assert native.parse_native_ovphysx_selection(json.dumps(SELECTION), PAIR).ovlib_versions == PAIR
    with pytest.raises(ValueError, match="exact"):
        native.parse_native_ovphysx_selection(json.dumps(SELECTION), RANGE)


def test_runner_does_not_choose_the_sdk_and_names_no_host():
    for call in (lambda: native.resolve_native_ovphysx_selection(RANGE),
                 lambda: native.resolve_native_ovphysx_selection(RANGE, env={}),
                 lambda: native.resolve_native_ovphysx_selection(versions=RANGE)):
        with pytest.raises(ValueError, match="--ovphysx-sdk-selection or \\$OVPERF_OVPHYSX_SDK_SELECTION"):
            call()
    assert "://" not in Path(native.__file__).read_text(encoding="utf-8")


@pytest.mark.parametrize("args,env,expected", [
    ([], {}, False),
    (["tests/perf/ovlibs/ovphysx/test_ovphysx_benchmark.py"], {}, False),
    (["tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia_steady[c64]"], {}, True),
    ([r"C:\repo\tests\perf\ovlibs\ovphysx\test_delmia_gpu.py::test_gpu"], {}, True),
    (["/repo/tests/perf/ovlibs/ovphysx/test_ovphysx_joint_control_instancing.py"], {}, True),
    ([], {"OVPERF_OVPHYSX_SDK_BASE_URL": "https://sdk.example/archive/"}, True),
])
def test_native_request_requires_native_intent(args, env, expected):
    assert native.is_native_ovphysx_request({"ovphysx": ">=0.6.3", "ovstage": ">=0.2"}, args, env) is expected
    assert not native.is_native_ovphysx_request({"ovstage": ">=0.2"}, args, env)


# Runner command-line handling of a frozen native selection. These cases need
# only the runner; carrying the selection through a remote run is tested with
# ovperf-remote.

@pytest.fixture
def clean_native_environment(monkeypatch):
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for name in tuple(os.environ):
        if name.startswith(("OVPERF_OVLIB", "OVPERF_OVPHYSX", "OVPERF_OVSTAGE")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("OVPERF_DISABLE_DOTENV_CONFIG", "1")


@pytest.mark.usefixtures("clean_native_environment")
def test_runner_cli_validates_and_exports_frozen_selection():
    args, remaining = runner._parse_args([
        "--ovlib-versions", json.dumps(PAIR),
        "--ovphysx-sdk-selection", json.dumps(SELECTION),
        "tests/perf/ovlibs/ovphysx/test_delmia.py",
    ])
    assert args.ovphysx_sdk_selection.ovlib_versions == PAIR
    assert json.loads(os.environ["OVPERF_OVPHYSX_SDK_SELECTION"])["sdk_sha256"] == SELECTION["sdk_sha256"]
    assert remaining == ["tests/perf/ovlibs/ovphysx/test_delmia.py"]


@pytest.mark.usefixtures("clean_native_environment")
@pytest.mark.parametrize("change", [
    {"sdk_url": "https://untrusted.example/sdk.tar.gz"},
    {"sdk_sha256": "bad"},
    {"unrecognized": "value"},
    {"ovlib_versions": {**PAIR, "ovstage": "0.2.0.377349"}},
])
def test_runner_cli_rejects_invalid_frozen_selection(change):
    with pytest.raises(SystemExit):
        runner._parse_args([
            "--ovlib-versions", json.dumps(PAIR),
            "--ovphysx-sdk-selection", json.dumps({**SELECTION, **change}),
        ])


@pytest.mark.usefixtures("clean_native_environment")
@pytest.mark.parametrize("versions", [
    None,
    {"ovphysx": ">=0.7,<1", "ovstage": ">=0"},
    {"ovphysx": {"version": PAIR["ovphysx"], "source": INDEX}, "ovstage": ">=0"},
], ids=["no-request", "range-excludes-pair", "index-not-recorded"])
def test_runner_cli_rejects_selection_that_does_not_fit_the_request(versions, capsys):
    request = ["--ovlib-versions", json.dumps(versions)] if versions else []
    with pytest.raises(SystemExit):
        runner._parse_args([*request, "--ovphysx-sdk-selection", json.dumps(SELECTION)])
    assert "--ovphysx-sdk-selection:" in capsys.readouterr().err
    assert "OVPERF_OVPHYSX_SDK_SELECTION" not in os.environ


@pytest.mark.usefixtures("clean_native_environment")
@pytest.mark.parametrize("versions", [PAIR, RANGE], ids=["exact", "range"])
def test_native_target_without_selection_starts_pytest_and_freezes_nothing(monkeypatch, tmp_path, versions):
    started = []
    monkeypatch.setattr(runner, "_run_local_pytest", lambda args, *_: started.append(args.ovphysx_sdk_selection) or 0)
    assert runner.run(["--report-dir", str(tmp_path), "--ovlib-versions", json.dumps(versions), NATIVE_TARGET]) == 0
    assert started == [None]
    assert not (tmp_path / "ovphysx-sdk-selection.json").exists()
    assert not (tmp_path / "ovphysx-selection-error.json").exists()
    assert "OVPERF_OVPHYSX_SDK_SELECTION" not in os.environ


@pytest.mark.usefixtures("clean_native_environment")
def test_local_execution_freezes_before_capture(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "_log_ovperf_build", lambda: None)
    captures = []

    def capture(args, argv, history_dir):
        assert args.ovphysx_sdk_selection.ovlib_versions == PAIR
        assert json.loads(os.environ["OVPERF_OVLIB_VERSIONS"]) == PAIR
        assert json.loads(argv[argv.index("--ovlib-versions") + 1]) == PAIR
        assert json.loads(argv[argv.index("--ovphysx-sdk-selection") + 1])["sdk_sha256"] == SELECTION["sdk_sha256"]
        captures.append(argv)
        return 0
    monkeypatch.setattr(runner, "_run_local_nsys_capture", capture)
    monkeypatch.setattr(runner, "_validate_capture_args", lambda *args: None)
    assert runner.run(["--capture", "nsys", "--report-dir", str(tmp_path),
                       "--ovlib-versions", json.dumps(RANGE),
                       "--ovphysx-sdk-selection", json.dumps(SELECTION), NATIVE_TARGET]) == 0
    assert len(captures) == 1
    assert json.loads((tmp_path / "ovphysx-sdk-selection.json").read_text())["ovlib_versions"] == PAIR


@pytest.mark.usefixtures("clean_native_environment")
def test_setup_failure_retains_selected_evidence_without_observed_versions(tmp_path):
    path = tmp_path / "test_fail.py"
    path.write_text("import pytest\n@pytest.fixture(autouse=True)\ndef unavailable():\n    raise RuntimeError('setup unavailable')\ndef test_fail():\n    pass\n")
    assert runner.run(["--report-dir", str(tmp_path / "reports"), "--no-gpu", "--no-history",
                       "--ovlib-versions", json.dumps(PAIR), "--ovphysx-sdk-selection", json.dumps(SELECTION), str(path)]) == 1
    report = json.loads((tmp_path / "reports" / "ovperf-report.json").read_text())
    assert report["ovphysx_sdk_selection"]["sdk_sha256"] == SELECTION["sdk_sha256"]
    assert report["tests"][0]["outcome"] == "failed"
    assert "ovphysx" not in report["tests"][0].get("tool_versions", {})


@pytest.mark.usefixtures("clean_native_environment")
def test_capture_setup_failure_retains_selection_artifact(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "_validate_capture_args", lambda *args: None)
    monkeypatch.setattr(runner, "_run_local_nsys_capture", lambda *args: 2)
    assert runner.run(["--report-dir", str(tmp_path), "--capture", "nsys",
                       "--ovlib-versions", json.dumps(PAIR), "--ovphysx-sdk-selection", json.dumps(SELECTION), "test.py"]) == 2
    assert json.loads((tmp_path / "ovphysx-sdk-selection.json").read_text())["sdk_sha256"] == SELECTION["sdk_sha256"]


@pytest.mark.usefixtures("clean_native_environment")
def test_missing_capture_profiler_retains_supplied_selection(monkeypatch, tmp_path):
    def unavailable(_configured):
        raise runner.CaptureSetupError("nsys unavailable")

    monkeypatch.setattr(runner, "resolve_capture_nsys", unavailable)
    with pytest.raises(SystemExit) as error:
        runner.run(["--report-dir", str(tmp_path), "--capture", "nsys",
                    "--ovlib-versions", json.dumps(PAIR),
                    "--ovphysx-sdk-selection", json.dumps(SELECTION), "test.py"])
    assert error.value.code == 2
    assert json.loads((tmp_path / "ovphysx-sdk-selection.json").read_text())["sdk_sha256"] == SELECTION["sdk_sha256"]
