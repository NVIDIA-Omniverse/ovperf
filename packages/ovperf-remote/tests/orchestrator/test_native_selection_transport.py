# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import json
import os

import pytest

pytest.importorskip("ovperf.remote", reason="these tests exercise ovperf-remote, which is not installed")

from ovperf import remote, remote_cli  # noqa: E402


PAIR = {"ovphysx": "0.6.4.72118723", "ovstage": "0.2.1.385922"}
NATIVE_TARGET = "tests/perf/ovlibs/ovphysx/test_delmia.py"
SELECTION = {
    "ovlib_versions": PAIR,
    "sdk_source": "official",
    "sdk_version": PAIR["ovphysx"],
    "sdk_asset": "ovphysx-linux-x86_64-0.6.4.72118723.tar.gz",
    "sdk_url": "https://github.com/NVIDIA-Omniverse/PhysX/releases/download/ovphysx-0.6.4/ovphysx-linux-x86_64-0.6.4.72118723.tar.gz",
    "sdk_sha256": "31d84861aff09187cf88f6a1dcf26136b17effae81670a9081a379bd82185b1c",
}


@pytest.fixture(autouse=True)
def clean_native_environment(monkeypatch):
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for name in tuple(os.environ):
        if name.startswith(("OVPERF_OVLIB", "OVPERF_OVPHYSX", "OVPERF_OVSTAGE")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("OVPERF_DISABLE_DOTENV_CONFIG", "1")


@pytest.mark.parametrize("cli", [remote_cli])
def test_cli_validates_and_exports_frozen_selection(cli):
    args, remaining = cli._parse_args([
        "--ovlib-versions", json.dumps(PAIR),
        "--ovphysx-sdk-selection", json.dumps(SELECTION),
        "tests/perf/ovlibs/ovphysx/test_delmia.py",
    ], **({"env": dict(os.environ)} if cli is remote_cli else {}))
    assert args.ovphysx_sdk_selection.ovlib_versions == PAIR
    assert json.loads(os.environ["OVPERF_OVPHYSX_SDK_SELECTION"])["sdk_sha256"] == SELECTION["sdk_sha256"]
    assert remaining == ["tests/perf/ovlibs/ovphysx/test_delmia.py"]


@pytest.mark.parametrize("cli", [remote_cli])
@pytest.mark.parametrize("change", [
    {"sdk_url": "https://untrusted.example/sdk.tar.gz"},
    {"sdk_sha256": "bad"},
    {"unrecognized": "value"},
    {"ovlib_versions": {**PAIR, "ovstage": "0.2.0.377349"}},
])
def test_cli_rejects_invalid_frozen_selection(cli, change):
    with pytest.raises(SystemExit):
        cli._parse_args([
            "--ovlib-versions", json.dumps(PAIR),
            "--ovphysx-sdk-selection", json.dumps({**SELECTION, **change}),
        ], **({"env": dict(os.environ)} if cli is remote_cli else {}))


def test_remote_all_phases_and_checkpoint_retain_selection(tmp_path):
    from ovperf.native_ovphysx_selection import parse_native_ovphysx_selection
    selected = parse_native_ovphysx_selection(json.dumps(SELECTION), PAIR)
    cfg = remote.RemoteRunConfig(
        hosts=(), report_dir=tmp_path, capture="nsys-split",
        ovlib_versions=PAIR, ovphysx_sdk_selection=selected,
    )
    phases = remote._remote_ovperf_phases(
        cfg, remote_report_dir="/reports", pytest_args=("test.py::test",),
    )
    assert len(phases) == 2
    for phase in phases:
        raw = phase[phase.index("--ovphysx-sdk-selection") + 1]
        assert json.loads(raw)["sdk_sha256"] == SELECTION["sdk_sha256"]
        assert json.loads(phase[phase.index("--ovlib-versions") + 1]) == PAIR
    path = tmp_path / "queue-state.json"
    remote._initialize_gtl_queue_state(path, "run-1", None, ovphysx_sdk_selection=selected)
    assert remote._load_gtl_queue_state(path)["ovphysx_sdk_selection"] == json.loads(selected.to_json())
    assert [f.name for f in dataclasses.fields(cfg)[-2:]] == ["ovphysx_sdk_selection", "github_sources"]


def test_programmatic_remote_config_preserves_configured_range_with_selected_pair(tmp_path):
    from ovperf.native_ovphysx_selection import parse_native_ovphysx_selection
    selected = parse_native_ovphysx_selection(json.dumps(SELECTION), PAIR)
    intent = {"ovphysx": ">=0.6.3,<1", "ovstage": ">=0"}
    cfg = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, ovlib_versions=intent, ovphysx_sdk_selection=selected)
    frozen = remote._freeze_native_config(cfg)
    assert frozen.ovlib_versions == intent
    assert frozen.ovphysx_sdk_selection == selected


def test_reattach_uses_checkpoint_without_resolving(monkeypatch, tmp_path):
    from ovperf.native_ovphysx_selection import parse_native_ovphysx_selection
    selected = parse_native_ovphysx_selection(json.dumps(SELECTION), PAIR)
    path = tmp_path / "queue-state.json"
    remote._initialize_gtl_queue_state(path, "run-1", None, ovphysx_sdk_selection=selected)
    monkeypatch.setenv("OVPERF_GTL_REATTACH", "1")
    monkeypatch.setenv("OVPERF_GTL_JOURNAL_PATH", str(tmp_path / "journal.json"))
    monkeypatch.setattr(remote, "resolve_native_ovphysx_selection", lambda *args: pytest.fail("reattach resolved again"))
    cfg = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, executor_type="gtl", ovlib_versions=PAIR)
    assert remote._freeze_native_config(cfg, (NATIVE_TARGET,)).ovphysx_sdk_selection == selected


def test_reattach_rejects_changed_wheel_intent(monkeypatch, tmp_path):
    from ovperf.native_ovphysx_selection import parse_native_ovphysx_selection
    selected = parse_native_ovphysx_selection(json.dumps(SELECTION), PAIR)
    remote._initialize_gtl_queue_state(tmp_path / "queue-state.json", "run-1", None, ovphysx_sdk_selection=selected)
    monkeypatch.setenv("OVPERF_GTL_REATTACH", "1")
    monkeypatch.setenv("OVPERF_GTL_JOURNAL_PATH", str(tmp_path / "journal.json"))
    cfg = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, executor_type="gtl", ovlib_versions={**PAIR, "ovphysx": "0.6.3"})
    with pytest.raises(remote.HandoffOwnershipLost, match="(?i)(request|match|conflict)"):
        remote._freeze_native_config(cfg, (NATIVE_TARGET,))


def test_non_native_pair_does_not_contact_sdk_catalogs(monkeypatch, tmp_path):
    monkeypatch.setattr(remote, "resolve_native_ovphysx_selection", lambda *_: pytest.fail("non-native resolution"))
    config = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, ovlib_versions=PAIR)
    assert remote._freeze_native_config(config, ("test_python.py",)) == config


def test_remote_selection_failure_happens_before_worker_acquisition(monkeypatch, tmp_path, capsys):
    def unavailable(_versions):
        raise ValueError("official catalog unavailable")
    monkeypatch.setattr(remote, "resolve_native_ovphysx_selection", unavailable)
    monkeypatch.setattr(remote, "get_executor", lambda *_: pytest.fail("worker acquisition"))
    config = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, ovlib_versions=PAIR)
    assert remote.run_remote_perf_tests(config, (NATIVE_TARGET,)) == 2
    assert json.loads((tmp_path / "ovphysx-selection-error.json").read_text())["stage"] == "native-selection"
    assert "Traceback" not in capsys.readouterr().err


@pytest.mark.parametrize("missing_file", [False, True])
def test_pre_upgrade_reattach_keeps_claims_without_resolving_or_acquiring(monkeypatch, tmp_path, missing_file):
    if not missing_file:
        remote._initialize_gtl_queue_state(tmp_path / "queue-state.json", "legacy-run", None)
    monkeypatch.setenv("OVPERF_GTL_REATTACH", "1")
    monkeypatch.setenv("OVPERF_GTL_JOURNAL_PATH", str(tmp_path / "journal.json"))
    monkeypatch.setattr(remote, "resolve_native_ovphysx_selection", lambda *_: pytest.fail("must not resolve legacy attempt"))
    monkeypatch.setattr(remote, "get_executor", lambda *_: pytest.fail("must not acquire/release existing claim"))
    config = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, executor_type="gtl",
                                    ovlib_versions={"ovphysx": ">=0.6.3,<1", "ovstage": ">=0"})
    assert remote.run_remote_perf_tests(config, (NATIVE_TARGET,)) == 75
    assert json.loads((tmp_path / "ovphysx-selection-error.json").read_text())["stage"] == "native-selection-recovery"


def test_recovery_diagnostic_write_failure_keeps_ownership_loss_code(monkeypatch, tmp_path, capsys):
    def disk_full(*_args):
        raise OSError("disk full")
    monkeypatch.setenv("OVPERF_GTL_REATTACH", "1")
    monkeypatch.setenv("OVPERF_GTL_JOURNAL_PATH", str(tmp_path / "journal.json"))
    monkeypatch.setattr(remote, "_atomic_write_json", disk_full)
    monkeypatch.setattr(remote, "get_executor", lambda *_: pytest.fail("must not acquire/release"))
    config = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, executor_type="gtl", ovlib_versions=PAIR)
    assert remote.run_remote_perf_tests(config, (NATIVE_TARGET,)) == 75
    assert "native-selection-recovery" in capsys.readouterr().err
