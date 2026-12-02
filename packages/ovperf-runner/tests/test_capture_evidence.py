# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import hashlib
from pathlib import Path

import pytest

from ovperf import capture


@pytest.mark.parametrize("version, expected", [("2026.5.1", "2026.5.1"), ("٢026.5.1", None)])
def test_capture_evidence_collector_version_keeps_ascii_initial_digit(tmp_path, version, expected):
    capture.write_capture_evidence(tmp_path, [], 0, diagnostics={"collector_version": version})
    payload = json.loads((tmp_path / "capture-evidence.json").read_text())
    assert payload["collector_version"] == expected


@pytest.mark.parametrize("returncode, finalized, expected", [
    (0, True, "empty"), (1, True, "failed"), (None, True, "failed"),
    (-9, True, "failed"), (124, True, "failed"), (None, False, "empty"),
])
def test_capture_evidence_state_and_exit_code_contract(tmp_path, returncode, finalized, expected):
    capture.write_capture_evidence(tmp_path, [], returncode, finalized=finalized)
    payload = json.loads((tmp_path / "capture-evidence.json").read_text())
    assert payload["capture_state"] == expected
    assert payload["profiler_exit_code"] == (returncode if finalized else None)
    if not finalized:
        assert "failure_reason" not in payload


@pytest.mark.parametrize("name", [None, "phase"])
def test_capture_evidence_does_not_follow_a_planted_sidecar_symlink(tmp_path, name):
    victim = tmp_path / "unrelated.json"
    victim.write_text("retain me")
    sidecar = tmp_path / (f"{name}.capture-evidence.json" if name else "capture-evidence.json")
    sidecar.symlink_to(victim)

    capture.write_capture_evidence(tmp_path, [], 0, output_base=tmp_path / name if name else None)

    assert victim.read_text() == "retain me"
    assert not sidecar.is_symlink()
    payload = json.loads(sidecar.read_text())
    assert payload["schema"] == "ovperf-capture-evidence-v1"
    assert sidecar.read_text() == json.dumps(payload, sort_keys=True) + "\n"


def test_rebinding_does_not_follow_a_sidecar_swapped_after_read(tmp_path, monkeypatch):
    report = tmp_path / "ovperf-report.json"
    before = json.dumps({"tests": [{"nodeid": "owned"}]}).encode()
    report.write_text(json.dumps({"tests": [{"nodeid": "owned", "metrics": []}]}))
    captures = tmp_path / "nsys/captures"
    captures.mkdir(parents=True)
    sidecar = captures / "phase.capture-evidence.json"
    sidecar.write_text(json.dumps({"schema": "ovperf-capture-evidence-v1", "nodeids": ["owned"],
                                   "owning_report_sha256": hashlib.sha256(before).hexdigest()}))
    victim = tmp_path / "unrelated.json"
    victim.write_text("retain me")
    read_bytes = Path.read_bytes

    def swap_after_read(path):
        data = read_bytes(path)
        if path == sidecar:
            path.unlink()
            path.symlink_to(victim)
        return data

    monkeypatch.setattr(Path, "read_bytes", swap_after_read)
    capture.rebind_capture_evidence(report, before)

    assert victim.read_text() == "retain me"
    assert not sidecar.is_symlink()
    assert json.loads(sidecar.read_text())["owning_report_sha256"] == hashlib.sha256(report.read_bytes()).hexdigest()
