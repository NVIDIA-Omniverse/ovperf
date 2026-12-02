# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from ovperf import hardware as hardware_module

# These tests check the repository's document-hardware skill script against
# the runner's hardware module; outside the repository there is no script.
_SCRIPT_PATH = (
    Path(__file__).resolve().parents[3]
    / ".agents"
    / "skills"
    / "document-hardware"
    / "scripts"
    / "update_hardware_doc.py"
)
pytestmark = pytest.mark.skipif(not _SCRIPT_PATH.is_file(), reason="needs the repository's document-hardware skill")


def _load_update_hardware_doc_module():
    script_path = _SCRIPT_PATH
    spec = importlib.util.spec_from_file_location("update_hardware_doc", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _hardware_payload() -> dict:
    return hardware_module.build_hardware_fingerprint(
        {
            "cpu": {"model_name": "Test CPU", "governors": ["performance"]},
            "gpu": {
                "available": True,
                "source": "nvidia-smi",
                "error": None,
                "gpus": [{"name": "Test GPU", "driver_version": "555.42.06"}],
            },
            "memory": {"total_bytes": 64 * 1024**3},
            "os": {"system": "Linux", "release": "6.8.0-test", "os_release": {}},
        }
    )


def test_update_hardware_doc_writes_payload_file_and_summary(tmp_path) -> None:
    module = _load_update_hardware_doc_module()
    payload = _hardware_payload()
    input_path = tmp_path / "input-hardware.json"
    doc_path = tmp_path / "HARDWARE.md"
    input_path.write_text(json.dumps(payload), encoding="utf-8")

    assert module.main(["--hardware-json", str(input_path), "--doc", str(doc_path)]) == 0

    hardware_path = tmp_path / "hardware" / f"{payload['hash']}.json"
    assert json.loads(hardware_path.read_text(encoding="utf-8")) == payload

    doc = doc_path.read_text(encoding="utf-8")
    assert f"<!-- hardware-config:start {payload['hardware_config_hash']} -->" in doc
    assert f"### test-cpu-test-gpu-{payload['hardware_config_hash'][:6]}" in doc
    assert (
        f"| Hardware label | `test-cpu-test-gpu-{payload['hardware_config_hash'][:6]}` |"
        in doc
    )
    assert f"[`hardware/{payload['hash']}.json`](hardware/{payload['hash']}.json)" in doc
    assert f"| Hardware config hash | `{payload['hardware_config_hash']}` |" in doc
    assert "```json" not in doc
    assert "hardware-json:input-hardware.json" in doc


def test_update_hardware_doc_stores_custom_hardware_label(tmp_path) -> None:
    module = _load_update_hardware_doc_module()
    payload = _hardware_payload()
    input_path = tmp_path / "input-hardware.json"
    doc_path = tmp_path / "HARDWARE.md"
    input_path.write_text(json.dumps(payload), encoding="utf-8")

    assert (
        module.main(
            [
                "--hardware-json",
                str(input_path),
                "--doc",
                str(doc_path),
                "--hardware-label",
                "DGX-Spark-Linux",
            ]
        )
        == 0
    )

    doc = doc_path.read_text(encoding="utf-8")
    assert "### DGX-Spark-Linux" in doc
    assert "| Hardware label | `DGX-Spark-Linux` |" in doc


def test_update_hardware_doc_upserts_by_config_hash(tmp_path) -> None:
    module = _load_update_hardware_doc_module()
    first_payload = _hardware_payload()
    changed_details = json.loads(json.dumps(first_payload["details"]))
    changed_details["memory"]["total_bytes"] -= 12345
    second_payload = hardware_module.build_hardware_fingerprint(changed_details)
    assert first_payload["hash"] != second_payload["hash"]
    assert first_payload["hardware_config_hash"] == second_payload["hardware_config_hash"]

    doc_path = tmp_path / "HARDWARE.md"
    first_path = tmp_path / "first-hardware.json"
    second_path = tmp_path / "second-hardware.json"
    first_path.write_text(json.dumps(first_payload), encoding="utf-8")
    second_path.write_text(json.dumps(second_payload), encoding="utf-8")

    assert module.main(["--hardware-json", str(first_path), "--doc", str(doc_path)]) == 0
    assert module.main(["--hardware-json", str(second_path), "--doc", str(doc_path)]) == 0

    doc = doc_path.read_text(encoding="utf-8")
    assert doc.count("<!-- hardware-config:start ") == 1
    assert f"`{second_payload['hash']}`" in doc
    assert f"`{first_payload['hash']}`" not in doc
    assert (tmp_path / "hardware" / f"{first_payload['hash']}.json").exists()
    assert (tmp_path / "hardware" / f"{second_payload['hash']}.json").exists()


def test_update_hardware_doc_normalizes_older_identifying_payloads(tmp_path) -> None:
    module = _load_update_hardware_doc_module()
    payload = _hardware_payload()
    payload["hash"] = "oldhash123456"
    payload["fingerprint"] = "cpu=Test CPU;gpu=Test GPU;h=oldhash123456"
    payload["details"]["gpu"]["error"] = (
        "Command '['/home/alice/bin/nvidia-smi', "
        "'--query-gpu=index,name,uuid,driver_version,memory.total']' "
        "returned non-zero exit status 6."
    )
    payload["details"]["gpu"]["gpus"][0]["uuid"] = "GPU-secret"
    input_path = tmp_path / "older-report-hardware.json"
    doc_path = tmp_path / "HARDWARE.md"
    input_path.write_text(json.dumps(payload), encoding="utf-8")

    assert module.main(["--hardware-json", str(input_path), "--doc", str(doc_path)]) == 0

    [hardware_path] = (tmp_path / "hardware").glob("*.json")
    normalized = json.loads(hardware_path.read_text(encoding="utf-8"))

    assert hardware_path.stem == normalized["hash"]
    assert normalized["hash"] != "oldhash123456"
    assert normalized["fingerprint_format"] == "compact-v1"
    assert normalized["hardware_config_format"] == "soft-config-v1"
    assert " " not in normalized["fingerprint"]
    assert "uuid" not in normalized["details"]["gpu"]["gpus"][0]
    assert normalized["details"]["gpu"]["error"] == "nvidia-smi exited with status 6"
    assert "/home/alice" not in json.dumps(normalized)
