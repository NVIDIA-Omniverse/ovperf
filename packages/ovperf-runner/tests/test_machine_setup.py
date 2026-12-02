# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The machine-setup record: what was applied, not what was asked for."""
import json

import pytest

from ovperf.machine_setup import collect, state_path


def _state(**applied):
    return {
        "ts": "2026-09-29T00:00:00+00:00",
        "governor": "schedutil",
        "guest_observed": {
            "clocksource": "kvm-clock", "virt": "hypervisor",
            "container": True, "gpu_virtualization_mode": "Pass-Through",
        },
        "per_gpu": [
            {"index": 0, "gpu_lock_applied": "2302",
             "clocks_max_sm": 2430, "supported_gr_max": 2430},
        ],
        "applied": {
            "mode": "S", "profile": "stability", "guest": True, "cpu_scope": "host",
            "governor": None, "boost": None, "cpu_pin_khz": None,
            "persistence_mode": True, "gpu_lock_mhz": {"0": 2302},
            **applied,
        },
    }


def _write(tmp_path, payload):
    path = tmp_path / "state.json"
    path.write_text(json.dumps(payload))
    return path


def test_a_locked_box_and_a_free_boosting_one_are_distinguishable(tmp_path):
    # The whole point: two rows that used to look identical.
    locked = collect(_write(tmp_path, _state()))
    assert locked["requested"]["gpu_lock_mhz"] == {"0": 2302}
    assert locked["profile"] == "stability"

    free = _state(profile="peak", mode="P", gpu_lock_mhz={})
    free["per_gpu"][0]["gpu_lock_applied"] = "none"
    unlocked = collect(_write(tmp_path, free))
    assert unlocked["requested"]["gpu_lock_mhz"] == {}
    assert unlocked["gpus"][0]["lock_mhz"] is None


def test_the_cpu_rows_report_what_was_asked_not_what_the_profile_implies(tmp_path):
    # "stability" on a virtualised runner locks the GPU and leaves the CPU alone, because
    # the governor is hypervisor state. When the host playbook ships the same profile will
    # pin it. Recording the profile alone would make those two runs indistinguishable.
    record = collect(_write(tmp_path, _state()))
    assert record["profile"] == "stability"
    assert record["requested"]["governor"] is None
    assert record["cpu_scope"] == "host"


def test_what_other_recorders_already_observe_is_not_copied(tmp_path):
    # hardware_fingerprint carries cpu.governors into the DB row, and the collector records
    # cpu.governor, per-GPU persistence_mode, container.in_container and os.boot_id. A
    # second copy here would let the two disagree with nothing to say which is right, and
    # the observation is always the better witness.
    record = collect(_write(tmp_path, _state()))
    assert "as_found" not in record
    assert "persistence_mode" not in record["requested"]
    assert set(record["observed"]) == {"clocksource", "gpu_virtualization_mode"}


def test_both_the_lock_and_what_the_board_claims_are_kept(tmp_path):
    # They disagree in practice: a board can advertise a clock in its supported table and
    # decline to hold it with no throttle reason set.
    gpu = collect(_write(tmp_path, _state()))["gpus"][0]
    # An int, not the string the state file holds: a query compares it against the
    # board's own numbers, and one field must not be sometimes text and sometimes a number.
    assert gpu == {"index": 0, "lock_mhz": 2302,
                   "clocks_max_sm": 2430, "supported_gr_max": 2430}


def test_the_guest_observations_come_along(tmp_path):
    observed = collect(_write(tmp_path, _state()))["observed"]
    assert observed["clocksource"] == "kvm-clock"
    assert observed["gpu_virtualization_mode"] == "Pass-Through"


@pytest.mark.parametrize("payload", ["", "not json", "[]", '{"ts": "x"}'])
def test_nothing_recorded_is_none_rather_than_an_empty_record(tmp_path, payload):
    # None, so the caller omits the key. "Not recorded" and "recorded as unchanged" are
    # different claims, and every row written before this existed is the first.
    path = tmp_path / "state.json"
    path.write_text(payload)
    assert collect(path) is None


def test_a_missing_state_file_never_raises(tmp_path):
    # The record is evidence about a run, not part of it: it must not fail a benchmark
    # that has already produced its numbers.
    assert collect(tmp_path / "absent.json") is None


def test_the_state_path_matches_what_the_script_uses(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_STATE", str(tmp_path / "x.json"))
    assert state_path() == tmp_path / "x.json"
    monkeypatch.delenv("BENCH_STATE")
    assert state_path().name == ".bench-setup-state.json"


@pytest.mark.parametrize("per_gpu", [3, "gpu0", {"index": 0}])
def test_malformed_per_gpu_state_does_not_raise(tmp_path, per_gpu):
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"applied": {"profile": "stability"}, "per_gpu": per_gpu}), encoding="utf-8")

    record = collect(path)

    assert record is not None
    assert record["gpus"] == []
