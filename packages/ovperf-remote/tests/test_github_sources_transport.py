# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""--github-sources in a remote run: frozen once on the controller before dispatch, forwarded to every phase,
restored from the checkpoint on reattach."""
from __future__ import annotations

import json

import pytest

from ovperf import github_source as gs
from ovperf import remote, runner

REPO = "Example-Org/simulation-sample"
COMMIT = "c" * 40
LATEST = json.dumps({REPO: {"release": {"prefix": "devrc/", "version": "~=0.3.0"}}})
FROZEN = json.dumps({REPO: {"release": {"prefix": "devrc/", "version": "~=0.3.0"},
                            "resolved": {"commit": COMMIT, "tag": "devrc/0.3.3", "version": "0.3.3"}}})


class _Transport:
    instances: list["_Transport"] = []

    def __init__(self, token=None, **_):
        self.calls = 0
        _Transport.instances.append(self)

    def releases(self, repository):
        self.calls += 1
        return [{"tag_name": "devrc/0.3.3"}, {"tag_name": "devrc/0.3.1"}]

    def commit(self, repository, ref):
        assert ref == "devrc/0.3.3"
        return COMMIT


@pytest.fixture
def transport(monkeypatch):
    _Transport.instances = []
    monkeypatch.setattr(runner, "HttpTransport", _Transport)
    monkeypatch.setenv("OVPERF_DISABLE_DOTENV_CONFIG", "1")
    monkeypatch.delenv(gs.GITHUB_SOURCES_ENV, raising=False)
    return _Transport


def _config(tmp_path, sources, **overrides):
    return remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, executor_type="gtl", capture="nsys",
                                  github_sources=gs.parse_github_sources(sources), **overrides)


def test_every_remote_phase_receives_the_frozen_sources(tmp_path):
    cfg = _config(tmp_path, FROZEN)
    phases = remote._remote_ovperf_phases(cfg, remote_report_dir="/remote/rep", pytest_args=("node::id",))
    assert len(phases) == 2
    for phase in phases:
        index = phase.index("--github-sources")
        assert gs.parse_github_sources(phase[index + 1])[REPO].resolved.commit == COMMIT
        assert index < phase.index("--")


def test_remote_freezes_once_before_dispatch(transport, monkeypatch, tmp_path):
    monkeypatch.delenv("OVPERF_GTL_REATTACH", raising=False)
    frozen = remote._freeze_github_sources_config(_config(tmp_path, LATEST))
    assert frozen.github_sources[REPO].resolved.version == "0.3.3"
    assert remote._freeze_github_sources_config(frozen) is not None
    assert sum(t.calls for t in transport.instances) == 1  # the second freeze kept the resolution


def test_reattach_restores_the_checkpointed_commit(transport, monkeypatch, tmp_path):
    journal = tmp_path / "gtl" / "journal.json"
    journal.parent.mkdir()
    monkeypatch.setenv("OVPERF_GTL_JOURNAL_PATH", str(journal))
    state = journal.parent / remote._GTL_QUEUE_STATE_FILE
    remote._initialize_gtl_queue_state(state, "run-1", None, github_sources=gs.parse_github_sources(FROZEN))
    monkeypatch.setenv("OVPERF_GTL_REATTACH", "1")
    restored = remote._freeze_github_sources_config(_config(tmp_path, LATEST))
    assert restored.github_sources[REPO].resolved.commit == COMMIT
    assert transport.instances == []  # a release published meanwhile must not change the run


def test_reattach_without_checkpointed_sources_loses_ownership(transport, monkeypatch, tmp_path):
    journal = tmp_path / "gtl" / "journal.json"
    journal.parent.mkdir()
    monkeypatch.setenv("OVPERF_GTL_JOURNAL_PATH", str(journal))
    remote._initialize_gtl_queue_state(journal.parent / remote._GTL_QUEUE_STATE_FILE, "run-1", None)
    monkeypatch.setenv("OVPERF_GTL_REATTACH", "1")
    with pytest.raises(remote.HandoffOwnershipLost):
        remote._freeze_github_sources_config(_config(tmp_path, LATEST))
