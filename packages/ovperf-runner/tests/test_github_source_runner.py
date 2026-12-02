# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""--github-sources in the runner: resolved once, kept when already frozen, exported to the test process and to
capture passes, and written to the report."""
from __future__ import annotations

import json

import pytest

from ovperf import github_source as gs
from ovperf import runner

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


def _run(monkeypatch, tmp_path, argv):
    seen = {}

    def local_pytest(args, pytest_args, history_dir):
        seen["args"] = args
        seen["env"] = gs.job_sources_from_env()
        return 0
    monkeypatch.setattr(runner, "_run_local_pytest", local_pytest)
    code = runner.run(["--report-dir", str(tmp_path), "--no-history", *argv, "tests/perf"])
    return code, seen


def test_runner_parses_github_sources(transport):
    args, _ = runner._parse_args(["--github-sources", LATEST, "tests/perf"])
    assert args.github_sources[REPO].selector.release.version == "~=0.3.0"


def test_runner_rejects_invalid_github_sources(transport):
    with pytest.raises(SystemExit):
        runner._parse_args(["--github-sources", json.dumps({REPO: {"release": {"prefix": "devrc/", "version": "0.3"}}}), "tests/perf"])


def test_runner_resolves_once_and_exports_the_frozen_sources(transport, monkeypatch, tmp_path):
    code, seen = _run(monkeypatch, tmp_path, ["--github-sources", LATEST])
    assert code == 0
    assert sum(t.calls for t in transport.instances) == 1
    frozen = seen["env"][REPO].resolved
    assert (frozen.commit, frozen.tag, frozen.version) == (COMMIT, "devrc/0.3.3", "0.3.3")
    assert seen["args"].github_sources[REPO].resolved == frozen


def test_runner_keeps_a_frozen_selection(transport, monkeypatch, tmp_path):
    code, seen = _run(monkeypatch, tmp_path, ["--github-sources", FROZEN])
    assert code == 0 and transport.instances == []
    assert seen["env"][REPO].resolved.commit == COMMIT


@pytest.mark.parametrize("error, kind", [(gs.ResolutionError("401"), "GitHub could not be asked"),
                                         (gs.NoMatch("no 0.4"), "no matching source")])
def test_runner_fails_without_substituting(transport, monkeypatch, tmp_path, capsys, error, kind):
    def fail(self, repository):
        raise error
    monkeypatch.setattr(_Transport, "releases", fail)
    code, seen = _run(monkeypatch, tmp_path, ["--github-sources", LATEST])
    assert code == 2 and "args" not in seen
    assert kind in capsys.readouterr().err


def test_report_carries_the_frozen_sources(tmp_path):
    from ovperf.plugin import OvPerfPlugin
    plugin = OvPerfPlugin(tmp_path, gpu_enabled=False, github_sources=gs.parse_github_sources(FROZEN))
    plugin._write_report(0)
    report = json.loads((tmp_path / "ovperf-report.json").read_text())
    assert report["github_sources"][REPO]["resolved"]["version"] == "0.3.3"


def test_capture_passes_read_the_frozen_selection_from_the_environment(transport, monkeypatch, tmp_path):
    """A capture re-invokes ovperf with the argument vector: GitHub's answer reaches it through the environment only."""
    seen = {}

    def nsys(args, argument_vector, history_dir):
        seen["argv"] = list(argument_vector)
        seen["env"] = gs.job_sources_from_env()
        return 0
    monkeypatch.setattr(runner, "_run_local_nsys_capture", nsys)
    monkeypatch.setattr(runner, "_validate_capture_args", lambda *a: None)
    code = runner.run(["--report-dir", str(tmp_path), "--no-history", "--capture", "nsys", "--github-sources", LATEST, "tests/perf"])
    assert code == 0
    assert not any(item.startswith("--github-sources") for item in seen["argv"])
    assert seen["env"][REPO].resolved.commit == COMMIT
