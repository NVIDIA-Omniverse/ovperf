# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The default worker command works for projects without the workspace's groups."""

import pytest

from ovperf import remote

PYPROJECT = """[project]
name = "bench"
version = "0"
dependencies = ["ovperf-runner"]
{groups}
"""


def _phase(tmp_path, monkeypatch, groups, command=remote.DEFAULT_REMOTE_OVPERF_COMMAND):
    (tmp_path / "pyproject.toml").write_text(PYPROJECT.format(groups=groups), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path, remote_ovperf_command=command)
    return remote._remote_ovperf_command(config, remote_report_dir="/r", pytest_args=(),
                                         run_git=remote.GitMetadata(repository=None, commit_sha=None, source="none"))


def test_project_without_groups_gets_a_plain_uv_run(tmp_path, monkeypatch):
    assert _phase(tmp_path, monkeypatch, "")[:4] == ("uv", "run", "--no-dev", "ovperf")


def test_project_with_a_perf_group_keeps_it(tmp_path, monkeypatch):
    phase = _phase(tmp_path, monkeypatch, '[dependency-groups]\nperf = ["botocore"]\n')

    assert phase[:6] == ("uv", "run", "--no-dev", "--group", "perf", "ovperf")


def test_agentic_default_keeps_only_defined_groups(tmp_path, monkeypatch):
    phase = _phase(tmp_path, monkeypatch, '[dependency-groups]\nperf = []\n',
                   command=remote._DEFAULT_REMOTE_OVPERF_COMMAND_AGENTIC)

    assert phase[:6] == ("uv", "run", "--no-dev", "--group", "perf", "ovperf")


@pytest.mark.parametrize("command", ["uv run --group perf ovperf", "ovperf"])
def test_custom_command_is_used_as_given(tmp_path, monkeypatch, command):
    assert " ".join(_phase(tmp_path, monkeypatch, "", command=command)).startswith(command)


def test_unknown_project_keeps_the_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert remote._remote_command_for_project(remote.DEFAULT_REMOTE_OVPERF_COMMAND, tmp_path) == (
        remote.DEFAULT_REMOTE_OVPERF_COMMAND
    )


def test_python_310_reader_finds_group_names(tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_tomllib(name, *args, **kwargs):
        if name == "tomllib":
            raise ModuleNotFoundError(name)
        return real_import(name, *args, **kwargs)

    (tmp_path / "pyproject.toml").write_text(
        PYPROJECT.format(groups='[dependency-groups]\nperf = ["a"]\n"agentic" = []\n\n[tool.x]\ny = 1\n'),
        encoding="utf-8",
    )
    monkeypatch.setattr(builtins, "__import__", no_tomllib)

    assert remote._project_dependency_groups(tmp_path) == frozenset({"perf", "agentic"})


@pytest.mark.parametrize("name", ["Perf", "PERF", '"perf"'])
def test_group_names_compare_like_uv_does(tmp_path, monkeypatch, name):
    # uv normalizes group names, so `--group perf` selects a group written Perf.
    phase = _phase(tmp_path, monkeypatch, f"[dependency-groups]\n{name} = []\n")

    assert phase[:6] == ("uv", "run", "--no-dev", "--group", "perf", "ovperf")


def _without_tomllib(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_tomllib(name, *args, **kwargs):
        if name == "tomllib":
            raise ModuleNotFoundError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_tomllib)


@pytest.mark.parametrize("groups", [
    "[dependency-groups]  # benchmark dependencies\nPerf_Suite = []\nperf = []\n",
    "[dependency-groups]\n# comment\nperf = []\n",
])
def test_python_310_reader_accepts_comments_and_normalizes_names(tmp_path, monkeypatch, groups):
    (tmp_path / "pyproject.toml").write_text(PYPROJECT.format(groups=groups), encoding="utf-8")
    _without_tomllib(monkeypatch)

    assert "perf" in remote._project_dependency_groups(tmp_path)
    assert remote._remote_command_for_project(remote.DEFAULT_REMOTE_OVPERF_COMMAND, tmp_path) == (
        remote.DEFAULT_REMOTE_OVPERF_COMMAND
    )


def test_python_310_reader_keeps_the_command_when_it_cannot_find_the_table(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text(
        'dependency-groups = { perf = ["botocore"] }\n\n' + PYPROJECT.format(groups=""), encoding="utf-8")
    _without_tomllib(monkeypatch)

    assert remote._remote_command_for_project(remote.DEFAULT_REMOTE_OVPERF_COMMAND, tmp_path) == (
        remote.DEFAULT_REMOTE_OVPERF_COMMAND
    )
