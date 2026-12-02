# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The command line: help for every option and plugins that load only when chosen."""

import importlib.metadata
import os
import sys

import pytest

from ovperf import executors, remote_cli


@pytest.fixture
def broken_plugin(monkeypatch):
    entry = importlib.metadata.EntryPoint(name="broken", value="rr_missing_module:Executor",
                                          group=executors.ENTRY_POINT_GROUP)
    real = importlib.metadata.entry_points

    def entry_points(**kwargs):
        if kwargs.get("group") == executors.ENTRY_POINT_GROUP:
            return [entry]
        return real(**kwargs)

    monkeypatch.setattr(executors.importlib.metadata, "entry_points", entry_points)
    monkeypatch.setattr(executors, "_REGISTRY", dict(executors._REGISTRY))
    monkeypatch.setattr(executors, "_DISCOVERY_DONE", False)


def test_every_option_has_help(capsys):
    with pytest.raises(SystemExit) as raised:
        remote_cli._parse_args(["--help"], env={})

    assert raised.value.code == 0
    out = capsys.readouterr().out
    parser_options = [line.strip().split()[0].rstrip(",") for line in out.splitlines()
                      if line.startswith("  --") or line.startswith("  -h")]
    assert "--remote-dotenv-file" in parser_options
    for line in out.splitlines():
        # An option whose help is missing ends its line with the metavar and has no indented text after it.
        if line.startswith("  --"):
            following = out.splitlines()[out.splitlines().index(line) + 1]
            assert len(line.split("  ")) > 2 or following.startswith(" " * 10), line


def test_broken_unselected_plugin_does_not_block_help_or_other_executors(broken_plugin, capsys):
    with pytest.raises(SystemExit) as raised:
        remote_cli._parse_args(["--help"], env={})
    assert raised.value.code == 0
    assert "broken" in capsys.readouterr().out

    args, _ = remote_cli._parse_args(["--executor-type", "dummy"], env={})
    assert args.executor_type == "dummy"


def test_selecting_a_broken_plugin_is_one_error_line(broken_plugin, capsys):
    with pytest.raises(SystemExit) as raised:
        remote_cli._parse_args(["--executor-type", "broken"], env={})

    assert raised.value.code == 2
    err = capsys.readouterr().err
    assert "could not load executor" in err and "broken" in err
    assert "Traceback" not in err


def test_console_command_is_declared():
    if sys.version_info >= (3, 11):
        import tomllib
        from pathlib import Path

        pyproject = Path(remote_cli.__file__).parents[2] / "pyproject.toml"
        if pyproject.is_file():
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
            assert data["project"]["scripts"]["ovperf-remote"] == "ovperf.remote_cli:main"


def test_local_worker_refuses_capture_without_running_tests(tmp_path, monkeypatch):
    from ovperf import remote

    def fail_main(args, plugins):
        raise AssertionError("the local worker ran tests it cannot capture")

    monkeypatch.setattr(remote.pytest, "main", fail_main)
    worker = remote.WorkerRun(host="localhost", run_name="local", transport="local")
    config = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, capture="nsys")

    result = remote._run_local_worker(config=config, worker=worker, report_dir=tmp_path, pytest_args=("tests",))

    assert result["outcome"] == "failed"
    assert result["exitstatus"] != 0
    assert "not supported on the local worker" in result["errors"][0]
    assert "--no-localhost" in result["errors"][0]


def test_capture_runs_use_only_the_ssh_workers(tmp_path, capsys):
    from ovperf import remote

    config = remote.RemoteRunConfig(hosts=("user@worker.example.com",), report_dir=tmp_path, capture="nsys")
    plain = remote.RemoteRunConfig(hosts=("user@worker.example.com",), report_dir=tmp_path)

    assert [w.transport for w in remote.SshExecutor().acquire(config)] == ["ssh"]
    assert "local worker skipped" in capsys.readouterr().out
    assert [w.transport for w in remote.SshExecutor().acquire(plain)] == ["local", "ssh"]


def test_help_works_with_a_bad_setting_or_a_broken_named_executor(monkeypatch, capsys):
    monkeypatch.setenv("OVPERF_EXECUTORS", "rr_missing_module:Executor")
    monkeypatch.setattr(executors, "_REGISTRY", dict(executors._REGISTRY))
    monkeypatch.setattr(executors, "_DISCOVERY_DONE", False)

    with pytest.raises(SystemExit) as raised:
        remote_cli._parse_args(["--help"], env={"OVPERF_SSH_TIMEOUT_SECONDS": "not-a-number"})

    assert raised.value.code == 0
    assert "--remote-dotenv-file" in capsys.readouterr().out
    # Without --help each of them still stops the run with one error line.
    with pytest.raises(SystemExit) as raised:
        remote_cli._parse_args(["--executor-type", "dummy"], env={})
    assert raised.value.code == 2
    assert "could not load executor" in capsys.readouterr().err
    monkeypatch.delenv("OVPERF_EXECUTORS")
    with pytest.raises(SystemExit) as raised:
        remote_cli._parse_args(["--executor-type", "dummy"], env={"OVPERF_SSH_TIMEOUT_SECONDS": "not-a-number"})
    assert raised.value.code == 2
    assert "must be a number" in capsys.readouterr().err


def test_ssh_host_option_replaces_the_host_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'bench'\n", encoding="utf-8")
    hosts_file = tmp_path / "hosts.txt"
    hosts_file.write_text("# workers\nuser@from-file.example.com\n", encoding="utf-8")
    env = {"OVPERF_SSH_HOSTS": "user@from-env.example.com", "OVPERF_SSH_HOSTS_FILE": str(hosts_file)}

    args, _ = remote_cli._parse_args(
        ["--ssh-host", "user@a.example.com,user@b.example.com", "--ssh-host", "c.example.com"], env=env)
    assert args.ssh_hosts == ["user@a.example.com", "user@b.example.com", "c.example.com"]

    args, _ = remote_cli._parse_args([], env=env)
    assert args.ssh_hosts == ["user@from-env.example.com", "user@from-file.example.com"]


def test_no_localhost_without_hosts_names_every_way_to_give_one(capsys):
    with pytest.raises(SystemExit):
        remote_cli._parse_args(["--no-localhost"], env={})

    assert "--ssh-host" in capsys.readouterr().err


def test_a_dotenv_that_is_not_utf8_never_ends_in_a_traceback(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OVPERF_DISABLE_DOTENV_CONFIG", raising=False)
    (tmp_path / ".env").write_bytes(b"NOTE=caf\xe9\n")

    with pytest.raises(SystemExit) as raised:
        remote_cli.main(["--help"])
    assert raised.value.code == 0
    assert "usage: ovperf-remote" in capsys.readouterr().out

    with pytest.raises(SystemExit) as raised:
        remote_cli.main(["--executor-type", "dummy", "--no-history", "--report-dir", str(tmp_path / "r")])
    assert raised.value.code == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and ".env" in err[0] and "UTF-8" in err[0]


def test_a_named_dotenv_that_is_not_utf8_is_one_error_line(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'bench'\n", encoding="utf-8")
    (tmp_path / "remote.env").write_bytes(b"\xff\xfeA\x00=\x001\x00")

    with pytest.raises(SystemExit) as raised:
        remote_cli._parse_args(["--ssh-host", "user@worker.example.com", "--remote-dotenv-file", "remote.env"], env={})

    assert raised.value.code == 2
    assert "not UTF-8" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="needs a folder the user cannot write")
@pytest.mark.parametrize("target", ["read-only folder", "folder in place of the file"])
def test_report_file_destination_is_checked_before_the_run(tmp_path, monkeypatch, capsys, target):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(remote_cli, "run_remote_perf_tests", lambda *a, **k: pytest.fail("the run started"))
    if target == "read-only folder":
        folder = tmp_path / "ro"
        folder.mkdir()
        folder.chmod(0o555)
        report_file = folder / "r.json"
    else:
        report_file = tmp_path / "r.json"
        report_file.mkdir()

    try:
        with pytest.raises(SystemExit) as raised:
            remote_cli.main(["--executor-type", "dummy", "--no-history", "--report-dir", str(tmp_path / "r"),
                             "--report-file", str(report_file)])
    finally:
        if target == "read-only folder":
            folder.chmod(0o755)

    assert raised.value.code == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "--report-file" in err[0]


class _NamedBar:
    name = "bar"
    steps = ()

    def acquire(self, config):
        return ()

    def release(self, workers, *, config):
        return None

    def run_job(self, job, *, config, report_dir, run_id):
        return {}


def test_plugin_entry_point_name_must_equal_the_executor_name(monkeypatch):
    import types

    module = types.ModuleType("rr_named_bar")
    module.Executor = _NamedBar
    monkeypatch.setitem(sys.modules, "rr_named_bar", module)
    entry = importlib.metadata.EntryPoint(name="foo", value="rr_named_bar:Executor", group=executors.ENTRY_POINT_GROUP)
    real = importlib.metadata.entry_points

    def entry_points(**kwargs):
        if kwargs.get("group") == executors.ENTRY_POINT_GROUP:
            return [entry]
        return real(**kwargs)

    monkeypatch.setattr(executors.importlib.metadata, "entry_points", entry_points)
    monkeypatch.setattr(executors, "_REGISTRY", dict(executors._REGISTRY))

    with pytest.raises(executors.ExecutorLoadError, match="'bar'"):
        executors.get_executor("foo")
    with pytest.raises(executors.ExecutorLoadError, match="'bar'"):
        executors.load_entry_point_executors()
