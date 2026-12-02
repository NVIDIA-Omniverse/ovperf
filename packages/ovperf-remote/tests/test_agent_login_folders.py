# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Named agent login files go to a private folder of the run on each worker, removed after the run.

The worker account's own Codex, Claude Code and OpenCode files are never read, written or chmod-ed.
"""

import dataclasses
import json
import os
import shutil
import stat
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ovperf import remote

pytestmark = pytest.mark.skipif(sys.platform == "win32" or shutil.which("sh") is None, reason="needs a POSIX shell")

# The worker account's own files: path below its home, content, mode.
OWN = {
    ".codex/auth.json": ('{"token": "worker-own-codex"}', 0o600),
    ".codex/config.toml": ("model = 'worker-own'\n", 0o644),
    ".claude/.credentials.json": ('{"token": "worker-own-claude"}', 0o600),
    ".claude/settings.json": ('{"own": true}', 0o644),
    ".claude/hooks/on-start.sh": ("#!/bin/sh\n", 0o755),
    ".claude.json": ('{"projects": {"own": {}}}', 0o600),
    ".config/opencode/opencode.json": ('{"model": "worker-own"}', 0o644),
    ".local/share/opencode/auth.json": ('{"token": "worker-own-opencode"}', 0o600),
}
# The login files the user names on the controller: path below the local home, content.
NAMED = {
    ".codex/auth.json": '{"token": "run-codex"}',
    ".codex/config.toml": "model = 'run'\n",
    ".claude/.credentials.json": '{"token": "run-claude"}',
    ".claude/settings.json": '{"run": true}',
    ".claude.json": '{"projects": {"run": {}}}',
    ".config/opencode/opencode.json": '{"model": "run"}',
    ".config/opencode/tui.json": '{"theme": "run"}',
    ".local/share/opencode/auth.json": '{"token": "run-opencode"}',
}
ALL_LOGINS = ("codex", "claude", "opencode-config", "opencode-data")

FAKE_SSH = "#!/bin/sh\n# Stand-in for ssh: run the remote script here, as the worker account.\nshift $(($# - 1))\nHOME={home} exec sh -c \"$1\"\n"
# Stand-in for uv: `uv run` records what the job's environment gives an agent tool, then starts opencode by name.
FAKE_UV = """#!/bin/sh
[ "$1" = run ] || exit 0
for name in HOME CODEX_HOME CLAUDE_CONFIG_DIR OPENCODE_CONFIG_DIR XDG_DATA_HOME XDG_CONFIG_HOME; do
  eval "value=\\${{$name-<unset>}}"
  printf 'job:%s=%s\\n' "$name" "$value" >> {log}
done
[ -z "${{CODEX_HOME:-}}" ] || printf 'codex-auth:%s\\n' "$(cat "$CODEX_HOME/auth.json")" >> {log}
[ -z "${{CLAUDE_CONFIG_DIR:-}}" ] || printf 'claude-home-file:%s\\n' "$(cat "$CLAUDE_CONFIG_DIR/.claude.json")" >> {log}
if command -v opencode >/dev/null; then opencode run; fi
exit {status}
"""
# Stand-in for the worker's own opencode: records the login it would read.
FAKE_OPENCODE = """#!/bin/sh
data="${{XDG_DATA_HOME:-$HOME/.local/share}}"
printf 'opencode:data=%s\\n' "$data" >> {log}
printf 'opencode:auth=%s\\n' "$(cat "$data/opencode/auth.json")" >> {log}
"""


def _write(root, files):
    for relative, entry in files.items():
        text, mode = entry if isinstance(entry, tuple) else (entry, 0o600)
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        path.chmod(mode)


def _snapshot(root):
    return {str(path.relative_to(root)): (path.read_text(encoding="utf-8"), stat.S_IMODE(path.stat().st_mode))
            for path in sorted(root.rglob("*")) if path.is_file() and ".ovperf" not in path.relative_to(root).parts}


@pytest.fixture
def worker(tmp_path, monkeypatch):
    """A stand-in worker account with its own agent files, and the controller's named login files."""
    home, local, bin_dir = tmp_path / "worker-home", tmp_path / "local-home", tmp_path / "bin"
    for folder in (home, local, bin_dir):
        folder.mkdir(mode=0o700)
    _write(home, OWN)
    _write(local, NAMED)
    log = tmp_path / "job.log"
    programs = {"ssh": FAKE_SSH.format(home=home), "uv": FAKE_UV.format(log=log, status=0),
                "opencode": FAKE_OPENCODE.format(log=log)}
    for name, text in programs.items():
        (bin_dir / name).write_text(text, encoding="utf-8")
        (bin_dir / name).chmod(0o700)
    monkeypatch.setenv("HOME", str(local))
    for name in ("CODEX_HOME", "CLAUDE_CONFIG_DIR", "OPENCODE_CONFIG_DIR", "OPENCODE_CONFIG", "OPENCODE_TUI_CONFIG",
                 "XDG_CONFIG_HOME", "XDG_DATA_HOME"):
        monkeypatch.delenv(name, raising=False)
    files = {tool: tuple(local / relative for relative in NAMED if relative.startswith(prefixes))
             for tool, prefixes in (("codex", (".codex/",)), ("claude", (".claude",)),
                                    ("opencode", (".config/opencode/", ".local/share/opencode/")))}
    config = remote.RemoteRunConfig(
        hosts=("worker",), report_dir=tmp_path / "report", ssh_command=str(bin_dir / "ssh"),
        codex_auth_files=files["codex"], claude_auth_files=files["claude"], opencode_auth_files=files["opencode"])
    (tmp_path / "report").mkdir()
    run_folder = home / ".ovperf" / "runs" / "run-1"
    env = {"HOME": str(home), "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}", "LANG": "C.UTF-8"}
    return SimpleNamespace(home=home, bin=bin_dir, log=log, config=config, env=env, tmp=tmp_path,
                           run_folder=run_folder, agent_home=run_folder / ".agent-home", own=_snapshot(home))


def _upload_all(worker):
    results = []
    for upload in (remote._upload_remote_codex_auth, remote._upload_remote_claude_auth,
                   remote._upload_remote_opencode_auth):
        results.append(upload(config=worker.config, host="worker", report_dir=worker.tmp / "report",
                              metadata_dir=worker.tmp / "report", agent_home=str(worker.agent_home)))
    return results


def _launch(worker, *, logins=ALL_LOGINS, env=None):
    workdir = worker.home / ".ovperf" / "workspace-run-1-w"
    workdir.mkdir(parents=True, exist_ok=True)
    script = remote._remote_run_script(
        worker_host="worker", worker_run_name="w", remote_workdir=str(workdir),
        remote_report_dir=str(worker.run_folder / "w"), remote_commands=(("uv", "run", "ovperf"),),
        agent_home=str(worker.agent_home), agent_logins=logins)
    completed = subprocess.run(["sh", "-c", script], env=dict(worker.env, **(env or {})), capture_output=True,
                               text=True, timeout=120)
    return completed, worker.log.read_text(encoding="utf-8").splitlines() if worker.log.exists() else []


def test_the_uploads_land_only_in_the_runs_private_folder(worker):
    results = _upload_all(worker)

    assert [result.returncode for result in results] == [0, 0, 0], [
        (worker.tmp / "report" / name).read_text() for name in os.listdir(worker.tmp / "report")]
    uploaded = {str(path.relative_to(worker.agent_home)): path.read_text(encoding="utf-8")
                for path in worker.agent_home.rglob("*") if path.is_file() and path.name != "opencode"}
    assert uploaded == {
        "codex/auth.json": NAMED[".codex/auth.json"],
        "codex/config.toml": NAMED[".codex/config.toml"],
        "claude/.credentials.json": NAMED[".claude/.credentials.json"],
        "claude/settings.json": NAMED[".claude/settings.json"],
        "claude/.claude.json": NAMED[".claude.json"],
        "opencode-config/opencode.json": NAMED[".config/opencode/opencode.json"],
        "opencode-config/tui.json": NAMED[".config/opencode/tui.json"],
        "data/opencode/auth.json": NAMED[".local/share/opencode/auth.json"],
    }
    modes = {str(path.relative_to(worker.agent_home)): stat.S_IMODE(path.stat().st_mode)
             for path in worker.agent_home.rglob("*")}
    assert {mode for name, mode in modes.items() if (worker.agent_home / name).is_dir()} == {0o700}
    assert {mode for name, mode in modes.items() if (worker.agent_home / name).is_file()
            and name != "bin/opencode"} == {0o600}
    assert modes["bin/opencode"] == 0o700
    assert stat.S_IMODE(worker.agent_home.stat().st_mode) == 0o700
    assert stat.S_IMODE(worker.run_folder.stat().st_mode) == 0o700
    # The account's own files have the content and modes they had.
    assert _snapshot(worker.home) == worker.own


@pytest.mark.parametrize("status", [0, 3])
def test_a_job_uses_the_uploaded_logins_and_leaves_the_account_alone(worker, status):
    assert [result.returncode for result in _upload_all(worker)] == [0, 0, 0]
    (worker.bin / "uv").write_text(FAKE_UV.format(log=worker.log, status=status), encoding="utf-8")

    completed, log = _launch(worker)

    assert completed.returncode == status, completed.stderr
    home = worker.agent_home
    assert f"job:CODEX_HOME={home}/codex" in log
    assert f"job:CLAUDE_CONFIG_DIR={home}/claude" in log
    assert f"job:OPENCODE_CONFIG_DIR={home}/opencode-config" in log
    assert f"codex-auth:{NAMED['.codex/auth.json']}" in log
    assert f"claude-home-file:{NAMED['.claude.json']}" in log
    # Only the opencode the job starts by name gets the data folder; the job itself keeps the account's.
    assert f"job:HOME={worker.home}" in log
    assert "job:XDG_DATA_HOME=<unset>" in log and "job:XDG_CONFIG_HOME=<unset>" in log
    assert f"opencode:data={home}/data" in log
    assert f"opencode:auth={NAMED['.local/share/opencode/auth.json']}" in log
    assert _snapshot(worker.home) == worker.own
    # The folder is the run's: a later job on this host finds it, and the end of the run removes it.
    assert (home / "codex" / "auth.json").is_file()


def test_a_caller_that_sets_its_own_data_home_keeps_it(worker):
    assert [result.returncode for result in _upload_all(worker)] == [0, 0, 0]
    custom = worker.tmp / "harness-data"
    _write(custom, {"opencode/auth.json": '{"token": "harness"}'})
    environment = dict(worker.env, OVPERF_REMOTE_OPENCODE=str(worker.bin / "opencode"),
                       OVPERF_REMOTE_OPENCODE_XDG_DATA_HOME="", XDG_DATA_HOME=str(custom))

    subprocess.run([str(worker.agent_home / "bin" / "opencode"), "run"], env=environment, check=True, timeout=60)

    assert worker.log.read_text().splitlines() == [f"opencode:data={custom}", 'opencode:auth={"token": "harness"}']


def test_the_wrapper_starts_the_program_found_before_the_path_changed(worker):
    assert [result.returncode for result in _upload_all(worker)] == [0, 0, 0]
    # A different opencode first on PATH at call time must not be the one that runs.
    decoy = worker.tmp / "decoy"
    _write(decoy, {"opencode": ("#!/bin/sh\necho decoy >> " + str(worker.log) + "\n", 0o700)})

    completed, log = _launch(worker, env={"PATH": f"{worker.bin}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}"})
    wrapper_env = dict(worker.env, PATH=f"{decoy}{os.pathsep}{worker.env['PATH']}",
                       OVPERF_REMOTE_OPENCODE=str(worker.bin / "opencode"), OVPERF_REMOTE_OPENCODE_XDG_DATA_HOME="")
    subprocess.run([str(worker.agent_home / "bin" / "opencode")], env=wrapper_env, check=True, timeout=60)

    assert completed.returncode == 0, completed.stderr
    assert "decoy" not in worker.log.read_text()
    assert log.count(f"opencode:data={worker.agent_home}/data") == 1


def test_without_opencode_on_the_worker_the_job_runs_and_says_so(worker):
    assert [result.returncode for result in _upload_all(worker)] == [0, 0, 0]
    (worker.bin / "opencode").unlink()

    completed, log = _launch(worker)

    assert completed.returncode == 0, completed.stderr
    assert "ovperf: opencode is not on PATH; the uploaded OpenCode login is not used" in completed.stderr
    assert not any(line.startswith("opencode:") for line in log)


def test_only_the_named_tools_get_a_variable(worker):
    assert remote._agent_logins(dataclasses.replace(worker.config, claude_auth_files=(), opencode_auth_files=())) == (
        "codex",)
    assert remote._agent_logins(worker.config) == ALL_LOGINS
    config_only = tuple(path for path in worker.config.opencode_auth_files if path.name != "auth.json")
    assert remote._agent_logins(dataclasses.replace(
        worker.config, codex_auth_files=(), claude_auth_files=(), opencode_auth_files=config_only)) == (
        "opencode-config",)

    command = remote._agent_home_environment_command("/r/run-1/.agent-home", ("claude",))

    assert command == "export CLAUDE_CONFIG_DIR=/r/run-1/.agent-home/claude"


# --- the run owns the folder: created by the shared host setup, removed when the run ends -------------------


def _patch_transport(monkeypatch, *, sent):
    """Everything around the shared host setup, without ssh: the commands that would be sent are recorded."""
    monkeypatch.setattr(remote, "_probe_remote_home", lambda config, host: "/home/u")
    monkeypatch.setattr(remote, "_probe_remote_hardware_fingerprint", lambda config, host: None)
    monkeypatch.setattr(remote, "_ensure_remote_host_gpu_preflight_setup",
                        lambda **kwargs: remote._REATTACH_SKIPPED_GPU_SETUP)
    monkeypatch.setattr(remote, "_sync_remote_workspace", lambda **kwargs: remote._REATTACH_SKIPPED_WORKSPACE_SYNC)
    monkeypatch.setattr(remote, "_resolve_run_git_metadata",
                        lambda config: remote.GitMetadata(repository=None, commit_sha=None, source="test"))
    monkeypatch.setattr(remote, "_run_remote_preflight", lambda **kwargs: sent.append(
        ("preflight", kwargs["install_agent_tools"])) or remote.RemotePreflightResult(
        command=("ssh",), returncode=0, script_path="", stdout_path="", stderr_path=""))

    def ssh(command, **kwargs):
        sent.append(("ssh", command[-1]))
        return remote.RemoteCommandResult(command=tuple(command), returncode=0, duration=0.1, stdout="", stderr="")

    def collect(*, destination, **kwargs):
        (destination / "ovperf-report.json").write_text(json.dumps({"exitstatus": 0, "tests": []}))
        return remote.RemoteCollectResult(command=("ssh",), returncode=0, stderr_path=None, archive_path=None)

    monkeypatch.setattr(remote, "_run_ssh_command", ssh)
    monkeypatch.setattr(remote, "_collect_remote_report", collect)
    def remove(config, owned, **kwargs):
        sent.append(("remove", {host: sorted(set(paths)) for host, paths in owned.items() if paths}))

    monkeypatch.setattr(remote, "_cleanup_remote_agent_homes", remove)
    monkeypatch.setattr(remote, "_cleanup_remote_owned_paths", lambda *args, **kwargs: None)
    monkeypatch.setattr(remote, "_cleanup_remote_tmp", lambda *args, **kwargs: None)


def _fake_uploads(monkeypatch, sent, *, fail=None, interrupt=None):
    def upload(kind, result_type):
        def fake(*, config, host, agent_home, **kwargs):
            if not getattr(config, f"{kind}_auth_files"):
                return result_type(command=(), returncode=0, stderr_path=None)
            sent.append(("upload", kind, agent_home, remote._current_remote_host_shared_setup().agent_home))
            if kind == interrupt:
                raise remote.RemoteShutdownRequested(130)
            return result_type(command=("ssh", host, kind), returncode=1 if kind == fail else 0, stderr_path=None)
        return fake

    monkeypatch.setattr(remote, "_upload_remote_codex_auth", upload("codex", remote.RemoteCodexAuthUploadResult))
    monkeypatch.setattr(remote, "_upload_remote_claude_auth", upload("claude", remote.RemoteClaudeAuthUploadResult))
    monkeypatch.setattr(remote, "_upload_remote_opencode_auth",
                        upload("opencode", remote.RemoteOpencodeAuthUploadResult))


PLAIN = "tests/perf/test_render.py::test_render"
AGENTIC = "tests/perf/test_scene_optimization_prompt.py::test_scene[codex]"
RUN_HOME = "/home/u/.ovperf/runs/run-1/.agent-home"


def _jobs(*nodeids):
    worker = remote.WorkerRun(host="worker", run_name="worker", transport="ssh")
    shared = remote.RemoteHostSharedSetup()
    return [remote.WorkerJob(worker=worker, assigned_nodeids=(nodeid,), pytest_args=("tests",), assignment_index=index,
                             artifact_run_name="worker" if index == 1 else f"worker-{index}", shared_setup=shared)
            for index, nodeid in enumerate(nodeids, start=1)]


def _named(tmp_path, **changes):
    codex = tmp_path / "auth.json"
    codex.write_text("{}", encoding="utf-8")
    return remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path, include_localhost=False, gpu_enabled=False,
                                  codex_auth_files=(codex,), **changes)


def test_jobs_of_one_run_on_a_host_share_the_folder_and_it_goes_after_the_last_one(tmp_path, monkeypatch, capsys):
    sent = []
    _patch_transport(monkeypatch, sent=sent)
    _fake_uploads(monkeypatch, sent)
    monkeypatch.setenv(remote.REMOTE_TMP_CLEANUP_ENV, "0")  # keeps scratch; never credentials
    executor, config = remote.SshExecutor(), _named(tmp_path)
    executor.acquire(config)

    # A plain job first, then an agentic one: the host setup is redone to install the agent tools.
    results = [executor.run_job(job, config=config, report_dir=tmp_path, run_id="run-1")
               for job in _jobs(PLAIN, AGENTIC, PLAIN)]
    assert not [event for event in sent if event[0] == "remove"]
    executor.release([job.worker for job in _jobs(PLAIN)], config=config)

    assert [event for event in sent if event[0] in {"preflight", "upload", "remove"}] == [
        ("preflight", False),
        ("upload", "codex", RUN_HOME, RUN_HOME),  # owned before the upload starts
        ("preflight", True),
        ("remove", {"worker": [RUN_HOME]}),
    ]
    scripts = [event[1] for event in sent if event[0] == "ssh"]
    assert len(scripts) == 3 and all(f"export CODEX_HOME={RUN_HOME}/codex && " in script for script in scripts)
    assert [result["remote_agent_home_dir"] for result in results] == [RUN_HOME] * 3
    manifest = json.loads((tmp_path / "remotes" / "worker-3" / "_ovperf_remote" / "remote-command.json").read_text())
    assert manifest["remote_agent_home_dir"] == RUN_HOME
    # The log says where the files go: the run's folder, not the account's own.
    output = capsys.readouterr().out
    assert "1 file(s) -> the run's private folder on the worker (CODEX_HOME for its jobs) ==" in output
    assert "$HOME/.codex" not in output


def test_a_run_without_named_logins_gets_no_folder_and_no_variables(tmp_path, monkeypatch):
    sent = []
    _patch_transport(monkeypatch, sent=sent)
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path, include_localhost=False, gpu_enabled=False)
    executor = remote.SshExecutor()
    executor.acquire(config)

    [result] = [executor.run_job(job, config=config, report_dir=tmp_path, run_id="run-1") for job in _jobs(PLAIN)]
    executor.release([], config=config)

    assert result["remote_agent_home_dir"] is None
    assert "CODEX_HOME" not in next(event[1] for event in sent if event[0] == "ssh")
    assert ("remove", {}) in sent and not [event for event in sent if event[0] == "remove" and event[1]]


def test_two_runs_use_different_folders(tmp_path, monkeypatch):
    sent = []
    _patch_transport(monkeypatch, sent=sent)
    _fake_uploads(monkeypatch, sent)
    config = _named(tmp_path)

    for run_id in ("run-1", "run-2"):
        executor = remote.SshExecutor()
        executor.acquire(config)
        executor.run_job(_jobs(PLAIN)[0], config=config, report_dir=tmp_path / run_id, run_id=run_id)

    assert [event[2] for event in sent if event[0] == "upload"] == [
        "/home/u/.ovperf/runs/run-1/.agent-home", "/home/u/.ovperf/runs/run-2/.agent-home"]


def test_a_job_interrupted_between_upload_and_manifest_still_has_its_folder_removed(tmp_path, monkeypatch):
    sent = []
    _patch_transport(monkeypatch, sent=sent)
    _fake_uploads(monkeypatch, sent, interrupt="codex")
    executor, config = remote.SshExecutor(), _named(tmp_path)
    executor.acquire(config)

    with pytest.raises(remote.RemoteShutdownRequested):
        executor.run_job(_jobs(PLAIN)[0], config=config, report_dir=tmp_path, run_id="run-1")
    executor.release([], config=config)

    assert not (tmp_path / "remotes" / "worker" / "_ovperf_remote" / "remote-command.json").exists()
    assert ("remove", {"worker": [RUN_HOME]}) in sent


def test_a_failed_upload_removes_the_partial_folder_and_fails_the_job(tmp_path, monkeypatch):
    sent = []
    _patch_transport(monkeypatch, sent=sent)
    _fake_uploads(monkeypatch, sent, fail="claude")
    claude = tmp_path / ".credentials.json"
    claude.write_text("{}", encoding="utf-8")
    executor, config = remote.SshExecutor(), _named(tmp_path, claude_auth_files=(claude,))
    executor.acquire(config)

    result = executor.run_job(_jobs(PLAIN)[0], config=config, report_dir=tmp_path, run_id="run-1")
    executor.release([], config=config)

    assert result["outcome"] == "failed"
    assert result["remote_agent_home_dir"] == RUN_HOME
    [removal] = [event[1] for event in sent if event[0] == "ssh"]
    assert removal.endswith(f"{RUN_HOME}; rmdir /home/u/.ovperf/runs/run-1 2>/dev/null; exit 0")
    assert "uv run" not in removal
    # If that removal did not get through, the end of the run tries again.
    assert ("remove", {"worker": [RUN_HOME]}) in sent


def test_a_reattached_job_uploads_nothing_and_its_result_still_names_the_folder(tmp_path, monkeypatch):
    sent = []
    _patch_transport(monkeypatch, sent=sent)
    _fake_uploads(monkeypatch, sent)
    monkeypatch.delenv("OVPERF_GTL_JOURNAL_PATH", raising=False)
    monkeypatch.setattr(remote, "_run_detached_ssh_job", lambda config, **kwargs: remote.RemoteCommandResult(
        command=("ssh",), returncode=0, duration=0.1, stdout="", stderr=""))
    metadata = tmp_path / "remotes" / "worker" / "_ovperf_remote"
    metadata.mkdir(parents=True)
    (metadata / "remote-command.json").write_text(json.dumps({
        "remote_workdir": "/w", "remote_report_dir": "/home/u/.ovperf/runs/run-1/worker",
        "remote_temp_dir": "/home/u/.ovperf/runs/run-1/worker/tmp",
        "remote_uv_cache_dir": "/home/u/.ovperf/runs/run-1/worker/uv-cache", "remote_agent_home_dir": RUN_HOME}))
    executor, config = remote.SshExecutor(), _named(tmp_path, detached_run=True, reattach=True)
    executor.acquire(config)

    result = executor.run_job(_jobs(PLAIN)[0], config=config, report_dir=tmp_path, run_id="run-1")
    executor.release([], config=config)

    assert not [event for event in sent if event[0] in {"upload", "preflight"}]
    assert result["remote_agent_home_dir"] == RUN_HOME
    assert ("remove", {"worker": [RUN_HOME]}) in sent


def _checkpoint(tmp_path, monkeypatch, attempts, manifests=None):
    state = tmp_path / "state"
    (state / "reattach-manifests").mkdir(parents=True)
    (state / "queue-state.json").write_text(json.dumps(
        {"schema_version": 1, "run_id": "run-1", "collection": [{"nodeid": PLAIN}], "attempts": attempts}))
    for name, manifest in (manifests or {}).items():
        (state / "reattach-manifests" / f"{name}.json").write_text(json.dumps(manifest))
    monkeypatch.setenv("OVPERF_GTL_JOURNAL_PATH", str(state / "gtl-journal.json"))
    return remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, executor_type="gtl")


def test_a_controller_that_takes_a_run_over_finds_the_folders_in_the_checkpoint(tmp_path, monkeypatch):
    other_run = "/home/u/.ovperf/runs/run-2/.agent-home"
    config = _checkpoint(tmp_path, monkeypatch, [
        {"worker_run_name": "w1", "artifact_run_name": "w1", "state": "completed",
         "result": {"remote_agent_home_dir": RUN_HOME}},
        {"worker_run_name": "w2", "artifact_run_name": "w2", "state": "active"},
        {"worker_run_name": "w3", "artifact_run_name": "w3", "state": "completed",
         "result": {"remote_agent_home_dir": other_run}},
        {"worker_run_name": "w4", "artifact_run_name": "w4", "state": "completed",
         "result": {"remote_agent_home_dir": "/home/u"}},
        {"worker_run_name": "w5", "artifact_run_name": "w5", "state": "completed", "result": {}},
        {"worker_run_name": "w6", "artifact_run_name": "../w6", "state": "active"},
    ], manifests={"w2": {"remote_agent_home_dir": "/tmp/ovperf-gtl-ab12/.ovperf/runs/run-1/.agent-home"}})

    # Only paths that are this run's agent home are taken from the checkpoint.
    assert remote._checkpointed_agent_homes(config) == {
        "w1": [RUN_HOME], "w2": ["/tmp/ovperf-gtl-ab12/.ovperf/runs/run-1/.agent-home"]}


def test_without_a_checkpoint_nothing_is_read(tmp_path, monkeypatch):
    monkeypatch.delenv("OVPERF_GTL_JOURNAL_PATH", raising=False)

    assert remote._checkpointed_agent_homes(remote.RemoteRunConfig(hosts=(), report_dir=tmp_path)) == {}
    assert remote._checkpointed_agent_homes(
        remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, executor_type="gtl")) == {}


def test_release_removes_the_folders_of_a_run_it_took_over(tmp_path, monkeypatch):
    sent = []
    _patch_transport(monkeypatch, sent=sent)
    monkeypatch.setattr(remote, "_checkpointed_agent_homes", lambda config: {"worker": [RUN_HOME], "gone": ["/x"]})
    executor, config = remote.SshExecutor(), _named(tmp_path)
    executor.acquire(config)

    executor.release([remote.WorkerRun(host="user@worker", run_name="worker", transport="ssh")], config=config)

    assert ("remove", {"user@worker": [RUN_HOME]}) in sent
