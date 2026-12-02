# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Each job runs exactly the tests it was assigned, or stops before running any."""

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ovperf import _assignment_plugin as plugin
from ovperf import capture, remote

LOAD = "test_names.py::test_load"
COLD = "test_names.py::test_load_cold"
PARAM_A = "test_params.py::test_load[a]"
PARAM_AB = "test_params.py::test_load[ab]"
ALL = (LOAD, COLD, PARAM_A, PARAM_AB)

RAN = "import os\ndef ran(name):\n    with open(os.environ['RAN_LOG'], 'a') as log:\n        log.write(name + '\\n')\n"
# Names that are prefixes of each other: `--deselect test_load` used to drop `test_load_cold` too.
NAMES = "from ran import ran\ndef test_load():\n    ran('test_load')\ndef test_load_cold():\n    ran('test_load_cold')\n"
PARAMS = ("import pytest\nfrom ran import ran\n@pytest.mark.parametrize('value', ['a', 'ab'])\n"
          "def test_load(value):\n    ran('test_load[%s]' % value)\n")

posix = pytest.mark.skipif(sys.platform == "win32" or shutil.which("sh") is None, reason="needs a POSIX shell")


@pytest.fixture
def project(tmp_path):
    """A stand-in project: four tests that record their own names when they run."""
    folder = tmp_path / "project"
    folder.mkdir()
    for name, text in (("pytest.ini", "[pytest]\n"), ("ran.py", RAN), ("test_names.py", NAMES),
                       ("test_params.py", PARAMS)):
        (folder / name).write_text(text, encoding="utf-8")
    return folder


def _environment(project, folder):
    log = project.parent / "ran.log"
    log.write_text("", encoding="utf-8")
    return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "RAN_LOG": str(log), "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(folder), plugin.ASSIGNMENT_FILE_ENV: str(folder / plugin.ASSIGNMENT_FILE_NAME)}


def _ran(project):
    return (project.parent / "ran.log").read_text(encoding="utf-8").split()


def run_job(project, assigned, collected=ALL, *, args=()):
    """Run pytest as a worker does: the plugin and assignment file from a folder on PYTHONPATH, loaded with -p."""
    folder = project.parent / "assignment"
    folder.mkdir(exist_ok=True)
    for name, content in remote._assignment_files((assigned, collected)).items():
        (folder / name).write_bytes(content)
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", plugin.PLUGIN_MODULE, "-p", "no:cacheprovider", *args],
        cwd=project, env=_environment(project, folder), capture_output=True, text=True, timeout=120,
    )
    return completed, _ran(project)


@pytest.mark.parametrize("nodeid", ALL)
def test_each_of_the_prefix_related_names_runs_alone(project, nodeid):
    completed, ran = run_job(project, [nodeid])

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert ran == [nodeid.split("::")[1]]
    assert "1 passed, 3 deselected" in completed.stdout


def test_a_test_only_the_worker_collects_stops_the_job_before_any_test(project):
    (project / "test_worker_only.py").write_text("def test_extra():\n    pass\n", encoding="utf-8")

    completed, ran = run_job(project, [LOAD])

    assert completed.returncode == 4
    assert ran == []
    assert plugin.mismatch_from_output(completed.stderr) == {
        "missing": [], "missing_count": 0, "extra": ["test_worker_only.py::test_extra"], "extra_count": 1}


def test_a_missing_assigned_test_stops_the_job_before_any_test(project):
    gone = "test_names.py::test_gone"

    completed, ran = run_job(project, [gone], [*ALL, gone])

    assert completed.returncode == 4
    assert ran == []
    assert plugin.mismatch_from_output(completed.stderr) == {
        "missing": [gone], "missing_count": 1, "extra": [], "extra_count": 0}


def test_the_runs_own_selection_applies_before_the_check(project):
    completed, ran = run_job(project, [COLD], [COLD], args=("-k", "cold"))

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert ran == ["test_load_cold"]


def test_a_conftest_that_deselects_is_part_of_the_collection(project):
    (project / "conftest.py").write_text(
        "def pytest_collection_modifyitems(config, items):\n"
        "    dropped = [item for item in items if 'cold' in item.name]\n"
        "    items[:] = [item for item in items if item not in dropped]\n"
        "    config.hook.pytest_deselected(items=dropped)\n", encoding="utf-8")

    completed, ran = run_job(project, [LOAD], [LOAD, PARAM_A, PARAM_AB])

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert ran == ["test_load"]


LATE = "late/test_late.py::test_late"
# A conftest file below the root is registered while pytest collects, that is after the plugin: its
# tryfirst wrapper resumes after the plugin's and puts every item back.
RESTORE = (
    "import pytest\nfrom ran import ran\n"
    "@pytest.hookimpl(wrapper=True, tryfirst=True)\n"
    "def pytest_collection_modifyitems(items):\n"
    "    before = list(items)\n"
    "    result = yield\n"
    "    ran('restored %d of %d' % (len(items), len(before)))\n"
    "    items[:] = before\n"
    "    return result\n"
)
OWN_LOOP = (
    "@pytest.hookimpl(tryfirst=True)\n"
    "def pytest_runtestloop(session):\n"
    "    for item in session.items:\n"
    "        item.config.hook.pytest_runtest_protocol(item=item, nextitem=None)\n"
    "    return True\n"
)


def _late_conftest(project, text):
    (project / "late").mkdir()
    (project / "late" / "conftest.py").write_text(text, encoding="utf-8")
    (project / "late" / "test_late.py").write_text("def test_late():\n    pass\n", encoding="utf-8")


def test_a_wrapper_that_puts_every_item_back_cannot_undo_the_selection(project):
    _late_conftest(project, RESTORE)

    completed, ran = run_job(project, [COLD], [*ALL, LATE])

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert ran == ["restored", "1", "of", "5", "test_load_cold"]
    assert "1 passed" in completed.stdout


def test_an_unassigned_test_that_reaches_execution_ends_the_session(project):
    # Not supported, but never silent: a plugin that runs the items itself, ahead of the plugin's run loop.
    _late_conftest(project, RESTORE + OWN_LOOP)

    completed, ran = run_job(project, [COLD], [*ALL, LATE])

    assert completed.returncode == 4
    assert ran == ["restored", "1", "of", "5"]
    assert f"unassigned test reached execution: {LATE}" in completed.stdout + completed.stderr


def test_an_item_added_after_collection_stops_the_job_before_any_test(project):
    (project / "conftest.py").write_text(
        "import pytest\n"
        "def pytest_collection_finish(session):\n"
        "    session.items.append(pytest.Function.from_parent(\n"
        "        session.items[0].parent, name='test_added_late', callobj=lambda: None))\n", encoding="utf-8")

    completed, ran = run_job(project, [LOAD])

    assert completed.returncode == 4
    assert ran == []
    assert plugin.mismatch_from_output(completed.stderr)["extra"] == ["test_names.py::test_added_late"]


def test_a_node_id_collected_twice_runs_once_per_assigned_occurrence(project):
    completed, ran = run_job(project, [LOAD], [LOAD, COLD, LOAD, COLD],
                             args=("--keep-duplicates", "test_names.py", "test_names.py"))

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert ran == ["test_load"]


@pytest.mark.parametrize("content", [None, "{", '{"schema_version": 2, "assigned": [], "collected": []}',
                                     '{"schema_version": 1, "assigned": "test_a", "collected": []}'])
def test_a_missing_or_unreadable_assignment_file_stops_the_job(project, content):
    folder = project.parent / "assignment"
    folder.mkdir()
    (folder / f"{plugin.PLUGIN_MODULE}.py").write_text(plugin.plugin_source(), encoding="utf-8")
    if content is not None:
        (folder / plugin.ASSIGNMENT_FILE_NAME).write_text(content, encoding="utf-8")

    completed = subprocess.run([sys.executable, "-m", "pytest", "-p", plugin.PLUGIN_MODULE, "-p", "no:cacheprovider"],
                               cwd=project, env=_environment(project, folder), capture_output=True, text=True)

    assert completed.returncode == 4
    assert "cannot be used" in completed.stderr
    assert _ran(project) == []


def test_switching_the_selection_off_on_the_worker_stops_the_job(project):
    completed, ran = run_job(project, [LOAD], args=("-p", f"no:{plugin.SELECTION_PLUGIN_NAME}"))

    assert completed.returncode == 4
    assert "switched off" in completed.stderr
    assert ran == []


def test_the_uploaded_plugin_needs_only_the_standard_library_and_pytest():
    source = plugin.plugin_source()

    compile(source, "ovperf_remote_assignment.py", "exec")
    assert "from ." not in source and "import ovperf" not in source and "from ovperf" not in source


LOCAL_JOB = """
import json, sys
from pathlib import Path
from ovperf import remote
worker = remote.WorkerRun(host="localhost", run_name="local", transport="local")
job = remote.WorkerJob(worker=worker, assigned_nodeids=(sys.argv[1],), pytest_args=("-p", "no:cacheprovider"),
                       assignment_index=1, collected_nodeids=tuple(json.loads(sys.argv[2])))
config = remote.RemoteRunConfig(hosts=(), report_dir=Path(sys.argv[3]), gpu_enabled=False)
result = remote._run_worker_job(job, config=config, report_dir=Path(sys.argv[3]), run_id="run-1")
print("RESULT=" + json.dumps({key: result[key] for key in (
    "outcome", "exitstatus", "errors", "assigned_nodeids", "assignment_missing", "assignment_extra")}
    | {"tests": [test["nodeid"] for test in (result["remote_report"] or {}).get("tests", [])]}))
"""


def _local_job(project, assigned, collected):
    report_dir = project.parent / "report"
    env = dict(os.environ, RAN_LOG=str(project.parent / "ran.log"), OVPERF_DISABLE_DOTENV_CONFIG="1")
    (project.parent / "ran.log").write_text("", encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, "-c", LOCAL_JOB, assigned, json.dumps(collected), str(report_dir)],
        cwd=project, env=env, capture_output=True, text=True, timeout=180,
    )
    result = [line for line in completed.stdout.splitlines() if line.startswith("RESULT=")]
    assert result, completed.stdout + completed.stderr
    return json.loads(result[-1][len("RESULT="):]), report_dir


def test_the_local_worker_runs_exactly_its_assigned_test(project):
    result, report_dir = _local_job(project, COLD, ALL)

    assert result == {"outcome": "passed", "exitstatus": 0, "errors": [], "assigned_nodeids": [COLD],
                      "assignment_missing": [], "assignment_extra": [], "tests": [COLD]}
    assert _ran(project) == ["test_load_cold"]
    command = json.loads((report_dir / "local" / "local" / "_ovperf_local" / "local-command.json").read_text())
    assert command["assigned_nodeids"] == [COLD]
    assert command["pytest_args"] == ["-p", "no:cacheprovider"]


def test_the_local_worker_reports_a_collection_that_differs_from_the_controllers(project):
    result, _ = _local_job(project, COLD, [LOAD, COLD])

    assert result["outcome"] == "failed"
    assert result["exitstatus"] == 4
    assert result["assignment_extra"] == [PARAM_A, PARAM_AB]
    assert f"localhost collected test(s) the controller did not: {PARAM_A}, {PARAM_AB}" in result["errors"]
    assert _ran(project) == []


def test_tests_run_by_the_local_worker_do_not_see_the_jobs_assignment(tmp_path, monkeypatch):
    # They run in the job's thread; a test that itself drives ovperf.remote must start without an assignment.
    seen = []
    monkeypatch.setattr(remote.pytest, "main", lambda args, plugins: seen.append(remote._current_job_assignment()) or 0)
    worker = remote.WorkerRun(host="localhost", run_name="local", transport="local")
    config = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, measured_repo=None)

    with remote._job_assignment_context(_job(transport="local")):
        remote._run_local_worker(config=config, worker=worker, report_dir=tmp_path, pytest_args=())
        assert remote._current_job_assignment() == ((COLD,), ALL)

    assert seen == [None]


# --- the controller ---------------------------------------------------------------------------------------


def _job(assigned=(COLD,), collected=ALL, transport="ssh"):
    worker = remote.WorkerRun(host="worker", run_name="w", transport=transport)
    return remote.WorkerJob(worker=worker, assigned_nodeids=tuple(assigned), pytest_args=("tests", "-k", "load"),
                            assignment_index=1, collected_nodeids=tuple(collected))


def test_jobs_carry_the_runs_arguments_and_one_assigned_test(tmp_path):
    worker = remote.WorkerRun(host="worker", run_name="w", transport="ssh")
    scheduler = remote._WorkerJobScheduler(
        (worker,), collected_tests=[remote.CollectedPytestTest(nodeid) for nodeid in ALL],
        pytest_args=["tests", "-k", "load"], config=remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path),
        report_dir=tmp_path, run_id="run-1", checkpoint_health=None,
    )

    jobs = [scheduler.reserve_job(worker) for _ in ALL]

    assert [job.pytest_args for job in jobs] == [("tests", "-k", "load")] * 4
    assert [job.assigned_nodeids for job in jobs] == [(nodeid,) for nodeid in ALL]
    assert {job.collected_nodeids for job in jobs} == {ALL}


@pytest.mark.parametrize("reported, error", [
    ([COLD], None),
    ([LOAD], f"job ran tests it was not assigned: {LOAD}"),
    ([COLD, LOAD], f"job ran tests it was not assigned: {LOAD}"),
    ([COLD, COLD], f"job ran tests it was not assigned: {COLD}"),
    ([], f"assigned test did not run: {COLD}"),
    (None, f"assigned test did not run: {COLD}"),
])
def test_a_passed_job_must_report_exactly_its_assigned_tests(tmp_path, monkeypatch, reported, error):
    # Whatever ran the job: here an executor with its own transport.
    report = None if reported is None else {"tests": [{"nodeid": nodeid} for nodeid in reported]}
    seen = []

    def run_job(job, **kwargs):
        seen.append(remote._current_job_assignment())
        return {"outcome": "passed", "exitstatus": 0, "errors": [], "remote_report": report}

    monkeypatch.setattr(remote, "get_executor", lambda name: SimpleNamespace(run_job=run_job))
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path)

    result = remote._run_worker_job(_job(), config=config, report_dir=tmp_path, run_id="run-1")

    assert seen == [((COLD,), ALL)]
    assert remote._current_job_assignment() is None
    if error is None:
        assert (result["outcome"], result["errors"]) == ("passed", [])
    else:
        assert (result["outcome"], result["exitstatus"]) == ("failed", 1)
        assert error in result["errors"]


@pytest.mark.parametrize("arguments", [
    ["-p", "no:ovperf_remote_assignment"], ["tests", "-pno:ovperf_remote_assignment"],
    ["-p", "no:ovperf_remote_assignment_selection", "tests"],
])
def test_arguments_that_switch_the_plugin_off_are_refused_before_any_worker(tmp_path, monkeypatch, capsys, arguments):
    monkeypatch.setattr(remote, "get_executor", lambda name: pytest.fail("no executor may be used"))
    config = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path / "report", executor_type="dummy")

    assert remote.run_remote_perf_tests(config, arguments) == 2

    assert "switches off the plugin that selects each job's tests" in capsys.readouterr().err
    assert not (tmp_path / "report").exists()


def test_other_plugin_arguments_are_left_alone():
    assert remote._assignment_plugin_switch_off(["-p", "no:cacheprovider", "-p", "other", "-pmore", "-p"]) is None


def test_duplicate_node_ids_are_refused_before_any_job(tmp_path, monkeypatch, capsys):
    collection = remote.PytestCollectionResult(
        tests=tuple(remote.CollectedPytestTest(nodeid) for nodeid in (LOAD, COLD, LOAD)),
        exitstatus=0, stdout="", stderr="")
    monkeypatch.setattr(remote, "_collect_pytest_nodeids", lambda pytest_args: collection)
    monkeypatch.setattr(remote.DummyExecutor, "run_job", lambda *args, **kwargs: pytest.fail("no job may run"))
    config = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, executor_type="dummy", run_id="run-1")

    assert remote.run_remote_perf_tests(config, ["test_names.py", "test_names.py", "--keep-duplicates"]) == 1

    error = f"pytest collected 1 node ID(s) more than once; each test must be collected once " \
            f"(remove the repeated target or --keep-duplicates): {LOAD}"
    assert f"ovperf: error: {error}" in capsys.readouterr().err
    report = json.loads((tmp_path / "ovperf-report.json").read_text(encoding="utf-8"))
    assert [run["errors"] for run in report["remote_runs"] if run["outcome"] == "failed"] == [[error]]
    assert report["tests"] == []


# --- the remote transport -----------------------------------------------------------------------------------


def _patch_setup(monkeypatch):
    monkeypatch.setattr(remote, "_probe_remote_home", lambda config, host: None)
    monkeypatch.setattr(remote, "_probe_remote_hardware_fingerprint", lambda config, host: None)
    monkeypatch.setattr(remote, "_ensure_remote_host_gpu_preflight_setup",
                        lambda **kwargs: remote._REATTACH_SKIPPED_GPU_SETUP)
    monkeypatch.setattr(remote, "_sync_remote_workspace", lambda **kwargs: remote._REATTACH_SKIPPED_WORKSPACE_SYNC)
    monkeypatch.setattr(remote, "_ensure_remote_host_shared_setup",
                        lambda **kwargs: remote._REATTACH_SKIPPED_HOST_SETUP)
    monkeypatch.setattr(remote, "_resolve_run_git_metadata",
                        lambda config: remote.GitMetadata(repository=None, commit_sha=None, source="test"))


def _run_remote_job(tmp_path, monkeypatch, *, job=None, upload_returncode=0, run_returncode=0, stderr="", **config):
    """One job through the real host attempt, with the ssh calls recorded instead of made."""
    job = job or _job()
    events = []
    _patch_setup(monkeypatch)

    def upload(**kwargs):
        events.append(("upload", kwargs["remote_dir"], sorted(kwargs["files"])))
        return remote.RemoteAssignmentUploadResult(
            command=("ssh", "worker", "upload"), returncode=upload_returncode, stderr_path="upload-stderr.txt")

    def ssh(command, **kwargs):
        events.append(("ssh", command[-1]))
        return remote.RemoteCommandResult(command=tuple(command), returncode=run_returncode, duration=0.1,
                                          stdout="", stderr=stderr)

    def collect(*, destination, **kwargs):
        tests = [{"nodeid": nodeid, "outcome": "passed"} for nodeid in job.assigned_nodeids]
        (destination / "ovperf-report.json").write_text(json.dumps(
            {"exitstatus": run_returncode, "summary": {"failed": 0}, "tests": [] if run_returncode else tests}))
        return remote.RemoteCollectResult(command=("ssh",), returncode=0, stderr_path=None, archive_path=None)

    monkeypatch.setattr(remote, "_upload_remote_assignment", upload)
    monkeypatch.setattr(remote, "_run_ssh_command", ssh)
    monkeypatch.setattr(remote, "_collect_remote_report", collect)
    run_config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path, gpu_enabled=False, **config)
    with remote._job_assignment_context(job):
        result = remote._run_remote_host(config=run_config, host="worker", run_name="w", run_id="run-1",
                                         report_dir=tmp_path, pytest_args=job.pytest_args)
    return result, events


FOLDER = "/tmp/ovperf-remote-runs/run-1/.w-private/assignment"


def test_a_remote_job_uploads_its_assignment_and_loads_the_plugin_first(tmp_path, monkeypatch):
    result, events = _run_remote_job(tmp_path, monkeypatch)

    assert [event[0] for event in events] == ["upload", "ssh"]
    assert events[0][1:] == (FOLDER, ["assignment.json", "ovperf_remote_assignment.py"])
    script = events[1][1]
    assert "-- -p ovperf_remote_assignment tests -k load" in script
    assert "--deselect" not in script
    assert (f"export OVPERF_REMOTE_ASSIGNMENT_FILE={FOLDER}/assignment.json "
            f'PYTHONPATH={FOLDER}"${{PYTHONPATH:+:$PYTHONPATH}}" && ') in script
    assert script.index("export OVPERF_REMOTE_ASSIGNMENT_FILE") < script.index("uv run")
    assert f"rm -rf -- {FOLDER}; " in script
    assert result["outcome"] == "passed"
    assert (result["assigned_nodeids"], result["assignment_missing"], result["assignment_extra"]) == ([COLD], [], [])
    assert result["remote_commands"][0][-5:] == ["-p", "ovperf_remote_assignment", "tests", "-k", "load"]
    manifest = json.loads((tmp_path / "remotes" / "w" / "_ovperf_remote" / "remote-command.json").read_text())
    assert manifest["assigned_nodeids"] == [COLD]
    assert manifest["pytest_args"] == ["tests", "-k", "load"]
    assert manifest["remote_assignment_dir"] == FOLDER
    assert manifest["ssh_assignment_upload_command"] == ["ssh", "worker", "upload"]


def test_a_direct_caller_without_an_assignment_runs_its_arguments_as_they_are(tmp_path, monkeypatch):
    _patch_setup(monkeypatch)
    sent = []
    monkeypatch.setattr(remote, "_upload_remote_assignment", lambda **kwargs: pytest.fail("nothing to upload"))
    monkeypatch.setattr(remote, "_run_ssh_command", lambda command, **kwargs: sent.append(command[-1]) or
                        remote.RemoteCommandResult(command=tuple(command), returncode=0, duration=0, stdout="", stderr=""))
    monkeypatch.setattr(remote, "_collect_remote_report", lambda **kwargs: remote.RemoteCollectResult(
        command=("ssh",), returncode=0, stderr_path=None, archive_path=None))
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path, gpu_enabled=False)

    result = remote._run_remote_host(config=config, host="worker", run_name="w", run_id="run-1",
                                     report_dir=tmp_path, pytest_args=("tests",))

    assert "-- tests" in sent[0]
    assert "ovperf_remote_assignment" not in sent[0] and "OVPERF_REMOTE_ASSIGNMENT_FILE" not in sent[0]
    assert "assigned_nodeids" not in result


def test_a_failed_assignment_upload_fails_the_job_and_removes_what_was_uploaded(tmp_path, monkeypatch):
    result, events = _run_remote_job(tmp_path, monkeypatch, upload_returncode=23)

    assert [event[0] for event in events] == ["upload", "ssh"]
    assert events[1][1].startswith(f"rm -rf -- {FOLDER}; ")
    assert "uv run" not in events[1][1]
    assert (result["outcome"], result["exitstatus"]) == ("failed", 23)
    assert result["errors"] == ["remote assignment upload exited with 23"]
    assert result["assignment_upload_stderr_path"] == "upload-stderr.txt"
    assert result["assigned_nodeids"] == [COLD]


def test_the_mismatch_a_remote_job_prints_becomes_its_errors(tmp_path, monkeypatch):
    marker = plugin.MISMATCH_MARKER + json.dumps(plugin.mismatch_payload([COLD], ["test_worker_only.py::test_extra"]))

    result, _ = _run_remote_job(tmp_path, monkeypatch, run_returncode=4, stderr=f"collected 5 items\n{marker}\nERROR\n")

    assert result["outcome"] == "failed"
    assert result["errors"] == [
        "remote ovperf exited with 4",
        f"assigned test(s) not collected on worker: {COLD}",
        "worker collected test(s) the controller did not: test_worker_only.py::test_extra",
    ]
    assert result["assignment_missing"] == [COLD]
    assert result["assignment_extra"] == ["test_worker_only.py::test_extra"]


def test_long_mismatch_lists_are_cut_in_the_marker_and_counted():
    names = [f"test_many.py::test_{index:04d}" for index in range(120)]

    payload = plugin.mismatch_payload([], names)

    assert (len(payload["extra"]), payload["extra_count"]) == (plugin.MISMATCH_NAME_LIMIT, 120)
    [error] = remote._assignment_mismatch_errors("worker", payload)
    assert error.endswith("test_many.py::test_0009 (and 110 more)")


def test_the_job_command_does_not_grow_with_the_collection(tmp_path, monkeypatch):
    # One ssh argument is limited to 128 KiB on Linux; the list travels in the uploaded file instead.
    collected = tuple(f"tests/perf/test_suite.py::test_case[{index:04d}-some-longer-parameter-name]"
                      for index in range(5000))
    small, _ = _run_remote_job(tmp_path / "small", monkeypatch, job=_job(collected[:1], collected[:2]))
    large, _ = _run_remote_job(tmp_path / "large", monkeypatch, job=_job(collected[:1], collected))

    script = large["ssh_command"][-1]
    assert len(script.encode("utf-8")) < 131072
    assert len(script) == len(small["ssh_command"][-1])
    assert len(remote._assignment_files((collected[:1], collected))[plugin.ASSIGNMENT_FILE_NAME]) > 131072


def test_a_reattached_job_uploads_nothing_and_keeps_its_recorded_folder(tmp_path, monkeypatch):
    metadata = tmp_path / "remotes" / "w" / "_ovperf_remote"
    metadata.mkdir(parents=True)
    (metadata / "remote-command.json").write_text(json.dumps({
        "remote_workdir": "/w", "remote_report_dir": "/r/run-1/w", "remote_temp_dir": "/r/run-1/w/tmp",
        "remote_uv_cache_dir": "/r/run-1/w/uv-cache", "remote_assignment_dir": "/r/run-1/.w-private/assignment"}))
    monkeypatch.delenv("OVPERF_GTL_JOURNAL_PATH", raising=False)
    monkeypatch.setattr(remote, "_run_detached_ssh_job", lambda config, **kwargs: remote.RemoteCommandResult(
        command=("ssh",), returncode=0, duration=0.1, stdout="", stderr=""))

    result, events = _run_remote_job(tmp_path, monkeypatch, detached_run=True, reattach=True)

    assert events == []
    assert result["outcome"] == "passed"
    assert result["remote_commands"][0][-5:] == ["-p", "ovperf_remote_assignment", "tests", "-k", "load"]
    manifest = json.loads((metadata / "remote-command.json").read_text())
    assert manifest["remote_assignment_dir"] == "/r/run-1/.w-private/assignment"


def test_the_windows_script_names_the_assignment_and_puts_its_folder_on_the_python_path():
    folder = "C:/Users/u/AppData/Local/Temp/ovperf/runs/run-1/.w-private/assignment"
    script = remote._remote_run_script_windows(
        worker_host="worker", worker_run_name="w", remote_workdir="C:/work", remote_report_dir="C:/reports/run-1/w",
        remote_commands=(("uv", "run", "ovperf", "--", "-p", plugin.PLUGIN_MODULE),), remote_assignment_dir=folder)

    assert f"$env:OVPERF_REMOTE_ASSIGNMENT_FILE = '{folder}/assignment.json'" in script
    assert (f"if ([string]::IsNullOrEmpty($env:PYTHONPATH)) {{ $env:PYTHONPATH = '{folder}' }} else {{ "
            f"$env:PYTHONPATH = '{folder}' + [IO.Path]::PathSeparator + $env:PYTHONPATH }}") in script
    assert script.index("$env:OVPERF_REMOTE_ASSIGNMENT_FILE") < script.index("& 'uv' 'run'")
    assert "OVPERF_REMOTE_ASSIGNMENT_FILE" not in remote._remote_run_script_windows(
        worker_host="worker", worker_run_name="w", remote_workdir="C:/work", remote_report_dir="C:/reports/run-1/w",
        remote_commands=(("uv", "run", "ovperf"),))


def test_the_windows_upload_makes_the_folder_and_copies_both_files(tmp_path, monkeypatch):
    folder = "C:/Users/u/AppData/Local/Temp/ovperf/runs/run-1/.w-private/assignment"
    sent = []

    def record(command, **kwargs):
        sent.append(tuple(command))
        return remote.RemoteCommandResult(command=tuple(command), returncode=0, duration=0, stdout="", stderr="")

    monkeypatch.setattr(remote, "_run_ssh_command", record)
    monkeypatch.setattr(remote, "_run_scp_command", record)
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path, executor_type="gtl",
                                    remote_shell="powershell")

    result = remote._upload_remote_assignment(
        config=config, host="worker", files=remote._assignment_files(((COLD,), ALL)), remote_dir=folder,
        report_dir=tmp_path, metadata_dir=tmp_path)

    assert result.returncode == 0
    assert [command[0] for command in sent] == ["ssh", "scp", "scp"]
    assert "mkdir" in sent[0][-1] and folder.replace("/", "\\") in sent[0][-1]
    assert [command[-1] for command in sent[1:]] == [
        f"worker:{folder}/assignment.json", f"worker:{folder}/ovperf_remote_assignment.py"]
    assert result.stderr_path == "assignment-upload-stderr.txt"


def test_a_failed_windows_copy_removes_the_folder(tmp_path, monkeypatch):
    sent = []

    def ssh(command, **kwargs):
        sent.append(command[-1])
        return remote.RemoteCommandResult(command=tuple(command), returncode=0, duration=0, stdout="", stderr="")

    monkeypatch.setattr(remote, "_run_ssh_command", ssh)
    monkeypatch.setattr(remote, "_run_scp_command", lambda command, **kwargs: remote.RemoteCommandResult(
        command=tuple(command), returncode=1, duration=0, stdout="", stderr="denied", failed_phase=kwargs["phase"]))
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path, executor_type="gtl",
                                    remote_shell="powershell")

    result = remote._upload_remote_assignment(
        config=config, host="worker", files=remote._assignment_files(((COLD,), ALL)), remote_dir="C:/t/assignment",
        report_dir=tmp_path, metadata_dir=tmp_path)

    assert (result.returncode, result.failed_phase) == (1, "assignment_upload")
    assert "rmdir" in sent[-1] and "C:\\t\\assignment" in sent[-1]
    assert (tmp_path / "assignment-upload-stderr.txt").read_text() == "denied"


# --- a real launch: the upload script, the job script and the runner, with stand-ins for ssh and uv ----------

FAKE_SSH = "#!/bin/sh\n# Stand-in for ssh: run the remote script here.\nshift $(($# - 1))\nexec sh -c \"$1\"\n"
FAKE_UV = """#!/bin/sh
# Stand-in for uv: `uv run [options] ovperf ARGS` starts the runner with this test's interpreter.
[ "$1" = run ] || exit 0
while [ "$#" -gt 0 ] && [ "$1" != ovperf ]; do shift; done
shift
exec {python} -m ovperf "$@"
"""


@pytest.fixture
def worker(tmp_path, project, monkeypatch):
    """A stand-in worker account: its home, the copied project and the stand-in programs."""
    home = tmp_path / "home"
    bin_dir = tmp_path / "bin"
    for folder in (home, bin_dir):
        folder.mkdir(mode=0o700)
    for name, text in (("ssh", FAKE_SSH), ("uv", FAKE_UV.format(python=sys.executable))):
        (bin_dir / name).write_text(text, encoding="utf-8")
        (bin_dir / name).chmod(0o700)
    monkeypatch.setenv("HOME", str(home))
    root = home / ".ovperf" / "runs" / "run-1"
    env = {"HOME": str(home), "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}",
           "LANG": "C.UTF-8", "RAN_LOG": str(tmp_path / "ran.log"), "OVPERF_DISABLE_DOTENV_CONFIG": "1"}
    (tmp_path / "ran.log").write_text("", encoding="utf-8")
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path / "report", ssh_command=str(bin_dir / "ssh"))
    return SimpleNamespace(root=root, env=env, config=config, folder=str(root / ".w-private" / "assignment"),
                           report_dir=str(root / "w"), tmp=tmp_path)


def _upload(worker, assigned, collected=ALL):
    (worker.tmp / "report").mkdir(exist_ok=True)
    return remote._upload_remote_assignment(
        config=worker.config, host="worker", files=remote._assignment_files((assigned, collected)),
        remote_dir=worker.folder, report_dir=worker.tmp / "report", metadata_dir=worker.tmp / "report")


def _launch(worker, project, *pytest_args):
    script = remote._remote_run_script(
        worker_host="worker", worker_run_name="w", remote_workdir=str(project), remote_report_dir=worker.report_dir,
        remote_commands=(("uv", "run", "--no-dev", "ovperf", "--report-dir", worker.report_dir, "--no-history",
                          "--no-gpu", "--", "-p", plugin.PLUGIN_MODULE, "-p", "no:cacheprovider", *pytest_args),),
        remote_assignment_dir=worker.folder)
    return subprocess.run(["sh", "-c", script], env=worker.env, capture_output=True, text=True, timeout=180)


@posix
def test_the_upload_lands_in_a_private_folder(worker):
    upload = _upload(worker, [COLD])

    assert upload.returncode == 0, (worker.tmp / "report" / "assignment-upload-stderr.txt").read_text()
    folder = worker.root / ".w-private" / "assignment"
    assert sorted(path.name for path in folder.iterdir()) == ["assignment.json", "ovperf_remote_assignment.py"]
    assert [stat.S_IMODE(path.stat().st_mode) for path in (folder.parent, folder, *sorted(folder.iterdir()))] == [
        0o700, 0o700, 0o600, 0o600]
    assert json.loads((folder / "assignment.json").read_text()) == {
        "schema_version": 1, "assigned": [COLD], "collected": list(ALL)}
    assert (folder / "ovperf_remote_assignment.py").read_text() == plugin.plugin_source()


@posix
def test_the_job_script_runs_exactly_the_assigned_test_through_the_runner(worker, project):
    assert _upload(worker, [COLD]).returncode == 0

    completed = _launch(worker, project)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert (worker.tmp / "ran.log").read_text().split() == ["test_load_cold"]
    report = json.loads((worker.root / "w" / "ovperf-report.json").read_text(encoding="utf-8"))
    assert [test["nodeid"] for test in report["tests"]] == [COLD]
    # The job's own script removed the uploaded files and its private folder.
    assert not (worker.root / ".w-private").exists()


@posix
def test_the_job_script_stops_when_the_worker_collects_another_test(worker, project):
    (project / "test_worker_only.py").write_text("def test_extra():\n    pass\n", encoding="utf-8")
    assert _upload(worker, [COLD]).returncode == 0

    completed = _launch(worker, project)

    assert completed.returncode == 4
    assert (worker.tmp / "ran.log").read_text() == ""
    assert plugin.mismatch_from_output(completed.stderr)["extra"] == ["test_worker_only.py::test_extra"]
    report = json.loads((worker.root / "w" / "ovperf-report.json").read_text(encoding="utf-8"))
    assert report["tests"] == []
    assert not (worker.root / ".w-private").exists()


def _privileged_environment(prepared):
    """The environment a privileged capture gives its command.

    The runner passes it as ``sudo -n env NAME=value ... command``, or, in versions that keep values out of the
    process list, in an owner-only file that the privileged command reads and removes.
    """
    env_file = getattr(prepared, "env_file", None)
    if env_file is not None:
        try:
            return json.loads(Path(env_file).read_text(encoding="utf-8"))
        finally:
            capture.remove_privileged_env_file(env_file)
    assert prepared.command[2] == "env"
    return dict(argument.split("=", 1) for argument in prepared.command[3:] if "=" in argument and not argument.startswith("-"))


def test_a_capture_under_sudo_carries_the_plugin_folder_and_the_assignment_file(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "resolve_capture_sudo", lambda: "/usr/bin/sudo")
    folder = "/home/u/.ovperf/runs/run-1/.w-private/assignment"
    job_environment = {"PYTHONPATH": folder, plugin.ASSIGNMENT_FILE_ENV: f"{folder}/assignment.json"}
    worker_command = [sys.executable, "-m", "ovperf", "--", "-p", plugin.PLUGIN_MODULE, "tests"]

    prepared = capture.prepare_nsys_capture(
        worker_command=worker_command, capture_dir=tmp_path, output_base=tmp_path / "capture", nsys=sys.executable,
        base_env=job_environment, gpu_metrics=True, cpu_sampling=False)

    assert prepared.command[:2] == ["/usr/bin/sudo", "-n"]
    assert prepared.command[-len(worker_command):] == worker_command
    environment = _privileged_environment(prepared)
    assert environment["PYTHONPATH"] == folder
    assert environment[plugin.ASSIGNMENT_FILE_ENV] == f"{folder}/assignment.json"
