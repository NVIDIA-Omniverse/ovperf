# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Coordination transport contracts over the reused ovperf.remote SSH helpers."""

import json
import os
import io
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import time
import tarfile

import pytest

from ovperf import remote
from ovperf.multinode import coordination
from ovperf.multinode.coordination import LocalTransport, SshTransport, extract_tar_archive, run_ssh_command
from ovperf.remote import RemoteCommandResult, SshTarget


@pytest.mark.parametrize("compression", ["", "gz"])
@pytest.mark.parametrize("entry", ["nested/result.json", "../escaped.json", "link"])
def test_shared_archive_extraction_preserves_evidence_and_rejects_escape(tmp_path, compression, entry):
    archive_path = tmp_path / "evidence.tar"
    with tarfile.open(archive_path, f"w:{compression}") as archive:
        member = tarfile.TarInfo(entry)
        if entry == "link":
            member.type = tarfile.SYMTYPE
            member.linkname = "../escaped.json"
        else:
            member.size = 2
        archive.addfile(member, io.BytesIO(b"{}"))
    destination = tmp_path / "collected"
    destination.mkdir()
    if entry.startswith("nested/"):
        extract_tar_archive(archive_path, destination, mode=f"r:{compression}")
        assert (destination / entry).read_text() == "{}"
    else:
        with pytest.raises((ValueError, tarfile.FilterError)):
            extract_tar_archive(archive_path, destination, mode=f"r:{compression}")
        assert not (tmp_path / "escaped.json").exists()


def test_literal_argv_stdin_and_stderr(tmp_path):
    value = "literal 'quotes' ; $(no-command) spaces"
    result = LocalTransport().run(
        [sys.executable, "-c", "import sys; print(sys.argv[1]); print(sys.stdin.read()); print('err',file=sys.stderr)", value],
        cwd=str(tmp_path), input_text="hello", timeout=3,
    )
    assert (result.returncode, result.stdout, result.stderr) == (0, value + "\nhello\n", "err\n")
    assert isinstance(result, RemoteCommandResult)
    assert result.command[-1] == value
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("argv", ["echo hello", [], [""], ["echo", "\0"], ["echo", 1]])
def test_invalid_argv(argv):
    with pytest.raises(ValueError):
        LocalTransport().run(argv, timeout=1)
    with pytest.raises(ValueError):
        SshTransport(SshTarget("example")).run(argv, timeout=1)


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_timeout(timeout):
    with pytest.raises(ValueError):
        run_ssh_command([sys.executable, "-c", "pass"], timeout=timeout)


@pytest.mark.parametrize("credential", ["1٠", "1１", "1٤٢"])
def test_docker_auth_credential_ids_reject_unicode_digit_suffixes(credential):
    from ovperf.multinode.coordination import _docker_auth_policy
    with pytest.raises(ValueError, match="Docker auth credential ID must be a positive integer"):
        _docker_auth_policy(credential)


def test_authenticated_pulls_without_their_helper_fail_in_one_line(monkeypatch):
    pull = ("docker", "pull", "registry.example/team/app@sha256:" + "a" * 64)
    monkeypatch.setenv("OVPERF_GTL_DOCKER_AUTH_CREDENTIAL_ID", "5")
    monkeypatch.delenv("OVPERF_GTL_DOCKER_AUTH_DEADLINE", raising=False)
    monkeypatch.setitem(sys.modules, "ovperf._docker_auth", None)  # As where no installed package provides it.
    with pytest.raises(ImportError, match="OVPERF_GTL_DOCKER_AUTH_CREDENTIAL_ID is set") as failure:
        coordination._docker_auth_source(pull, 60, None, None)
    assert "\n" not in str(failure.value)
    monkeypatch.delenv("OVPERF_GTL_DOCKER_AUTH_CREDENTIAL_ID")
    assert coordination._docker_auth_source(pull, 60, None, None) is None  # Unset: the helper is never looked for.


def test_a_helper_that_cannot_import_its_own_dependency_is_not_reported_as_missing(tmp_path, monkeypatch):
    pull = ("docker", "pull", "registry.example/team/app@sha256:" + "a" * 64)
    helper = tmp_path / "ovperf/_docker_auth.py"
    helper.parent.mkdir()
    helper.write_text("import a_module_this_helper_needs\n", encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)  # Ahead of any installed helper in the shared ovperf namespace.
    monkeypatch.delitem(sys.modules, "ovperf._docker_auth", raising=False)
    monkeypatch.setenv("OVPERF_GTL_DOCKER_AUTH_CREDENTIAL_ID", "5")
    monkeypatch.delenv("OVPERF_GTL_DOCKER_AUTH_DEADLINE", raising=False)
    with pytest.raises(ModuleNotFoundError, match="a_module_this_helper_needs") as failure:
        coordination._docker_auth_source(pull, 60, None, None)
    assert failure.value.name == "a_module_this_helper_needs"  # The installation's own fault, passed on unchanged.


def test_ssh_target_preserves_configuration():
    target = SshTarget("example", user="benchmark", port=2222, identity_file="/key with space")
    assert target.command("true") == ("ssh", "-p", "2222", "-i", "/key with space", "benchmark@example", "true")
    assert target.scp_command("/remote path", "/local path", upload=True) == (
        "scp", "-P", "2222", "-i", "/key with space", "/local path", "benchmark@example:/remote path")


def test_ssh_run_preserves_configuration():
    target = SshTarget("example", user="benchmark", port=2222, identity_file="/key with space")
    calls = []
    transport = SshTransport(target, command_runner=lambda *args, **kw: calls.append((args, kw)))
    transport.run(["echo", "literal; argument"], cwd="/work dir", timeout=4, input_text="payload")
    assert calls[0][0][0][-1] == "cd -- '/work dir' && exec echo 'literal; argument'"
    assert calls[0][1] == {"timeout": 4, "input_text": "payload"}



def test_a_docker_group_runs_the_docker_commands_and_only_them_under_sg(monkeypatch):
    scripts = []

    def runner(command, **kw):
        scripts.append(command[-1])
        return remote.RemoteCommandResult(tuple(command), 0, 0, "", "")

    transport = SshTransport(SshTarget("example"), command_runner=runner)
    image = "sha256:" + "a" * 64
    transport.run(["docker", "image", "inspect", image], timeout=4)
    transport.docker_group = True
    transport.run(["docker", "image", "inspect", image], timeout=4)
    transport.run(["nvidia-smi", "-L"], timeout=4)
    # The authenticated Docker path runs its helper instead: the helper gets the group.
    monkeypatch.setattr(coordination, "_docker_auth_source", lambda *a, **kw: "print('helper')")
    transport.run(["docker", "pull", "registry.example/team/app@" + image], timeout=4)
    assert scripts == [f"exec docker image inspect {image}", f"exec sg docker -c 'exec docker image inspect {image}'",
                       "exec nvidia-smi -L", "exec sg docker -c 'exec python3 -I -'"]

@pytest.mark.parametrize("runtime_dir", [True, False])
def test_reused_connection_socket_fits_a_deep_tmpdir(tmp_path, monkeypatch, runtime_dir):
    deep = tmp_path / ("d" * 60) / ("e" * 60)
    deep.mkdir(parents=True)
    short = tmp_path.parent / "r"
    short.mkdir(exist_ok=True)
    monkeypatch.setattr(tempfile, "tempdir", str(deep))
    # Scale the limit to this machine's paths: the short directory's sockets fit, the deep TMPDIR's do not.
    limit = len(str(short / ".ovs" / "ovs-xxxxxxxx" / "t")) + 17 + 1
    monkeypatch.setattr(coordination, "_SOCKET_PATH_LIMIT", limit)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(short) if runtime_dir else "")
    monkeypatch.setenv("HOME", str(short))
    transport = SshTransport(SshTarget("example"), reuse_connection=True, command_runner=lambda *a, **kw: None)
    try:
        assert transport.control_dir.parent == (short if runtime_dir else short / ".ovs")
        for target in (transport.target, transport.transfer_target):
            path = next(o for o in target.options if o.startswith("ControlPath="))[len("ControlPath="):]
            assert len(path) + 17 < limit  # ssh first binds <path>.<16 random>
        assert oct(transport.control_dir.stat().st_mode & 0o777) == "0o700"
    finally:
        transport.close()


def test_ssh_download_rejects_relative_source(tmp_path):
    target = SshTarget("example", user="benchmark", port=2222, identity_file="/key with space")
    calls = []
    transport = SshTransport(target, command_runner=lambda *args, **kw: calls.append((args, kw)))
    with pytest.raises(ValueError, match="absolute"):
        transport.download("../bad", tmp_path / "target", timeout=1)


def test_large_blocked_stdin_obeys_total_deadline():
    started = time.monotonic()
    result = run_ssh_command([sys.executable, "-c", "import time; time.sleep(30)"],
                             timeout=.15, input_text="x" * 2_000_000)
    assert result.returncode == 124
    assert time.monotonic() - started < 5


def test_reused_ssh_separates_bulk_transfer_and_control_connections(tmp_path):
    calls = []
    target = SshTarget("example", user="benchmark", port=2222, identity_file="/key with space")
    transport = SshTransport(target, reuse_connection=True,
        command_runner=lambda argv, **kwargs: calls.append(tuple(argv)))
    source = tmp_path / "input"
    source.write_bytes(b"input")
    directory = transport.control_dir
    try:
        transport.run(["true"], timeout=2)
        transport.upload(source, "/owned/input", timeout=2)
        transport.download("/owned/output", tmp_path / "output", timeout=2)
        control = f"ControlPath={directory / 'c'}"
        bulk = f"ControlPath={directory / 't'}"
        assert control in calls[0] and bulk not in calls[0]
        assert all(bulk in call and control not in call for call in calls[1:])
        assert all("/key with space" in call and "2222" in call for call in calls)
    finally:
        transport.close()
    assert control in calls[-2] and bulk in calls[-1]
    assert all("-O" in call and "exit" in call for call in calls[-2:])
    assert not directory.exists()
    transport.close()  # Idempotent; no shared or user SSH state is touched.
    assert len(calls) == 5


def test_handshake_does_not_extend_total_deadline(monkeypatch):
    events = []
    monkeypatch.setattr(remote, "_register_ssh_process", lambda p: events.append(("start", p.pid)))
    monkeypatch.setattr(remote, "_unregister_ssh_process", lambda p: events.append(("finish", p.pid)))
    result = remote._run_ssh_command(
        [sys.executable, "-u", "-c", "print('READY'); import time; time.sleep(10)"],
        timeout=.2, startup_timeout=.15, ready_marker="READY", echo=False,
    )
    assert result.returncode == 124 and result.handshake_error is None
    assert result.stdout == "READY\n"
    assert events[0][1] == events[1][1]
    assert [e[0] for e in events] == ["start", "finish"]


def test_tracked_subprocess_preserves_binary_input():
    run = remote._run_tracked_ssh_subprocess
    result = run([sys.executable, "-c", "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"],
                 timeout=2, input=b"\x00bytes", track=False)
    assert result.stdout == b"\x00bytes"


def test_tracked_subprocess_check_raises_for_failure():
    run = remote._run_tracked_ssh_subprocess
    with pytest.raises(subprocess.CalledProcessError) as error:
        run([sys.executable, "-c", "raise SystemExit(7)"], timeout=2, check=True, track=False)
    assert error.value.returncode == 7


@pytest.mark.skipif(os.name != "posix", reason="POSIX process group contract")
@pytest.mark.parametrize("execute", [run_ssh_command, LocalTransport().run], ids=["ssh-helper", "local"])
def test_timeout_kills_descendant_when_leader_exits_on_term(tmp_path, execute):
    marker = tmp_path / "leaked"
    child = f"import signal,time,pathlib; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(1); pathlib.Path({str(marker)!r}).touch()"
    parent = "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',sys.argv[1]]); print('READY',flush=True); time.sleep(20)"
    result = execute([sys.executable, "-c", parent, child], timeout=.25)
    assert result.returncode == 124
    time.sleep(1.1)
    assert not marker.exists()


def test_local_working_directory_and_stdin_eof(tmp_path):
    transport = LocalTransport()
    result = transport.run(
        [sys.executable, "-c", "import os,sys; print(os.getcwd()); print(repr(sys.stdin.read())); raise SystemExit(7)"],
        cwd=str(tmp_path), timeout=3,
    )
    assert result.returncode == 7
    assert result.stdout == f"{tmp_path}\n''\n"


def test_local_missing_executable_retains_failure_evidence(tmp_path):
    transport = LocalTransport()
    missing = transport.run([str(tmp_path / "missing-program")], timeout=1)
    assert missing.returncode == 127 and "FileNotFoundError" in missing.stderr


def test_local_timeout_retains_partial_output():
    transport = LocalTransport()
    partial = transport.run(
        [sys.executable, "-u", "-c", "import sys,time; print('partial'); print('diagnostic',file=sys.stderr); time.sleep(30)"],
        timeout=.3,
    )
    assert partial.returncode == 124 and partial.stdout == "partial\n"
    assert "diagnostic" in partial.stderr and "timed out" in partial.stderr


def test_registration_failure_cleans_up_process(monkeypatch):
    processes = []
    def failed(process):
        processes.append(process)
        raise RuntimeError("cancelled during registration")
    monkeypatch.setattr(remote, "_register_ssh_process", failed)
    with pytest.raises(RuntimeError, match="registration"):
        remote._run_ssh_command([sys.executable, "-c", "import time; time.sleep(30)"], timeout=3, echo=False)
    assert processes[0].poll() is not None


def test_coordination_commands_bypass_worker_signal_registry(monkeypatch):
    registered = []
    monkeypatch.setattr(remote, "_register_ssh_process", registered.append)
    assert run_ssh_command([sys.executable, "-c", "print('ok')"], timeout=3).stdout == "ok\n"
    assert LocalTransport().run([sys.executable, "-c", "pass"], timeout=3).returncode == 0
    assert registered == []


def test_hardware_probe_uses_supplied_runner(monkeypatch):
    from ovperf.hardware import build_hardware_fingerprint

    def unexpected_ssh(*args, **kwargs):
        pytest.fail("The prepared transport must be used instead of opening another SSH connection")

    monkeypatch.setattr(remote, "_run_ssh_command", unexpected_ssh)
    details = {"cpu": {"model_name": "participant CPU", "logical_count": 32},
               "memory": {"total_bytes": 128000000000}, "os": {"system": "Linux"},
               "gpu": {"available": False, "gpus": []}}
    fingerprint = build_hardware_fingerprint(details)
    calls = []

    def run(argv, source):
        calls.append(argv)
        assert source == remote._remote_hardware_probe_script()
        return SimpleNamespace(returncode=0, stdout=json.dumps(fingerprint))

    assert remote._probe_remote_hardware_fingerprint(run=run) == fingerprint


def test_hardware_probe_uses_prepared_gpu_inventory(monkeypatch):
    from ovperf.hardware import build_hardware_fingerprint

    def unexpected_ssh(*args, **kwargs):
        pytest.fail("The prepared transport must be used instead of opening another SSH connection")

    monkeypatch.setattr(remote, "_run_ssh_command", unexpected_ssh)
    details = {"cpu": {"model_name": "participant CPU", "logical_count": 32},
               "memory": {"total_bytes": 128000000000}, "os": {"system": "Linux"},
               "gpu": {"available": False, "gpus": []}}
    fingerprint = build_hardware_fingerprint(details)
    calls = []

    def run(argv, source):
        calls.append(argv)
        assert source == remote._remote_hardware_probe_script()
        return SimpleNamespace(returncode=0, stdout=json.dumps(fingerprint))

    # Retain the original default probe before applying prepared inventory.
    remote._probe_remote_hardware_fingerprint(run=run)
    device = {"uuid": "GPU-participant", "pci": "0000:01:00.0", "name": "GPU", "driver": "595", "memory_total_mib": 48000}
    actual = remote._probe_remote_hardware_fingerprint(run=run, devices=[device])
    expected = build_hardware_fingerprint({**details, "gpu": {"available": True,
        "source": "nvidia-smi prepared-host inventory", "gpus": [{"uuid": device["uuid"], "pci_bus_id": device["pci"],
            "name": device["name"], "driver_version": device["driver"], "memory_total_mib": device["memory_total_mib"]}]}})
    assert actual == expected
    assert calls == [["python3", "-I", "-"], ["python3", "-I", "-"]]


def test_hardware_probe_runs_the_hosts_configured_interpreter():
    """A host that names its Python needs no python3 on PATH for preflight either."""
    calls = []
    run = lambda argv, source: calls.append(argv) or SimpleNamespace(returncode=0, stdout="{}")
    remote._probe_remote_hardware_fingerprint(run=run, python="/opt/python3.12/bin/python")
    assert [argv[0] for argv in calls] == ["/opt/python3.12/bin/python"]


def test_endpoint_probe_runs_the_hosts_configured_interpreter():
    """A host that names its Python needs no python3 on PATH for preflight either."""
    from ovperf.multinode.coordination import PreparedHost
    calls = []
    transport = SimpleNamespace(run=lambda argv, **kw: calls.append(argv) or SimpleNamespace(returncode=0, stdout="", stderr=""))
    PreparedHost(transport, timeout=lambda: 5, python="/opt/python3.12/bin/python").endpoints([["127.0.0.1", 1]])
    assert [argv[0] for argv in calls] == ["/opt/python3.12/bin/python"]


def test_a_mig_host_that_refuses_the_gpus_memory_total_still_lists_its_gpus():
    from ovperf.multinode.coordination import PreparedHost
    listing = ("GPU-a, 00000000:A3:00.0, NVIDIA RTX PRO 6000 Blackwell Server Edition, 595.58.03, [Insufficient Permissions]\n"
               "GPU-b, 00000000:A4:00.0, NVIDIA L40S, 595.58.03, 46068\n")
    transport = SimpleNamespace(run=lambda argv, **kw: SimpleNamespace(returncode=0, stdout=listing, stderr=""))
    devices = PreparedHost(transport, timeout=lambda: 5).devices()
    assert [(d["uuid"], d["memory_total_mib"]) for d in devices] == [("GPU-a", None), ("GPU-b", 46068)]


MIG_LIST = ("GPU 0: NVIDIA RTX PRO 6000 Blackwell Server Edition (UUID: GPU-a)\n"
            "  MIG 2g.48gb     Device  0: (UUID: MIG-a0)\n"
            "GPU 1: NVIDIA L40S (UUID: GPU-b)\n")
MIG_QUERY = ("GPU 00000000:A3:00.0\n    MIG Mode\n        Current : Enabled\n    MIG Device\n        Index : 0\n"
             "        GPU Instance ID : 1\n        Shared FB Memory Usage\n            Total : 48512 MiB\n"
             "            Used : 253 MiB\n    GPU UUID : GPU-a\n    Minor Number : 2\n"
             "GPU 00000000:A4:00.0\n    GPU UUID : GPU-b\n")


def test_mig_slices_come_from_nvidia_smi_with_their_profile_and_memory():
    from ovperf.multinode.coordination import mig_slices
    assert mig_slices(MIG_LIST, MIG_QUERY) == {"GPU-a": [{"uuid": "MIG-a0", "profile": "2g.48gb", "index": 0, "memory_total_mib": 48512}]}
    # Without the per-slice query, the profile's nominal size.
    assert mig_slices(MIG_LIST)["GPU-a"][0]["memory_total_mib"] == 48 * 1024


def test_slices_are_listed_whatever_the_memory_total_and_again_on_refresh():
    from ovperf.multinode.coordination import PreparedHost
    # A bare-metal host reports a MIG GPU's memory total; its slices are still listed.
    outputs = {"--query-gpu=uuid,pci.bus_id,name,driver_version,memory.total": "GPU-a, 00000000:A3:00.0, NVIDIA RTX PRO 6000, 595, 97887\n",
               "-L": "GPU 0: NVIDIA RTX PRO 6000 (UUID: GPU-a)\n", "-q": MIG_QUERY}
    calls = []
    transport = SimpleNamespace(run=lambda argv, **kw: calls.append(argv[1]) or SimpleNamespace(returncode=0, stdout=outputs[argv[1]], stderr=""))
    host = PreparedHost(transport, timeout=lambda: 5)
    assert "mig" not in host.devices()[0] and "-q" not in calls  # No slice: no query.
    outputs["-L"] = MIG_LIST  # A recipe partitions the GPU after preflight.
    assert "mig" not in host.devices()[0]  # Cached...
    assert host.devices(refresh=True)[0]["mig"] == [{"uuid": "MIG-a0", "profile": "2g.48gb", "index": 0, "memory_total_mib": 48512}]


def test_a_mig_gpu_appears_in_the_topology_as_its_slices_marked_used_with_unmeasured_reasons():
    from ovperf.multinode.coordination import PreparedHost
    from ovperf.multinode.session import MultiNodeAttempt
    outputs = {"--query-gpu=uuid,pci.bus_id,name,driver_version,memory.total": "GPU-a, 00000000:A3:00.0, NVIDIA RTX PRO 6000, 595, [Insufficient Permissions]\n",
               "-L": MIG_LIST, "-q": MIG_QUERY}
    transport = SimpleNamespace(run=lambda argv, **kw: SimpleNamespace(returncode=0, stdout=outputs[argv[1]], stderr=""))
    device, = PreparedHost(transport, timeout=lambda: 5).devices()
    attempt = SimpleNamespace(devices={"app": [device]}, used_gpus={"app": ["MIG-a0"]},
                              MIG_UNMEASURED=MultiNodeAttempt.MIG_UNMEASURED, measure=None)
    # Without Measure(mig=True): the physical GPU, as before slices were measured.
    assert [g["id"] for g in MultiNodeAttempt.topology_gpus(attempt, "factory_sample", "app", device, True)] == ["GPU-a"]
    assert MultiNodeAttempt.gpu_ids(attempt, "app") == ["GPU-a"]
    attempt.measure = SimpleNamespace(mig=True)
    gpus = MultiNodeAttempt.topology_gpus(attempt, "factory_sample", "app", device, True)
    assert [(g["id"], g["name"], g["memory_bytes"], g["used"], g["mig"]) for g in gpus] == [
        ("MIG-a0", "NVIDIA RTX PRO 6000 · MIG 2g.48gb", 48512 * 1024**2, True, {"parent": "GPU-a", "profile": "2g.48gb", "index": 0})]
    # A slice's VRAM is its own series; only utilization is not available per slice.
    assert gpus[0]["metrics"] == {"temperature_c": "factory_sample.rep{rep}.device.app.GPU-a.temperature",
                                  "clock_mhz": "factory_sample.rep{rep}.device.app.GPU-a.clock",
                                  "memory_bytes": "factory_sample.rep{rep}.device.app.MIG-a0.vram"}
    assert set(gpus[0]["unmeasured"]) == {"utilization_ratio"}
    assert "metrics" not in MultiNodeAttempt.topology_gpus(attempt, "factory_sample", "app", device, False)[0]
    assert MultiNodeAttempt.gpu_ids(attempt, "app") == ["MIG-a0"]


def test_a_host_records_its_cpu_capacity_beside_the_machines_cores_and_its_node_cpu_metric():
    from ovperf.multinode.session import MultiNodeAttempt
    pod = {"logical_cores": 192, "capacity_cores": 48, "basis": "cgroup_cpu_max", "cgroup": "/"}
    attempt = SimpleNamespace(hardware={"app": {"details": {"cpu": {"model_name": "Xeon", "logical_count": 192}}},
                                        "cpu": {"details": {"cpu": {"logical_count": 8}}}},
                              devices={"app": [{"uuid": "GPU-a", "name": "GPU", "memory_total_mib": 1}], "cpu": []},
                              cpu_capacity={"app": pod, "cpu": None}, used_gpus=None, MIG_UNMEASURED={}, measure=None)
    attempt.topology_gpus = lambda *args: MultiNodeAttempt.topology_gpus(attempt, *args)
    app, _ = MultiNodeAttempt.topology_hosts(attempt, "factory_sample", True)
    assert "cpu_capacity_cores" not in app and "metrics" not in app  # Only with Measure(node_cpu=True).
    attempt.measure = SimpleNamespace(node_cpu=True)
    app, cpu = MultiNodeAttempt.topology_hosts(attempt, "factory_sample", True)
    assert (app["logical_cores"], app["cpu_capacity_cores"], app["cpu_capacity_basis"], app["cpu_capacity_cgroup"]) == \
        (192, 48, "cgroup_cpu_max", "/")
    assert app["metrics"] == {"cpu_ratio": "factory_sample.rep{rep}.node.app.cpu"}
    # No capacity probe answer and no GPU observer: the old shape.
    assert "cpu_capacity_cores" not in cpu and "metrics" not in cpu and cpu["logical_cores"] == 8


def test_the_cpu_capacity_probe_runs_its_module_on_the_host_and_never_fails_preflight():
    from ovperf.multinode.session import MultiNodeAttempt
    calls = []
    def command(argv, input_text=None, timeout=None):
        calls.append((argv, input_text))
        return SimpleNamespace(stdout='{"logical_cores": 192, "capacity_cores": 48, "basis": "cgroup_cpu_max", "cgroup": "/"}')
    attempt = SimpleNamespace(remaining=lambda: 5)
    agent = SimpleNamespace(python="python3", command=command)
    assert MultiNodeAttempt.probe_cpu_capacity(attempt, agent)["capacity_cores"] == 48
    assert calls[0][0] == ["python3", "-I", "-"] and "def cpu_capacity" in calls[0][1]
    agent.command = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no python"))
    assert MultiNodeAttempt.probe_cpu_capacity(attempt, agent) is None
