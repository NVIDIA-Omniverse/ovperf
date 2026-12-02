# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Watcher preparation and compiler children retain the attempt's ownership."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid

import pytest

if sys.platform != "linux":
    pytest.skip("Coordination nodes target Linux", allow_module_level=True)

from ovperf.multinode import _coordination_node as node


@pytest.fixture
def build_owner(monkeypatch):
    with tempfile.TemporaryDirectory(prefix="ovp-build-", dir="/tmp") as directory:
        run_id = uuid.uuid4().hex
        owner = node.Supervisor(Path(directory) / run_id / "node", run_id,
                                [f"test:{run_id}"], lease_s=60, run_s=60)
        owner.start()
        archive = owner.root / "watcher.tar.gz"
        with tarfile.open(archive, "w:gz") as stream:
            for name in ("launcher.c", "collector/tools/nvml_header.py"):
                source = b"/* compiler lifetime fixture */\n"
                member = tarfile.TarInfo(name)
                member.size = len(source)
                stream.addfile(member, io.BytesIO(source))
        monkeypatch.setattr(node.runpy, "run_path", lambda _path: {"include_dir": lambda _build: owner.root})
        try:
            yield owner, {"operation": "watcher", "key": "a" * 64, "incoming": archive.name}
        finally:
            owner.cleanup()


@pytest.fixture
def compiler(monkeypatch):
    children = []
    original = subprocess.Popen

    def replace(source, *, launched=None, release=None, timeout=False):
        def popen(argv, **kwargs):
            if argv[0] != "cc":
                return original(argv, **kwargs)
            process = original([sys.executable, "-c", source], **kwargs)
            children.append(process)
            if timeout:
                wait = process.wait
                process.wait = lambda timeout=None: wait(.1 if timeout == 600 else timeout)
            if launched is not None:
                launched.set()
            if release is not None:
                assert release.wait(5), "Compiler launch was not released"
            return process
        monkeypatch.setattr(node.subprocess, "Popen", popen)
        return children

    try:
        yield replace
    finally:
        for process in children:
            if process.poll() is None:
                if os.getpgid(process.pid) == process.pid:
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            process.wait(timeout=5)


def build_in_thread(owner, request):
    errors = []

    def build():
        try:
            owner.dispatch(request)
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=build)
    worker.start()
    return worker, errors


def test_shutdown_fences_a_compiler_after_slow_header_preparation(build_owner, compiler, monkeypatch):
    owner, request = build_owner
    preparing, release = threading.Event(), threading.Event()
    children = compiler("from pathlib import Path; Path('launcher').write_text('built')")

    def include_dir(_build):
        preparing.set()
        assert release.wait(5), "Header preparation was not released"
        return owner.root

    monkeypatch.setattr(node.runpy, "run_path", lambda _path: {"include_dir": include_dir})
    worker, errors = build_in_thread(owner, request)
    cleanup = threading.Thread(target=owner.cleanup)
    try:
        assert preparing.wait(5)
        cleanup.start()
        assert owner.stopped.wait(5)
    finally:
        release.set()
        worker.join(5)
        if cleanup.ident is not None:
            cleanup.join(5)
    assert not worker.is_alive() and not cleanup.is_alive()
    assert not children, "Compiler started after the attempt stopped owning new work"
    assert errors and isinstance(errors[0], RuntimeError)
    assert not (owner.root.parent.parent / "watcher" / request["key"] / "launcher").exists()
    assert not (node.attempt_tools(owner.root) / "launcher").exists()


def test_shutdown_cannot_miss_a_compiler_whose_popen_has_not_returned(build_owner, compiler):
    owner, request = build_owner
    launched, release, cleaned = threading.Event(), threading.Event(), threading.Event()
    children = compiler("import time; time.sleep(60)", launched=launched, release=release)
    worker, _ = build_in_thread(owner, request)

    def stop():
        owner.cleanup()
        cleaned.set()

    cleanup = threading.Thread(target=stop)
    terminated = False
    try:
        assert launched.wait(5)
        cleanup.start()
        assert not cleaned.wait(.2), "Cleanup completed before the launched child was registered"
    finally:
        release.set()
        cleanup.join(5)
        terminated = bool(children) and children[0].poll() is not None
        # An unfixed supervisor does not know this process, so do not leave it alive on failure.
        for process in children:
            if process.poll() is None:
                process.kill()
        worker.join(5)
        if cleanup.is_alive():
            cleanup.join(5)
    assert not worker.is_alive() and not cleanup.is_alive()
    assert terminated, "Shutdown left its compiler running"
    state = json.loads((owner.root / "state.json").read_text())
    assert any(process["pid"] == children[0].pid for process in state["processes"].values())


def test_failed_compiler_keeps_its_identity_and_error_in_owned_evidence(build_owner, compiler):
    owner, request = build_owner
    children = compiler("import sys; print('synthetic compiler failure', file=sys.stderr); sys.exit(23)")
    with pytest.raises(RuntimeError, match="synthetic compiler failure"):
        owner.dispatch(request)
    owner.cleanup()
    state = json.loads((owner.root / "state.json").read_text())
    records = [process for process in state["processes"].values() if process["pid"] == children[0].pid]
    assert records and records[0]["returncode"] == 23
    assert records[0]["host_start_ticks"]
    assert not (node.attempt_tools(owner.root) / "launcher").exists()


def live(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] not in ("Z", "X", "x")
    except FileNotFoundError:
        return False


def test_compiler_timeout_kills_owned_descendants_and_cannot_publish(build_owner, compiler):
    owner, request = build_owner
    descendant_file = owner.root / "compiler-child.pid"
    source = (
        "import pathlib,subprocess,sys,time; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'], "
        "stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); "
        f"pathlib.Path({str(descendant_file)!r}).write_text(str(child.pid)); time.sleep(60)"
    )
    children = compiler(source, timeout=True)
    descendant = None
    try:
        with pytest.raises((subprocess.TimeoutExpired, RuntimeError)):
            owner.dispatch(request)
        assert descendant_file.is_file(), "Stand-in compiler did not start its descendant"
        descendant = int(descendant_file.read_text())
        deadline = time.monotonic() + 2
        while live(descendant) and time.monotonic() < deadline:
            time.sleep(.02)
        assert not live(descendant), "Compiler timeout left a descendant running"
        assert children[0].poll() is not None
        owner.cleanup()
        state = json.loads((owner.root / "state.json").read_text())
        assert any(process["pid"] == children[0].pid for process in state["processes"].values())
        assert not (owner.root.parent.parent / "watcher" / request["key"] / "launcher").exists()
        assert not (node.attempt_tools(owner.root) / "launcher").exists()
    finally:
        if descendant is None and descendant_file.exists():
            descendant = int(descendant_file.read_text())
        if descendant is not None and live(descendant):
            os.kill(descendant, signal.SIGKILL)


def test_unconfirmed_compiler_exit_quarantines_ownership_and_retains_build_sources(build_owner, monkeypatch):
    owner, request = build_owner

    class UninterruptibleCompiler:
        pid = 999_999_999
        returncode = None

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired("cc", timeout)

        def poll(self):
            return None

    child = UninterruptibleCompiler()
    signals = []
    monkeypatch.setattr(node.subprocess, "Popen", lambda *args, **kwargs: child)
    monkeypatch.setattr(node, "process_start_ticks", lambda _pid: "fixture-start")
    monkeypatch.setattr(owner, "_signal_group", lambda name, sig: signals.append(sig))
    with pytest.raises((subprocess.TimeoutExpired, RuntimeError)):
        owner.dispatch(request)
    owner.cleanup()
    state = json.loads((owner.root / "state.json").read_text())
    assert signal.SIGKILL in signals
    assert state["cleanup_errors"], "An unconfirmed compiler must prevent clean lease release"
    assert any(process["pid"] == child.pid and process["returncode"] is None
               for process in state["processes"].values())
    lease = owner.leases.directory / hashlib.sha256(owner.leases.resources[0].encode()).hexdigest()
    assert json.loads(lease.read_text())["state"] == "quarantined"
    assert list((owner.root.parent.parent / "watcher").glob("*.build")), "Compiler inputs were removed before exit was confirmed"
    assert not (node.attempt_tools(owner.root) / "launcher").exists()


def test_daemon_stop_reaps_its_active_compiler_and_preserves_unrelated_process():
    with tempfile.TemporaryDirectory(prefix="ovp-build-", dir="/tmp") as directory:
        work_root = Path(directory)
        run_id = uuid.uuid4().hex
        root = work_root / run_id / "node"
        ready = work_root / "compiler.json"
        compiler_script = work_root / "cc"
        compiler_script.write_text(
            f"#!{sys.executable}\n"
            "import json,os,pathlib,subprocess,sys,time\n"
            "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])\n"
            f"pathlib.Path({str(ready)!r}).write_text(json.dumps({{'pid':os.getpid(),'child':child.pid}}))\n"
            "time.sleep(60)\n"
        )
        compiler_script.chmod(0o700)
        environment = dict(os.environ, PATH=str(work_root) + os.pathsep + os.environ.get("PATH", ""))
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        server = subprocess.Popen(
            [sys.executable, str(Path(node.__file__)), "serve", str(root), "--run-id", run_id,
             "--lease-s", "20", "--run-s", "30", "--resource", f"test:{run_id}"],
            env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
        )
        worker = None
        owned = {}
        try:
            deadline = time.monotonic() + 5
            while not node.control_socket(root).exists() and time.monotonic() < deadline:
                time.sleep(.02)
            assert node.control_socket(root).exists()
            archive = root / "watcher.tar.gz"
            with tarfile.open(archive, "w:gz") as stream:
                member = tarfile.TarInfo("launcher.c")
                stream.addfile(member, io.BytesIO(b""))

            def request_build():
                try:
                    node.rpc(root, {"operation": "watcher", "key": "a" * 64, "incoming": archive.name}, timeout=15)
                except (RuntimeError, OSError, ValueError):
                    pass  # A stopping daemon may close the request before sending its error.

            worker = threading.Thread(target=request_build)
            worker.start()
            deadline = time.monotonic() + 5
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(.02)
            assert ready.exists(), "The daemon never launched the stand-in compiler"
            owned = json.loads(ready.read_text())
            assert node.rpc(root, {"operation": "heartbeat"})["lease_remaining_s"] == 20
            node.rpc(root, {"operation": "stop"})
            _, stderr = server.communicate(timeout=10)
            worker.join(5)
            assert server.returncode == 0, stderr
            assert not worker.is_alive()
            state = json.loads((root / "state.json").read_text())
            assert state["cleanup_complete"] and not state["cleanup_errors"]
            assert any(process["pid"] == owned["pid"] and process["returncode"] is not None
                       for process in state["processes"].values())
            assert not live(owned["pid"]) and not live(owned["child"])
            assert unrelated.poll() is None
            assert not (work_root / "watcher" / ("a" * 64) / "launcher").exists()
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait(timeout=5)
            if not owned and ready.exists():
                owned = json.loads(ready.read_text())
            for pid in owned.values():
                if live(pid):
                    os.kill(pid, signal.SIGKILL)
            if worker is not None:
                worker.join(5)
            unrelated.kill()
            unrelated.wait(timeout=5)
