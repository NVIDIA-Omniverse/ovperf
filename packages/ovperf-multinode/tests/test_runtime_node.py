# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Node supervisor: leases, owned cleanup, lease expiry and PID reuse."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

import pytest

if sys.platform != "linux":
    pytest.skip("Coordination nodes target Linux", allow_module_level=True)

from ovperf.multinode._coordination_node import (CONTAINER_STOP_GRACE_S, control_socket, LeaseConflict, OWNER_LABEL, ResourceLeases, Supervisor,
                                       private_directory, rpc)


def eventually(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.02)
    raise AssertionError("Timed out waiting for supervisor state")


def test_ordered_leases_conflict_and_release_partial_acquisition(tmp_path):
    first = ResourceLeases(tmp_path, ["gpu:z", "gpu:z"])
    first.acquire()
    second = ResourceLeases(tmp_path, ["gpu:a", "gpu:z"])
    with pytest.raises(LeaseConflict):
        second.acquire()
    assert second.files == []
    independent = ResourceLeases(tmp_path, ["gpu:a"])
    independent.acquire()
    inodes = {p.name: p.stat().st_ino for p in tmp_path.iterdir()}
    first.release()
    independent.release()
    second.acquire()
    second.release()
    assert {p.name: p.stat().st_ino for p in tmp_path.iterdir()} == inodes


def test_failed_cleanup_quarantines_resources_before_retry(tmp_path):
    first = ResourceLeases(tmp_path, ["gpu"], {"run_id": "first"})
    first.acquire()
    first.release(clean=False)
    second = ResourceLeases(tmp_path, ["gpu"], {"run_id": "second"})
    with pytest.raises(LeaseConflict, match="stale-owner cleanup"):
        second.acquire()
    assert not second.files


@pytest.fixture
def supervisor(tmp_path):
    run_id = uuid.uuid4().hex
    # pytest's directory can exceed Linux's Unix socket path limit.
    root = Path("/tmp") / f"ovperf-node-test-{run_id}"
    owner = Supervisor(root, run_id, [f"test:{run_id}"], lease_s=20, run_s=30)
    owner.start()
    try:
        yield owner
    finally:
        owner.cleanup()
        import shutil
        shutil.rmtree(root)


def test_cleanup_is_idempotent_and_preserves_unowned_process(supervisor):
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        owned = supervisor.dispatch({"operation": "start", "name": "role", "argv": [
            sys.executable, "-c", "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)",
        ]})
        supervisor.cleanup()
        supervisor.cleanup()
        assert supervisor.processes["role"].poll() is not None
        assert unrelated.poll() is None
        state = json.loads((supervisor.root / "state.json").read_text())
        assert state["cleanup_complete"] and not state["cleanup_errors"]
        assert state["processes"]["role"]["pid"] == owned["pid"]
        with pytest.raises(RuntimeError, match="expired or stopped"):
            supervisor.dispatch({"operation": "heartbeat"})
    finally:
        unrelated.kill()
        unrelated.wait()


@pytest.mark.parametrize("label,removes", [("owned", True), ("foreign", False)])
def test_container_cleanup_checks_exact_label(supervisor, monkeypatch, label, removes):
    container = f"ovperf-{supervisor.run_id}-worker"
    supervisor.containers.add(container)
    calls = []
    def command(argv, **kwargs):
        calls.append(argv)
        labels = {OWNER_LABEL: supervisor.run_id if label == "owned" else "another-run"}
        return subprocess.CompletedProcess(argv, 0, json.dumps(labels), "")
    monkeypatch.setattr(subprocess, "run", command)
    supervisor.cleanup()
    supervisor.cleanup()
    assert sum(argv[1] == "rm" for argv in calls) == int(removes)
    assert len(supervisor.cleanup_errors) == int(not removes)


@pytest.mark.parametrize("heartbeat,expected", [(False, "controller_lease_expired"), (True, "absolute_deadline")])
def test_detached_supervisor_expires_without_controller(heartbeat, expected):
    run_id = uuid.uuid4().hex
    root = Path("/tmp") / f"ovperf-node-test-{run_id}"
    from ovperf.multinode import _coordination_node as node
    agent_path = Path(node.__file__)
    server = subprocess.Popen([
        sys.executable, str(agent_path), "serve", str(root), "--run-id", run_id,
        "--lease-s", "0.7", "--run-s", "1.5", "--resource", f"test:{run_id}",
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        eventually(lambda: control_socket(root).exists())
        assert control_socket(root).stat().st_mode & 0o777 == 0o600
        # A Docker workspace mounts the attempt folder: the socket that starts host processes is not in it.
        assert not any(path.is_socket() for path in root.rglob("*"))
        rpc(root, {"operation": "start", "name": "child", "argv": [sys.executable, "-c", "import time; time.sleep(30)"]})
        if heartbeat:
            start = time.monotonic()
            while time.monotonic() - start < 1.2:
                rpc(root, {"operation": "heartbeat"})
                time.sleep(.1)
        stdout, stderr = server.communicate(timeout=5)
        assert server.returncode == 0, stderr
        state = json.loads((root / "state.json").read_text())
        assert state["reason"] == expected
        assert state["cleanup_complete"] and not state["cleanup_errors"]
        assert state["processes"]["child"]["returncode"] is not None
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
        import shutil
        shutil.rmtree(root, ignore_errors=True)


def test_invalid_ownership_is_rejected(supervisor):
    with pytest.raises(ValueError, match="identity"):
        supervisor.dispatch({"operation": "start", "name": "role", "argv": ["true"], "container": "someone-else"})
    with pytest.raises(ValueError, match="process name"):
        supervisor.dispatch({"operation": "start", "name": "../role", "argv": ["true"]})
    assert not supervisor.processes and not supervisor.containers


def test_reused_pid_is_never_signalled(supervisor, monkeypatch):
    from ovperf.multinode import _coordination_node as node
    supervisor.dispatch({"operation": "start", "name": "short", "argv": ["true"]})
    supervisor.processes["short"].wait(timeout=5)
    monkeypatch.setattr(node, "process_start_ticks", lambda pid: "different-start-time")
    signals = []
    monkeypatch.setattr(node.os, "killpg", lambda *args: signals.append(args))
    supervisor.cleanup()
    assert not signals


@pytest.mark.skipif(os.getenv("OVPERF_RUNTIME_CONTAINER_TESTS") != "1", reason="opt-in local Docker integration")
def test_controller_loss_removes_owned_container_and_preserves_unrelated():
    run_id = uuid.uuid4().hex
    root = Path("/tmp") / f"ovperf-node-test-{run_id}"
    container = f"ovperf-{run_id}-role"
    unrelated = f"ovperf-test-unrelated-{run_id}"
    owner = Supervisor(root, run_id, [f"test:{run_id}"], lease_s=2, run_s=20)
    owner.start()
    try:
        subprocess.run(["docker", "run", "--pull=never", "--detach", "--name", unrelated,
                        "busybox:latest", "sleep", "30"], check=True, capture_output=True, timeout=10)
        owner.dispatch({"operation": "start", "name": "role", "container": container, "argv": [
            "docker", "run", "--pull=never", "--name", container, "--label", f"{OWNER_LABEL}={run_id}",
            "busybox:latest", "sleep", "30",
        ]})
        def running(name):
            result = subprocess.run(["docker", "inspect", "--format", "{{.State.Running}}", name], capture_output=True, text=True, timeout=5)
            return result.returncode == 0 and result.stdout.strip() == "true"
        eventually(lambda: running(container))
        assert running(unrelated)
        # Stop renewing ownership, as when the controller/SSH connection dies.
        eventually(owner.cleaned.is_set, timeout=owner.lease_s + CONTAINER_STOP_GRACE_S + 3)
        assert owner.reason == "controller_lease_expired"
        assert not owner.cleanup_errors
        assert not running(container)
        assert running(unrelated)
    finally:
        owner.cleanup()
        subprocess.run(["docker", "rm", "--force", unrelated], capture_output=True, timeout=10)
        import shutil
        shutil.rmtree(root, ignore_errors=True)


@pytest.mark.skipif(os.getenv("OVPERF_RUNTIME_CONTAINER_TESTS") != "1", reason="opt-in local Docker integration")
def test_crashed_role_cleanup_retries_exact_container(supervisor, monkeypatch):
    from ovperf.multinode import _coordination_node as node
    container = f"ovperf-{supervisor.run_id}-crashed"
    supervisor.dispatch({"operation": "start", "name": "crashed", "container": container, "argv": [
        "docker", "run", "--pull=never", "--name", container, "--label", f"{OWNER_LABEL}={supervisor.run_id}",
        "busybox:latest", "sh", "-c", "exit 17",
    ]})
    assert supervisor.processes["crashed"].wait(timeout=10) == 17
    original = subprocess.run
    removals = []
    def transient_failure(argv, **kwargs):
        if argv[:3] == ["docker", "rm", "-f"] and argv[-1] == container:
            removals.append(container)
            if len(removals) == 1:
                return subprocess.CompletedProcess(argv, 1, "", "temporary Docker daemon error")
        return original(argv, **kwargs)
    monkeypatch.setattr(node.subprocess, "run", transient_failure)
    supervisor.cleanup()
    assert removals == [container, container]
    assert not supervisor.cleanup_errors
    assert supervisor.cleanup_attempts[-2]["errors"]
    assert not supervisor.cleanup_attempts[-1]["errors"]
    assert original(["docker", "inspect", container], capture_output=True, timeout=5).returncode != 0


@pytest.fixture
def nested(tmp_path):
    """Supervisors laid out as in production: <work_root>/<run_id>/<alias>."""
    work_root = Path("/tmp") / f"ovperf-node-test-{uuid.uuid4().hex[:12]}"
    owners = []

    def make(alias="node"):
        run_id = uuid.uuid4().hex
        owner = Supervisor(work_root / run_id / alias, run_id, [f"test:{run_id}"], lease_s=20, run_s=30)
        (work_root / run_id).mkdir(parents=True, exist_ok=True)
        owner.start()
        owners.append(owner)
        return owner
    try:
        yield work_root, make
    finally:
        for owner in owners:
            owner.cleanup()
        import shutil
        shutil.rmtree(work_root, ignore_errors=True)


def blobs(*contents):
    import hashlib
    return {"sha256:" + hashlib.sha256(data).hexdigest(): data for data in contents}


def upload(path, content):
    import io, tarfile
    with tarfile.open(path, "w:gz") as archive:
        for digest, data in content.items():
            info = tarfile.TarInfo(digest.removeprefix("sha256:"))
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def test_input_cache_uploads_missing_content_once_and_verifies_every_use(nested):
    work_root, make = nested
    content = blobs(b"stage", b"asset")
    (stage, asset) = content
    want = {"stage/stage.usda": stage, "Assets/box.usd": asset, "copy/stage.usda": stage}
    first = make()
    assert first.dispatch({"operation": "input_cache", "phase": "check", "want": want})["missing"] == sorted(content)
    upload(first.root / "inputs.tar.gz", content)
    first.dispatch({"operation": "input_cache", "phase": "insert", "incoming": "inputs.tar.gz"})
    first.dispatch({"operation": "input_cache", "phase": "materialize", "want": want, "destination": "inputs"})
    assert (first.root / "inputs/copy/stage.usda").read_bytes() == b"stage"
    # Another attempt on the host reuses the verified cache; a corrupt entry is replaced, never used.
    second = make()
    assert second.dispatch({"operation": "input_cache", "phase": "check", "want": want})["missing"] == []
    (work_root / "input-cache" / asset.removeprefix("sha256:")).write_bytes(b"tampered")
    assert second.dispatch({"operation": "input_cache", "phase": "check", "want": want})["missing"] == [asset]
    with pytest.raises(FileExistsError):
        first.dispatch({"operation": "input_cache", "phase": "materialize", "want": want, "destination": "inputs"})


def test_watcher_requires_safe_tar_filter_before_extracting_sources(nested, monkeypatch):
    import tarfile

    work_root, make = nested
    owner = make()
    incoming = owner.root / "watcher.tar.gz"
    upload(incoming, blobs(b"source"))
    monkeypatch.delattr(tarfile, "data_filter")
    extraction_calls = []

    def extractall(*args, **kwargs):
        extraction_calls.append(kwargs)
        pytest.fail("Watcher attempted extraction without safe data filtering")

    monkeypatch.setattr(tarfile.TarFile, "extractall", extractall)
    with pytest.raises(ValueError, match=r"Python 3\.10\.12\+.*3\.11\.4\+.*backport"):
        owner.dispatch({"operation": "watcher", "key": "a" * 64, "incoming": incoming.name})
    assert extraction_calls == []
    assert incoming.is_file()
    assert list((work_root / "watcher").iterdir()) == []


@pytest.mark.skipif(not shutil.which("cc"), reason="Builds the native watcher")
@pytest.mark.parametrize("umask", [0o022, 0o002])  # Some users' umask makes new files group-writable.
def test_watcher_is_built_once_per_host_from_uploaded_source(nested, monkeypatch, umask):
    from ovperf.multinode.coordination import watcher_sources
    key, archive = watcher_sources()
    first = nested[1]()
    assert first.dispatch({"operation": "watcher", "key": key}) == {"missing": True}
    (first.root / "watcher.tar.gz").write_bytes(archive)
    previous = os.umask(umask)
    try:
        built = first.dispatch({"operation": "watcher", "key": key, "incoming": "watcher.tar.gz"})
    finally:
        os.umask(previous)
    launcher = first.root.parent / f".{first.root.name}.tools/launcher"
    # The host runs it after each container starts: never where a container's workspace mount could replace it.
    assert not any(path.name == "launcher" for path in first.root.rglob("*"))
    assert built["sha256"].startswith("sha256:") and os.access(launcher, os.X_OK)
    assert subprocess.run([launcher, "--bogus"], capture_output=True).returncode == 2
    # Later attempts on the host reuse the build; a host without the toolchain says so.
    assert nested[1]().dispatch({"operation": "watcher", "key": key}) == built
    other = nested[1]()
    (other.root / "watcher.tar.gz").write_bytes(archive)
    # The missing-compiler case must not depend on another NVML header download.
    monkeypatch.setattr("ovperf.multinode._coordination_node.runpy.run_path",
        lambda _path: {"include_dir": lambda _build: other.root})
    monkeypatch.setenv("PATH", "/nonexistent")
    with pytest.raises(RuntimeError, match="C compiler"):
        other.dispatch({"operation": "watcher", "key": "0" * 64, "incoming": "watcher.tar.gz"})


def test_quiesce_lets_processes_finish_a_slow_final_flush(nested):
    _, make = nested
    owner = make()
    # Like a collector watcher rewriting a long recording on SIGTERM.
    script = "import signal,sys,time,pathlib; signal.signal(signal.SIGTERM, lambda *a: (time.sleep(1.5), pathlib.Path('flushed').touch(), sys.exit(0))); print('ready', flush=True); time.sleep(60)"
    owner.dispatch({"operation": "start", "name": "watch", "argv": [sys.executable, "-c", script]})
    deadline = time.monotonic() + 10
    while b"ready" not in (owner.root / "watch.stdout.log").read_bytes() and time.monotonic() < deadline:
        time.sleep(.05)
    owner.dispatch({"operation": "quiesce"})
    assert (owner.root / "flushed").exists() and owner.processes["watch"].returncode == 0


def test_input_cache_evicts_least_recently_used_entries(nested, monkeypatch):
    from ovperf.multinode import _coordination_node as node
    work_root, make = nested
    old, kept = blobs(b"old" * 4), blobs(b"kept" * 4)
    first = make()
    upload(first.root / "inputs.tar.gz", {**old, **kept})
    first.dispatch({"operation": "input_cache", "phase": "insert", "incoming": "inputs.tar.gz"})
    first.dispatch({"operation": "input_cache", "phase": "materialize", "want": {"kept": next(iter(kept))}, "destination": "inputs"})
    cache = work_root / "input-cache"
    os.utime(cache / next(iter(old)).removeprefix("sha256:"), (1, 1))
    monkeypatch.setattr(node, "INPUT_CACHE_BYTES", 20)
    # Over the bound, the least recently used entry goes; the wanted one stays.
    second = make()
    assert second.dispatch({"operation": "input_cache", "phase": "check", "want": {"kept": next(iter(kept))}})["missing"] == []
    assert sorted(p.name for p in cache.iterdir()) == [next(iter(kept)).removeprefix("sha256:")]
    first.cleanup()


def test_cleanup_drops_materialized_inputs_and_keeps_state(nested, monkeypatch):
    from ovperf.multinode import _coordination_node as node
    work_root, make = nested
    old, kept = blobs(b"old" * 4), blobs(b"kept" * 4)
    first = make()
    upload(first.root / "inputs.tar.gz", {**old, **kept})
    first.dispatch({"operation": "input_cache", "phase": "insert", "incoming": "inputs.tar.gz"})
    first.dispatch({"operation": "input_cache", "phase": "materialize", "want": {"kept": next(iter(kept))}, "destination": "inputs"})
    cache = work_root / "input-cache"
    os.utime(cache / next(iter(old)).removeprefix("sha256:"), (1, 1))
    monkeypatch.setattr(node, "INPUT_CACHE_BYTES", 20)
    # Over the bound, the least recently used entry goes; the wanted one stays.
    second = make()
    second.dispatch({"operation": "input_cache", "phase": "check", "want": {"kept": next(iter(kept))}})
    first.cleanup()
    assert not (first.root / "inputs").exists() and (first.root / "state.json").exists()


@pytest.mark.parametrize("problem", [None, "missing", "corrupt", "symlink", "parent-symlink", "root-symlink",
                                     "traversal", "absolute", "same-root", "nested-root", "existing-target"])
def test_input_copy_takes_only_verified_files_and_cleanup_removes_it(nested, tmp_path, problem):
    """Inputs already on the host are copied, never linked; the copy is the attempt's to remove."""
    _, make = nested
    owner = make()
    source = tmp_path / "prepared"
    (source / "usd").mkdir(parents=True)
    original = source / "usd/scene.json"
    original.write_bytes(b"prepared scene\n")
    (source / "unrequested").write_bytes(b"not part of the manifest")
    request = {"operation": "input_cache", "phase": "copy", "source": str(source), "destination": "inputs",
               "want": {"usd/scene.json": next(iter(blobs(b"prepared scene\n")))}}
    if problem == "missing":
        original.unlink()
    elif problem == "corrupt":
        original.write_bytes(b"wrong scene")
    elif problem == "symlink":
        original.rename(source / "original")
        original.symlink_to(source / "original")
    elif problem == "parent-symlink":
        (source / "usd").rename(source / "other")
        (source / "usd").symlink_to(source / "other", target_is_directory=True)
    elif problem == "root-symlink":
        (tmp_path / "linked").symlink_to(source, target_is_directory=True)
        request["source"] = str(tmp_path / "linked")
    elif problem in ("traversal", "absolute"):
        name = "../prepared/usd/scene.json" if problem == "traversal" else str(original)
        request["want"] = {name: request["want"]["usd/scene.json"]}
    elif problem == "same-root":
        (owner.root / "inputs").mkdir()
        request["source"] = str(owner.root / "inputs")
    elif problem == "nested-root":
        request["source"] = str(owner.root)
    elif problem == "existing-target":
        (owner.root / "inputs").mkdir()
    copied = owner.root / "inputs/usd/scene.json"
    if problem is None:
        assert owner.dispatch(request) == {"copied": 1}
        assert copied.read_bytes() == original.read_bytes()
        assert copied.stat().st_ino != original.stat().st_ino
        assert not (owner.root / "inputs/unrequested").exists()
    else:
        with pytest.raises((ValueError, OSError), match="checksum mismatch" if problem == "corrupt" else None):
            owner.dispatch(request)
    owner.cleanup()
    # The copy (complete or partial) is gone; the prepared source is untouched.
    if problem != "existing-target":
        assert not copied.exists()
    assert (source / "unrequested").read_bytes() == b"not part of the manifest"
    if problem in (None, "corrupt"):
        assert not (owner.root / "inputs").exists()
        assert original.read_bytes() == (b"wrong scene" if problem == "corrupt" else b"prepared scene\n")


@pytest.mark.parametrize("request_", [
    {"phase": "insert", "incoming": "inputs.tar.gz"},
    {"phase": "materialize", "want": {"../escape": None}, "destination": "inputs"},
    {"phase": "materialize", "want": {"x": "sha256:short"}, "destination": "inputs"},
    {"phase": "insert", "incoming": "/etc/passwd"},
])
def test_input_cache_rejects_bad_uploads_and_unsafe_paths(nested, request_):
    _, make = nested
    owner = make()
    digest = next(iter(blobs(b"stage")))
    upload(owner.root / "inputs.tar.gz", {digest: b"not the stage"})
    if "want" in request_ and "../escape" in request_["want"]:
        request_["want"]["../escape"] = digest
    with pytest.raises((ValueError, FileNotFoundError)):
        owner.dispatch({"operation": "input_cache", **request_})
    assert not (owner.root.parent / "escape").exists()


def test_clock_exchange_bounds_each_peer_by_its_fastest_round_trip(nested):
    _, make = nested
    peer, reference = make("peer"), make("reference")
    port = peer.dispatch({"operation": "clock_listen", "address": "127.0.0.1"})["port"]
    assert peer.dispatch({"operation": "clock_listen", "address": "127.0.0.1"})["port"] == port  # One socket per attempt.
    markers = reference.dispatch({"operation": "clock_exchange", "peers": {"peer": ["127.0.0.1", port]},
                                  "reference": "reference", "count": 8})
    assert set(markers) == {"peer", "reference"}
    for marker in markers.values():  # One host here, so the peer's reading lies inside its exchange.
        assert marker["controller_sent_s"] <= marker["node_s"] <= marker["controller_received_s"]
        assert marker["controller_received_s"] > marker["controller_sent_s"]


def test_helpers_run_outside_the_request_lock(nested, monkeypatch):
    import threading
    _, make = nested
    owner = make()
    started, release = threading.Event(), threading.Event()
    monkeypatch.setitem(Supervisor.helpers, "input_cache", lambda self, request: started.set() or release.wait(5) or {})
    worker = threading.Thread(target=owner.dispatch, args=({"operation": "input_cache", "phase": "check", "want": {}},))
    worker.start()
    assert started.wait(5)
    began = time.monotonic()
    assert "lease_remaining_s" in owner.dispatch({"operation": "heartbeat"})  # Not blocked by the slow helper.
    assert time.monotonic() - began < 1
    release.set()
    worker.join(5)


def test_container_state_rejects_unowned_container(nested):
    _, make = nested
    owner = make()
    with pytest.raises(ValueError, match="not owned"):
        owner.dispatch({"operation": "container_state", "container": "unrelated"})


def test_stopped_owner_rejects_helpers(nested):
    _, make = nested
    owner = make()
    owner.stopped.set()
    with pytest.raises(RuntimeError, match="expired or stopped"):
        owner.dispatch({"operation": "clock_listen", "address": "127.0.0.1"})


# -- the work root is trusted only if no other user can change it ----------------

@pytest.mark.parametrize("problem", ["world-writable", "group-writable", "symlink", "foreign", "open-parent", None, "sticky-parent"])
def test_private_directory_refuses_anything_another_user_could_change(tmp_path, monkeypatch, problem):
    parent = tmp_path / "parent"
    parent.mkdir(mode=0o755)
    path = parent / "work"
    if problem == "world-writable":
        path.mkdir(mode=0o700); path.chmod(0o777)
    elif problem == "group-writable":
        path.mkdir(mode=0o700); path.chmod(0o770)
    elif problem == "symlink":
        (tmp_path / "elsewhere").mkdir(mode=0o700)
        path.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    elif problem == "foreign":
        path.mkdir(mode=0o700)
        real_lstat = os.lstat
        def lstat(target, *args, **kwargs):  # Someone else made it.
            info = real_lstat(target, *args, **kwargs)
            if Path(target) != path:
                return info
            fields = list(info)
            fields[4] = info.st_uid + 1
            return os.stat_result(fields)
        monkeypatch.setattr(os, "lstat", lstat)
    elif problem == "open-parent":
        parent.chmod(0o777)  # Anyone could rename our directory away and plant their own.
    elif problem == "sticky-parent":
        parent.chmod(0o1777)  # Like /tmp: others can create, but not touch our entry.
    if problem in (None, "sticky-parent"):
        assert private_directory(path) == path
        assert path.stat().st_mode & 0o777 == 0o700, "created private"
    else:
        with pytest.raises(PermissionError, match=str(parent) if problem == "open-parent" else "owned by uid"):
            private_directory(path)
    parent.chmod(0o755)


def test_work_root_is_prepared_per_user_from_stdin_before_anything_is_staged(tmp_path):
    """The controller runs the supervisor source from stdin: nothing is written before the check."""
    source = Path(__import__("ovperf.multinode._coordination_node", fromlist=["x"]).__file__).read_text()
    def prepare(template):
        return subprocess.run([sys.executable, "-", "prepare", template], input=source,
                              capture_output=True, text=True, timeout=10)
    result = prepare(str(tmp_path / "ovperf-{uid}"))
    assert result.returncode == 0, result.stderr
    work_root = Path(json.loads(result.stdout)["work_root"])
    assert work_root == tmp_path / f"ovperf-{os.getuid()}"
    assert work_root.stat().st_mode & 0o777 == 0o700 and list(work_root.iterdir()) == []
    work_root.chmod(0o777)  # As if another user had pre-created it for us.
    result = prepare(str(tmp_path / "ovperf-{uid}"))
    assert result.returncode != 0 and "writable by no one else" in result.stderr
    work_root.chmod(0o700)


def test_a_planted_watcher_is_never_executed(nested, monkeypatch):
    work_root, make = nested
    owner = make()
    key = "a" * 64
    launcher = work_root / "watcher" / key / "launcher"
    launcher.parent.mkdir(parents=True)
    launcher.write_bytes(b"#!/bin/sh\necho planted\n")
    assert owner.dispatch({"operation": "watcher", "key": key})["sha256"]  # Our own build is used.
    launcher.chmod(0o777)
    with pytest.raises(PermissionError):
        owner.dispatch({"operation": "watcher", "key": key})
    launcher.unlink()
    launcher.symlink_to("/bin/true")
    with pytest.raises(PermissionError):
        owner.dispatch({"operation": "watcher", "key": key})
    launcher.unlink()
    (work_root / "watcher").chmod(0o777)  # Anyone could have swapped the build in.
    with pytest.raises(PermissionError):
        owner.dispatch({"operation": "watcher", "key": key})
    (work_root / "watcher").chmod(0o700)


def test_shared_input_cache_is_refused(nested):
    work_root, make = nested
    owner = make()
    (work_root / "input-cache").mkdir()
    (work_root / "input-cache").chmod(0o777)
    with pytest.raises(PermissionError):
        owner.dispatch({"operation": "input_cache", "phase": "check", "want": {}})
    (work_root / "input-cache").chmod(0o700)


def test_shared_lease_directory_is_refused(tmp_path):
    leases = tmp_path / "leases"
    leases.mkdir()
    leases.chmod(0o777)  # Another user could forge or hold our leases.
    with pytest.raises(PermissionError):
        ResourceLeases(leases, ["host:isolated"]).acquire()


# -- quiesce never holds the request lock while it waits -------------------------

def test_owned_containers_stop_in_one_call_and_foreign_ones_are_kept(supervisor, monkeypatch):
    names = [f"ovperf-{supervisor.run_id}-{n}" for n in ("a", "b", "c", "foreign")]
    supervisor.containers.update(names)
    calls = []
    def command(argv, **kwargs):
        calls.append(argv)
        owner = "another-run" if argv[-1].endswith("foreign") else supervisor.run_id
        return subprocess.CompletedProcess(argv, 0, json.dumps({OWNER_LABEL: owner}), "")
    monkeypatch.setattr(subprocess, "run", command)
    supervisor._containers(remove=False)
    stops = [argv for argv in calls if argv[1] == "stop"]
    # A host with many containers waits one grace period, not one per container.
    assert stops == [["docker", "stop", "--time", str(CONTAINER_STOP_GRACE_S), *names[:3]]]
    assert supervisor.cleanup_errors == [f"{names[3]}: ownership label mismatch; refusing cleanup"]
    supervisor.containers.clear()


def test_heartbeats_answer_while_quiesce_waits_on_slow_containers(supervisor, monkeypatch):
    import threading
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(supervisor, "_containers", lambda remove: entered.set() or release.wait(10))
    worker = threading.Thread(target=supervisor.dispatch, args=({"operation": "quiesce"},))
    worker.start()
    assert entered.wait(5)
    started = time.monotonic()
    assert supervisor.dispatch({"operation": "heartbeat"})["lease_remaining_s"] == supervisor.lease_s
    assert supervisor.dispatch({"operation": "status"})["quiesced"] is False
    assert time.monotonic() - started < 1, "the request lock was held through the stop"
    with pytest.raises(RuntimeError, match="after quiescing"):
        supervisor.dispatch({"operation": "start", "name": "late", "argv": ["true"]})
    supervisor.lease_deadline = time.monotonic() + 1  # The controller stopped renewing while it waited.
    release.set()
    worker.join(5)
    assert supervisor.quiesced and supervisor.lease_deadline - time.monotonic() > supervisor.lease_s - 1


def test_the_node_states_how_long_quiesce_and_cleanup_can_take(supervisor):
    state = supervisor.dispatch({"operation": "status"})
    supervisor.containers.update({"a", "b"})
    grown = supervisor.dispatch({"operation": "status"})
    supervisor.containers.clear()
    assert 0 < state["quiesce_bound_s"] < grown["quiesce_bound_s"] < grown["cleanup_bound_s"]


# -- a dead supervisor's leases recover once nothing of its run remains ----------

def crash(owner):
    """The supervisor dies (SIGKILL, OOM): its lock is gone, its lease still says leased."""
    for stream in owner.leases.files:
        stream.close()
    owner.leases.files.clear()


def test_a_dead_owners_lease_recovers_once_its_process_is_gone(nested):
    _, make = nested
    shared = f"host:{uuid.uuid4().hex}"
    first = make()
    first.leases.resources = [shared]
    first.leases.acquire()
    first.dispatch({"operation": "start", "name": "left", "argv": [sys.executable, "-c", "import time; time.sleep(60)"]})
    first._write_state()
    crash(first)
    second_root = first.root.parent.parent / uuid.uuid4().hex / "node"
    second = Supervisor(second_root, second_root.parent.name, [shared], lease_s=20, run_s=30)
    second_root.parent.mkdir(parents=True)
    with pytest.raises(LeaseConflict, match=rf"process left \(PID {first.processes['left'].pid}\) of run {first.run_id}"):
        second.start()
    first.processes["left"].kill()
    first.processes["left"].wait()
    second.start()  # Nothing of the first run is left: the lease is taken over.
    try:
        lease = json.loads(next(p for p in second.leases.directory.iterdir()
                                if p.name == __import__("hashlib").sha256(shared.encode()).hexdigest()).read_text())
        assert lease["run_id"] == second.run_id and lease["recovered_from"]["run_id"] == first.run_id
    finally:
        second.cleanup()


@pytest.mark.parametrize("left", ["container", "ledger"])
def test_a_dead_owners_lease_stays_blocked_while_its_run_may_remain(nested, monkeypatch, left):
    _, make = nested
    first = make()
    if left == "ledger":
        (first.root / "state.json").unlink()
    real_run = subprocess.run
    def run(argv, **kwargs):
        if argv[:2] == ["docker", "ps"]:
            return subprocess.CompletedProcess(argv, 0, "abc123\n" if left == "container" else "", "")
        return real_run(argv, **kwargs)
    monkeypatch.setattr(subprocess, "run", run)
    assert first._remains({"run_id": first.run_id, "root": str(first.root)})
    assert first._remains({"run_id": "../etc"}) == ["an unidentified previous owner (inspect the lease file)"]


def test_clock_tracking_samples_until_stopped(nested):
    _, make = nested
    peer, reference = make("peer"), make("reference")
    port = peer.dispatch({"operation": "clock_listen", "address": "127.0.0.1"})["port"]
    start = reference.dispatch({"operation": "clock_track", "phase": "start", "peers": {"peer": ["127.0.0.1", port]},
                                "reference": "reference", "count": 4, "period_s": 1})
    assert set(start["first"]) == {"peer", "reference"}
    time.sleep(2.3)
    samples = reference.dispatch({"operation": "clock_track", "phase": "stop"})["samples"]
    assert len(samples) >= 3 and all(sample["peer"] for sample in samples)  # first, periodic, final
    assert json.loads((reference.root / "artifacts/clock-track.json").read_text())["samples"] == samples


def test_clock_tracking_rejects_invalid_period_after_stop(nested):
    _, make = nested
    peer, reference = make("peer"), make("reference")
    port = peer.dispatch({"operation": "clock_listen", "address": "127.0.0.1"})["port"]
    start = reference.dispatch({"operation": "clock_track", "phase": "start", "peers": {"peer": ["127.0.0.1", port]},
                                "reference": "reference", "count": 4, "period_s": 1})
    assert set(start["first"]) == {"peer", "reference"}
    time.sleep(2.3)
    samples = reference.dispatch({"operation": "clock_track", "phase": "stop"})["samples"]
    with pytest.raises(ValueError, match=r"^period_s must be 1\.\.600 seconds$"):
        reference.dispatch({"operation": "clock_track", "phase": "start", "peers": {}, "reference": "reference", "period_s": 0})


def test_clock_tracking_keeps_sampling_through_a_failed_exchange(nested, monkeypatch):
    _, make = nested
    reference = make("reference")
    calls = {"n": 0}
    original = Supervisor._clock_exchange
    def flaky(self, exchange):
        calls["n"] += 1
        if calls["n"] == 2:  # The first periodic exchange is lost.
            raise OSError("network unreachable")
        return original(self, exchange)
    monkeypatch.setattr(Supervisor, "_clock_exchange", flaky)
    reference.dispatch({"operation": "clock_track", "phase": "start", "peers": {}, "reference": "reference", "period_s": 1})
    time.sleep(2.3)
    stopped = reference.dispatch({"operation": "clock_track", "phase": "stop"})
    assert stopped["errors"] == ["network unreachable"] and len(stopped["samples"]) >= 3


def test_clock_tracking_records_a_peer_that_stops_answering(nested, monkeypatch):
    _, make = nested
    reference = make("reference")
    calls = {"n": 0}
    def silent_later(self, exchange):
        calls["n"] += 1
        marker = {"controller_sent_s": 1.0, "node_s": 2.0, "controller_received_s": 1.001}
        return {"peer": marker if calls["n"] == 1 else None, "reference": marker}
    monkeypatch.setattr(Supervisor, "_clock_exchange", silent_later)
    reference.dispatch({"operation": "clock_track", "phase": "start", "peers": {}, "reference": "reference", "period_s": 600})
    stopped = reference.dispatch({"operation": "clock_track", "phase": "stop"})
    assert stopped["errors"] == ["peer: no answer to clock exchange 2"]


def test_clock_tracking_discards_a_periodic_exchange_finishing_after_stop(nested, monkeypatch):
    _, make = nested
    reference = make("reference")
    original = Supervisor._clock_exchange
    calls = {"n": 0}
    def slow_periodic(self, exchange):
        calls["n"] += 1
        markers = original(self, exchange)
        if calls["n"] == 2:  # The first periodic exchange is still in flight when stop arrives.
            time.sleep(1.5)
            markers["late"] = True
        return markers
    monkeypatch.setattr(Supervisor, "_clock_exchange", slow_periodic)
    reference.dispatch({"operation": "clock_track", "phase": "start", "peers": {}, "reference": "reference", "period_s": 1})
    time.sleep(1.3)
    stopped = reference.dispatch({"operation": "clock_track", "phase": "stop"})
    assert len(stopped["samples"]) == 2 and not any(s.get("late") for s in stopped["samples"])
    assert reference.dispatch({"operation": "clock_track", "phase": "stop"}) == stopped  # A repeated stop takes nothing new.


def test_clock_tracking_stop_waits_for_a_start_still_in_progress(nested, monkeypatch):
    import threading
    _, make = nested
    reference = make("reference")
    original = Supervisor._clock_exchange
    order = []
    def slow_first(self, exchange):
        first = not order
        order.append("first" if first else "final")
        if first:
            time.sleep(1)
        return original(self, exchange)
    monkeypatch.setattr(Supervisor, "_clock_exchange", slow_first)
    started = {}
    worker = threading.Thread(target=lambda: started.update(reference.dispatch(
        {"operation": "clock_track", "phase": "start", "peers": {}, "reference": "reference", "period_s": 1})))
    worker.start()
    time.sleep(.3)
    stopped = reference.dispatch({"operation": "clock_track", "phase": "stop"})
    worker.join(5)
    assert started["first"] == stopped["samples"][0] and len(stopped["samples"]) == 2
    assert order == ["first", "final"] and reference.clock_track["thread"] is None  # No sampling thread was left running.


def test_clock_tracking_recovers_from_a_failed_first_or_last_exchange(nested, monkeypatch):
    _, make = nested
    reference = make("reference")
    original = Supervisor._clock_exchange
    failing = {"on": True}
    def flaky(self, exchange):
        if failing["on"]:
            raise OSError("network unreachable")
        return original(self, exchange)
    monkeypatch.setattr(Supervisor, "_clock_exchange", flaky)
    start = {"operation": "clock_track", "phase": "start", "peers": {}, "reference": "reference", "period_s": 600}
    with pytest.raises(OSError):
        reference.dispatch(start)
    failing["on"] = False
    reference.dispatch(start)  # A failed start left nothing running.
    failing["on"] = True
    stopped = reference.dispatch({"operation": "clock_track", "phase": "stop"})
    assert stopped["errors"] == ["network unreachable"] and len(stopped["samples"]) == 1
    assert stopped["final"] is False  # The end edge is the last sample taken, not a fresh one.


def test_a_silent_peer_at_the_end_edge_and_concurrent_stops_take_one_final_sample(nested, monkeypatch):
    import threading as _threading
    _, make = nested
    reference = make("reference")
    calls = []
    def exchange(self, request):
        calls.append(1)
        time.sleep(.05)
        # The peer answers the start edge but not the end edge.
        return {"reference": {"controller_sent_s": 1.0, "node_s": 1.0, "controller_received_s": 1.0},
                "peer": None if len(calls) > 1 else {"controller_sent_s": 1.0, "node_s": 2.0, "controller_received_s": 1.0}}
    monkeypatch.setattr(Supervisor, "_clock_exchange", exchange)
    reference.dispatch({"operation": "clock_track", "phase": "start", "peers": {}, "reference": "reference", "period_s": 600})
    replies = []
    stops = [_threading.Thread(target=lambda: replies.append(reference.dispatch({"operation": "clock_track", "phase": "stop"})))
             for _ in range(2)]
    for thread in stops:
        thread.start()
    for thread in stops:
        thread.join(10)
    assert len(calls) == 2 and len(replies) == 2  # The start edge and one end edge, whoever stopped first.
    assert all(reply["final"] is False and len(reply["samples"]) == 2 for reply in replies)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux supervisor contract")
@pytest.mark.parametrize("planted", ["file", "folder"])
def test_a_sampler_never_writes_through_a_link_planted_in_the_attempt_folder(tmp_path, monkeypatch, planted):
    """A container sharing the attempt folder (a Docker workspace) plants a link where a sampler writes."""
    from ovperf.multinode import _coordination_node as node
    work_root = tmp_path / "work"
    (work_root / "run" / "a" / "export").mkdir(parents=True)
    monkeypatch.setattr(node, "__file__", str(work_root / "run-a.py"))  # The staged script sits in the work root.
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "tcp.jsonl").write_text("keep")
    if planted == "file":
        (work_root / "run/a/export/tcp").mkdir()
        (work_root / "run/a/export/tcp/tcp.jsonl").symlink_to(victim / "tcp.jsonl")
    else:
        (work_root / "run/a/export/tcp").symlink_to(victim, target_is_directory=True)
    with pytest.raises(OSError):
        node.open_output(work_root / "run/a/export/tcp/tcp.jsonl")
    assert (victim / "tcp.jsonl").read_text() == "keep" and sorted(p.name for p in victim.iterdir()) == ["tcp.jsonl"]
    # A real folder works, and a path outside the work root is opened as given.
    (work_root / "run/a/export/net").mkdir()
    with node.open_output(work_root / "run/a/export/net/network.jsonl") as out:
        out.write("ok\n")
    assert (work_root / "run/a/export/net/network.jsonl").read_text() == "ok\n"
    with node.open_output(tmp_path / "elsewhere.jsonl") as out:
        out.write("ok\n")
    # A FIFO in its place is refused at once instead of blocking the sampler; an existing file is truncated.
    os.mkfifo(work_root / "run/a/export/net/fifo.jsonl")
    with pytest.raises(OSError):
        node.open_output(work_root / "run/a/export/net/fifo.jsonl")
    with node.open_output(work_root / "run/a/export/net/network.jsonl") as out:
        out.write("x")
    assert (work_root / "run/a/export/net/network.jsonl").read_text() == "x"
