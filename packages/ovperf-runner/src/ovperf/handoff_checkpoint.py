# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cross-process admission fence for service-owned remote coordinators."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

STATE_DIR_MODE = 0o700


def ensure_owner_only_dir(path: Path) -> None:
    """Create ``path`` if needed and enforce 0700, VALIDATING the final mode.

    ``mkdir(mode=…)`` only applies to a freshly created directory, so a
    pre-created / PersistentVolume-mounted 0755 root would stay permissive; a
    chmod fixes it. If chmod cannot achieve owner-only (some mounts / user
    setups reject it), this raises ``OSError`` rather than silently leaving the
    state dir group/world-accessible — the caller refuses to enable persistence
    there instead of storing run metadata (and, later, keys) in a permissive dir.
    """
    missing = []
    ancestor = path
    while not ancestor.exists():
        missing.append(ancestor)
        ancestor = ancestor.parent
    for directory in reversed(missing):
        directory.mkdir(exist_ok=True, mode=STATE_DIR_MODE)
        # fsync(file) and fsync(leaf directory) do not persist a newly created
        # ancestor's link. Every new directory entry belongs to its parent.
        for entry in (directory, directory.parent):
            fd = os.open(entry, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    try:
        os.chmod(path, STATE_DIR_MODE)
    except OSError:
        pass  # validated below; a failed chmod that already yields 0700 is fine
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise OSError(
            f"state dir {path} is not owner-only (mode {mode:04o}); refusing to "
            "store service state there. chmod it to 0700 or point "
            "OVPERF_SERVICE_STATE_DIR at a directory the service user can secure."
        )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_bytes(path, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def atomic_write_artifact_json(path: Path, payload: dict[str, Any]) -> None:
    """Durable artifact update without changing its shared directory/file mode."""
    _atomic_write_bytes(path, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode(), private=False)


def _atomic_write_bytes(path: Path, payload: bytes, *, private=True) -> None:
    if private:
        ensure_owner_only_dir(path.parent)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    mode = None
    if not private:
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise OSError("artifact destination is not a regular file")
            mode = stat.S_IMODE(info.st_mode)
        except FileNotFoundError:
            mode = stat.S_IMODE(path.parent.stat().st_mode) & 0o666
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            if mode is not None:
                os.fchmod(stream.fileno(), mode)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def check_lock_identity(fd, path, expected=None):
    info = os.fstat(fd)
    current = Path(path).lstat()
    identity = {"device": info.st_dev, "inode": info.st_ino}
    if expected is not None and "mode" in expected:
        identity.update(mode=stat.S_IMODE(info.st_mode), uid=info.st_uid, gid=info.st_gid)
    if (not stat.S_ISREG(info.st_mode) or not stat.S_ISREG(current.st_mode)
            or (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino)
            or (expected is not None and identity != expected)):
        raise OSError("Permanent lock identity changed.")
    if expected is not None and (info.st_uid != os.geteuid() or info.st_nlink != 1):
        raise OSError("Settlement lock permissions or ownership changed.")
    return identity


@contextmanager
def admission_lock(root, *, exclusive=False, timeout=0, existing=False, expected_identity=None):
    import fcntl
    path = Path(root) / "admission.lock"
    fd = os.open(path, (0 if existing else os.O_CREAT) | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        identity = check_lock_identity(fd, path, expected_identity)
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, (fcntl.LOCK_EX | fcntl.LOCK_NB) if exclusive else fcntl.LOCK_SH)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
        check_lock_identity(fd, path, identity)
        yield fd
        check_lock_identity(fd, path, identity)
    finally:
        os.close(fd)


RUN_ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}"


class HandoffOwnershipLost(OSError):
    """A stale coordinator must retain claims and stop making remote mutations."""


# A BaseException on purpose: generic `except Exception` handlers must not catch
# it, so a committed transfer unwinds and keeps its staged state.
class HandoffCommitted(BaseException):  # NOSONAR(S5709)
    """Cooperative transfer: unwind without cancelling the remote workload."""


def failure_category(error):
    """Fixed labels only; exception messages, paths and custom class names are private."""
    seen = {id(error)}
    for _ in range(16):
        cause = error.__cause__ if error.__cause__ is not None else error.__context__
        if cause is None or id(cause) in seen:
            break
        error = cause
        seen.add(id(error))
    if isinstance(error, PermissionError):
        return "permission_denied"
    if isinstance(error, FileNotFoundError):
        return "missing_file"
    if isinstance(error, (TimeoutError, subprocess.TimeoutExpired)):
        return "timeout"
    if isinstance(error, HandoffOwnershipLost):
        return "ownership_unverified"
    if isinstance(error, (ValueError, KeyError, TypeError)):
        return "invalid_state"
    if isinstance(error, OSError):
        return "io_error"
    return "internal_error"


def report_recovery_stage(stage):
    """Call with a fixed stage label before work that could block or terminate."""
    print(f"Handoff recovery stage={stage}", file=sys.stderr, flush=True)


def read_control(path):
    try:
        value = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise OSError("unreadable handoff admission state record") from exc
    if (not isinstance(value, dict) or type(value.get("schema_version")) is not int or value["schema_version"] != 1
            or not isinstance(value.get("operation_id"), str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}", value["operation_id"])
            or type(value.get("generation")) is not int or value["generation"] < 1
            or type(value.get("revision")) is not int or value["revision"] < 1
            or not isinstance(value.get("phase"), str)
            or value["phase"] not in {"preparing", "committed", "recovering", "aborted"}):
        raise OSError("invalid handoff admission state record")
    if value["phase"] == "recovering" and (
            type(value.get("source_generation")) is not int or not 0 < value["source_generation"] < value["generation"]
            or not isinstance(value.get("cohort"), list)
            or any(not isinstance(run, str) or not re.fullmatch(RUN_ID_PATTERN, run)
                   for run in value["cohort"])
            or len(value["cohort"]) != len(set(value["cohort"]))):
        raise OSError("invalid handoff recovery cohort")
    return value


class HandoffGate:
    """One filesystem barrier shared by the service and its run coordinators.

    Children hold shared locks while admitting/mutating local orchestration.
    The service takes the exclusive lock to install the fence. Existing detached
    remote processes continue; unsafe setup/collection prevents that transition.
    """

    def __init__(self, root: Path, *, generation: int):
        if type(generation) is not int or generation < 1:
            raise ValueError("invalid handoff generation")
        self.root = Path(root)
        self.generation = generation
        if not os.path.lexists(self.root / "settlement-intent.json"):
            ensure_owner_only_dir(self.root)
        self.control_path = self.root / "handoff-control.json"
        self._local = threading.local()

    def _check_owner(self):
        if os.path.lexists(self.root / "settlement-intent.json"):
            raise HandoffOwnershipLost("operator settlement permanently closed admission")
        try:
            owner = json.loads((self.root / "writer.json").read_text())
        except (OSError, ValueError) as exc:
            raise HandoffOwnershipLost("handoff owner is unreadable") from exc
        if not isinstance(owner, dict) or type(owner.get("generation")) is not int or owner["generation"] != self.generation:
            raise HandoffOwnershipLost("handoff owner generation changed")

    @contextmanager
    def _locked(self, *, exclusive=False, timeout=0):
        self._check_owner()
        with admission_lock(self.root, exclusive=exclusive, timeout=timeout):
            self._check_owner()
            yield

    def request(self):
        try:
            return read_control(self.control_path)
        except OSError as exc:
            raise HandoffOwnershipLost("handoff admission authority is unreadable") from exc

    def _enter_activity(self):
        while True:
            held = self._locked()
            held.__enter__()
            try:
                request = self.request()
                if request is None or request["phase"] == "aborted":
                    return held
                if request["phase"] == "committed":
                    raise HandoffCommitted()
                if request["generation"] != self.generation:
                    raise HandoffOwnershipLost("handoff belongs to another generation")
            except BaseException:
                held.__exit__(None, None, None)
                raise
            held.__exit__(None, None, None)
            time.sleep(0.05)

    @contextmanager
    def activity(self):
        """Keep a new attempt or noncheckpointable step on the source's side."""
        previous = getattr(self._local, "held", None)
        if previous is not None and previous[0] is not None:
            yield
            return
        held = [self._enter_activity()]
        self._local.held = held
        try:
            yield
        finally:
            if held[0] is not None:
                held[0].__exit__(None, None, None)
            self._local.held = previous

    @contextmanager
    def remote_wait(self):
        """An already-launched detached command survives a coordinator pause."""
        held = getattr(self._local, "held", None)
        if held is None or held[0] is None:
            raise RuntimeError("remote wait requires an admitted worker step")
        held[0].__exit__(None, None, None)
        held[0] = None
        try:
            yield
        except (HandoffCommitted, HandoffOwnershipLost):
            # A failed recovering coordinator must unwind and relinquish its
            # slot. Reacquiring here would wait forever behind its own fence.
            raise
        except BaseException:
            held[0] = self._enter_activity()
            raise
        else:
            # Collection and its local result mutations cannot cross the fence.
            held[0] = self._enter_activity()

    def pause(self, *, operation_id, revision):
        with self._locked(exclusive=True):
            self._write_pause(operation_id=operation_id, revision=revision)

    def _write_pause(self, *, operation_id, revision):
        """Install while the caller holds the exclusive admission barrier."""
        previous = self.request()
        record = {"schema_version": 1, "operation_id": operation_id, "generation": self.generation,
                  "revision": revision, "phase": "preparing"}
        if previous is not None and previous["phase"] != "aborted":
            if previous == record:
                return
            raise ValueError("another handoff owns admission")
        if (not isinstance(operation_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}", operation_id)
                or type(revision) is not int or revision < 1):
            raise ValueError("invalid handoff identity/revision")
        _atomic_write_json(self.control_path, record)

    def _transition(self, operation_id, phase):
        with self._locked(exclusive=True, timeout=1):
            self._write_transition(operation_id, phase)

    def _write_transition(self, operation_id, phase):
        record = self.request()
        if (record is None or record["operation_id"] != operation_id or record["generation"] != self.generation
                or record["phase"] not in {"preparing", phase}):
            raise ValueError("handoff admission transition conflicts")
        # Rewrite a repeated transition too: its previous directory fsync may
        # have failed after the visible rename. A read is not durability proof.
        _atomic_write_json(self.control_path, {**record, "phase": phase})

    def resume(self, *, operation_id):
        self._transition(operation_id, "aborted")

    def commit(self, *, operation_id):
        self._transition(operation_id, "committed")

    def acknowledge(self, run_id, evidence, *, expected=None):
        if not isinstance(run_id, str) or not re.fullmatch(RUN_ID_PATTERN, run_id):
            raise ValueError("invalid handoff run identity")
        with self._locked():
            record = self.request()
            if record is None or record["phase"] != "preparing" or record["generation"] != self.generation:
                raise ValueError("no matching handoff to acknowledge")
            if expected is not None and any(record[k] != expected[k] for k in ("operation_id", "generation", "revision")):
                raise HandoffOwnershipLost("handoff changed while checkpointing")
            ack = {"schema_version": 1, "kind": "remote", "operation_id": record["operation_id"],
                   "generation": self.generation, "revision": record["revision"], "pid": os.getpid(), "evidence": evidence}
            ensure_owner_only_dir(self.root / "runs")
            _atomic_write_json(self.root / "runs" / run_id / "handoff-checkpoint.json", ack)
            return ack

    def begin_recovery(self, *, operation_id, revision, source_generation, cohort, reopen_pending=False):
        with self._locked(exclusive=True, timeout=1):
            self._write_begin_recovery(operation_id=operation_id, revision=revision, source_generation=source_generation,
                                       cohort=cohort, reopen_pending=reopen_pending)

    def _write_begin_recovery(self, *, operation_id, revision, source_generation, cohort, reopen_pending=False):
        cohort = list(cohort)
        if (any(not isinstance(run, str) or not re.fullmatch(RUN_ID_PATTERN, run) for run in cohort)
                or len(cohort) != len(set(cohort))):
            raise ValueError("invalid recovery cohort")
        previous = self.request()
        if (previous is None or previous["operation_id"] != operation_id or previous["revision"] != revision
                or source_generation >= self.generation or previous["generation"] > self.generation
                or previous.get("source_generation", previous["generation"]) != source_generation
                or previous["phase"] not in ({"preparing", "committed", "recovering", "aborted"}
                                             if reopen_pending else {"preparing", "committed", "recovering"})):
            raise ValueError("original handoff admission record cannot be recovered")
        if previous["phase"] in {"recovering", "aborted"} and previous.get("cohort") != list(cohort):
            raise ValueError("recovery cohort changed")
        record = {**previous, "phase": "recovering", "generation": self.generation,
                  "source_generation": source_generation, "cohort": list(cohort)}
        _atomic_write_json(self.control_path, record)

    def _require_recovery(self, run_id, operation_id):
        record = self.request()
        if (record is None or record["phase"] != "recovering" or record["generation"] != self.generation
                or record["operation_id"] != operation_id or run_id not in record["cohort"]):
            raise ValueError("run is not a member of this recovery cohort")
        return record

    @contextmanager
    def recovery_activity(self, run_id, *, operation_id):
        previous = getattr(self._local, "held", None)
        held = [self._locked()]
        held[0].__enter__()
        self._local.held = held
        try:
            self._require_recovery(run_id, operation_id)
            yield
        finally:
            if held[0] is not None:
                held[0].__exit__(None, None, None)
            self._local.held = previous

    def acknowledge_recovery(self, run_id, *, operation_id):
        with self._locked():
            record = self._require_recovery(run_id, operation_id)
            _atomic_write_json(self.root / "runs" / run_id / "handoff-recovered.json",
                {"schema_version": 1, "operation_id": operation_id, "generation": self.generation,
                 "revision": record["revision"], "pid": os.getpid()})

    def recovered(self, run_id):
        record = self.request()
        try:
            ack = json.loads((self.root / "runs" / run_id / "handoff-recovered.json").read_text())
        except (OSError, ValueError):
            return None
        if (record is None or not isinstance(ack, dict) or ack.get("schema_version") != 1
                or type(ack.get("pid")) is not int or ack["pid"] < 1
                or any(ack.get(field) != record[field] for field in ("operation_id", "generation", "revision"))):
            return None
        return ack

    def open_recovery(self, *, operation_id, processes=None):
        with self._locked(exclusive=True, timeout=1):
            self._write_open_recovery(operation_id=operation_id, processes=processes)

    def _write_open_recovery(self, *, operation_id, processes=None):
        """Caller retains the exclusive barrier until this write is durable."""
        record = self.request()
        if (record is None or record["phase"] not in {"recovering", "aborted"} or record["operation_id"] != operation_id
                or record["generation"] != self.generation or "cohort" not in record
                or any(self.recovered(run) is None for run in record["cohort"])
                or (processes is not None and (set(processes) != set(record["cohort"])
                    or any(process.poll() is not None or self.recovered(run)["pid"] != process.pid
                           for run, process in processes.items())))):
            raise ValueError("handoff recovery is incomplete")
        _atomic_write_json(self.control_path, {**record, "phase": "aborted"})

