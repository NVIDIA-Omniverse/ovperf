# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
import traceback

import pytest

from ovperf.multinode.coordination import (
    Cancelled, DeadlineExceeded, Host, LocalTransport, RunSession, RuntimeFailure,
)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux supervisor contract")


class HookSignal(BaseException):
    pass


@pytest.fixture
def hooked_session(tmp_path, monkeypatch):
    def make(before=None, collection=None):
        class Session(RunSession):
            def before_quiesce(self):
                events.append("before")
                if before is not None:
                    raise before

            def collect(self):
                events.append("collect")
                super().collect()
                if collection is not None:
                    raise collection

        events = []
        transport = LocalTransport()
        monkeypatch.setattr(transport, "close", lambda: events.append("close"), raising=False)
        session = Session((Host("local", transport),), tmp_path / "run")
        return session, events
    return make


@pytest.mark.parametrize("entry", ["workload", "startup"])
@pytest.mark.parametrize("primary_type", [None, RuntimeFailure, DeadlineExceeded, Cancelled,
                                         KeyboardInterrupt, SystemExit, GeneratorExit, HookSignal])
@pytest.mark.parametrize("hooks", ["before", "collect", "both"])
def test_fatal_hook_priority_and_cleanup(hooked_session, monkeypatch, entry, primary_type, hooks):
    primary = primary_type("primary") if primary_type else None
    before = GeneratorExit("capture") if hooks != "collect" else None
    collection = HookSignal("collection") if hooks != "before" else None
    session, events = hooked_session(before, collection)
    if entry == "startup" and primary is not None:
        agent = session.agents["local"]
        start = agent.start
        def fail_start(claims):
            start(claims)
            raise primary
        monkeypatch.setattr(agent, "start", fail_start)
    expected = before or collection
    if isinstance(primary, Cancelled) or (primary is not None and not isinstance(primary, Exception)):
        expected = primary
    with pytest.raises(BaseException) as caught:
        with session:
            if primary is not None:
                raise primary
    assert caught.value is expected
    frames = traceback.extract_tb(caught.value.__traceback__)
    origin = "before_quiesce" if expected is before else "collect"
    if expected is primary:
        origin = "fail_start" if entry == "startup" else "test_fatal_hook_priority_and_cleanup"
    assert any(frame.name == origin for frame in frames)
    if primary is not None and expected is not primary:
        assert caught.value.__cause__ is primary
    phases = ([entry] if primary else []) + (["capture_export"] if before else []) + (["collection"] if collection else [])
    assert [error["phase"] for error in session.result.errors] == phases
    assert session.result.execution == "failed" and session.result.cleanup == "confirmed"
    assert not session._heartbeat_thread.is_alive()
    assert events == ["before", "collect", "close"]
    saved = (session.output / "attempt.json").read_bytes()
    assert json.loads(saved)["errors"] == session.result.errors
    assert session.close() is session.result
    assert events == ["before", "collect", "close"]
    assert (session.output / "attempt.json").read_bytes() == saved


@pytest.mark.parametrize("failure_type", [KeyboardInterrupt, SystemExit, GeneratorExit, HookSignal, RuntimeError, Cancelled])
@pytest.mark.parametrize("hooks", ["before", "collect", "both"])
def test_direct_close_delivers_fatal_hook_only_once(hooked_session, failure_type, hooks):
    failure = failure_type("capture")
    before = failure if hooks != "collect" else None
    collection = failure_type("collection") if hooks != "before" else None
    session, events = hooked_session(before, collection)
    session.output.mkdir()
    session.result.execution = "running"
    if isinstance(failure, Exception):
        assert session.close() is session.result
    else:
        with pytest.raises(BaseException) as caught:
            session.close()
        assert caught.value is (before or collection)
        origin = "before_quiesce" if before else "collect"
        assert any(frame.name == origin for frame in traceback.extract_tb(caught.value.__traceback__))
    assert session.result.execution == "failed" and session.result.retry_safe
    assert json.loads((session.output / "attempt.json").read_text())["errors"] == session.result.errors
    assert session.close() is session.result
    assert events == ["before", "collect", "close"]


@pytest.mark.parametrize("primary_type", [None, RuntimeFailure, Cancelled, KeyboardInterrupt])
@pytest.mark.parametrize("fatal_hook", [False, True])
def test_save_failure_preserves_selected_signal(hooked_session, monkeypatch, caplog, primary_type, fatal_hook):
    primary = primary_type("primary") if primary_type else None
    hook = SystemExit("capture") if fatal_hook else None
    session, events = hooked_session(hook)
    session.__enter__()
    (session.output / "attempt.json").unlink()
    saves = []
    failure = OSError("result disk full")
    def fail_save():
        saves.append(True)
        raise failure
    monkeypatch.setattr(session, "save", fail_save)
    selected = primary if isinstance(primary, Cancelled) or isinstance(primary, KeyboardInterrupt) else hook
    with pytest.raises(BaseException) as caught:
        session.__exit__(type(primary), primary, primary.__traceback__ if primary else None)
    assert caught.value is (selected or failure)
    if selected is not None:
        assert session.result.errors[-1] == {"phase": "persistence", "category": "execution_failed",
                                            "type": "OSError", "message": "result disk full"}
        assert "result disk full" in caplog.text
    assert not (session.output / "attempt.json").exists()
    assert session.result.cleanup == "confirmed" and not session._heartbeat_thread.is_alive()
    assert session.close() is session.result
    assert saves == [True] and events == ["before", "collect", "close"]
