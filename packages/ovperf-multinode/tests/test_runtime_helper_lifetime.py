# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shutdown owns admitted helpers until their last write, including failures."""
import json
from pathlib import Path
import shutil
import sys
import threading
import uuid

import pytest

if sys.platform != "linux":
    pytest.skip("Coordination nodes target Linux", allow_module_level=True)

from ovperf.multinode import _coordination_node as node


@pytest.fixture
def owner():
    run_id = uuid.uuid4().hex
    root = Path("/tmp") / f"ovperf-helper-{run_id}"
    supervisor = node.Supervisor(root / run_id / "node", run_id, [f"test:{run_id}"], lease_s=60, run_s=90)
    supervisor.start()
    try:
        yield supervisor
    finally:
        supervisor.cleanup()
        supervisor.leases.release(clean=not supervisor.cleanup_errors)
        shutil.rmtree(root)


@pytest.mark.parametrize("phase", ["copy", "materialize"])
def test_cleanup_drains_input_helpers_before_deleting_destinations(owner, monkeypatch, tmp_path, phase):
    source = tmp_path / "source"
    source.mkdir()
    (source / "asset").write_bytes(b"immutable input")
    digest = node._file_digest(source / "asset")
    cache = owner._shared("input-cache")
    (cache / digest.removeprefix("sha256:")).write_bytes(b"immutable input")
    entered, release, cleanup_done = threading.Event(), threading.Event(), threading.Event()
    if phase == "copy":
        original = owner._input_copy_files

        def paused(*args):
            files = original(*args)
            entered.set()
            assert release.wait(5)
            return files

        monkeypatch.setattr(owner, "_input_copy_files", paused)
    else:
        original = shutil.copyfile

        def paused(*args, **kwargs):
            entered.set()
            assert release.wait(5)
            return original(*args, **kwargs)

        monkeypatch.setattr(shutil, "copyfile", paused)
    request = {"operation": "input_cache", "phase": phase, "source": str(source),
               "destination": "inputs", "want": {"asset": digest}}
    results = []
    worker = threading.Thread(target=lambda: results.append(owner.dispatch(request)))
    cleaner = threading.Thread(target=lambda: (owner.cleanup(), cleanup_done.set()))
    worker.start()
    try:
        assert entered.wait(5)
        assert owner.dispatch({"operation": "heartbeat"})["lease_remaining_s"] == 60
        cleaner.start()
        assert owner.stopped.wait(5)
        with pytest.raises(RuntimeError, match="expired or stopped"):
            owner.dispatch(request)
        assert not cleanup_done.wait(.1), "cleanup released ownership before the helper finished"
    finally:
        release.set()
        worker.join(5)
        if cleaner.ident is not None:
            cleaner.join(5)
    assert not worker.is_alive() and not cleaner.is_alive()
    assert results == [{"copied" if phase == "copy" else "materialized": 1}]
    assert owner.cleaned.is_set() and not owner.cleanup_errors
    owner.cleanup()
    assert not (owner.root / "inputs").exists()
    assert (source / "asset").read_bytes() == b"immutable input"


def test_unfinished_helper_quarantines_and_keeps_the_lease_locked(owner, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def helper(self, request):
        entered.set()
        assert release.wait(5)
        (self.root / "late").touch()

    monkeypatch.setitem(node.Supervisor.helpers, "input_cache", helper)
    monkeypatch.setattr(node, "PROCESS_STOP_GRACE_S", .01)
    worker = threading.Thread(target=owner.dispatch, args=({"operation": "input_cache"},))
    worker.start()
    try:
        assert entered.wait(5)
        lease_path = Path(owner.leases.files[0].name)
        owner.cleanup()
        assert any("helper" in error for error in owner.cleanup_errors)
        assert json.loads(lease_path.read_text())["state"] == "quarantined"
        challenger = node.ResourceLeases(owner.leases.directory, owner.leases.resources, remains=lambda prior: [])
        with pytest.raises(node.LeaseConflict, match="already leased"):
            challenger.acquire()
        owner.cleanup()
        assert owner.cleanup_errors
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()


def test_helper_exception_releases_lifetime_bookkeeping(owner, monkeypatch):
    def fail(self, request):
        raise ValueError("bad helper input")

    monkeypatch.setitem(node.Supervisor.helpers, "input_cache", fail)
    with pytest.raises(ValueError, match="bad helper input"):
        owner.dispatch({"operation": "input_cache"})
    owner.cleanup()
    assert owner.cleaned.is_set() and not owner.cleanup_errors


def test_clock_sample_in_flight_cannot_write_after_cleanup(owner, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def exchange(request):
        entered.set()
        assert release.wait(5)
        return {}

    monkeypatch.setattr(owner, "_clock_exchange", exchange)
    track = {"exchange": {}, "stopped": False, "stop": threading.Event(), "samples": [], "errors": []}
    worker = threading.Thread(target=owner._clock_sample, args=(track,))
    worker.start()
    try:
        assert entered.wait(5)
        owner.cleanup()
        assert owner.cleaned.is_set() and not owner.cleanup_errors
    finally:
        release.set()
        worker.join(5)
    assert not (owner.root / "artifacts/clock-track.json").exists()


def test_cleanup_drains_the_final_clock_exchange_and_preserves_its_end_edge(owner, monkeypatch):
    first = {"reference": {"controller_sent_s": 1, "node_s": 1, "controller_received_s": 1.01}}
    final = {"reference": {"controller_sent_s": 2, "node_s": 2, "controller_received_s": 2.01}}
    monkeypatch.setattr(owner, "_clock_exchange", lambda request: first)
    owner.dispatch({"operation": "clock_track", "phase": "start", "peers": {},
                    "reference": "reference", "period_s": 600})
    entered, release = threading.Event(), threading.Event()

    def exchange(request):
        entered.set()
        assert release.wait(5)
        return final

    monkeypatch.setattr(owner, "_clock_exchange", exchange)
    replies = []
    worker = threading.Thread(target=lambda: replies.append(owner.dispatch({"operation": "clock_track", "phase": "stop"})))
    cleaner = threading.Thread(target=owner.cleanup)
    worker.start()
    try:
        assert entered.wait(5)
        cleaner.start()
        assert owner.stopped.wait(5)
        assert not owner.cleaned.wait(.1), "cleanup did not drain the admitted final exchange"
    finally:
        release.set()
        worker.join(5)
        if cleaner.ident is not None:
            cleaner.join(5)
    assert not worker.is_alive() and not cleaner.is_alive()
    assert replies[0]["final"] is True
    assert replies[0]["samples"] == [first, final]
    assert json.loads((owner.root / "artifacts/clock-track.json").read_text())["samples"] == [first, final]
    assert owner.cleaned.is_set() and not owner.cleanup_errors
