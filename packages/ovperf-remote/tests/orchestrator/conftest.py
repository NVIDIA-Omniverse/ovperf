# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hermeticity guards for the ovperf-remote orchestrator tests.

These tests exercise the remote orchestrator, whose whole job is to shell out to
``ssh``. A test that forgets to stub one of those call sites does not fail - it
silently tries to reach a machine literally named ``host``, and how long that
takes is decided by whatever resolver the runner happens to have. On macOS a
bare name goes to mDNS and blocks for ~75s; on today's Linux CI runners it fails
in milliseconds. Nothing in the test asserts either way, so the suite stays green
while its runtime sits at the mercy of a name-resolution timeout it never meant
to incur - and an ``ssh`` that does connect is bounded only by
``DEFAULT_SSH_COLLECT_TIMEOUT_SECONDS`` (900s), against a 20 minute job cap.

Two fixtures, both autouse:

1. ``_forbid_network_subprocesses`` makes it impossible for a test in this
   directory to spawn ``ssh`` (or a sibling network client) at all, and fails the
   test if it tries. This is the part that matters: it converts a class of silent
   non-hermeticity into a loud failure, for tests that do not exist yet as much
   as for the ones that do.
2. ``_disable_remote_tmp_cleanup`` switches off the best-effort ``/tmp`` sweep
   that ``SshExecutor.release`` runs at teardown - the call site that was
   actually reaching the network. It uses the production opt-out
   (``OVPERF_REMOTE_TMP_CLEANUP=0``) rather than patching a private helper, so it
   keeps working if the sweep is refactored. The unit tests of the cleanup
   helpers pass explicit env mappings and are unaffected.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

# Programs that talk to another machine. A unit test has no business spawning
# any of them; whatever it needs from them has to be stubbed. Deliberately a
# deny-list, not an allow-list: tests in this directory legitimately run local
# tools (``git``, ``bash``, ``tar``, ``nvidia-smi``, a nested ``python``), and
# blocking those would trade one flaky suite for another.
_NETWORK_PROGRAMS = frozenset(
    {
        "plink",
        "psftp",
        "pscp",
        "rsync",
        "scp",
        "sftp",
        "ssh",
        "ssh-copy-id",
        "ssh-keyscan",
    }
)

# What the guard runs instead of the real network client: read stdin to EOF (so
# a caller streaming an archive gets a clean end rather than a broken pipe),
# then exit 255 - the code ``ssh`` itself returns when it cannot reach a host,
# which the orchestrator already knows how to interpret.
_REFUSAL_SCRIPT = "import sys; sys.stdin.buffer.read(); raise SystemExit(255)"


def _program_name(args: Any, *, shell: bool) -> str | None:
    """Return the basename of the program ``args`` would execute, if knowable."""
    if isinstance(args, (str, bytes, os.PathLike)):
        raw = os.fsdecode(args)
        if shell:
            # Only the leading word of a shell string names the program; these
            # tests do not build pipelines or compound commands.
            tokens = raw.strip().split()
            raw = tokens[0] if tokens else ""
    else:
        try:
            head = next(iter(args))
        except (TypeError, StopIteration):
            return None
        raw = os.fsdecode(head)
    if not raw:
        return None
    name = Path(raw).name.lower()
    return name[:-4] if name.endswith(".exe") else name


def _render(args: Any) -> str:
    if isinstance(args, (str, bytes, os.PathLike)):
        return os.fsdecode(args)
    return " ".join(os.fsdecode(part) for part in args)


# Node ids whose test body already failed, so the teardown check below does not
# report the same violation a second time.
_CALL_FAILED: set[str] = set()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if report.when == "setup":
        _CALL_FAILED.discard(item.nodeid)
    elif report.when == "call" and report.failed:
        _CALL_FAILED.add(item.nodeid)
    return report


@pytest.fixture(autouse=True)
def _forbid_network_subprocesses(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    """Refuse to spawn ``ssh`` (or a sibling), and fail the test that tried.

    Patching ``subprocess.Popen`` covers every entry point in the module -
    ``run``, ``call``, ``check_output`` and friends all resolve ``Popen`` as a
    module global - so it catches direct spawns as well as the ones reached
    through ``remote._run_tracked_ssh_subprocess`` and ``_stream_archive_over_ssh``.

    The guard substitutes a harmless local process rather than raising into the
    caller. Raising was tried first and is actively dangerous here: the
    orchestrator runs ``ssh`` from scheduler threads, and an exception those
    threads do not expect kills the thread without draining its queue, leaving
    ``remote._run_worker_jobs`` blocked forever in ``Thread.join()``. A guard
    whose purpose is to stop the suite hanging must not be able to hang it. The
    substitute exits immediately with ``ssh``'s own connection-failure status, so
    production code takes a path it already handles, and the test is failed from
    teardown where nothing can swallow it.
    """
    real_popen = subprocess.Popen
    violations: list[str] = []

    def guarded_popen(args: Any, *popenargs: Any, **kwargs: Any):
        program = _program_name(args, shell=bool(kwargs.get("shell")))
        if program not in _NETWORK_PROGRAMS:
            return real_popen(args, *popenargs, **kwargs)
        violations.append(_render(args))
        # Positional overrides (bufsize/executable) are dropped along with
        # `shell`/`executable`: none of them are meaningful for the stub, and no
        # caller in this repo passes them.
        kwargs.pop("shell", None)
        kwargs.pop("executable", None)
        if kwargs.get("stdin") is None:
            kwargs["stdin"] = subprocess.DEVNULL
        return real_popen([sys.executable, "-c", _REFUSAL_SCRIPT], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", guarded_popen)
    yield
    already_failed = request.node.nodeid in _CALL_FAILED
    _CALL_FAILED.discard(request.node.nodeid)
    if violations and not already_failed:
        pytest.fail(
            "This unit test tried to reach the network. These commands were "
            "refused (each was replaced by a local process exiting 255):\n  "
            + "\n  ".join(violations)
            + "\n\nUnit tests must not spawn ssh/scp/rsync: the call blocks for "
            "as long as name resolution allows (~75s for a bare name on macOS) "
            "and, once connected, for up to DEFAULT_SSH_COLLECT_TIMEOUT_SECONDS "
            "(900s). Stub the call site. If this is the best-effort /tmp sweep "
            "in SshExecutor.release, leave this directory's conftest fixture "
            "_disable_remote_tmp_cleanup in place.",
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def _disable_remote_tmp_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep ``SshExecutor.release`` from sweeping ``/tmp`` over a real ``ssh``.

    Every test that drives ``run_remote_perf_tests`` with an ``ssh`` worker
    reaches this sweep at teardown, whether or not it stubbed
    ``_run_remote_host``, because it runs from the ``finally`` that releases
    acquired targets. It is best-effort production behaviour with nothing for a
    unit test to assert, so the suite turns it off wholesale; a test that wants
    to exercise it can set the variable back and stub the transport.
    """
    monkeypatch.setenv("OVPERF_REMOTE_TMP_CLEANUP", "0")
