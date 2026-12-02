# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""pytest plugin that makes one job run exactly the tests it was assigned.

A job runs pytest with the run's own arguments, so it collects the run's whole
suite. This plugin keeps the node IDs assigned to the job and stops the session
before any test runs when an assigned ID is missing here, or when this session
collected an ID the controller did not.

``ovperf.remote`` also uploads this file to remote workers as
``ovperf_remote_assignment.py`` and loads it there with ``-p``, next to the
assignment file named by ``OVPERF_REMOTE_ASSIGNMENT_FILE``. It therefore imports
only the standard library and pytest, has no relative import and keeps to
Python 3.10 syntax.

A plugin that replaces pytest's run loop is not supported.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from typing import Any, Iterable, Sequence

import pytest

ASSIGNMENT_FILE_ENV = "OVPERF_REMOTE_ASSIGNMENT_FILE"
ASSIGNMENT_FILE_NAME = "assignment.json"
MISMATCH_MARKER = "OVPERF_REMOTE_ASSIGNMENT_MISMATCH="
PLUGIN_MODULE = "ovperf_remote_assignment"
# pytest names under which the selection can be switched off with `-p no:<name>`.
SELECTION_PLUGIN_NAME = PLUGIN_MODULE + "_selection"
PLUGIN_NAMES = (PLUGIN_MODULE, SELECTION_PLUGIN_NAME)
SCHEMA_VERSION = 1
MISMATCH_NAME_LIMIT = 50


class AssignmentPlugin:
    """Keep the assigned node IDs and refuse a collection that differs from the controller's."""

    def __init__(self, assigned: Iterable[str], collected: Iterable[str]) -> None:
        self.assigned = Counter(assigned)
        self.collected = Counter(collected)
        # This session's own collection, before the selection below.
        self.seen: Counter[str] = Counter()
        self.missing: list[str] = []
        self.extra: list[str] = []

    def _split(self, items: Sequence[Any]) -> tuple[list[Any], list[Any]]:
        """The items of ``items`` to run (in order, as many per ID as assigned) and the rest."""
        wanted = Counter(self.assigned)
        keep, drop = [], []
        for item in items:
            if wanted[item.nodeid] > 0:
                wanted[item.nodeid] -= 1
                keep.append(item)
            else:
                drop.append(item)
        return keep, drop

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_collection_modifyitems(self, config, items):
        result = yield
        # Other plugins and conftest files have changed the list by now. Record
        # it before selecting: the run loop needs it to name worker-only tests.
        # The selection here shapes what later hooks and the summary see; the
        # run loop below is what guarantees it.
        self.seen = Counter(item.nodeid for item in items)
        keep, drop = self._split(items)
        if drop:
            config.hook.pytest_deselected(items=drop)
        items[:] = keep
        return result

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtestloop(self, session):
        have = Counter(item.nodeid for item in session.items)
        self.missing = sorted((self.assigned - have).elements())
        self.extra = sorted(((self.seen | have) - self.collected).elements())
        if self.missing or self.extra:
            print(MISMATCH_MARKER + json.dumps(mismatch_payload(self.missing, self.extra), sort_keys=True),
                  file=sys.stderr, flush=True)
            raise pytest.UsageError(
                "the tests collected here differ from the controller's "
                f"({len(self.missing)} assigned test(s) missing, {len(self.extra)} test(s) the controller "
                "did not collect); nothing was run"
            )
        # Exactly the assigned items, whatever another plugin did since the selection.
        session.items[:] = self._split(session.items)[0]

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_protocol(self, item):
        # Cannot happen after the run loop's check; it stops a session whose run loop was replaced.
        if item.nodeid not in self.assigned:
            pytest.exit("unassigned test reached execution: " + item.nodeid, returncode=4)


def mismatch_payload(missing: Sequence[str], extra: Sequence[str]) -> dict[str, Any]:
    """What the marker line carries: the first names of each kind and both counts."""
    return {
        "missing": list(missing[:MISMATCH_NAME_LIMIT]),
        "missing_count": len(missing),
        "extra": list(extra[:MISMATCH_NAME_LIMIT]),
        "extra_count": len(extra),
    }


def mismatch_from_output(text: str) -> dict[str, Any] | None:
    """The payload of the last marker line in a job's output, if it printed one."""
    for line in reversed(text.splitlines()):
        _, marker, payload = line.partition(MISMATCH_MARKER)
        if not marker:
            continue
        try:
            data = json.loads(payload)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return None


def assignment_text(assigned: Iterable[str], collected: Iterable[str]) -> str:
    """The assignment file's content: the job's node IDs and the controller's whole collection."""
    return json.dumps({"schema_version": SCHEMA_VERSION, "assigned": list(assigned), "collected": list(collected)})


def read_assignment(path: str) -> tuple[list[str], list[str]]:
    """The assigned and collected node IDs of an assignment file."""
    with open(path, encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("not an assignment file of schema version %d" % SCHEMA_VERSION)
    lists = (data.get("assigned"), data.get("collected"))
    if any(not isinstance(names, list) or any(not isinstance(name, str) for name in names) for names in lists):
        raise ValueError("assigned and collected must be lists of node IDs")
    return lists[0], lists[1]


def plugin_source() -> str:
    """This file's text, as uploaded to workers."""
    with open(__file__, encoding="utf-8") as stream:
        return stream.read()


def pytest_configure(config) -> None:
    """Loaded with ``-p``: read the job's assignment file and register the selection."""
    path = os.environ.get(ASSIGNMENT_FILE_ENV, "")
    try:
        assigned, collected = read_assignment(path)
    except (OSError, ValueError) as exc:
        raise pytest.UsageError(f"ovperf assignment file {path!r} cannot be used: {exc}") from exc
    plugin = AssignmentPlugin(assigned, collected)
    config.pluginmanager.register(plugin, SELECTION_PLUGIN_NAME)
    if not config.pluginmanager.is_registered(plugin):
        raise pytest.UsageError("the ovperf assignment selection is switched off; this job cannot select its tests")
