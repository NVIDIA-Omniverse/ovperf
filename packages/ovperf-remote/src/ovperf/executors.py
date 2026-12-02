# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pluggable executor interface and registry.

An executor executes the jobs of a run. It acquires execution targets, declares
which shared steps it runs against them, executes a job, and releases targets
when done. ovperf core selects one executor per run by name and drives it without
knowing whether it is SSH, a dummy executor, or a third-party executor.

This module deliberately avoids importing :mod:`ovperf.remote` at runtime so the
two can reference each other without a circular import: the concrete built-in
executors live in ``remote.py`` and register themselves here.
"""

from __future__ import annotations

import enum
import importlib
import importlib.metadata
import os
import sys
from typing import TYPE_CHECKING, Any, Mapping, Protocol, Sequence, runtime_checkable

ENTRY_POINT_GROUP = "ovperf.executors"
EXECUTORS_ENV = "OVPERF_EXECUTORS"

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pathlib import Path

    from .remote import RemoteRunConfig, WorkerJob, WorkerRun


PHASE_MARKER_PREFIX = "== ovperf phase: "
PHASE_MARKER_SUFFIX = " =="


def emit_phase(phase: str) -> None:
    """Announce the run's current phase as a structured stdout marker.

    The service tails the run's ``stdout.log`` and shows the latest marker
    under the ``running`` state on the dashboard, so ``phase`` is a stable
    snake_case id (for example ``waiting_for_machine``), never free text.
    Observation only: a failure to print must never affect the run.
    """
    try:
        print(f"{PHASE_MARKER_PREFIX}{phase}{PHASE_MARKER_SUFFIX}", file=sys.stdout, flush=True)
    except Exception:  # noqa: BLE001
        pass


class StepName(enum.Enum):
    """Named steps an executor may run against an acquired target.

    Executors assemble their own ordered list of steps rather than toggling a
    fixed menu, so an executor can run only the steps it needs (for example a
    render-only executor omits :data:`PROVISION`).
    """

    PROVISION = "provision"  # agent-tool install + agent-login upload (agentic jobs)
    SYNC = "sync"  # workspace sync to the target
    RUN = "run"  # run the measured workload with live output streaming
    COLLECT = "collect"  # collect the report from the target


@runtime_checkable
class Executor(Protocol):
    """A pluggable executor.

    ``name`` is the identifier used with ``--executor-type``; an installed
    plugin's ``ovperf.executors`` entry-point name must equal it, because the
    plugin is found by that name without importing it. ``steps`` lists the
    steps the executor uses; an executor built on the shared SSH transport
    passes it to ``ovperf.remote`` so that :data:`StepName.PROVISION` (agent
    tools and agent logins) is skipped when absent. The transport always syncs,
    runs and collects in that order. ``run_job`` executes a single job and
    returns the executor result mapping the orchestrator aggregates.

    Workers returned by ``acquire`` use transport ``"ssh"`` or ``"local"``.

    ``job.pytest_args`` are the run's own pytest arguments, the same for every
    job; they do not select the job's tests. ``ovperf.remote``'s transport and
    local worker run exactly ``job.assigned_nodeids``. An executor that runs
    the arguments with its own transport must do the same: a passed job whose
    report lists any other set of tests is failed by the orchestrator.

    Optional attribute: ``gpu_preflight_reboot_default = True`` says the
    executor books each worker for the run alone, so ``ovperf.remote`` may
    reboot a worker whose GPU check fails. It is the value of
    ``RemoteRunConfig.gpu_preflight_reboot`` when the user set neither the
    option nor the setting; without the attribute that default is off.

    Optional methods the orchestrator calls when present: ``detach(workers,
    config=...)`` to keep acquired targets for a later run instead of releasing
    them, ``handoff_supported(workers, config=...)`` and
    ``checkpoint_handoff(workers, config=...)`` for service handoff, and
    ``finalize_profiles(workers, config=..., results=..., payload=...)`` after
    the aggregate report is written.
    """

    name: str
    steps: tuple[StepName, ...]

    def acquire(self, config: "RemoteRunConfig") -> "Sequence[WorkerRun]":
        """Acquire the worker targets this executor will run jobs on."""
        ...

    def release(
        self, workers: "Sequence[WorkerRun]", *, config: "RemoteRunConfig"
    ) -> None:
        """Release any targets acquired for the run (no-op for static executors)."""
        ...

    def run_job(
        self,
        job: "WorkerJob",
        *,
        config: "RemoteRunConfig",
        report_dir: "Path",
        run_id: str,
    ) -> dict[str, Any]: ...


class UnknownExecutorError(LookupError):
    """Raised when a named executor is not registered."""

    def __init__(self, name: str, available: Sequence[str]) -> None:
        self.name = name
        self.available = tuple(available)
        super().__init__(
            f"unknown executor {name!r}; available executors: "
            + (", ".join(available) or "(none)")
        )


_REGISTRY: dict[str, Executor] = {}


def register_executor(executor: Executor) -> None:
    """Register an executor instance under its ``name``."""
    _REGISTRY[executor.name] = executor


def get_executor(name: str) -> Executor:
    """Return executor ``name``, loading its installed plugin on first use.

    Raises ``UnknownExecutorError`` for a name nothing provides and
    ``ExecutorLoadError`` when the plugin that provides it cannot load.
    """
    try:
        return _REGISTRY[name]
    except KeyError:
        pass
    executor = _load_entry_point_executor(name)
    if executor is None:
        raise UnknownExecutorError(name, available_executor_names())
    return executor


def registered_executor_names() -> tuple[str, ...]:
    """Return the sorted names of all registered (already loaded) executors."""
    return tuple(sorted(_REGISTRY))


def available_executor_names() -> tuple[str, ...]:
    """Registered executors plus installed plugins, without importing any plugin."""
    names = set(_REGISTRY)
    try:
        names.update(entry_point.name for entry_point in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP))
    except Exception:  # noqa: BLE001 - broken metadata must not hide the built-ins
        pass
    return tuple(sorted(names))


def _load_named_entry_point(entry_point: Any) -> Executor:
    spec = f"{ENTRY_POINT_GROUP} entry point {entry_point.name!r}"
    try:
        executor = _coerce_executor(entry_point.load(), spec)
    except ExecutorLoadError:
        raise
    except Exception as exc:  # noqa: BLE001 - re-raised with the offending spec
        raise ExecutorLoadError(spec, exc) from exc
    if executor.name != entry_point.name:
        # Plugins are selected by entry-point name before they are imported.
        raise ExecutorLoadError(spec, ValueError(
            f"it provides executor {executor.name!r}; the entry-point name must equal the executor's name"))
    return executor


def _load_entry_point_executor(name: str) -> Executor | None:
    for entry_point in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
        if entry_point.name != name:
            continue
        executor = _load_named_entry_point(entry_point)
        register_executor(executor)
        return executor
    return None


class ExecutorLoadError(RuntimeError):
    """Raised when a discovered executor cannot be imported or does not conform."""

    def __init__(self, spec: str, cause: Exception) -> None:
        self.spec = spec
        super().__init__(f"could not load executor {spec!r}: {cause}")


def _coerce_executor(obj: Any, spec: str) -> Executor:
    executor = obj() if isinstance(obj, type) else obj
    if not isinstance(executor, Executor):
        raise ExecutorLoadError(
            spec, TypeError("object does not implement the Executor protocol")
        )
    return executor


def load_entry_point_executors() -> None:
    """Register executors declared by installed packages via entry points."""
    entry_points = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
    for entry_point in entry_points:
        register_executor(_load_named_entry_point(entry_point))


def load_env_executors(env: Mapping[str, str] | None = None) -> None:
    """Register executors named by ``OVPERF_EXECUTORS=module:Class,...``."""
    environ = os.environ if env is None else env
    raw = environ.get(EXECUTORS_ENV, "")
    for spec in (part.strip() for part in raw.split(",")):
        if not spec:
            continue
        module_name, separator, attribute = spec.partition(":")
        if not separator or not module_name or not attribute:
            raise ExecutorLoadError(
                spec, ValueError("expected 'module:Class' form")
            )
        try:
            module = importlib.import_module(module_name)
            obj = getattr(module, attribute)
        except ExecutorLoadError:
            raise
        except Exception as exc:  # noqa: BLE001 - re-raised with the offending spec
            raise ExecutorLoadError(spec, exc) from exc
        register_executor(_coerce_executor(obj, spec))


_DISCOVERY_DONE = False


def ensure_executors_loaded() -> None:
    """Load the executors named in ``OVPERF_EXECUTORS`` once per process.

    Installed ``ovperf.executors`` plugins are not imported here: get_executor
    loads one when it is selected, so a broken plugin the run does not use
    cannot stop it (call load_entry_point_executors to import them all).
    """
    global _DISCOVERY_DONE
    if _DISCOVERY_DONE:
        return
    load_env_executors()
    _DISCOVERY_DONE = True
