# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Startup-selected function instrumentation with an identity disabled path."""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable
from functools import wraps
from threading import Lock
from typing import ParamSpec, TypeVar, overload

from ._regions import Category, InstrumentationMode, Region, _modes

_P = ParamSpec("_P")
_R = TypeVar("_R")
_TimingCallback = Callable[[str, float | None], None]

_configuration_lock = Lock()
_configured_modes = 0
_timing_callback: _TimingCallback | None = None
_frozen = False


def _after_fork_child() -> None:
    # A thread holding this lock in the parent may not exist in the child.
    # Keep the inherited startup configuration and replace only its lock.
    global _configuration_lock
    _configuration_lock = Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)


def configure(*, modes: int = 0, on_timing: _TimingCallback | None = None) -> None:
    """Select Python decorator modes before importing instrumented modules.

    Each successful call replaces the startup configuration. The first function
    decorated with profile freezes it, including functions whose effective modes
    are zero. Later configure calls raise RuntimeError. Collector shutdown does
    not reset this process-wide Python configuration.

    A function's effective modes are its requested modes intersected with these
    modes. Zero returns the original callable with no added per-call overhead.
    An effective TIMING bit requires either a per-function callback or this
    default callback; that requirement is checked when decorating the function.

    This function does not load or initialize native code, start collection,
    change category filters, or configure explicit Region/C/C++ calls.
    """
    selected = _modes(modes)
    if on_timing is not None and not callable(on_timing):
        raise TypeError("on_timing must be callable")
    global _configured_modes, _timing_callback
    with _configuration_lock:
        if _frozen:
            raise RuntimeError(
                "Profiling configuration is frozen; call configure before decorating functions"
            )
        _configured_modes, _timing_callback = selected, on_timing


def _instrument_function(
    original: Callable[_P, _R],
    *,
    name: str | None,
    category: Category | str | None,
    effective: int,
    domain: int,
    color: int,
    callback: _TimingCallback | None,
) -> Callable[_P, _R]:
    """Validate enabled instrumentation and build its per-invocation wrapper."""
    if not inspect.isfunction(original):
        raise TypeError(
            "profile requires a synchronous Python function; decorate inside classmethod/staticmethod"
        )
    if (
        inspect.iscoroutinefunction(original)
        or inspect.isgeneratorfunction(original)
        or inspect.isasyncgenfunction(original)
    ):
        raise TypeError(
            "profile does not support coroutine or generator functions; instrument synchronous work"
        )
    if effective & InstrumentationMode.TIMING:
        if callback is None:
            raise ValueError(
                "TIMING requires an on_timing callback on profile or configure"
            )
    else:
        callback = None
    if name is not None and not isinstance(name, str):
        raise TypeError("name must be a string")
    label = (
        name
        if name is not None
        else f"{original.__module__}.{original.__qualname__}"
    )
    resolved = Category(category) if isinstance(category, str) else category
    # Validate fixed configuration before publishing a decorated function.
    Region(
        label, category=resolved, modes=effective, domain=domain, color=color
    )

    @wraps(original)
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with Region(
            label,
            category=resolved,
            modes=effective,
            domain=domain,
            color=color,
        ) as current:
            result = original(*args, **kwargs)
        if callback is not None:
            callback(label, current.elapsed_seconds)
        return result

    return wrapped


@overload
def profile(
    function: Callable[_P, _R],
    *,
    name: str | None = None,
    category: Category | str | None = None,
    modes: int = InstrumentationMode.ALL,
    domain: int = 0,
    color: int = 0,
    on_timing: _TimingCallback | None = None,
) -> Callable[_P, _R]: ...


@overload
def profile(
    function: None = None,
    *,
    name: str | None = None,
    category: Category | str | None = None,
    modes: int = InstrumentationMode.ALL,
    domain: int = 0,
    color: int = 0,
    on_timing: _TimingCallback | None = None,
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]: ...


def profile(
    function: Callable[_P, _R] | None = None,
    *,
    name: str | None = None,
    category: Category | str | None = None,
    modes: int = InstrumentationMode.ALL,
    domain: int = 0,
    color: int = 0,
    on_timing: _TimingCallback | None = None,
) -> Callable[_P, _R] | Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Decorate a function using the application's startup configuration.

    Requested modes default to ALL so an unqualified decorator follows the
    application's selection. Only their intersection with configured modes is
    installed. An empty intersection returns the original callable, without
    category registration, native loading, or a wrapper. Pass category names as
    strings to avoid constructing a Category before the decorator is evaluated.

    A per-function on_timing overrides the configured callback. It is used only
    when TIMING is in the effective modes; an effective TIMING bit without any
    callback raises ValueError at decoration. RECORD alone needs no callback.
    Callbacks receive (label, elapsed_seconds) after successful calls and region
    cleanup. Elapsed time is None when runtime filtering or the clock prevents
    timing. Callback exceptions propagate. Workload exceptions propagate unchanged
    without invoking the callback; active recording still records failed calls.

    Each enabled invocation creates independent Region state for recursion and
    concurrency. Coroutine/generator functions are rejected when enabled because
    suspension does not preserve the region's thread-stack contract. Applications
    retain responsibility for collector initialization and collection lifetime.
    """
    requested = _modes(modes)
    if on_timing is not None and not callable(on_timing):
        raise TypeError("on_timing must be callable")

    def decorate(original: Callable[_P, _R]) -> Callable[_P, _R]:
        global _frozen
        with _configuration_lock:
            effective = requested & _configured_modes
            if not effective:
                _frozen = True
                return original
            wrapped = _instrument_function(
                original,
                name=name,
                category=category,
                effective=effective,
                domain=domain,
                color=color,
                callback=on_timing if on_timing is not None else _timing_callback,
            )

            _frozen = True
            return wrapped

    return decorate if function is None else decorate(function)
