# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Category-filtered regions over the shared native collector."""
from __future__ import annotations

import ctypes
import math
from collections.abc import Callable, Sequence
from enum import IntFlag

from . import _binding


class InstrumentationMode(IntFlag):
    """Independent requested operations. Recording also measures elapsed time."""

    TIMING = 1
    RECORD = 2
    NVTX = 4
    ALL = TIMING | RECORD | NVTX


def _native():
    if not _binding.SUPPORTED:
        raise RuntimeError("Category instrumentation requires the native collector")
    return _binding.lib


def _text(value: str) -> bytes:
    if not isinstance(value, str) or "\0" in value:
        raise ValueError("Expected a string without embedded NUL characters")
    return value.encode("utf-8")


def _modes(value: int) -> int:
    if not isinstance(value, int):
        raise ValueError("Instrumentation modes must contain only TIMING, RECORD, and NVTX bits")
    value = int(value)
    if value < 0 or value & ~7:
        raise ValueError("Instrumentation modes must contain only TIMING, RECORD, and NVTX bits")
    return value


class Category:
    """Register once per library or subsystem. Handles survive shutdown."""

    def __init__(self, name: str = "default") -> None:
        self._id = int(_native().ovpc_category_register(_text(name)))
        if self._id < 0:
            raise ValueError(f"Cannot register category {name!r}: native status {self._id}")
        self.name = name

    @property
    def id(self) -> int:
        return self._id

    @property
    def enabled_modes(self) -> InstrumentationMode:
        """Filter mask only. This does not imply active collection or capture."""
        return InstrumentationMode(_native().ovpc_category_enabled_modes(self._id))


def set_category_filter(
    modes: int = InstrumentationMode.ALL,
    *,
    include: str | Sequence[str] | None = None,
    exclude: str | Sequence[str] | None = None,
) -> int:
    """Replace selected operation filters. Return the native API status.

    None includes all categories. An empty include list includes none.
    Prefixes match exact categories and dot-separated descendants. Exclusion
    wins. Filters persist across collection restart and collector shutdown.
    Existing Scope/Range calls do not use these filters. Use Region instead.
    """
    def patterns(value):
        if value is None:
            return None
        if isinstance(value, str):
            return _text(value)
        if not isinstance(value, Sequence) or any(not isinstance(item, str) for item in value):
            raise ValueError("A filter must be a string or a sequence of strings")
        # Do not let an empty element in a Python list silently mean no filter.
        if any(not item or "," in item for item in value):
            raise ValueError("Each filter element must be one nonempty category prefix")
        return _text(",".join(value))

    return int(_native().ovpc_category_set_filter(_modes(modes), patterns(include), patterns(exclude)).status)


_api_library = None
_api_functions = None


def _region_api():
    """Resolve once per loaded runtime, without loading native code on import."""
    global _api_library, _api_functions
    if not _binding.SUPPORTED:
        raise RuntimeError("Category instrumentation requires the native collector")
    library = _binding._ensure()
    if library is not _api_library:
        # Use the proxy for its matching-build diagnostic when symbols are absent.
        native = _binding.lib
        functions = (native.ovpc_region_enabled_modes, native.ovpc_region_begin_into,
                     native.ovpc_region_end)
        _api_library, _api_functions = library, functions
    return _api_functions


class Region:
    """A reusable context manager with independent timing, recording, and NVTX.

    Construction checks and encodes string labels. Each enabled entry
    evaluates and checks callable labels. A label callback must not enter
    or end its own region. The application owns initialization and collection.
    Recording regions must close on the same thread in stack order.
    Do not share one context between concurrent calls.
    """

    __slots__ = ("_label", "_lazy", "_category", "_requested", "_domain", "_color",
                 "_state", "_pointer", "_end_native", "_entered", "_active",
                 "_elapsed", "_effective", "_evaluating")

    def __init__(
        self,
        name: str | Callable[[], str],
        *,
        category: Category | None = None,
        modes: int = InstrumentationMode.ALL,
        domain: int = 0,
        color: int = 0,
    ) -> None:
        if isinstance(name, str):
            self._label, self._lazy = _text(name), False
        elif callable(name):
            self._label, self._lazy = name, True
        else:
            raise TypeError("Region name must be a string or a callable")
        if category is not None and not isinstance(category, Category):
            raise TypeError("Region category must be a Category")
        if (not isinstance(domain, int) or not 0 <= domain <= 0xFFFFFFFF
                or not isinstance(color, int) or not 0 <= color <= 0xFFFFFFFF):
            raise ValueError("Region domain and color must be unsigned 32-bit integers")
        self._category = category.id if category is not None else 0
        self._requested = _modes(modes)
        self._domain = domain
        self._color = color
        self._state = self._pointer = self._end_native = None
        self._entered = self._active = False
        self._evaluating = False
        self._elapsed = None
        self._effective = 0

    def __enter__(self) -> Region:
        if self._entered:
            raise RuntimeError("Region is already active")
        enabled, begin, end = _region_api()
        modes = self._requested
        if self._lazy:
            modes &= enabled(self._category, modes)
            if not modes:
                self._elapsed, self._effective = None, 0
                self._entered = True
                return self
            self._entered = self._evaluating = True
            try:
                name = _text(self._label())
            finally:
                self._entered = self._evaluating = False
        else:
            name = self._label
        if self._state is None:
            self._state = _binding.RegionState()
            self._pointer = ctypes.byref(self._state)
        # Fixed labels need no preliminary native query. Lazy labels retain
        # the authoritative begin check after arbitrary caller label code.
        begin(self._pointer, self._category, name, modes, self._domain, self._color)
        self._end_native = end
        self._active = bool(self._state.active)
        self._effective = self._state.modes
        self._elapsed = None
        self._entered = True
        return self

    def __exit__(self, *_exc) -> None:
        self.end()

    def end(self) -> float | None:
        if self._active:
            elapsed = self._end_native(self._pointer)
            self._elapsed = None if math.isnan(elapsed) else elapsed
            self._active = False
        elif self._evaluating:
            raise RuntimeError("Cannot end a region during its label callback")
        self._entered = False
        return self._elapsed

    @property
    def elapsed_seconds(self) -> float | None:
        return self._elapsed

    @property
    def modes(self) -> InstrumentationMode:
        """Operations selected at begin, after filters and runtime checks."""
        return InstrumentationMode(self._effective)


def region(
    name: str | Callable[[], str],
    *,
    category: Category | None = None,
    modes: int = InstrumentationMode.ALL,
    domain: int = 0,
    color: int = 0,
) -> Region:
    """Construct a Region. See Region for configuration and lifetime rules."""
    return Region(name, category=category, modes=modes, domain=domain, color=color)
