# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native library priority must not require eager system discovery."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from ovperf_collector import _binding


SONAMES = {"linux": "libovperf_collector.so.0", "win32": "ovperf_collector.dll",
           "darwin": "libovperf_collector.0.dylib"}


@pytest.fixture
def library_candidates(tmp_path, monkeypatch, request):
    """The (path, dlopen options) pairs the loader tries, in order."""
    windows = request.param == "win32"
    darwin = request.param == "darwin"
    soname = SONAMES[request.param]
    monkeypatch.setattr(_binding, "sys", SimpleNamespace(platform=request.param))
    monkeypatch.setattr(_binding, "_SONAME", soname)
    package = tmp_path / "ovperf_collector"
    package.mkdir()
    bundled = package / soname
    extension = package / "_ovperf_collector_fixture.so"
    bundled.touch()
    extension.touch()
    monkeypatch.setattr(_binding, "__file__", str(package / "_binding.py"))
    monkeypatch.delenv("OVPC_LIBRARY", raising=False)
    if windows:
        return [(soname, {}), (str(bundled), {})]
    search = {"mode": _binding.ctypes.RTLD_GLOBAL}
    # The bare name first matches only an image a host library already loaded.
    loaded_only = {"mode": _binding.ctypes.RTLD_GLOBAL | getattr(os, "RTLD_NOLOAD", 0)}
    candidates = [(soname, loaded_only), (str(bundled), search)]
    if not darwin:
        # The package's own copies come before any copy the loader search finds.
        candidates += [(str(extension), search), (soname, search)]
    return candidates


def _recording_loader(attempts, available_index, library):
    def load(path, **kwargs):
        attempts.append((path, kwargs))
        if len(attempts) - 1 == available_index:
            return library
        raise OSError("candidate unavailable")
    return load


@pytest.mark.parametrize(
    ("library_candidates", "available_index"),
    [("linux", index) for index in range(4)] + [("win32", index) for index in range(2)]
    + [("darwin", index) for index in range(2)],
    indirect=["library_candidates"],
)
def test_available_library_skips_system_discovery(library_candidates, available_index, monkeypatch):
    candidates = library_candidates
    library = object()
    attempts = []

    def discover(name):
        pytest.fail("system discovery ran before trying an available library")

    monkeypatch.setattr(_binding.ctypes, "CDLL", _recording_loader(attempts, available_index, library))
    monkeypatch.setattr(_binding.ctypes.util, "find_library", discover)
    loaded, path = _binding._load()
    assert loaded is library
    assert path == candidates[available_index][0]
    assert attempts == candidates[: available_index + 1]


@pytest.mark.parametrize("library_candidates", ["linux", "win32", "darwin"], indirect=True)
def test_system_discovery_is_last_fallback(library_candidates, monkeypatch):
    candidates = library_candidates
    library = object()
    fallback = {"win32": "ovperf_collector-discovered.dll",
                "darwin": "/usr/local/lib/libovperf_collector.0.dylib"}.get(
        _binding.sys.platform, "libovperf_collector-discovered.so.0")
    events = []

    def load(path, **kwargs):
        events.append(("load", path, kwargs))
        if path == fallback:
            return library
        raise OSError("candidate unavailable")

    def discover(name):
        assert name == "ovperf_collector"
        events.append(("discover", name))
        return fallback

    monkeypatch.setattr(_binding.ctypes, "CDLL", load)
    monkeypatch.setattr(_binding.ctypes.util, "find_library", discover)
    loaded, path = _binding._load()
    assert loaded is library
    assert path == fallback
    fallback_options = {} if _binding.sys.platform == "win32" else {"mode": _binding.ctypes.RTLD_GLOBAL}
    assert events == [
        *(("load", path, options) for path, options in candidates),
        ("discover", "ovperf_collector"),
        ("load", fallback, fallback_options),
    ]


@pytest.mark.parametrize("library_candidates", ["linux", "win32", "darwin"], indirect=True)
def test_missing_libraries_keep_diagnostic_attempts(library_candidates, monkeypatch):
    candidates = library_candidates
    attempts = []

    def load(path, **kwargs):
        attempts.append((path, kwargs))
        raise OSError("candidate unavailable")

    monkeypatch.setattr(_binding.ctypes, "CDLL", load)
    monkeypatch.setattr(_binding.ctypes.util, "find_library", lambda name: None)
    with pytest.raises(ImportError, match="could not be loaded") as failure:
        _binding._load()
    assert attempts == candidates
    for path, _ in candidates:
        assert f"{path}: candidate unavailable" in str(failure.value)


@pytest.mark.parametrize("library_candidates", ["linux", "win32", "darwin"], indirect=True)
def test_a_broken_explicit_library_is_an_error_not_a_fallback(library_candidates, tmp_path, monkeypatch):
    # OVPC_LIBRARY names the collector the caller wants to drive, often the
    # one its host application uses. Loading another one instead would record
    # into a separate instance without saying so.
    explicit = str(tmp_path / "missing" / "libovperf_collector.so.0")
    monkeypatch.setenv("OVPC_LIBRARY", explicit)
    attempts = []

    def load(path, **kwargs):
        attempts.append(path)
        raise OSError("cannot open shared object file")

    monkeypatch.setattr(_binding.ctypes, "CDLL", load)
    monkeypatch.setattr(_binding.ctypes.util, "find_library",
                        lambda name: pytest.fail("system discovery ran for an explicit library"))
    with pytest.raises(ImportError, match="OVPC_LIBRARY") as failure:
        _binding._load()
    assert attempts == [explicit]
    assert explicit in str(failure.value)


@pytest.fixture
def simulated_macos(tmp_path, monkeypatch):
    package = tmp_path / "ovperf_collector"
    package.mkdir()
    monkeypatch.setattr(_binding, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(_binding, "_SONAME", SONAMES["darwin"])
    monkeypatch.setattr(_binding, "__file__", str(package / "_binding.py"))
    monkeypatch.delenv("OVPC_LIBRARY", raising=False)
    return SONAMES["darwin"]


def test_macos_explicit_bare_name_is_loaded_as_given(simulated_macos, monkeypatch):
    # An explicit override is the caller's choice, even a bare name dyld
    # resolves through its own search; only the implicit bare name is
    # restricted to an already loaded image.
    monkeypatch.setenv("OVPC_LIBRARY", simulated_macos)
    library = object()
    calls = []

    def load(path, **kwargs):
        calls.append((path, kwargs))
        return library

    monkeypatch.setattr(_binding.ctypes, "CDLL", load)
    monkeypatch.setattr(_binding.ctypes.util, "find_library",
                        lambda name: pytest.fail("system discovery ran before an explicit library"))
    assert _binding._load() == (library, simulated_macos)
    assert calls == [(simulated_macos, {"mode": _binding.ctypes.RTLD_GLOBAL})]


def test_macos_discovery_ignores_a_working_directory_result(simulated_macos, monkeypatch):
    # find_library returns a bare name it found in the working directory.
    attempts = []

    def load(path, **kwargs):
        attempts.append(path)
        raise OSError("candidate unavailable")

    monkeypatch.setattr(_binding.ctypes, "CDLL", load)
    monkeypatch.setattr(_binding.ctypes.util, "find_library", lambda name: "libovperf_collector.dylib")
    with pytest.raises(ImportError, match="could not be loaded"):
        _binding._load()
    assert attempts == [simulated_macos]
