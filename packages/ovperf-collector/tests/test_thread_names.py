# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check OS-visible names and calling-thread isolation without a profiler."""

from __future__ import annotations

import ctypes
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import ovperf_collector as ovpc

pytestmark = pytest.mark.skipif(sys.platform not in {"linux", "win32", "darwin"}, reason="native platform required")


def current_name() -> str:
    if sys.platform == "linux":
        return Path(f"/proc/self/task/{threading.get_native_id()}/comm").read_text().rstrip("\n")
    if sys.platform == "darwin":
        system = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        system.pthread_self.restype = ctypes.c_void_p
        system.pthread_getname_np.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        buffer = ctypes.create_string_buffer(64)
        assert system.pthread_getname_np(system.pthread_self(), buffer, len(buffer)) == 0
        return buffer.value.decode()
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentThread.restype = wintypes.HANDLE
    kernel.GetThreadDescription.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_void_p)]
    kernel.GetThreadDescription.restype = ctypes.c_long
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    name = ctypes.c_void_p()
    assert kernel.GetThreadDescription(kernel.GetCurrentThread(), ctypes.byref(name)) >= 0
    try:
        return ctypes.wstring_at(name)
    finally:
        kernel.LocalFree(name)


@pytest.fixture(autouse=True)
def restore_name():
    original = current_name()
    yield
    if original:
        assert ovpc.set_thread_name(original) == ovpc.API_SUCCESS


@pytest.mark.parametrize("name", [None, "", 123, b"worker", "bad\0tail", "\ud800"])
def test_invalid_names_leave_os_name_unchanged(name):
    before = current_name()
    assert ovpc.set_thread_name(name) == ovpc.API_ERROR_INVALID_ARGUMENT
    assert current_name() == before


@pytest.mark.parametrize(
    ("name", "linux_name"),
    [("worker", "worker"), ("abcdefghijklmnop", "abcdefghijklmno"),
     ("abcdefghijklm€-tail", "abcdefghijklm"), ("abcdefghijkl€-tail", "abcdefghijkl€"),
     ("worker-😀", "worker-😀")],
)
def test_os_visible_name(name, linux_name):
    initialized = ovpc.is_initialized()
    collecting = ovpc.is_collecting()
    assert ovpc.set_thread_name(name) == ovpc.API_SUCCESS
    assert current_name() == (linux_name if sys.platform == "linux" else name)
    assert ovpc.is_initialized() == initialized
    assert ovpc.is_collecting() == collecting


def test_worker_changes_only_its_own_name():
    assert ovpc.set_thread_name("ovpc-parent") == ovpc.API_SUCCESS

    def worker():
        assert ovpc.set_thread_name("ovpc-child") == ovpc.API_SUCCESS
        return current_name()

    with ThreadPoolExecutor(max_workers=1) as executor:
        assert executor.submit(worker).result(timeout=5) == "ovpc-child"
    assert current_name() == "ovpc-parent"


def test_unsupported_platform_returns_error_with_inert_binding(monkeypatch):
    before = current_name()
    with monkeypatch.context() as patch:
        patch.setattr(ovpc._binding, "SUPPORTED", False)
        patch.setattr(ovpc, "lib", ovpc._binding._Inert())
        assert ovpc.set_thread_name("worker") == ovpc.API_ERROR
    assert current_name() == before
