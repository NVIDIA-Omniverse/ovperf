# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Function decoration preserves calls and has an identity disabled path."""

import inspect
import os
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

import ovperf_collector as ovpc
from ovperf_collector import _decorators

Mode = ovpc.InstrumentationMode

_FORK_WITH_LOCK_HELD = r"""
import ctypes
import ctypes.util  # Python 3.14 initializes libc here before our collector-only load guard.
import os
import signal
import sys
import threading
import time
import traceback
import warnings

# This test deliberately forks a multithreaded process to exercise recovery.
warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*multi-threaded.*")

def reject_native_load(*args, **kwargs):
    raise AssertionError("decorator fork test must not load native code")

ctypes.CDLL = reject_native_load
import ovperf_collector as ovpc
from ovperf_collector import _binding, _decorators

enabled, frozen = map(int, sys.argv[1:])
mode = ovpc.InstrumentationMode.TIMING if enabled else 0
observations = []
region_modes = []
def callback(name, elapsed):
    observations.append((name, elapsed))

class FakeRegion:
    elapsed_seconds = 0.25
    def __init__(self, *args, **kwargs):
        region_modes.append(kwargs["modes"])
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False

_decorators.Region = FakeRegion
ovpc.configure(modes=mode, on_timing=callback)
if frozen:
    ovpc.profile(lambda: None)
lock = _decorators._configuration_lock
held, release = threading.Event(), threading.Event()
def holder():
    with lock:
        held.set()
        release.wait(15)

thread = threading.Thread(target=holder)
thread.start()
pid = None
reaped = False
try:
    assert held.wait(5), "holder did not acquire configuration lock"
    pid = os.fork()
    if pid == 0:
        signal.alarm(6)
        try:
            assert _decorators._configuration_lock.acquire(blocking=False), "child inherited locked configuration"
            _decorators._configuration_lock.release()
            assert _decorators._configured_modes == mode
            assert _decorators._timing_callback is callback
            assert _decorators._frozen == bool(frozen)
            try:
                ovpc.configure(modes=mode, on_timing=callback)
            except RuntimeError:
                assert frozen, "unfrozen child rejected configure"
            else:
                assert not frozen, "frozen child accepted configure"
            def original(value):
                return value + 1
            decorated = ovpc.profile(name="fork.child")(original)
            assert decorated(41) == 42
            if enabled:
                assert observations == [("fork.child", 0.25)]
                assert region_modes and all(m == mode for m in region_modes)
            else:
                assert decorated is original
                assert observations == [] and region_modes == []
            assert _binding._lib is None
            assert _decorators._frozen
        except BaseException:
            traceback.print_exc()
            os._exit(1)
        os._exit(0)
    assert _decorators._configuration_lock is lock
    assert not lock.acquire(blocking=False), "parent lock was reset"
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        waited, status = os.waitpid(pid, os.WNOHANG)
        if waited:
            reaped = True
            assert os.waitstatus_to_exitcode(status) == 0, "child failed"
            break
        time.sleep(0.01)
    else:
        raise AssertionError("child blocked on inherited configuration lock")
finally:
    if pid and not reaped:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(pid, 0)
    release.set()
    thread.join(timeout=5)
    assert not thread.is_alive(), "lock-holder thread did not finish"
def parent_original(value):
    return value + 1
assert ovpc.profile(name="fork.parent")(parent_original)(41) == 42
assert _decorators._configuration_lock is lock
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
@pytest.mark.parametrize("enabled", [False, True], ids=["off", "timing"])
@pytest.mark.parametrize("frozen", [False, True], ids=["unfrozen", "frozen"])
def test_fork_while_another_thread_holds_configuration_lock(enabled, frozen):
    process = subprocess.Popen(
        [sys.executable, "-c", _FORK_WITH_LOCK_HELD, str(int(enabled)), str(int(frozen))],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=20)
        assert process.returncode == 0, stdout + stderr
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.communicate()


def test_unused_decorators_load_only_when_requested():
    subprocess.run(
        [sys.executable, "-c", """
import sys
import ovperf_collector as ovpc
assert "ovperf_collector._decorators" not in sys.modules
assert {"configure", "profile"} <= set(dir(ovpc))
assert {"configure", "profile"} <= set(ovpc.__all__)
from ovperf_collector import configure, profile
assert "ovperf_collector._decorators" in sys.modules
assert configure is ovpc.configure and profile is ovpc.profile
configure()
def original(): return 42
assert profile(original) is original
"""],
        check=True,
        timeout=10,
    )


@pytest.fixture(autouse=True)
def startup_configuration(monkeypatch):
    # Each test models a fresh process; production configuration has no reset API.
    monkeypatch.setattr(_decorators, "_configured_modes", 0)
    monkeypatch.setattr(_decorators, "_timing_callback", None)
    monkeypatch.setattr(_decorators, "_frozen", False)


@pytest.fixture
def recording():
    ovpc.configure(modes=Mode.ALL, on_timing=lambda *args: None)
    assert ovpc.set_category_filter() == ovpc.OK
    assert ovpc.init(gpu=False, nvtx=False, metrics={"*": False}) == ovpc.OK
    assert ovpc.start_collection() == ovpc.OK
    try:
        yield
    finally:
        ovpc.stop_collection()
        ovpc.shutdown()
        ovpc.set_category_filter()


def samples(name):
    return next(
        (
            series["v"]
            for series in ovpc.run()["series"]
            if series["name"] == f"scope.{name}.duration_ms"
        ),
        [],
    )


def test_disabled_identity_without_native_loading():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import ctypes
import ctypes.util  # Preload the standard library's own libc lookup before guarding collector loads.
def fail(*args, **kwargs):
    raise AssertionError("native loading on disabled decoration")
ctypes.CDLL = fail
import ovperf_collector as ovpc
from ovperf_collector import _binding
def original(value): return value + 1
assert ovpc.profile(original) is original
assert ovpc.profile(category="not.registered")(original) is original
assert ovpc.profile(modes=ovpc.InstrumentationMode.ALL)(original) is original
assert ovpc.profile(original)(41) == 42
assert _binding._lib is None
""",
        ],
        check=True,
    )


def test_results_metadata_exceptions_and_recursion(recording):
    @ovpc.profile(name="recursive", category="decorator.tests", modes=Mode.RECORD)
    def factorial(n: int) -> int:
        """Compute a factorial."""
        return n * factorial(n - 1) if n else 1

    assert factorial(4) == 24
    assert len(samples("recursive")) == 5
    assert factorial.__name__ == "factorial"
    assert factorial.__doc__ == "Compute a factorial."
    assert inspect.signature(factorial) == inspect.signature(factorial.__wrapped__)
    failure = ValueError("same exception")

    @ovpc.profile(name="raises", modes=Mode.RECORD)
    def raises():
        raise failure

    with pytest.raises(ValueError) as caught:
        raises()
    assert caught.value is failure
    assert len(samples("raises")) == 1
    assert factorial(0) == 1
    assert len(samples("recursive")) == 6


def test_independent_concurrent_regions(recording):
    barrier = threading.Barrier(4)

    @ovpc.profile(name="concurrent", modes=Mode.RECORD)
    def work(value):
        barrier.wait(timeout=5)
        return value + 1

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(work, range(4))) == [1, 2, 3, 4]
    assert len(samples("concurrent")) == 4


def test_timing_callback_and_filters():
    ovpc.configure(modes=Mode.TIMING)
    observations = []

    @ovpc.profile(
        name="local",
        category="decorator.timing",
        modes=Mode.TIMING,
        on_timing=lambda name, elapsed: observations.append((name, elapsed)),
    )
    def work(*, value):
        return value

    assert ovpc.set_category_filter() == ovpc.OK
    assert work(value=42) == 42
    assert observations[-1][0] == "local" and observations[-1][1] >= 0
    assert not ovpc.is_initialized()
    try:
        assert ovpc.set_category_filter(Mode.TIMING, include=[]) == ovpc.OK
        assert work(value=43) == 43
        assert observations[-1] == ("local", None)
    finally:
        ovpc.set_category_filter()


def test_callbacks_do_not_mask_workload_exceptions(recording):
    calls = []

    @ovpc.profile(
        name="failure",
        modes=Mode.TIMING | Mode.RECORD,
        on_timing=lambda *args: calls.append(args),
    )
    def fails():
        raise LookupError("workload")

    with pytest.raises(LookupError, match="workload"):
        fails()
    assert not calls
    assert len(samples("failure")) == 1


def test_trace_mode_does_not_time_or_record(recording):
    @ovpc.profile(name="trace", modes=Mode.NVTX)
    def work():
        return 42

    assert work() == 42
    assert not samples("trace")


def test_callback_exception_after_cleanup(recording):
    def callback(*args):
        raise RuntimeError("callback")

    @ovpc.profile(name="callback", modes=Mode.TIMING | Mode.RECORD, on_timing=callback)
    def work():
        return 42

    with pytest.raises(RuntimeError, match="callback"):
        work()
    assert len(samples("callback")) == 1


@pytest.mark.parametrize("active", [False, True])
def test_reject_suspended_functions_only_when_enabled(active):
    ovpc.configure(modes=Mode.NVTX if active else 0)

    async def coroutine():
        pass

    def generator():
        yield 1

    async def async_generator():
        yield 1

    for function in [coroutine, generator, async_generator]:
        if active:
            with pytest.raises(TypeError, match="coroutine or generator"):
                ovpc.profile(function)
        else:
            assert ovpc.profile(function) is function


@pytest.mark.parametrize(
    "options, error",
    [
        ({"modes": Mode.TIMING}, ValueError),
        ({"modes": Mode.ALL}, ValueError),
        ({"on_timing": 1}, TypeError),
        ({"name": lambda: "lazy", "modes": Mode.NVTX}, TypeError),
        ({"modes": 8}, ValueError),
    ],
)
def test_invalid_options(options, error):
    ovpc.configure(modes=Mode.ALL)
    with pytest.raises(error):
        ovpc.profile(lambda: None, **options)


@pytest.mark.parametrize("configured", range(8))
@pytest.mark.parametrize("requested", range(8))
def test_mode_intersection_and_callback_selection(monkeypatch, configured, requested):
    regions, timings = [], []

    class Region:
        elapsed_seconds = 0.25

        def __init__(self, label, **options):
            regions.append(options["modes"])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    monkeypatch.setattr(_decorators, "Region", Region)
    ovpc.configure(modes=configured, on_timing=lambda *args: timings.append(args))

    def original(value):
        return value + 1

    decorated = ovpc.profile(original, modes=requested, name="matrix")
    effective = configured & requested
    assert (decorated is original) == (effective == 0)
    assert decorated(41) == 42
    assert regions == ([effective, effective] if effective else [])
    assert timings == ([("matrix", 0.25)] if effective & Mode.TIMING else [])


def test_global_callback_and_per_function_override():
    global_values, local_values = [], []
    ovpc.configure(
        modes=Mode.TIMING, on_timing=lambda *args: global_values.append(args)
    )

    @ovpc.profile(name="global")
    def first():
        return 1

    @ovpc.profile(
        name="local",
        modes=Mode.TIMING | Mode.NVTX,
        on_timing=lambda *args: local_values.append(args),
    )
    def second():
        return 2

    assert first() == 1 and second() == 2
    assert len(global_values) == len(local_values) == 1
    assert global_values[0][0] == "global" and global_values[0][1] >= 0
    assert local_values[0][0] == "local" and local_values[0][1] >= 0


def test_disjoint_modes_do_not_load_native():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import ctypes
import ctypes.util  # Preload the standard library's own libc lookup before guarding collector loads.

def fail(*args, **kwargs):
    raise AssertionError("native loading on disjoint modes")

ctypes.CDLL = fail
import ovperf_collector as ovpc
ovpc.configure(modes=ovpc.InstrumentationMode.NVTX)
def original(): return 42
result = ovpc.profile(original, modes=ovpc.InstrumentationMode.TIMING, category="never.registered")
assert result is original and result() == 42
from ovperf_collector import _binding
assert _binding._lib is None
""",
        ],
        check=True,
    )


def test_configuration_can_change_until_first_decoration():
    ovpc.configure(modes=Mode.TIMING)
    ovpc.configure(modes=0)

    def original():
        pass

    assert ovpc.profile(original) is original
    with pytest.raises(RuntimeError, match="frozen"):
        ovpc.configure(modes=Mode.NVTX)
    with pytest.raises(RuntimeError, match="frozen"):
        ovpc.configure(modes=0)


def test_failed_decoration_does_not_freeze_configuration():
    ovpc.configure(modes=Mode.TIMING)
    with pytest.raises(ValueError, match="on_timing"):
        ovpc.profile(lambda: None)
    ovpc.configure(modes=Mode.TIMING, on_timing=lambda *args: None)
    decorated = ovpc.profile(lambda: 42)
    assert decorated() == 42
    with pytest.raises(RuntimeError, match="frozen"):
        ovpc.configure()


def test_factory_reads_configuration_when_applied():
    decorator = ovpc.profile(modes=Mode.TIMING)
    values = []
    ovpc.configure(modes=Mode.TIMING, on_timing=lambda *args: values.append(args))
    decorated = decorator(lambda: 42)
    assert decorated() == 42
    assert len(values) == 1


@pytest.mark.parametrize(
    "options", [{"modes": 8}, {"modes": -1}, {"modes": "timing"}, {"on_timing": 1}]
)
def test_invalid_configuration_does_not_replace_previous(options):
    ovpc.configure(modes=Mode.NVTX)
    with pytest.raises((TypeError, ValueError)):
        ovpc.configure(**options)

    def original():
        return 42

    assert ovpc.profile(original, modes=Mode.TIMING) is original


def test_shutdown_does_not_reset_startup_configuration(recording):
    ovpc.profile(lambda: None, modes=0)
    ovpc.stop_collection()
    ovpc.shutdown()
    with pytest.raises(RuntimeError, match="frozen"):
        ovpc.configure()
