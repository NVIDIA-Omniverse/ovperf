# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Region behavior across timing, collection, category policy, and languages."""
import ctypes
import time

import pytest

import ovperf_collector as ovpc
from ovperf_collector import _binding

Mode = ovpc.InstrumentationMode


@pytest.fixture(autouse=True)
def clean_instrumentation():
    ovpc.shutdown()
    assert ovpc.set_category_filter() == ovpc.OK
    yield
    ovpc.shutdown()
    assert ovpc.set_category_filter() == ovpc.OK


def prepare(*, collect=True, nvtx=False):
    assert ovpc.init(gpu=False, nvtx=nvtx, metrics={"*": False}) == ovpc.OK
    if collect:
        assert ovpc.start_collection() == ovpc.OK


def samples(name):
    return next((series["v"] for series in ovpc.run()["series"]
                 if series["name"] == f"scope.{name}.duration_ms"), [])


@pytest.mark.parametrize("requested", range(8))
@pytest.mark.parametrize("collect", [False, True])
@pytest.mark.parametrize("nvtx", [False, True])
def test_modes(requested, collect, nvtx):
    prepare(collect=collect, nvtx=nvtx)
    with ovpc.region("combination", modes=requested) as zone:
        assert zone.elapsed_seconds is None
    expected = requested
    if not collect:
        expected &= ~Mode.RECORD
    if not nvtx:
        expected &= ~Mode.NVTX
    if expected & Mode.RECORD:
        expected |= Mode.TIMING
    assert zone.modes == expected
    assert (zone.elapsed_seconds is not None) == bool(expected & Mode.TIMING)
    assert samples("combination") == ([zone.elapsed_seconds * 1000] if expected & Mode.RECORD else [])
    assert zone.end() == zone.elapsed_seconds
    assert ovpc.is_collecting() is collect


def test_timing_without_initialization():
    with ovpc.region("local", modes=Mode.TIMING) as zone:
        time.sleep(0.001)
    assert zone.elapsed_seconds > 0
    assert not ovpc.is_initialized()


def test_native_and_python_share_categories_and_filters():
    category = ovpc.Category("python.library.A")
    assert category.id == _binding.lib.ovpc_category_register(b"python.library.A")
    result = _binding.lib.ovpc_category_set_filter(Mode.NVTX, b"python.library.A", None)
    assert result.status == ovpc.OK
    other = ovpc.Category("python.library.C")
    assert other.enabled_modes == Mode.TIMING | Mode.RECORD
    assert ovpc.set_category_filter(Mode.RECORD, include=[]) == ovpc.OK
    assert _binding.lib.ovpc_category_enabled_modes(category.id) == Mode.TIMING | Mode.NVTX
    assert ovpc.Category("python.library.A.physics").enabled_modes == Mode.TIMING | Mode.NVTX
    assert ovpc.Category("python.library.AA").enabled_modes == Mode.TIMING


def test_record_and_nvtx_filters_are_independent():
    prepare(nvtx=True)
    assert ovpc.set_category_filter(Mode.NVTX, include=["library.A", "library.B", "library.D"]) == ovpc.OK
    for name in ["library.A", "library.B", "library.C", "library.D"]:
        with ovpc.region(name, category=ovpc.Category(name)) as zone:
            pass
        assert bool(zone.modes & Mode.NVTX) is (name != "library.C")
        assert len(samples(name)) == 1
    assert ovpc.set_category_filter(Mode.RECORD, exclude=["library.C"]) == ovpc.OK
    with ovpc.region("filtered_record", category=ovpc.Category("library.C")) as zone:
        pass
    assert zone.modes == Mode.TIMING
    assert not samples("filtered_record")
    assert ovpc.set_category_filter(Mode.TIMING, include=[]) == ovpc.OK
    with ovpc.region("record_implies_time", category=ovpc.Category("library.A")) as zone:
        pass
    assert zone.elapsed_seconds is not None
    assert len(samples("record_implies_time")) == 1


def test_disabled_name_is_lazy_and_policy_is_evaluated_at_entry():
    calls = []
    category = ovpc.Category("lazy.python")
    zone = ovpc.region(lambda: calls.append(1) or "lazy", category=category)
    assert ovpc.set_category_filter(include=[]) == ovpc.OK
    with zone:
        pass
    assert not calls and zone.modes == 0
    prepare()
    assert ovpc.set_category_filter() == ovpc.OK
    with zone:
        assert ovpc.set_category_filter(include=[]) == ovpc.OK
    assert calls == [1]
    assert len(samples("lazy")) == 1
    with zone:
        pass
    assert calls == [1]


def test_exception_end_reentry_and_reuse():
    prepare()
    zone = ovpc.region("exception")
    with pytest.raises(LookupError), zone:
        with pytest.raises(RuntimeError, match="already active"):
            zone.__enter__()
        raise LookupError("work failed")
    assert len(samples("exception")) == 1
    assert zone.end() == zone.elapsed_seconds
    with zone:
        pass
    assert len(samples("exception")) == 2


def test_explicitly_disabled_region_does_not_evaluate_failing_label():
    prepare()
    with ovpc.region(lambda: (_ for _ in ()).throw(ValueError("label failed")), modes=0):
        pass


def test_recording_lifecycle_does_not_attach_old_samples_to_new_run():
    prepare()
    with ovpc.region("old_recording") as old:
        assert ovpc.stop_collection() == ovpc.OK
        assert ovpc.start_collection() == ovpc.OK
        time.sleep(0.001)
    assert old.elapsed_seconds > 0
    assert not samples("old_recording")
    with ovpc.region("old_runtime") as retired:
        assert ovpc.shutdown() == ovpc.OK
        prepare(collect=False)
        time.sleep(0.001)
    assert retired.elapsed_seconds > 0
    assert not samples("old_runtime")
    assert not ovpc.is_collecting()


@pytest.mark.parametrize("name", ["", ".A", "A.", "A..B", "A B", "A*", "A\0B", "é", "a" * 128])
def test_invalid_category(name):
    with pytest.raises(ValueError):
        ovpc.Category(name)


@pytest.mark.parametrize("patterns", ["A,", ",A", "A,,B", "A.*", "a" * 128])
def test_invalid_filter_does_not_change_previous_policy(patterns):
    category = ovpc.Category("valid.category")
    assert ovpc.set_category_filter(Mode.NVTX, include=[]) == ovpc.OK
    before = category.enabled_modes
    assert ovpc.set_category_filter(Mode.NVTX, include=patterns) == ovpc.API_ERROR_INVALID_ARGUMENT
    assert category.enabled_modes == before


@pytest.mark.parametrize("modes", [-1, 8, 0x100000000, "timing"])
def test_invalid_mode_does_not_truncate(modes):
    with pytest.raises(ValueError):
        ovpc.region("work", modes=modes)
    with pytest.raises(ValueError):
        ovpc.set_category_filter(modes)


def test_unsupported_platform_reports_unavailable(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(_binding, "SUPPORTED", False)
        with pytest.raises(RuntimeError, match="native collector"):
            with ovpc.region("work"):
                pass


def test_region_struct_layout_matches_native_fields():
    # Both C-side region updates and returned doubles must reach Python. This
    # also detects mismatched ctypes structure offsets without hardcoded sizes.
    state = _binding.lib.ovpc_region_begin(0, b"native-call", Mode.TIMING, 0, 0)
    assert state.active == 1 and state.modes == Mode.TIMING
    elapsed = _binding.lib.ovpc_region_end(ctypes.byref(state))
    assert state.active == 0 and state.elapsed == elapsed


def test_older_runtime_keeps_legacy_apis_and_reports_missing_new_feature(monkeypatch):
    actual = _binding._ensure()

    class OlderRuntime:
        def __getattr__(self, name):
            if name in _binding._INSTRUMENTATION_SYMBOLS:
                raise AttributeError(name)
            return getattr(actual, name)

    older = OlderRuntime()
    _binding._declare(older)
    with monkeypatch.context() as patch:
        patch.setattr(_binding, "_lib", older)
        assert not ovpc.is_initialized()
        with pytest.raises(ImportError, match="instrumentation support"):
            ovpc.Category("needs.new.native.api")


@pytest.fixture
def native_calls(monkeypatch):
    actual = _binding._ensure()
    calls = []

    class ObservedRuntime:
        def __getattr__(self, name):
            function = getattr(actual, name)
            if not name.startswith("ovpc_region_"):
                return function

            def observed(*args):
                calls.append(name)
                return function(*args)
            return observed

    monkeypatch.setattr(_binding, "_lib", ObservedRuntime())
    return calls


@pytest.mark.parametrize("lazy", [False, True])
def test_disabled_region_uses_one_native_call_and_no_end(native_calls, lazy):
    assert ovpc.set_category_filter(include=[]) == ovpc.OK
    label = (lambda: pytest.fail("disabled label was evaluated")) if lazy else "fixed"
    zone = ovpc.Region(label)
    with zone:
        with pytest.raises(RuntimeError, match="already active"):
            zone.__enter__()
    assert zone.end() is None and zone.modes == 0
    expected = "ovpc_region_enabled_modes" if lazy else "ovpc_region_begin_into"
    assert native_calls == [expected]


def test_fixed_region_reuses_state_and_encoding_and_resolves_functions_once(native_calls):
    prepare()
    zone = ovpc.Region("reused-é", modes=Mode.RECORD)
    for _ in range(2):
        with zone:
            assert zone.elapsed_seconds is None
        assert zone.end() == zone.elapsed_seconds
        if _ == 0:
            state, pointer, label = zone._state, zone._pointer, zone._label
        else:
            assert zone._state is state and zone._pointer is pointer and zone._label is label
    assert native_calls == ["ovpc_region_begin_into", "ovpc_region_end"] * 2
    assert len(samples("reused-é")) == 2
    assert ovpc.set_category_filter(include=[]) == ovpc.OK
    with zone:
        pass
    assert zone.elapsed_seconds is None and zone.modes == 0
    assert zone._state is state
    assert len(samples("reused-é")) == 2


def test_lazy_begin_rechecks_policy_after_label_callback(native_calls):
    prepare()

    def label():
        assert ovpc.set_category_filter(include=[]) == ovpc.OK
        return "disabled_by_label"

    with ovpc.Region(label, modes=Mode.RECORD) as zone:
        pass
    assert zone.modes == 0 and zone.elapsed_seconds is None
    assert not samples("disabled_by_label")
    assert native_calls == ["ovpc_region_enabled_modes", "ovpc_region_begin_into"]


@pytest.mark.parametrize("change", ["filter", "stop"])
@pytest.mark.parametrize("requested", [Mode.RECORD, Mode.RECORD | Mode.TIMING])
def test_lazy_callback_does_not_enable_unrequested_timing(change, requested):
    prepare()

    def label():
        if change == "filter":
            assert ovpc.set_category_filter(Mode.RECORD, include=[]) == ovpc.OK
        else:
            assert ovpc.stop_collection() == ovpc.OK
        return "changed_during_label"

    with ovpc.Region(label, modes=requested) as zone:
        pass
    expected = requested & Mode.TIMING
    assert zone.modes == expected
    assert (zone.elapsed_seconds is not None) == bool(expected)
    assert not samples("changed_during_label")


def test_lazy_label_exception_leaves_reusable_region_idle():
    prepare()
    labels = iter([None, "valid_after_error"])
    zone = ovpc.Region(lambda: next(labels))
    with pytest.raises(ValueError, match="string"):
        zone.__enter__()
    with zone:
        pass
    assert len(samples("valid_after_error")) == 1


def test_lazy_label_cannot_reenter_its_region():
    prepare()
    calls = 0

    def label():
        nonlocal calls
        calls += 1
        if calls == 1:
            with pytest.raises(RuntimeError, match="already active"):
                zone.__enter__()
        return "callback_reentry"

    zone = ovpc.Region(label, modes=Mode.RECORD)
    with zone:
        pass
    assert calls == 1
    assert len(samples("callback_reentry")) == 1


def test_lazy_label_cannot_end_its_region_before_begin():
    prepare()

    def label():
        with pytest.raises(RuntimeError, match="label"):
            zone.end()
        with pytest.raises(RuntimeError, match="already active"):
            zone.__enter__()
        return "callback_end"

    zone = ovpc.Region(label, modes=Mode.RECORD)
    with zone:
        pass
    assert len(samples("callback_end")) == 1


def test_label_validation_time_is_explicit():
    with pytest.raises(ValueError, match="NUL"):
        ovpc.Region("invalid\0label")
    lazy = ovpc.Region(lambda: "invalid\0label", modes=0)
    with lazy:
        pass
    with pytest.raises(ValueError, match="NUL"):
        with ovpc.Region(lambda: "invalid\0label", modes=Mode.TIMING):
            pass


def test_cached_region_api_does_not_hide_older_runtime_error(monkeypatch):
    with ovpc.Region("load_current", modes=Mode.TIMING):
        pass
    actual = _binding._ensure()

    class OlderRuntime:
        def __getattr__(self, name):
            if name == "ovpc_region_begin_into":
                raise AttributeError(name)
            return getattr(actual, name)

    with monkeypatch.context() as patch:
        patch.setattr(_binding, "_lib", OlderRuntime())
        with pytest.raises(ImportError, match="instrumentation support"):
            with ovpc.Region("old_runtime"):
                pass
    with ovpc.Region("restored_runtime", modes=Mode.TIMING) as zone:
        pass
    assert zone.elapsed_seconds is not None
