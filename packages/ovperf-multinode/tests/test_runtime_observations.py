# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import json

import pytest

from ovperf.multinode.measurements import (
    series_summary, clock_model, counter_window, NetworkUnavailable, ClockBound, InvalidMeasurement, coverage, distribution,
)

def document(values, timestamps=None, statuses=None):
    result = {"series": [{"name": "metric", "t": timestamps or list(range(len(values))), "v": values}]}
    if statuses:
        result["series"].append({"name": "metric.nvml_status_code", "t": statuses[0], "v": statuses[1]})
    return result


def test_failed_queries_and_sparse_gaps_are_excluded_from_resource_coverage():
    window = {"start_s": 100, "end_s": 105}
    series = document([10, 20, 30, 40], [0, 1, 4, 5])
    summary = series_summary(series, "metric", window, period=1, origin_s=100)
    assert summary["coverage"] == pytest.approx(.4)
    assert summary["mean"] == 25
    series = document([10, 20, 30, 40], statuses=([1.5], [999]))
    assert series_summary(series, "metric", {"start_s": 100, "end_s": 103}, period=1, origin_s=100)["coverage"] == pytest.approx(2 / 3)
    assert not series_summary(series, "metric", {"start_s": 104, "end_s": 103}, period=1, origin_s=100)["available"]


@pytest.mark.parametrize("observed", [["GPU-a"], ["GPU-b"], ["GPU-a", "GPU-a"]])
def test_gpu_reduction_preserves_identity_units_and_optional_metrics(tmp_path, observed):
    from ovperf.multinode.telemetry import reduce_resources

    artifact = tmp_path / "host/artifacts/gpu.json"
    artifact.parent.mkdir(parents=True)
    document = {"metadata": {"runtime.monotonic_origin_s": "100"},
                "sampling": {"metric_config": [{"name": "gpu.nvml_utilization_ratio", "hz": 1},
                                                {"name": "gpu.memory.used_bytes", "hz": 1}]},
                "gpu_devices": {"devices": [{"uuid": uuid, "series_prefix": "gpu.0"} for uuid in observed]},
                "series": [{"name": "gpu.0.nvml_utilization_ratio", "unit": "ratio", "t": [0, 1, 2], "v": [.25, .5, .75]},
                           {"name": "gpu.0.memory.used_bytes", "unit": "bytes", "t": [0, 1, 2], "v": [1e9, 2e9, 3e9]}]}
    artifact.write_text(json.dumps(document))
    args = (tmp_path, {"host": []}, {"host": [{"uuid": "GPU-a"}]}, {"clock_samples": [{}]}, "host", 100, 102, 1)
    if observed != ["GPU-a"]:
        with pytest.raises(ValueError, match="GPU inventory differs"):
            reduce_resources(*args)
        return
    hosts, observations, scalars, failures = reduce_resources(*args)
    assert failures == []
    assert scalars == {"device.host.GPU-a.active": (.5, "ratio"), "device.host.GPU-a.vram": (2e9, "bytes")}
    assert [series["points"] for series in hosts[0]["series"]] == [[[0, 25], [1, 50], [2, 75]], [[0, 1], [1, 2], [2, 3]]]
    assert not observations["device.host.GPU-a.temperature"]["available"]
    assert not observations["device.host.GPU-a.clock"]["available"]


def test_clock_offsets_are_not_treated_as_simultaneous_node_timestamps():
    m = {"a": {"controller_sent_s": 10, "node_s": 110.1, "controller_received_s": 10.2},
         "b": {"controller_sent_s": 12, "node_s": 1012.2, "controller_received_s": 12.4}}
    alignment = clock_model([m, m], "b", "a")  # b reads 900 s ahead of a: a = b - 900 s.
    assert (alignment["domain"], alignment["reference"], alignment["kind"]) == ("b", "a", "estimated")
    assert alignment["offset_ns"] == pytest.approx(-900e9)
    assert alignment["uncertainty_ns"] == pytest.approx(.3e9)
    assert clock_model([m], "a", "a")["uncertainty_ns"] == 0


def test_controller_fallback_places_drift_on_the_reference_clock():
    """Controller acknowledgements are timed by the controller, whose clock is unrelated to the reference's."""
    from ovperf.multinode.measurements import to_node

    def sample(t_ref, offset):
        controller = t_ref - 5e5  # The controller's monotonic clock reads 500000 s behind the reference host.
        return {"ref": {"controller_sent_s": controller - 1e-4, "node_s": t_ref, "controller_received_s": controller + 1e-4},
                "node": {"controller_sent_s": controller - 1e-4, "node_s": t_ref + offset, "controller_received_s": controller + 1e-4}}
    samples = [sample(1000 + 10 * i, 50 + 1e-5 * 10 * i) for i in range(8)]  # 10 ppm drift
    model = clock_model(samples, "node", "ref")
    assert abs(model["drift"] + 1e-5) < 1e-7  # The node runs fast: onto the reference, its time runs slower.
    assert abs(to_node(1070.0, model) - (1070.0 + 50 + 7e-4)) < 1e-3

def test_counter_window_brackets_real_acquisitions_and_rejects_resets():
    samples = [{"start_ns": i * 1_000_000_000, "end_ns": i * 1_000_000_000 + 1, "pid": 42, "pid_start_ticks": "2",
                "counters": {d: {"bytes": i * 100, "packets": i} for d in ("tx", "rx")}} for i in range(5)]
    result = counter_window(samples, 1.1, 2.9)
    assert result["counters"]["tx"]["bytes"] == 200
    assert result["window_boundary_uncertainty_s"] == pytest.approx(.1)
    with pytest.raises(NetworkUnavailable, match="bracket"):
        counter_window(samples, 1.1, 5)
    samples[2]["counters"]["tx"]["bytes"] = 0
    with pytest.raises(NetworkUnavailable, match="reset"):
        counter_window(samples, 1.1, 2.9)


def test_quantiles_retain_actual_population():
    a, b = [1] * 100, [100]
    assert distribution(a + b)["p99"] == 1
    assert (distribution(a)["p99"] + distribution(b)["p99"]) / 2 != distribution(a + b)["p99"]


def test_empty_population_is_unavailable():
    assert distribution([])["available"] is False


def test_nonfinite_population_is_rejected():
    with pytest.raises(InvalidMeasurement):
        distribution([float("nan")])


def test_alignment_bounds_do_not_subtract_different_host_clocks():
    bound = ClockBound.acknowledgement(sent_s=10, remote_s=900, received_s=10.02)
    assert bound.minimum_s == pytest.approx(889.98)
    assert bound.maximum_s == 890


def test_interval_coverage_unions_overlaps_and_excludes_gaps():
    assert coverage([(901, 901.5), (901.4, 902), (902.5, 903)], 901, 903) == .75


def test_clock_model_follows_linear_drift_and_widens_on_a_jump():
    from ovperf.multinode.measurements import clock_model, to_node, to_reference

    def sample(t, offset, half=1e-4):
        return {"ref": {"controller_sent_s": t, "node_s": t, "controller_received_s": t + 1e-7},
                "node": {"controller_sent_s": t - half, "node_s": t + offset, "controller_received_s": t + half}}
    # 10 ppm drift on a clock 1e6 s ahead: a constant shift would be 1.5 ms off at the end.
    steady = [sample(100 + 10 * i, 1e6 + 1e-5 * 10 * i) for i in range(16)]
    model = clock_model(steady, "node", "ref")
    assert model["basis"] == "ovperf clock samples (16, linear drift)" and abs(model["drift"] + 1e-5) < 1e-8
    assert model["uncertainty_ns"] < 2e5
    assert abs(to_reference(to_node(250.0, model), model) - 250.0) < 1e-9
    assert abs(to_node(250.0, model) - (250.0 + 1e6 + 1.5e-3)) < 2e-4
    jumped = steady[:8] + [sample(100 + 10 * i, 1e6 + 1e-5 * 10 * i + 2e-3) for i in range(8, 16)]
    assert clock_model(jumped, "node", "ref")["uncertainty_ns"] > 1e6  # A mid-run jump is visible, not hidden.
    assert clock_model(steady, "ref", "ref")["kind"] == "shared"
    assert clock_model(steady[:1], "node", "ref")["basis"] == "ovperf clock samples (1, constant)"
    assert "warning" not in model


def test_clock_model_row_is_the_exact_inverse_of_the_measured_line():
    """The fit is node = reference + offset + drift * (reference - origin); the row maps it back, YATP's way."""
    from ovperf.multinode.measurements import clock_model, to_node, to_reference

    offset, drift, origin = -2420.86, 2.5e-8, 1458902.78
    line = lambda t: t + offset + drift * (t - origin)

    def sample(t):
        return {"ref": {"controller_sent_s": t - 1e-5, "node_s": t, "controller_received_s": t + 1e-5},
                "node": {"controller_sent_s": t - 1e-5, "node_s": line(t), "controller_received_s": t + 1e-5}}
    row = clock_model([sample(origin + 10 * i) for i in range(6)], "node", "ref")
    assert {k: row[k] for k in ("domain", "reference", "kind", "samples", "basis")} == {
        "domain": "node", "reference": "ref", "kind": "estimated", "samples": 6, "basis": "ovperf clock samples (6, linear drift)"}
    assert isinstance(row["offset_ns"], int) and isinstance(row["origin_ns"], int) and isinstance(row["uncertainty_ns"], int)
    for t in (origin, origin + 25.5, origin + 60):
        local = line(t)
        assert abs(to_reference(local, row) - t) < 2e-9
        assert abs(to_node(t, row) - local) < 2e-9 and abs(to_node(to_reference(local, row), row) - local) < 2e-9
        ns = round(local * 1e9)  # YATP's own mapping, in integer nanoseconds.
        assert abs(ns + row["offset_ns"] + row["drift"] * (ns - row["origin_ns"]) - t * 1e9) < 1_000


def test_clock_model_widens_the_bound_when_a_host_stops_answering():
    from ovperf.multinode.measurements import MAX_CLOCK_DRIFT, clock_model

    def sample(t, answered=True):
        ref = {"controller_sent_s": t, "node_s": t, "controller_received_s": t + 1e-7}
        node = {"controller_sent_s": t - 1e-4, "node_s": t + 5.0, "controller_received_s": t + 1e-4}
        return {"ref": ref, "node": node if answered else None}
    # Answers for the first 100 s of a 1000 s run; the end edge is sampled without it.
    samples = [sample(10 * i, answered=i <= 10) for i in range(101)]
    model = clock_model(samples, "node", "ref")
    assert model["uncertainty_ns"] >= MAX_CLOCK_DRIFT * 900 * 1e9 and model["samples"] == 11
    assert model["warning"].startswith("node: clock samples stop 900 s before the end")


def test_clock_model_widens_the_bound_to_the_end_of_the_placed_interval():
    from ovperf.multinode.measurements import MAX_CLOCK_DRIFT, clock_model

    def sample(t):
        return {"ref": {"controller_sent_s": t, "node_s": t, "controller_received_s": t + 1e-7},
                "node": {"controller_sent_s": t - 1e-4, "node_s": t + 5.0, "controller_received_s": t + 1e-4}}
    # The final exchange failed: samples stop at 90 s, the measured window ends at 100 s.
    samples = [sample(10 * i) for i in range(10)]
    exact = clock_model(samples, "node", "ref")
    assert "warning" not in exact
    late = clock_model(samples, "node", "ref", until_s=100)
    assert late["uncertainty_ns"] == pytest.approx(exact["uncertainty_ns"] + MAX_CLOCK_DRIFT * 10 * 1e9, abs=1)
    assert late["warning"].startswith("node: clock samples stop 10 s before the end")
    assert "warning" not in clock_model(samples, "node", "ref", until_s=50)  # An interval inside the samples.
