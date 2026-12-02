# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from ovperf.multinode import verify

GPUS = ("GPU-00000000-0000-0000-0000-000000000001", "GPU-00000000-0000-0000-0000-000000000002")


def write_run(root: Path, *, rtf=(1.0, 1.02), outcome="passed", checks=True, components=True, cross_check=None,
              cross=None, coverage=1.0, min_coverage=None, spans=True, capture=True, links=1, truncated=0, kernels=("k1", "k2"),
              place=("h1", "h2"), gpu_users=GPUS) -> Path:
    """A stored ``demo`` run of ``len(rtf)`` repetitions: a driver on ``place[0]`` and a solver on ``place[1]``; h1
    holds two GPUs, of which the driver uses ``gpu_users``. Each repetition stores a timeline and a telemetry
    reduction, and its attempt records the hosts' ``kernels``."""
    base = root / "artifacts/test"
    base.mkdir(parents=True)
    rep = "demo.rep{rep}"
    measurement = {"real_time_factor": f"{rep}.rtf", **({"cross_check": cross_check} if cross_check else {})}
    topology = {"schema_version": 1, "sample": {"key": "sha256:demo"}, "setup": {"key": "sha256:setup"}, "mode": "Smoke",
                "diagnostic": False,
                "hosts": [{"id": "h1", "gpus": [{"id": gpu, "name": "Demo GPU"} for gpu in GPUS]}, {"id": "h2", "gpus": []}],
                "components": [{"id": role, "host": host, "gpu_ids": list(gpu_users) if role == "driver" else [],
                                "metrics": {"cpu_ratio": f"{rep}.{role}.cpu", "ram_bytes": f"{rep}.{role}.ram"}}
                               for role, host in (("driver", place[0]), ("solver", place[1]))],
                "measurement": measurement, "workload": {"checks": {"converged": f"{rep}.converged"}},
                "timelines": [{"repetition": n, "artifact": f"artifacts/test/demo-timeline-{n}.json"}
                              for n in range(1, len(rtf) + 1)]}
    (base / "benchmark-setup.json").write_text(json.dumps({"schema_version": 1, "topology": topology, "demo": {}}))
    values = {}
    for n, factor in enumerate(rtf, 1):
        values |= {f"demo.rep{n}.rtf": factor, f"demo.rep{n}.converged": checks if n == len(rtf) else True,
                   f"demo.rep{n}.driver.cpu": .5, f"demo.rep{n}.driver.ram": 2**30}
        if components or n < len(rtf):
            values |= {f"demo.rep{n}.solver.cpu": .25, f"demo.rep{n}.solver.ram": 2**29}
        if cross is not None:
            values[f"demo.rep{n}.sim_rtf"] = factor * cross
        duration = 1.0
        timeline = {"schema_version": 1, "repetition": n, "sample_key": "sha256:demo", "setup_key": "sha256:setup",
                    "mode": "Smoke", "diagnostic": False, "duration_s": duration,
                    "hosts": [{"id": "h1", "alignment": {"kind": "shared", "uncertainty_ns": 0},
                               "series": [{"id": "component.driver.cpu", "metric": "cpu", "period_s": .1,
                                           "points": [[.1, 50.0], [.2, None], [.3, 40.0]]}]}],
                    "steps": [{"index": 1, "start_s": 0.0, "end_s": .5, "time_s": .5, "duration_s": .5},
                              {"index": 2, "start_s": .5, "end_s": duration, "time_s": duration, "duration_s": .5}],
                    "warnings": []}
        if spans:
            timeline["spans"] = {"lanes": [{"id": "h1/driver/op", "host": "h1", "component": "driver"}], "spans": [],
                                 "links": {"spans": [[0, 1, 0]] * links},
                                 **({"capture_check": {"passed": capture is True, "problems": [] if capture is True else [capture]}}
                                    if capture is not None else {}),
                                 **({"truncated": truncated, "cut_at_s": .8} if truncated else {})}
        else:
            timeline["warnings"] = ["Span lanes need YATP: install the ovperf-multinode[yatp] extra."]
        (base / f"demo-timeline-{n}.json").write_text(json.dumps(timeline))
        observations = {"component.driver.cpu": {"available": True, "coverage": coverage},
                        "device.h1.GPU.vram": {"available": False, "coverage": 0, "unsupported": True}}
        (base / f"demo-telemetry-{n}.json").write_text(json.dumps({"observations": observations, "failures": [],
                                                                   **({"min_coverage": min_coverage} if min_coverage else {})}))
        (base / f"demo-rep-{n}").mkdir()
        (base / f"demo-rep-{n}/attempt.json").write_text(json.dumps(
            {"errors": [], "hosts": {host: {"kernel": kernel, "physical_identity": f"machine-{host}"}
                                     for host, kernel in zip(("h1", "h2"), kernels)}}))
    test = {"name": "test_demo", "outcome": outcome, "failure_reason": None if outcome == "passed" else "RuntimeError: boom",
            "metrics": [{"name": name, "value": value} for name, value in values.items()]}
    (root / "ovperf-report.json").write_text(json.dumps({"tests": [test]}))
    return root


def levels(result: dict, check: str) -> list[str]:
    return [f["level"] for f in result["findings"] if f["check"] == check]


def messages(result: dict, check: str, level: str) -> list[str]:
    return [f["message"] for f in result["findings"] if f["check"] == check and f["level"] == level]


def _edit_timeline(run: Path, change, rep: int = 1) -> None:
    path = run / f"artifacts/test/demo-timeline-{rep}.json"
    document = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document))


def test_a_clean_run_passes_every_check(tmp_path):
    result = verify.verify(write_run(tmp_path))
    assert result["passed"] and result["failures"] == 0 and result["warnings"] == 0
    assert {f["check"] for f in result["findings"]} == set(verify.CHECKS)
    assert levels(result, "cross_check") == ["info"] and "not declared" in messages(result, "cross_check", "info")[0]
    assert all(level in ("ok", "info") for f in result["findings"] for level in [f["level"]])


def test_a_failed_test_or_false_check_fails_the_outcome(tmp_path):
    result = verify.verify(write_run(tmp_path / "a", outcome="failed"))
    assert not result["passed"] and "boom" in messages(result, "outcome", "FAIL")[0]
    result = verify.verify(write_run(tmp_path / "b", checks=False))
    assert messages(result, "outcome", "FAIL") == ["check converged (demo.rep{rep}.converged) false in repetition 2"]


def test_a_component_without_observations_in_a_repetition_fails(tmp_path):
    result = verify.verify(write_run(tmp_path, components=False))
    assert not result["passed"]
    assert messages(result, "components", "FAIL") == ["solver: no CPU observation in repetition 2",
                                                      "solver: no RAM observation in repetition 2"]


def test_a_component_measured_per_container_is_not_a_missing_metric(tmp_path):
    run = write_run(tmp_path)
    setup = run / "artifacts/test/benchmark-setup.json"
    document = json.loads(setup.read_text())
    solver = document["topology"]["components"][1]
    del solver["metrics"]
    solver["cpu_scope"] = "measured per container (h2-cpu), not per service"
    setup.write_text(json.dumps(document))
    result = verify.verify(run)
    assert result["passed"] and messages(result, "components", "info") == [
        "measured elsewhere, as their cpu_scope says: solver"]
    # Without a scope saying where it is measured, a component naming no metric still fails.
    del solver["cpu_scope"]
    setup.write_text(json.dumps(document))
    assert "solver: the setup names no CPU metric" in messages(verify.verify(run), "components", "FAIL")


def test_collector_coverage_below_the_bar_fails_a_component(tmp_path):
    result = verify.verify(write_run(tmp_path, coverage=.7))
    assert not result["passed"]
    assert "component.driver.cpu covers 70.00%" in messages(result, "components", "FAIL")[0]


def test_collector_coverage_below_95_percent_fails_unless_the_run_relaxed_it(tmp_path):
    assert "component.driver.cpu covers 90.00%" in messages(verify.verify(write_run(tmp_path / "a", coverage=.9)),
                                                           "components", "FAIL")[0]
    # A recipe that relaxed the bar (reduce_resources(min_coverage=.8)) and recorded it: the band its reduction warned on.
    result = verify.verify(write_run(tmp_path / "b", coverage=.9, min_coverage=.8))
    assert result["passed"]
    assert "component.driver.cpu covers 90.00%" in messages(result, "components", "WARN")[0]


def test_a_declared_cross_check_must_agree_with_the_real_time_factor(tmp_path):
    declared = {"metric": "demo.rep{rep}.sim_rtf", "tolerance": .01}
    result = verify.verify(write_run(tmp_path / "a", cross_check=declared, cross=1.005))
    assert levels(result, "cross_check") == ["ok"]
    result = verify.verify(write_run(tmp_path / "b", cross_check=declared, cross=1.05))
    assert not result["passed"] and len(messages(result, "cross_check", "FAIL")) == 2
    assert "5.00% apart" in messages(result, "cross_check", "FAIL")[0]
    result = verify.verify(write_run(tmp_path / "c", cross_check=declared))
    assert messages(result, "cross_check", "FAIL")[0] == "repetition 1: demo.rep{rep}.sim_rtf not recorded"


@pytest.mark.parametrize("change, error", [
    # The last step completing past the timeline's end by under a nanosecond: the dashboard still rejects it.
    (lambda t: t.update(duration_s=1.0 - 1e-10), "step 2: invalid completed-step marker"),
    (lambda t: t["steps"][1].update(index=3), "step 2: invalid completed-step marker"),
    (lambda t: t["steps"][1].update(time_s=.5, end_s=.5, start_s=.4, duration_s=.1), "step 2: invalid completed-step marker"),
    (lambda t: t["steps"][1].update(start_s=.4), "step 2: invalid duration span"),
    (lambda t: t["steps"][1].update(duration_s=.4), "step 2: invalid duration span"),
    (lambda t: t["steps"][1].update(start_s=None), "step 2: invalid duration span"),
    (lambda t: t["hosts"][0]["series"][0]["points"].append([.25, 1.0]), "invalid point"),
    (lambda t: t["hosts"][0]["series"][0]["points"].append([1.5, 1.0]), "invalid point"),
    (lambda t: t["hosts"][0]["series"][0]["points"].append([.5, -1.0]), "invalid point"),
    (lambda t: t["hosts"][0]["series"][0].pop("period_s"), "invalid metric or period_s"),
    (lambda t: t["hosts"][0]["series"][0].update(unobserved=[{"from": 0, "to": 10**400}]), "invalid unobserved window"),
    (lambda t: t["hosts"][0]["alignment"].update(uncertainty_ns=5), "shared-clock alignment"),
    (lambda t: t["hosts"][0].update(id="h9"), "unknown or duplicate host"),
    (lambda t: t.update(sample_key="sha256:other"), "identity does not match"),
])
def test_timelines_are_held_to_the_dashboards_validation(tmp_path, change, error):
    run = write_run(tmp_path)
    _edit_timeline(run, change)
    result = verify.verify(run)
    assert not result["passed"]
    found = messages(result, "timelines", "FAIL")
    assert len(found) == 1 and "demo-timeline-1.json" in found[0] and error in found[0]


@pytest.mark.parametrize("case", json.loads((Path(__file__).parent / "fixtures/timeline-resource-cases.json").read_text()),
                         ids=lambda case: case["name"])
def test_cli_validates_timeline_resources(tmp_path, capsys, case):
    run = write_run(tmp_path)

    def apply_case(document):
        document["duration_s"] = 2
        document.update(case.get("timeline", {}))
        document["hosts"][0]["series"][0].update(case.get("series", {}))

    _edit_timeline(run, apply_case)
    assert verify.main([str(run), "--json"]) == (1 if "error" in case else 0)
    result = json.loads(capsys.readouterr().out)
    if "error" in case:
        failure, = messages(result, "timelines", "FAIL")
        assert "artifacts/test/demo-timeline-1.json" in failure and case["error"] in failure
    else:
        assert levels(result, "timelines") == ["ok"]


def test_an_older_clock_row_is_read_as_the_dashboard_converts_it(tmp_path):
    run = write_run(tmp_path)
    _edit_timeline(run, lambda t: t["hosts"][0].update(alignment={"kind": "estimated", "uncertainty_s": 2e-6, "offset_s": .1}))
    assert levels(verify.verify(run), "timelines") == ["ok"]


def test_a_host_without_components_and_an_unused_gpu_warn(tmp_path):
    result = verify.verify(write_run(tmp_path / "a", place=("h1", "h1"), gpu_users=GPUS[:1]))
    assert result["passed"]
    assert messages(result, "capacity", "WARN") == [f"host h1: 1 of 2 GPU(s) used by no component: {GPUS[1]}",
                                                    "host h2: no component placed on it"]
    assert levels(verify.verify(write_run(tmp_path / "b")), "capacity") == ["ok"]


def test_the_trace_needs_a_passed_capture_check_and_links(tmp_path):
    result = verify.verify(write_run(tmp_path / "a", capture="host h2 has no clock alignment"))
    assert "YATP capture check failed: host h2 has no clock alignment" in messages(result, "trace", "FAIL")[0]
    result = verify.verify(write_run(tmp_path / "b", links=0))
    assert messages(result, "trace", "FAIL") == ["repetition 1: YATP made no link between spans",
                                                 "repetition 2: YATP made no link between spans"]
    result = verify.verify(write_run(tmp_path / "c", truncated=40))
    assert result["passed"] and messages(result, "trace", "WARN")[0] == "repetition 1: 40 span(s) not kept, spans cut at 0.8 s"
    result = verify.verify(write_run(tmp_path / "d", spans=False))
    assert levels(result, "trace") == ["info"] and "YATP" in messages(result, "trace", "info")[0]


def test_a_wide_spread_between_repetitions_warns(tmp_path):
    result = verify.verify(write_run(tmp_path, rtf=(1.0, 1.2)))
    assert result["passed"] and "spread 18.2%" in messages(result, "spread", "WARN")[0]


def test_hosts_on_one_kernel_are_said_to_share_a_machine(tmp_path):
    result = verify.verify(write_run(tmp_path, kernels=("k1", "k1")))
    assert result["passed"]
    assert messages(result, "shared_node", "WARN") == ["hosts h1, h2 run on one machine (same kernel): "
                                                       "they share its CPUs, GPUs and clock"]


def test_main_prints_one_line_per_finding_and_exits_1_on_a_failure(tmp_path, capsys):
    run = write_run(tmp_path / "a")
    assert verify.main([str(run)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("ok   outcome:") and out[-1] == "ok a: 0 failure(s), 0 warning(s)"
    run = write_run(tmp_path / "b", checks=False)
    assert verify.main([str(run), "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["passed"] and result["failures"] == 1


def test_traffic_series_are_read_as_the_dashboards_normalize_traffic_reads_them():
    series = {"schema_version": 1, "bin_s": .5, "measured_by": "ebpf",
              "edges": [{"source": "a", "target": "b", "protocol": "udp", "bytes": [1, -2, None, "3", float("inf"), 4.5]},
                        {"source": "a", "target": "c", "protocol": "sctp", "bytes": []},
                        {"source": "a", "target": 7, "bytes": []}, None, {"source": "a", "target": "b"}]}
    assert verify.normalize_traffic(series) == {
        "bin_s": .5, "measured_by": "ebpf",
        "edges": [{"source": "a", "target": "b", "protocol": "udp", "bytes": [1, 0, 0, 0, 0, 4.5]},
                  {"source": "a", "target": "c", "bytes": []}]}
    # Older series (no protocol, no tool) load unchanged.
    assert verify.normalize_traffic({"schema_version": 1, "bin_s": 1, "edges": []}) == {"bin_s": 1, "edges": []}
    for bad in ({**series, "schema_version": True}, {**series, "schema_version": 2}, {**series, "bin_s": 0},
                {**series, "bin_s": "1"}, {**series, "edges": {}}, [], None):
        with pytest.raises(ValueError, match="Invalid traffic series"):
            verify.normalize_traffic(bad)


def _write_traffic(run: Path, reduced: dict | None = None, series: dict | None = None) -> None:
    base = run / "artifacts/test"
    if reduced is not None:
        (base / "demo-tcp-1.json").write_text(json.dumps(reduced))
    if series is not None:
        (base / "demo-traffic-1.json").write_text(json.dumps(series))


EBPF_HOSTS = {host: {"links": "ebpf", "reason": None, "totals": "interface counters", "shared_memory": "on"}
              for host in ("h1", "h2")}


def test_traffic_measured_by_ebpf_without_a_warning_is_ok_and_names_its_tools(tmp_path):
    run = write_run(tmp_path)
    note = "host h1: 476.1 MB of other host traffic, outside the release (k3s@server.service 390.5 MB)"
    _write_traffic(run, {"pairs": [], "failures": [], "warnings": [], "notes": [note], "traffic_sources": EBPF_HOSTS,
                         "cross_check": {"verdict": "pass", "hosts": {}}},
                   {"schema_version": 1, "bin_s": .5, "edges": [{"source": "driver", "target": "solver", "bytes": [1]}]})
    result = verify.verify(run)
    assert result["passed"] and result["warnings"] == 0
    # The host's traffic outside the release is said, never warned about.
    assert messages(result, "traffic", "info") == [f"repetition 1: {note}"]
    assert messages(result, "traffic", "ok") == [
        "1 traffic reduction(s) without a warning; Links: eBPF (TCP + UDP) · Totals: interface counters · "
        "Shared memory: on; cross-check pass"]


def test_traffic_warnings_never_fail_the_run(tmp_path):
    run = write_run(tmp_path)
    hosts = {**EBPF_HOSTS, "h2": {"links": "sock_diag", "reason": "no passwordless sudo", "totals": "interface counters",
                                  "shared_memory": "on"}}
    _write_traffic(run, {"pairs": [], "traffic_sources": hosts, "cross_check": {"verdict": "inconclusive", "hosts": {}},
                         "failures": ["host h1: 2 unreadable processes"],
                         "warnings": ["h2: eBPF unavailable (no passwordless sudo); links from the TCP sampler (TCP only, "
                                      "UDP not measured)", "host h1: 3 packets not counted (flow map full, 900 B)"]},
                   {"schema_version": 2, "bin_s": .5, "edges": []})
    result = verify.verify(run)
    assert result["passed"] and levels(result, "traffic").count("FAIL") == 0
    warned = messages(result, "traffic", "WARN")
    assert any("demo-traffic-1.json: the dashboard rejects it" in m for m in warned)
    assert "repetition 1: host h1: 2 unreadable processes" in warned
    assert any(m.startswith("repetition 1: h2: eBPF unavailable (no passwordless sudo)") for m in warned)
    assert any("flow map full" in m for m in warned)
    info = messages(result, "traffic", "info")
    assert any("cross-check inconclusive" in m for m in info)
    assert info[-1].startswith("Links: eBPF (TCP + UDP) on h1; TCP sampler (TCP only) on h2 · eBPF unavailable on h2")


def test_a_host_the_run_asked_not_to_trace_is_said_not_warned(tmp_path):
    run = write_run(tmp_path)
    off = {host: {"links": "sock_diag", "reason": "not requested", "totals": "interface counters", "shared_memory": "off"}
           for host in ("h1", "h2")}
    _write_traffic(run, {"pairs": [], "failures": [], "warnings": [], "traffic_sources": off})
    result = verify.verify(run)
    assert levels(result, "traffic") == ["info", "ok"]
    assert "eBPF off on h1, h2" in messages(result, "traffic", "info")[0]
    # Turned off with Measure(flows=False): the same choice, said the same way.
    turned = {host: {**record, "reason": "turned off (Measure(flows=False))"} for host, record in off.items()}
    _write_traffic(run, {"pairs": [], "failures": [], "warnings": [], "traffic_sources": turned})
    result = verify.verify(run)
    assert levels(result, "traffic") == ["info", "ok"]
    assert "eBPF off on h1, h2" in messages(result, "traffic", "info")[0]
    assert "eBPF off on h1, h2" in messages(result, "traffic", "ok")[0]
    # The record's ``ebpf`` field decides, whatever its reason's wording; a field saying unavailable is no choice.
    said = {"h1": {**off["h1"], "ebpf": "off", "reason": "skipped"}, "h2": {**off["h2"], "ebpf": "unavailable"}}
    _write_traffic(run, {"pairs": [], "failures": [], "warnings": [], "traffic_sources": said})
    result = verify.verify(run)
    assert "eBPF off on h1:" in messages(result, "traffic", "info")[0]
