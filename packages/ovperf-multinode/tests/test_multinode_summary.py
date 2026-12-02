# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import stat
from pathlib import Path

import pytest

from ovperf.multinode import summary
from ovperf.multinode.spans import chunk_waterfall, pack_waterfall

GPU = "GPU-00000000-0000-0000-0000-000000000001"


def write_run(root: Path, *, reps=(4.0, 4.2, 4.4), outcome="passed", metrics=True, spans=True, errors=(), chunked=False,
              scale=None, converged=True, waterfall="rows") -> Path:
    """A stored ``demo`` run: a driver and a viewer on h1 (8 cores, one GPU), two solvers on h2 (4 cores).

    ``waterfall`` stores the step breakdowns as ``rows`` (timelines linked before the packed encoding), ``packed``
    or ``chunked`` (packed, two steps per chunk artifact)."""
    base = root / "artifacts/test"
    base.mkdir(parents=True)
    rep = "demo.rep{rep}"
    components = [{"id": role, "host": host, "gpu_ids": [GPU] if role == "viewer" else [], "image": "sha256:" + "ab" * 32,
                   **({"metrics": {"cpu_ratio": f"{rep}.{role}.cpu", "ram_bytes": f"{rep}.{role}.ram"}} if metrics else {})}
                  for role, host in (("driver", "h1"), ("viewer", "h1"), ("solver-0", "h2"), ("solver-1", "h2"))]
    topology = {"schema_version": 1, "sample": {"key": "sha256:demo", "label": "Demo · 2 solvers"},
                "setup": {"key": "sha256:setup", "label": "two hosts"},
                "hosts": [{"id": "h1", "cpu_model": "Fast CPU", "logical_cores": 8, "ram_bytes": 2**34,
                           "gpus": [{"id": GPU, "name": "Demo GPU",
                                     "metrics": {"utilization_ratio": f"{rep}.gpu.active", "memory_bytes": f"{rep}.gpu.vram"}}]},
                          {"id": "h2", "cpu_model": "Slow CPU", "logical_cores": 4, "ram_bytes": 2**33, "gpus": []}],
                "components": components,
                "connections": [{"id": "solver-0_rx", "source": "solver-0", "target": "driver",
                                 "metrics": {"network_MB_per_s": f"{rep}.net.solver-0.MB_per_s"}}] if metrics else [],
                "measurement": {"steps_per_s": f"{rep}.hz", "real_time_factor": f"{rep}.rtf", "correctness": "demo.correct"},
                "workload": {**({"scale": scale} if scale else {}), "checks": {"converged": f"{rep}.converged"}},
                "timelines": [{"repetition": 1, "artifact": "artifacts/test/demo-timeline-1.json"}] if spans is not None else []}
    (base / "benchmark-setup.json").write_text(json.dumps({"schema_version": 1, "topology": topology, "demo": {}}))
    values = {"demo.correct": True}
    for number, hz in enumerate(reps if outcome == "passed" else (), 1):
        values |= {f"demo.rep{number}.hz": hz, f"demo.rep{number}.rtf": hz / 60,
                   f"demo.rep{number}.converged": converged if number == len(reps) else True}
        if metrics:
            values |= {f"demo.rep{number}.driver.cpu": .125, f"demo.rep{number}.viewer.cpu": .5,
                       f"demo.rep{number}.solver-0.cpu": .5, f"demo.rep{number}.solver-1.cpu": .45,
                       f"demo.rep{number}.driver.ram": 2**30, f"demo.rep{number}.gpu.active": .95,
                       f"demo.rep{number}.gpu.vram": 2**31, f"demo.rep{number}.net.solver-0.MB_per_s": 3.0}
    test = {"outcome": outcome, "failure_reason": None if outcome == "passed" else "RuntimeError: Incomplete demo telemetry",
            "metrics": [{"name": name, "value": value} for name, value in values.items()]}
    (root / "ovperf-report.json").write_text(json.dumps({"created_at": "2026-01-01T00:00:00Z", "tests": [test]}))
    (base / "demo-rep-1").mkdir()
    (base / "demo-rep-1/attempt.json").write_text(json.dumps({"errors": list(errors)}))
    if spans is None:
        return root
    timeline = {"steps": [], "warnings": []}
    if spans:
        lanes = [{"id": f"{host}/{role}/op", "host": host, "component": role, "producer": "op"}
                 for host, role in (("h1", "driver"), ("h2", "solver-0"), ("h2", "solver-1"))]
        # A driver -> solver-0 call across nodes, a solver-1 -> solver-0 call within h2.
        rows, links = [[0, 0, 0.0, .1], [1, 0, 0.0, .05], [2, 0, .1, .1], [1, 0, .1, .05]], [[0, 1, 0], [2, 3, 0]]
        steps = {"1": [[0, .01, "local", "h1 · driver", "Step", ""], [.01, .07, "remote", "h2 · solver-0", "Solve", ""],
                       [.07, .1, "wait", "", "acknowledgement", ""]],
                 "2": [[0, .01, "local", "h1 · driver", "Step", ""], [.01, .05, "remote", "h2 · solver-1", "Solve", ""],
                       [.05, .06, "gap", "", "", "unprofiled"]],
                 "3": [[0, .02, "local", "h1 · driver", "Step", ""], [.02, .09, "remote", "h2 · solver-0", "Solve", ""]]}
        phases = {"1": {"phases": [{"latest": "solver-0"}, {"latest": "solver-1"}]}, "2": {"phases": [{"latest": "solver-0"}]}}
        timeline["spans"] = {"lanes": lanes, "names": ["Op"], "links": {"evidence": ["observed"], "spans": links}, "spans": rows,
                             "waterfall": {"steps": steps}, "phases": {"steps": phases}}
        if waterfall != "rows":
            timeline["spans"]["waterfall"] = {"source": "test", **pack_waterfall(steps)}
        if waterfall == "chunked":
            index, parts = chunk_waterfall(timeline["spans"]["waterfall"], size=4)
            for number, (entry, part) in enumerate(zip(index["chunks"], parts), 1):
                (base / f"demo-waterfall-1-{number}.json").write_text(json.dumps(part))
                entry["artifact"] = f"artifacts/test/demo-waterfall-1-{number}.json"
            timeline["spans"]["waterfall"] = index
        if chunked:
            for number, part in enumerate(([rows[:2], [[0, 1, 0]]], [rows[2:], [[0, 1, 0]]]), 1):
                (base / f"demo-spans-1-{number}.json").write_text(json.dumps({"spans": part[0], "links": {"spans": part[1]}}))
            timeline["spans"] |= {"spans": [], "links": {"evidence": ["observed"], "spans": []}, "cross_chunk_links": 1,
                                  "chunks": [{"artifact": f"artifacts/test/demo-spans-1-{n}.json"} for n in (1, 2)]}
    else:
        timeline["warnings"] = ["Span lanes need YATP: install the ovperf-multinode[yatp] extra."]
    (base / "demo-timeline-1.json").write_text(json.dumps(timeline))
    return root


def test_summary_assembles_each_section_from_its_source(tmp_path):
    result = summary.summarize(write_run(tmp_path))
    assert result["schema_version"] == summary.SCHEMA_VERSION and result["run"]["sample"] == "demo"
    shape = result["shape"]
    assert shape["nodes"]["h2"] == {"cpu": "Slow CPU", "cores": 4, "ram_gib": 8, "gpus": []}
    assert "own allowance" in shape["cpu_budget"]
    workload = result["workload"]
    assert workload["passed"] and workload["label"] == "Demo · 2 solvers" and "failure" not in workload
    assert workload["checks"] == {"converged": True, "correctness": True} and workload["failed_checks"] == []
    assert "sample key" in workload["scale_not_recorded"]
    speed = result["speed"]
    assert speed["repetitions"] == 3 and speed["steps_per_s"] == {"mean": 4.2, "values": [4.0, 4.2, 4.4], "spread": .09524}
    assert speed["step_ms"]["values"] == [250.0, 238.1, 227.3] and "loading_s" not in speed
    resources = result["resources"]
    # No allowance recorded and no CPU quota: the ratios are taken of the node's logical cores, as before.
    assert resources["nodes"]["h2"] == {"capacity_cores": 4, "capacity_basis": "logical_cores, no CPU quota recorded",
                                        "cpu_cores": 3.8, "cpu_share": .95}
    assert resources["nodes"]["h1"]["gpus"] == {"0": {"utilization": .95, "memory_gib": 2.0}}
    assert resources["saturated"] == ["h1 GPU 0", "h2 CPU"]
    bottleneck = result["bottleneck"]
    assert bottleneck["steps"] == 3 and bottleneck["critical_path_ms"] == 83.33
    assert bottleneck["wait_share"] == .12 and bottleneck["unprofiled_share"] == .04
    assert bottleneck["waits_ms"] == {"acknowledgement": 10.0}
    assert bottleneck["operations_ms"] == {"solver-0 · Solve": 43.33, "driver · Step": 13.33, "solver-1 · Solve": 13.33}
    traffic = result["traffic"]
    assert traffic["calls"] == [{"from": "driver", "to": "solver-0", "calls": 1, "cross_node": True},
                                {"from": "solver-1", "to": "solver-0", "calls": 1, "cross_node": False}]
    assert traffic["cross_node_calls"] == .5 and traffic["cross_node_bytes"] == 1.0
    assert traffic["bytes"] == [{"from": "solver-0", "to": "driver", "MB_per_s": 3.0, "cross_node": True,
                                 "measured_by": "interface counters"}]
    assert all(result[name]["source"] for name in summary.SECTIONS)
    assert result["files"]["timelines"] == ["artifacts/test/demo-timeline-1.json"]
    assert result["files"]["attempts"] == ["artifacts/test/demo-rep-1/attempt.json"]


def test_many_files_of_one_kind_are_counted_per_directory(tmp_path):
    run = write_run(tmp_path, spans=None)
    for index in range(summary.LISTED + 1):
        (run / f"artifacts/test/demo-rep-1/{'a' if index % 2 else 'b'}").mkdir(exist_ok=True)
        (run / f"artifacts/test/demo-rep-1/{'a' if index % 2 else 'b'}/{index}_stdout.txt").write_text("")
    logs = summary.summarize(run)["files"]["logs"]
    assert logs == {"total": 21, "per_directory": {"artifacts/test/demo-rep-1/b": 11, "artifacts/test/demo-rep-1/a": 10}}


def test_roles_join_placement_resources_and_critical_path_heaviest_first(tmp_path):
    roles = summary.summarize(write_run(tmp_path))["roles"]
    assert list(roles) == ["solver-0", "solver-1", "driver", "viewer"]  # Ties on the critical path: the busier first.
    assert roles["solver-0"] == {"node": "h2", "gpus": [], "image": "sha256:" + "ab" * 6, "cpu_cores": 2.0,
                                 "critical_path_ms": 43.33, "critical_steps": .6667, "last_in_phase": .6667}
    assert roles["driver"] == {"node": "h1", "gpus": [], "image": "sha256:" + "ab" * 6, "cpu_cores": 1.0, "ram_gib": 1.0,
                               "critical_path_ms": 13.33, "critical_steps": 0.0}
    assert roles["viewer"]["gpus"] == ["h1:0"] and "critical_path_ms" not in roles["viewer"]


def test_the_headline_states_the_bottleneck_and_what_is_saturated(tmp_path):
    result = summary.summarize(write_run(tmp_path))
    assert result["headline"] == [
        "real-time factor 0.07, 4.2 steps/s (238.5 ms/step) over 3 repetitions, spread 10%",
        "solver-0 (h2) dominates the critical path in 67% of steps: 43.33 of 83.33 ms per step",
        "heaviest operation on the critical path: solver-0 · Solve (43.33 ms/step)",
        "solver-0 keeps 2 cores busy; its node h2 is at 95% CPU of 4 logical CPUs (no CPU quota recorded)",
        "waiting is 12% of the critical path (most: acknowledgement, 10 ms/step); 4% is unprofiled",
        "saturated: h1 GPU 0, h2 CPU",
        "50% of calls between roles cross nodes"]
    text = summary.text(result)
    assert text.splitlines()[0] == f"{tmp_path.name} · Demo · 2 solvers · passed · checks: converged passed, correctness passed"
    assert "Roles (heaviest on the critical path first)" in text and "  solver-0 · Solve  43.33" in text
    plain = summary.summarize(write_run(tmp_path / "plain", spans=False))
    assert ("busiest role by CPU: viewer on h1, 4 cores; without a critical path this does not say which role holds "
            "the step back") in plain["headline"]
    assert plain["headline"][-1].startswith("no bottleneck: no span source")


def test_image_digests_are_shortened_and_tags_kept():
    digest = "sha256:" + "ab" * 32
    assert summary._image(f"registry.example/acme/server@{digest}") == "registry.example/acme/server@sha256:" + "ab" * 6
    assert summary._image("acme-server:latest") == "acme-server:latest"
    assert summary._image(None) is None


@pytest.mark.parametrize("waterfall", ["packed", "chunked"])
def test_step_breakdowns_read_the_same_packed_or_in_chunks(tmp_path, waterfall):
    def steps(timeline):
        timeline["repetition"] = 1
        timeline["steps"] = [{"index": 1, "start_s": 0, "end_s": .1, "duration_s": .1},
                             {"index": 2, "start_s": .1, "end_s": .12, "duration_s": .02}]
    found = {}
    for name, stored in (("rows", "rows"), (waterfall, waterfall)):
        run = write_run(tmp_path / name, waterfall=stored)
        _edit(run, "demo-timeline-1.json", steps)
        loaded = summary.Run(run)
        found[name] = summary.summarize(run), summary.anatomy(loaded, loaded.timelines(), "1:1")
    (rows, rows_step), (packed, packed_step) = found["rows"], found[waterfall]
    assert packed["bottleneck"] == rows["bottleneck"] and packed["roles"] == rows["roles"]
    assert packed["speed"] == rows["speed"] and packed["headline"] == rows["headline"]
    assert packed["speed"]["step_time"]["slowest"][0]["critical"] == {"segment": "solver-0 · Solve", "ms": 60.0}
    assert packed_step["critical_path"] == rows_step["critical_path"] == [
        [0.0, 10.0, "local", "h1 · driver", "Step"], [10.0, 60.0, "remote", "h2 · solver-0", "Solve"],
        [70.0, 30.0, "wait", "", "acknowledgement"]]


def test_links_are_counted_from_chunks(tmp_path):
    traffic = summary.summarize(write_run(tmp_path, chunked=True))["traffic"]
    assert sum(pair["calls"] for pair in traffic["calls"]) == 2 and traffic["links_not_counted"] == 1


def test_sections_without_data_say_why(tmp_path):
    result = summary.summarize(write_run(tmp_path / "a", metrics=False, spans=False))
    assert "not measured" in result["resources"]["missing"]
    assert result["bottleneck"]["missing"] == "no span source: Span lanes need YATP: install the ovperf-multinode[yatp] extra."
    assert "no traffic source" in result["traffic"]["missing"]
    assert summary.summarize(write_run(tmp_path / "b", spans=None))["bottleneck"]["missing"] == "no span source: the run stored no timeline"


def test_metric_units_are_read_from_the_field_the_setup_names(tmp_path):
    run = write_run(tmp_path, spans=None)
    setup = run / "artifacts/test/benchmark-setup.json"
    document = json.loads(setup.read_text())
    document["topology"]["components"][0]["metrics"] = {"cpu_cores": "demo.rep{rep}.driver.cpu", "ram_gib": "demo.rep{rep}.driver.cpu"}
    document["topology"]["hosts"][0]["gpus"][0]["metrics"] = {"utilization_pct": "demo.rep{rep}.gpu.active"}
    setup.write_text(json.dumps(document))
    result = summary.summarize(run)
    assert result["roles"]["driver"]["cpu_cores"] == .125 and result["roles"]["driver"]["ram_gib"] == .125
    assert result["resources"]["nodes"]["h1"]["gpus"] == {"0": {"utilization": .0095}}


def test_failures_have_a_cause(tmp_path):
    error = {"phase": "preflight", "category": "preflight_failed", "type": "PreflightFailure", "message": "h2: no GPU"}
    result = summary.summarize(write_run(tmp_path / "infra", outcome="failed", errors=[error]))
    assert result["workload"]["failure"] == {"category": "infra", "phase": "preflight", "detail": "PreflightFailure: h2: no GPU",
                                             "source": "attempt.json"}
    assert result["speed"]["missing"] == result["resources"]["missing"] == "not measured: the run failed before its measured window"
    assert result["headline"][0] == "failed (infra): PreflightFailure: h2: no GPU"
    crash = {"phase": "workload", "category": "execution_failed", "type": "RuntimeFailure", "message": "h1/driver exited"}
    assert summary.summarize(write_run(tmp_path / "code", outcome="failed", errors=[crash]))["workload"]["failure"]["category"] == "code"
    check = summary.summarize(write_run(tmp_path / "test", outcome="failed"))["workload"]["failure"]
    assert check == {"category": "test", "detail": "RuntimeError: Incomplete demo telemetry", "source": "run report"}


def test_the_workload_comes_from_the_setup_and_a_check_fails_if_any_repetition_fails(tmp_path):
    workload = summary.summarize(write_run(tmp_path, scale={"solvers": 2}, converged=False))["workload"]
    assert workload["scale"] == {"solvers": 2} and "scale_not_recorded" not in workload
    assert workload["checks"]["converged"] is False and workload["failed_checks"] == ["converged"]


def summaries(tmp_path, a: dict, b: dict) -> tuple[dict, dict]:
    return (summary.summarize(write_run(tmp_path / "a", **a)), summary.summarize(write_run(tmp_path / "b", **b)))


def test_compare_gives_a_verdict_beyond_the_repetitions_spread(tmp_path):
    result = summary.compare(*summaries(tmp_path, {}, {"reps": (6.0, 6.1, 6.2)}))
    assert result["verdict"]["result"] == "b_faster" and result["verdict"]["metric"] == "real_time_factor"
    assert result["sections"]["speed"]["steps_per_s"] == {"a": 4.2, "b": 6.1, "change": .4524, "noise": .09524,
                                                          "noise_basis": "repetitions' spread", "n": [3, 3]}
    assert result["sections"]["workload"] == {"comparable": True, "basis": "sample key (no scale recorded)",
                                              "differences": [], "notes": [], "checks": {}}
    assert result["sections"]["shape"]["same_hardware"] and "caveat" not in result["verdict"]
    assert result["not_compared"] == {}
    assert result["headline"][0] == ("b_faster: the change exceeds the repetitions' spread "
                                     "(real_time_factor 0.07 -> 0.1017, +45.3%)")


def test_compare_calls_a_change_within_the_spread_noise(tmp_path):
    assert summary.compare(*summaries(tmp_path, {}, {"reps": (4.4, 4.2, 4.0)}))["verdict"]["result"] == "within_noise"


def test_compare_gives_no_verdict_on_one_repetition(tmp_path):
    verdict = summary.compare(*summaries(tmp_path / "one", {"reps": (4.0,)}, {"reps": (6.0,)}))["verdict"]
    assert verdict["result"] == "inconclusive" and verdict["indication"] == "b_faster"
    assert verdict["reason"].endswith("beyond the assumed run-to-run variance (a single repetition) (±20%)")
    two = summary.compare(*summaries(tmp_path / "two", {"reps": (4.0, 4.4)}, {"reps": (6.0, 6.2)}))["verdict"]
    assert two["result"] == "inconclusive" and "fewer than 3 repetitions" in two["reason"]


def test_compare_refuses_a_verdict_for_different_workloads(tmp_path):
    a, b = summaries(tmp_path, {}, {"reps": (8.0, 8.05, 8.1)})
    b["workload"]["key"] = "sha256:other"
    assert summary.compare(a, b)["verdict"] == {
        "result": "refused", "reason": "not the same work: sample key (code or inputs): sha256:demo vs sha256:other (both 'Demo · 2 solvers')"}
    a, b = summaries(tmp_path / "scaled", {"scale": {"solvers": 2}}, {"reps": (8.0, 8.05, 8.1), "scale": {"solvers": 4}})
    assert summary.compare(a, b)["verdict"] == {"result": "refused", "reason": "not the same work: scale solvers: 2 vs 4"}
    b["workload"] |= {"scale": {"solvers": 2}, "key": "sha256:other"}  # Same scale, other code: compared, and said so.
    result = summary.compare(a, b)
    assert result["verdict"]["result"] == "b_faster" and "sample key differs" in result["sections"]["workload"]["notes"][0]
    assert result["sections"]["workload"]["basis"] == "recorded scale"


def test_compare_refuses_a_failed_run_or_check_and_flags_other_hardware(tmp_path):
    a, b = summaries(tmp_path, {}, {"reps": (8.0, 8.05, 8.1), "converged": False})
    assert summary.compare(a, b)["verdict"] == {"result": "refused", "reason": "not the same work: b check converged failed"}
    b["workload"] |= {"failed_checks": [], "passed": False, "failure": {"category": "test", "detail": "late"}}
    assert summary.compare(a, b)["verdict"]["reason"] == "not the same work: b failed (test: late)"
    b["workload"]["passed"] = True
    b["shape"]["nodes"]["h2"]["cpu"] = "Other CPU"
    result = summary.compare(a, b)
    assert not result["sections"]["shape"]["same_hardware"] and result["verdict"]["result"] == "b_faster"
    assert result["verdict"]["caveat"] == ("different hardware: h2 is Slow CPU in a, Other CPU in b: "
                                           "the change is not a placement effect alone")
    assert result["headline"][1] == result["verdict"]["caveat"]
    b["shape"]["nodes"]["h2"]["cpu"] = "Slow CPU"
    b["shape"]["nodes"]["h3"] = b["shape"]["nodes"]["h4"] = {"cpu": "Big CPU", "cores": 64, "ram_gib": 256, "gpus": ["Demo GPU"]}
    assert summary.compare(a, b)["verdict"]["caveat"] == (
        "different hardware: b adds h3, h4 (Big CPU + Demo GPU); the nodes both runs share are the same models: "
        "the change is not a placement effect alone")


def test_compare_shows_moved_roles_and_the_sections_it_cannot_compare(tmp_path):
    a, b = summaries(tmp_path, {}, {"spans": False})
    b["roles"]["solver-1"]["node"] = "h1"
    result = summary.compare(a, b)
    assert result["not_compared"]["bottleneck"].startswith("b: no span source")
    assert "traffic" in result["sections"] and result["sections"]["roles"]["node"] == {"solver-1": ["h2", "h1"]}
    assert "critical_path_ms" not in result["sections"]["roles"]  # b measured no critical path.
    assert "moved: solver-1 h2 -> h1" in result["headline"]
    failed = summary.summarize(write_run(tmp_path / "c", outcome="failed"))
    verdict = summary.compare(a, failed)["verdict"]
    assert verdict == {"result": "refused", "reason": "not the same work: b failed (test: RuntimeError: Incomplete demo telemetry)"}
    del a["speed"]["real_time_factor"], a["speed"]["steps_per_s"]
    assert summary.compare(a, a)["verdict"] == {"result": "none", "reason": "no real-time factor or steps/s in both runs"}


def test_main_writes_the_summary_and_compares_runs_or_files(tmp_path, capsys):
    a, b = write_run(tmp_path / "a"), write_run(tmp_path / "b", reps=(6.0, 6.1, 6.2))
    assert summary.main(["summarize", str(a)]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads((a / "run-summary.json").read_text())
    output = tmp_path / "elsewhere.json"
    assert summary.main(["summarize", str(b), "--output", str(output), "--text"]) == 0
    assert output.is_file() and not (b / "run-summary.json").exists()
    assert capsys.readouterr().out.startswith("b · Demo · 2 solvers · passed")
    assert summary.main(["compare", str(a / "run-summary.json"), str(b)]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"]["result"] == "b_faster"
    assert summary.main(["compare", str(a), str(b), "--text"]) == 0
    assert capsys.readouterr().out.startswith("b_faster: ")
    with pytest.raises(SystemExit):
        summary.main(["compare", str(a)])


def test_step_time_gives_percentiles_slowest_steps_and_the_spread_within_a_repetition(tmp_path):
    run = write_run(tmp_path)
    timeline = json.loads((run / "artifacts/test/demo-timeline-1.json").read_text())
    durations = [.01] * 50 + [.02] * 49 + [.5]
    timeline |= {"repetition": 1, "steps": [{"index": i, "duration_s": d} for i, d in enumerate(durations, 1)]}
    (run / "artifacts/test/demo-timeline-1.json").write_text(json.dumps(timeline))
    result = summary.summarize(run)
    steps = result["speed"]["step_time"]
    assert (steps["steps"], steps["p50_ms"], steps["p95_ms"], steps["max_ms"]) == (100, 20.0, 20.0, 500.0)
    assert steps["slowest"][0] == {"repetition": 1, "step": 100, "ms": 500.0}
    assert steps["block_spread"] == 2.929  # (68 - 10) ms against a 19.8 ms mean: the last block holds the 500 ms step.
    assert any(line.startswith("step time p50 20 ms, p95 20 ms, max 500 ms") for line in result["headline"])


def test_trace_reports_a_failed_capture_check_and_spans_not_kept(tmp_path):
    run = write_run(tmp_path)
    timeline = json.loads((run / "artifacts/test/demo-timeline-1.json").read_text())
    timeline["duration_s"] = 10.0
    timeline["spans"] |= {"capture_check": {"passed": False, "problems": ["no clock alignment for h2"]},
                          "truncated": 500, "cut_at_s": 8.0}
    (run / "artifacts/test/demo-timeline-1.json").write_text(json.dumps(timeline))
    result = summary.summarize(run)
    assert result["trace"] == {"source": "the timelines", "repetitions": 1, "with_spans": 1,
                               "capture_check": {"passed": False, "problems": ["no clock alignment for h2"]},
                               "spans_not_kept": 500, "spans_cover": .8}
    assert ("YATP capture check failed (no clock alignment for h2): timings across hosts are unreliable"
            in result["headline"])
    assert "500 spans not kept: the spans cover 80% of the measured window" in result["headline"]


def test_a_comparison_names_the_recorded_details_and_tracing_that_differ(tmp_path):
    def run(name, revision, spans):
        root = write_run(tmp_path / name, spans=spans)
        setup = root / "artifacts/test/benchmark-setup.json"
        document = json.loads(setup.read_text())
        document["topology"]["sample"]["key"] = f"sha256:{revision}"
        document["demo"] = {"revision": revision, "case": {"trace": spans}, "hardware": {"h1": "ignored"}}
        setup.write_text(json.dumps(document))
        return summary.summarize(root)

    a, b = run("a", "a" * 40, False), run("b", "b" * 40, True)
    assert a["workload"]["details"] == {"revision": "a" * 40, "case.trace": False}
    result = summary.compare(a, b)
    assert result["verdict"]["result"] == "refused"
    assert f"recorded details differ: revision: {'a' * 12} vs {'b' * 12}; case.trace: False vs True" in result["headline"]
    assert any(line.startswith("tracing differs (repetitions with spans: 0 vs 1)") for line in result["headline"])


def test_the_run_states_its_gpu_hours_and_the_evidence_its_recipe_names(tmp_path):
    run = write_run(tmp_path, spans=None)
    report = json.loads((run / "ovperf-report.json").read_text())
    report["tests"][0]["duration"] = 1800
    (run / "ovperf-report.json").write_text(json.dumps(report))
    setup = run / "artifacts/test/benchmark-setup.json"
    document = json.loads(setup.read_text())
    document["topology"]["evidence"] = {"sample summary": "**/sample-summary.json"}
    setup.write_text(json.dumps(document))
    (run / "artifacts/test/demo-rep-1/sample-summary.json").write_text("{}")
    result = summary.summarize(run)
    assert (result["run"]["gpus"], result["run"]["gpu_hours"]) == (1, .5)
    assert result["files"]["evidence: sample summary"] == ["artifacts/test/demo-rep-1/sample-summary.json"]
    assert "0.5 GPU-hours" in summary.text(result).splitlines()[1]


def test_a_failed_run_quotes_the_errors_its_sample_recorded(tmp_path):
    run = write_run(tmp_path, outcome="failed", spans=None,
                    errors=[{"category": "execution_failed", "phase": "run", "type": "ProcessExit", "message": "app exited with status 1"}])
    setup = run / "artifacts/test/benchmark-setup.json"
    document = json.loads(setup.read_text())
    document["topology"]["evidence"] = {"sample result": "**/result.json"}
    setup.write_text(json.dumps(document))
    for case in ("a", "b"):
        (run / f"artifacts/test/demo-rep-1/{case}").mkdir()
        (run / f"artifacts/test/demo-rep-1/{case}/result.json").write_text(json.dumps({"error": "RuntimeError('deadline expired')"}))
    result = summary.summarize(run)
    assert result["workload"]["failure"]["sample_errors"] == [
        {"error": "RuntimeError('deadline expired')", "file": "artifacts/test/demo-rep-1/a/result.json"}]
    assert result["headline"][:2] == ["failed (code): ProcessExit: app exited with status 1",
                                      "the sample recorded: RuntimeError('deadline expired') (artifacts/test/demo-rep-1/a/result.json)"]


def test_a_critical_path_left_in_the_step_span_is_called_unexplained(tmp_path):
    run = write_run(tmp_path)
    timeline = json.loads((run / "artifacts/test/demo-timeline-1.json").read_text())
    timeline["spans"]["waterfall"]["steps"] = {"1": [[0, .08, "local", "h1 · driver", "Step", ""],
                                                     [.08, .1, "remote", "h2 · solver-0", "Solve", ""]]}
    (run / "artifacts/test/demo-timeline-1.json").write_text(json.dumps(timeline))
    result = summary.summarize(run)
    assert result["bottleneck"]["step_span_share"] == .8
    assert result["headline"][2].startswith("80% of the critical path is the step span's own time (driver · Step)")
    assert result["headline"][3] == "heaviest operation besides the step span: solver-0 · Solve (20 ms/step)"


def _edit(run: Path, name: str, change) -> None:
    path = run / f"artifacts/test/{name}"
    document = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document))


def test_roles_carry_their_span_operations_serial_ones_first(tmp_path):
    run = write_run(tmp_path)

    def spans(timeline):
        timeline["steps"] = [{"index": 1, "start_s": 0, "end_s": .1, "duration_s": .1},
                             {"index": 2, "start_s": .1, "end_s": .2, "duration_s": .1}]
        timeline["spans"]["names"] = ["Op", "Rpc"]
        # solver-0 also holds three overlapping Rpc spans: 300 ms summed, 150 ms busy.
        timeline["spans"]["spans"] += [[1, 1, 0.0, .1], [1, 1, 0.0, .1], [1, 1, .05, .1]]
    _edit(run, "demo-timeline-1.json", spans)
    result = summary.summarize(run)
    roles = result["roles"]
    # solver-0 holds two 50 ms Op spans over two steps; the driver one 100 ms span.
    assert roles["solver-0"]["operations"] == {"Op": {"ms": 50.0, "per_step": 1.0, "busy": .5},
                                               "Rpc": {"ms": 150.0, "per_step": 1.5, "busy": .75, "overlaps": True}}
    assert roles["solver-0"]["spans_per_step"] == 2.5
    assert roles["driver"]["operations"] == {"Op": {"ms": 50.0, "per_step": .5, "busy": .5}}
    text = summary.text(result)
    assert "  solver-0: Op 50 ms x1, 50% busy; overlapping: Rpc x1.5, 75% busy" in text


def test_roles_of_one_kind_are_set_side_by_side(tmp_path):
    run = write_run(tmp_path)
    _edit(run, "benchmark-setup.json", lambda document: [component.update(kind="solver")
                                                         for component in document["topology"]["components"][2:]])
    _edit(run, "demo-timeline-1.json", lambda timeline: timeline.update(steps=[{"index": 1}, {"index": 2}]))
    result = summary.summarize(run)
    assert result["balance"] == [{"kind": "solver", "source": "span rows in the timelines",
                                  "count": {"operation": "Op", "per_step": {"solver-0": 1.0, "solver-1": .5}}, "uneven": 2.0,
                                  "work": {"operation": "Op", "ms": {"solver-0": 50.0, "solver-1": 50.0},
                                           "busy": {"solver-0": None, "solver-1": None}, "slowest": "solver-0"}}]
    assert ("solver roles split unevenly: solver-0 runs 2.0x the Op of solver-1 (solver-0 1, solver-1 0.5 per step); "
            "Op solver-0 50, solver-1 50 ms/step: the slowest, solver-0, gates a step that waits on all of them") in result["headline"]


def test_a_declared_wait_counts_as_waiting_on_the_roles_it_names(tmp_path):
    run = write_run(tmp_path)
    _edit(run, "benchmark-setup.json", lambda document: document["topology"].update(waits={"Step": ["solver-*"]}))
    result = summary.summarize(run)
    neck = result["bottleneck"]
    assert neck["declared_waits"] == {
        "source": "the waits the benchmark setup's topology declares (not YATP links)",
        "operations": {"Step": {"on": "solver-*", "roles": ["solver-0", "solver-1"], "ms": 13.33, "share": .16}}}
    assert neck["wait_share"] == .28 and neck["waits_ms"] == {"Step (on solver-*)": 13.33, "acknowledgement": 10.0}
    assert "driver · Step" not in neck["operations_ms"] and "critical_path_ms" not in result["roles"]["driver"]
    assert result["headline"][1] == ("waiting is 28% of the critical path: 16% on solver-* (Step, 13.33 ms/step), as the "
                                     "recipe declares (no YATP link); most of the linked waiting: acknowledgement, 10 ms/step; "
                                     "4% is unprofiled")


def test_a_heavy_operation_on_a_role_without_the_cpu_for_it_is_called_a_possible_wait(tmp_path):
    run = write_run(tmp_path)
    # solver-0 keeps 0.2 cores busy, its Solve holds 52% of the critical path.
    _edit(run, "../../ovperf-report.json", lambda report: [
        metric.update(value=.05) for metric in report["tests"][0]["metrics"] if metric["name"].endswith("solver-0.cpu")])
    headline = summary.summarize(run)["headline"]
    assert ("Solve holds 52% of the critical path but solver-0 keeps only 0.2 cores busy: it is probably a wait on another "
            "role; key it so YATP links it, or declare it in the topology's waits") in headline


def test_the_slowest_steps_say_what_took_their_time(tmp_path):
    run = write_run(tmp_path)

    def steps(timeline):
        timeline["repetition"] = 1
        timeline["steps"] = [{"index": 1, "start_s": 0, "end_s": .1, "duration_s": .1},
                             {"index": 2, "start_s": .1, "end_s": .12, "duration_s": .02}]
    _edit(run, "demo-timeline-1.json", steps)
    result = summary.summarize(run)
    slowest = result["speed"]["step_time"]["slowest"][0]
    assert slowest["critical"] == {"segment": "solver-0 · Solve", "ms": 60.0}
    assert slowest["roles_busy"] == {"driver": {"busy": 1.0, "operation": "Op", "operation_busy": 1.0},
                                     "solver-0": {"busy": .5, "operation": "Op", "operation_busy": .5}}
    assert result["speed"]["step_time"]["causes_source"] == "YATP step breakdowns and span rows in the timelines"
    assert ("slowest step: repetition 1 step 1 took 100 ms: solver-0 · Solve 60 ms of it on the critical path; roles' spans "
            "cover driver 100% (Op 100%), solver-0 50% (Op 50%)") in result["headline"]


def test_idle_gpus_are_named_next_to_the_gpu_hours(tmp_path):
    run = write_run(tmp_path, spans=None)

    def idle(report):
        report["tests"][0]["duration"] = 3600
        for metric in report["tests"][0]["metrics"]:
            if metric["name"].endswith("gpu.active"):
                metric["value"] = .01
    _edit(run, "../../ovperf-report.json", idle)
    result = summary.summarize(run)
    assert (result["run"]["gpus_measured"], result["run"]["gpus_idle"]) == (1, ["h1:0"])
    assert "1 of 1 GPUs idle (below 5% mean use: h1:0); GPU-hours count them" in result["headline"]
    assert summary.text(result).splitlines()[1].endswith("1 GPU-hours (1 of 1 GPUs idle)")


def test_a_declared_wait_can_say_what_its_span_really_holds(tmp_path):
    run = write_run(tmp_path)
    waits = {"Step": {"on": "solver-*", "label": "driver step: its own setup + the solvers", "evidence": "solver spans"}}
    _edit(run, "benchmark-setup.json", lambda document: document["topology"].update(
        waits=waits, evidence={"solver spans": "demo-rep-*/spans.json"}))
    (run / "artifacts/test/demo-rep-1/spans.json").write_text("[]")
    result = summary.summarize(run)
    declared = result["bottleneck"]["declared_waits"]["operations"]["Step"]
    assert declared == {"on": "solver-*", "roles": ["solver-0", "solver-1"], "label": "driver step: its own setup + the solvers",
                        "evidence": "solver spans", "ms": 13.33, "share": .16}
    assert "Step (driver step: its own setup + the solvers)" in result["bottleneck"]["waits_ms"]
    assert result["headline"][1].startswith("waiting is 28% of the critical path: 16% in driver step: its own setup + the "
                                            "solvers (Step, 13.33 ms/step, waiting on solver-* in part), as the recipe declares")
    assert "inside Step: the sample's own spans in files 'evidence: solver spans'" in result["headline"]
    assert result["files"]["evidence: solver spans"] == ["artifacts/test/demo-rep-1/spans.json"]


def _threaded(timeline):
    """Two 0.1 s steps. solver-0's thread 7 runs Solve (nesting Inner) then Pack each step; threads 8 and 9 each hold
    one Rpc in flight across steps; the driver one Op over both."""
    timeline["repetition"] = 1
    timeline["steps"] = [{"index": 1, "start_s": 0, "end_s": .1, "duration_s": .1},
                         {"index": 2, "start_s": .1, "end_s": .2, "duration_s": .1}]
    spans = timeline["spans"]
    spans["names"] = ["Op", "Solve", "Inner", "Pack", "Rpc"]
    rows = [[1, 4, 0, .15, 8], [1, 1, 0, .05, 7], [0, 0, 0, .2, 1], [1, 2, .01, .02, 7], [1, 3, .06, .03, 7],
            [1, 4, .08, .15, 9], [1, 1, .1, .05, 7], [1, 2, .11, .02, 7], [1, 3, .16, .03, 7]]
    spans["spans"], spans["tid"] = [row[:4] for row in rows], [row[4] for row in rows]


def test_a_roles_threads_show_its_serial_work(tmp_path):
    run = write_run(tmp_path)
    _edit(run, "demo-timeline-1.json", _threaded)
    result = summary.summarize(run)
    solver = result["roles"]["solver-0"]
    # Thread 7 runs Solve (Inner nested in it, not counted) and Pack one after another: 80 of every 100 ms.
    assert solver["threads"] == {"repetition": 1, "count": 3, "busiest": [
        {"tid": 7, "busy": .8, "operations": {"Solve": 50.0, "Pack": 30.0}},
        {"tid": 8, "busy": .75, "operations": {"Rpc": 75.0}}, {"tid": 9, "busy": .6, "operations": {"Rpc": 75.0}}]}
    assert solver["operations"]["Rpc"]["overlaps"] and "overlaps" not in solver["operations"]["Solve"]
    text = summary.text(result)
    assert "    threads of repetition 1 (3 busiest of 3):" in text and "      7: Solve 50 + Pack 30 ms/step = 80% busy" in text


def test_every_operation_on_request_and_serial_ones_first_by_default(tmp_path, monkeypatch):
    run = write_run(tmp_path)
    _edit(run, "demo-timeline-1.json", _threaded)
    monkeypatch.setattr(summary, "OPERATIONS", 1)
    monkeypatch.setattr(summary, "OVERLAPPING", 1)
    # By default the heaviest serial operations and a few overlapping ones; on request every one.
    assert list(summary.summarize(run)["roles"]["solver-0"]["operations"]) == ["Solve", "Rpc"]
    every = summary.summarize(run, all_operations=True)
    assert list(every["roles"]["solver-0"]["operations"]) == ["Solve", "Pack", "Inner", "Rpc"]
    rows = [line.split() for line in summary.text(every, all_operations=True).splitlines()]
    assert ["Pack", "30", "1", "30%"] in rows and ["Rpc", "150", "1", "100%", "yes"] in rows


def test_a_steps_anatomy_lays_out_its_spans_from_the_step_start(tmp_path):
    run = write_run(tmp_path)
    _edit(run, "demo-timeline-1.json", _threaded)
    loaded = summary.Run(run)
    found = summary.anatomy(loaded, loaded.timelines(), "1:2", ["solver-*"])
    assert (found["repetition"], found["step"], found["ms"], found["of_steps"]) == (1, 2, 100.0, 2)
    # Step 2 runs from 0.1 s: the Rpcs begun in step 1 are still in flight; thread 7 idles 10 ms between Solve and Pack.
    assert found["roles"] == {"solver-0": [
        [-100.0, 150.0, "Rpc", 8, 0, None], [-20.0, 150.0, "Rpc", 9, 0, None], [0.0, 50.0, "Solve", 7, 0, None],
        [10.0, 20.0, "Inner", 7, 1, None], [60.0, 30.0, "Pack", 7, 0, 10.0]]}
    # The step's critical path as YATP broke it down (this made-up one sits at the window's start).
    assert found["critical_path"] == [[-100.0, 10.0, "local", "h1 · driver", "Step"],
                                      [-90.0, 40.0, "remote", "h2 · solver-1", "Solve"], [-50.0, 10.0, "gap", "", "unprofiled"]]
    shorter = summary.anatomy(loaded, loaded.timelines(), "slowest", minimum_ms=25)
    assert shorter["step"] == 2 and shorter["hidden"] == {"spans": 1, "segments": 2}
    assert "missing" in summary.anatomy(loaded, loaded.timelines(), "3:1")
    # The summary keeps the median step's longest outermost serial spans per role.
    assert summary.summarize(run)["anatomy"] == {
        "source": "span rows and YATP step breakdowns in the timelines", "repetition": 1, "step": 2, "picked": "median",
        "ms": 100.0, "roles": {"driver": [[-100.0, 200.0, "Op"]], "solver-0": [[0.0, 50.0, "Solve"], [60.0, 30.0, "Pack"]]}}


def test_the_step_command_prints_one_steps_spans(tmp_path, capsys):
    run = write_run(tmp_path)
    _edit(run, "demo-timeline-1.json", _threaded)
    assert summary.main(["step", str(run), "--step", "1:1", "--lanes", "solver-0"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "repetition 1 step 1 (1:1 of 2 steps): 100 ms, from 0 s of the measured window"
    rows = [line.split() for line in out]
    assert ["+0.00", "50.00", "7", "Solve", "-"] in rows and ["+10.00", "20.00", "7", "·", "Inner", "-"] in rows
    assert ["+60.00", "30.00", "7", "Pack", "10.00"] in rows and ["+0.00", "10.00", "local", "h1", "·", "driver", "Step"] in rows
    assert summary.main(["step", str(run), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["picked"] == "median"


def _rewrite(root, change_topology=None, values=None):
    setup = root / "artifacts/test/benchmark-setup.json"
    document = json.loads(setup.read_text())
    if change_topology:
        change_topology(document["topology"])
    setup.write_text(json.dumps(document))
    report = json.loads((root / "ovperf-report.json").read_text())
    report["tests"][0]["metrics"] += [{"name": name, "value": value} for name, value in (values or {}).items()]
    (root / "ovperf-report.json").write_text(json.dumps(report))


def test_a_pods_node_share_is_of_its_quota_and_measured_where_the_node_series_ran(tmp_path):
    root = write_run(tmp_path)

    def pod(topology):  # h2 is a pod: 4 logical CPUs on the machine, a 2-CPU quota, a node CPU series.
        topology["hosts"][1] |= {"cpu_capacity_cores": 2, "cpu_capacity_basis": "cgroup_cpu_max", "cpu_capacity_cgroup": "/",
                                 "metrics": {"cpu_ratio": "demo.rep{rep}.node.h2.cpu"}}
        # solver-0's watcher recorded its cpu_cores beside the ratio (a container pinned to 1 CPU, half busy).
    _rewrite(root, pod, {**{f"demo.rep{n}.node.h2.cpu": .8 for n in (1, 2, 3)},
                         **{f"demo.rep{n}.solver-0.cpu_cores": .5 for n in (1, 2, 3)}})
    result = summary.summarize(root)
    assert result["shape"]["nodes"]["h2"]["capacity_cores"] == 2 and result["shape"]["nodes"]["h2"]["cores"] == 4
    h2 = result["resources"]["nodes"]["h2"]
    assert h2 == {"capacity_cores": 2, "capacity_basis": "cgroup_cpu_max", "cpu_cores": 1.4, "node_cpu_share": .8,
                  "node_cpu_cores": 1.6, "cpu_share": .8}
    # solver-1 recorded no allowance: its ratio is taken of the node's capacity, the pod's quota.
    assert result["roles"]["solver-0"]["cpu_cores"] == .5 and result["roles"]["solver-1"]["cpu_cores"] == .9
    assert "h2 CPU" not in result["resources"]["saturated"]
    assert "solver-0 keeps 0.5 cores busy; its node h2 is at 80% CPU of its 2-CPU CPU quota" in result["headline"]
    assert "2-CPU CPU quota" in summary.text(result)


def test_a_role_ratio_is_of_the_allowance_its_watcher_recorded(tmp_path):
    # A run recorded before cpu_cores: each role's watcher record keeps the allowance its ratio is of.
    root = write_run(tmp_path)
    for rep in (1, 2):
        watcher = root / f"artifacts/test/demo-rep-{rep}/h2/artifacts/solver-0/collector.json"
        watcher.parent.mkdir(parents=True)
        watcher.write_text(json.dumps({"hardware": {"cpu": {"logical_cores": 4, "effective_cores": 2}}}))
    result = summary.summarize(root)
    assert result["roles"]["solver-0"]["cpu_cores"] == 1.0 and result["roles"]["solver-1"]["cpu_cores"] == 1.8
    # Records that disagree are not used.
    (root / "artifacts/test/demo-rep-2/h2/artifacts/solver-0/collector.json").write_text(
        json.dumps({"hardware": {"cpu": {"effective_cores": 3}}}))
    assert summary.summarize(root)["roles"]["solver-0"]["cpu_cores"] == 2.0


def test_hardware_of_a_node_without_a_cpu_model_still_sorts():
    shape = {"nodes": {"a": {"cpu": "Xeon", "gpus": ["L40"]}, "b": {"cpu": None, "gpus": [None]}}}
    assert summary._hardware(shape) == [["", [""]], ["Xeon", ["L40"]]]


def _measured_traffic(run: Path, *, recorded: bool) -> None:
    """Make the demo run's traffic measured: eBPF TCP and UDP edges between the solvers, one host fallen back, and
    the reduction that says so (``<prefix>-tcp-1.json``); ``recorded`` also writes the setup's ``traffic_sources``."""
    setup = run / "artifacts/test/benchmark-setup.json"
    document = json.loads(setup.read_text())
    rep = "demo.rep{rep}"
    document["topology"]["connections"] += [
        {"id": "tcp:solver-1->solver-0", "source": "solver-1", "target": "solver-0", "kind": "tcp", "protocol": "tcp",
         "traffic_source": "mixed", "measured_by": "ebpf+sock_diag", "metrics": {"network_MB_per_s": f"{rep}.tcp.s1.MB_per_s"}},
        {"id": "udp:solver-1->solver-0", "source": "solver-1", "target": "solver-0", "kind": "udp-flow",
         "protocol": "udp", "traffic_source": "ebpf", "metrics": {"network_MB_per_s": f"{rep}.udp.s1.MB_per_s"}}]
    sources = {"h1": {"links": "ebpf", "reason": None, "totals": "interface counters", "shared_memory": "on"},
               "h2": {"links": "sock_diag", "reason": "no passwordless sudo", "totals": "interface counters",
                      "shared_memory": "on"}}
    line = ("Links: eBPF (TCP + UDP) on h1; TCP sampler (TCP only) on h2 · eBPF unavailable on h2: no passwordless sudo"
            " · Totals: interface counters · Shared memory: on")
    if recorded:
        document["topology"]["traffic_sources"] = {"hosts": sources, "line": line}
    setup.write_text(json.dumps(document))
    (run / "artifacts/test/demo-tcp-1.json").write_text(json.dumps({
        "pairs": [], "traffic_sources": sources, "fallback": [{"host": "h2", "reason": "no passwordless sudo"}],
        "cross_check": {"verdict": "inconclusive", "hosts": {}}, "unowned": {"unowned:pod-init": {"bytes": 2048, "scope": "release"},
                                                       "unowned:kubelet": {"bytes": 4096, "scope": "host"}},
        "notes": ["host h1: 0.0 MB of other host traffic, outside the release (kubelet 0.0 MB)"],
        "warnings": ["h2: eBPF unavailable (no passwordless sudo); links from the TCP sampler (TCP only, UDP not measured)"]}))
    report = run / "ovperf-report.json"
    stored = json.loads(report.read_text())
    for number in range(1, 4):
        stored["tests"][0]["metrics"] += [{"name": f"demo.rep{number}.tcp.s1.MB_per_s", "value": 1.0},
                                          {"name": f"demo.rep{number}.udp.s1.MB_per_s", "value": .5}]
    report.write_text(json.dumps(stored))


@pytest.mark.parametrize("recorded", [True, False])
def test_traffic_names_the_tool_behind_each_pair_and_what_measured_each_host(tmp_path, recorded):
    run = write_run(tmp_path)
    _measured_traffic(run, recorded=recorded)
    result = summary.summarize(run)
    traffic = result["traffic"]
    by_kind = {flow.get("kind"): flow for flow in traffic["bytes"]}
    assert by_kind["tcp"] == {"from": "solver-1", "to": "solver-0", "MB_per_s": 1.0, "cross_node": False, "kind": "tcp",
                              "protocol": "tcp", "measured_by": "ebpf+sock_diag"}
    assert by_kind["udp-flow"]["protocol"] == "udp" and by_kind["udp-flow"]["measured_by"] == "ebpf"
    assert by_kind[None]["measured_by"] == "interface counters"
    # Each tool is named for what it counts, in one order whatever the pairs.
    assert traffic["source"] == "; ".join(["YATP links in the timelines", summary.TOOLS["ebpf"], summary.TOOLS["sock_diag"],
                                           summary.TOOLS["interface counters"]])
    # Without the setup's record (a run registered before it), the reductions give the same.
    assert traffic["traffic_sources"]["h2"]["links"] == "sock_diag"
    assert traffic["sources_line"].startswith("Links: eBPF (TCP + UDP) on h1; TCP sampler (TCP only) on h2")
    assert traffic["fallback"] == [{"repetition": 1, "host": "h2", "reason": "no passwordless sudo"}]
    assert traffic["cross_check"] == {1: "inconclusive"} and traffic["unowned_bytes"] == {1: 2048}
    assert traffic["host_traffic_bytes"] == {1: 4096}
    assert traffic["notes"] == ["repetition 1: host h1: 0.0 MB of other host traffic, outside the release (kubelet 0.0 MB)"]
    assert traffic["warnings"][0].startswith("repetition 1: h2: eBPF unavailable")
    assert f"traffic measured by: {traffic['sources_line']}" in result["headline"]


def test_traffic_of_a_run_before_the_flow_tracer_says_nothing_new(tmp_path):
    traffic = summary.summarize(write_run(tmp_path))["traffic"]
    assert not {"traffic_sources", "sources_line", "fallback", "cross_check", "unowned_bytes", "host_traffic_bytes",
             "warnings", "notes"} & set(traffic)


@pytest.mark.parametrize("module", ["summary", "verify"])
def test_commands_say_in_one_line_that_a_run_is_missing(tmp_path, capsys, module):
    from ovperf.multinode import verify
    main = {"summary": lambda run: summary.main(["summarize", str(run)]), "verify": lambda run: verify.main([str(run)])}[module]
    assert main(tmp_path / "missing") == 2
    error = capsys.readouterr().err
    assert error.count("\n") == 1 and "no such run directory" in error and "Traceback" not in error
    (tmp_path / "empty").mkdir()
    assert main(tmp_path / "empty") == 2
    assert "no ovperf-report.json" in capsys.readouterr().err


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX permissions, not root")
def test_summarize_of_a_read_only_run_names_the_unwritable_file_and_writes_elsewhere_with_output(tmp_path, capsys):
    run = write_run(tmp_path / "run")
    for path in (run, *run.rglob("*")):
        if path.is_dir():
            path.chmod(0o555)
    try:
        assert summary.main(["summarize", str(run)]) == 2
        error = capsys.readouterr().err
        assert error.count("\n") == 1 and "run-summary.json: Permission denied" in error
        assert summary.main(["summarize", str(run), "--output", str(tmp_path / "missing" / "summary.json")]) == 2
        assert "summary.json: No such file or directory" in capsys.readouterr().err
        assert summary.main(["summarize", str(run), "--output", str(tmp_path / "summary.json")]) == 0
        assert (tmp_path / "summary.json").is_file() and not (run / "run-summary.json").exists()
    finally:
        for path in (run, *run.rglob("*")):
            if path.is_dir():
                path.chmod(0o755)


def test_a_partly_traced_run_is_summarized_and_its_untraced_repetition_named(tmp_path):
    run = write_run(tmp_path / "run")
    timeline = json.loads((run / "artifacts/test/demo-timeline-1.json").read_text())
    (run / "artifacts/test/demo-timeline-2.json").write_text(json.dumps({**timeline, "repetition": 2, "spans": None}))
    setup = json.loads((run / "artifacts/test/benchmark-setup.json").read_text())
    setup["topology"]["timelines"].append({"repetition": 2, "artifact": "artifacts/test/demo-timeline-2.json"})
    (run / "artifacts/test/benchmark-setup.json").write_text(json.dumps(setup))
    result = summary.summarize(run)
    assert "missing" not in result["bottleneck"]
    assert (result["trace"]["repetitions"], result["trace"]["with_spans"]) == (2, 1)
    assert "only 1 of 2 repetitions have spans" in result["headline"]


def test_the_busiest_role_line_ranks_only_roles_with_a_cpu_observation():
    roles = {"a-unmeasured": {"node": "h1"}, "b": {"node": "h2", "cpu_cores": 0}}
    assert summary._busiest_role_lines(roles) == [
        "busiest role by CPU: b on h2, 0 cores; without a critical path this does not say which role holds the step back"]


@pytest.mark.skipif(os.name == "nt", reason="Creating symlinks may require administrator privileges")
def test_summarize_never_writes_through_a_link_in_the_run(tmp_path, capsys):
    run = write_run(tmp_path / "run")
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    (run / "run-summary.json").symlink_to(victim)
    assert summary.main(["summarize", str(run)]) == 2
    assert victim.read_text() == "keep" and "not a regular file" in capsys.readouterr().err


def test_an_output_the_user_names_can_be_a_device(tmp_path, capsys):
    run = write_run(tmp_path / "run")
    assert summary.main(["summarize", str(run), "--output", os.devnull]) == 0
    assert json.loads(capsys.readouterr().out)["run"] and not (run / "run-summary.json").exists()


@pytest.mark.skipif(os.name == "nt", reason="Creating symlinks may require administrator privileges")
def test_an_output_the_user_names_is_written_through_their_link(tmp_path, capsys):
    run = write_run(tmp_path / "run")
    link, target = tmp_path / "latest.json", tmp_path / "summaries/one.json"
    target.parent.mkdir()
    link.symlink_to(target)
    assert summary.main(["summarize", str(run), "--output", str(link)]) == 0
    assert link.is_symlink() and json.loads(target.read_text()) == json.loads(capsys.readouterr().out)


@pytest.mark.skipif(os.name == "nt", reason="POSIX file permissions")
def test_a_new_summary_honors_a_private_umask(tmp_path):
    run = write_run(tmp_path / "run")
    previous = os.umask(0o077)
    try:
        assert summary.main(["summarize", str(run), "--output", str(tmp_path / "new.json")]) == 0
    finally:
        os.umask(previous)
    assert stat.S_IMODE((tmp_path / "new.json").stat().st_mode) == 0o600
