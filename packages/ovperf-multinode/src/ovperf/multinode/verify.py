# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whether a stored multi-node run can be trusted: the gate a run passes before it counts.

``verify`` reads the same run directory as ``ovperf.multinode.summary`` (the run report, the benchmark setup the
recipe wrote and the artifacts the tools left) with its loaders, runs no recipe code, and gives one line per finding:
``FAIL`` (the run does not count), ``WARN`` (it counts, but read it with this in mind), ``ok`` or ``info`` (a check
that does not apply). Each finding names its check:

- ``outcome``: every test passed and no workload check (the topology's ``workload.checks`` and
  ``measurement.correctness``) is ``False`` or missing in a repetition;
- ``components``: every component has CPU and RAM observations in every repetition, and the collector's coverage of
  the measured window (``<prefix>-telemetry-<rep>.json``) is at least the bar the run's own reduction held it to
  (``ovperf.multinode.telemetry``): ``FULL_COVERAGE``, or the lower ``min_coverage`` the telemetry file records
  when its recipe relaxed it explicitly, a component series between the two warning; a node or GPU series below
  ``FULL_COVERAGE`` warns;
- ``cross_check``: the setup's ``measurement.cross_check`` (``{"metric": ..., "tolerance": 0.01}``), an independent
  measure of the real-time factor, agrees with it within the relative tolerance in every repetition; not declared,
  the check says so;
- ``timelines``: every ``<prefix>-timeline-<rep>.json`` passes the dashboard's own validation
  (``normalizeTimeline`` in the dashboard's ``resource-timelines.js``, ported rule for rule), so the run's charts open;
- ``capacity`` (warns): a host with no component placed on it, a GPU or MIG slice no component uses;
- ``trace``: with span lanes, YATP's capture check passed and made links; spans not kept warn;
- ``spread`` (warns): the repetitions' real-time factor varies by more than ``SPREAD`` (``(max - min) / mean``);
- ``shared_node`` (warns): hosts of the run on one machine (the same kernel or physical identity in the attempts),
  sharing its CPUs, GPUs and clock;
- ``traffic`` (warns, never fails: traffic never fails a run): what measured each host's links (the eBPF flow
  tracer, its sock_diag TCP fallback or nothing, ``ovperf.multinode.tcp``), and every warning the traffic reductions
  (``<prefix>-tcp-<rep>.json``) recorded: a host that fell back from eBPF and why, bytes the flow maps lost, traffic no
  owner holds and the counts behind it, eBPF and tcp_info disagreeing on long-lived TCP connections, a host left
  without links; a cross-check with nothing to compare is ``inconclusive`` (info). Every traffic series
  (``<prefix>-traffic-<rep>.json``) must pass the dashboard's ``normalizeTraffic`` (ported rule for rule), or its
  timeline's traffic track shows an error instead.

Nothing sample-specific is named here: what a check reads comes from the topology the recipe recorded. Command line:
``python -m ovperf.multinode.verify <run> [--json]``; exit status 1 when any check fails.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

from ovperf.multinode.connections import traffic_sources
from ovperf.multinode.summary import CPU, RAM, NotARun, Run, _number, _stored_run, command_error, failure, statistic
from ovperf.multinode.tcp import ebpf_off
from ovperf.multinode.telemetry import FULL_COVERAGE

CHECKS = ("outcome", "components", "cross_check", "timelines", "capacity", "trace", "spread", "shared_node", "traffic")
TOLERANCE = .01  # A cross-check's relative tolerance when the setup declares none.
SPREAD = .1  # The repetitions' real-time factor spread above which a run warns.
SAFE_INTEGER = 2**53 - 1  # JavaScript's Number.MAX_SAFE_INTEGER, for the dashboard's integer fields.
_ABSENT = object()  # A key a JSON document does not hold (JavaScript's ``undefined``).
_REP = "{rep}"  # Where a per-repetition metric name carries the repetition.


def finding(check: str, level: str, message: str) -> dict:
    return {"check": check, "level": level, "message": message}


def repetitions(run: Run) -> list[int]:
    """The run's repetitions: those with a real-time factor or steps/s value, else those its timelines name."""
    measurement = run.topology.get("measurement", {})
    found = {rep for key in ("real_time_factor", "steps_per_s") for rep in run.by_repetition(measurement.get(key))}
    return sorted(found or {entry["repetition"] for entry in run.topology.get("timelines", [])
                            if isinstance(entry.get("repetition"), int)})


def _reps(numbers) -> str:
    return ", ".join(str(n) for n in sorted(numbers))


def _failure_detail(run: Run, test: dict) -> str:
    cause = failure(run) if test is run.test else {"detail": (test.get("failure_reason") or "")[:300]}
    return cause["detail"]


def _test_failures(run: Run, tests: list) -> list[dict]:
    found = [finding("outcome", "FAIL", "the run report holds no test")] if not tests else []
    for test in tests:
        if test.get("outcome") != "passed":
            found.append(finding("outcome", "FAIL", f"test {test.get('name') or test.get('nodeid') or '?'} "
                                                    f"{test.get('outcome') or 'has no outcome'}: "
                                                    f"{_failure_detail(run, test)}"))
    return found


def _workload_checks(run: Run) -> dict:
    correctness = run.topology.get("measurement", {}).get("correctness")
    return {**run.topology.get("workload", {}).get("checks", {}), **({"correctness": correctness} if correctness else {})}


def _unrepeated_check(run: Run, name: str, metric: str) -> list[dict]:
    values = run.values(metric)
    if values and values[0] is False:
        return [finding("outcome", "FAIL", f"check {name} ({metric}) is false")]
    if not values:
        return [finding("outcome", "FAIL", f"check {name} ({metric}) not recorded")]
    return []


def _repeated_check(run: Run, reps: list[int], name: str, metric: str) -> list[dict]:
    found = []
    values = run.by_repetition(metric)
    failed = [rep for rep, value in values.items() if value is False]
    unrecorded = [rep for rep in reps if rep not in values]
    if failed:
        found.append(finding("outcome", "FAIL", f"check {name} ({metric}) false in repetition {_reps(failed)}"))
    if unrecorded:
        found.append(finding("outcome", "FAIL", f"check {name} ({metric}) not recorded in repetition {_reps(unrecorded)}"))
    return found


def check_outcome(run: Run, reps: list[int]) -> list[dict]:
    """Every test passed; every workload check is true (not ``False``, not missing) in every repetition."""
    tests = run.report.get("tests") or []
    found = _test_failures(run, tests)
    checks = _workload_checks(run)
    for name, metric in checks.items():
        found.extend(_unrepeated_check(run, name, metric) if _REP not in metric
                     else _repeated_check(run, reps, name, metric))
    if not any(f["level"] == "FAIL" for f in found):
        found.append(finding("outcome", "ok", f"{len(tests)} test(s) passed; {len(checks)} workload check(s) true "
                                              f"in every repetition"))
    return found


def _telemetry(run: Run) -> list[tuple[str, dict]]:
    """The run's measured-window reductions (``<prefix>-telemetry-<rep>.json``), by file name."""
    return [(path.name, json.loads(path.read_text()))
            for path in sorted(run.directory.glob("*-telemetry-*.json"))] if run.directory else []


def _observed_repetitions(run: Run, reps: list[int], names: list[str]) -> set[int]:
    if any(_REP in name for name in names):
        return {rep for name in names for rep, value in run.by_repetition(name).items() if _number(value)}
    return set(reps) if any(_number(v) for name in names for v in run.values(name)) else set()


def _component_gaps(run: Run, reps: list[int], component: dict) -> list[dict]:
    found = []
    metrics = component.get("metrics") or {}
    for kind, fields in (("CPU", CPU), ("RAM", RAM)):
        names = [metrics[field] for field in fields if metrics.get(field)]
        if not names:
            found.append(finding("components", "FAIL", f"{component['id']}: the setup names no {kind} metric"))
            continue
        seen = _observed_repetitions(run, reps, names)
        if not seen:
            found.append(finding("components", "FAIL", f"{component['id']}: no {kind} observation in any repetition"))
        elif set(reps) - seen:
            found.append(finding("components", "FAIL", f"{component['id']}: no {kind} observation in repetition "
                                                        f"{_reps(set(reps) - seen)}"))
    return found


def _component_series_finding(name: str, key: str, coverage: float, bar: float) -> dict:
    if coverage < bar:
        return finding("components", "FAIL", f"{name}: {key} covers {coverage:.2%} of the measured "
                                             f"window (< {bar:.0%})")
    # Reads missed under load, in a run that relaxed the bar: kept, with a host warning.
    return finding("components", "WARN", f"{name}: {key} covers {coverage:.2%} of the measured "
                                         f"window (< {FULL_COVERAGE:.0%}); its mean is over the samples it has")


def _coverage_findings(name: str, document: dict) -> tuple[list[dict], int]:
    """One telemetry file's findings, and how many of its collector series carry a coverage."""
    found = [finding("components", "FAIL", f"{name}: {failed}") for failed in document.get("failures") or []]
    covered = 0
    short = []  # Node and GPU series below the bar: optional to the recipe's reduction, so one warning per file.
    bar = document.get("min_coverage", FULL_COVERAGE)  # Lower only where the recipe relaxed it explicitly.
    for key, stat in (document.get("observations") or {}).items():
        if stat.get("unsupported") or not _number(stat.get("coverage")):
            continue  # A device that never reports this series (a MIG-partitioned GPU's utilization): not a gap.
        covered += 1
        if stat["coverage"] >= FULL_COVERAGE:
            continue
        if key.startswith("component."):
            found.append(_component_series_finding(name, key, stat["coverage"], bar))
        else:
            short.append((stat["coverage"], key))
    if short:
        lowest = min(short)
        found.append(finding("components", "WARN", f"{name}: {len(short)} node/GPU series cover less than "
                                                   f"{FULL_COVERAGE:.0%} of the measured window (lowest {lowest[0]:.2%}: "
                                                   f"{lowest[1]})"))
    return found, covered


def check_components(run: Run, reps: list[int]) -> list[dict]:
    """Each component's CPU and RAM metrics (the first field of ``CPU``/``RAM`` its ``metrics`` name) hold a value in
    every repetition, and the collector covered at least ``COVERAGE`` of the measured window for every component."""
    found = []
    components = run.topology.get("components", [])
    if not components:
        return [finding("components", "FAIL", "the benchmark setup's topology names no component")]
    elsewhere = [c["id"] for c in components if not c.get("metrics") and c.get("cpu_scope")]
    if elsewhere:  # Services on other hosts: measured per container; the telemetry coverage below holds those series.
        found.append(finding("components", "info", f"measured elsewhere, as their cpu_scope says: {', '.join(elsewhere)}"))
    for component in components:
        if component["id"] not in elsewhere:
            found.extend(_component_gaps(run, reps, component))
    covered = 0
    for name, document in _telemetry(run):
        series, count = _coverage_findings(name, document)
        found.extend(series)
        covered += count
    if not any(f["level"] == "FAIL" for f in found):
        found.append(finding("components", "ok", f"{len(components)} component(s) with CPU and RAM in "
                                                 f"{len(reps)} repetition(s)"
                                                 + (f"; {covered} collector series checked for coverage" if covered else
                                                    "; no collector coverage recorded")))
    return found


def _cross_check_values(run: Run, reps: list[int], metric: str) -> dict:
    if _REP in metric:
        return run.by_repetition(metric)
    if len(reps) == 1:
        return {rep: run.metrics.get(metric) for rep in reps}
    return {}


def _cross_check_problem(rep: int, value, factor, metric: str, tolerance) -> str | None:
    if not _number(value):
        return f"repetition {rep}: {metric} not recorded"
    if not _number(factor) or not factor:
        return f"repetition {rep}: real-time factor {factor!r}"
    apart = abs(value - factor) / abs(factor)
    if apart > tolerance:
        return (f"repetition {rep}: real-time factor {factor:.4g} vs {metric} {value:.4g} ({apart:.2%} "
                f"apart, tolerance {tolerance:.2%})")
    return None


def check_cross_check(run: Run, reps: list[int]) -> list[dict]:
    """The setup's ``measurement.cross_check`` against the real-time factor, per repetition, within its tolerance."""
    measurement = run.topology.get("measurement", {})
    declared = measurement.get("cross_check")
    if not declared:
        return [finding("cross_check", "info", "not declared (measurement.cross_check)")]
    if not isinstance(declared, dict) or not isinstance(declared.get("metric"), str):
        return [finding("cross_check", "FAIL", f"measurement.cross_check must be {{\"metric\": ..., \"tolerance\": ...}}, "
                                               f"not {declared!r}")]
    metric, tolerance = declared["metric"], declared.get("tolerance", TOLERANCE)
    factor = run.by_repetition(measurement.get("real_time_factor"))
    other = _cross_check_values(run, reps, metric)
    found = []
    if not factor:
        found.append(finding("cross_check", "FAIL", "no real-time factor to cross-check (measurement.real_time_factor)"))
    for rep in sorted(factor):
        problem = _cross_check_problem(rep, other.get(rep), factor[rep], metric, tolerance)
        if problem:
            found.append(finding("cross_check", "FAIL", problem))
    if not found:
        found.append(finding("cross_check", "ok", f"real-time factor agrees with {metric} within {tolerance:.2%} in "
                                                  f"{len(factor)} repetition(s)"))
    return found


def _finite(value) -> bool:
    try:
        return _number(value) and math.isfinite(value)
    except OverflowError:  # A JSON integer beyond the dashboard's finite number range.
        return False


def _stored_uncertainty(alignment: dict):
    """The ``uncertainty_ns`` the dashboard reads from a host's alignment (``storedClock``: a row recorded with
    ovperf's older clock model, in seconds, is converted)."""
    if "offset_ns" in alignment or alignment.get("kind") == "unavailable" or not _finite(alignment.get("uncertainty_s")):
        return alignment.get("uncertainty_ns", _ABSENT)
    return math.floor(alignment["uncertainty_s"] * 1e9 + .5)  # Math.round


def _safe_integer(value) -> bool:
    return _finite(value) and float(value).is_integer() and abs(value) <= SAFE_INTEGER


def _identity_mismatch(document: dict, topology: dict, repetition) -> bool:
    sample, setup = topology.get("sample") or {}, topology.get("setup") or {}
    if document.get("schema_version") != 1 or document.get("repetition") != repetition:
        return True
    if not sample.get("key") or not setup.get("key"):
        return True
    if document.get("sample_key") != sample["key"] or document.get("setup_key") != setup["key"]:
        return True
    return any(document.get(key, _ABSENT) != topology.get(key, _ABSENT) for key in ("mode", "diagnostic"))


def _alignment_error(host_id, alignment) -> str | None:
    kind = alignment.get("kind") if isinstance(alignment, dict) else None
    uncertainty = _stored_uncertainty(alignment) if isinstance(alignment, dict) else _ABSENT
    if kind not in ("shared", "estimated", "unavailable") or (
            kind != "unavailable" and (not _safe_integer(uncertainty) or uncertainty < 0)):
        return f"host {host_id}: invalid alignment"
    if kind == "shared" and uncertainty != 0:
        return f"host {host_id}: shared-clock alignment with a non-zero uncertainty"
    return None


def _point_parts(point) -> tuple:
    at = point[0] if isinstance(point, list) and point else _ABSENT
    value = point[1] if isinstance(point, list) and len(point) > 1 else _ABSENT
    return at, value


def _points_error(host_id, series: dict, duration) -> str | None:
    previous = -math.inf
    for point in series["points"]:
        at, value = _point_parts(point)
        if (not _finite(at) or at <= previous or at < 0 or at > duration
                or (value is not None and (not _finite(value) or value < 0))):
            return (f"host {host_id}: series {series.get('id')}: invalid point {point!r} "
                    f"(after {previous!r}, duration_s {duration!r})")
        previous = at
    return None


def _valid_interval(entry, start_key: str, end_key: str, limit=math.inf) -> bool:
    if not isinstance(entry, dict):
        return False
    start, end = entry.get(start_key), entry.get(end_key)
    # JSON numbers in the dashboard are doubles, including integer timestamps.
    return _finite(start) and _finite(end) and 0 <= float(start) <= float(end) <= float(limit)


def _series_error(host_id, series, unavailable: bool, duration) -> str | None:
    period = series.get("period_s", _ABSENT) if isinstance(series, dict) else _ABSENT
    if (not isinstance(series, dict) or not isinstance(series.get("points"), list)
            or series.get("metric") not in ("cpu", "gpu", "ram", "vram", "power")
            or (period is not None and (not _finite(period) or period <= 0))):
        return f"host {host_id}: series {series.get('id') if isinstance(series, dict) else '?'}: invalid metric or period_s"
    if unavailable and series["points"]:
        return f"host {host_id}: series {series.get('id')}: observations on a host without clock alignment"
    windows = series.get("unobserved", [])
    if not isinstance(windows, list) or not all(
        _valid_interval(window, "from", "to")
        and ("mean" not in window or (_finite(window["mean"]) and window["mean"] >= 0))
        for window in windows
    ):
        return f"host {host_id}: series {series.get('id')}: invalid unobserved window"
    return _points_error(host_id, series, duration)


def _host_error(host: dict, duration) -> str | None:
    alignment = host.get("alignment")
    error = _alignment_error(host["id"], alignment)
    if error:
        return error
    if not isinstance(host.get("series"), list):
        return f"host {host['id']}: invalid series"
    unavailable = isinstance(alignment, dict) and alignment.get("kind") == "unavailable"
    for series in host["series"]:
        error = _series_error(host["id"], series, unavailable, duration)
        if error:
            return error
    return None


def _hosts_error(document_hosts: list, topology: dict, duration) -> str | None:
    hosts, seen = {host.get("id") for host in topology.get("hosts", [])}, set()
    for host in document_hosts:
        if not isinstance(host, dict) or host.get("id") not in hosts or host.get("id") in seen:
            return f"unknown or duplicate host {host.get('id') if isinstance(host, dict) else host!r}"
        seen.add(host["id"])
        error = _host_error(host, duration)
        if error:
            return error
    return None


def _span_error(steps: list, i: int, time_s, duration) -> str | None:
    step = steps[i]
    if not any(key in step for key in ("start_s", "end_s", "duration_s")):
        return None
    start, end, length = (step.get(key, _ABSENT) for key in ("start_s", "end_s", "duration_s"))
    last = steps[i - 1].get("end_s") if i and isinstance(steps[i - 1], dict) else None
    if (not all(map(_finite, (start, end, length))) or start < 0 or start > time_s or end < time_s
            or end > duration or length < 0 or abs(length - (end - start)) > 1e-8
            or (i and _number(last) and last > start)):
        return (f"step {i + 1}: invalid duration span (start_s {start!r}, end_s {end!r}, duration_s {length!r}, "
                f"time_s {time_s!r}, previous end_s {last!r}, timeline duration_s {duration!r})")
    return None


def _steps_error(steps, duration) -> str | None:
    if not isinstance(steps, list):
        return "invalid completed-step markers: no steps list"
    previous = -math.inf
    for i, step in enumerate(steps):
        time_s = step.get("time_s") if isinstance(step, dict) else None
        if (not isinstance(step, dict) or step.get("index") != i + 1 or not _finite(time_s) or time_s <= previous
                or time_s < 0 or time_s > duration):
            return (f"step {i + 1}: invalid completed-step marker (index {step.get('index') if isinstance(step, dict) else '?'}, "
                    f"time_s {time_s!r}, previous {previous!r}, duration_s {duration!r})")
        error = _span_error(steps, i, time_s, duration)
        if error:
            return error
        previous = time_s
    return None


def _chunks_error(chunks, duration) -> str | None:
    if not isinstance(chunks, list) or not all(
        _valid_interval(chunk, "start_s", "end_s", duration) and isinstance(chunk.get("artifact"), str)
        for chunk in chunks
    ):
        return "invalid resource series chunks"
    return None


def timeline_error(document: dict, topology: dict, repetition) -> str | None:
    """Why the dashboard rejects a timeline (``normalizeTimeline``, rule for rule), or ``None`` when it accepts it."""
    if _identity_mismatch(document, topology, repetition):
        return "timeline identity does not match the run (schema_version, repetition, sample/setup key, mode, diagnostic)"
    duration = document.get("duration_s")
    if not _finite(duration) or duration <= 0 or not isinstance(document.get("hosts"), list):
        return f"invalid duration_s {duration!r} or hosts"
    return (_hosts_error(document["hosts"], topology, duration)
            or _chunks_error(document.get("series_chunks", []), duration)
            or _steps_error(document.get("steps"), duration))


def _timeline_paths(run: Run) -> list[tuple[Path, object]]:
    """Every timeline the setup names (with its repetition) and every ``*-timeline-<rep>.json`` beside the setup."""
    found = {}
    for entry in run.topology.get("timelines", []):
        found[(run.path / entry["artifact"]).resolve()] = entry.get("repetition")
    for path in sorted(run.directory.glob("*-timeline-*.json")) if run.directory else ():
        rep = path.stem.rsplit("-timeline-", 1)[1]
        found.setdefault(path.resolve(), int(rep) if rep.isdigit() else rep)
    return list(found.items())


def check_timelines(run: Run) -> list[dict]:
    """Every timeline the run stored opens in the dashboard (``timeline_error``)."""
    paths = _timeline_paths(run)
    if not paths:
        return [finding("timelines", "info", "the run stored no timeline")]
    found = []
    for path, rep in paths:
        name = path.relative_to(run.path.resolve()) if path.is_relative_to(run.path.resolve()) else path
        if not path.is_file():
            found.append(finding("timelines", "FAIL", f"{name}: named by the setup but missing"))
            continue
        try:
            error = timeline_error(json.loads(path.read_text()), run.topology, rep)
        except ValueError as exc:
            error = f"not JSON: {exc}"
        if error:
            found.append(finding("timelines", "FAIL", f"{name}: the dashboard rejects it: {error}"))
    if not found:
        found.append(finding("timelines", "ok", f"{len(paths)} timeline(s) pass the dashboard's validation"))
    return found


def check_capacity(run: Run) -> list[dict]:
    """Hosts with no component and GPUs (or MIG slices) no component uses: capacity the run held but left idle."""
    hosts, components = run.topology.get("hosts", []), run.topology.get("components", [])
    found = []
    for host in hosts:
        placed = [c for c in components if c.get("host") == host["id"]]
        gpus = host.get("gpus") or []
        if not placed:
            found.append(finding("capacity", "WARN", f"host {host['id']}: no component placed on it"
                                                     + (f" ({len(gpus)} GPU(s) idle)" if gpus else "")))
            continue
        idle = [gpu for gpu in gpus if not any(gpu["id"] in (c.get("gpu_ids") or []) for c in placed)]
        if idle:
            kind = "MIG slice(s)" if all(gpu.get("mig") for gpu in idle) else "GPU(s)"
            found.append(finding("capacity", "WARN", f"host {host['id']}: {len(idle)} of {len(gpus)} {kind} used by no "
                                                     f"component: {', '.join(gpu['id'] for gpu in idle)}"))
    if not found:
        found.append(finding("capacity", "ok", f"every host and GPU of {len(hosts)} host(s) has a component on it"))
    return found


def _links(run: Run, spans: dict) -> int:
    """Links YATP made in one timeline: its capture check's rule links, else the link rows it (or its chunks) holds."""
    rules = ((spans.get("capture_check") or {}).get("links") or {}).get("rule_links")
    if _number(rules) and rules:
        return rules
    count = len((spans.get("links") or {}).get("spans", [])) + (spans.get("cross_chunk_links") or 0)
    for chunk in spans.get("chunks", []) if not count else ():
        path = run.path / chunk["artifact"]
        if path.is_file():
            count += len((json.loads(path.read_text()).get("links") or {}).get("spans", []))
    return count


def _stored_timelines(run: Run) -> list[tuple[object, dict]]:
    timelines = []
    for path, rep in _timeline_paths(run):
        try:
            timelines.append((rep, json.loads(path.read_text())))
        except (OSError, ValueError):
            continue  # The timelines check reports it.
    return timelines


def _untraced_reason(timelines: list[tuple[object, dict]]) -> str:
    return next((w for _, t in timelines for w in t.get("warnings", []) if "YATP" in w), "no span lanes in the timelines")


def _trace_findings(run: Run, rep, spans: dict) -> list[dict]:
    found = []
    check = spans.get("capture_check")
    if not check:
        found.append(finding("trace", "FAIL", f"repetition {rep}: no YATP capture check recorded"))
    elif not check.get("passed"):
        found.append(finding("trace", "FAIL", f"repetition {rep}: YATP capture check failed: "
                                              f"{'; '.join(check.get('problems') or ['no problem named'])}"))
    if not _links(run, spans):
        found.append(finding("trace", "FAIL", f"repetition {rep}: YATP made no link between spans"))
    if spans.get("truncated") or "cut_at_s" in spans:
        found.append(finding("trace", "WARN", f"repetition {rep}: {spans.get('truncated', 0)} span(s) not kept"
                                              + (f", spans cut at {spans['cut_at_s']:.1f} s" if "cut_at_s" in spans else "")))
    return found


def check_trace(run: Run) -> list[dict]:
    """With span lanes, YATP's capture check passed and links were made in each repetition; spans not kept warn."""
    timelines = _stored_timelines(run)
    traced = [(rep, t["spans"]) for rep, t in timelines if (t.get("spans") or {}).get("lanes")]
    if not traced:
        return [finding("trace", "info", f"not traced: {_untraced_reason(timelines)}")]
    found = []
    if len(traced) < len(timelines):
        found.append(finding("trace", "WARN", f"span lanes in {len(traced)} of {len(timelines)} timelines"))
    for rep, spans in traced:
        found.extend(_trace_findings(run, rep, spans))
    if not any(f["level"] == "FAIL" for f in found):
        found.append(finding("trace", "ok", f"{len(traced)} traced repetition(s): capture check passed, links made"))
    return found


def check_spread(run: Run) -> list[dict]:
    """The repetitions' real-time factor spread, ``(max - min) / mean``, at most ``SPREAD``."""
    values = [v for v in run.values(run.topology.get("measurement", {}).get("real_time_factor")) if _number(v)]
    if len(values) < 2:
        return [finding("spread", "info", f"{len(values)} repetition(s) with a real-time factor: no spread")]
    spread = statistic(values)["spread"]
    if spread is None:
        return [finding("spread", "info", f"mean real-time factor is 0 over {len(values)} repetitions: no spread")]
    if spread > SPREAD:
        return [finding("spread", "WARN", f"real-time factor spread {spread:.1%} over {len(values)} repetitions "
                                          f"(> {SPREAD:.0%}): {', '.join(f'{v:.3g}' for v in values)}")]
    return [finding("spread", "ok", f"real-time factor spread {spread:.1%} over {len(values)} repetitions")]


def _attempt_hosts(path: Path) -> dict:
    try:
        return json.loads(path.read_text()).get("hosts") or {}
    except (OSError, ValueError):
        return {}


def _identities(evidence):
    if not isinstance(evidence, dict):
        return
    for field in ("kernel", "physical_identity"):
        if evidence.get(field):
            yield field, evidence[field]


def _machines(run: Run) -> dict:
    machines = defaultdict(set)
    for path in sorted(run.directory.glob("*/attempt.json")) if run.directory else ():
        for alias, evidence in _attempt_hosts(path).items():
            for identity in _identities(evidence):
                machines[identity].add(alias)
    return machines


def check_shared_node(run: Run) -> list[dict]:
    """Hosts of the run with the same kernel or physical identity in an attempt: one machine, not several."""
    machines = _machines(run)
    shared = {}
    for (field, _), aliases in machines.items():
        if len(aliases) > 1:
            shared.setdefault(tuple(sorted(aliases)), []).append(field.replace("_", " "))
    found = [finding("shared_node", "WARN", f"hosts {', '.join(aliases)} run on one machine (same {' and '.join(fields)}): "
                                            "they share its CPUs, GPUs and clock") for aliases, fields in shared.items()]
    if not machines:
        return [finding("shared_node", "info", "no attempt records host identities")]
    return found or [finding("shared_node", "ok", "every host on a machine of its own")]


def normalize_traffic(document) -> dict:
    """A traffic series as the dashboard reads it (``normalizeTraffic`` in ``resource-timelines.js``, rule for rule):
    ``bin_s`` and the edges with a string ``source`` and ``target`` and a ``bytes`` list (a value that is not a
    finite non-negative number reads as 0), each keeping its ``protocol`` when it is ``tcp`` or ``udp``; the series'
    ``measured_by`` when it names one. Raises ``ValueError`` where the dashboard throws."""
    edges, bin_s = (document.get("edges"), document.get("bin_s")) if isinstance(document, dict) else (None, None)
    version = document.get("schema_version") if isinstance(document, dict) else None
    if not (_number(version) and version == 1) or not _finite(bin_s) or bin_s <= 0 or not isinstance(edges, list):
        raise ValueError("Invalid traffic series")
    kept = [{"source": edge["source"], "target": edge["target"],
             "bytes": [value if _finite(value) and value >= 0 else 0 for value in edge["bytes"]],
             **({"protocol": edge["protocol"]} if edge.get("protocol") in ("tcp", "udp") else {})}
            for edge in edges if isinstance(edge, dict) and isinstance(edge.get("source"), str)
            and isinstance(edge.get("target"), str) and isinstance(edge.get("bytes"), list)]
    tool = document.get("measured_by")
    return {"bin_s": bin_s, "edges": kept, **({"measured_by": tool} if isinstance(tool, str) and tool else {})}


def _traffic_paths(run: Run) -> list[Path]:
    """Every traffic series the setup's timelines name and every ``*-traffic-<rep>.json`` beside the setup."""
    found = {(run.path / entry["traffic"]).resolve(): None for entry in run.topology.get("timelines", [])
             if isinstance(entry.get("traffic"), str)}
    for path in sorted(run.directory.glob("*-traffic-*.json")) if run.directory else ():
        found.setdefault(path.resolve(), None)
    return list(found)


def _traffic_series_findings(run: Run) -> list[dict]:
    found = []
    for path in _traffic_paths(run):
        name = path.relative_to(run.path.resolve()) if path.is_relative_to(run.path.resolve()) else path
        try:
            normalize_traffic(json.loads(path.read_text()))
        except OSError:
            found.append(finding("traffic", "WARN", f"{name}: named by the setup but missing: no traffic track"))
        except ValueError as exc:
            found.append(finding("traffic", "WARN", f"{name}: the dashboard rejects it ({exc}): no traffic track"))
    return found


def _traffic_reductions(run: Run) -> list[tuple[object, dict]]:
    found = []
    for path in sorted(run.directory.glob("*-tcp-*.json")) if run.directory else ():
        rep = path.stem.rsplit("-tcp-", 1)[1]
        try:
            document = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            document = {"failures": [f"{path.name} unreadable: {exc}"]}
        found.append((int(rep) if rep.isdigit() else rep, document if isinstance(document, dict) else {}))
    return found


def _reduction_findings(rep, reduced: dict) -> list[dict]:
    """One repetition's traffic findings: its failures and warnings (each a warning: traffic never fails a run),
    its notes (info: the hosts' traffic outside the release),
    a host where eBPF was off (never asked for, or turned off with ``Measure(flows=False)``: ``tcp.ebpf_off``) and
    a cross-check with nothing to compare (info)."""
    found = [finding("traffic", "WARN", f"repetition {rep}: {message}")
             for message in [*(reduced.get("failures") or []), *(reduced.get("warnings") or [])]]
    found += [finding("traffic", "info", f"repetition {rep}: {note}") for note in reduced.get("notes") or []]
    off = sorted(host for host, record in (reduced.get("traffic_sources") or {}).items()
                 if isinstance(record, dict) and record.get("links") == "sock_diag" and ebpf_off(record))
    if off:
        found.append(finding("traffic", "info", f"repetition {rep}: eBPF off on {', '.join(off)}: links from the TCP "
                                                "sampler (TCP only)"))
    if (reduced.get("cross_check") or {}).get("verdict") == "inconclusive":
        found.append(finding("traffic", "info", f"repetition {rep}: eBPF-versus-tcp_info cross-check inconclusive: no "
                                                "TCP connection lived on two reads of the window on an eBPF host"))
    return found


def check_traffic(run: Run) -> list[dict]:
    """What measured each host's links, the traffic reductions' warnings, and every traffic series opening in the
    dashboard. Only ever warns: traffic never fails a run."""
    reductions, series = _traffic_reductions(run), _traffic_series_findings(run)
    if not reductions and not _traffic_paths(run):
        return [finding("traffic", "info", "the run stored no traffic reduction")]
    found = series + [item for rep, reduced in reductions for item in _reduction_findings(rep, reduced)]
    recorded = run.topology.get("traffic_sources") or traffic_sources(dict(reductions)) or {}
    verdicts = sorted({(reduced.get("cross_check") or {}).get("verdict") for _, reduced in reductions} - {None})
    if not any(f["level"] == "WARN" for f in found):
        found.append(finding("traffic", "ok", f"{len(reductions)} traffic reduction(s) without a warning"
                                              + (f"; {recorded['line']}" if recorded.get("line") else "")
                                              + (f"; cross-check {', '.join(verdicts)}" if verdicts else "")))
    elif recorded.get("line"):
        found.append(finding("traffic", "info", recorded["line"]))
    return found


def verify(path: Path) -> dict:
    """The findings on the run directory ``path``; ``passed`` unless a check fails."""
    run = Run(path)
    reps = repetitions(run)
    findings = (check_outcome(run, reps) + check_components(run, reps) + check_cross_check(run, reps)
                + check_timelines(run) + check_capacity(run) + check_trace(run) + check_spread(run) + check_shared_node(run)
                + check_traffic(run))
    return {"run": run.path.name, "passed": not any(f["level"] == "FAIL" for f in findings),
            "failures": sum(f["level"] == "FAIL" for f in findings), "warnings": sum(f["level"] == "WARN" for f in findings),
            "findings": findings}


def text(result: dict) -> str:
    lines = [f"{f['level']:<4} {f['check']}: {f['message']}" for f in result["findings"]]
    verdict = "FAIL" if not result["passed"] else "ok"
    return "\n".join(lines + [f"{verdict} {result['run']}: {result['failures']} failure(s), {result['warnings']} warning(s)"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ovperf.multinode.verify", description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="a stored run directory (holding ovperf-report.json)")
    parser.add_argument("--json", action="store_true", help="print the findings as JSON instead of one line each")
    args = parser.parse_args(argv)
    try:
        result = verify(_stored_run(args.run))
    except (OSError, NotARun, json.JSONDecodeError) as error:
        return command_error(parser.prog, error)
    print(json.dumps(result, indent=1, allow_nan=False) if args.json else text(result))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
