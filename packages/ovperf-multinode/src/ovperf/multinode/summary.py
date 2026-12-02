# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Why a stored multi-node run is fast or slow, and whether one shape beats another, from the run alone.

``summarize`` reads a run directory and nothing else: the run report, the
benchmark setup the recipe wrote (its topology names the metrics to read) and
the artifacts the tools left. No recipe code runs. Each section names the
``source`` it came from; a section without data is ``{"missing": reason}``:

- ``shape``: the setup and its nodes (CPU, cores, RAM, GPUs);
- ``workload``: what ran and whether it did the work: the sample, the outcome
  (with the cause of a failure), the scale the setup records and its checks;
- ``speed``: real-time factor, steps/s, step time and loading over the repetitions, with their spread;
- ``resources``: ovperf-collector's measured-window CPU and GPU per node, and what is saturated;
- ``bottleneck``: YATP's step breakdowns: step time on the critical path, its waits and heaviest operations;
  an operation the recipe declares a wait (the topology's ``waits``) counts as waiting on the roles it names;
- ``traffic``: YATP's links between roles and the bytes between them, each pair naming the tool that measured it
  (``measured_by``: the eBPF flow tracer, TCP and UDP; the sock_diag TCP sampler; or a peer's interface counters a
  recipe declared), and per host which tools measured the run (``traffic_sources``, said in one ``sources_line``)
  with the traffic reductions' fallbacks, eBPF-versus-tcp_info cross-check and warnings;
- ``trace``: how far the timelines can be trusted: spans per repetition, YATP's capture check, spans not kept.

``roles`` joins what every section knows about one role (placement, CPU, RAM,
time on the critical path, its span operations and busiest threads), heaviest
first, so one lookup answers "what is this role doing"; ``balance`` sets roles
of one kind side by side; ``anatomy`` lays out the median step: per role, its
longest serial spans as offsets from the step start. ``headline`` states the
main facts in sentences, and ``files`` points to the run's evidence for digging
deeper. ``anatomy()`` gives every span of one step (the ``step`` command).

The setup's topology names the data. Besides ``hosts``, ``components`` and
``connections`` (with their metrics) and ``measurement``, a recipe records its
``workload``: ``scale`` (what the sample was configured to run, as values) and
``checks`` (name -> metric; a ``False`` value is a failed check). A recipe may
also declare ``measurement.cross_check``: ``{"metric": ..., "tolerance": 0.01}``, an independent measure of the
real-time factor (the sample's own clock, say) that ``ovperf.multinode.verify`` holds it to within the relative
``tolerance``. Metric names may hold ``{rep}`` for the repetition. ``evidence`` (label -> glob under the
setup's directory) names the sample's own outputs worth reading, listed in ``files``.
``waits`` (span operation -> the role ids or ``fnmatch`` patterns it waits on, or
``{"on": ..., "label": ..., "evidence": ...}`` for a span that holds more than
the wait) names the operations that wait on other roles without a YATP link.

Nothing is re-derived: no critical path is rebuilt from spans and no log is
parsed. ``compare`` diffs two summaries and gives a speed verdict only when it
means something. Command line: ``python -m ovperf.multinode.summary --help``.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fnmatch import fnmatchcase
from itertools import repeat
import json
from pathlib import Path
import sys

from ovperf.multinode.connections import traffic_sources
from ovperf.multinode.relink import _write
from ovperf.multinode.spans import stored_waterfall
from ovperf.recording import safe_name

SCHEMA_VERSION = 2
REP = "{rep}"  # The repetition in a metric name.
DIGEST = "sha256:"
MS_STEP = "ms/step"
SECTIONS = ("shape", "workload", "speed", "resources", "bottleneck", "traffic", "trace")
# The speed keys a setup's ``measurement`` block may name; the first three are compared, the first two in this order
# being the verdict's KPI.
SPEED = ("real_time_factor", "steps_per_s", "loading_s", "steps", "duration_s")
COMPARED = SPEED[:3]
SATURATED = .9  # A node's CPU or a GPU at least this busy is saturated.
RUN_TO_RUN = .2  # Run-to-run variance observed on the lab hosts; one repetition cannot tell a change from it.
REPETITIONS = 3  # Per side, for a verdict: two give a spread too fragile against that variance.
TOP = 10  # Traffic pairs and operations kept, heaviest first.
OPERATIONS, OVERLAPPING = 12, 3  # Serial and overlapping span operations kept per role (all with ``all_operations``).
SHOWN = 5  # Serial span operations per role in the text view (overlapping ones: 2).
THREADS = 4  # Busiest threads kept per role.
ANATOMY_SPANS, ANATOMY_MS = 8, 1.0  # The median step's anatomy in the summary: per role, its longest serial spans.
LISTED = 20  # Files of one kind listed by path; more are counted per directory.
UNEXPLAINED = .3  # The step span's own share of the critical path above which the breakdown explains too little.
BLOCKS = 10  # A repetition's steps in this many consecutive blocks, for the spread of step time within it.
IDLE = .05  # A GPU busy less than this on average over the measured window is idle.
OVERLAP = 1.05  # An operation whose summed span time exceeds its busy time by this factor overlaps itself.
UNEVEN = 1.5  # Roles of one kind whose counts of one operation differ by this factor split the work unevenly.
WAIT_HINT = .4  # An operation holding this share of the critical path is worth calling a possible wait.
# Metric fields a topology may name, and the factor to this module's unit (cores, GiB, ratio).
CPU = {"cpu_ratio": None, "cpu_cores": 1}  # A ratio of the node's cores.
# How a node's CPU capacity was established, as the text says it.
CAPACITY = {"cgroup_cpu_max": "CPU quota", "cgroup_cpuset": "cpuset", "sched_getaffinity": "affinity mask",
            "logical_cores": "logical CPUs"}
RAM = {"ram_bytes": 2**-30, "ram_gib": 1}
GPU_BUSY = {"utilization_ratio": 1, "utilization_pct": .01}
GPU_MEMORY = {"memory_bytes": 2**-30, "memory_gib": 1}
# Coordination's error categories by who failed: the hosts (infra) or the workload under test (code). A failure
# without an attempt error is the test's own check (test).
CAUSES = {"preflight_failed": "infra", "cleanup_unconfirmed": "infra", "cancelled": "infra",
          "execution_failed": "code", "deadline_exceeded": "code"}


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _round(value):
    return float(f"{value:.4g}") if isinstance(value, float) else value


def _percentile(ordered: list[float], share: float) -> float:
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def _flat(value, prefix: str = "") -> dict:
    """A recipe block's scalar fields (and lists of scalars) by dotted name."""
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in _flat(item, f"{prefix}{key}.").items()}
    if isinstance(value, list) and not all(isinstance(item, (str, int, float, bool)) or item is None for item in value):
        return {}
    return {prefix[:-1]: value}


def missing(reason: str) -> dict:
    return {"missing": reason}


def statistic(values: list[float]) -> dict:
    """A metric over repetitions: its mean, the values and their spread (``(max - min) / mean``, from two)."""
    mean = sum(values) / len(values)
    spread = (max(values) - min(values)) / abs(mean) if len(values) > 1 and mean else None
    return {"mean": _round(mean), "values": [_round(v) for v in values], "spread": _round(spread)}


class Run:
    """A stored run: its report's test and metrics, its benchmark setup and the directory holding its artifacts."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.report = json.loads((self.path / "ovperf-report.json").read_text())
        self.test = (self.report.get("tests") or [{}])[0]
        self.metrics = {m["name"]: m.get("value") for m in self.test.get("metrics", [])}
        own = self.path / "artifacts" / safe_name(self.test.get("nodeid", "")) / "benchmark-setup.json"
        setups = [own] if own.is_file() else sorted(self.path.glob("artifacts/*/benchmark-setup.json"))
        self.directory = setups[0].parent if setups else None
        self.setup = json.loads(setups[0].read_text()) if setups else {}
        self.topology = self.setup.get("topology", {})
        # The recipe's own block beside the topology names the sample.
        self.sample = next((key for key in self.setup if key not in ("schema_version", "topology")), None)
        self.passed = self.test.get("outcome") == "passed"

    def values(self, template: str | None) -> list:
        """A metric the setup names, by repetition (``{rep}``) as the dashboard reads it, or alone."""
        if template and REP not in template:
            return [self.metrics[template]] if self.metrics.get(template) is not None else []
        found = self.by_repetition(template)
        return [found[rep] for rep in sorted(found)]

    def by_repetition(self, template: str | None) -> dict[int, object]:
        """A metric the setup names with ``{rep}``: repetition -> its value (``None`` values left out)."""
        if not template or REP not in template:
            return {}
        head, tail = template.split(REP, 1)
        return {int(name[len(head):len(name) - len(tail)]): value for name, value in self.metrics.items()
                if name.startswith(head) and name.endswith(tail) and name[len(head):len(name) - len(tail)].isdigit()
                and value is not None}

    def mean(self, metrics: dict, fields: dict, scale: float | None = None) -> float | None:
        """The mean of the first metric ``metrics`` names among ``fields``, in this module's unit; a ``None``
        factor is a ratio of ``scale``."""
        for field, factor in fields.items():
            values = [v for v in self.values(metrics.get(field)) if _number(v)]
            if values and (factor is not None or scale):
                return sum(values) / len(values) * (factor if factor is not None else scale)
        return None

    def allowance(self, host: str, component: str) -> float | None:
        """A watched component's CPU allowance (its watcher's ``effective_cores``: the container's quota, cpuset or
        affinity), which its ``cpu.cgroup.utilization_ratio`` is a ratio of, from the watcher records kept in the run's
        attempt directories; ``None`` unless every repetition's record agrees."""
        if not self.directory:
            return None
        found = set()
        for path in self.directory.glob(f"*/{host}/artifacts/{component}/collector.json"):
            try:
                found.add(json.loads(path.read_text()).get("hardware", {}).get("cpu", {}).get("effective_cores"))
            except (OSError, ValueError):
                return None
        return found.pop() if len(found) == 1 and _number(next(iter(found))) and next(iter(found)) > 0 else None

    def unmeasured(self, reason: str) -> dict:
        """A section without its metrics: the run's failure explains it, else ``reason``."""
        return missing("not measured: the run failed before its measured window" if not self.passed else reason)

    def timelines(self) -> list[dict]:
        """The run's timelines, each step breakdown (``waterfall``) read in full as rows
        ``[start_s, end_s, kind, where, operation, label]``, whether stored packed, in chunks or as rows."""
        entries = [self.path / entry["artifact"] for entry in self.topology.get("timelines", [])]
        paths = entries or (sorted(self.directory.glob("*-timeline-*.json")) if self.directory else [])
        timelines = [json.loads(path.read_text()) for path in paths if path.is_file()]
        read = lambda artifact: json.loads((self.path / artifact).read_text())
        for timeline in timelines:
            waterfall = (timeline.get("spans") or {}).get("waterfall")
            if waterfall:
                timeline["spans"]["waterfall"] = {"source": waterfall.get("source"), "steps": stored_waterfall(waterfall, read)}
        return timelines


def _image(ref: str | None) -> str | None:
    """An image reference with its digest, if any, cut to 12 hex digits."""
    if not ref or DIGEST not in ref:
        return ref
    head, digest = ref.rsplit(DIGEST, 1)
    return f"{head}{DIGEST}{digest[:12]}"


def shape(run: Run) -> dict:
    topology = run.topology
    if not topology.get("hosts"):
        return missing("no benchmark-setup.json topology in the run")
    return {"source": "benchmark-setup.json topology", "setup": topology.get("setup", {}).get("label"),
            "nodes": {host["id"]: {"cpu": host.get("cpu_model"), "cores": host.get("logical_cores"),
                                   **({"capacity_cores": host["cpu_capacity_cores"], "capacity_basis": host.get("cpu_capacity_basis")}
                                      if host.get("cpu_capacity_cores") else {}),
                                   "ram_gib": _round(host["ram_bytes"] / 2**30) if host.get("ram_bytes") else None,
                                   "gpus": [gpu.get("name") for gpu in host.get("gpus", [])]} for host in topology["hosts"]},
            "cpu_budget": "each role's CPU is a ratio of its own allowance (container quota, cpuset or affinity); a node's "
                          "capacity is its CPU quota or cpuset where one applies (capacity_cores), else its logical cores"}


def failure(run: Run) -> dict:
    """Why a failed run failed: the first error an attempt recorded, else the report's reason (the test's check)."""
    for path in sorted(run.directory.glob("*/attempt.json")) if run.directory else ():
        for error in json.loads(path.read_text()).get("errors", []):
            return {"category": CAUSES.get(error.get("category"), "code"), "phase": error.get("phase"),
                    "detail": f"{error.get('type')}: {error.get('message')}"[:300], "source": "attempt.json"}
    return {"category": "test", "detail": (run.test.get("failure_reason") or "")[:300], "source": "run report"}


def _evidence_paths(run: Run):
    """The files the setup's ``evidence`` globs match, pattern by pattern."""
    for pattern in (run.topology.get("evidence") or {}).values():
        yield from sorted(run.directory.glob(pattern)) if run.directory else ()


def _recorded_error(path: Path):
    """The ``error`` a JSON output records; ``None`` when it records none or cannot be read."""
    try:
        return json.loads(path.read_text()).get("error") if path.suffix == ".json" else None
    except (ValueError, AttributeError):
        return None


def _evidence_errors(run: Run) -> list[dict]:
    """The ``error`` the sample's own JSON outputs (the evidence its recipe names) record, for a failure whose
    attempt error is generic (a process exit status)."""
    found = []
    for path in _evidence_paths(run):
        error = _recorded_error(path)
        if isinstance(error, str) and error and error not in [e["error"] for e in found]:
            found.append({"error": error[:300], "file": str(path.relative_to(run.path))})
    return found[:3]


def _check(values: list):
    """A check's value: one repetition's alone, else every repetition's; booleans pass only when all are true."""
    if values and all(isinstance(v, bool) for v in values):
        return all(values)
    return values[0] if len(values) == 1 else values or None


def workload(run: Run) -> dict:
    topology = run.topology
    sample, declared = topology.get("sample", {}), topology.get("workload", {})
    names = {**declared.get("checks", {}), **({"correctness": topology["measurement"]["correctness"]}
                                              if topology.get("measurement", {}).get("correctness") else {})}
    checks = {name: _check(run.values(metric)) for name, metric in names.items()}
    # The recipe's own fields, but the hosts' fingerprints (shape reports the hardware): what a sample key hashes.
    details = {key: value for key, value in _flat(run.setup.get(run.sample) or {}).items()
               if not key.startswith("hardware.") and key != "hardware"} if run.sample else {}
    section = {"source": "benchmark setup and run report", "sample": run.sample, "label": sample.get("label"),
               "key": sample.get("key"), "passed": run.passed, **({} if run.passed else {"failure": failure(run)})}
    if not run.passed and (errors := _evidence_errors(run)):
        section["failure"]["sample_errors"] = errors
    if details:
        section["details"] = details
    if "scale" in declared:
        section["scale"] = declared["scale"]
    else:
        section["scale_not_recorded"] = "the setup records no workload scale: runs are matched by the sample key"
    if checks:
        section["checks"] = checks
        section["failed_checks"] = sorted(name for name, value in checks.items() if value is False)
    return section


def step_time(timelines: list[dict]) -> dict | None:
    """The measured steps' time: percentiles over every repetition, the slowest steps, and the spread of the mean
    step time between consecutive blocks of one repetition (its steadiness: a noise floor even for one repetition)."""
    durations, spreads, slowest = [], [], []
    for timeline in timelines:
        steps = [s for s in timeline.get("steps", []) if _number(s.get("duration_s"))]
        durations += [s["duration_s"] for s in steps]
        slowest += [(s["duration_s"], timeline.get("repetition"), s.get("index")) for s in steps]
        size = len(steps) // BLOCKS
        if size:
            means = [sum(s["duration_s"] for s in steps[i * size:(i + 1) * size]) / size for i in range(BLOCKS)]
            spreads.append((max(means) - min(means)) / (sum(means) / BLOCKS))
    if not durations:
        return None
    ordered = sorted(durations)
    ms = lambda seconds: _round(seconds * 1000)
    return {"steps": len(durations), "p50_ms": ms(_percentile(ordered, .5)), "p95_ms": ms(_percentile(ordered, .95)),
            "max_ms": ms(ordered[-1]), "slowest": [{"repetition": rep, "step": index, "ms": ms(seconds)}
                                                   for seconds, rep, index in sorted(slowest, key=lambda s: -s[0])[:5]],
            **({"block_spread": _round(max(spreads))} if spreads else {})}


def speed(run: Run, timelines: list[dict] = ()) -> dict:
    measurement = run.topology.get("measurement", {})
    found = {key: [v for v in run.values(measurement.get(key)) if _number(v)] for key in SPEED}
    if not found["real_time_factor"] and not found["steps_per_s"]:
        named = [measurement[key] for key in SPEED[:2] if measurement.get(key)]
        if named and not any(REP in name for name in named) and any("{" in name for name in named):
            return missing(f"the benchmark setup names {named[0]!r}: one placeholder other than {{rep}} per run is not read")
        return run.unmeasured("not measured: the benchmark setup names no real-time factor or steps/s metric with values")
    section = {"source": "measurement metrics named by the benchmark setup",
               "repetitions": max(len(values) for values in found.values()),
               **{key: statistic(values) for key, values in found.items() if values}}
    if step_ms := [1000 / v for v in found["steps_per_s"] if v]:
        section["step_ms"] = statistic(step_ms)
    steps = step_time(timelines)
    if steps:
        section["step_time"] = steps
    return section


def _gpus(host: dict) -> dict:
    return {gpu["id"]: f"{host['id']}:{index}" for index, gpu in enumerate(host.get("gpus", []))}


def _role_cores(run: Run, component: dict, capacity: float | None) -> float | None:
    """A role's busy cores. Its CPU ratio is of its own allowance (container quota, cpuset or affinity), not of the
    node: ``cpu_cores`` named by the setup, else the ``<cpu_ratio>_cores`` ``reduce_resources`` records beside the
    ratio, else the ratio times the allowance its watcher recorded, else (no allowance recorded) times the node's
    capacity."""
    metrics = component.get("metrics") or {}
    if metrics.get("cpu_cores"):
        return run.mean(metrics, {"cpu_cores": 1})
    ratio = metrics.get("cpu_ratio")
    if not ratio:
        return None
    cores = run.mean({"cpu_cores": ratio + "_cores"}, {"cpu_cores": 1})
    if cores is not None:
        return cores
    allowance = run.allowance(component["host"], component["id"])
    return run.mean(metrics, {"cpu_ratio": None}, allowance or capacity)


def _roles_usage(run: Run, capacity: dict) -> dict:
    """Each role's CPU cores and RAM, as far as they are measured."""
    roles = {}
    for component in run.topology.get("components", []):
        role = {"cpu_cores": _role_cores(run, component, capacity.get(component["host"])),
                "ram_gib": run.mean(component.get("metrics") or {}, RAM)}
        roles[component["id"]] = {key: _round(value) for key, value in role.items() if value is not None}
    return roles


def _busy_share(busy: list[float], capacity: float | None) -> float | None:
    """The share of a node's capacity its roles' busy cores make up."""
    return sum(busy) / capacity if busy and capacity else None


def _node_cpu(run: Run, host: dict, roles: dict, capacity: float | None) -> tuple[dict, float | None]:
    """A node's CPU entry (its capacity, the cores its roles keep busy, the measured share of every process on it)
    and its share of the capacity: measured, else the roles' cores summed."""
    node = host["id"]
    busy = [roles[c["id"]]["cpu_cores"] for c in run.topology.get("components", [])
            if c["host"] == node and "cpu_cores" in roles[c["id"]]]
    measured = run.mean(host.get("metrics") or {}, {"cpu_ratio": 1})
    entry = {}
    if not busy and measured is None:
        return entry, None
    if capacity:
        entry["capacity_cores"] = capacity
        entry["capacity_basis"] = host.get("cpu_capacity_basis") or "logical_cores, no CPU quota recorded"
    if busy:
        entry["cpu_cores"] = _round(sum(busy))
    if measured is not None:  # Every process on the node, not only the roles.
        entry["node_cpu_share"] = _round(measured)
        if capacity:
            entry["node_cpu_cores"] = _round(measured * capacity)
    share = measured if measured is not None else _busy_share(busy, capacity)
    if share is not None:
        entry["cpu_share"] = _round(share)
    return entry, share


def _node_gpus(run: Run, host: dict) -> dict[str, dict]:
    """A node's measured GPUs by index: their mean utilization and memory."""
    found = {}
    for index, gpu in enumerate(host.get("gpus", [])):
        metrics = gpu.get("metrics") or {}
        usage = {"utilization": run.mean(metrics, GPU_BUSY), "memory_gib": run.mean(metrics, GPU_MEMORY)}
        usage = {key: _round(value) for key, value in usage.items() if value is not None}
        if usage:
            found[str(index)] = usage
    return found


def resources(run: Run) -> tuple[dict, dict]:
    """The resources section (per node, and what is saturated) and each role's CPU cores and RAM.

    A node's CPU share is of its capacity: its CPU quota or cpuset where one applies (a container or a Kubernetes
    pod; ``cpu_capacity_cores``), else its logical cores. With a node CPU series (``metrics.cpu_ratio`` on the host:
    every process on the node, over that capacity) the share is measured; otherwise it is the roles' cores summed."""
    hosts = run.topology.get("hosts", [])
    capacity = {host["id"]: host.get("cpu_capacity_cores") or host.get("logical_cores") for host in hosts}
    roles = _roles_usage(run, capacity)
    nodes, saturated = {}, []
    for host in hosts:
        node = host["id"]
        entry, share = _node_cpu(run, host, roles, capacity.get(node))
        if share is not None and share >= SATURATED:
            saturated.append(f"{node} CPU")
        gpus = _node_gpus(run, host)
        if gpus:
            entry["gpus"] = gpus
            saturated += [f"{node} GPU {index}" for index, usage in gpus.items() if usage.get("utilization", 0) >= SATURATED]
        if entry:
            nodes[node] = entry
    if not nodes:
        return run.unmeasured("not measured: the benchmark setup names no collector metric with values in the run"), roles
    return {"source": "ovperf-collector measured-window means named by the benchmark setup; a role's CPU ratio is of its "
                      "own allowance, a node's share of its capacity_cores", "nodes": nodes,
            "saturated": saturated}, roles


def _span_source(timelines: list[dict]) -> str | None:
    """Why the timelines hold no YATP spans, or ``None`` when they do."""
    if not timelines:
        return "no span source: the run stored no timeline"
    if not any(timeline.get("spans") for timeline in timelines):
        why = next((w for t in timelines for w in t.get("warnings", []) if "YATP" in w), "the run recorded no YATP spans")
        return f"no span source: {why}"
    return None


def _per_step(counter: Counter, steps: int, top: int | None = None) -> dict:
    return {key: _round(value / steps * 1000) for key, value in counter.most_common(top)}


def declared_waits(run: Run) -> dict[str, dict]:
    """The topology's ``waits``: per span operation, the roles it waits on as the recipe names them (``on``) and the
    topology's roles they match.

    A declaration is the roles (an id, a pattern or a list of them) or ``{"on": roles, "label": ..., "evidence": ...}``:
    the ``label`` says what the span really holds when it is not a pure wait (work of its own role around the wait),
    and ``evidence`` names the label of the setup's ``evidence`` (the sample's own finer spans) that shows its inside."""
    roles = [component["id"] for component in run.topology.get("components", [])]
    found = {}
    for operation, declared in (run.topology.get("waits") or {}).items():
        on = declared.get("on", []) if isinstance(declared, dict) else declared
        patterns = [on] if isinstance(on, str) else list(on)
        found[operation] = {"on": ", ".join(patterns), "roles": [r for r in roles if any(fnmatchcase(r, p) for p in patterns)],
                            **{key: declared[key] for key in ("label", "evidence") if isinstance(declared, dict) and declared.get(key)}}
    return found


def _segment(row: list) -> tuple[str, str]:
    """A breakdown row's role (empty when YATP placed it nowhere) and operation."""
    return row[3].partition(" · ")[2] or row[3], row[4]


def _wait_label(operation: str, waits: dict) -> str:
    """A declared wait as its reason: the operation and what it waits on, or what the recipe says it holds."""
    found = waits[operation]
    return f"{operation} ({found['label']})" if found.get("label") else f"{operation} (on {found['on']})"


class _Path:
    """The critical path summed over the measured steps: per role its work, the steps it dominates and the barrier
    phases it finished last, with the waits, gaps and the step span's own time."""

    def __init__(self):
        self.work, self.yatp_waits, self.declared, self.operations, self.critical, self.latest = (Counter() for _ in range(6))
        self.gaps = self.steps = self.phases = self.unexplained = self.nowhere = 0

    def add_timeline(self, spans: dict, waits: dict):
        for rows in (spans.get("waterfall") or {}).get("steps", {}).values():
            self.add_step(rows, waits)
        for step in (spans.get("phases") or {}).get("steps", {}).values():
            for phase in step["phases"]:
                if phase.get("latest"):
                    self.latest[phase["latest"]] += 1
                    self.phases += 1

    def add_step(self, rows: list, waits: dict):
        step = Counter()
        # The step's own span opens the breakdown; time left in it is covered by no child span or link.
        root = next(((where, operation) for start, end, kind, where, operation, *_ in rows if kind == "local"), None)
        for row in rows:
            if row[0] is not None and row[1] is not None:
                self._add_segment(row, root, waits, step)
        if step:
            self.critical[max(step, key=step.get)] += 1
        self.work += step
        self.steps += 1

    def _add_segment(self, row: list, root: tuple | None, waits: dict, step: Counter):
        start, end, kind, where, operation = row[:5]
        seconds = end - start
        if kind == "local" and (where, operation) == root:
            self.unexplained += seconds
        if kind == "wait":
            self.yatp_waits[operation or "unlabeled"] += seconds
        elif kind == "gap":
            self.gaps += seconds
        else:
            self._add_work(row, seconds, waits, step)

    def _add_work(self, row: list, seconds: float, waits: dict, step: Counter):
        role, operation = _segment(row)
        if operation in waits:
            self.declared[operation] += seconds
        elif not role:  # Work YATP placed on no role: counted in the step, not in a role.
            self.nowhere += seconds
        else:
            step[role] += seconds
            self.operations[f"{role} · {operation}"] += seconds


def _ratio(part: float, whole: float):
    return _round(part / whole) if whole else None


def _no_breakdowns(timelines: list[dict]) -> str:
    """Why the spans hold no step breakdown."""
    computed = sum(((t.get("spans") or {}).get("capture_check") or {}).get("breakdowns", 0) for t in timelines)
    return (f"YATP computed {computed} step breakdowns, but the recipe's measured steps carry no YATP event to join them"
            if computed else "spans without YATP step breakdowns: the sample links no keyed spans to its measured steps")


def _critical_section(path: _Path, waits: dict) -> tuple[dict, dict]:
    """The bottleneck section and the per-role critical path of the steps summed in ``path``."""
    steps = path.steps
    waited = path.yatp_waits + Counter({_wait_label(operation, waits): seconds for operation, seconds in path.declared.items()})
    total = sum(path.work.values()) + sum(waited.values()) + path.gaps + path.nowhere
    roles = {role: {"critical_path_ms": _round(path.work[role] / steps * 1000), "critical_steps": _round(path.critical[role] / steps),
                    **({"last_in_phase": _round(path.latest[role] / path.phases)} if path.latest[role] else {})}
             for role in set(path.work) | set(path.latest)}
    section = {"source": "YATP step breakdowns in the timelines", "steps": steps,
               "critical_path_ms": _round(total / steps * 1000),
               "wait_share": _ratio(sum(waited.values()), total),
               "unprofiled_share": _ratio(path.gaps, total),
               # The step span's own time: work the spans and links do not break down (an unspanned call, a wait on
               # another thread or process without a link rule).
               "step_span_share": _ratio(path.unexplained, total),
               "waits_ms": _per_step(waited, steps, TOP), "operations_ms": _per_step(path.operations, steps, TOP)}
    if path.declared:
        section["declared_waits"] = {
            "source": "the waits the benchmark setup's topology declares (not YATP links)",
            "operations": {operation: {**waits[operation], "ms": _round(seconds / steps * 1000), "share": _ratio(seconds, total)}
                           for operation, seconds in path.declared.most_common()}}
    return section, roles


def bottleneck(timelines: list[dict], waits: dict | None = None) -> tuple[dict, dict]:
    """The bottleneck section and, per role, its critical-path ms per step, the share of steps it dominates and the
    share of barrier phases it finished last.

    YATP's step breakdown is each step's critical path as consecutive segments: a role's work (``where`` is
    ``host · role``), a wait (its ``operation`` is the reason) or an unprofiled gap. A work segment whose operation
    the recipe declares a wait (``waits``, from ``declared_waits``) is waiting on the roles it names instead."""
    absent = _span_source(timelines)
    if absent:
        return missing(absent), {}
    waits = waits or {}
    path = _Path()
    for timeline in timelines:
        if timeline.get("spans"):  # A repetition without spans (none in its window) adds no step; ``trace`` says so.
            path.add_timeline(timeline["spans"], waits)
    if not path.steps:
        return missing(_no_breakdowns(timelines)), {}
    return _critical_section(path, waits)


def trace(timelines: list[dict]) -> dict:
    """How far the timelines' spans can be trusted: which repetitions have spans, YATP's capture check (a failed
    one, e.g. a host without clock alignment, makes cross-host timings unreliable) and spans not kept."""
    if not timelines:
        return missing("no timeline in the run")
    traced = [t for t in timelines if (t.get("spans") or {}).get("spans") or (t.get("spans") or {}).get("chunks")]
    section = {"source": "the timelines", "repetitions": len(timelines), "with_spans": len(traced)}
    linkers = sorted({t["spans"]["linker"] for t in traced if t["spans"].get("linker")})
    if linkers:
        section["linked_by"] = linkers
    checks = [(t["spans"].get("capture_check") or {}) for t in traced]
    if any(checks):
        problems = sorted({problem for check in checks for problem in check.get("problems", [])})
        section["capture_check"] = {"passed": all(check.get("passed") for check in checks if check), "problems": problems}
    cut = [(t["spans"]["cut_at_s"], t.get("duration_s")) for t in traced if "cut_at_s" in t["spans"]]
    if cut:
        section["spans_not_kept"] = sum(t["spans"].get("truncated", 0) for t in traced)
        covers = [at / duration for at, duration in cut if duration]
        section["spans_cover"] = _round(min(covers)) if covers else None
    warnings = sorted({w for t in timelines for w in t.get("warnings", [])})
    if warnings:
        section["warnings"] = warnings
    return section


def _span_rows(run: Run, spans: dict, start_s: float = float("-inf"), end_s: float = float("inf")):
    """A timeline's span rows ``[lane, name, start_s, duration_s]`` by start time, each with its thread (``None``
    when the producers record none), chunk by chunk when it has chunks; only the chunks reaching into
    ``[start_s, end_s]``."""
    for chunk in spans.get("chunks", []):
        if chunk.get("end_s", end_s) >= start_s and chunk.get("start_s", start_s) <= end_s:
            document = json.loads((run.path / chunk["artifact"]).read_text())
            yield from zip(document["spans"], document.get("tid") or repeat(None))
    if not spans.get("chunks"):
        yield from zip(spans["spans"], spans.get("tid") or repeat(None))


class _Thread:
    """One thread's outermost spans, fed by start time: their time and count per operation and the measured window
    they cover. A span inside the current outermost one is nested and skipped; one with the same start that lasts
    longer encloses it and takes its place."""

    def __init__(self):
        self.start = self.end = float("-inf")
        self.top, self.seconds, self.count, self.busy = None, Counter(), Counter(), 0.0

    def add(self, start: float, end: float, operation: str, low: float, high: float):
        if start < self.end:
            if end <= self.end:
                return
            if start <= self.start:
                self.seconds[self.top] -= self.end - self.start
                self.count[self.top] -= 1
            self.busy += max(0.0, min(end, high) - max(self.end, low))
        else:
            self.busy += max(0.0, min(end, high) - max(start, low))
        self.start, self.end, self.top = start, end, operation
        self.seconds[operation] += end - start
        self.count[operation] += 1


def _threads(found: dict, repetition, steps: int, window: float) -> dict:
    """A role's threads in one repetition, busiest first: each one's busy share and its outermost operations' ms per
    step (the work it does one after another)."""
    ranked = sorted(found.items(), key=lambda item: -item[1].busy)
    return {"repetition": repetition, "count": len(found),
            "busiest": [{"tid": tid, "busy": _round(thread.busy / window) if window > 0 else None,
                         "operations": {op: _round(seconds / steps * 1000) for op, seconds in thread.seconds.most_common(4)
                                        if seconds / steps >= 5e-5}}
                        for tid, thread in ranked[:THREADS]]}


def _union(intervals: list[tuple[float, float]]) -> float:
    """The time ``(start, end)`` intervals cover together."""
    covered, reach = 0.0, float("-inf")
    for start, end in sorted(intervals):
        if end > reach:
            covered += end - max(start, reach)
            reach = end
    return covered


def _measured_window(timeline: dict) -> tuple[float, float]:
    """The measured window of a timeline: from its first measured step's start to its last one's end, else its duration."""
    measured = [step for step in timeline.get("steps", []) if "start_s" in step and "end_s" in step]
    return (measured[0]["start_s"], measured[-1]["end_s"]) if measured else (0.0, timeline.get("duration_s") or 0.0)


def _role_threads(mine: dict, timeline: dict, low: float, high: float) -> dict:
    """The threads of each role in one timeline, none without steps."""
    count = len(timeline.get("steps", []))
    if not count:
        return {}
    span = high - low if high < float("inf") else 0.0
    return {role: _threads(found, timeline.get("repetition"), count, span) for role, found in mine.items()}


def _by_load(item: tuple[str, dict]) -> tuple[bool, float]:
    """A role's operations in order: serial ones by time, then overlapping ones by busy share."""
    found = item[1]
    return bool(found.get("overlaps")), -(found["busy"] or 0) if found.get("overlaps") else -found["ms"]


def _covering(found: dict, role: str, length: float, lanes: dict) -> dict:
    """What a role's spans cover of a step ``length`` long: the share, and the operation covering most of it."""
    mine = {operation: _union(spans) for (owner, operation), spans in found.items() if owner == role}
    # A serial operation says what the role was doing; an overlapping one (a request in flight) only that it was involved.
    serial = [operation for operation in mine if not lanes[role]["operations"][operation].get("overlaps")]
    top = max(serial or mine, key=mine.get)
    union = _union([i for (owner, _), spans in found.items() if owner == role for i in spans])
    return {"busy": _round(union / length), "operation": top, "operation_busy": _round(mine[top] / length)}


class _LaneTally:
    """The spans of the timelines summed per role and operation, in one pass over each timeline's span rows."""

    def __init__(self, run: Run, watched: dict):
        self.run, self.watched = run, watched
        self.totals, self.counts, self.busy, self.inside, self.threads = {}, {}, {}, {}, {}
        self.steps = self.window = 0

    def add_timeline(self, timeline: dict):
        spans = timeline.get("spans") or {}
        if not (spans.get("spans") or spans.get("chunks")):
            return
        low, high = _measured_window(timeline)
        self.steps += len(timeline.get("steps", []))
        self.window += high - low
        if high <= low:  # No measured window: spans are not clipped and no busy share is given.
            low, high = float("-inf"), float("inf")
        stalls = [(key, step["start_s"], step["end_s"]) for key, step in self.watched.items() if key[0] == timeline.get("repetition")]
        mine = self._scan(spans, low, high, stalls)
        if mine:
            self.threads = _role_threads(mine, timeline, low, high)

    def _scan(self, spans: dict, low: float, high: float, stalls: list) -> dict:
        """Sum one timeline's span rows; the outermost spans per thread of each role, while no timeline gave threads."""
        lanes, names, intervals, mine = spans["lanes"], spans["names"], {}, {}
        for (lane, name, start, length), tid in _span_rows(self.run, spans):
            role, operation, end = lanes[lane]["component"], names[name], start + length
            if tid is not None and not self.threads:
                mine.setdefault(role, {}).setdefault(tid, _Thread()).add(start, end, operation, low, high)
            self.totals.setdefault(role, Counter())[operation] += length
            self.counts.setdefault(role, Counter())[operation] += 1
            if min(end, high) > max(start, low):
                intervals.setdefault((role, operation), []).append((max(start, low), min(end, high)))
            self._stalled(stalls, role, operation, start, end)
        for (role, operation), found in intervals.items():
            self.busy.setdefault(role, Counter())[operation] += _union(found)
        return mine

    def _stalled(self, stalls: list, role: str, operation: str, start: float, end: float):
        for key, first, last in stalls:
            if start < last and end > first:
                self.inside.setdefault(key, {}).setdefault((role, operation), []).append((max(start, first), min(end, last)))

    def lanes(self) -> dict:
        lanes = {}
        for role, found in self.totals.items():
            operations = {operation: self._operation(role, operation, seconds) for operation, seconds in found.items()}
            lanes[role] = {"operations": dict(sorted(operations.items(), key=_by_load)),
                           "spans_per_step": _round(sum(self.counts[role].values()) / self.steps),
                           **({"threads": self.threads[role]} if role in self.threads else {})}
        return lanes

    def _operation(self, role: str, operation: str, seconds: float) -> dict:
        covered = self.busy.get(role, Counter())[operation]
        return {"ms": _round(seconds / self.steps * 1000), "per_step": _round(self.counts[role][operation] / self.steps),
                "busy": _round(covered / self.window) if self.window > 0 else None,
                **({"overlaps": True} if seconds > covered * OVERLAP else {})}

    def covered(self, lanes: dict) -> dict:
        covered = {}
        for key, found in self.inside.items():
            length = self.watched[key]["end_s"] - self.watched[key]["start_s"]
            for role in sorted({role for role, _ in found}):
                covered.setdefault(key, {})[role] = _covering(found, role, length, lanes)
        return covered


def span_lanes(run: Run, timelines: list[dict], watched: dict | None = None) -> tuple[dict, dict]:
    """Per role, its span operations per measured step, its spans per step and, when the spans carry threads, its
    busiest threads; with ``watched`` steps (``(repetition, index)`` -> step), what each role's spans covered in each
    of them.

    An operation has its summed span time (nested and overlapping spans included: a lane's load, not the critical
    path) and count per step, and its busy share of the measured window, the union of its spans. An operation whose
    summed time exceeds its busy time overlaps itself (concurrent requests, say): it is marked and ranked after the
    serial ones, which are ranked by time. A watched step gets per role the share of it the role's spans cover and
    the operation covering most of it.

    A thread runs its outermost spans one after another: per role, the threads of the first repetition that records
    them, with the share of the measured window each is busy and the operations it spends that time in, so the serial
    work of a role shows even when enclosing or concurrent operations outweigh it."""
    tally = _LaneTally(run, watched or {})
    for timeline in timelines:
        tally.add_timeline(timeline)
    if not tally.steps:
        return {}, {}
    lanes = tally.lanes()
    return lanes, tally.covered(lanes)


def _segment_name(row: list, waits: dict) -> str:
    """A breakdown row as what it spent the time on: a wait's reason, a gap, or a role's operation."""
    kind = row[2]
    if kind == "wait":
        return row[4] or "unlabeled"
    if kind == "gap":
        return "unprofiled"
    role, operation = _segment(row)
    return _wait_label(operation, waits) if operation in waits else f"{role} · {operation}"


def _critical_segments(rows: list, waits: dict) -> Counter:
    """A step's breakdown time per segment."""
    segments = Counter()
    for row in rows:
        if row[0] is not None and row[1] is not None:
            segments[_segment_name(row, waits)] += row[1] - row[0]
    return segments


def step_causes(timelines: list[dict], slowest: list[dict], waits: dict, covered: dict) -> bool:
    """Give each of the slowest steps what took its time, as recorded: its heaviest critical-path segment (YATP's
    breakdown of that step; a declared wait as what it waits on) and, from ``span_lanes``, the share of the step each
    role's spans cover with the operation covering most of it. Whether any step got a cause."""
    by_repetition = {timeline.get("repetition"): timeline for timeline in timelines}
    found = False
    for entry in slowest:
        timeline = by_repetition.get(entry["repetition"]) or {}
        rows = ((timeline.get("spans") or {}).get("waterfall") or {}).get("steps", {}).get(str(entry["step"]), [])
        segments = _critical_segments(rows, waits)
        if segments:
            segment, seconds = segments.most_common(1)[0]
            entry["critical"] = {"segment": segment, "ms": _round(seconds * 1000)}
        if (entry["repetition"], entry["step"]) in covered:
            entry["roles_busy"] = covered[(entry["repetition"], entry["step"])]
        found = found or "critical" in entry or "roles_busy" in entry
    return found


def _traced(timeline: dict) -> bool:
    return bool((timeline.get("spans") or {}).get("spans") or (timeline.get("spans") or {}).get("chunks"))


def pick_step(timelines: list[dict], which: str = "median") -> tuple[dict, dict, int] | None:
    """A measured step of a repetition with spans, its timeline and how many steps it was picked from: ``median``
    (the step of median duration over every repetition), ``slowest``, or ``<repetition>:<index>``."""
    found = [(step["end_s"] - step["start_s"], order, timeline, step) for timeline in timelines if _traced(timeline)
             for order, step in enumerate(timeline.get("steps", [])) if "start_s" in step and "end_s" in step]
    if which in ("median", "slowest"):
        ordered = sorted(found, key=lambda item: item[:2])
        if not ordered:
            return None
        index = len(ordered) // 2 if which == "median" else -1
        return (*ordered[index][2:], len(found))
    repetition, _, index = which.partition(":")
    return next(((timeline, step, len(found)) for *_, timeline, step in found
                 if str(timeline.get("repetition")) == repetition and str(step.get("index")) == index), None)


def _offset_ms(seconds: float, first: float) -> float:
    return round((seconds - first) * 1000, 3)


def _wanted(role: str, roles) -> bool:
    return not roles or any(fnmatchcase(role, pattern) for pattern in roles)


def _step_rows(run: Run, spans: dict, first: float, last: float, roles) -> list[tuple]:
    """``(role, thread, start_s, end_s, operation)`` of every span reaching into the step, of the wanted roles."""
    rows = []
    for (lane, name, start, length), tid in _span_rows(run, spans, first, last):
        if start >= last:
            break
        role = spans["lanes"][lane]["component"]
        if start + length > first and _wanted(role, roles):
            rows.append((role, tid, start, start + length, spans["names"][name]))
    return rows


def _role_spans(rows: list[tuple], first: float, minimum_ms: float, hidden: Counter) -> dict:
    """Per role, the span rows ``[offset_ms, ms, operation, thread, depth, idle_ms]`` in time order; the spans shorter
    than ``minimum_ms`` are counted in ``hidden``."""
    by_role, stacks, reach = {}, {}, {}
    for role, tid, start, end, name in sorted(rows, key=lambda row: (row[2], -row[3])):
        stack = stacks.setdefault((role, tid), [])
        while stack and stack[-1] <= start:
            stack.pop()
        idle = None
        if not stack:
            if (role, tid) in reach:
                idle = round(max(0.0, start - reach[(role, tid)]) * 1000, 3)
            reach[(role, tid)] = end
        depth = len(stack)
        stack.append(end)
        if (end - start) * 1000 < minimum_ms:
            hidden["spans"] += 1
            continue
        by_role.setdefault(role, []).append([_offset_ms(start, first), round((end - start) * 1000, 3), name, tid, depth, idle])
    return by_role


def _critical_path(spans: dict, step: dict, waits: dict, first: float, minimum_ms: float, hidden: Counter) -> list[list]:
    """YATP's breakdown of the step as ``[offset_ms, ms, kind, where, operation]``; the segments shorter than
    ``minimum_ms`` are counted in ``hidden``."""
    path = []
    for row in ((spans.get("waterfall") or {}).get("steps") or {}).get(str(step.get("index")), []):
        start, end, kind, where, operation = row[:5]
        if start is None or end is None:
            continue
        if (end - start) * 1000 < minimum_ms:
            hidden["segments"] += 1
            continue
        named = _wait_label(operation, waits) if kind != "wait" and operation in waits else operation
        path.append([_offset_ms(start, first), round((end - start) * 1000, 3), kind, where, named or (row[5] if len(row) > 5 else "")])
    return path


def anatomy(run: Run, timelines: list[dict], which: str = "median", roles=(), minimum_ms: float = 0.0) -> dict:
    """One measured step as its spans ran, read from the timeline rows alone: per role, every span reaching into
    the step (the previous step's work still running at its start, the next step's begun before its end) in time
    order, as ``[offset_ms, ms, operation, thread, depth, idle_ms]``: its start from the step start, its thread, how
    deep it is nested in other spans of that thread and, for an outermost span, the thread's idle time since its
    previous outermost span (``None`` for the first one seen). With it, YATP's critical-path breakdown of the step,
    ``[offset_ms, ms, kind, where, operation]``, a wait the recipe declares named as one. ``roles`` (ids or
    ``fnmatch`` patterns) keeps those roles; ``minimum_ms`` leaves out shorter spans and segments, counted in
    ``hidden``."""
    found = pick_step(timelines, which)
    if found is None:
        return missing(f"no step {which!r} with span rows in the timelines" if any(map(_traced, timelines))
                       else _span_source(timelines) or "no span rows in the timelines")
    timeline, step, picked = found
    spans, first, last = timeline["spans"], step["start_s"], step["end_s"]
    hidden = Counter()
    by_role = _role_spans(_step_rows(run, spans, first, last, roles), first, minimum_ms, hidden)
    path = _critical_path(spans, step, declared_waits(run), first, minimum_ms, hidden)
    return {"source": "span rows and YATP step breakdowns in the timelines", "repetition": timeline.get("repetition"),
            "step": step.get("index"), "picked": which, "of_steps": picked, "ms": round((last - first) * 1000, 3),
            "start_s": first, "critical_path": path, "roles": by_role, **({"hidden": dict(hidden)} if hidden else {})}


def compact_anatomy(found: dict, lanes: dict) -> dict:
    """The summary's view of one step's anatomy: per role, its longest outermost spans of serial operations (at least
    ``ANATOMY_MS``, at most ``ANATOMY_SPANS``) in time order, as ``[offset_ms, ms, operation]``."""
    if "missing" in found:
        return found
    roles = {}
    for role, rows in found["roles"].items():
        serial = [row for row in rows if row[4] == 0 and row[1] >= ANATOMY_MS
                  and not lanes.get(role, {}).get("operations", {}).get(row[2], {}).get("overlaps")]
        kept = sorted(sorted(serial, key=lambda row: -row[1])[:ANATOMY_SPANS], key=lambda row: row[0])
        if kept:
            roles[role] = [[round(row[0], 1), round(row[1], 1), row[2]] for row in kept]
    return {"source": found["source"], "repetition": found["repetition"], "step": found["step"],
            "picked": found["picked"], "ms": round(found["ms"], 1), "roles": roles}


def _across(operations: list[dict], operation: str, field: str) -> list:
    """One field of an operation in each role's operations."""
    return [ops[operation][field] for ops in operations]


def _frequent(operations: list[dict], common: list[str]) -> str:
    """The operation roles split most unevenly among those they run more than once per step (per request, not per
    frame), else the most frequent one."""
    repeated = [op for op in common if max(_across(operations, op, "per_step")) > 1]
    if not repeated:
        return max(common, key=lambda op: max(_across(operations, op, "per_step")))

    def unevenness(op: str) -> float:
        counts = _across(operations, op, "per_step")
        return max(counts) / (min(counts) or 1e-9)
    return max(repeated, key=unevenness)


def _balance_kind(kind: str, roles: list[str], lanes: dict) -> dict | None:
    """One kind's roles side by side, ``None`` when they share no operation."""
    operations = [lanes[role]["operations"] for role in roles]
    common = sorted(set.intersection(*(set(ops) for ops in operations))) if len(roles) > 1 else []
    if not common:
        return None
    often = _frequent(operations, common)
    per_step = dict(sorted(((role, lanes[role]["operations"][often]["per_step"]) for role in roles), key=lambda i: -i[1]))
    entry = {"kind": kind, "source": "span rows in the timelines",
             "count": {"operation": often, "per_step": per_step},
             "uneven": _round(max(per_step.values()) / min(per_step.values())) if min(per_step.values()) else None}
    serial = [op for op in common if not any(ops[op].get("overlaps") for ops in operations)]
    if serial:
        work = max(serial, key=lambda op: max(_across(operations, op, "ms")))
        ms = dict(sorted(((role, lanes[role]["operations"][work]["ms"]) for role in roles), key=lambda i: -i[1]))
        entry["work"] = {"operation": work, "ms": ms, "busy": {role: lanes[role]["operations"][work]["busy"] for role in ms},
                         "slowest": next(iter(ms))}
    return entry


def balance(run: Run, lanes: dict) -> list[dict]:
    """Roles of one ``kind`` in the topology side by side, from their span operations: an operation they all run,
    with each role's count per step and how unevenly they split it, and the serial operation they spend most time
    in, with the slowest role (which gates a step that waits on all of them)."""
    kinds = {}
    for component in run.topology.get("components", []):
        if component.get("kind") and component["id"] in lanes:
            kinds.setdefault(component["kind"], []).append(component["id"])
    entries = [_balance_kind(kind, roles, lanes) for kind, roles in kinds.items()]
    return [entry for entry in entries if entry]


def _link_counts(run: Run, timelines: list[dict]) -> tuple[Counter, int]:
    """Calls per ``(caller role, called role, cross-node)`` from YATP's links, with links lost between chunks."""
    calls, lost = Counter(), 0
    for timeline in timelines:
        spans = timeline.get("spans") or {}
        if not spans.get("links"):
            continue
        lost += spans.get("cross_chunk_links", 0)
        chunks = [json.loads((run.path / chunk["artifact"]).read_text()) for chunk in spans.get("chunks", [])] or [spans]
        lanes = spans["lanes"]
        for chunk in chunks:
            rows = chunk["spans"]
            for call, work, _ in (chunk.get("links") or {}).get("spans", []):
                a, b = lanes[rows[call][0]], lanes[rows[work][0]]
                calls[(a["component"], b["component"], a["host"] != b["host"])] += 1
    return calls, lost


EBPF, SOCK_DIAG, INTERFACE = "ebpf", "sock_diag", "interface counters"  # What measured a connection's bytes.
SAMPLED = ("tcp", "udp-flow")  # Connection kinds whose bytes a traffic sampler measured (``ovperf.multinode.tcp``).
TOOLS = {EBPF: "per-flow kernel packet counters (eBPF flow tracer), TCP and UDP, short-lived connections included",
         SOCK_DIAG: "per-connection kernel TCP counters (tcp_info via the sock_diag TCP sampler), TCP only",
         INTERFACE: "peers' interface byte counters named by the benchmark setup (all of a peer's traffic)"}


def measured_by(connection: dict) -> str:
    """The tool that measured a connection's bytes: a sampled edge's own ``measured_by`` (``ebpf``, ``sock_diag`` or
    ``ebpf+sock_diag``), else its ``traffic_source``; a sampled edge from before the flow tracer names none and was
    the TCP sampler's, the only one there was. Anything else a recipe declared with byte metrics is a peer's
    interface counters."""
    if connection.get("kind") not in SAMPLED and not connection.get("traffic"):
        return INTERFACE
    tool = connection.get("measured_by") or connection.get("traffic_source") or SOCK_DIAG
    return f"{EBPF}+{SOCK_DIAG}" if tool == "mixed" else tool


def _flow(run: Run, connection: dict, node: dict) -> dict | None:
    rate = run.mean(connection.get("metrics") or {}, {"network_MB_per_s": 1})
    if rate is None:
        return None
    protocol = connection.get("protocol") or {"tcp": "tcp", "udp-flow": "udp"}.get(connection.get("kind"))
    return {"from": connection["source"], "to": connection["target"], "MB_per_s": _round(rate),
            "cross_node": node.get(connection["source"]) != node.get(connection["target"]),
            **({"kind": connection["kind"]} if connection.get("kind") else {}),
            **({"protocol": protocol} if protocol else {}), "measured_by": measured_by(connection)}


def _reductions(run: Run) -> list[dict]:
    """The traffic reductions the run stored (``<prefix>-tcp-<N>.json``), each with its ``repetition``."""
    found = []
    for path in sorted(run.directory.glob("*-tcp-*.json")) if run.directory else ():
        rep = path.stem.rsplit("-tcp-", 1)[1]
        try:
            found.append({**json.loads(path.read_text()), "repetition": int(rep) if rep.isdigit() else rep})
        except (OSError, ValueError):
            continue
    return found


def traffic_measurement(run: Run) -> dict:
    """Which tools measured the run's traffic, from the setup's ``traffic_sources`` (``hosts`` and their
    ``sources_line``) and the traffic reductions: per repetition the hosts that fell back from eBPF and why
    (``fallback``), the eBPF-versus-tcp_info ``cross_check`` verdict, the bytes no owner held inside the release's
    Pods and containers (``unowned_bytes``), the rest of the hosts' traffic outside the release
    (``host_traffic_bytes``, information only), and the reductions' ``warnings`` and ``notes``. Empty for a run from before the flow tracer."""
    reductions = _reductions(run)
    recorded = run.topology.get("traffic_sources") or traffic_sources({r["repetition"]: r for r in reductions}) or {}
    found = {}
    if recorded.get("hosts"):
        found["traffic_sources"], found["sources_line"] = recorded["hosts"], recorded.get("line")
    fallback = [{"repetition": r["repetition"], **entry} for r in reductions for entry in r.get("fallback") or []]
    verdicts = {r["repetition"]: (r.get("cross_check") or {}).get("verdict") for r in reductions}
    def unowned_sum(reduced: dict, host: bool) -> float:
        return sum(entry.get("bytes", 0) for entry in (reduced.get("unowned") or {}).values()
                   if isinstance(entry, dict) and _number(entry.get("bytes")) and (entry.get("scope") == "host") == host)

    unowned = {r["repetition"]: unowned_sum(r, False) for r in reductions}
    outside = {r["repetition"]: unowned_sum(r, True) for r in reductions}
    warned = [f"repetition {r['repetition']}: {warning}" for r in reductions for warning in r.get("warnings") or []]
    noted = [f"repetition {r['repetition']}: {note}" for r in reductions for note in r.get("notes") or []]
    if fallback:
        found["fallback"] = fallback
    if any(verdicts.values()):
        found["cross_check"] = {rep: verdict for rep, verdict in verdicts.items() if verdict}
    if any(unowned.values()):
        found["unowned_bytes"] = {rep: value for rep, value in unowned.items() if value}
    if any(outside.values()):
        found["host_traffic_bytes"] = {rep: value for rep, value in outside.items() if value}
    if warned:
        found["warnings"] = warned
    if noted:
        found["notes"] = noted
    return found


def traffic(run: Run, timelines: list[dict]) -> dict:
    node = {component["id"]: component["host"] for component in run.topology.get("components", [])}
    flows = [flow for flow in (_flow(run, connection, node) for connection in run.topology.get("connections", [])) if flow]
    calls, lost = _link_counts(run, timelines)
    measurement = traffic_measurement(run)
    if not flows and not calls:
        reason = "no traffic source: no YATP links between roles and no network counters named by the benchmark setup"
        return missing(f"{reason} ({measurement['sources_line']})" if measurement.get("sources_line") else reason)
    section, sources = {}, []
    if calls:
        sources.append("YATP links in the timelines")
        section["calls"] = [{"from": a, "to": b, "calls": n, "cross_node": cross} for (a, b, cross), n in calls.most_common(TOP)]
        section["cross_node_calls"] = _round(sum(n for (*_, cross), n in calls.items() if cross) / sum(calls.values()))
        if lost:
            section["links_not_counted"] = lost
    if flows:
        # Each tool that measured a pair, named for what it counts: the bytes of different tools mean different things.
        tools = {tool for flow in flows for tool in flow["measured_by"].split("+")}
        sources += [TOOLS[tool] for tool in TOOLS if tool in tools]
        total = sum(flow["MB_per_s"] for flow in flows)
        section["bytes"] = sorted(flows, key=lambda flow: -flow["MB_per_s"])[:TOP]
        section["cross_node_bytes"] = _round(sum(f["MB_per_s"] for f in flows if f["cross_node"]) / total) if total else None
    return {"source": "; ".join(sources), **section, **measurement}


def roles_table(run: Run, usage: dict, path: dict) -> dict:
    """Every role's placement, CPU, RAM and critical path, heaviest on the critical path first (then busiest)."""
    gpus = {gpu: name for host in run.topology.get("hosts", []) for gpu, name in _gpus(host).items()}
    table = {c["id"]: {"node": c["host"], **({"kind": c["kind"]} if c.get("kind") else {}),
                       "gpus": [gpus.get(g, g) for g in c.get("gpu_ids", [])],
                       **({"image": _image(c["image"])} if c.get("image") else {}), **usage.get(c["id"], {}), **path.get(c["id"], {})}
             for c in run.topology.get("components", [])}
    for role in sorted(set(path) - set(table)):  # A YATP lane the topology does not list.
        table[role] = {"node": None, **path[role]}
    order = lambda item: (-(item[1].get("critical_path_ms") or 0), -(item[1].get("cpu_cores") or 0), item[0])
    return dict(sorted(table.items(), key=order))


def _listed(paths) -> list[str] | dict:
    """Paths relative to the run, or, past ``LISTED`` of them, their count per directory."""
    paths = sorted(paths)
    if len(paths) <= LISTED:
        return [str(path) for path in paths]
    return {"total": len(paths), "per_directory": dict(Counter(str(path.parent) for path in paths).most_common(LISTED))}


def files(run: Run) -> dict:
    """Where to dig deeper, relative to the run directory."""
    if run.directory is None:
        return {}
    relative = lambda paths: _listed(p.relative_to(run.path) for p in paths)
    evidence = {label: relative(run.directory.glob(pattern))
                for label, pattern in (run.topology.get("evidence") or {}).items()}
    found = {"report": "ovperf-report.json", "setup": str(run.directory.relative_to(run.path) / "benchmark-setup.json"),
             "timelines": relative(run.directory.glob("*-timeline-*.json")),
             "span_views": relative(run.directory.glob("**/*.html")),
             "attempts": relative(run.directory.glob("*/attempt.json")),
             "collector": relative(run.directory.glob("collector-summary.json")),
             "nsys": relative(run.directory.glob("**/*.nsys-rep")),
             "node_outputs": relative(path for host in run.topology.get("hosts", [])
                                      for path in run.directory.glob(f"*/{host['id']}") if path.is_dir()),
             "logs": relative(p for p in run.directory.glob("**/*") if p.name.endswith(("_stdout.txt", "_stderr.txt", ".log"))),
             **{f"evidence: {label}": paths for label, paths in evidence.items()}}
    return {key: value for key, value in found.items() if value}


def _share(value) -> str:
    return f"{value:.0%}"


def _capacity(node: dict) -> str:
    """`` of its 48-CPU quota``: what a node's CPU share is of."""
    if not node.get("capacity_cores"):
        return ""
    basis = node.get("capacity_basis") or ""
    known = CAPACITY.get(basis)
    if known and basis != "logical_cores":
        return f" of its {node['capacity_cores']:g}-CPU {known}"
    unrecorded = "" if known else " (no CPU quota recorded)"
    return f" of {node['capacity_cores']:g} logical CPUs{unrecorded}"


def _serial(entry: dict) -> tuple[str, dict] | None:
    """A role's heaviest span operation that does not overlap itself."""
    return next(((op, found) for op, found in entry.get("operations", {}).items() if not found.get("overlaps")), None)


def _gpu_line(run: dict) -> str | None:
    if not run.get("gpus_idle"):
        return None
    return (f"{len(run['gpus_idle'])} of {run['gpus_measured']} GPUs idle (below {_share(IDLE)} mean use: {', '.join(run['gpus_idle'])})"
            + ("; GPU-hours count them" if "gpu_hours" in run else ""))


def _stall(step: dict) -> str:
    """One slow step and, as recorded, what took its time."""
    line = f"repetition {step['repetition']} step {step['step']} took {step['ms']:g} ms"
    if "critical" in step:
        line += f": {step['critical']['segment']} {step['critical']['ms']:g} ms of it on the critical path"
    if "roles_busy" in step:
        line += "; roles' spans cover " + ", ".join(
            f"{role} {_share(found['busy'])} ({found['operation']} {_share(found['operation_busy'])})"
            for role, found in step["roles_busy"].items())
    return line


def _waiting_line(neck: dict, declared: dict, linked: list) -> str:
    """The waiting sentence: its share of the critical path, the declared waits and the heaviest linked one."""
    line = f"waiting is {_share(neck['wait_share'] or 0)} of the critical path"
    if declared:
        line += (": " + ", ".join(f"{_share(found['share'] or 0)} in {found['label']} ({op}, {found['ms']:g} ms/step, "
                                  f"waiting on {found['on']} in part)" if found.get("label") else
                                  f"{_share(found['share'] or 0)} on {found['on']} ({op}, {found['ms']:g} ms/step)"
                                  for op, found in declared.items()) + ", as the recipe declares (no YATP link)")
        if linked:
            line += f"; most of the linked waiting: {linked[0][0]}, {linked[0][1]:g} ms/step"
    elif linked:
        line += f" (most: {linked[0][0]}, {linked[0][1]:g} ms/step)"
    if neck.get("unprofiled_share"):
        line += f"; {_share(neck['unprofiled_share'])} is unprofiled"
    return line


def _declared_lines(declared: dict, roles: dict) -> list[str]:
    """What the first declared wait waits on, the busiest of those roles, and where the sample's own spans show inside it."""
    lines = []
    op, found = next(iter(declared.items()))
    gating = [(role, *_serial(roles[role])) for role in found["roles"] if role in roles and _serial(roles[role])]
    if gating:
        role, name, work = max(gating, key=lambda item: item[2]["ms"])
        lines.append(f"{op} waits on {found['on']}" + (" for part of its time" if found.get("label") else "")
                     + f": the busiest of them, {role}, spends {work['ms']:g} ms/step in {name}"
                     + (f", {_share(work['busy'])} of the measured window busy" if work.get("busy") is not None else ""))
    return lines + [f"inside {name}: the sample's own spans in files 'evidence: {entry['evidence']}'"
                    for name, entry in declared.items() if entry.get("evidence")]


def _add_wait_hint(lines: list[str], neck: dict, roles: dict, linked: list):
    """Add to the waiting ``lines`` a hint that the heaviest operation may be a wait no link or declaration shows."""
    heavy = next(iter(neck["operations_ms"].items()), None)
    share = heavy[1] / neck["critical_path_ms"] if heavy and neck["critical_path_ms"] else 0
    if share < WAIT_HINT:
        return
    role, _, name = heavy[0].partition(" · ")
    cores = roles.get(role, {}).get("cpu_cores")
    if cores is not None and cores < share:
        lines.append(f"{name} holds {_share(share)} of the critical path but {role} keeps only {cores:g} cores busy: "
                     "it is probably a wait on another role; key it so YATP links it, or declare it in the topology's waits")
    elif not linked:
        lines[0] += (f"; only YATP links and declared waits count: if {name} ({_share(share)} of it) waits on "
                     "another role, declare it in the topology's waits")


def _waiting(neck: dict, roles: dict) -> list[str]:
    """The waiting sentence, what the heaviest declared wait waits on, or a hint that a heavy operation may be one."""
    declared = neck.get("declared_waits", {}).get("operations", {})
    linked = [(reason, ms) for reason, ms in neck["waits_ms"].items()
              if not any(reason == _wait_label(op, declared) for op in declared)]
    lines = [_waiting_line(neck, declared, linked)]
    if declared:
        return lines + _declared_lines(declared, roles)
    _add_wait_hint(lines, neck, roles, linked)
    return lines


def _balance_line(side: dict) -> str:
    count, work = side["count"], side.get("work")
    per_step = count["per_step"]
    roles, counts = list(per_step), ", ".join(f"{role} {n:g}" for role, n in per_step.items())
    if side.get("uneven") and side["uneven"] >= UNEVEN:
        line = (f"{side['kind']} roles split unevenly: {roles[0]} runs {side['uneven']:.1f}x the {count['operation']} "
                f"of {roles[-1]} ({counts} per step)")
    else:
        line = f"{side['kind']} roles split {count['operation']} evenly ({counts} per step)"
    if work:
        line += (f"; {work['operation']} " + ", ".join(f"{role} {ms:g}" for role, ms in work["ms"].items())
                 + f" ms/step: the slowest, {work['slowest']}, gates a step that waits on all of them")
    return line


def _outcome_lines(work: dict) -> list[str]:
    """A failed run's cause and the errors its sample recorded, and the failed checks."""
    lines = []
    if not work["passed"]:
        lines.append(f"failed ({work['failure']['category']}): {work['failure']['detail']}")
        lines += [f"the sample recorded: {e['error']} ({e['file']})" for e in work["failure"].get("sample_errors", [])]
    if work.get("failed_checks"):
        lines.append(f"failed checks: {', '.join(work['failed_checks'])}")
    return lines


def _step_time_lines(steps: dict) -> list[str]:
    """The step time percentiles and, when it says what took its time, the slowest step."""
    lines = [f"step time p50 {steps['p50_ms']:g} ms, p95 {steps['p95_ms']:g} ms, max {steps['max_ms']:g} ms"
             + (f"; mean step time varies {_share(steps['block_spread'])} between tenths of a repetition"
                if "block_spread" in steps else "")]
    if steps["slowest"] and ("critical" in steps["slowest"][0] or "roles_busy" in steps["slowest"][0]):
        lines.append("slowest step: " + _stall(steps["slowest"][0]))
    return lines


def _speed_lines(speed: dict) -> list[str]:
    """Speed over the repetitions and the step time."""
    if "missing" in speed:
        return []
    kpi = [f"real-time factor {speed['real_time_factor']['mean']:g}" if "real_time_factor" in speed else None,
           f"{speed['steps_per_s']['mean']:g} steps/s ({speed['step_ms']['mean']:g} ms/step)" if "step_ms" in speed else None,
           f"loading {speed['loading_s']['mean']:g} s" if "loading_s" in speed else None]
    spread = max((speed[key]["spread"] or 0) for key in COMPARED[:2] if key in speed)
    reps = speed["repetitions"]
    lines = [f"{', '.join(k for k in kpi if k)} over {reps} repetition{'s' * (reps != 1)}"
             + (f", spread {_share(spread)}" if reps > 1 else "")]
    steps = speed.get("step_time")
    return lines + _step_time_lines(steps) if steps else lines


def _heaviest_lines(neck: dict) -> list[str]:
    """The heaviest operation on the critical path; past the step span's own time, the heaviest besides it."""
    busiest = next(iter(neck["operations_ms"].items()), None)
    if (neck.get("step_span_share") or 0) >= UNEXPLAINED:
        lines = [f"{_share(neck['step_span_share'])} of the critical path is the step span's own time "
                 f"({busiest[0]}): no child span or link explains it, so the bottleneck inside it is hidden; "
                 "add spans or key the waits so YATP can link them"]
        busiest = next(iter(list(neck["operations_ms"].items())[1:]), None)
        if busiest:
            lines.append(f"heaviest operation besides the step span: {busiest[0]} ({busiest[1]:g} ms/step)")
        return lines
    if busiest:
        return [f"heaviest operation on the critical path: {busiest[0]} ({busiest[1]:g} ms/step)"]
    return []


def _critical_lines(summary: dict, neck: dict, roles: dict) -> list[str]:
    """The waiting, the role dominating the critical path, its heaviest operation and the CPU it keeps busy."""
    lines, waiting, declared = [], _waiting(neck, roles), "declared_waits" in neck
    if declared:
        lines += waiting
    role, entry = next(((role, entry) for role, entry in roles.items() if "critical_steps" in entry), (None, {}))
    if role is not None:  # Every segment a wait or a gap: no role is on the critical path.
        lines.append(f"{role} ({entry.get('node')}) dominates the critical path in {_share(entry['critical_steps'])} of steps: "
                     f"{entry['critical_path_ms']:g} of {neck['critical_path_ms']:g} ms per step"
                     + (" (its declared waits excluded)" if declared else ""))
    lines += _heaviest_lines(neck)
    if entry.get("cpu_cores") is not None:
        node = summary["resources"].get("nodes", {}).get(entry.get("node"), {})
        lines.append(f"{role} keeps {entry['cpu_cores']:g} cores busy"
                     + (f"; its node {entry['node']} is at {_share(node['cpu_share'])} CPU{_capacity(node)}"
                        if "cpu_share" in node else ""))
    if not declared:
        lines += waiting
    return lines


def _busiest_role_lines(roles: dict) -> list[str]:
    """Without a critical path, the role keeping most CPU busy."""
    measured = {role: entry for role, entry in roles.items() if "cpu_cores" in entry}
    if not measured:
        return []
    role, entry = max(measured.items(), key=lambda item: item[1]["cpu_cores"])
    return [f"busiest role by CPU: {role} on {entry['node']}, {entry['cpu_cores']:g} cores; without a critical path "
            "this does not say which role holds the step back"]


def _saturated_lines(used: dict) -> list[str]:
    if "missing" in used:
        return []
    saturated = used["saturated"]
    return [f"saturated: {', '.join(saturated)}" if saturated else f"no node CPU or GPU at {_share(SATURATED)} or more"]


def _trace_lines(spans: dict) -> list[str]:
    """A failed capture check, spans not kept and repetitions without spans."""
    lines = []
    check = spans.get("capture_check", {})
    if check and not check["passed"]:
        lines.append(f"YATP capture check failed ({'; '.join(check['problems'])}): timings across hosts are unreliable")
    if "spans_not_kept" in spans and spans.get("spans_cover") is not None:
        lines.append(f"{spans['spans_not_kept']} spans not kept: the spans cover {_share(spans['spans_cover'])} of the measured window")
    if "missing" not in spans and 0 < spans["with_spans"] < spans["repetitions"]:
        lines.append(f"only {spans['with_spans']} of {spans['repetitions']} repetitions have spans")
    return lines


def headline(summary: dict) -> list[str]:
    """The run's main facts as sentences: outcome and speed, the bottleneck, saturation, traffic, what is missing."""
    roles, neck, flow = summary["roles"], summary["bottleneck"], summary["traffic"]
    lines = _outcome_lines(summary["workload"]) + _speed_lines(summary["speed"])
    gpu_line = _gpu_line(summary["run"])
    if gpu_line:
        lines.append(gpu_line)
    lines += _busiest_role_lines(roles) if "missing" in neck else _critical_lines(summary, neck, roles)
    lines += _saturated_lines(summary["resources"])
    lines += [_balance_line(side) for side in summary.get("balance", [])]
    if "cross_node_calls" in flow:
        lines.append(f"{_share(flow['cross_node_calls'])} of calls between roles cross nodes")
    if flow.get("sources_line"):
        lines.append(f"traffic measured by: {flow['sources_line']}")
    lines += _trace_lines(summary["trace"])
    gaps = [f"{name}: {summary[name]['missing']}" for name in SECTIONS if "missing" in summary[name]]
    return lines + [f"no {gap}" for gap in gaps]


def idle_gpus(used: dict) -> dict:
    """The GPUs the collector measured and those of them idle (below ``IDLE`` mean use), as ``node:index``."""
    measured = {f"{node}:{index}": gpu["utilization"] for node, entry in used.get("nodes", {}).items()
                for index, gpu in entry.get("gpus", {}).items() if "utilization" in gpu}
    return {"gpus_measured": len(measured), "gpus_idle": sorted(gpu for gpu, busy in measured.items() if busy < IDLE)} if measured else {}


def summarize(path: Path, all_operations: bool = False) -> dict:
    """The run summary of the run directory ``path``; ``all_operations`` keeps every span operation of each role
    instead of the ``OPERATIONS`` heaviest."""
    run = Run(path)
    timelines = run.timelines()
    used, usage = resources(run)
    waits = declared_waits(run)
    neck, path_ms = bottleneck(timelines, waits)
    pace = speed(run, timelines)
    slowest = pace.get("step_time", {}).get("slowest", [])
    steps = {(timeline.get("repetition"), step.get("index")): step for timeline in timelines for step in timeline.get("steps", [])}
    watched = {key: steps[key] for key in ((entry["repetition"], entry["step"]) for entry in slowest)
               if key in steps and "start_s" in steps[key] and "end_s" in steps[key]}
    lanes, covered = span_lanes(run, timelines, watched)
    if step_causes(timelines, slowest, waits, covered):
        pace["step_time"]["causes_source"] = "YATP step breakdowns and span rows in the timelines"
    sides = balance(run, lanes)
    shown = compact_anatomy(anatomy(run, timelines), lanes) if lanes else None
    for role, entry in lanes.items():
        if not all_operations:  # The heaviest serial operations, and a few overlapping ones (requests in flight).
            serial = [item for item in entry["operations"].items() if not item[1].get("overlaps")]
            overlapping = [item for item in entry["operations"].items() if item[1].get("overlaps")]
            entry["operations"] = dict(serial[:OPERATIONS] + overlapping[:OVERLAPPING])
        path_ms[role] = {**path_ms.get(role, {}), **entry}
    gpus = sum(len(host.get("gpus", [])) for host in run.topology.get("hosts", []))
    duration = run.test.get("duration")
    summary = {"schema_version": SCHEMA_VERSION,
               "run": {"name": run.path.name, "sample": run.sample, "outcome": run.test.get("outcome"),
                       "created_at": run.report.get("created_at"),
                       # Every GPU of the shape's nodes, used or not, for the whole test (setup and every repetition).
                       **({"duration_s": _round(float(duration)), "gpus": gpus,
                           "gpu_hours": _round(gpus * duration / 3600)} if _number(duration) else {}),
                       **(idle_gpus(used) if "missing" not in used else {})},
               "shape": shape(run), "workload": workload(run), "speed": pace, "resources": used,
               "bottleneck": neck, "traffic": traffic(run, timelines), "trace": trace(timelines),
               "roles": roles_table(run, usage, path_ms), **({"balance": sides} if sides else {}),
               **({"anatomy": shown} if shown and "missing" not in shown else {}), "files": files(run)}
    return {"schema_version": SCHEMA_VERSION, "run": summary["run"], "headline": headline(summary),
            **{key: value for key, value in summary.items() if key not in ("schema_version", "run")}}


def _change(a, b):
    return _round(b / a - 1) if _number(a) and _number(b) and a else None


def _pairs(a: dict, b: dict, keys=None) -> dict:
    """``{key: [a, b]}`` for the keys (all of both by default) whose values differ."""
    return {key: [a.get(key), b.get(key)] for key in keys or sorted({*a, *b}) if a.get(key) != b.get(key)}


def _hardware(shape: dict) -> list:
    return sorted([node["cpu"] or "", [gpu or "" for gpu in node["gpus"]]] for node in shape["nodes"].values())


def _model(node: dict) -> str:
    return " + ".join([node["cpu"] or "unknown CPU", *(node["gpus"] or [])])


def compare_shape(a: dict, b: dict) -> dict:
    """Node counts, the nodes one side has alone and the shared nodes (by id) whose CPU or GPU models differ."""
    changed = {n: [_model(a["nodes"][n]), _model(b["nodes"][n])] for n in sorted(set(a["nodes"]) & set(b["nodes"]))
               if _model(a["nodes"][n]) != _model(b["nodes"][n])}
    return {"nodes": [len(a["nodes"]), len(b["nodes"])], "same_hardware": _hardware(a) == _hardware(b),
            "only_a": {n: _model(a["nodes"][n]) for n in sorted(set(a["nodes"]) - set(b["nodes"]))},
            "only_b": {n: _model(b["nodes"][n]) for n in sorted(set(b["nodes"]) - set(a["nodes"]))},
            **({"changed": changed} if changed else {})}


def _hardware_caveat(shape: dict) -> str:
    """What hardware differs: nodes one side adds or lacks, shared nodes of another model."""
    parts = []
    for side, verb in (("only_b", "b adds"), ("only_a", "b lacks")):
        models = {}
        for node, model in shape[side].items():
            models.setdefault(model, []).append(node)
        parts += [f"{verb} {', '.join(nodes)} ({model})" for model, nodes in models.items()]
    parts += [f"{node} is {x} in a, {y} in b" for node, (x, y) in shape.get("changed", {}).items()]
    shared = shape["nodes"][0] > len(shape["only_a"]) and not shape.get("changed")
    shared = "; the nodes both runs share are the same models" if shared else ""
    return f"different hardware: {'; '.join(parts)}{shared}: the change is not a placement effect alone"


def compare_roles(a: dict, b: dict) -> dict:
    """Placement changes per role, and the CPU and critical-path figures of the roles both runs measured."""
    both = [role for role in a if role in b]
    numbers = {field: {role: [a[role][field], b[role][field]] for role in both
                       if field in a[role] and field in b[role] and a[role][field] != b[role][field]}
               for field in ("cpu_cores", "critical_path_ms")}
    return {"only_a": [role for role in a if role not in b], "only_b": [role for role in b if role not in a],
            **{field: {role: [a[role].get(field), b[role].get(field)] for role in both
                       if a[role].get(field) != b[role].get(field)} for field in ("node", "gpus", "image")},
            **{field: values for field, values in numbers.items() if values}}


def _short(value):
    """A recorded value for a sentence: digests and commits cut to 12 hex digits, long text cut."""
    if not isinstance(value, str) or len(value) <= 24:
        return value
    if DIGEST in value:
        return _image(value)
    return value[:12] if all(c in "0123456789abcdef" for c in value) else value[:37] + "..."


def _samples(a: dict, b: dict) -> str:
    """Two samples by label, or by key when the labels agree (other code or inputs under the same name)."""
    if a.get("label") != b.get("label"):
        return f"{a.get('label')!r} vs {b.get('label')!r}"
    return f"{(a.get('key') or '')[:19]} vs {(b.get('key') or '')[:19]} (both {a.get('label')!r})"


def _scale_differences(a: dict, b: dict) -> tuple[str, list[str], list[str]]:
    """What the two runs are judged by (the scale their setups record, else the sample key), what differs by it and
    the notes on a sample key that differs."""
    different_key = a.get("key") != b.get("key")
    if "scale" in a and "scale" in b:
        differences = [f"scale {key}: {x} vs {y}" for key, (x, y) in _pairs(a["scale"], b["scale"]).items()]
        return "recorded scale", differences, [f"sample key differs (code or inputs): {_samples(a, b)}"] if different_key else []
    if "scale" in a or "scale" in b:
        return "recorded scale", [f"only {'a' if 'scale' in a else 'b'} records its scale"], []
    differences = [f"sample key (code or inputs): {_samples(a, b)}"] if different_key else []
    return "sample key (no scale recorded)", differences, []


def _detail_notes(a: dict, b: dict) -> list[str]:
    """The recorded details that differ between two samples of different keys."""
    changed = _pairs(a.get("details", {}), b.get("details", {})) if a.get("key") != b.get("key") else {}
    if not changed:
        return []
    # Top-level fields first (a revision, a switch), nested ones (image ids, endpoints) after.
    shown = [f"{key}: {_short(x)} vs {_short(y)}" for key, (x, y) in sorted(changed.items(), key=lambda i: i[0].count("."))]
    return ["recorded details differ: " + "; ".join(shown[:8]) + (f" (+{len(shown) - 8} more)" if len(shown) > 8 else "")]


def _failed_work(run: str, side: dict) -> list[str]:
    """Why one run's work is not comparable: it failed, or a check did."""
    differences = []
    if not side["passed"]:
        differences.append(f"{run} failed ({side['failure']['category']}: {side['failure']['detail']})")
    return differences + [f"{run} check {name} failed" for name in side.get("failed_checks", [])]


def compare_workload(a: dict, b: dict) -> dict:
    """Whether the two runs did the same work, judged by the scale the setups record or else the sample key;
    a failed run or a failed check is not comparable work either."""
    basis, differences, notes = _scale_differences(a, b)
    notes += _detail_notes(a, b)
    for run, side in (("a", a), ("b", b)):
        differences += _failed_work(run, side)
    return {"comparable": not differences, "basis": basis, "differences": differences, "notes": notes,
            **({"checks": _pairs(a.get("checks", {}), b.get("checks", {}))} if "checks" in a or "checks" in b else {})}


def _noise(a: dict, b: dict) -> tuple[float, str]:
    """The change two statistics can show by noise alone, and its basis."""
    if len(a["values"]) > 1 and len(b["values"]) > 1:
        return max(a["spread"] or 0, b["spread"] or 0), "repetitions' spread"
    return RUN_TO_RUN, "assumed run-to-run variance (a single repetition)"


def compare_speed(a: dict, b: dict) -> dict:
    found = {}
    for key in (*COMPARED, "step_ms"):
        if key in a and key in b:
            noise, basis = _noise(a[key], b[key])
            found[key] = {"a": a[key]["mean"], "b": b[key]["mean"], "change": _change(a[key]["mean"], b[key]["mean"]),
                          "noise": _round(noise), "noise_basis": basis, "n": [len(a[key]["values"]), len(b[key]["values"])]}
    return {"repetitions": [a["repetitions"], b["repetitions"]], **found}


def compare_resources(a: dict, b: dict) -> dict:
    nodes = {node: _pairs(a["nodes"].get(node, {}), b["nodes"].get(node, {}), ("cpu_cores", "cpu_share", "gpus"))
             for node in sorted(set(a["nodes"]) | set(b["nodes"]))}
    return {"nodes": {node: pairs for node, pairs in nodes.items() if pairs}, "saturated": [a["saturated"], b["saturated"]]}


def compare_bottleneck(a: dict, b: dict) -> dict:
    top = lambda shares: next(iter(shares), None)
    return {"critical_path_ms": [a["critical_path_ms"], b["critical_path_ms"]], "wait_share": [a["wait_share"], b["wait_share"]],
            "heaviest_operation": [top(a["operations_ms"]), top(b["operations_ms"])],
            "longest_wait": [top(a["waits_ms"]), top(b["waits_ms"])]}


def compare_traffic(a: dict, b: dict) -> dict:
    keys = ("cross_node_calls", "cross_node_bytes", "sources_line")  # Different tools measure different bytes.
    heaviest = lambda side, key: (side.get(key) or [{}])[0]
    return {**{key: [a.get(key), b.get(key)] for key in keys if key in a or key in b},
            **{f"heaviest_{key}": [heaviest(a, key), heaviest(b, key)] for key in ("calls", "bytes") if key in a or key in b}}


def compare_trace(a: dict, b: dict) -> dict:
    """Whether both runs traced, and whether either's capture check failed or lost spans."""
    traced = lambda side: side["with_spans"] > 0
    check = lambda side: side.get("capture_check", {}).get("passed", True)
    return {"with_spans": [a["with_spans"], b["with_spans"]], "same_tracing": traced(a) == traced(b),
            "capture_check_passed": [check(a), check(b)], "spans_cover": [a.get("spans_cover", 1), b.get("spans_cover", 1)]}


COMPARISONS = {"shape": compare_shape, "workload": compare_workload, "speed": compare_speed,
               "resources": compare_resources, "bottleneck": compare_bottleneck, "traffic": compare_traffic,
               "trace": compare_trace}


def verdict(sections: dict, not_compared: dict) -> dict:
    if not sections["workload"]["comparable"]:  # Every summary has a workload.
        return {"result": "refused", "reason": "not the same work: " + "; ".join(sections["workload"]["differences"])}
    if "speed" not in sections:
        return {"result": "none", "reason": f"speed not compared: {not_compared['speed']}"}
    speed = sections["speed"]
    key = next((key for key in COMPARED[:2] if key in speed), None)
    if key is None:
        return {"result": "none", "reason": "no real-time factor or steps/s in both runs"}
    entry = speed[key]
    if entry["change"] is None:
        return {"result": "none", "reason": f"{key} has no change to judge"}
    faster = "b_faster" if entry["change"] > 0 else "a_faster"
    base = {"metric": key, "change": entry["change"], "noise": entry["noise"],
            **({} if sections.get("shape", {}).get("same_hardware", True) else {"caveat": _hardware_caveat(sections["shape"])})}
    if min(entry["n"]) < REPETITIONS:  # Of the metric judged, not the best-covered speed metric.
        beyond = "beyond" if abs(entry["change"]) > entry["noise"] else "within"
        return {"result": "inconclusive", **base, "indication": faster,
                "reason": f"fewer than {REPETITIONS} repetitions per side cannot support a verdict; the change is "
                          f"{beyond} the {entry['noise_basis']} (±{entry['noise']:.0%})"}
    if abs(entry["change"]) <= entry["noise"]:
        return {"result": "within_noise", **base, "reason": "the change is within the repetitions' spread"}
    return {"result": faster, **base, "reason": "the change exceeds the repetitions' spread"}


def _tracing_lines(spans: dict | None) -> list[str]:
    """Tracing that differs between the runs and a capture check that failed on either."""
    lines = []
    if spans and not spans["same_tracing"]:
        lines.append(f"tracing differs (repetitions with spans: {spans['with_spans'][0]} vs {spans['with_spans'][1]}): "
                     "tracing costs speed, so the change is not the shape's alone")
    if spans and not all(spans["capture_check_passed"]):
        lines.append("a YATP capture check failed: critical-path and cross-host figures are unreliable on that side")
    return lines


def _roles_lines(roles: dict) -> list[str]:
    """The roles that moved and the roles one run lacks."""
    lines = []
    if roles.get("node"):
        lines.append("moved: " + ", ".join(f"{role} {a} -> {b}" for role, (a, b) in roles["node"].items()))
    for side in ("only_a", "only_b"):
        if roles.get(side):
            lines.append(f"roles {side.replace('_', ' ')}: {', '.join(roles[side])}")
    return lines


def _critical_path_line(neck: dict) -> str:
    """How the critical path, its heaviest operation and the waiting share moved."""
    (a, b), (x, y) = neck["critical_path_ms"], neck["heaviest_operation"]
    waiting = neck["wait_share"]
    return (f"critical path {a:g} -> {b:g} ms/step" + (f"; heaviest operation {x} -> {y}" if x != y else "")
            + (f"; waiting {_share(waiting[0])} -> {_share(waiting[1])} of it"
               if None not in waiting and waiting != [0, 0] else ""))


def compare_headline(result: dict) -> list[str]:
    """The comparison's main facts as sentences: the verdict, what moved and how the bottleneck changed."""
    verdict, sections = result["verdict"], result["sections"]
    kpi = sections.get("speed", {}).get(verdict.get("metric"), {})
    lines = [f"{verdict['result']}: {verdict['reason']}"
             + (f" ({verdict['metric']} {kpi['a']:g} -> {kpi['b']:g}, {verdict['change']:+.1%})" if "change" in verdict else "")]
    if "caveat" in verdict:
        lines.append(verdict["caveat"])
    lines += sections["workload"]["notes"]
    lines += _tracing_lines(sections.get("trace"))
    lines += _roles_lines(sections["roles"])
    neck = sections.get("bottleneck")
    if neck:
        lines.append(_critical_path_line(neck))
    lines += [f"not compared: {name} ({why})" for name, why in result["not_compared"].items()]
    return lines


def compare(a: dict, b: dict) -> dict:
    """Diff two run summaries section by section, with a verdict on speed, or the reason there is none."""
    sections, not_compared = {"roles": compare_roles(a["roles"], b["roles"])}, {}
    for name in SECTIONS:
        absent = [f"{side}: {summary[name]['missing']}" for side, summary in (("a", a), ("b", b)) if "missing" in summary[name]]
        if absent:
            not_compared[name] = "; ".join(absent)
        else:
            sections[name] = COMPARISONS[name](a[name], b[name])
    result = {"schema_version": SCHEMA_VERSION, "a": a["run"]["name"], "b": b["run"]["name"],
              "verdict": verdict(sections, not_compared), "sections": sections, "not_compared": not_compared}
    return {**result, "headline": compare_headline(result)}


def _cell(value) -> str:
    if value is None or value == []:
        return "-"
    if isinstance(value, list):
        return ",".join(map(str, value))
    return f"{value:g}" if _number(value) else str(value)


def _table(header: list[str], rows: list[list]) -> list[str]:
    cells = [header, *[[_cell(value) for value in row] for row in rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(header))]
    return ["  " + "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in cells]


def _operation_table(role: str, found: dict) -> list[str]:
    return [f"  {role}:", *["  " + line for line in _table(
        ["operation", MS_STEP, "per step", "busy", "overlaps"],
        [[name, op["ms"], op["per_step"], _share(op["busy"]) if op["busy"] is not None else None, "yes" if op.get("overlaps") else ""]
         for name, op in found.items()])]]


def _operation_line(role: str, found: dict) -> list[str]:
    serial = [f"{name} {op['ms']:g} ms x{op['per_step']:g}, {_share(op['busy'] or 0)} busy"
              for name, op in found.items() if not op.get("overlaps")][:SHOWN]
    overlapping = [f"{name} x{op['per_step']:g}, {_share(op['busy'] or 0)} busy" for name, op in found.items() if op.get("overlaps")]
    tail = ""
    if overlapping:
        tail = ("; " if serial else "") + "overlapping: " + "; ".join(overlapping[:2])
    return [f"  {role}: " + "; ".join(serial) + tail]


def _thread_lines(threads: dict | None) -> list[str]:
    """A role's busiest threads and the outermost operations each runs one after another."""
    if not threads or not threads["busiest"]:
        return []
    return [f"    threads of repetition {threads['repetition']} ({len(threads['busiest'])} busiest of {threads['count']}):",
            *[f"      {thread['tid']}: " + " + ".join(f"{op} {ms:g}" for op, ms in thread["operations"].items())
              + " ms/step" + (f" = {_share(thread['busy'])} busy" if thread["busy"] is not None else "")
              for thread in threads["busiest"]]]


def _operations(role: str, entry: dict, every: bool) -> list[str]:
    """A role's span operations for reading: the heaviest serial and overlapping ones on one line, or ``every`` one
    in a table; then its busiest threads and the outermost operations each runs one after another."""
    found = entry["operations"]
    lines = _operation_table(role, found) if every else _operation_line(role, found)
    return lines + _thread_lines(entry.get("threads"))


def _check_word(value) -> str:
    if value is True:
        return "passed"
    if value is False:
        return "FAILED"
    return _cell(value)


def _title_lines(summary: dict) -> list[str]:
    """The run's name, sample, outcome and checks; its setup, scale, GPU-hours and idle GPUs."""
    run, work, shape = summary["run"], summary["workload"], summary["shape"]
    checks = ", ".join(f"{name} {_check_word(value)}" for name, value in work.get("checks", {}).items() if value is not None)
    lines = [f"{run['name']} · {work.get('label') or run['sample']} · {run['outcome']}" + (f" · checks: {checks}" if checks else "")]
    if "missing" not in shape:
        lines.append(f"setup {shape['setup']} · {len(shape['nodes'])} node(s)"
                     + (f" · scale {work['scale']}" if "scale" in work else "")
                     + (f" · {run['gpu_hours']:g} GPU-hours" if "gpu_hours" in run else "")
                     + (f" ({len(run['gpus_idle'])} of {run['gpus_measured']} GPUs idle)" if run.get("gpus_idle") else ""))
    return lines


def _role_table_lines(roles: dict) -> list[str]:
    if not roles:
        return []
    columns = ("node", "gpus", "cpu_cores", "ram_gib", "critical_path_ms", "critical_steps", "last_in_phase",
               "spans_per_step")
    present = [c for c in columns if any(c in role for role in roles.values())]
    return ["", "Roles (heaviest on the critical path first)",
            *_table(["role", *present], [[role, *(entry.get(c) for c in present)] for role, entry in roles.items()])]


def _operation_lines(roles: dict, every: bool) -> list[str]:
    heavy = [(role, entry) for role, entry in roles.items() if entry.get("operations")]
    if not heavy:
        return []
    lines = ["", "Span operations by role (ms and count per step, share of the measured window busy; load, not critical path)"]
    for role, entry in heavy:
        lines += _operations(role, entry, every)
    return lines


def _anatomy_lines(shown: dict | None) -> list[str]:
    if not shown or not shown["roles"]:
        return []
    return ["", f"Median step: repetition {shown['repetition']} step {shown['step']}, {shown['ms']:g} ms; per role its "
            "longest serial spans (start from the step start, ms); every span: the step command",
            *[f"  {role}: " + "; ".join(f"{offset:+g} {ms:g} {name}" for offset, ms, name in rows)
              for role, rows in shown["roles"].items()]]


def _slowest_lines(speed: dict) -> list[str]:
    slowest = speed.get("step_time", {}).get("slowest", [])
    return ["", "Slowest steps", *[f"  {_stall(step)}" for step in slowest]] if slowest else []


def _node_lines(summary: dict) -> list[str]:
    """The nodes table: hardware, capacity, busy cores, CPU share and GPU use."""
    shape = summary["shape"]
    if "missing" in shape:
        return []
    used = summary["resources"].get("nodes", {})
    gpu = lambda node: " ".join(f"{i}:{u.get('utilization', 0):.0%}" for i, u in used.get(node, {}).get("gpus", {}).items())
    return ["", "Nodes", *_table(["node", "cpu", "cores", "capacity", "busy cores", "cpu share", "gpus", "gpu busy"],
            [[node, entry["cpu"], entry["cores"], _capacity(used.get(node, {})).removeprefix(" of ").removeprefix("its ") or None,
              used.get(node, {}).get("cpu_cores"), used.get(node, {}).get("cpu_share"),
              entry["gpus"], gpu(node)] for node, entry in shape["nodes"].items()])]


def _critical_table_lines(neck: dict) -> list[str]:
    if "missing" in neck:
        return []
    return ["", f"Critical path: {neck['critical_path_ms']:g} ms/step over {neck['steps']} steps",
            *_table(["operation", MS_STEP], list(neck["operations_ms"].items())),
            *_table(["wait", MS_STEP], list(neck["waits_ms"].items()))]


def _file_summary(value) -> str:
    """A kind of file as listed: its paths, or their count past ``LISTED``."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return f"{value['total']} files in {len(value['per_directory'])}+ directories"
    return ", ".join(value[:3]) + (f" (+{len(value) - 3})" if len(value) > 3 else "")


def _file_lines(found: dict) -> list[str]:
    if not found:
        return []
    return ["", "Files", *[f"  {key}: {_file_summary(value)}" for key, value in found.items()]]


def text(summary: dict, all_operations: bool = False) -> str:
    """A run summary for reading: headline, roles, nodes, bottleneck and where to look next; ``all_operations``
    lists every span operation the summary kept per role."""
    lines = _title_lines(summary)
    lines += ["", "Headline", *[f"  - {line}" for line in summary["headline"]]]
    lines += _role_table_lines(summary["roles"])
    lines += _operation_lines(summary["roles"], all_operations)
    lines += _anatomy_lines(summary.get("anatomy"))
    lines += _slowest_lines(summary["speed"])
    lines += _node_lines(summary)
    lines += _critical_table_lines(summary["bottleneck"])
    lines += _file_lines(summary["files"])
    return "\n".join(lines)


def step_text(found: dict) -> str:
    """A step's anatomy for reading: its critical path, then per role every span in time order."""
    if "missing" in found:
        return f"no step: {found['missing']}"
    lines = [f"repetition {found['repetition']} step {found['step']} ({found['picked']} of {found['of_steps']} steps): "
             f"{found['ms']:g} ms, from {found['start_s']:g} s of the measured window"]
    if found.get("hidden"):
        lines.append("left out, shorter than --min-ms: " + ", ".join(f"{n} {kind}" for kind, n in found["hidden"].items()))
    if found["critical_path"]:
        lines += ["", "Critical path (YATP breakdown): start from the step start, ms, kind, where, operation",
                  *_table(["start", "ms", "kind", "where", "operation"],
                          [[f"{offset:+.2f}", f"{ms:.2f}", kind, where, operation] for offset, ms, kind, where, operation in found["critical_path"]])]
    lines += ["", f"Spans: start from the step start (negative: begun in an earlier step; past {found['ms']:g}: runs into "
              "the next), ms, thread, operation with a dot per span of its thread it is nested in, and the thread's "
              "idle time before an outermost span"]
    for role, rows in found["roles"].items():
        lines += ["", f"{role}", *_table(["start", "ms", "thread", "operation", "idle before"],
                                         [[f"{offset:+.2f}", f"{ms:.2f}", str(tid), "· " * depth + name,
                                           f"{idle:.2f}" if idle else None] for offset, ms, name, tid, depth, idle in rows])]
    return "\n".join(lines)


def _load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else summarize(_stored_run(path))


class NotARun(ValueError):
    """A command was given a folder that holds no stored run."""


def _stored_run(path: Path) -> Path:
    """``path`` when it holds a stored run (its ``ovperf-report.json``), else ``NotARun`` naming what is missing."""
    if not path.is_dir():
        raise NotARun(f"{path}: no such run directory")
    if not (path / "ovperf-report.json").is_file():
        raise NotARun(f"{path}: not a stored run (no ovperf-report.json)")
    return path


def command_error(prog: str, error: BaseException) -> int:
    """An expected failure of a command (a missing or unreadable run, an unwritable output) as one line on stderr,
    exit status 2: no traceback."""
    if isinstance(error, OSError) and error.filename:
        detail = f"{error.filename}: {error.strerror or error}"
    else:
        detail = str(error)
    print(f"{prog}: {detail}", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ovperf.multinode.summary", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("summarize", help="summarize a run directory; writes <run>/run-summary.json")
    one.add_argument("run", type=Path, help="a stored run directory (holding ovperf-report.json)")
    one.add_argument("--output", type=Path, help="where to write the summary, as given: through a link, or to a device "
                                                 "such as /dev/null (default: <run>/run-summary.json, replaced atomically "
                                                 "and never through a link)")
    one.add_argument("--text", action="store_true", help="print a summary for reading instead of JSON")
    one.add_argument("--all-operations", action="store_true", help="keep and print every span operation of each role")
    two = commands.add_parser("compare", help="compare two runs (directories or run-summary.json files)")
    two.add_argument("a", type=Path, help="the first run directory or run-summary.json")
    two.add_argument("b", type=Path, help="the second run directory or run-summary.json")
    two.add_argument("--text", action="store_true", help="print the headline instead of JSON")
    three = commands.add_parser("step", help="one step's spans per role as offsets from its start, and its critical path")
    three.add_argument("run", type=Path, help="a stored run directory (holding ovperf-report.json)")
    three.add_argument("--step", default="median", help="median (default), slowest, or <repetition>:<step index>")
    three.add_argument("--lanes", nargs="+", default=(), metavar="ROLE", help="only these roles (ids or fnmatch patterns)")
    three.add_argument("--min-ms", type=float, default=.05, help="leave out spans and segments shorter than this (default 0.05)")
    three.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)
    try:
        if args.command == "summarize":
            summary = summarize(_stored_run(args.run), args.all_operations)
            document = json.dumps(summary, indent=1, allow_nan=False)
            target = args.output or args.run / "run-summary.json"
            try:
                if args.output is None:
                    # The run's own file: atomic, and never through a link, which a run received from someone else
                    # may hold under that name. A new summary gets the mode the process umask allows.
                    _write(target, document + "\n")
                else:
                    # A path the user named is theirs to choose: written as given, through a link of theirs, or to a
                    # device or FIFO (/dev/null, /dev/stdout).
                    with open(target, "w") as stream:
                        stream.write(document + "\n")
            except OSError as error:
                if error.filename is None:  # A refusal that already names its path.
                    raise
                # Named by the summary's own path, not the temporary file beside it.
                raise OSError(error.errno, error.strerror or str(error), str(target)) from error
            print(text(summary, args.all_operations) if args.text else document)
        elif args.command == "step":
            run = Run(_stored_run(args.run))
            found = anatomy(run, run.timelines(), args.step, args.lanes, args.min_ms)
            print(json.dumps(found, indent=1, allow_nan=False) if args.json else step_text(found))
        else:
            result = compare(_load(args.a), _load(args.b))
            print("\n".join(result["headline"]) if args.text else json.dumps(result, indent=1, allow_nan=False))
    except (OSError, NotARun, json.JSONDecodeError) as error:
        return command_error(parser.prog, error)
    return 0


if __name__ == "__main__":
    sys.exit(main())
