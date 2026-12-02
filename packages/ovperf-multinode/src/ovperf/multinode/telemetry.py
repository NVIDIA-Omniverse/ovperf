# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measured-window reduction of host-side collector evidence shared by multi-node recipes."""
from __future__ import annotations

import json
from pathlib import Path

from ovperf.multinode.measurements import clock_model, counter_window, series_points, series_summary, to_node, to_reference

# A required series covering less than FULL_COVERAGE of the measured window fails the repetition. A caller may pass a
# lower ``min_coverage`` to reduce_resources (reads missed under load): between the two is then a host warning.
FULL_COVERAGE = .95


def clock_samples(clock: dict) -> list[dict]:
    """Every retained clock sample; older evidence has only the start and end edges. A single-host run that tracked
    no clock has none: its one host is the reference, and any other host's alignment fails for want of samples."""
    if clock.get("clock_samples"):
        return clock["clock_samples"]
    acknowledgements = clock.get("acknowledgements") or {}
    return [acknowledgements["start"], acknowledgements["end"]] if acknowledgements else []


def _add_node_cpu(document: dict, alias: str, host: dict, add, observations: dict, scalars: dict) -> None:
    """The node's CPU over its capacity (a pod's quota, not the machine), where the GPU observer sampled it."""
    node = document.get("hardware", {}).get("cpu", {}).get("node")
    if not node:
        return
    host["cpu_capacity"] = node
    capacity = node["capacity_cores"]
    stat = add(document, "cpu.node.utilization_ratio", f"node.{alias}.cpu", "cpu", "node",
               f"Node CPU over its capacity: {capacity:g} CPUs ({node['capacity_basis']}"
               + (f", cgroup {node['cgroup']}" if node.get("cgroup") else "") + "), every process on it",
               factor=100, required=False)
    observations[f"node.{alias}.cpu"]["capacity"] = node
    if stat["available"]:
        scalars[f"node.{alias}.cpu_cores"] = (stat["mean"] * capacity, "cores")
    if stat["coverage"] < FULL_COVERAGE:
        host["warnings"].append(f"Node CPU covers less than {FULL_COVERAGE:.0%} of the measured interval.")


# NVML's NVML_ERROR_NOT_SUPPORTED, as the collector records its utilization probe (``nvml_utilization_status``).
NVML_NOT_SUPPORTED = 3


def _add_mig_vram(document: dict, alias: str, device: dict, migs: list[dict], add, failures: list) -> None:
    """Each MIG slice's own used memory, required: on a MIG-enabled GPU it replaces the whole GPU's, which an
    unprivileged caller cannot read (utilization is not available per slice)."""
    names = {s["name"] for s in document["series"]}
    for mig in migs:
        name = f"device.{alias}.{mig.get('uuid')}.vram"
        source = f"{mig.get('series_prefix')}.memory.used_bytes"
        if not mig.get("uuid") or source not in names:
            failures.append(f"{name}: the MIG slice's used memory was not recorded")
            continue
        add(document, source, name, "vram", f"{device.get('name', device['uuid'])} · MIG {mig.get('index')}",
            "MIG slice's own used memory", factor=1e-9, logical="gpu.mig.memory.used_bytes")


def _check_inventory(observed: list[dict], devices: list[dict]) -> None:
    if (len(observed) != len(devices) or
            {d["uuid"] for d in observed} != {d["uuid"] for d in devices}):
        raise ValueError("Collector GPU inventory differs from prepared physical devices")


def _recorded_migs(gpu: dict, names: set[str], requested: bool = False) -> list[dict]:
    """A partitioned GPU's slices when requested, or when older evidence contains slice samples."""
    migs = (gpu.get("mig_instances") or []) if gpu.get("mig_mode") == 1 else []
    if not requested and not any(f"{mig.get('series_prefix')}.memory.used_bytes" in names for mig in migs):
        return []
    return migs


def _unmeasured_reason(key: str, gpu: dict) -> str:
    if key == "active":
        return f"NVML reports utilization not supported ({gpu.get('nvml_utilization_error') or 'Not Supported'})"
    return "MIG-partitioned, each slice's used memory is measured instead"


def _add_device(document: dict, alias: str, device: dict, gpu: dict, migs: list[dict], add, host: dict,
                observations: dict) -> None:
    # Unmeasured, not missing, only where the collector confirms it: NVML answered "not supported" to the
    # utilization probe, or the GPU is MIG-partitioned and each slice's used memory is required instead.
    unsupported = {"active": gpu.get("nvml_utilization_status") == NVML_NOT_SUPPORTED, "vram": bool(migs)}
    for suffix, key, kind, factor in (("nvml_utilization_ratio", "active", "gpu", 100),
        ("memory.used_bytes", "vram", "vram", 1e-9), ("temperature_c", "temperature", None, 1),
        ("clock_sm_mhz", "clock", None, 1)):
        name = f"device.{alias}.{device['uuid']}.{key}"
        stat = add(document, f"{device['series_prefix']}.{suffix}", name, kind,
                   device.get("name", device["uuid"]), "Physical GPU, including shared and external activity",
                   factor=factor, logical="gpu." + suffix, required=kind is not None and not unsupported.get(key))
        if unsupported.get(key) and not stat["available"]:
            observations[name]["unsupported"] = True
            host["warnings"].append(f"{device['uuid']}: no {key} samples, not measured: {_unmeasured_reason(key, gpu)}.")


def _add_gpu_resources(root: Path, alias: str, devices: list[dict], add, host: dict,
                       observations: dict, scalars: dict, failures: list, node_cpu: bool) -> None:
    if not devices:
        return
    document = json.loads((root / alias / "artifacts/gpu.json").read_text())
    if node_cpu:
        _add_node_cpu(document, alias, host, add, observations, scalars)
    names = {s["name"] for s in document["series"]}
    mig_requested = any(metric["name"] == "gpu.mig.memory.used_bytes" and metric.get("enabled", True)
                        for metric in document["sampling"]["metric_config"])
    hardware = {gpu.get("uuid"): gpu for gpu in document.get("hardware", {}).get("gpus", [])}
    observed = document["gpu_devices"]["devices"]
    _check_inventory(observed, devices)
    for device in observed:
        gpu = hardware.get(device["uuid"], {})
        migs = _recorded_migs(gpu, names, mig_requested)
        _add_device(document, alias, device, gpu, migs, add, host, observations)
        _add_mig_vram(document, alias, device, migs, add, failures)


def _resource_points(document: dict, source: str, local: dict, alignment: dict,
                     start: float, end: float, origin_s: float, factor: float) -> list:
    return [[to_reference(t, alignment) - start, v * factor if v is not None else None]
            for t, v in series_points(document, source, origin_s=origin_s)
            if local["start_s"] <= t <= local["end_s"] and 0 <= to_reference(t, alignment) - start <= end - start]


class _HostWindow:
    """One host's measured window on its own clock, and what its series reduce to: ``add`` summarizes a series."""

    def __init__(self, alias: str, alignment: dict, start: float, end: float, interval_s: float, min_coverage: float):
        self.alignment, self.start, self.end = alignment, start, end
        self.interval_s, self.min_coverage = interval_s, min_coverage
        self.scalars, self.observations, self.failures = {}, {}, []
        margin = alignment["uncertainty_ns"] / 1e9  # Conservative: only host samples certainly inside the window.
        self.local = {"start_s": to_node(start, alignment) + margin, "end_s": to_node(end, alignment) - margin,
                      "uncertainty_s": margin}
        self.host = {"id": alias, "alignment": alignment, "series": [], "warnings": []}

    def _check_coverage(self, key: str, stat: dict) -> None:
        if not stat["available"] or stat["coverage"] < self.min_coverage:
            self.failures.append(f"{key}: required measured-window coverage below {self.min_coverage:.0%}")
        elif stat["coverage"] < FULL_COVERAGE:
            # Only with a relaxed min_coverage: a sampler that missed reads under load, noted rather than failed.
            self.host["warnings"].append(f"{key} covers {stat['coverage']:.0%} of the measured interval "
                                         f"(below {FULL_COVERAGE:.0%}; its mean is over the samples it has).")

    def add(self, document, source, key, kind, label, scope, *, factor=1, logical=None, required=True):
        origins = [float(v) for k, v in document["metadata"].items() if k == "runtime.monotonic_origin_s"]
        if len(origins) != 1:
            raise ValueError("Collector requires one known monotonic origin")
        rates = {m["name"]: m["hz"] for m in document["sampling"]["metric_config"] if m.get("enabled", True)}
        period = 1 / rates.get(logical or source, 1 / self.interval_s)
        stat = series_summary(document, source, self.local, period=period, origin_s=origins[0])
        self.observations[key] = {**stat, "scope": scope}
        if required:
            self._check_coverage(key, stat)
        if stat["available"]:
            self.scalars[key] = (stat["mean"], stat.get("unit"))
        if kind:
            points = _resource_points(document, source, self.local, self.alignment, self.start, self.end, origins[0], factor)
            self.host["series"].append({"id": key, "label": label, "metric": kind, "scope": scope,
                                        "period_s": period, "points": points})
        return stat


def _add_component(root: Path, alias: str, name: str, window: _HostWindow, node_cpu: bool) -> None:
    document = json.loads((root / alias / f"artifacts/{name}/collector.json").read_text())
    stat = window.add(document, "cpu.cgroup.utilization_ratio", f"component.{name}.cpu", "cpu", name,
                      "Component container CPU allowance, observed from the host", factor=100)
    allowance = document.get("hardware", {}).get("cpu", {}).get("effective_cores")
    if node_cpu and stat["available"] and allowance:
        window.observations[f"component.{name}.cpu"]["allowance_cores"] = allowance
        window.scalars[f"component.{name}.cpu_cores"] = (stat["mean"] * allowance, "cores")
    window.add(document, "process.tree.rss_bytes", f"component.{name}.ram", "ram", name,
               "Launcher-rooted component process tree RSS; shared mappings can be counted repeatedly", factor=1e-9)


def _host_resources(root: Path, alias: str, components: list[str], devices: list[dict],
                    alignment: dict, start: float, end: float, interval_s: float, min_coverage: float, node_cpu: bool):
    window = _HostWindow(alias, alignment, start, end, interval_s, min_coverage)
    if window.local["uncertainty_s"] / (end - start) > .01:
        window.host["warnings"].append("Clock-bound uncertainty exceeds 1% of the measured interval.")
    for name in components:
        _add_component(root, alias, name, window, node_cpu)
    _add_gpu_resources(root, alias, devices, window.add, window.host, window.observations, window.scalars,
                       window.failures, node_cpu)
    return window.host, window.observations, window.scalars, window.failures


def reduce_resources(root: Path, placement: dict[str, list[str]], devices: dict[str, list[dict]],
                     clock: dict, reference: str, start: float, end: float, interval_s: float,
                     min_coverage: float = FULL_COVERAGE, node_cpu: bool = False):
    """Component CPU/RAM, node CPU, physical GPU and MIG slice series inside ``[start, end]`` of ``reference``'s clock.

    ``placement`` maps each host to its measured components; ``clock`` is the
    attempt's clock evidence. Returns timeline hosts, per-series observations,
    scalar means and coverage failures: a required series below ``min_coverage``
    (95% by default) of the measured window. A lower ``min_coverage`` is an
    explicit relaxation; a series between it and 95% is then a host warning.

    A component's ``cpu`` is a ratio of its own allowance (its container's quota,
    cpuset or affinity). With ``node_cpu`` (a run measured with
    ``Measure(node_cpu=True)``), ``cpu_cores`` is that allowance (recorded by its
    watcher as ``effective_cores``) times the ratio, and where the host's GPU
    observer ran, ``node.<host>.cpu`` is the node's CPU over its capacity (a pod's
    quota, not the machine; ``hardware.cpu.node``) and ``node.<host>.cpu_cores``
    the cores busy. Where MIG slices' used memory was recorded
    (``Measure(mig=True)``), each is ``device.<host>.<MIG uuid>.vram``.
    """
    scalars, observations, failures, hosts = {}, {}, [], []
    samples = clock_samples(clock)
    for alias, components in placement.items():
        alignment = clock_model(samples, alias, reference, until_s=end, kernels=clock.get("kernels"))
        host, observed, reduced, missing = _host_resources(root, alias, components, devices[alias],
                                                         alignment, start, end, interval_s, min_coverage, node_cpu)
        hosts.append(host)
        observations.update(observed)
        scalars.update(reduced)
        failures.extend(missing)
    return hosts, observations, scalars, failures


def reduce_network(root: Path, peers: dict[str, str], clock: dict, reference: str, start: float, end: float):
    """Traffic between the reference host's application and each peer component in ``[start, end]``.

    ``peers`` maps each peer component to its host. Each peer's own interface
    counters give the connection: what it received is what the application
    sent (``<peer>_tx``) and the reverse (``<peer>_rx``), including any other
    traffic of that peer. The window is widened by each host's clock bound;
    ``clock`` is the attempt's clock evidence.
    """
    counters, rates, uncertainty = {}, {}, 0.0
    samples = clock_samples(clock)
    for peer, alias in peers.items():
        model = clock_model(samples, alias, reference, until_s=end, kernels=clock.get("kernels"))
        margin = model["uncertainty_ns"] / 1e9
        snapshots = [json.loads(line) for line in (root / alias / f"artifacts/{peer}/network.jsonl").read_text().splitlines()]
        window = counter_window(snapshots, to_node(start, model) - margin, to_node(end, model) + margin)
        for name, direction in ((f"{peer}_tx", "rx"), (f"{peer}_rx", "tx")):
            counters[name], rates[name] = window["counters"][direction], window["rates"][direction]
        uncertainty = max(uncertainty, window["window_boundary_uncertainty_s"] + margin)
    return {"counters": counters, "rates": rates, "window_boundary_uncertainty_s": uncertainty,
            "source": "each peer container's /proc/<pid>/net/dev, read from its host",
            "layer": "interface bytes, loopback excluded; a peer's traffic with other components is included"}
