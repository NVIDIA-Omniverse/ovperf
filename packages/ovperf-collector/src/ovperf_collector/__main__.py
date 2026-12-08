# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Query benchmark settings, discover metrics, and take point-in-time readings."""

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager

import ovperf_collector as pc

MAX_INTERVAL_SECONDS = 3600.0


def _interval(text: str) -> float:
    try:
        seconds = float(text)
    except ValueError:
        seconds = math.nan
    if not (math.isfinite(seconds) and 0.0 < seconds <= MAX_INTERVAL_SECONDS):
        raise argparse.ArgumentTypeError(f"expected seconds in (0, {MAX_INTERVAL_SECONDS:g}], got {text!r}")
    return seconds


def _output(document: dict | list, as_json: bool, rows: Iterable[str], heading: str | None = None) -> None:
    if as_json:
        print(json.dumps(document, indent=2, allow_nan=False))
        return
    if heading:
        print(heading)
    for row in rows:
        print(row)


@contextmanager
def _initialized(*, gpu: bool, metrics: dict[str, bool] | None, gpm: bool = False) -> Iterator[int]:
    status = pc.init(gpu=gpu, metrics=metrics, gpm=gpm)
    if status not in (pc.API_SUCCESS, pc.API_ERROR_ALREADY_RUNNING):
        raise RuntimeError(pc.get_last_error() or f"Collector initialization failed with status {status}.")
    try:
        yield status
    finally:
        pc.shutdown()


def _settings(args: argparse.Namespace) -> None:
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Benchmark settings are available on Linux only.")
    key = "OVPC_BENCHMARK_DETAILS"
    previous = os.environ.get(key)
    if args.details:
        os.environ[key] = "1"
    try:
        with _initialized(gpu=os.environ.get(key) == "1", metrics={"*": False}):
            values = pc.hardware_info().get("benchmark_settings")
    finally:
        if args.details:
            if previous is None:
                os.environ.pop(key)
            else:
                os.environ[key] = previous
    if values is None:
        raise RuntimeError("The native collector did not return benchmark settings.")
    rows = (f"{name}: {value if isinstance(value, str) else json.dumps(value)}" for name, value in values.items())
    _output(values, args.json, rows)


def _metrics(args: argparse.Namespace) -> None:
    catalog = pc.available_metrics()
    rows = (
        f"{m['name']}\t{m['unit']}\t{'on' if m['default_enabled'] else 'off'}\t{m['default_hz']}"
        for m in catalog
    )
    _output(catalog, args.json, rows, "METRIC\tUNIT\tDEFAULT\tHZ")


def _observations(point: dict) -> Iterable[str]:
    if not point["metrics"]:
        yield "No observations for this selection. Use --json to inspect the resolved metric settings."
    for name, reading in point["metrics"].items():
        if reading["available"]:
            value = f"{reading['value']} {reading['unit']}".rstrip()
            if not reading["fresh"]:
                value += " (cached)"
        else:
            value = "unavailable"
        yield f"{name}\t{value}"


def _snapshot(args: argparse.Namespace) -> None:
    if args.gpm and args.interval is None:
        args.parser.error("GPM metrics are measured between two reads. Add --interval SECONDS.")
    rules = None
    if args.metric:
        known = {metric["name"] for metric in pc.available_metrics()}
        unknown = sorted(set(args.metric) - known)
        if unknown:
            args.parser.error(f"unknown metric: {', '.join(unknown)}. See 'ovperf-collector metrics'.")
        rules = {"*": False, **dict.fromkeys(args.metric, True)}
    collect_gpu = not args.metric or any(name.startswith("gpu.") for name in args.metric)
    with _initialized(gpu=collect_gpu, metrics=rules, gpm=args.gpm) as status:
        if status == pc.API_ERROR_ALREADY_RUNNING:
            raise RuntimeError("A collector is already initialized in this process.")
        point = pc.snapshot(mode="fresh")
        disabled = [name for name in args.metric or () if not point["selection"].get(name, {}).get("enabled")]
        if disabled:
            args.parser.error(f"metric disabled by source settings: {', '.join(disabled)}. See 'snapshot --help'.")
        if args.interval is not None:
            # The first read sets the baseline; the second covers the interval.
            time.sleep(args.interval)
            point = pc.snapshot(mode="fresh")
    _output(point, args.json, _observations(point), "SERIES\tVALUE")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ovperf-collector", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {pc.__version__}")
    commands = parser.add_subparsers(title="commands")
    settings = commands.add_parser("settings", help="show current Linux benchmark settings")
    settings.add_argument("--details", action="store_true", help="include process NUMA and GPU IRQ placement")
    metrics = commands.add_parser("metrics", help="list logical metric names, units, and defaults")
    snapshot = commands.add_parser(
        "snapshot", help="read selected metrics without recording",
        epilog="Utilization ratios and GPM metrics need --interval. GPM-only metrics also need --gpm. "
               "For GPU process diagnostics, also select --metric gpu.process.memory_bytes.",
    )
    snapshot.add_argument("--gpm", action="store_true",
                          help="enable the optional NVIDIA GPU Performance Monitoring source (needs --interval)")
    snapshot.add_argument("--interval", type=_interval, metavar="SECONDS",
                          help="read twice, SECONDS apart, and report the second read")
    snapshot.add_argument("--metric", action="append", metavar="NAME",
                          help="read a logical name from 'metrics' (repeatable; default: native selection)")
    for command, action in ((settings, _settings), (metrics, _metrics), (snapshot, _snapshot)):
        command.add_argument("--json", action="store_true", help="write machine-readable JSON to stdout")
        command.set_defaults(action=action, parser=command)
    args = parser.parse_args(argv)
    if not hasattr(args, "action"):
        parser.print_help()
        return 0
    try:
        if not pc.SUPPORTED:
            raise RuntimeError("Native collector queries are unavailable on this platform.")
        args.action(args)
    except (ImportError, OSError, RuntimeError) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
