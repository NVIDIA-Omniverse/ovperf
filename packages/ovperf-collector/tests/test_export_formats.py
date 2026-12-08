# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""JSON, CSV and Parquet all describe the same run.

Parquet is the one to reach for on a long run: it is columnar and compressed,
and this data suits that -- `t` and `value` are runs of doubles, `metric` and
`unit` repeat once per sample. Measured on 300k samples it is 0.37x the JSON
and 0.27x the CSV.

It is a standard format on purpose. The compatibility promise has to come from
somewhere, and Parquet's is written down and honoured by every reader; a
bespoke binary layout would put that promise on us.
"""

from __future__ import annotations

import json
import time

import pytest

import ovperf_collector

pyarrow = pytest.importorskip("pyarrow", reason="parquet export is an optional extra")
import pyarrow.parquet as pq  # noqa: E402


def _run(collector):
    with collector.session("phase"):
        with collector.scope("frame"):
            pass
    collector.annotate("marker", "note")
    collector.set_metadata("benchmark", "fmt")
    collector.counter("fmt.probe", "count").set(42.0)


def test_parquet_holds_the_same_samples_as_json(collector, tmp_path):
    _run(collector)
    # Collection starts asynchronously; user metrics can be recorded before the
    # sampler gets its first turn on a busy runner. Wait for actual process data
    # rather than assuming that export or a fixed sleep gives it enough time.
    deadline = time.monotonic() + 5.0
    while not any(
        s["name"].startswith("process.") and s["v"]
        for s in collector.run()["series"]
    ):
        assert time.monotonic() < deadline, "sampler produced no process samples within 5 seconds"
        time.sleep(0.01)
    assert collector.stop_collection() == collector.OK
    document = collector.run()
    parquet = tmp_path / "run.parquet"
    assert collector.export_parquet(str(parquet)) == collector.OK

    table = pq.read_table(parquet)
    assert table.column_names == ["metric", "unit", "kind", "t", "value"]

    # The stopped recording is stable, so every sample must match, including
    # automatic process metrics and repeated values.
    rows = list(
        zip(
            table["metric"].to_pylist(),
            table["kind"].to_pylist(),
            table["t"].to_pylist(),
            table["value"].to_pylist(),
            strict=True,
        )
    )
    # The kind rides with every row, same as the CSV: an untyped counter is a
    # gauge, a scope is a duration.
    assert {k for m, k, _t, _v in rows if m == "fmt.probe"} == {"gauge"}
    assert {k for m, k, _t, _v in rows if m == "scope.frame.duration_ms"} == {"duration"}
    from_json = [
        (s["name"], s["kind"], t, v)
        for s in document["series"]
        for t, v in zip(s["t"], s["v"], strict=True)
    ]
    assert rows and sorted(rows) == sorted(from_json)
    # And the machine series are present too, not silently dropped.
    assert any(m.startswith("process.") for m, _k, _t, _v in rows)


def test_parquet_carries_the_run_context_in_its_metadata(collector, tmp_path):
    """A reader holding only the parquet still knows which run and which box."""
    _run(collector)
    parquet = tmp_path / "run.parquet"
    assert collector.export_parquet(str(parquet)) == collector.OK

    meta = pq.read_table(parquet).schema.metadata
    assert meta[b"ovperf_collector_version"].decode() == collector.__version__
    assert json.loads(meta[b"hardware"])["os"]
    assert json.loads(meta[b"gpu_devices"]) == collector.run()["gpu_devices"]
    assert [s["name"] for s in json.loads(meta[b"sessions"])] == ["phase"]
    assert [a["name"] for a in json.loads(meta[b"annotations"])] == ["marker"]
    assert json.loads(meta[b"metadata"]) == {"benchmark": "fmt"}
    # The clock anchors join t to other clocks; retention says how much each
    # series was thinned.
    document = collector.run()
    assert json.loads(meta[b"anchors"]) == document["anchors"]
    assert json.loads(meta[b"sampling"]) == document["sampling"]
    retention = json.loads(meta[b"series_retention"])
    assert retention["fmt.probe"]["seen"] >= 1 and retention["fmt.probe"]["stride"] >= 1


def test_an_empty_run_has_the_same_parquet_schema(tmp_path):
    """Datasets of runs need one schema, including a run with no samples."""
    ovperf_collector.shutdown()
    assert ovperf_collector.init("fmt", gpu=False, metrics={"*": False}) == ovperf_collector.OK
    try:
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        assert ovperf_collector.stop_collection() == ovperf_collector.OK
        assert ovperf_collector.export_parquet(str(tmp_path / "empty.parquet")) == ovperf_collector.OK
        assert ovperf_collector.start_collection() == ovperf_collector.OK
        ovperf_collector.record(ovperf_collector.metric("fmt.one", "count"), 1.0)
        assert ovperf_collector.stop_collection() == ovperf_collector.OK
        assert ovperf_collector.export_parquet(str(tmp_path / "one.parquet")) == ovperf_collector.OK
    finally:
        ovperf_collector.shutdown()
    empty = pq.read_table(tmp_path / "empty.parquet")
    one = pq.read_table(tmp_path / "one.parquet")
    assert empty.num_rows == 0 and one.num_rows == 1
    assert empty.schema.remove_metadata() == one.schema.remove_metadata()


def test_a_broken_pyarrow_is_not_reported_as_missing(collector, tmp_path, monkeypatch):
    """An installed pyarrow that cannot import says why, instead of a status
    that means 'not installed'."""
    import sys

    class Broken:
        @staticmethod
        def find_spec(name, path=None, target=None):
            if name == "pyarrow":
                raise ImportError("numpy.core.multiarray failed to import")
            return None

    for name in [m for m in sys.modules if m == "pyarrow" or m.startswith("pyarrow.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [Broken(), *sys.meta_path])
    with pytest.raises(ImportError, match="failed to import"):
        collector.export_parquet(str(tmp_path / "x.parquet"))
    assert not (tmp_path / "x.parquet").exists()


def test_parquet_is_smaller_than_json_and_csv(collector, tmp_path):
    counter = collector.counter("fmt.bulk", "count")
    for i in range(20_000):
        counter.set(float(i))

    paths = {}
    for name, call in (
        ("json", collector.export),
        ("csv", collector.export_csv),
        ("parquet", collector.export_parquet),
    ):
        paths[name] = tmp_path / f"run.{name}"
        assert call(str(paths[name])) == collector.OK

    size = {k: v.stat().st_size for k, v in paths.items()}
    assert size["parquet"] < size["json"], size
    assert size["parquet"] < size["csv"], size


def test_missing_pyarrow_is_reported_not_raised(collector, tmp_path, monkeypatch):
    """A harness should be able to fall back to JSON rather than crash."""
    import sys

    for name in [m for m in sys.modules if m == "pyarrow" or m.startswith("pyarrow.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "pyarrow", None)  # import raises ImportError

    rc = collector.export_parquet(str(tmp_path / "x.parquet"))
    # A code, not an exception, so a harness can fall back to JSON. A missing
    # pyarrow is the only way this call returns INVALID_ARGUMENT.
    assert rc == collector.API_ERROR_INVALID_ARGUMENT
    assert not (tmp_path / "x.parquet").exists()
