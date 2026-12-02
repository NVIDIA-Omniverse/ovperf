# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A long run's resource series: an inline overview plus full-resolution chunks (ovperf.multinode.series)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ovperf.multinode.series import envelope, split_series, split_stored
from ovperf.multinode.session import record_timeline


def host(name: str, count: int, period: float = .1, gap: int | None = None, peak: int | None = None) -> dict:
    points = [[round(i * period, 9), None if i == gap else (100.0 if i == peak else float(i % 7))] for i in range(count)]
    return {"id": name, "alignment": {"kind": "shared"}, "warnings": [],
            "series": [{"id": f"component.{name}.cpu", "label": name, "metric": "cpu", "scope": "s", "period_s": period,
                        "points": points}]}


def test_envelope_keeps_each_bins_extremes_and_first_missing_sample_in_time_order():
    points = [[0.0, 3.0], [.1, 9.0], [.2, None], [.3, 1.0], [.4, None], [1.0, 5.0], [1.5, 5.0]]
    # Bin [0, 1): highest 9 at .1, first missing at .2, lowest 1 at .3; bin [1, 2): one value, kept once.
    assert envelope(points, 1.0) == [[.1, 9.0], [.2, None], [.3, 1.0], [1.0, 5.0]]


def test_small_series_stay_inline_unchanged():
    hosts = [host("a", 100)]
    assert split_series(hosts, 10.0, inline=1000) == (hosts, None, [])


def test_empty_custom_series_without_a_period_survives_chunking():
    hosts = [host("a", 100)]
    hosts[0]["series"].append({"id": "custom.empty", "points": []})
    overview, index, chunks = split_series(hosts, 10.0, inline=20, chunk=40)
    assert overview[0]["series"][1]["points"] == []
    assert overview[0]["series"][1]["overview"]["points"] == 0
    assert sum(entry["points"] for entry in index) == 100
    assert [p for chunk in chunks for p in chunk["hosts"][0]["series"][0]["points"]] == hosts[0]["series"][0]["points"]


def test_long_series_keep_an_overview_and_every_point_in_window_chunks():
    hosts = [host("a", 5000, gap=1234, peak=4321), host("b", 3000)]
    overview, index, chunks = split_series(hosts, 500.0, inline=1000, chunk=2000)
    assert len(chunks) == len(index) == 4 and [c["start_s"] for c in index] == [0, 125, 250, 375]
    assert sum(len(s["points"]) for h in overview for s in h["series"]) <= 1500  # Two points per bin, plus a few gaps.
    series = overview[0]["series"][0]
    assert series["overview"] == {"bin_s": .1 * 16, "period_s": .1, "points": 5000} and series["period_s"] == 2 * .1 * 16
    assert [432.1, 100.0] in series["points"] and [123.4, None] in series["points"]  # The peak and the gap survive.
    assert hosts[0]["series"][0]["points"][0] == [0.0, 0.0] and "overview" not in hosts[0]["series"][0]  # Input untouched.
    for name, original in (("a", hosts[0]), ("b", hosts[1])):
        rejoined = [p for c in chunks for h in c["hosts"] if h["id"] == name for p in h["series"][0]["points"]]
        assert rejoined == original["series"][0]["points"]
    for entry, chunk in zip(index, chunks):
        points = [p for h in chunk["hosts"] for s in h["series"] for p in s["points"]]
        assert entry["points"] == len(points) and all(entry["start_s"] <= p[0] <= entry["end_s"] for p in points)


class Recorder:
    def __init__(self, root: Path):
        self.report_dir, self.artifact_dir, self.artifacts = root, root / "artifacts/t", {}
        self.artifact_dir.mkdir(parents=True)

    def record_artifact(self, name, *, filename, content, mime_type):
        (self.artifact_dir / filename).write_text(content)
        self.artifacts[name] = filename


def test_record_timeline_registers_series_chunks_beside_its_overview(tmp_path, monkeypatch):
    monkeypatch.setattr("ovperf.multinode.series.INLINE_SERIES_POINTS", 1000)
    monkeypatch.setattr("ovperf.multinode.series.SERIES_CHUNK_POINTS", 1000)
    import ovperf.multinode.series as series_module
    monkeypatch.setattr("ovperf.multinode.session.split_series",
                        lambda hosts, duration: series_module.split_series(hosts, duration, inline=1000, chunk=1000))
    recorder = Recorder(tmp_path)
    descriptor = {"sample": {"key": "s"}, "setup": {"key": "u"}, "mode": "Baseline"}
    telemetry = {"steps": [], "hosts": [host("a", 3000)]}
    record_timeline(recorder, "factory_sample", 1, descriptor, telemetry, 300.0, [])
    plain = json.loads((recorder.artifact_dir / "factory_sample-timeline-1.json").read_text())
    # By default every point stays inline, as before chunks: no overview, no chunk artifacts.
    assert "series_chunks" not in plain and len(plain["hosts"][0]["series"][0]["points"]) == 3000
    assert set(recorder.artifacts) == {"factory_sample-timeline-1"}
    record_timeline(recorder, "factory_sample", 1, descriptor, telemetry, 300.0, [], large_runs=True)
    timeline = json.loads((recorder.artifact_dir / "factory_sample-timeline-1.json").read_text())
    assert [c["artifact"] for c in timeline["series_chunks"]] == [f"artifacts/t/factory_sample-series-1-{n}.json" for n in (1, 2, 3)]
    assert set(recorder.artifacts) == {"factory_sample-timeline-1", "factory_sample-series-1-1", "factory_sample-series-1-2", "factory_sample-series-1-3"}
    assert timeline["hosts"][0]["series"][0]["overview"]["points"] == 3000
    assert telemetry["hosts"][0]["series"][0]["points"][1] == [.1, 1.0]  # The recipe's telemetry keeps its full points.


def test_a_stored_timeline_is_split_once_and_its_chunks_registered(tmp_path, monkeypatch):
    import ovperf.multinode.series as series_module
    original = series_module.split_series
    monkeypatch.setattr(series_module, "split_series", lambda hosts, duration: original(hosts, duration, inline=1000, chunk=1000))
    folder = tmp_path / "artifacts/t"
    folder.mkdir(parents=True)
    path = folder / "factory_sample-timeline-1.json"
    path.write_text(json.dumps({"schema_version": 1, "duration_s": 300.0, "steps": [], "hosts": [host("a", 3000)]}))
    path.chmod(0o640)
    (tmp_path / "ovperf-report.json").write_text(json.dumps({"tests": [{"artifacts": [
        {"name": "factory_sample-timeline-1", "path": "artifacts/t/factory_sample-timeline-1.json", "mime_type": "application/json"}]}]}))
    assert split_stored(path) == 3
    timeline = json.loads(path.read_text())
    report = json.loads((tmp_path / "ovperf-report.json").read_text())
    paths = [a["path"] for a in report["tests"][0]["artifacts"]]
    assert paths == ["artifacts/t/factory_sample-timeline-1.json"] + [f"artifacts/t/factory_sample-series-1-{n}.json" for n in (1, 2, 3)]
    assert all((tmp_path / c["artifact"]).is_file() for c in timeline["series_chunks"])
    assert {(tmp_path / c["artifact"]).stat().st_mode & 0o777 for c in timeline["series_chunks"]} == {0o640}  # The timeline's.
    assert path.stat().st_mode & 0o777 == 0o640 and not list(folder.glob(".*.partial"))
    assert split_stored(path) == 0  # Already split.


def test_sharing_a_clock_moves_chunked_series_with_their_overview(tmp_path):
    from ovperf.multinode.measurements import to_node
    from ovperf.multinode.relink import share_clocks, stored_clock

    folder = tmp_path / "artifacts/t"
    folder.mkdir(parents=True)
    estimated = {"kind": "estimated", "offset_s": -.5, "uncertainty_s": .001}
    hosts = [{**host("app", 10), "alignment": {"kind": "shared", "offset_s": 0, "uncertainty_s": 0}},
             {**host("b", 3000), "alignment": estimated}]
    overview, index, chunks = split_series(hosts, 400.0, inline=1000, chunk=1000)
    for number, (entry, chunk) in enumerate(zip(index, chunks), start=1):
        entry["artifact"] = f"artifacts/t/factory_sample-series-1-{number}.json"
        (folder / f"factory_sample-series-1-{number}.json").write_text(json.dumps(chunk))
    path = folder / "factory_sample-timeline-1.json"
    path.write_text(json.dumps({"duration_s": 400.0, "hosts": overview, "series_chunks": index}))
    (folder / "factory_sample-telemetry-1.json").write_text(json.dumps({"window": {"start_s": 1000.0, "end_s": 1400.0}, "hosts": []}))
    assert share_clocks(path, {"app": "k", "b": "k"}) == ["b"]
    old = stored_clock(estimated, "b", "app")
    expected = [[round(to_node(t + 1000.0, old) - 1000.0, 9), v] for t, v in hosts[1]["series"][0]["points"]]
    moved = [p for n in range(1, len(index) + 1) for h in json.loads((folder / f"factory_sample-series-1-{n}.json").read_text())["hosts"]
             if h["id"] == "b" for p in h["series"][0]["points"]]
    assert moved == [p for p in expected if 0 <= p[0] <= 400.0] and moved[0] != hosts[1]["series"][0]["points"][0]
    app = [p for n in range(1, len(index) + 1) for h in json.loads((folder / f"factory_sample-series-1-{n}.json").read_text())["hosts"]
           if h["id"] == "app" for p in h["series"][0]["points"]]
    assert app == hosts[0]["series"][0]["points"]  # The reference host's own clock does not move.
    corrected = json.loads(path.read_text())
    for entry in corrected["series_chunks"]:
        chunk = json.loads((tmp_path / entry["artifact"]).read_text())
        points = [p for h in chunk["hosts"] for s in h["series"] for p in s["points"]]
        assert entry["points"] == len(points)
        assert all(entry["start_s"] <= p[0] <= entry["end_s"] for p in points)
        assert (entry["start_s"], entry["end_s"]) == (chunk["start_s"], chunk["end_s"])
    # Use the dashboard's overlap rule: a point moved across a chunk edge must
    # still be loaded when the selected window surrounds its corrected time.
    selected = [c for c in corrected["series_chunks"] if c["start_s"] <= 99.65 and c["end_s"] >= 99.55]
    detail = [p for c in selected for h in json.loads((tmp_path / c["artifact"]).read_text())["hosts"]
              if h["id"] == "b" for p in h["series"][0]["points"]]
    assert [99.6, 0.0] in detail  # Originally 100.1 s, in the next chunk.
    before = {p: p.read_bytes() for p in folder.iterdir()}
    assert share_clocks(path, {"app": "k", "b": "k"}) == []
    assert all(p.read_bytes() == content for p, content in before.items())


@pytest.mark.parametrize("window", [None, {}])
def test_sharing_a_clock_without_the_window_start_keeps_files_unchanged(tmp_path, window):
    from ovperf.multinode.relink import share_clocks

    folder = tmp_path / "artifacts/t"
    folder.mkdir(parents=True)
    path = folder / "factory_sample-timeline-1.json"
    hosts = [{**host("app", 10), "alignment": {"kind": "shared", "offset_s": 0, "uncertainty_s": 0}},
             {**host("b", 10), "alignment": {"kind": "estimated", "offset_s": -.5, "uncertainty_s": .001}}]
    path.write_text(json.dumps({"duration_s": 10.0, "hosts": hosts}))
    if window is not None:
        (folder / "factory_sample-telemetry-1.json").write_text(json.dumps({"window": window, "hosts": []}))
    before = {p: p.read_bytes() for p in folder.iterdir()}
    with pytest.raises(ValueError, match="start"):
        share_clocks(path, {"app": "k", "b": "k"})
    assert all(p.read_bytes() == content for p, content in before.items())


@pytest.mark.parametrize("escape", ["absolute", "parent"])
def test_sharing_a_clock_never_rewrites_a_chunk_named_outside_the_run(tmp_path, escape):
    from ovperf.multinode.relink import OutsideRun, share_clocks

    run = tmp_path / "run"
    folder = run / "artifacts/t"
    folder.mkdir(parents=True)
    hosts = [{**host("app", 10), "alignment": {"kind": "shared", "offset_s": 0, "uncertainty_s": 0}},
             {**host("b", 3000), "alignment": {"kind": "estimated", "offset_s": -.5, "uncertainty_s": .001}}]
    overview, index, chunks = split_series(hosts, 400.0, inline=1000, chunk=1000)
    victim = tmp_path / "victim.json"
    victim.write_text(json.dumps(chunks[0]))
    for number, (entry, chunk) in enumerate(zip(index, chunks), start=1):
        entry["artifact"] = f"artifacts/t/factory_sample-series-1-{number}.json"
        (folder / f"factory_sample-series-1-{number}.json").write_text(json.dumps(chunk))
    index[-1]["artifact"] = str(victim) if escape == "absolute" else "../victim.json"
    path = folder / "factory_sample-timeline-1.json"
    path.write_text(json.dumps({"duration_s": 400.0, "hosts": overview, "series_chunks": index}))
    (folder / "factory_sample-telemetry-1.json").write_text(json.dumps({"window": {"start_s": 1000.0, "end_s": 1400.0}, "hosts": []}))
    before = {p: p.read_bytes() for p in (*folder.iterdir(), victim)}
    with pytest.raises(OutsideRun):
        share_clocks(path, {"app": "k", "b": "k"})
    assert all(p.read_bytes() == content for p, content in before.items())


def test_the_series_command_has_help_and_refuses_a_missing_run(tmp_path, capsys):
    from ovperf.multinode.series import main
    with pytest.raises(SystemExit) as shown:
        main(["--help"])
    assert shown.value.code == 0 and "run" in capsys.readouterr().out
    assert main([str(tmp_path / "missing")]) == 2
    assert "no such run directory" in capsys.readouterr().err



def test_the_series_command_refuses_a_folder_without_a_run_report(tmp_path, capsys):
    from ovperf.multinode.series import main
    (tmp_path / "empty").mkdir()
    assert main([str(tmp_path / "empty")]) == 2
    error = capsys.readouterr().err
    assert error.count("\n") == 1 and "no ovperf-report.json" in error


@pytest.mark.skipif(os.name == "nt", reason="Creating symlinks may require administrator privileges")
def test_the_series_command_refuses_a_run_whose_report_links_out_of_it(tmp_path, monkeypatch, capsys):
    import ovperf.multinode.series as series_module
    original = series_module.split_series
    monkeypatch.setattr(series_module, "split_series", lambda hosts, duration: original(hosts, duration, inline=1000, chunk=1000))
    run, outside = tmp_path / "run", tmp_path / "outside-report.json"
    folder = run / "artifacts/t"
    folder.mkdir(parents=True)
    (folder / "factory_sample-timeline-1.json").write_text(
        json.dumps({"schema_version": 1, "duration_s": 300.0, "steps": [], "hosts": [host("a", 3000)]}))
    outside.write_text(json.dumps({"tests": []}))
    (run / "ovperf-report.json").symlink_to(outside)
    before = {path: path.read_bytes() for path in (*run.rglob("*"), outside) if path.is_file()}
    assert series_module.main([str(run)]) == 2
    error = capsys.readouterr().err
    assert error.count("\n") == 1 and "ovperf-report.json is not a regular file inside the run" in error
    assert {path: path.read_bytes() for path in (*run.rglob("*"), outside) if path.is_file()} == before


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX permissions, not root")
def test_the_series_command_reports_an_unwritable_run_in_one_line(tmp_path, monkeypatch, capsys):
    import ovperf.multinode.series as series_module
    original = series_module.split_series
    monkeypatch.setattr(series_module, "split_series", lambda hosts, duration: original(hosts, duration, inline=1000, chunk=1000))
    folder = tmp_path / "artifacts/t"
    folder.mkdir(parents=True)
    path = folder / "factory_sample-timeline-1.json"
    path.write_text(json.dumps({"schema_version": 1, "duration_s": 300.0, "steps": [], "hosts": [host("a", 3000)]}))
    (tmp_path / "ovperf-report.json").write_text(json.dumps({"tests": []}))
    folder.chmod(0o555)
    try:
        assert series_module.main([str(tmp_path)]) == 2
    finally:
        folder.chmod(0o755)
    error = capsys.readouterr().err
    assert error.count("\n") == 1 and "factory_sample-timeline-1.json: Permission denied" in error and ".partial" not in error
