# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import stat

import pytest

from ovperf.multinode import connections, session
from ovperf.multinode.spans import DERIVED_EVIDENCE, chunk_spans
from ovperf.multinode.tcp import tcp_edges

LANES = [{"id": "a/app/runtime", "host": "a", "component": "app", "producer": "runtime", "uncertainty_s": 0.0},
         {"id": "a/app/bridge", "host": "a", "component": "app", "producer": "bridge", "uncertainty_s": 0.0},
         {"id": "a/pump/pump", "host": "a", "component": "pump", "producer": "pump", "uncertainty_s": 0.0},
         {"id": "b/rtx-0/ovrtx", "host": "b", "component": "rtx-0", "producer": "ovrtx", "uncertainty_s": 0.002}]
EVIDENCE = ["observed: Rule 0: runtime.tick -> pump.boundary; key.tick",
            "observed: Rule 1: runtime.renderer.write -> WriteWorldStateRpc; key.rtx_write" + DERIVED_EVIDENCE,
            "observed: Rule 2: pump.done -> runtime.wait; key.done",
            "observed: Rule 3: runtime.a -> bridge.b; key.c"]


def document():
    """Two steps: app calls pump and rtx-0 (a derived key), pump's work ends a wait of app, app calls itself."""
    spans = [[0, 0, 0.000, 0.010], [2, 1, 0.001, 0.002], [3, 2, 0.004, 0.001], [0, 3, 0.005, 0.004],  # step 1
             [2, 4, 0.006, 0.002], [1, 5, 0.006, 0.001],
             [0, 0, 0.020, 0.010], [2, 1, 0.023, 0.002], [3, 2, 0.030, 0.001]]  # step 2
    links = [[0, 1, 0], [0, 2, 1], [3, 4, 2], [0, 5, 3], [6, 7, 0], [6, 8, 1]]
    return {"lanes": LANES, "names": [str(i) for i in range(6)], "spans": spans,
            "links": {"evidence": EVIDENCE, "endpoints": ["start-start", "start-start", "end-end", "start-start"],
                      "spans": links}}


STEPS = [{"index": 1, "start_s": 0.0}, {"index": 2, "start_s": 0.02}]


def test_links_become_one_connection_per_component_pair_in_the_rules_direction():
    found = {(p["source"], p["target"]): p for p in connections.link_connections(document(), STEPS)}
    # The app's link to its own bridge is sequence inside one component, not a connection.
    assert sorted(found) == [("app", "pump"), ("app", "rtx-0"), ("pump", "app")]
    call = found[("app", "pump")]
    assert call["count"] == 2 and call["exchanges_per_step"] == 1.0
    assert call["latency_ms"] == {"p50": 3.0, "p95": 3.0}  # The work starts 1 ms and 3 ms after the call.
    assert call["rules"] == ["runtime.tick -> pump.boundary"] and call["endpoints"] == ["start-start"]
    assert call["derived"] is False and call["cross_host"] is False and call["clock_uncertainty_ms"] == 0.0
    render = found[("app", "rtx-0")]
    assert render["derived"] is True and render["rules"] == ["runtime.renderer.write -> WriteWorldStateRpc"]
    assert render["cross_host"] is True and render["clock_uncertainty_ms"] == 2.0
    assert render["latency_ms"] == {"p50": 10.0, "p95": 10.0}
    # A wait's link (end-end) points from the work to the wait: the wait ended 1 ms after the work did.
    wait = found[("pump", "app")]
    assert wait["endpoints"] == ["end-end"] and wait["count"] == 1 and wait["exchanges_per_step"] == .5
    assert wait["latency_ms"]["p50"] == 1.0


def test_latency_follows_the_endpoint_kind():
    call, work = [0, 0, 1.0, 0.5], [1, 0, 1.75, 0.5]
    assert connections.latency_s("start-start", call, work) == .75
    assert connections.latency_s("end-start", call, work) == .25
    assert connections.latency_s("end-end", [0, 0, 1.0, 2.0], work) == .75


def test_chunked_documents_read_their_chunks_and_count_only_the_steps_the_spans_cover():
    index, chunks = chunk_spans(document(), [0.0, 0.02], size=3)
    index["cut_at_s"] = 0.02  # Spans were cut at the second step: only the first is covered.
    stored = {f"c{i}": chunk for i, chunk in enumerate(chunks)}
    for i, entry in enumerate(index["chunks"]):
        entry["artifact"] = f"c{i}"
    found = {(p["source"], p["target"]): p for p in connections.link_connections(index, STEPS, read=stored.__getitem__)}
    assert found[("app", "pump")]["count"] == 2 and found[("app", "pump")]["exchanges_per_step"] == 2.0
    assert connections.link_connections({"lanes": LANES, "spans": []}, STEPS) == []


def test_link_edges_reference_per_repetition_metrics_and_the_recipe_keeps_its_own_connections():
    pairs = connections.link_connections(document(), STEPS)
    names = [name for name, *_ in connections.link_metrics("factory_sample", 2, pairs)]
    assert "factory_sample.rep2.link.app__pump.count" in names and "factory_sample.rep2.link.app__pump.latency_ms.p50" in names
    assert "factory_sample.rep2.link.app__rtx-0.exchanges_per_step" in names
    edges = connections.link_edges("factory_sample", {1: pairs, 2: pairs[:1]})
    edge = next(e for e in edges if e["target"] == "rtx-0")
    assert edge["kind"] == "yatp-link" and edge["derived"] is True
    assert edge["label"] == "runtime.renderer.write -> WriteWorldStateRpc"
    assert edge["metrics"]["latency_ms"] == "factory_sample.rep{rep}.link.app__rtx-0.latency_ms.p50"
    declared = [{"id": "app-pump", "source": "app", "target": "pump", "metrics": {"network_bytes": "factory_sample.rep{rep}.bytes"}}]
    merged = connections.merge_connections(declared, edges)
    assert merged[0] == declared[0] and [(e["source"], e["target"]) for e in merged[1:]] == [("app", "rtx-0"), ("pump", "app")]
    # Merging again replaces the earlier link edges instead of adding them twice.
    assert connections.merge_connections(merged, edges) == merged
    assert [e["id"] for e in connections.merge_connections([], edges)] == [e["id"] for e in edges]


@pytest.mark.parametrize("kind", ["tcp", "shm", "unix", "udp", "yatp-link"])
def test_declared_connections_keep_their_values_even_with_a_generated_kind(kind):
    declared = {"id": "recipe-edge", "source": "app", "target": "pump", "kind": kind,
                "label": "recipe contract", "metrics": {"network_bytes": "recipe.bytes"}}
    measured = {**declared, "id": f"{'link' if kind == 'yatp-link' else kind}:app->pump", "label": "measured"}
    assert connections.merge_connections([declared], [measured]) == [declared]
    assert connections.merge_connections([declared, measured], [measured]) == [declared]
    assert connections.measured_edges([declared]) == []


def test_recover_reads_measured_edges_beside_a_declared_tcp_connection(tmp_path):
    declared = {"id": "tcp:recipe-custom", "source": "c", "target": "d", "kind": "tcp", "metrics": {}}
    topology = {"connections": [declared]}
    artifact = tmp_path / "k-tcp-1.json"
    artifact.write_text(json.dumps({"pairs": [{"source": "a", "target": "b", "bytes": 123, "cross_host": True}]}))
    connections.recover(tmp_path, topology, [{"path": artifact.name}])
    assert topology["connections"][0] == declared
    assert [edge["id"] for edge in topology["connections"]] == ["tcp:recipe-custom", "tcp:a->b"]
    before = json.dumps(topology, sort_keys=True)
    connections.recover(tmp_path, topology, [{"path": artifact.name}])
    assert json.dumps(topology, sort_keys=True) == before


class Recorder:
    """Writes artifacts like the ovperf recorder: content under artifact_dir, paths relative to the report."""
    def __init__(self, root: Path):
        self.report_dir, self.artifact_dir = root, root / "artifacts" / "test"
        self.artifacts, self.metrics = {}, {}

    def record_artifact(self, name, path=None, filename=None, content=None, mime_type=None):
        if content is not None:
            self.artifact_dir.mkdir(parents=True, exist_ok=True)
            (self.artifact_dir / filename).write_text(content)
        self.artifacts[name] = json.loads(content) if content and filename.endswith(".json") else path

    def record_metric(self, name, value, unit=None, description=None):
        self.metrics[name] = value


class Attempt:
    def __init__(self, root):
        self.output, self.hardware, self.images = root / "missing-output", {"a": {}}, {"app": {}}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def run_workload(self):
        pass

    def topology(self):
        return {"sample": {"key": "s"}, "setup": {"key": "x"}, "mode": "Smoke", "connections": []}


def test_a_recipe_without_connections_gets_its_link_edges_at_record_time(tmp_path):
    recorder = Recorder(tmp_path)

    def measure(attempt, repetition, descriptor):
        session.record_timeline(recorder, "factory_sample", repetition, descriptor, {"steps": STEPS, "hosts": []}, 1.0, [],
                                spans=document())
        return [], True

    run = lambda **opted: session.run_repetitions(recorder, nodes={}, roles={}, prefix="factory_sample", repetitions=2, attempt=lambda *_: Attempt(tmp_path),
                                                  measure=measure, details_key="factory_sample", details=lambda attempt: {}, **opted)
    run()  # By default no link edges or link metrics, as before.
    assert not recorder.artifacts["benchmark-setup"]["topology"].get("connections")
    assert not any(".link." in name for name in recorder.metrics)
    run(link_edges=True)
    topology = recorder.artifacts["benchmark-setup"]["topology"]
    assert [(e["source"], e["target"]) for e in topology["connections"]] == [("app", "pump"), ("app", "rtx-0"), ("pump", "app")]
    assert recorder.metrics["factory_sample.rep1.link.app__pump.count"] == 2
    assert recorder.metrics["factory_sample.rep2.link.pump__app.latency_ms.p50"] == 1.0


def test_backfill_adds_edges_and_metrics_to_a_stored_run_and_is_idempotent(tmp_path):
    folder = tmp_path / "artifacts" / "test"
    folder.mkdir(parents=True)
    (folder / "factory_sample-timeline-1.json").write_text(json.dumps({"repetition": 1, "steps": STEPS, "spans": document()}))
    declared = {"id": "app-pump", "source": "app", "target": "pump", "metrics": {}}
    (folder / "benchmark-setup.json").write_text(json.dumps({"topology": {
        "connections": [declared], "timelines": [{"repetition": 1, "artifact": "artifacts/test/factory_sample-timeline-1.json"}]}}))
    (tmp_path / "ovperf-report.json").write_text(json.dumps({"tests": [{"metrics": [{"name": "factory_sample.rep1.ticks", "value": 2}],
        "artifacts": [{"name": "benchmark-setup", "path": "artifacts/test/benchmark-setup.json"}]}]}))
    for _ in range(2):
        connections.backfill(tmp_path)
    topology = json.loads((folder / "benchmark-setup.json").read_text())["topology"]
    assert topology["connections"][0] == declared
    assert [e["id"] for e in topology["connections"][1:]] == ["link:app->rtx-0", "link:pump->app"]
    metrics = [m["name"] for m in json.loads((tmp_path / "ovperf-report.json").read_text())["tests"][0]["metrics"]]
    assert metrics[0] == "factory_sample.rep1.ticks" and len(metrics) == len(set(metrics))
    assert "factory_sample.rep1.link.app__rtx-0.count" in metrics


def test_backfill_recovers_the_timelines_and_measured_edges_a_failed_repetition_lost(tmp_path):
    """A setup written with no timelines and no connections (its measure raised): rebuilt from registered artifacts."""
    folder = tmp_path / "artifacts" / "test"
    folder.mkdir(parents=True)
    (folder / "factory_sample-timeline-1.json").write_text(json.dumps({"repetition": 1, "steps": STEPS, "spans": document()}))
    (folder / "factory_sample-traffic-1.json").write_text(json.dumps({"schema_version": 1, "edges": []}))
    (folder / "factory_sample-tcp-1.json").write_text(json.dumps({"pairs": [
        {"source": "app", "target": "rtx-0", "bytes": 64, "cross_host": True},
        {"source": "external", "target": "app", "bytes": 9, "cross_host": True}]}))
    (folder / "factory_sample-channels-1.json").write_text(json.dumps({"pairs": [
        {"kind": "shm", "source": "app", "target": "pump", "cross_host": False, "files": ["/dev/shm/x"]}]}))
    (folder / "benchmark-setup.json").write_text(json.dumps({"topology": {"connections": []}}))
    names = ("benchmark-setup", "factory_sample-timeline-1", "factory_sample-traffic-1", "factory_sample-tcp-1", "factory_sample-channels-1")
    (tmp_path / "ovperf-report.json").write_text(json.dumps({"tests": [{"metrics": [], "artifacts": [
        {"name": name, "path": f"artifacts/test/{name}.json"} for name in names]}]}))
    for _ in range(2):  # Idempotent.
        connections.backfill(tmp_path)
    topology = json.loads((folder / "benchmark-setup.json").read_text())["topology"]
    assert topology["timelines"] == [{"repetition": 1, "artifact": "artifacts/test/factory_sample-timeline-1.json",
                                      "traffic": "artifacts/test/factory_sample-traffic-1.json"}]
    kinds = {(e["kind"], e["source"], e["target"]) for e in topology["connections"]}
    assert ("shm", "app", "pump") in kinds and ("yatp-link", "pump", "app") in kinds
    assert ("yatp-link", "app", "rtx-0") in kinds and any(e.get("traffic") for e in topology["connections"]
                                                         if (e["source"], e["target"]) == ("app", "rtx-0"))
    assert not any("external" in (e["source"], e["target"]) for e in topology["connections"])


def _stored_setup(root):
    folder = root / "artifacts/test"
    folder.mkdir(parents=True)
    setup = folder / "benchmark-setup.json"
    setup.write_text(json.dumps({"topology": {"connections": []}}))
    report = root / "ovperf-report.json"
    report.write_text(json.dumps({"tests": [{"metrics": [], "artifacts": [
        {"name": "benchmark-setup", "path": "artifacts/test/benchmark-setup.json"}]}]}))
    return setup, report


@pytest.mark.skipif(os.name == "nt", reason="POSIX file permissions")
@pytest.mark.parametrize("mode", [0o600, 0o640])
def test_backfill_preserves_each_results_file_permissions(tmp_path, mode):
    paths = _stored_setup(tmp_path)
    for path in paths:
        path.chmod(mode)
    previous = os.umask(0o022)
    try:
        connections.backfill(tmp_path)
    finally:
        os.umask(previous)
    assert [stat.S_IMODE(path.stat().st_mode) for path in paths] == [mode, mode]


@pytest.mark.skipif(os.name == "nt", reason="Creating symlinks may require administrator privileges")
def test_backfill_leaves_preexisting_partial_links_and_their_targets_untouched(tmp_path):
    paths = _stored_setup(tmp_path)
    unrelated = tmp_path / "unrelated"
    unrelated.write_text("keep this file")
    partials = [path.with_name(f".{path.name}.partial") for path in paths]
    for partial in partials:
        partial.symlink_to(unrelated)
    connections.backfill(tmp_path)
    assert unrelated.read_text() == "keep this file"
    assert all(partial.is_symlink() for partial in partials)
    assert not any(path.is_symlink() for path in paths)
    assert json.loads(paths[1].read_text())["tests"][0]["metrics"] == []


@pytest.mark.skipif(os.name == "nt", reason="Creating symlinks may require administrator privileges")
@pytest.mark.parametrize("escape", ["absolute", "parent", "symlinked folder"])
def test_backfill_never_reads_or_rewrites_a_file_outside_the_run(tmp_path, escape, capsys):
    run, outside = tmp_path / "run", tmp_path / "outside"
    run.mkdir()
    outside.mkdir()
    victim = outside / "benchmark-setup.json"
    original = json.dumps({"topology": {"connections": []}, "owner": "someone else"})
    victim.write_text(original)
    (run / "linked").symlink_to(outside, target_is_directory=True)
    path = {"absolute": str(victim), "parent": "../outside/benchmark-setup.json",
            "symlinked folder": "linked/benchmark-setup.json"}[escape]
    (run / "ovperf-report.json").write_text(json.dumps({"tests": [{"metrics": [], "artifacts": [
        {"name": "benchmark-setup", "path": path}]}]}))
    assert connections.backfill(run) == {}
    assert victim.read_text() == original
    assert "skipped" in capsys.readouterr().err


def test_backfill_skips_a_timeline_named_outside_the_run(tmp_path):
    paths = _stored_setup(tmp_path / "run")
    outside = tmp_path / "timeline-1.json"
    outside.write_text(json.dumps({"repetition": 1, "steps": STEPS, "spans": document()}))
    setup = json.loads(paths[0].read_text())
    setup["topology"]["timelines"] = [{"repetition": 1, "artifact": "../timeline-1.json"}]
    paths[0].write_text(json.dumps(setup))
    connections.backfill(tmp_path / "run")
    topology = json.loads(paths[0].read_text())["topology"]
    assert topology["connections"] == [] and outside.stat().st_size > 0


def _pair(source, target, protocol, measured_by="ebpf", nbytes=100):
    return {"source": source, "target": target, "protocol": protocol, "bytes": nbytes, "cross_host": False,
            "traffic_source": measured_by}


def _link(source, target):
    return {"id": f"link:{source}->{target}", "source": source, "target": target, "kind": "yatp-link", "label": "rule",
            "metrics": {"link_count": "k.rep{rep}.link.count"}}


def test_tcp_and_udp_of_one_pair_stay_apart_and_only_tcp_joins_the_link_edge():
    measured = tcp_edges("k", {1: [_pair("a", "b", "tcp"), _pair("a", "b", "udp")]})
    merged = connections.merge_connections([], [_link("a", "b"), *measured])
    assert [(e["id"], e["kind"]) for e in merged] == [("link:a->b", "yatp-link"), ("udp:a->b", "udp-flow")]
    link, udp = merged
    # The link edge carries the TCP bytes and what measured them; the UDP flow keeps its own metrics.
    assert link["traffic"] == "TCP bytes (per connection)" and link["metrics"]["network_bytes"] == "k.rep{rep}.tcp.a__b.bytes"
    assert link["protocol"] == "tcp" and link["measured_by"] == "ebpf"
    assert udp["metrics"]["network_bytes"] == "k.rep{rep}.udp.a__b.bytes" and udp["measured_by"] == "ebpf"
    # Stored, both are measured edges again, and merging them back changes nothing.
    stored = connections.measured_edges(merged)
    assert sorted(e["kind"] for e in stored) == ["tcp", "udp-flow"]
    assert connections.merge_connections(merged, [_link("a", "b"), *stored]) == merged


def test_a_pair_measured_by_both_tools_says_so_and_old_edges_name_no_tool():
    edge, = connections.merge_connections([], tcp_edges("k", {1: [_pair("a", "b", "tcp")], 2: [_pair("a", "b", "tcp", "sock_diag")]}))
    assert edge["traffic_source"] == "mixed" and edge["measured_by"] == "ebpf+sock_diag"
    old = {"id": "tcp:a->b", "source": "a", "target": "b", "kind": "tcp", "label": "TCP", "metrics": {}}
    assert "measured_by" not in connections.merge_connections([], [old])[0]


def test_a_measured_udp_flow_replaces_the_pairs_no_bytes_udp_channel():
    channel = lambda source, target: {"id": f"udp:{source}->{target}", "source": source, "target": target, "kind": "udp",
                                      "label": "UDP socket", "metrics": {}}
    flow = tcp_edges("k", {1: [_pair("b", "a", "udp")]})
    merged = connections.merge_connections([], [channel("a", "b"), channel("a", "c"), *flow])
    # The flow is the pair's, whichever way the channel was listed; the other pair keeps its channel.
    assert [(e["kind"], e["source"], e["target"]) for e in merged] == [("udp", "a", "c"), ("udp-flow", "b", "a")]
    # A fallback run (no flow) keeps the channel, drawn as not measured.
    assert [e["kind"] for e in connections.merge_connections([], [channel("a", "b")])] == ["udp"]


def test_a_measured_edge_replaces_the_recipes_interface_byte_edge_of_its_pair():
    interface = lambda source, target: {"id": f"{target}_rx", "source": source, "target": target,
                                        "label": "gRPC · peer interface bytes",
                                        "metrics": {"network_bytes": f"p.rep{{rep}}.network.{target}.bytes"}}
    contract = {"id": "app-db", "source": "app", "target": "db", "kind": "grpc", "label": "calls"}
    declared = [interface("hub", "client"), interface("peer", "client"), contract]
    measured = tcp_edges("p", {1: [_pair("client", "hub", "tcp"), _pair("app", "db", "udp")]})
    merged = connections.merge_connections(declared, measured)
    # client <-> hub was measured (the other direction counts): its interface edge gives way. client <-> peer was
    # not: its interface edge stays. A declared edge without interface bytes always stays, and still wins its pair.
    assert [e["id"] for e in merged] == ["client_rx", "app-db", "tcp:client->hub"]
    assert merged[0]["source"] == "peer"
    assert connections.merge_connections(merged, measured) == merged


def _reduction(**hosts):
    return {"pairs": [], "traffic_sources": {host: {"links": links, "reason": reason, "totals": "interface counters",
                                                    "shared_memory": "on"} for host, (links, reason) in hosts.items()}}


def test_the_setup_records_what_measured_each_host_with_the_weakest_repetition(tmp_path):
    recorder = Recorder(tmp_path)
    recorder.artifact_dir.mkdir(parents=True)
    write = lambda name, document: (recorder.artifact_dir / name).write_text(json.dumps(document))
    write("k-tcp-1.json", _reduction(n1=("ebpf", None), n2=("sock_diag", "no passwordless sudo")))
    write("k-tcp-2.json", _reduction(n1=("sock_diag", "attach failed: x (errno 1)"), n2=("sock_diag", "no passwordless sudo")))
    write("other-tcp-1.json", _reduction(n1=("none", "nothing")))  # Another prefix's: not this setup's.
    write("k-tcp-3.json.partial", "{")
    descriptor = {}
    connections.record_links(recorder, "k", descriptor, [])
    sources = descriptor["traffic_sources"]
    assert sources["hosts"]["n2"]["reason"] == "no passwordless sudo"
    assert sources["hosts"]["n1"] == {"links": "sock_diag", "reason": "attach failed: x (errno 1); in repetition 2 of 2",
                                      "totals": "interface counters", "shared_memory": "on"}
    assert sources["line"].startswith("Links: TCP sampler (TCP only) · eBPF unavailable on ")
    # Reductions from before the flow tracer record nothing, and the setup says nothing.
    old = {}
    connections.record_traffic_sources(Recorder(tmp_path / "old"), "k", old)
    assert old == {}


def test_recover_keeps_each_pairs_protocol_and_what_measured_the_hosts(tmp_path):
    artifact = tmp_path / "k-tcp-1.json"
    artifact.write_text(json.dumps({**_reduction(n1=("ebpf", None)), "pairs": [
        _pair("a", "b", "tcp"), _pair("a", "b", "udp"), _pair("external", "a", "udp")]}))
    topology = {"connections": []}
    connections.recover(tmp_path, topology, [{"path": artifact.name}])
    assert [(e["id"], e["kind"]) for e in topology["connections"]] == [("tcp:a->b", "tcp"), ("udp:a->b", "udp-flow")]
    assert topology["traffic_sources"]["line"] == "Links: eBPF (TCP + UDP) · Totals: interface counters · Shared memory: on"


def test_backfill_keeps_a_setups_stored_links_when_one_of_its_timelines_is_missing(tmp_path, capsys):
    folder = tmp_path / "artifacts" / "test"
    folder.mkdir(parents=True)
    for rep in (1, 2):
        (folder / f"k-timeline-{rep}.json").write_text(json.dumps({"repetition": rep, "steps": STEPS, "spans": document()}))
    (folder / "benchmark-setup.json").write_text(json.dumps({"topology": {"connections": [], "timelines": [
        {"repetition": rep, "artifact": f"artifacts/test/k-timeline-{rep}.json"} for rep in (1, 2)]}}))
    (tmp_path / "ovperf-report.json").write_text(json.dumps({"tests": [{"metrics": [], "artifacts": [
        {"name": "benchmark-setup", "path": "artifacts/test/benchmark-setup.json"}]}]}))
    connections.backfill(tmp_path)
    stored = (json.loads((folder / "benchmark-setup.json").read_text()),
              json.loads((tmp_path / "ovperf-report.json").read_text())["tests"][0]["metrics"])
    assert any(m["name"].startswith("k.rep2.link.") for m in stored[1]) and stored[0]["topology"]["connections"]
    (folder / "k-timeline-2.json").unlink()  # A partial copy of the run.
    capsys.readouterr()
    connections.backfill(tmp_path)
    assert json.loads((folder / "benchmark-setup.json").read_text()) == stored[0]
    assert json.loads((tmp_path / "ovperf-report.json").read_text())["tests"][0]["metrics"] == stored[1]
    error = capsys.readouterr().err
    assert error.count("\n") == 1 and "left unchanged" in error and "k-timeline-2.json" in error


def _stored_test(run, test, spans, extra=()):
    """One test of a stored run: its setup with one timeline (``spans``), as the report lists it."""
    folder = run / "artifacts" / test
    folder.mkdir(parents=True)
    (folder / "k-timeline-1.json").write_text(json.dumps({"repetition": 1, "steps": STEPS, "spans": spans}))
    (folder / "benchmark-setup.json").write_text(json.dumps({"topology": {"connections": [], "timelines": [
        {"repetition": 1, "artifact": f"artifacts/{test}/k-timeline-1.json"}]}}))
    return {"metrics": [], "artifacts": [{"name": "benchmark-setup", "path": f"artifacts/{test}/benchmark-setup.json"},
                                         *extra]}


def _linked(run, test):
    """Whether ``test``'s setup and the run's report hold link results."""
    edges = json.loads((run / "artifacts" / test / "benchmark-setup.json").read_text())["topology"]["connections"]
    metrics = [m["name"] for t in json.loads((run / "ovperf-report.json").read_text())["tests"] for m in t["metrics"]]
    return bool(edges) and any(".link." in name for name in metrics)


def test_the_backfill_command_leaves_a_setup_whose_chunk_leaves_the_run_and_goes_on(tmp_path, capsys):
    one, two = tmp_path / "runs/one", tmp_path / "runs/two"
    escaping = {**document(), "spans": [], "chunks": [{"artifact": "../outside.json"}]}
    tests = [_stored_test(one, "good", document()), _stored_test(one, "bad", escaping)]
    (one / "ovperf-report.json").write_text(json.dumps({"tests": tests}))
    (two / "ovperf-report.json").parent.mkdir(parents=True)
    (two / "ovperf-report.json").write_text(json.dumps({"tests": [_stored_test(two, "good", document())]}))
    bad = (one / "artifacts/bad/benchmark-setup.json").read_text()
    assert connections.main([str(tmp_path / "runs")]) == 0
    error = capsys.readouterr().err
    assert error.count("\n") == 1 and "artifacts/bad/benchmark-setup.json left unchanged" in error
    assert "../outside.json: resolves outside the run" in error
    assert (one / "artifacts/bad/benchmark-setup.json").read_text() == bad
    assert _linked(one, "good") and _linked(two, "good")  # The rest of the run, and the next run, are brought up to date.


@pytest.mark.skipif(os.name == "nt", reason="Creating symlinks may require administrator privileges")
def test_a_run_whose_report_links_out_of_it_is_refused_before_anything_is_read_or_written(tmp_path, capsys):
    one, two = tmp_path / "runs/one", tmp_path / "runs/two"
    outside = tmp_path / "outside-report.json"  # A report the run links to, with the run's own setup in it.
    outside.write_text(json.dumps({"tests": [_stored_test(one, "good", document())]}))
    (one / "ovperf-report.json").symlink_to(outside)
    (two / "ovperf-report.json").parent.mkdir(parents=True)
    (two / "ovperf-report.json").write_text(json.dumps({"tests": [_stored_test(two, "good", document())]}))
    before = {path: path.read_bytes() for path in (*one.rglob("*.json"), outside)}
    assert connections.main([str(tmp_path / "runs")]) == 2
    error = capsys.readouterr().err
    assert error.count("\n") == 1 and f"{one}: ovperf-report.json is not a regular file inside the run" in error
    assert {path: path.read_bytes() for path in before} == before  # Every setup, and the linked file, unchanged.
    assert _linked(two, "good")


def test_a_run_that_fails_midway_is_left_as_it_was_and_the_next_run_goes_on(tmp_path, capsys):
    one, two = tmp_path / "runs/one", tmp_path / "runs/two"
    damaged = {"name": "k-tcp-1", "path": "artifacts/bad/k-tcp-1.json"}
    tests = [_stored_test(one, "good", document()), _stored_test(one, "bad", document(), [damaged])]
    (one / damaged["path"]).write_text("not json")
    (one / "ovperf-report.json").write_text(json.dumps({"tests": tests}))
    (two / "ovperf-report.json").parent.mkdir(parents=True)
    (two / "ovperf-report.json").write_text(json.dumps({"tests": [_stored_test(two, "good", document())]}))
    before = {path: path.read_bytes() for path in one.rglob("*.json")}
    assert connections.main([str(tmp_path / "runs")]) == 2
    error = capsys.readouterr().err
    assert error.count("\n") == 1 and str(one) in error
    assert {path: path.read_bytes() for path in one.rglob("*.json")} == before  # Nothing of it was rewritten.
    assert _linked(two, "good")


def test_the_backfill_command_has_help_and_refuses_a_missing_or_empty_folder(tmp_path, capsys):
    with pytest.raises(SystemExit) as shown:
        connections.main(["--help"])
    assert shown.value.code == 0 and "reports" in capsys.readouterr().out
    assert connections.main([str(tmp_path / "missing")]) == 2
    assert "no such folder" in capsys.readouterr().err
    assert connections.main([str(tmp_path)]) == 1
    assert "no stored run" in capsys.readouterr().err
