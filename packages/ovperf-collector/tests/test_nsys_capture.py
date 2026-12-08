# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Everything ovperf_collector emits must survive the path into a real Nsight report.

This file exists because Nsight Systems and NVTX change between releases. Run it
against the newest Nsight release rather than a pinned one, so a
change in how NVTX attributes a domain, or a colour, or a counter sample, shows
up here as a failure the day the release lands rather than as a quiet blank
track in someone's capture months later.

That is also why the assertions read the report's own tables rather than the
text of `nsys stats`: a rendering change should not fail the build, and a
semantic change must not pass it.

A counter must survive the whole path into a real Nsight Systems report.

Every other NVTX test asserts against this process. That proves the calls are
safe, not that a profiler records anything, and the two are different claims:
NVTX no-ops downstream whenever no injection library is loaded, so a broken
attribute struct is invisible from inside the process. Here a child really runs
under `nsys profile`, and the assertions read the report nsys wrote.
"""

from __future__ import annotations

import shutil
import os
import runpy
import sqlite3
import subprocess
import sys
from pathlib import Path

import ovperf_collector
import pytest

NSYS = shutil.which("nsys")
# OVPC_REQUIRE_MGPU=1 turns a missing nsys or second GPU into a failure instead of a skip.
if NSYS is None and os.environ.get("OVPC_REQUIRE_MGPU") == "1":
    raise RuntimeError("required multi-GPU Nsight validation needs Nsight Systems")
PACKAGE_ROOT = Path(ovperf_collector.__file__).resolve().parent.parent

pytestmark = [
    pytest.mark.nsys,
    pytest.mark.skipif(NSYS is None, reason="Nsight Systems not on this host"),
]

CHILD = """
import sys
import ovperf_collector

ovperf_collector.init("capture", sample_hz=20.0)
assert ovperf_collector.start_collection() == ovperf_collector.OK
assert ovperf_collector.nvtx_enabled(), "nsys did not export NSYS_PROFILING_SESSION_ID"

# Front door: a Counter writes the series and the timeline from one call.
objects = ovperf_collector.counter("scene.object_count", "count")

# Side door: a plotted series in a chosen domain, with no series behind it.
sim = ovperf_collector.domain("sim")
depth = sim.counter("sim.queue_depth", "count")
assert depth, "counter registration returned no id under a profiler"

# A domain colour is the default for its events; a per-call colour overrides
# it; an uncoloured event leaves the choice to the tool.
gpu = ovperf_collector.domain("gpu", color="teal")

for i in range(120):
    with sim.range("step"):
        objects.set(1000.0 + i)
        sim.counter_sample(depth, float(i % 16))
        gpu.mark("upload")
        gpu.mark("kernel", color="red")
        ovperf_collector.mark("uncoloured")

ovperf_collector.shutdown()
"""

# The sampler's own series on the timeline. `kwarg` asks through init(); `env`
# leaves init() alone and sets OVPC_NVTX_COUNTERS, the route a harness that only
# wraps an application has.
MIRROR_CHILD = """
import sys, time
import ovperf_collector

mode = sys.argv[1]
if mode == "kwarg":
    rc = ovperf_collector.init("mirror", sample_hz=20.0, nvtx_counters=True,
                               metrics={"system.memory.available_bytes": True})
else:
    rc = ovperf_collector.init("mirror", sample_hz=20.0,
                               metrics={"system.memory.available_bytes": True})
assert rc == ovperf_collector.OK, rc
assert ovperf_collector.start_collection() == ovperf_collector.OK
assert ovperf_collector.nvtx_enabled(), "nsys did not export NSYS_PROFILING_SESSION_ID"
time.sleep(1.5)
ovperf_collector.shutdown()
"""

# Series every Linux host has, whatever else the box lacks (GPU, cgroup,
# cpufreq), with the least samples 1.5 s at 20 Hz must produce: the first two
# arrive every tick, the other two once a second.
SAMPLED_ON_EVERY_HOST = {
    "cpu.process.utilization_ratio": 10,
    "process.memory.rss_bytes": 10,
    "process.threads_count": 1,
    "system.memory.available_bytes": 1,
}


def counter_series(report: Path) -> dict[str, tuple[int, float, float]]:
    """name -> (samples, min, max), read out of an exported report.

    nsys stores NVTX counters in the GENERIC_EVENT tables; the type row names
    the series and the data row carries the value.
    """
    # Deliberately not the sibling path nsys itself would pick: `nsys stats`
    # refuses to run when it finds an export it did not write.
    db = report.parent / "export" / f"{report.stem}.sqlite"
    db.parent.mkdir(exist_ok=True)
    subprocess.run(
        [
            NSYS,
            "export",
            "--type",
            "sqlite",
            "--force-overwrite",
            "true",
            "-o",
            str(db),
            str(report),
        ],
        check=True,
        capture_output=True,
    )
    con = sqlite3.connect(db)
    try:
        return {
            name: (n, lo, hi)
            for name, n, lo, hi in con.execute(
                """SELECT s.value, COUNT(*), MIN(d.doubleVal), MAX(d.doubleVal)
                     FROM GENERIC_EVENTS e
                     JOIN GENERIC_EVENT_DATA d ON d.genericEventId = e.genericEventId
                     JOIN GENERIC_EVENT_TYPES t ON t.typeId = e.typeId
                     JOIN StringIds s ON s.id = t.nameId
                    GROUP BY s.value"""
            )
        }
    finally:
        con.close()


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    work = tmp_path_factory.mktemp("nsys")
    child = work / "child.py"
    child.write_text(CHILD)
    out = work / "capture"
    env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": str(PACKAGE_ROOT),
        "OVPC_LIBRARY": ovperf_collector.library_path(),
        "HOME": str(work),
    }
    proc = subprocess.run(
        [
            NSYS,
            "profile",
            "-t",
            "nvtx",
            "--force-overwrite=true",
            "-o",
            str(out),
            sys.executable,
            str(child),
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    rep = out.with_suffix(".nsys-rep")
    if proc.returncode != 0 or not rep.is_file():
        pytest.skip(f"nsys could not profile on this host: {proc.stderr[-400:]}")
    return rep


@pytest.fixture(scope="module", params=["kwarg", "env"])
def mirrored(request, tmp_path_factory):
    work = tmp_path_factory.mktemp(f"nsys-mirror-{request.param}")
    child = work / "child.py"
    child.write_text(MIRROR_CHILD)
    out = work / "capture"
    env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": str(PACKAGE_ROOT),
        "OVPC_LIBRARY": ovperf_collector.library_path(),
        "HOME": str(work),
    }
    if request.param == "env":
        env["OVPC_NVTX_COUNTERS"] = "1"
    proc = subprocess.run(
        [
            NSYS,
            "profile",
            "-t",
            "nvtx",
            "--sample=none",
            "--cpuctxsw=none",
            "--force-overwrite=true",
            "-o",
            str(out),
            sys.executable,
            str(child),
            request.param,
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    rep = out.with_suffix(".nsys-rep")
    if proc.returncode != 0 or not rep.is_file():
        pytest.skip(f"nsys could not profile on this host: {proc.stderr[-400:]}")
    return rep


def test_sampled_series_stay_off_the_timeline_unless_asked(report):
    # The default capture above never asked: the harness counters are there,
    # the sampler's series are not.
    assert not set(SAMPLED_ON_EVERY_HOST) & set(counter_series(report))


def test_sampled_series_are_plotted_when_asked(mirrored):
    """Every series the sampler records is a counter track, under its metric
    name, with the sampled values -- not a count, not a single point."""
    series = counter_series(mirrored)
    missing = set(SAMPLED_ON_EVERY_HOST) - set(series)
    assert not missing, (missing, sorted(series))
    for name, at_least in SAMPLED_ON_EVERY_HOST.items():
        samples, low, high = series[name]
        assert samples >= at_least, (name, samples)
        assert low <= high
    _rss_samples, rss_low, _ = series["process.memory.rss_bytes"]
    assert rss_low > 1e6  # a Python process, in bytes, not a ratio or a count
    _threads_samples, threads_low, _ = series["process.threads_count"]
    assert threads_low >= 2  # the main thread and the sampler
    _ratio_samples, ratio_low, ratio_high = series["cpu.process.utilization_ratio"]
    assert 0.0 <= ratio_low <= ratio_high <= 64.0


def test_mirrored_series_land_in_the_component_domain(mirrored):
    """The counters share the domain the component's own ranges use, so one
    row in the UI holds both."""
    counter_series(mirrored)  # writes the export nvtx_events() reads
    domains, _ = nvtx_events(mirrored)
    assert "mirror" in set(domains.values()), domains


def test_both_counters_are_plotted_series(report):
    series = counter_series(report)
    assert "scene.object_count" in series
    assert "sim.queue_depth" in series


def test_every_sample_is_recorded_with_its_value(report):
    samples, low, high = counter_series(report)["scene.object_count"]
    # One point per set(), each keeping the value it was given rather than a
    # count or an aggregate.
    assert samples == 120
    assert (low, high) == (1000.0, 1119.0)


def event_colors(report: Path) -> dict[str, int | None]:
    """message -> ARGB recorded in the report, None when none was set."""
    db = report.parent / "export" / f"{report.stem}.sqlite"
    con = sqlite3.connect(db)
    try:
        return {
            name: color
            for name, color in con.execute(
                """SELECT COALESCE(e.text, s.value) AS nm, e.color
                     FROM NVTX_EVENTS e LEFT JOIN StringIds s ON s.id = e.textId
                    WHERE nm IN ('upload', 'kernel', 'uncoloured')
                    GROUP BY nm, e.color"""
            )
        }
    finally:
        con.close()


def test_colors_reach_the_report(report):
    counter_series(report)  # writes the export event_colors() reads
    colors = event_colors(report)
    assert colors["upload"] == 0xFF00897B  # teal, inherited from the domain
    assert colors["kernel"] == 0xFFE53935  # red, the per-call override
    assert colors["uncoloured"] is None  # left to the tool


# How Nsight models NVTX in the exported schema. A domain is announced by its
# own event, and every later event carries that domain's id.
_EVENT_MARK = 34
_EVENT_PUSHPOP_RANGE = 60
_EVENT_DOMAIN_CREATE = 75


def nvtx_events(report: Path) -> tuple[dict[int, str], list[dict]]:
    """(domain id -> name, events) straight out of the report's own tables."""
    db = report.parent / "export" / f"{report.stem}.sqlite"
    con = sqlite3.connect(db)
    try:
        rows = list(
            con.execute(
                """SELECT e.eventType, e.domainId, COALESCE(e.text, s.value),
                          e.color, e.start, e.end
                     FROM NVTX_EVENTS e
                     LEFT JOIN StringIds s ON s.id = e.textId"""
            )
        )
    finally:
        con.close()

    domains = {r[1]: r[2] for r in rows if r[0] == _EVENT_DOMAIN_CREATE}
    events = [
        {
            "type": r[0],
            "domain": domains.get(r[1]),
            "name": r[2],
            "color": r[3],
            "start": r[4],
            "end": r[5],
        }
        for r in rows
        if r[0] != _EVENT_DOMAIN_CREATE
    ]
    return domains, events


def test_domains_are_registered_under_their_own_names(report):
    """A domain is what makes a library filterable in the UI. If Nsight stops
    registering ours, every event silently collapses into one track."""
    counter_series(report)  # writes the export the helper reads
    domains, _ = nvtx_events(report)
    names = set(domains.values())
    # "capture" is the component domain, from ovperf_collector.init("capture").
    assert {"capture", "sim", "gpu"} <= names, names


def test_every_event_lands_in_the_domain_it_was_given(report):
    """The attribution itself, not merely the presence of the names."""
    counter_series(report)
    _, events = nvtx_events(report)
    by_name: dict[str, set] = {}
    for e in events:
        by_name.setdefault(e["name"], set()).add(e["domain"])

    assert by_name["step"] == {"sim"}, by_name["step"]
    assert by_name["upload"] == {"gpu"}, by_name["upload"]
    assert by_name["kernel"] == {"gpu"}, by_name["kernel"]
    # An event emitted without a domain belongs to the component domain.
    assert by_name["uncoloured"] == {"capture"}, by_name["uncoloured"]


def test_ranges_are_ranges_and_marks_are_marks(report):
    """A span has a duration; a marker is an instant. If NVTX ever reclassifies
    one as the other the timeline still draws something, so only the event type
    catches it."""
    counter_series(report)
    _, events = nvtx_events(report)

    steps = [e for e in events if e["name"] == "step"]
    assert steps, "the range disappeared from the capture"
    assert {e["type"] for e in steps} == {_EVENT_PUSHPOP_RANGE}
    assert all(e["end"] is not None and e["end"] > e["start"] for e in steps)

    uploads = [e for e in events if e["name"] == "upload"]
    assert uploads
    assert {e["type"] for e in uploads} == {_EVENT_MARK}


def test_ranges_and_counters_share_the_capture(report):
    """A counter must not displace the ranges around it: the point of plotting
    a value on the timeline is reading it against them."""
    counter_series(report)
    _, events = nvtx_events(report)
    assert any(e["name"] == "step" for e in events)
    assert set(counter_series(report)) >= {"scene.object_count", "sim.queue_depth"}


def test_the_nsight_version_is_reported(report):
    """Recorded so a failure above names the Nsight release it ran against."""
    out = subprocess.run([NSYS, "--version"], check=True, capture_output=True, text=True).stdout
    print(f"Nsight Systems under test: {out.strip()}")
    assert "Nsight Systems" in out


def test_session_triggers_registered_string_capture(tmp_path):
    """A session must trigger default nsys capture matching, excluding warmup."""
    child = tmp_path / "window.py"
    child.write_text(
        "import time\n"
        "import ovperf_collector as pc\n"
        "assert pc.init('capture-window', gpu=False, nvtx=True) == pc.OK\n"
        "assert pc.start_collection() == pc.OK\n"
        "with pc.session('warmup'):\n"
        "    pc.mark('before-measure')\n"
        "    time.sleep(0.03)\n"
        "with pc.session('MEASURE'):\n"
        "    pc.mark('inside-measure')\n"
        "    time.sleep(0.05)\n"
        "pc.mark('after-measure')\n"
        "pc.shutdown()\n"
    )
    output = tmp_path / "window"
    proc = subprocess.run(
        [
            NSYS, "profile", "--trace=nvtx", "--sample=none", "--cpuctxsw=none",
            "--capture-range=nvtx", "--nvtx-capture=MEASURE@capture-window",
            "--capture-range-end=stop", "--force-overwrite=true", "-o", str(output),
            sys.executable, str(child),
        ],
        env={
            "PATH": "/usr/bin:/bin",
            "HOME": str(tmp_path),
            "TMPDIR": str(tmp_path),
            "PYTHONPATH": str(PACKAGE_ROOT),
            "OVPC_LIBRARY": ovperf_collector.library_path(),
            "NSYS_NVTX_PROFILER_REGISTER_ONLY": "1",
        },
        check=False, capture_output=True, text=True, timeout=120,
    )
    report = output.with_suffix(".nsys-rep")
    assert proc.returncode == 0 and report.is_file(), proc.stdout + proc.stderr
    database = tmp_path / "window.sqlite"
    subprocess.run(
        [NSYS, "export", "--type=sqlite", "--force-overwrite=true", "-o", str(database), str(report)],
        check=True, capture_output=True, timeout=120,
    )
    with sqlite3.connect(database) as connection:
        names = {
            row[0]
            for row in connection.execute(
                "SELECT COALESCE(e.text, s.value) FROM NVTX_EVENTS e "
                "LEFT JOIN StringIds s ON s.id = e.textId"
            )
        }
    assert "inside-measure" in names
    assert "before-measure" not in names
    assert "after-measure" not in names


def test_capture_ends_before_sampler_drain(tmp_path):
    """A blocked GPU tick must not extend NVTX past the JSON window cutoff."""
    fixture = tmp_path / "libnvidia-ml.so.1"
    source = Path(__file__).parents[1] / "c/tests/fake_nvml.c"
    resolver = runpy.run_path(str(Path(__file__).parents[1] / "tools/nvml_header.py"))
    header = resolver["include_dir"](tmp_path)
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-std=c11", "-pthread", "-I", str(header),
         "-Wl,-soname,libnvidia-ml.so.1", str(source), "-o", str(fixture)],
        check=True, capture_output=True, text=True, timeout=60,
    )
    child = tmp_path / "drain.py"
    child.write_text(
        "import ctypes, threading, time\n"
        f"driver = ctypes.CDLL({str(fixture)!r})\n"
        "import ovperf_collector as pc\n"
        "assert pc.init('capture-drain', gpu=True, gpm=False, nvtx=True) == pc.OK\n"
        "assert pc.start_collection() == pc.OK\n"
        "window = pc.session_begin('MEASURE')\n"
        "assert window\n"
        "driver.fixture_hold_next_memory()\n"
        "deadline = time.monotonic() + 5\n"
        "while not driver.fixture_memory_waiting():\n"
        "    assert time.monotonic() < deadline\n"
        "    time.sleep(0.001)\n"
        "def release():\n"
        "    time.sleep(0.2)\n"
        "    pc.mark('sampler-drain-tail')\n"
        "    driver.fixture_release_memory()\n"
        "helper = threading.Thread(target=release)\n"
        "pc.mark('inside-measure')\n"
        "helper.start()\n"
        "pc.session_end(window)\n"
        "helper.join()\n"
        "pc.shutdown()\n"
    )
    output = tmp_path / "drain"
    proc = subprocess.run(
        [NSYS, "profile", "--trace=nvtx", "--sample=none", "--cpuctxsw=none",
         "--capture-range=nvtx", "--nvtx-capture=MEASURE@capture-drain",
         "--capture-range-end=stop", "--force-overwrite=true", "-o", str(output),
         sys.executable, str(child)],
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "TMPDIR": str(tmp_path),
             "PYTHONPATH": str(PACKAGE_ROOT), "OVPC_LIBRARY": ovperf_collector.library_path(),
             "NSYS_NVTX_PROFILER_REGISTER_ONLY": "1"},
        check=False, capture_output=True, text=True, timeout=120,
    )
    report = output.with_suffix(".nsys-rep")
    assert proc.returncode == 0 and report.is_file(), proc.stdout + proc.stderr
    database = output.with_suffix(".sqlite")
    subprocess.run(
        [NSYS, "export", "--type=sqlite", "--force-overwrite=true",
         "--output", str(database), str(report)],
        check=True, capture_output=True, text=True, timeout=60,
    )
    with sqlite3.connect(database) as connection:
        names = {row[0] for row in connection.execute(
            "SELECT COALESCE(e.text, s.value) FROM NVTX_EVENTS e "
            "LEFT JOIN StringIds s ON e.textId = s.id"
        )}
    assert "inside-measure" in names
    assert "sampler-drain-tail" not in names


@pytest.mark.gpu
@pytest.mark.mgpu
def test_multi_gpu_identity_marks_and_counters(tmp_path):
    """A real two-device trace retains identities across recording restarts."""
    import json
    devices = ovperf_collector.hardware_info().get("gpus", [])
    uuids = [d["uuid"] for d in devices if d.get("uuid")]
    if len(uuids) < 2:
        if os.environ.get("OVPC_REQUIRE_MGPU") == "1":
            pytest.fail("required Nsight MGPU validation needs two physical GPUs")
        pytest.skip("two-GPU Nsight coverage unavailable on this host")
    child = tmp_path / "multi_gpu.py"
    child.write_text('''
import json, sys, time
import ovperf_collector as pc
assert pc.init(gpu_devices=sys.argv[1:3], nvtx_counters=True, nvtx=True,
               metrics={"*":False,"gpu.memory.used_bytes":True,"gpu.nvml_utilization_ratio":True}) == 0
for _ in range(2):
    assert pc.start_collection() == 0
    time.sleep(1)
    pc.stop_collection()
print(json.dumps(pc.run()["gpu_devices"]))
pc.shutdown()
''')
    out = tmp_path / "multi_gpu"
    proc = subprocess.run([NSYS, "profile", "--trace=nvtx", "--sample=none", "--cpuctxsw=none",
                           "--force-overwrite=true", "-o", str(out), sys.executable, str(child), *uuids[:2]],
                          env={**os.environ, "OVPC_LIBRARY": ovperf_collector.library_path(),
                               # Dirty fresh allocations so an unterminated identity
                               # buffer cannot pass by finding an incidental zero.
                               "MALLOC_PERTURB_": "165",
                               "PYTHONPATH": str(PACKAGE_ROOT)}, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    report = out.with_suffix(".nsys-rep")
    counters = counter_series(report)
    with sqlite3.connect(report.parent / "export" / f"{report.stem}.sqlite") as con:
        marks = con.execute("SELECT COALESCE(e.text,s.value) FROM NVTX_EVENTS e LEFT JOIN StringIds s ON e.textId=s.id WHERE COALESCE(e.text,s.value) LIKE 'ovperf_collector.gpu_devices:%'").fetchall()
    assert len(marks) == 2
    for (mark,) in marks:
        manifest = json.loads(mark.split(":", 1)[1])
        assert {d["uuid"] for d in manifest["devices"]} == set(uuids[:2])
        for device in manifest["devices"]:
            assert device["series_prefix"] == f"gpu.{device['nvml_index']}"
            hardware = next(d for d in devices if d["index"] == device["nvml_index"])
            assert device["pci_bus_id"] == hardware["pci_bus_id"]
            assert counters[device["series_prefix"] + ".memory.used_bytes"][0] > 0
            if os.environ.get("OVPC_REQUIRE_MGPU") == "1":
                samples, minimum, maximum = counters[device["series_prefix"] + ".nvml_utilization_ratio"]
                assert samples > 0 and 0 <= minimum <= maximum <= 1
