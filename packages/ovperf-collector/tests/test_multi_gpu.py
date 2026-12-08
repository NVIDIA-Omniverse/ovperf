# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hardware-independent physical selection, attribution and export regressions."""
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

import pytest


@pytest.fixture(scope="module")
def fake_nvml(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc or sys.platform != "linux":
        pytest.skip("Linux C compiler required")
    out = tmp_path_factory.mktemp("multi-gpu-nvml")
    source = Path(__file__).parents[1] / "c/tests/fake_nvml_multi_gpu.c"
    resolver = runpy.run_path(str(Path(__file__).parents[1] / "tools/nvml_header.py"))
    header = resolver["include_dir"](out)
    subprocess.run([cc, "-shared", "-fPIC", "-std=c11", "-I", str(header),
                    str(source), "-o", str(out / "libnvidia-ml.so.1")], check=True)
    return out


def execute(fake_nvml, code, **env):
    prefix = '''
import ctypes, json, os, tempfile, time
import ovperf_collector as pc
uuid = lambda i: f"GPU-00000000-0000-0000-0000-{i:012d}"
fixture = ctypes.CDLL("libnvidia-ml.so.1")
options = dict(gpm=False, metrics={"*": False, "gpu.memory.*": True, "gpu.process.memory_bytes": True, "gpu.nvml*": True})
'''
    subprocess.run([sys.executable, "-c", prefix + code], env={**os.environ, "LD_LIBRARY_PATH": str(fake_nvml), **env}, check=True, timeout=20)


@pytest.mark.parametrize("count", [2, 4, 8])
def test_selected_devices_and_owned_identity(fake_nvml, count):
    execute(fake_nvml, '''
assert pc.init(gpu_devices=[uuid(1)], **options) == 0, pc.get_last_error()
fixture.fixture_reset()
s = pc.snapshot(mode="fresh")
devices = s["gpu_devices"]["devices"]
assert len(devices) == 1 and devices[0]["uuid"] == uuid(1)
assert devices[0]["nvml_index"] == int(os.environ["MGPU_COUNT"]) - 2
assert devices[0]["series_prefix"] == f"gpu.{devices[0]['nvml_index']}"
assert devices[0]["pci_bus_id"] == "00000000:02:00.0"
assert s["metrics"][devices[0]["series_prefix"] + ".memory.used_bytes"]["value"] == 2000
assert fixture.fixture_calls(0) == 0 and fixture.fixture_calls(1) > 0
assert pc.init(gpu_devices=[uuid(0)], **options) != 0
assert pc.shutdown() == 0 and not pc.is_initialized()
assert s["gpu_devices"]["devices"][0]["uuid"] == uuid(1)
assert pc.init(gpu_devices=["pci:0000:01:00.0"], **options) == 0
assert pc.snapshot(mode="fresh")["gpu_devices"]["devices"][0]["uuid"] == uuid(0)
pc.shutdown()
''', MGPU_COUNT=str(count), MGPU_REORDER="1")


@pytest.mark.parametrize("selectors", ["[uuid(0), 'pci:0000:01:00.0']", "[uuid(9)]", "['0']", "['GPU-0000']", "['MIG-foo']"])
def test_invalid_selection_is_atomic(fake_nvml, selectors):
    execute(fake_nvml, f"assert pc.init(gpu_devices={selectors}, **options) != 0\nassert not pc.is_initialized()\n")


def test_default_index_labels_preserve_gaps_and_owned_reorder_mapping(fake_nvml):
    execute(fake_nvml, '''
assert pc.init(**options) == 0
before = pc.snapshot(mode="fresh")
devices = before["gpu_devices"]["devices"]
assert [d["series_prefix"] for d in devices] == ["gpu.0", "gpu.2", "gpu.3"]
assert [d["uuid"] for d in devices] == [uuid(0), uuid(2), uuid(3)]
pc.shutdown()
os.environ["MGPU_REORDER"] = "1"
assert pc.init(**options) == 0
after = pc.snapshot(mode="fresh")
assert [d["series_prefix"] for d in after["gpu_devices"]["devices"]] == ["gpu.0", "gpu.2", "gpu.3"]
assert [d["uuid"] for d in after["gpu_devices"]["devices"]] == [uuid(3), uuid(1), uuid(0)]
assert after["metrics"]["gpu.0.memory.used_bytes"]["value"] == 4000
assert before["metrics"]["gpu.0.memory.used_bytes"]["value"] == 1000
assert before["gpu_devices"]["devices"][0]["uuid"] == uuid(0)
pc.shutdown()
''', MGPU_COUNT="4", MGPU_FAILED_HANDLE="1", CUDA_VISIBLE_DEVICES="3,0")


def test_process_diagnostics_have_units_without_physical_gpus(fake_nvml):
    execute(fake_nvml, '''
assert pc.init(**options) == 0
metrics = pc.snapshot(mode="fresh")["metrics"]
catalog = {entry["name"]: entry for entry in pc.available_metrics()}
for suffix, unit in (("complete_code", "code"), ("compute_status_code", "code"),
                     ("graphics_status_code", "code"), ("observed_count", "count")):
    assert catalog["gpu.process." + suffix]["unit"] == unit
    for device in pc.run()["gpu_devices"]["devices"]:
        assert device["series_prefix"] + ".process." + suffix in metrics
pc.shutdown()
''')


@pytest.mark.parametrize("mode,complete,memory", [("normal", 1, 100), ("mixed", 0, None), ("invalid", 0, None), ("failure", 0, None), ("churn", 0, None), ("bad_count", 0, None)])
def test_process_completeness(fake_nvml, mode, complete, memory):
    execute(fake_nvml, f'''
assert pc.init(**options) == 0
s=pc.snapshot(mode="fresh")["metrics"]
for i in range(2):
    prefix=f"gpu.{{i}}."
    assert s[prefix+"process.complete_code"]["value"] == {complete}
    m=s.get(prefix+"process.pid123.memory_bytes")
    expected={memory!r}
    if expected is not None: assert m["value"] == expected*(i+1) and m["available"]
    elif m: assert not m["available"]
    assert s[prefix+"memory.attributed_bytes"]["available"] == bool({complete})
pc.shutdown()
''', MGPU_PROCESS_MODE=mode)


@pytest.mark.parametrize("size,complete", [(0, True), (256, False)])
def test_empty_and_capacity(fake_nvml, size, complete):
    execute(fake_nvml, f'''
assert pc.init(**options) == 0
s=pc.snapshot(mode="fresh")["metrics"]
p="gpu.0."
assert s[p+"process.complete_code"]["value"] == {int(complete)}
assert s[p+"memory.attributed_bytes"]["available"] == {complete}
if {size} == 0:
    assert s[p+"memory.attributed_bytes"]["value"] == 0
    assert s[p+"memory.residual_bytes"]["value"] == 1000
pc.shutdown()
''', MGPU_PROCESS_COUNT=str(size))


def test_csv_context_and_restart(fake_nvml):
    execute(fake_nvml, '''
assert pc.init(gpu_devices=[uuid(0),uuid(1)], **options) == 0
for _ in range(2):
    assert pc.start_collection() == 0
    time.sleep(.3)
    pc.stop_collection()
    doc=pc.run()
    assert len(doc["gpu_devices"]["devices"]) == 2
    assert [d["series_prefix"] for d in doc["gpu_devices"]["devices"]] == ["gpu.0", "gpu.1"]
    with tempfile.TemporaryDirectory() as d:
        for fn in (pc.export_csv, pc.export_summary_csv):
            path=d+"/metrics.csv"
            assert fn(path, include_context=True) == 0
            assert json.load(open(path+".metadata.json"))["gpu_devices"] == doc["gpu_devices"]
            import csv
            names = {row["metric"] for row in csv.DictReader(open(path))}
            assert {"gpu.0.memory.used_bytes", "gpu.1.memory.used_bytes"} <= names
            assert not any(name.startswith("gpu.00000000:") for name in names)
pc.shutdown()
''')


@pytest.mark.parametrize("env,kind", [({"MGPU_NO_UUID":"1"}, "pci_location"), ({"MGPU_NO_UUID":"1", "MGPU_NO_PCI":"1"}, "run_local"), ({"MGPU_PCI_COLLISION":"1"}, "uuid"), ({"MGPU_PCI_COLLISION":"1", "MGPU_NO_UUID":"1"}, "run_local")])
def test_identity_fallbacks(fake_nvml, env, kind):
    execute(fake_nvml, f'''
assert pc.init(**options) == 0
m = pc.snapshot(mode="fresh")["gpu_devices"]
assert len({{d["id"] for d in m["devices"]}}) == 2
assert len({{d["series_prefix"] for d in m["devices"]}}) == 2
assert all(d["identity_kind"] == {kind!r} for d in m["devices"])
assert [d["series_prefix"] for d in m["devices"]] == ["gpu.0", "gpu.1"]
pc.shutdown()
''', **env)


@pytest.mark.parametrize("env", [{}, {"MGPU_PCI_COLLISION": "1"}, {"MGPU_NO_PCI": "1"},
                                {"MGPU_NO_PCI": "1", "MGPU_NO_UUID": "1"}])
def test_hardware_pci_is_actual_location_not_series_prefix(fake_nvml, env):
    execute(fake_nvml, '''
assert pc.init(**options) == 0
doc = pc.run()
manifest = {d["nvml_index"]: d for d in doc["gpu_devices"]["devices"]}
for hardware in (doc["hardware"], pc.hardware_info()):
    for device in hardware["gpus"]:
        identity = manifest[device["index"]]
        assert device["pci_bus_id"] == identity["pci_bus_id"], (device, identity)
        if os.environ.get("MGPU_NO_PCI"):
            assert device["pci_bus_id"] is None
        else:
            assert device["pci_bus_id"].startswith("00000000:")
pc.shutdown()
''', **env)


def test_inventory_limit_still_allows_explicit_selection_beyond_storage(fake_nvml):
    execute(fake_nvml, '''
assert pc.init(**options) == 0
m=pc.snapshot()["gpu_devices"]
assert m["inventory_count"] == 18 and not m["inventory_complete"]
assert len(m["devices"]) == 16
pc.shutdown()
assert pc.init(gpu_devices=[uuid(17)], **options) == 0
pc.shutdown()
''', MGPU_COUNT="18")


def test_missing_selected_handle_fails_without_poisoning_usable_device(fake_nvml):
    execute(fake_nvml, '''
assert pc.init(gpu_devices=[uuid(1)], **options) != 0
assert not pc.is_initialized()
assert pc.init(gpu_devices=[uuid(0)], **options) == 0
assert not pc.snapshot()["gpu_devices"]["inventory_complete"]
pc.shutdown()
''', MGPU_FAILED_HANDLE="1")


def test_nested_equivalent_and_omitted_selection(fake_nvml):
    execute(fake_nvml, '''
assert pc.init(gpu_devices=[uuid(0)], **options) == 0
assert pc.init(gpu_devices=["pci:0000:01:00.0"], **options) == pc.API_ERROR_ALREADY_RUNNING
assert pc.init() == pc.API_ERROR_ALREADY_RUNNING
pc.shutdown(); pc.shutdown()
assert pc.is_initialized()
pc.shutdown()
assert not pc.is_initialized()
''')


@pytest.mark.parametrize("timeout,child", [(2, "raise SystemExit(4)"), (.05, "import time; time.sleep(20)")])
def test_harness_failure_and_cleanup(fake_nvml, tmp_path, timeout, child):
    import json
    pytest.importorskip("psutil", reason="tools/multi_gpu_check.py needs psutil")
    harness = Path(__file__).parents[1] / "tools/multi_gpu_check.py"
    out = tmp_path / "result"
    command = [sys.executable, str(harness), "--gpu-devices",
               "GPU-00000000-0000-0000-0000-000000000000,GPU-00000000-0000-0000-0000-000000000001",
               "--require-multi-gpu", "--output", str(out), "--timeout", str(timeout), "--", sys.executable, "-c", child]
    result = subprocess.run(command, env={**os.environ, "LD_LIBRARY_PATH": str(fake_nvml)}, timeout=20, capture_output=True, text=True)
    assert result.returncode == 1, result.stderr
    validation = json.loads((out / "validation.json").read_text())
    assert validation["passed"] is False
    assert "exited 4" in validation["error"] or "exceeded" in validation["error"]
    assert (out / "collector.json").is_file()


def test_csv_companion_failure_is_not_success(fake_nvml):
    execute(fake_nvml, '''
assert pc.init(**options) == 0
pc.start_collection(); time.sleep(.2); pc.stop_collection()
with tempfile.TemporaryDirectory() as d:
    os.mkdir(d+"/run.csv.metadata.json")
    for export in (pc.export_csv,pc.export_summary_csv):
        try: export(d+"/run.csv",include_context=True)
        except OSError: pass
        else: raise AssertionError("companion write failure was hidden")
pc.shutdown()
''')


def test_negative_residual_remains_a_diagnostic(fake_nvml):
    execute(fake_nvml, '''
assert pc.init(**options) == 0
s=pc.snapshot(mode="fresh")["metrics"]
assert s["gpu.0.memory.residual_bytes"]["value"] == -600
assert s["gpu.0.process.complete_code"]["value"] == 1
pc.shutdown()
''', MGPU_PROCESS_COUNT="16")


def test_multi_gpu_parquet_context(fake_nvml):
    pytest.importorskip("pyarrow")
    execute(fake_nvml, '''
import pyarrow.parquet as pq
assert pc.init(gpu_devices=[uuid(0),uuid(1)], **options) == 0
pc.start_collection();time.sleep(.2);pc.stop_collection()
with tempfile.TemporaryDirectory() as d:
    assert pc.export_parquet(d+"/run.parquet") == 0
    metadata=pq.read_table(d+"/run.parquet").schema.metadata
    assert json.loads(metadata[b"gpu_devices"]) == pc.run()["gpu_devices"]
pc.shutdown()
''')


def test_equal_nested_selection_can_join_incomplete_inventory(fake_nvml):
    execute(fake_nvml, '''
assert pc.init(**options) == 0
assert not pc.snapshot()["gpu_devices"]["inventory_complete"]
assert pc.init(gpu_devices=[uuid(0)], **options) == pc.API_ERROR_ALREADY_RUNNING
pc.shutdown();pc.shutdown()
''', MGPU_FAILED_HANDLE="1")


def test_selected_device_is_initialized_despite_unrelated_handle_failure(fake_nvml):
    execute(fake_nvml, '''
assert pc.init(gpu_devices=[uuid(0)], **options) == 0, pc.get_last_error()
hardware = pc.run()["hardware"]
assert hardware["gpus"][0]["name"] == "fixture 0", hardware["gpus"]
assert not pc.snapshot()["gpu_devices"]["inventory_complete"]
snapshot = pc.snapshot(mode="fresh")
assert snapshot["metrics"]["gpu.0.memory.used_bytes"]["available"]
pc.shutdown()
''', MGPU_FAILED_HANDLE="1")


def test_ambiguous_selector_beyond_storage_limit_fails_initialization(fake_nvml):
    execute(fake_nvml, '''
assert pc.init(gpu_devices=[uuid(i) for i in range(16)], **options) == pc.API_ERROR_INVALID_ARGUMENT
assert not pc.is_initialized()
''', MGPU_COUNT="17", MGPU_DUPLICATE_LAST_UUID="1")


@pytest.mark.parametrize("count", [1, 2, 4, 8])
@pytest.mark.parametrize("processes", [False, True])
def test_acquisition_cost_is_once_per_enabled_source_and_selected_gpu(fake_nvml, count, processes):
    """Aliases/diagnostics share polls; exports and cached reads add none."""
    execute(fake_nvml, f'''
rules = {{"*": False, "gpu.memory.used_bytes": True, "gpu.memory.reserved_bytes": True,
         "gpu.utilization_ratio": True, "gpu.nvml_utilization_ratio": True}}
if {processes}:
    rules.update({{"gpu.process.memory_bytes": True, "gpu.memory.attributed_bytes": True,
                  "gpu.memory.residual_bytes": True}})
assert pc.init(gpu_devices=[uuid(i) for i in range({count})], gpm=False, metrics=rules) == 0
fixture.fixture_reset()
for _ in range(5):
    snap = pc.snapshot(mode="fresh")
for i in range(9):
    expected = [5, 5, {5 if processes else 0}, {5 if processes else 0}] if i < {count} else [0]*4
    actual = [fixture.fixture_source_calls(i, source) for source in range(4)]
    assert actual == expected, (i, actual, expected)
    assert fixture.fixture_calls(i) == sum(expected)
before = [fixture.fixture_calls(i) for i in range(9)]
for _ in range(5):
    pc.snapshot(mode="latest")
    pc.run()
assert [fixture.fixture_calls(i) for i in range(9)] == before
pc.shutdown()
''', MGPU_COUNT="9", MGPU_PROCESS_COUNT="8")


@pytest.mark.parametrize("count", [1, 2, 8])
def test_gpu_pid_history_memory_plateaus_with_max_samples(fake_nvml, count):
    """Accelerate real registered GPU/PID histories without hours of polling."""
    execute(fake_nvml, f'''
assert pc.init(gpu_devices=[uuid(i) for i in range({count})], max_samples=1024,
               metrics={{"*": False, "gpu.process.memory_bytes": True}}) == 0
assert pc.start_collection() == 0
deadline = time.monotonic() + 3
expected_names = {{f"gpu.{{i}}.process.pid{{pid}}.memory_bytes"
                  for i in range({count}) for pid in (os.getpid(), 123, 124, 125, 126)}}
while True:
    doc = pc.run()
    names = [s["name"] for s in doc["series"]
             if ".process.pid" in s["name"] and s["name"].endswith(".memory_bytes")]
    if set(names) == expected_names: break
    assert time.monotonic() < deadline, names
    time.sleep(.01)
handles = [pc.metric(name, "B") for name in names]
del doc
def feed(first, last):
    for i in range(first, last):
        for handle in handles: pc.record(handle, float(i))
def rss():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGESIZE")
feed(0, 8192)  # Every series has filled and decimated before the RSS baseline.
baseline = rss()
feed(8192, 73728)
growth = rss() - baseline
assert growth < 2 * 1024 * 1024, growth  # Unbounded minimum: 4 * 65536 * 16 = 4 MiB.
pc.stop_collection()
series = {{s["name"]: s for s in pc.run()["series"]}}
for name in names:
    s = series[name]
    assert s["seen"] >= 73728 and s["stride"] > 1, s["seen"]
    assert len(s["t"]) <= 1024 and len(s["v"]) == len(s["t"])
    assert max(s["v"]) > 70000, "history stopped retaining late observations"
pc.shutdown()
''', MGPU_COUNT=str(count), MGPU_PROCESS_COUNT="4")
