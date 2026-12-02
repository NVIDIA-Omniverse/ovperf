# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-side collector watcher: observes a running process tree without wrapping it."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import pytest

if sys.platform != "linux":
    pytest.skip("The collector watcher targets Linux hosts", allow_module_level=True)


@pytest.fixture(scope="module")
def launcher(tmp_path_factory):
    from ovperf_collector import library_path
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("Collector watcher test requires a C compiler")
    repo = Path(__file__).resolve().parents[3]
    output = tmp_path_factory.mktemp("collector-watcher") / "launcher"
    library = Path(library_path()).resolve()
    subprocess.run([compiler, "-std=c11", "-Wall", "-Wextra", "-Werror", "-I",
                    str(repo / "packages/ovperf-collector/c/include"),
                    '-DOVPERF_METADATA_PREFIX="runtime"',
                    str(repo / "packages/ovperf-multinode/src/ovperf/multinode/_collector_launcher.c"), str(library),
                    f"-Wl,-rpath,{library.parent}", "-lpthread", "-ldl", "-lm", "-o", str(output)],
                   check=True, capture_output=True, text=True, timeout=60)
    return output


@pytest.fixture(scope="module")
def collector_config_probe(launcher, tmp_path_factory):
    """Observe the launcher's config before GPU-dependent collector initialization."""
    directory = tmp_path_factory.mktemp("collector-config-probe")
    source, library = directory / "probe.c", directory / "probe.so"
    source.write_text("""#define _GNU_SOURCE
#include <ovperf_collector/ovperf_collector.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
long sysconf(int name) {
    const char* limit = getenv("OVPERF_TEST_ARG_MAX");
    if (name == _SC_ARG_MAX && limit) return strtol(limit, NULL, 10);
    long (*original)(int) = (long (*)(int))dlsym(RTLD_NEXT, "sysconf");
    return original(name);
}
ovpc_result_t ovpc_initialize(const ovpc_config_t* config) {
    for (size_t i = 0; i < config->entry_count; ++i) {
        const ovpc_config_entry_t* entry = &config->entries[i];
        if (entry->key_type != OVPC_CONFIG_KEY_TYPE_STRING) continue;
        if (getenv("OVPERF_TEST_CONFIG_ALL")) {
            const char* kind = "unexpected";
            switch (entry->key.string_key) {
                case OVPC_CONFIG_COMPONENT: kind = "component"; break;
                case OVPC_CONFIG_METRIC_ENABLE: kind = "enabled"; break;
                case OVPC_CONFIG_METRIC_DISABLE: kind = "disabled"; break;
                case OVPC_CONFIG_GPU_DEVICE: kind = "device"; break;
                default: break;
            }
            printf("%s:", kind);
        }
        if (getenv("OVPERF_TEST_CONFIG_ALL") || entry->key.string_key == OVPC_CONFIG_GPU_DEVICE) {
            fwrite(entry->value.string_value.ptr, 1, entry->value.string_value.length, stdout);
            putchar('\\n');
        }
    }
    return (ovpc_result_t){OVPC_API_ERROR};
}
""", encoding="utf-8")
    repo = Path(__file__).resolve().parents[3]
    subprocess.run([shutil.which("cc"), "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                    "-I", str(repo / "packages/ovperf-collector/c/include"), str(source), "-ldl", "-o", str(library)],
                   check=True, capture_output=True, text=True, timeout=60)
    return library


@pytest.mark.parametrize("devices", [[f"GPU-device-{i}" for i in range(16)], ["GPU-" + "x" * 8192 + "-end"], [""]],
                         ids=["sixteen-devices", "long-device", "empty-device"])
def test_watcher_delivers_complete_device_selection(launcher, collector_config_probe, tmp_path, devices):
    result = subprocess.run([str(launcher), "--observer", "--output", str(tmp_path / "collector.json"),
                             *[argument for device in devices for argument in ("--gpu", device)]],
                            env={**os.environ, "LD_PRELOAD": str(collector_config_probe)},
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 125  # The probe deliberately refuses initialization after inspecting the config.
    assert result.stdout.splitlines() == devices


@pytest.mark.parametrize("limit, expected_code", [(-1, 2), (0, 2), (4, 2), (5, 2), (6, 125)])
def test_watcher_checks_argument_bound_without_truncation(launcher, collector_config_probe, tmp_path,
                                                         limit, expected_code):
    result = subprocess.run([str(launcher), "--observer", "--gpu", "GPU-0",
                             "--output", str(tmp_path / "collector.json")],
                            env={**os.environ, "LD_PRELOAD": str(collector_config_probe),
                                 "OVPERF_TEST_ARG_MAX": str(limit)},
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == expected_code
    if expected_code == 125:
        assert result.stdout == "GPU-0\n"  # Probe receives the complete identifier, excluding its NUL.
    else:
        assert result.stdout == ""  # Failure happens before collector initialization.
        reason = "cannot determine argument size limit" if limit <= 0 else "GPU argument exceeds argument size limit"
        assert result.stderr == f"Collector launcher: {reason}\n"


@pytest.mark.parametrize("mode", ["target", "observer", "observer-gpm", "observer-node-cpu", "observer-mig"])
def test_watcher_preserves_literal_config_views(launcher, collector_config_probe, tmp_path, mode):
    if mode == "target":
        arguments = ["--target", str(os.getpid())]
        expected = ["component:runtime-process-watcher", "disabled:*", "enabled:cpu.cgroup.utilization_ratio",
                    "enabled:process.tree.*", "enabled:process.memory.rss_bytes", "enabled:cpu.process.*"]
    else:
        arguments = ["--observer", "--gpu", "GPU-0"]
        expected = ["component:runtime-device-observer", "disabled:*", "enabled:gpu.nvml_*",
                    "enabled:gpu.memory.*", "enabled:gpu.process.*", "enabled:gpu.clock_sm_mhz",
                    "enabled:gpu.clock_events.*", "enabled:gpu.temperature_c"]
        if mode == "observer-node-cpu":
            arguments.append("--node-cpu")
            expected.append("enabled:cpu.node.utilization_ratio")
        if mode == "observer-mig":
            arguments.append("--mig")
            expected.append("enabled:gpu.mig.memory.used_bytes")
        if mode == "observer-gpm":
            arguments.append("--gpm")
            expected += ["enabled:gpu.sm_occupancy_ratio", "enabled:gpu.graphics_util_ratio", "enabled:gpu.dram_bw_util_ratio"]
        expected.append("device:GPU-0")
    result = subprocess.run([str(launcher), *arguments, "--output", str(tmp_path / "collector.json")],
                            env={**os.environ, "LD_PRELOAD": str(collector_config_probe),
                                 "OVPERF_TEST_CONFIG_ALL": "1",
                                 # CPU-only parsing must not depend on an argument-limit lookup.
                                 "OVPERF_TEST_ARG_MAX": "-1" if mode == "target" else "6"},
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 125
    assert result.stdout.splitlines() == expected


def workload(tmp_path, *, exit_after=None):
    """A parent holding 40 MB with one child; writes ``ready`` once resident."""
    ready = tmp_path / "ready"
    program = f"""import os,pathlib,sys,time
memory=bytearray(40_000_000)
child=os.fork()
if child==0:
    time.sleep(60); os._exit(0)
pathlib.Path(sys.argv[1]).write_text('ready')
time.sleep({exit_after or 60})
os.kill(child,9)
"""
    process = subprocess.Popen([sys.executable, "-c", program, str(ready)], start_new_session=True)
    deadline = time.monotonic() + 5
    while not ready.exists() and time.monotonic() < deadline:
        time.sleep(.02)
    assert ready.exists()
    return process


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def start_ticks(pid):
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]


def test_watcher_observes_target_tree_and_exits_with_it(launcher, tmp_path):
    target = workload(tmp_path, exit_after=1)
    output = tmp_path / "collector.json"
    try:
        result = subprocess.run([str(launcher), "--target", str(target.pid), "--start-ticks", start_ticks(target.pid),
                                 "--output", str(output), "--hz", "20"], capture_output=True, text=True, timeout=10)
        assert result.returncode == 0, result.stderr
    finally:
        stop(target)
    report = json.loads(output.read_text())
    assert report["metadata"]["runtime.role_pid"] == str(target.pid)
    assert "observed from the host" in report["metadata"]["runtime.cpu_scope"]
    assert report["pid"] == target.pid
    series = {s["name"]: s for s in report["series"]}
    assert max(series["process.tree.process_count"]["v"]) == 2  # The target and its child, not the watcher.
    assert max(series["process.tree.rss_bytes"]["v"]) >= 40_000_000
    assert not any(name.startswith("gpu.") for name in series)


@pytest.mark.parametrize("stop_signal", [signal.SIGTERM, signal.SIGINT])
def test_watcher_stops_on_signal_and_flushes_evidence(launcher, tmp_path, stop_signal):
    target = workload(tmp_path)
    output = tmp_path / "collector.json"
    watcher = subprocess.Popen([str(launcher), "--target", str(target.pid), "--output", str(output)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        time.sleep(.5)
        watcher.send_signal(stop_signal)
        watcher.communicate(timeout=8)
        assert watcher.returncode == 0
        assert json.loads(output.read_text())["series"]
        assert target.poll() is None  # The workload is never signalled by its watcher.
    finally:
        if watcher.poll() is None:
            watcher.kill()
        stop(target)


def test_watcher_fractional_deadline_flushes_with_monotonic_clock_metadata(launcher, tmp_path):
    target = workload(tmp_path)
    output = tmp_path / "collector.json"
    before = time.monotonic()
    try:
        result = subprocess.run([str(launcher), "--target", str(target.pid), "--start-ticks", start_ticks(target.pid),
                                 "--output", str(output), "--deadline", ".15", "--hz", "100"],
                                capture_output=True, text=True, timeout=5)
        after = time.monotonic()
        assert result.returncode == 0, result.stderr
        assert .1 <= after - before < 3
        report = json.loads(output.read_text())
        assert before <= float(report["metadata"]["runtime.monotonic_origin_s"]) <= after
        assert report["series"]
        assert target.poll() is None
    finally:
        stop(target)


@pytest.mark.parametrize("arguments", [[], ["--target", "0"], ["--target", "1", "--observer", "--gpu", "0"],
                                       ["--observer"], ["--target", "1", "--gpm"], ["--target", "1", "--node-cpu"], ["--target", "1", "--mig"], ["--", "/bin/true"],
                                       ["--target", "1", "--start-ticks", "x"], ["--observer", "--gpu", "0", "--start-ticks", "5"],
                                       ["--target", "1", "--hz", "0"], ["--target", "1", "--deadline", str(8 * 86400)],
                                       ["--target", "2147483648"], ["--target", "1x"], ["--target", "1", "--start-ticks", "0"],
                                       ["--target", "1", "--hz", "nan"], ["--target", "1", "--deadline", "inf"],
                                       ["--target", "1", "--deadline", "-.1"], ["--target"], ["--hz"], ["--deadline"],
                                       ["--start-ticks"], ["--gpu"], ["--output"],
                                       ["--observer", *(["--gpu", "0"] * 17)]])
def test_watcher_rejects_invalid_modes(launcher, tmp_path, arguments):
    result = subprocess.run([str(launcher), "--output", str(tmp_path / "collector.json"), *arguments],
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 2
    assert result.stderr.startswith("Collector launcher: "), "every refusal says why"


def test_watcher_reports_an_absent_target(launcher, tmp_path):
    finished = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    result = subprocess.run([str(launcher), "--target", finished.stdout.strip(), "--output", str(tmp_path / "c.json")],
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 125
    assert not (tmp_path / "c.json").exists()


def test_watcher_refuses_a_process_that_took_over_the_pid(launcher, tmp_path):
    """The PID was looked up earlier; a different start time means another process holds it now."""
    target = workload(tmp_path)
    try:
        wrong = str(int(start_ticks(target.pid)) + 1)
        result = subprocess.run([str(launcher), "--target", str(target.pid), "--start-ticks", wrong,
                                 "--output", str(tmp_path / "c.json")], capture_output=True, text=True, timeout=5)
        assert result.returncode == 125 and "no longer the expected process" in result.stderr
        assert not (tmp_path / "c.json").exists()
    finally:
        stop(target)


def test_network_sampler_refuses_a_process_that_took_over_the_pid(tmp_path):
    from ovperf.multinode import _coordination_node as node
    target = workload(tmp_path)
    try:
        script, output = node.__file__, tmp_path / "network.jsonl"
        def sample(ticks):
            return subprocess.run([sys.executable, script, "network", str(output), "--pid", str(target.pid),
                                   "--start-ticks", ticks, "--period", ".05", "--run-s", ".2"],
                                  capture_output=True, text=True, timeout=10)
        wrong = sample(str(int(start_ticks(target.pid)) + 1))
        assert wrong.returncode != 0 and "no longer the expected process" in wrong.stderr
        right = sample(start_ticks(target.pid))
        assert right.returncode == 0, right.stderr
        assert json.loads(output.read_text().splitlines()[0])["pid_start_ticks"] == start_ticks(target.pid)
    finally:
        stop(target)
