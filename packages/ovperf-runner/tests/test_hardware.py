# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from copy import deepcopy
import sys
from types import SimpleNamespace

import pytest

from ovperf import hardware


def test_hardware_sanitization_preserves_nested_input_and_copies_mutable_values():
    details = {
        "cpu": {"flags": ["sse"]},
        "gpu": {
            "gpus": [None, {"name": "Test GPU", "uuid": "private-id", "serial": "private-serial",
                             "serial_number": "private-number", "capabilities": ["cuda"]}],
            "error": "/private/path/nvidia-smi failed",
        },
    }
    before = deepcopy(details)
    sanitized = hardware._sanitize_hardware_details(details)
    assert details == before
    assert sanitized["gpu"]["gpus"] == [None, {"name": "Test GPU", "capabilities": ["cuda"]}]
    assert sanitized["gpu"]["error"] == "nvidia-smi failed"
    sanitized["cpu"]["flags"].append("avx")
    sanitized["gpu"]["gpus"][1]["capabilities"].append("vulkan")
    assert details == before


@pytest.mark.parametrize("gpu", [None, [], "unavailable"])
def test_hardware_sanitization_copies_nested_details_without_a_gpu_dict(gpu):
    details = {"cpu": {"flags": ["sse"]}, "gpu": gpu}
    sanitized = hardware._sanitize_hardware_details(details)
    assert sanitized == details
    assert sanitized is not details
    sanitized["cpu"]["flags"].append("avx")
    assert details["cpu"]["flags"] == ["sse"]


def test_horde_registry_identity_excludes_instance_attribution() -> None:
    import json
    from pathlib import Path
    registry_path = Path(__file__).resolve().parents[3] / 'hardware/451b4b519bee.json'
    if not registry_path.is_file():
        pytest.skip("needs the repository's hardware registry")
    registry = json.loads(registry_path.read_text())
    fingerprints = []
    for identity in ('first-vm', 'replacement-vm'):
        observed = deepcopy(registry)
        observed.update(instance_id=identity, request_id=identity, owner='provider-user', address='10.0.0.1',
                        horde_target={'instance_id': identity, 'requested_shape': {'memory': 32, 'memory_unit': 'GB'}})
        observed['details']['gpu']['gpus'][0]['uuid'] = identity
        fingerprints.append(hardware.normalize_hardware_fingerprint(observed))
    assert fingerprints[0] == fingerprints[1] == registry
    assert registry['hash'] == '451b4b519bee' and registry['hardware_config_hash'] == '200ff1f81185'
    assert registry['details']['memory']['total_bytes'] == 33647996928
    assert not any(f'"{field}"' in json.dumps(registry)
                   for field in ('instance_id', 'request_id', 'owner', 'address', 'hostname', 'uuid', 'serial', 'horde_target'))


def test_collect_hardware_fingerprint_formats_tags_and_hash(monkeypatch) -> None:
    details = {
        "os": {
            "system": "Linux",
            "release": "6.8.0-test",
            "version": "#1 SMP",
            "machine": "x86_64",
            "processor": "x86_64",
            "os_release": {
                "id": "ubuntu",
                "name": "Ubuntu",
                "pretty_name": "Ubuntu 24.04 LTS",
                "version_id": "24.04",
            },
        },
        "cpu": {
            "architecture": "x86_64",
            "model_name": "Intel Xeon Gold 6448Y",
            "vendor_id": "GenuineIntel",
            "cpu_family": "6",
            "model": "143",
            "stepping": "8",
            "microcode": "0x2b000643",
            "logical_count": 64,
            "physical_count": 32,
            "max_frequency_khz": 4100000,
            "min_frequency_khz": 800000,
            "governors": ["performance"],
            "drivers": ["intel_pstate"],
            "flags": ["avx2", "avx512f"],
        },
        "memory": {"total_bytes": 64 * 1024**3},
        "gpu": {
            "available": True,
            "source": "nvidia-smi",
            "error": None,
            "gpus": [
                {
                    "index": 0,
                    "name": "NVIDIA RTX 6000 Ada Generation",
                    "uuid": "GPU-test",
                    "driver_version": "555.42.06",
                    "memory_total_mib": 49140,
                }
            ],
        },
    }
    monkeypatch.setattr(hardware, "_collect_hardware_details", lambda: details)

    fingerprint = hardware.collect_hardware_fingerprint()

    assert fingerprint["fingerprint_format"] == "compact-v1"
    assert fingerprint["tags"] == {
        "cpu": "Intel Xeon Gold 6448Y",
        "gpu": "NVIDIA RTX 6000 Ada Generation",
        "os": "Ubuntu 24.04 LTS (Linux 6.8.0-test)",
        "ram": "64.0GiB",
        "governor": "performance",
    }
    assert fingerprint["fingerprint"].startswith(
        "cpu=intel-xeon-gold-6448y;"
        "gpu=nvidia-rtx-6000-ada-generation;"
        "os=ubuntu-24.04-lts-linux-6.8.0-test;"
        "ram=64.0gib;"
        "gov=performance;"
        "h="
    )
    assert " " not in fingerprint["fingerprint"]
    assert fingerprint["fingerprint"].endswith(fingerprint["hash"])
    assert len(fingerprint["hash"]) == 12
    assert fingerprint["hardware_config_format"] == "soft-config-v1"
    assert fingerprint["hardware_config_fingerprint"].startswith(
        "cpu=intel-xeon-gold-6448y;"
        "gpu=nvidia-rtx-6000-ada-generation-48gib;"
        "os=ubuntu-24.04;"
        "ram=64gib;"
        "h="
    )
    assert fingerprint["hardware_config_fingerprint"].endswith(
        fingerprint["hardware_config_hash"]
    )
    assert len(fingerprint["hardware_config_hash"]) == 12
    assert fingerprint["title"] == (
        f"Intel-Xeon-Gold-6448Y-RTX-6000-Linux-{fingerprint['hash']}"
    )
    assert "uuid" not in fingerprint["details"]["gpu"]["gpus"][0]
    assert details["gpu"]["gpus"][0]["uuid"] == "GPU-test"


def test_hardware_fingerprint_title_shortens_compact_fingerprints() -> None:
    title = hardware.hardware_fingerprint_title(
        {
            "fingerprint": (
                "cpu=amd-epyc-9124-16-core-processor;"
                "gpu=nvidia-rtx-pro-6000-blackwell-server-edition;"
                "os=ubuntu-22.04.5-lts-linux-6.8.0-111-generic;"
                "ram=251.4gib;"
                "gov=schedutil;"
                "h=da14b1b7fe46"
            )
        }
    )

    assert title == "AMD-Epyc-9124-RTX-Pro-6000-Linux-da14b1b7fe46"


def test_hardware_hash_changes_with_relevant_detail() -> None:
    details = {
        "os": {"system": "Linux"},
        "cpu": {"model_name": "Test CPU", "max_frequency_khz": 4200000},
        "memory": {"total_bytes": 32 * 1024**3},
        "gpu": {"gpus": [{"name": "Test GPU", "driver_version": "555.42.06"}]},
    }
    changed = deepcopy(details)
    changed["cpu"]["max_frequency_khz"] = 4500000

    assert hardware._short_hash(details) != hardware._short_hash(changed)


def test_hardware_config_hash_ignores_probe_noise() -> None:
    details = {
        "os": {
            "system": "Linux",
            "release": "6.8.0-87-generic",
            "version": "#88~22.04.1-Ubuntu SMP PREEMPT_DYNAMIC",
            "machine": "x86_64",
            "os_release": {
                "id": "ubuntu",
                "name": "Ubuntu",
                "pretty_name": "Ubuntu 22.04.5 LTS",
                "version_id": "22.04",
            },
        },
        "cpu": {
            "architecture": "x86_64",
            "model_name": "AMD EPYC 9124 16-Core Processor",
            "model_names": ["AMD EPYC 9124 16-Core Processor"],
            "vendor_id": "AuthenticAMD",
            "logical_count": 32,
            "physical_count": 16,
            "max_frequency_khz": 3000000,
            "max_frequencies_khz": [3000000],
            "governors": ["schedutil"],
        },
        "memory": {"total_bytes": 269949628416},
        "gpu": {
            "available": True,
            "source": "nvidia-smi",
            "error": None,
            "gpus": [
                {
                    "index": 0,
                    "name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                    "driver_version": "580.126.09",
                    "memory_total_mib": 97887,
                }
            ],
        },
    }
    changed = deepcopy(details)
    changed["memory"]["total_bytes"] = 269949665280
    changed["os"]["release"] = "6.8.0-111-generic"
    changed["os"]["version"] = "#111~22.04.1-Ubuntu SMP PREEMPT_DYNAMIC"
    changed["cpu"]["max_frequency_khz"] = 3713151
    changed["cpu"]["max_frequencies_khz"] = [3713151]

    first = hardware.build_hardware_fingerprint(details)
    second = hardware.build_hardware_fingerprint(changed)

    assert first["hash"] != second["hash"]
    assert first["hardware_config_hash"] == second["hardware_config_hash"]
    assert hardware.hardware_config_matches(first, second)


def test_hardware_config_memory_bucket_absorbs_gib_boundary_jitter() -> None:
    details = {
        "os": {"system": "Linux", "os_release": {"id": "ubuntu", "version_id": "22.04"}},
        "cpu": {"model_name": "Test CPU", "logical_count": 8, "physical_count": 4},
        "memory": {"total_bytes": int(251.49 * 1024**3)},
        "gpu": {"available": True, "gpus": [{"name": "Test GPU", "memory_total_mib": 24576}]},
    }
    changed = deepcopy(details)
    changed["memory"]["total_bytes"] = int(251.51 * 1024**3)

    first = hardware.build_hardware_fingerprint(details)
    second = hardware.build_hardware_fingerprint(changed)

    assert first["hash"] != second["hash"]
    assert first["hardware_config_hash"] == second["hardware_config_hash"]
    assert "ram=256gib" in first["hardware_config_fingerprint"]


def test_hardware_config_hash_changes_for_config_detail() -> None:
    details = {
        "os": {"system": "Linux", "os_release": {"id": "ubuntu", "version_id": "22.04"}},
        "cpu": {"model_name": "Test CPU", "logical_count": 8, "physical_count": 4},
        "memory": {"total_bytes": 32 * 1024**3},
        "gpu": {"available": True, "gpus": [{"name": "Test GPU", "memory_total_mib": 24576}]},
    }
    changed = deepcopy(details)
    changed["cpu"]["logical_count"] = 16

    assert (
        hardware.build_hardware_fingerprint(details)["hardware_config_hash"]
        != hardware.build_hardware_fingerprint(changed)["hardware_config_hash"]
    )


def test_read_lscpu_preserves_repeated_keys(monkeypatch) -> None:
    class CompletedProcess:
        stdout = """
Architecture: aarch64
Model name: Cortex-X925
CPU max MHz: 3900.0000
Model name: Cortex-A725
CPU max MHz: 2808.0000
"""

    monkeypatch.setattr(hardware.shutil, "which", lambda command: f"/usr/bin/{command}")
    monkeypatch.setattr(hardware.subprocess, "run", lambda *args, **kwargs: CompletedProcess())

    lscpu = hardware._read_lscpu()

    assert lscpu["Model name"] == ["Cortex-X925", "Cortex-A725"]
    assert lscpu["CPU max MHz"] == ["3900.0000", "2808.0000"]


def test_collect_cpu_details_includes_heterogeneous_lscpu_models(monkeypatch) -> None:
    monkeypatch.setattr(hardware.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        hardware,
        "_read_lscpu",
        lambda: {
            "Architecture": ["aarch64"],
            "CPU(s)": ["8"],
            "Model name": ["Cortex-X925", "Cortex-A725"],
            "CPU max MHz": ["3900.0000", "2808.0000"],
            "CPU min MHz": ["702.0000", "500.0000"],
            "Flags": ["fp asimd", "fp asimd sve"],
        },
    )
    monkeypatch.setattr(hardware, "_read_cpuinfo", lambda: [])
    monkeypatch.setattr(
        hardware,
        "_read_sysfs_cpu_frequency",
        lambda: {
            "max_frequency_khz": None,
            "max_frequencies_khz": [],
            "min_frequency_khz": None,
            "min_frequencies_khz": [],
        },
    )
    monkeypatch.setattr(hardware, "_read_sysfs_values", lambda filename: [])
    monkeypatch.setattr(hardware, "_physical_cpu_count_from_sysfs", lambda: None)

    details = hardware._collect_cpu_details()

    assert details["model_name"] == "Cortex-A725 + Cortex-X925"
    assert details["model_names"] == ["Cortex-A725", "Cortex-X925"]
    assert details["max_frequency_khz"] == 3900000
    assert details["max_frequencies_khz"] == [2808000, 3900000]
    assert details["min_frequency_khz"] == 500000
    assert details["min_frequencies_khz"] == [500000, 702000]
    assert details["flags"] == ["asimd", "fp", "sve"]


def test_collect_cpu_details_prefers_sysfs_physical_count(monkeypatch) -> None:
    monkeypatch.setattr(hardware.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        hardware,
        "_read_lscpu",
        lambda: {
            "Architecture": ["aarch64"],
            "CPU(s)": ["20"],
            "Thread(s) per core": ["1", "1"],
            "Core(s) per socket": ["10", "10"],
            "Socket(s)": ["1", "1"],
            "Model name": ["Cortex-X925", "Cortex-A725"],
        },
    )
    monkeypatch.setattr(hardware, "_read_cpuinfo", lambda: [])
    monkeypatch.setattr(
        hardware,
        "_read_sysfs_cpu_frequency",
        lambda: {
            "max_frequency_khz": None,
            "max_frequencies_khz": [],
            "min_frequency_khz": None,
            "min_frequencies_khz": [],
        },
    )
    monkeypatch.setattr(hardware, "_read_sysfs_values", lambda filename: [])
    monkeypatch.setattr(hardware, "_physical_cpu_count_from_sysfs", lambda: 20)

    details = hardware._collect_cpu_details()

    assert details["physical_count"] == 20


@pytest.mark.parametrize("topology, expected", [
    pytest.param(
        {"CPU(s)": ["20"], "Thread(s) per core": ["1", "1"],
         "Core(s) per socket": ["10", "10"], "Socket(s)": ["1", "1"]},
        20, id="repeated-topology",
    ),
    pytest.param(
        {"CPU(s)": ["20"], "Thread(s) per core": ["2"],
         "Core(s) per socket": ["14"], "Socket(s)": ["1"]},
        14, id="asymmetric-smt",
    ),
    pytest.param(
        {"CPU(s)": ["16"], "Thread(s) per core": ["2"]},
        8, id="logical-thread-fallback",
    ),
])
def test_physical_cpu_count_from_lscpu(topology, expected) -> None:
    assert hardware._physical_cpu_count_from_lscpu(topology) == expected


def test_gpu_tag_summarizes_multiple_matching_gpus() -> None:
    assert (
        hardware._gpu_tag(
            {
                "available": True,
                "gpus": [
                    {"name": "NVIDIA RTX 4090"},
                    {"name": "NVIDIA RTX 4090"},
                ],
            }
        )
        == "2x NVIDIA RTX 4090"
    )


def test_collect_hardware_details_combines_component_sections(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "_collect_os_details", lambda: {"system": "Linux"})
    monkeypatch.setattr(hardware, "_collect_cpu_details", lambda: {"model_name": "CPU"})
    monkeypatch.setattr(hardware, "_collect_memory_details", lambda: {"total_bytes": 123})
    monkeypatch.setattr(hardware, "_collect_gpu_details", lambda: {"available": False})

    assert hardware._collect_hardware_details() == {
        "os": {"system": "Linux"},
        "cpu": {"model_name": "CPU"},
        "memory": {"total_bytes": 123},
        "gpu": {"available": False},
    }


def test_collect_gpu_details_reports_missing_collector(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "ovperf_collector", None)

    assert hardware._collect_gpu_details() == {
        "available": False,
        "source": "ovperf-collector",
        "error": "ovperf-collector is not installed",
        "gpus": [],
    }


def test_collect_gpu_details_maps_native_hardware_identity(monkeypatch) -> None:
    native = SimpleNamespace(SUPPORTED=True, hardware_info=lambda: {
        "gpus": [
            {"index": 0, "name": "NVIDIA RTX 6000 Ada Generation", "uuid": "private-id",
             "total_memory_bytes": 49140 * 1024**2},
            {"index": 1, "name": "NVIDIA RTX 5000 Ada Generation",
             "total_memory_bytes": 24576 * 1024**2},
        ],
        "software": {"driver": "555.42.06"},
        "capability": {"nvml": True},
    })
    monkeypatch.setitem(sys.modules, "ovperf_collector", native)

    details = hardware._collect_gpu_details()

    assert details == {
        "available": True,
        "source": "ovperf-collector",
        "error": None,
        "gpus": [
            {"index": 0, "name": "NVIDIA RTX 6000 Ada Generation",
             "driver_version": "555.42.06", "memory_total_mib": 49140},
            {"index": 1, "name": "NVIDIA RTX 5000 Ada Generation",
             "driver_version": "555.42.06", "memory_total_mib": 24576},
        ],
    }


def test_collect_gpu_details_reports_no_native_gpu_observations(monkeypatch) -> None:
    native = SimpleNamespace(SUPPORTED=True, hardware_info=lambda: {"gpus": []})
    monkeypatch.setitem(sys.modules, "ovperf_collector", native)
    monkeypatch.setattr(hardware.platform, "system", lambda: "Linux")

    details = hardware._collect_gpu_details()

    assert details["available"] is False
    assert details["error"] == "ovperf-collector found no NVIDIA GPUs"
    assert details["gpus"] == []

    # A Mac has no NVIDIA GPU to miss, in the probe and in the stored record.
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    details = hardware._collect_gpu_details()
    assert details["error"] == "ovperf-collector found no GPUs"
    assert hardware._sanitize_gpu_error(details["error"]) == details["error"]


def test_collect_gpu_details_reports_unsupported_platform(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "ovperf_collector", SimpleNamespace(SUPPORTED=False))
    assert hardware._collect_gpu_details()["error"] == "ovperf-collector does not support this platform"


def test_native_gpu_probe_errors_do_not_expose_library_paths(monkeypatch) -> None:
    def hardware_info():
        raise OSError("/home/private-user/lib/private-library.so")

    monkeypatch.setitem(sys.modules, "ovperf_collector",
                        SimpleNamespace(SUPPORTED=True, hardware_info=hardware_info))
    details = hardware._collect_gpu_details()
    assert details["error"] == "ovperf-collector hardware query failed: OSError"
    assert hardware._sanitize_gpu_error(details["error"]) == details["error"]


def test_gpu_probe_errors_are_sanitized() -> None:
    assert (
        hardware._sanitize_gpu_error(
            "Command '['/home/alice/bin/nvidia-smi', '--query-gpu=index,name,uuid']' "
            "returned non-zero exit status 6."
        )
        == "nvidia-smi exited with status 6"
    )
    assert hardware._sanitize_gpu_error("/home/alice/bin/nvidia-smi failed") == "nvidia-smi failed"


def test_read_lscpu_returns_empty_when_command_is_missing(monkeypatch) -> None:
    monkeypatch.setattr(hardware.shutil, "which", lambda command: None)

    assert hardware._read_lscpu() == {}


def test_read_cpuinfo_parses_processor_blocks(tmp_path, monkeypatch) -> None:
    cpuinfo_path = tmp_path / "cpuinfo"
    monkeypatch.setattr(hardware, "_CPUINFO_PATH", cpuinfo_path)

    assert hardware._read_cpuinfo() == []

    cpuinfo_path.write_text(
        """
processor : 0
model name : Test CPU
flags : fp asimd

processor : 1
Hardware : Test SoC
Features : fp sve
""".strip(),
        encoding="utf-8",
    )

    assert hardware._read_cpuinfo() == [
        {"processor": "0", "model name": "Test CPU", "flags": "fp asimd"},
        {"processor": "1", "Hardware": "Test SoC", "Features": "fp sve"},
    ]


def test_meminfo_total_bytes_handles_missing_valid_and_malformed_files(tmp_path, monkeypatch) -> None:
    meminfo_path = tmp_path / "meminfo"
    monkeypatch.setattr(hardware, "_MEMINFO_PATH", meminfo_path)

    assert hardware._read_meminfo_total_bytes() is None

    meminfo_path.write_text("MemTotal:       12345 kB\n", encoding="utf-8")
    assert hardware._read_meminfo_total_bytes() == 12345 * 1024

    meminfo_path.write_text("MemTotal:       unavailable\n", encoding="utf-8")
    assert hardware._read_meminfo_total_bytes() is None


def test_sysconf_memory_total_bytes_handles_valid_invalid_and_error_results(monkeypatch) -> None:
    monkeypatch.setattr(
        hardware.os,
        "sysconf",
        lambda name: {"SC_PHYS_PAGES": 3, "SC_PAGE_SIZE": 4096}[name],
    )
    assert hardware._sysconf_memory_total_bytes() == 12288

    monkeypatch.setattr(hardware.os, "sysconf", lambda name: "not-an-int")
    assert hardware._sysconf_memory_total_bytes() is None

    def raise_os_error(name):
        raise OSError(name)

    monkeypatch.setattr(hardware.os, "sysconf", raise_os_error)
    assert hardware._sysconf_memory_total_bytes() is None


def _populate_cpu_sysfs(tmp_path, monkeypatch) -> None:
    sys_cpu_path = tmp_path / "sys" / "devices" / "system" / "cpu"
    monkeypatch.setattr(hardware, "_SYS_CPU_PATH", sys_cpu_path)

    cpu0_cpufreq = sys_cpu_path / "cpu0" / "cpufreq"
    cpu1_cpufreq = sys_cpu_path / "cpu1" / "cpufreq"
    cpu0_cpufreq.mkdir(parents=True)
    cpu1_cpufreq.mkdir(parents=True)
    (cpu0_cpufreq / "cpuinfo_max_freq").write_text("4000000\n", encoding="utf-8")
    (cpu1_cpufreq / "cpuinfo_max_freq").write_text("not-an-int\n", encoding="utf-8")
    (cpu0_cpufreq / "cpuinfo_min_freq").write_text("800000\n", encoding="utf-8")
    (cpu0_cpufreq / "scaling_governor").write_text("performance\n", encoding="utf-8")
    (cpu1_cpufreq / "scaling_governor").write_text("performance\n", encoding="utf-8")

    for cpu_index in range(2):
        topology = sys_cpu_path / f"cpu{cpu_index}" / "topology"
        topology.mkdir()
        (topology / "physical_package_id").write_text("0\n", encoding="utf-8")
        (topology / "core_id").write_text(f"{cpu_index}\n", encoding="utf-8")


def test_sysfs_cpu_frequency_ignores_malformed_values(tmp_path, monkeypatch) -> None:
    _populate_cpu_sysfs(tmp_path, monkeypatch)
    assert hardware._read_sysfs_cpu_frequency() == {
        "max_frequency_khz": 4000000,
        "max_frequencies_khz": [4000000],
        "min_frequency_khz": 800000,
        "min_frequencies_khz": [800000],
    }


def test_sysfs_governors_are_deduplicated(tmp_path, monkeypatch) -> None:
    _populate_cpu_sysfs(tmp_path, monkeypatch)
    assert hardware._read_sysfs_values("scaling_governor") == ["performance"]


def test_sysfs_topology_counts_physical_cores(tmp_path, monkeypatch) -> None:
    _populate_cpu_sysfs(tmp_path, monkeypatch)
    assert hardware._physical_cpu_count_from_sysfs() == 2


def test_key_value_file_ignores_invalid_lines_and_unquotes_values(tmp_path) -> None:
    values_path = tmp_path / "os-release"
    values_path.write_text(
        'PRETTY_NAME="Ubuntu 24.04 LTS"\nIGNORED\nID=ubuntu\n',
        encoding="utf-8",
    )

    assert hardware._read_key_value_file(tmp_path / "missing", separator="=") == {}
    assert hardware._read_key_value_file(values_path, separator="=") == {
        "PRETTY_NAME": "Ubuntu 24.04 LTS",
        "ID": "ubuntu",
    }


def test_key_value_line_lists_preserve_repeated_keys() -> None:
    assert hardware._parse_key_value_line_lists(
        ["Model name: Cortex-X925", "Model name: Cortex-A725", "ignored"],
        separator=":",
    ) == {"Model name": ["Cortex-X925", "Cortex-A725"]}


def test_gpu_tag_handles_unavailable_unknown_and_mixed_models() -> None:
    assert hardware._gpu_tag({"available": False, "gpus": []}) == "unavailable"
    assert hardware._gpu_tag({"available": True, "gpus": []}) == "unknown"
    assert (
        hardware._gpu_tag(
            {
                "available": True,
                "gpus": [{"name": "GPU B"}, {"name": "GPU A"}],
            }
        )
        == "2x GPU A + GPU B"
    )


def test_os_tag_falls_back_to_system_and_release() -> None:
    assert hardware._os_tag({"system": "Linux", "release": "6.8", "os_release": {}}) == "Linux 6.8"


def test_ram_tag_handles_unknown_capacity() -> None:
    assert hardware._ram_tag(None) == "unknown"


def test_governor_tag_handles_unknown_and_mixed_values() -> None:
    assert hardware._governor_tag([]) == "unknown"
    assert hardware._governor_tag(["performance", "powersave"]) == "mixed(performance,powersave)"


def test_compact_tag_normalizes_model_names() -> None:
    assert hardware._compact_tag("NVIDIA RTX 6000 Ada Generation") == "nvidia-rtx-6000-ada-generation"
    assert hardware._compact_tag("Cortex-A725 + Cortex-X925") == "cortex-a725+cortex-x925"


def test_cpu_model_label_handles_empty_models() -> None:
    assert hardware._cpu_model_label([]) is None


def test_int_from_text_handles_missing_and_nonnumeric_values() -> None:
    assert hardware._int_from_text(None) is None
    assert hardware._int_from_text("no digits") is None


def test_mhz_to_khz_handles_missing_and_nonnumeric_values() -> None:
    assert hardware._mhz_to_khz(None) is None
    assert hardware._mhz_to_khz("no digits") is None


def test_lscpu_topology_handles_broadcast_and_mismatched_shapes() -> None:
    assert hardware._physical_cpu_count_from_lscpu_topology([], [1]) is None
    assert hardware._physical_cpu_count_from_lscpu_topology([4, 8], [1]) == 12
    assert hardware._physical_cpu_count_from_lscpu_topology([4], [1, 2]) == 12
    assert hardware._physical_cpu_count_from_lscpu_topology([4, 8], [1, 2, 3]) is None


def test_unknown_hardware_fingerprint_is_well_formed_and_marked() -> None:
    fingerprint = hardware.unknown_hardware_fingerprint()

    assert fingerprint["unknown"] is True
    assert fingerprint["title"] == "Unknown hardware"
    assert fingerprint["hardware_config_title"] == "Unknown hardware"
    # Well-formed: every field downstream code reads is present.
    for key in (
        "fingerprint",
        "hash",
        "hardware_config_fingerprint",
        "hardware_config_hash",
        "tags",
        "details",
    ):
        assert key in fingerprint
    # Deterministic so all unknown runs group under a single bucket.
    assert fingerprint["hash"] == hardware.unknown_hardware_fingerprint()["hash"]
    assert hardware.hardware_fingerprint_title(fingerprint) == "Unknown hardware"


def test_windows_active_power_plan_uses_guid_not_localized_name(monkeypatch) -> None:
    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    monkeypatch.setattr(
        hardware.subprocess,
        "run",
        lambda *_args, **_kwargs: hardware.subprocess.CompletedProcess(
            args=["powercfg", "/getactivescheme"],
            returncode=0,
            stdout=(
                "Schéma d’alimentation : "
                + hardware._WINDOWS_HIGH_PERFORMANCE_SCHEME_GUID.upper()
                + " (Performances élevées)\n"
            ),
            stderr="",
        ),
    )

    assert hardware._windows_active_power_plan() == (
        "high_performance",
        hardware._WINDOWS_HIGH_PERFORMANCE_SCHEME_GUID,
    )


def test_windows_active_power_plan_reports_other_and_fails_ambiguity(monkeypatch) -> None:
    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    outputs = iter(
        (
            "Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e (Balanced)",
            (
                "381b4222-f694-41f0-9685-ff5bb260df2e "
                + hardware._WINDOWS_HIGH_PERFORMANCE_SCHEME_GUID
            ),
        )
    )
    monkeypatch.setattr(
        hardware.subprocess,
        "run",
        lambda *_args, **_kwargs: hardware.subprocess.CompletedProcess(
            args=["powercfg", "/getactivescheme"],
            returncode=0,
            stdout=next(outputs),
            stderr="",
        ),
    )

    assert hardware._windows_active_power_plan() == (
        "other",
        "381b4222-f694-41f0-9685-ff5bb260df2e",
    )
    assert hardware._windows_active_power_plan() == (None, None)


def test_collect_cpu_details_includes_active_windows_power_plan(monkeypatch) -> None:
    monkeypatch.setattr(
        hardware,
        "_windows_active_power_plan",
        lambda: (
            "high_performance",
            hardware._WINDOWS_HIGH_PERFORMANCE_SCHEME_GUID,
        ),
    )

    details = hardware._collect_cpu_details()

    assert details["active_power_plan"] == "high_performance"
    assert (
        details["active_power_scheme_guid"]
        == hardware._WINDOWS_HIGH_PERFORMANCE_SCHEME_GUID
    )


def test_stable_hardware_config_ignores_windows_power_plan_details() -> None:
    details = {
        "os": {"system": "Windows", "machine": "AMD64"},
        "cpu": {
            "architecture": "AMD64",
            "model_name": "AMD EPYC 9124 16-Core Processor",
            "logical_count": 16,
            "physical_count": 16,
            "active_power_plan": "high_performance",
            "active_power_scheme_guid": hardware._WINDOWS_HIGH_PERFORMANCE_SCHEME_GUID,
        },
        "memory": {"total_bytes": 256 * 1024**3},
        "gpu": {"available": False, "gpus": []},
    }
    changed = deepcopy(details)
    changed["cpu"]["active_power_plan"] = "other"
    changed["cpu"]["active_power_scheme_guid"] = (
        "381b4222-f694-41f0-9685-ff5bb260df2e"
    )

    first = hardware.build_hardware_fingerprint(details)
    second = hardware.build_hardware_fingerprint(changed)

    assert first["hash"] != second["hash"]
    assert first["hardware_config_hash"] == second["hardware_config_hash"]
    assert first["hardware_config_fingerprint"] == second[
        "hardware_config_fingerprint"
    ]


def test_windows_total_memory_uses_global_memory_status_ex(monkeypatch) -> None:
    class FakeFunction:
        def __call__(self, status_pointer):
            status_pointer._obj.ullTotalPhys = 274_567_802_880
            return 1

    kernel32 = type("Kernel32", (), {})()
    kernel32.GlobalMemoryStatusEx = FakeFunction()
    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hardware, "_windows_kernel32", lambda: kernel32)

    assert hardware._windows_total_memory_bytes() == 274_567_802_880


def test_windows_physical_cpu_count_walks_processor_core_records(monkeypatch) -> None:
    records = (
        (0).to_bytes(4, "little") + (8).to_bytes(4, "little")
        + (0).to_bytes(4, "little") + (8).to_bytes(4, "little")
    )

    class FakeFunction:
        calls = 0

        def __call__(self, _relationship, buffer_pointer, length_pointer):
            self.calls += 1
            if buffer_pointer is None:
                length_pointer._obj.value = len(records)
                return 0
            hardware.ctypes.memmove(buffer_pointer, records, len(records))
            length_pointer._obj.value = len(records)
            return 1

    function = FakeFunction()
    kernel32 = type("Kernel32", (), {})()
    kernel32.GetLogicalProcessorInformationEx = function
    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hardware, "_windows_kernel32", lambda: kernel32)
    monkeypatch.setattr(hardware.ctypes, "set_last_error", lambda _value: None, raising=False)
    monkeypatch.setattr(
        hardware.ctypes,
        "get_last_error",
        lambda: hardware._WINDOWS_ERROR_INSUFFICIENT_BUFFER,
        raising=False,
    )

    assert hardware._windows_physical_cpu_count() == 2
    assert function.calls == 2


def test_windows_processor_buffer_satisfies_ctypes_pointer_contract(monkeypatch) -> None:
    ctypes = hardware.ctypes
    records = (0).to_bytes(4, "little") + (8).to_bytes(4, "little")
    received = []

    @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32))
    def query(relationship, buffer_address, length):
        assert relationship == hardware._WINDOWS_RELATION_PROCESSOR_CORE
        received.append(buffer_address)
        if buffer_address is None:
            length[0] = len(records)
            return 0
        assert length[0] == len(records)
        ctypes.memmove(buffer_address, records, len(records))
        return 1

    kernel32 = type("Kernel32", (), {"GetLogicalProcessorInformationEx": query})()
    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hardware, "_windows_kernel32", lambda: kernel32)
    monkeypatch.setattr(ctypes, "set_last_error", lambda _value: None, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: hardware._WINDOWS_ERROR_INSUFFICIENT_BUFFER, raising=False)
    assert hardware._windows_physical_cpu_count() == 1
    assert received[0] is None and isinstance(received[1], int)


@pytest.mark.parametrize("token, expected", [
    ("123abc", "123ABC"), ("١٢abc", "١٢ABC"), ("abc123def4", "ABC123DEF4"),
    ("abc١٢def4", "ABC١٢DEF4"), ("abc123!", "Abc123!"), ("123abc!", "123abc!"),
])
def test_title_token_preserves_digit_and_suffix_grammar(token, expected):
    assert hardware._title_token(token) == expected


@pytest.mark.parametrize("text, expected", [
    ("a \t+ \n b", "a+b"), ("a + + b", "a++b"), ("a\u2003+\u2003b", "a+b"),
])
def test_compact_tag_removes_only_whitespace_around_plus(text, expected):
    assert hardware._compact_tag(text) == expected


def test_hardware_text_patterns_handle_long_nonmatching_suffixes():
    token = "a" + "1" * 100_000 + "!"
    assert hardware._title_token(token) == "A" + token[1:]
    assert hardware._title_token("1" * 100_000 + "abc") == "1" * 100_000 + "ABC"
    assert hardware._compact_tag("a" + " " * 100_000 + "+ b") == "a+b"


def test_gpu_probe_exception_names_preserve_ascii_grammar():
    prefix = "ovperf-collector hardware query failed: "
    assert hardware._sanitize_gpu_error(prefix + "Error_2") == prefix + "Error_2"
    assert hardware._sanitize_gpu_error(prefix + "Error_٢") == "nvidia-smi failed"


def test_windows_memory_fallback_is_best_effort(monkeypatch) -> None:
    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    monkeypatch.setattr(
        hardware,
        "_windows_kernel32",
        lambda: (_ for _ in ()).throw(OSError("unavailable")),
    )

    assert hardware._windows_total_memory_bytes() is None


def test_windows_cpu_count_fallback_is_best_effort(monkeypatch) -> None:
    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    monkeypatch.setattr(
        hardware,
        "_windows_kernel32",
        lambda: (_ for _ in ()).throw(OSError("unavailable")),
    )

    hardware._windows_total_memory_bytes()
    assert hardware._windows_physical_cpu_count() is None


def test_windows_memory_fallback_does_not_run_on_linux(monkeypatch) -> None:
    monkeypatch.setattr(hardware.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        hardware,
        "_windows_kernel32",
        lambda: (_ for _ in ()).throw(AssertionError("must not load kernel32")),
    )

    assert hardware._windows_total_memory_bytes() is None


def test_windows_cpu_count_fallback_does_not_run_on_linux(monkeypatch) -> None:
    monkeypatch.setattr(hardware.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        hardware,
        "_windows_kernel32",
        lambda: (_ for _ in ()).throw(AssertionError("must not load kernel32")),
    )

    hardware._windows_total_memory_bytes()
    assert hardware._windows_physical_cpu_count() is None


def _apple_silicon_sysctl(values: dict[str, object]):
    def sysctl(name: str) -> bytes | None:
        value = values.get(name)
        if value is None:
            return None
        if isinstance(value, int):
            return value.to_bytes(4, "little", signed=True)
        return str(value).encode("utf-8") + b"\0"

    return sysctl


_M3_PRO = {
    "machdep.cpu.brand_string": "Apple M3 Pro",
    "hw.physicalcpu": 12,
    "hw.nperflevels": 2,
    "hw.perflevel0.name": "Performance",
    "hw.perflevel0.physicalcpu": 6,
    "hw.perflevel0.logicalcpu": 6,
    "hw.perflevel1.name": "Efficiency",
    "hw.perflevel1.physicalcpu": 6,
    "hw.perflevel1.logicalcpu": 6,
    "kern.osproductversion": "26.7.1",
}


def _as_a_mac(monkeypatch, values: dict[str, object] = _M3_PRO) -> None:
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hardware.platform, "release", lambda: "25.6.0")
    monkeypatch.setattr(hardware.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(hardware.platform, "processor", lambda: "arm")
    monkeypatch.setattr(hardware, "_darwin_sysctl", _apple_silicon_sysctl(values))
    # A Mac has no /etc/os-release; the host running this test may.
    monkeypatch.setattr(hardware, "_OS_RELEASE_PATH", hardware.Path("/nonexistent/os-release"))
    monkeypatch.setattr(hardware, "_read_lscpu", lambda: {})
    monkeypatch.setattr(hardware, "_read_cpuinfo", lambda: [])
    monkeypatch.setattr(hardware, "_read_sysfs_values", lambda filename: [])
    monkeypatch.setattr(hardware, "_read_sysfs_cpu_frequency",
                        lambda: {"max_frequencies_khz": [], "min_frequencies_khz": []})
    monkeypatch.setattr(hardware, "_physical_cpu_count_from_sysfs", lambda: None)
    monkeypatch.setattr(hardware.os, "cpu_count", lambda: 12)


def test_collect_cpu_details_reads_apple_silicon_identity_from_sysctl(monkeypatch) -> None:
    _as_a_mac(monkeypatch)

    details = hardware._collect_cpu_details()

    # A Mac has no lscpu, /proc/cpuinfo or sysfs; platform.processor() is "arm".
    assert details["model_name"] == "Apple M3 Pro"
    assert details["model_names"] == ["Apple M3 Pro"]
    assert details["architecture"] == "arm64"
    assert details["logical_count"] == 12
    assert details["physical_count"] == 12
    assert details["core_types"] == [
        {"name": "Performance", "physical_count": 6, "logical_count": 6},
        {"name": "Efficiency", "physical_count": 6, "logical_count": 6},
    ]
    assert details["vendor_id"] is None
    assert details["governors"] == []


def test_collect_cpu_details_on_a_mac_without_sysctl_values_keeps_the_generic_probe(monkeypatch) -> None:
    _as_a_mac(monkeypatch, {})

    details = hardware._collect_cpu_details()

    assert details["model_name"] == "arm"
    assert details["physical_count"] is None
    assert "core_types" not in details


def test_collect_os_details_names_the_macos_release(monkeypatch) -> None:
    _as_a_mac(monkeypatch)

    details = hardware._collect_os_details()

    assert details["os_release"] == {
        "pretty_name": "macOS 26.7.1",
        "name": "macOS",
        "version_id": "26.7.1",
        "id": "macos",
    }
    assert hardware._os_tag(details) == "macOS 26.7.1 (Darwin 25.6.0)"

    # Without the sysctl, the interpreter's own reading stands in.
    monkeypatch.setattr(hardware, "_darwin_sysctl", lambda name: None)
    monkeypatch.setattr(hardware.platform, "mac_ver", lambda: ("15.6", ("", "", ""), "arm64"))
    assert hardware._collect_os_details()["os_release"]["version_id"] == "15.6"
    monkeypatch.setattr(hardware.platform, "mac_ver", lambda: ("", ("", "", ""), ""))
    assert hardware._collect_os_details()["os_release"]["id"] is None


def test_darwin_probes_are_inert_on_other_systems(monkeypatch) -> None:
    monkeypatch.setattr(hardware.platform, "system", lambda: "Linux")

    assert hardware._darwin_sysctl("hw.physicalcpu") is None
    assert hardware._darwin_os_release() is None
    assert hardware._darwin_cpu_details() == {}


def test_darwin_sysctl_reads_through_libc(monkeypatch) -> None:
    calls = []

    class Libc:
        @staticmethod
        def sysctlbyname(name, buffer, size, new, new_size):
            calls.append(name)
            if name != b"hw.physicalcpu":
                return -1
            if buffer is None:
                size._obj.value = 4
                return 0
            hardware.ctypes.memmove(buffer, (12).to_bytes(4, "little"), 4)
            return 0

    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hardware, "_darwin_libc", lambda: Libc)

    assert hardware._darwin_sysctl_count("hw.physicalcpu") == 12
    assert hardware._darwin_sysctl_count("hw.absent") is None
    assert hardware._darwin_sysctl_text("hw.absent") is None
    assert calls[0] == b"hw.physicalcpu"

    def broken():
        raise OSError("no libc")

    monkeypatch.setattr(hardware, "_darwin_libc", broken)
    assert hardware._darwin_sysctl("hw.physicalcpu") is None


def test_hardware_identity_of_a_mac(monkeypatch) -> None:
    details = {
        "os": {
            "system": "Darwin",
            "release": "25.6.0",
            "machine": "arm64",
            "os_release": {"pretty_name": "macOS 26.7.1", "name": "macOS", "version_id": "26.7.1", "id": "macos"},
        },
        "cpu": {"architecture": "arm64", "model_name": "Apple M3 Pro", "model_names": ["Apple M3 Pro"],
                "logical_count": 12, "physical_count": 12, "governors": []},
        "memory": {"total_bytes": 36 * 1024**3},
        "gpu": {"available": True, "gpus": [{"index": 0, "name": "Apple M3 Pro", "memory_total_mib": None}]},
    }

    fingerprint = hardware.build_hardware_fingerprint(details)

    # macOS reports the installed memory exactly, and a point update is not a
    # new release: 36 GiB is not bucketed to 40, and 26.7.1 groups with 26.8.
    assert fingerprint["hardware_config_fingerprint"].startswith("cpu=apple-m3-pro;gpu=apple-m3-pro;os=macos-26;ram=36gib;")
    assert fingerprint["tags"]["os"] == "macOS 26.7.1 (Darwin 25.6.0)"
    # Before macOS 11 the second number was the release.
    assert [hardware._config_os_version_id({"id": "macos", "version_id": version}, "Darwin")
            for version in ("10.14.6", "10.15.7", "11.7.10", "26.7.1")] == ["10.14", "10.15", "11", "26"]
    # Only on a Mac: another system keeps the version its os-release states.
    assert hardware._config_os_version_id({"id": "macos", "version_id": "14.6.1"}, "Linux") == "14.6.1"
    # The chip names its CPU and GPU alike; the title says it once.
    assert fingerprint["title"] == f"Apple-M3-Pro-macOS-{fingerprint['hash']}"
    assert fingerprint["hardware_config_title"] == f"Apple-M3-Pro-macOS-{fingerprint['hardware_config_hash']}"

    updated = deepcopy(details)
    updated["os"]["os_release"].update(pretty_name="macOS 26.8", version_id="26.8")
    updated["os"]["release"] = "25.7.0"
    later = hardware.build_hardware_fingerprint(updated)
    assert later["hash"] != fingerprint["hash"]
    assert later["hardware_config_hash"] == fingerprint["hardware_config_hash"]

    upgraded = deepcopy(details)
    upgraded["os"]["os_release"].update(pretty_name="macOS 27.0", version_id="27.0")
    assert hardware.build_hardware_fingerprint(upgraded)["hardware_config_hash"] != fingerprint["hardware_config_hash"]

    smaller = deepcopy(details)
    smaller["memory"]["total_bytes"] = 18 * 1024**3
    assert "ram=18gib" in hardware.build_hardware_fingerprint(smaller)["hardware_config_fingerprint"]


@pytest.mark.skipif(sys.platform != "darwin", reason="reads the sysctl values of a real Mac")
def test_hardware_fingerprint_on_this_mac() -> None:
    fingerprint = hardware.collect_hardware_fingerprint()
    details = fingerprint["details"]

    assert details["os"]["os_release"]["id"] == "macos"
    assert details["os"]["os_release"]["version_id"].split(".")[0].isdigit()
    assert details["cpu"]["model_name"] not in (None, "arm", "i386")
    assert details["cpu"]["physical_count"] >= 1
    assert details["cpu"]["logical_count"] >= details["cpu"]["physical_count"]
    for core_type in details["cpu"].get("core_types", []):
        assert core_type["name"] and core_type["physical_count"] >= 1
    assert details["memory"]["total_bytes"] > 0
    assert "os=macos-" in fingerprint["hardware_config_fingerprint"]



def test_lscpu_runs_in_the_c_locale(monkeypatch):
    seen = {}

    def run(command, **kwargs):
        seen["env"] = kwargs.get("env")
        return SimpleNamespace(stdout="Model name: Example CPU\n")

    monkeypatch.setattr(hardware.shutil, "which", lambda name: "/usr/bin/lscpu")
    monkeypatch.setattr(hardware.subprocess, "run", run)
    monkeypatch.setenv("LANG", "de_DE.UTF-8")

    assert hardware._read_lscpu() == {"Model name": ["Example CPU"]}
    assert seen["env"]["LC_ALL"] == "C"
