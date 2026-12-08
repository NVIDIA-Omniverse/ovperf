/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * One catalog for initialization, discovery, slot registration and source
 * dependencies. Logical keys omit physical device/PID/core dimensions.
 * X(id, name, unit, kind, required sources, enabled by default, default Hz)
 */
#ifndef OVPC_METRICS_LIST_H
#define OVPC_METRICS_LIST_H
#define OVPC_BUILTIN_METRICS(X) \
    X(CPU_PROCESS_UTIL, "cpu.process.utilization_ratio", "ratio", GAUGE, PROC_STAT, true, 10.0) \
    X(CPU_USER, "cpu.process.user_s", "s", COUNTER, PROC_STAT, true, 10.0) \
    X(CPU_SYSTEM, "cpu.process.system_s", "s", COUNTER, PROC_STAT, true, 10.0) \
    X(CPU_CHILDREN_USER, "cpu.children.user_s", "s", COUNTER, PROC_STAT, false, 10.0) \
    X(CPU_CHILDREN_SYSTEM, "cpu.children.system_s", "s", COUNTER, PROC_STAT, false, 10.0) \
    X(CPU_SYSTEM_UTIL, "cpu.system.utilization_ratio", "ratio", GAUGE, SYS_STAT, true, 10.0) \
    X(CPU_CGROUP_UTIL, "cpu.cgroup.utilization_ratio", "ratio", GAUGE, CG_STAT, true, 10.0) \
    X(CPU_NODE_UTIL, "cpu.node.utilization_ratio", "ratio", GAUGE, NODE_STAT, false, 10.0) \
    X(FREQ_MIN, "cpu.frequency_mhz.min", "MHz", GAUGE, FREQ, true, 1.0) \
    X(FREQ_MEAN, "cpu.frequency_mhz.mean", "MHz", GAUGE, FREQ, true, 1.0) \
    X(FREQ_MAX, "cpu.frequency_mhz.max", "MHz", GAUGE, FREQ, true, 1.0) \
    X(FREQ_PER_CORE, "cpu.frequency_mhz.per_core", "MHz", GAUGE, FREQ, false, 1.0) \
    X(RSS, "process.memory.rss_bytes", "B", GAUGE, STATM, true, 10.0) \
    X(RSS_ANON, "process.memory.rss_anon_bytes", "B", GAUGE, STATUS, false, 1.0) \
    X(RSS_FILE, "process.memory.rss_file_bytes", "B", GAUGE, STATUS, false, 1.0) \
    X(RSS_SHMEM, "process.memory.rss_shmem_bytes", "B", GAUGE, STATUS, false, 1.0) \
    X(PEAK_RSS, "process.memory.peak_rss_bytes", "B", COUNTER, STATUS, true, 1.0) \
    X(IO_READ, "process.io.read_bytes", "B", COUNTER, IO, true, 10.0) \
    X(IO_WRITE, "process.io.write_bytes", "B", COUNTER, IO, true, 10.0) \
    X(IO_RCHAR, "process.io.rchar_bytes", "B", COUNTER, IO, false, 10.0) \
    X(IO_WCHAR, "process.io.wchar_bytes", "B", COUNTER, IO, false, 10.0) \
    X(TREE_RSS, "process.tree.rss_bytes", "B", GAUGE, TREE, false, 10.0) \
    X(TREE_COUNT, "process.tree.process_count", "count", GAUGE, TREE, false, 10.0) \
    X(THREADS, "process.threads_count", "count", GAUGE, STATUS, true, 1.0) \
    X(SYSTEM_MEMORY, "system.memory.available_bytes", "B", GAUGE, MEMINFO, false, 1.0) \
    X(GPU_UTIL, "gpu.utilization_ratio", "ratio", GAUGE, GPU_UTIL, true, 10.0) \
    X(GPU_MEM_UTIL, "gpu.memory_utilization_ratio", "ratio", GAUGE, GPU_UTIL, true, 10.0) \
    X(GPU_NVML_UTIL, "gpu.nvml_utilization_ratio", "ratio", GAUGE, GPU_RATES, false, 10.0) \
    X(GPU_NVML_MEM_UTIL, "gpu.nvml_memory_utilization_ratio", "ratio", GAUGE, GPU_RATES, false, 10.0) \
    X(GPU_MEMORY_USED, "gpu.memory.used_bytes", "B", GAUGE, GPU_MEMORY, true, 10.0) \
    X(GPU_MEMORY_RESERVED, "gpu.memory.reserved_bytes", "B", GAUGE, GPU_MEMORY, true, 10.0) \
    X(GPU_MIG_MEMORY_USED, "gpu.mig.memory.used_bytes", "B", GAUGE, GPU_MIG_MEMORY, false, 10.0) \
    X(GPU_MEMORY_ATTRIBUTED, "gpu.memory.attributed_bytes", "B", GAUGE, GPU_PROCS, false, 10.0) \
    X(GPU_MEMORY_RESIDUAL, "gpu.memory.residual_bytes", "B", GAUGE, GPU_RESIDUAL, false, 10.0) \
    X(GPU_PROCESS_COMPLETE, "gpu.process.complete_code", "code", GAUGE, GPU_PROCS, false, 10.0) \
    X(GPU_PROCESS_COMPUTE_STATUS, "gpu.process.compute_status_code", "code", GAUGE, GPU_PROCS, false, 10.0) \
    X(GPU_PROCESS_GRAPHICS_STATUS, "gpu.process.graphics_status_code", "code", GAUGE, GPU_PROCS, false, 10.0) \
    X(GPU_PROCESS_COUNT, "gpu.process.observed_count", "count", GAUGE, GPU_PROCS, false, 10.0) \
    X(GPU_PROCESS_MEMORY, "gpu.process.memory_bytes", "B", GAUGE, GPU_PROCS, true, 10.0) \
    X(GPU_CLOCK, "gpu.clock_sm_mhz", "MHz", GAUGE, GPU_CLOCK, true, 10.0) \
    X(GPU_SM_OCCUPANCY, "gpu.sm_occupancy_ratio", "ratio", GAUGE, GPU_GPM, false, 10.0) \
    X(GPU_GRAPHICS_UTIL, "gpu.graphics_util_ratio", "ratio", GAUGE, GPU_GPM, false, 10.0) \
    X(GPU_DRAM_BW, "gpu.dram_bw_util_ratio", "ratio", GAUGE, GPU_GPM, false, 10.0) \
    X(GPU_REASONS, "gpu.clock_events.reasons_mask", "bitmask", GAUGE, GPU_TELEMETRY, true, 2.0) \
    X(GPU_SW_POWER_CAP, "gpu.clock_events.sw_power_cap_s", "s", COUNTER, GPU_TELEMETRY, true, 2.0) \
    X(GPU_SYNC_BOOST, "gpu.clock_events.sync_boost_s", "s", COUNTER, GPU_TELEMETRY, true, 2.0) \
    X(GPU_SW_THERMAL, "gpu.clock_events.sw_thermal_s", "s", COUNTER, GPU_TELEMETRY, true, 2.0) \
    X(GPU_HW_THERMAL, "gpu.clock_events.hw_thermal_s", "s", COUNTER, GPU_TELEMETRY, false, 1.0) \
    X(GPU_HW_POWER_BRAKE, "gpu.clock_events.hw_power_brake_s", "s", COUNTER, GPU_TELEMETRY, false, 1.0) \
    X(GPU_TEMPERATURE, "gpu.temperature_c", "degC", GAUGE, GPU_TELEMETRY, true, 2.0) \
    X(GPU_MEMORY_TEMPERATURE, "gpu.memory.temperature_c", "degC", GAUGE, GPU_TELEMETRY, true, 2.0)
#endif
