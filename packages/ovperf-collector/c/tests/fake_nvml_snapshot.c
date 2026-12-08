/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Extend the existing deterministic fixture with a changing process roster.
 */
#define nvmlDeviceGetComputeRunningProcesses_v3 fixture_original_compute
#define nvmlDeviceGetGraphicsRunningProcesses_v3 fixture_original_graphics
#include "fake_nvml_telemetry.c"
#undef nvmlDeviceGetComputeRunningProcesses_v3
#undef nvmlDeviceGetGraphicsRunningProcesses_v3

static atomic_uint current_process = 123;
static atomic_bool process_failure;
void fixture_set_process_pid(unsigned int pid) { atomic_store(&current_process, pid); }
void fixture_set_process_failure(int fail) { atomic_store(&process_failure, fail != 0); }

nvmlReturn_t nvmlDeviceGetComputeRunningProcesses_v3(nvmlDevice_t handle, unsigned int* count, process_info* values)
{
    (void)handle;
    atomic_fetch_add(&process_queries, 1);
    if (atomic_load(&process_failure)) return NVML_ERROR_UNKNOWN;
    const unsigned int pid = atomic_load(&current_process);
    if (!pid) { *count = 0; return NVML_SUCCESS; }
    if (!*count) return NVML_ERROR_INSUFFICIENT_SIZE;
    *count = 1;
    values[0] = (process_info){pid, 250, 0, 0};
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetGraphicsRunningProcesses_v3(nvmlDevice_t handle, unsigned int* count, process_info* values)
{
    return nvmlDeviceGetComputeRunningProcesses_v3(handle, count, values);
}
