/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * One MIG-enabled GPU as an unprivileged caller sees it: two of four MIG
 * device slots populated, no memory or utilization answer for the physical
 * GPU, memory but no utilization for each instance.
 */
#include <stdint.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include "fake_nvml_api.h"

#define PHYSICAL ((nvmlDevice_t)(uintptr_t)1)
#define INSTANCE(k) ((nvmlDevice_t)(uintptr_t)(0x100 + (k)))
static atomic_uint physical_memory_calls;

unsigned int ovpc_test_physical_memory_calls(void)
{
    return atomic_load(&physical_memory_calls);
}

static int instance_of(nvmlDevice_t handle)
{
    const uintptr_t value = (uintptr_t)handle;
    return value >= 0x100 && value < 0x104 ? (int)(value - 0x100) : -1;
}

nvmlReturn_t nvmlInit_v2(void) { return NVML_SUCCESS; }
nvmlReturn_t nvmlShutdown(void) { return NVML_SUCCESS; }
const char* nvmlErrorString(nvmlReturn_t result) { (void)result; return "fixture"; }
nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int* count) { *count = 1; return NVML_SUCCESS; }
nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int index, nvmlDevice_t* handle)
{
    if (index) return NVML_ERROR_INVALID_ARGUMENT;
    *handle = PHYSICAL;
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t handle, char* value, unsigned int size)
{
    const int k = instance_of(handle);
    if (k >= 0) snprintf(value, size, "MIG-fixture-%d", k);
    else snprintf(value, size, "GPU-fixture-0");
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetName(nvmlDevice_t handle, char* value, unsigned int size)
{
    (void)handle;
    snprintf(value, size, "MIG fixture");
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetMemoryInfo_v2(nvmlDevice_t handle, nvmlMemory_v2_t* value)
{
    const int k = instance_of(handle);
    if (k < 0)
    {
        atomic_fetch_add(&physical_memory_calls, 1);
        return NVML_ERROR_NO_PERMISSION;
    }
    value->total = 50ULL << 30;
    value->used = (unsigned long long)(k + 1) * 1000000ULL;
    value->reserved = 0;
    value->free = value->total - value->used;
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetUtilizationRates(nvmlDevice_t handle, nvmlUtilization_t* value)
{
    (void)handle;
    (void)value;
    return NVML_ERROR_NOT_SUPPORTED;
}
nvmlReturn_t nvmlDeviceGetMigMode(nvmlDevice_t handle, unsigned int* current, unsigned int* pending)
{
    if (handle != PHYSICAL) return NVML_ERROR_NOT_SUPPORTED;
    *current = *pending = 1;
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetMaxMigDeviceCount(nvmlDevice_t handle, unsigned int* count)
{
    if (handle != PHYSICAL) return NVML_ERROR_NOT_SUPPORTED;
    *count = 4;
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetMigDeviceHandleByIndex(nvmlDevice_t handle, unsigned int index, nvmlDevice_t* out)
{
    if (handle != PHYSICAL || index >= 4) return NVML_ERROR_INVALID_ARGUMENT;
    if (index == 1 || index == 3) return NVML_ERROR_NOT_FOUND;
    *out = INSTANCE(index);
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetGpuInstanceId(nvmlDevice_t handle, unsigned int* id)
{
    const int k = instance_of(handle);
    if (k < 0) return NVML_ERROR_NOT_SUPPORTED;
    *id = (unsigned int)k + 1;
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetComputeInstanceId(nvmlDevice_t handle, unsigned int* id)
{
    if (instance_of(handle) < 0) return NVML_ERROR_NOT_SUPPORTED;
    *id = 0;
    return NVML_SUCCESS;
}
