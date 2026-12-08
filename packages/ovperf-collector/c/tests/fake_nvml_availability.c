/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Process attribution and discovery failures without a physical GPU.
 */
#define nvmlInit_v2 fixture_original_init
#define nvmlDeviceGetCount_v2 fixture_original_count
#define nvmlDeviceGetHandleByIndex_v2 fixture_original_handle
#include "fake_nvml.c"
#undef nvmlInit_v2
#undef nvmlDeviceGetCount_v2
#undef nvmlDeviceGetHandleByIndex_v2
#include <string.h>
#include <unistd.h>

static atomic_int process_case;
static atomic_uint process_calls;
static const char* cases[] = {"zero", "empty", "partial", "failed", "sentinel",
    "many65", "many257", "growing", "partial_present", "mixed_sentinel"};

void fixture_set_process_case(const char* name)
{
    for (unsigned int i = 0; i < sizeof cases / sizeof cases[0]; ++i)
        if (!strcmp(name, cases[i])) { atomic_store(&process_case, (int)i); return; }
    abort();
}
unsigned int fixture_process_calls(void) { return atomic_load(&process_calls); }
static bool discovery(const char* name)
{
    const char* mode = getenv("OVPC_FAKE_DISCOVERY");
    return mode && !strcmp(mode, name);
}
nvmlReturn_t nvmlInit_v2(void)
{
    if (discovery("slow_init"))
    {
        /* A slow driver, so source setup takes a measurable time. */
        const struct timespec pause = {.tv_nsec = 300000000};
        nanosleep(&pause, NULL);
    }
    return discovery("init_failed") ? NVML_ERROR_UNKNOWN : NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int* count)
{
    if (discovery("failed")) return NVML_ERROR_UNKNOWN;
    *count = discovery("empty") ? 0 : discovery("partial") ? 2 : 1;
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int index, nvmlDevice_t* handle)
{
    if (discovery("handle_failed") || (discovery("partial") && index == 1)) return NVML_ERROR_NO_PERMISSION;
    *handle = (void*)(uintptr_t)(index + 1);
    return NVML_SUCCESS;
}

typedef nvmlProcessInfo_v2_t process_info;
static int processes(unsigned int* count, process_info* values, bool graphics)
{
    atomic_fetch_add(&process_calls, 1);
    const int mode = atomic_load(&process_case);
    if (mode == 3 || (mode == 2 && !graphics) || (mode == 8 && graphics)) return NVML_ERROR_UNKNOWN;
    if (mode == 1 || mode == 2) { *count = 0; return NVML_SUCCESS; }
    const unsigned int required = mode == 5 ? 65 : mode == 6 ? 257 : 1;
    if (*count < required || mode == 7)
    {
        *count = mode == 7 ? *count + 1 : required;
        return NVML_ERROR_INSUFFICIENT_SIZE;
    }
    *count = required;
    for (unsigned int i = 0; i < required; ++i)
        values[i] = (process_info){i == required - 1 ? (unsigned int)getpid() : 1000000u + i,
            mode == 4 || (mode == 9 && !graphics) ? UINT64_MAX : mode == 0 ? 0 : 4096, 0, 0};
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetComputeRunningProcesses_v3(nvmlDevice_t handle, unsigned int* count, process_info* values)
{
    (void)handle;
    return processes(count, values, false);
}
nvmlReturn_t nvmlDeviceGetGraphicsRunningProcesses_v3(nvmlDevice_t handle, unsigned int* count, process_info* values)
{
    (void)handle;
    return processes(count, values, true);
}
