/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Deterministic NVML fixture: eight physical devices, one inaccessible handle,
 * and independently working memory despite unsupported duty-cycle telemetry.
 */
#include <stdint.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "fake_nvml_api.h"

static atomic_uint util_calls;
static unsigned int device_util_calls[8];
static atomic_bool hold_memory;
static atomic_bool memory_waiting;
static atomic_bool release_memory;
static atomic_uint memory_ticks;
static atomic_bool fail_gpm_samples;

void fixture_fail_gpm_samples(void) { atomic_store(&fail_gpm_samples, true); }

void fixture_hold_next_memory(void)
{
    atomic_store(&release_memory, false);
    atomic_store(&memory_waiting, false);
    atomic_store(&hold_memory, true);
}
int fixture_memory_waiting(void) { return atomic_load(&memory_waiting); }
void fixture_release_memory(void) { atomic_store(&release_memory, true); }
unsigned int fixture_memory_ticks(void) { return atomic_load(&memory_ticks); }
nvmlReturn_t nvmlInit_v2(void) { return NVML_SUCCESS; }
nvmlReturn_t nvmlShutdown(void) { return NVML_SUCCESS; }
nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int* count) { *count = 8; return NVML_SUCCESS; }
nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int index, nvmlDevice_t* handle)
{
    if (index == 2) return NVML_ERROR_NO_PERMISSION;
    *handle = (void*)(uintptr_t)(index + 1);
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t handle, char* value, unsigned int size)
{
    snprintf(value, size, "GPU-physical-%u", (unsigned int)(uintptr_t)handle - 1);
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetName(nvmlDevice_t handle, char* value, unsigned int size)
{
    (void)handle;
    snprintf(value, size, "NVML fixture");
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetMemoryInfo_v2(nvmlDevice_t handle, nvmlMemory_v2_t* value)
{
    if ((uintptr_t)handle == 1) atomic_fetch_add(&memory_ticks, 1);
    if (atomic_exchange(&hold_memory, false))
    {
        atomic_store(&memory_waiting, true);
        const struct timespec pause = {.tv_nsec = 1000000};
        while (!atomic_load(&release_memory)) nanosleep(&pause, NULL);
    }
    nvmlMemory_v2_t* memory = value;
    memory->total = 100000;
    memory->reserved = 100;
    memory->used = 1000 * (unsigned int)(uintptr_t)handle;
    memory->free = memory->total - memory->reserved - memory->used;
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetUtilizationRates(nvmlDevice_t handle, nvmlUtilization_t* value)
{
    const unsigned int index = (unsigned int)(uintptr_t)handle - 1;
    ++util_calls;
    if (getenv("OVPC_FAKE_UTIL_TRANSIENT"))
    {
        if (device_util_calls[index]++ == 0) return NVML_ERROR_UNKNOWN;
        value->gpu = 40;
        value->memory = 25;
        return NVML_SUCCESS;
    }
    return NVML_ERROR_NOT_SUPPORTED;
}
unsigned int fixture_util_calls(void) { return util_calls; }

/* Opt-in interval data for mixed-rate GPM tests. Existing capability/validity
 * tests retain their constant values and one-byte opaque sample buffers. */
typedef struct { double time; uintptr_t device; } timestamp_sample;
static atomic_uint gpm_sample_queries;
static atomic_uint gpm_allocation_attempts;
static atomic_uint gpm_allocation_count;
static atomic_uint gpm_free_count;
static atomic_uint gpm_live_samples;
static atomic_uint gpm_peak_samples;
static atomic_uint gpm_spacing_errors;
static atomic_uint gpm_pair_errors;
static atomic_uint gpm_duplicate_ids;
/* Only the collector's sampler writes these; read spacing is checked there. */
static double gpm_last_sample_time[8];

unsigned int fixture_gpm_sample_queries(void) { return atomic_load(&gpm_sample_queries); }
unsigned int fixture_gpm_allocation_count(void) { return atomic_load(&gpm_allocation_count); }
unsigned int fixture_gpm_free_count(void) { return atomic_load(&gpm_free_count); }
unsigned int fixture_gpm_live_samples(void) { return atomic_load(&gpm_live_samples); }
unsigned int fixture_gpm_peak_samples(void) { return atomic_load(&gpm_peak_samples); }
unsigned int fixture_gpm_spacing_errors(void) { return atomic_load(&gpm_spacing_errors); }
unsigned int fixture_gpm_pair_errors(void) { return atomic_load(&gpm_pair_errors); }
unsigned int fixture_gpm_duplicate_ids(void) { return atomic_load(&gpm_duplicate_ids); }

static bool timestamp_samples(void) { return getenv("OVPC_FAKE_GPM_TIMESTAMPS") != NULL; }

nvmlReturn_t nvmlGpmQueryDeviceSupport(nvmlDevice_t handle, nvmlGpmSupport_t* value)
{
    (void)handle;
    value->isSupportedDevice = timestamp_samples() || getenv("OVPC_FAKE_GPM_FAILED_METRIC") != NULL;
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlGpmSampleAlloc(nvmlGpmSample_t* sample)
{
    if (!timestamp_samples()) { *sample = malloc(1); return *sample ? NVML_SUCCESS : NVML_ERROR_UNINITIALIZED; }
    const unsigned int attempt = atomic_fetch_add(&gpm_allocation_attempts, 1) + 1;
    const char* fail = getenv("OVPC_FAKE_GPM_ALLOC_FAIL_AT");
    *sample = NULL;
    if (fail && attempt == strtoul(fail, NULL, 10)) return NVML_ERROR_MEMORY;
    *sample = calloc(1, sizeof(timestamp_sample));
    if (!*sample) return NVML_ERROR_MEMORY;
    atomic_fetch_add(&gpm_allocation_count, 1);
    const unsigned int live = atomic_fetch_add(&gpm_live_samples, 1) + 1;
    if (live > atomic_load(&gpm_peak_samples)) atomic_store(&gpm_peak_samples, live);
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlGpmSampleFree(nvmlGpmSample_t sample)
{
    if (sample && timestamp_samples())
    {
        atomic_fetch_add(&gpm_free_count, 1);
        atomic_fetch_sub(&gpm_live_samples, 1);
    }
    free(sample);
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlGpmSampleGet(nvmlDevice_t handle, nvmlGpmSample_t sample)
{
    if (!timestamp_samples()) return atomic_load(&fail_gpm_samples) ? NVML_ERROR_NOT_SUPPORTED : NVML_SUCCESS;
    atomic_fetch_add(&gpm_sample_queries, 1);
    if (atomic_load(&fail_gpm_samples)) return NVML_ERROR_NOT_SUPPORTED;
    const uintptr_t device = (uintptr_t)handle;
    if (!sample || device < 1 || device > 8) return NVML_ERROR_INVALID_ARGUMENT;
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    const double now = (double)time.tv_sec + (double)time.tv_nsec / 1e9;
    double* last = &gpm_last_sample_time[device - 1];
    if (*last > 0.0 && now - *last < 0.110) atomic_fetch_add(&gpm_spacing_errors, 1);
    *last = now;
    *(timestamp_sample*)sample = (timestamp_sample){now, device};
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlGpmMetricsGet(nvmlGpmMetricsGet_t* values)
{
    const char* failed_text = getenv("OVPC_FAKE_GPM_FAILED_METRIC");
    const unsigned int failed = failed_text ? (unsigned int)strtoul(failed_text, NULL, 10) : 0;
    double interval = 0.0;
    if (timestamp_samples())
    {
        const timestamp_sample* first = (const timestamp_sample*)values->sample1;
        const timestamp_sample* second = (const timestamp_sample*)values->sample2;
        if (!first || !second || first == second || !first->device || first->device != second->device ||
            (interval = second->time - first->time) <= 0.100)
        {
            atomic_fetch_add(&gpm_pair_errors, 1);
            return NVML_ERROR_INVALID_ARGUMENT;
        }
        for (unsigned int i = 0; i < values->numMetrics; ++i)
            for (unsigned int j = 0; j < i; ++j)
                if (values->metrics[i].metricId == values->metrics[j].metricId)
                    atomic_fetch_add(&gpm_duplicate_ids, 1);
    }
    for (unsigned int i = 0; i < values->numMetrics; ++i)
    {
        nvmlGpmMetric_t* m = &values->metrics[i];
        m->nvmlReturn = m->metricId == failed ? NVML_ERROR_NOT_SUPPORTED : NVML_SUCCESS;
        if (timestamp_samples())
        {
            /* The collector scales percentages by 1/100, exposing the exact
             * interval of its chosen pair in each exported logical series. */
            m->value = interval * 100.0;
            continue;
        }
        switch (m->metricId)
        {
        case NVML_GPM_METRIC_SM_UTIL: m->value = 20.0; break;
        case NVML_GPM_METRIC_SM_OCCUPANCY: m->value = 30.0; break;
        case NVML_GPM_METRIC_GRAPHICS_UTIL: m->value = 40.0; break;
        case NVML_GPM_METRIC_DRAM_BW_UTIL: m->value = 25.0; break;
        }
    }
    return NVML_SUCCESS;
}
