/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 *
 * GPU counters via NVML, opened with dlopen().
 *
 * Nothing here is linked. A host with no driver resolves no symbols, reports
 * the reason once, and the rest of the library runs unchanged -- which is what
 * lets one binary ship to a GPU host and a CPU-only host.
 *
 * Two utilisation sources, in preference order:
 *
 *   GPM    nvmlGpmMetricsGet. SM-level, needs Hopper or newer.
 *   rates  nvmlDeviceGetUtilizationRates. Coarse; some NVML devices do not
 *          support it even when memory queries and GPM work.
 *
 * The fallback is not optional. Probed on an L40 (Ada, cc 8.9, driver
 * 550.127.05): nvmlGpmQueryDeviceSupport returns NVML_SUCCESS with
 * isSupportedDevice = 0, so a GPM-only collector reports no GPU utilisation at
 * all on that machine and does it without an error to notice.
 *
 * Devices are keyed by PCI bus id, never by NVML index: nvidia-smi(1) states
 * enumeration order is not guaranteed stable across reboots.
 */

#include "ovpc_internal.h"

#include <ctype.h>
#ifndef _WIN32
#include <dlfcn.h>
#include <strings.h>
#define ovpc_library_symbol dlsym
#define ovpc_library_close dlclose
#define ovpc_library_error dlerror
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>


/* Official NVML declarations are a pinned build-only dependency. The header
 * and driver library are not redistributed. See LICENSE-NVML.txt. */
#define NVML_STATIC_IMPORT
#include <nvml.h>
/*
 * The following notice applies to the NVML header used during compilation;
 * this collector implementation remains licensed under Apache-2.0.
 *
 * Copyright 1993-2025 NVIDIA Corporation.  All rights reserved.
 *
 * NOTICE TO USER:
 *
 * This source code is subject to NVIDIA ownership rights under U.S. and
 * international Copyright laws.  Users and possessors of this source code
 * are hereby granted a nonexclusive, royalty-free license to use this code
 * in individual and commercial software.
 *
 * NVIDIA MAKES NO REPRESENTATION ABOUT THE SUITABILITY OF THIS SOURCE
 * CODE FOR ANY PURPOSE.  IT IS PROVIDED "AS IS" WITHOUT EXPRESS OR
 * IMPLIED WARRANTY OF ANY KIND.  NVIDIA DISCLAIMS ALL WARRANTIES WITH
 * REGARD TO THIS SOURCE CODE, INCLUDING ALL IMPLIED WARRANTIES OF
 * MERCHANTABILITY, NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE.
 * IN NO EVENT SHALL NVIDIA BE LIABLE FOR ANY SPECIAL, INDIRECT, INCIDENTAL,
 * OR CONSEQUENTIAL DAMAGES, OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS
 * OF USE, DATA OR PROFITS,  WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE
 * OR OTHER TORTIOUS ACTION,  ARISING OUT OF OR IN CONNECTION WITH THE USE
 * OR PERFORMANCE OF THIS SOURCE CODE.
 *
 * U.S. Government End Users.   This source code is a "commercial item" as
 * that term is defined at  48 C.F.R. 2.101 (OCT 1995), consisting  of
 * "commercial computer  software"  and "commercial computer software
 * documentation" as such terms are  used in 48 C.F.R. 12.212 (SEPT 1995)
 * and is provided to the U.S. Government only as a commercial end item.
 * Consistent with 48 C.F.R.12.212 and 48 C.F.R. 227.7202-1 through
 * 227.7202-4 (JUNE 1995), all U.S. Government End Users acquire the
 * source code with only those rights set forth herein.
 *
 * Any use of this source code in individual and commercial software must
 * include, in the user documentation and internal comments to the code,
 * the above Disclaimer and U.S. Government End Users Notice.
 */

/* Bound driver-requested allocation and retry work even if the roster grows
 * during every query. Reuse the buffer across devices and acquisitions. */
#define MAX_PROCESS_QUERY 65536u

/* Clock-event fields are cumulative nanoseconds; export seconds. */
const ovpc_gpu_telemetry_field ovpc_gpu_telemetry_fields[OVPC_GPU_TELEMETRY_FIELDS] = {
    {NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_POWER_CAP, OVPC_M_GPU_SW_POWER_CAP},
    {NVML_FI_DEV_CLOCKS_EVENT_REASON_SYNC_BOOST, OVPC_M_GPU_SYNC_BOOST},
    {NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN, OVPC_M_GPU_SW_THERMAL},
    {NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_THERM_SLOWDOWN, OVPC_M_GPU_HW_THERMAL},
    {NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN, OVPC_M_GPU_HW_POWER_BRAKE},
    {NVML_FI_DEV_MEMORY_TEMP, OVPC_M_GPU_MEMORY_TEMPERATURE},
};

/* nvml.h requires more than 100 ms between the two samples of a GPM pair. */
#define GPM_MIN_INTERVAL_S 0.11

/* GPM outputs with equal requested rates share an integration baseline.
 * Baseline handles alias a small pool; handles themselves are owned once. */
#define GPM_RATE_GROUPS 5
#define GPM_SNAPSHOT_COUNT (GPM_RATE_GROUPS + 1)
#define METRIC_BIT(id) (UINT64_C(1) << (id))
_Static_assert(OVPC_BUILTIN_COUNT <= 64, "GPM pending mask needs more bits");
static const ovpc_builtin_id gpm_logical_ids[GPM_RATE_GROUPS] = {
    OVPC_M_GPU_UTIL, OVPC_M_GPU_MEM_UTIL, OVPC_M_GPU_SM_OCCUPANCY,
    OVPC_M_GPU_GRAPHICS_UTIL, OVPC_M_GPU_DRAM_BW
};
typedef struct {
    double hz;
    uint64_t metrics;
    int baseline;
} gpm_rate_group;
typedef struct {
    nvmlGpmSample_t snapshots[GPM_SNAPSHOT_COUNT];
    gpm_rate_group groups[GPM_RATE_GROUPS];
    int group_count;
    uint64_t selected;
    uint64_t pending;
    double last_sample;
    bool seeded;
} gpm_sampler;

/* ------------------------------------------------------------- symbols */
typedef struct
{
    void* lib;
    nvmlReturn_t (*Init)(void);
    nvmlReturn_t (*Shutdown)(void);
    const char* (*ErrorString)(nvmlReturn_t);
    nvmlReturn_t (*GetDriver)(char*, unsigned int);
    nvmlReturn_t (*GetNvmlVersion)(char*, unsigned int);
    nvmlReturn_t (*GetCount)(unsigned int*);
    nvmlReturn_t (*GetHandle)(unsigned int, nvmlDevice_t*);
} nvml_system_api;

typedef struct
{
    nvmlReturn_t (*GetName)(nvmlDevice_t, char*, unsigned int);
    nvmlReturn_t (*GetUUID)(nvmlDevice_t, char*, unsigned int);
    nvmlReturn_t (*GetDriverModel)(nvmlDevice_t, nvmlDriverModel_t*, nvmlDriverModel_t*);
    nvmlReturn_t (*GetPciInfo)(nvmlDevice_t, nvmlPciInfo_t*);
    nvmlReturn_t (*GetCudaCC)(nvmlDevice_t, int*, int*);
    nvmlReturn_t (*GetPcieGen)(nvmlDevice_t, unsigned int*);
    nvmlReturn_t (*GetPcieWidth)(nvmlDevice_t, unsigned int*);
    nvmlReturn_t (*GetPersistence)(nvmlDevice_t, nvmlEnableState_t*);
    nvmlReturn_t (*GetAccounting)(nvmlDevice_t, nvmlEnableState_t*);
    nvmlReturn_t (*GetMigMode)(nvmlDevice_t, unsigned int*, unsigned int*);
    nvmlReturn_t (*GetMaxMig)(nvmlDevice_t, unsigned int*);
    nvmlReturn_t (*GetMigHandle)(nvmlDevice_t, unsigned int, nvmlDevice_t*);
    nvmlReturn_t (*GetGpuInstanceId)(nvmlDevice_t, unsigned int*);
    nvmlReturn_t (*GetComputeInstanceId)(nvmlDevice_t, unsigned int*);
} nvml_device_api;

typedef struct
{
    nvmlReturn_t (*GetMemoryV2)(nvmlDevice_t, nvmlMemory_v2_t*);
    nvmlReturn_t (*GetUtilRates)(nvmlDevice_t, nvmlUtilization_t*);
    nvmlReturn_t (*GetClock)(nvmlDevice_t, nvmlClockType_t, unsigned int*);
    nvmlReturn_t (*GetComputeProcs)(nvmlDevice_t, unsigned int*, nvmlProcessInfo_v2_t*);
    nvmlReturn_t (*GetGraphicsProcs)(nvmlDevice_t, unsigned int*, nvmlProcessInfo_v2_t*);
    nvmlReturn_t (*GpmQuerySupport)(nvmlDevice_t, nvmlGpmSupport_t*);
    nvmlReturn_t (*GpmSampleAlloc)(nvmlGpmSample_t*);
    nvmlReturn_t (*GpmSampleFree)(nvmlGpmSample_t);
    nvmlReturn_t (*GpmSampleGet)(nvmlDevice_t, nvmlGpmSample_t);
    nvmlReturn_t (*GpmMetricsGet)(nvmlGpmMetricsGet_t*);
    nvmlReturn_t (*GetClockReasons)(nvmlDevice_t, unsigned long long*);
    nvmlReturn_t (*GetSupportedClockReasons)(nvmlDevice_t, unsigned long long*);
    nvmlReturn_t (*GetTemperature)(nvmlDevice_t, nvmlTemperatureSensors_t, unsigned int*);
    nvmlReturn_t (*GetTemperatureThreshold)(nvmlDevice_t, nvmlTemperatureThresholds_t, unsigned int*);
    nvmlReturn_t (*GetFieldValues)(nvmlDevice_t, int, nvmlFieldValue_t*);
} nvml_sample_api;

typedef struct
{
    /* Acquisition is serialized by the collector's sampling mutex. */
    bool reasons_disabled[OVPC_MAX_GPUS];
    bool temperature_disabled[OVPC_MAX_GPUS];
    bool field_disabled[OVPC_MAX_GPUS][OVPC_GPU_TELEMETRY_FIELDS];
    ovpc_gpu_telemetry_value reasons_cache[OVPC_MAX_GPUS];
    ovpc_gpu_telemetry_value temperature_cache[OVPC_MAX_GPUS];
    ovpc_gpu_telemetry_value field_cache[OVPC_MAX_GPUS][OVPC_GPU_TELEMETRY_FIELDS];
} gpu_telemetry_cache;

struct ovpc_gpu
{
    bool available;
    char error[256];
    char driver[96];
    char nvml_version[96];
    int count;
    unsigned int inventory_count;
    bool inventory_complete;
    bool selection_resolved;
    const char* discovery;
    ovpc_metric_selection metrics;
    unsigned int sources;
#ifdef __APPLE__
    ovpc_gpu_read_mode read_mode; /* what the next reads serve */
#endif
    ovpc_gpu_device dev[OVPC_MAX_GPUS];
    gpm_sampler gpm[OVPC_MAX_GPUS];
    nvmlProcessInfo_v2_t* process_buffer;
    unsigned int process_capacity;

    nvml_system_api system;
    nvml_device_api device;
    nvml_sample_api sample;
    gpu_telemetry_cache telemetry;
};

static double mono(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

#define SYM(field, name) do { \
    void* symbol = ovpc_library_symbol(g->system.lib, name); \
    _Static_assert(sizeof g->field == sizeof symbol, "library function pointer size"); \
    memcpy(&g->field, &symbol, sizeof symbol); \
} while (0)

static void resolve(ovpc_gpu* g)
{
    SYM(system.Init, "nvmlInit_v2");
    if (!g->system.Init)
    {
        SYM(system.Init, "nvmlInit");
    }
    SYM(system.Shutdown, "nvmlShutdown");
    SYM(system.ErrorString, "nvmlErrorString");
    SYM(system.GetDriver, "nvmlSystemGetDriverVersion");
    SYM(system.GetNvmlVersion, "nvmlSystemGetNVMLVersion");
    SYM(system.GetCount, "nvmlDeviceGetCount_v2");
    SYM(system.GetHandle, "nvmlDeviceGetHandleByIndex_v2");
    SYM(device.GetName, "nvmlDeviceGetName");
    SYM(device.GetUUID, "nvmlDeviceGetUUID");
#ifdef _WIN32
    SYM(device.GetDriverModel, "nvmlDeviceGetDriverModel_v2");
    if (!g->device.GetDriverModel)
    {
        SYM(device.GetDriverModel, "nvmlDeviceGetDriverModel");
    }
#endif
    SYM(device.GetPciInfo, "nvmlDeviceGetPciInfo_v3");
    SYM(sample.GetMemoryV2, "nvmlDeviceGetMemoryInfo_v2");
    SYM(sample.GetUtilRates, "nvmlDeviceGetUtilizationRates");
    SYM(sample.GetClock, "nvmlDeviceGetClockInfo");
    SYM(sample.GetComputeProcs, "nvmlDeviceGetComputeRunningProcesses_v3");
    SYM(sample.GetGraphicsProcs, "nvmlDeviceGetGraphicsRunningProcesses_v3");
    SYM(device.GetCudaCC, "nvmlDeviceGetCudaComputeCapability");
    SYM(device.GetPcieGen, "nvmlDeviceGetCurrPcieLinkGeneration");
    SYM(device.GetPcieWidth, "nvmlDeviceGetCurrPcieLinkWidth");
    SYM(device.GetPersistence, "nvmlDeviceGetPersistenceMode");
    SYM(device.GetAccounting, "nvmlDeviceGetAccountingMode");
    SYM(device.GetMigMode, "nvmlDeviceGetMigMode");
    SYM(device.GetMaxMig, "nvmlDeviceGetMaxMigDeviceCount");
    SYM(device.GetMigHandle, "nvmlDeviceGetMigDeviceHandleByIndex");
    SYM(device.GetGpuInstanceId, "nvmlDeviceGetGpuInstanceId");
    SYM(device.GetComputeInstanceId, "nvmlDeviceGetComputeInstanceId");
    SYM(sample.GpmQuerySupport, "nvmlGpmQueryDeviceSupport");
    SYM(sample.GpmSampleAlloc, "nvmlGpmSampleAlloc");
    SYM(sample.GpmSampleFree, "nvmlGpmSampleFree");
    SYM(sample.GpmSampleGet, "nvmlGpmSampleGet");
    SYM(sample.GpmMetricsGet, "nvmlGpmMetricsGet");
}

void ovpc_gpu_telemetry_enable(ovpc_gpu* g)
{
#ifdef __APPLE__
    /* Clock-event reasons, temperatures and field values are NVML queries.
     * Leaving telemetry disabled keeps them unattempted, so no -1 status
     * series is recorded for an Apple GPU. */
    (void)g;
    return;
#endif
    if (!g || !g->available || !(g->sources & OVPC_SOURCE_GPU_TELEMETRY)) return;
    SYM(sample.GetClockReasons, "nvmlDeviceGetCurrentClocksEventReasons");
    if (!g->sample.GetClockReasons)
    {
        SYM(sample.GetClockReasons, "nvmlDeviceGetCurrentClocksThrottleReasons");
    }
    SYM(sample.GetSupportedClockReasons, "nvmlDeviceGetSupportedClocksEventReasons");
    if (!g->sample.GetSupportedClockReasons)
    {
        SYM(sample.GetSupportedClockReasons, "nvmlDeviceGetSupportedClocksThrottleReasons");
    }
    SYM(sample.GetTemperature, "nvmlDeviceGetTemperature");
    SYM(sample.GetTemperatureThreshold, "nvmlDeviceGetTemperatureThreshold");
    SYM(sample.GetFieldValues, "nvmlDeviceGetFieldValues");
    for (int i = 0; i < g->count; ++i)
    {
        ovpc_gpu_device* d = &g->dev[i];
        unsigned long long mask = 0;
        d->telemetry.enabled = true;
        d->telemetry.reasons_selected = g->metrics.enabled[OVPC_M_GPU_REASONS];
        d->telemetry.temperature_selected = g->metrics.enabled[OVPC_M_GPU_TEMPERATURE];
        d->telemetry.memory_temperature_selected = g->metrics.enabled[OVPC_M_GPU_MEMORY_TEMPERATURE];
        g->telemetry.reasons_disabled[i] = !d->telemetry.reasons_selected;
        g->telemetry.temperature_disabled[i] = !d->telemetry.temperature_selected;
        for (int j = 0; j < OVPC_GPU_TELEMETRY_FIELDS; ++j)
            g->telemetry.field_disabled[i][j] = !g->metrics.enabled[ovpc_gpu_telemetry_fields[j].metric];
        if (d->telemetry.reasons_selected)
        {
            d->telemetry.supported_reasons_status = g->sample.GetSupportedClockReasons
                ? (int)g->sample.GetSupportedClockReasons(d->handle, &mask) : -1;
            d->telemetry.supported_reasons_mask = mask;
        }
        /* The thresholds describe device limits, not current temperatures. */
        if (d->telemetry.temperature_selected)
            d->telemetry.gpu_max_temperature_status = g->sample.GetTemperatureThreshold
                ? (int)g->sample.GetTemperatureThreshold(d->handle, NVML_TEMPERATURE_THRESHOLD_GPU_MAX, &d->telemetry.gpu_max_temperature) : -1;
        if (d->telemetry.memory_temperature_selected)
            d->telemetry.memory_max_temperature_status = g->sample.GetTemperatureThreshold
                ? (int)g->sample.GetTemperatureThreshold(d->handle, NVML_TEMPERATURE_THRESHOLD_MEM_MAX, &d->telemetry.memory_max_temperature) : -1;
    }
}

static bool field_number(const nvmlFieldValue_t* f, double* value)
{
    switch (f->valueType)
    {
    case NVML_VALUE_TYPE_DOUBLE: *value = f->value.dVal; break;
    case NVML_VALUE_TYPE_UNSIGNED_INT: *value = f->value.uiVal; break;
    case NVML_VALUE_TYPE_UNSIGNED_LONG: *value = (double)f->value.ulVal; break;
    case NVML_VALUE_TYPE_UNSIGNED_LONG_LONG: *value = (double)f->value.ullVal; break;
    case NVML_VALUE_TYPE_SIGNED_LONG_LONG: *value = (double)f->value.sllVal; break;
    case NVML_VALUE_TYPE_SIGNED_INT: *value = f->value.siVal; break;
    case NVML_VALUE_TYPE_UNSIGNED_SHORT: *value = f->value.usVal; break;
    default: return false;
    }
    return isfinite(*value);
}

void ovpc_gpu_telemetry_read(ovpc_gpu* g, int i, ovpc_gpu_telemetry_sample* out)
{
    ovpc_gpu_telemetry_read_selected(g, i, g ? &g->metrics : NULL, out);
}

static void cached_telemetry(const ovpc_gpu_telemetry_value* cached, ovpc_gpu_telemetry_value* out)
{
    *out = *cached;
    out->cached = out->attempted;
    out->attempted = false;
}

static void read_telemetry_reasons(ovpc_gpu* g, int i, ovpc_gpu_telemetry_value* value)
{
    if (g->telemetry.reasons_disabled[i])
    {
        cached_telemetry(&g->telemetry.reasons_cache[i], value);
        return;
    }
    unsigned long long mask = 0;
    value->attempted = true;
    value->acquired_at = mono();
    value->status = g->sample.GetClockReasons ? (int)g->sample.GetClockReasons(g->dev[i].handle, &mask) : -1;
    value->has_value = value->status == NVML_SUCCESS;
    value->value = (double)mask;
    g->telemetry.reasons_disabled[i] = value->status == -1 || value->status == NVML_ERROR_NOT_SUPPORTED;
    g->telemetry.reasons_cache[i] = *value;
}

static void read_telemetry_temperature(ovpc_gpu* g, int i, ovpc_gpu_telemetry_value* value)
{
    if (g->telemetry.temperature_disabled[i])
    {
        cached_telemetry(&g->telemetry.temperature_cache[i], value);
        return;
    }
    unsigned int temperature = 0;
    value->attempted = true;
    value->acquired_at = mono();
    value->status = g->sample.GetTemperature ? (int)g->sample.GetTemperature(g->dev[i].handle, NVML_TEMPERATURE_GPU, &temperature) : -1;
    value->has_value = value->status == NVML_SUCCESS;
    value->value = temperature;
    g->telemetry.temperature_disabled[i] = value->status == -1 || value->status == NVML_ERROR_NOT_SUPPORTED;
    g->telemetry.temperature_cache[i] = *value;
}

static void read_telemetry_fields(ovpc_gpu* g, int i, const ovpc_metric_selection* due,
                                  ovpc_gpu_telemetry_sample* out)
{
    nvmlFieldValue_t fields[OVPC_GPU_TELEMETRY_FIELDS];
    int indices[OVPC_GPU_TELEMETRY_FIELDS];
    int count = 0;
    memset(fields, 0, sizeof fields);
    for (int j = 0; j < OVPC_GPU_TELEMETRY_FIELDS; ++j)
    {
        if (!due->enabled[ovpc_gpu_telemetry_fields[j].metric]) continue;
        if (g->telemetry.field_disabled[i][j])
        {
            cached_telemetry(&g->telemetry.field_cache[i][j], &out->fields[j]);
            continue;
        }
        indices[count] = j;
        fields[count].fieldId = ovpc_gpu_telemetry_fields[j].nvml_id;
        fields[count].nvmlReturn = NVML_ERROR_UNKNOWN; /* Untouched output is not success. */
        ++count;
    }
    if (!count) return;
    const double acquired_at = mono();
    const int status = g->sample.GetFieldValues ? (int)g->sample.GetFieldValues(g->dev[i].handle, count, fields) : -1;
    for (int j = 0; j < count; ++j)
    {
        const int index = indices[j];
        ovpc_gpu_telemetry_value* value = &out->fields[index];
        value->attempted = true;
        value->acquired_at = acquired_at;
        value->status = status == NVML_SUCCESS ? (int)fields[j].nvmlReturn : status;
        /* A successful batch can return a timestamp with a per-field error.
         * Preserve it independently of the value; failed batches return no
         * trustworthy field output. Zero-initialized timestamps are absent. */
        value->has_nvml_timestamp = status == NVML_SUCCESS && fields[j].timestamp != 0;
        value->nvml_timestamp_us = fields[j].timestamp;
        if (value->status == NVML_SUCCESS)
        {
            value->has_value = field_number(&fields[j], &value->value);
            if (ovpc_builtin_metrics[ovpc_gpu_telemetry_fields[index].metric].kind == OVPC_METRIC_COUNTER)
                value->value *= 1e-9;
        }
        g->telemetry.field_disabled[i][index] = value->status == -1 || value->status == NVML_ERROR_NOT_SUPPORTED;
        g->telemetry.field_cache[i][index] = *value;
    }
}

void ovpc_gpu_telemetry_read_selected(ovpc_gpu* g, int i, const ovpc_metric_selection* due,
                                      ovpc_gpu_telemetry_sample* out)
{
    memset(out, 0, sizeof *out);
    if (!g || !g->available || i < 0 || i >= g->count || !g->dev[i].telemetry.enabled) return;
    if (due->enabled[OVPC_M_GPU_REASONS]) read_telemetry_reasons(g, i, &out->reasons);
    if (due->enabled[OVPC_M_GPU_TEMPERATURE]) read_telemetry_temperature(g, i, &out->temperature);
    read_telemetry_fields(g, i, due, out);
}

#ifdef _WIN32
static void describe_driver_model(const ovpc_gpu* g, ovpc_gpu_device* d)
{
    /* This query is Windows-only. Cache the current model at discovery;
     * pending mode, unsupported queries and unknown enums are not evidence
     * of the model used by this run. NVML WDM is conventionally called TCC. */
    if (g->device.GetDriverModel)
    {
        nvmlDriverModel_t current = (nvmlDriverModel_t)-1, pending = (nvmlDriverModel_t)-1;
        if (g->device.GetDriverModel(d->handle, &current, &pending) == NVML_SUCCESS)
        {
            switch (current)
            {
            case NVML_DRIVER_WDDM: d->driver_model = "wddm"; break;
            case NVML_DRIVER_WDM: d->driver_model = "tcc"; break;
            case NVML_DRIVER_MCDM: d->driver_model = "mcdm"; break;
            default: break;
            }
        }
    }
}
#endif

static void describe_mig(const ovpc_gpu* g, ovpc_gpu_device* d)
{
    unsigned int cur = 0;
    unsigned int pend = 0;
    if (g->device.GetMigMode && g->device.GetMigMode(d->handle, &cur, &pend) == NVML_SUCCESS)
    {
        d->mig.mode = (int)cur;
    }
    if (d->mig.mode != 1 || !g->device.GetMaxMig || !g->device.GetMigHandle) return;
    unsigned int max = 0;
    if (g->device.GetMaxMig(d->handle, &max) != NVML_SUCCESS) return;
    for (unsigned int j = 0; j < max && d->mig.count < OVPC_MAX_MIG; ++j)
    {
        nvmlDevice_t mh = NULL;
        if (g->device.GetMigHandle(d->handle, j, &mh) != NVML_SUCCESS || !mh) continue;
        unsigned int gi = 0;
        unsigned int ci = 0;
        if (g->device.GetGpuInstanceId) g->device.GetGpuInstanceId(mh, &gi);
        if (g->device.GetComputeInstanceId) g->device.GetComputeInstanceId(mh, &ci);
        const int k = d->mig.count;
        d->mig.handle[k] = mh;
        d->mig.gi[k] = gi;
        d->mig.ci[k] = ci;
        d->mig.index[k] = j;
        d->mig.uuid[k][0] = '\0';
        if (g->device.GetUUID) g->device.GetUUID(mh, d->mig.uuid[k], sizeof d->mig.uuid[k]);
        d->mig.uuid[k][sizeof d->mig.uuid[k] - 1] = '\0';
        d->mig.total_memory[k] = 0;
        if (g->sample.GetMemoryV2)
        {
            nvmlMemory_v2_t m;
            memset(&m, 0, sizeof m);
            m.version = nvmlMemory_v2;
            if (g->sample.GetMemoryV2(mh, &m) == NVML_SUCCESS) d->mig.total_memory[k] = m.total;
        }
        d->mig.count++;
    }
}

static void describe(ovpc_gpu* g, int i, unsigned int physical_index)
{
    ovpc_gpu_device* d = &g->dev[i];
    d->index = physical_index;
    d->cc_major = d->cc_minor = -1;
    d->pcie_gen = d->pcie_width = -1;
    d->persistence_mode = d->accounting_mode = -1;
    atomic_init(&d->gpm, false);
    atomic_init(&d->util_source, OVPC_GPU_UTIL_NONE);

    if (g->device.GetName)
    {
        g->device.GetName(d->handle, d->name, sizeof d->name);
    }
    d->driver_model = NULL;
#ifdef _WIN32
    describe_driver_model(g, d);
#endif
    if (g->sample.GetMemoryV2)
    {
        nvmlMemory_v2_t m;
        memset(&m, 0, sizeof m);
        m.version = nvmlMemory_v2;
        if (g->sample.GetMemoryV2(d->handle, &m) == NVML_SUCCESS)
        {
            d->total_memory = m.total;
        }
    }
    if (g->device.GetCudaCC)
    {
        g->device.GetCudaCC(d->handle, &d->cc_major, &d->cc_minor);
    }
    unsigned int u = 0;
    if (g->device.GetPcieGen && g->device.GetPcieGen(d->handle, &u) == NVML_SUCCESS)
    {
        d->pcie_gen = (int)u;
    }
    if (g->device.GetPcieWidth && g->device.GetPcieWidth(d->handle, &u) == NVML_SUCCESS)
    {
        d->pcie_width = (int)u;
    }
    nvmlEnableState_t mode = NVML_FEATURE_DISABLED;
    if (g->device.GetPersistence && g->device.GetPersistence(d->handle, &mode) == NVML_SUCCESS)
    {
        d->persistence_mode = (int)mode;
    }
    if (g->device.GetAccounting && g->device.GetAccounting(d->handle, &mode) == NVML_SUCCESS)
    {
        d->accounting_mode = (int)mode;
    }

    describe_mig(g, d);
}

static bool gpm_initialize(ovpc_gpu* g, int device)
{
    gpm_sampler* sampler = &g->gpm[device];
    for (int i = 0; i < GPM_RATE_GROUPS; ++i)
    {
        const ovpc_builtin_id id = gpm_logical_ids[i];
        if (!g->metrics.enabled[id]) continue;
        int group = 0;
        while (group < sampler->group_count && sampler->groups[group].hz != g->metrics.hz[id]) ++group;
        if (group == sampler->group_count)
        {
            sampler->groups[group].hz = g->metrics.hz[id];
            ++sampler->group_count;
        }
        sampler->groups[group].metrics |= METRIC_BIT(id);
        sampler->selected |= METRIC_BIT(id);
    }
    if (!sampler->group_count) return false;
    for (int i = 0; i <= sampler->group_count; ++i)
        if (g->sample.GpmSampleAlloc(&sampler->snapshots[i]) != NVML_SUCCESS) return false;
    /* Allocate only: the first explicit acquisition establishes an interval.
     * Initializing an idle collector must not take a GPM sample. */
    return true;
}

void ovpc_gpu_reset_rates(ovpc_gpu* g)
{
    if (!g) return;
#ifdef __APPLE__
    for (int i = 0; i < g->count; ++i) ovpc_macos_gpu_power_reset(&g->dev[i]);
#endif
    for (int i = 0; i < g->count; ++i)
    {
        gpm_sampler* sampler = &g->gpm[i];
        sampler->seeded = false;
        sampler->pending = 0;
        for (int j = 0; j < sampler->group_count; ++j) sampler->groups[j].baseline = 0;
        /* last_sample is the device capture throttle, not a rate baseline. */
    }
}

static void probe_util_source(ovpc_gpu* g, int i, bool want_gpm)
{
    ovpc_gpu_device* d = &g->dev[i];

    /* Probe independently of GPM: the two APIs have different capabilities
     * and meanings. Keep this diagnostic immutable for hardware readers. */
    d->utilization.status = -1;
    if (!(g->sources & OVPC_SOURCE_GPU_RATES))
    {
        snprintf(d->utilization.error, sizeof d->utilization.error,
                 "NVML utilization disabled by metric selection");
    }
    else if (g->sample.GetUtilRates)
    {
        nvmlUtilization_t u = {0};
        d->utilization.status = g->sample.GetUtilRates(d->handle, &u);
        if (d->utilization.status != NVML_SUCCESS)
        {
            const char* error = g->system.ErrorString ? g->system.ErrorString(d->utilization.status) : NULL;
            snprintf(d->utilization.error, sizeof d->utilization.error, "%s",
                     error ? error : "NVML utilization query failed");
        }
    }
    else
    {
        snprintf(d->utilization.error, sizeof d->utilization.error,
                 "NVML utilization entry point unavailable");
    }

    if (want_gpm && (g->sources & OVPC_SOURCE_GPU_GPM) && g->sample.GpmQuerySupport && g->sample.GpmSampleAlloc && g->sample.GpmSampleGet)
    {
        nvmlGpmSupport_t s;
        memset(&s, 0, sizeof s);
        s.version = NVML_GPM_SUPPORT_VERSION;
        d->gpm_support_known = g->sample.GpmQuerySupport(d->handle, &s) == NVML_SUCCESS;
        if (d->gpm_support_known && s.isSupportedDevice && gpm_initialize(g, i))
        {
            d->gpm = true;
            d->util_source = OVPC_GPU_UTIL_GPM;
        }
    }
    if (d->util_source == OVPC_GPU_UTIL_NONE && d->utilization.status == NVML_SUCCESS)
    {
        d->util_source = OVPC_GPU_UTIL_RATES;
    }
}

static bool pci_equal(const char* a, const char* b)
{
    unsigned ad;
    unsigned ab;
    unsigned av;
    unsigned af;
    unsigned bd;
    unsigned bb;
    unsigned bv;
    unsigned bf;
    int an = 0;
    int bn = 0;
    return sscanf(a, "%x:%x:%x.%x%n", &ad, &ab, &av, &af, &an) == 4 && a[an] == 0 &&
           sscanf(b, "%x:%x:%x.%x%n", &bd, &bb, &bv, &bf, &bn) == 4 && b[bn] == 0 &&
           ad == bd && ab == bb && av == bv && af == bf;
}

bool ovpc_gpu_selector_valid(const char* s)
{
    if (!s) return false;
    if (!strncmp(s, "GPU-", 4))
    {
        if (ovpc_bounded_strlen(s, 41) != 40) return false;
        for (int i = 4; i < 40; ++i)
            if ((i == 12 || i == 17 || i == 22 || i == 27) ? s[i] != '-' : !isxdigit((unsigned char)s[i]))
                return false;
        return true;
    }
    if (strncmp(s, "pci:", 4)) return false;
    unsigned d;
    unsigned b;
    unsigned v;
    unsigned f;
    int n = 0;
    for (const char* p = s + 4; *p; ++p)
        if (!isxdigit((unsigned char)*p) && *p != ':' && *p != '.') return false;
    return sscanf(s + 4, "%8x:%2x:%2x.%1x%n", &d, &b, &v, &f, &n) == 4 &&
           !s[4 + n] && b <= 255 && v <= 31 && f <= 7;
}

static bool selector_matches(const char* s, const ovpc_gpu_device* d)
{
    return !strncmp(s, "pci:", 4) ? d->pci_id[0] && pci_equal(s + 4, d->pci_id)
                                  : d->uuid[0] && !strcasecmp(s, d->uuid);
}

static int selector_match_index(const ovpc_gpu* g, const char* selector)
{
    int match = -1;
    for (int i = 0; i < g->count; ++i)
    {
        if (!selector_matches(selector, &g->dev[i])) continue;
        if (match >= 0) return -1;
        match = i;
    }
    return match;
}

bool ovpc_gpu_selection_matches(const ovpc_gpu* g, const ovpc_metric_selection* s)
{
    if (!s || !s->device_count) return true;
    if (!g || !g->available || !g->selection_resolved || s->device_count != (unsigned)g->count) return false;
    bool used[OVPC_MAX_GPUS] = {false};
    for (unsigned k = 0; k < s->device_count; ++k)
    {
        const int match = selector_match_index(g, s->devices[k]);
        if (match < 0 || used[match]) return false;
        used[match] = true;
    }
    return true;
}

static void manifest_identity_json(ovpc_buf* b, const ovpc_gpu* g, int i)
{
    const ovpc_gpu_device* d = &g->dev[i];
    char id[128];
    bool unique_uuid = d->uuid[0] != 0;
    bool unique_pci = d->pci_id[0] != 0;
    for (int j = 0; j < g->count; ++j)
    {
        if (i == j) continue;
        if (!strcmp(d->uuid, g->dev[j].uuid)) unique_uuid = false;
        if (pci_equal(d->pci_id, g->dev[j].pci_id)) unique_pci = false;
    }
    const char* kind = "run_local";
    if (unique_uuid)
    {
        snprintf(id, sizeof id, "%s", d->uuid);
        kind = "uuid";
    }
    else if (unique_pci)
    {
        snprintf(id, sizeof id, "pci:%s", d->pci_id);
        kind = "pci_location";
    }
    else snprintf(id, sizeof id, "run-local:gpu%u", d->index);
    ovpc_buf_json_str(b, id);
    ovpc_buf_literal(b, ",\"identity_kind\":");
    ovpc_buf_json_str(b, kind);
    ovpc_buf_literal(b, ",\"identity_stable\":");
    ovpc_buf_json_bool(b, unique_uuid || unique_pci);
    ovpc_buf_literal(b, ",\"nvml_index\":");
    ovpc_buf_uint64(b, d->index);
}

static void manifest_device_json(ovpc_buf* b, const ovpc_gpu* g, int i)
{
    const ovpc_gpu_device* d = &g->dev[i];
    ovpc_buf_literal(b, "{\"id\":");
    manifest_identity_json(b, g, i);
    ovpc_buf_literal(b, ",\"uuid\":");
    if (d->uuid[0]) ovpc_buf_json_str(b, d->uuid); else ovpc_buf_literal(b, "null");
    ovpc_buf_literal(b, ",\"pci_bus_id\":");
    if (d->pci_id[0]) ovpc_buf_json_str(b, d->pci_id); else ovpc_buf_literal(b, "null");
    ovpc_buf_literal(b, ",\"series_prefix\":");
    char id[128];
    snprintf(id, sizeof id, "gpu.%s", d->series_id);
    ovpc_buf_json_str(b, id);
    ovpc_buf_putc(b, '}');
}

void ovpc_gpu_manifest_json(ovpc_buf* b, const ovpc_gpu* g)
{
    const char* selection_mode = "disabled";
    if (g) selection_mode = g->metrics.device_count ? "explicit" : "nvml_all";
    ovpc_buf_literal(b, "{\"selection_mode\":");
    ovpc_buf_json_str(b, selection_mode);
    ovpc_buf_literal(b, ",\"inventory_complete\":");
    ovpc_buf_json_bool(b, g && g->inventory_complete);
    ovpc_buf_literal(b, ",\"inventory_count\":");
    ovpc_buf_uint64(b, g ? g->inventory_count : 0);
    ovpc_buf_literal(b, ",\"device_limit\":");
    ovpc_buf_int64(b, OVPC_MAX_GPUS);
    ovpc_buf_literal(b, ",\"diagnostic\":");
    ovpc_buf_json_str(b, g ? g->error : "GPU collection disabled");
    ovpc_buf_literal(b, ",\"requested\":[");
    for (unsigned k = 0; g && k < g->metrics.device_count; ++k)
    {
        if (k) ovpc_buf_putc(b, ',');
        ovpc_buf_json_str(b, g->metrics.devices[k]);
    }
    ovpc_buf_literal(b, "],\"devices\":[");
    for (int i = 0; g && i < g->count; ++i)
    {
        if (i) ovpc_buf_putc(b, ',');
        manifest_device_json(b, g, i);
    }
    ovpc_buf_literal(b, "]}");
}

static bool initialize_nvml(ovpc_gpu* g)
{
#ifdef _WIN32
    g->system.lib = ovpc_nvml_library_open();
#else
    g->system.lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!g->system.lib)
    {
        /* A driver-less container has the stub only, or nothing at all. */
        g->system.lib = dlopen("libnvidia-ml.so", RTLD_NOW | RTLD_LOCAL);
    }
#endif
    if (!g->system.lib)
    {
        const char* error = ovpc_library_error();
        snprintf(g->error, sizeof g->error, "%s", error ? error : "NVML library not found");
        return false;
    }
    resolve(g);
    if (!g->system.Init || !g->system.GetCount || !g->system.GetHandle)
    {
        snprintf(g->error, sizeof g->error, "NVML library is missing core entry points");
        return false;
    }
    const int init_status = g->system.Init();
    if (init_status != NVML_SUCCESS)
    {
        snprintf(g->error, sizeof g->error, "nvmlInit failed (status %d)", init_status);
        return false;
    }
    g->available = true;
    if (g->system.GetDriver)
    {
        g->system.GetDriver(g->driver, sizeof g->driver);
    }
    if (g->system.GetNvmlVersion)
    {
        g->system.GetNvmlVersion(g->nvml_version, sizeof g->nvml_version);
    }

    return true;
}

static bool read_device_identity(const ovpc_gpu* g, unsigned int index, ovpc_gpu_device* candidate)
{
    nvmlDevice_t handle = NULL;
    const int handle_status = g->system.GetHandle(index, &handle);
    candidate->handle = handle;
    if (handle_status != NVML_SUCCESS || !candidate->handle) return false;
    if (g->device.GetUUID &&
        g->device.GetUUID(candidate->handle, candidate->uuid, sizeof candidate->uuid) != NVML_SUCCESS)
        candidate->uuid[0] = 0;
    if (g->device.GetPciInfo)
    {
        nvmlPciInfo_t pci = {0};
        if (g->device.GetPciInfo(candidate->handle, &pci) == NVML_SUCCESS)
            snprintf(candidate->pci_id, sizeof candidate->pci_id, "%s", pci.busId[0] ? pci.busId : pci.busIdLegacy);
    }
    return true;
}

static bool select_device(const ovpc_gpu* g, const ovpc_gpu_device* candidate, unsigned int* matches)
{
    bool selected = !g->metrics.device_count;
    for (unsigned k = 0; k < g->metrics.device_count; ++k)
    {
        if (!selector_matches(g->metrics.devices[k], candidate)) continue;
        ++matches[k];
        selected = true;
    }
    return selected;
}

static void discover_devices(ovpc_gpu* g, unsigned int n, unsigned int* matches)
{
    /* Scan identities only. Capability probes and recurring sources belong to
     * selected devices, even when NVML exposes more devices than CUDA. */
    for (unsigned int i = 0; i < n; ++i)
    {
        ovpc_gpu_device candidate = {0};
        if (!read_device_identity(g, i, &candidate))
        {
            g->inventory_complete = false;
            g->discovery = "partial";
            if (!g->metrics.device_count) snprintf(g->error, sizeof g->error, "NVML device handle unavailable");
            continue;
        }
        if (!select_device(g, &candidate, matches)) continue;
        if (g->count == OVPC_MAX_GPUS)
        {
            g->inventory_complete = false;
            g->discovery = "partial";
            snprintf(g->error, sizeof g->error, "GPU device limit exceeded (16)");
            continue;
        }
        g->dev[g->count] = candidate;
        g->dev[g->count].index = i;
        /* Labels follow the inventory index, including gaps after selection or
         * failed handles. UUID/PCI remain the physical identity in metadata. */
        snprintf(g->dev[g->count].series_id, sizeof g->dev[g->count].series_id, "%u", i);
        ++g->count;
    }
    if (n && !g->count) g->discovery = "failed";
}

static bool resolve_selection(ovpc_gpu* g, const unsigned int* matches)
{
    if (!g->metrics.device_count) return true;
    bool valid = true;
    for (unsigned k = 0; k < g->metrics.device_count; ++k)
    {
        if (matches[k] != 1)
        {
            snprintf(g->error, sizeof g->error, "GPU selector is unknown or ambiguous: %s", g->metrics.devices[k]);
            valid = false;
        }
    }
    if (g->count != (int)g->metrics.device_count)
    {
        snprintf(g->error, sizeof g->error, "GPU selectors duplicate a device or could not be resolved");
        valid = false;
    }
    return valid;
}

#ifdef __APPLE__
/* Apple silicon has no NVML: its GPU is discovered and read through IOKit
 * (ovpc_gpu_macos.c). NVML entry points stay NULL, so NVML-only series and
 * diagnostics remain unavailable through the common paths. Selectors name
 * NVIDIA UUIDs or PCI addresses, which an Apple GPU does not have. */
static void open_macos(ovpc_gpu* g)
{
    ovpc_gpu_device found[OVPC_MAX_GPUS];
    const int n = ovpc_macos_gpu_discover(found, OVPC_MAX_GPUS, g->error, sizeof g->error);
    if (n < 0) return;
    g->available = true;
    g->inventory_count = (unsigned int)n;
    g->inventory_complete = true;
    g->discovery = n ? "ready" : "empty";
    unsigned int matches[OVPC_MAX_GPUS] = {0};
    for (int i = 0; i < n; ++i)
    {
        if (select_device(g, &found[i], matches)) g->dev[g->count++] = found[i];
        else ovpc_macos_gpu_release(&found[i]);
    }
    if (n && !g->count) g->discovery = "failed";
    g->selection_resolved = resolve_selection(g, matches);
}

void ovpc_gpu_set_read_mode(ovpc_gpu* g, ovpc_gpu_read_mode mode)
{
    if (g) g->read_mode = mode;
}

void ovpc_gpu_prime(ovpc_gpu* g)
{
    /* Subscribes now, so the first snapshot or sample after initialization
     * already closes an interval. */
    if (!g || !(g->metrics.enabled[OVPC_M_GPU_UTIL] || g->metrics.enabled[OVPC_M_GPU_CLOCK])) return;
    for (int i = 0; i < g->count; ++i)
    {
        ovpc_macos_gpu_power ignored;
        (void)ovpc_macos_gpu_power_read(&g->dev[i], OVPC_GPU_READ_SAMPLER, &ignored);
    }
}
#endif

ovpc_gpu* ovpc_gpu_open(bool want_gpm)
{
    return ovpc_gpu_open_selected(want_gpm, NULL);
}

ovpc_gpu* ovpc_gpu_open_selected(bool want_gpm, const ovpc_metric_selection* selection)
{
    ovpc_gpu* g = (ovpc_gpu*)calloc(1, sizeof *g);
    if (!g) return NULL;
    if (selection) g->metrics = *selection;
    else ovpc_metrics_defaults(&g->metrics, false);
    g->sources = ovpc_metrics_sources(&g->metrics);
    g->discovery = "failed";
#ifdef __APPLE__
    (void)want_gpm;
    open_macos(g);
    return g;
#endif
    if (!initialize_nvml(g)) return g;

    unsigned int n = 0;
    const int count_status = g->system.GetCount(&n);
    g->inventory_complete = count_status == NVML_SUCCESS;
    g->inventory_count = n;
    if (!g->inventory_complete)
    {
        snprintf(g->error, sizeof g->error, "nvmlDeviceGetCount failed (status %d)", count_status);
        return g;
    }
    g->discovery = n ? "ready" : "empty";
    unsigned int matches[OVPC_MAX_GPUS] = {0};
    discover_devices(g, n, matches);
    if (!resolve_selection(g, matches)) return g;
    /* An unrelated inventory failure is diagnostic, not a failed selection. */
    g->selection_resolved = true;
    for (int i = 0; i < g->count; ++i) describe(g, i, g->dev[i].index);
    if (!g->metrics.device_count || ovpc_gpu_selection_matches(g, &g->metrics))
        for (int i = 0; i < g->count; ++i) probe_util_source(g, i, want_gpm);
    return g;
}

static void gpm_release_samples(const ovpc_gpu* g)
{
    if (!g->sample.GpmSampleFree) return;
    for (int i = 0; i < g->count; ++i)
    {
        for (int j = 0; j < GPM_SNAPSHOT_COUNT; ++j)
            if (g->gpm[i].snapshots[j]) g->sample.GpmSampleFree(g->gpm[i].snapshots[j]);
    }
}

void ovpc_gpu_close(ovpc_gpu* g)
{
    if (!g)
    {
        return;
    }
    if (g->available)
    {
        gpm_release_samples(g);
        if (g->system.Shutdown)
        {
            g->system.Shutdown();
        }
    }
    if (g->system.lib)
    {
        ovpc_library_close(g->system.lib);
    }
#ifdef __APPLE__
    for (int i = 0; i < g->count; ++i) ovpc_macos_gpu_release(&g->dev[i]);
#endif
    free(g->process_buffer);
    free(g);
}

bool ovpc_gpu_available(const ovpc_gpu* g)
{
    return g && g->available;
}

const char* ovpc_gpu_error(const ovpc_gpu* g)
{
    return g ? g->error : "not initialised";
}

const char* ovpc_gpu_discovery(const ovpc_gpu* g)
{
    return g ? g->discovery : "disabled";
}

int ovpc_gpu_count(const ovpc_gpu* g)
{
    return g ? g->count : 0;
}

const ovpc_gpu_device* ovpc_gpu_device_at(const ovpc_gpu* g, int i)
{
    return (g && i >= 0 && i < g->count) ? &g->dev[i] : NULL;
}

const char* ovpc_gpu_driver(const ovpc_gpu* g)
{
    return g ? g->driver : "";
}

const char* ovpc_gpu_nvml_version(const ovpc_gpu* g)
{
    return g ? g->nvml_version : "";
}

static bool gpm_group_read(const ovpc_gpu* g, const gpm_sampler* sampler, gpm_rate_group* group,
                           int current, uint64_t pending, ovpc_gpu_sample* out)
{
    static const unsigned int ids[4] = {NVML_GPM_METRIC_SM_UTIL, NVML_GPM_METRIC_SM_OCCUPANCY,
                                        NVML_GPM_METRIC_GRAPHICS_UTIL, NVML_GPM_METRIC_DRAM_BW_UTIL};
    const bool selected[4] = {
        (pending & METRIC_BIT(OVPC_M_GPU_UTIL)) != 0,
        (pending & METRIC_BIT(OVPC_M_GPU_SM_OCCUPANCY)) != 0,
        (pending & METRIC_BIT(OVPC_M_GPU_GRAPHICS_UTIL)) != 0,
        (pending & (METRIC_BIT(OVPC_M_GPU_MEM_UTIL) | METRIC_BIT(OVPC_M_GPU_DRAM_BW))) != 0,
    };
    nvmlGpmMetricsGet_t mg;
    memset(&mg, 0, sizeof mg);
    mg.version = NVML_GPM_METRICS_GET_VERSION;
    mg.sample1 = sampler->snapshots[group->baseline];
    mg.sample2 = sampler->snapshots[current];
    int indices[4] = {-1, -1, -1, -1};
    for (int i = 0; i < 4; ++i)
    {
        if (selected[i])
        {
            indices[i] = (int)mg.numMetrics;
            mg.metrics[mg.numMetrics++].metricId = ids[i];
        }
    }
    if (g->sample.GpmMetricsGet(&mg) != NVML_SUCCESS) return false;
    group->baseline = current;
    bool any = false;
    for (int i = 0; i < 4; ++i)
    {
        if (indices[i] < 0 || mg.metrics[indices[i]].nvmlReturn != NVML_SUCCESS) continue;
        const double value = mg.metrics[indices[i]].value / 100.0;
        if (!isfinite(value)) continue;
        if (i == 0) { out->util = value; out->has_util = true; }
        if (i == 1) { out->sm_occupancy = value; out->has_sm_occupancy = true; }
        if (i == 2) { out->graphics_util = value; out->has_graphics_util = true; }
        if (i == 3)
        {
            /* Aliases at different rates have different integration windows.
             * Only assign the logical output requested by this rate group. */
            if (pending & METRIC_BIT(OVPC_M_GPU_MEM_UTIL)) { out->mem_util = value; out->has_mem_util = true; }
            if (pending & METRIC_BIT(OVPC_M_GPU_DRAM_BW)) { out->dram_bw_util = value; out->has_dram_bw_util = true; }
        }
        any = true;
    }
    if (any) out->util_source = OVPC_GPU_UTIL_GPM;
    return any;
}

static bool gpm_take_sample(const ovpc_gpu* g, ovpc_gpu_device* d, gpm_sampler* sampler,
                            int current, double now)
{
    if (g->sample.GpmSampleGet(d->handle, sampler->snapshots[current]) != NVML_SUCCESS)
    {
        /* Preserve the existing permanent fallback on sample retrieval failure. */
        d->gpm = false;
        d->util_source = d->utilization.status == NVML_SUCCESS
                             ? OVPC_GPU_UTIL_RATES : OVPC_GPU_UTIL_NONE;
        sampler->pending = 0;
        return false;
    }
    sampler->last_sample = now;
    return true;
}

static int gpm_unused_snapshot(const gpm_sampler* sampler)
{
    bool used[GPM_SNAPSHOT_COUNT] = {false};
    for (int i = 0; i < sampler->group_count; ++i) used[sampler->groups[i].baseline] = true;
    int current = 0;
    while (current < GPM_SNAPSHOT_COUNT && used[current]) ++current;
    return current;
}

static uint64_t gpm_pending_for_baseline(const gpm_sampler* sampler, int start, int baseline)
{
    uint64_t pending = 0;
    /* Distinct rates can still share a prior snapshot (notably startup).
     * One MetricsGet batch suffices for all pending outputs of that pair. */
    for (int j = start; j < sampler->group_count; ++j)
        if (sampler->groups[j].baseline == baseline)
            pending |= sampler->pending & sampler->groups[j].metrics;
    return pending;
}

static void gpm_advance_shared_baselines(gpm_sampler* sampler, int start, int baseline,
                                        int current, uint64_t pending)
{
    for (int j = start; j < sampler->group_count; ++j)
    {
        if (sampler->groups[j].baseline == baseline && (sampler->groups[j].metrics & pending))
            sampler->groups[j].baseline = current;
    }
}

static bool gpm_read_pending_groups(const ovpc_gpu* g, gpm_sampler* sampler, int current, ovpc_gpu_sample* out)
{
    bool any = false;
    for (int i = 0; i < sampler->group_count; ++i)
    {
        gpm_rate_group* group = &sampler->groups[i];
        if (!(sampler->pending & group->metrics)) continue;
        const int baseline = group->baseline;
        const uint64_t pending = gpm_pending_for_baseline(sampler, i, baseline);
        if (!pending) continue;
        any = gpm_group_read(g, sampler, group, current, pending, out) || any;
        if (group->baseline == current)
            gpm_advance_shared_baselines(sampler, i + 1, baseline, current, pending);
        sampler->pending &= ~pending;
    }
    return any;
}

static bool gpm_read(ovpc_gpu* g, ovpc_gpu_device* d, const ovpc_metric_selection* due, ovpc_gpu_sample* out)
{
    if (!d->gpm || !g->sample.GpmSampleGet || !g->sample.GpmMetricsGet) return false;
    gpm_sampler* sampler = &g->gpm[d - g->dev];
    for (int i = 0; i < GPM_RATE_GROUPS; ++i)
        if (due->enabled[gpm_logical_ids[i]]) sampler->pending |= METRIC_BIT(gpm_logical_ids[i]);
    sampler->pending &= sampler->selected;
    const double now = mono();
    /* A device refresh takes >100 ms. Retain pending requests until a later
     * due GPM pass can read fresh counters; do not lose a slow metric because
     * a faster neighbor sampled shortly before its deadline. */
    if (!sampler->pending || now - sampler->last_sample < GPM_MIN_INTERVAL_S) return false;
    if (!sampler->seeded)
    {
        if (gpm_take_sample(g, d, sampler, 0, now)) sampler->seeded = true;
        return false;
    }
    const int current = gpm_unused_snapshot(sampler);
    if (current >= GPM_SNAPSHOT_COUNT || !sampler->snapshots[current]) return false;
    if (!gpm_take_sample(g, d, sampler, current, now)) return false;
    return gpm_read_pending_groups(g, sampler, current, out);
}

void ovpc_gpu_read(ovpc_gpu* g, int i, double now, ovpc_gpu_sample* out)
{
    ovpc_gpu_read_selected(g, i, now, g ? &g->metrics : NULL, g ? g->sources : 0, out);
}

/* A MIG-enabled GPU answers no memory query as a whole when the caller lacks
 * the privilege to see every instance; each instance answers its own. */
void ovpc_gpu_read_mig_memory(const ovpc_gpu* g, int i, ovpc_gpu_mig_memory* out)
{
    memset(out, 0, sizeof *out);
    if (!g || !g->available || i < 0 || i >= g->count || !g->sample.GetMemoryV2) return;
    const ovpc_gpu_device* d = &g->dev[i];
    for (int k = 0; k < d->mig.count; ++k)
    {
        nvmlMemory_v2_t m;
        memset(&m, 0, sizeof m);
        m.version = nvmlMemory_v2;
        if (!d->mig.handle[k] || g->sample.GetMemoryV2(d->mig.handle[k], &m) != NVML_SUCCESS) continue;
        out->used[k] = m.used;
        out->has[k] = true;
    }
}

void ovpc_gpu_read_selected(ovpc_gpu* g, int i, double now, const ovpc_metric_selection* due,
                            unsigned int sources, ovpc_gpu_sample* out)
{
    (void)now;
    memset(out, 0, sizeof *out);
    out->util_source = OVPC_GPU_UTIL_NONE;
    if (!g || !g->available || i < 0 || i >= g->count)
    {
        return;
    }
    ovpc_gpu_device* d = &g->dev[i];
#ifdef __APPLE__
    /* Whole-GPU active residency and clock from IOReport, and in-use memory
     * from the driver statistics; every other series stays unavailable. The
     * clock is the mean while powered, so an interval the GPU spent entirely
     * off has a utilization of zero and no clock. A VM's paravirtual GPU
     * publishes no performance states at all. */
    ovpc_macos_gpu_power power;
    /* By metric, not by source: gpu.memory_utilization_ratio shares the
     * utilization source bit and has no value here. */
    if ((due->enabled[OVPC_M_GPU_UTIL] || due->enabled[OVPC_M_GPU_CLOCK]) &&
        ovpc_macos_gpu_power_read(d, g->read_mode, &power))
    {
        /* One read closes the interval of both series, so each selected one
         * takes its value whichever was due: with different rates, a value
         * left out here would not be measured again. Both are then recorded
         * at the faster selected rate. */
        out->util_source = OVPC_GPU_UTIL_IOREPORT;
        out->interval_seconds = power.seconds;
        if (g->metrics.enabled[OVPC_M_GPU_CLOCK] && power.has_mhz)
        {
            out->clock_sm_mhz = (int)lround(power.mhz);
            out->has_clock = true;
        }
        if (g->metrics.enabled[OVPC_M_GPU_UTIL] && power.has_active_ratio)
        {
            out->util = power.active_ratio;
            out->has_util = true;
        }
    }
    uint64_t in_use;
    if ((sources & OVPC_SOURCE_GPU_MEMORY) && ovpc_macos_gpu_memory(d, &in_use))
    {
        out->mem_used = in_use;
        out->has_mem = true;
    }
    return;
#endif

    if ((sources & OVPC_SOURCE_GPU_MEMORY) && g->sample.GetMemoryV2)
    {
        nvmlMemory_v2_t m;
        memset(&m, 0, sizeof m);
        m.version = nvmlMemory_v2;
        if (g->sample.GetMemoryV2(d->handle, &m) == NVML_SUCCESS)
        {
            /* v2 only: v1 `used` folds in the driver reserved carve-out, which
             * on an idle RTX PRO 6000 is 638.6 MiB against v2's 1.1 MiB. */
            out->mem_used = m.used;
            out->mem_reserved = m.reserved;
            out->mem_total = m.total;
            out->has_mem = true;
        }
    }

    /* A device that supports GPM keeps GPM as its raw utilisation source.
     * GPM cannot answer twice inside 100 ms, so at the default 10 Hz every
     * other tick is skipped -- and filling those from the legacy rates would
     * put two different definitions in one series with no way to tell them
     * apart: GPM SM_UTIL is SM activity, nvmlUtilization.gpu is the fraction
     * of time any kernel was resident, and on a lightly loaded GPU they differ
     * by more than the thing being measured. Half as many samples of one
     * definition beat twice as many of two. `d->gpm` clears itself when GPM
     * fails for good, so a device that loses GPM falls to rates from the next
     * tick and stays there. */
    /* Read duty cycle on every tick, including when a shared collector was
     * initialized with GPM. These are the nvidia-smi-compatible quantities;
     * they never fill gaps in the raw GPM series. */
    /* Do not repeat a permanent unsupported query for every device at every
     * tick. Other probe failures can be transient and must still be retried. */
    const bool has_gpm = (sources & OVPC_SOURCE_GPU_GPM) && gpm_read(g, d, due, out);
    const bool need_rates = due->enabled[OVPC_M_GPU_NVML_UTIL] ||
        due->enabled[OVPC_M_GPU_NVML_MEM_UTIL] ||
        (!d->gpm && (due->enabled[OVPC_M_GPU_UTIL] || due->enabled[OVPC_M_GPU_MEM_UTIL]));
    if (need_rates && g->sample.GetUtilRates && d->utilization.status != NVML_ERROR_NOT_SUPPORTED)
    {
        nvmlUtilization_t u;
        memset(&u, 0, sizeof u);
        if (g->sample.GetUtilRates(d->handle, &u) == NVML_SUCCESS)
        {
            out->nvml_util = (double)u.gpu / 100.0;
            out->nvml_mem_util = (double)u.memory / 100.0;
            out->has_nvml_rates = true;
        }
    }
    if (!has_gpm && !d->gpm && out->has_nvml_rates)
    {
        out->util = out->nvml_util;
        out->mem_util = out->nvml_mem_util;
        out->has_util = true;
        out->has_mem_util = true;
        out->util_source = OVPC_GPU_UTIL_RATES;
    }
    d->util_source = out->has_util ? out->util_source : d->util_source;

    unsigned int clk = 0;
    if ((sources & OVPC_SOURCE_GPU_CLOCK) && g->sample.GetClock &&
        g->sample.GetClock(d->handle, NVML_CLOCK_SM, &clk) == NVML_SUCCESS)
    {
        out->clock_sm_mhz = (int)clk;
        out->has_clock = true;
    }
}

static int process_query(ovpc_gpu* g, void* handle,
                         nvmlReturn_t (*fn)(nvmlDevice_t, unsigned int*, nvmlProcessInfo_v2_t*),
                         unsigned int* count)
{
    *count = 0;
    if (!fn) return -1;
    unsigned int capacity = g->process_capacity ? g->process_capacity : 128;
    for (int attempt = 0; attempt < 4; ++attempt)
    {
        if (capacity > MAX_PROCESS_QUERY) return NVML_ERROR_INSUFFICIENT_SIZE;
        if (capacity > g->process_capacity)
        {
            void* buffer = realloc(g->process_buffer, (size_t)capacity * sizeof *g->process_buffer);
            if (!buffer) return NVML_ERROR_MEMORY;
            g->process_buffer = buffer;
            g->process_capacity = capacity;
        }
        unsigned int n = g->process_capacity;
        const int status = fn(handle, &n, g->process_buffer);
        if (status == NVML_SUCCESS && n <= g->process_capacity) { *count = n; return status; }
        if (status != NVML_ERROR_INSUFFICIENT_SIZE && status != NVML_SUCCESS) return status;
        /* Some drivers update n, others only report INSUFFICIENT_SIZE. */
        capacity = n > g->process_capacity ? n : g->process_capacity * 2;
    }
    return NVML_ERROR_INSUFFICIENT_SIZE;
}

static int process_index(const ovpc_gpu_process* output, int count, uint32_t pid)
{
    for (int j = 0; j < count; ++j)
        if (output[j].pid == pid) return j;
    return -1;
}

static void merge_process(ovpc_gpu_process* output, int* count, int max,
                          const nvmlProcessInfo_v2_t* info, uint32_t current_pid,
                          ovpc_gpu_process_query* query)
{
    int found = process_index(output, *count, info->pid);
    const bool seen_current = query->current_active;
    if (info->pid == current_pid) query->current_active = true;
    const bool available = info->usedGpuMemory != UINT64_MAX;
    if (found < 0 || (found == 0 && !seen_current))
    {
        if (found < 0 && *count == max) { query->truncated = true; return; }
        if (found < 0) found = (*count)++;
        output[found] = (ovpc_gpu_process){info->pid, available ? info->usedGpuMemory : 0, available};
    }
    else
    {
        /* Merge duplicate views with max, never add or turn an
         * unavailable view into a complete memory observation. */
        output[found].has_memory = output[found].has_memory && available;
        if (available && info->usedGpuMemory > output[found].bytes)
            output[found].bytes = info->usedGpuMemory;
    }
}

static int process_status(const ovpc_gpu_process_query* query, bool complete, bool any)
{
    if (complete)
    {
        if (query->truncated) return OVPC_GPU_PROCESSES_TRUNCATED;
        return any ? OVPC_GPU_PROCESSES_COMPLETE : OVPC_GPU_PROCESSES_EMPTY;
    }
    if (query->compute_status == NVML_SUCCESS || query->graphics_status == NVML_SUCCESS)
        return OVPC_GPU_PROCESSES_PARTIAL;
    return OVPC_GPU_PROCESSES_FAILED;
}

int ovpc_gpu_processes(ovpc_gpu* g, int i, ovpc_gpu_process output[], int max,
                       ovpc_gpu_process_query* query)
{
    *query = (ovpc_gpu_process_query){.status = OVPC_GPU_PROCESSES_FAILED,
                                   .compute_status = -1, .graphics_status = -1};
    if (!g || !g->available || i < 0 || i >= g->count || max < 1 ||
        !(g->sources & OVPC_SOURCE_GPU_PROCS)) return 0;
    const uint32_t current_pid = (uint32_t)ovpc_proc_subject();
    output[0] = (ovpc_gpu_process){.pid = current_pid};
#ifdef __APPLE__
    /* Only this process's own GPU memory is read, from its task ledger. The
     * IORegistry names the other GPU clients, but nothing gives their memory
     * to an unprivileged reader. The roster is partial, so attributed and
     * residual memory stay unavailable, and the NVML process entry points
     * report absent (-1). The ledger is the process's total: it is attributed
     * only where there is a single accelerator, as on Apple silicon. */
    uint64_t bytes = 0;
    const bool known = g->count == 1 && ovpc_macos_gpu_process_memory(&bytes);
    output[0].bytes = bytes;
    output[0].has_memory = known;
    query->current_known = known;
    query->current_active = known && bytes > 0;
    query->status = known ? OVPC_GPU_PROCESSES_PARTIAL : OVPC_GPU_PROCESSES_FAILED;
    return 1;
#endif
    int count = 1;
    bool any = false;
    for (int pass = 0; pass < 2; ++pass)
    {
        unsigned int n = 0;
        const int status = process_query(g, g->dev[i].handle,
            pass ? g->sample.GetGraphicsProcs : g->sample.GetComputeProcs, &n);
        if (pass) query->graphics_status = status;
        else query->compute_status = status;
        if (status == NVML_ERROR_INSUFFICIENT_SIZE) query->truncated = true;
        if (status != NVML_SUCCESS) continue;
        any = any || n > 0;
        for (unsigned int k = 0; k < n; ++k)
            merge_process(output, &count, max, &g->process_buffer[k], current_pid, query);
    }
    const bool complete = query->compute_status == NVML_SUCCESS && query->graphics_status == NVML_SUCCESS;
    query->current_known = query->current_active || complete;
    if (!query->current_active && complete) output[0].has_memory = true; /* Known zero. */
    if (!complete)
        for (int k = 0; k < count; ++k) output[k].has_memory = false;
    query->status = process_status(query, complete, any);
    return count;
}
