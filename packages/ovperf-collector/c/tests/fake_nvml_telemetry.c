/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * A deterministic device with independently failing clock/thermal fields.
 */
#define nvmlDeviceGetCount_v2 fixture_original_count
#define nvmlGpmMetricsGet fixture_original_gpm_metrics
#define nvmlGpmQueryDeviceSupport fixture_original_gpm_support
#include "fake_nvml.c"
#undef nvmlDeviceGetCount_v2
#undef nvmlGpmMetricsGet
#undef nvmlGpmQueryDeviceSupport
#include <string.h>

nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int* count) { *count = 1; return NVML_SUCCESS; }

typedef nvmlFieldValue_t field;

static atomic_uint telemetry_calls;
static atomic_uint reason_calls;
static atomic_uint field_calls;
static atomic_uint memory_temperature_calls;
static atomic_uint temperature_calls;
static atomic_uint threshold_calls;
static atomic_uint individual_fields[NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN + 1];
static atomic_uint process_queries;
static atomic_uint clock_queries;
static atomic_uint gpm_queries;
static atomic_uint gpm_support_queries;
static atomic_uint gpm_requested_ids;
static atomic_bool fail_next_fields;
void fixture_fail_next_fields(void) { atomic_store(&fail_next_fields, true); }
unsigned int fixture_telemetry_calls(void) { return atomic_load(&telemetry_calls); }
unsigned int fixture_reason_calls(void) { return atomic_load(&reason_calls); }
unsigned int fixture_memory_temperature_calls(void) { return atomic_load(&memory_temperature_calls); }
unsigned int fixture_temperature_calls(void) { return atomic_load(&temperature_calls); }
unsigned int fixture_threshold_calls(void) { return atomic_load(&threshold_calls); }
unsigned int fixture_field_queries(unsigned int id) { return id <= NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN ? atomic_load(&individual_fields[id]) : 0; }
unsigned int fixture_process_queries(void) { return atomic_load(&process_queries); }
unsigned int fixture_clock_queries(void) { return atomic_load(&clock_queries); }
unsigned int fixture_gpm_queries(void) { return atomic_load(&gpm_queries); }
unsigned int fixture_gpm_support_queries(void) { return atomic_load(&gpm_support_queries); }
unsigned int fixture_gpm_ids(void) { return atomic_load(&gpm_requested_ids); }

nvmlReturn_t nvmlGpmQueryDeviceSupport(nvmlDevice_t handle, nvmlGpmSupport_t* value)
{
    atomic_fetch_add(&gpm_support_queries, 1);
    return fixture_original_gpm_support(handle, value);
}
nvmlReturn_t nvmlGpmMetricsGet(nvmlGpmMetricsGet_t* value)
{
    atomic_fetch_add(&gpm_queries, 1);
    for (unsigned int i = 0; i < value->numMetrics; ++i)
        atomic_fetch_or(&gpm_requested_ids, 1u << value->metrics[i].metricId);
    return fixture_original_gpm_metrics(value);
}
nvmlReturn_t nvmlDeviceGetClockInfo(nvmlDevice_t handle, nvmlClockType_t kind, unsigned int* value)
{
    (void)handle; (void)kind;
    atomic_fetch_add(&clock_queries, 1);
    *value = 1200;
    return NVML_SUCCESS;
}
typedef nvmlProcessInfo_v2_t process_info;
nvmlReturn_t nvmlDeviceGetComputeRunningProcesses_v3(nvmlDevice_t handle, unsigned int* count, process_info* values)
{
    (void)handle;
    atomic_fetch_add(&process_queries, 1);
    if (!*count) return NVML_ERROR_INSUFFICIENT_SIZE;
    *count = 1;
    values[0] = (process_info){123, 250, 0, 0};
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetGraphicsRunningProcesses_v3(nvmlDevice_t handle, unsigned int* count, process_info* values)
{
    return nvmlDeviceGetComputeRunningProcesses_v3(handle, count, values);
}

#ifdef OVPC_FAKE_LEGACY_REASONS
nvmlReturn_t nvmlDeviceGetSupportedClocksThrottleReasons(nvmlDevice_t handle, unsigned long long* mask)
#else
nvmlReturn_t nvmlDeviceGetSupportedClocksEventReasons(nvmlDevice_t handle, unsigned long long* mask)
#endif
{
    (void)handle;
    atomic_fetch_add(&telemetry_calls, 1);
    *mask = nvmlClocksEventReasonAll;
    return NVML_SUCCESS;
}

static int reasons(void* handle, unsigned long long* mask)
{
    (void)handle;
    atomic_fetch_add(&telemetry_calls, 1);
    const unsigned int tick = atomic_fetch_add(&reason_calls, 1);
    *mask = tick == 0 ? nvmlClocksEventReasonGpuIdle : tick == 1
        ? nvmlClocksEventReasonSwPowerCap | nvmlClocksEventReasonSwThermalSlowdown : nvmlClocksEventReasonNone;
    return NVML_SUCCESS;
}
#ifndef OVPC_FAKE_LEGACY_REASONS
nvmlReturn_t nvmlDeviceGetCurrentClocksEventReasons(nvmlDevice_t handle, unsigned long long* mask)
{
    return reasons(handle, mask);
}
#endif
nvmlReturn_t nvmlDeviceGetCurrentClocksThrottleReasons(nvmlDevice_t handle, unsigned long long* mask)
{
    return reasons(handle, mask);
}

nvmlReturn_t nvmlDeviceGetTemperature(nvmlDevice_t handle, nvmlTemperatureSensors_t sensor, unsigned int* value)
{
    (void)handle;
    atomic_fetch_add(&telemetry_calls, 1);
    atomic_fetch_add(&temperature_calls, 1);
    if (sensor != NVML_TEMPERATURE_GPU) return NVML_ERROR_INVALID_ARGUMENT;
    *value = 61;
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetTemperatureThreshold(nvmlDevice_t handle, nvmlTemperatureThresholds_t kind, unsigned int* value)
{
    (void)handle;
    atomic_fetch_add(&telemetry_calls, 1);
    atomic_fetch_add(&threshold_calls, 1);
    if (kind == NVML_TEMPERATURE_THRESHOLD_GPU_MAX) { *value = 85; return NVML_SUCCESS; }
    return NVML_ERROR_NOT_SUPPORTED;
}

#ifndef OVPC_FAKE_MISSING_FIELDS
nvmlReturn_t nvmlDeviceGetFieldValues(nvmlDevice_t handle, int count, field* values)
{
    (void)handle;
    atomic_fetch_add(&telemetry_calls, 1);
    const unsigned int tick = atomic_fetch_add(&field_calls, 1);
    for (int i = 0; i < count; ++i)
        if (values[i].fieldId <= NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN) atomic_fetch_add(&individual_fields[values[i].fieldId], 1);
    if (atomic_exchange(&fail_next_fields, false)) return NVML_ERROR_UNKNOWN;
    for (int i = 0; i < count; ++i)
    {
        field* f = &values[i];
        f->timestamp = 1700000000000000LL + tick * 50000;
        f->latencyUsec = 7;
        f->valueType = NVML_VALUE_TYPE_UNSIGNED_LONG_LONG;
        f->nvmlReturn = NVML_SUCCESS;
        /* A decrease is a raw reset, not a negative incident or a delta. */
        f->value.ullVal = tick < 2 ? 2000000000ULL + tick * 125000000ULL : 500000000ULL;
        if (f->fieldId == NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_THERM_SLOWDOWN && tick == 1) f->nvmlReturn = NVML_ERROR_UNKNOWN;
        if (f->fieldId == NVML_FI_DEV_MEMORY_TEMP)
        {
            atomic_fetch_add(&memory_temperature_calls, 1);
            f->nvmlReturn = NVML_ERROR_NOT_SUPPORTED;
            f->value.ullVal = 777; /* Must never be exported as a temperature. */
        }
    }
    return NVML_SUCCESS;
}
#endif
