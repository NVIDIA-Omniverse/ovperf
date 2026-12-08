/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include <nvml.h>
#include <ovperf_collector/ovperf_collector_config.h>
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "failed at line %d: %s\n", __LINE__, #condition); return 1; \
} } while (0)

static const char* series(const char* json, const char* suffix)
{
    const char* entries = strstr(json, "\"series\":[");
    char key[200];
    snprintf(key, sizeof key, "\"name\":\"gpu.0.%s\"", suffix);
    return entries ? strstr(entries, key) : NULL;
}
static int values(const char* entry, const char* column, double* out, int capacity)
{
    if (!entry) return 0;
    const char* begin = strstr(entry, column);
    const char* end = strchr(entry, '}');
    if (!begin || !end || begin > end) return 0;
    begin += strlen(column);
    int n = 0;
    while (*begin != ']' && n < capacity)
    {
        char* next;
        out[n++] = strtod(begin, &next);
        if (next == begin) return -1;
        begin = next;
        if (*begin == ',') ++begin;
    }
    return n;
}

int main(int argc, char** argv)
{
    const bool disabled = argc > 1 && strcmp(argv[1], "--disabled") == 0;
    const bool defaults = argc > 1 && strcmp(argv[1], "--defaults") == 0;
    const bool stall = argc > 1 && strcmp(argv[1], "--stall") == 0;
    const bool batch_error = argc > 1 && strcmp(argv[1], "--batch-error") == 0;
    const bool missing_fields = argc > 1 && strcmp(argv[1], "--missing-fields") == 0;
    const bool cadence = argc > 1 && strcmp(argv[1], "--cadence") == 0;
    const bool rate_cap = argc > 1 && strcmp(argv[1], "--rate-cap") == 0;
    /* Keep fixture counters alive across the collector's dlclose(). */
    void* library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    CHECK(library);
    unsigned int (*calls)(void) = dlsym(library, "fixture_telemetry_calls");
    unsigned int (*reason_calls)(void) = dlsym(library, "fixture_reason_calls");
    unsigned int (*memory_calls)(void) = dlsym(library, "fixture_memory_temperature_calls");
    unsigned int (*fast_calls)(void) = dlsym(library, "fixture_memory_ticks");
    CHECK(calls && reason_calls && memory_calls && fast_calls);
    if (batch_error)
    {
        void (*fail)(void) = dlsym(library, "fixture_fail_next_fields");
        CHECK(fail);
        fail();
    }
    ovpc_config_entry_t entries[] = {
        ovpc_config_entry_sample_hz(stall ? 10 : cadence ? 7 : rate_cap ? 20 : 100),
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPM, false),
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        /* The numeric key 1 is OVPC_CONFIG_GPU_TELEMETRY_HZ. */
        ovpc_config_entry_double((ovpc_config_double_t)1, disabled ? 0 : stall ? 10 : cadence ? 2 : rate_cap ? 100 : 20),
        ovpc_config_entry_metric((ovpc_string_t){"gpu.clock_events.hw_*", 21}, true),
    };
    /* Explicit metric rules now override legacy rate defaults. The disabled
     * case tests the legacy zero rate alone, without an explicit re-enable. */
    ovpc_config_t config = {entries, sizeof entries / sizeof entries[0] - ((defaults || disabled) ? 1u : 0u)};
    CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    if (stall)
    {
        void (*hold)(void) = dlsym(library, "fixture_hold_next_memory");
        int (*waiting)(void) = dlsym(library, "fixture_memory_waiting");
        void (*release)(void) = dlsym(library, "fixture_release_memory");
        CHECK(hold && waiting && release);
        const struct timespec poll = {.tv_nsec = 1000000};
        for (int i = 0; !reason_calls() && i < 2000; ++i) nanosleep(&poll, NULL);
        CHECK(reason_calls());
        hold();
        for (int i = 0; !waiting() && i < 2000; ++i) nanosleep(&poll, NULL);
        CHECK(waiting());
        const struct timespec delay = {.tv_nsec = 350000000};
        nanosleep(&delay, NULL);
        release();
    }
    const struct timespec pause = {.tv_sec = cadence ? 2 : 0, .tv_nsec = 360000000};
    nanosleep(&pause, NULL);
    const size_t size = ovpc_run_json(NULL, 0, 0);
    char* json = malloc(size + 32768);
    CHECK(json);
    ovpc_run_json(json, size + 32768, 0);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);

    if (defaults)
    {
        CHECK(series(json, "clock_events.reasons_mask") != NULL);
        CHECK(series(json, "clock_events.sw_thermal_s") != NULL);
        CHECK(series(json, "clock_events.hw_thermal_s") == NULL);
        CHECK(series(json, "clock_events.hw_thermal_s.nvml_status_code") == NULL);
        CHECK(series(json, "clock_events.hw_power_brake_s") == NULL);
    }
    else if (disabled)
    {
        CHECK(calls() == 0);
        CHECK(series(json, "clock_events.reasons_mask") == NULL);
    }
    else
    {
        double v[512], t[512];
        const char* mask = series(json, "clock_events.reasons_mask");
        const int n = values(mask, "\"v\":[", v, 512);
        CHECK(n >= 3);
        CHECK(values(mask, "\"t\":[", t, 512) == n);
        CHECK(v[0] == nvmlClocksEventReasonGpuIdle &&
              v[1] == (nvmlClocksEventReasonSwPowerCap | nvmlClocksEventReasonSwThermalSlowdown) &&
              v[2] == nvmlClocksEventReasonNone);
        for (int i = 1; i < n; ++i) CHECK(t[i] > t[i - 1]);
        if (stall)
        {
            for (int i = 1; i < n; ++i) CHECK(t[i] - t[i - 1] > 0.025);
        }
        else if (!rate_cap) CHECK(reason_calls() * 2 < fast_calls());
        if (cadence)
        {
            CHECK(n >= 4 && n <= 6);
            for (int i = 1; i < n; ++i) CHECK(t[i] - t[i - 1] > 0.3 && t[i] - t[i - 1] < 0.7);
        }
        if (rate_cap)
        {
            CHECK(n >= 5 && n <= 9);
            CHECK(strstr(json, "\"gpu_telemetry_hz\":20"));
        }
        CHECK(memory_calls() == (missing_fields ? 0u : 1u));
        CHECK(values(series(json, "temperature_c"), "\"v\":[", v, 512) >= 3 && v[0] == 61);
        CHECK(strstr(json, "\"supported_reasons_mask\":511"));
        if (missing_fields)
        {
            CHECK(series(json, "clock_events.sw_power_cap_s") == NULL);
            CHECK(series(json, "clock_events.sw_power_cap_s.nvml_timestamp_us") == NULL);
            CHECK(values(series(json, "clock_events.sw_power_cap_s.nvml_status_code"), "\"v\":[", v, 512) == 1 && v[0] == -1);
        }
        else if (batch_error)
        {
            CHECK(values(series(json, "clock_events.sw_power_cap_s.nvml_status_code"), "\"v\":[", v, 512) >= 3);
            CHECK(v[0] == NVML_ERROR_UNKNOWN && v[1] == NVML_SUCCESS && v[2] == NVML_SUCCESS);
            CHECK(values(series(json, "clock_events.sw_power_cap_s"), "\"v\":[", v, 512) >= 2);
            CHECK(v[0] == 2.125 && v[1] == 0.5);
            CHECK(values(series(json, "clock_events.sw_power_cap_s.nvml_timestamp_us"), "\"v\":[", v, 512) >= 2);
            CHECK(v[0] == 1700000000050000.0);
        }
        else
        {
            const char* cumulative = series(json, "clock_events.sw_power_cap_s");
            CHECK(values(cumulative, "\"v\":[", v, 512) >= 3);
            CHECK(v[0] == 2 && v[1] == 2.125 && v[2] == 0.5);
            CHECK(values(series(json, "clock_events.sw_power_cap_s.nvml_timestamp_us"), "\"v\":[", v, 512) >= 3);
            CHECK(v[0] == 1700000000000000.0);
            CHECK(values(series(json, "clock_events.hw_thermal_s.nvml_status_code"), "\"v\":[", v, 512) >= 3);
            CHECK(v[0] == NVML_SUCCESS && v[1] == NVML_ERROR_UNKNOWN && v[2] == NVML_SUCCESS);
            CHECK(values(series(json, "clock_events.hw_thermal_s.nvml_timestamp_us"), "\"v\":[", v, 512) >= 3);
            CHECK(v[1] == 1700000000050000.0); /* Error timestamps are raw data too. */
            CHECK(series(json, "memory.temperature_c") == NULL);
            CHECK(values(series(json, "memory.temperature_c.nvml_status_code"), "\"v\":[", v, 512) == 1 && v[0] == NVML_ERROR_NOT_SUPPORTED);
            CHECK(values(series(json, "memory.temperature_c.nvml_timestamp_us"), "\"v\":[", v, 512) == 1);
            CHECK(v[0] == 1700000000000000.0);
        }
    }
    if (getenv("OVPC_TEST_DUMP_JSON")) puts(json);
    free(json);
    dlclose(library);
    return 0;
}
