/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Public ABI tests use the documented blob layout, including with old headers.
 * Fake NVML counts actual queries independently of exported sample counts. */
#include <nvml.h>
#include <ovperf_collector/ovperf_collector_config.h>
#include "../src/ovpc_internal.h"
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)
typedef struct { ovpc_string_t selector; uint32_t fields; bool enabled; double hz; } metric_rule;
#define RULE(name, flags, on, rate) {{name, sizeof(name)-1}, flags, on, rate}
static ovpc_config_entry_t rate_entry(const metric_rule* rule)
{
    ovpc_config_entry_t entry = {0};
    entry.key_type = OVPC_CONFIG_KEY_TYPE_BLOB;
    entry.key.blob_key = (ovpc_config_blob_t)0;
    entry.value.blob_value.data = rule;
    entry.value.blob_value.size = sizeof *rule;
    return entry;
}
static int samples(const char* json, const char* name, double min_gap)
{
    const char* series = strstr(json, "\"series\":[");
    char key[256];
    snprintf(key, sizeof key, "\"name\":\"%s\"", name);
    const char* found = series ? strstr(series, key) : NULL;
    if (!found) return 0;
    const char* t = strstr(found, "\"t\":[");
    if (!t) return -1;
    t += 5;
    int n = 0;
    double prev = -INFINITY;
    while (*t != ']')
    {
        char* end;
        const double now = strtod(t, &end);
        if (end == t || now - prev < min_gap) return -1;
        prev = now;
        ++n;
        t = end;
        if (*t == ',') ++t;
    }
    return n;
}

static int gpm_mixed(void)
{
    setenv("OVPC_FAKE_GPM_FAILED_METRIC", "-1", 1);
    ovpc_metric_rule_t rules[] = {
        RULE("gpu.sm_occupancy_ratio", 3, true, 7),
        RULE("gpu.graphics_util_ratio", 3, true, 2),
    };
    ovpc_config_entry_t entries[] = {
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPM, true),
        ovpc_config_entry_metric((ovpc_string_t){"*",1}, false),
        ovpc_config_entry_metric_rule(&rules[0]),
        ovpc_config_entry_metric_rule(&rules[1]),
    };
    ovpc_config_t config = {entries, sizeof entries / sizeof entries[0]};
    CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    const struct timespec pause = {.tv_sec = 2, .tv_nsec = 350000000};
    nanosleep(&pause, NULL);
    const size_t size = ovpc_run_json(NULL, 0, 0);
    char* json = malloc(size + 32768);
    CHECK(json);
    ovpc_run_json(json, size + 32768, 0);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    const int fast = samples(json, "gpu.0.sm_occupancy_ratio", 0.08);
    const int slow = samples(json, "gpu.0.graphics_util_ratio", 0.25);
    CHECK(fast >= 14 && fast <= 17);
    CHECK(slow >= 4 && slow <= 5);
    free(json);
    return 0;
}

static int ratio_intervals(void)
{
    ovpc_proc_sampler* proc = ovpc_proc_open_selected(OVPC_SOURCE_PROC_STAT);
    CHECK(proc);
    ovpc_proc_sample first, fast, last;
    ovpc_proc_read_selected(proc, 10, OVPC_SOURCE_PROC_STAT, true, false, &first);
    CHECK(first.has_cpu_seconds && !first.has_cpu);
    /* Ensure the proc CPU counters move. This is a unit assertion of the
     * integration interval, not a performance benchmark. */
    struct timespec begin, now;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &begin);
    do { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now); }
    while ((now.tv_sec - begin.tv_sec) + (now.tv_nsec - begin.tv_nsec) / 1e9 < 0.04);
    ovpc_proc_read_selected(proc, 20, OVPC_SOURCE_PROC_STAT, false, false, &fast);
    CHECK(fast.has_cpu_seconds && !fast.has_cpu);
    ovpc_proc_read_selected(proc, 30, OVPC_SOURCE_PROC_STAT, true, false, &last);
    CHECK(last.has_cpu);
    const double delta = last.cpu_user_seconds + last.cpu_system_seconds
                         - first.cpu_user_seconds - first.cpu_system_seconds;
    CHECK(delta > 0.0);
    CHECK(fabs(last.cpu_process_ratio * 20.0 * ovpc_effective_cores() - delta) < 1e-8);
    ovpc_proc_close(proc);
    return 0;
}
int main(int argc, char** argv)
{
    CHECK(argc == 2);
    if (!strcmp(argv[1], "ratio")) return ratio_intervals();
    if (!strcmp(argv[1], "gpm")) return gpm_mixed();
    if (!strcmp(argv[1], "defaults"))
    {
        size_t n = ovpc_metric_catalog_json(NULL, 0);
        char* catalog = malloc(n + 1);
        CHECK(catalog);
        ovpc_metric_catalog_json(catalog, n + 1);
        CHECK(strstr(catalog, "\"default_hz\":10"));
        const char* slow = strstr(catalog, "\"name\":\"gpu.clock_events.hw_thermal_s\"");
        CHECK(slow && strstr(slow, "\"default_enabled\":false,\"default_hz\":1"));
        free(catalog);
        return 0;
    }
    const bool invalid = !strcmp(argv[1], "invalid");
    metric_rule rules[] = {
        RULE("*", 1, false, 0),
        RULE("gpu.utilization_ratio", 3, true, 20),
        RULE("gpu.memory_utilization_ratio", 3, true, 2),
        RULE("gpu.clock_sm_mhz", 3, true, 7),
        RULE("gpu.clock_events.hw_thermal_s", 1, true, 0),
        RULE("gpu.clock_events.sw_thermal_s", 3, true, 2),
        RULE("process.memory.rss_bytes", 3, true, 0.5),
        RULE("gpu.memory.used_bytes", 3, true, 2),
        RULE("gpu.memory.residual_bytes", 3, true, 4),
    };
    ovpc_config_entry_t entries[12] = {
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPM, false),
        ovpc_config_entry_sample_hz(1), /* Explicit rates are not capped here. */
    };
    for (size_t i = 0; i < sizeof rules / sizeof rules[0]; ++i) entries[i + 3] = rate_entry(&rules[i]);
    ovpc_config_t config = {entries, 12};
    if (invalid)
    {
        const double bad[] = {0, -1, NAN, INFINITY, 1000.1};
        for (size_t i = 0; i < sizeof bad / sizeof bad[0]; ++i)
        {
            rules[1].hz = bad[i];
            CHECK(ovpc_initialize(&config).status == OVPC_API_ERROR_INVALID_ARGUMENT);
            CHECK(!ovpc_is_initialized());
        }
        rules[1].hz = 20;
        rules[1].fields = 8;
        CHECK(ovpc_initialize(&config).status == OVPC_API_ERROR_INVALID_ARGUMENT);
        rules[1].fields = 0;
        CHECK(ovpc_initialize(&config).status == OVPC_API_ERROR_INVALID_ARGUMENT);
        rules[1].fields = 3;
        entries[4].value.blob_value.size--;
        CHECK(ovpc_initialize(&config).status == OVPC_API_ERROR_INVALID_ARGUMENT);
        return 0;
    }
    void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    CHECK(lib);
    unsigned int (*util)(void) = dlsym(lib, "fixture_util_calls");
    unsigned int (*memory)(void) = dlsym(lib, "fixture_memory_ticks");
    unsigned int (*clock)(void) = dlsym(lib, "fixture_clock_queries");
    unsigned int (*fields)(unsigned int) = dlsym(lib, "fixture_field_queries");
    CHECK(util && memory && clock && fields);
    CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    const struct timespec pause = {.tv_sec = 1, .tv_nsec = 350000000};
    nanosleep(&pause, NULL);
    const size_t size = ovpc_run_json(NULL, 0, 0);
    char* json = malloc(size + 65536);
    CHECK(json);
    ovpc_run_json(json, size + 65536, 0);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    const int fast = samples(json, "gpu.0.utilization_ratio", 0.025);
    const int slow = samples(json, "gpu.0.memory_utilization_ratio", 0.35);
    const int clk = samples(json, "gpu.0.clock_sm_mhz", 0.08);
    CHECK(fast >= 23 && fast <= 29);
    CHECK(slow == 3 && clk >= 9 && clk <= 11);
    CHECK(samples(json, "gpu.0.clock_events.hw_thermal_s", 0.8) == 2);
    CHECK(samples(json, "gpu.0.clock_events.sw_thermal_s", 0.35) == 3);
    CHECK(samples(json, "gpu.0.clock_events.hw_thermal_s.nvml_status_code", 0.8) == 2);
    CHECK(samples(json, "process.memory.rss_bytes", 0) == 1);
    CHECK(samples(json, "gpu.0.memory.used_bytes", 0.35) == 3);
    CHECK(samples(json, "gpu.0.memory.residual_bytes", 0.15) == 6);
    CHECK(util() >= 24 && util() <= 30); /* One shared rates read, not 20 + 2 Hz. */
    CHECK(memory() >= 7 && memory() <= 8); /* 4 Hz residual source + static identity. */
    CHECK(clock() >= 9 && clock() <= 11);
    CHECK(fields(NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_THERM_SLOWDOWN) == 2 && fields(NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN) == 3 && fields(NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN) == 0);
    CHECK(strstr(json, "\"metric_config\":["));
    free(json);
    dlclose(lib);
    return 0;
}
