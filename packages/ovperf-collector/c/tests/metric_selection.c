/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Assert selected output AND the absence of unused driver queries. */
#include <nvml.h>
#include <ovperf_collector/ovperf_collector_config.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <dirent.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)
#define RULE(name, enabled) ovpc_config_entry_metric((ovpc_string_t){name, strlen(name)}, enabled)
static const char* entry(const char* json, const char* name)
{
    const char* start = strstr(json, "\"series\":[");
    char key[220];
    snprintf(key, sizeof key, "\"name\":\"%s\"", name);
    return start ? strstr(start, key) : NULL;
}
static double first_value(const char* json, const char* name)
{
    const char* e = entry(json, name);
    const char* v = e ? strstr(e, "\"v\":[") : NULL;
    return v ? strtod(v + 5, NULL) : -1;
}
static double last_value(const char* json, const char* name)
{
    const char* e = entry(json, name);
    const char* v = e ? strstr(e, "\"v\":[") : NULL;
    if (!v) return -1;
    char* end;
    double value;
    v += 5;
    do { value = strtod(v, &end); v = end + 1; } while (*end == ',');
    return value;
}
static int held_process_files(void)
{
    DIR* dir = opendir("/proc/self/fd");
    if (!dir) return -1;
    int count = 0;
    struct dirent* de;
    char prefix[80];
    snprintf(prefix, sizeof prefix, "/proc/%d/", getpid());
    while ((de = readdir(dir)))
    {
        if (de->d_name[0] == '.') continue;
        char path[320], target[1024];
        snprintf(path, sizeof path, "/proc/self/fd/%s", de->d_name);
        const ssize_t n = readlink(path, target, sizeof target - 1);
        if (n < 0) continue;
        target[n] = '\0';
        if (strncmp(target, prefix, strlen(prefix)) != 0) continue;
        const char* file = target + strlen(prefix);
        if (!strcmp(file, "stat") || !strcmp(file, "statm") ||
            !strcmp(file, "status") || !strcmp(file, "io")) ++count;
    }
    closedir(dir);
    return count;
}

int main(int argc, char** argv)
{
    CHECK(argc == 2);
    const char* mode = argv[1];
    void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    CHECK(lib);
#define QUERY(var, symbol) unsigned int (*var)(void) = dlsym(lib, symbol); CHECK(var)
    QUERY(memory, "fixture_memory_ticks");
    QUERY(reasons, "fixture_reason_calls");
    QUERY(temperature, "fixture_temperature_calls");
    QUERY(threshold, "fixture_threshold_calls");
    QUERY(processes, "fixture_process_queries");
    QUERY(clock, "fixture_clock_queries");
    QUERY(util, "fixture_util_calls");
    QUERY(gpm, "fixture_gpm_queries");
    QUERY(gpm_support, "fixture_gpm_support_queries");
    QUERY(gpm_ids, "fixture_gpm_ids");
    QUERY(gpm_samples, "fixture_gpm_sample_queries");
    unsigned int (*fields)(unsigned int) = dlsym(lib, "fixture_field_queries");
    CHECK(fields);
    const char* selector = mode;
    if (!strcmp(mode, "reasons")) selector = "gpu.clock_events.reasons_mask";
    if (!strcmp(mode, "thermal")) selector = "gpu.clock_events.hw_thermal_s";
    if (!strcmp(mode, "brake")) selector = "gpu.clock_events.hw_power_brake_s";
    if (!strcmp(mode, "residual")) selector = "gpu.memory.residual_bytes";
    if (!strcmp(mode, "pid")) selector = "gpu.process.memory_bytes";
    if (!strcmp(mode, "gpm")) selector = "gpu.sm_occupancy_ratio";
    if (!strcmp(mode, "gpm_memory")) selector = "gpu.memory_utilization_ratio";
    if (!strcmp(mode, "gpm_dram")) selector = "gpu.dram_bw_util_ratio";
    if (!strcmp(mode, "gpm_fallback"))
    {
        selector = "gpu.utilization_ratio";
        setenv("OVPC_FAKE_GPM_FAILED_METRIC", "0", 1);
        setenv("OVPC_FAKE_UTIL_TRANSIENT", "1", 1);
    }
    if (!strcmp(mode, "system")) selector = "cpu.system.utilization_ratio";
    if (!strcmp(mode, "process")) selector = "cpu.process.utilization_ratio";
    if (!strcmp(mode, "rss")) selector = "process.memory.rss_bytes";
    if (!strcmp(mode, "none")) selector = "*";
    const bool defaults = !strcmp(mode, "defaults");
    ovpc_config_entry_t entries[] = {
        ovpc_config_entry_sample_hz(40),
        ovpc_config_entry_gpu_telemetry_hz(20),
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPM, !strncmp(mode, "gpm", 3)),
        RULE("*", false),
        RULE(selector, strcmp(mode, "none") != 0),
    };
    ovpc_config_t config = {entries, defaults ? 3 : sizeof entries / sizeof entries[0]};
    const ovpc_result_t status = ovpc_initialize(&config);
    if (!strcmp(mode, "unknown"))
    {
        CHECK(status.status == OVPC_API_ERROR_INVALID_ARGUMENT);
        CHECK(!ovpc_is_initialized() && memory() == 0);
        dlclose(lib);
        return 0;
    }
    CHECK(status.status == OVPC_API_SUCCESS);
    if (!strcmp(mode, "system") || selector[0] == 'g') CHECK(held_process_files() == 0);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    const struct timespec pause = {.tv_nsec = 360000000};
    nanosleep(&pause, NULL);
    if (!strcmp(mode, "gpm_fallback"))
    {
        /* Only the startup capability probe runs while GPM remains active. */
        CHECK(util() == 1 && gpm_ids() == (1u << NVML_GPM_METRIC_SM_UTIL));
        void (*fail_samples)(void) = dlsym(lib, "fixture_fail_gpm_samples");
        CHECK(fail_samples);
        fail_samples();
        nanosleep(&pause, NULL);
    }
    const uint64_t session = ovpc_session_begin("selected");
    ovpc_session_end(session);
    size_t size = ovpc_run_json(NULL, 0, 0);
    char* json = malloc(size + 32768);
    CHECK(json);
    ovpc_run_json(json, size + 32768, 0);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    if (!strcmp(mode, "defaults"))
    {
        CHECK(gpm_support() == 0 && gpm_samples() == 0 && gpm() == 0);
        CHECK(fields(NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_THERM_SLOWDOWN) == 0 && fields(NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN) == 0);
        CHECK(fields(NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN) > 0 && reasons() > 0);
    }
    else if (!strcmp(mode, "reasons") || !strcmp(mode, "thermal") || !strcmp(mode, "brake"))
    {
        CHECK(memory() == 1); /* static total-memory identity only */
        CHECK(temperature() == 0 && threshold() == 0 && util() == 0 && processes() == 0 && clock() == 0);
        CHECK(gpm_support() == 0 && gpm() == 0);
        CHECK(strstr(json, "\"gpm_supported\":null"));
        CHECK(fields(NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_POWER_CAP) == 0 && fields(NVML_FI_DEV_CLOCKS_EVENT_REASON_SYNC_BOOST) == 0 && fields(NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN) == 0 && fields(NVML_FI_DEV_MEMORY_TEMP) == 0);
        CHECK((fields(NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_THERM_SLOWDOWN) > 0) == !strcmp(mode, "thermal"));
        CHECK((fields(NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN) > 0) == !strcmp(mode, "brake"));
        CHECK((reasons() > 0) == !strcmp(mode, "reasons"));
        char name[200];
        snprintf(name, sizeof name, "gpu.0.%s", selector + 4);
        CHECK(entry(json, name));
        CHECK(!entry(json, "gpu.0.clock_sm_mhz"));
    }
    else if (!strcmp(mode, "residual"))
    {
        CHECK(memory() > 1 && processes() > 0);
        CHECK(first_value(json, "gpu.0.memory.residual_bytes") == 750);
        CHECK(!entry(json, "gpu.0.memory.used_bytes"));
        CHECK(!entry(json, "gpu.0.process.pid123.memory_bytes"));
    }
    else if (!strcmp(mode, "pid"))
    {
        CHECK(memory() == 1 && processes() > 0);
        CHECK(first_value(json, "gpu.0.process.pid123.memory_bytes") == 250);
        CHECK(!entry(json, "gpu.0.memory.attributed_bytes"));
    }
    else if (!strcmp(mode, "gpm"))
    {
        CHECK(gpm() > 0 && gpm_support() == 1 && gpm_ids() == (1u << NVML_GPM_METRIC_SM_OCCUPANCY));
        CHECK(util() == 0 && memory() == 1 && processes() == 0);
        CHECK(first_value(json, "gpu.0.sm_occupancy_ratio") == 0.3);
        CHECK(!entry(json, "gpu.0.utilization_ratio"));
    }
    else if (!strcmp(mode, "gpm_memory") || !strcmp(mode, "gpm_dram"))
    {
        CHECK(gpm() > 0 && gpm_support() == 1 && gpm_ids() == (1u << NVML_GPM_METRIC_DRAM_BW_UTIL));
        CHECK(util() == (!strcmp(mode, "gpm_memory") ? 1u : 0u));
        CHECK(memory() == 1 && processes() == 0);
        char name[200];
        snprintf(name, sizeof name, "gpu.0.%s", selector + 4);
        CHECK(first_value(json, name) == 0.25);
        CHECK(!entry(json, !strcmp(mode, "gpm_memory")
            ? "gpu.0.dram_bw_util_ratio" : "gpu.0.memory_utilization_ratio"));
    }
    else if (!strcmp(mode, "gpm_fallback"))
    {
        CHECK(util() > 1 && gpm_ids() == (1u << NVML_GPM_METRIC_SM_UTIL));
        CHECK(first_value(json, "gpu.0.utilization_ratio") == 0.2);
        CHECK(last_value(json, "gpu.0.utilization_ratio") == 0.4);
        CHECK(!entry(json, "gpu.0.nvml_utilization_ratio"));
        CHECK(!entry(json, "gpu.0.memory_utilization_ratio"));
    }
    else if (!strcmp(mode, "system"))
    {
        CHECK(first_value(json, selector) >= 0 && first_value(json, selector) <= 1);
        CHECK(!entry(json, "cpu.process.utilization_ratio"));
    }
    else if (!strcmp(mode, "process")) CHECK(first_value(json, selector) >= 0);
    else if (!strcmp(mode, "rss")) CHECK(first_value(json, selector) > 0);
    else if (!strcmp(mode, "none")) CHECK(strstr(json, "\"series\":[]"));
    if (selector[0] != 'g' && !defaults)
    {
        CHECK(memory() == 1 && gpm_support() == 0 && reasons() == 0);
        CHECK(strstr(json, "GPU-physical-0")); /* selection keeps hardware identity */
        CHECK(strstr(json, "\"gpm_supported\":null"));
    }
    if (getenv("OVPC_TEST_DUMP_JSON")) puts(json);
    free(json);
    dlclose(lib);
    return 0;
}
