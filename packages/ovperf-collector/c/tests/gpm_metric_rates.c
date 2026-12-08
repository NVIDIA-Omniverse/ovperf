/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Timestamp-bearing fake GPM samples expose the actual integration interval.
 * These tests exercise the native collector, not a second scheduler model.
 */
#include <nvml.h>
#include <ovperf_collector/ovperf_collector_config.h>
#include "../src/ovpc_internal.h"
#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)

typedef struct {
    unsigned int (*samples)(void);
    unsigned int (*allocations)(void);
    unsigned int (*frees)(void);
    unsigned int (*live)(void);
    unsigned int (*peak)(void);
    unsigned int (*spacing_errors)(void);
    unsigned int (*pair_errors)(void);
    unsigned int (*duplicate_ids)(void);
    unsigned int (*queries)(void);
    unsigned int (*ids)(void);
    void (*fail_samples)(void);
} fixture_api;

static int load_fixture(void* library, fixture_api* f)
{
#define LOAD(member, name) do { f->member = dlsym(library, name); CHECK(f->member); } while (0)
    LOAD(samples, "fixture_gpm_sample_queries");
    LOAD(allocations, "fixture_gpm_allocation_count");
    LOAD(frees, "fixture_gpm_free_count");
    LOAD(live, "fixture_gpm_live_samples");
    LOAD(peak, "fixture_gpm_peak_samples");
    LOAD(spacing_errors, "fixture_gpm_spacing_errors");
    LOAD(pair_errors, "fixture_gpm_pair_errors");
    LOAD(duplicate_ids, "fixture_gpm_duplicate_ids");
    LOAD(queries, "fixture_gpm_queries");
    LOAD(ids, "fixture_gpm_ids");
    LOAD(fail_samples, "fixture_fail_gpm_samples");
#undef LOAD
    return 0;
}

typedef struct { int count; double t[64], v[64]; } series;

static int numbers(const char* start, const char* end, double* out)
{
    int count = 0;
    while (start < end && *start != ']')
    {
        if (count == 64) return -1;
        char* next;
        const double value = strtod(start, &next);
        if (next == start || next > end || !isfinite(value)) return -1;
        out[count++] = value;
        start = next;
        if (*start == ',') ++start;
    }
    return start < end && *start == ']' ? count : -1;
}

static int read_series(const char* json, const char* suffix, series* result)
{
    const char* all = strstr(json, "\"series\":[");
    char name[192];
    snprintf(name, sizeof name, "\"name\":\"gpu.0.%s\"", suffix);
    const char* entry = all ? strstr(all, name) : NULL;
    CHECK(entry);
    const char* end = strchr(entry, '}');
    const char* t = strstr(entry, "\"t\":[");
    const char* v = strstr(entry, "\"v\":[");
    CHECK(end && t && v && t < end && v < end);
    result->count = numbers(t + 5, end, result->t);
    CHECK(result->count > 0);
    CHECK(numbers(v + 5, end, result->v) == result->count);
    return 0;
}

static int interval_values(const series* s, double min_gap, double max_gap)
{
    for (int i = 0; i < s->count; ++i)
    {
        CHECK(s->v[i] > 0.100 && s->v[i] < max_gap);
        if (!i) continue;
        const double elapsed = s->t[i] - s->t[i - 1];
        CHECK(elapsed > min_gap && elapsed < max_gap);
        /* The fixture returns (sample2.time - sample1.time) * 100. The
         * exported ratio therefore identifies the actual source baseline.
         * A shared fast baseline or overwritten alias cannot satisfy this. */
        if (fabs(s->v[i] - elapsed) >= 0.020)
        {
            fprintf(stderr, "sample %d: source interval %.6f, output interval %.6f\n",
                    i, s->v[i], elapsed);
            return 1;
        }
    }
    return 0;
}

static void pause_for(long seconds, long nanoseconds)
{
    struct timespec delay = {.tv_sec = seconds, .tv_nsec = nanoseconds};
    while (nanosleep(&delay, &delay) != 0 && errno == EINTR) {}
}

static int no_leaks(const fixture_api* f)
{
    CHECK(f->allocations() > 0);
    CHECK(f->frees() == f->allocations());
    CHECK(f->live() == 0);
    return 0;
}

static int rates(const fixture_api* f, bool equal)
{
    static const char* names[] = {
        "gpu.utilization_ratio", "gpu.memory_utilization_ratio",
        "gpu.sm_occupancy_ratio", "gpu.graphics_util_ratio", "gpu.dram_bw_util_ratio"
    };
    ovpc_metric_rule_t rules[5];
    ovpc_config_entry_t entries[8] = {
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPM, true),
        ovpc_config_entry_string(OVPC_CONFIG_METRIC_DISABLE, (ovpc_string_t){"*", 1}),
    };
    const int rule_count = equal ? 5 : 2;
    for (int i = 0; i < rule_count; ++i)
    {
        const char* name = equal ? names[i] : names[i ? 4 : 1];
        rules[i] = (ovpc_metric_rule_t){
            {name, strlen(name)}, OVPC_METRIC_RULE_ENABLED, true, 0
        };
        if (!equal)
        {
            rules[i].fields |= OVPC_METRIC_RULE_HZ;
            rules[i].hz = i ? 2.0 : 7.0;
        }
        entries[3 + i] = ovpc_config_entry_metric_rule(&rules[i]);
    }
    const ovpc_config_t config = {entries, (size_t)(3 + rule_count)};
    CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    const uint64_t session = ovpc_session_begin("gpm metric rates");
    CHECK(session);
    pause_for(2, 300000000);
    ovpc_session_end(session);
    const size_t size = ovpc_run_json(NULL, 0, session);
    char* json = malloc(size + 65536);
    CHECK(json);
    ovpc_run_json(json, size + 65536, session);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);

    series fast, slow;
    CHECK(read_series(json, "memory_utilization_ratio", &fast) == 0);
    CHECK(read_series(json, "dram_bw_util_ratio", &slow) == 0);
    fprintf(stderr, "fast=%d slow=%d sample_reads=%u calculations=%u peak_handles=%u\n",
            fast.count, slow.count, f->samples(), f->queries(), f->peak());
    CHECK(f->spacing_errors() == 0);
    CHECK(f->pair_errors() == 0);
    CHECK(f->duplicate_ids() == 0);
    CHECK(no_leaks(f) == 0);
    if (equal)
    {
        CHECK(fast.count >= 8 && fast.count <= 23);
        CHECK(slow.count == fast.count);
        CHECK(f->peak() == 2); /* Native default rates share one pair. */
        CHECK(f->samples() == f->queries() + 1); /* One startup baseline. */
        CHECK(f->ids() == ((1u << NVML_GPM_METRIC_GRAPHICS_UTIL) | (1u << NVML_GPM_METRIC_SM_UTIL) | (1u << NVML_GPM_METRIC_SM_OCCUPANCY) | (1u << NVML_GPM_METRIC_DRAM_BW_UTIL)));
        CHECK(interval_values(&fast, 0.099, 0.40) == 0);
        for (int i = 0; i < fast.count; ++i)
        {
            CHECK(fast.t[i] == slow.t[i]);
            CHECK(fast.v[i] == slow.v[i]);
        }
    }
    else
    {
        CHECK(fast.count >= 13 && fast.count <= 17);
        /* The t=0 request waits for the first valid snapshot, followed by
         * the four periodic deadlines at 0.5, 1.0, 1.5 and 2.0 seconds. */
        CHECK(slow.count == 5);
        CHECK(f->peak() <= 3); /* Two prior baselines plus one current. */
        CHECK(f->samples() <= (unsigned int)fast.count + 2);
        CHECK(f->queries() > f->samples()); /* Reuse snapshots across groups. */
        CHECK(f->ids() == (1u << NVML_GPM_METRIC_DRAM_BW_UTIL)); /* Both logical aliases share DRAM id. */
        CHECK(interval_values(&fast, 0.100, 0.35) == 0);
        CHECK(interval_values(&slow, 0.30, 0.75) == 0);
    }
    free(json);
    return 0;
}

static int failure_cleanup(const fixture_api* f, bool allocation_failure)
{
    ovpc_metric_selection selected;
    ovpc_metrics_defaults(&selected, false);
    CHECK(ovpc_metrics_apply(&selected, (ovpc_string_t){"*", 1}, false));
    selected.enabled[OVPC_M_GPU_MEM_UTIL] = true;
    selected.hz[OVPC_M_GPU_MEM_UTIL] = 7;
    selected.enabled[OVPC_M_GPU_DRAM_BW] = true;
    selected.hz[OVPC_M_GPU_DRAM_BW] = 2;
    if (allocation_failure) CHECK(setenv("OVPC_FAKE_GPM_ALLOC_FAIL_AT", "2", 1) == 0);
    else CHECK(setenv("OVPC_FAKE_UTIL_TRANSIENT", "1", 1) == 0);
    ovpc_gpu* gpu = ovpc_gpu_open_selected(true, &selected);
    CHECK(gpu && ovpc_gpu_available(gpu) && ovpc_gpu_count(gpu) == 1);
    const ovpc_gpu_device* device = ovpc_gpu_device_at(gpu, 0);
    if (allocation_failure)
    {
        CHECK(!device->gpm);
        CHECK(f->allocations() == 1);
    }
    else
    {
        CHECK(device->gpm);
        f->fail_samples();
        pause_for(0, 150000000);
        ovpc_gpu_sample sample;
        ovpc_gpu_read(gpu, 0, 1.0, &sample);
        CHECK(!device->gpm);
        CHECK(sample.has_mem_util && fabs(sample.mem_util - 0.25) < 1e-12);
        CHECK(!sample.has_dram_bw_util);
    }
    ovpc_gpu_close(gpu);
    CHECK(no_leaks(f) == 0);
    return 0;
}

int main(int argc, char** argv)
{
    CHECK(argc == 2);
    CHECK(setenv("OVPC_FAKE_GPM_TIMESTAMPS", "1", 1) == 0);
    CHECK(unsetenv("OVPC_FAKE_GPM_FAILED_METRIC") == 0);
    CHECK(unsetenv("OVPC_FAKE_GPM_ALLOC_FAIL_AT") == 0);
    CHECK(unsetenv("OVPC_FAKE_UTIL_TRANSIENT") == 0);
    void* library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    CHECK(library);
    fixture_api f;
    CHECK(load_fixture(library, &f) == 0);
    int result;
    if (!strcmp(argv[1], "mixed")) result = rates(&f, false);
    else if (!strcmp(argv[1], "equal")) result = rates(&f, true);
    else if (!strcmp(argv[1], "alloc_failure")) result = failure_cleanup(&f, true);
    else if (!strcmp(argv[1], "sample_failure")) result = failure_cleanup(&f, false);
    else result = 1;
    dlclose(library);
    return result;
}
