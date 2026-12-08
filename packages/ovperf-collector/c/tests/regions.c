/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200809L
#include <ovperf_collector/ovperf_regions.h>
#include <ovperf_collector/ovperf_collector_config.h>
#include <ovperf_collector/ovperf_timing.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)

#ifdef OVPC_TEST_NVTX_WRAP
static int nvtx_gate = 1, range_starts, range_ends, range_failures;
static uint64_t latest_range;
static uint32_t latest_domain, latest_color;
static char latest_name[128];
static double fake_seconds = 10;
static int fake_clock = 1, clock_reads;
double __real_ovpc_monotonic_seconds(void);
static _Thread_local int frozen_clock, frozen_reads;
int __real_clock_gettime(clockid_t clock_id, struct timespec* out);
int __wrap_clock_gettime(clockid_t clock_id, struct timespec* out)
{
    if (frozen_clock && clock_id == CLOCK_MONOTONIC)
    {
        ++frozen_reads;
        out->tv_sec = 10000000;
        out->tv_nsec = 6;
        return 0;
    }
    return __real_clock_gettime(clock_id, out);
}

int __wrap_ovpc_nvtx_enabled(void) { return ovpc_is_initialized() && nvtx_gate; }
uint64_t __wrap_ovpc_nvtx_range_start(uint32_t domain, const char* name,
                                    ovpc_payload payload, uint32_t color)
{
    (void)payload;
    ++range_starts;
    latest_domain = domain;
    latest_color = color;
    snprintf(latest_name, sizeof latest_name, "%s", name ? name : "<null>");
    return ++latest_range;
}
void __wrap_ovpc_nvtx_range_end(uint32_t domain, uint64_t range)
{
    if (!range || range > latest_range || domain != latest_domain) ++range_failures;
    ++range_ends;
}
double __wrap_ovpc_monotonic_seconds(void)
{
    ++clock_reads;
    return fake_clock ? fake_seconds : __real_ovpc_monotonic_seconds();
}
#endif

static void pass_time(void)
{
#ifdef OVPC_TEST_NVTX_WRAP
    if (fake_clock) { fake_seconds += 1; return; }
#endif
    double begin = ovpc_monotonic_seconds();
    while (ovpc_monotonic_seconds() - begin < 0.001) {}
}

static int initialize(void)
{
    ovpc_config_entry_t entries[] = {
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, false),
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_metric((ovpc_string_t){ "*", 1 }, false)
    };
    ovpc_config_t config = { entries, 3 };
    CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
    return 0;
}

static int sample_count(const char* name)
{
    size_t required = ovpc_run_json(NULL, 0, 0);
    char* json = malloc(required + 1);
    if (!json || !ovpc_run_json(json, required + 1, 0)) { free(json); return -1; }
    char key[256];
    snprintf(key, sizeof key, "\"scope.%s.duration_ms\":{\"n\":", name);
    const char* summary = strstr(json, "\"summary\":{");
    const char* found = summary ? strstr(summary, key) : NULL;
    int count = found ? atoi(found + strlen(key)) : 0;
    free(json);
    return count;
}

static int no_initialization(ovpc_category_t category)
{
    CHECK(!ovpc_is_initialized());
    CHECK(ovpc_region_enabled_modes(category, OVPC_INSTRUMENT_ALL) == OVPC_INSTRUMENT_TIMING);
    CHECK(ovpc_region_enabled_modes(category, UINT32_MAX) == 0);
    CHECK(ovpc_region_enabled_modes(-1, OVPC_INSTRUMENT_ALL) == 0);
    CHECK(isnan(ovpc_region_end(NULL)));
    ovpc_region_t timer = ovpc_region_begin(category, NULL, OVPC_INSTRUMENT_TIMING, 0, 0);
    pass_time();
    double elapsed = ovpc_region_end(&timer);
    CHECK(isfinite(elapsed) && elapsed > 0);
#ifdef OVPC_TEST_NVTX_WRAP
    CHECK(elapsed == 1);
    ovpc_region_t backwards = ovpc_region_begin(category, NULL, OVPC_INSTRUMENT_TIMING, 0, 0);
    fake_seconds -= 1;
    CHECK(isnan(ovpc_region_end(&backwards)));
    ovpc_region_t failed = ovpc_region_begin(category, NULL, OVPC_INSTRUMENT_TIMING, 0, 0);
    fake_seconds = NAN;
    CHECK(isnan(ovpc_region_end(&failed)));
    fake_seconds = 20;
    fake_clock = 0;
#endif
    CHECK(ovpc_region_end(&timer) == elapsed);
    CHECK(!timer.active && !timer.scope && !timer.range);
    CHECK(!ovpc_is_initialized());
    return 0;
}

static int combinations(ovpc_category_t category)
{
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    for (uint32_t requested = 0; requested < 8; ++requested)
    {
        char name[32];
        snprintf(name, sizeof name, "combination_%u", requested);
        uint32_t expected = requested;
#ifndef OVPC_TEST_NVTX_WRAP
        expected &= ~OVPC_INSTRUMENT_NVTX;
#endif
        if (requested & OVPC_INSTRUMENT_RECORD) expected |= OVPC_INSTRUMENT_TIMING;
        CHECK(ovpc_region_enabled_modes(category, requested) == expected);
#ifdef OVPC_TEST_NVTX_WRAP
        int starts = range_starts, ends = range_ends;
#endif
        ovpc_region_t region = ovpc_region_begin(category, name, requested, 0, 0xFF123456u);
        CHECK(region.modes == expected);
        double elapsed = ovpc_region_end(&region);
        CHECK((expected & OVPC_INSTRUMENT_TIMING) ? isfinite(elapsed) : isnan(elapsed));
        CHECK(sample_count(name) == ((requested & OVPC_INSTRUMENT_RECORD) ? 1 : 0));
        if (requested & OVPC_INSTRUMENT_RECORD)
        {
            char metric[128];
            snprintf(metric, sizeof metric, "scope.%s.duration_ms", name);
            CHECK(ovpc_last(ovpc_metric(metric, "ms")) == elapsed * 1000.0);
        }
        if (isfinite(elapsed)) CHECK(ovpc_region_end(&region) == elapsed);
        else CHECK(isnan(ovpc_region_end(&region)));
#ifdef OVPC_TEST_NVTX_WRAP
        CHECK(range_starts - starts == ((requested & OVPC_INSTRUMENT_NVTX) ? 1 : 0));
        CHECK(range_ends - ends == range_starts - starts);
        if (requested & OVPC_INSTRUMENT_NVTX)
        {
            CHECK(!strcmp(latest_name, name));
            CHECK(latest_color == 0xFF123456u);
        }
#endif
    }
    return 0;
}

static int filters_and_macros(ovpc_category_t category)
{
    int names = 0, categories = 0, modes = 0;
    CHECK(ovpc_category_set_filter(7, "", NULL).status == OVPC_API_SUCCESS);
    OVPC_REGION_BEGIN(disabled, (++categories, category), (++modes, 7), (++names, "disabled"));
    CHECK(names == 0 && categories == 1 && modes == 1);
    CHECK(isnan(OVPC_REGION_END(disabled)));
    CHECK(sample_count("disabled") == 0);
    CHECK(ovpc_category_set_filter(7, NULL, NULL).status == OVPC_API_SUCCESS);
    OVPC_FUNCTION_BEGIN(function, category, OVPC_INSTRUMENT_RECORD);
    CHECK(isfinite(OVPC_REGION_END(function)));
    CHECK(sample_count("filters_and_macros") == 1);

    ovpc_region_t active = ovpc_region_begin(category, "active_before_filter", 7, 0, 0);
#ifdef OVPC_TEST_NVTX_WRAP
    int ends = range_ends;
#endif
    CHECK(ovpc_category_set_filter(7, "", NULL).status == OVPC_API_SUCCESS);
    CHECK(isfinite(ovpc_region_end(&active)));
    CHECK(sample_count("active_before_filter") == 1);
#ifdef OVPC_TEST_NVTX_WRAP
    CHECK(range_ends == ends + 1);
#endif
    CHECK(ovpc_category_set_filter(7, NULL, NULL).status == OVPC_API_SUCCESS);
    CHECK(ovpc_category_set_filter(OVPC_INSTRUMENT_NVTX, "library.A,library.B,library.D",
                                   "library.A.io").status == OVPC_API_SUCCESS);
    const char* libraries[] = { "library.A", "library.B", "library.C", "library.D",
                                "library.A.io", "library.A.physics", "library.AA" };
    for (size_t i = 0; i < sizeof libraries / sizeof libraries[0]; ++i)
    {
        ovpc_category_t library = ovpc_category_register(libraries[i]);
        ovpc_region_t region = ovpc_region_begin(library, libraries[i], 7, 0, 0);
#ifdef OVPC_TEST_NVTX_WRAP
        CHECK(!!region.range == (i == 0 || i == 1 || i == 3 || i == 5));
#else
        CHECK(!region.range);
#endif
        CHECK(isfinite(ovpc_region_end(&region)));
        CHECK(sample_count(libraries[i]) == 1);
    }
    CHECK(ovpc_category_set_filter(7, NULL, NULL).status == OVPC_API_SUCCESS);
    return 0;
}

static int lifecycle(ovpc_category_t category)
{
    ovpc_region_t stopped = ovpc_region_begin(category, "stopped", 7, 0, 0);
    CHECK(ovpc_stop_collection().status == OVPC_API_SUCCESS);
    pass_time();
    CHECK(ovpc_region_end(&stopped) > 0);
    CHECK(sample_count("stopped") == 0);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    ovpc_region_t old = ovpc_region_begin(category, "old_recording", 7, 0, 0);
    CHECK(ovpc_stop_collection().status == OVPC_API_SUCCESS);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    pass_time();
    CHECK(ovpc_region_end(&old) > 0);
    CHECK(sample_count("old_recording") == 0);
    ovpc_region_t current = ovpc_region_begin(category, "current_recording", 7, 0, 0);
    CHECK(isfinite(ovpc_region_end(&current)));
    CHECK(sample_count("current_recording") == 1);
    ovpc_region_t retired = ovpc_region_begin(category, "old_runtime", 7, 0, 0);
    CHECK(ovpc_stop_collection().status == OVPC_API_SUCCESS);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    pass_time();
    CHECK(initialize() == 0);
#ifdef OVPC_TEST_NVTX_WRAP
    int ends = range_ends;
#endif
    CHECK(ovpc_region_end(&retired) > 0);
#ifdef OVPC_TEST_NVTX_WRAP
    CHECK(range_ends == ends);
#endif
    CHECK(!ovpc_is_collecting());
    CHECK(sample_count("old_runtime") == 0);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int reusable_state(ovpc_category_t category)
{
    ovpc_region_t region;
    ovpc_region_begin_into(NULL, category, "null", 7, 0, 0);
#ifdef OVPC_TEST_NVTX_WRAP
    int reads = clock_reads;
#endif
    ovpc_region_begin_into(&region, category, "shared_start", OVPC_INSTRUMENT_RECORD, 0, 0);
    CHECK(region.scope && isfinite(region.started));
#ifdef OVPC_TEST_NVTX_WRAP
    CHECK(clock_reads == reads + 1);
#endif
    double elapsed = ovpc_region_end(&region);
    CHECK(isfinite(elapsed) && elapsed >= 0);
    CHECK(ovpc_last(ovpc_metric("scope.shared_start.duration_ms", "ms")) == elapsed * 1000.0);
    ovpc_region_begin_into(&region, category, "inactive", 0, 99, 123);
    CHECK(!region.active && !region.scope && !region.range && !region.modes);
    CHECK(isnan(region.elapsed) && isnan(ovpc_region_end(&region)));
    /* Invalid recording labels still return standalone fallback timing. */
    ovpc_region_begin_into(&region, category, NULL, OVPC_INSTRUMENT_RECORD, 0, 0);
    CHECK(region.active && !region.scope && region.modes == OVPC_INSTRUMENT_TIMING);
    CHECK(isfinite(ovpc_region_end(&region)));
    return 0;
}

#ifdef OVPC_TEST_NVTX_WRAP
static int shared_clock_rounding(ovpc_category_t category)
{
    /* Equal timestamps must produce zero, including at a rounding boundary. */
    frozen_clock = 1;
    frozen_reads = 0;
    ovpc_region_t region = ovpc_region_begin(category, "rounding", OVPC_INSTRUMENT_RECORD, 0, 0);
    CHECK(region.scope && frozen_reads == 1);
    double elapsed = ovpc_region_end(&region);
    CHECK(frozen_reads == 2);
    frozen_clock = 0;
    CHECK(elapsed == 0);
    CHECK(ovpc_last(ovpc_metric("scope.rounding.duration_ms", "ms")) == 0);
    CHECK(sample_count("rounding") == 1);
    return 0;
}
#endif

static int lazy_policy_changes(ovpc_category_t category)
{
    for (int stop = 0; stop < 2; ++stop)
    {
        for (uint32_t requested = OVPC_INSTRUMENT_RECORD;
             requested <= (OVPC_INSTRUMENT_RECORD | OVPC_INSTRUMENT_TIMING); ++requested)
        {
            ovpc_result_t changed;
            OVPC_REGION_BEGIN(region, category, requested,
                (changed = stop ? ovpc_stop_collection() :
                    ovpc_category_set_filter(OVPC_INSTRUMENT_RECORD, "", NULL), "changed_during_label"));
            CHECK(changed.status == OVPC_API_SUCCESS);
            CHECK(region.modes == (requested & OVPC_INSTRUMENT_TIMING));
            CHECK(isfinite(OVPC_REGION_END(region)) == !!(requested & OVPC_INSTRUMENT_TIMING));
            CHECK(sample_count("changed_during_label") == 0);
            CHECK(ovpc_category_set_filter(OVPC_INSTRUMENT_ALL, NULL, NULL).status == OVPC_API_SUCCESS);
            if (stop) CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
        }
    }
    return 0;
}

int main(void)
{
    ovpc_category_t category = ovpc_category_register("test.instrumentation");
    CHECK(category > 0);
    CHECK(no_initialization(category) == 0);
    CHECK(initialize() == 0);
    CHECK(!ovpc_is_collecting());
    ovpc_region_t annotation = ovpc_region_begin(category, "init_only", OVPC_INSTRUMENT_NVTX, 0, 0);
    CHECK(isnan(ovpc_region_end(&annotation)));
    CHECK(!ovpc_is_collecting() && sample_count("init_only") == 0);
#ifdef OVPC_TEST_NVTX_WRAP
    CHECK(range_starts == 1 && range_ends == 1);
#endif
    CHECK(combinations(category) == 0);
    CHECK(reusable_state(category) == 0);
#ifdef OVPC_TEST_NVTX_WRAP
    CHECK(shared_clock_rounding(category) == 0);
#endif
    CHECK(lazy_policy_changes(category) == 0);
    CHECK(filters_and_macros(category) == 0);
    CHECK(lifecycle(category) == 0);
#ifdef OVPC_TEST_NVTX_WRAP
    CHECK(range_failures == 0);
    /* One active range was retired by final shutdown, not ended in a new runtime. */
    CHECK(range_starts == range_ends + 1);
#endif
    return 0;
}
