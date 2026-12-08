/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Load lifecycle exports using their public types. ABI-compatible stand-ins
 * still produce incompatible function pointers under UBSan's function check.
 */
#ifndef OVPC_COLLECTION_CONTRACT_API_H
#define OVPC_COLLECTION_CONTRACT_API_H

#include <ovperf_collector/ovperf_collector_config.h>
#include "../src/ovpc_platform.h"
#ifndef _WIN32
#include <dlfcn.h>
#endif
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

typedef ovpc_snapshot_t contract_snapshot;
typedef ovpc_observation_t contract_observation;

enum { CONTRACT_LATEST = OVPC_SNAPSHOT_LATEST, CONTRACT_FRESH = OVPC_SNAPSHOT_FRESH };
typedef struct {
    ovpc_result_t (*start)(void);
    ovpc_result_t (*stop)(void);
    int (*initialized)(void);
    int (*collecting)(void);
    ovpc_result_t (*capture)(ovpc_snapshot_mode_t mode, contract_snapshot** out);
    size_t (*count)(const contract_snapshot* snapshot);
    const contract_observation* (*at)(const contract_snapshot* snapshot, size_t index);
    double (*time)(const contract_snapshot* snapshot);
    const char* (*json)(const contract_snapshot* snapshot);
    void (*destroy)(contract_snapshot* snapshot);
    double (*scope_end_elapsed)(uint64_t token);
} contract_api;

static inline int contract_load(contract_api* a)
{
#ifdef _WIN32
    HMODULE module = GetModuleHandleW(L"ovperf_collector.dll");
    CHECK(module);
#define LOAD(member, symbol) do { FARPROC address = GetProcAddress(module, symbol); CHECK(address); memcpy(&a->member, &address, sizeof address); } while (0)
#else
#define LOAD(member, symbol) do { a->member = dlsym(RTLD_DEFAULT, symbol); CHECK(a->member); } while (0)
#endif
    LOAD(start, "ovpc_start_collection");
    LOAD(stop, "ovpc_stop_collection");
    LOAD(initialized, "ovpc_is_initialized");
    LOAD(collecting, "ovpc_is_collecting");
    LOAD(capture, "ovpc_snapshot_capture");
    LOAD(count, "ovpc_snapshot_count");
    LOAD(at, "ovpc_snapshot_at");
    LOAD(time, "ovpc_snapshot_time");
    LOAD(json, "ovpc_snapshot_json");
    LOAD(destroy, "ovpc_snapshot_destroy");
    LOAD(scope_end_elapsed, "ovpc_scope_end_elapsed");
#undef LOAD
    return 0;
}

/* The collector's monotonic clock: Linux CLOCK_MONOTONIC, or on macOS the
 * sleep-excluding CLOCK_UPTIME_RAW rather than Darwin's CLOCK_MONOTONIC. */
static inline double contract_now(void)
{
    struct timespec t;
#ifdef __APPLE__
    clock_gettime(CLOCK_UPTIME_RAW, &t);
#else
    clock_gettime(CLOCK_MONOTONIC, &t);
#endif
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static inline void contract_pause(long nanoseconds)
{
#ifdef _WIN32
    Sleep((DWORD)((nanoseconds + 999999L) / 1000000L));
#else
    struct timespec delay = {.tv_sec = nanoseconds / 1000000000L,
                             .tv_nsec = nanoseconds % 1000000000L};
    while (nanosleep(&delay, &delay) != 0 && errno == EINTR) {}
#endif
}

static inline ovpc_result_t contract_initialize(const char* metric, bool gpu, bool gpm)
{
    ovpc_config_entry_t entries[] = {
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, gpu),
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPM, gpm),
        ovpc_config_entry_metric((ovpc_string_t){"*", 1}, false),
        ovpc_config_entry_metric((ovpc_string_t){metric, metric ? strlen(metric) : 0}, true)
    };
    const ovpc_config_t config = {entries, metric ? 5 : 4};
    return ovpc_initialize(&config);
}

static inline const contract_observation* contract_find(const contract_api* a,
                                                        const contract_snapshot* s,
                                                        const char* name)
{
    for (size_t i = 0; i < a->count(s); ++i)
    {
        const contract_observation* value = a->at(s, i);
        if (value && value->name && !strcmp(value->name, name)) return value;
    }
    return NULL;
}

static inline char* contract_run(void)
{
    const size_t required = ovpc_run_json(NULL, 0, 0);
    if (!required) return NULL;
    char* json = malloc(required + 65536);
    if (!json) return NULL;
    if (!ovpc_run_json(json, required + 65536, 0)) { free(json); return NULL; }
    return json;
}

static inline int contract_sample_count(const char* json, const char* name)
{
    const char* summary = strstr(json, "\"summary\":{");
    const char* end = summary ? strstr(summary, "\"series\":[") : NULL;
    char key[256];
    snprintf(key, sizeof key, "\"%s\":{\"n\":", name);
    const char* found = summary ? strstr(summary, key) : NULL;
    return found && (!end || found < end) ? atoi(found + strlen(key)) : 0;
}
#endif
