/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * OVPC_CONFIG_TARGET_PID observes another process: its RSS and its process
 * tree, not the caller's. Invalid, absent and conflicting targets are refused,
 * and shutdown returns the next initialization to observing the caller.
 */
#define _GNU_SOURCE
#include <ovperf_collector/ovperf_collector_config.h>

#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)

enum { CHILD_BYTES = 48 << 20, GRANDCHILD_BYTES = 32 << 20 };

/* Keeps the compiler from eliding allocations nothing else reads. */
static char* volatile resident;

/* Touches every page so the allocation is resident, then waits to be killed. */
static void hold(size_t bytes)
{
    prctl(PR_SET_PDEATHSIG, SIGKILL);
    char* memory = malloc(bytes);
    if (!memory) _exit(1);
    memset(memory, 1, bytes);
    resident = memory;
    for (;;) pause();
}

static char* snapshot_json(void)
{
    size_t cap = ovpc_run_json(NULL, 0, 0);
    if (!cap) return NULL;
    for (int attempt = 0; attempt < 8; ++attempt)
    {
        cap += cap / 8 > 4096 ? cap / 8 : 4096;
        char* json = malloc(cap);
        if (!json) return NULL;
        const size_t needed = ovpc_run_json(json, cap, 0);
        if (needed < cap) return json;
        free(json);
        if (needed > cap) cap = needed;
    }
    return NULL;
}

/* The latest value of a named series in the run JSON, or -1 when absent. */
static double latest(const char* json, const char* name)
{
    char key[96];
    snprintf(key, sizeof key, "\"name\":\"%s\"", name);
    const char* series = strstr(json, "\"series\":[");
    const char* entry = series ? strstr(series, key) : NULL;
    const char* values = entry ? strstr(entry, "\"v\":[") : NULL;
    if (!values || values[5] == ']') return -1.0;
    const char* end = strchr(values, ']');
    const char* last = end;
    while (last > values + 5 && last[-1] != ',' && last[-1] != '[') --last;
    return strtod(last, NULL);
}

static ovpc_api_status_t initialize(int64_t pid)
{
    const ovpc_config_entry_t entries[] = {
        ovpc_config_entry_sample_hz(100),
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, false),
        ovpc_config_entry_target_pid(pid),
        ovpc_config_entry_metric((ovpc_string_t){"*", 1}, false),
        ovpc_config_entry_metric((ovpc_string_t){"process.tree.*", 14}, true),
        ovpc_config_entry_metric((ovpc_string_t){"process.memory.rss_bytes", 24}, true),
    };
    const ovpc_config_t config = {entries, sizeof entries / sizeof entries[0]};
    return ovpc_initialize(&config).status;
}

int main(void)
{
    int ready[2];
    CHECK(pipe(ready) == 0);
    const pid_t target = fork();
    CHECK(target >= 0);
    if (target == 0)
    {
        close(ready[0]);
        prctl(PR_SET_PDEATHSIG, SIGKILL);
        setpgid(0, 0);
        if (fork() == 0) hold(GRANDCHILD_BYTES);
        char* memory = malloc(CHILD_BYTES);
        if (!memory) _exit(1);
        memset(memory, 1, CHILD_BYTES);
        resident = memory;
        if (write(ready[1], "1", 1) != 1) _exit(1);
        for (;;) pause();
    }
    close(ready[1]);
    char byte;
    CHECK(read(ready[0], &byte, 1) == 1);

    /* A reaped child is no longer observable. */
    const pid_t gone = fork();
    CHECK(gone >= 0);
    if (gone == 0) _exit(0);
    CHECK(waitpid(gone, NULL, 0) == gone);
    CHECK(initialize(gone) == OVPC_API_ERROR_INVALID_ARGUMENT);
    CHECK(initialize(-1) == OVPC_API_ERROR_INVALID_ARGUMENT);

    CHECK(initialize(target) == OVPC_API_SUCCESS);
    /* A second caller cannot redirect the running sampler. */
    CHECK(initialize(getpid()) == OVPC_API_ERROR_INVALID_ARGUMENT);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    const struct timespec pause_time = {.tv_nsec = 10000000};
    double tree = -1.0, processes = -1.0, rss = -1.0;
    for (int attempt = 0; attempt < 500 && (processes < 2 || tree < CHILD_BYTES + GRANDCHILD_BYTES); ++attempt)
    {
        nanosleep(&pause_time, NULL);
        char* json = snapshot_json();
        CHECK(json);
        tree = latest(json, "process.tree.rss_bytes");
        processes = latest(json, "process.tree.process_count");
        rss = latest(json, "process.memory.rss_bytes");
        char pid_field[32];
        snprintf(pid_field, sizeof pid_field, "\"pid\":%d", (int)target);
        CHECK(strstr(json, pid_field));
        free(json);
    }
    /* The target and its child, and nothing of the caller. The target's own RSS
     * excludes its child; sanitizer shadow memory rules out a fixed upper bound. */
    CHECK(processes == 2);
    CHECK(tree >= CHILD_BYTES + GRANDCHILD_BYTES);
    CHECK(rss >= CHILD_BYTES && tree - rss >= GRANDCHILD_BYTES);
    CHECK(ovpc_stop_collection().status == OVPC_API_SUCCESS);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);

    /* Shutdown restores the default subject. */
    CHECK(initialize(0) == OVPC_API_SUCCESS);
    char* json = snapshot_json();
    CHECK(json);
    char own[32];
    snprintf(own, sizeof own, "\"pid\":%d", (int)getpid());
    CHECK(strstr(json, own));
    free(json);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);

    kill(-target, SIGKILL);
    waitpid(target, NULL, 0);
    return 0;
}
