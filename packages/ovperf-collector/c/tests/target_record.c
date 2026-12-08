/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * A target's allowance is its own and outlives it: effective and affinity
 * cores follow the target's mask, and stay as recorded once the target has
 * exited (when its PID no longer names it). Joining a targeted collector
 * without the same target is refused, out-of-range targets are rejected, and
 * a forked child observes itself. hardware_info may run on any thread while
 * the target changes; under TSan that must be race-free.
 */
#define _GNU_SOURCE
#include <ovperf_collector/ovperf_collector_config.h>

#include "ovpc_internal.h"

#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)

static ovpc_api_status_t initialize(bool with_target, int64_t pid)
{
    const ovpc_config_entry_t entries[] = {
        ovpc_config_entry_sample_hz(10),
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, false),
        ovpc_config_entry_target_pid(pid),
    };
    const ovpc_config_t config = {entries, sizeof entries / sizeof entries[0] - (with_target ? 0 : 1)};
    return ovpc_initialize(&config).status;
}

static atomic_bool g_reading = true;

/* What hardware_info reads, concurrently with initialize and shutdown. */
static void* read_allowance(void* unused)
{
    (void)unused;
    double sink = 0.0;
    while (atomic_load(&g_reading))
    {
        ovpc_cgroup cg;
        ovpc_cgroup_read(&cg);
        sink += ovpc_effective_cores() + ovpc_affinity_cores() + cg.cpu_quota_cores;
    }
    return sink < 0.0 ? &g_reading : NULL;
}

int main(void)
{
    cpu_set_t mine;
    CPU_ZERO(&mine);
    CHECK(sched_getaffinity(0, sizeof mine, &mine) == 0);
    int first = 0;
    while (!CPU_ISSET(first, &mine)) ++first;

    /* A target pinned to one CPU, unlike its observer. */
    int ready[2];
    CHECK(pipe(ready) == 0);
    const pid_t target = fork();
    CHECK(target >= 0);
    if (target == 0)
    {
        prctl(PR_SET_PDEATHSIG, SIGKILL);
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(first, &one);
        if (sched_setaffinity(0, sizeof one, &one) != 0 || write(ready[1], "1", 1) != 1) _exit(1);
        for (;;) pause();
    }
    char byte;
    CHECK(read(ready[0], &byte, 1) == 1);

    CHECK(initialize(true, (int64_t)INT_MAX + 1) == OVPC_API_ERROR_INVALID_ARGUMENT);
    CHECK(initialize(true, target) == OVPC_API_SUCCESS);
    CHECK(ovpc_proc_subject() == target);
    CHECK(ovpc_affinity_cores() == 1);
    CHECK(ovpc_effective_cores() <= 1.0);

    /* Joining observes the running subject or nothing: no target, or 0, is
     * the caller, which would otherwise receive the target's data as its own. */
    CHECK(initialize(false, 0) == OVPC_API_ERROR_INVALID_ARGUMENT);
    CHECK(initialize(true, 0) == OVPC_API_ERROR_INVALID_ARGUMENT);
    CHECK(initialize(true, getpid()) == OVPC_API_ERROR_INVALID_ARGUMENT);
    CHECK(initialize(true, target) == OVPC_API_ERROR_ALREADY_RUNNING);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);

    /* A forked child that never initialized observes itself, not the target. */
    const pid_t child = fork();
    CHECK(child >= 0);
    if (child == 0) _exit(ovpc_proc_subject() == getpid() ? 0 : 1);
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);

    /* After the target exits, its PID no longer resolves; the record stays the
     * target's rather than falling back to this host's online CPU count. */
    kill(target, SIGKILL);
    CHECK(waitpid(target, NULL, 0) == target);
    CHECK(ovpc_affinity_cores() == 1);
    CHECK(ovpc_effective_cores() <= 1.0);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);

    /* The target changes while another thread reads the allowance. */
    pthread_t reader;
    CHECK(pthread_create(&reader, NULL, read_allowance, NULL) == 0);
    for (int round = 0; round < 50; ++round)
    {
        CHECK(initialize(true, round % 2 ? getppid() : 0) == OVPC_API_SUCCESS);
        CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    }
    atomic_store(&g_reading, false);
    CHECK(pthread_join(reader, NULL) == 0);

    /* Shutdown returns to the caller's own allowance. */
    CHECK(initialize(false, 0) == OVPC_API_SUCCESS);
    CHECK(ovpc_affinity_cores() == CPU_COUNT(&mine));
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}
