/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200809L
#include <ovperf_collector/ovperf_collector.h>
#include "nvtx3/nvToolsExt.h"
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
static _Thread_local int holder;
static int held, released, forked, child_status = -1, nvtx_mode;

static void hold(void)
{
    if (!holder) return;
    pthread_mutex_lock(&lock);
    held = 1;
    pthread_cond_broadcast(&changed);
    while (!released) pthread_cond_wait(&changed, &lock);
    pthread_mutex_unlock(&lock);
}

static nvtxDomainHandle_t NVTX_API create_domain(const char* name)
{ (void)name; hold(); return NULL; }
typedef struct ovpc_gpu ovpc_gpu;
ovpc_gpu* __wrap_ovpc_gpu_open(_Bool want_gpm)
{ (void)want_gpm; hold(); return NULL; }

static ovpc_api_status_t initialize(void)
{
    ovpc_config config = ovpc_config_default();
    config.collect_gpu = 0;
    config.nvtx = 1;
    return ovpc_initialize_struct(&config).status;
}

static void* hold_auxiliary_lock(void* unused)
{
    (void)unused;
    holder = 1;
    if (nvtx_mode) (void)ovpc_nvtx_domain("held-registration");
    else (void)ovpc_hardware_info_json(NULL, 0);
    return NULL;
}

static void* fork_collector(void* unused)
{
    (void)unused;
    const pid_t child = fork();
    if (!child)
    {
        alarm(3);
        if (nvtx_mode)
        {
            if (initialize() != OVPC_API_SUCCESS) _exit(2);
            if (ovpc_shutdown().status != OVPC_API_SUCCESS) _exit(3);
        }
        else if (!ovpc_hardware_info_json(NULL, 0)) _exit(4);
        _exit(0);
    }
    pthread_mutex_lock(&lock);
    forked = 1;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
    if (child > 0) (void)waitpid(child, &child_status, 0);
    return NULL;
}

int main(int argc, char** argv)
{
    alarm(10);
    CHECK(argc == 2);
    nvtx_mode = !strcmp(argv[1], "nvtx");
    nvtxInitialize(NULL);
    NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).nvtxDomainCreateA_impl_fnptr = create_domain;
    if (nvtx_mode) CHECK(initialize() == OVPC_API_SUCCESS);
    pthread_t owner, forker;
    CHECK(pthread_create(&owner, NULL, hold_auxiliary_lock, NULL) == 0);
    pthread_mutex_lock(&lock);
    while (!held) pthread_cond_wait(&changed, &lock);
    pthread_mutex_unlock(&lock);
    CHECK(pthread_create(&forker, NULL, fork_collector, NULL) == 0);
    pthread_mutex_lock(&lock);
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 1;
    int status = 0;
    while (!forked && status == 0)
        status = pthread_cond_timedwait(&changed, &lock, &deadline);
    released = 1;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
    CHECK(pthread_join(owner, NULL) == 0);
    CHECK(pthread_join(forker, NULL) == 0);
    CHECK(child_status >= 0 && WIFEXITED(child_status) && WEXITSTATUS(child_status) == 0);
    if (nvtx_mode) CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}
