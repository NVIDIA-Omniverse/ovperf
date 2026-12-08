/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200809L
#include <ovperf_collector/ovperf_regions.h>
#include <ovperf_collector/ovperf_collector_config.h>
#include "../src/ovpc_internal.h"
#include "nvtx3/nvToolsExt.h"
#include <pthread.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
static _Thread_local int hold_start;
static int queried, release_query, replacing, replaced, domains, ended, destroyed;
static int storage[32];
static ovpc_region_t region;
static nvtxDomainHandle_t started_domain, ended_domain;
static ovpc_api_status_t stop_status, next_status;

static nvtxDomainHandle_t NVTX_API create_domain(const char* name)
{ (void)name; return (nvtxDomainHandle_t)&storage[domains++]; }
static void NVTX_API destroy_domain(nvtxDomainHandle_t domain)
{ (void)domain; ++destroyed; }
static nvtxRangeId_t NVTX_API start_range(nvtxDomainHandle_t domain, const nvtxEventAttributes_t* a)
{
    (void)a;
    started_domain = domain;
    if (hold_start)
    {
        pthread_mutex_lock(&lock);
        queried = 1;
        pthread_cond_broadcast(&changed);
        while (!release_query) pthread_cond_wait(&changed, &lock);
        pthread_mutex_unlock(&lock);
    }
    return 1;
}
static void NVTX_API end_range(nvtxDomainHandle_t domain, nvtxRangeId_t id)
{ (void)id; ended_domain = domain; ++ended; }

static ovpc_api_status_t initialize(const char* component)
{
    ovpc_config cfg = ovpc_config_default();
    cfg.collect_gpu = 0;
    cfg.nvtx = 1;
    cfg.component = component;
    return ovpc_initialize_struct(&cfg).status;
}

static void* begin_region(void* unused)
{
    (void)unused;
    hold_start = 1;
    region = ovpc_region_begin(0, "generation", OVPC_INSTRUMENT_NVTX, 0, 0);
    return NULL;
}

static void* replace_lifetime(void* unused)
{
    (void)unused;
    pthread_mutex_lock(&lock);
    replacing = 1;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
    stop_status = ovpc_shutdown().status;
    next_status = initialize("replacement");
    pthread_mutex_lock(&lock);
    replaced = 1;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
    return NULL;
}

int main(void)
{
    alarm(10);
    nvtxInitialize(NULL);
    NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).nvtxDomainCreateA_impl_fnptr = create_domain;
    NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).nvtxDomainDestroy_impl_fnptr = destroy_domain;
    NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).nvtxDomainRangeStartEx_impl_fnptr = start_range;
    NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).nvtxDomainRangeEnd_impl_fnptr = end_range;
    CHECK(initialize("original") == OVPC_API_SUCCESS);
    const uint32_t original_generation = ovpc_generation();
    pthread_t beginner, replacer;
    CHECK(pthread_create(&beginner, NULL, begin_region, NULL) == 0);
    pthread_mutex_lock(&lock);
    while (!queried) pthread_cond_wait(&changed, &lock);
    pthread_mutex_unlock(&lock);
    CHECK(pthread_create(&replacer, NULL, replace_lifetime, NULL) == 0);
    pthread_mutex_lock(&lock);
    while (!replacing) pthread_cond_wait(&changed, &lock);
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 1;
    int status = 0;
    while (!replaced && status == 0)
        status = pthread_cond_timedwait(&changed, &lock, &deadline);
    const int replaced_while_emitting = replaced;
    release_query = 1;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
    CHECK(pthread_join(beginner, NULL) == 0);
    CHECK(pthread_join(replacer, NULL) == 0);
    CHECK(stop_status == OVPC_API_SUCCESS && next_status == OVPC_API_SUCCESS);
    CHECK(replaced_while_emitting && !destroyed);
    CHECK(region.generation == original_generation);
    CHECK(started_domain == (nvtxDomainHandle_t)&storage[0]);
    (void)ovpc_region_end(&region);
    CHECK(ended == 0); /* A late old begin cannot become a new-generation range. */
    region = ovpc_region_begin(0, "current", OVPC_INSTRUMENT_NVTX, 0, 0);
    CHECK(region.generation == ovpc_generation());
    CHECK(started_domain == (nvtxDomainHandle_t)&storage[1]);
    (void)ovpc_region_end(&region);
    CHECK(ended == 1 && ended_domain == started_domain);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(!destroyed);
    return 0;
}
