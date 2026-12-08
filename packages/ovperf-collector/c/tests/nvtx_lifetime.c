/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200809L
#include <ovperf_collector/ovperf_collector.h>
#include <ovperf_collector/ovperf_collector_config.h>
#include "nvtx3/nvToolsExt.h"
#include "nvtx3/nvToolsExtCounters.h"
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)

/* Inject the vendored dispatch table, not the collector wrapper: the actual
 * domain lookup and lifetime protection must execute in this regression. */
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
static int inside, release_call, stopping, stopped, destroyed_while_inside;
static int domain_storage;
static const char* operation;
static uint64_t sample_handle;
static ovpc_api_status_t shutdown_status;
static void hold_call(nvtxDomainHandle_t domain);

static nvtxDomainHandle_t NVTX_API fake_create(const char* name)
{
    if (!strcmp(name, "held-domain")) hold_call((nvtxDomainHandle_t)&domain_storage);
    return (nvtxDomainHandle_t)&domain_storage;
}

static void NVTX_API fake_destroy(nvtxDomainHandle_t domain)
{
    (void)domain;
    pthread_mutex_lock(&lock);
    if (inside && !release_call) destroyed_while_inside = 1;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
}

static void hold_call(nvtxDomainHandle_t domain)
{
    pthread_mutex_lock(&lock);
    if (domain != (nvtxDomainHandle_t)&domain_storage) destroyed_while_inside = 1;
    inside = 1;
    pthread_cond_broadcast(&changed);
    while (!release_call) pthread_cond_wait(&changed, &lock);
    pthread_mutex_unlock(&lock);
}

static void NVTX_API fake_mark(nvtxDomainHandle_t d, const nvtxEventAttributes_t* a)
{ (void)a; hold_call(d); }
static int NVTX_API fake_push(nvtxDomainHandle_t d, const nvtxEventAttributes_t* a)
{ (void)a; hold_call(d); return 1; }
static int NVTX_API fake_pop(nvtxDomainHandle_t d)
{ hold_call(d); return 0; }
static nvtxRangeId_t NVTX_API fake_start(nvtxDomainHandle_t d, const nvtxEventAttributes_t* a)
{ (void)a; hold_call(d); return 1; }
static void NVTX_API fake_end(nvtxDomainHandle_t d, nvtxRangeId_t id)
{ (void)id; hold_call(d); }
static uint64_t fake_counter(nvtxDomainHandle_t d, const nvtxCounterAttr_t* attr)
{ (void)attr; if (!strcmp(operation, "counter")) hold_call(d); return 1; }
static void fake_sample(nvtxDomainHandle_t d, uint64_t id, double value)
{ (void)id; (void)value; hold_call(d); }

static void* emit(void* unused)
{
    (void)unused;
    if (!strcmp(operation, "mark")) ovpc_nvtx_mark(0, "held", ovpc_payload_none(), 0);
    else if (!strcmp(operation, "push")) ovpc_nvtx_range_push(0, "held", ovpc_payload_none(), 0);
    else if (!strcmp(operation, "pop")) ovpc_nvtx_range_pop(0);
    else if (!strcmp(operation, "start")) (void)ovpc_nvtx_range_start(0, "held", ovpc_payload_none(), 0);
    else if (!strcmp(operation, "counter")) (void)ovpc_nvtx_counter(0, "held", "B");
    else if (!strcmp(operation, "sample")) ovpc_nvtx_counter_sample(0, sample_handle, 1.0);
    else if (!strcmp(operation, "domain")) (void)ovpc_nvtx_domain("held-domain");
    else ovpc_nvtx_range_end(0, 1);
    return NULL;
}

static void* shutdown_collector(void* unused)
{
    (void)unused;
    pthread_mutex_lock(&lock);
    stopping = 1;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
    shutdown_status = ovpc_shutdown().status;
    pthread_mutex_lock(&lock);
    stopped = 1;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
    return NULL;
}

int main(int argc, char** argv)
{
    alarm(10);
    CHECK(argc == 2);
    operation = argv[1];
    nvtxInitialize(NULL);
    NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).nvtxDomainCreateA_impl_fnptr = fake_create;
    NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).nvtxDomainDestroy_impl_fnptr = fake_destroy;
    NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).nvtxDomainMarkEx_impl_fnptr = fake_mark;
    NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).nvtxDomainRangePushEx_impl_fnptr = fake_push;
    NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).nvtxDomainRangePop_impl_fnptr = fake_pop;
    NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).nvtxDomainRangeStartEx_impl_fnptr = fake_start;
    NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).nvtxDomainRangeEnd_impl_fnptr = fake_end;
    NVTX_EXT_COUNTERS_VERSIONED_ID(nvtxExtCountersSlots)[NVTX3EXT_CBID_nvtxCounterRegister + 1] = (intptr_t)fake_counter;
    NVTX_EXT_COUNTERS_VERSIONED_ID(nvtxExtCountersSlots)[NVTX3EXT_CBID_nvtxCounterSampleFloat64 + 1] = (intptr_t)fake_sample;
    ovpc_config cfg = ovpc_config_default();
    cfg.collect_gpu = 0;
    cfg.nvtx = 1;
    CHECK(ovpc_initialize_struct(&cfg).status == OVPC_API_SUCCESS);
    if (!strcmp(operation, "sample")) sample_handle = ovpc_nvtx_counter(0, "sample", "B");
    pthread_t emitter, closer;
    CHECK(pthread_create(&emitter, NULL, emit, NULL) == 0);
    pthread_mutex_lock(&lock);
    while (!inside) pthread_cond_wait(&changed, &lock);
    pthread_mutex_unlock(&lock);
    CHECK(pthread_create(&closer, NULL, shutdown_collector, NULL) == 0);
    pthread_mutex_lock(&lock);
    while (!stopping) pthread_cond_wait(&changed, &lock);
    /* Emission and counter registration do not block shutdown. Only cold
     * domain registration holds the mutex protecting the slot map and cache. */
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 1;
    int wait_status = 0;
    while (!stopped && wait_status == 0)
        wait_status = pthread_cond_timedwait(&changed, &lock, &deadline);
    const int premature = stopped;
    release_call = 1;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
    CHECK(pthread_join(emitter, NULL) == 0);
    CHECK(pthread_join(closer, NULL) == 0);
    CHECK(shutdown_status == OVPC_API_SUCCESS);
    CHECK(!destroyed_while_inside);
    const int registration = !strcmp(operation, "domain");
    CHECK(registration ? (!premature && wait_status == ETIMEDOUT) : premature);
    return 0;
}
