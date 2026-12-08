/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Scope identity/lifetime contracts and a deterministic hot-path work budget.
 * Wrap registration rather than asserting a machine-dependent latency limit.
 */
#define _GNU_SOURCE
#include "collection_contract_api.h"
#include "../src/ovpc_internal.h"
#include <pthread.h>
#include <unistd.h>

static __thread unsigned registrations, name_lookups;

int32_t __real_ovpc_registry_slot_kind(ovpc_registry*, const char*, const char*, ovpc_metric_kind_t);
int32_t __wrap_ovpc_registry_slot_kind(ovpc_registry* r, const char* name,
                                     const char* unit, ovpc_metric_kind_t kind)
{
    ++registrations;
    return __real_ovpc_registry_slot_kind(r, name, unit, kind);
}

const char* __real_ovpc_registry_name(ovpc_registry*, int32_t);
const char* __wrap_ovpc_registry_name(ovpc_registry* r, int32_t slot)
{
    ++name_lookups;
    return __real_ovpc_registry_name(r, slot);
}

static int pair(const char* outer, const char* inner)
{
    const uint64_t a = ovpc_scope_begin(0, outer, 0, 0);
    const uint64_t b = ovpc_scope_begin(0, inner, 0, 0);
    CHECK(a && b && a != b);
    CHECK(isfinite(ovpc_scope_end_elapsed(b)));
    CHECK(isfinite(ovpc_scope_end_elapsed(a)));
    return 0;
}

static int counts(const char* first, int n_first, const char* second, int n_second)
{
    char* json = contract_run();
    CHECK(json && contract_sample_count(json, first) == n_first);
    CHECK(!second || contract_sample_count(json, second) == n_second);
    free(json);
    return 0;
}

static int repeated(void)
{
    CHECK(pair("outer", "inner") == 0);
    registrations = name_lookups = 0;
    for (int i = 0; i < 100; ++i)
    {
        /* Identity is string content, not the address of a caller's buffer. */
        char a[] = "outer", b[] = "inner";
        CHECK(pair(a, b) == 0);
    }
    fprintf(stderr, "warm scope registration calls=%u, name lookups=%u\n",
            registrations, name_lookups);
    CHECK(registrations == 0 && name_lookups == 0);
    CHECK(counts("scope.outer.duration_ms", 101, "scope.inner.duration_ms", 101) == 0);
    return 0;
}

static int names(void)
{
    /* Reusing and modifying one address must not reuse the wrong series. */
    char name[OVPC_NAME_MAX] = "same";
    for (int i = 0; i < 10; ++i)
    {
        strcpy(name, "same");
        const uint64_t a = ovpc_scope_begin(0, name, 0, 0);
        CHECK(a);
        strcpy(name, "diff");
        CHECK(isfinite(ovpc_scope_end_elapsed(a)));
        const uint64_t b = ovpc_scope_begin(0, name, 0, 0);
        CHECK(b && isfinite(ovpc_scope_end_elapsed(b)));
    }
    CHECK(counts("scope.same.duration_ms", 10, "scope.diff.duration_ms", 10) == 0);
    CHECK(pair("", "same.duration_ms") == 0);
    CHECK(pair("", "same.duration_ms") == 0);
    CHECK(counts("scope..duration_ms", 2, "scope.same.duration_ms.duration_ms", 2) == 0);

    const size_t max_name = OVPC_NAME_MAX - sizeof("scope..duration_ms");
    memset(name, 'x', max_name);
    name[max_name] = '\0';
    CHECK(pair(name, "inner") == 0);
    CHECK(pair(name, "inner") == 0);
    name[max_name] = 'x';
    name[max_name + 1] = '\0';
    CHECK(ovpc_scope_begin(0, name, 0, 0) == 0);
    CHECK(ovpc_scope_begin(0, NULL, 0, 0) == 0);
    name[max_name] = '\0';
    CHECK(pair(name, "inner") == 0);
    char key[OVPC_NAME_MAX];
    snprintf(key, sizeof key, "scope.%s.duration_ms", name);
    CHECK(counts(key, 3, NULL, 0) == 0);
    return 0;
}

static int lifecycle(void)
{
    CHECK(pair("repeat", "inner") == 0);
    const uint64_t old = ovpc_scope_begin(0, "repeat", 0, 0);
    CHECK(old);
    CHECK(ovpc_stop_collection().status == OVPC_API_SUCCESS);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    CHECK(isnan(ovpc_scope_end_elapsed(old)));
    CHECK(pair("repeat", "inner") == 0);
    CHECK(counts("scope.repeat.duration_ms", 1, "scope.inner.duration_ms", 1) == 0);

    for (int i = 0; i < 30; ++i)
    {
        CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
        CHECK(contract_initialize(NULL, false, false).status == OVPC_API_SUCCESS);
        /* Shift registry indices; a stale slot must not corrupt a new metric. */
        CHECK(ovpc_metric("unrelated", "count") >= 0);
        CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
        CHECK(pair("repeat", "inner") == 0);
        CHECK(counts("scope.repeat.duration_ms", 1, "unrelated", 0) == 0);
    }
    return 0;
}

enum { THREADS = 4, EPOCHS = 12, PAIRS = 50 };
static pthread_barrier_t ready, finished;

static void* worker(void* unused)
{
    (void)unused;
    for (int epoch = 0; epoch < EPOCHS; ++epoch)
    {
        pthread_barrier_wait(&ready);
        for (int i = 0; i < PAIRS; ++i)
            if (pair("shared", "inner")) abort();
        pthread_barrier_wait(&finished);
    }
    return NULL;
}

static int threads(void)
{
    pthread_t workers[THREADS];
    CHECK(pthread_barrier_init(&ready, NULL, THREADS + 1) == 0);
    CHECK(pthread_barrier_init(&finished, NULL, THREADS + 1) == 0);
    for (int i = 0; i < THREADS; ++i)
        CHECK(pthread_create(&workers[i], NULL, worker, NULL) == 0);
    for (int epoch = 0; epoch < EPOCHS; ++epoch)
    {
        if (epoch)
        {
            CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
            CHECK(contract_initialize(NULL, false, false).status == OVPC_API_SUCCESS);
            CHECK(ovpc_metric("different-first-slot", "count") >= 0);
            CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
        }
        pthread_barrier_wait(&ready);
        /* Export concurrently with the shared registrations and records. */
        char* json = contract_run();
        CHECK(json);
        free(json);
        pthread_barrier_wait(&finished);
        CHECK(counts("scope.shared.duration_ms", THREADS * PAIRS,
                     "scope.inner.duration_ms", THREADS * PAIRS) == 0);
    }
    for (int i = 0; i < THREADS; ++i) CHECK(pthread_join(workers[i], NULL) == 0);
    CHECK(pthread_barrier_destroy(&ready) == 0);
    CHECK(pthread_barrier_destroy(&finished) == 0);
    return 0;
}

int main(int argc, char** argv)
{
    alarm(12);
    CHECK(argc == 2);
    CHECK(contract_initialize(NULL, false, false).status == OVPC_API_SUCCESS);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    int result;
    if (!strcmp(argv[1], "repeated")) result = repeated();
    else if (!strcmp(argv[1], "names")) result = names();
    else if (!strcmp(argv[1], "lifecycle")) result = lifecycle();
    else if (!strcmp(argv[1], "threads")) result = threads();
    else return 2;
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return result;
}
