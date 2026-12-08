/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Logical NVTX ownership without a profiler. Link the static core and wrap
 * ovpc_nvtx_enabled, ovpc_nvtx_session_push, ovpc_nvtx_range_push/pop.
 */
#define _GNU_SOURCE
#include "collection_contract_api.h"
#include <pthread.h>
#include <unistd.h>

static contract_api api;
static int pushes, pops;
static uint32_t last_push_domain, last_pop_domain, last_color;
static char last_name[160];
static ovpc_api_status_t stopped;

static void* stop_from_other_thread(void* unused)
{
    (void)unused;
    stopped = api.stop().status;
    return NULL;
}

int __wrap_ovpc_nvtx_enabled(void) { return 1; }
void __wrap_ovpc_nvtx_session_push(const char* name, uint64_t id)
{
    (void)name; (void)id;
    ++pushes;
}
void __wrap_ovpc_nvtx_range_push(uint32_t domain, const char* name, ovpc_payload payload,
                                uint32_t color)
{
    (void)payload;
    last_push_domain = domain;
    last_color = color;
    snprintf(last_name, sizeof last_name, "%s", name);
    ++pushes;
}
void __wrap_ovpc_nvtx_range_pop(uint32_t domain)
{
    last_pop_domain = domain;
    ++pops;
}

static int cached_scope(void)
{
    CHECK(contract_initialize(NULL, false, false).status == OVPC_API_SUCCESS);
    CHECK(api.start().status == OVPC_API_SUCCESS);
    for (uint32_t i = 0; i < 6; ++i)
    {
        char name[] = "cached";
        const int enabled = i % 2 == 0;
        const uint64_t scope = ovpc_scope_begin(i + 1, name, 100 + i, enabled);
        CHECK(scope);
        if (enabled)
        {
            CHECK(last_push_domain == i + 1 && last_color == 100 + i);
            CHECK(!strcmp(last_name, "cached"));
        }
        name[0] = 'x';
        CHECK(isfinite(api.scope_end_elapsed(scope)));
        if (enabled) CHECK(last_pop_domain == i + 1);
        CHECK(pushes == (int)i / 2 + 1 && pops == pushes);
    }
    char* run = contract_run();
    CHECK(run && contract_sample_count(run, "scope.cached.duration_ms") == 6);
    free(run);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int session_restart(void)
{
    CHECK(contract_initialize(NULL, false, false).status == OVPC_API_SUCCESS);
    CHECK(api.start().status == OVPC_API_SUCCESS);
    const uint64_t session = ovpc_session_begin("pending-window");
    CHECK(session && pushes == 1 && pops == 0);
    pthread_t stopper;
    CHECK(pthread_create(&stopper, NULL, stop_from_other_thread, NULL) == 0);
    CHECK(pthread_join(stopper, NULL) == 0);
    CHECK(stopped == OVPC_API_SUCCESS && pops == 0);
    CHECK(api.start().status == OVPC_API_SUCCESS);
    char* run = contract_run();
    CHECK(run && !strstr(run, "pending-window"));
    free(run);
    ovpc_session_end(session);
    CHECK(pops == 1); /* Ending the owner-thread range survives a data reset. */
    ovpc_session_end(session);
    CHECK(pops == 1);
    const uint64_t current = ovpc_session_begin("current-window");
    CHECK(current && current != session && pushes == 2);
    ovpc_session_end(current);
    CHECK(pops == 2);
    CHECK(api.stop().status == OVPC_API_SUCCESS);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int capacity(void)
{
    CHECK(contract_initialize(NULL, false, false).status == OVPC_API_SUCCESS);
    CHECK(api.start().status == OVPC_API_SUCCESS);
    uint64_t sessions[256];
    for (int i = 0; i < 256; ++i)
    {
        sessions[i] = ovpc_session_begin("pending");
        CHECK(sessions[i]);
    }
    CHECK(pushes == 256 && pops == 0);
    CHECK(api.stop().status == OVPC_API_SUCCESS);
    CHECK(api.start().status == OVPC_API_SUCCESS);
    CHECK(ovpc_session_begin("overflow") == 0);
    CHECK(pushes == 256 && pops == 0);
    for (int i = 255; i >= 0; --i) ovpc_session_end(sessions[i]);
    CHECK(pops == 256);
    const uint64_t recovered = ovpc_session_begin("recovered");
    CHECK(recovered && pushes == 257);
    ovpc_session_end(recovered);
    CHECK(pops == 257);
    uint64_t scopes[64];
    for (int i = 0; i < 64; ++i)
    {
        scopes[i] = ovpc_scope_begin(0, "nested", 0, 1);
        CHECK(scopes[i]);
    }
    CHECK(pushes == 321);
    CHECK(ovpc_scope_begin(0, "overflow", 0, 1) == 0 && pushes == 321);
    for (int i = 63; i >= 0; --i) CHECK(isfinite(api.scope_end_elapsed(scopes[i])));
    CHECK(pops == 321);
    CHECK(api.stop().status == OVPC_API_SUCCESS);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int session_generation(void)
{
    CHECK(contract_initialize(NULL, false, false).status == OVPC_API_SUCCESS);
    CHECK(api.start().status == OVPC_API_SUCCESS);
    const uint64_t previous = ovpc_session_begin("previous-generation");
    CHECK(previous && pushes == 1 && pops == 0);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(contract_initialize(NULL, false, false).status == OVPC_API_SUCCESS);
    CHECK(api.start().status == OVPC_API_SUCCESS);
    const uint64_t current = ovpc_session_begin("current-generation");
    CHECK(current && current != previous && pushes == 2 && pops == 0);
    ovpc_session_end(previous);
    CHECK(pops == 0); /* Stale IDs cannot close the new generation's window/range. */
    char* run = contract_run();
    const char* window = run ? strstr(run, "\"name\":\"current-generation\"") : NULL;
    CHECK(window && strstr(window, "\"t_end\":null"));
    free(run);
    ovpc_session_end(current);
    CHECK(pops == 1);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int scope_restart(bool reinitialize)
{
    CHECK(contract_initialize(NULL, false, false).status == OVPC_API_SUCCESS);
    CHECK(api.start().status == OVPC_API_SUCCESS);
    const uint64_t previous = ovpc_scope_begin(0, "previous", 0, 1);
    CHECK(previous && pushes == 1 && pops == 0);
    CHECK(api.stop().status == OVPC_API_SUCCESS);
    if (reinitialize)
    {
        CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
        CHECK(contract_initialize(NULL, false, false).status == OVPC_API_SUCCESS);
    }
    CHECK(api.start().status == OVPC_API_SUCCESS);
    if (!reinitialize)
    {
        CHECK(isnan(api.scope_end_elapsed(previous)) && pops == 1);
    }
    const uint64_t current = ovpc_scope_begin(0, "current", 0, 1);
    CHECK(current && current != previous && pushes == 2);
    if (reinitialize)
    {
        CHECK(isnan(api.scope_end_elapsed(previous)));
        CHECK(pops == 0); /* An old token must not pop the new domain's range. */
    }
    CHECK(isfinite(api.scope_end_elapsed(current)));
    CHECK(pops == (reinitialize ? 1 : 2));
    CHECK(api.stop().status == OVPC_API_SUCCESS);
    char* run = contract_run();
    CHECK(run && contract_sample_count(run, "scope.previous.duration_ms") == 0);
    CHECK(contract_sample_count(run, "scope.current.duration_ms") == 1);
    free(run);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

int main(int argc, char** argv)
{
    alarm(10);
    CHECK(argc == 2 && contract_load(&api) == 0);
    if (!strcmp(argv[1], "sessions")) return session_restart();
    if (!strcmp(argv[1], "cached")) return cached_scope();
    if (!strcmp(argv[1], "scopes")) return scope_restart(false);
    if (!strcmp(argv[1], "generation")) return scope_restart(true);
    if (!strcmp(argv[1], "capacity")) return capacity();
    if (!strcmp(argv[1], "session_generation")) return session_generation();
    return 1;
}
