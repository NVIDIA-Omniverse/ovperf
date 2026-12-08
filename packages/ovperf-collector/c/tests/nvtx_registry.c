/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include <ovperf_collector/ovperf_collector.h>
#include <ovperf_collector/ovperf_collector_config.h>
#include "nvtx3/nvToolsExt.h"
#include "nvtx3/nvToolsExtCounters.h"
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)
#define BACKEND_ID_BASE UINT64_C(0xfedcba9800000000)

/* The backend allocates nothing. Count only allocations made while registering
 * a counter, so collector initialization and profiler storage cannot affect the
 * assertion about the bridge's per-counter memory. */
static int track_allocations, fail_allocation;
static size_t allocations, allocated_bytes;
void* __real_malloc(size_t n);
void* __real_calloc(size_t n, size_t size);
void* __real_realloc(void* p, size_t n);
void* __wrap_malloc(size_t n)
{
    if (track_allocations) { ++allocations; allocated_bytes += n; }
    if (fail_allocation) { fail_allocation = 0; return NULL; }
    return __real_malloc(n);
}
void* __wrap_calloc(size_t n, size_t size)
{
    if (track_allocations) { ++allocations; allocated_bytes += n * size; }
    return __real_calloc(n, size);
}
void* __wrap_realloc(void* p, size_t n)
{
    if (track_allocations) { ++allocations; allocated_bytes += n; }
    return __real_realloc(p, n);
}

typedef struct { char name[64]; } fake_domain;
static fake_domain domains[256];
static unsigned domain_count, registrations, samples, destroyed;
static nvtxDomainHandle_t last_domain;
static uint64_t last_counter;
static const char* expected_name;
static const char* expected_unit;
static int bad_attributes, fail_backend;

static nvtxDomainHandle_t NVTX_API create_domain(const char* name)
{
    if (fail_backend) { fail_backend = 0; return NULL; }
    if (domain_count == sizeof domains / sizeof domains[0]) abort();
    fake_domain* domain = &domains[domain_count++];
    snprintf(domain->name, sizeof domain->name, "%s", name);
    return (nvtxDomainHandle_t)domain;
}
static void NVTX_API destroy_domain(nvtxDomainHandle_t domain) { (void)domain; ++destroyed; }
static void NVTX_API mark(nvtxDomainHandle_t domain, const nvtxEventAttributes_t* attr)
{ (void)attr; last_domain = domain; }
static uint64_t register_counter(nvtxDomainHandle_t domain, const nvtxCounterAttr_t* attr)
{
    last_domain = domain;
    if (expected_name && strcmp(attr->name, expected_name)) bad_attributes = 1;
    if (expected_unit && (!attr->description || strcmp(attr->description, expected_unit))) bad_attributes = 1;
    if (attr->schemaId != NVTX_PAYLOAD_ENTRY_TYPE_DOUBLE || attr->counterId != NVTX_COUNTER_ID_NONE)
        bad_attributes = 1;
    return BACKEND_ID_BASE + ++registrations;
}
static void sample_counter(nvtxDomainHandle_t domain, uint64_t counter, double value)
{ (void)value; last_domain = domain; last_counter = counter; ++samples; }

static void install_backend(void)
{
    nvtxInitialize(NULL);
    NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).nvtxDomainCreateA_impl_fnptr = create_domain;
    NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).nvtxDomainDestroy_impl_fnptr = destroy_domain;
    NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).nvtxDomainMarkEx_impl_fnptr = mark;
    NVTX_EXT_COUNTERS_VERSIONED_ID(nvtxExtCountersSlots)[NVTX3EXT_CBID_nvtxCounterRegister + 1] = (intptr_t)register_counter;
    NVTX_EXT_COUNTERS_VERSIONED_ID(nvtxExtCountersSlots)[NVTX3EXT_CBID_nvtxCounterSampleFloat64 + 1] = (intptr_t)sample_counter;
}

static int domain_is(const char* name)
{ return last_domain && !strcmp(((const fake_domain*)last_domain)->name, name); }

static int check_components(ovpc_config* cfg)
{
    unsigned missing_counter = 0, wrong_domain = 0, first_failure = 41;
    for (unsigned cycle = 0; cycle < 41; ++cycle)
    {
        char component[64];
        snprintf(component, sizeof component, "component-%u", cycle);
        cfg->component = component;
        CHECK(ovpc_initialize_struct(cfg).status == OVPC_API_SUCCESS);
        ovpc_nvtx_mark(0, "component mark", ovpc_payload_none(), 0);
        if (!domain_is(component)) { ++wrong_domain; if (first_failure == 41) first_failure = cycle; }
        const uint64_t counter = ovpc_nvtx_counter(0, "component.counter", "B");
        if (!counter) { ++missing_counter; if (first_failure == 41) first_failure = cycle; }
        ovpc_nvtx_counter_sample(0, counter, 1);
        CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    }
    printf("components=41 missing_counters=%u wrong_domains=%u first_failure_zero_based=%u samples=%u\n",
           missing_counter, wrong_domain, first_failure, samples);
    CHECK(!missing_counter && !wrong_domain && samples == 41);
    return 0;
}

static int check_counter_ids(ovpc_config* cfg)
{
    CHECK(ovpc_initialize_struct(cfg).status == OVPC_API_SUCCESS);
    char name[256], unit[96];
    memset(name, 'n', sizeof name - 1); name[sizeof name - 1] = '\0';
    memset(unit, 'u', sizeof unit - 1); unit[sizeof unit - 1] = '\0';
    expected_name = name;
    expected_unit = unit;
    const uint64_t first = ovpc_nvtx_counter(0, name, unit);
    const uint64_t second = ovpc_nvtx_counter(0, name, unit);
    printf("first=0x%016" PRIx64 " second=0x%016" PRIx64 " registrations=%u\n", first, second, registrations);
    CHECK(first == BACKEND_ID_BASE + 1 && second == BACKEND_ID_BASE + 2);
    CHECK(registrations == 2 && !bad_attributes);
    ovpc_nvtx_counter_sample(0, first, 1);
    CHECK(last_counter == first && domain_is(cfg->component));
    ovpc_nvtx_counter_sample(0, second, 2);
    CHECK(last_counter == second && samples == 2);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int check_counter_allocations(ovpc_config* cfg)
{
    for (unsigned cycle = 0; cycle < 201; ++cycle)
    {
        CHECK(ovpc_initialize_struct(cfg).status == OVPC_API_SUCCESS);
        for (unsigned index = 0; index < 100; ++index)
        {
            char name[64];
            snprintf(name, sizeof name, "counter-%u-%u", cycle, index);
            track_allocations = 1;
            const uint64_t counter = ovpc_nvtx_counter(0, name, "events");
            track_allocations = 0;
            CHECK(counter);
        }
        CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    }
    printf("registrations=%u bridge_allocations=%zu bridge_allocated_bytes=%zu\n",
           registrations, allocations, allocated_bytes);
    CHECK(registrations == 20100 && !allocations);
    return 0;
}

static int check_capacity(ovpc_config* cfg)
{
    for (unsigned cycle = 0; cycle < 2; ++cycle)
    {
        CHECK(ovpc_initialize_struct(cfg).status == OVPC_API_SUCCESS);
        CHECK(ovpc_nvtx_domain(cfg->component) == 0);
        for (uint32_t slot = 1; slot < 32; ++slot)
        {
            char name[64];
            snprintf(name, sizeof name, "named-%u-%u", cycle, slot);
            CHECK(ovpc_nvtx_domain(name) == slot);
            CHECK(ovpc_nvtx_domain(name) == slot);
            ovpc_nvtx_mark(slot, "named mark", ovpc_payload_none(), 0);
            CHECK(domain_is(name));
        }
        CHECK(ovpc_nvtx_domain("overflow") == 0);
        CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    }
    puts("capacity=32 per_initialization=2");
    return 0;
}

static int check_before_init(ovpc_config* cfg)
{
    CHECK(ovpc_nvtx_domain("before-first") == 0);
    CHECK(ovpc_nvtx_domain("before-second") == 1);
    CHECK(ovpc_initialize_struct(cfg).status == OVPC_API_SUCCESS);
    CHECK(ovpc_nvtx_domain(cfg->component) == 0);
    CHECK(ovpc_nvtx_domain("after-first") == 1);
    ovpc_nvtx_mark(1, "after", ovpc_payload_none(), 0);
    CHECK(domain_is("after-first"));
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static void* lookup_domain(void* output)
{ *(uint32_t*)output = ovpc_nvtx_domain("shared"); return NULL; }

static int check_cache_reuse(ovpc_config* cfg)
{
    CHECK(ovpc_initialize_struct(cfg).status == OVPC_API_SUCCESS);
    pthread_t workers[8];
    uint32_t slots[8];
    for (unsigned i = 0; i < 8; ++i) CHECK(!pthread_create(&workers[i], NULL, lookup_domain, &slots[i]));
    for (unsigned i = 0; i < 8; ++i) { CHECK(!pthread_join(workers[i], NULL)); CHECK(slots[i] == 1); }
    CHECK(domain_count == 2);
    ovpc_nvtx_mark(1, "shared", ovpc_payload_none(), 0);
    nvtxDomainHandle_t shared = last_domain;
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(!destroyed);
    CHECK(ovpc_initialize_struct(cfg).status == OVPC_API_SUCCESS);
    CHECK(ovpc_nvtx_domain("other") == 1);
    CHECK(ovpc_nvtx_domain("shared") == 2);
    ovpc_nvtx_mark(2, "shared again", ovpc_payload_none(), 0);
    CHECK(last_domain == shared && domain_count == 3);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(!destroyed);
    return 0;
}

static int check_cache_failure(ovpc_config* cfg)
{
    CHECK(ovpc_initialize_struct(cfg).status == OVPC_API_SUCCESS);
    fail_allocation = 1;
    const uint32_t failed = ovpc_nvtx_domain("allocation-failure");
    CHECK(!fail_allocation && failed == 1 && domain_count == 1);
    CHECK(!ovpc_nvtx_counter(failed, "unavailable", ""));
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(ovpc_initialize_struct(cfg).status == OVPC_API_SUCCESS);
    const uint32_t recovered = ovpc_nvtx_domain("allocation-failure");
    CHECK(recovered == 1 && ovpc_nvtx_counter(recovered, "recovered", ""));
    fail_backend = 1;
    const uint32_t unavailable = ovpc_nvtx_domain("backend-failure");
    CHECK(!fail_backend && unavailable == 2 && domain_count == 2);
    CHECK(!ovpc_nvtx_counter(unavailable, "unavailable", ""));
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(ovpc_initialize_struct(cfg).status == OVPC_API_SUCCESS);
    const uint32_t available = ovpc_nvtx_domain("backend-failure");
    CHECK(available == 1 && ovpc_nvtx_counter(available, "available", ""));
    CHECK(domain_count == 3 && !destroyed);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int check_child(ovpc_config* cfg, unsigned created, uint64_t inherited_counter)
{
    CHECK(!ovpc_is_initialized());
    CHECK(ovpc_nvtx_enabled() == cfg->nvtx);
    CHECK(ovpc_nvtx_domain(cfg->component) == 0);
    CHECK(ovpc_nvtx_domain("shared") == 1);
    CHECK(domain_count == created);
    const unsigned before = samples;
    last_domain = NULL;
    ovpc_nvtx_mark(0, "inherited component", ovpc_payload_none(), 0);
    CHECK(cfg->nvtx ? domain_is(cfg->component) : !last_domain);
    ovpc_nvtx_mark(1, "inherited named domain", ovpc_payload_none(), 0);
    nvtxDomainHandle_t inherited_domain = last_domain;
    ovpc_nvtx_counter_sample(1, inherited_counter, 1);
    CHECK(cfg->nvtx ? domain_is("shared") && last_counter == inherited_counter && samples == before + 1
                    : !last_domain && samples == before);
    CHECK(ovpc_nvtx_domain("child-before-init") == 2);
    created = domain_count;
    cfg->nvtx = 1;
    CHECK(ovpc_initialize_struct(cfg).status == OVPC_API_SUCCESS);
    CHECK(ovpc_nvtx_domain("shared") == 1);
    CHECK(domain_count == created + 2);
    const uint64_t counter = ovpc_nvtx_counter(1, "child.counter", "B");
    CHECK(counter && counter != inherited_counter);
    ovpc_nvtx_counter_sample(1, counter, 1);
    CHECK(domain_is("shared") && last_counter == counter && last_domain != inherited_domain);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(!destroyed);
    return 0;
}

static int check_fork(ovpc_config* cfg)
{
    CHECK(ovpc_initialize_struct(cfg).status == OVPC_API_SUCCESS);
    CHECK(ovpc_nvtx_domain("shared") == 1);
    const unsigned created = domain_count;
    const uint64_t counter = ovpc_nvtx_counter(1, "parent.counter", "B");
    CHECK(cfg->nvtx ? counter != 0 : counter == 0);
    const pid_t child = fork();
    CHECK(child >= 0);
    if (!child) _exit(check_child(cfg, created, counter));
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && !WEXITSTATUS(status));
    CHECK(ovpc_nvtx_enabled() == cfg->nvtx && domain_count == created);
    last_domain = NULL;
    ovpc_nvtx_mark(1, "parent", ovpc_payload_none(), 0);
    CHECK(cfg->nvtx ? domain_is("shared") : !last_domain);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(!destroyed);
    return 0;
}

int main(int argc, char** argv)
{
    CHECK(argc == 2);
    install_backend();
    ovpc_config cfg = ovpc_config_default();
    cfg.component = "registry";
    cfg.collect_gpu = 0;
    cfg.nvtx = 1;
    cfg.nvtx_counters = 0;
    if (!strcmp(argv[1], "components")) return check_components(&cfg);
    if (!strcmp(argv[1], "counter_ids")) return check_counter_ids(&cfg);
    if (!strcmp(argv[1], "counter_allocations")) return check_counter_allocations(&cfg);
    if (!strcmp(argv[1], "capacity")) return check_capacity(&cfg);
    if (!strcmp(argv[1], "before_init")) return check_before_init(&cfg);
    if (!strcmp(argv[1], "cache_reuse")) return check_cache_reuse(&cfg);
    if (!strcmp(argv[1], "cache_failure")) return check_cache_failure(&cfg);
    if (!strcmp(argv[1], "fork"))
    {
        CHECK(check_fork(&cfg) == 0);
        cfg.nvtx = 0;
        return check_fork(&cfg);
    }
    return 1;
}
