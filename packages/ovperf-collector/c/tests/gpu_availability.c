/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#define _GNU_SOURCE
#include "collection_contract_api.h"
#include <unistd.h>

static contract_api api;
static void (*set_case)(const char*);
static unsigned int (*calls)(void);

static const contract_observation* find(contract_snapshot* snapshot, const char* suffix)
{
    char name[160];
    snprintf(name, sizeof name, "gpu.0.%s", suffix);
    return contract_find(&api, snapshot, name);
}

static int check_process(const char* mode)
{
    set_case(mode);
    CHECK(contract_initialize("gpu.*", true, false).status == OVPC_API_SUCCESS);
    contract_snapshot* snapshot = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &snapshot).status == OVPC_API_SUCCESS);
    char name[96];
    snprintf(name, sizeof name, "process.pid%u.memory_bytes", (unsigned int)getpid());
    const contract_observation* memory = find(snapshot, name);
    snprintf(name, sizeof name, "process.pid%u.active_count", (unsigned int)getpid());
    const contract_observation* active = find(snapshot, name);
    const contract_observation* status = find(snapshot, "process.query_status_code");
    const bool empty = !strcmp(mode, "empty");
    const bool partial = !strcmp(mode, "partial") || !strcmp(mode, "partial_present");
    const bool failed = !strcmp(mode, "failed") || !strcmp(mode, "growing");
    const bool truncated = !strncmp(mode, "many", 4);
    const bool unknown = partial || failed || strstr(mode, "sentinel");
    CHECK(memory && memory->valid == !unknown);
    if (unknown) CHECK(isnan(memory->value) && !memory->fresh);
    else CHECK(memory->fresh && memory->value == (empty || !strcmp(mode, "zero") ? 0 : 4096));
    CHECK(active && status && status->valid && status->fresh);
    CHECK(status->value == (failed ? 3 : partial ? 2 : truncated ? 4 : empty ? 1 : 0));
    const bool activity_known = !failed && strcmp(mode, "partial");
    CHECK(active->valid == activity_known);
    if (activity_known) CHECK(active->value == (empty ? 0 : 1));
    const contract_observation* total = find(snapshot, "memory.attributed_bytes");
    CHECK(total && total->valid == (!unknown && !truncated));
    if (total->valid) CHECK(total->value == (empty || !strcmp(mode, "zero") ? 0 : 4096));
    const unsigned int reads = calls();
    contract_snapshot* latest = NULL;
    CHECK(api.capture(CONTRACT_LATEST, &latest).status == OVPC_API_SUCCESS);
    CHECK(calls() == reads);
    CHECK(!find(latest, "process.query_status_code")->fresh);
    if (!strcmp(mode, "growing")) CHECK(reads <= 10);
    api.destroy(latest);
    api.destroy(snapshot);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int check_discovery(const char* mode)
{
    CHECK(setenv("OVPC_FAKE_DISCOVERY", mode, 1) == 0);
    CHECK(contract_initialize("process.memory.rss_bytes", strcmp(mode, "disabled") != 0, false).status == OVPC_API_SUCCESS);
    /* Host memory and uptime can change between the size and data reads. */
    const size_t capacity = ovpc_hardware_info_json(NULL, 0) + 4096;
    char* info = malloc(capacity);
    CHECK(info);
    const size_t written = ovpc_hardware_info_json(info, capacity);
    CHECK(written > 0 && written <= capacity);
    const char* expected = !strcmp(mode, "empty") || !strcmp(mode, "ready") ||
        !strcmp(mode, "disabled") || !strcmp(mode, "partial") ? mode : "failed";
    char needle[96];
    snprintf(needle, sizeof needle, "\"gpu_discovery\":\"%s\"", expected);
    CHECK(strstr(info, needle));
    /* The existing provenance block records the opened-device count. */
    CHECK(strstr(info, !strcmp(mode, "ready") || !strcmp(mode, "partial") ?
        "\"gpu_count\":1" : "\"gpu_count\":0"));
    contract_snapshot* snapshot = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &snapshot).status == OVPC_API_SUCCESS);
    CHECK(contract_find(&api, snapshot, "process.memory.rss_bytes")->valid);
    api.destroy(snapshot);
    free(info);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

/* Run timestamps count from the init anchor even when the sources take long
 * to open, so a sample's monotonic time is the anchor plus its run time. */
static int check_anchor(void)
{
    CHECK(setenv("OVPC_FAKE_DISCOVERY", "slow_init", 1) == 0);
    const double before = contract_now();
    CHECK(contract_initialize("process.memory.rss_bytes", true, false).status == OVPC_API_SUCCESS);
    const double after = contract_now();
    CHECK(after - before >= 0.25);
    /* ovpc_now() is the run time of this instant. */
    const double origin = contract_now() - ovpc_now();
    char* run = contract_run();
    const char* init = run ? strstr(run, "{\"label\":\"init\"") : NULL;
    const char* monotonic = init ? strstr(init, "\"monotonic\":") : NULL;
    CHECK(monotonic);
    const double anchor = strtod(monotonic + strlen("\"monotonic\":"), NULL);
    free(run);
    CHECK(fabs(anchor - origin) < 0.05);
    CHECK(anchor >= before && anchor <= after);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int check_periodic(void)
{
    set_case("many65");
    CHECK(contract_initialize("gpu.process.memory_bytes", true, false).status == OVPC_API_SUCCESS);
    CHECK(api.start().status == OVPC_API_SUCCESS);
    char name[96];
    snprintf(name, sizeof name, "process.pid%u.memory_bytes", (unsigned int)getpid());
    for (int step = 0; step < 2; ++step)
    {
        if (step) set_case("partial");
        bool observed = false;
        const double deadline = contract_now() + 3;
        while (!observed && contract_now() < deadline)
        {
            contract_snapshot* snapshot = NULL;
            CHECK(api.capture(CONTRACT_LATEST, &snapshot).status == OVPC_API_SUCCESS);
            const contract_observation* status = find(snapshot, "process.query_status_code");
            if (status && status->valid && status->value == (step ? 2 : 4))
            {
                const contract_observation* memory = find(snapshot, name);
                CHECK(memory && memory->valid == !step);
                if (!step) CHECK(memory->value == 4096);
                observed = true;
            }
            api.destroy(snapshot);
            if (!observed) contract_pause(10000000);
        }
        CHECK(observed);
    }
    CHECK(api.stop().status == OVPC_API_SUCCESS);
    char* run = contract_run();
    CHECK(run && strstr(run, name) && strstr(run, "process.query_status_code"));
    CHECK(!strstr(run, "184467440737095516"));
    free(run);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

int main(int argc, char** argv)
{
    alarm(12);
    CHECK(argc == 2 && contract_load(&api) == 0);
    void* fixture = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    CHECK(fixture);
    set_case = dlsym(fixture, "fixture_set_process_case");
    calls = dlsym(fixture, "fixture_process_calls");
    CHECK(set_case && calls);
    const int result = !strncmp(argv[1], "discovery_", 10) ? check_discovery(argv[1] + 10) :
        !strcmp(argv[1], "periodic") ? check_periodic() :
        !strcmp(argv[1], "anchor") ? check_anchor() : check_process(argv[1]);
    dlclose(fixture);
    return result;
}
