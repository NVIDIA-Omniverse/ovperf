/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Snapshot contracts against fake_nvml_snapshot, never physical hardware.
 */
#define _GNU_SOURCE
#include <nvml.h>
#include "collection_contract_api.h"
#include <unistd.h>

static contract_api api;
static void* fixture;

static int telemetry_failure(void)
{
    void (*fail_fields)(void) = dlsym(fixture, "fixture_fail_next_fields");
    unsigned int (*field_queries)(unsigned int) = dlsym(fixture, "fixture_field_queries");
    CHECK(fail_fields && field_queries);
    CHECK(contract_initialize("gpu.clock_events.sw_power_cap_s", true, false).status == OVPC_API_SUCCESS);
    contract_snapshot* first = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &first).status == OVPC_API_SUCCESS);
    const contract_observation* v = contract_find(&api, first, "gpu.0.clock_events.sw_power_cap_s");
    CHECK(v && v->valid && v->fresh && v->value == 2.0);
    const unsigned int reads = field_queries(74);
    CHECK(reads == 1);
    CHECK(api.json(first) && api.json(first) && field_queries(74) == reads);
    fail_fields();
    contract_snapshot* failed = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &failed).status == OVPC_API_SUCCESS);
    v = contract_find(&api, failed, "gpu.0.clock_events.sw_power_cap_s");
    CHECK(v && !v->valid && isnan(v->value));
    const contract_observation* status = contract_find(&api, failed,
        "gpu.0.clock_events.sw_power_cap_s.nvml_status_code");
    CHECK(status && status->valid && status->value == NVML_ERROR_UNKNOWN);
    CHECK(!contract_find(&api, failed, "gpu.0.temperature_c"));
    api.destroy(failed);
    api.destroy(first);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int process_roster(void)
{
    void (*set_pid)(unsigned int) = dlsym(fixture, "fixture_set_process_pid");
    CHECK(set_pid);
    CHECK(contract_initialize("gpu.process.memory_bytes", true, false).status == OVPC_API_SUCCESS);
    contract_snapshot* first = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &first).status == OVPC_API_SUCCESS);
    const contract_observation* v = contract_find(&api, first, "gpu.0.process.pid123.memory_bytes");
    CHECK(v && v->valid && v->value == 250);
    set_pid(456);
    contract_snapshot* second = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &second).status == OVPC_API_SUCCESS);
    v = contract_find(&api, second, "gpu.0.process.pid456.memory_bytes");
    CHECK(v && v->valid && v->fresh && v->value == 250);
    v = contract_find(&api, second, "gpu.0.process.pid123.memory_bytes");
    CHECK(!v || (!v->valid && isnan(v->value)));
    set_pid(0);
    contract_snapshot* empty = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &empty).status == OVPC_API_SUCCESS);
    v = contract_find(&api, empty, "gpu.0.process.pid456.memory_bytes");
    CHECK(!v || !v->valid);
    char own_name[80];
    snprintf(own_name, sizeof own_name, "gpu.0.process.pid%u.memory_bytes", (unsigned int)getpid());
    v = contract_find(&api, empty, own_name);
    CHECK(v && v->valid && v->value == 0);
    v = contract_find(&api, empty, "gpu.0.process.query_status_code");
    CHECK(v && v->valid && v->value == 1); /* Complete empty roster. */
    api.destroy(empty);
    api.destroy(second);
    api.destroy(first);
    char* run = contract_run();
    CHECK(run && strstr(run, "\"series\":[]"));
    free(run);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int process_churn(void)
{
    void (*set_pid)(unsigned int) = dlsym(fixture, "fixture_set_process_pid");
    void (*fail)(int) = dlsym(fixture, "fixture_set_process_failure");
    unsigned int (*queries)(void) = dlsym(fixture, "fixture_process_queries");
    CHECK(set_pid && queries && fail);
    CHECK(contract_initialize("gpu.process.memory_bytes", true, false).status == OVPC_API_SUCCESS);
    contract_snapshot* initial = NULL;
    CHECK(api.capture(CONTRACT_LATEST, &initial).status == OVPC_API_SUCCESS);
    const size_t fixed_slots = api.count(initial);
    api.destroy(initial);
    for (unsigned int pid = 1000; pid < 1080; ++pid)
    {
        set_pid(pid);
        contract_snapshot* snapshot = NULL;
        CHECK(api.capture(CONTRACT_FRESH, &snapshot).status == OVPC_API_SUCCESS);
        char name[80];
        snprintf(name, sizeof name, "gpu.0.process.pid%u.memory_bytes", pid);
        const contract_observation* value = contract_find(&api, snapshot, name);
        CHECK(value && value->valid && value->fresh && value->value == 250.0);
        api.destroy(snapshot);
    }
    contract_snapshot* latest = NULL;
    const unsigned int reads = queries();
    CHECK(api.capture(CONTRACT_LATEST, &latest).status == OVPC_API_SUCCESS);
    CHECK(queries() == reads);
    const contract_observation* value = contract_find(&api, latest, "gpu.0.process.pid1079.memory_bytes");
    CHECK(value && value->valid && !value->fresh);
    api.destroy(latest);
    fail(1);
    CHECK(api.capture(CONTRACT_FRESH, &latest).status == OVPC_API_SUCCESS);
    value = contract_find(&api, latest, "gpu.0.process.pid1079.memory_bytes");
    CHECK(!value || (!value->valid && !value->fresh && isnan(value->value)));
    char own_name[80];
    snprintf(own_name, sizeof own_name, "gpu.0.process.pid%u.memory_bytes", (unsigned int)getpid());
    value = contract_find(&api, latest, own_name);
    CHECK(value && !value->valid && !value->fresh && isnan(value->timestamp));
    api.destroy(latest);
    fail(0);
    set_pid(0);
    CHECK(api.capture(CONTRACT_FRESH, &latest).status == OVPC_API_SUCCESS);
    value = contract_find(&api, latest, own_name);
    CHECK(value && value->valid && value->value == 0);
    api.destroy(latest);
    /* Init-only queries must not consume lifetime run-history registrations. */
    for (int i = 0; i < 4096 - (int)fixed_slots; ++i)
    {
        char name[48];
        snprintf(name, sizeof name, "contract.pid-reserve.%d", i);
        CHECK(ovpc_metric(name, "count") >= 0);
    }
    set_pid(2000);
    CHECK(api.capture(CONTRACT_FRESH, &latest).status == OVPC_API_SUCCESS);
    value = contract_find(&api, latest, "gpu.0.process.pid2000.memory_bytes");
    CHECK(value && value->valid && value->fresh && value->value == 250.0);
    api.destroy(latest);
    char* run = contract_run();
    CHECK(run && strstr(run, "\"series\":[]"));
    free(run);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int telemetry_unsupported(void)
{
    unsigned int (*queries)(void) = dlsym(fixture, "fixture_memory_temperature_calls");
    CHECK(queries);
    CHECK(contract_initialize("gpu.memory.temperature_c", true, false).status == OVPC_API_SUCCESS);
    contract_snapshot* first = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &first).status == OVPC_API_SUCCESS);
    const char* status_name = "gpu.0.memory.temperature_c.nvml_status_code";
    const char* timestamp_name = "gpu.0.memory.temperature_c.nvml_timestamp_us";
    const contract_observation* status = contract_find(&api, first, status_name);
    CHECK(status && status->valid && status->fresh && status->value == 3.0);
    const double observed_at = status->timestamp;
    const contract_observation* timestamp = contract_find(&api, first, timestamp_name);
    CHECK(timestamp && timestamp->valid && timestamp->fresh);
    const double source_timestamp = timestamp->value;
    CHECK(queries() == 1);
    contract_pause(2000000);
    contract_snapshot* again = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &again).status == OVPC_API_SUCCESS);
    CHECK(queries() == 1); /* Unsupported fields are not queried repeatedly. */
    status = contract_find(&api, again, status_name);
    CHECK(status && status->valid && !status->fresh && status->value == 3.0);
    CHECK(status->timestamp == observed_at && status->age_seconds > 0.0);
    timestamp = contract_find(&api, again, timestamp_name);
    CHECK(timestamp && timestamp->valid && !timestamp->fresh);
    CHECK(timestamp->timestamp == observed_at && timestamp->value == source_timestamp);
    const contract_observation* value = contract_find(&api, again, "gpu.0.memory.temperature_c");
    CHECK(value && !value->valid && isnan(value->value));
    char* run = contract_run();
    CHECK(run && strstr(run, "\"series\":[]"));
    free(run);
    api.destroy(again);
    api.destroy(first);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int gpm_cached(void)
{
    unsigned int (*samples)(void) = dlsym(fixture, "fixture_gpm_sample_queries");
    unsigned int (*spacing)(void) = dlsym(fixture, "fixture_gpm_spacing_errors");
    unsigned int (*pairs)(void) = dlsym(fixture, "fixture_gpm_pair_errors");
    unsigned int (*live)(void) = dlsym(fixture, "fixture_gpm_live_samples");
    CHECK(samples && spacing && pairs && live);
    CHECK(setenv("OVPC_FAKE_GPM_TIMESTAMPS", "1", 1) == 0);
    CHECK(setenv("OVPC_FAKE_GPM_FAILED_METRIC", "-1", 1) == 0);
    const ovpc_metric_rule_t rule = {
        {"gpu.sm_occupancy_ratio", 22}, OVPC_METRIC_RULE_ENABLED | OVPC_METRIC_RULE_HZ, true, 0.5
    };
    ovpc_config_entry_t entries[] = {
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPM, true),
        ovpc_config_entry_metric((ovpc_string_t){"*", 1}, false),
        ovpc_config_entry_metric_rule(&rule)
    };
    const ovpc_config_t config = {entries, sizeof entries / sizeof entries[0]};
    CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
    CHECK(samples() == 0); /* Opening handles must not seed an interval. */
    contract_snapshot* first = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &first).status == OVPC_API_SUCCESS);
    const contract_observation* v = contract_find(&api, first, "gpu.0.sm_occupancy_ratio");
    CHECK(v && !v->valid);
    api.destroy(first);
    const unsigned int seeded = samples();
    CHECK(seeded == 1);
    CHECK(api.capture(CONTRACT_FRESH, &first).status == OVPC_API_SUCCESS);
    CHECK(samples() == seeded); /* No forced sleep or too-close source read. */
    api.destroy(first);
    contract_pause(130000000);
    CHECK(api.capture(CONTRACT_FRESH, &first).status == OVPC_API_SUCCESS);
    v = contract_find(&api, first, "gpu.0.sm_occupancy_ratio");
    CHECK(v && v->valid && v->fresh && v->value > 0.110);
    api.destroy(first);
    const double started = contract_now();
    CHECK(api.start().status == OVPC_API_SUCCESS);
    double observed_at = 0;
    const double deadline = contract_now() + 5.0;
    while (!observed_at && contract_now() < deadline)
    {
        contract_snapshot* latest = NULL;
        CHECK(api.capture(CONTRACT_LATEST, &latest).status == OVPC_API_SUCCESS);
        v = contract_find(&api, latest, "gpu.0.sm_occupancy_ratio");
        if (v && v->valid && v->timestamp > started) observed_at = v->timestamp;
        api.destroy(latest);
        if (!observed_at) contract_pause(10000000);
    }
    CHECK(observed_at > started);
    const unsigned int series_reads = samples();
    for (int i = 0; i < 5; ++i)
    {
        contract_snapshot* fresh = NULL;
        CHECK(api.capture(CONTRACT_FRESH, &fresh).status == OVPC_API_SUCCESS);
        v = contract_find(&api, fresh, "gpu.0.sm_occupancy_ratio");
        CHECK(v && v->valid && !v->fresh && v->timestamp == observed_at);
        api.destroy(fresh);
    }
    CHECK(samples() == series_reads);
    CHECK(api.stop().status == OVPC_API_SUCCESS);
    CHECK(spacing() == 0 && pairs() == 0);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(live() == 0);
    return 0;
}

int main(int argc, char** argv)
{
    alarm(12);
    CHECK(argc == 2);
    CHECK(contract_load(&api) == 0);
    fixture = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    CHECK(fixture);
    int result = 1;
    if (!strcmp(argv[1], "telemetry")) result = telemetry_failure();
    else if (!strcmp(argv[1], "unsupported")) result = telemetry_unsupported();
    else if (!strcmp(argv[1], "processes")) result = process_roster();
    else if (!strcmp(argv[1], "process_churn")) result = process_churn();
    else if (!strcmp(argv[1], "gpm")) result = gpm_cached();
    else fprintf(stderr, "unknown mode: %s\n", argv[1]);
    dlclose(fixture);
    return result;
}
