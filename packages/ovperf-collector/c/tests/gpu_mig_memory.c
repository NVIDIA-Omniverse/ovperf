/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * A MIG-enabled GPU: with the opt-in gpu.mig.memory.used_bytes, each instance's
 * used memory is its own series, gpu.<device>.mig<index>.memory.used_bytes,
 * named in the hardware record, while the physical GPU's own memory and the
 * utilization stay unavailable. The default gpu.memory.used_bytes adds none.
 */
#define _GNU_SOURCE
#include "collection_contract_api.h"

static int mixed_selection(contract_api* api, unsigned int (*physical_calls)(void))
{
    const char* physical = "gpu.memory.used_bytes";
    const char* mig = "gpu.mig.memory.used_bytes";
    const char* node = "cpu.node.utilization_ratio";
    ovpc_config_entry_t entries[] = {
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, true),
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPM, false),
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_metric((ovpc_string_t){"*", 1}, false),
        ovpc_config_entry_metric((ovpc_string_t){physical, strlen(physical)}, true),
        ovpc_config_entry_metric((ovpc_string_t){mig, strlen(mig)}, true)
    };
    const ovpc_config_t config = {entries, sizeof entries / sizeof entries[0]};
    CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
    unsigned int before = physical_calls();
    contract_snapshot* snapshot = NULL;
    CHECK(api->capture(CONTRACT_FRESH, &snapshot).status == OVPC_API_SUCCESS);
    CHECK(physical_calls() == before + 1);
    const contract_observation* slice = contract_find(api, snapshot, "gpu.0.mig0.memory.used_bytes");
    CHECK(slice && slice->valid);
    api->destroy(snapshot);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);

    /* Disabling GPU collection must also disable MIG, without disabling node CPU. */
    entries[0] = ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, false);
    entries[4] = ovpc_config_entry_metric((ovpc_string_t){node, strlen(node)}, true);
    before = physical_calls();
    CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
    CHECK(api->capture(CONTRACT_FRESH, &snapshot).status == OVPC_API_SUCCESS);
    api->destroy(snapshot);
    contract_pause(10000000L);
    CHECK(api->capture(CONTRACT_FRESH, &snapshot).status == OVPC_API_SUCCESS);
    const contract_observation* cpu = contract_find(api, snapshot, node);
    slice = contract_find(api, snapshot, "gpu.0.mig0.memory.used_bytes");
    CHECK(cpu && cpu->valid);
    CHECK(!slice || !slice->valid);
    CHECK(physical_calls() == before);
    api->destroy(snapshot);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

int main(void)
{
    contract_api api;
    CHECK(contract_load(&api) == 0);
    void* nvml = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    CHECK(nvml);
    unsigned int (*physical_calls)(void) = dlsym(nvml, "ovpc_test_physical_memory_calls");
    CHECK(physical_calls);
    contract_snapshot* snapshot = NULL;
    CHECK(contract_initialize("gpu.memory.used_bytes", true, false).status == OVPC_API_SUCCESS);
    unsigned int before = physical_calls();
    CHECK(api.capture(CONTRACT_FRESH, &snapshot).status == OVPC_API_SUCCESS);
    CHECK(physical_calls() > before);
    CHECK(!contract_find(&api, snapshot, "gpu.0.mig0.memory.used_bytes"));
    api.destroy(snapshot);
    snapshot = NULL;
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);

    CHECK(contract_initialize("gpu.mig.memory.used_bytes", true, false).status == OVPC_API_SUCCESS);
    before = physical_calls();
    CHECK(api.capture(CONTRACT_FRESH, &snapshot).status == OVPC_API_SUCCESS);
    CHECK(physical_calls() == before);
    const contract_observation* first = contract_find(&api, snapshot, "gpu.0.mig0.memory.used_bytes");
    const contract_observation* third = contract_find(&api, snapshot, "gpu.0.mig2.memory.used_bytes");
    const contract_observation* whole = contract_find(&api, snapshot, "gpu.0.memory.used_bytes");
    CHECK(first && first->valid && first->value == 1e6);
    CHECK(third && third->valid && third->value == 3e6);
    CHECK(!contract_find(&api, snapshot, "gpu.0.mig1.memory.used_bytes"));
    CHECK(!whole || !whole->valid);
    api.destroy(snapshot);

    const size_t capacity = ovpc_hardware_info_json(NULL, 0) + 4096;
    char* info = malloc(capacity);
    CHECK(info && ovpc_hardware_info_json(info, capacity) > 0);
    CHECK(strstr(info, "\"mig_mode\":1"));
    CHECK(strstr(info, "{\"gi\":1,\"ci\":0,\"index\":0,\"uuid\":\"MIG-fixture-0\",\"total_memory_bytes\":53687091200,"
                       "\"series_prefix\":\"gpu.0.mig0\"}"));
    CHECK(strstr(info, "\"uuid\":\"MIG-fixture-2\""));
    CHECK(strstr(info, "\"series_prefix\":\"gpu.0.mig2\""));
    free(info);

    CHECK(api.start().status == OVPC_API_SUCCESS);
    contract_pause(250000000L);
    CHECK(api.stop().status == OVPC_API_SUCCESS);
    CHECK(physical_calls() == before);
    char* run = contract_run();
    CHECK(run);
    CHECK(contract_sample_count(run, "gpu.0.mig0.memory.used_bytes") > 0);
    CHECK(contract_sample_count(run, "gpu.0.mig2.memory.used_bytes") > 0);
    free(run);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(mixed_selection(&api, physical_calls) == 0);
    CHECK(dlclose(nvml) == 0);
    return 0;
}
