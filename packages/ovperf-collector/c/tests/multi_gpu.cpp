// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <ovperf_collector/ovperf_collector.hpp>
#include <cstdio>
#define CHECK(v) do { if (!(v)) { std::fprintf(stderr,"line %d: %s\n",__LINE__,#v); return 1; } } while(0)
int main() {
    ovpc::Config c;
    c.gpu_devices = std::vector<std::string>{};
    CHECK(ovpc::init(c) == OVPC_API_ERROR_INVALID_ARGUMENT);
    c.gpu_devices = std::vector<std::string>{"GPU-00000000-0000-0000-0000-000000000001"};
    CHECK(ovpc::init(c) == OVPC_API_SUCCESS);
    auto snapshot = ovpc::snapshot(ovpc::SnapshotMode::fresh);
    CHECK(snapshot.json().find("GPU-00000000-0000-0000-0000-000000000001") != std::string::npos);
    CHECK(snapshot.json().find("\"series_prefix\":\"gpu.1\"") != std::string::npos);
    CHECK(snapshot.json().find("\"pci_bus_id\":\"00000000:02:00.0\"") != std::string::npos);
    c.gpu_devices = std::vector<std::string>{"GPU-00000000-0000-0000-0000-000000000000"};
    CHECK(ovpc::init(c) == OVPC_API_ERROR_INVALID_ARGUMENT);
    ovpc_config_entry_t e = ovpc_config_entry_gpu_device({"pci:0000:02:00.0", 16});
    // length is measured, never includes the terminator.
    e.value.string_value.length = std::char_traits<char>::length(e.value.string_value.ptr);
    const ovpc_config_t config = {&e, 1};
    CHECK(ovpc_initialize(&config).status == OVPC_API_ERROR_ALREADY_RUNNING);
    CHECK(ovpc::shutdown() == OVPC_API_SUCCESS);
    CHECK(ovpc_is_initialized());
    CHECK(ovpc::shutdown() == OVPC_API_SUCCESS);
    CHECK(!ovpc_is_initialized());
    CHECK(snapshot.json().find("gpu_devices") != std::string::npos);
    e.value.string_value = {"",0};
    CHECK(ovpc_initialize(&config).status == OVPC_API_ERROR_INVALID_ARGUMENT);
    CHECK(!ovpc_is_initialized());
    return 0;
}
