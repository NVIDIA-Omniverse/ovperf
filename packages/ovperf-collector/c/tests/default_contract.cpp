// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Exercise omitted defaults at each public C and C++ initialization path.
#include <ovperf_collector/ovperf_collector.hpp>
#include <chrono>
#include <cstdio>
#include <dlfcn.h>
#include <thread>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)

int main(int argc, char** argv)
{
    CHECK(argc == 2);
    static_assert(sizeof(ovpc_config) == 48, "flat ABI is frozen");
    const std::string mode = argv[1];
    void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    CHECK(lib);
    using Query = unsigned int (*)();
    auto support = reinterpret_cast<Query>(dlsym(lib, "fixture_gpm_support_queries"));
    auto samples = reinterpret_cast<Query>(dlsym(lib, "fixture_gpm_sample_queries"));
    auto metrics = reinterpret_cast<Query>(dlsym(lib, "fixture_gpm_queries"));
    CHECK(support && samples && metrics);
    int status;
    if (mode == "cpp" || mode == "cpp_rules")
    {
        ovpc::Config cfg;
        CHECK(!cfg.collect_gpm);
        if (mode == "cpp_rules") cfg.metrics.push_back(ovpc::MetricRule::at_hz("gpu.sm_occupancy_ratio", 3));
        status = ovpc::init(cfg);
    }
    else if (mode == "flat" || mode == "sized")
    {
        ovpc_config cfg = {};
        if (mode == "flat") cfg = ovpc_config_default();
        else CHECK(ovpc_config_init(&cfg, sizeof cfg).status == OVPC_API_SUCCESS);
        CHECK(cfg.collect_gpm == 0);
        status = ovpc_initialize_struct(&cfg).status;
    }
    else if (mode == "flat_null") status = ovpc_initialize_struct(nullptr).status;
    else if (mode == "null") status = ovpc_initialize(nullptr).status;
    else
    {
        const ovpc_config_entry_t entry = ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0);
        const ovpc_config_t cfg = {&entry, mode == "empty" ? 0u : 1u};
        status = ovpc_initialize(&cfg).status;
    }
    CHECK(status == OVPC_API_SUCCESS);
    CHECK(ovpc_is_initialized() && !ovpc_is_running());
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    std::this_thread::sleep_for(std::chrono::milliseconds(260));
    const std::string json = ovpc::run_json();
    CHECK(ovpc::shutdown() == OVPC_API_SUCCESS);
    CHECK(support() == 0 && samples() == 0 && metrics() == 0);
    const char* expected[] = {
        "cpu.process.utilization_ratio",
        "cpu.process.user_s",
        "cpu.process.system_s",
        "cpu.system.utilization_ratio",
        "cpu.cgroup.utilization_ratio",
        "cpu.frequency_mhz.min",
        "cpu.frequency_mhz.mean",
        "cpu.frequency_mhz.max",
        "process.memory.rss_bytes",
        "process.memory.peak_rss_bytes",
        "process.io.read_bytes",
        "process.io.write_bytes",
        "process.threads_count",
        "gpu.utilization_ratio",
        "gpu.memory_utilization_ratio",
        "gpu.memory.used_bytes",
        "gpu.memory.reserved_bytes",
        "gpu.process.complete_code",
        "gpu.process.compute_status_code",
        "gpu.process.graphics_status_code",
        "gpu.process.observed_count",
        "gpu.process.memory_bytes",
        "gpu.clock_sm_mhz",
        "gpu.clock_events.reasons_mask",
        "gpu.clock_events.sw_power_cap_s",
        "gpu.clock_events.sync_boost_s",
        "gpu.clock_events.sw_thermal_s",
        "gpu.temperature_c",
        "gpu.memory.temperature_c",
    };
    std::string selection = "\"metrics\":[";
    for (const char* name : expected)
    {
        if (selection.back() != '[') selection += ',';
        selection += "\"" + std::string(name) + "\"";
    }
    selection += ']';
    CHECK(json.find(selection) != std::string::npos);
    CHECK(json.find("\"utilization_source\":\"utilization_rates\"") != std::string::npos);
    CHECK(json.find("\"name\":\"gpu.0.utilization_ratio\"") != std::string::npos);
    CHECK(json.find("\"name\":\"gpu.0.process.pid123.memory_bytes\"") != std::string::npos);
    CHECK(json.find("\"name\":\"gpu.0.nvml_utilization_ratio\"") == std::string::npos);
    CHECK(json.find("\"name\":\"gpu.0.memory.attributed_bytes\"") == std::string::npos);
    dlclose(lib);
    return 0;
}
