// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Acceptance test for the central claim: a C++ process with no Python
// in it must collect the full resource time series and write it as JSON.
//
// It asserts on metric names rather than on values, because the values depend
// on the machine and the names are the contract. GPU assertions are skipped
// when the box has no NVIDIA driver, and the exit message says which mode ran
// so a CI log cannot hide a silent skip.

#include <ovperf_collector/ovperf_collector.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace
{

bool has(std::string_view haystack, std::string_view needle)
{
    return haystack.find(needle) != std::string_view::npos;
}

void require(bool ok, const char* what)
{
    if (!ok)
    {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
    std::printf("  ok  %s\n", what);
}

// Something for the sampler to observe, so utilisation is not flat zero.
double burn(double seconds)
{
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                              std::chrono::duration<double>(seconds));
    double acc = 0.0;
    std::vector<double> block(1 << 16, 1.000001);
    while (std::chrono::steady_clock::now() < deadline)
    {
        for (const double value : block)
        {
            acc += value * value;
        }
    }
    return acc;
}

}  // namespace

int main()
{
    ovpc::Config cfg;
    cfg.component = "ovperf_collector-standalone";
    cfg.sample_hz = 20.0;
    require(ovpc::init(cfg) == OVPC_OK, "init");
    require(ovpc::start_collection() == OVPC_OK, "start collection");

    ovpc::Session run{"workload"};
    double sink = 0.0;
    {
        ovpc::Scope s{"burn"};
        sink = burn(1.5);
    }
    run.end();

    const std::string doc = ovpc::run_json();
    require(!doc.empty(), "run document produced");

    // Every resource family, from C++ alone.
    require(has(doc, "\"cpu.process.utilization_ratio\""), "cpu util (process)");
    require(has(doc, "\"cpu.system.utilization_ratio\""), "cpu util (system)");
    require(has(doc, "\"process.memory.rss_bytes\""), "process memory");
    require(has(doc, "\"scope.burn.duration_ms\""), "scope series");

    // The hardware record travels inside the export.
    require(has(doc, "\"hardware\""), "hardware block in export");
    require(has(doc, "\"pretty_name\""), "os distribution");
    require(has(doc, "\"available_bytes\""), "available memory");
    require(has(doc, "\"cpu_max_cores\""), "cgroup cpu limit");
    require(has(doc, "\"memory_max_bytes\""), "cgroup memory limit");
    require(has(doc, "\"effective_cores\""), "utilisation denominator recorded");

    const std::string hw = ovpc::hardware_info();

    // cpufreq is absent on most VMs and on hosts with the driver unbound, so
    // the capability record decides whether its absence is a defect. Asserting
    // unconditionally would make this test fail on the box rather than on the
    // library.
    if (has(hw, "\"cpu_frequency\":true"))
    {
        require(has(doc, "\"cpu.frequency_mhz.mean\""), "cpu frequency");
    }
    else
    {
        std::printf("  --  cpu frequency unavailable on this host (no cpufreq sysfs)\n");
    }

    if (const bool has_gpu = !has(hw, "\"gpus\":[]"); has_gpu)
    {
        require(has(doc, ".utilization_ratio\""), "gpu utilization");
        require(has(doc, ".memory.used_bytes\""), "gpu memory");
        // A utilisation source is always named, and never "none"
        // on a device NVML can talk to. An Apple GPU names IOReport where it
        // publishes performance states; a VM's paravirtual GPU publishes none.
#ifdef __APPLE__
        require(has(hw, R"("utilization_source":"ioreport")") || has(hw, R"("utilization_source":"none")"),
                "gpu utilization source named");
#else
        require(!has(hw, R"("utilization_source":"none")"), "gpu utilization source resolved");
#endif
        std::printf("mode: GPU present\n");
    }
    else
    {
        std::printf("mode: no NVIDIA driver, GPU assertions skipped\n");
    }

    require(ovpc::export_json("ovpc_standalone.json") == OVPC_OK, "export");
    std::remove("ovpc_standalone.json");
    ovpc::shutdown();
    // Keep the arithmetic observable without sampling the checksum output.
    std::printf("workload checksum %.6g\n", sink);
    std::printf("ok\n");
    return 0;
}
