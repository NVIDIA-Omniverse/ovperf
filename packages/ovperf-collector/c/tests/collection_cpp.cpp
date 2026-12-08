// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#undef NDEBUG
#include <ovperf_collector/ovperf_collector.hpp>
#include <cassert>
#include <cstring>
#include <utility>

int main()
{
    // Keep the public string overload usable by existing function pointers.
    [[maybe_unused]] int (*legacy_init)(const std::string&) = &ovpc::init;
    bool capture_error = false;
    try { ovpc::snapshot(); }
    catch (const ovpc::SnapshotError& error)
    {
        const std::runtime_error& legacy_error = error;
        assert(!std::strcmp(legacy_error.what(),
                            "ovpc_snapshot_capture: collector is not initialized"));
        capture_error = true;
    }
    assert(capture_error);

    ovpc::Config config;
    config.collect_gpu = false;
    config.metrics = {{"*", false}, {"process.memory.rss_bytes", true}};
    assert(ovpc::init(config) == OVPC_API_SUCCESS);
    assert(ovpc::is_initialized() && !ovpc::is_collecting());
    auto point = ovpc::snapshot(ovpc::SnapshotMode::fresh);
    assert(point.size() == 1 && point.at(0).valid && point.at(0).fresh);
    assert(!std::strcmp(point.at(0).name, "process.memory.rss_bytes"));
    const double memory = point.at(0).value;
    assert(memory > 0);
    assert(ovpc::start_collection() == OVPC_API_SUCCESS);
    ovpc::Scope scope{"measured", 0, false};
    assert(scope.end() >= 0 && scope.end() == scope.elapsed_seconds());
    assert(ovpc::stop_collection() == OVPC_API_SUCCESS);
    assert(ovpc::shutdown() == OVPC_API_SUCCESS);
    auto moved = std::move(point);
    assert(moved.at(0).value == memory && point.size() == 0);
    assert(moved.json().find("ovperf_collector.snapshot.v1") != std::string::npos);
    bool range_error = false;
    try { moved.at(1); } catch (const std::out_of_range&) { range_error = true; }
    assert(range_error);
    assert(ovpc::read_system_cpu().has_value());
}
