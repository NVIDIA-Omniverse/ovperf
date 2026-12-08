// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// The smallest thing that fails if the C++ surface breaks: scopes record a
// plausible duration, counters retain their last value, frame ticks only
// publish once an interval exists, sessions bound what an export contains, and
// every NVTX entry point is safe to call with no profiler attached.

#include <ovperf_collector/ovperf_collector.hpp>

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>

namespace
{

std::string read_all(const std::string& path)
{
    std::ifstream in(path);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void expect(bool ok, const char* what)
{
    if (!ok)
    {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

// The output helpers retry when the document grows between the sizing call
// and the writing call, as a live recording's does, and never hand back an
// empty string for a document that exists.
void check_output_buffers()
{
    std::size_t length = 1000;
    const std::string grown = ovpc::detail::to_string([&length](char* buffer, std::size_t capacity) {
        length += 20000;  // more than a fixed 4 KiB slack on every call
        if (buffer && length < capacity)
        {
            std::fill(buffer, buffer + length, 'x');
            buffer[length] = 0;
        }
        return length;
    });
    expect(grown.size() == length && grown.find_first_not_of('x') == std::string::npos,
           "a growing document is returned complete");
    bool thrown = false;
    try
    {
        ovpc::detail::to_string([](char*, std::size_t capacity) { return capacity ? capacity * 4 : 1000; });
    }
    catch (const ovpc::DocumentSizeError&)
    {
        thrown = true;
    }
    expect(thrown, "a document that always outgrows the buffer throws");
}

}  // namespace

int main()
{
    check_output_buffers();
    ovpc::Config cfg;
    cfg.component = "selftest";
    cfg.sample_hz = 50.0;
    expect(ovpc::init(cfg) == OVPC_API_SUCCESS, "init");
    expect(ovpc::is_initialized() && !ovpc::is_running(), "init does not collect");
    expect(ovpc::start_collection() == OVPC_API_SUCCESS, "start collection");
    expect(ovpc::is_running(), "is_running");
    // A sibling library taking a reference joins the run instead of starting a
    // second sampler, and its shutdown must not take the sampler from us.
    expect(ovpc::init(cfg) == OVPC_API_ERROR_ALREADY_RUNNING, "init is reference counted");
    expect(ovpc::shutdown() == OVPC_API_SUCCESS, "sibling releases");
    expect(ovpc::is_running(), "still running for the first holder");

    {
        ovpc::Scope s{"work"};
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    ovpc::Counter objects{"scene.object_count", "count"};
    objects.set(100.0);
    objects.add(5.0);
    expect(objects.last() == 105.0, "counter add accumulates");

    // The first tick has no interval to report; the second does.
    ovpc::frame_tick("render");
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ovpc::frame_tick("render");

    // Every NVTX shape, unprofiled: these must all be no-ops, not crashes.
    ovpc::Domain domain{"selftest.custom"};
    domain.mark("marker", ovpc::payload(std::int64_t{42}));
    domain.range_push("pushed", ovpc::payload(1.5));
    domain.range_pop();
    const std::uint64_t r = domain.range_start("overlapping");
    domain.range_end(r);
    {
        ovpc::Range overlapping{domain, "raii", ovpc::payload(std::uint64_t{7})};
    }
    ovpc::mark("checkpoint");

    // A session bounds what an export contains.
    ovpc::Counter inside{"phase.inside", "count"};
    std::uint64_t window = 0;
    {
        ovpc::Session phase{"measured"};
        window = phase.id();
        expect(window != 0, "session begin");
        inside.set(7.0);
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
    }
    ovpc::Counter outside{"phase.outside", "count"};
    outside.set(9.0);

    const std::string whole = "ovpc_selftest.json";
    const std::string part = "ovpc_selftest_window.json";
    expect(ovpc::export_json(whole) == OVPC_OK, "export whole run");
    expect(ovpc::export_json(part, window) == OVPC_OK, "export window");

    const std::string all = read_all(whole);
    expect(all.find(R"("schema":"ovperf_collector.run.v1")") != std::string::npos, "schema");
    expect(all.find("scope.work.duration_ms") != std::string::npos, "scope recorded");
    expect(all.find("scene.object_count") != std::string::npos, "counter recorded");
    expect(all.find("rate.render.interval_ms") != std::string::npos, "frame rate recorded");
    expect(all.find("\"hardware\"") != std::string::npos, "hardware info travels with the run");
    expect(all.find("available_bytes") != std::string::npos, "MemAvailable present");
    expect(all.find("phase.inside") != std::string::npos, "in-window metric in whole run");
    expect(all.find("phase.outside") != std::string::npos, "out-of-window metric in whole run");

    const std::string only = read_all(part);
    expect(only.find("phase.inside") != std::string::npos, "in-window metric in window export");
    expect(only.find("phase.outside") == std::string::npos,
           "out-of-window metric excluded from window export");

    expect(!ovpc::hardware_info().empty(), "hardware_info");
    expect(!ovpc::summary().empty(), "summary");
    expect(!ovpc::summary(window).empty(), "session summary");

    std::remove(whole.c_str());
    std::remove(part.c_str());
    ovpc::shutdown();
    expect(!ovpc::is_running(), "shutdown");
    expect(!ovpc::is_initialized(), "final reference released");
    cfg.collect_gpu = false;
    cfg.gpu_telemetry_hz = 5.0;
    expect(ovpc::init(cfg) == OVPC_API_SUCCESS, "extended GPU telemetry config");
    expect(ovpc::is_initialized() && !ovpc::is_running(), "configuration is available without collection");
    const auto configured = ovpc::run_json();
    expect(configured.find("\"gpu_telemetry_requested_hz\":5") != std::string::npos,
           "explicit telemetry rate reaches native config");
    expect(configured.find("\"gpu_telemetry_hz\":0") != std::string::npos,
           "GPU disabled suppresses telemetry");
    ovpc::shutdown();
    std::printf("ok\n");
    return 0;
}
