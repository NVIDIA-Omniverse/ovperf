// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// How an OV library instruments itself.
//
// The library records; it does not start a sampler. Device counters are
// box-global, so N libraries each polling NVML would produce the same numbers
// at N times the driver traffic. The run owner initializes and starts collection.
//
//   cmake -S . -B build
//   cmake --build build --target ovpc_library_example
//   ./build/cpp/examples/ovpc_library_example

#include <ovperf_collector/ovperf_collector.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>

namespace
{

// Function-local statics, not namespace-scope ones. A namespace-scope
// initialiser runs before main(), which is before init(), and metric() called
// then returns an invalid slot that silently discards every record after it.
// The lookup still happens exactly once, on the first call.
std::int32_t draw_calls()
{
    static const std::int32_t slot = ovpc::metric("ovrtx.draw_call_count", "count");
    return slot;
}

const ovpc::Domain& domain()
{
    static const ovpc::Domain d{"ovrtx"};
    return d;
}

void render_frame(int index)
{
    ovpc::Scope frame{"render_frame"};

    {
        ovpc::Scope cull{"cull"};
        std::this_thread::sleep_for(std::chrono::microseconds(400));
    }
    {
        ovpc::Scope draw{"draw"};
        std::this_thread::sleep_for(std::chrono::microseconds(1200));
    }

    ovpc::record(draw_calls(), 1200 + index);
    // Only recorded when a profiler is attached; inert otherwise.
    domain().mark("present", ovpc::payload(static_cast<std::int64_t>(index)));
    ovpc::frame_tick("render");
}

}  // namespace

int main()
{
    // A host application would call this once. A library called from an
    // application that already initialised gets OVPC_API_ERROR_ALREADY_RUNNING
    // and shares the initialized resources. The host owns collection startup.
    ovpc::init("ovrtx");
    ovpc::start_collection();

    for (int i = 0; i < 120; ++i)
    {
        render_frame(i);
    }

    std::printf("%s\n", ovpc::summary().c_str());
    ovpc::export_json("run.json");
    ovpc::shutdown();
    return 0;
}
