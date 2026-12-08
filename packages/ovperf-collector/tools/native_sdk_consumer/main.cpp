// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <ovperf_collector/ovperf_collector.hpp>
#include <ovperf_collector/regions.hpp>
#include <cmath>

int main()
{
    ovpc::Timer timer;
    if (!timer.start() || timer.stop() < 0.0)
        return 1;
    if (ovpc::set_thread_name("sdk-cpp") != OVPC_API_SUCCESS)
        return 2;
    ovpc::Config config;
    config.collect_gpu = false;
    config.nvtx = 1;
    if (ovpc::init(config) != OVPC_API_SUCCESS || ovpc::start_collection() != OVPC_API_SUCCESS)
        return 3;
    {
        ovpc::Scope scope{"sdk.cpp"};
        ovpc::Range range{"sdk.cpp.nvtx"};
        const ovpc::Category category("sdk.consumer.cpp");
        OVPC_FUNCTION(category, OVPC_INSTRUMENT_NVTX);
        auto region = ovpc::Region::lazy(category, [] { return "sdk.cpp.region"; });
        if (!category.valid() || !std::isfinite(region.end()))
            return 6;
    }
    if (ovpc::stop_collection() != OVPC_API_SUCCESS)
        return 4;
    return ovpc::shutdown() == OVPC_API_SUCCESS ? 0 : 5;
}
