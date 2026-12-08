// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <ovperf_collector/regions.hpp>
#include <cmath>

int disabledWork(int value);

int main()
{
    OVPC_CATEGORY(category, "test.mixed");
    OVPC_FUNCTION(category, OVPC_INSTRUMENT_TIMING);
    ovpc::Region timing(category, "explicit", OVPC_INSTRUMENT_TIMING);
    return disabledWork(41) == 42 && std::isfinite(timing.end()) ? 0 : 1;
}
