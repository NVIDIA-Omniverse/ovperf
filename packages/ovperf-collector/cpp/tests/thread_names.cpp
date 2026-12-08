// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <ovperf_collector/ovperf_collector.hpp>

int main()
{
    if (ovpc::set_thread_name(nullptr) != OVPC_API_ERROR_INVALID_ARGUMENT)
        return 1;
    if (ovpc::set_thread_name("ovpc-cpp") != OVPC_API_SUCCESS)
        return 1;
    return ovpc::is_initialized() ? 1 : 0;
}
