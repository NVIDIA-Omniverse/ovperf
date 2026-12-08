/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include <ovperf_collector/ovperf_collector.h>
#include <windows.h>

static uint64_t ticks(FILETIME value)
{
    return ((uint64_t)value.dwHighDateTime << 32) | value.dwLowDateTime;
}

ovpc_result_t ovpc_read_system_cpu(uint64_t* total, uint64_t* idle)
{
    if (!total || !idle)
        return (ovpc_result_t){OVPC_API_ERROR_INVALID_ARGUMENT};
    /* GetSystemTimes covers the calling thread's primary processor group.
     * Publishing that subset as whole-host accounting would be misleading. */
    if (GetActiveProcessorGroupCount() != 1)
        return (ovpc_result_t){OVPC_API_ERROR_IO};
    FILETIME idle_time, kernel_time, user_time;
    if (!GetSystemTimes(&idle_time, &kernel_time, &user_time))
        return (ovpc_result_t){OVPC_API_ERROR_IO};
    const uint64_t kernel = ticks(kernel_time), user = ticks(user_time);
    const uint64_t idle_ticks = ticks(idle_time);
    if (kernel > UINT64_MAX - user || idle_ticks > kernel + user)
        return (ovpc_result_t){OVPC_API_ERROR_IO};
    /* Kernel time already includes idle time. Units are 100 ns on Windows;
     * consumers compute a ratio from deltas, never assume Linux USER_HZ. */
    *total = kernel + user;
    *idle = idle_ticks;
    return (ovpc_result_t){OVPC_API_SUCCESS};
}
