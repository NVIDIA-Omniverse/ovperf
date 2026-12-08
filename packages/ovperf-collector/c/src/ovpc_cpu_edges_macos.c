/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
/* Everything below is macOS only. Elsewhere the file compiles to nothing, so a
 * build that takes every source in this directory still links. */
#ifdef __APPLE__
#include <ovperf_collector/ovperf_collector.h>
#include <mach/mach.h>
#include <stdbool.h>

ovpc_result_t ovpc_read_system_cpu(uint64_t* total, uint64_t* idle)
{
    if (!total || !idle)
        return (ovpc_result_t){OVPC_API_ERROR_INVALID_ARGUMENT};
    /* Per-processor ticks, summed here into 64 bits. HOST_CPU_LOAD_INFO sums
     * them into one 32-bit counter, which wraps within weeks of uptime on a
     * many-core host; each processor's own counter takes over a year. */
    natural_t count = 0;
    processor_info_array_t info = NULL;
    mach_msg_type_number_t info_count = 0;
    mach_port_t host = mach_host_self();
    const kern_return_t status =
        host_processor_info(host, PROCESSOR_CPU_LOAD_INFO, &count, &info, &info_count);
    mach_port_deallocate(mach_task_self(), host);
    if (status != KERN_SUCCESS)
        return (ovpc_result_t){OVPC_API_ERROR_IO};
    const processor_cpu_load_info_t load = (processor_cpu_load_info_t)info;
    uint64_t sum = 0;
    uint64_t idle_sum = 0;
    const bool complete = count > 0 && (uint64_t)count * CPU_STATE_MAX <= info_count;
    for (natural_t cpu = 0; complete && cpu < count; ++cpu)
    {
        for (int state = 0; state < CPU_STATE_MAX; ++state) sum += load[cpu].cpu_ticks[state];
        idle_sum += load[cpu].cpu_ticks[CPU_STATE_IDLE];
    }
    vm_deallocate(mach_task_self(), (vm_address_t)info, (vm_size_t)info_count * sizeof *info);
    if (!complete || sum == 0)
        return (ovpc_result_t){OVPC_API_ERROR_IO};
    /* Accumulated run time in 10 ms units per processor. Darwin reports the
     * nice state as zero and has no iowait state to fold into idle. Consumers
     * use deltas only. */
    *total = sum;
    *idle = idle_sum;
    return (ovpc_result_t){OVPC_API_SUCCESS};
}
#else
typedef int ovpc_macos_source; /* a translation unit needs one declaration */
#endif /* __APPLE__ */
