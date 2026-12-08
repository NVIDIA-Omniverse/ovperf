/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include <ovperf_collector/ovperf_collector.h>
#include <stdio.h>
#include <unistd.h>

typedef struct ovpc_gpu ovpc_gpu;
static int opens;
/* Model the allocation failure returned by ovpc_gpu_open_selected before
 * loading NVML. A second call must still acquire and release the query lock. */
ovpc_gpu* __wrap_ovpc_gpu_open(_Bool want_gpm)
{
    (void)want_gpm;
    ++opens;
    return NULL;
}

int main(void)
{
    alarm(5);
    if (!ovpc_hardware_info_json(NULL, 0)) return 1;
    if (!ovpc_hardware_info_json(NULL, 0)) return 1;
    if (opens != 2) return 1;
    puts("hardware info recovers after GPU allocation failure");
    return 0;
}
