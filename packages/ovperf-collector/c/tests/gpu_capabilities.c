/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include "ovpc_internal.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "failed at line %d: %s\n", __LINE__, #condition); return 1; \
} } while (0)

int main(int argc, char** argv)
{
    (void)argv;
    const bool transient = getenv("OVPC_FAKE_UTIL_TRANSIENT") != NULL;
    /* CUDA's remapping must never change NVML's physical device identity. */
    setenv("CUDA_VISIBLE_DEVICES", "7,2,5,0,6,1,4,3", 1);
    ovpc_gpu* gpu = ovpc_gpu_open(true);
    CHECK(ovpc_gpu_available(gpu));
    CHECK(ovpc_gpu_count(gpu) == 7);
    for (int slot = 0; slot < 7; ++slot)
    {
        const unsigned int physical = slot < 2 ? (unsigned int)slot : (unsigned int)slot + 1;
        const ovpc_gpu_device* device = ovpc_gpu_device_at(gpu, slot);
        char expected[64];
        snprintf(expected, sizeof expected, "GPU-physical-%u", physical);
        CHECK(strcmp(device->uuid, expected) == 0);
        if (argc == 1)
        {
            CHECK(device->index == physical);
            snprintf(expected, sizeof expected, "%u", physical);
            CHECK(strcmp(device->series_id, expected) == 0);
        }
        for (int tick = 0; tick < 3; ++tick)
        {
            ovpc_gpu_sample sample;
            ovpc_gpu_read(gpu, slot, tick, &sample);
            CHECK(sample.has_mem && sample.mem_used == 1000 * (physical + 1));
            if (transient)
            {
                CHECK(sample.has_util);
                CHECK(sample.util == 0.4 && sample.mem_util == 0.25);
            }
            else
            {
                CHECK(!sample.has_util);
            }
        }
    }
    void* library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    unsigned int (*calls)(void) = (unsigned int (*)(void))dlsym(library, "fixture_util_calls");
    CHECK(calls && calls() == (transient ? 28u : 7u));
    dlclose(library);
    ovpc_gpu_close(gpu);
    return 0;
}
