/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Hardware/run export reads live GPU diagnostics while the sampler updates
 * them. TSAN must see both normal ticks and permanent GPM failure transitions.
 */
#include <ovperf_collector/ovperf_collector.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "failed at line %d: %s\n", __LINE__, #condition); return 1; \
} } while (0)

int main(int argc, char** argv)
{
    (void)argv;
    const bool gpm = argc > 1;
    void* library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    CHECK(library);
    void (*fail_gpm)(void) = (void (*)(void))dlsym(library, "fixture_fail_gpm_samples");
    CHECK(fail_gpm);
    ovpc_config config = ovpc_config_default();
    config.sample_hz = 200;
    config.collect_gpm = gpm;
    CHECK(ovpc_initialize_struct(&config).status == OVPC_API_SUCCESS);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    const uint64_t window = ovpc_session_begin("gpu-export-race");
    CHECK(window);
    char* document = malloc(1024 * 1024);
    CHECK(document);
    CHECK(ovpc_hardware_info_json(document, 1024 * 1024) < 1024 * 1024);
    if (gpm) CHECK(strstr(document, "\"gpm_supported\":true"));
    fail_gpm();
    for (int i = 0; i < 100; ++i)
    {
        CHECK(ovpc_hardware_info_json(document, 1024 * 1024) < 1024 * 1024);
        CHECK(ovpc_run_json(document, 1024 * 1024, window) < 1024 * 1024);
        const struct timespec pause = {.tv_nsec = 2000000};
        nanosleep(&pause, NULL);
    }
    CHECK(ovpc_hardware_info_json(document, 1024 * 1024) < 1024 * 1024);
    CHECK(strstr(document, gpm ? "\"gpm_supported\":false" : "\"gpm_supported\":null"));
    CHECK(!strstr(document, "\"gpm_supported\":true"));
    CHECK(strstr(document, "\"utilization_source\":\"none\""));
    CHECK(!strstr(document, "\"utilization_source\":\"gpm\""));
    ovpc_session_end(window);
    ovpc_shutdown();
    free(document);
    dlclose(library);
    return 0;
}
