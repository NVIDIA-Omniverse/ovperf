/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#define _GNU_SOURCE
#include "collection_contract_api.h"
#include <ovperf_collector/ovperf_categories.h>
#include <sys/wait.h>
#include <unistd.h>

unsigned int fixture_fork_count(void);

int main(int argc, char** argv)
{
    alarm(10);
    CHECK(argc == 2);
    const unsigned int per_cycle = !strcmp(argv[1], "both") ? 2 : 1;
    const ovpc_category_t category = ovpc_category_register("nvml.fork");
    CHECK(category > 0);
    ovpc_config config = ovpc_config_default();
    config.nvtx = 0;
    for (unsigned int cycle = 0; cycle < 3; ++cycle)
    {
        CHECK(ovpc_initialize_struct(&config).status == OVPC_API_SUCCESS);
        CHECK(ovpc_is_initialized() && !ovpc_is_collecting());
        /* The child reset must keep both mutexes recursive: its NVML also
         * forks while initializing and closing its independent collector. */
        const pid_t child = fork();
        CHECK(child >= 0);
        if (!child)
        {
            alarm(3);
            const unsigned int before = fixture_fork_count();
            if (ovpc_category_register("nvml.fork") != category) _exit(15);
            if (ovpc_is_initialized() || ovpc_is_collecting()) _exit(10);
            if (ovpc_initialize_struct(&config).status != OVPC_API_SUCCESS) _exit(11);
            if (ovpc_shutdown().status != OVPC_API_SUCCESS) _exit(12);
            if (ovpc_is_initialized()) _exit(13);
            if (fixture_fork_count() != before + per_cycle) _exit(14);
            _exit(0);
        }
        int status = 0;
        CHECK(waitpid(child, &status, 0) == child);
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
        CHECK(ovpc_is_initialized() && !ovpc_is_collecting());
        CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
        CHECK(ovpc_stop_collection().status == OVPC_API_SUCCESS);
        CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
        CHECK(!ovpc_is_initialized());
        CHECK(fixture_fork_count() == (cycle + 1) * per_cycle);
    }
    return 0;
}
