/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 *
 * Readers inside ovpc_summary_json() while another thread initialises and
 * shuts the collector down. Registered with ctest as summary_race; the
 * timeout is the assertion.
 *
 * This used to hang an -O2 build within seconds while an -O1 sanitizer build
 * completed, which is why it did not show up next to the use-after-free that
 * shutdown_race.c covers. The hung process showed one thread running and
 * every other thread, main included, in futex_wait: shutdown joined the
 * sampler before it took the write side of the liveness lock, the sampler's
 * tick needed the registry mutex, and four readers formatting summaries
 * re-took that mutex faster than the woken sampler could get it. A convoy,
 * not a cycle, which is why reading the code for a lock-order inversion found
 * nothing. Stop now takes the write side first (draining the readers, and
 * admitting no new ones) and joins the sampler after; see ovpc_core_stop.
 *
 * Standalone, outside ctest:
 *
 *   gcc -O2 -pthread -Ic/include -Ic/src -Ithird_party \
 *       c/tests/summary_race_repro.c c/src/*.c -o repro -ldl -lm
 *   timeout 25 ./repro || echo hung
 */

#include "../src/ovpc_platform.h"
#include <stdatomic.h>
#include <stdio.h>

#include "ovperf_collector/ovperf_collector.h"

static atomic_bool quit;

static int stop_readers(pthread_t* threads, int count)
{
    atomic_store(&quit, true);
    int failed = 0;
    for (int i = 0; i < count; ++i)
    {
        const int status = pthread_join(threads[i], NULL);
        if (status != 0)
        {
            fprintf(stderr, "reader %d join failed: %d\n", i, status);
            failed = 1;
        }
    }
    return failed;
}

static void* reader(void* arg)
{
    (void)arg;
    char json[8192];
    while (!atomic_load(&quit))
    {
        ovpc_summary_json(json, sizeof json, 0);
    }
    return NULL;
}

int main(void)
{
    pthread_t threads[4];
    for (int i = 0; i < 4; ++i)
    {
        const int status = pthread_create(&threads[i], NULL, reader, NULL);
        if (status != 0)
        {
            fprintf(stderr, "reader %d creation failed: %d\n", i, status);
            stop_readers(threads, i);
            return 1;
        }
    }
    for (int round = 0; round < 150; ++round)
    {
        ovpc_config cfg = ovpc_config_default();
        cfg.sample_hz = 200.0;
        cfg.collect_gpu = 0;
        if (ovpc_initialize_struct(&cfg).status != OVPC_API_SUCCESS)
        {
            fprintf(stderr, "init failed in round %d\n", round);
            stop_readers(threads, 4);
            return 1;
        }
        if (ovpc_start_collection().status != OVPC_API_SUCCESS)
        {
            fprintf(stderr, "collection start failed in round %d\n", round);
            stop_readers(threads, 4);
            ovpc_shutdown();
            return 1;
        }
#ifdef _WIN32
        Sleep(2);
#else
        usleep(1500);
#endif
        ovpc_shutdown();
    }
    if (stop_readers(threads, 4)) return 1;
    printf("150 init/shutdown rounds under 4 summary readers, no hang\n");
    return 0;
}
