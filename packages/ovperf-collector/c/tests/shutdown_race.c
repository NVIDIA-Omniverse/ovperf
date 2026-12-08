/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 *
 * The public API against shutdown, which is what a test harness does every
 * time it tears the collector down while a worker thread is still recording.
 *
 * Before the liveness lock this aborted in well under a second: a caller read
 * the registry that shutdown had already freed. Run it under
 * -fsanitize=address to see the failure rather than the corruption.
 */

#include "../src/ovpc_platform.h"
#include <stdatomic.h>
#include <stdio.h>

#include "ovperf_collector/ovperf_collector.h"

/* Four is enough with the long call below, and leaves the machine usable:
 * this runs at about 1.4 cores for a second rather than pinning eight. */
#define WORKERS 4
#define ROUNDS 150

static atomic_bool quit;

static void* worker(void* arg)
{
    (void)arg;
    while (!atomic_load(&quit))
    {
        const int32_t h = ovpc_metric("race.counter", "n");
        ovpc_record(h, 1.0);
        ovpc_last(h);
        const uint64_t scope = ovpc_scope_begin(0, "race.scope", 0, 0);
        ovpc_scope_end(scope);
        ovpc_frame_tick(0, "race.frame", 0);
        const uint64_t session = ovpc_session_begin("race.session");
        ovpc_session_end(session);
        /* Serialising every series keeps the thread inside the guarded region
         * for most of its loop, which is what takes this test from catching a
         * use-after-free once in five runs to five in five. It used to be left
         * out because four threads calling it across init/shutdown churn hung
         * an -O2 build: shutdown joined the sampler before draining the
         * readers, and the readers' hold on the registry mutex starved the
         * tick the join was waiting for. Stop now drains first and joins
         * after (ovpc_core_stop); summary_race_repro.c covers that hang on
         * its own. */
        char json[4096];
        ovpc_summary_json(json, sizeof json, 0);
    }
    return NULL;
}

int main(void)
{
    pthread_t threads[WORKERS];
    for (int i = 0; i < WORKERS; ++i)
    {
        if (pthread_create(&threads[i], NULL, worker, NULL) != 0)
        {
            fprintf(stderr, "could not start worker %d\n", i);
            return 1;
        }
    }

    for (int round = 0; round < ROUNDS; ++round)
    {
        ovpc_config cfg = ovpc_config_default();
        cfg.sample_hz = 200.0;
        cfg.collect_gpu = 0;
        if (ovpc_initialize_struct(&cfg).status != OVPC_API_SUCCESS)
        {
            fprintf(stderr, "init failed in round %d\n", round);
            atomic_store(&quit, true);
            for (int i = 0; i < WORKERS; ++i) pthread_join(threads[i], NULL);
            return 1;
        }
        if (ovpc_start_collection().status != OVPC_API_SUCCESS)
        {
            fprintf(stderr, "collection start failed in round %d\n", round);
            atomic_store(&quit, true);
            for (int i = 0; i < WORKERS; ++i) pthread_join(threads[i], NULL);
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

    atomic_store(&quit, true);
    for (int i = 0; i < WORKERS; ++i)
    {
        pthread_join(threads[i], NULL);
    }
    printf("%d init/shutdown rounds against %d API threads, no crash\n", ROUNDS, WORKERS);
    return 0;
}
