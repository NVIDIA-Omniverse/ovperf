/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 *
 * hardware_info() from several threads with no sampler running.
 *
 * That path opens NVML to answer and closes it again, and two threads reaching
 * the dlclose at the same moment tear the library out from under whichever one
 * is still inside it. One query each from four threads is enough to put two of
 * them there together. More is not more coverage, it is only more nvmlInit and
 * nvmlShutdown cycles, and on a busy GPU node those are slow enough to look
 * like a hang.
 */

#include "../src/ovpc_platform.h"
#include <stdio.h>

#include "ovperf_collector/ovperf_collector.h"

#define THREADS 4

static void* ask(void* arg)
{
    (void)arg;
    char buf[4096];
    ovpc_hardware_info_json(buf, sizeof buf);
    return NULL;
}

int main(void)
{
    /* Deliberately not running: that is the branch that opens NVML itself. */
    pthread_t threads[THREADS];
    for (int i = 0; i < THREADS; ++i)
    {
        if (pthread_create(&threads[i], NULL, ask, NULL) != 0)
        {
            fprintf(stderr, "could not start thread %d\n", i);
            return 1;
        }
    }
    for (int i = 0; i < THREADS; ++i)
    {
        pthread_join(threads[i], NULL);
    }
    printf("%d threads queried hardware_info concurrently, no crash\n", THREADS);
    return 0;
}
