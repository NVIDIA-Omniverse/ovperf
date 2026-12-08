/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200809L
#include <ovperf_collector/ovperf_collector.h>
#include <ovperf_collector/ovperf_collector_config.h>
#include <pthread.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
static int applying, release_apply, replacing, replaced;
static ovpc_api_status_t first_status, stop_status, next_status;

ovpc_result_t __real_ovpc_set_auto_flush(const char* path, uint64_t seconds);
ovpc_result_t __wrap_ovpc_set_auto_flush(const char* path, uint64_t seconds)
{
    pthread_mutex_lock(&lock);
    applying = 1;
    pthread_cond_broadcast(&changed);
    while (!release_apply) pthread_cond_wait(&changed, &lock);
    pthread_mutex_unlock(&lock);
    return __real_ovpc_set_auto_flush(path, seconds);
}

static void* initialize_first(void* unused)
{
    (void)unused;
    ovpc_config_entry_t entries[] = {
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, false),
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_uint64(OVPC_CONFIG_AUTO_FLUSH_SECONDS, 123),
        ovpc_config_entry_string(OVPC_CONFIG_AUTO_FLUSH_PATH,
                                (ovpc_string_t){"previous.json", 13})
    };
    const ovpc_config_t config = {entries, 4};
    first_status = ovpc_initialize(&config).status;
    return NULL;
}

static void* replace_lifetime(void* unused)
{
    (void)unused;
    pthread_mutex_lock(&lock);
    replacing = 1;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
    stop_status = ovpc_shutdown().status;
    ovpc_config config = ovpc_config_default();
    config.collect_gpu = 0;
    config.nvtx = 0;
    next_status = ovpc_initialize_struct(&config).status;
    pthread_mutex_lock(&lock);
    replaced = 1;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
    return NULL;
}

int main(void)
{
    alarm(10);
    pthread_t initializer, replacer;
    CHECK(pthread_create(&initializer, NULL, initialize_first, NULL) == 0);
    pthread_mutex_lock(&lock);
    while (!applying) pthread_cond_wait(&changed, &lock);
    pthread_mutex_unlock(&lock);
    CHECK(pthread_create(&replacer, NULL, replace_lifetime, NULL) == 0);
    pthread_mutex_lock(&lock);
    while (!replacing) pthread_cond_wait(&changed, &lock);
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 1;
    int status = 0;
    while (!replaced && status == 0)
        status = pthread_cond_timedwait(&changed, &lock, &deadline);
    release_apply = 1;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
    CHECK(pthread_join(initializer, NULL) == 0);
    CHECK(pthread_join(replacer, NULL) == 0);
    CHECK(first_status == OVPC_API_SUCCESS && stop_status == OVPC_API_SUCCESS &&
          next_status == OVPC_API_SUCCESS);
    CHECK(ovpc_auto_flush_seconds() == 0);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}
