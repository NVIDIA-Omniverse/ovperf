/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Fork while another thread owns the API reference mutex, before it enters
 * core lifecycle code. Without API atfork ordering/reset the child inherits
 * a permanently held mutex. Link static core, --export-dynamic and
 * --wrap=pthread_mutex_lock. No production test hooks are required.
 */
#define _GNU_SOURCE
#include "collection_contract_api.h"
#include <pthread.h>
#include <stdatomic.h>
#include <sys/wait.h>
#include <unistd.h>

static contract_api api;
static _Thread_local bool hold_next_lock;
static atomic_bool holding_reference;
static atomic_bool release_reference;
static ovpc_api_status_t start_status;

int __real_pthread_mutex_lock(pthread_mutex_t* lock);
int __wrap_pthread_mutex_lock(pthread_mutex_t* lock)
{
    const int result = __real_pthread_mutex_lock(lock);
    if (result == 0 && hold_next_lock)
    {
        hold_next_lock = false;
        atomic_store(&holding_reference, true);
        while (!atomic_load(&release_reference)) contract_pause(1000000);
    }
    return result;
}

static void* start_with_held_reference(void* unused)
{
    (void)unused;
    hold_next_lock = true;
    start_status = api.start().status;
    return NULL;
}

static void* release_later(void* unused)
{
    (void)unused;
    contract_pause(80000000);
    atomic_store(&release_reference, true);
    return NULL;
}

int main(void)
{
    alarm(10);
    CHECK(contract_load(&api) == 0);
    CHECK(contract_initialize(NULL, false, false).status == OVPC_API_SUCCESS);
    pthread_t starter, releaser;
    CHECK(pthread_create(&starter, NULL, start_with_held_reference, NULL) == 0);
    const double deadline = contract_now() + 1.0;
    while (!atomic_load(&holding_reference) && contract_now() < deadline) contract_pause(1000000);
    CHECK(atomic_load(&holding_reference));
    CHECK(pthread_create(&releaser, NULL, release_later, NULL) == 0);
    const pid_t child = fork();
    CHECK(child >= 0);
    if (!child)
    {
        alarm(3);
        if (api.initialized() || api.collecting()) _exit(10);
        if (contract_initialize(NULL, false, false).status != OVPC_API_SUCCESS) _exit(11);
        if (ovpc_shutdown().status != OVPC_API_SUCCESS) _exit(12);
        _exit(0);
    }
    CHECK(pthread_join(starter, NULL) == 0);
    CHECK(pthread_join(releaser, NULL) == 0);
    CHECK(start_status == OVPC_API_SUCCESS);
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(api.initialized() && api.collecting());
    CHECK(api.stop().status == OVPC_API_SUCCESS);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}
