/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * A tick has already recorded CPU data when NVML stalls. Closing its window
 * must drain that tick, retaining the caller's original time boundary, so a
 * saved summary cannot disagree with a later export of the closed window.
 */
#include <ovperf_collector/ovperf_collector.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "failed at line %d: %s\n", __LINE__, #condition); return 1; \
} } while (0)

static atomic_bool closing;
static atomic_bool closed;
static uint64_t window;
static uint64_t opened_window;
static char* first_summary;

static void pause_ms(long milliseconds)
{
    const struct timespec pause = {.tv_sec = milliseconds / 1000,
                                  .tv_nsec = (milliseconds % 1000) * 1000000};
    nanosleep(&pause, NULL);
}

static char* read_summary(void)
{
    const size_t length = ovpc_summary_json(NULL, 0, window);
    char* result = malloc(length + 1);
    if (result) ovpc_summary_json(result, length + 1, window);
    return result;
}

static void* end_window(void* unused)
{
    (void)unused;
    atomic_store(&closing, true);
    ovpc_session_end(window);
    first_summary = read_summary();
    atomic_store(&closed, true);
    return NULL;
}

static void* begin_window(void* unused)
{
    (void)unused;
    atomic_store(&closing, true);
    opened_window = ovpc_session_begin("delayed-begin");
    atomic_store(&closed, true);
    return NULL;
}

int main(int argc, char** argv)
{
    (void)argv;
    const bool beginning = argc > 1;
    void* library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    CHECK(library);
    void (*hold)(void) = (void (*)(void))dlsym(library, "fixture_hold_next_memory");
    int (*waiting)(void) = (int (*)(void))dlsym(library, "fixture_memory_waiting");
    void (*release)(void) = (void (*)(void))dlsym(library, "fixture_release_memory");
    unsigned int (*ticks)(void) = (unsigned int (*)(void))dlsym(library, "fixture_memory_ticks");
    CHECK(hold && waiting && release && ticks);

    ovpc_config config = ovpc_config_default();
    config.component = "closed-window-snapshot";
    config.sample_hz = 100;
    config.collect_gpm = false;
    CHECK(ovpc_initialize_struct(&config).status == OVPC_API_SUCCESS);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    window = ovpc_session_begin("window-race");
    CHECK(window);
    /* The delayed tick must have begun inside the window, rather than being
     * an initial sample that started before session_begin returned. */
    const unsigned int initial_ticks = ticks();
    for (int retry = 0; retry < 3000 && ticks() < initial_ticks + 2; ++retry) pause_ms(1);
    CHECK(ticks() >= initial_ticks + 2);
    hold();
    for (int retry = 0; retry < 3000 && !waiting(); ++retry) pause_ms(1);
    CHECK(waiting());

    pthread_t closer;
    CHECK(pthread_create(&closer, NULL, beginning ? begin_window : end_window, NULL) == 0);
    for (int retry = 0; retry < 3000 && !atomic_load(&closing); ++retry) pause_ms(1);
    CHECK(atomic_load(&closing));
    /* The held driver call is the synchronization point. This bounded grace
     * period gives the closing thread a chance to return incorrectly. */
    for (int retry = 0; retry < 200 && !atomic_load(&closed); ++retry) pause_ms(1);
    const bool closed_before_release = atomic_load(&closed);
    const double release_time = ovpc_now();
    release();
    CHECK(pthread_join(closer, NULL) == 0);
    if (beginning)
    {
        CHECK(opened_window && !closed_before_release);
        ovpc_session_end(opened_window);
        const size_t length = ovpc_run_json(NULL, 0, opened_window);
        char* document = malloc(length + 1);
        CHECK(document);
        ovpc_run_json(document, length + 1, opened_window);
        const char* name = strstr(document, "\"name\":\"delayed-begin\"");
        const char* begin = name ? strstr(name, "\"t_begin\":") : NULL;
        CHECK(begin);
        const double begin_time = strtod(begin + 10, NULL);
        fprintf(stderr, "begin=%.9f release=%.9f\n", begin_time, release_time);
        /* A delayed begin must not backdate its boundary samples: another
         * thread may already have closed a window before this one got in. */
        CHECK(begin_time >= release_time);
        ovpc_session_end(window);
        ovpc_shutdown();
        free(document);
        dlclose(library);
        return 0;
    }
    CHECK(first_summary);
    /* Let later sampler ticks run: none may append into the closed window. */
    pause_ms(40);
    char* later_summary = read_summary();
    CHECK(later_summary);
    const size_t length = ovpc_run_json(NULL, 0, window);
    char* document = malloc(length + 1);
    CHECK(document);
    ovpc_run_json(document, length + 1, window);
    ovpc_shutdown();

    const char* name = strstr(document, "\"name\":\"window-race\"");
    const char* end = name ? strstr(name, "\"t_end\":") : NULL;
    CHECK(end && strtod(end + 8, NULL) < release_time);
    const bool stable = strcmp(first_summary, later_summary) == 0;
    fprintf(stderr, "closed_before_release=%d summary_stable=%d\n",
            closed_before_release, stable);
    CHECK(!closed_before_release && stable);
    CHECK(strstr(first_summary, "\"gpu.0.memory.used_bytes\""));
    free(first_summary);
    free(later_summary);
    free(document);
    dlclose(library);
    return 0;
}
