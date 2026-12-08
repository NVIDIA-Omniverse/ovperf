/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include <ovperf_collector/ovperf_categories.h>
#include <ovperf_collector/ovperf_collector_config.h>
#include "../src/ovpc_platform.h"
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#if !defined(_WIN32)
#include <sys/wait.h>
#endif

/* Darwin's TSan runtime takes its own locks before libSystem's fork
 * preparation, which then waits for libc locks that other threads release
 * through TSan (snprintf here): the runtime deadlocks itself, about one fork in
 * four. The fork below is checked everywhere else, including Linux TSan. */
#if defined(__APPLE__) && defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define OVPC_TEST_NO_THREADED_FORK 1
#endif
#endif

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, #condition); return 1; \
} } while (0)
#define FILTER(modes, include, exclude) \
    CHECK(ovpc_category_set_filter(modes, include, exclude).status == OVPC_API_SUCCESS)

static atomic_bool done;
static atomic_bool start;
static atomic_int readers_ready;
static atomic_int failed;
static ovpc_category_t concurrent_category;

static void* update_filters(void* unused)
{
    (void)unused;
    while (atomic_load(&readers_ready) != 3) {}
    atomic_store(&start, true);
    for (int i = 0; i < 2000; ++i)
    {
        if (ovpc_category_set_filter(OVPC_INSTRUMENT_ALL, i % 2 ? NULL : "", NULL).status !=
            OVPC_API_SUCCESS) atomic_store(&failed, 1);
    }
    atomic_store(&done, true);
    return NULL;
}

static void* read_and_register(void* unused)
{
    (void)unused;
    atomic_fetch_add(&readers_ready, 1);
    while (!atomic_load(&start)) {}
    do
    {
        uint32_t mask = ovpc_category_enabled_modes(concurrent_category);
        if (mask != 0 && mask != OVPC_INSTRUMENT_ALL) atomic_store(&failed, 1);
        /* Registration and updates must share one consistent filter state. */
        for (int i = 0; i < 8; ++i)
        {
            char name[32];
            snprintf(name, sizeof name, "concurrent.%d", i);
            ovpc_category_t category = ovpc_category_register(name);
            mask = ovpc_category_enabled_modes(category);
            if (category < 0 || (mask != 0 && mask != OVPC_INSTRUMENT_ALL))
                atomic_store(&failed, 1);
        }
    } while (!atomic_load(&done));
    return NULL;
}

static int test_filters(void)
{
    CHECK(ovpc_category_enabled_modes(0) == OVPC_INSTRUMENT_ALL);
    CHECK(ovpc_category_register("default") == 0);
    CHECK(ovpc_category_enabled_modes(-1) == 0);
    CHECK(ovpc_category_enabled_modes(256) == 0);
    CHECK(ovpc_category_enabled_modes(255) == 0);
    ovpc_category_t a = ovpc_category_register("library.A");
    ovpc_category_t child = ovpc_category_register("library.A.physics");
    ovpc_category_t aa = ovpc_category_register("library.AA");
    ovpc_category_t c = ovpc_category_register("library.C");
    CHECK(a > 0 && child > 0 && aa > 0 && c > 0);
    CHECK(ovpc_category_register("library.A") == a);
    FILTER(OVPC_INSTRUMENT_NVTX, "library.A,library.B,library.D", "library.A.physics");
    CHECK(ovpc_category_enabled_modes(a) == OVPC_INSTRUMENT_ALL);
    CHECK(ovpc_category_enabled_modes(child) == 3);
    CHECK(ovpc_category_enabled_modes(aa) == 3);
    CHECK(ovpc_category_enabled_modes(c) == 3);
    CHECK(ovpc_category_enabled_modes(0) == 3);
    ovpc_category_t deep = ovpc_category_register("library.A.physics.collision");
    CHECK(ovpc_category_enabled_modes(deep) == 3);
    ovpc_category_t b = ovpc_category_register("library.B");
    CHECK(ovpc_category_enabled_modes(b) == OVPC_INSTRUMENT_ALL);
    FILTER(OVPC_INSTRUMENT_RECORD, "library.C", NULL);
    CHECK(ovpc_category_enabled_modes(a) == 5);
    CHECK(ovpc_category_enabled_modes(c) == 3);
    FILTER(OVPC_INSTRUMENT_TIMING, "", NULL);
    CHECK(ovpc_category_enabled_modes(a) == 4);
    CHECK(ovpc_category_enabled_modes(c) == 2);
    FILTER(OVPC_INSTRUMENT_NVTX, "*", "*");
    CHECK(ovpc_category_enabled_modes(a) == 0);
    FILTER(OVPC_INSTRUMENT_ALL, NULL, "");
    CHECK(ovpc_category_enabled_modes(a) == OVPC_INSTRUMENT_ALL);
    FILTER(OVPC_INSTRUMENT_ALL, "*", "library");
    CHECK(ovpc_category_enabled_modes(c) == 0);
    CHECK(ovpc_category_enabled_modes(0) == OVPC_INSTRUMENT_ALL);
    FILTER(OVPC_INSTRUMENT_ALL, NULL, NULL);

    /* Caller-owned buffers must not remain referenced. */
    char include[] = "library.A";
    FILTER(OVPC_INSTRUMENT_ALL, include, NULL);
    memset(include, 'x', sizeof include - 1);
    CHECK(ovpc_category_enabled_modes(ovpc_category_register("library.A.new")) == 7);
    CHECK(ovpc_category_enabled_modes(ovpc_category_register("xxxxxxxxx.new")) == 0);
    FILTER(OVPC_INSTRUMENT_ALL, NULL, NULL);
    return 0;
}

static int test_invalid(void)
{
    const char* invalid[] = { "", ".a", "a.", "a..b", "a b", "a/b", "a*b", "*", "a,b", "\xc3\xa9" };
    CHECK(ovpc_category_register(NULL) == OVPC_ERR_INVALID);
    for (size_t i = 0; i < sizeof invalid / sizeof invalid[0]; ++i)
        CHECK(ovpc_category_register(invalid[i]) == OVPC_ERR_INVALID);
    char long_name[129];
    memset(long_name, 'x', sizeof long_name - 1);
    long_name[128] = '\0';
    CHECK(ovpc_category_register(long_name) == OVPC_ERR_INVALID);
    long_name[127] = '\0';
    CHECK(ovpc_category_register(long_name) >= 0);
    FILTER(OVPC_INSTRUMENT_ALL, "default", NULL);
    const char* invalid_lists[] = { ",a", "a,", "a,,b", "a.*", "a, b", "*,bad..name" };
    for (size_t i = 0; i < sizeof invalid_lists / sizeof invalid_lists[0]; ++i)
    {
        CHECK(ovpc_category_set_filter(7, invalid_lists[i], NULL).status ==
              OVPC_API_ERROR_INVALID_ARGUMENT);
        CHECK(ovpc_category_set_filter(7, "", invalid_lists[i]).status ==
              OVPC_API_ERROR_INVALID_ARGUMENT);
        CHECK(ovpc_category_enabled_modes(0) == 7);
        CHECK(ovpc_category_enabled_modes(ovpc_category_register("library.A")) == 0);
    }
    CHECK(ovpc_category_set_filter(0, "", NULL).status == OVPC_API_ERROR_INVALID_ARGUMENT);
    CHECK(ovpc_category_set_filter(8, "", NULL).status == OVPC_API_ERROR_INVALID_ARGUMENT);
    CHECK(ovpc_category_set_filter(UINT32_MAX, "", NULL).status == OVPC_API_ERROR_INVALID_ARGUMENT);
    CHECK(ovpc_category_enabled_modes(0) == 7);
    char long_list[4097];
    memset(long_list, 'x', sizeof long_list - 1);
    long_list[4096] = '\0';
    CHECK(ovpc_category_set_filter(7, long_list, NULL).status == OVPC_API_ERROR_INVALID_ARGUMENT);
    /* The maximum valid list has 32 names of 127 bytes and 31 commas. */
    for (int i = 0; i < 32; ++i)
    {
        memset(long_list + i * 128, 'x', 127);
        long_list[i * 128 + 127] = i == 31 ? '\0' : ',';
    }
    FILTER(7, long_list, NULL);
    CHECK(ovpc_category_enabled_modes(ovpc_category_register(long_name)) == 7);
    char many[80] = "";
    for (int i = 0; i < 32; ++i) strcat(many, i ? ",x" : "x");
    FILTER(7, many, NULL);
    strcat(many, ",x");
    CHECK(ovpc_category_set_filter(7, many, NULL).status == OVPC_API_ERROR_INVALID_ARGUMENT);
    CHECK(ovpc_category_enabled_modes(0) == 0);
    FILTER(7, NULL, NULL);
    return 0;
}

static int test_lifecycle(void)
{
    ovpc_category_t before = ovpc_category_register("lifetime");
    FILTER(OVPC_INSTRUMENT_NVTX, "", NULL);
    ovpc_config_entry_t entries[] = {
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, false),
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_metric((ovpc_string_t){ "*", 1 }, false)
    };
    ovpc_config_t config = { entries, 3 };
    for (int i = 0; i < 2; ++i)
    {
        CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
        CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
        CHECK(ovpc_stop_collection().status == OVPC_API_SUCCESS);
        CHECK(ovpc_category_register("lifetime") == before);
        CHECK(ovpc_category_enabled_modes(before) == 3);
        CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
        CHECK(ovpc_category_register("lifetime") == before);
        CHECK(ovpc_category_enabled_modes(before) == 3);
    }
    FILTER(7, NULL, NULL);
    return 0;
}

static int test_concurrency(void)
{
    concurrent_category = ovpc_category_register("concurrent");
    pthread_t writer, readers[3];
    CHECK(pthread_create(&writer, NULL, update_filters, NULL) == 0);
    for (int i = 0; i < 3; ++i)
        CHECK(pthread_create(&readers[i], NULL, read_and_register, NULL) == 0);
#if !defined(_WIN32) && !defined(OVPC_TEST_NO_THREADED_FORK)
    /* Fork during updates. The child can register and replace filters safely. */
    pid_t child = fork();
    CHECK(child >= 0);
    if (child == 0)
    {
        alarm(3);
        if (ovpc_category_register("concurrent") != concurrent_category) _exit(1);
        if (ovpc_category_register("child") < 0) _exit(2);
        if (ovpc_category_set_filter(7, "child", NULL).status != OVPC_API_SUCCESS) _exit(3);
        _exit(0);
    }
    int status;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
#endif
    CHECK(pthread_join(writer, NULL) == 0);
    for (int i = 0; i < 3; ++i) CHECK(pthread_join(readers[i], NULL) == 0);
    CHECK(!atomic_load(&failed));
    FILTER(7, NULL, NULL);
    return 0;
}

static int test_capacity(void)
{
    int added = 0;
    for (int i = 0; i < 256; ++i)
    {
        char name[32];
        snprintf(name, sizeof name, "capacity.%d", i);
        ovpc_category_t category = ovpc_category_register(name);
        if (category == OVPC_ERR_FULL) break;
        CHECK(category >= 0 && category < 256);
        CHECK(ovpc_category_register(name) == category);
        ++added;
    }
    CHECK(added > 0 && added < 256);
    CHECK(ovpc_category_register("capacity.overflow") == OVPC_ERR_FULL);
    CHECK(ovpc_category_register("default") == 0);
    FILTER(7, NULL, NULL);
    for (int i = 0; i < 256; ++i) CHECK(ovpc_category_enabled_modes(i) == 7);
    return 0;
}

int main(void)
{
    CHECK(test_filters() == 0);
    CHECK(test_invalid() == 0);
    CHECK(test_lifecycle() == 0);
    CHECK(test_concurrency() == 0);
    CHECK(test_capacity() == 0);
    return 0;
}
