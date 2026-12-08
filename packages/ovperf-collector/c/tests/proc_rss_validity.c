/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Missing or malformed /proc/<pid>/statm data must not become a fabricated
 * zero in the public RSS series. The linker wrappers keep this deterministic
 * while exercising the real held-file reader and sampler thread.
 */
#define _GNU_SOURCE
#include <ovperf_collector/ovperf_collector_config.h>

#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)

typedef enum
{
    RSS_OPEN_FAILED,
    RSS_READ_FAILED,
    RSS_MALFORMED,
    RSS_MALFORMED_SUFFIX,
    RSS_NEGATIVE,
    RSS_TOKEN_OVERFLOW,
    RSS_BYTE_OVERFLOW,
    RSS_ZERO,
    RSS_POSITIVE,
    RSS_RECOVERY
} rss_mode;

static rss_mode mode;
static int statm_fd = -1;
static atomic_int statm_opens;
static atomic_int statm_reads;

int __real_open(const char* path, int flags, ...);
ssize_t __real_read(int fd, void* buf, size_t count);
ssize_t __real___read_chk(int fd, void* buf, size_t count, size_t buffer_size);

int __wrap_open(const char* path, int flags, ...)
{
    va_list args;
    va_start(args, flags);
    if (!strstr(path, "/statm"))
    {
        int fd;
        if (flags & O_CREAT)
        {
            const mode_t create_mode = (mode_t)va_arg(args, int);
            fd = __real_open(path, flags, create_mode);
        }
        else
        {
            fd = __real_open(path, flags);
        }
        va_end(args);
        return fd;
    }
    va_end(args);
    atomic_fetch_add(&statm_opens, 1);

    if (mode == RSS_OPEN_FAILED)
    {
        errno = ENOENT;
        return -1;
    }

    char generated[128];
    const char* fixture = "100 7\n";
    if (mode == RSS_MALFORMED) fixture = "100 resident\n";
    else if (mode == RSS_MALFORMED_SUFFIX) fixture = "100 7pages\n";
    else if (mode == RSS_NEGATIVE) fixture = "100 -1\n";
    else if (mode == RSS_TOKEN_OVERFLOW) fixture = "100 18446744073709551616\n";
    else if (mode == RSS_BYTE_OVERFLOW)
    {
        const uint64_t pages = UINT64_MAX / (uint64_t)sysconf(_SC_PAGESIZE) + 1;
        snprintf(generated, sizeof generated, "100 %llu\n", (unsigned long long)pages);
        fixture = generated;
    }
    else if (mode == RSS_ZERO) fixture = "100 0\n";
    statm_fd = memfd_create("statm-fixture", MFD_CLOEXEC);
    if (statm_fd < 0) return -1;
    const size_t size = strlen(fixture);
    if (write(statm_fd, fixture, size) != (ssize_t)size || lseek(statm_fd, 0, SEEK_SET) < 0)
    {
        close(statm_fd);
        statm_fd = -1;
        return -1;
    }
    return statm_fd;
}

static bool inject_statm_read(int fd, void* buf, size_t count, ssize_t* result)
{
    if (fd != statm_fd) return false;

    const int read_number = atomic_fetch_add(&statm_reads, 1) + 1;
    if (mode == RSS_READ_FAILED || (mode == RSS_RECOVERY && read_number == 2))
    {
        errno = EIO;
        *result = -1;
        return true;
    }
    if (mode != RSS_RECOVERY) return false;

    const char* fixture = read_number == 1 ? "100 7\n" : "100 9\n";
    const size_t size = strlen(fixture);
    if (size > count)
    {
        errno = ERANGE;
        *result = -1;
        return true;
    }
    memcpy(buf, fixture, size);
    *result = (ssize_t)size;
    return true;
}

ssize_t __wrap_read(int fd, void* buf, size_t count)
{
    ssize_t result;
    if (inject_statm_read(fd, buf, count, &result)) return result;
    return __real_read(fd, buf, count);
}

ssize_t __wrap___read_chk(int fd, void* buf, size_t count, size_t buffer_size)
{
    ssize_t result;
    if (inject_statm_read(fd, buf, count, &result)) return result;
    return __real___read_chk(fd, buf, count, buffer_size);
}

static const char* series_entry(const char* json, const char* name)
{
    const char* series = strstr(json, "\"series\":[");
    char key[128];
    snprintf(key, sizeof key, "\"name\":\"%s\"", name);
    return series ? strstr(series, key) : NULL;
}

static char* snapshot_json(void)
{
    size_t cap = ovpc_run_json(NULL, 0, 0);
    if (!cap) return NULL;
    for (int attempt = 0; attempt < 8; ++attempt)
    {
        const size_t slack = cap / 8 > 4096 ? cap / 8 : 4096;
        cap += slack;
        char* json = malloc(cap);
        if (!json) return NULL;
        const size_t needed = ovpc_run_json(json, cap, 0);
        if (needed < cap) return json;
        free(json);
        if (needed > cap) cap = needed;
    }
    return NULL;
}

static double first_value(const char* entry)
{
    const char* values = entry ? strstr(entry, "\"v\":[") : NULL;
    return values ? strtod(values + 5, NULL) : -1.0;
}

static int recovery_values_are_valid(const char* entry, double page_size)
{
    const char* value = entry ? strstr(entry, "\"v\":[") : NULL;
    if (!value) return 0;
    value += 5;
    int index = 0;
    while (*value != ']')
    {
        char* end = NULL;
        const double parsed = strtod(value, &end);
        if (end == value || parsed == 0.0) return 0;
        if (index == 0 && parsed != 7.0 * page_size) return 0;
        if (index == 1 && parsed != 9.0 * page_size) return 0;
        ++index;
        value = *end == ',' ? end + 1 : end;
    }
    return index >= 2;
}

int main(int argc, char** argv)
{
    CHECK(argc == 2);
    if (!strcmp(argv[1], "open_failed")) mode = RSS_OPEN_FAILED;
    else if (!strcmp(argv[1], "read_failed")) mode = RSS_READ_FAILED;
    else if (!strcmp(argv[1], "malformed")) mode = RSS_MALFORMED;
    else if (!strcmp(argv[1], "malformed_suffix")) mode = RSS_MALFORMED_SUFFIX;
    else if (!strcmp(argv[1], "negative")) mode = RSS_NEGATIVE;
    else if (!strcmp(argv[1], "token_overflow")) mode = RSS_TOKEN_OVERFLOW;
    else if (!strcmp(argv[1], "byte_overflow")) mode = RSS_BYTE_OVERFLOW;
    else if (!strcmp(argv[1], "zero")) mode = RSS_ZERO;
    else if (!strcmp(argv[1], "positive")) mode = RSS_POSITIVE;
    else if (!strcmp(argv[1], "recovery")) mode = RSS_RECOVERY;
    else CHECK(0);

    const ovpc_config_entry_t entries[] = {
        ovpc_config_entry_sample_hz(100),
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_metric((ovpc_string_t){"*", 1}, false),
        ovpc_config_entry_metric((ovpc_string_t){"process.memory.rss_bytes", 24}, true),
        /* A public completion marker when statm could not be opened. */
        ovpc_config_entry_metric((ovpc_string_t){"cpu.process.user_s", 18}, true),
    };
    const ovpc_config_t config = {entries, sizeof entries / sizeof entries[0]};
    CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
    CHECK(atomic_load(&statm_opens) > 0);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    const struct timespec pause = {.tv_nsec = 1000000};
    if (mode == RSS_RECOVERY)
    {
        int recovery_observed = 0;
        for (int attempts = 0; !recovery_observed && attempts < 2000; ++attempts)
        {
            char* snapshot = snapshot_json();
            CHECK(snapshot);
            recovery_observed = recovery_values_are_valid(
                series_entry(snapshot, "process.memory.rss_bytes"),
                (double)sysconf(_SC_PAGESIZE));
            free(snapshot);
            if (recovery_observed) break;
            nanosleep(&pause, NULL);
        }
        CHECK(recovery_observed);
    }
    else if (mode != RSS_OPEN_FAILED)
    {
        /* The sampler is single-threaded. Entering read two proves read one
         * and its tick_cpu recording decision completed. */
        for (int attempts = 0; atomic_load(&statm_reads) < 2 && attempts < 2000; ++attempts)
            nanosleep(&pause, NULL);
        CHECK(atomic_load(&statm_reads) >= 2);
    }
    else
    {
        int tick_observed = 0;
        for (int attempts = 0; !tick_observed && attempts < 2000; ++attempts)
        {
            char* snapshot = snapshot_json();
            CHECK(snapshot);
            tick_observed = series_entry(snapshot, "cpu.process.user_s") != NULL;
            free(snapshot);
            if (tick_observed) break;
            nanosleep(&pause, NULL);
        }
        CHECK(tick_observed);
    }

    char* json = snapshot_json();
    CHECK(json);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);

    const char* entry = series_entry(json, "process.memory.rss_bytes");
    if (mode == RSS_OPEN_FAILED || mode == RSS_READ_FAILED || mode == RSS_MALFORMED ||
        mode == RSS_MALFORMED_SUFFIX || mode == RSS_NEGATIVE || mode == RSS_TOKEN_OVERFLOW ||
        mode == RSS_BYTE_OVERFLOW)
        CHECK(!entry);
    else if (mode == RSS_ZERO)
        CHECK(entry && first_value(entry) == 0.0);
    else if (mode == RSS_RECOVERY)
        CHECK(recovery_values_are_valid(entry, (double)sysconf(_SC_PAGESIZE)));
    else
        CHECK(entry && first_value(entry) == 7.0 * (double)sysconf(_SC_PAGESIZE));

    free(json);
    return 0;
}
