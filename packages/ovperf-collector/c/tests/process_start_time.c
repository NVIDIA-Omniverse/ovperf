/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * /proc/stat can exceed 16 KiB on many-core hosts. Preserve the clock anchor
 * even when btime follows that prefix. No host /proc files are modified.
 */
#define _GNU_SOURCE
#include "ovpc_internal.h"
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static char fixture[65536];
static size_t fixture_size;
int __real_open(const char* path, int flags, ...);
FILE* __real_fopen(const char* path, const char* mode);

int __wrap_open(const char* path, int flags, ...)
{
    if (strcmp(path, "/proc/stat") == 0)
    {
        int fd = memfd_create("proc-stat-fixture", MFD_CLOEXEC);
        if (fd < 0) return fd;
        if (write(fd, fixture, fixture_size) != (ssize_t)fixture_size || lseek(fd, 0, SEEK_SET) < 0)
        {
            close(fd);
            return -1;
        }
        return fd;
    }
    if (flags & O_CREAT)
    {
        va_list args;
        va_start(args, flags);
        mode_t mode = (mode_t)va_arg(args, int);
        va_end(args);
        return __real_open(path, flags, mode);
    }
    return __real_open(path, flags);
}

FILE* __wrap_fopen(const char* path, const char* mode)
{
    if (strcmp(path, "/proc/stat") == 0)
        return fmemopen(fixture, fixture_size, mode);
    return __real_fopen(path, mode);
}

int main(void)
{
    for (int cpu = 0; cpu < 1024; ++cpu)
        fixture_size += (size_t)snprintf(fixture + fixture_size, sizeof fixture - fixture_size,
            "cpu%d 100 200 300 400 500 600 700 800 900 0\n", cpu);
    fixture_size += (size_t)snprintf(fixture + fixture_size, sizeof fixture - fixture_size,
        "btime 1700000000\nprocesses 1234\n");
    double epoch = 0.0, since_boot = 0.0;
    if (fixture_size <= 16384 || !ovpc_proc_start_time(&epoch, &since_boot)
        || since_boot <= 0.0 || fabs(epoch - since_boot - 1700000000.0) > 0.001)
    {
        fprintf(stderr, "missing/wrong process clock anchor after %zu bytes\n", fixture_size);
        return 1;
    }
    fixture_size = (size_t)snprintf(fixture, sizeof fixture, "cpu 0 0 0 0\n");
    if (ovpc_proc_start_time(&epoch, &since_boot)) return 1;
    return 0;
}
