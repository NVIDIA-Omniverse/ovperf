/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#define _GNU_SOURCE
#include <ovperf_collector/ovperf_collector.h>
#include <stdio.h>
#include <string.h>

static const char* source;
FILE* __real_fopen(const char*, const char*);
FILE* __wrap_fopen(const char* path, const char* mode)
{
    if (strcmp(path, "/proc/stat")) return __real_fopen(path, mode);
    return source ? fmemopen((void*)source, strlen(source), "r") : NULL;
}
#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, #condition); return 1; \
} } while (0)
int main(void)
{
    uint64_t total = 123, idle = 456;
    CHECK(ovpc_read_system_cpu(NULL, &idle).status == OVPC_API_ERROR_INVALID_ARGUMENT);
    const char* invalid[] = {NULL, "", "cpu 1 2 3 4\n", "cpu0 1 2 3 4 5\n",
        "cpu 1 2 -3 4 5\n", "cpu 1 2 3x 4 5\n", "cpu 1 2 3 4 5",
        "cpu 18446744073709551616 0 0 0 0\n", "cpu 18446744073709551615 1 0 0 0\n"};
    for (unsigned i = 0; i < sizeof invalid / sizeof *invalid; ++i)
    {
        source = invalid[i];
        CHECK(ovpc_read_system_cpu(&total, &idle).status == OVPC_API_ERROR_IO);
        CHECK(total == 123 && idle == 456);
    }
    source = "cpu 10 20 30 40 50 60 70 80 90 100\n";
    CHECK(ovpc_read_system_cpu(&total, &idle).status == OVPC_API_SUCCESS);
    CHECK(total == 360 && idle == 90);
    /* guest and guest_nice are already included in user and nice. */
    source = "cpu 50 0 0 50 0 0 0 0 50 0\n";
    CHECK(ovpc_read_system_cpu(&total, &idle).status == OVPC_API_SUCCESS);
    CHECK(total == 100 && idle == 50);
    source = "cpu 0 50 0 50 0 0 0 0 0 50\n";
    CHECK(ovpc_read_system_cpu(&total, &idle).status == OVPC_API_SUCCESS);
    CHECK(total == 100 && idle == 50);
    source = "cpu 0 50 0 50 0\n";
    CHECK(ovpc_read_system_cpu(&total, &idle).status == OVPC_API_SUCCESS);
    CHECK(total == 100 && idle == 50);
    source = "cpu 18446744073709551615 0 0 0 0 0 0 0 18446744073709551615 0\n";
    CHECK(ovpc_read_system_cpu(&total, &idle).status == OVPC_API_SUCCESS);
    CHECK(total == UINT64_MAX && idle == 0);
    source = "cpu 0 0 0 0 0\n";
    CHECK(ovpc_read_system_cpu(&total, &idle).status == OVPC_API_SUCCESS);
    CHECK(total == 0 && idle == 0);
    CHECK(!ovpc_is_initialized());
    return 0;
}
