/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include <ovperf_collector/ovperf_collector.h>
#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

ovpc_result_t ovpc_read_system_cpu(uint64_t* total, uint64_t* idle)
{
    if (!total || !idle)
        return (ovpc_result_t){ OVPC_API_ERROR_INVALID_ARGUMENT };
    FILE* stream = fopen("/proc/stat", "re");
    if (!stream)
        return (ovpc_result_t){ OVPC_API_ERROR_IO };
    char line[1024];
    const int read_ok = fgets(line, sizeof line, stream) != NULL;
    const int close_ok = fclose(stream) == 0;
    if (!read_ok || !close_ok || strncmp(line, "cpu ", 4) || !strchr(line, '\n'))
        return (ovpc_result_t){ OVPC_API_ERROR_IO };
    uint64_t sum = 0;
    uint64_t idle_sum = 0;
    unsigned count = 0;
    const char* p = line + 4;
    while (*p)
    {
        while (isspace((unsigned char)*p)) ++p;
        if (!*p) break;
        if (!isdigit((unsigned char)*p))
            return (ovpc_result_t){ OVPC_API_ERROR_IO };
        errno = 0;
        char* end;
        const unsigned long long value = strtoull(p, &end, 10);
        if (errno == ERANGE || (*end && !isspace((unsigned char)*end)) ||
            (count < 8 && value > UINT64_MAX - sum))
            return (ovpc_result_t){ OVPC_API_ERROR_IO };
        /* guest and guest_nice are already part of user/nice. Continue
         * validating later fields, but do not add them a second time. */
        if (count < 8) sum += value;
        if (count == 3 || count == 4) idle_sum += value;
        ++count;
        p = end;
    }
    if (count < 5)
        return (ovpc_result_t){ OVPC_API_ERROR_IO };
    *total = sum;
    *idle = idle_sum;
    return (ovpc_result_t){ OVPC_API_SUCCESS };
}
