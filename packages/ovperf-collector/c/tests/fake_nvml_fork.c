/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Model NVML spawning a helper while a caller owns collector lifecycle locks.
 */
#include "fake_nvml_api.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static unsigned int forks;

unsigned int fixture_fork_count(void) { return forks; }

static nvmlReturn_t spawn_helper(const char* operation)
{
    const char* mode = getenv("OVPC_FAKE_FORK_AT");
    if (!mode || (strcmp(mode, operation) && strcmp(mode, "both"))) return NVML_SUCCESS;
    const pid_t child = fork();
    if (child < 0) return NVML_ERROR_UNKNOWN;
    if (!child)
    {
        execl("/bin/true", "true", (char*)NULL);
        _exit(127);
    }
    int status = 0;
    pid_t waited;
    do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
    if (waited != child || !WIFEXITED(status) || WEXITSTATUS(status)) return NVML_ERROR_UNKNOWN;
    ++forks;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlInit_v2(void) { return spawn_helper("init"); }
nvmlReturn_t nvmlShutdown(void) { return spawn_helper("shutdown"); }
nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int* count) { *count = 0; return NVML_SUCCESS; }
nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int index, nvmlDevice_t* handle)
{
    (void)index;
    (void)handle;
    return NVML_ERROR_NOT_FOUND;
}
