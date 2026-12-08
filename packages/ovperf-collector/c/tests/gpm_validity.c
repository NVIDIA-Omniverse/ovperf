/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Assert exported samples, including the raw memory alias, when individual
 * GPM metrics fail. NVML duty remains independently unsupported in this fixture.
 */
#include <ovperf_collector/ovperf_collector_config.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int check_series(const char* summary, const char* suffix, bool present, double expected)
{
    char key[160];
    snprintf(key, sizeof key, "\"gpu.0.%s\"", suffix);
    const char* entry = strstr(summary, key);
    if ((entry != NULL) != present)
    {
        fprintf(stderr, "%s: expected %s\n", key, present ? "samples" : "absence");
        return 1;
    }
    if (entry)
    {
        const char* mean = strstr(entry, "\"mean\":");
        const char* end = strchr(entry, '}');
        if (!mean || !end || mean > end || fabs(strtod(mean + 7, NULL) - expected) > 1e-9)
        {
            fprintf(stderr, "%s: incorrect mean, expected %.2f\n", key, expected);
            return 1;
        }
    }
    return 0;
}

int main(void)
{
    const int failed = atoi(getenv("OVPC_FAKE_GPM_FAILED_METRIC"));
    const ovpc_config_entry_t entries[] = {
        ovpc_config_entry_sample_hz(50),
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPM, failed >= 0),
        ovpc_config_entry_metric((ovpc_string_t){"gpu.sm_occupancy_ratio", sizeof("gpu.sm_occupancy_ratio") - 1}, true),
        ovpc_config_entry_metric((ovpc_string_t){"gpu.graphics_util_ratio", sizeof("gpu.graphics_util_ratio") - 1}, true),
        ovpc_config_entry_metric((ovpc_string_t){"gpu.dram_bw_util_ratio", sizeof("gpu.dram_bw_util_ratio") - 1}, true),
        ovpc_config_entry_metric((ovpc_string_t){"gpu.nvml_utilization_ratio", sizeof("gpu.nvml_utilization_ratio") - 1}, true),
    };
    const ovpc_config_t cfg = {entries, sizeof entries / sizeof entries[0]};
    if (ovpc_initialize(&cfg).status != OVPC_API_SUCCESS) return 1;
    if (ovpc_start_collection().status != OVPC_API_SUCCESS) { ovpc_shutdown(); return 1; }
    const struct timespec duration = {.tv_sec = 0, .tv_nsec = 400000000};
    nanosleep(&duration, NULL);
    const size_t length = ovpc_summary_json(NULL, 0, 0);
    char* summary = malloc(length + 1);
    if (!summary) { ovpc_shutdown(); return 1; }
    ovpc_summary_json(summary, length + 1, 0);
    ovpc_shutdown();
    int failures = 0;
    failures += check_series(summary, "utilization_ratio", failed != 2, failed < 0 ? 0.4 : 0.2);
    failures += check_series(summary, "sm_occupancy_ratio", failed >= 0 && failed != 3, 0.3);
    failures += check_series(summary, "graphics_util_ratio", failed >= 0 && failed != 1, 0.4);
    failures += check_series(summary, "dram_bw_util_ratio", failed >= 0 && failed != 10, 0.25);
    failures += check_series(summary, "memory_utilization_ratio", failed != 10, 0.25);
    failures += check_series(summary, "nvml_utilization_ratio", failed < 0, 0.4);
    failures += check_series(summary, "memory.used_bytes", true, 1000);
    free(summary);
    return failures != 0;
}
