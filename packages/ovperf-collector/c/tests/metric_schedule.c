/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
/* Deterministic clock inputs exercise the shared scheduler on every OS. */
#include "../src/ovpc_internal.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)

static int schedule_contract(void)
{
    ovpc_metric_selection selected, due;
    ovpc_metrics_defaults(&selected, false);
    /* Every logical metric accepts a rate without changing its enablement. */
    for (int i = 0; i < OVPC_BUILTIN_COUNT; ++i)
    {
        const char* name = ovpc_builtin_metrics[i].name;
        ovpc_metric_rule_t rule = {{name, strlen(name)}, OVPC_METRIC_RULE_HZ, true, 3.5};
        CHECK(ovpc_metrics_apply_rule(&selected, &rule));
        CHECK(selected.enabled[i] == ovpc_builtin_metrics[i].default_enabled);
        CHECK(selected.hz[i] == 3.5);
    }
    CHECK(ovpc_metrics_apply(&selected, (ovpc_string_t){"*", 1}, false));
    ovpc_metric_rule_t rule = {{"gpu.*", 5}, OVPC_METRIC_RULE_HZ, true, 7};
    CHECK(ovpc_metrics_apply_rule(&selected, &rule));
    CHECK(!selected.enabled[OVPC_M_GPU_HW_THERMAL] && selected.hz[OVPC_M_GPU_HW_THERMAL] == 7);
    selected.enabled[OVPC_M_GPU_UTIL] = true;
    selected.hz[OVPC_M_GPU_UTIL] = 10;
    selected.enabled[OVPC_M_GPU_CLOCK] = true;
    selected.hz[OVPC_M_GPU_CLOCK] = 3;
    ovpc_metric_schedule schedule;
    ovpc_schedule_init(&schedule, &selected, 10.0);
    ovpc_schedule_due(&schedule, 10.0, &due);
    CHECK(due.enabled[OVPC_M_GPU_UTIL] && due.enabled[OVPC_M_GPU_CLOCK]);
    CHECK(!due.enabled[OVPC_M_GPU_HW_THERMAL]);
    CHECK(fabs(ovpc_schedule_advance(&schedule, 10.001, &due) - 10.1) < 1e-10);
    ovpc_schedule_due(&schedule, 10.101, &due);
    CHECK(due.enabled[OVPC_M_GPU_UTIL] && !due.enabled[OVPC_M_GPU_CLOCK]);
    /* A stall skips elapsed periods of each attempted metric. */
    ovpc_schedule_due(&schedule, 10.5, &due);
    CHECK(ovpc_schedule_advance(&schedule, 10.85, &due) > 10.85);
    CHECK(ovpc_schedule_due(&schedule, 10.85, &due) == 0);
    CHECK(schedule.next[OVPC_M_GPU_UTIL] <= 10.95);
    CHECK(schedule.next[OVPC_M_GPU_CLOCK] <= 10.85 + 1.0 / 3.0);
    /* A metric becoming due during another source's read was not attempted. */
    selected.hz[OVPC_M_GPU_CLOCK] = 9.95;
    ovpc_schedule_init(&schedule, &selected, 0);
    ovpc_schedule_due(&schedule, 0, &due);
    ovpc_schedule_advance(&schedule, 0.001, &due);
    ovpc_schedule_due(&schedule, 0.1, &due);
    CHECK(due.enabled[OVPC_M_GPU_UTIL] && !due.enabled[OVPC_M_GPU_CLOCK]);
    CHECK(ovpc_schedule_advance(&schedule, 0.102, &due) <= 0.102);
    selected.hz[OVPC_M_GPU_UTIL] = DBL_MIN;
    selected.enabled[OVPC_M_GPU_CLOCK] = false;
    ovpc_schedule_init(&schedule, &selected, 0.0);
    ovpc_schedule_due(&schedule, 0.0, &due);
    CHECK(due.enabled[OVPC_M_GPU_UTIL]);
    CHECK(ovpc_schedule_advance(&schedule, 0.1, &due) > 1e100);
    return 0;
}

static int shared_source_after_late_wakeup(void)
{
    ovpc_metric_selection selected = {0}, due;
    const int fast = OVPC_M_RSS_ANON, slow = OVPC_M_RSS_FILE;
    selected.enabled[fast] = selected.enabled[slow] = true;
    selected.hz[fast] = 20;
    selected.hz[slow] = 5;
    CHECK(ovpc_builtin_metrics[fast].sources == ovpc_builtin_metrics[slow].sources);
    ovpc_metric_schedule schedule;
    ovpc_schedule_init(&schedule, &selected, 0);
    ovpc_schedule_due(&schedule, 0, &due);
    CHECK(due.enabled[fast] && due.enabled[slow]);
    ovpc_schedule_advance(&schedule, 0.001, &due);
    CHECK(ovpc_schedule_due(&schedule, 0.05, &due) == ovpc_builtin_metrics[fast].sources);
    CHECK(due.enabled[fast] && !due.enabled[slow]);
    ovpc_schedule_advance(&schedule, 0.051, &due);
    /* A delayed wake samples once, skips elapsed periods and keeps each
     * metric's original phase. 0.28 -> 0.40 is a valid 5 Hz schedule even
     * though these two actual samples are only 0.12 seconds apart. */
    ovpc_schedule_due(&schedule, 0.28, &due);
    CHECK(due.enabled[fast] && due.enabled[slow]);
    CHECK(fabs(ovpc_schedule_advance(&schedule, 0.281, &due) - 0.30) < 1e-12);
    CHECK(fabs(schedule.next[slow] - 0.40) < 1e-12);
    ovpc_schedule_due(&schedule, 0.301, &due);
    CHECK(due.enabled[fast] && !due.enabled[slow]);
    ovpc_schedule_advance(&schedule, 0.302, &due);
    ovpc_schedule_due(&schedule, 0.351, &due);
    CHECK(due.enabled[fast] && !due.enabled[slow]);
    ovpc_schedule_advance(&schedule, 0.352, &due);
    ovpc_schedule_due(&schedule, 0.401, &due);
    CHECK(due.enabled[fast] && due.enabled[slow]);
    CHECK(!due.enabled[OVPC_M_GPU_UTIL]);
    return 0;
}

int main(void)
{
    CHECK(schedule_contract() == 0);
    CHECK(shared_source_after_late_wakeup() == 0);
    return 0;
}
