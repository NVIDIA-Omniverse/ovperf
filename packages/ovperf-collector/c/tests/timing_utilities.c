/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Link the static core with -Wl,--wrap=clock_gettime. No collector init,
 * sleeps, hardware observations, or wall-clock performance assertions.
 */
#define _POSIX_C_SOURCE 200809L
#include <ovperf_collector/ovperf_timing.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, #condition); return 1; \
} } while (0)

static uint64_t clock_ns;
static int clock_failed;
static int clock_calls;

int __wrap_clock_gettime(clockid_t clock_id, struct timespec* out)
{
    ++clock_calls;
    if (clock_id != CLOCK_MONOTONIC || clock_failed) return -1;
    out->tv_sec = (time_t)(clock_ns / UINT64_C(1000000000));
    out->tv_nsec = (long)(clock_ns % UINT64_C(1000000000));
    return 0;
}

int main(void)
{
    CHECK(!ovpc_is_running());
    ovpc_timer_t timer = {0};
    CHECK(isnan(ovpc_timer_elapsed_seconds(&timer)));
    CHECK(isnan(ovpc_timer_stop(&timer)));
    CHECK(clock_calls == 0);
    CHECK(ovpc_timer_start(&timer) > 0);
    CHECK(ovpc_timer_start(&timer) < 0);
    clock_ns = UINT64_C(10000000);
    CHECK(fabs(ovpc_timer_elapsed_seconds(&timer) - 0.01) < 1e-12);
    clock_ns = UINT64_C(40000000);
    CHECK(fabs(ovpc_timer_stop(&timer) - 0.04) < 1e-12);
    int stopped_calls = clock_calls;
    clock_ns = UINT64_C(140000000);
    CHECK(fabs(ovpc_timer_stop(&timer) - 0.04) < 1e-12);
    CHECK(clock_calls == stopped_calls);
    CHECK(ovpc_timer_start(&timer) > 0);
    clock_failed = 1;
    CHECK(isnan(ovpc_timer_stop(&timer)));
    clock_failed = 0;
    clock_ns--;
    CHECK(isnan(ovpc_timer_stop(&timer)));
    clock_ns++;
    CHECK(ovpc_timer_stop(&timer) == 0.0);
    clock_failed = 1;
    ovpc_timer_t previous_timer = timer;
    CHECK(ovpc_timer_start(&timer) < 0);
    CHECK(memcmp(&timer, &previous_timer, sizeof timer) == 0);
    CHECK(isnan(ovpc_monotonic_seconds()));
    clock_failed = 0;
    CHECK(fabs(ovpc_monotonic_seconds() - 0.14) < 1e-12);

    ovpc_statistics_t stats = {0};
    CHECK(isnan(ovpc_statistics_mean(&stats)));
    CHECK(ovpc_statistics_add(&stats, -4) > 0);
    CHECK(ovpc_statistics_add(&stats, 0) > 0);
    CHECK(ovpc_statistics_add(&stats, 8) > 0);
    CHECK(stats.count == 3 && stats.sum == 4 && stats.min == -4 && stats.max == 8 && stats.last == 8);
    CHECK(fabs(ovpc_statistics_mean(&stats) - 4.0 / 3) < 1e-12);
    ovpc_statistics_t previous_stats = stats;
    CHECK(ovpc_statistics_add(&stats, NAN) < 0);
    CHECK(ovpc_statistics_add(&stats, INFINITY) < 0);
    CHECK(memcmp(&stats, &previous_stats, sizeof stats) == 0);
    ovpc_statistics_reset(&stats);
    CHECK(stats.count == 0 && stats.sum == 0 && isnan(ovpc_statistics_mean(&stats)));
    CHECK(ovpc_statistics_add(&stats, DBL_MAX) > 0);
    previous_stats = stats;
    CHECK(ovpc_statistics_add(&stats, DBL_MAX) < 0);
    CHECK(memcmp(&stats, &previous_stats, sizeof stats) == 0);
    stats.count = UINT64_MAX;
    CHECK(ovpc_statistics_add(&stats, 0) < 0);

    ovpc_frame_rate_t rate = {0};
    CHECK(isnan(ovpc_frame_rate_fps(&rate)));
    CHECK(ovpc_frame_rate_tick_at(&rate, 0, 8) == 0);
    CHECK(rate.frames == 0);
    CHECK(ovpc_frame_rate_tick_at(&rate, 0.01, 1) > 0);
    CHECK(ovpc_frame_rate_tick_at(&rate, 0.04, 1) > 0);
    CHECK(rate.frames == 2 && fabs(ovpc_frame_rate_fps(&rate) - 50) < 1e-9);
    ovpc_frame_rate_t previous_rate = rate;
    CHECK(ovpc_frame_rate_tick_at(&rate, NAN, 1) < 0);
    CHECK(ovpc_frame_rate_tick_at(&rate, 0.03, 1) < 0);
    CHECK(ovpc_frame_rate_tick_at(&rate, 1, 0) < 0);
    CHECK(memcmp(&rate, &previous_rate, sizeof rate) == 0);
    ovpc_frame_rate_reset(&rate, 1);
    CHECK(rate.frames == 0 && rate.has_tick && isnan(ovpc_frame_rate_fps(&rate)));
    CHECK(ovpc_frame_rate_tick_at(&rate, 0.06, 1) > 0);
    CHECK(fabs(ovpc_frame_rate_fps(&rate) - 50) < 1e-9);
    ovpc_frame_rate_reset(&rate, 0);
    CHECK(ovpc_frame_rate_add(&rate, 0, 1) > 0);
    CHECK(rate.frames == 1 && isnan(ovpc_frame_rate_fps(&rate)));
    CHECK(ovpc_frame_rate_add(&rate, 0.04, 1) > 0);
    CHECK(fabs(ovpc_frame_rate_fps(&rate) - 50) < 1e-9);
    ovpc_frame_rate_reset(&rate, 0);
    CHECK(ovpc_frame_rate_tick_at(&rate, 0, 1) == 0);
    CHECK(ovpc_frame_rate_add(&rate, 1, UINT64_MAX) > 0);
    previous_rate = rate;
    CHECK(ovpc_frame_rate_tick_at(&rate, 1, 1) < 0);
    CHECK(memcmp(&rate, &previous_rate, sizeof rate) == 0);
    ovpc_frame_rate_reset(&rate, 1);
    CHECK(ovpc_frame_rate_tick_at(&rate, 2, 1) > 0 && rate.total_seconds == 2);
    ovpc_frame_rate_reset(&rate, 0);
    CHECK(ovpc_frame_rate_tick(&rate, 1) == 0);
    CHECK(ovpc_frame_rate_tick(&rate, 1) > 0 && rate.frames == 1);
    CHECK(isnan(ovpc_frame_rate_fps(&rate)));
    ovpc_frame_rate_reset(&rate, 0);
    CHECK(ovpc_frame_rate_add(&rate, DBL_MIN * DBL_EPSILON, 1) > 0);
    CHECK(isnan(ovpc_frame_rate_fps(&rate)));
    CHECK(!ovpc_is_running());
    return 0;
}
