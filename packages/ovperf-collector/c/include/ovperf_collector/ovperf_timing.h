/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#ifndef OVPC_OVPERF_TIMING_H
#define OVPC_OVPERF_TIMING_H

#include <ovperf_collector/ovperf_collector.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Standalone, caller-owned utilities. Zero-initialize these structs before
 * first use. No collector initialization, sampling, allocation, registration,
 * NVTX, or hardware reads are performed. One thread owns each object; sharing
 * an object between threads requires caller synchronization. Fields describe
 * snapshots but must only be mutated through these functions.
 */
typedef struct ovpc_timer
{
    uint64_t started_ns;
    uint64_t elapsed_ns;
    uint32_t state; /* 0 idle, 1 running, 2 stopped. */
    uint32_t reserved;
} ovpc_timer_t;

typedef struct ovpc_statistics
{
    uint64_t count;
    double sum;
    double min;
    double max;
    double last;
} ovpc_statistics_t;

typedef struct ovpc_frame_rate
{
    uint64_t frames;
    double total_seconds;
    double last_tick_seconds;
    uint32_t has_tick;
    uint32_t reserved;
} ovpc_frame_rate_t;

/* CLOCK_MONOTONIC seconds, independent of collector init. NAN on failure.
 * macOS uses CLOCK_UPTIME_RAW: like Linux CLOCK_MONOTONIC and Python's
 * time.monotonic() it excludes sleep, which Darwin's CLOCK_MONOTONIC does not. */
OVPC_API double ovpc_monotonic_seconds(void);

/* Start returns 1, or a negative ovpc_status without changing the timer.
 * Starting an already-running timer is invalid. A stopped timer can restart.
 * Stop returns elapsed seconds, or NAN for idle/invalid/failed-clock state.
 * Stop is idempotent. A measured zero is valid. Failed or backward clocks
 * leave the timer running. Elapsed reads a checkpoint while running and the
 * frozen result after stop. GPU synchronization is the caller's responsibility.
 */
OVPC_API int ovpc_timer_start(ovpc_timer_t* timer);
OVPC_API double ovpc_timer_stop(ovpc_timer_t* timer);
OVPC_API double ovpc_timer_elapsed_seconds(const ovpc_timer_t* timer);

/* Arithmetic sample statistics, not the collector's time-weighted gauge mean.
 * Add accepts every finite value, including zero and negatives, and returns 1.
 * Invalid input, count overflow, or sum overflow returns a negative status
 * without mutation. count == 0 makes min/max/last unavailable, irrespective of
 * their stored bits; mean explicitly returns NAN for an empty accumulator.
 */
OVPC_API void ovpc_statistics_reset(ovpc_statistics_t* stats);
OVPC_API int ovpc_statistics_add(ovpc_statistics_t* stats, double value);
OVPC_API double ovpc_statistics_mean(const ovpc_statistics_t* stats);

/* Cumulative frames / sum(elapsed_seconds), with fixed memory and O(1) calls.
 * Durations must be finite and nonnegative; frames must be positive. A zero
 * duration is a valid observation. FPS is NAN for an empty/zero-duration
 * accumulator, or if the quotient cannot be represented as a finite double.
 *
 * Tick-at consumes timestamps of the clock ovpc_monotonic_seconds() reads. The
 * first valid tick establishes
 * an anchor and returns 0, without counting frames. Later valid ticks return 1.
 * Invalid input, backward timestamps, or aggregate overflow returns a negative
 * status without changing the anchor or aggregate. Equal timestamps are valid.
 * Add does not alter the tick anchor; do not count a frame through both APIs.
 *
 * To obtain a finite HUD window, copy the struct and reset with keep_tick=1.
 * This preserves the boundary for the next completed frame, rather than losing
 * an interval to priming. keep_tick=0 also discards the anchor. These are whole
 * frame windows, not a sliding window or an exponentially weighted average.
 */
OVPC_API void ovpc_frame_rate_reset(ovpc_frame_rate_t* rate, int keep_tick);
OVPC_API int ovpc_frame_rate_add(ovpc_frame_rate_t* rate, double elapsed_seconds, uint64_t frames);
OVPC_API int ovpc_frame_rate_tick(ovpc_frame_rate_t* rate, uint64_t frames);
OVPC_API int ovpc_frame_rate_tick_at(ovpc_frame_rate_t* rate, double monotonic_seconds, uint64_t frames);
OVPC_API double ovpc_frame_rate_fps(const ovpc_frame_rate_t* rate);

#ifdef __cplusplus
}
#endif

#endif /* OVPC_OVPERF_TIMING_H */
