/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200809L
#include <ovperf_collector/ovperf_timing.h>

#include <math.h>
#include <string.h>
#include "ovpc_platform.h"

#define OVPC_NS_PER_SECOND UINT64_C(1000000000)

static int monotonic_time(struct timespec* value)
{
    if (clock_gettime(CLOCK_MONOTONIC, value) != 0 || value->tv_sec < 0 ||
        value->tv_nsec < 0 || value->tv_nsec >= (long)OVPC_NS_PER_SECOND)
    {
        return 0;
    }
    return (uint64_t)value->tv_sec <=
        (UINT64_MAX - (uint64_t)value->tv_nsec) / OVPC_NS_PER_SECOND;
}

static int monotonic_ns(uint64_t* out)
{
    struct timespec value;
    if (!monotonic_time(&value)) return 0;
    const uint64_t seconds = (uint64_t)value.tv_sec;
    const uint64_t nanos = (uint64_t)value.tv_nsec;
    *out = seconds * OVPC_NS_PER_SECOND + nanos;
    return 1;
}

double ovpc_monotonic_seconds(void)
{
    struct timespec now;
    if (!monotonic_time(&now)) return NAN;
    /* Match ovpc_now so shared scope clocks use the same rounding. */
    return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

int ovpc_timer_start(ovpc_timer_t* timer)
{
    if (!timer || timer->state == 1 || timer->state > 2)
    {
        return OVPC_ERR_INVALID;
    }
    uint64_t now;
    if (!monotonic_ns(&now))
    {
        return OVPC_ERR_IO;
    }
    timer->started_ns = now;
    timer->elapsed_ns = 0;
    timer->state = 1;
    return 1;
}

double ovpc_timer_stop(ovpc_timer_t* timer)
{
    if (!timer || timer->state == 0 || timer->state > 2)
    {
        return NAN;
    }
    if (timer->state == 1)
    {
        uint64_t now;
        if (!monotonic_ns(&now) || now < timer->started_ns)
        {
            return NAN;
        }
        timer->elapsed_ns = now - timer->started_ns;
        timer->state = 2;
    }
    return (double)timer->elapsed_ns * 1e-9;
}

double ovpc_timer_elapsed_seconds(const ovpc_timer_t* timer)
{
    if (!timer || timer->state == 0 || timer->state > 2)
    {
        return NAN;
    }
    if (timer->state == 2)
    {
        return (double)timer->elapsed_ns * 1e-9;
    }
    uint64_t now;
    if (!monotonic_ns(&now) || now < timer->started_ns)
    {
        return NAN;
    }
    return (double)(now - timer->started_ns) * 1e-9;
}

void ovpc_statistics_reset(ovpc_statistics_t* stats)
{
    if (stats)
    {
        memset(stats, 0, sizeof *stats);
    }
}

int ovpc_statistics_add(ovpc_statistics_t* stats, double value)
{
    if (!stats || !isfinite(value))
    {
        return OVPC_ERR_INVALID;
    }
    const double sum = stats->sum + value;
    if (stats->count == UINT64_MAX || !isfinite(sum))
    {
        return OVPC_ERR_FULL;
    }
    if (stats->count == 0 || value < stats->min)
    {
        stats->min = value;
    }
    if (stats->count == 0 || value > stats->max)
    {
        stats->max = value;
    }
    stats->last = value;
    stats->sum = sum;
    ++stats->count;
    return 1;
}

double ovpc_statistics_mean(const ovpc_statistics_t* stats)
{
    return stats && stats->count ? stats->sum / (double)stats->count : NAN;
}

void ovpc_frame_rate_reset(ovpc_frame_rate_t* rate, int keep_tick)
{
    if (rate)
    {
        const double previous = rate->last_tick_seconds;
        const uint32_t has_tick = rate->has_tick;
        memset(rate, 0, sizeof *rate);
        if (keep_tick)
        {
            rate->last_tick_seconds = previous;
            rate->has_tick = has_tick;
        }
    }
}

int ovpc_frame_rate_add(ovpc_frame_rate_t* rate, double elapsed_seconds, uint64_t frames)
{
    if (!rate || !isfinite(elapsed_seconds) || elapsed_seconds < 0.0 || frames == 0)
    {
        return OVPC_ERR_INVALID;
    }
    const double total = rate->total_seconds + elapsed_seconds;
    if (frames > UINT64_MAX - rate->frames || !isfinite(total))
    {
        return OVPC_ERR_FULL;
    }
    rate->frames += frames;
    rate->total_seconds = total;
    return 1;
}

int ovpc_frame_rate_tick_at(ovpc_frame_rate_t* rate, double monotonic_seconds, uint64_t frames)
{
    if (!rate || !isfinite(monotonic_seconds) || monotonic_seconds < 0.0 || frames == 0)
    {
        return OVPC_ERR_INVALID;
    }
    if (!rate->has_tick)
    {
        rate->last_tick_seconds = monotonic_seconds;
        rate->has_tick = 1;
        return 0;
    }
    const int status = ovpc_frame_rate_add(rate, monotonic_seconds - rate->last_tick_seconds, frames);
    if (status > 0)
    {
        rate->last_tick_seconds = monotonic_seconds;
    }
    return status;
}

int ovpc_frame_rate_tick(ovpc_frame_rate_t* rate, uint64_t frames)
{
    if (!rate || frames == 0)
    {
        return OVPC_ERR_INVALID;
    }
    const double now = ovpc_monotonic_seconds();
    return isfinite(now) ? ovpc_frame_rate_tick_at(rate, now, frames) : OVPC_ERR_IO;
}

double ovpc_frame_rate_fps(const ovpc_frame_rate_t* rate)
{
    if (!rate || !rate->frames || !(rate->total_seconds > 0.0))
    {
        return NAN;
    }
    const double fps = (double)rate->frames / rate->total_seconds;
    return isfinite(fps) ? fps : NAN;
}
