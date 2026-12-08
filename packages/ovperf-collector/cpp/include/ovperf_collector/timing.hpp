// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef OVPC_TIMING_HPP
#define OVPC_TIMING_HPP

#include <ovperf_collector/ovperf_timing.h>

#include <cmath>
#include <cstdint>
#include <optional>

namespace ovpc
{

/// Independent monotonic timer. Construction is idle; start explicitly.
/// No collector initialization or GPU synchronization is performed.
class Timer
{
public:
    bool start() noexcept { return ovpc_timer_start(&m_timer) > 0; }
    double stop() noexcept { return ovpc_timer_stop(&m_timer); }
    double elapsed_seconds() const noexcept { return ovpc_timer_elapsed_seconds(&m_timer); }
    bool running() const noexcept { return m_timer.state == 1; }

private:
    ovpc_timer_t m_timer{};
};

struct StatisticsSnapshot
{
    std::uint64_t count = 0;
    double sum = 0.0;
    std::optional<double> min;
    std::optional<double> max;
    std::optional<double> last;

    std::optional<double> mean() const noexcept
    {
        ovpc_statistics_t stats{};
        stats.count = count;
        stats.sum = sum;
        const double value = ovpc_statistics_mean(&stats);
        return std::isfinite(value) ? std::optional<double>{value} : std::nullopt;
    }
};

/// Arithmetic sample statistics in fixed memory; no time weighting or samples.
class Statistics
{
public:
    bool add(double value) noexcept { return ovpc_statistics_add(&m_stats, value) > 0; }
    void reset() noexcept { ovpc_statistics_reset(&m_stats); }
    std::uint64_t count() const noexcept { return m_stats.count; }
    double sum() const noexcept { return m_stats.sum; }
    std::optional<double> min() const noexcept
    {
        return m_stats.count ? std::optional<double>{m_stats.min} : std::nullopt;
    }
    std::optional<double> max() const noexcept
    {
        return m_stats.count ? std::optional<double>{m_stats.max} : std::nullopt;
    }
    std::optional<double> last() const noexcept
    {
        return m_stats.count ? std::optional<double>{m_stats.last} : std::nullopt;
    }
    std::optional<double> mean() const noexcept
    {
        const double value = ovpc_statistics_mean(&m_stats);
        return std::isfinite(value) ? std::optional<double>{value} : std::nullopt;
    }
    StatisticsSnapshot snapshot(bool clear = false) noexcept
    {
        StatisticsSnapshot result{count(), sum(), min(), max(), last()};
        if (clear)
        {
            reset();
        }
        return result;
    }

private:
    ovpc_statistics_t m_stats{};
};

struct FrameRateSnapshot
{
    std::uint64_t frames = 0;
    double total_seconds = 0.0;

    std::optional<double> fps() const noexcept
    {
        ovpc_frame_rate_t rate{};
        rate.frames = frames;
        rate.total_seconds = total_seconds;
        const double value = ovpc_frame_rate_fps(&rate);
        return std::isfinite(value) ? std::optional<double>{value} : std::nullopt;
    }
};

/// Frames / summed durations, cumulative since reset. For a finite HUD window,
/// snapshot(true) clears aggregates while retaining the previous tick anchor.
/// Tick returns true for an observed interval, false for priming or invalid input.
class FrameRate
{
public:
    bool add(double elapsed_seconds, std::uint64_t frames = 1) noexcept
    {
        return ovpc_frame_rate_add(&m_rate, elapsed_seconds, frames) > 0;
    }
    bool tick(std::uint64_t frames = 1) noexcept
    {
        return ovpc_frame_rate_tick(&m_rate, frames) > 0;
    }
    bool tick_at(double monotonic_seconds, std::uint64_t frames = 1) noexcept
    {
        return ovpc_frame_rate_tick_at(&m_rate, monotonic_seconds, frames) > 0;
    }
    void reset(bool keep_tick = false) noexcept
    {
        ovpc_frame_rate_reset(&m_rate, keep_tick ? 1 : 0);
    }
    std::uint64_t frames() const noexcept { return m_rate.frames; }
    double total_seconds() const noexcept { return m_rate.total_seconds; }
    std::optional<double> fps() const noexcept
    {
        const double value = ovpc_frame_rate_fps(&m_rate);
        return std::isfinite(value) ? std::optional<double>{value} : std::nullopt;
    }
    FrameRateSnapshot snapshot(bool clear = false) noexcept
    {
        FrameRateSnapshot result{frames(), total_seconds()};
        if (clear)
        {
            reset(true);
        }
        return result;
    }

private:
    ovpc_frame_rate_t m_rate{};
};

} // namespace ovpc

#endif // OVPC_TIMING_HPP
