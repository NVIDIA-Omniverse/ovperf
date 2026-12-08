// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// ovperf_collector -- runtime metrics for OV libraries. C++ surface.
//
//     #include <ovperf_collector/ovperf_collector.hpp>
//
//     ovpc::Config cfg;
//     cfg.component = "ovrtx";
//     ovpc::init(cfg);
//     ovpc::start_collection();
//
//     {
//         ovpc::Session load{"scene_load"};
//         load_scene();
//         load.export_json("scene_load.json");   // that window only
//     }
//
//     static ovpc::Counter objects{"scene.object_count"};
//     while (running) {
//         ovpc::Scope frame{"render_frame"};
//         render();
//         objects.set(scene.count());
//         ovpc::frame_tick("render");
//     }
//
//     ovpc::stop_collection();
//     ovpc::export_json("run.json");
//     ovpc::shutdown();
//
// Everything below forwards to the C ABI in <ovperf_collector/ovperf_collector.h>, so a
// process that also drives ovperf_collector from Python shares one sampler, one slot
// table and one time series with this header. There is no second
// implementation to drift.
//
// CPU, memory, IO and GPU collection all run inside the C core, which
// means a pure C++ process gets the full resource time series with no Python
// anywhere.

#ifndef OVPC_OVPERF_COLLECTOR_HPP
#define OVPC_OVPERF_COLLECTOR_HPP

#include <ovperf_collector/ovperf_collector_config.h>
#include <ovperf_collector/timing.hpp>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ovpc
{

/// One ordered automatic-sampler selector. Later rules override only the
/// fields they supply. {name, enabled} keeps the legacy enabled-only form;
/// {name, enabled, hz} sets both fields, and at_hz(name, hz) sets only the rate.
struct MetricRule
{
    std::string name;
    std::optional<bool> enabled = true;
    std::optional<double> hz;

    static MetricRule at_hz(const std::string& name, double hz)
    {
        return {name, std::nullopt, hz};
    }
};

/// Mirrors ovpc_config with C++ defaults. Assign the fields you care about.
struct Config
{
    std::string component = "ovperf_collector";
    /// Legacy default for fast metrics. Explicit metric Hz overrides it.
    double sample_hz = 10.0;
    bool collect_gpu = true;
    bool collect_gpm = false;
    bool per_core_freq = false;
    /// -1 follows the profiler, 0 forces NVTX off, 1 forces it on.
    int nvtx = -1;
    /// Per-metric decimation threshold, rounded to capacity. 0 keeps every sample.
    std::uint32_t max_samples = 0;
    /// Plot every sampled series (CPU, memory, GPU) as an NVTX counter in the
    /// component domain while a profiler is attached. -1 reads
    /// OVPC_NVTX_COUNTERS from the environment, 0 off, 1 on. Default off.
    int nvtx_counters = -1;
    /// Legacy clock/thermal default, capped by sample_hz. Unset keeps catalog
    /// defaults; 0 seeds disabled. Explicit metric fields override this value.
    std::optional<double> gpu_telemetry_hz;
    /// Ordered automatic-sampler selectors. Empty keeps native defaults.
    std::vector<MetricRule> metrics;
    std::optional<std::vector<std::string>> gpu_devices;
};

namespace detail
{

inline ovpc_metric_rule_t native_metric_rule(const MetricRule& rule)
{
    ovpc_metric_rule_t native_rule = {};
    native_rule.selector = {rule.name.data(), rule.name.size()};
    if (rule.enabled.has_value())
    {
        native_rule.fields |= OVPC_METRIC_RULE_ENABLED;
        native_rule.enabled = *rule.enabled;
    }
    if (rule.hz.has_value())
    {
        native_rule.fields |= OVPC_METRIC_RULE_HZ;
        native_rule.hz = *rule.hz;
    }
    return native_rule;
}

}  // namespace detail

inline int init(const Config& cfg = Config{})
{
    /* Sized by this translation unit, filled by the library. A header compiled
     * against one release can then drive a newer shared object: the library
     * fills the fields it knows this caller has and leaves the rest alone. */
    ovpc_config c;
    if (const ovpc_result_t sized = ovpc_config_init(&c, (std::uint32_t)sizeof c);
        sized.status != OVPC_API_SUCCESS)
    {
        return sized.status;
    }
    c.component = cfg.component.c_str();
    c.sample_hz = cfg.sample_hz;
    c.collect_gpu = cfg.collect_gpu;
    c.collect_gpm = cfg.collect_gpm;
    c.per_core_freq = cfg.per_core_freq;
    c.nvtx = cfg.nvtx;
    c.max_samples = cfg.max_samples;
    c.nvtx_counters = cfg.nvtx_counters;
    if (cfg.gpu_devices && (cfg.gpu_devices->empty() || !cfg.collect_gpu))
        return OVPC_API_ERROR_INVALID_ARGUMENT;
    if (cfg.gpu_telemetry_hz.has_value() || !cfg.metrics.empty() || cfg.gpu_devices)
    {
        /* Keep the old flat ABI unchanged. Extra options use its existing
         * extensible counterpart; old native libraries reject unknown keys. */
        std::vector<ovpc_config_entry_t> entries;
        entries.reserve(9 + cfg.metrics.size());
        std::vector<ovpc_metric_rule_t> native_rules;
        native_rules.reserve(cfg.metrics.size());
        entries.push_back(ovpc_config_entry_component({cfg.component.data(), cfg.component.size()}));
        entries.push_back(ovpc_config_entry_sample_hz(c.sample_hz));
        entries.push_back(ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, c.collect_gpu != 0));
        entries.push_back(ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPM, c.collect_gpm != 0));
        entries.push_back(ovpc_config_entry_bool(OVPC_CONFIG_PER_CORE_FREQ, c.per_core_freq != 0));
        entries.push_back(ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, c.nvtx));
        entries.push_back(ovpc_config_entry_max_samples(c.max_samples));
        if (cfg.gpu_telemetry_hz.has_value())
        {
            entries.push_back(ovpc_config_entry_gpu_telemetry_hz(*cfg.gpu_telemetry_hz));
        }
        if (c.nvtx_counters != -1)
        {
            entries.push_back(ovpc_config_entry_bool(OVPC_CONFIG_NVTX_COUNTERS, c.nvtx_counters != 0));
        }
        if (cfg.gpu_devices)
            for (const auto& device : *cfg.gpu_devices)
                entries.push_back(ovpc_config_entry_gpu_device({device.data(), device.size()}));
        for (const MetricRule& rule : cfg.metrics)
        {
            if (rule.enabled.has_value() && !rule.hz.has_value())
            {
                entries.push_back(ovpc_config_entry_metric(
                    {rule.name.data(), rule.name.size()}, *rule.enabled));
            }
            else
            {
                native_rules.push_back(detail::native_metric_rule(rule));
                entries.push_back(ovpc_config_entry_metric_rule(&native_rules.back()));
            }
        }
        // cfg owns the strings; reserved native_rules storage stays stable
        // through initialize, which copies the resolved configuration.
        const ovpc_config_t config = {entries.data(), entries.size()};
        return ovpc_initialize(&config).status;
    }
    /* The struct form: the C++ Config already names its fields, so routing it
     * through a key/value array would build one only to take it apart. Callers
     * who want the OV-library shape can pass ovpc_config_t to ovpc_initialize
     * directly. */
    return ovpc_initialize_struct(&c).status;
}

inline int init(const std::string& component) // NOSONAR: cpp:S6009; retain the public function-pointer type.
{
    Config cfg;
    cfg.component = component;
    return init(cfg);
}

/// Releases this caller's reference. The collector stops when the last one
/// goes; another OV library holding a reference keeps it running.
inline int shutdown() noexcept
{
    return ovpc_shutdown().status;
}

/// Both SUCCESS and ALREADY_RUNNING acquire a reference. The first owner
/// starts a new recording, clearing earlier samples while keeping registrations.
inline int start_collection() noexcept { return ovpc_start_collection().status; }
/// Release one collection reference; the final stop joins and retains exports.
inline int stop_collection() noexcept { return ovpc_stop_collection().status; }
inline bool is_initialized() noexcept { return ovpc_is_initialized() != 0; }
inline bool is_collecting() noexcept { return ovpc_is_collecting() != 0; }

/// Name the calling thread. See ovpc_set_thread_name for platform limits.
inline int set_thread_name(const char* name) noexcept
{
    return ovpc_set_thread_name(name).status;
}

enum class SnapshotMode { latest = OVPC_SNAPSHOT_LATEST, fresh = OVPC_SNAPSHOT_FRESH };

/// Failure to capture a snapshot; existing runtime_error handlers still apply.
class SnapshotError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/// Immutable selected observations, independent of collector lifetime. Accessed
/// names/units belong to this object. Latest performs no source I/O; fresh never
/// records history and marks interval-based cached observations as not fresh.
class Snapshot
{
public:
    explicit Snapshot(SnapshotMode mode = SnapshotMode::latest)
    {
        const auto result = ovpc_snapshot_capture(static_cast<ovpc_snapshot_mode_t>(mode), &m_snapshot);
        if (result.status != OVPC_API_SUCCESS)
        {
            const auto error = ovpc_get_last_error();
            throw SnapshotError(error.ptr ? std::string(error.ptr, error.length) : "snapshot failed");
        }
    }
    ~Snapshot() { ovpc_snapshot_destroy(m_snapshot); }
    Snapshot(const Snapshot&) = delete;
    Snapshot& operator=(const Snapshot&) = delete;
    Snapshot(Snapshot&& other) noexcept : m_snapshot(std::exchange(other.m_snapshot, nullptr)) {}
    Snapshot& operator=(Snapshot&& other) noexcept
    {
        if (this != &other)
        {
            ovpc_snapshot_destroy(m_snapshot);
            m_snapshot = std::exchange(other.m_snapshot, nullptr);
        }
        return *this;
    }
    std::size_t size() const noexcept { return ovpc_snapshot_count(m_snapshot); }
    double timestamp() const noexcept { return ovpc_snapshot_time(m_snapshot); }
    const ovpc_observation_t& at(std::size_t index) const
    {
        const auto* value = ovpc_snapshot_at(m_snapshot, index);
        if (!value) throw std::out_of_range("snapshot observation index");
        return *value;
    }
    std::string json() const
    {
        const char* value = ovpc_snapshot_json(m_snapshot);
        return value ? value : "";
    }

private:
    ovpc_snapshot_t* m_snapshot = nullptr;
};

inline Snapshot snapshot(SnapshotMode mode = SnapshotMode::latest) { return Snapshot{mode}; }

/// Cumulative whole-system (total, idle+iowait) CPU ticks at this edge.
inline std::optional<std::pair<std::uint64_t, std::uint64_t>> read_system_cpu() noexcept
{
    std::uint64_t total;
    std::uint64_t idle;
    if (ovpc_read_system_cpu(&total, &idle).status != OVPC_API_SUCCESS) return std::nullopt;
    return std::make_pair(total, idle);
}

inline bool is_running() noexcept
{
    return ovpc_is_running() != 0;
}

/// Monotonic seconds since init(); 0 when uninitialized.
/// Stop/start keeps the initialization clock origin.
inline double now() noexcept
{
    return ovpc_now();
}

inline std::string version()
{
    return ovpc_version();
}

// ------------------------------------------------------------------ payload
inline ovpc_payload payload() noexcept
{
    return ovpc_payload_none();
}
inline ovpc_payload payload(std::int64_t v) noexcept
{
    return ovpc_payload_i64(v);
}
inline ovpc_payload payload(std::uint64_t v) noexcept
{
    return ovpc_payload_u64(v);
}
inline ovpc_payload payload(double v) noexcept
{
    return ovpc_payload_f64(v);
}

// --------------------------------------------------------------------- nvtx
/// A named NVTX domain. Construct once; reusing a name reuses the domain.
class Domain
{
public:
    Domain() noexcept : m_id(0) {}
    /// `color` becomes the default for every event in this domain, so a
    /// component is one colour on the timeline without repeating it per call.
    explicit Domain(const char* name, std::uint32_t color = 0) noexcept
        : m_id(ovpc_nvtx_domain(name)), m_color(color)
    {
    }
    explicit Domain(const char* name, const char* color) noexcept
        : Domain(name, ovpc_color(color))
    {
    }
    explicit Domain(const std::string& name, std::uint32_t color = 0) noexcept
        : Domain(name.c_str(), color)
    {
    }

    std::uint32_t id() const noexcept { return m_id; }
    std::uint32_t color() const noexcept { return m_color; }

    void mark(const char* message, ovpc_payload p = ovpc_payload_none(),
              std::uint32_t color = 0) const noexcept
    {
        ovpc_nvtx_mark(m_id, message, p, color ? color : m_color);
    }
    void range_push(const char* message, ovpc_payload p = ovpc_payload_none(),
                    std::uint32_t color = 0) const noexcept
    {
        ovpc_nvtx_range_push(m_id, message, p, color ? color : m_color);
    }
    void range_pop() const noexcept { ovpc_nvtx_range_pop(m_id); }
    std::uint64_t range_start(const char* message, ovpc_payload p = ovpc_payload_none(),
                              std::uint32_t color = 0) const noexcept
    {
        return ovpc_nvtx_range_start(m_id, message, p, color ? color : m_color);
    }
    void range_end(std::uint64_t range) const noexcept { ovpc_nvtx_range_end(m_id, range); }

    /// Registers a plotted series in this domain and returns its id, or 0 if
    /// disabled or unavailable. Handle-based like range_start: registration
    /// resolves the name once, and the sample path never touches a string.
    std::uint64_t counter(const char* name, const char* unit = "") const noexcept
    {
        return ovpc_nvtx_counter(m_id, name, unit);
    }
    void counter_sample(std::uint64_t counter, double value) const noexcept
    {
        ovpc_nvtx_counter_sample(m_id, counter, value);
    }

private:
    std::uint32_t m_id;
    std::uint32_t m_color = 0;
};

/// Maps "red", "green", "blue", "yellow", "orange", "purple", "cyan",
/// "magenta", "teal", "gray"/"grey", "black" or "white" to packed 0xAARRGGBB.
/// Anything else returns 0, which leaves the colour to the tool.
inline std::uint32_t color(const char* name) noexcept
{
    return ovpc_color(name);
}

/// Whether the NVTX gate is enabled. The default detects a profiler;
/// Config::nvtx can force the gate off or on.
inline bool nvtx_enabled() noexcept
{
    return ovpc_nvtx_enabled() != 0;
}

inline void mark(const char* message, ovpc_payload p = ovpc_payload_none(),
                 std::uint32_t color = 0) noexcept
{
    ovpc_nvtx_mark(0, message, p, color);
}
inline void range_push(const char* message, ovpc_payload p = ovpc_payload_none(),
                       std::uint32_t color = 0) noexcept
{
    ovpc_nvtx_range_push(0, message, p, color);
}
inline void range_pop() noexcept
{
    ovpc_nvtx_range_pop(0);
}
inline std::uint64_t range_start(const char* message, ovpc_payload p = ovpc_payload_none(),
                                 std::uint32_t color = 0) noexcept
{
    return ovpc_nvtx_range_start(0, message, p, color);
}
inline void range_end(std::uint64_t range) noexcept
{
    ovpc_nvtx_range_end(0, range);
}

/// An overlapping span. Unlike Scope it may outlive its stack frame and may be
/// closed on another thread, which is what NVTX start/end ranges are for.
class Range
{
public:
    Range(const Domain& domain, const char* message, ovpc_payload p = ovpc_payload_none(),
          std::uint32_t color = 0) noexcept
        : m_domain(domain.id()),
          m_id(ovpc_nvtx_range_start(domain.id(), message, p,
                                    color ? color : domain.color()))
    {
    }
    explicit Range(const char* message, ovpc_payload p = ovpc_payload_none(),
                   std::uint32_t color = 0) noexcept
        : m_domain(0), m_id(ovpc_nvtx_range_start(0, message, p, color))
    {
    }
    ~Range() { end(); }

    Range(const Range&) = delete;
    Range& operator=(const Range&) = delete;
    Range(Range&& other) noexcept : m_domain(other.m_domain), m_id(other.m_id) { other.m_id = 0; }

    void end() noexcept
    {
        if (m_id)
        {
            ovpc_nvtx_range_end(m_domain, m_id);
            m_id = 0;
        }
    }

private:
    std::uint32_t m_domain;
    std::uint64_t m_id;
};

// ------------------------------------------------------------------- scopes
/// A wall-clock span. Recorded as scope.<name>.duration_ms and, under a
/// profiler, as an NVTX range. Scopes nest per thread.
class Scope
{
public:
    /// `nvtx` false times the scope without putting a range on the timeline.
    /// The default is true: a scope is a span, and a span belongs there.
    explicit Scope(const char* name, std::uint32_t color = 0, bool nvtx = true) noexcept
        : m_handle(ovpc_scope_begin(0, name, color, nvtx))
    {
    }
    Scope(const Domain& domain, const char* name, std::uint32_t color = 0,
          bool nvtx = true) noexcept
        : m_handle(ovpc_scope_begin(domain.id(), name, color ? color : domain.color(), nvtx))
    {
    }
    explicit Scope(const std::string& name, std::uint32_t color = 0,
                   bool nvtx = true) noexcept
        : Scope(name.c_str(), color, nvtx)
    {
    }
    ~Scope() { end(); }

    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

    double end() noexcept
    {
        if (m_handle)
        {
            m_elapsed = ovpc_scope_end_elapsed(m_handle);
            m_handle = 0;
        }
        return m_elapsed;
    }

    /// Recorded seconds after end(), or NaN while active/unavailable.
    double elapsed_seconds() const noexcept { return m_elapsed; }

private:
    std::uint64_t m_handle;
    double m_elapsed = std::numeric_limits<double>::quiet_NaN();
};

/// Records a named instant into the run document, and an NVTX marker under a
/// profiler. A Session marks a span; this marks a point.
inline int annotate(const char* name, const char* text = "") noexcept
{
    return ovpc_annotate(name, text).status;
}
inline int annotate(const std::string& name, const std::string& text = "") noexcept
{
    return ovpc_annotate(name.c_str(), text.c_str()).status;
}

/// Free-form identity for the run document -- which benchmark, scene, build.
/// Written as "metadata": {key: value}; a key set twice keeps the last value.
inline int set_metadata(const char* key, const char* value) noexcept
{
    return ovpc_set_metadata(key, value).status;
}
inline int set_metadata(const std::string& key, const std::string& value) noexcept
{
    return ovpc_set_metadata(key.c_str(), value.c_str()).status;
}

/// Explicit pair for code that cannot use a guard object.
inline std::uint64_t scope_begin(const char* name, std::uint32_t color = 0,
                                 bool nvtx = true) noexcept
{
    return ovpc_scope_begin(0, name, color, nvtx);
}
inline std::uint64_t scope_begin(const Domain& domain, const char* name,
                                 std::uint32_t color = 0, bool nvtx = true) noexcept
{
    return ovpc_scope_begin(domain.id(), name, color ? color : domain.color(), nvtx);
}
inline void scope_end(std::uint64_t handle) noexcept
{
    ovpc_scope_end(handle);
}
inline double scope_end_elapsed(std::uint64_t handle) noexcept
{
    return ovpc_scope_end_elapsed(handle);
}

/// Call once per frame. Publishes rate.<name>.interval_ms.
///
/// An OV library has no frame of its own: cadence is defined by the
/// application layer built on top, so the application declares it here.
inline void frame_tick(const char* name = "frame", std::uint32_t color = 0) noexcept
{
    ovpc_frame_tick(0, name, color);
}
inline void frame_tick(const Domain& domain, const char* name = "frame",
                       std::uint32_t color = 0) noexcept
{
    ovpc_frame_tick(domain.id(), name, color ? color : domain.color());
}
/// `count` frames at once, for a caller that learns of arrivals in batches.
inline void frame_ticks(const char* name, std::uint32_t count, std::uint32_t color = 0) noexcept
{
    ovpc_frame_tick_n(0, name, color, count);
}
inline void frame_ticks(const Domain& domain, const char* name, std::uint32_t count,
                        std::uint32_t color = 0) noexcept
{
    ovpc_frame_tick_n(domain.id(), name, color ? color : domain.color(), count);
}

// ----------------------------------------------------------------- counters
/// How a series is meant to be read. Travels with it into every export as
/// "kind", so a consumer reports a running total by its delta and a duration by
/// its percentiles without inferring either from the name.
enum class MetricKind : int
{
    Gauge = OVPC_METRIC_GAUGE,
    Counter = OVPC_METRIC_COUNTER,
    Duration = OVPC_METRIC_DURATION,
};

/// A user metric. Construct once while initialized, then reuse while initialized.
/// A gauge unless told otherwise: set() records one supplied value.
/// set(), last(), and slot() may share an object across threads. add() remains
/// a read followed by a write, not an atomic multi-thread increment.
/// Coordinate final shutdown and reinitialization with calls using this object.
/// Atomic caches need explicit copy/move snapshots; the strings already own
/// and release their storage, so the default destructor is sufficient.
class Counter // NOSONAR: cpp:S3624 - Atomic value copying needs no custom destructor.
{
public:
    explicit Counter(const char* name, const char* unit = "",
                     MetricKind kind = MetricKind::Gauge)
        : m_kind(kind), m_name(name), m_unit(unit)
    {
        resolve();
    }
    /// Plots into the given domain instead of the component one. There is no
    /// colour: NVTX carries none for a counter, so the tool owns the track.
    Counter(const Domain& domain, const char* name, const char* unit = "",
            MetricKind kind = MetricKind::Gauge)
        : m_kind(kind), m_domain(domain.id()), m_name(name), m_unit(unit)
    {
        resolve();
    }
    explicit Counter(const std::string& name, const std::string& unit = "",
                     MetricKind kind = MetricKind::Gauge)
        : Counter(name.c_str(), unit.c_str(), kind)
    {
    }

    Counter(const Counter& other)
        : m_cached_slot(other.m_cached_slot.load()), m_kind(other.m_kind),
          m_domain(other.m_domain), m_nvtx(other.m_nvtx.load()),
          m_name(other.m_name), m_unit(other.m_unit)
    {
    }
    Counter& operator=(const Counter& other)
    {
        m_cached_slot.store(other.m_cached_slot.load());
        m_kind = other.m_kind;
        m_domain = other.m_domain;
        m_nvtx.store(other.m_nvtx.load());
        m_name = other.m_name;
        m_unit = other.m_unit;
        return *this;
    }
    Counter(Counter&& other) noexcept
        : m_cached_slot(other.m_cached_slot.load()), m_kind(other.m_kind),
          m_domain(other.m_domain), m_nvtx(other.m_nvtx.load()),
          m_name(std::move(other.m_name)), m_unit(std::move(other.m_unit))
    {
    }
    Counter& operator=(Counter&& other) noexcept
    {
        m_cached_slot.store(other.m_cached_slot.load());
        m_kind = other.m_kind;
        m_domain = other.m_domain;
        m_nvtx.store(other.m_nvtx.load());
        m_name = std::move(other.m_name);
        m_unit = std::move(other.m_unit);
        return *this;
    }
    ~Counter() = default;

    void set(double value) noexcept
    {
        ovpc_record(slot(), value);
        if (ovpc_nvtx_enabled() && ovpc_is_collecting())
        {
            // Also published as an NVTX counter, so Nsight plots the value on
            // the timeline at the instant it was written instead of hiding it
            // in a marker tooltip.
            ovpc_nvtx_counter_sample(m_domain, nvtx_counter(), value);
        }
    }

    void add(double delta = 1.0) noexcept { set(ovpc_last(slot()) + delta); }

    double last() noexcept { return ovpc_last(slot()); }
    const std::string& name() const noexcept { return m_name; }

    /// Re-resolves if the collector was restarted since this counter was
    /// built. A static Counter inside an OV library outlives any number of
    /// harness runs, and its slot has to follow.
    std::int32_t slot() noexcept
    {
        auto cached = m_cached_slot.load();
        if (static_cast<std::uint32_t>(cached >> 32) != ovpc_generation() ||
            (static_cast<std::int32_t>(static_cast<std::uint32_t>(cached)) == OVPC_ERR_NOT_RUNNING &&
             ovpc_is_initialized()))
        {
            cached = resolve();
        }
        return static_cast<std::int32_t>(static_cast<std::uint32_t>(cached));
    }

private:
    std::uint64_t resolve() noexcept
    {
        auto cached = m_cached_slot.load();
        const auto generation = ovpc_generation();
        if (static_cast<std::uint32_t>(cached >> 32) == generation &&
            (static_cast<std::int32_t>(static_cast<std::uint32_t>(cached)) != OVPC_ERR_NOT_RUNNING ||
             !ovpc_is_initialized()))
            return cached;
        // Invalidate the NVTX ID before publishing the new metric generation.
        // set() always resolves its metric slot before reading the NVTX cache.
        if (static_cast<std::uint32_t>(cached >> 32) != generation) m_nvtx.store(0);
        const auto slot = ovpc_metric_typed(m_name.c_str(), m_unit.c_str(),
                                           (ovpc_metric_kind_t)m_kind);
        // A delayed resolver must not overwrite another thread's newer cache.
        // Native registration deduplicates concurrent requests for this name.
        if (const auto resolved = (static_cast<std::uint64_t>(generation) << 32) |
                                  static_cast<std::uint32_t>(slot);
            m_cached_slot.compare_exchange_strong(cached, resolved)) return resolved;
        return cached;
    }

    std::uint64_t nvtx_counter() noexcept
    {
        auto counter = m_nvtx.load();
        if (counter == 0)
        {
            // Backend IDs are opaque full-width values. resolve() invalidates
            // this cache when the collector generation changes.
            if (const auto resolved = ovpc_nvtx_counter(m_domain, m_name.c_str(), m_unit.c_str());
                m_nvtx.compare_exchange_strong(counter, resolved)) return resolved;
        }
        return counter;
    }

    // Publish the slot and its generation together, never a mixed cache entry.
    std::atomic<std::uint64_t> m_cached_slot{static_cast<std::uint32_t>(OVPC_ERR_NOT_RUNNING)};
    MetricKind m_kind = MetricKind::Gauge;
    std::uint32_t m_domain = 0;
    std::atomic<std::uint64_t> m_nvtx{0};
    std::string m_name;
    std::string m_unit;
};

/// Registers a slot without the Counter wrapper, for call sites that keep
/// their own handle. A name keeps the kind it was first registered with.
inline std::int32_t metric(const char* name, const char* unit = "",
                           MetricKind kind = MetricKind::Gauge) noexcept
{
    return ovpc_metric_typed(name, unit, (ovpc_metric_kind_t)kind);
}
inline void record(std::int32_t slot, double value) noexcept
{
    ovpc_record(slot, value);
}

// ------------------------------------------------------------------- output
/// A JSON document kept outgrowing the buffer hardware_info(), summary() and
/// run_json() copy it into; existing std::runtime_error handlers still apply.
class DocumentSizeError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

namespace detail
{

/// The C serialisers follow snprintf: the return value is the length THIS
/// call needed, and a value at or above the capacity means truncation. The
/// document is rebuilt on every call, so a field that grew between the sizing
/// pass and the writing pass -- uptime, resident memory, a new series -- makes
/// the second document longer than the first. Retrying is what keeps that from
/// silently returning invalid JSON.
///
/// Throws DocumentSizeError, a std::runtime_error, when the document keeps
/// outgrowing the buffer, rather than returning an empty string a caller
/// would take for "no document".
template <typename Fn>
inline std::string to_string(Fn&& fn)
{
    std::size_t cap = fn(nullptr, 0);
    if (!cap)
    {
        return {};
    }
    for (int attempt = 0; attempt < 8; ++attempt)
    {
        // Slack proportional to the document, not a constant: a long recording
        // at 50-100 Hz grows by far more than 4 KiB between the sizing call and
        // the writing call, so a fixed margin never catches up.
        cap += cap / 8 > 4096 ? cap / 8 : 4096;
        std::string out(cap, '\0');
        const std::size_t needed = fn(&out[0], cap);
        if (needed < cap)
        {
            out.resize(needed);
            return out;
        }
        cap = needed;
    }
    throw DocumentSizeError("ovperf_collector serialiser kept outgrowing its buffer");
}

}  // namespace detail

/// Host, CPU, memory, container limits, GPUs, and what this box can measure.
/// Callable before init().
inline std::string hardware_info()
{
    return detail::to_string([](char* b, std::size_t n) { return ovpc_hardware_info_json(b, n); });
}

/// {metric: {n, mean, min, max, p50, p95, p99, unit, kind}} over `session`.
inline std::string summary(std::uint64_t session = 0)
{
    return detail::to_string(
        [session](char* b, std::size_t n) { return ovpc_summary_json(b, n, session); });
}

/// The full run document: hardware, capability, sessions, series and summary.
inline std::string run_json(std::uint64_t session = 0)
{
    return detail::to_string(
        [session](char* b, std::size_t n) { return ovpc_run_json(b, n, session); });
}

inline int export_json(const std::string& path, std::uint64_t session = 0) noexcept
{
    return ovpc_export_json(path.c_str(), session);
}

// ----------------------------------------------------------------- sessions
/// A measurement window. While active, export_json() selects this window.
/// end() clears id() to 0, which selects the whole run. For a closed-window
/// export, save id() before end(), then pass it to ovpc::export_json().
class Session
{
public:
    explicit Session(const char* name) noexcept : m_id(ovpc_session_begin(name)) {}
    explicit Session(const std::string& name) noexcept : Session(name.c_str()) {}
    ~Session() { end(); }

    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    void end() noexcept
    {
        if (m_id)
        {
            ovpc_session_end(m_id);
            m_id = 0;
        }
    }

    std::uint64_t id() const noexcept { return m_id; }
    std::string summary() const { return ovpc::summary(m_id); }
    std::string run_json() const { return ovpc::run_json(m_id); }
    int export_json(const std::string& path) const noexcept
    {
        return ovpc::export_json(path, m_id);
    }

private:
    std::uint64_t m_id;
};

inline std::uint64_t session_begin(const char* name) noexcept
{
    return ovpc_session_begin(name);
}
inline void session_end(std::uint64_t id) noexcept
{
    ovpc_session_end(id);
}

}  // namespace ovpc

#endif  // OVPC_OVPERF_COLLECTOR_HPP
