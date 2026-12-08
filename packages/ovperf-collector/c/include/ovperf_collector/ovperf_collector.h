/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 *
 * ovperf_collector -- runtime metric collection for services built on the OV libraries.
 *
 * This header is the whole product. The C++ header and the Python package are
 * thin wrappers over these entry points, so a process that mixes them shares
 * one sampler, one slot table and one time series.
 *
 *     ovpc_config cfg = ovpc_config_default();
 *     cfg.component  = "ovrtx";
 *     ovpc_initialize_struct(&cfg);
 *     ovpc_start_collection();
 *
 *     uint64_t w = ovpc_session_begin("scene_load");
 *     load_scene();
 *     ovpc_session_end(w);
 *     ovpc_stop_collection();
 *
 *     ovpc_export_json("run.json", w);
 *     ovpc_shutdown();
 *
 * Linkage: libc, libdl, libpthread, libm; on macOS libSystem, IOKit and
 * CoreFoundation. NVML is opened with dlopen() at init, never linked, so the
 * same binary runs on a host with no driver. macOS has no NVML.
 *
 * Thread safety: registry accesses are synchronized. Session boundaries wait
 * for in-flight sampler work. NVTX push/pop ranges, including sessions, must
 * begin and end on the same thread in stack order.
 */

#ifndef OVPC_H
#define OVPC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(OVPC_STATIC)
#  define OVPC_API
#elif defined(_WIN32)
#  if defined(OVPC_BUILDING)
#    define OVPC_API __declspec(dllexport)
#  else
#    define OVPC_API __declspec(dllimport)
#  endif
#else
#  define OVPC_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Synchronous C API. String views contain a pointer and an explicit length.
 * OVPC_DEPRECATED marks deprecated interfaces. */

/* SemVer 2.0, independent of any host repo version. These macros are the
 * single source of truth: ovpc_get_version() returns exactly them. */
#define OVPC_VERSION_MAJOR 0
#define OVPC_VERSION_MINOR 5
#define OVPC_VERSION_PATCH 0

#ifndef OVPC_DEPRECATED
#  if defined(__cplusplus) && __cplusplus >= 201402L
#    define OVPC_DEPRECATED(msg) [[deprecated(msg)]]
#  elif defined(__GNUC__) || defined(__clang__)
#    define OVPC_DEPRECATED(msg) __attribute__((deprecated(msg)))
#  elif defined(_MSC_VER)
#    define OVPC_DEPRECATED(msg) __declspec(deprecated(msg))
#  else
#    define OVPC_DEPRECATED(msg)
#  endif
#endif

/* UTF-8, length-prefixed, non-owning view.
 * Inputs: length-prefixed, ptr[length] is NOT assumed to be NUL.
 * Returns: always NUL-terminated, so ptr may go straight to libc.
 * { NULL, 0 } means "no value". Note strncmp is unsafe for equality here --
 * compare length first, then memcmp. */
typedef struct ovpc_string_t
{
    const char* ptr;
    size_t length;
} ovpc_string_t;

/* The library-wide status type. Detail never travels in the result struct;
 * it is retrieved from ovpc_get_last_error(). */
typedef enum ovpc_api_status_t
{
    OVPC_API_SUCCESS = 0,
    OVPC_API_ERROR,
    OVPC_API_TIMEOUT,
    OVPC_API_ERROR_ALREADY_RUNNING,
    OVPC_API_ERROR_NOT_RUNNING,
    OVPC_API_ERROR_INVALID_ARGUMENT,
    OVPC_API_ERROR_IO,
    OVPC_API_ERROR_OUT_OF_MEMORY,
    OVPC_API_ERROR_FULL
} ovpc_api_status_t;

/* Status only. A detail string here would raise the question of who frees it. */
typedef struct ovpc_result_t
{
    ovpc_api_status_t status;
} ovpc_result_t;

/* The most recent diagnostic recorded on THIS thread. Valid until another
 * call records a diagnostic on the same thread. { NULL, 0 } when there is none.
 * Some low-level failures do not update this detail; inspect return values. */
OVPC_API ovpc_string_t ovpc_get_last_error(void);

/* Handshake. Any out-pointer may be NULL. */
OVPC_API void ovpc_get_version(uint32_t* major, uint32_t* minor, uint32_t* patch);

/* ------------------------------------------------------------------ status */
typedef enum ovpc_status
{
    OVPC_OK = 0,
    OVPC_ERR_ALREADY_RUNNING = -1,
    OVPC_ERR_NOT_RUNNING = -2,
    OVPC_ERR_INVALID = -3,
    OVPC_ERR_IO = -4,
    OVPC_ERR_NOMEM = -5,
    OVPC_ERR_FULL = -6
} ovpc_status;

/* ------------------------------------------------------------------ config */
/* The typed key/value shape mirrors ovrtx_config_t and ovstage_config_t, so a
 * key can be added without an ABI break and the initialize() signature does not
 * churn as keys land. Pass NULL, or a struct with entry_count 0, for defaults.
 *
 * Deliberately the same shape as ovstage even though a flat struct would be
 * smaller here: a consumer that already configures ovrtx and ovstage should
 * configure this the same way, and matching the OV libraries is worth more than
 * saving a level of indirection. */

/* Every key enum below is part of the ABI: a caller compiled against an older
 * header passes the integer, not the name. Values are therefore spelled out,
 * new keys go before the _COUNT entry and nothing is ever inserted, renumbered
 * or removed -- a retired key keeps its number and is rejected at runtime. */

/** Key-type tag for ovpc_config_entry_t; selects the valid key/value members. */
typedef enum ovpc_config_key_type_t
{
    OVPC_CONFIG_KEY_TYPE_BOOL = 0,
    OVPC_CONFIG_KEY_TYPE_INT64 = 1,
    OVPC_CONFIG_KEY_TYPE_UINT64 = 2,
    OVPC_CONFIG_KEY_TYPE_DOUBLE = 3,
    OVPC_CONFIG_KEY_TYPE_STRING = 4,
    OVPC_CONFIG_KEY_TYPE_BLOB = 5,
    OVPC_CONFIG_KEY_TYPE_COUNT
} ovpc_config_key_type_t;

typedef enum ovpc_config_bool_t
{
    /** NVML at all. Default on. */
    OVPC_CONFIG_COLLECT_GPU = 0,
    /** GPM where supported; falls back on its own. Default off. */
    OVPC_CONFIG_COLLECT_GPM = 1,
    /** Every core instead of min/mean/max. Default off; costs ~1.5 us a core. */
    OVPC_CONFIG_PER_CORE_FREQ = 2,
    /** Plot every sampled series as an NVTX counter in the component domain
     *  while a profiler is attached. Default off; OVPC_NVTX_COUNTERS=1 in the
     *  environment turns it on for a caller that leaves it unset. */
    OVPC_CONFIG_NVTX_COUNTERS = 3,
    OVPC_CONFIG_BOOL_COUNT
} ovpc_config_bool_t;

typedef enum ovpc_config_int64_t
{
    /** -1 follows the profiler, 0 forces NVTX off, 1 forces it on. Default -1. */
    OVPC_CONFIG_NVTX_MODE = 0,
    /** Linux: observe this existing process instead of the caller. Process,
     *  process-tree and cgroup CPU sources read /proc/<pid> and its cgroup;
     *  the run's pid, process start, effective cores and cgroup record are the
     *  target's (recorded at initialize, kept after it exits), and GPU process
     *  attribution matches its PID only. 0 observes the caller. Default 0;
     *  other platforms reject nonzero. */
    OVPC_CONFIG_TARGET_PID = 1,
    OVPC_CONFIG_INT64_COUNT
} ovpc_config_int64_t;

typedef enum ovpc_config_uint64_t
{
    /** Per-metric decimation threshold, rounded to allocated capacity;
     *  0 keeps every sample. Default 0. See ovpc_config.max_samples.
     *  A value above UINT32_MAX is an invalid entry. */
    OVPC_CONFIG_MAX_SAMPLES = 0,
    /** Seconds between automatic exports to OVPC_CONFIG_AUTO_FLUSH_PATH.
     *  0 disables. See ovpc_set_auto_flush(). */
    OVPC_CONFIG_AUTO_FLUSH_SECONDS = 1,
    OVPC_CONFIG_UINT64_COUNT
} ovpc_config_uint64_t;

typedef enum ovpc_config_double_t
{
    /** Compatibility default for cheap sources, default 10.0. Explicit metric
     * rules override it and are not capped by it. */
    OVPC_CONFIG_SAMPLE_HZ = 0,
    /** Compatibility default for raw GPU clock-event and temperature metrics.
     *  Omitted: catalog defaults (2 Hz; expensive opt-in durations 1 Hz).
     *  An explicit value seeds a uniform rate, capped by SAMPLE_HZ; zero seeds
     *  disabled. Later metric rules may override either field. Must be finite
     *  and non-negative. Does not affect GPU utilization/memory/SM clock. */
    OVPC_CONFIG_GPU_TELEMETRY_HZ = 1,
    OVPC_CONFIG_DOUBLE_COUNT
} ovpc_config_double_t;

typedef enum ovpc_config_string_t
{
    /** Names this library or service; becomes the default NVTX domain. */
    OVPC_CONFIG_COMPONENT = 0,
    /** Where automatic flushes and ovpc_flush_now() write. Enables no
     *  periodic flush on its own. At most 511 bytes, without NUL; a longer
     *  path is an invalid entry. */
    OVPC_CONFIG_AUTO_FLUSH_PATH = 1,
    /** Enable/disable logical automatic metrics by name or '*' pattern.
     * Repeatable: defaults, then entries in order; last match wins.
     * Unknown/unmatched selectors are errors. See ovpc_metric_catalog_json.
     * Status/source-timestamp companions follow their selected parent. */
    OVPC_CONFIG_METRIC_ENABLE = 2,
    OVPC_CONFIG_METRIC_DISABLE = 3,
    /** Repeatable full GPU UUID or pci:domain:bus:device.function. */
    OVPC_CONFIG_GPU_DEVICE = 4,
    OVPC_CONFIG_STRING_COUNT
} ovpc_config_string_t;

typedef enum ovpc_config_blob_t
{
    /** One ovpc_metric_rule_t. Repeatable, in order with boolean metric rules.
     * The pointed-to rule and selector remain valid until initialize returns. */
    OVPC_CONFIG_METRIC_RULE = 0,
    OVPC_CONFIG_BLOB_COUNT
} ovpc_config_blob_t;

/** Fields supplied by a metric rule. Unspecified fields retain their value. */
typedef enum ovpc_metric_rule_field_t
{
    OVPC_METRIC_RULE_ENABLED = 1,
    OVPC_METRIC_RULE_HZ = 2
} ovpc_metric_rule_field_t;

typedef struct ovpc_metric_rule_t
{
    ovpc_string_t selector;
    uint32_t fields;
    bool enabled;
    /** Finite, positive, at most 1000 Hz. Does not implicitly enable a metric. */
    double hz;
} ovpc_metric_rule_t;

typedef struct ovpc_config_entry_t
{
    ovpc_config_key_type_t key_type;
    union
    {
        ovpc_config_bool_t bool_key;
        ovpc_config_int64_t int64_key;
        ovpc_config_uint64_t uint64_key;
        ovpc_config_double_t double_key;
        ovpc_config_string_t string_key;
        ovpc_config_blob_t blob_key;
    } key;
    union
    {
        bool bool_value;
        int64_t int_value;
        uint64_t uint_value;
        double double_value;
        ovpc_string_t string_value;
        struct
        {
            const void* data;
            size_t size;
        } blob_value;
    } value;
} ovpc_config_entry_t;

typedef struct ovpc_config_t
{
    const ovpc_config_entry_t* entries;
    size_t entry_count;
} ovpc_config_t;

/* The flat struct the first version shipped. Kept because the C++ and Python
 * wrappers build one and translate it, and because a caller who wants six
 * fields should not have to build an array to set them. */
typedef struct ovpc_config
{
    /* Set to sizeof(ovpc_config) by ovpc_config_default(). Identifies the
     * caller's existing prefix; this layout is frozen because of that
     * function's by-value ABI. Add options through ovpc_config_t keys. */
    uint32_t struct_size;

    /* Names this library or service. Becomes the default NVTX domain. */
    const char* component;

    /* Compatibility rate for fast metrics, including cgroup CPU. Slower
     * catalog rates are capped by this value; explicit metric rules override
     * these defaults and may request higher rates. */
    double sample_hz;

    int collect_gpu;       /* NVML at all                                  */
    int collect_gpm;       /* Opt-in GPM; falls back automatically where unsupported */
    int per_core_freq;     /* every core instead of min/mean/max           */

    /* -1 follows the profiler (NVTX only emits when one is attached),
     * 0 forces off, 1 forces on. */
    int nvtx;

    /* Per-metric decimation threshold. 0 keeps every sample. Capacity starts
     * at 256 and doubles; when full at or above this threshold, a series halves
     * itself in place and takes
     * every second sample from then on, so memory stops growing while the
     * series still spans the whole run at lower resolution -- what a
     * hundred-hour capture needs. min, max and the time-weighted mean are
     * accumulated on every sample and stay exact; percentiles are computed
     * from what was retained. */
    uint32_t max_samples;

    /* Every series the sampler records -- process CPU, memory, GPU utilisation
     * and VRAM, clocks, thread count, host headroom -- also plotted as an NVTX
     * counter in the component domain, under its metric name, while a profiler
     * is attached. -1 defers to OVPC_NVTX_COUNTERS in the environment, 0 is
     * off, 1 is on. Free without a profiler; with one, a few hundred NVTX
     * calls a second on the sampler thread and nothing on the application's.
     * Appended last so a caller built against the shorter struct still
     * matches by struct_size. */
    int nvtx_counters;
} ovpc_config;

/* Fill `cfg` with the defaults. `struct_size` is the caller's
 * sizeof(ovpc_config): the library fills the fields it knows within that size
 * and leaves the rest untouched, and records the size in cfg->struct_size so
 * ovpc_initialize_struct reads exactly the fields the caller has. This
 * supports existing shorter prefixes, but does not permit growing the layout:
 * ovpc_config_default() also returns it by value. New options use config keys.
 * Returns OVPC_API_ERROR_INVALID_ARGUMENT for a NULL pointer or a size smaller
 * than the first field. */
OVPC_API ovpc_result_t ovpc_config_init(ovpc_config* cfg, uint32_t struct_size);

/* Returns the defaults by value. Convenient, and the layout is frozen as a
 * consequence: a struct returned by value is copied by the caller's compiler
 * at the size it knows, so growing ovpc_config would misread across a version
 * boundary. New code, and both wrappers, use ovpc_config_init(); this stays
 * for source compatibility and is not going away. */
OVPC_API ovpc_config ovpc_config_default(void);

/* --------------------------------------------------------------- lifecycle */
/* Process-scoped and reference counted. Initialization prepares configuration,
 * source handles and metric registrations; it does not start collection.
 * The first caller's config wins. Later successful joins return
 * OVPC_API_ERROR_ALREADY_RUNNING and still acquire an initialization reference.
 * Each reference must be released with shutdown. The last shutdown stops any
 * remaining collection and frees resources.
 *
 * Collection references are independent: start_collection starts the single
 * sampler on 0->1; an already-active acquisition returns ALREADY_RUNNING and
 * must also be balanced with stop_collection. Only the final stop joins the
 * sampler. Stopped data remains exportable until the next 0->1 start clears
 * recording data and sessions, preserving registered metric handles. Callers
 * release their collection references before their initialization references.
 * Lifecycle calls from callbacks are refused without consuming references.
 *
 * The collector uses one process-wide instance without an instance handle.
 * Each caller shares the CPU, GPU, and process observations. */
/* Mirrors ovstage_initialize/ovrtx_initialize: a typed key/value list, NULL for
 * defaults. Unknown or malformed entries are rejected with
 * OVPC_API_ERROR_INVALID_ARGUMENT rather than skipped, so a typo in a key is a
 * failure and not a setting that silently did nothing. */
OVPC_API ovpc_result_t ovpc_initialize(const ovpc_config_t* cfg);

/* The flat-struct form, for a caller that just wants to set fields. */
OVPC_API ovpc_result_t ovpc_initialize_struct(const ovpc_config* cfg);
OVPC_API ovpc_result_t ovpc_shutdown(void);
OVPC_API ovpc_result_t ovpc_start_collection(void);
OVPC_API ovpc_result_t ovpc_stop_collection(void);
OVPC_API int ovpc_is_initialized(void);
OVPC_API int ovpc_is_collecting(void);
/* Compatibility spelling for is_collecting, not initialization liveness. */
OVPC_API int ovpc_is_running(void);

/* Monotonic seconds since initialization; 0 when uninitialized. Stop/start
 * preserves the initialization clock origin. */
OVPC_API double ovpc_now(void);
OVPC_API const char* ovpc_version(void);

/* Name the calling OS thread. Independent of initialization and collection.
 * name must be nonempty, NUL-terminated UTF-8. Invalid input leaves the name
 * unchanged. Linux retains the longest complete UTF-8 prefix within 15 bytes,
 * macOS within 63; Windows retains the full name. When NVTX is enabled, also send the full
 * name to the profiler. Call after initialization to request NVTX naming.
 * Returns INVALID_ARGUMENT for invalid UTF-8, OUT_OF_MEMORY for allocation
 * failure, or IO if the OS rejects the name. The caller owns name. */
OVPC_API ovpc_result_t ovpc_set_thread_name(const char* name);

/* Immutable selected observations. A snapshot owns its strings and JSON and
 * remains valid after collector shutdown; destroy it when finished. Latest
 * performs no source I/O. Fresh performs one selected acquisition without
 * history, callbacks or NVTX. CPU rates use a separate query interval; the
 * first query may be unavailable. While collecting, GPM values retain the
 * sampler's cached timestamp and fresh=0. Idle GPM queries never sleep for an
 * interval. Driver-provided cached timestamps remain diagnostic observations.
 * Permanently unsupported diagnostics retain their original time and fresh=0.
 * PID queries replace a current roster of up to 64 processes per device,
 * independently of history registration limits. Failed roster reads mark its
 * prior entries unavailable; successful empty reads remove them.
 * Capture requires initialization and is refused inside collector callbacks.
 * Names are physical catalog names, including selected diagnostic companions.
 */
typedef enum ovpc_snapshot_mode_t
{
    OVPC_SNAPSHOT_LATEST = 0,
    OVPC_SNAPSHOT_FRESH = 1
} ovpc_snapshot_mode_t;

typedef struct ovpc_observation_t
{
    const char* name;
    const char* unit;
    double value;       /* NaN when unavailable. */
    double timestamp;   /* Absolute ovpc_monotonic_seconds() clock; NaN if unavailable. */
    double age_seconds;
    int valid;
    int fresh;          /* Acquired by this capture, rather than returned cached. */
} ovpc_observation_t;

typedef struct ovpc_snapshot_t ovpc_snapshot_t;
OVPC_API ovpc_result_t ovpc_snapshot_capture(ovpc_snapshot_mode_t mode, ovpc_snapshot_t** out);
OVPC_API size_t ovpc_snapshot_count(const ovpc_snapshot_t* snapshot);
OVPC_API const ovpc_observation_t* ovpc_snapshot_at(const ovpc_snapshot_t* snapshot, size_t index);
OVPC_API double ovpc_snapshot_time(const ovpc_snapshot_t* snapshot);
OVPC_API const char* ovpc_snapshot_json(const ovpc_snapshot_t* snapshot);
OVPC_API void ovpc_snapshot_destroy(ovpc_snapshot_t* snapshot);

/* --------------------------------------------------------------- metrics */
/* Changes when a collector lifetime invalidates registrations. Raw integer
 * slots contain a bounded generation tag that rejects stale handles; this
 * does not refresh their registration. Cache this token beside a long-lived
 * slot and re-register when it changes before recording in a later lifetime.
 * The C++ and Python Counter wrappers perform this check. */
OVPC_API uint32_t ovpc_generation(void);

/* What a series' values are, written into every export as "kind" so a
 * consumer does not have to infer it from the name. The statistics that make
 * sense differ: the mean of a gauge is a mean; the mean of a counter is the
 * mean of a staircase and says only when the run was sampled. Fixed at
 * registration -- the first registration of a name wins. ABI: values are
 * stable, additions go before _COUNT. */
typedef enum ovpc_metric_kind_t
{
    /** A reading of something at an instant: memory, utilisation, a count. */
    OVPC_METRIC_GAUGE = 0,
    /** A running total since the process started; consume it as a delta. */
    OVPC_METRIC_COUNTER = 1,
    /** One elapsed time per sample: scope.*.duration_ms, rate.*.interval_ms. */
    OVPC_METRIC_DURATION = 2,
    OVPC_METRIC_KIND_COUNT
} ovpc_metric_kind_t;

/* Discover every logical automatic metric independently of host support.
 * JSON array: name, series template, unit, kind, default_enabled. Callable
 * before initialize; uses the same size/fill convention as ovpc_run_json.
 * GPU/PID/core instances share a logical selection. Explicit application
 * metrics, scopes, frame ticks and hardware metadata are outside this filter. */
OVPC_API size_t ovpc_metric_catalog_json(char* out, size_t capacity);

/* Resolve a name to an integer slot once; record by slot forever after.
 * Recording is an array append, no hashing and no allocation in steady state.
 * Returns a negative ovpc_status on failure. ovpc_metric registers a gauge;
 * ovpc_metric_typed names the kind. */
OVPC_API int32_t ovpc_metric(const char* name, const char* unit);
OVPC_API int32_t ovpc_metric_typed(const char* name, const char* unit, ovpc_metric_kind_t kind);
OVPC_API void ovpc_record(int32_t slot, double value);
OVPC_API void ovpc_record_at(int32_t slot, double value, double t);
OVPC_API double ovpc_last(int32_t slot);

/* ---------------------------------------------------------------- scopes */
/* A wall-clock span: recorded as scope.<name>.duration_ms and, under a
 * profiler, pushed as an NVTX range on the component domain. */
/* Scopes nest per thread: begin and end must pair on the same thread, in
 * last-in-first-out order, which is what an RAII guard and a `with` block
 * both do. Ending out of order unwinds to the named scope rather than
 * corrupting the stack. For spans that overlap or cross threads use the NVTX
 * start/end range pair below. */
/* `domain` 0 is the component domain named by ovpc_config.component; `color`
 * 0 lets the tool pick. */
/* `nvtx` non-zero also pushes an NVTX range for the scope, which is what the
 * wrappers pass by default: a scope is a span, and a span belongs on the
 * timeline. Pass 0 for a scope that should be timed but stay off the timeline
 * -- a hot inner scope whose range would swamp the capture, for instance.
 * The range is inert when NVTX is disabled. Returns 0 without
 * pushing a range if collection is inactive or the scope cannot be registered. */
OVPC_API uint64_t ovpc_scope_begin(uint32_t domain, const char* name, uint32_t color, int nvtx);
OVPC_API void ovpc_scope_end(uint64_t scope);
/* Same end operation, returning the exact recorded duration in seconds.
 * Returns NaN for an invalid token or a scope outside its recording. */
OVPC_API double ovpc_scope_end_elapsed(uint64_t scope);

/* An OV library has no frame of its own -- cadence belongs to the application
 * layer on top, so the application declares it. Publishes
 * rate.<name>.interval_ms from the second call onward. */
OVPC_API void ovpc_frame_tick(uint32_t domain, const char* name, uint32_t color);
/* The same tick for `count` frames at once: a presenter that learns of frame
 * arrivals once per UI frame may have several to report. The interval since
 * the previous tick is split evenly over `count` samples, so the series still
 * holds one sample per frame and its `hz` stays exact. `count` of 0 or 1 is
 * one frame; the cap is 4096. */
OVPC_API void ovpc_frame_tick_n(uint32_t domain, const char* name, uint32_t color, uint32_t count);

/* ---------------------------------------------------------- annotations */
/* A point in time, named and recorded into the run document with its
 * timestamp -- "the cache was dropped here", "the first frame landed here".
 * Sessions below mark a span; this marks an instant.
 *
 * Under a profiler it is also an NVTX marker, so the same instant shows on the
 * Nsight timeline. Returns OVPC_API_ERROR_FULL past the annotation limit.
 * `text` may be NULL. */
OVPC_API ovpc_result_t ovpc_annotate(const char* name, const char* text);

/* Free-form identity for the run document: which benchmark, which scene,
 * which build -- the facts a reader of the file alone needs and the machine
 * record cannot supply. Written as "metadata": {key: value} in run.v1. A key
 * set twice keeps the last value. Keys are at most 63 bytes, values 255;
 * longer ones are truncated. Returns OVPC_API_ERROR_FULL past 32 keys and
 * OVPC_API_ERROR_INVALID_ARGUMENT for an empty key. `value` may be NULL. */
OVPC_API ovpc_result_t ovpc_set_metadata(const char* key, const char* value);

/* ------------------------------------------------------------- cpu clock --
 * Cumulative CPU seconds for this process right now, read straight from the
 * kernel rather than from the sampled series. Take one at each measurement
 * edge and subtract them. Linux uses kernel ticks; Windows uses 100 ns units;
 * macOS uses getrusage() microseconds. This avoids adding the periodic
 * sampler's interval uncertainty.
 *
 * `children` counts reaped child processes, which is where a benchmark that
 * renders in worker processes spends most of its CPU. Any out-pointer may be
 * NULL. Windows fills children outputs with NaN (unsupported); Linux and macOS
 * report them. Works whether or not the collector is running. */
OVPC_API ovpc_result_t ovpc_read_cpu_seconds(double* user, double* system,
                                             double* children_user,
                                             double* children_system);

/* Whole-system cumulative CPU ticks, callable without initialization. Linux
 * sums the first eight /proc/stat CPU fields, excluding guest and guest_nice
 * because they are already included in user and nice. Idle includes idle+iowait.
 * Windows uses GetSystemTimes 100 ns ticks; idle has no Linux iowait component.
 * Hosts with multiple Windows processor groups report unavailable. macOS sums
 * Mach per-processor scheduler ticks, with no iowait component. Preserve
 * edges to compute interval busy = 1 - delta_idle / delta_total. Both outputs
 * are required and remain unchanged on failure. Independent of selection. */
OVPC_API ovpc_result_t ovpc_read_system_cpu(uint64_t* total, uint64_t* idle);

/* ------------------------------------------------- measurement sessions */
/* A named window. Export and summary accept a session id and then cover only
 * the samples inside it, which is how a harness measures one phase of a run
 * without stopping the sampler. Sessions may nest and may overlap.
 * Session id 0 means the whole run. Owner-thread NVTX ends remain valid across
 * stop/start even after recorded session data resets. They must follow stack
 * order; at most 256 pending NVTX sessions per thread are supported. */
OVPC_API uint64_t ovpc_session_begin(const char* name);
OVPC_API void ovpc_session_end(uint64_t session);

/* ------------------------------------------------------------------ NVTX */
/* NVTX emission is a no-op when its configured gate is off. The default gate
 * detects a profiler; NVTX_MODE can force it off or on. Domains are created
 * once and referenced by handle; 0 is the component domain. */
typedef enum ovpc_payload_type
{
    OVPC_PAYLOAD_NONE = 0,
    OVPC_PAYLOAD_I64 = 1,
    OVPC_PAYLOAD_U64 = 2,
    OVPC_PAYLOAD_F64 = 3
} ovpc_payload_type;

typedef struct ovpc_payload
{
    ovpc_payload_type type;
    union
    {
        int64_t i64;
        uint64_t u64;
        double f64;
    } value;
} ovpc_payload;

OVPC_API ovpc_payload ovpc_payload_none(void);
OVPC_API ovpc_payload ovpc_payload_i64(int64_t v);
OVPC_API ovpc_payload ovpc_payload_u64(uint64_t v);
OVPC_API ovpc_payload ovpc_payload_f64(double v);

/* Returns a domain handle. Reusing the same name returns the same handle.
 * Slots are zero-based and reset at initialization (component in slot zero).
 * Backend domains are cached by name until process exit so an in-flight call
 * cannot use a destroyed domain. Re-resolve slots after reinitialization. */
OVPC_API uint32_t ovpc_nvtx_domain(const char* name);
OVPC_API int ovpc_nvtx_enabled(void);

/* `color` is packed 0xAARRGGBB. 0 means unset, which leaves the choice to the
 * tool; ovpc_color() maps a name to the packed form. */
OVPC_API uint32_t ovpc_color(const char* name);

OVPC_API void ovpc_nvtx_mark(uint32_t domain, const char* message, ovpc_payload payload,
                           uint32_t color);
OVPC_API void ovpc_nvtx_range_push(uint32_t domain, const char* message, ovpc_payload payload,
                                 uint32_t color);
OVPC_API void ovpc_nvtx_range_pop(uint32_t domain);
/* start/end ranges may overlap and may cross threads, unlike push/pop. The
 * domain is passed again at the end because NVTX scopes a range id to its
 * domain, and carrying it in the handle would cost a lookup table. */
OVPC_API uint64_t ovpc_nvtx_range_start(uint32_t domain, const char* message, ovpc_payload payload,
                                      uint32_t color);
OVPC_API void ovpc_nvtx_range_end(uint32_t domain, uint64_t range);

/* A counter is a value sampled at a timestamp, which Nsight plots as its own
 * track under the domain -- not a marker carrying a number in its text.
 * Register once, then sample; the sample path never touches a string.
 * Returns 0 when disabled or registration is unavailable; sampling 0 is a no-op.
 * There is no colour here: nvtxCounterAttr_t carries none, so the tool owns
 * the track colour. */
OVPC_API uint64_t ovpc_nvtx_counter(uint32_t domain, const char* name, const char* unit);
OVPC_API void ovpc_nvtx_counter_sample(uint32_t domain, uint64_t counter, double value);

/* --------------------------------------------------------------- output */
/* All three write UTF-8 JSON. `buf` may be NULL to size the buffer first;
 * the return value is the length the document needs excluding the NUL, so a
 * caller allocates ret + 1. `session` selects a window, 0 the whole run. */
OVPC_API size_t ovpc_hardware_info_json(char* buf, size_t cap);
OVPC_API size_t ovpc_summary_json(char* buf, size_t cap, uint64_t session);
OVPC_API size_t ovpc_run_json(char* buf, size_t cap, uint64_t session);

/* Writes the same document ovpc_run_json() produces: hardware info, capability
 * record, session list, every series and the summary. */
OVPC_API int ovpc_export_json(const char* path, uint64_t session);

/* ------------------------------------------------------- automatic flush --
 * Writes the whole run document to `path` every `seconds`, so a run that dies
 * -- crash, OOM kill, someone's Ctrl-C -- still leaves everything up to the
 * last flush on disk. It is a durability feature, not a memory one: the samples
 * stay in memory afterwards and the file is rewritten in full each time.
 * Use ovpc_config.max_samples to bound memory.
 *
 * Each write owns a unique temporary beside `path` and renames it over it, so a
 * flush interrupted halfway leaves the previous complete document rather than
 * a truncated one. Concurrent flushes publish complete documents; the last
 * rename wins, which need not be the most recently captured snapshot.
 *
 * `path` is at most 511 bytes; a longer one returns
 * OVPC_API_ERROR_INVALID_ARGUMENT and changes nothing. `seconds` 0 disables
 * the schedule and keeps `path` for ovpc_flush_now(). Enabling costs one
 * export per interval; at 60 s and
 * a 10 Hz run that is well under a millisecond of the interval for the first
 * hour, and it grows with the run because the document does. */
OVPC_API ovpc_result_t ovpc_set_auto_flush(const char* path, uint64_t seconds);
/* Seconds currently configured, 0 when off. */
OVPC_API uint64_t ovpc_auto_flush_seconds(void);
/* Flush now, on the calling thread, without waiting for the interval.
 * Returns OVPC_API_ERROR_IO on a file creation, write, close or rename failure;
 * the previous target stays intact and the failed flush removes its temporary. */
OVPC_API ovpc_result_t ovpc_flush_now(void);


/* ================================================================= logging */
/* This release emits no log events. Delivery is synchronous on the emitting
 * thread rather than through a dispatcher thread, and a callback must not call
 * back into ovperf_collector. */
typedef enum ovpc_log_severity_t
{
    OVPC_LOG_VERBOSE = 0,
    OVPC_LOG_INFO,
    OVPC_LOG_WARNING,
    OVPC_LOG_ERROR,
    OVPC_LOG_NONE /* threshold sentinel: disables everything */
} ovpc_log_severity_t;

typedef struct ovpc_log_event_t
{
    ovpc_log_severity_t severity;
    ovpc_string_t message;
    ovpc_string_t channel;
    double timestamp;
} ovpc_log_event_t;

typedef void (*ovpc_log_callback_t)(const ovpc_log_event_t* event, void* user_data);

/* `threshold` drops anything less severe. A NULL callback disables delivery.
 * This release emits no log events, so a registered callback receives nothing.
 * A call's failure comes back through its return value and
 * ovpc_get_last_error(). An automatic flush's failure is not reported; call
 * ovpc_flush_now() to get a flush status. */
OVPC_API ovpc_result_t ovpc_set_log_callback(ovpc_log_severity_t threshold,
                                                     ovpc_log_callback_t callback,
                                                     void* user_data);
/* Delivery is synchronous, so nothing is ever queued. This exists to satisfy
 * the flush-on-shutdown contract and returns immediately. */
OVPC_API ovpc_result_t ovpc_flush_log(uint64_t timeout_ns);

/* =============================================================== telemetry */
/* The collector emits four metric-event types without an observability SDK.
 * A consumer can forward these events to its own observability system:
 *
 *   gauge     -- every value written by ovpc_record(), which includes every
 *                sampler reading (cpu, gpu, memory, io)
 *   histogram -- every completed scope, as its duration in ms
 *   span      -- every completed scope, with begin and end timestamps
 *   counter   -- every frame tick
 *
 * A callback runs inline on the thread that produced the value, which for
 * sampler readings is the sampler thread. Keep it short and do not call back
 * into ovperf_collector from it. */
typedef struct ovpc_label_t
{
    ovpc_string_t key;
    ovpc_string_t value;
} ovpc_label_t;

typedef struct ovpc_counter_event_t
{
    ovpc_string_t name;
    double delta;
    const ovpc_label_t* labels;
    size_t label_count;
    double timestamp;
} ovpc_counter_event_t;

typedef struct ovpc_gauge_event_t
{
    ovpc_string_t name;
    double value;
    const ovpc_label_t* labels;
    size_t label_count;
    double timestamp;
} ovpc_gauge_event_t;

typedef struct ovpc_histogram_event_t
{
    ovpc_string_t name;
    double sample;
    const ovpc_label_t* labels;
    size_t label_count;
    double timestamp;
} ovpc_histogram_event_t;

typedef struct ovpc_span_event_t
{
    ovpc_string_t name;
    uint64_t span_id;
    double start_ts;
    double end_ts;
    const ovpc_label_t* labels;
    size_t label_count;
} ovpc_span_event_t;

typedef void (*ovpc_counter_callback_t)(const ovpc_counter_event_t*, void* user_data);
typedef void (*ovpc_gauge_callback_t)(const ovpc_gauge_event_t*, void* user_data);
typedef void (*ovpc_histogram_callback_t)(const ovpc_histogram_event_t*, void* user_data);
typedef void (*ovpc_span_callback_t)(const ovpc_span_event_t*, void* user_data);

OVPC_API ovpc_result_t ovpc_set_counter_callback(ovpc_counter_callback_t cb, void* ud);
/* A callback runs on the thread that produced the event, synchronously. For
 * the built-in series that thread is the sampler, so a callback that blocks
 * delays the next sample by however long it blocked -- 300 ms of sleep at 5 Hz
 * costs a tick and a half, and it shows up in the series as a gap, not as an
 * error. Do the cheap thing here and hand anything slow to your own queue. */
OVPC_API ovpc_result_t ovpc_set_gauge_callback(ovpc_gauge_callback_t cb, void* ud);
OVPC_API ovpc_result_t ovpc_set_histogram_callback(ovpc_histogram_callback_t cb,
                                                           void* ud);
OVPC_API ovpc_result_t ovpc_set_span_callback(ovpc_span_callback_t cb, void* ud);

/* Global off switch, hot-path safe: one relaxed load in front of every emit. */
OVPC_API ovpc_result_t ovpc_set_metrics_enabled(int enabled);
OVPC_API int ovpc_metrics_enabled(void);

/* Emit only metrics whose name starts with `prefix`. NULL or "" clears the
 * filter. The string is copied. */
OVPC_API ovpc_result_t ovpc_set_metrics_filter(const char* prefix);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* OVPC_H */
