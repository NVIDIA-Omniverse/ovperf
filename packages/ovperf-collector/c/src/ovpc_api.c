/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 *
 * The Omniverse-library conformant surface: status and error reporting,
 * reference-counted process lifecycle, the log callback, and the four
 * metric-event callbacks.
 *
 * This is a thin layer over the collector in ovpc_core.c. It exists because
 * the API's shapes -- a status-only result struct, a thread-local last error,
 * a reference-counted initialize -- are conventions about the boundary, not
 * about how the sampler works. Keeping them here means the sampler never has
 * to care which convention it is dressed in.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ovpc_internal.h"

#include <math.h>
#include <limits.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

/* ------------------------------------------------------------ last error --
 *
 * Thread local: the contract is the detail of "the most recent failing call",
 * and two threads failing at once must not overwrite each other's answer.
 */
#define OVPC_ERROR_MAX 512
static _Thread_local char g_error[OVPC_ERROR_MAX];
static _Thread_local size_t g_error_len = 0;

void ovpc_set_error(const char* message)
{
    const int n = snprintf(g_error, sizeof g_error, "%s", message);
    if (n < 0)
    {
        g_error_len = 0;
        return;
    }
    g_error_len = (size_t)n < sizeof g_error ? (size_t)n : sizeof g_error - 1;
}

ovpc_string_t ovpc_get_last_error(void)
{
    ovpc_string_t s;
    /* Returns are NUL terminated by contract, which snprintf already
     * guarantees; { NULL, 0 } means there is no message. */
    s.ptr = g_error_len ? g_error : NULL;
    s.length = g_error_len;
    return s;
}

void ovpc_get_version(uint32_t* major, uint32_t* minor, uint32_t* patch)
{
    if (major)
    {
        *major = OVPC_VERSION_MAJOR;
    }
    if (minor)
    {
        *minor = OVPC_VERSION_MINOR;
    }
    if (patch)
    {
        *patch = OVPC_VERSION_PATCH;
    }
}

static ovpc_result_t result(ovpc_api_status_t s)
{
    ovpc_result_t r;
    r.status = s;
    return r;
}

/* Maps the collector's own codes onto the library-wide status type. */
static ovpc_api_status_t from_status(int rc)
{
    switch (rc)
    {
    case OVPC_OK:
        return OVPC_API_SUCCESS;
    case OVPC_ERR_ALREADY_RUNNING:
        return OVPC_API_ERROR_ALREADY_RUNNING;
    case OVPC_ERR_NOT_RUNNING:
        return OVPC_API_ERROR_NOT_RUNNING;
    case OVPC_ERR_INVALID:
        return OVPC_API_ERROR_INVALID_ARGUMENT;
    case OVPC_ERR_IO:
        return OVPC_API_ERROR_IO;
    case OVPC_ERR_NOMEM:
        return OVPC_API_ERROR_OUT_OF_MEMORY;
    case OVPC_ERR_FULL:
        return OVPC_API_ERROR_FULL;
    default:
        return OVPC_API_ERROR;
    }
}

/* ------------------------------------------------------------- lifecycle --
 *
 * Reference counted so two OV libraries in one process can both hold the
 * collector open. The lock is held across start and stop, not just across the
 * counter, so a shutdown racing an initialize cannot stop a sampler another
 * thread is in the middle of starting.
 */
static pthread_mutex_t g_ref_lock = OVPC_LIFECYCLE_MUTEX_INITIALIZER;
static int g_refs = 0;
static int g_collection_refs = 0;

/* A standalone hardware probe can load NVML, whose initialization/teardown
 * may fork. Share the recursive lifecycle reference lock so fork cannot
 * inherit a private probe mutex held by a vanished thread, and keep the
 * ordering identical to initialized GPU ownership. */
void ovpc_api_probe_begin(void)
{
#ifdef __APPLE__
    ovpc_ioreport_preload(); /* before any collector lock; see its declaration */
#endif
    pthread_mutex_lock(&g_ref_lock);
}

void ovpc_api_probe_end(void)
{
    pthread_mutex_unlock(&g_ref_lock);
}

/* The core hands a forked child a stopped collector (ovpc_core.c, atfork), but
 * this count is copied as-is, so the child would see references to a sampler
 * that does not exist: initialize() would "join" nothing and shutdown() would
 * stop nothing. The core's own flag is the truth; the count follows it. */
static void reconcile_refs_locked(void)
{
    if (g_refs > 0 && !ovpc_is_initialized())
    {
        g_refs = 0;
        g_collection_refs = 0;
    }
}

/* The reference lock is held by a thread stopping the collector for as long as
 * the stop takes, and a stop joins the sampler thread. A lifecycle call from
 * the sampler thread -- from inside a telemetry callback -- would therefore
 * wait on a lock whose holder is waiting on it. Refused before the lock, on
 * both entry points, so the failure is a status and not a hang. */
static bool refuse_from_guarded_thread(const char* who)
{
    if (!ovpc_core_on_guarded_thread())
    {
        return false;
    }
    char message[OVPC_ERROR_MAX];
    snprintf(message, sizeof message,
             "%s: not allowed from inside a collector callback or the sampler thread", who);
    ovpc_set_error(message);
    return true;
}

static ovpc_result_t initialize_impl(const ovpc_config* cfg, double gpu_telemetry_hz,
                                     const ovpc_metric_selection* selection, int64_t target_pid,
                                     const char* flush_path, uint64_t flush_seconds)
{
    if (refuse_from_guarded_thread("ovpc_initialize"))
    {
        return result(OVPC_API_ERROR_INVALID_ARGUMENT);
    }
#ifdef __APPLE__
    ovpc_ioreport_preload(); /* before any collector lock; see its declaration */
#endif
    pthread_mutex_lock(&g_ref_lock);
    reconcile_refs_locked();
    if (g_refs > 0)
    {
        /* One sampler observes one process; joining cannot change which. No
         * target means the caller itself, so it conflicts with a sampler that
         * observes another process rather than receiving that process's data. */
        if (!ovpc_proc_observes(target_pid))
        {
            pthread_mutex_unlock(&g_ref_lock);
            ovpc_set_error("ovpc_initialize: conflicting target process");
            return result(OVPC_API_ERROR_INVALID_ARGUMENT);
        }
        if (selection && selection->device_count && !ovpc_core_gpu_selection_matches(selection))
        {
            pthread_mutex_unlock(&g_ref_lock);
            ovpc_set_error("ovpc_initialize: conflicting GPU device selection");
            return result(OVPC_API_ERROR_INVALID_ARGUMENT);
        }
        if (g_refs == INT_MAX)
        {
            pthread_mutex_unlock(&g_ref_lock);
            ovpc_set_error("ovpc_initialize: reference limit reached");
            return result(OVPC_API_ERROR_FULL);
        }
        /* Joining an existing run. The caller's config is deliberately
         * ignored: there is one sampler and it already has a period. */
        ++g_refs;
        pthread_mutex_unlock(&g_ref_lock);
        return result(OVPC_API_ERROR_ALREADY_RUNNING);
    }
    ovpc_set_error("");
    if (!ovpc_proc_set_target(target_pid))
    {
        pthread_mutex_unlock(&g_ref_lock);
        ovpc_set_error("ovpc_initialize: target process is not observable on this platform");
        return result(OVPC_API_ERROR_INVALID_ARGUMENT);
    }
    const int rc = ovpc_core_initialize(cfg, gpu_telemetry_hz, selection);
    if (rc != OVPC_OK)
    {
        ovpc_proc_set_target(0);
        pthread_mutex_unlock(&g_ref_lock);
        if (!ovpc_get_last_error().length)
        {
            char message[OVPC_ERROR_MAX];
            snprintf(message, sizeof message, "ovpc_initialize: collector would not start (code %d)", rc);
            ovpc_set_error(message);
        }
        return result(from_status(rc));
    }
    g_refs = 1;
    /* Configuration belongs to this initialization, so finish applying it
     * before a shutdown or another lifecycle client can acquire the lock. */
    /* A path with no interval is kept for ovpc_flush_now(). */
    if (flush_path && *flush_path)
        ovpc_set_auto_flush(flush_path, flush_seconds);
    pthread_mutex_unlock(&g_ref_lock);
    return result(OVPC_API_SUCCESS);
}

ovpc_result_t ovpc_initialize_struct(const ovpc_config* cfg)
{
    /* The by-value flat configuration ABI is frozen. New options use the
     * extensible key/value surface; existing callers get native defaults. */
    return initialize_impl(cfg, -1.0, NULL, 0, NULL, 0);
}

/* Translates the key/value list onto the flat struct the core takes. Keeping
 * the translation here rather than in the core means the sampler never learns
 * about config entries, and a new key is one case label. */
typedef struct ovpc_init_options
{
    ovpc_config flat;
    double gpu_telemetry_hz;
    int64_t target_pid; /* Omitted: observe the caller. */
    /* The core copies these strings during initialization. Keep their storage
     * in the caller's frame until initialize_impl returns. */
    char component[OVPC_NAME_MAX];
    char flush_path[OVPC_FLUSH_PATH_MAX];
    uint64_t flush_seconds;
} ovpc_init_options;

static bool read_bool_config(ovpc_config* flat, const ovpc_config_entry_t* e)
{
    switch (e->key.bool_key)
    {
    case OVPC_CONFIG_COLLECT_GPU:
        flat->collect_gpu = e->value.bool_value;
        return true;
    case OVPC_CONFIG_COLLECT_GPM:
        flat->collect_gpm = e->value.bool_value;
        return true;
    case OVPC_CONFIG_PER_CORE_FREQ:
        flat->per_core_freq = e->value.bool_value;
        return true;
    case OVPC_CONFIG_NVTX_COUNTERS:
        flat->nvtx_counters = e->value.bool_value;
        return true;
    default:
        return false;
    }
}

static bool read_uint64_config(ovpc_init_options* options, const ovpc_config_entry_t* e)
{
    switch (e->key.uint64_key)
    {
    case OVPC_CONFIG_MAX_SAMPLES:
        /* The threshold is 32 bits wide. A larger request would wrap, and
         * 2^32 would wrap to 0, which keeps every sample. */
        if (e->value.uint_value > UINT32_MAX) return false;
        options->flat.max_samples = (uint32_t)e->value.uint_value;
        return true;
    case OVPC_CONFIG_AUTO_FLUSH_SECONDS:
        options->flush_seconds = e->value.uint_value;
        return true;
    default:
        return false;
    }
}

static bool read_double_config(ovpc_init_options* options, const ovpc_config_entry_t* e)
{
    switch (e->key.double_key)
    {
    case OVPC_CONFIG_SAMPLE_HZ:
        options->flat.sample_hz = e->value.double_value;
        return true;
    case OVPC_CONFIG_GPU_TELEMETRY_HZ:
        options->gpu_telemetry_hz = e->value.double_value;
        return isfinite(options->gpu_telemetry_hz) && options->gpu_telemetry_hz >= 0.0;
    default:
        return false;
    }
}

static bool read_string_config(ovpc_init_options* options, const ovpc_config_entry_t* e)
{
    switch (e->key.string_key)
    {
    case OVPC_CONFIG_COMPONENT:
        if (!e->value.string_value.ptr)
        {
            return false;
        }
        snprintf(options->component, sizeof options->component, "%.*s",
                 (int)e->value.string_value.length, e->value.string_value.ptr);
        options->flat.component = options->component;
        return true;
    case OVPC_CONFIG_AUTO_FLUSH_PATH:
        /* A path that does not fit, or that a NUL would cut short, names
         * another file than the one requested. */
        if (!e->value.string_value.ptr || e->value.string_value.length >= sizeof options->flush_path ||
            memchr(e->value.string_value.ptr, 0, e->value.string_value.length))
        {
            return false;
        }
        snprintf(options->flush_path, sizeof options->flush_path, "%.*s",
                 (int)e->value.string_value.length, e->value.string_value.ptr);
        return true;
    case OVPC_CONFIG_GPU_DEVICE:
    case OVPC_CONFIG_METRIC_ENABLE:
    case OVPC_CONFIG_METRIC_DISABLE:
        /* Apply after legacy defaults, independently of where PER_CORE_FREQ
         * appears in this entry list. */
        return true;
    default:
        return false;
    }
}

static bool read_config_entry(ovpc_init_options* options, const ovpc_config_entry_t* e)
{
    switch (e->key_type)
    {
    case OVPC_CONFIG_KEY_TYPE_BOOL:
        return read_bool_config(&options->flat, e);
    case OVPC_CONFIG_KEY_TYPE_INT64:
        switch (e->key.int64_key)
        {
        case OVPC_CONFIG_NVTX_MODE:
            options->flat.nvtx = (int)e->value.int_value;
            return true;
        case OVPC_CONFIG_TARGET_PID:
            options->target_pid = e->value.int_value;
            return e->value.int_value >= 0 && e->value.int_value <= INT_MAX;
        default:
            return false;
        }
    case OVPC_CONFIG_KEY_TYPE_UINT64:
        return read_uint64_config(options, e);
    case OVPC_CONFIG_KEY_TYPE_DOUBLE:
        return read_double_config(options, e);
    case OVPC_CONFIG_KEY_TYPE_STRING:
        return read_string_config(options, e);
    case OVPC_CONFIG_KEY_TYPE_BLOB:
        return e->key.blob_key == OVPC_CONFIG_METRIC_RULE && e->value.blob_value.data &&
               e->value.blob_value.size == sizeof(ovpc_metric_rule_t);
    default:
        return false;
    }
}

static bool read_config_entries(ovpc_init_options* options, const ovpc_config_t* cfg)
{
    if (!cfg) return true;
    if (cfg->entry_count && !cfg->entries) return false;
    for (size_t i = 0; i < cfg->entry_count; ++i)
    {
        if (!read_config_entry(options, &cfg->entries[i])) return false;
    }
    return true;
}

static bool read_gpu_device(ovpc_metric_selection* selection, ovpc_string_t value, bool collect_gpu)
{
    if (!collect_gpu || !value.ptr || !value.length || value.length >= 96 ||
        selection->device_count >= 16 || memchr(value.ptr, 0, value.length))
    {
        return false;
    }
    char* target = selection->devices[selection->device_count++];
    memcpy(target, value.ptr, value.length);
    target[value.length] = 0;
    return ovpc_gpu_selector_valid(target);
}

static const char* read_metric_entry(ovpc_metric_selection* selection,
                                     const ovpc_config_entry_t* e, bool collect_gpu)
{
    if (e->key_type == OVPC_CONFIG_KEY_TYPE_BLOB)
    {
        ovpc_metric_rule_t rule;
        memcpy(&rule, e->value.blob_value.data, sizeof rule);
        if (!ovpc_metrics_apply_rule(selection, &rule))
        {
            return "ovpc_initialize: invalid metric selector, fields or hz (must be finite and 0 < hz <= 1000)";
        }
        return NULL;
    }
    if (e->key_type != OVPC_CONFIG_KEY_TYPE_STRING) return NULL;
    if (e->key.string_key == OVPC_CONFIG_GPU_DEVICE)
    {
        if (!read_gpu_device(selection, e->value.string_value, collect_gpu))
        {
            return "ovpc_initialize: unknown or malformed config entry";
        }
        return NULL;
    }
    if (e->key.string_key != OVPC_CONFIG_METRIC_ENABLE &&
        e->key.string_key != OVPC_CONFIG_METRIC_DISABLE) return NULL;
    if (!ovpc_metrics_apply(selection, e->value.string_value,
                            e->key.string_key == OVPC_CONFIG_METRIC_ENABLE))
    {
        return "ovpc_initialize: unknown, unmatched or malformed metric selector";
    }
    return NULL;
}

static const char* read_metric_entries(ovpc_metric_selection* selection,
                                       const ovpc_config_t* cfg, bool collect_gpu)
{
    if (!cfg) return NULL;
    for (size_t i = 0; i < cfg->entry_count; ++i)
    {
        const char* error = read_metric_entry(selection, &cfg->entries[i], collect_gpu);
        if (error) return error;
    }
    return NULL;
}

ovpc_result_t ovpc_initialize(const ovpc_config_t* cfg)
{
    ovpc_init_options options = {
        .flat = ovpc_config_default(),
        .gpu_telemetry_hz = -1.0, /* Omitted: per-metric catalog defaults. */
    };
    if (!read_config_entries(&options, cfg))
    {
        ovpc_set_error("ovpc_initialize: unknown or malformed config entry");
        return result(OVPC_API_ERROR_INVALID_ARGUMENT);
    }

    ovpc_metric_selection selection;
    ovpc_metrics_defaults(&selection, options.flat.per_core_freq != 0);
    ovpc_metrics_legacy_rates(&selection, options.flat.sample_hz, options.gpu_telemetry_hz);
    const char* error = read_metric_entries(&selection, cfg, options.flat.collect_gpu != 0);
    if (error)
    {
        ovpc_set_error(error);
        return result(OVPC_API_ERROR_INVALID_ARGUMENT);
    }
    return initialize_impl(&options.flat, options.gpu_telemetry_hz, &selection, options.target_pid,
                           options.flush_path, options.flush_seconds);
}

ovpc_result_t ovpc_shutdown(void)
{
    if (refuse_from_guarded_thread("ovpc_shutdown"))
    {
        return result(OVPC_API_ERROR_INVALID_ARGUMENT);
    }
    pthread_mutex_lock(&g_ref_lock);
    reconcile_refs_locked();
    if (g_refs <= 0)
    {
        pthread_mutex_unlock(&g_ref_lock);
        ovpc_set_error("ovpc_shutdown: no outstanding reference");
        return result(OVPC_API_ERROR_NOT_RUNNING);
    }
    if (g_refs > 1)
    {
        /* Another library still holds it. Stopping here would take the
         * sampler out from under them. */
        --g_refs;
        pthread_mutex_unlock(&g_ref_lock);
        return result(OVPC_API_SUCCESS);
    }
    const int rc = ovpc_core_shutdown();
    if (rc != OVPC_OK)
    {
        /* Refused (the core keeps its own guarded-thread check). The reference
         * is still outstanding and the collector still running; the core has
         * set the error text. */
        pthread_mutex_unlock(&g_ref_lock);
        return result(from_status(rc));
    }
    g_refs = 0;
    g_collection_refs = 0;
    ovpc_proc_set_target(0);
    pthread_mutex_unlock(&g_ref_lock);
    return result(OVPC_API_SUCCESS);
}

ovpc_result_t ovpc_start_collection(void)
{
    if (refuse_from_guarded_thread("ovpc_start_collection"))
        return result(OVPC_API_ERROR_INVALID_ARGUMENT);
    pthread_mutex_lock(&g_ref_lock);
    reconcile_refs_locked();
    if (!g_refs)
    {
        pthread_mutex_unlock(&g_ref_lock);
        ovpc_set_error("ovpc_start_collection: collector is not initialized");
        return result(OVPC_API_ERROR_NOT_RUNNING);
    }
    if (g_collection_refs == INT_MAX)
    {
        pthread_mutex_unlock(&g_ref_lock);
        ovpc_set_error("ovpc_start_collection: reference limit reached");
        return result(OVPC_API_ERROR_FULL);
    }
    if (g_collection_refs > 0)
    {
        ++g_collection_refs;
        pthread_mutex_unlock(&g_ref_lock);
        return result(OVPC_API_ERROR_ALREADY_RUNNING);
    }
    const int rc = ovpc_core_start();
    if (rc == OVPC_OK) g_collection_refs = 1;
    else
    {
        char message[OVPC_ERROR_MAX];
        snprintf(message, sizeof message, "ovpc_start_collection: sampler would not start (code %d)", rc);
        ovpc_set_error(message);
    }
    pthread_mutex_unlock(&g_ref_lock);
    return result(from_status(rc));
}

ovpc_result_t ovpc_stop_collection(void)
{
    if (refuse_from_guarded_thread("ovpc_stop_collection"))
        return result(OVPC_API_ERROR_INVALID_ARGUMENT);
    pthread_mutex_lock(&g_ref_lock);
    reconcile_refs_locked();
    if (!g_collection_refs)
    {
        pthread_mutex_unlock(&g_ref_lock);
        ovpc_set_error("ovpc_stop_collection: no outstanding collection reference");
        return result(OVPC_API_ERROR_NOT_RUNNING);
    }
    if (g_collection_refs > 1)
    {
        --g_collection_refs;
        pthread_mutex_unlock(&g_ref_lock);
        return result(OVPC_API_SUCCESS);
    }
    const int rc = ovpc_core_stop();
    if (rc == OVPC_OK) g_collection_refs = 0;
    pthread_mutex_unlock(&g_ref_lock);
    return result(from_status(rc));
}

/* ---------------------------------------------------------------- logging */
static atomic_int g_log_threshold = OVPC_LOG_NONE;
static ovpc_log_callback_t g_log_cb = NULL;
static void* g_log_ud = NULL;
static pthread_mutex_t g_log_lock = PTHREAD_MUTEX_INITIALIZER;

ovpc_result_t ovpc_set_log_callback(ovpc_log_severity_t threshold,
                                          ovpc_log_callback_t callback,
                                          void* user_data)
{
    pthread_mutex_lock(&g_log_lock);
    g_log_cb = callback;
    g_log_ud = user_data;
    atomic_store_explicit(&g_log_threshold,
                          callback ? (int)threshold : (int)OVPC_LOG_NONE,
                          memory_order_release);
    pthread_mutex_unlock(&g_log_lock);
    return result(OVPC_API_SUCCESS);
}

ovpc_result_t ovpc_flush_log(uint64_t timeout_ns)
{
    (void)timeout_ns; /* delivery is synchronous: nothing is ever queued */
    return result(OVPC_API_SUCCESS);
}

/* c:S5813: callers supply valid NUL-terminated C strings under the public API
 * contract (docs/native-api.md), or NULL. No buffer capacity is available
 * here. Callback views preserve the complete text and its terminator,
 * including frame labels longer than 4 KiB (see the string_bounds/frame_labels
 * tests). Revisit this if a caller can supply a raw byte buffer. */
static ovpc_string_t view(const char* s)
{
    ovpc_string_t v;
    v.ptr = s;
    v.length = s ? strlen(s) : 0; // NOSONAR: c:S5813 - NUL-terminated input contract; NULL handled.
    return v;
}

/* Gauge, histogram and span names come from fixed-size registry storage or a
 * same-sized local copy. Their existing limit is OVPC_NAME_MAX - 1 bytes. */
static ovpc_string_t metric_name_view(const char* s)
{
    ovpc_string_t v;
    v.ptr = s;
    v.length = ovpc_bounded_strlen(s, OVPC_NAME_MAX);
    return v;
}

void ovpc_log_emit(ovpc_log_severity_t sev, const char* channel, const char* message)
{
    if ((int)sev < atomic_load_explicit(&g_log_threshold, memory_order_acquire))
    {
        return;
    }
    pthread_mutex_lock(&g_log_lock);
    ovpc_log_callback_t cb = g_log_cb;
    void* ud = g_log_ud;
    pthread_mutex_unlock(&g_log_lock);
    if (!cb)
    {
        return;
    }
    ovpc_log_event_t e;
    e.severity = sev;
    e.message = view(message);
    e.channel = view(channel);
    e.timestamp = ovpc_now();
    cb(&e, ud);
}

/* -------------------------------------------------------------- telemetry --
 *
 * One relaxed load gates every emit, so a build with nothing subscribed pays a
 * predicted branch on the record path and nothing else.
 */
static atomic_bool g_metrics_on = true;
static atomic_bool g_any_cb = false;

static ovpc_counter_callback_t g_counter_cb = NULL;
static ovpc_gauge_callback_t g_gauge_cb = NULL;
static ovpc_histogram_callback_t g_hist_cb = NULL;
static ovpc_span_callback_t g_span_cb = NULL;
static void* g_counter_ud = NULL;
static void* g_gauge_ud = NULL;
static void* g_hist_ud = NULL;
static void* g_span_ud = NULL;
static char g_filter[OVPC_NAME_MAX];
static size_t g_filter_len = 0;
static pthread_mutex_t g_tel_lock = PTHREAD_MUTEX_INITIALIZER;

static void refresh_any_cb(void)
{
    atomic_store_explicit(&g_any_cb,
                          g_counter_cb || g_gauge_cb || g_hist_cb || g_span_cb,
                          memory_order_release);
}

#define SET_CB(field, ud_field, type)                                                             \
    pthread_mutex_lock(&g_tel_lock);                                                              \
    field = cb;                                                                                   \
    ud_field = ud;                                                                                \
    refresh_any_cb();                                                                             \
    pthread_mutex_unlock(&g_tel_lock);                                                            \
    return result(OVPC_API_SUCCESS)

ovpc_result_t ovpc_set_counter_callback(ovpc_counter_callback_t cb, void* ud)
{
    SET_CB(g_counter_cb, g_counter_ud, counter);
}
ovpc_result_t ovpc_set_gauge_callback(ovpc_gauge_callback_t cb, void* ud)
{
    SET_CB(g_gauge_cb, g_gauge_ud, gauge);
}
ovpc_result_t ovpc_set_histogram_callback(ovpc_histogram_callback_t cb, void* ud)
{
    SET_CB(g_hist_cb, g_hist_ud, histogram);
}
ovpc_result_t ovpc_set_span_callback(ovpc_span_callback_t cb, void* ud)
{
    SET_CB(g_span_cb, g_span_ud, span);
}
#undef SET_CB

ovpc_result_t ovpc_set_metrics_enabled(int enabled)
{
    atomic_store_explicit(&g_metrics_on, enabled != 0, memory_order_release);
    return result(OVPC_API_SUCCESS);
}

int ovpc_metrics_enabled(void)
{
    return atomic_load_explicit(&g_metrics_on, memory_order_acquire) ? 1 : 0;
}

ovpc_result_t ovpc_set_metrics_filter(const char* prefix)
{
    pthread_mutex_lock(&g_tel_lock);
    if (!prefix || !*prefix)
    {
        g_filter_len = 0;
        g_filter[0] = '\0';
    }
    else
    {
        g_filter_len = ovpc_bounded_strlen(prefix, sizeof g_filter - 1);
        memcpy(g_filter, prefix, g_filter_len);
        g_filter[g_filter_len] = '\0';
    }
    pthread_mutex_unlock(&g_tel_lock);
    return result(OVPC_API_SUCCESS);
}

/* True when this name should be emitted. Called with the telemetry lock held. */
static bool passes_filter(const char* name)
{
    return g_filter_len == 0 || (name && strncmp(name, g_filter, g_filter_len) == 0);
}

static bool emitting(void)
{
    return atomic_load_explicit(&g_any_cb, memory_order_acquire) &&
           atomic_load_explicit(&g_metrics_on, memory_order_acquire);
}

void ovpc_emit_gauge(const char* name, double value, double t)
{
    if (!emitting())
    {
        return;
    }
    pthread_mutex_lock(&g_tel_lock);
    ovpc_gauge_callback_t cb = g_gauge_cb;
    void* ud = g_gauge_ud;
    const bool ok = cb && passes_filter(name);
    pthread_mutex_unlock(&g_tel_lock);
    if (!ok)
    {
        return;
    }
    ovpc_gauge_event_t e;
    memset(&e, 0, sizeof e);
    e.name = metric_name_view(name);
    e.value = value;
    e.timestamp = t;
    cb(&e, ud);
}

void ovpc_emit_histogram(const char* name, double sample, double t)
{
    if (!emitting())
    {
        return;
    }
    pthread_mutex_lock(&g_tel_lock);
    ovpc_histogram_callback_t cb = g_hist_cb;
    void* ud = g_hist_ud;
    const bool ok = cb && passes_filter(name);
    pthread_mutex_unlock(&g_tel_lock);
    if (!ok)
    {
        return;
    }
    ovpc_histogram_event_t e;
    memset(&e, 0, sizeof e);
    e.name = metric_name_view(name);
    e.sample = sample;
    e.timestamp = t;
    cb(&e, ud);
}

void ovpc_emit_span(const char* name, uint64_t span_id, double t0, double t1)
{
    if (!emitting())
    {
        return;
    }
    pthread_mutex_lock(&g_tel_lock);
    ovpc_span_callback_t cb = g_span_cb;
    void* ud = g_span_ud;
    const bool ok = cb && passes_filter(name);
    pthread_mutex_unlock(&g_tel_lock);
    if (!ok)
    {
        return;
    }
    ovpc_span_event_t e;
    memset(&e, 0, sizeof e);
    e.name = metric_name_view(name);
    e.span_id = span_id;
    e.start_ts = t0;
    e.end_ts = t1;
    cb(&e, ud);
}

void ovpc_emit_counter(const char* name, double delta, double t)
{
    if (!emitting())
    {
        return;
    }
    pthread_mutex_lock(&g_tel_lock);
    ovpc_counter_callback_t cb = g_counter_cb;
    void* ud = g_counter_ud;
    const bool ok = cb && passes_filter(name);
    pthread_mutex_unlock(&g_tel_lock);
    if (!ok)
    {
        return;
    }
    ovpc_counter_event_t e;
    memset(&e, 0, sizeof e);
    e.name = view(name);
    e.delta = delta;
    e.timestamp = t;
    cb(&e, ud);
}

/* Reference lock -> core lifecycle lock -> callback locks. NVML can fork with
 * the first two already held, so both fork paths must use that same order.
 * A child cannot inherit references or a mutex held by a vanished caller.
 * Callback pointers remain the child's own copy. */
void ovpc_api_fork_prepare(void)
{
    pthread_mutex_lock(&g_ref_lock);
}

void ovpc_api_fork_callbacks_prepare(void)
{
    pthread_mutex_lock(&g_log_lock);
    pthread_mutex_lock(&g_tel_lock);
}

void ovpc_api_fork_callbacks_parent(void)
{
    pthread_mutex_unlock(&g_tel_lock);
    pthread_mutex_unlock(&g_log_lock);
}

void ovpc_api_fork_parent(void)
{
    pthread_mutex_unlock(&g_ref_lock);
}

void ovpc_api_fork_child(void)
{
    g_refs = g_collection_refs = 0;
    ovpc_proc_fork_child();
    ovpc_lifecycle_mutex_init(&g_ref_lock);
    /* Prepare acquired these non-recursive locks on the surviving thread.
     * Release them as in the parent, rather than reinitializing held mutexes. */
    ovpc_api_fork_callbacks_parent();
}
