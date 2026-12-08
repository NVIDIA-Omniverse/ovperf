/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 *
 * Lifecycle, the sampling thread, and serialisation.
 *
 * One thread, one tick, per-family periods. Cheap sources run every tick;
 * anything costing more than ~100 us runs slower. A uniform loop would be
 * paced by its slowest read, which can be hundreds of times its fastest.
 */

#define _GNU_SOURCE

#include "ovpc_internal.h"
#include <ovperf_collector/ovperf_timing.h>

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <strings.h>
#endif
#include <time.h>


#define OVPC_STRINGIFY_IMPL(value) #value
#define OVPC_STRINGIFY(value) OVPC_STRINGIFY_IMPL(value)
#define OVPC_VERSION_STRING OVPC_STRINGIFY(OVPC_VERSION_MAJOR) "." \
    OVPC_STRINGIFY(OVPC_VERSION_MINOR) "." OVPC_STRINGIFY(OVPC_VERSION_PATCH)

/* Descendant discovery walks /proc/<pid>/task/<tid>/children for every
 * thread in the tree. Once a second finds a worker well within its first
 * frame; a session boundary refreshes on demand. */
#define TREE_PERIOD_S 1.0

#define MAX_TICKS 32
#define MAX_GPU_PROCS 64
#define SCOPE_DEPTH 64

typedef struct
{
    double value;
    double timestamp;
    bool valid;
} observation_cache;

typedef struct
{
    uint32_t pid;
    observation_cache value;
} gpu_process_observation;

/* ------------------------------------------------------------- gpu slots */
typedef struct
{
    int32_t value;
    int32_t status;
    int32_t timestamp;
} gpu_telemetry_slots;

typedef struct
{
    int32_t mem_attributed;
    int32_t mem_residual;
    int32_t process_complete;
    int32_t process_compute_status;
    int32_t process_graphics_status;
    int32_t process_count;
    int32_t process_status;
    int32_t current_active;
    /* History slots are discovered as processes appear. */
    uint32_t proc_pid[MAX_GPU_PROCS];
    int32_t proc_slot[MAX_GPU_PROCS];
    int proc_count;
    /* Current observations are independent of lifetime registrations.
     * Idle queries replace this roster without allocating history slots. */
    gpu_process_observation observed[MAX_GPU_PROCS];
    int observed_count;
} gpu_slots_process;

typedef struct
{
    int32_t util;
    int32_t mem_util;
    int32_t nvml_util;
    int32_t nvml_mem_util;
    int32_t mem_used;
    int32_t mig_mem_used[OVPC_MAX_MIG];
    int32_t mem_reserved;
    int32_t sm_occupancy;
    int32_t graphics_util;
    int32_t dram_bw_util;
    int32_t clock_sm;
    gpu_telemetry_slots reasons;
    gpu_telemetry_slots temperature;
    gpu_telemetry_slots telemetry_fields[OVPC_GPU_TELEMETRY_FIELDS];
    gpu_slots_process process;
} gpu_slots;

typedef struct
{
    uint64_t id;
    char name[OVPC_NAME_MAX];
    double t_begin;
    double t_end; /* INFINITY while open */
} session;

typedef struct
{
    char name[OVPC_NAME_MAX];
    char text[OVPC_NAME_MAX];
    double t;
} annotation;

typedef struct
{
    char label[32];
    double realtime;
    double monotonic;
    double monotonic_raw;
} anchor;

typedef struct
{
    uint64_t token;
    uint64_t recording;
    int32_t slot;
    const char* metric_name;
    size_t name_length;
    double t0;
    uint32_t nvtx_domain;
    bool nvtx;
} scope_frame;

typedef struct
{
    ovpc_observation_t observation;
    char name[OVPC_NAME_MAX];
    char unit[OVPC_UNIT_MAX];
} snapshot_entry;

struct ovpc_snapshot_t
{
    double timestamp;
    size_t count;
    snapshot_entry* entries;
    char* json;
};

/* ------------------------------------------------------------------ state */
typedef struct
{
    char component[64];
    double period;
    double gpu_telemetry_requested_hz;
    double gpu_telemetry_period;
    ovpc_metric_selection metrics;
    unsigned int metric_sources;
    bool per_core_freq;
    bool benchmark_details;
    /* Mirror each sampled series to an NVTX counter. */
    bool nvtx_counters;
    int pid;
} ovpc_state_config;

typedef struct
{
    ovpc_metric_selection due;
    unsigned int due_sources;
    bool record_due_only;
    bool in_snapshot;
    bool snapshot_refreshed[OVPC_MAX_SLOTS];
    observation_cache latest[OVPC_MAX_SLOTS];
    uint64_t recording;
    int setup_error;
    /* Zero is not automatic; otherwise catalog index + 1. */
    uint8_t slot_metric[OVPC_MAX_SLOTS];
    bool process_memory_slot[OVPC_MAX_SLOTS];
    uint64_t nvtx_counter[OVPC_MAX_SLOTS];
} ovpc_state_observations;

typedef struct
{
    ovpc_proc_sampler* proc;
    ovpc_tree_sampler* tree;
    ovpc_freq_sampler* freq;
    ovpc_gpu* gpu;
} ovpc_state_samplers;

typedef struct
{
    int32_t s_cpu_proc;
    int32_t s_cpu_user_s;
    int32_t s_cpu_sys_s;
    int32_t s_cpu_cuser_s;
    int32_t s_cpu_csys_s;
    int32_t s_cpu_sys;
    int32_t s_cpu_cgroup;
    int32_t s_cpu_node;
} ovpc_state_cpu_slots;

typedef struct
{
    int32_t s_freq_min;
    int32_t s_freq_mean;
    int32_t s_freq_max;
    int32_t* s_freq_core;
    double* freq_scratch;
    int s_freq_core_count;
} ovpc_state_frequency;

typedef struct
{
    int32_t s_rss;
    int32_t s_rss_anon;
    int32_t s_rss_file;
    int32_t s_rss_shmem;
    int32_t s_peak_rss;
    int32_t s_io[4];
    int32_t s_tree_rss;
    int32_t s_tree_procs;
    int32_t s_threads;
    int32_t s_sys_mem_avail;
} ovpc_state_host_slots;

typedef struct
{
    /* Retain the full label of every name accepted by the metric registry. */
    char tick_name[MAX_TICKS][OVPC_NAME_MAX];
    double tick_last[MAX_TICKS];
    int32_t tick_slot[MAX_TICKS];
    int tick_count;
} ovpc_state_ticks;

typedef struct
{
    session sessions[OVPC_MAX_SESSIONS];
    int session_count;
} ovpc_state_sessions;

typedef struct
{
    /* Guarded by misc. Own the path independently of the caller. */
    char flush_path[OVPC_FLUSH_PATH_MAX];
    uint64_t flush_seconds;
    double next_flush;
} ovpc_state_autoflush;

typedef struct
{
    annotation annotations[OVPC_MAX_ANNOTATIONS];
    int annotation_count;
    int annotations_dropped;
} ovpc_state_annotations;

typedef struct
{
    char metadata_key[OVPC_MAX_METADATA][OVPC_METADATA_KEY_MAX];
    char metadata_value[OVPC_MAX_METADATA][OVPC_METADATA_VALUE_MAX];
    int metadata_count;
    ovpc_benchmark_settings benchmark_start;
    ovpc_benchmark_settings benchmark_stop;
} ovpc_state_metadata;

typedef struct
{
    anchor anchors[8];
    int anchor_count;
    int initial_anchor_count;
} ovpc_state_anchors;

typedef struct
{
    struct timespec t0;
    ovpc_registry reg;

    pthread_t thread;
    bool thread_started;
    pthread_mutex_t misc; /* ticks, sessions, anchors, dynamic slot caches */
    /* Drain a complete acquisition before session boundaries; acquire before
     * misc/registry, and release before automatic export. */
    pthread_mutex_t sampling;
    pthread_cond_t wake;

    gpu_slots* gpu_slot;

    ovpc_state_config config;
    ovpc_state_observations observations;
    ovpc_state_samplers samplers;
    ovpc_state_cpu_slots cpu_slots;
    ovpc_state_frequency frequency;
    ovpc_state_host_slots host_slots;
    ovpc_state_ticks ticks;
    ovpc_state_sessions sessions;
    ovpc_state_autoflush autoflush;
    ovpc_state_annotations annotations;
    ovpc_state_metadata metadata;
    ovpc_state_anchors anchors;
} ovpc_state;

static ovpc_state g_state;
static pthread_mutex_t g_lifecycle = OVPC_LIFECYCLE_MUTEX_INITIALIZER;
/* Output ownership outlives collector state. Waiters never hold a state guard,
 * and periodic publication never waits for another output owner.
 * A forked child clears its own lock-free flag without waiting for a parent's
 * writer, which may itself be waiting for that child to open a FIFO reader. */
static atomic_flag g_output = ATOMIC_FLAG_INIT;

static bool output_enter(bool wait)
{
    while (atomic_flag_test_and_set_explicit(&g_output, memory_order_acquire))
    {
        if (!wait) return false;
#ifdef _WIN32
        Sleep(1);
#else
        const struct timespec delay = {0, 1000000};
        nanosleep(&delay, NULL);
#endif
    }
    return true;
}

static void output_leave(void)
{
    atomic_flag_clear_explicit(&g_output, memory_order_release);
}

/* Kept outside g_state so the memset that resets the state between runs never
 * writes an atomic that another thread is reading. `g_running` is published
 * last in start and cleared first in stop; `g_stop` asks the sampler to exit. */
static atomic_bool g_running = false;
static atomic_bool g_initialized = false;
static _Atomic double g_clock_origin = 0.0;
static atomic_bool g_stop = false;

/* Liveness of g_state, which is a different question from g_lifecycle's
 * "is a start or a stop in progress". Every public entry point holds the read
 * side while it touches g_state; ovpc_core_stop takes the write side before it
 * frees, so a call that has already passed the running check cannot still be
 * reading memory that shutdown is handing back. Without this the check and the
 * use straddle the free, and eight threads recording while another shuts down
 * is a use-after-free -- not a theoretical one, it aborts under ASan in under
 * a second.
 *
 * Writer-preferring, or busy callers would starve the shutdown queued behind
 * them. That choice has a consequence the two thread-locals below exist for: a
 * thread that already holds the read side and asks for it again while a writer
 * waits deadlocks, because the writer is preferred over the second read. Public
 * entry points do nest -- region emission can resolve guarded metrics -- so the
 * read side is taken once per thread and counted, not taken per call.
 *
 * The sampler thread never takes it at all. It is the thread stop has to join,
 * and a thread that is joined cannot also be a reader stop waits for; it is
 * marked as the owner and passes straight through. The stopping thread becomes
 * the owner too, for the final tick and the closing of open sessions it does
 * while holding the write side. */
static pthread_rwlock_t g_alive = PTHREAD_RWLOCK_WRITER_NONRECURSIVE_INITIALIZER_NP;
static _Thread_local int tls_alive_depth = 0;     /* > 0: this thread holds the read side */
static _Thread_local bool tls_alive_owner = false; /* sampler, or stop holding the write side */

/* Returns true when g_state may be used, false when nothing is running. Every
 * true return is paired with one state_leave. Re-entrant on one thread. */
static bool state_enter(void)
{
    if (tls_alive_owner)
    {
        return atomic_load_explicit(&g_initialized, memory_order_acquire);
    }
    if (tls_alive_depth > 0)
    {
        ++tls_alive_depth;
        return true;
    }
    pthread_rwlock_rdlock(&g_alive);
    if (atomic_load_explicit(&g_initialized, memory_order_acquire))
    {
        tls_alive_depth = 1;
        return true;
    }
    pthread_rwlock_unlock(&g_alive);
    return false;
}

static void state_leave(void)
{
    if (tls_alive_owner)
    {
        return;
    }
    if (--tls_alive_depth == 0)
    {
        pthread_rwlock_unlock(&g_alive);
    }
}

static bool collection_enter(void)
{
    if (!state_enter()) return false;
    if (atomic_load_explicit(&g_running, memory_order_acquire)) return true;
    state_leave();
    return false;
}

bool ovpc_core_on_guarded_thread(void)
{
    return tls_alive_depth > 0 || tls_alive_owner;
}

#ifndef _WIN32
static void alive_init(void)
{
#ifdef __APPLE__
    /* Darwin already prefers a waiting writer. Its pthread_rwlock_init also
     * refuses (EBUSY) a lock that a thread lost in fork still holds, which
     * would leave the child blocked forever, so reset the value instead. */
    g_alive = (pthread_rwlock_t)PTHREAD_RWLOCK_INITIALIZER;
#else
    pthread_rwlockattr_t a;
    pthread_rwlockattr_init(&a);
    pthread_rwlockattr_setkind_np(&a, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
    pthread_rwlock_init(&g_alive, &a);
    pthread_rwlockattr_destroy(&a);
#endif
}

/* ------------------------------------------------------------------- fork */
/* Only the forking thread survives a fork, so the child inherits a state that
 * says a sampler is running while no sampler exists: is_running() true, sample
 * count frozen forever, and no way for the child to tell. Hand the child a
 * stopped collector it can initialise itself instead.
 *
 * The parent's heap copy is deliberately not freed. Between fork and exec only
 * async-signal-safe calls are allowed, and free() is not one of them; a few
 * hundred kilobytes of a soon-to-be-replaced address space is the cheaper
 * mistake than a malloc deadlock. */
static void atfork_prepare(void)
{
    ovpc_api_fork_prepare();
    pthread_mutex_lock(&g_lifecycle);
    ovpc_api_fork_callbacks_prepare();
    ovpc_nvtx_fork_prepare();
}

static void atfork_parent(void)
{
    ovpc_nvtx_fork_release();
    ovpc_api_fork_callbacks_parent();
    pthread_mutex_unlock(&g_lifecycle);
    ovpc_api_fork_parent();
}

static void scopes_after_fork(void);

static void atfork_child(void)
{
    atomic_flag_clear_explicit(&g_output, memory_order_relaxed);
    ovpc_nvtx_fork_child();
    memset(&g_state, 0, sizeof g_state);
    atomic_store_explicit(&g_running, false, memory_order_release);
    atomic_store_explicit(&g_initialized, false, memory_order_release);
    atomic_store_explicit(&g_stop, false, memory_order_release);
    /* Both locks may be held by a thread that does not exist here, and the
     * forking thread's own read count refers to a lock that no longer is. */
    tls_alive_depth = 0;
    tls_alive_owner = false;
    ovpc_lifecycle_mutex_init(&g_lifecycle);
    alive_init();
    ovpc_api_fork_child();
    scopes_after_fork();
}

__attribute__((constructor)) static void ovpc_core_ctor(void)
{
#ifdef __APPLE__
    /* Remember the loading process even if its child initializes first. */
    ovpc_cond_process_init();
#endif
    alive_init();
    ovpc_categories_fork_init();
    pthread_atfork(atfork_prepare, atfork_parent, atfork_child);
}
#endif

/* Survives the memset of g_state: it has to, or handles from run N would look
 * valid in run N+1. Starts at 1 so a zeroed generation never matches. */
static atomic_uint g_generation = 1;

/* Scope stack is per thread: begin and end pair on one thread in LIFO order,
 * so no lock and no allocation are needed on either side. */
static _Thread_local scope_frame tls_scope[SCOPE_DEPTH];
static _Thread_local int tls_scope_depth = 0;
static _Thread_local uint64_t tls_nvtx_sessions[OVPC_MAX_SESSIONS];
static _Thread_local int tls_nvtx_session_depth = 0;
static _Thread_local unsigned int tls_trace_generation = 0;
static atomic_uint_least64_t g_scope_token = 1;
static atomic_uint_least64_t g_session_token = 1;
static atomic_uint_least64_t g_recording = 1;

/* A stop/start lets owner-thread ends balance ranges after recording resets.
 * Final shutdown invalidates collector handles even though NVTX domains persist;
 * old frames must never pop ranges from the next initialization. */
static void traces_reconcile(void)
{
    const unsigned int generation = atomic_load_explicit(&g_generation, memory_order_acquire);
    if (tls_trace_generation == generation) return;
    /* Cached names belong to the registry destroyed by final shutdown. This
     * runs under the lifetime guard, before any cached pointer is read. */
    memset(tls_scope, 0, sizeof tls_scope);
    tls_scope_depth = 0;
    tls_nvtx_session_depth = 0;
    tls_trace_generation = generation;
}

#ifndef _WIN32
static void scopes_after_fork(void)
{
    tls_scope_depth = 0;
    tls_nvtx_session_depth = 0;
    tls_trace_generation = 0;
    atomic_fetch_add_explicit(&g_generation, 1, memory_order_release);
}

#endif

/* ------------------------------------------------------------------ clock */
static double elapsed_since(const struct timespec* t0)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)(now.tv_sec - t0->tv_sec) + (double)(now.tv_nsec - t0->tv_nsec) * 1e-9;
}

const char* ovpc_version(void)
{
    return OVPC_VERSION_STRING;
}

double ovpc_now(void)
{
    if (!atomic_load_explicit(&g_initialized, memory_order_acquire))
    {
        return 0.0;
    }
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + (double)now.tv_nsec * 1e-9 -
        atomic_load_explicit(&g_clock_origin, memory_order_relaxed);
}

int ovpc_is_running(void)
{
    return atomic_load_explicit(&g_running, memory_order_acquire) ? 1 : 0;
}

int ovpc_is_initialized(void)
{
    return atomic_load_explicit(&g_initialized, memory_order_acquire) ? 1 : 0;
}

int ovpc_is_collecting(void)
{
    return ovpc_is_running();
}

ovpc_result_t ovpc_config_init(ovpc_config* cfg, uint32_t struct_size)
{
    ovpc_result_t r = { OVPC_API_ERROR_INVALID_ARGUMENT };
    if (!cfg || struct_size < sizeof cfg->struct_size)
    {
        char error[512];
        snprintf(error, sizeof error, "ovpc_config_init: cfg is NULL or struct_size %u is too small",
                       (unsigned)struct_size);
        ovpc_set_error(error);
        return r;
    }
    /* Defaults are built at this library's size, then copied out at the
     * caller's. A caller with an older, shorter struct receives the prefix it
     * knows; one with a newer, longer struct keeps its own tail, which this
     * library never reads because struct_size tells it where to stop. */
    ovpc_config full;
    memset(&full, 0, sizeof full);
    full.component = "ovperf_collector";
    full.sample_hz = 10.0;
    full.collect_gpu = 1;
    full.collect_gpm = 0;
    full.per_core_freq = 0;
    full.nvtx = -1;
    full.max_samples = 0;
    full.nvtx_counters = -1;
    const size_t copy = struct_size < sizeof full ? struct_size : sizeof full;
    memcpy(cfg, &full, copy);
    cfg->struct_size = struct_size;
    r.status = OVPC_API_SUCCESS;
    return r;
}

ovpc_config ovpc_config_default(void)
{
    ovpc_config c;
    memset(&c, 0, sizeof c);
    ovpc_config_init(&c, (uint32_t)sizeof c);
    return c;
}

/* ---------------------------------------------------------------- anchors */
/* CLOCK_REALTIME, MONOTONIC and MONOTONIC_RAW together. NVML stamps in
 * REALTIME, nsys --ts-normalize shifts to the UTC epoch, and a trace writer may use
 * MONOTONIC_RAW. Without all three no join is possible, and a mid-run REALTIME
 * step is undetectable. */
static void add_anchor_at(const char* label, const struct timespec* monotonic)
{
    pthread_mutex_lock(&g_state.misc);
    if (g_state.anchors.anchor_count < (int)(sizeof g_state.anchors.anchors / sizeof g_state.anchors.anchors[0]))
    {
        anchor* a = &g_state.anchors.anchors[g_state.anchors.anchor_count++];
        struct timespec ts;
        snprintf(a->label, sizeof a->label, "%s", label);
        clock_gettime(CLOCK_REALTIME, &ts);
        a->realtime = (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
        if (monotonic) ts = *monotonic;
        else clock_gettime(CLOCK_MONOTONIC, &ts);
        a->monotonic = (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
        clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
        a->monotonic_raw = (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
    }
    pthread_mutex_unlock(&g_state.misc);
}

static void add_anchor(const char* label)
{
    add_anchor_at(label, NULL);
}

/* When the process was born, from the kernel's own record, so "launch to
 * first frame" can be measured inside the process without a launcher handing
 * the start time in. The backend maps creation into the sampler clock: boot
 * seconds on Linux, or FILETIME correlated with QPC on Windows. Silent when
 * the OS cannot supply a valid anchor. */
static void add_process_start_anchor(void)
{
    double realtime = 0.0;
    double since_boot = 0.0;
    if (!ovpc_proc_start_time(&realtime, &since_boot))
    {
        return;
    }
    pthread_mutex_lock(&g_state.misc);
    if (g_state.anchors.anchor_count < (int)(sizeof g_state.anchors.anchors / sizeof g_state.anchors.anchors[0]))
    {
        anchor* a = &g_state.anchors.anchors[g_state.anchors.anchor_count++];
        snprintf(a->label, sizeof a->label, "%s", "process_start");
        a->realtime = realtime;
        a->monotonic = since_boot;
        a->monotonic_raw = since_boot;
    }
    pthread_mutex_unlock(&g_state.misc);
}

/* ------------------------------------------------------------ slot setup */
static int32_t slot(const char* name, const char* unit)
{
    return ovpc_registry_slot(&g_state.reg, name, unit);
}

/* Running totals: CPU seconds, IO bytes, the high-water mark. Tagged so a
 * consumer reports how far they moved rather than averaging a staircase. */
static int32_t builtin_slot(ovpc_builtin_id id, const char* device, unsigned int instance)
{
    if (!g_state.config.metrics.enabled[id]) return -1;
    const ovpc_builtin_descriptor* metric = &ovpc_builtin_metrics[id];
    char name[OVPC_NAME_MAX];
    ovpc_metric_name(id, device, instance, name, sizeof name);
    const int32_t result = ovpc_registry_slot_kind(&g_state.reg, name, metric->unit, metric->kind);
    if (result >= 0) g_state.observations.slot_metric[result & OVPC_SLOT_MASK] = (uint8_t)id + 1;
    else g_state.observations.setup_error = result;
#ifdef __APPLE__
    /* The CPU clocks and the GPU's active residency and clock are means over
     * the interval a read closed. By metric for the GPU: others share the
     * source bits of those two and are readings where they have a value. */
    if (result >= 0 && ((metric->sources & OVPC_SOURCE_FREQ) || id == OVPC_M_GPU_UTIL || id == OVPC_M_GPU_CLOCK))
        ovpc_registry_interval(&g_state.reg, result);
#endif
    return result;
}

/* One sample per event, not per tick: scope durations and frame intervals.
 * Their percentiles mean something; their mean over time does not. */
static int32_t duration_slot(const char* name, const char* unit)
{
    return ovpc_registry_slot_kind(&g_state.reg, name, unit, OVPC_METRIC_DURATION);
}

static gpu_telemetry_slots telemetry_slots(const char* bus, ovpc_builtin_id id, bool source_timestamp)
{
    gpu_telemetry_slots slots = {-1, -1, -1};
    if (!g_state.config.metrics.enabled[id]) return slots;
    const char* suffix = ovpc_builtin_metrics[id].name + 4;
    char name[OVPC_NAME_MAX];
    slots.value = builtin_slot(id, bus, 0);
    snprintf(name, sizeof name, "gpu.%s.%s.nvml_status_code", bus, suffix);
    slots.status = slot(name, "code");
    slots.timestamp = -1;
    if (source_timestamp)
    {
        snprintf(name, sizeof name, "gpu.%s.%s.nvml_timestamp_us", bus, suffix);
        slots.timestamp = slot(name, "us");
    }
    if (slots.status >= 0) g_state.observations.slot_metric[slots.status & OVPC_SLOT_MASK] = (uint8_t)id + 1;
    if (slots.timestamp >= 0) g_state.observations.slot_metric[slots.timestamp & OVPC_SLOT_MASK] = (uint8_t)id + 1;
    if (slots.status < 0 || (source_timestamp && slots.timestamp < 0)) g_state.observations.setup_error = OVPC_ERR_NOMEM;
    return slots;
}

static int32_t process_diagnostic_slot(const char* bus, const char* suffix, const char* unit)
{
    if (!g_state.config.metrics.enabled[OVPC_M_GPU_PROCESS_MEMORY]) return -1;
    char name[OVPC_NAME_MAX];
    snprintf(name, sizeof name, "gpu.%s.process.%s", bus, suffix);
    const int32_t result = slot(name, unit);
    if (result >= 0) g_state.observations.slot_metric[result & OVPC_SLOT_MASK] = OVPC_M_GPU_PROCESS_MEMORY + 1;
    else g_state.observations.setup_error = result;
    return result;
}

static bool resolve_gpu_slots(void)
{
    const int n = ovpc_gpu_count(g_state.samplers.gpu);
    if (n <= 0)
    {
        return true;
    }
    g_state.gpu_slot = (gpu_slots*)calloc((size_t)n, sizeof *g_state.gpu_slot);
    if (!g_state.gpu_slot)
    {
        return false;
    }
    for (int i = 0; i < n; ++i)
    {
        const ovpc_gpu_device* d = ovpc_gpu_device_at(g_state.samplers.gpu, i);
        gpu_slots* s = &g_state.gpu_slot[i];
#define GSLOT(field, id) s->field = builtin_slot(OVPC_M_##id, d->series_id, 0)

        /* One name that is always populated whatever the util source is, so a
         * dashboard does not have to know which GPU generation it is on. */
        GSLOT(util, GPU_UTIL);
        GSLOT(mem_util, GPU_MEM_UTIL);
        GSLOT(nvml_util, GPU_NVML_UTIL);
        GSLOT(nvml_mem_util, GPU_NVML_MEM_UTIL);
        GSLOT(mem_used, GPU_MEMORY_USED);
        /* Opt-in gpu.mig.memory.used_bytes: gpu.<device>.mig<index>.memory.used_bytes, one per MIG instance. */
        for (int k = 0; k < OVPC_MAX_MIG; ++k)
            s->mig_mem_used[k] = k < d->mig.count ? builtin_slot(OVPC_M_GPU_MIG_MEMORY_USED, d->series_id, d->mig.index[k]) : -1;
        GSLOT(mem_reserved, GPU_MEMORY_RESERVED);
        GSLOT(process.mem_attributed, GPU_MEMORY_ATTRIBUTED);
        GSLOT(process.mem_residual, GPU_MEMORY_RESIDUAL);
        GSLOT(process.process_complete, GPU_PROCESS_COMPLETE);
        GSLOT(process.process_compute_status, GPU_PROCESS_COMPUTE_STATUS);
        GSLOT(process.process_graphics_status, GPU_PROCESS_GRAPHICS_STATUS);
        GSLOT(process.process_count, GPU_PROCESS_COUNT);
        GSLOT(clock_sm, GPU_CLOCK);
        s->process.process_status = process_diagnostic_slot(d->series_id, "query_status_code", "code");
        /* A 32-bit PID needs at most 10 digits; keep the suffix bound small
         * enough to fit beside the device label in OVPC_NAME_MAX. */
        char active[32];
        snprintf(active, sizeof active, "pid%u.active_count", (unsigned int)g_state.config.pid);
        s->process.current_active = process_diagnostic_slot(d->series_id, active, "count");
        if (g_state.config.gpu_telemetry_period > 0.0)
        {
            s->reasons = telemetry_slots(d->series_id, OVPC_M_GPU_REASONS, false);
            s->temperature = telemetry_slots(d->series_id, OVPC_M_GPU_TEMPERATURE, false);
            for (int j = 0; j < OVPC_GPU_TELEMETRY_FIELDS; ++j)
            {
                const ovpc_gpu_telemetry_field* field = &ovpc_gpu_telemetry_fields[j];
                s->telemetry_fields[j] = telemetry_slots(d->series_id, field->metric, true);
            }
        }
        GSLOT(sm_occupancy, GPU_SM_OCCUPANCY);
        GSLOT(graphics_util, GPU_GRAPHICS_UTIL);
        GSLOT(dram_bw_util, GPU_DRAM_BW);
#undef GSLOT
    }
    return true;
}

static int32_t gpu_proc_slot(int dev, const ovpc_gpu_device* d, uint32_t pid)
{
    if (!g_state.config.metrics.enabled[OVPC_M_GPU_PROCESS_MEMORY]) return -1;
    gpu_slots* s = &g_state.gpu_slot[dev];
    for (int i = 0; i < s->process.proc_count; ++i)
    {
        if (s->process.proc_pid[i] == pid)
        {
            return s->process.proc_slot[i];
        }
    }
    if (s->process.proc_count >= MAX_GPU_PROCS)
    {
        return -1;
    }
    char nm[OVPC_NAME_MAX];
    snprintf(nm, sizeof nm, "gpu.%s.process.pid%u.memory_bytes", d->series_id, pid);
    const int32_t sl = slot(nm, "B");
    if (sl >= 0)
    {
        g_state.observations.slot_metric[sl & OVPC_SLOT_MASK] = OVPC_M_GPU_PROCESS_MEMORY + 1;
        g_state.observations.process_memory_slot[sl & OVPC_SLOT_MASK] = true;
    }
    s->process.proc_pid[s->process.proc_count] = pid;
    s->process.proc_slot[s->process.proc_count] = sl;
    s->process.proc_count++;
    return sl;
}

/* --------------------------------------------------- sampled series to NVTX */
/* -1 defers to the environment, which is how a harness that only wraps an
 * application -- a profiler launcher around a process whose init() it never
 * sees -- reaches this option. */
static bool nvtx_counters_requested(int setting)
{
    if (setting >= 0)
    {
        return setting != 0;
    }
    const char* v = getenv("OVPC_NVTX_COUNTERS");
    return v && (strcmp(v, "1") == 0 || strcasecmp(v, "true") == 0 || strcasecmp(v, "yes") == 0 ||
                 strcasecmp(v, "on") == 0);
}

/* A counter the tool would not register. Remembered so the sampler does not
 * retry the registration -- two mutex round trips and a string -- every tick. */
#define NVTX_COUNTER_UNAVAILABLE UINT64_MAX

/* Every sample the sampler takes goes through here. With nvtx_counters on and a
 * profiler attached the value is also an NVTX counter in the component domain,
 * under the series name -- cpu.process.utilization_ratio,
 * process.memory.rss_bytes, gpu.<bus>.utilization_ratio and the rest -- so it
 * plots as a track on the same time axis as the ranges and the GPU rows, and a
 * frame-time excursion can be read against the host and GPU state around it
 * without leaving Nsight.
 *
 * Only the sampler's own series come through here. A Counter the application
 * sets already plots itself from the calling thread; mirroring it again would
 * register the name twice and draw two tracks.
 *
 * The id is resolved on the first sample of each series and cached by slot
 * index, so the steady state is one array load and one NVTX call per series
 * per tick, on the sampler thread, never on the application's. */
#ifdef __APPLE__
/* With `seconds`, the value is the mean of that long an interval ending at
 * `t`; with none it is a reading at `t`. */
static void sampled_mean(int32_t slot, double value, double t, bool deferred, double seconds)
#else
static void sampled_value(int32_t slot, double value, double t, bool deferred)
#endif
{
    if (slot < 0) return;
    const uint8_t metric = g_state.observations.slot_metric[slot & OVPC_SLOT_MASK];
    if (!deferred && g_state.observations.record_due_only && metric && !g_state.observations.due.enabled[metric - 1]) return;
    const int32_t index = slot & OVPC_SLOT_MASK;
    if (metric)
    {
        g_state.observations.latest[index] = (observation_cache){
            value, atomic_load_explicit(&g_clock_origin, memory_order_relaxed) + t, isfinite(value)
        };
        if (g_state.observations.in_snapshot) g_state.observations.snapshot_refreshed[index] = true;
    }
    if (g_state.observations.in_snapshot) return;
#ifdef __APPLE__
    ovpc_registry_record_mean(&g_state.reg, slot, value, t, seconds);
#else
    ovpc_registry_record(&g_state.reg, slot, value, t);
#endif
    if (!g_state.config.nvtx_counters || slot < 0 || !isfinite(value) || !ovpc_nvtx_enabled())
    {
        return;
    }
    uint64_t id = g_state.observations.nvtx_counter[index];
    if (id == NVTX_COUNTER_UNAVAILABLE)
    {
        return;
    }
    if (!id)
    {
        const char* name = ovpc_registry_name(&g_state.reg, slot);
        id = name ? ovpc_nvtx_counter(0, name, ovpc_registry_unit(&g_state.reg, slot)) : 0;
        g_state.observations.nvtx_counter[index] = id ? id : NVTX_COUNTER_UNAVAILABLE;
        if (!id)
        {
            return;
        }
    }
    ovpc_nvtx_counter_sample(0, id, value);
}

#ifdef __APPLE__
static void sampled_value(int32_t slot, double value, double t, bool deferred)
{
    sampled_mean(slot, value, t, deferred, 0.0);
}
#endif

static void sampled(int32_t slot, double value, double t)
{
    sampled_value(slot, value, t, false);
}

/* ------------------------------------------------------------------ ticks */
static void tick_cpu(double t)
{
    if (!g_state.samplers.proc) return;
    ovpc_proc_sample p;
    ovpc_proc_read_selected_query(g_state.samplers.proc, t, g_state.observations.due_sources,
                            g_state.observations.due.enabled[OVPC_M_CPU_PROCESS_UTIL],
                            g_state.observations.due.enabled[OVPC_M_CPU_CGROUP_UTIL], g_state.observations.in_snapshot, &p);
    if (p.has_rss)
    {
        sampled(g_state.host_slots.s_rss, (double)p.rss_bytes, t);
    }
    if (p.has_cpu_seconds)
    {
        /* Cumulative, so these are meaningful from the first tick, unlike the
         * ratios below which need an interval to exist. */
        sampled(g_state.cpu_slots.s_cpu_user_s, p.cpu_user_seconds, t);
        sampled(g_state.cpu_slots.s_cpu_sys_s, p.cpu_system_seconds, t);
    }
    if (p.has_cpu_children)
    {
        sampled(g_state.cpu_slots.s_cpu_cuser_s, p.cpu_children_user_seconds, t);
        sampled(g_state.cpu_slots.s_cpu_csys_s, p.cpu_children_system_seconds, t);
    }
    if (p.has_cpu)
    {
        sampled(g_state.cpu_slots.s_cpu_proc, p.cpu_process_ratio, t);
    }
    if (p.has_system_cpu)
    {
        sampled(g_state.cpu_slots.s_cpu_sys, p.cpu_system_ratio, t);
    }
    if (p.has_cgroup_cpu)
    {
        sampled(g_state.cpu_slots.s_cpu_cgroup, p.cpu_cgroup_ratio, t);
    }
    if (p.has_node_cpu)
    {
        sampled(g_state.cpu_slots.s_cpu_node, p.cpu_node_ratio, t);
    }
    if (p.has_io)
    {
        for (int i = 0; i < 4; ++i)
        {
            if (p.io_valid[i]) sampled(g_state.host_slots.s_io[i], (double)p.io[i], t);
        }
    }
}

static void record_gpu_sample(const gpu_slots* s, const ovpc_gpu_sample* g, double t)
{
    if (g->has_mem)
    {
        sampled(s->mem_used, (double)g->mem_used, t);
#ifndef __APPLE__
        /* Unified memory has no reserved carve-out to record. */
        sampled(s->mem_reserved, (double)g->mem_reserved, t);
#endif
    }
#ifdef __APPLE__
    /* An IOReport read closes one interval for utilization and clock alike,
     * so both are recorded when it is read, whichever was due, each as the
     * mean of that interval. */
    if (g->has_util) sampled_mean(s->util, g->util, t, true, g->interval_seconds);
#else
    if (g->has_util) sampled_value(s->util, g->util, t, g->util_source == OVPC_GPU_UTIL_GPM);
#endif
    if (g->has_mem_util) sampled_value(s->mem_util, g->mem_util, t, g->util_source == OVPC_GPU_UTIL_GPM);
    if (g->has_nvml_rates)
    {
        sampled(s->nvml_util, g->nvml_util, t);
        sampled(s->nvml_mem_util, g->nvml_mem_util, t);
    }
    if (g->has_sm_occupancy) sampled_value(s->sm_occupancy, g->sm_occupancy, t, true);
    if (g->has_graphics_util) sampled_value(s->graphics_util, g->graphics_util, t, true);
    if (g->has_dram_bw_util) sampled_value(s->dram_bw_util, g->dram_bw_util, t, true);
#ifdef __APPLE__
    if (g->has_clock) sampled_mean(s->clock_sm, (double)g->clock_sm_mhz, t, true, g->interval_seconds);
#else
    if (g->has_clock) sampled(s->clock_sm, (double)g->clock_sm_mhz, t);
#endif
}

static uint64_t record_gpu_process_memory(int device, const ovpc_gpu_device* d,
                                        const ovpc_gpu_process* processes, int count,
                                        ovpc_gpu_process_query* query, double t, bool* complete)
{
    uint64_t attributed = 0;
    *complete = query->status == OVPC_GPU_PROCESSES_COMPLETE || query->status == OVPC_GPU_PROCESSES_EMPTY;
    for (int k = 0; k < count; ++k)
    {
        if (!processes[k].has_memory || UINT64_MAX - attributed < processes[k].bytes) *complete = false;
        else attributed += processes[k].bytes;
        /* The current PID is first, so it retains its history slot even when
         * the bounded lifetime roster fills. Idle snapshots allocate no slots. */
        const bool record = !g_state.observations.in_snapshot && g_state.observations.due.enabled[OVPC_M_GPU_PROCESS_MEMORY];
        const int32_t slot = record ? gpu_proc_slot(device, d, processes[k].pid) : -1;
        if (record && slot < 0)
        {
            *complete = false;
            query->truncated = true;
        }
        if (slot >= 0 && processes[k].has_memory) sampled(slot, (double)processes[k].bytes, t);
    }
    return attributed;
}

static void cache_gpu_processes(gpu_slots* slots, const ovpc_gpu_process* processes, int count, double t)
{
    if (!g_state.observations.due.enabled[OVPC_M_GPU_PROCESS_MEMORY]) return;
    slots->process.observed_count = count;
    const double acquired_at = atomic_load_explicit(&g_clock_origin, memory_order_relaxed) + t;
    for (int k = 0; k < count; ++k)
        slots->process.observed[k] = (gpu_process_observation){
            processes[k].pid, {(double)processes[k].bytes, acquired_at, processes[k].has_memory}
        };
}

static void record_gpu_processes(int device, const ovpc_gpu_device* d, gpu_slots* s,
                                 const ovpc_gpu_sample* g, double t)
{
    ovpc_gpu_process processes[MAX_GPU_PROCS];
    ovpc_gpu_process_query query;
    const int n = ovpc_gpu_processes(g_state.samplers.gpu, device, processes, MAX_GPU_PROCS, &query);
    if (query.current_known) sampled(s->process.current_active, query.current_active, t);
    cache_gpu_processes(s, processes, n, t);
    if (n <= 0) return;

    bool complete;
    const uint64_t attributed = record_gpu_process_memory(device, d, processes, n, &query, t, &complete);
    if (query.truncated && (query.status == OVPC_GPU_PROCESSES_COMPLETE || query.status == OVPC_GPU_PROCESSES_EMPTY))
        query.status = OVPC_GPU_PROCESSES_TRUNCATED;
    sampled(s->process.process_status, query.status, t);
    sampled_value(s->process.process_complete, complete ? 1 : 0, t, true);
    sampled_value(s->process.process_compute_status, query.compute_status, t, true);
    sampled_value(s->process.process_graphics_status, query.graphics_status, t, true);
    const int roster_count = n - (!query.current_active ? 1 : 0);
    sampled_value(s->process.process_count, roster_count, t, true);
    if (complete) sampled(s->process.mem_attributed, (double)attributed, t);
    /* Accuracy canary for the per-PID memory split. */
    if (g->has_mem && complete) sampled(s->process.mem_residual, (double)g->mem_used - (double)attributed, t);
}

/* Opt-in gpu.mig.memory.used_bytes: each MIG instance's own used memory. */
static void record_mig_memory(int i, const gpu_slots* s, double t)
{
    ovpc_gpu_mig_memory mig;
    ovpc_gpu_read_mig_memory(g_state.samplers.gpu, i, &mig);
    for (int k = 0; k < OVPC_MAX_MIG; ++k)
        if (mig.has[k]) sampled(s->mig_mem_used[k], (double)mig.used[k], t);
}

static void tick_gpu(double t)
{
    for (int i = 0; i < ovpc_gpu_count(g_state.samplers.gpu); ++i)
    {
        const ovpc_gpu_device* d = ovpc_gpu_device_at(g_state.samplers.gpu, i);
        gpu_slots* s = &g_state.gpu_slot[i];
        t = ovpc_now(); /* Each device retains its own acquisition time. */
        ovpc_gpu_sample g;
        ovpc_gpu_read_selected(g_state.samplers.gpu, i, t, &g_state.observations.due, g_state.observations.due_sources, &g);
        record_gpu_sample(s, &g, t);
        if (g_state.observations.due.enabled[OVPC_M_GPU_MIG_MEMORY_USED]) record_mig_memory(i, s, t);
        if (g_state.observations.due_sources & OVPC_SOURCE_GPU_PROCS) record_gpu_processes(i, d, s, &g, t);
    }
}

static void cached_telemetry_value(int32_t slot, double value, double acquired_at)
{
    if (slot < 0) return;
    g_state.observations.latest[slot & OVPC_SLOT_MASK] = (observation_cache){value, acquired_at, isfinite(value)};
}

static void record_telemetry(gpu_telemetry_slots slots, const ovpc_gpu_telemetry_value* value)
{
    if (value->cached)
    {
        /* A permanently unsupported source is not retried. Keep its original
         * diagnostics available to observations without inventing a fresh
         * acquisition or repeatedly appending status events to run history. */
        cached_telemetry_value(slots.status, (double)value->status, value->acquired_at);
        if (value->has_value) cached_telemetry_value(slots.value, value->value, value->acquired_at);
        if (value->has_nvml_timestamp)
            cached_telemetry_value(slots.timestamp, (double)value->nvml_timestamp_us, value->acquired_at);
        return;
    }
    if (!value->attempted) return;
    const double t = value->acquired_at - atomic_load_explicit(&g_clock_origin, memory_order_relaxed);
    sampled(slots.status, (double)value->status, t);
    if (value->has_value)
    {
        sampled(slots.value, value->value, t);
    }
    if (slots.timestamp >= 0 && value->has_nvml_timestamp)
    {
        sampled(slots.timestamp, (double)value->nvml_timestamp_us, t);
    }
}

static void tick_gpu_telemetry(void)
{
    for (int i = 0; i < ovpc_gpu_count(g_state.samplers.gpu); ++i)
    {
        ovpc_gpu_telemetry_sample values;
        ovpc_gpu_telemetry_read_selected(g_state.samplers.gpu, i, &g_state.observations.due, &values);
        const gpu_slots* slots = &g_state.gpu_slot[i];
        record_telemetry(slots->reasons, &values.reasons);
        record_telemetry(slots->temperature, &values.temperature);
        for (int j = 0; j < OVPC_GPU_TELEMETRY_FIELDS; ++j)
        {
            record_telemetry(slots->telemetry_fields[j], &values.fields[j]);
        }
    }
}

static void tick_freq(double t)
{
    double lo = 0;
    double mean = 0;
    double hi = 0;
    double* per = g_state.frequency.freq_scratch;
    if (!ovpc_freq_read(g_state.samplers.freq, &lo, &mean, &hi, per))
    {
        return;
    }
#ifdef __APPLE__
    /* The values are means over the interval this read closed, for every
     * frequency series at once. Each selected series takes it, whichever was
     * due: selected at different rates, a series left out here would cover
     * only the last of several intervals. They are then all recorded at the
     * fastest selected rate. A core whose cluster stayed idle has no value
     * for this interval, and its next one weighs only its own. */
    const double seconds = ovpc_freq_interval(g_state.samplers.freq);
    sampled_mean(g_state.frequency.s_freq_min, lo, t, true, seconds);
    sampled_mean(g_state.frequency.s_freq_mean, mean, t, true, seconds);
    sampled_mean(g_state.frequency.s_freq_max, hi, t, true, seconds);
    if (per)
    {
        for (int i = 0; i < g_state.frequency.s_freq_core_count; ++i)
        {
            sampled_mean(g_state.frequency.s_freq_core[i], per[i], t, true, seconds);
        }
    }
#else
    sampled(g_state.frequency.s_freq_min, lo, t);
    sampled(g_state.frequency.s_freq_mean, mean, t);
    sampled(g_state.frequency.s_freq_max, hi, t);
    if (per)
    {
        for (int i = 0; i < g_state.frequency.s_freq_core_count; ++i)
        {
            sampled(g_state.frequency.s_freq_core[i], per[i], t);
        }
    }
#endif
}

/* Kernel and driver high-water marks: no polling rate could have seen these. */
static void tick_memory_detail(double t)
{
    const unsigned int sources = g_state.observations.record_due_only ? g_state.observations.due_sources : g_state.config.metric_sources;
    if (sources & OVPC_SOURCE_STATUS)
    {
        uint64_t detail[4];
        bool present[4];
        const bool want_threads = g_state.config.metrics.enabled[OVPC_M_THREADS] &&
            (!g_state.observations.record_due_only || g_state.observations.due.enabled[OVPC_M_THREADS]);
        const int threads = ovpc_proc_status_read(g_state.samplers.proc, detail, present, want_threads);
        const int32_t dst[4] = {g_state.host_slots.s_rss_anon, g_state.host_slots.s_rss_file, g_state.host_slots.s_rss_shmem,
                                g_state.host_slots.s_peak_rss};
        for (int i = 0; i < 4; ++i)
        {
            if (present[i]) sampled(dst[i], (double)detail[i], t);
        }
        if (threads > 0) sampled(g_state.host_slots.s_threads, (double)threads, t);
    }
    if (sources & OVPC_SOURCE_MEMINFO)
    {
        ovpc_meminfo mem;
        ovpc_meminfo_read(&mem);
        if (mem.has_available) sampled(g_state.host_slots.s_sys_mem_avail, (double)mem.available, t);
    }
}

/* The whole process tree, which is where a benchmark that renders in worker
 * processes keeps most of its memory. Sampled every tick from held
 * descriptors; `refresh` walks /proc for newcomers. */
static void tick_tree(double t, bool refresh)
{
    if (!g_state.samplers.tree)
    {
        return;
    }
    if (refresh)
    {
        ovpc_tree_refresh(g_state.samplers.tree);
    }
    uint64_t bytes = 0;
    int procs = 0;
    if (ovpc_tree_read(g_state.samplers.tree, &bytes, &procs))
    {
        sampled(g_state.host_slots.s_tree_rss, (double)bytes, t);
        sampled(g_state.host_slots.s_tree_procs, (double)procs, t);
    }
}

static bool gpm_cached_slot(int index)
{
    const int metric = (int)g_state.observations.slot_metric[index] - 1;
    if (metric != OVPC_M_GPU_UTIL && metric != OVPC_M_GPU_MEM_UTIL &&
        metric != OVPC_M_GPU_SM_OCCUPANCY && metric != OVPC_M_GPU_GRAPHICS_UTIL &&
        metric != OVPC_M_GPU_DRAM_BW) return false;
    if (!g_state.gpu_slot) return false;
    for (int i = 0; i < ovpc_gpu_count(g_state.samplers.gpu); ++i)
    {
        const ovpc_gpu_device* d = ovpc_gpu_device_at(g_state.samplers.gpu, i);
        if (!atomic_load_explicit(&d->gpm, memory_order_relaxed)) continue;
        const gpu_slots* s = &g_state.gpu_slot[i];
        const int32_t slots[] = {s->util, s->mem_util, s->sm_occupancy,
                                 s->graphics_util, s->dram_bw_util};
        for (size_t j = 0; j < sizeof slots / sizeof slots[0]; ++j)
            if (slots[j] >= 0 && (slots[j] & OVPC_SLOT_MASK) == index) return true;
    }
    return false;
}

#ifdef __APPLE__
static bool slot_is(int32_t slot, int index)
{
    return slot >= 0 && (slot & OVPC_SLOT_MASK) == index;
}

/* The IOReport sources are interval means. The sampler reads the GPU's
 * performance states about once a second, and a query closes an interval
 * only some time after the previous query; meanwhile the utilization and
 * the clocks keep their observation, as GPM's do. */
static bool held_slot(int index, uint8_t metric)
{
    const bool query = g_state.observations.in_snapshot;
    if (ovpc_builtin_metrics[metric - 1].sources & OVPC_SOURCE_FREQ)
        return ovpc_freq_held(g_state.samplers.freq, query);
    if (!g_state.gpu_slot) return false;
    for (int i = 0; i < ovpc_gpu_count(g_state.samplers.gpu); ++i)
    {
        const ovpc_gpu_device* d = ovpc_gpu_device_at(g_state.samplers.gpu, i);
        const gpu_slots* s = &g_state.gpu_slot[i];
        if (slot_is(s->clock_sm, index) || slot_is(s->util, index)) return ovpc_macos_gpu_power_held(d, query);
    }
    return false;
}

static void tick_freq(double t);
static void tick_gpu(double t);

/* One last read closes the interval each IOReport source had open when the
 * recording stopped, so a recording shorter than a second still has a value
 * and a longer one is covered to its end. An interval shorter than
 * OVPC_MACOS_MIN_INTERVAL_S less its slack is not reported, so a recording
 * that short has none. Runs in the stop path after the sampler has been
 * joined. */
static void tick_interval_final(void)
{
    const unsigned int interval = OVPC_SOURCE_FREQ | OVPC_SOURCE_GPU_CLOCK | OVPC_SOURCE_GPU_UTIL;
    const ovpc_metric_selection saved_due = g_state.observations.due;
    const unsigned int saved_sources = g_state.observations.due_sources;
    const bool saved_record_due = g_state.observations.record_due_only;
    g_state.observations.due = g_state.config.metrics;
    for (int i = 0; i < OVPC_BUILTIN_COUNT; ++i)
        if (!(ovpc_builtin_metrics[i].sources & interval)) g_state.observations.due.enabled[i] = false;
    g_state.observations.due_sources = g_state.config.metric_sources & interval;
    g_state.observations.record_due_only = true;
    if (g_state.observations.due_sources & OVPC_SOURCE_FREQ) tick_freq(ovpc_now());
    if (g_state.gpu_slot && (g_state.observations.due_sources & (OVPC_SOURCE_GPU_CLOCK | OVPC_SOURCE_GPU_UTIL)))
    {
        ovpc_gpu_set_read_mode(g_state.samplers.gpu, OVPC_GPU_READ_FINAL);
        tick_gpu(ovpc_now());
        ovpc_gpu_set_read_mode(g_state.samplers.gpu, OVPC_GPU_READ_SAMPLER);
    }
    g_state.observations.due = saved_due;
    g_state.observations.due_sources = saved_sources;
    g_state.observations.record_due_only = saved_record_due;
}
#endif

/* Called under sampling. Failures must replace availability, while a
 * deliberate no-acquisition interval (GPM's, or the macOS GPU's between its
 * one-second reads) preserves its earlier observation. */
static void invalidate_due(bool preserve_gpm)
{
    if (g_state.observations.due.enabled[OVPC_M_GPU_PROCESS_MEMORY] && g_state.gpu_slot)
    {
        for (int i = 0; i < ovpc_gpu_count(g_state.samplers.gpu); ++i)
        {
            gpu_slots* slots = &g_state.gpu_slot[i];
            for (int k = 0; k < slots->process.observed_count; ++k)
                slots->process.observed[k].value = (observation_cache){NAN, NAN, false};
        }
    }
    pthread_mutex_lock(&g_state.reg.lock);
    for (int i = 0; i < g_state.reg.count; ++i)
    {
        const uint8_t metric = g_state.observations.slot_metric[i];
        if (!metric || !g_state.observations.due.enabled[metric - 1]) continue;
        if (preserve_gpm && gpm_cached_slot(i)) continue;
#ifdef __APPLE__
        if (held_slot(i, metric)) continue;
#endif
        g_state.observations.latest[i] = (observation_cache){NAN, NAN, false};
    }
    pthread_mutex_unlock(&g_state.reg.lock);
}

static void acquire_due(double t, bool refresh_tree)
{
    if (g_state.observations.due_sources & OVPC_SOURCE_PROC) tick_cpu(t);
    if (g_state.gpu_slot)
    {
        if (g_state.observations.due_sources & (OVPC_SOURCE_GPU & ~OVPC_SOURCE_GPU_TELEMETRY)) tick_gpu(t);
        if (g_state.observations.due_sources & OVPC_SOURCE_GPU_TELEMETRY) tick_gpu_telemetry();
    }
    if (g_state.observations.due_sources & OVPC_SOURCE_FREQ) tick_freq(elapsed_since(&g_state.t0));
    if (g_state.observations.due_sources & (OVPC_SOURCE_STATUS | OVPC_SOURCE_MEMINFO))
        tick_memory_detail(elapsed_since(&g_state.t0));
    if (g_state.observations.due_sources & OVPC_SOURCE_TREE) tick_tree(elapsed_since(&g_state.t0), refresh_tree);
}

static void snapshot_encode(ovpc_snapshot_t* snapshot, ovpc_snapshot_mode_t mode,
                             const ovpc_metric_selection* selection)
{
    ovpc_buf b = {0};
    ovpc_buf_literal(&b, "{\"schema\":\"ovperf_collector.snapshot.v1\",\"mode\":");
    ovpc_buf_json_str(&b, mode == OVPC_SNAPSHOT_FRESH ? "fresh" : "latest");
    ovpc_buf_literal(&b, ",\"gpu_devices\":");
    ovpc_gpu_manifest_json(&b, g_state.samplers.gpu);
    ovpc_buf_literal(&b, ",\"timestamp\":");
    ovpc_buf_json_num(&b, snapshot->timestamp);
    ovpc_buf_literal(&b, ",\"metrics\":{");
    for (size_t i = 0; i < snapshot->count; ++i)
    {
        const ovpc_observation_t* v = &snapshot->entries[i].observation;
        if (i) ovpc_buf_putc(&b, ',');
        ovpc_buf_json_str(&b, v->name);
        ovpc_buf_literal(&b, ":{\"value\":");
        ovpc_buf_json_num(&b, v->value);
        ovpc_buf_literal(&b, ",\"unit\":");
        ovpc_buf_json_str(&b, v->unit);
        ovpc_buf_literal(&b, ",\"timestamp\":");
        ovpc_buf_json_num(&b, v->timestamp);
        ovpc_buf_literal(&b, ",\"age_seconds\":");
        ovpc_buf_json_num(&b, v->age_seconds);
        ovpc_buf_literal(&b, ",\"available\":");
        ovpc_buf_json_bool(&b, v->valid);
        ovpc_buf_literal(&b, ",\"fresh\":");
        ovpc_buf_json_bool(&b, v->fresh);
        ovpc_buf_putc(&b, '}');
    }
    ovpc_buf_literal(&b, "},\"selection\":{");
    bool first = true;
    for (int i = 0; i < OVPC_BUILTIN_COUNT; ++i)
    {
        /* The opt-in node CPU and MIG memory metrics are listed only when enabled.
         * A reader that keeps snapshots (one before and one after each frame, say)
         * parses and holds every entry, so two always-disabled entries would grow
         * each default snapshot and the objects its reader keeps. */
        if (!selection->enabled[i] && (i == OVPC_M_CPU_NODE_UTIL || i == OVPC_M_GPU_MIG_MEMORY_USED)) continue;
        if (!first) ovpc_buf_putc(&b, ',');
        first = false;
        ovpc_buf_json_str(&b, ovpc_builtin_metrics[i].name);
        ovpc_buf_literal(&b, ":{\"enabled\":");
        ovpc_buf_json_bool(&b, selection->enabled[i]);
        ovpc_buf_literal(&b, ",\"hz\":");
        ovpc_buf_json_num(&b, selection->hz[i]);
        ovpc_buf_putc(&b, '}');
    }
    ovpc_buf_literal(&b, "}}");
    ovpc_buf_putc(&b, '\0');
    if (b.oom) ovpc_buf_free(&b);
    else snapshot->json = b.data;
}

static void snapshot_append(ovpc_snapshot_t* snapshot, const char* name, const char* unit,
                            const observation_cache* cached, bool fresh)
{
    snapshot_entry* entry = &snapshot->entries[snapshot->count++];
    snprintf(entry->name, sizeof entry->name, "%s", name);
    snprintf(entry->unit, sizeof entry->unit, "%s", unit);
    entry->observation = (ovpc_observation_t){
        entry->name, entry->unit,
        cached->valid ? cached->value : NAN,
        cached->valid ? cached->timestamp : NAN,
        cached->valid ? fmax(0.0, snapshot->timestamp - cached->timestamp) : NAN,
        cached->valid, cached->valid && fresh
    };
}

static void refresh_snapshot_sources(void)
{
    const ovpc_metric_selection saved_due = g_state.observations.due;
    const unsigned int saved_sources = g_state.observations.due_sources;
    const bool saved_record_due = g_state.observations.record_due_only;
    g_state.observations.due = g_state.config.metrics;
    g_state.observations.due_sources = g_state.config.metric_sources;
    if (ovpc_is_collecting()) g_state.observations.due_sources &= ~OVPC_SOURCE_GPU_GPM;
    g_state.observations.record_due_only = true;
    g_state.observations.in_snapshot = true;
    memset(g_state.observations.snapshot_refreshed, 0, sizeof g_state.observations.snapshot_refreshed);
    invalidate_due(ovpc_is_collecting());
#ifdef __APPLE__
    /* The IOReport clocks and GPU utilization are interval means. A query
     * measures from the previous query, on its own baseline, so it is fresh
     * and leaves the sampler's interval whole. */
    ovpc_freq_set_query(g_state.samplers.freq, true);
    ovpc_gpu_set_read_mode(g_state.samplers.gpu, OVPC_GPU_READ_QUERY);
#endif
    acquire_due(elapsed_since(&g_state.t0), true);
#ifdef __APPLE__
    ovpc_freq_set_query(g_state.samplers.freq, false);
    ovpc_gpu_set_read_mode(g_state.samplers.gpu, OVPC_GPU_READ_SAMPLER);
#endif
    g_state.observations.in_snapshot = false;
    g_state.observations.due = saved_due;
    g_state.observations.due_sources = saved_sources;
    g_state.observations.record_due_only = saved_record_due;
}

static size_t snapshot_entry_count(void)
{
    size_t count = 0;
    for (int i = 0; i < g_state.reg.count; ++i)
        if (g_state.observations.slot_metric[i] && !g_state.observations.process_memory_slot[i]) ++count;
    if (g_state.gpu_slot)
        for (int i = 0; i < ovpc_gpu_count(g_state.samplers.gpu); ++i)
            count += (size_t)g_state.gpu_slot[i].process.observed_count;
    return count;
}

static void snapshot_append_metrics(ovpc_snapshot_t* snapshot, ovpc_snapshot_mode_t mode)
{
    for (int i = 0; i < g_state.reg.count; ++i)
    {
        if (!g_state.observations.slot_metric[i] || g_state.observations.process_memory_slot[i]) continue;
        const ovpc_series* series = g_state.reg.slots[i];
        const observation_cache* cached = &g_state.observations.latest[i];
        snapshot_append(snapshot, series->name, series->unit, cached,
                        mode == OVPC_SNAPSHOT_FRESH && g_state.observations.snapshot_refreshed[i]);
    }
}

static void snapshot_append_processes(ovpc_snapshot_t* snapshot, ovpc_snapshot_mode_t mode)
{
    if (!g_state.gpu_slot) return;
    for (int i = 0; i < ovpc_gpu_count(g_state.samplers.gpu); ++i)
    {
        const gpu_slots* slots = &g_state.gpu_slot[i];
        const ovpc_gpu_device* device = ovpc_gpu_device_at(g_state.samplers.gpu, i);
        for (int k = 0; k < slots->process.observed_count; ++k)
        {
            char name[OVPC_NAME_MAX];
            snprintf(name, sizeof name, "gpu.%s.process.pid%u.memory_bytes",
                     device->series_id, slots->process.observed[k].pid);
            snapshot_append(snapshot, name, "B", &slots->process.observed[k].value,
                            mode == OVPC_SNAPSHOT_FRESH);
        }
    }
}

ovpc_result_t ovpc_snapshot_capture(ovpc_snapshot_mode_t mode, ovpc_snapshot_t** out)
{
    if (out) *out = NULL;
    if (!out || (mode != OVPC_SNAPSHOT_LATEST && mode != OVPC_SNAPSHOT_FRESH) ||
        ovpc_core_on_guarded_thread())
    {
        ovpc_set_error("ovpc_snapshot_capture: invalid output/mode or called inside a collector callback");
        return (ovpc_result_t){OVPC_API_ERROR_INVALID_ARGUMENT};
    }
    if (!state_enter())
    {
        ovpc_set_error("ovpc_snapshot_capture: collector is not initialized");
        return (ovpc_result_t){OVPC_API_ERROR_NOT_RUNNING};
    }
    ovpc_snapshot_t* snapshot = calloc(1, sizeof *snapshot);
    if (!snapshot)
    {
        state_leave();
        ovpc_set_error("ovpc_snapshot_capture: allocation failed");
        return (ovpc_result_t){OVPC_API_ERROR_OUT_OF_MEMORY};
    }
    pthread_mutex_lock(&g_state.sampling);
    if (mode == OVPC_SNAPSHOT_FRESH) refresh_snapshot_sources();
    struct timespec timestamp;
    clock_gettime(CLOCK_MONOTONIC, &timestamp);
    snapshot->timestamp = (double)timestamp.tv_sec + (double)timestamp.tv_nsec * 1e-9;
    const ovpc_metric_selection selection = g_state.config.metrics;
    pthread_mutex_lock(&g_state.reg.lock);
    const size_t count = snapshot_entry_count();
    snapshot->entries = count ? calloc(count, sizeof *snapshot->entries) : NULL;
    if (snapshot->entries)
    {
        snapshot_append_metrics(snapshot, mode);
        snapshot_append_processes(snapshot, mode);
    }
    if (!count || snapshot->entries) snapshot_encode(snapshot, mode, &selection);
    pthread_mutex_unlock(&g_state.reg.lock);
    pthread_mutex_unlock(&g_state.sampling);
    state_leave();
    if (!snapshot->json)
    {
        ovpc_snapshot_destroy(snapshot);
        ovpc_set_error("ovpc_snapshot_capture: allocation failed");
        return (ovpc_result_t){OVPC_API_ERROR_OUT_OF_MEMORY};
    }
    *out = snapshot;
    return (ovpc_result_t){OVPC_API_SUCCESS};
}

size_t ovpc_snapshot_count(const ovpc_snapshot_t* snapshot)
{
    return snapshot ? snapshot->count : 0;
}

const ovpc_observation_t* ovpc_snapshot_at(const ovpc_snapshot_t* snapshot, size_t index)
{
    return snapshot && index < snapshot->count ? &snapshot->entries[index].observation : NULL;
}

double ovpc_snapshot_time(const ovpc_snapshot_t* snapshot)
{
    return snapshot ? snapshot->timestamp : NAN;
}

const char* ovpc_snapshot_json(const ovpc_snapshot_t* snapshot)
{
    return snapshot ? snapshot->json : NULL;
}

void ovpc_snapshot_destroy(ovpc_snapshot_t* snapshot)
{
    if (!snapshot) return;
    free(snapshot->entries);
    free(snapshot->json);
    free(snapshot);
}

/* A deferred periodic publication retains the recording for the next interval.
 * Synchronous callers always wait and never receive this private result. */
enum { OUTPUT_DEFERRED = 1 };
static bool emit_run(ovpc_buf* b, uint64_t session_id);
static int write_json_file(const char* path, const ovpc_buf* document, bool atomic, bool wait);

/* Called while state is guarded; the resulting bytes have independent lifetime. */
static int capture_run(ovpc_buf* document, uint64_t session_id)
{
    if (!emit_run(document, session_id)) return OVPC_ERR_INVALID;
    return document->oom ? OVPC_ERR_NOMEM : OVPC_OK;
}

/* Writes the run document to a temporary beside the target and renames it over,
 * so a flush killed halfway leaves the previous complete file rather than a
 * truncated one. Concurrent flushes each own a different temporary inode. */
static int flush_to_disk(bool automatic)
{
    if (!state_enter())
    {
        ovpc_set_error("ovpc_flush_now: collector is not initialized");
        return OVPC_ERR_NOT_RUNNING;
    }
    char path[OVPC_FLUSH_PATH_MAX];
    pthread_mutex_lock(&g_state.misc);
    snprintf(path, sizeof path, "%s", g_state.autoflush.flush_path);
    pthread_mutex_unlock(&g_state.misc);
    ovpc_buf document = {0};
    int rc = path[0] ? capture_run(&document, 0) : OVPC_ERR_INVALID;
    state_leave();
    if (rc == OVPC_OK) rc = write_json_file(path, &document, true, !automatic);
    ovpc_buf_free(&document);
    if (!path[0])
    {
        ovpc_set_error("ovpc_flush_now: no flush path configured");
        return OVPC_ERR_INVALID;
    }
    if (rc < OVPC_OK)
    {
        char error[sizeof path + 64];
        snprintf(error, sizeof error, "ovpc_flush_now: cannot write '%s' (code %d)", path, rc);
        ovpc_set_error(error);
    }
    return rc;
}

static void maybe_flush(double t)
{
    pthread_mutex_lock(&g_state.misc);
    const uint64_t every = g_state.autoflush.flush_seconds;
    const bool due = every && t >= g_state.autoflush.next_flush;
    if (due)
    {
        g_state.autoflush.next_flush = t + (double)every;
    }
    pthread_mutex_unlock(&g_state.misc);
    if (due)
    {
        flush_to_disk(true);
    }
}

static struct timespec sampling_deadline(double next)
{
    /* A one-second housekeeping wake notices changed auto-flush settings even
     * when every automatic metric is disabled. No source queries run then. */
    struct timespec deadline = g_state.t0;
    double seconds;
    const double fractional = modf(next, &seconds);
    deadline.tv_sec += (time_t)seconds;
    deadline.tv_nsec += (long)(fractional * 1e9);
    if (deadline.tv_nsec >= 1000000000L)
    {
        deadline.tv_nsec -= 1000000000L;
        ++deadline.tv_sec;
    }
    return deadline;
}

static void* sampler_main(void* arg)
{
    (void)arg;
    tls_alive_owner = true;
#if defined(__GLIBC__)
    pthread_setname_np(pthread_self(), "ovpc-sampler");
#elif defined(__APPLE__)
    pthread_setname_np("ovpc-sampler");
#endif
    /* Start creates this thread before replacing the previous recording.
     * Its sampling lock is the admission gate for that infallible reset. */
    pthread_mutex_lock(&g_state.sampling);
    pthread_mutex_unlock(&g_state.sampling);
    ovpc_metric_schedule schedule;
    ovpc_schedule_init(&schedule, &g_state.config.metrics, elapsed_since(&g_state.t0));
#ifdef __APPLE__
    /* The CPU clocks are means over an interval, and the shortest interval
     * that is reported sets their fastest rate: a faster selection is read at
     * that rate. Their first read comes once the recording has run for that
     * long, not in the sweep at its start, which would cover under a
     * millisecond. It comes on a sweep of the fastest selected metric. */
    for (int i = 0; i < OVPC_BUILTIN_COUNT; ++i)
        if (ovpc_builtin_metrics[i].sources & OVPC_SOURCE_FREQ)
            schedule.period[i] = fmax(schedule.period[i], OVPC_MACOS_MIN_INTERVAL_S);
    double sweep = INFINITY;
    for (int i = 0; i < OVPC_BUILTIN_COUNT; ++i) sweep = fmin(sweep, schedule.period[i]);
    const double first = isfinite(sweep) ? ceil(OVPC_MACOS_MIN_INTERVAL_S / sweep - 1e-9) * sweep : 0.0;
    for (int i = 0; i < OVPC_BUILTIN_COUNT; ++i)
        if (ovpc_builtin_metrics[i].sources & OVPC_SOURCE_FREQ) schedule.next[i] += first;
#endif
    /* Opening the tree already discovers its members. Refresh on a due tree
     * read, at most once a second, or at the existing explicit boundaries. */
    double next_tree = TREE_PERIOD_S;

    while (!atomic_load_explicit(&g_stop, memory_order_acquire))
    {
        pthread_mutex_lock(&g_state.sampling);
        const double t = elapsed_since(&g_state.t0);
        g_state.observations.due_sources = ovpc_schedule_due(&schedule, t, &g_state.observations.due);
        g_state.observations.record_due_only = true;
        const bool refresh = (g_state.observations.due_sources & OVPC_SOURCE_TREE) && t >= next_tree;
        if (refresh) next_tree = t + TREE_PERIOD_S;
        invalidate_due(true);
        acquire_due(t, refresh);
        const ovpc_metric_selection attempted = g_state.observations.due;
        g_state.observations.record_due_only = false;
        pthread_mutex_unlock(&g_state.sampling);
        maybe_flush(elapsed_since(&g_state.t0));

        const double completed = elapsed_since(&g_state.t0);
        double next = fmin(ovpc_schedule_advance(&schedule, completed, &attempted), completed + 1.0);
        pthread_mutex_lock(&g_state.misc);
        if (g_state.autoflush.flush_seconds) next = fmin(next, fmax(completed, g_state.autoflush.next_flush));
        pthread_mutex_unlock(&g_state.misc);
        const struct timespec deadline = sampling_deadline(next);
        pthread_mutex_lock(&g_state.sampling);
        /* Stop and wait share a mutex, so stopping just before the wait cannot
         * lose its wakeup. Spurious wakes retain the same absolute deadline. */
        while (!atomic_load_explicit(&g_stop, memory_order_acquire) &&
               pthread_cond_timedwait(&g_state.wake, &g_state.sampling, &deadline) == 0)
        {
            /* Retry spurious wakes against the same absolute deadline. */
        }
        pthread_mutex_unlock(&g_state.sampling);
    }
    return NULL;
}

bool ovpc_core_gpu_selection_matches(const ovpc_metric_selection* selection)
{
    /* Called with API reference lock held; initialization/shutdown cannot race. */
    return ovpc_gpu_selection_matches(g_state.samplers.gpu, selection);
}

/* -------------------------------------------------------------- lifecycle */
static int normalize_config(const ovpc_config* cfg, ovpc_config* out)
{
    *out = ovpc_config_default();
    ovpc_config c = *out;
    if (cfg)
    {
        /* Honour only the prefix a caller compiled against. */
        const size_t n = cfg->struct_size && cfg->struct_size < sizeof c ? cfg->struct_size
                                                                        : sizeof c;
        memcpy(&c, cfg, n);
        c.struct_size = (uint32_t)sizeof c;
        if (!c.component)
        {
            c.component = "ovperf_collector";
        }
        if (!(c.sample_hz > 0.0))
        {
            c.sample_hz = 10.0;
        }
        /* A rate above this cannot be met -- one tick is tens of microseconds
         * of /proc reads -- so accepting it only spins a core at 100%.
         * Rejecting is kinder than silently sampling as fast as it can. */
        if (c.sample_hz > OVPC_MAX_SAMPLE_HZ)
        {
            return OVPC_ERR_INVALID;
        }
    }

    *out = c;
    return OVPC_OK;
}

static void configure_sampling(const ovpc_config* c, double gpu_telemetry_hz,
                               const ovpc_metric_selection* selection)
{
    if (selection) g_state.config.metrics = *selection;
    else
    {
        ovpc_metrics_defaults(&g_state.config.metrics, c->per_core_freq != 0);
        ovpc_metrics_legacy_rates(&g_state.config.metrics, c->sample_hz, gpu_telemetry_hz);
    }
    /* Existing source gates remain authoritative. Selection describes the
     * configured sampler, not a promise that hardware supports each value. */
    for (int i = 0; i < OVPC_BUILTIN_COUNT; ++i)
    {
        const unsigned int source = ovpc_builtin_metrics[i].sources;
        if ((!c->collect_gpu && (source & OVPC_SOURCE_GPU)) ||
            (!c->collect_gpm && source == OVPC_SOURCE_GPU_GPM))
            g_state.config.metrics.enabled[i] = false;
    }
    /* Diagnostics share the fastest enabled process consumer's poll. They
     * cannot enable process acquisition by themselves or add another query. */
    double process_hz = 0;
    const int consumers[] = {OVPC_M_GPU_PROCESS_MEMORY, OVPC_M_GPU_MEMORY_ATTRIBUTED, OVPC_M_GPU_MEMORY_RESIDUAL};
    for (unsigned k = 0; k < sizeof consumers / sizeof consumers[0]; ++k)
        if (g_state.config.metrics.enabled[consumers[k]]) process_hz = fmax(process_hz, g_state.config.metrics.hz[consumers[k]]);
    for (int id = OVPC_M_GPU_PROCESS_COMPLETE; id <= OVPC_M_GPU_PROCESS_COUNT; ++id)
    {
        g_state.config.metrics.enabled[id] = process_hz > 0;
        g_state.config.metrics.hz[id] = process_hz > 0 ? process_hz : 10;
    }
    g_state.config.metric_sources = ovpc_metrics_sources(&g_state.config.metrics);
    snprintf(g_state.config.component, sizeof g_state.config.component, "%s", c->component);
    g_state.config.period = 1.0 / c->sample_hz;
    g_state.config.gpu_telemetry_requested_hz = gpu_telemetry_hz < 0.0 ? 2.0 : gpu_telemetry_hz;
    double telemetry_hz = 0;
    for (int i = 0; i < OVPC_BUILTIN_COUNT; ++i)
        if (g_state.config.metrics.enabled[i] && ovpc_builtin_metrics[i].sources == OVPC_SOURCE_GPU_TELEMETRY)
            telemetry_hz = fmax(telemetry_hz, g_state.config.metrics.hz[i]);
    /* Legacy summary only. metric_config is authoritative for individual rates. */
    g_state.config.gpu_telemetry_period = telemetry_hz > 0.0 ? 1.0 / telemetry_hz : 0.0;
    g_state.config.per_core_freq = g_state.config.metrics.enabled[OVPC_M_FREQ_PER_CORE];
    g_state.config.nvtx_counters = nvtx_counters_requested(c->nvtx_counters);
    g_state.config.pid = ovpc_proc_subject();
}

static int initialize_wakeup(void)
{
    pthread_condattr_t wake_attr;
    int wake_status = pthread_condattr_init(&wake_attr);
    if (wake_status == 0)
    {
        wake_status = pthread_condattr_setclock(&wake_attr, CLOCK_MONOTONIC);
        if (wake_status == 0)
        {
            wake_status = pthread_cond_init(&g_state.wake, &wake_attr);
        }
        pthread_condattr_destroy(&wake_attr);
    }
    return wake_status;
}

static void resolve_host_slots(void)
{
#define HOST_SLOT(field, id) g_state.field = builtin_slot(OVPC_M_##id, NULL, 0)
    HOST_SLOT(cpu_slots.s_cpu_proc, CPU_PROCESS_UTIL);
    HOST_SLOT(cpu_slots.s_cpu_user_s, CPU_USER);
    HOST_SLOT(cpu_slots.s_cpu_sys_s, CPU_SYSTEM);
    HOST_SLOT(cpu_slots.s_cpu_cuser_s, CPU_CHILDREN_USER);
    HOST_SLOT(cpu_slots.s_cpu_csys_s, CPU_CHILDREN_SYSTEM);
    HOST_SLOT(cpu_slots.s_cpu_sys, CPU_SYSTEM_UTIL);
    HOST_SLOT(cpu_slots.s_cpu_cgroup, CPU_CGROUP_UTIL);
    HOST_SLOT(cpu_slots.s_cpu_node, CPU_NODE_UTIL);
    HOST_SLOT(frequency.s_freq_min, FREQ_MIN);
    HOST_SLOT(frequency.s_freq_mean, FREQ_MEAN);
    HOST_SLOT(frequency.s_freq_max, FREQ_MAX);
    HOST_SLOT(host_slots.s_rss, RSS);
    HOST_SLOT(host_slots.s_rss_anon, RSS_ANON);
    HOST_SLOT(host_slots.s_rss_file, RSS_FILE);
    HOST_SLOT(host_slots.s_rss_shmem, RSS_SHMEM);
    HOST_SLOT(host_slots.s_peak_rss, PEAK_RSS);
    HOST_SLOT(host_slots.s_io[0], IO_READ);
    HOST_SLOT(host_slots.s_io[1], IO_WRITE);
    HOST_SLOT(host_slots.s_io[2], IO_RCHAR);
    HOST_SLOT(host_slots.s_io[3], IO_WCHAR);
    HOST_SLOT(host_slots.s_tree_rss, TREE_RSS);
    HOST_SLOT(host_slots.s_tree_procs, TREE_COUNT);
    HOST_SLOT(host_slots.s_threads, THREADS);
    HOST_SLOT(host_slots.s_sys_mem_avail, SYSTEM_MEMORY);
#undef HOST_SLOT

}

static bool resolve_frequency_slots(void)
{
    if (g_state.config.per_core_freq)
    {
        g_state.frequency.s_freq_core_count = ovpc_freq_count(g_state.samplers.freq);
        g_state.frequency.s_freq_core =
            (int32_t*)calloc((size_t)(g_state.frequency.s_freq_core_count ? g_state.frequency.s_freq_core_count : 1),
                             sizeof(int32_t));
        g_state.frequency.freq_scratch = (double*)calloc(
            (size_t)(g_state.frequency.s_freq_core_count ? g_state.frequency.s_freq_core_count : 1), sizeof(double));
        if (!g_state.frequency.s_freq_core || !g_state.frequency.freq_scratch)
        {
            g_state.observations.setup_error = OVPC_ERR_NOMEM;
            return false;
        }
        for (int i = 0; i < g_state.frequency.s_freq_core_count; ++i)
        {
            g_state.frequency.s_freq_core[i] = builtin_slot(OVPC_M_FREQ_PER_CORE, NULL, (unsigned int)i);
        }
    }
    return true;
}

int ovpc_core_initialize(const ovpc_config* cfg, double gpu_telemetry_hz, const ovpc_metric_selection* selection)
{
    pthread_mutex_lock(&g_lifecycle);
    if (atomic_load_explicit(&g_initialized, memory_order_acquire))
    {
        /* Two OV libraries in one process must not fight over the sampler. */
        pthread_mutex_unlock(&g_lifecycle);
        return OVPC_ERR_ALREADY_RUNNING;
    }

    ovpc_config c;
    const int config_status = normalize_config(cfg, &c);
    if (config_status != OVPC_OK)
    {
        pthread_mutex_unlock(&g_lifecycle);
        return config_status;
    }

    if (!isfinite(gpu_telemetry_hz) || gpu_telemetry_hz < -1.0)
    {
        pthread_mutex_unlock(&g_lifecycle);
        return OVPC_ERR_INVALID;
    }

    memset(&g_state, 0, sizeof g_state);
    configure_sampling(&c, gpu_telemetry_hz, selection);
    const int wake_status = initialize_wakeup();
    if (wake_status != 0)
    {
        /* No source, mutex or sampler exists yet, so failed setup leaves a
         * stopped collector that a later initialize can safely retry. */
        memset(&g_state, 0, sizeof g_state);
        pthread_mutex_unlock(&g_lifecycle);
        return OVPC_ERR_IO;
    }
    pthread_mutex_init(&g_state.misc, NULL);
    pthread_mutex_init(&g_state.sampling, NULL);
    ovpc_registry_init(&g_state.reg,
                      atomic_load_explicit(&g_generation, memory_order_acquire));
    /* After init: it zeroes the registry. */
    g_state.reg.max_samples = c.max_samples;
    clock_gettime(CLOCK_MONOTONIC, &g_state.t0);
    atomic_store_explicit(&g_clock_origin,
        (double)g_state.t0.tv_sec + (double)g_state.t0.tv_nsec * 1e-9, memory_order_relaxed);
    /* Run timestamps are seconds since t0, so the init anchor is taken here,
     * at that origin, and not after the sources below have opened: NVML
     * initialization alone can take a large part of a second, and an anchor
     * taken after it would shift every joined timestamp by that much. */
    add_process_start_anchor();
    add_anchor_at("init", &g_state.t0);
    g_state.anchors.initial_anchor_count = g_state.anchors.anchor_count;
    /* Initialization is published after every source and slot exists. */

    ovpc_nvtx_startup(g_state.config.component, c.nvtx);

    g_state.samplers.proc = ovpc_proc_open_selected(g_state.config.metric_sources);
    g_state.samplers.tree = (g_state.config.metric_sources & OVPC_SOURCE_TREE) ? ovpc_tree_open() : NULL;
    g_state.samplers.freq = (g_state.config.metric_sources & OVPC_SOURCE_FREQ) ? ovpc_freq_open() : NULL;
    /* Hardware identity remains available when automatic GPU series are off. */
    g_state.samplers.gpu = c.collect_gpu
        ? ovpc_gpu_open_selected(c.collect_gpm != 0, &g_state.config.metrics) : NULL;
#ifdef __APPLE__
    ovpc_gpu_prime(g_state.samplers.gpu);
    /* The hardware record names the clock source, which takes a probe that
     * runs once per process. Here it runs under the lifecycle lock, which a
     * fork waits for; started later by a thread that only asks for the
     * record, a fork could catch it halfway. With the source turned off
     * nothing is probed here; a probe that runs later is started over in a
     * forked child. */
    (void)ovpc_freq_probe_source();
#endif
    if (g_state.config.metrics.device_count &&
        (!g_state.samplers.gpu || !ovpc_gpu_selection_matches(g_state.samplers.gpu, &g_state.config.metrics)))
    {
        char error[512];
        snprintf(error, sizeof error, "GPU selection failed: %s", ovpc_gpu_error(g_state.samplers.gpu));
        ovpc_set_error(error);
        g_state.observations.setup_error = OVPC_ERR_INVALID;
        goto setup_failed;
    }
    if (g_state.config.gpu_telemetry_period > 0.0) ovpc_gpu_telemetry_enable(g_state.samplers.gpu);

    resolve_host_slots();
    if (!resolve_frequency_slots()) goto setup_failed;
    if (!resolve_gpu_slots()) g_state.observations.setup_error = OVPC_ERR_NOMEM;
    if (g_state.observations.setup_error) goto setup_failed;

    atomic_store_explicit(&g_stop, false, memory_order_release);
    /* Everything a public entry point can reach now exists. */
    atomic_store_explicit(&g_initialized, true, memory_order_release);
    pthread_mutex_unlock(&g_lifecycle);
    return OVPC_OK;

setup_failed:
    {
        const int rc = g_state.observations.setup_error;
        ovpc_proc_close(g_state.samplers.proc);
        ovpc_tree_close(g_state.samplers.tree);
        ovpc_freq_close(g_state.samplers.freq);
        ovpc_gpu_close(g_state.samplers.gpu);
        ovpc_nvtx_teardown();
        free(g_state.frequency.s_freq_core);
        free(g_state.frequency.freq_scratch);
        free(g_state.gpu_slot);
        ovpc_registry_free(&g_state.reg);
        pthread_mutex_destroy(&g_state.misc);
        pthread_cond_destroy(&g_state.wake);
        pthread_mutex_destroy(&g_state.sampling);
        memset(&g_state, 0, sizeof g_state);
        pthread_mutex_unlock(&g_lifecycle);
        return rc;
    }
}

int ovpc_core_start(void)
{
    if (ovpc_core_on_guarded_thread()) return OVPC_ERR_INVALID;
    pthread_mutex_lock(&g_lifecycle);
    if (!ovpc_is_initialized())
    {
        pthread_mutex_unlock(&g_lifecycle);
        return OVPC_ERR_NOT_RUNNING;
    }
    if (ovpc_is_running())
    {
        pthread_mutex_unlock(&g_lifecycle);
        return OVPC_ERR_ALREADY_RUNNING;
    }
    pthread_rwlock_wrlock(&g_alive);
    tls_alive_owner = true;
    pthread_mutex_lock(&g_state.sampling);
    const int rc = pthread_create(&g_state.thread, NULL, sampler_main, NULL);
    if (rc != 0)
    {
        /* No recording state changes until its sampler exists. A failed
         * restart must leave the last stopped export and observations intact. */
        pthread_mutex_unlock(&g_state.sampling);
        tls_alive_owner = false;
        pthread_rwlock_unlock(&g_alive);
        pthread_mutex_unlock(&g_lifecycle);
        return OVPC_ERR_IO;
    }
    /* A new recording owns new statistics; registrations remain valid across
     * stop/start. Keeping an old sample would integrate across the idle gap. */
    pthread_mutex_lock(&g_state.reg.lock);
    for (int i = 0; i < g_state.reg.count; ++i)
    {
        ovpc_series* s = g_state.reg.slots[i];
        s->n = 0;
        s->seen = 0;
        s->stride = 1;
        s->min = INFINITY;
        s->max = -INFINITY;
        s->area = s->span = s->last_v = s->last_t = 0.0;
        s->has_last = false;
    }
    pthread_mutex_unlock(&g_state.reg.lock);
    g_state.sessions.session_count = 0;
    g_state.annotations.annotation_count = g_state.annotations.annotations_dropped = 0;
    g_state.anchors.anchor_count = g_state.anchors.initial_anchor_count;
    for (int i = 0; i < g_state.ticks.tick_count; ++i) g_state.ticks.tick_last[i] = -1.0;
    g_state.observations.recording = atomic_fetch_add_explicit(&g_recording, 1, memory_order_relaxed);
    memset(g_state.observations.latest, 0, sizeof g_state.observations.latest);
    if (g_state.gpu_slot)
        for (int i = 0; i < ovpc_gpu_count(g_state.samplers.gpu); ++i)
            g_state.gpu_slot[i].process.observed_count = 0;
    ovpc_proc_reset_rates(g_state.samplers.proc);
#ifdef __APPLE__
    ovpc_freq_reset(g_state.samplers.freq);
#endif
    ovpc_gpu_reset_rates(g_state.samplers.gpu);
    ovpc_benchmark_clear(&g_state.metadata.benchmark_stop);
    g_state.config.benchmark_details = ovpc_benchmark_details_requested();
    ovpc_benchmark_capture(&g_state.metadata.benchmark_start, g_state.samplers.gpu,
                           g_state.config.benchmark_details);
    g_state.autoflush.next_flush = ovpc_now() + (double)g_state.autoflush.flush_seconds;
    atomic_store_explicit(&g_stop, false, memory_order_release);
    atomic_store_explicit(&g_running, true, memory_order_release);
    g_state.thread_started = true;
    if (g_state.config.nvtx_counters)
    {
        ovpc_buf identity = {0};
        ovpc_buf_literal(&identity, "ovperf_collector.gpu_devices:");
        ovpc_gpu_manifest_json(&identity, g_state.samplers.gpu);
        /* ovpc_buf appends bytes, not C strings. NVTX reads through the NUL. */
        ovpc_buf_putc(&identity, '\0');
        if (!identity.oom && identity.data)
            ovpc_nvtx_mark(0, identity.data, ovpc_payload_none(), 0);
        ovpc_buf_free(&identity);
    }
    pthread_mutex_unlock(&g_state.sampling);
    tls_alive_owner = false;
    pthread_rwlock_unlock(&g_alive);
    pthread_mutex_unlock(&g_lifecycle);
    return OVPC_OK;
}

static void stop_locked(void)
{
    const bool was_running = ovpc_is_running();
    atomic_store_explicit(&g_stop, true, memory_order_release);
    /* Order matters, and it is the reverse of the obvious one. The write side
     * is taken BEFORE the sampler is joined: it drains every caller out of the
     * guarded entry points and, being writer-preferring, admits no new one.
     * Only then is the sampler joined. The sampler needs the registry mutex
     * to finish its tick, and with the callers drained nobody else can hold
     * it, so the join is bounded by one tick.
     *
     * The other order -- join, then write lock -- is the one this replaced,
     * and it hangs: a tick blocks on the registry mutex behind a caller
     * formatting a summary, that caller finishes and starts the next one,
     * another caller is already behind it, and the sampler never gets a turn
     * while the joining thread waits for it. Four threads polling
     * ovpc_summary_json against a 200 Hz sampler reproduced it in seconds at
     * -O2 (c/tests/summary_race_repro.c, now ctest summary_race). */
    if (g_state.thread_started)
    {
        /* Drain public callers before taking sampling, preserving the same
         * lock order as the join. Signal while holding the wait's mutex. */
        pthread_mutex_lock(&g_state.sampling);
        pthread_cond_signal(&g_state.wake);
        pthread_mutex_unlock(&g_state.sampling);
        pthread_join(g_state.thread, NULL);
        g_state.thread_started = false;
    }

    if (was_running)
    {
        /* Final boundary reads belong to a recording, never to init-only use. */
        tick_memory_detail(ovpc_now());
        tick_tree(ovpc_now(), true);
#ifdef __APPLE__
        tick_interval_final();
#endif
        add_anchor("stop");
    }

    /* Close sessions the caller left open so an exported window is never
     * half-defined. */
    pthread_mutex_lock(&g_state.misc);
    const double t = ovpc_now();
    for (int i = 0; i < g_state.sessions.session_count; ++i)
    {
        if (!isfinite(g_state.sessions.sessions[i].t_end))
        {
            g_state.sessions.sessions[i].t_end = t;
        }
    }
    pthread_mutex_unlock(&g_state.misc);

    /* Reading NUMA maps may take time. Close the measured windows first. */
    if (was_running)
        ovpc_benchmark_capture(&g_state.metadata.benchmark_stop, g_state.samplers.gpu,
                               g_state.config.benchmark_details);

    /* Nobody is inside a guarded entry point: readers were drained above and
     * the sampler is joined. Callers queued on the read side see this store
     * when they get in and leave without touching g_state. */
    atomic_store_explicit(&g_running, false, memory_order_release);
    ovpc_gpu_reset_rates(g_state.samplers.gpu);
}

int ovpc_core_stop(void)
{
    if (ovpc_core_on_guarded_thread()) return OVPC_ERR_INVALID;
    pthread_mutex_lock(&g_lifecycle);
    if (!ovpc_is_initialized() || !ovpc_is_running())
    {
        pthread_mutex_unlock(&g_lifecycle);
        return OVPC_ERR_NOT_RUNNING;
    }
    atomic_store_explicit(&g_stop, true, memory_order_release);
    pthread_rwlock_wrlock(&g_alive);
    tls_alive_owner = true;
    stop_locked();
    tls_alive_owner = false;
    pthread_rwlock_unlock(&g_alive);
    pthread_mutex_unlock(&g_lifecycle);
    return OVPC_OK;
}

int ovpc_core_shutdown(void)
{
    if (ovpc_core_on_guarded_thread()) return OVPC_ERR_INVALID;
    pthread_mutex_lock(&g_lifecycle);
    if (!ovpc_is_initialized())
    {
        pthread_mutex_unlock(&g_lifecycle);
        return OVPC_OK;
    }
    atomic_store_explicit(&g_stop, true, memory_order_release);
    pthread_rwlock_wrlock(&g_alive);
    tls_alive_owner = true;
    stop_locked();
    atomic_store_explicit(&g_initialized, false, memory_order_release);

    ovpc_benchmark_clear(&g_state.metadata.benchmark_start);
    ovpc_benchmark_clear(&g_state.metadata.benchmark_stop);
    ovpc_proc_close(g_state.samplers.proc);
    ovpc_tree_close(g_state.samplers.tree);
    ovpc_freq_close(g_state.samplers.freq);
    ovpc_gpu_close(g_state.samplers.gpu);
    ovpc_nvtx_teardown();
    free(g_state.frequency.s_freq_core);
    free(g_state.frequency.freq_scratch);
    free(g_state.gpu_slot);
    ovpc_registry_free(&g_state.reg);
    pthread_mutex_destroy(&g_state.misc);
    pthread_cond_destroy(&g_state.wake);
    pthread_mutex_destroy(&g_state.sampling);
    memset(&g_state, 0, sizeof g_state);
    atomic_fetch_add_explicit(&g_generation, 1, memory_order_release);
    tls_alive_owner = false;
    pthread_rwlock_unlock(&g_alive);
    pthread_mutex_unlock(&g_lifecycle);
    return OVPC_OK;
}

/* ---------------------------------------------------------------- metrics */
uint32_t ovpc_generation(void)
{
    return atomic_load_explicit(&g_generation, memory_order_acquire);
}

int32_t ovpc_metric(const char* name, const char* unit)
{
    return ovpc_metric_typed(name, unit, OVPC_METRIC_GAUGE);
}

int32_t ovpc_metric_typed(const char* name, const char* unit, ovpc_metric_kind_t kind)
{
    if ((unsigned)kind >= (unsigned)OVPC_METRIC_KIND_COUNT)
    {
        return OVPC_ERR_INVALID;
    }
    if (!state_enter())
    {
        return OVPC_ERR_NOT_RUNNING;
    }
    const int32_t h = ovpc_registry_slot_kind(&g_state.reg, name, unit, kind);
    state_leave();
    return h;
}

void ovpc_record(int32_t s, double value)
{
    if (collection_enter())
    {
        ovpc_registry_record(&g_state.reg, s, value, ovpc_now());
        state_leave();
    }
}

void ovpc_record_at(int32_t s, double value, double t)
{
    if (collection_enter())
    {
        ovpc_registry_record(&g_state.reg, s, value, t);
        state_leave();
    }
}

double ovpc_last(int32_t s)
{
    if (!state_enter())
    {
        return 0.0;
    }
    const double v = ovpc_registry_last(&g_state.reg, s);
    state_leave();
    return v;
}

/* ----------------------------------------------------------------- scopes */
static uint64_t scope_begin(uint32_t domain, const char* name, uint32_t color, int nvtx,
                            double* monotonic_start)
{
    if (!name || !collection_enter())
    {
        return 0;
    }
    traces_reconcile();
    if (tls_scope_depth >= SCOPE_DEPTH)
    {
        state_leave();
        return 0;
    }
    /* Truncating here would fold two different scope names into one series. */
    const size_t name_length = strnlen(name, OVPC_NAME_MAX);
    if (name_length > OVPC_NAME_MAX - sizeof("scope..duration_ms"))
    {
        state_leave();
        return 0;
    }
    scope_frame* f = &tls_scope[tls_scope_depth];
    /* Repeated/nested scopes usually reuse the same name at each depth. Keep
     * their registration in the existing bounded TLS stack. Names are immutable
     * until final shutdown; stop/start retains the registry. Compare content,
     * never caller addresses, since a caller may reuse a mutable name buffer. */
    if (!f->metric_name || f->name_length != name_length ||
        memcmp(f->metric_name + sizeof("scope.") - 1, name, name_length) != 0)
    {
        char nm[OVPC_NAME_MAX];
        snprintf(nm, sizeof nm, "scope.%s.duration_ms", name);
        const int32_t metric = duration_slot(nm, "ms");
        if (metric < 0)
        {
            state_leave();
            char error[512];
            snprintf(error, sizeof error, "ovpc_scope_begin: duration registration failed (code %d)", metric);
            ovpc_set_error(error);
            return 0;
        }
        f->slot = metric;
        f->metric_name = ovpc_registry_name(&g_state.reg, metric);
        f->name_length = name_length;
    }
    ++tls_scope_depth;
    f->token = atomic_fetch_add_explicit(&g_scope_token, 1, memory_order_relaxed);
    f->recording = g_state.observations.recording;
    /* Kept per frame because the pop has to name the same domain as the push,
     * and the caller is not asked for it twice. */
    f->nvtx_domain = domain;
    /* Recorded on the frame so the pop matches the push: flipping the switch
     * between begin and end must not unbalance the NVTX stack. */
    f->nvtx = nvtx != 0 && ovpc_nvtx_enabled();
    if (f->nvtx)
    {
        ovpc_nvtx_range_push(domain, name, ovpc_payload_none(), color);
    }
    if (monotonic_start)
    {
        *monotonic_start = ovpc_monotonic_seconds();
        f->t0 = *monotonic_start - atomic_load_explicit(&g_clock_origin, memory_order_relaxed);
    }
    else
        f->t0 = ovpc_now();
    state_leave();
    return f->token;
}

uint64_t ovpc_scope_begin(uint32_t domain, const char* name, uint32_t color, int nvtx)
{
    return scope_begin(domain, name, color, nvtx, NULL);
}

uint64_t ovpc_scope_begin_timed(uint32_t domain, const char* name, uint32_t color,
                               double* monotonic_start)
{
    return scope_begin(domain, name, color, 0, monotonic_start);
}

void ovpc_scope_end(uint64_t token)
{
    (void)ovpc_scope_end_elapsed(token);
}

double ovpc_scope_end_elapsed(uint64_t token)
{
    if (!token || !state_enter()) return NAN;
    traces_reconcile();
    /* Unwind to the named frame. Ending out of order is a caller bug, but
     * leaking every enclosing scope afterwards would be ours. */
    int i = tls_scope_depth - 1;
    while (i >= 0 && tls_scope[i].token != token)
    {
        i--;
    }
    if (i < 0)
    {
        state_leave();
        return NAN;
    }
    const double t = ovpc_now();
    const bool collecting = ovpc_is_collecting();
    double elapsed = NAN;
    for (int k = tls_scope_depth - 1; k >= i; --k)
    {
        if (tls_scope[k].nvtx)
        {
            ovpc_nvtx_range_pop(tls_scope[k].nvtx_domain);
        }
        if (!collecting || tls_scope[k].recording != g_state.observations.recording) continue;
        const double ms = (t - tls_scope[k].t0) * 1000.0;
        if (k == i) elapsed = t - tls_scope[k].t0;
        ovpc_registry_record(&g_state.reg, tls_scope[k].slot, ms, t);
        /* A scope is a duration and a span at once, so it feeds both shapes. */
        /* Labelled with the series name the registry already holds, so no
         * copy of the caller's string is needed and nothing can dangle. */
        const char* nm = tls_scope[k].metric_name;
        ovpc_emit_histogram(nm, ms, t);
        ovpc_emit_span(nm, tls_scope[k].token, tls_scope[k].t0, t);
    }
    tls_scope_depth = i;
    state_leave();
    return elapsed;
}

void ovpc_frame_tick(uint32_t domain, const char* name, uint32_t color)
{
    ovpc_frame_tick_n(domain, name, color, 1);
}

void ovpc_frame_tick_n(uint32_t domain, const char* name, uint32_t color, uint32_t count)
{
    if (!collection_enter())
    {
        return;
    }
    if (count == 0)
    {
        count = 1;
    }
    else if (count > 4096)
    {
        count = 4096;
    }
    const char* n = (name && *name) ? name : "frame";
    const double t = ovpc_now();

    pthread_mutex_lock(&g_state.misc);
    int idx = -1;
    for (int i = 0; i < g_state.ticks.tick_count; ++i)
    {
        if (strcmp(g_state.ticks.tick_name[i], n) == 0)
        {
            idx = i;
            break;
        }
    }
    double prev = -1.0;
    if (idx < 0)
    {
        if (g_state.ticks.tick_count < MAX_TICKS)
        {
            idx = g_state.ticks.tick_count++;
            snprintf(g_state.ticks.tick_name[idx], sizeof g_state.ticks.tick_name[idx], "%s", n);
            char nm[OVPC_NAME_MAX];
            if (snprintf(nm, sizeof nm, "rate.%s.interval_ms", n) >= (int)sizeof nm)
            {
                /* Same reason as scopes: a truncated name is a silent merge. */
                g_state.ticks.tick_count--;
                idx = -1;
            }
            else
            {
                g_state.ticks.tick_slot[idx] = duration_slot(nm, "ms");
                g_state.ticks.tick_last[idx] = t;
            }
        }
    }
    else
    {
        prev = g_state.ticks.tick_last[idx];
        g_state.ticks.tick_last[idx] = t;
    }
    const int32_t sl = idx >= 0 ? g_state.ticks.tick_slot[idx] : -1;
    pthread_mutex_unlock(&g_state.misc);

    if (prev >= 0.0 && sl >= 0)
    {
        /* One sample per frame, each the interval's share: n counts frames and
         * the summed intervals still span the wall time between ticks. */
        const double each = (t - prev) * 1000.0 / (double)count;
        for (uint32_t i = 0; i < count; ++i)
        {
            ovpc_registry_record(&g_state.reg, sl, each, t);
        }
    }
    ovpc_nvtx_mark(domain, n, ovpc_payload_none(), color);
    ovpc_emit_counter(n, (double)count, t);
    state_leave();
}

/* ------------------------------------------------------------ annotations */
ovpc_result_t ovpc_annotate(const char* name, const char* text)
{
    ovpc_result_t r;
    if (!state_enter())
    {
        ovpc_set_error("ovpc_annotate: collector is not running");
        r.status = OVPC_API_ERROR_NOT_RUNNING;
        return r;
    }
    if (!name || !*name)
    {
        state_leave();
        ovpc_set_error("ovpc_annotate: name is required");
        r.status = OVPC_API_ERROR_INVALID_ARGUMENT;
        return r;
    }
    const double t = ovpc_now();

    pthread_mutex_lock(&g_state.misc);
    const bool room = g_state.annotations.annotation_count < OVPC_MAX_ANNOTATIONS;
    if (room)
    {
        annotation* a = &g_state.annotations.annotations[g_state.annotations.annotation_count++];
        snprintf(a->name, sizeof a->name, "%s", name);
        snprintf(a->text, sizeof a->text, "%s", text ? text : "");
        a->t = t;
    }
    else
    {
        ++g_state.annotations.annotations_dropped;
    }
    pthread_mutex_unlock(&g_state.misc);

    /* The same instant on the Nsight timeline, so a capture and an export tell
     * the same story. Inert with no profiler attached. */
    ovpc_nvtx_mark(0, name, ovpc_payload_none(), 0);
    state_leave();

    if (!room)
    {
        char error[512];
        snprintf(error, sizeof error, "ovpc_annotate: annotation limit (%d) reached",
                          OVPC_MAX_ANNOTATIONS);
        ovpc_set_error(error);
        r.status = OVPC_API_ERROR_FULL;
        return r;
    }
    r.status = OVPC_API_SUCCESS;
    return r;
}

/* --------------------------------------------------------------- metadata */
ovpc_result_t ovpc_set_metadata(const char* key, const char* value)
{
    ovpc_result_t r;
    if (!state_enter())
    {
        ovpc_set_error("ovpc_set_metadata: collector is not running");
        r.status = OVPC_API_ERROR_NOT_RUNNING;
        return r;
    }
    if (!key || !*key)
    {
        state_leave();
        ovpc_set_error("ovpc_set_metadata: key is required");
        r.status = OVPC_API_ERROR_INVALID_ARGUMENT;
        return r;
    }
    bool room = true;
    pthread_mutex_lock(&g_state.misc);
    int idx = -1;
    for (int i = 0; i < g_state.metadata.metadata_count; ++i)
    {
        if (strncmp(g_state.metadata.metadata_key[i], key, OVPC_METADATA_KEY_MAX - 1) == 0)
        {
            idx = i;
            break;
        }
    }
    if (idx < 0)
    {
        if (g_state.metadata.metadata_count < OVPC_MAX_METADATA)
        {
            idx = g_state.metadata.metadata_count++;
            snprintf(g_state.metadata.metadata_key[idx], OVPC_METADATA_KEY_MAX, "%s", key);
        }
        else
        {
            room = false;
        }
    }
    if (idx >= 0)
    {
        snprintf(g_state.metadata.metadata_value[idx], OVPC_METADATA_VALUE_MAX, "%s", value ? value : "");
    }
    pthread_mutex_unlock(&g_state.misc);
    state_leave();
    if (!room)
    {
        char error[512];
        snprintf(error, sizeof error, "ovpc_set_metadata: metadata limit (%d keys) reached", OVPC_MAX_METADATA);
        ovpc_set_error(error);
        r.status = OVPC_API_ERROR_FULL;
        return r;
    }
    r.status = OVPC_API_SUCCESS;
    return r;
}

/* --------------------------------------------------------------- sessions */
uint64_t ovpc_session_begin(const char* name)
{
    if (!collection_enter())
    {
        return 0;
    }
    traces_reconcile();
    const bool nvtx = ovpc_nvtx_enabled() != 0;
    if (nvtx && tls_nvtx_session_depth >= OVPC_MAX_SESSIONS)
    {
        state_leave();
        ovpc_set_error("ovpc_session_begin: owner-thread NVTX range limit reached");
        return 0;
    }
    uint64_t id = 0;
    /* Include boundary tree readings in the same drain protocol as scheduled
     * ticks, so a concurrent close cannot miss their earlier timestamp. */
    if (!tls_alive_owner)
    {
        pthread_mutex_lock(&g_state.sampling);
    }
    /* Timestamp only after admission: an earlier capture could backdate the
     * boundary reading into a window another thread closed while we waited. */
    const double t = ovpc_now();
    pthread_mutex_lock(&g_state.misc);
    if (g_state.sessions.session_count < OVPC_MAX_SESSIONS)
    {
        session* s = &g_state.sessions.sessions[g_state.sessions.session_count++];
        s->id = id = atomic_fetch_add_explicit(&g_session_token, 1, memory_order_relaxed);
        snprintf(s->name, sizeof s->name, "%s", (name && *name) ? name : "session");
        s->t_begin = t;
        s->t_end = INFINITY;
    }
    pthread_mutex_unlock(&g_state.misc);
    if (id)
    {
        if (nvtx)
        {
            tls_nvtx_sessions[tls_nvtx_session_depth++] = id;
            ovpc_nvtx_session_push((name && *name) ? name : "session", id);
        }
        /* A boundary reading, so a window opened right after a worker was
         * spawned counts it from its first sample rather than from the next
         * discovery sweep, and so a window shorter than a tick still holds
         * one sample. */
        tick_tree(t, true);
    }
    if (!tls_alive_owner)
    {
        pthread_mutex_unlock(&g_state.sampling);
    }
    state_leave();
    return id;
}

void ovpc_session_end(uint64_t id)
{
    if (!id || !state_enter())
    {
        return;
    }
    traces_reconcile();
    const double t = ovpc_now();
    pthread_mutex_lock(&g_state.misc);
    for (int i = 0; i < g_state.sessions.session_count; ++i)
    {
        session* current = &g_state.sessions.sessions[i];
        if (current->id == id)
        {
            if (!isfinite(current->t_end)) current->t_end = t;
            break;
        }
    }
    pthread_mutex_unlock(&g_state.misc);
    int pending = tls_nvtx_session_depth - 1;
    while (pending >= 0 && tls_nvtx_sessions[pending] != id) --pending;
    if (pending >= 0)
    {
        /* End profiler capture at the caller's cutoff too. Driver latency
         * while draining must not become part of the MEASURE NVTX range.
         * The TLS ownership survives stop/start clearing the serialized list.
         * As with scopes, an out-of-order end unwinds the pending ranges. */
        for (int k = tls_nvtx_session_depth - 1; k >= pending; --k) ovpc_nvtx_range_pop(0);
        tls_nvtx_session_depth = pending;
    }
    /* Finish every automatic sample carrying an earlier timestamp before
     * returning. A duplicate end still drains: another caller may have set
     * t_end while the earlier GPU portion of a tick is pending. Later ticks
     * and boundary reads timestamp only after admission to this lock.
     * The sampler (or shutdown after join) must not wait on its own tick.
     * Re-entry from sampler callbacks is outside the callback contract. */
    if (!tls_alive_owner)
    {
        pthread_mutex_lock(&g_state.sampling);
        pthread_mutex_unlock(&g_state.sampling);
    }
    state_leave();
}

static bool session_window(uint64_t id, double* t0, double* t1)
{
    *t0 = -INFINITY;
    *t1 = INFINITY;
    if (!id)
    {
        return true;
    }
    bool found = false;
    pthread_mutex_lock(&g_state.misc);
    for (int i = 0; i < g_state.sessions.session_count; ++i)
    {
        if (g_state.sessions.sessions[i].id == id)
        {
            *t0 = g_state.sessions.sessions[i].t_begin;
            *t1 = g_state.sessions.sessions[i].t_end;
            found = true;
            break;
        }
    }
    pthread_mutex_unlock(&g_state.misc);
    return found;
}

/* ------------------------------------------------------------ serialising */
static int cmp_double(const void* a, const void* b)
{
    const double x = *(const double*)a;
    const double y = *(const double*)b;
    return (x > y) - (x < y);
}

/* Nearest-rank: no interpolation between samples that were never taken. */
static double percentile(const double* sorted, size_t n, double q)
{
    if (!n)
    {
        return NAN;
    }
    long k = (long)ceil(q / 100.0 * (double)n) - 1;
    if (k < 0)
    {
        k = 0;
    }
    if ((size_t)k >= n)
    {
        k = (long)n - 1;
    }
    return sorted[k];
}

typedef struct
{
    size_t n;
    double mean;
    double min;
    double max;
    double p50;
    double p95;
    double p99;
    double sum;
} window_stats;

static bool timestamp_in_window(double timestamp, double t0, double t1)
{
    return timestamp >= t0 && timestamp <= t1;
}

static bool reserve_window_scratch(double** scratch, size_t* capacity, size_t count)
{
    if (count > SIZE_MAX / sizeof **scratch)
    {
        return false;
    }
    if (*capacity >= count)
    {
        return *scratch != NULL;
    }
    double* values = (double*)realloc(*scratch, count * sizeof *values);
    if (!values)
    {
        return false;
    }
    *scratch = values;
    *capacity = count;
    return true;
}

/* Time-weighted mean over the window, and percentiles over the raw samples in
 * it. Weighting matters because sampler intervals jitter and an unweighted
 * mean under-weights exactly the stalls worth finding. */
static bool series_window_stats(const ovpc_series* s, double t0, double t1, window_stats* out,
                                double** scratch, size_t* scratch_cap)
{
    size_t count = 0;
    for (size_t i = 0; i < s->n; ++i)
    {
        if (timestamp_in_window(s->t[i], t0, t1))
        {
            count++;
        }
    }
    if (!count || !reserve_window_scratch(scratch, scratch_cap, count))
    {
        return false;
    }
    double area = 0.0;
    double span = 0.0;
    double last_v = 0.0;
    double last_t = 0.0;
    double sum = 0.0;
    bool has_last = false;
    double mn = INFINITY;
    double mx = -INFINITY;
    size_t k = 0;
    for (size_t i = 0; i < s->n; ++i)
    {
        if (!timestamp_in_window(s->t[i], t0, t1))
        {
            continue;
        }
        if (k >= count)
        {
            return false;
        }
        const double v = s->v[i];
        (*scratch)[k++] = v;
        sum += v;
        if (v < mn)
        {
            mn = v;
        }
        if (v > mx)
        {
            mx = v;
        }
        if (has_last)
        {
            const double dt = s->t[i] - last_t;
            if (dt > 0.0)
            {
                area += (v + last_v) * 0.5 * dt;
                span += dt;
            }
        }
        last_v = v;
        last_t = s->t[i];
        has_last = true;
    }
    qsort(*scratch, k, sizeof(double), cmp_double);
    out->n = k;
    out->mean = span > 0.0 ? area / span : last_v;
    out->min = mn;
    out->max = mx;
    /* A decimated series has dropped samples, so recomputing from what was
     * retained can miss the true extreme and skew the mean. For the whole-run
     * window the accumulators kept on every sample are exact, so prefer them.
     * A narrower window has no such accumulator and reports what it retained;
     * percentiles always come from retained samples. */
    if (s->stride > 1 && t0 == -INFINITY && t1 == INFINITY)
    {
        out->min = s->min;
        out->max = s->max;
        out->mean = s->span > 0.0 ? s->area / s->span : s->last_v;
    }
#ifdef __APPLE__
    /* Where the window holds interval means, the mean is theirs. */
    if (s->interval) (void)ovpc_series_interval_mean(s, t0, t1, &out->mean);
#endif
    out->p50 = percentile(*scratch, k, 50);
    out->p95 = percentile(*scratch, k, 95);
    out->p99 = percentile(*scratch, k, 99);
    out->sum = sum;
    return true;
}

static void emit_summary(ovpc_buf* b, double t0, double t1)
{
    double* scratch = NULL;
    size_t scratch_cap = 0;
    bool first = true;
    ovpc_buf_putc(b, '{');
    pthread_mutex_lock(&g_state.reg.lock);
    for (int32_t i = 0; i < g_state.reg.count; ++i)
    {
        const ovpc_series* s = g_state.reg.slots[i];
        window_stats w;
        if (!s || !series_window_stats(s, t0, t1, &w, &scratch, &scratch_cap))
        {
            continue;
        }
        if (!first)
        {
            ovpc_buf_putc(b, ',');
        }
        first = false;
        ovpc_buf_json_str(b, s->name);
        ovpc_buf_literal(b, ":{\"n\":");
        ovpc_buf_uint64(b, (uint64_t)w.n);
        ovpc_buf_literal(b, ",\"mean\":");
        ovpc_buf_json_num(b, w.mean);
        ovpc_buf_literal(b, ",\"min\":");
        ovpc_buf_json_num(b, w.min);
        ovpc_buf_literal(b, ",\"max\":");
        ovpc_buf_json_num(b, w.max);
        ovpc_buf_literal(b, ",\"p50\":");
        ovpc_buf_json_num(b, w.p50);
        ovpc_buf_literal(b, ",\"p95\":");
        ovpc_buf_json_num(b, w.p95);
        ovpc_buf_literal(b, ",\"p99\":");
        ovpc_buf_json_num(b, w.p99);
        ovpc_buf_literal(b, ",\"unit\":");
        ovpc_buf_json_str(b, s->unit);
        /* Additive to run.v1: a reader that does not know the key ignores it;
         * one that does no longer has to infer counter-ness from the name. */
        ovpc_buf_literal(b, ",\"kind\":");
        ovpc_buf_json_str(b, ovpc_metric_kind_name((ovpc_metric_kind_t)s->kind));
        /* A frame-tick series is the one duration whose samples tile the
         * clock: n frames over the summed intervals is the frame rate, exact
         * for the window and additive to run.v1. Scope durations do not tile
         * time, so they carry no rate. */
        if (s->kind == OVPC_METRIC_DURATION && strncmp(s->name, "rate.", 5) == 0 && w.sum > 0.0)
        {
            ovpc_buf_literal(b, ",\"hz\":");
            ovpc_buf_json_num(b, (double)w.n * 1000.0 / w.sum);
        }
        ovpc_buf_putc(b, '}');
    }
    pthread_mutex_unlock(&g_state.reg.lock);
    ovpc_buf_putc(b, '}');
    free(scratch);
}

static void emit_series_values(ovpc_buf* b, const ovpc_series* s, const double* values, double t0, double t1)
{
    bool first = true;
    for (size_t k = 0; k < s->n; ++k)
    {
        if (s->t[k] < t0 || s->t[k] > t1) continue;
        if (!first) ovpc_buf_putc(b, ',');
        first = false;
        ovpc_buf_json_num(b, values[k]);
    }
}

static void emit_one_series(ovpc_buf* b, const ovpc_series* s, double t0, double t1)
{
    ovpc_buf_literal(b, "{\"name\":");
    ovpc_buf_json_str(b, s->name);
    ovpc_buf_literal(b, ",\"unit\":");
    ovpc_buf_json_str(b, s->unit);
    ovpc_buf_literal(b, ",\"kind\":");
    ovpc_buf_json_str(b, ovpc_metric_kind_name((ovpc_metric_kind_t)s->kind));
    /* A consumer must be able to tell a thinned series from a dense one. */
    ovpc_buf_literal(b, ",\"stride\":");
    ovpc_buf_uint64(b, s->stride ? s->stride : 1u);
    ovpc_buf_literal(b, ",\"seen\":");
    ovpc_buf_uint64(b, s->seen);
    ovpc_buf_literal(b, ",\"t\":[");
    emit_series_values(b, s, s->t, t0, t1);
    ovpc_buf_literal(b, "],\"v\":[");
    emit_series_values(b, s, s->v, t0, t1);
    ovpc_buf_literal(b, "]}");
}

static void emit_series(ovpc_buf* b, double t0, double t1)
{
    bool first = true;
    ovpc_buf_putc(b, '[');
    pthread_mutex_lock(&g_state.reg.lock);
    for (int32_t i = 0; i < g_state.reg.count; ++i)
    {
        const ovpc_series* s = g_state.reg.slots[i];
        if (!s || !s->n)
        {
            continue;
        }
        size_t count = 0;
        for (size_t k = 0; k < s->n; ++k)
        {
            if (s->t[k] >= t0 && s->t[k] <= t1)
            {
                count++;
            }
        }
        if (!count)
        {
            continue;
        }
        if (!first)
        {
            ovpc_buf_putc(b, ',');
        }
        first = false;
        emit_one_series(b, s, t0, t1);
    }
    pthread_mutex_unlock(&g_state.reg.lock);
    ovpc_buf_putc(b, ']');
}

static void emit_metadata(ovpc_buf* b)
{
    ovpc_buf_literal(b, ",\"metadata\":{");
    pthread_mutex_lock(&g_state.misc);
    for (int i = 0; i < g_state.metadata.metadata_count; ++i)
    {
        if (i)
        {
            ovpc_buf_putc(b, ',');
        }
        ovpc_buf_json_str(b, g_state.metadata.metadata_key[i]);
        ovpc_buf_putc(b, ':');
        ovpc_buf_json_str(b, g_state.metadata.metadata_value[i]);
    }
    pthread_mutex_unlock(&g_state.misc);
    ovpc_buf_putc(b, '}');
}

/* Acquires misc and returns with it held, including the OOM fallback. */
static void emit_sessions(ovpc_buf* b, uint64_t session_id, double t0, double t1)
{
    /* Each session carries the statistics of every series inside its window,
     * so a consumer of the file alone -- a stored record, a script -- can
     * report the steady state without the startup, without recomputing from
     * the series. The list is copied out first: emit_summary takes the
     * registry lock, and `misc` should not be held across the formatting of
     * a whole document. Heap, not stack: this runs on whatever thread asked
     * for the document, and 256 sessions are 47 KB. */
    session* sessions_copy = NULL;
    int session_count = 0;
    pthread_mutex_lock(&g_state.misc);
    if (g_state.sessions.session_count > 0)
    {
        sessions_copy = (session*)malloc((size_t)g_state.sessions.session_count * sizeof *sessions_copy);
        if (sessions_copy)
        {
            session_count = g_state.sessions.session_count;
            memcpy(sessions_copy, g_state.sessions.sessions, (size_t)session_count * sizeof *sessions_copy);
        }
    }
    const bool copied = sessions_copy != NULL || g_state.sessions.session_count == 0;
    if (copied)
    {
        pthread_mutex_unlock(&g_state.misc);
    }
    /* Out of memory: the list is written under the lock without the per-window
     * summary rather than dropped, since a missing session is a wrong
     * document and a missing summary is an older one. */
    const session* list = copied ? sessions_copy : g_state.sessions.sessions;
    const int listed = copied ? session_count : g_state.sessions.session_count;

    ovpc_buf_literal(b, ",\"sessions\":[");
    bool first_session = true;
    for (int i = 0; i < listed; ++i)
    {
        const session* s = &list[i];
        if (session_id && (s->t_end < t0 || s->t_begin > t1))
        {
            continue;
        }
        /* A shared owner's session may span earlier runs. Its metadata and
         * nested summary must describe only the intersection being exported. */
        const double begin = session_id ? fmax(s->t_begin, t0) : s->t_begin;
        const double end = session_id ? fmin(s->t_end, t1) : s->t_end;
        if (!first_session) ovpc_buf_putc(b, ',');
        ovpc_buf_literal(b, "{\"id\":");
        ovpc_buf_uint64(b, s->id);
        ovpc_buf_literal(b, ",\"name\":");
        first_session = false;
        ovpc_buf_json_str(b, s->name);
        ovpc_buf_literal(b, ",\"t_begin\":");
        ovpc_buf_json_num(b, begin);
        ovpc_buf_literal(b, ",\"t_end\":");
        ovpc_buf_json_num(b, end);
        if (copied)
        {
            ovpc_buf_literal(b, ",\"summary\":");
            emit_summary(b, begin, end);
        }
        ovpc_buf_putc(b, '}');
    }
    free(sessions_copy);
    if (copied)
    {
        pthread_mutex_lock(&g_state.misc);
    }
    /* Returns with misc locked for annotations and anchors. */
}

/* Called with misc held, and retains that lock. */
static void emit_annotations(ovpc_buf* b, double t0, double t1)
{
    ovpc_buf_literal(b, "],\"annotations\":[");
    bool first_note = true;
    for (int i = 0; i < g_state.annotations.annotation_count; ++i)
    {
        const annotation* a = &g_state.annotations.annotations[i];
        if (a->t < t0 || a->t > t1)
        {
            continue;
        }
        /* Keyed on what was emitted, not on the loop index: a window that
         * filters out the first annotations would otherwise lead with a comma. */
        if (!first_note) ovpc_buf_putc(b, ',');
        ovpc_buf_literal(b, "{\"name\":");
        first_note = false;
        ovpc_buf_json_str(b, a->name);
        ovpc_buf_literal(b, ",\"text\":");
        ovpc_buf_json_str(b, a->text);
        ovpc_buf_literal(b, ",\"t\":");
        ovpc_buf_json_num(b, a->t);
        ovpc_buf_putc(b, '}');
    }
    if (g_state.annotations.annotations_dropped)
    {
        /* Silence here would read as "nothing else happened". */
        ovpc_buf_literal(b, "],\"annotations_dropped\":");
        ovpc_buf_int64(b, g_state.annotations.annotations_dropped);
        ovpc_buf_literal(b, ",\"anchors\":[");
    }
    else
    {
        ovpc_buf_literal(b, "],\"anchors\":[");
    }
}

static bool emit_run(ovpc_buf* b, uint64_t session_id)
{
    double t0;
    double t1;
    if (!session_window(session_id, &t0, &t1))
    {
        return false;
    }

    ovpc_buf_literal(b, "{\"schema\":\"ovperf_collector.run.v1\",\"ovpc_version\":");
    ovpc_buf_json_str(b, OVPC_VERSION_STRING);
    ovpc_buf_literal(b, ",\"component\":");
    ovpc_buf_json_str(b, g_state.config.component);
    /* What a reader of the file alone needs to know about the run and the
     * machine record cannot tell: which benchmark, which scene, which build. */
    emit_metadata(b);
    ovpc_buf_literal(b, ",\"pid\":");
    ovpc_buf_int64(b, g_state.config.pid);
    ovpc_buf_literal(b, ",\"session_id\":");
    ovpc_buf_uint64(b, session_id);
    ovpc_buf_literal(b, ",\"sampling\":{\"sample_hz\":");
    ovpc_buf_json_num(b, 1.0 / g_state.config.period);
    ovpc_buf_literal(b, ",\"gpu_telemetry_requested_hz\":");
    ovpc_buf_json_num(b, g_state.config.gpu_telemetry_requested_hz);
    ovpc_buf_literal(b, ",\"gpu_telemetry_hz\":");
    ovpc_buf_json_num(b, g_state.config.gpu_telemetry_period > 0.0 ? 1.0 / g_state.config.gpu_telemetry_period : 0.0);
    ovpc_buf_literal(b, ",\"metrics\":");
    ovpc_metrics_json(b, &g_state.config.metrics);
    ovpc_buf_literal(b, ",\"metric_config\":");
    ovpc_metric_config_json(b, &g_state.config.metrics);
    ovpc_buf_putc(b, '}');

    emit_sessions(b, session_id, t0, t1);
    emit_annotations(b, t0, t1);
    for (int i = 0; i < g_state.anchors.anchor_count; ++i)
    {
        const anchor* a = &g_state.anchors.anchors[i];
        if (i) ovpc_buf_putc(b, ',');
        ovpc_buf_literal(b, "{\"label\":");
        ovpc_buf_json_str(b, a->label);
        ovpc_buf_literal(b, ",\"realtime\":");
        ovpc_buf_json_num(b, a->realtime);
        ovpc_buf_literal(b, ",\"monotonic\":");
        ovpc_buf_json_num(b, a->monotonic);
        ovpc_buf_literal(b, ",\"monotonic_raw\":");
        ovpc_buf_json_num(b, a->monotonic_raw);
        ovpc_buf_putc(b, '}');
    }
    pthread_mutex_unlock(&g_state.misc);
    ovpc_buf_literal(b, "]");

    /* The hardware record travels with the run. A series without the box it
     * came from is not interpretable three months later. */
    ovpc_buf_literal(b, ",\"hardware\":");
    ovpc_hwinfo_json(b, g_state.samplers.gpu, false,
                     &g_state.metadata.benchmark_start, &g_state.metadata.benchmark_stop);
    ovpc_buf_literal(b, ",\"gpu_devices\":");
    ovpc_gpu_manifest_json(b, g_state.samplers.gpu);

    ovpc_buf_literal(b, ",\"summary\":");
    emit_summary(b, t0, t1);
    ovpc_buf_literal(b, ",\"series\":");
    emit_series(b, t0, t1);
    ovpc_buf_putc(b, '}');
    return true;
}

size_t ovpc_hardware_info_json(char* buf, size_t cap)
{
    ovpc_buf b = {0};
    const bool live = state_enter();
    /* Open NVML only when there is no sampler to ask. A running gpu=false
     * sampler answers "no GPUs", which is what it was told to collect. */
    ovpc_hwinfo_json(&b, live ? g_state.samplers.gpu : NULL, !live,
                     live ? &g_state.metadata.benchmark_start : NULL, live ? &g_state.metadata.benchmark_stop : NULL);
    if (live)
    {
        state_leave();
    }
    const size_t n = ovpc_buf_emit(&b, buf, cap);
    ovpc_buf_free(&b);
    return n;
}

size_t ovpc_summary_json(char* buf, size_t cap, uint64_t session_id)
{
    if (!state_enter())
    {
        return 0;
    }
    double t0;
    double t1;
    /* An id that names no session is a caller error. Answering it with the
     * whole run looks like a successful window and is the kind of wrong that
     * gets published. */
    if (!session_window(session_id, &t0, &t1))
    {
        state_leave();
        return 0;
    }
    ovpc_buf b = {0};
    emit_summary(&b, t0, t1);
    state_leave();
    const size_t n = ovpc_buf_emit(&b, buf, cap);
    ovpc_buf_free(&b);
    return n;
}

size_t ovpc_run_json(char* buf, size_t cap, uint64_t session_id)
{
    if (!state_enter())
    {
        return 0;
    }
    ovpc_buf b = {0};
    const bool valid = emit_run(&b, session_id);
    state_leave();
    if (!valid)
    {
        ovpc_buf_free(&b);
        return 0;
    }
    const size_t n = ovpc_buf_emit(&b, buf, cap);
    ovpc_buf_free(&b);
    return n;
}

ovpc_result_t ovpc_set_auto_flush(const char* path, uint64_t seconds)
{
    ovpc_result_t r;
    if (seconds && (!path || !*path))
    {
        ovpc_set_error("ovpc_set_auto_flush: a path is required to enable flushing");
        r.status = OVPC_API_ERROR_INVALID_ARGUMENT;
        return r;
    }
    /* Refused, not cut short: a truncated path names another file, and the
     * flush would replace that file instead of creating the requested one. */
    if (path && ovpc_bounded_strlen(path, sizeof g_state.autoflush.flush_path) >= sizeof g_state.autoflush.flush_path)
    {
        ovpc_set_error("ovpc_set_auto_flush: the path is longer than 511 bytes");
        r.status = OVPC_API_ERROR_INVALID_ARGUMENT;
        return r;
    }
    if (!state_enter())
    {
        ovpc_set_error("ovpc_set_auto_flush: collector is not running");
        r.status = OVPC_API_ERROR_NOT_RUNNING;
        return r;
    }
    pthread_mutex_lock(&g_state.misc);
    snprintf(g_state.autoflush.flush_path, sizeof g_state.autoflush.flush_path, "%s", path ? path : "");
    g_state.autoflush.flush_seconds = seconds;
    /* First one a full interval out, not immediately: turning flushing on
     * should not itself cost an export. */
    g_state.autoflush.next_flush = ovpc_now() + (double)seconds;
    pthread_mutex_unlock(&g_state.misc);
    state_leave();
    r.status = OVPC_API_SUCCESS;
    return r;
}

uint64_t ovpc_auto_flush_seconds(void)
{
    if (!state_enter())
    {
        return 0;
    }
    pthread_mutex_lock(&g_state.misc);
    const uint64_t s = g_state.autoflush.flush_seconds;
    pthread_mutex_unlock(&g_state.misc);
    state_leave();
    return s;
}

ovpc_result_t ovpc_flush_now(void)
{
    ovpc_result_t r;
    const int rc = flush_to_disk(false);
    switch (rc)
    {
    case OVPC_OK: r.status = OVPC_API_SUCCESS; break;
    case OVPC_ERR_INVALID: r.status = OVPC_API_ERROR_INVALID_ARGUMENT; break;
    case OVPC_ERR_NOT_RUNNING: r.status = OVPC_API_ERROR_NOT_RUNNING; break;
    case OVPC_ERR_NOMEM: r.status = OVPC_API_ERROR_OUT_OF_MEMORY; break;
    case OVPC_ERR_IO: r.status = OVPC_API_ERROR_IO; break;
    default: r.status = OVPC_API_ERROR; break;
    }
    return r;
}

static FILE* open_flush_file(const char* path, char* temporary, size_t capacity)
{
    const int length = snprintf(temporary, capacity, "%s.tmp.XXXXXX", path);
    if (length < 0 || (size_t)length >= capacity) return NULL;
    const int fd = ovpc_mkstemp(temporary);
    if (fd < 0) return NULL;
    FILE* stream = ovpc_fdopen(fd, "w");
    if (!stream)
    {
        ovpc_close(fd);
        ovpc_unlink(temporary);
    }
    return stream;
}

static int write_document(FILE* stream, const ovpc_buf* document)
{
    const size_t written = fwrite(document->data, 1, document->len, stream);
    const int newline = fputc('\n', stream);
    const bool failed = ferror(stream) != 0;
    const int closed = fclose(stream);
    return written == document->len && newline != EOF && !failed && closed == 0
        ? OVPC_OK : OVPC_ERR_IO;
}

static int write_json_file(const char* path, const ovpc_buf* document, bool atomic, bool wait)
{
    /* Atomic callers use the bounded 512-byte configured flush path. Direct
     * exports retain fopen permissions, links, special files and long paths. */
    char temporary[560];
    if (!atomic)
    {
        output_enter(true);
        FILE* stream = ovpc_fopen(path, "w");
        const int rc = stream ? write_document(stream, document) : OVPC_ERR_IO;
        output_leave();
        return rc;
    }
    FILE* stream = open_flush_file(path, temporary, sizeof temporary);
    if (!stream) return OVPC_ERR_IO;
    int rc = write_document(stream, document);
    if (rc == OVPC_OK)
    {
        if (output_enter(wait))
        {
            if (ovpc_rename(temporary, path, wait) != 0) rc = OVPC_ERR_IO;
            output_leave();
        }
        else rc = OUTPUT_DEFERRED;
    }
    if (rc != OVPC_OK) ovpc_unlink(temporary);
    return rc;
}

int ovpc_export_json(const char* path, uint64_t session_id)
{
    if (!path || !*path) return OVPC_ERR_INVALID;
    if (!state_enter()) return OVPC_ERR_NOT_RUNNING;
    ovpc_buf document = {0};
    int rc = capture_run(&document, session_id);
    state_leave();
    if (rc == OVPC_OK) rc = write_json_file(path, &document, false, true);
    ovpc_buf_free(&document);
    return rc;
}
