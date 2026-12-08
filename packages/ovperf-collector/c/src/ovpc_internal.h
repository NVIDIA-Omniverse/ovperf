/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 *
 * Internal declarations. Not installed and not part of the ABI.
 */

#ifndef OVPC_INTERNAL_H
#define OVPC_INTERNAL_H

/* OS-specific probes implement the same private interfaces. */
#if !defined(__linux__) && !defined(_WIN32) && !defined(__APPLE__)
#error "ovperf_collector: the native core supports Linux, Windows and macOS"
#endif
#include "ovpc_platform.h"
#include "ovpc_metrics_list.h"
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ovperf_collector/ovperf_collector.h"

#define OVPC_NAME_MAX 160
#define OVPC_UNIT_MAX 16
#define OVPC_MAX_SLOTS 4096
#define OVPC_MAX_SESSIONS 256
#define OVPC_MAX_ANNOTATIONS 4096
#define OVPC_MAX_METADATA 32
#define OVPC_METADATA_KEY_MAX 64
#define OVPC_METADATA_VALUE_MAX 256
/* An auto-flush path, terminator included; a longer one is refused. */
#define OVPC_FLUSH_PATH_MAX 512
#define OVPC_MAX_GPUS 16
#define OVPC_MAX_MIG 8

/* Read at most cap bytes, stopping at the first NUL. Callers supply an actual
 * buffer extent or an existing format limit; no platform string extension is
 * needed. Returning cap means no terminator was found inside that bound. */
static inline size_t ovpc_bounded_strlen(const char* s, size_t cap)
{
    size_t n = 0;
    if (s)
    {
        while (n < cap && s[n] != '\0') ++n;
    }
    return n;
}

/* ---------------------------------------------------------------- strbuf */
/* Grow-only output buffer. Every writer appends; the caller sizes once by
 * asking for the length with a NULL destination, then writes for real. */
typedef struct ovpc_buf
{
    char* data;
    size_t len;
    size_t cap;
    bool oom;
} ovpc_buf;

void ovpc_buf_free(ovpc_buf* b);
void ovpc_buf_putc(ovpc_buf* b, char c);
void ovpc_buf_write(ovpc_buf* b, const char* s, size_t n);
/* The concatenation intentionally requires a string literal, never a pointer. */
#define ovpc_buf_literal(b, text) ovpc_buf_write((b), "" text, sizeof("" text) - 1)
void ovpc_buf_uint64(ovpc_buf* b, uint64_t value);
void ovpc_buf_int64(ovpc_buf* b, int64_t value);
void ovpc_buf_json_bool(ovpc_buf* b, bool value);
/* Emits a JSON string literal including the surrounding quotes. */
void ovpc_buf_json_str(ovpc_buf* b, const char* s);
/* Finite doubles round-trip; NaN and infinity become null, because a JSON
 * parser is entitled to reject the alternatives. */
void ovpc_buf_json_num(ovpc_buf* b, double v);
size_t ovpc_buf_emit(const ovpc_buf* b, char* out, size_t cap);

/* ------------------------------------------------------ metric selection */
enum ovpc_metric_source
{
    OVPC_SOURCE_PROC_STAT = 1u << 0,
    OVPC_SOURCE_SYS_STAT = 1u << 1,
    OVPC_SOURCE_CG_STAT = 1u << 2,
    OVPC_SOURCE_STATM = 1u << 3,
    OVPC_SOURCE_STATUS = 1u << 4,
    OVPC_SOURCE_IO = 1u << 5,
    OVPC_SOURCE_TREE = 1u << 6,
    OVPC_SOURCE_FREQ = 1u << 7,
    OVPC_SOURCE_MEMINFO = 1u << 8,
    OVPC_SOURCE_GPU_MEMORY = 1u << 9,
    OVPC_SOURCE_GPU_RATES = 1u << 10,
    OVPC_SOURCE_GPU_GPM = 1u << 11,
    OVPC_SOURCE_GPU_PROCS = 1u << 12,
    OVPC_SOURCE_GPU_CLOCK = 1u << 13,
    OVPC_SOURCE_GPU_TELEMETRY = 1u << 14,
    /* The node's CPU usage against its capacity (ovpc_cpu_capacity). */
    OVPC_SOURCE_NODE_STAT = 1u << 15,
    OVPC_SOURCE_GPU_MIG_MEMORY = 1u << 16,
    OVPC_SOURCE_GPU_UTIL = OVPC_SOURCE_GPU_RATES | OVPC_SOURCE_GPU_GPM,
    OVPC_SOURCE_GPU_RESIDUAL = OVPC_SOURCE_GPU_MEMORY | OVPC_SOURCE_GPU_PROCS,
    OVPC_SOURCE_PROC = ((1u << 6) - 1) | OVPC_SOURCE_NODE_STAT,
    OVPC_SOURCE_GPU = (((1u << 15) - 1) & ~((1u << 9) - 1)) | OVPC_SOURCE_GPU_MIG_MEMORY
};
#define METRIC_ID(id, name, unit, kind, source, enabled, hz) OVPC_M_##id,
typedef enum ovpc_builtin_id { OVPC_BUILTIN_METRICS(METRIC_ID) OVPC_BUILTIN_COUNT } ovpc_builtin_id;
#undef METRIC_ID
typedef struct ovpc_builtin_descriptor
{
    const char* name;
    const char* unit;
    ovpc_metric_kind_t kind;
    unsigned int sources;
    bool default_enabled;
    double default_hz;
} ovpc_builtin_descriptor;
typedef struct ovpc_metric_selection
{
    bool enabled[OVPC_BUILTIN_COUNT];
    double hz[OVPC_BUILTIN_COUNT];
    unsigned int device_count;
    char devices[16][96];
} ovpc_metric_selection;
#define OVPC_MAX_SAMPLE_HZ 1000.0
typedef struct ovpc_metric_schedule
{
    double next[OVPC_BUILTIN_COUNT];
    double period[OVPC_BUILTIN_COUNT];
} ovpc_metric_schedule;
extern const ovpc_builtin_descriptor ovpc_builtin_metrics[OVPC_BUILTIN_COUNT];
void ovpc_metrics_defaults(ovpc_metric_selection* selection, bool per_core);
bool ovpc_metrics_apply(ovpc_metric_selection* selection, ovpc_string_t selector, bool enabled);
bool ovpc_metrics_apply_rule(ovpc_metric_selection* selection, const ovpc_metric_rule_t* rule);
void ovpc_metrics_legacy_rates(ovpc_metric_selection* selection, double sample_hz, double gpu_hz);
void ovpc_schedule_init(ovpc_metric_schedule* schedule, const ovpc_metric_selection* selection, double epoch);
unsigned int ovpc_schedule_due(const ovpc_metric_schedule* schedule, double now, ovpc_metric_selection* due);
double ovpc_schedule_advance(ovpc_metric_schedule* schedule, double completed, const ovpc_metric_selection* attempted);
unsigned int ovpc_metrics_sources(const ovpc_metric_selection* selection);
void ovpc_metric_name(ovpc_builtin_id id, const char* device, unsigned int instance, char* out, size_t cap);
void ovpc_metrics_json(ovpc_buf* out, const ovpc_metric_selection* selection);
void ovpc_metric_config_json(ovpc_buf* out, const ovpc_metric_selection* selection);

/* ---------------------------------------------------------------- series */
typedef struct ovpc_series
{
    char name[OVPC_NAME_MAX];
    char unit[OVPC_UNIT_MAX];
    double* t;
    double* v;
    size_t n;    /* samples retained */
    size_t cap;
    /* Retention. `seen` counts every sample ever recorded, retained or not;
     * `stride` is how many arrive per one kept. Both are 1:1 until the cap
     * forces decimation. */
    uint64_t seen;
    uint32_t stride;
    /* ovpc_metric_kind_t. Fixed at registration and written into the export,
     * so a consumer summarising a running total does not have to guess from
     * the name that a mean of it is meaningless. */
    uint8_t kind;
    /* Time-weighted accumulators, maintained on append so a summary never
     * walks the samples twice. */
    double min;
    double max;
    double area;
    double span;
    double last_v;
    double last_t;
    bool has_last;
#ifdef __APPLE__
    /* A value of this series can be the mean over an interval that ends at
     * its time, not a reading at an instant. `d` holds, beside `t` and `v`,
     * how long the interval of each retained value was (zero for a reading),
     * and `mean_area` and `mean_span` add up every such value times that
     * length and the lengths. Where they hold any time the mean is theirs,
     * each value weighed by the length of its own interval; a series that
     * only took readings keeps the mean of readings above. */
    bool interval;
    double* d;
    double mean_area;
    double mean_span;
#endif
} ovpc_series;

/* A slot handle is (generation << OVPC_SLOT_BITS) | index. Shutdown bumps the
 * generation, so a handle held across an init cycle -- a static Counter inside
 * a long-lived OV library, say -- is detected as stale instead of writing into
 * whichever metric inherited its index. */
#define OVPC_SLOT_BITS 20
#define OVPC_SLOT_MASK ((1 << OVPC_SLOT_BITS) - 1)
#define OVPC_GEN_MASK 0x7FFu

typedef struct ovpc_registry
{
    /* 0 means retain everything. Above it, a series halves itself in place and
     * doubles its stride, so memory is bounded while the full time range is
     * kept at lower resolution. */
    size_t max_samples;
    ovpc_series* slots[OVPC_MAX_SLOTS];
    uint32_t generation;
    int32_t count;
    /* Open-addressed name index, power of two, load factor under 0.5. */
    int32_t index[OVPC_MAX_SLOTS * 2];
    pthread_mutex_t lock;
} ovpc_registry;

void ovpc_registry_init(ovpc_registry* r, uint32_t generation);
void ovpc_registry_free(ovpc_registry* r);
int32_t ovpc_registry_slot(ovpc_registry* r, const char* name, const char* unit);
/* As ovpc_registry_slot, with the kind recorded on first registration. A name
 * that already exists keeps the kind it was registered with. */
int32_t ovpc_registry_slot_kind(ovpc_registry* r, const char* name, const char* unit,
                                ovpc_metric_kind_t kind);
void ovpc_registry_record(ovpc_registry* r, int32_t slot, double value, double t);
#ifdef __APPLE__
/* Marks a series that takes means over an interval. */
void ovpc_registry_interval(ovpc_registry* r, int32_t slot);
/* Records `value` as the mean of the `seconds` that ended at `t`. On a series
 * that is not marked, and for no seconds, the value is a reading, as with
 * ovpc_registry_record. */
void ovpc_registry_record_mean(ovpc_registry* r, int32_t slot, double value, double t, double seconds);
/* The area under such a series inside [t0, t1] and the time it covers there:
 * each retained value read in the window times the part of its interval that
 * lies in the window. A value read after the window is no part of it, though
 * its interval began inside. */
void ovpc_series_interval_area(const ovpc_series* s, double t0, double t1, double* area, double* span);
/* The mean of such a series over [t0, t1], each value weighed by the length
 * of its interval there: from the sums kept on every value for the whole
 * recording, from the retained values for a window of it. False,
 * with `mean` untouched, where the window holds no interval: a series of
 * readings keeps the mean of readings. */
bool ovpc_series_interval_mean(const ovpc_series* s, double t0, double t1, double* mean);
#endif
const char* ovpc_registry_name(ovpc_registry* r, int32_t handle);
const char* ovpc_registry_unit(ovpc_registry* r, int32_t handle);
/* The JSON spelling of a kind: "gauge", "counter" or "duration". */
const char* ovpc_metric_kind_name(ovpc_metric_kind_t kind);

/* The core lifecycle. The public ovpc_initialize/ovpc_shutdown in
 * ovpc_api.c reference count these. ovpc_core_stop returns OVPC_ERR_INVALID
 * when called from inside a collector callback or from the sampler thread --
 * the one place a shutdown cannot be carried out, because the caller is what
 * shutdown has to wait for -- and OVPC_OK otherwise, including when nothing
 * was running. */
int ovpc_core_initialize(const ovpc_config* cfg, double gpu_telemetry_hz, const ovpc_metric_selection* selection);
int ovpc_core_start(void);
int ovpc_core_stop(void);
int ovpc_core_shutdown(void);
void ovpc_api_fork_prepare(void);
void ovpc_api_fork_parent(void);
void ovpc_api_fork_callbacks_prepare(void);
void ovpc_api_fork_callbacks_parent(void);
void ovpc_api_fork_child(void);
void ovpc_api_probe_begin(void);
void ovpc_api_probe_end(void);
int ovpc_categories_fork_init(void);
/* True on the sampler thread and inside any collector call on the calling
 * thread (so inside every telemetry callback). ovpc_api.c refuses lifecycle
 * calls there before taking a lock the stopping thread may hold. */
bool ovpc_core_on_guarded_thread(void);

/* Telemetry fan-out, called from the record and scope paths once the relevant
 * lock is released. No-ops when nothing is subscribed. */
void ovpc_emit_gauge(const char* name, double value, double t);
void ovpc_emit_histogram(const char* name, double sample, double t);
void ovpc_emit_span(const char* name, uint64_t span_id, double t0, double t1);
void ovpc_emit_counter(const char* name, double delta, double t);
void ovpc_log_emit(ovpc_log_severity_t sev, const char* channel, const char* message);
void ovpc_set_error(const char* message);
double ovpc_registry_last(ovpc_registry* r, int32_t slot);

/* ------------------------------------------------------------------ proc */
typedef struct ovpc_proc_sampler ovpc_proc_sampler;

typedef struct ovpc_proc_sample
{
    double cpu_process_ratio;  /* of the process's own CPU allowance   */
    double cpu_system_ratio;   /* whole host, from /proc/stat          */
    double cpu_cgroup_ratio;   /* of the cgroup allowance; -1 if none  */
    double cpu_node_ratio;     /* of the node's CPU capacity           */
    /* Cumulative CPU seconds since the process started, which is what a
     * harness reports alongside the ratio: a ratio answers "how hard", these
     * answer "how much". Always present, unlike the ratios, which need an
     * interval. */
    double cpu_user_seconds;
    double cpu_system_seconds;
    bool has_cpu_seconds;
    /* Reaped children. Counted separately so a caller can choose whether a
     * worker process belongs to the measurement. */
    double cpu_children_user_seconds;
    double cpu_children_system_seconds;
    bool has_cpu_children;
    bool has_cpu;              /* false on the first tick: no interval */
    bool has_system_cpu;       /* independent of process-stat selection */
    bool has_cgroup_cpu;
    bool has_node_cpu;
    uint64_t rss_bytes;
    bool has_rss;
    uint64_t io[4]; /* read_bytes, write_bytes, rchar, wchar */
    bool has_io;
    bool io_valid[4];
} ovpc_proc_sample;

/* The process the process, process-tree and cgroup CPU sources observe: the
 * caller unless OVPC_CONFIG_TARGET_PID selected another one. Set under the
 * lifecycle lock before the samplers open and cleared at shutdown. False when
 * the platform cannot observe another process or the process is not visible. */
bool ovpc_proc_set_target(int64_t pid);
int ovpc_proc_subject(void);
/* Whether initializing with `pid` (0: the caller) observes the current subject. */
bool ovpc_proc_observes(int64_t pid);
/* After fork(): the child observes itself. */
void ovpc_proc_fork_child(void);

ovpc_proc_sampler* ovpc_proc_open(void);
ovpc_proc_sampler* ovpc_proc_open_selected(unsigned int sources);
void ovpc_proc_close(ovpc_proc_sampler* p);
void ovpc_proc_read(ovpc_proc_sampler* p, double now, ovpc_proc_sample* out);
void ovpc_proc_read_selected(ovpc_proc_sampler* p, double now, unsigned int sources,
                             bool process_ratio, bool cgroup_ratio, ovpc_proc_sample* out);
void ovpc_proc_read_selected_query(ovpc_proc_sampler* p, double now, unsigned int sources,
                                   bool process_ratio, bool cgroup_ratio, bool query,
                                   ovpc_proc_sample* out);
void ovpc_proc_reset_rates(ovpc_proc_sampler* p);
/* RssAnon/RssFile/RssShmem/VmHWM, read once at teardown. */
void ovpc_proc_memory_detail(const ovpc_proc_sampler* p, uint64_t out[4], bool present[4]);
/* Return the thread count only when requested; otherwise return -1 while
 * retaining any available memory details. */
int ovpc_proc_status_read(const ovpc_proc_sampler* p, uint64_t out[4], bool present[4], bool want_threads);
/* `Threads:` from /proc/<pid>/status; -1 when it could not be read. */
int ovpc_proc_thread_count(const ovpc_proc_sampler* p);
/* When the observed process (the caller, or the target) started: as a
 * CLOCK_REALTIME epoch (from /proc/stat btime plus /proc/<pid>/stat starttime)
 * and as seconds since boot. False when either file could not be read. */
bool ovpc_proc_start_time(double* realtime_s, double* since_boot_s);

/* ---------------------------------------------------------- process tree */
/* The observed process and its live descendants, found through
 * /proc/<pid>/task/<tid>/children. A benchmark that renders in worker
 * processes has most of its memory there, and a harness that reports only
 * /proc/self reads low by exactly that much. Discovery walks the tree and is
 * done at 1 Hz and on demand at a window boundary; reading re-reads held
 * statm descriptors and is cheap enough for every tick. */
typedef struct ovpc_tree_sampler ovpc_tree_sampler;
ovpc_tree_sampler* ovpc_tree_open(void);
void ovpc_tree_close(ovpc_tree_sampler* t);
/* Re-discovers descendants. Safe to call from any thread. */
void ovpc_tree_refresh(ovpc_tree_sampler* t);
/* Resident bytes summed over the tree and the number of processes that
 * contributed. False when even this process could not be read. A member that
 * has exited since the last refresh is skipped and the next read refreshes. */
bool ovpc_tree_read(ovpc_tree_sampler* t, uint64_t* rss_bytes, int* processes);

typedef struct ovpc_freq_sampler ovpc_freq_sampler;
ovpc_freq_sampler* ovpc_freq_open(void);
void ovpc_freq_close(ovpc_freq_sampler* f);
int ovpc_freq_count(const ovpc_freq_sampler* f);
/* Fills min/mean/max and, when `per_core` is non-NULL, every core. A core
 * with no frequency for this read is left out of the aggregates; in
 * `per_core` it is NAN on macOS and left as it was elsewhere. */
bool ovpc_freq_read(ovpc_freq_sampler* f, double* lo, double* mean, double* hi, double* per_core);
/* "cpufreq" (sysfs scaling_cur_freq), "cpuinfo" (/proc/cpuinfo "cpu MHz",
 * the fallback where cpufreq is absent, which is most VMs),
 * "processor_power_information" (Windows), "ioreport" (macOS performance-state
 * residency) or "none". */
const char* ovpc_freq_source(const ovpc_freq_sampler* f);
/* What ovpc_freq_open would pick on this host right now, without opening
 * anything; the hardware record reports it so the two always agree. Honours
 * OVPC_CPU_FREQ_SOURCE=cpufreq|cpuinfo|none. */
const char* ovpc_freq_probe_source(void);
#ifdef __APPLE__
/* macOS's frequency averages the interval since the previous read. Starts a
 * new interval now, so a new recording does not average across the idle gap
 * and its first sweep still has a value. */
void ovpc_freq_reset(ovpc_freq_sampler* f);
/* Whether the next reads serve a query (a snapshot) rather than the sampler.
 * A query measures from the previous query, so it neither shortens nor
 * depends on the sampler's interval. Set and cleared under the sampling lock. */
void ovpc_freq_set_query(ovpc_freq_sampler* f, bool query);
/* The shortest interval asked for: a shorter one says little. A sooner query
 * keeps the previous observation and lets its interval grow. A scheduled read
 * that comes sooner, such as the first sweep of a recording, is not taken and
 * the sampler's interval stays open, so the frequency series record at most
 * 20 times a second; a shorter remainder at stop is not reported. */
#define OVPC_MACOS_MIN_INTERVAL_S 0.05
/* A read of the sampler, scheduled or at stop, that comes this much early
 * still reads, so a 20 Hz schedule keeps its rate. The shortest interval the
 * sampler reports is therefore the minimum less this. */
#define OVPC_MACOS_MIN_INTERVAL_SLACK_S 0.005
/* Whether a read now would be declined as too soon after the previous one of
 * its kind, a query or a scheduled read: the earlier observation then stands. */
bool ovpc_freq_held(const ovpc_freq_sampler* f, bool query);
/* How long, in seconds, the interval was that the sampler's last read closed. */
double ovpc_freq_interval(const ovpc_freq_sampler* f);
#endif
/* The "cpu MHz" lines of a /proc/cpuinfo text: how many there were, with
 * min/mean/max and, when `per_core` is given, the first `cap` values. Exposed
 * for the unit test; the sampler calls it on the live file. */
int ovpc_cpuinfo_mhz(const char* text, double* per_core, int cap, double* lo, double* mean,
                     double* hi);


/* Effective CPU allowance: the cgroup quota when one is set, else the
 * affinity mask, else the online core count. This is the denominator that
 * makes a utilisation ratio mean the same thing inside and outside a
 * container. */
double ovpc_effective_cores(void);
/* CPUs in the subject's affinity mask (0 if unreadable), as recorded for a
 * target that has exited. Linux only. */
int ovpc_affinity_cores(void);

/* --------------------------------------------------------------- cgroup */
/* A cgroup path as /proc/<pid>/cgroup names it, and a file under one. A pod
 * of K3s run in Docker nests two 64-hex ids and a pod UID under the host's
 * slices: 256 bytes is too few, and a path cut short names no directory. */
#define OVPC_CGROUP_PATH 1024
#define OVPC_CGROUP_FILE (OVPC_CGROUP_PATH + 128)

typedef struct ovpc_cgroup
{
    bool v2;
    int version;           /* 2, 1 (legacy hierarchies) or 0 (none)  */
    int target_pid;        /* the observed process; 0 for the caller */
    bool in_container;
    char path[OVPC_CGROUP_PATH]; /* cgroup path from /proc/<pid>/cgroup */
    /* The file the sampler reads for the cgroup's own CPU accounting:
     * cpu.stat (v2, usage_usec) or cpuacct.usage (v1, nanoseconds). Empty
     * when neither hierarchy exposes one. */
    char cpu_usage_file[OVPC_CGROUP_FILE];
    bool cpu_usage_is_ns;
    char runtime[32];      /* docker / kubepods / containerd / lxc   */
    double cpu_quota_cores; /* -1 when unlimited                     */
    int64_t memory_max;     /* -1 when unlimited                     */
    int64_t memory_high;    /* -1 when unset                         */
    int64_t memory_current;
    int64_t memory_peak; /* -1 when the kernel does not expose it    */
    int64_t cpuset_cores; /* -1 when unset                           */
} ovpc_cgroup;

void ovpc_cgroup_read(ovpc_cgroup* out);

/* The CPU capacity of the node the collector runs on, which is not always the
 * machine: in a container or a Kubernetes pod with a CPU quota (cgroup v2
 * cpu.max, v1 cpu.cfs_quota_us) or a restricted cpuset, the tightest such
 * limit on the collector's own cgroup path is what its tenants can use, and
 * that cgroup's usage is the node's. Without one, a restricted affinity mask
 * counts the allowed CPUs of /proc/stat; otherwise every logical CPU. */
typedef struct ovpc_cpu_capacity
{
    int logical_cores;     /* online logical CPUs of the machine, for reference */
    double cores;          /* the capacity, in CPUs                              */
    /* "cgroup_cpu_max", "cgroup_cpuset", "sched_getaffinity" or "logical_cores" */
    const char* basis;
    char cgroup[OVPC_CGROUP_PATH]; /* the limiting cgroup's path; empty unless a cgroup */
    /* Its cpu.stat (v2, usage_usec) or cpuacct.usage (v1, ns); empty when
     * unreadable, and then the node's usage is unavailable rather than taken
     * from the whole machine. */
    char usage_file[OVPC_CGROUP_FILE];
    bool usage_is_ns;
} ovpc_cpu_capacity;

void ovpc_cpu_capacity_read(ovpc_cpu_capacity* out);
/* The resolution with the mount root, the caller's /proc/self/cgroup text and
 * the CPU counts as parameters: /sys/fs/cgroup in production, a scratch tree in
 * the unit test. `affinity` is the caller's allowed CPU count (0: unknown). */
void ovpc_cpu_capacity_at(const char* root, const char* proc_self_cgroup, size_t text_size,
                          int logical, int affinity, ovpc_cpu_capacity* out);
/* cgroup v1 /proc/self/cgroup lines read "<id>:<controllers>:<path>". Copies
 * the path of the hierarchy that carries `controller` (exact token in the
 * comma list) into `out`; false when no such line exists, which is every v2
 * host. Exposed for the unit test; the reader calls it on the live file. */
bool ovpc_cgroup_v1_path(const char* proc_self_cgroup, size_t text_size,
                         const char* controller, size_t controller_len, char* out, size_t cap);
/* The v1 branch of ovpc_cgroup_read with the mount root as a parameter:
 * /sys/fs/cgroup in production, a scratch tree in the unit test. Leaves `out`
 * untouched when the text names no v1 controller. */
void ovpc_cgroup_read_v1_at(const char* proc_self_cgroup, size_t text_size,
                            const char* root, ovpc_cgroup* out);

/* --------------------------------------------------------------- os info */
typedef struct ovpc_osinfo
{
    char id[64];          /* /etc/os-release ID           */
    char version_id[64];  /* /etc/os-release VERSION_ID   */
    char pretty[192];     /* /etc/os-release PRETTY_NAME  */
    char kernel[128];
    char arch[96];
    char hostname[128];
    char boot_id[64];
    double uptime_s;
} ovpc_osinfo;

void ovpc_osinfo_read(ovpc_osinfo* out);

typedef struct ovpc_meminfo
{
    uint64_t total;
    uint64_t available; /* MemAvailable: what a new allocation can expect  */
    uint64_t free;
    uint64_t swap_total;
    uint64_t hugepages_total;
    bool has_available;
} ovpc_meminfo;

void ovpc_meminfo_read(ovpc_meminfo* out);

/* ------------------------------------------------------------------- gpu */
typedef enum ovpc_gpu_util_source
{
    OVPC_GPU_UTIL_NONE = 0,
    OVPC_GPU_UTIL_GPM = 1,   /* nvmlGpmMetricsGet, SM occupancy resolution */
    OVPC_GPU_UTIL_RATES = 2, /* nvmlDeviceGetUtilizationRates, coarse      */
    OVPC_GPU_UTIL_IOREPORT = 3 /* macOS GPU active residency from IOReport */
} ovpc_gpu_util_source;

typedef struct ovpc_gpu_device_utilization
{
    int status;
    char error[96];
} ovpc_gpu_device_utilization;

typedef struct ovpc_gpu_device_telemetry
{
    bool enabled;
    bool reasons_selected;
    bool temperature_selected;
    bool memory_temperature_selected;
    int supported_reasons_status;
    uint64_t supported_reasons_mask;
    int gpu_max_temperature_status;
    unsigned int gpu_max_temperature;
    int memory_max_temperature_status;
    unsigned int memory_max_temperature;
} ovpc_gpu_device_telemetry;

#ifdef __APPLE__
/* Apple silicon clocks and GPU utilization from IOReport
 * (ovpc_ioreport_macos.c), a private library loaded at run time. A CPU
 * cluster and the GPU publish the time spent in each performance state; the
 * power manager's tables give each state's frequency. A read reports the
 * residency-weighted mean frequency of the active states, and the share of
 * the interval spent in them, since the previous read against the same
 * baseline. */
#define OVPC_IOREPORT_MAX_STATES 32
#define OVPC_IOREPORT_MAX_CHANNELS 256
#define OVPC_IOREPORT_MAX_CLUSTERS 16
/* A cluster has a hardware channel and a channel of requested states. */
#define OVPC_IOREPORT_CHANNELS (2 * OVPC_IOREPORT_MAX_CLUSTERS)
/* The sampler and queries each measure from their own previous read: the
 * counters are cumulative, so neither shortens the other's interval. */
#define OVPC_IOREPORT_SAMPLER 0
#define OVPC_IOREPORT_QUERY 1
#define OVPC_IOREPORT_BASELINES 2
typedef enum
{
    OVPC_IOREPORT_CPU = 0,
    OVPC_IOREPORT_GPU = 1,
} ovpc_ioreport_kind;
typedef struct ovpc_ioreport ovpc_ioreport;
/* What a hardware record calls this source. A build without the reader
 * never reports it, and does not hold the name either. */
#ifdef OVPC_MACOS_NO_IOREPORT
#define OVPC_IOREPORT_SOURCE "none"
#else
#define OVPC_IOREPORT_SOURCE "ioreport"
#endif
/* Whether this host has the library and a plausible frequency table for
 * `kind`; cheap, and subscribes to nothing. */
bool ovpc_ioreport_available(ovpc_ioreport_kind kind);
/* The hardware clock of every CPU cluster, reported once per logical CPU in
 * logical order; NULL when unavailable or when the published layout is not
 * one this file maps. Subscribing reads the first sample, which is the start
 * of the first interval of both baselines where it holds residency. */
ovpc_ioreport* ovpc_ioreport_open_cpu(void);
/* The single channel of the GPU behind `accelerator`, its io_service_t. */
ovpc_ioreport* ovpc_ioreport_open_gpu(unsigned int accelerator);
void ovpc_ioreport_close(ovpc_ioreport* r);
/* Outputs per read: the logical CPU count, or 1 for the GPU. */
int ovpc_ioreport_count(const ovpc_ioreport* r);
/* False once a sample no longer matched the layout learned at open. */
bool ovpc_ioreport_usable(const ovpc_ioreport* r);
/* The fastest state, in MHz, of the clusters of core type `type` ('E' or
 * 'P'), or NAN where there is none: no core of that type reads higher. */
double ovpc_ioreport_highest(const ovpc_ioreport* r, char type);
/* Fills one MHz per output for the interval since the previous read, reset
 * or open against `baseline`: NAN where the channel was never active, or
 * its interval cannot be read. With `active_ratio`, also the share of the
 * interval each channel spent active (NAN when unreadable). False when no
 * output has a value. After a reading that cannot be interpreted, the next
 * one only starts a new interval for that channel. */
bool ovpc_ioreport_read(ovpc_ioreport* r, int baseline, double* mhz, double* active_ratio);
/* How long, in seconds, the interval was that the last reading kept for
 * `baseline` closed: the one every value of that read is the mean of. */
double ovpc_ioreport_interval(const ovpc_ioreport* r, int baseline);
/* Starts a new interval of `baseline` now. */
void ovpc_ioreport_reset(ovpc_ioreport* r, int baseline);
/* Loads the library, once per process. The API calls this before it takes a
 * collector lock: dlopen takes the dynamic loader's lock, which a fork takes
 * before it waits for the collector's, so loading under one would let the two
 * wait for each other. */
void ovpc_ioreport_preload(void);
/* In a forked child: a load another thread of the parent was in starts over. */
void ovpc_ioreport_fork_child(void);

/* The pure parts, exposed for the unit test. DVFS tables are little-endian
 * (frequency, voltage) uint32 pairs; a zero frequency is the off state and
 * may only come first, and the unit (Hz or kHz) follows from magnitude.
 * Returns the count of MHz values, or 0 for a table that is not plausible. */
int ovpc_ioreport_parse_dvfs(const uint8_t* bytes, size_t length, double mhz[OVPC_IOREPORT_MAX_STATES]);
/* Inactive states (IDLE, OFF, DOWN) map to -1, the n-th performance state
 * (P<n> or V<m>P<n>) to the n-th frequency, and performance states past the
 * table to -2. Returns the number of performance states, or -1 when the
 * table has more frequencies than that or a state has another name. */
int ovpc_ioreport_map_states(const char* const* names, int states, int frequencies, int8_t* map);
/* Between two cumulative residency readings of a channel: the
 * residency-weighted MHz of the active states (NAN when none was entered)
 * and their share of the interval. `asked_previous` and `asked_current`,
 * when given, are the readings of the channel that holds the requested
 * states of the same cluster, which covers the whole interval: the time the
 * first channel did not count is taken from the highest requested states.
 * `limit`, when positive, is the most residency the interval can hold.
 * Returns 1 with a result, 0 when nothing elapsed, and a negative value when
 * the readings cannot be interpreted: -1 for IOReport's invalid value, a
 * counter that went backwards or time in a state without a frequency, and
 * OVPC_IOREPORT_OVER_LIMIT for more residency than the limit. */
#define OVPC_IOREPORT_OVER_LIMIT (-2)
int ovpc_ioreport_window(const int64_t* previous, const int64_t* current, const int64_t* asked_previous,
                         const int64_t* asked_current, const int8_t* map, int states, const double* mhz,
                         int64_t limit, double* mean_mhz, double* active_ratio);
/* What a reading tells of the unit of residency. The limit compares
 * residency with elapsed ticks of mach_absolute_time, which holds only where
 * residency counts those ticks. A channel that covers all of the time then
 * holds, summed over its states, the time since boot. `residency` is such a
 * channel's reading and `since_boot` the clock when it was taken. Returns 1
 * when the sum is between half and one and a half times `since_boot`, -1
 * when it is anything else, and 0 when the reading tells nothing: no
 * residency at all, or IOReport's invalid value. */
int ovpc_ioreport_residency_unit(const int64_t* residency, int states, uint64_t since_boot);
/* The same question asked of an interval: whether the residency such a
 * channel `gained` between two readings is the time that passed between
 * them. A reading takes time itself, so that time is known only as no less
 * than `least` ticks (from the end of the first reading to the beginning of
 * the second) and no more than `most` (from the beginning of the first to
 * the end of the second). Returns 1 for a gain between half of `least` and
 * one and a half times `most`, -1 for one outside that, and 0 when nothing
 * can be told: nothing was gained, or `least` is under a hundredth of a
 * second, where the readings themselves weigh too much. */
int ovpc_ioreport_interval_unit(int64_t gained, uint64_t least, uint64_t most);
/* Classifies a channel of the CPU cluster subgroup: the cluster's index
 * among its core type, with `type` set to 'E' or 'P' and `asked` to whether
 * it holds the state macOS requested (ECPU, PCPU1) rather than the one the
 * cluster ran in (ECPM, PCPM, PCPM1); -1 for a name this file does not map. */
int ovpc_ioreport_cluster_channel(const char* name, char* type, bool* asked);
#endif

typedef struct ovpc_gpu_device_mig
{
    int mode;
    int count;
    unsigned int gi[OVPC_MAX_MIG];
    unsigned int ci[OVPC_MAX_MIG];
    /* NVML's MIG device index on its physical GPU: the series dimension. */
    unsigned int index[OVPC_MAX_MIG];
    char uuid[OVPC_MAX_MIG][96];
    uint64_t total_memory[OVPC_MAX_MIG];
    void* handle[OVPC_MAX_MIG];
} ovpc_gpu_device_mig;

typedef struct ovpc_gpu_device
{
    unsigned int index;
    char series_id[96]; /* decimal NVML inventory index; identity is UUID/PCI */
    char pci_id[32]; /* actual location, empty when unavailable */
    char name[96];
    char uuid[96];
    const char* driver_model; /* Windows current mode; NULL when unknown/inapplicable. */
    uint64_t total_memory;
    int cc_major;
    int cc_minor;
    int pcie_gen;
    int pcie_width;
    int persistence_mode;
    int accounting_mode;
    /* Live diagnostics: the sampler may disable GPM or update its source
     * while hardware/run exports read them under the liveness lock. That
     * lock protects lifetime, not sampling, so these scalars must be atomic.
     * The remaining exported hardware fields are immutable after initialization. */
    atomic_bool gpm;
    bool gpm_support_known; /* immutable: a support query succeeded at open */
    _Atomic(ovpc_gpu_util_source) util_source;
    /* opaque NVML handles */
    void* handle;
#ifdef __APPLE__
    /* GPU performance-state residency (utilization and clock), subscribed on
     * first use; when the sampler last read it, and whether its next read
     * starts a new interval. */
    ovpc_ioreport* power;
    bool power_opened;
    double power_read_at;
    double power_query_at;
    bool power_rebase;
#endif
    /* Capability and topology fields are immutable after initialization. */
    ovpc_gpu_device_utilization utilization;
    ovpc_gpu_device_telemetry telemetry;
    ovpc_gpu_device_mig mig;
} ovpc_gpu_device;

typedef struct ovpc_gpu ovpc_gpu;

typedef struct ovpc_gpu_sample
{
    uint64_t mem_used;
    uint64_t mem_reserved;
    uint64_t mem_total;
    bool has_mem;
    double util;        /* 0..1, populated only when its source succeeds */
    double mem_util;    /* 0..1, memory-bus busy or used/total          */
    bool has_util;
    bool has_mem_util;
    /* NVML duty cycle, kept separate from raw GPM SM/DRAM activity. */
    double nvml_util;
    double nvml_mem_util;
    bool has_nvml_rates;
    ovpc_gpu_util_source util_source;
    double sm_occupancy;
    double graphics_util;
    double dram_bw_util;
    bool has_sm_occupancy;
    bool has_graphics_util;
    bool has_dram_bw_util;
    int clock_sm_mhz;
    bool has_clock;
#ifdef __APPLE__
    /* How long the interval was that `util` and the clock are means of. */
    double interval_seconds;
#endif
} ovpc_gpu_sample;

ovpc_gpu* ovpc_gpu_open(bool want_gpm);
ovpc_gpu* ovpc_gpu_open_selected(bool want_gpm, const ovpc_metric_selection* selection);
bool ovpc_gpu_selector_valid(const char* selector);
bool ovpc_gpu_selection_matches(const ovpc_gpu* g, const ovpc_metric_selection* selection);
void ovpc_gpu_manifest_json(ovpc_buf* b, const ovpc_gpu* g);
bool ovpc_core_gpu_selection_matches(const ovpc_metric_selection* selection);
void ovpc_gpu_close(ovpc_gpu* g);
void ovpc_gpu_reset_rates(ovpc_gpu* g);
bool ovpc_gpu_available(const ovpc_gpu* g);
const char* ovpc_gpu_error(const ovpc_gpu* g);
const char* ovpc_gpu_discovery(const ovpc_gpu* g);
int ovpc_gpu_count(const ovpc_gpu* g);
const ovpc_gpu_device* ovpc_gpu_device_at(const ovpc_gpu* g, int i);
const char* ovpc_gpu_driver(const ovpc_gpu* g);
const char* ovpc_gpu_nvml_version(const ovpc_gpu* g);
void ovpc_gpu_read(ovpc_gpu* g, int i, double now, ovpc_gpu_sample* out);
void ovpc_gpu_read_selected(ovpc_gpu* g, int i, double now, const ovpc_metric_selection* due,
                            unsigned int sources, ovpc_gpu_sample* out);

/* Each MIG instance's own used memory, by position in the device's mig list:
 * NVML answers it per instance where the physical GPU answers nothing
 * (utilization stays unsupported per instance). */
typedef struct ovpc_gpu_mig_memory
{
    uint64_t used[OVPC_MAX_MIG];
    bool has[OVPC_MAX_MIG];
} ovpc_gpu_mig_memory;

void ovpc_gpu_read_mig_memory(const ovpc_gpu* g, int i, ovpc_gpu_mig_memory* out);

#define OVPC_GPU_TELEMETRY_FIELDS 6
typedef struct ovpc_gpu_telemetry_field
{
    unsigned int nvml_id;
    ovpc_builtin_id metric;
} ovpc_gpu_telemetry_field;
extern const ovpc_gpu_telemetry_field ovpc_gpu_telemetry_fields[OVPC_GPU_TELEMETRY_FIELDS];

typedef struct ovpc_gpu_telemetry_value
{
    bool attempted;
    bool cached;
    double acquired_at; /* Absolute CLOCK_MONOTONIC acquisition time. */
    int status; /* NVML return code; -1 means the entry point is absent. */
    bool has_value;
    double value;
    bool has_nvml_timestamp;
    int64_t nvml_timestamp_us;
} ovpc_gpu_telemetry_value;
typedef struct ovpc_gpu_telemetry_sample
{
    ovpc_gpu_telemetry_value reasons;
    ovpc_gpu_telemetry_value temperature;
    ovpc_gpu_telemetry_value fields[OVPC_GPU_TELEMETRY_FIELDS];
} ovpc_gpu_telemetry_sample;
/* Enable once, before starting sampling. No additional queries when unused. */
void ovpc_gpu_telemetry_enable(ovpc_gpu* g);
void ovpc_gpu_telemetry_read(ovpc_gpu* g, int i, ovpc_gpu_telemetry_sample* out);
void ovpc_gpu_telemetry_read_selected(ovpc_gpu* g, int i, const ovpc_metric_selection* due,
                                      ovpc_gpu_telemetry_sample* out);
typedef struct
{
    uint32_t pid;
    uint64_t bytes;
    bool has_memory;
} ovpc_gpu_process;
enum
{
    OVPC_GPU_PROCESSES_COMPLETE, OVPC_GPU_PROCESSES_EMPTY,
    OVPC_GPU_PROCESSES_PARTIAL, OVPC_GPU_PROCESSES_FAILED, OVPC_GPU_PROCESSES_TRUNCATED
};
typedef struct
{
    int status;
    /* NVML status; -1: missing entry point. */
    int compute_status;
    int graphics_status;
    bool truncated;
    bool current_active;
    bool current_known;
} ovpc_gpu_process_query;
/* Read both full source lists, reserving output[0] for this collector's PID.
 * A complete absence is known inactive/zero; failures and unavailable memory
 * remain unknown. Output truncation never hides the collector's own PID. */
int ovpc_gpu_processes(ovpc_gpu* g, int i, ovpc_gpu_process output[], int max,
                       ovpc_gpu_process_query* query);

#ifdef __APPLE__
/* Apple GPUs have no NVML. ovpc_gpu_macos.c reads utilization and the clock
 * from the GPU's IOReport performance states, in-use memory from the
 * statistics the IORegistry publishes for each IOAccelerator, and this
 * process's own GPU memory from its task ledger. */
/* Fills up to `capacity` devices (name, index, series id, retained service in
 * `handle`); returns the count, or -1 with `error` set when enumeration fails. */
int ovpc_macos_gpu_discover(ovpc_gpu_device* devices, int capacity, char* error, size_t error_cap);
/* "In use system memory" of the whole GPU, a level that can be read at any
 * time; false when the accelerator does not publish it. */
bool ovpc_macos_gpu_memory(const ovpc_gpu_device* device, uint64_t* in_use);
typedef struct ovpc_macos_gpu_power
{
    double active_ratio; /* share of the interval in a powered state  */
    double mhz;          /* mean clock while powered                  */
    double seconds;      /* how long the interval was                 */
    bool has_active_ratio;
    bool has_mhz;        /* false for an interval spent entirely off  */
} ovpc_macos_gpu_power;
typedef enum ovpc_gpu_read_mode
{
    OVPC_GPU_READ_SAMPLER = 0, /* a scheduled tick                         */
    OVPC_GPU_READ_QUERY = 1,   /* a snapshot, on its own baseline          */
    OVPC_GPU_READ_FINAL = 2    /* the sampler's interval open at stop      */
} ovpc_gpu_read_mode;
/* The GPU's active residency and mean clock since the previous read.
 * - The sampler reads about every OVPC_MACOS_GPU_POWER_INTERVAL_S: each
 *   IOReport read of the GPU's states costs about 2 ms of CPU time in the
 *   GPU driver when called at a sampling cadence (M3 Pro), and an interval
 *   mean loses nothing by being read less often. A tick up to
 *   OVPC_MACOS_GPU_POWER_SLACK_S early still reads: a 1 Hz schedule lands a
 *   few milliseconds either side of the second, and waiting for the next
 *   tick would double the interval.
 * - A final read closes the interval the sampler has open, unless it is
 *   shorter than OVPC_MACOS_MIN_INTERVAL_S less its slack, as for the CPU
 *   clocks.
 * - A query measures from the previous query, at least
 *   OVPC_MACOS_MIN_INTERVAL_S earlier.
 * The first call subscribes and only sets both baselines. False when there
 * is no interval to report. */
#define OVPC_MACOS_GPU_POWER_INTERVAL_S 1.0
#define OVPC_MACOS_GPU_POWER_SLACK_S 0.05
bool ovpc_macos_gpu_power_read(ovpc_gpu_device* device, ovpc_gpu_read_mode mode, ovpc_macos_gpu_power* out);
/* Whether the next sampler read (or, with `query`, the next query) will
 * produce no value on purpose: subscribing, a new interval, or not yet due. */
bool ovpc_macos_gpu_power_held(const ovpc_gpu_device* device, bool query);
/* The sampler's next read starts a new interval instead of reporting, so a
 * recording never averages across the gap before it. */
void ovpc_macos_gpu_power_reset(ovpc_gpu_device* device);
void ovpc_macos_gpu_release(ovpc_gpu_device* device);
/* Resident graphics-tagged memory of this process; false when the kernel's
 * task_vm_info revision does not carry the graphics ledger. */
bool ovpc_macos_gpu_process_memory(uint64_t* bytes);
/* What the next GPU reads serve. A query is set and restored under the
 * sampling lock; the final read is set in the stop path, after the sampler
 * has been joined. */
void ovpc_gpu_set_read_mode(ovpc_gpu* g, ovpc_gpu_read_mode mode);
/* Subscribes the selected interval sources of every device. */
void ovpc_gpu_prime(ovpc_gpu* g);
#endif

/* Begin a recorded scope and return its absolute monotonic start. The clock
 * read is shared with the recorded duration; failed begins leave it untouched. */
uint64_t ovpc_scope_begin_timed(uint32_t domain, const char* name, uint32_t color,
                               double* monotonic_start);

/* ------------------------------------------------------------------ nvtx */
void ovpc_nvtx_startup(const char* component, int force);
/* Session names are registered so Nsight's default NVTX capture filter can
 * match them. High-frequency marks and scopes keep the ASCII fast path. */
void ovpc_nvtx_session_push(const char* name, uint64_t id);
void ovpc_nvtx_teardown(void);
#ifndef _WIN32
void ovpc_nvtx_fork_prepare(void);
void ovpc_nvtx_fork_release(void);
void ovpc_nvtx_fork_child(void);
#endif
/* Keep NVTX's header implementation in one translation unit on Windows. */
#ifdef _WIN32
void ovpc_nvtx_thread_name(uint32_t thread_id, const wchar_t* name);
#else
void ovpc_nvtx_thread_name(uint32_t thread_id, const char* name);
#endif

/* ---------------------------------------------------------------- hwinfo */
/* Emits the hardware object -- no surrounding key, so it composes into a run
 * document as well as standing alone. */
/* `may_open` lets the caller distinguish "no sampler, so open NVML to answer"
 * from "the sampler is running and was configured without a GPU". Passing a
 * NULL `g` used to mean both, so hardware_info() opened NVML on every call of
 * a gpu=false run -- contradicting the setting and costing seconds. */
typedef struct
{
    char* json; /* Owned JSON. NULL encodes the literal null. */
    size_t len;
} ovpc_benchmark_value;

typedef struct
{
    ovpc_benchmark_value values[5];
    size_t count;
} ovpc_benchmark_settings;

#ifdef __linux__
int ovpc_proc_subject_dir(void);
#endif
bool ovpc_benchmark_details_requested(void);
void ovpc_benchmark_clear(ovpc_benchmark_settings* settings);
void ovpc_benchmark_capture(ovpc_benchmark_settings* settings, const ovpc_gpu* gpu, bool detailed);
void ovpc_benchmark_write(ovpc_buf* b, const ovpc_gpu* gpu, const ovpc_benchmark_settings* start,
                          const ovpc_benchmark_settings* stop);
void ovpc_hwinfo_json(ovpc_buf* b, const ovpc_gpu* g, bool may_open,
                      const ovpc_benchmark_settings* start, const ovpc_benchmark_settings* stop);

#endif /* OVPC_INTERNAL_H */
