/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */

/* Per-source cost, in nanoseconds.
 *
 * bench/overhead.c answers "does collecting change the workload's numbers".
 * This answers the question underneath it: what does each individual source
 * cost, so a period can be chosen per source rather than for the loop as a
 * whole. The sources differ by more than two orders of magnitude, so a single
 * uniform rate would be paced by the slowest one.
 *
 * Median of N iterations, not mean: one preempted iteration otherwise moves a
 * figure the reader is about to size a sample rate from.
 *
 * Back-to-back calls run with warm caches on an awake core. The sampler calls
 * a source once per period, and on macOS such a call costs about ten times
 * its back-to-back figure, so there the sources it calls are timed that way
 * too. Elsewhere only the back-to-back figures are reported. */

#include <ovperf_collector/ovperf_collector.h>

#include "../c/src/ovpc_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __APPLE__
#include <unistd.h>
#define CADENCE_CALLS 20
#define CADENCE_US 100000
#endif

#define ITERS 2000

/* What one call does differs by platform; so does what a host can lack. */
#ifdef __APPLE__
#define NOTE_PROC_READ "resident size + cpu + storage I/O, one call"
#define NOTE_MEMORY_DETAIL "peak resident size, teardown only"
#define NOTE_CGROUP_READ "no cgroups on macOS: fills in \"absent\""
#define NOTE_GPU_PROCESSES "this process's graphics memory ledger"
#define NOTE_NO_FREQUENCY "no CPU frequency source on this host"
#define NOTE_FREQUENCY_INTERVAL "an interval mean: see the cadence figures"
#define NOTE_NO_GPU "no GPU on this host"
#define FREQUENCY_CORES "cores with a frequency source"
#else
#define NOTE_PROC_READ "rss + cpu + cgroup cpu + 4 io counters, one call"
#define NOTE_MEMORY_DETAIL "RssAnon/File/Shmem + VmHWM, teardown only"
#define NOTE_CGROUP_READ "limits + memory.peak + cpu.stat"
#define NOTE_GPU_PROCESSES "compute + graphics lists, max() dedup"
#define NOTE_NO_FREQUENCY "no cpufreq driver on this host"
#define NOTE_NO_GPU "no NVML on this host"
#define FREQUENCY_CORES "cpufreq cores"
#endif

static int cmp_d(const void* a, const void* b)
{
    const double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

static double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

typedef struct
{
    const char* name;
    const char* note;
    double median_ns;
    int measured;
} row;

static row rows[32];
static int row_count;
#ifdef __APPLE__
static row cadence[16];
static int cadence_count;
#endif

#define TIME_BLOCK(label, note_text, body)                                                        \
    do                                                                                            \
    {                                                                                             \
        static double samples_[ITERS];                                                                   \
        for (int i_ = 0; i_ < 64; ++i_)                                                           \
        {                                                                                         \
            body;                                                                                 \
        }                                                                                         \
        for (int i_ = 0; i_ < ITERS; ++i_)                                                        \
        {                                                                                         \
            const double t0_ = now_ns();                                                          \
            body;                                                                                 \
            samples_[i_] = now_ns() - t0_;                                                               \
        }                                                                                         \
        qsort(samples_, ITERS, sizeof samples_[0], cmp_d);                                                      \
        rows[row_count].name = (label);                                                           \
        rows[row_count].note = (note_text);                                                       \
        rows[row_count].median_ns = samples_[ITERS / 2];                                                 \
        rows[row_count].measured = 1;                                                             \
        row_count++;                                                                              \
    } while (0)

#ifdef __APPLE__
/* One call per 100 ms, the sampler's default period. */
#define TIME_CADENCE(label, note_text, body)                                                      \
    do                                                                                            \
    {                                                                                             \
        static double samples_[CADENCE_CALLS];                                                    \
        for (int i_ = 0; i_ < CADENCE_CALLS; ++i_)                                                \
        {                                                                                         \
            usleep(CADENCE_US);                                                                   \
            const double t0_ = now_ns();                                                          \
            body;                                                                                 \
            samples_[i_] = now_ns() - t0_;                                                        \
        }                                                                                         \
        qsort(samples_, CADENCE_CALLS, sizeof samples_[0], cmp_d);                                \
        cadence[cadence_count].name = (label);                                                    \
        cadence[cadence_count].note = (note_text);                                                \
        cadence[cadence_count].median_ns = samples_[CADENCE_CALLS / 2];                           \
        cadence[cadence_count].measured = 1;                                                      \
        cadence_count++;                                                                          \
    } while (0)
#endif

static void skip(const char* label, const char* note)
{
    rows[row_count].name = label;
    rows[row_count].note = note;
    rows[row_count].median_ns = 0.0;
    rows[row_count].measured = 0;
    row_count++;
}

int main(int argc, char** argv)
{
    const char* json_path = NULL;
    for (int i = 1; i < argc; ++i)
    {
        if (strcmp(argv[i], "--json") == 0 && i + 1 < argc)
        {
            json_path = argv[++i];
        }
    }

    /* Clock resolution bounds every figure below. A source measured at the
     * same order as the clock is reported as "at the floor", not as a number.
     * A coarse clock (macOS ticks at 41.7 ns) usually reads the same value
     * twice; there the floor is its smallest step. */
    double clk[ITERS];
    for (int i = 0; i < ITERS; ++i)
    {
        const double a = now_ns();
        clk[i] = now_ns() - a;
    }
    qsort(clk, ITERS, sizeof clk[0], cmp_d);
#ifdef __APPLE__
    double step = 0.0;
    for (int i = 0; i < ITERS && step == 0.0; ++i) step = clk[i]; /* sorted: the first above zero */
    const double clock_floor = clk[ITERS / 2] > step ? clk[ITERS / 2] : step;
#else
    const double clock_floor = clk[ITERS / 2];
#endif

    /* ---------------------------------------------------------- host sources */
    /* Node CPU is opt-in: measure it separately from the existing process read
     * and leave it out of the proc + gpu tick estimate below. */
    const unsigned int proc_sources = OVPC_SOURCE_PROC & ~OVPC_SOURCE_NODE_STAT;
    ovpc_proc_sampler* proc = ovpc_proc_open_selected(proc_sources);
    ovpc_proc_sample ps;
    TIME_BLOCK("proc.read", NOTE_PROC_READ,
               ovpc_proc_read_selected(proc, 0.0, proc_sources, true, true, &ps));
    ovpc_proc_sampler* node = ovpc_proc_open_selected(OVPC_SOURCE_NODE_STAT);
    TIME_BLOCK("proc.read_node", "opt-in node CPU over its capacity, one call",
               ovpc_proc_read_selected(node, 0.0, OVPC_SOURCE_NODE_STAT, false, false, &ps));
    ovpc_proc_close(node);

    uint64_t detail[4];
    bool present[4];
    TIME_BLOCK("proc.memory_detail", NOTE_MEMORY_DETAIL,
               ovpc_proc_memory_detail(proc, detail, present));

    ovpc_freq_sampler* freq = ovpc_freq_open();
    const int cores = ovpc_freq_count(freq);
    if (cores > 0)
    {
#ifdef __APPLE__
        /* An interval mean: a read sooner than the minimum interval after the
         * previous one is declined, so back-to-back calls measure nothing.
         * The cadence figures below hold its cost. */
        skip("freq.read_aggregate", NOTE_FREQUENCY_INTERVAL);
        skip("freq.read_per_core", NOTE_FREQUENCY_INTERVAL);
#else
        double lo, mean, hi;
        TIME_BLOCK("freq.read_aggregate", "min/mean/max across every core",
                   ovpc_freq_read(freq, &lo, &mean, &hi, NULL));
        double* per = (double*)calloc((size_t)cores, sizeof *per);
        TIME_BLOCK("freq.read_per_core", "same sweep, retaining each core",
                   ovpc_freq_read(freq, &lo, &mean, &hi, per));
        free(per);
#endif
    }
    else
    {
        skip("freq.read_aggregate", NOTE_NO_FREQUENCY);
        skip("freq.read_per_core", NOTE_NO_FREQUENCY);
    }

    ovpc_cgroup cg;
    TIME_BLOCK("cgroup.read", NOTE_CGROUP_READ, ovpc_cgroup_read(&cg));

    /* ----------------------------------------------------------- gpu sources */
    ovpc_gpu* gpu = ovpc_gpu_open(true);
    if (ovpc_gpu_available(gpu) && ovpc_gpu_count(gpu) > 0)
    {
        ovpc_gpu_sample gs;
#ifdef __APPLE__
        /* A tick reads the in-use memory from the IORegistry; the IOReport
         * performance states behind utilization and the clock are read
         * about once a second, and timed on their own below. */
        ovpc_gpu_device* device = (ovpc_gpu_device*)ovpc_gpu_device_at(gpu, 0);
        TIME_BLOCK("gpu.read", "in-use memory (IOReport states: once a second)", ovpc_gpu_read(gpu, 0, 0.0, &gs));
        uint64_t in_use = 0;
        TIME_BLOCK("gpu.memory_ioregistry", "PerformanceStatistics from the IORegistry",
                   (void)ovpc_macos_gpu_memory(device, &in_use));
        ovpc_macos_gpu_power power;
        (void)ovpc_macos_gpu_power_read(device, OVPC_GPU_READ_SAMPLER, &power); /* subscribes on first use */
        if (device->power)
        {
            double mhz;
            double active_ratio;
            TIME_BLOCK("gpu.power_ioreport", "GPU performance-state residency: utilization and clock",
                       (void)ovpc_ioreport_read(device->power, OVPC_IOREPORT_SAMPLER, &mhz, &active_ratio));
        }
        else
        {
            skip("gpu.power_ioreport", "no GPU performance states on this host");
        }
#else
        TIME_BLOCK("gpu.read", "memory v2 + utilisation + sm clock, per device",
                   ovpc_gpu_read(gpu, 0, 0.0, &gs));
#endif

        ovpc_gpu_process processes[64];
        ovpc_gpu_process_query query;
        TIME_BLOCK("gpu.processes", NOTE_GPU_PROCESSES,
                   ovpc_gpu_processes(gpu, 0, processes, 64, &query));
    }
    else
    {
        skip("gpu.read", NOTE_NO_GPU);
        skip("gpu.processes", NOTE_NO_GPU);
    }

    /* ------------------------------------------------------------ store path */
    ovpc_registry reg;
    ovpc_registry_init(&reg, 0);
    const int32_t bench_slot = ovpc_registry_slot(&reg, "bench.slot", "count");
    TIME_BLOCK("registry.record", "one sample into a column, the hot path",
               ovpc_registry_record(&reg, bench_slot, 1.0, 0.0));
    TIME_BLOCK("registry.slot_lookup", "name to slot, done once at registration",
               (void)ovpc_registry_slot(&reg, "bench.slot", "count"));

    /* ------------------------------------------------------------ public api */
    ovpc_config cfg = ovpc_config_default();
    cfg.component = "bench";
    cfg.sample_hz = 1.0; /* the sampler thread must not skew the API figures */
    cfg.collect_gpu = 0;
    const ovpc_result_t api_initialized = ovpc_initialize_struct(&cfg);
    if (api_initialized.status == OVPC_API_SUCCESS && ovpc_start_collection().status == OVPC_API_SUCCESS)
    {
        const uint32_t dom = ovpc_nvtx_domain("bench");
        const int nvtx_on = ovpc_nvtx_enabled();

        TIME_BLOCK("api.scope",
                   nvtx_on ? "scope_begin + scope_end, profiler attached"
                           : "scope_begin + scope_end, no profiler attached",
                   ovpc_scope_end(ovpc_scope_begin(dom, "bench.scope", 0, 1)));
        TIME_BLOCK("api.frame_tick", "one frame declaration", ovpc_frame_tick(dom, "bench", 0));
        const int32_t user = ovpc_metric("bench.user_count", "count");
        TIME_BLOCK("api.record", "user counter write by slot", ovpc_record(user, 1.0));

        TIME_BLOCK("api.nvtx_range", nvtx_on ? "push + pop, profiler attached"
                                             : "push + pop, no profiler: the inert path",
                   do {
                       ovpc_nvtx_range_push(dom, "bench", ovpc_payload_none(), 0);
                       ovpc_nvtx_range_pop(dom);
                   } while (0));

        /* Registration is not timed: it happens once per counter, and returns
         * 0 with no profiler, which is what makes the sample below inert. */
        const uint64_t series = ovpc_nvtx_counter(dom, "bench.series", "count");
        TIME_BLOCK("api.nvtx_counter",
                   nvtx_on ? "one plotted sample, profiler attached"
                           : "one plotted sample, no profiler: the inert path",
                   ovpc_nvtx_counter_sample(dom, series, 1.0));
        ovpc_shutdown();
    }
    else
    {
        if (api_initialized.status == OVPC_API_SUCCESS) ovpc_shutdown();
        skip("api.scope", "collector would not start");
        skip("api.frame_tick", "collector would not start");
        skip("api.record", "collector would not start");
        skip("api.nvtx_range", "collector would not start");
        skip("api.nvtx_counter", "collector would not start");
    }

#ifdef __APPLE__
    /* ------------------------------------------- at the sampler's cadence */
    TIME_CADENCE("proc.read", "10 Hz by default", ovpc_proc_read(proc, 0.0, &ps));
    if (cores > 0)
    {
        double lo, mean, hi;
        TIME_CADENCE("freq.read_aggregate", "1 Hz by default", ovpc_freq_read(freq, &lo, &mean, &hi, NULL));
    }
    if (ovpc_gpu_available(gpu) && ovpc_gpu_count(gpu) > 0)
    {
        ovpc_gpu_sample gs;
        ovpc_gpu_process processes[64];
        ovpc_gpu_process_query query;
        ovpc_gpu_device* device = (ovpc_gpu_device*)ovpc_gpu_device_at(gpu, 0);
        TIME_CADENCE("gpu.read", "10 Hz by default", ovpc_gpu_read(gpu, 0, 0.0, &gs));
        if (device->power)
        {
            double mhz;
            double active_ratio;
            TIME_CADENCE("gpu.power_ioreport", "read about once a second",
                         (void)ovpc_ioreport_read(device->power, OVPC_IOREPORT_SAMPLER, &mhz, &active_ratio));
        }
        TIME_CADENCE("gpu.processes", "10 Hz by default", ovpc_gpu_processes(gpu, 0, processes, 64, &query));
    }
#endif

    ovpc_registry_free(&reg);
    ovpc_gpu_close(gpu);
    ovpc_freq_close(freq);
    ovpc_proc_close(proc);

    /* ----------------------------------------------------------------- report */
    printf("\novperf_collector per-source cost\n");
    printf("  median of %d iterations; clock floor %.0f ns; %d " FREQUENCY_CORES "\n\n", ITERS,
           clock_floor, cores);
    printf("  %-24s %12s   %s\n", "source", "median", "what one call does");
    printf("  %-24s %12s   %s\n", "------------------------", "------------",
           "-------------------------------------------");
    for (int i = 0; i < row_count; ++i)
    {
        if (!rows[i].measured)
        {
            printf("  %-24s %12s   %s\n", rows[i].name, "-", rows[i].note);
            continue;
        }
        const double ns = rows[i].median_ns;
        char v[32];
        if (ns < clock_floor * 2.0)
        {
            snprintf(v, sizeof v, "<%.0f ns", clock_floor * 2.0);
        }
        else if (ns >= 1000.0)
        {
            snprintf(v, sizeof v, "%.1f us", ns / 1000.0);
        }
        else
        {
            snprintf(v, sizeof v, "%.0f ns", ns);
        }
        printf("  %-24s %12s   %s\n", rows[i].name, v, rows[i].note);
    }

    double tick = 0.0;
    for (int i = 0; i < row_count; ++i)
    {
        if (rows[i].measured
            && (strcmp(rows[i].name, "proc.read") == 0 || strcmp(rows[i].name, "gpu.read") == 0
                || strcmp(rows[i].name, "gpu.processes") == 0))
        {
            tick += rows[i].median_ns;
        }
    }
    printf("\n  one 10 Hz tick (proc + gpu sources) = %.1f us, %.4f%% of one core\n", tick / 1000.0,
           tick / 1e9 * 10.0 * 100.0);
#ifdef __APPLE__
    /* The default sampler's work per second from the cadence figures: the
     * 10 Hz sources ten times, the frequency sweep and the Apple GPU clock
     * once. */
    double per_second = 0.0;
    printf("\n  at the sampler's cadence: one call per %d ms, median of %d\n", CADENCE_US / 1000, CADENCE_CALLS);
    for (int i = 0; i < cadence_count; ++i)
    {
        const double ns = cadence[i].median_ns;
        const int once = strcmp(cadence[i].name, "freq.read_aggregate") == 0 ||
            strcmp(cadence[i].name, "gpu.power_ioreport") == 0;
        per_second += ns * (once ? 1.0 : 10.0);
        printf("  %-24s %9.1f us   %s\n", cadence[i].name, ns / 1000.0, cadence[i].note);
    }
    printf("  default sampler = %.1f us of source calls per second, %.4f%% of one core\n", per_second / 1000.0,
           per_second / 1e9 * 100.0);
#endif

    if (json_path)
    {
        FILE* f = fopen(json_path, "w");
        if (f)
        {
            fprintf(f, "{\"schema\":\"ovperf_collector.cost.v1\",\"iterations\":%d,", ITERS);
            fprintf(f, "\"clock_floor_ns\":%.1f,\"cpufreq_cores\":%d,\"sources\":{", clock_floor,
                    cores);
            int first = 1;
            for (int i = 0; i < row_count; ++i)
            {
                if (!rows[i].measured)
                {
                    continue;
                }
                fprintf(f, "%s\"%s\":%.1f", first ? "" : ",", rows[i].name, rows[i].median_ns);
                first = 0;
            }
            fprintf(f, "},\"tick_ns\":%.1f", tick);
#ifdef __APPLE__
            fprintf(f, ",\"cadence_us\":%d,\"cadence_sources\":{", CADENCE_US);
            for (int i = 0; i < cadence_count; ++i)
            {
                fprintf(f, "%s\"%s\":%.1f", i ? "," : "", cadence[i].name, cadence[i].median_ns);
            }
            fprintf(f, "},\"default_sampler_ns_per_s\":%.1f", per_second);
#endif
            fprintf(f, "}\n");
            fclose(f);
            printf("  wrote %s\n", json_path);
        }
    }
    return 0;
}
