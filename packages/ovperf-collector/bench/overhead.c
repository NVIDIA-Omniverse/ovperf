/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 *
 * Overhead gate.
 *
 * What this measures is the cost collection imposes on the HOST WORKLOAD:
 * a fixed-work frame loop is run with the collector down and with it up, and
 * the difference in frame time and throughput is the overhead. That is the
 * number a consumer feels. It is not the same number as "how long does one
 * sample take", which flatters the library by ignoring the sampler thread, the
 * cache it evicts and the scheduler slot it takes.
 *
 * Structure:
 *
 *   - Blocks alternate OFF, ON, OFF, ON, ... so any thermal or neighbour drift
 *     falls on both arms equally instead of on whichever ran second.
 *   - Compare ON/OFF within each matched block group, then take the median of
 *     those changes. Independent arm medians can select different speed
 *     regimes and turn shared drift or one disturbed block into overhead.
 *   - A control arm compares OFF against OFF. Whatever it reports is noise, and
 *     the gate cannot claim an overhead smaller than its own noise floor. The
 *     median, tail and throughput each get their own floor, because they are
 *     not noisy to the same degree.
 *
 * Exit status is the gate: 0 pass, 1 over budget, 2 the machine is too noisy
 * for the result to mean anything. On macOS, 3 the benchmark itself could not
 * run; elsewhere that case exits with EXIT_FAILURE.
 *
 * The collector runs its defaults at 10 Hz. On macOS, --all-metrics instead
 * enables every catalog metric at 10 Hz, a stress profile rather than the
 * budgeted configuration.
 */

#define _GNU_SOURCE

#include "ovperf_collector/ovperf_collector.h"
#include "ovperf_collector/ovperf_collector_config.h"

#include <math.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

/* The --frames trace records the frame thread's context switches and the CPU
 * it started and ended on. macOS has neither a per-thread rusage nor a
 * current-CPU query: there the switches are the process's and the CPU is -1. */
#if defined(__linux__)
#define TRACE_USAGE RUSAGE_THREAD
static int current_cpu(void)
{
    return sched_getcpu();
}
#else
#define TRACE_USAGE RUSAGE_SELF
static int current_cpu(void)
{
    return -1;
}
#endif

/* --------------------------------------------------------------- budget */
/* Thresholds are compiled in on purpose: a gate whose limits live in CI
 * variables is a gate somebody widens at 2am. Percent of the uninstrumented
 * baseline. */
#define BUDGET_FRAME_MEDIAN_PCT 1.0
#define BUDGET_FRAME_TAIL_PCT 3.0
#define BUDGET_THROUGHPUT_PCT 1.0
/* Above this, OFF does not even reproduce against OFF and no verdict is
 * possible on this machine. */
#define MAX_CONTROL_NOISE_PCT 3.0
/* Two macOS-only settings: a separate exit status when the benchmark could
 * not run, and a report of the CPU used by the process's other threads. */
#ifdef __APPLE__
#define EXIT_COULD_NOT_RUN 3
#define REPORT_OTHER_THREADS 1
#else
#define EXIT_COULD_NOT_RUN EXIT_FAILURE
#define REPORT_OTHER_THREADS 0
#endif

/* A block has to span many sampler periods. At 10 Hz and a sub-millisecond
 * frame, a short block catches zero, one or two ticks depending on luck, and
 * the instrumented arm then swings by more than the effect being measured.
 * 1600 frames is a few tenths of a second, so every block pays for several
 * ticks. */
#define BLOCKS 7 /* Odd count: the median is one observed pair's change. */
#define FRAMES_PER_BLOCK 1600
#define WORKSET_DOUBLES (32 * 1024) /* 256 KiB: L2-resident, not L1 */
/* Tuned for a sub-millisecond frame, which is deliberately hostile: it
 * over-weights the per-frame call cost against a real 60-120 Hz loop by more
 * than an order of magnitude. Passing here is a stronger claim than passing at
 * a realistic frame length. */
#define PASSES_PER_FRAME 6
/* p95, not p99. p99 is set by the few worst frames of a block, and one
 * descheduled frame moves it by more than this library ever could: measured
 * off-vs-off, the p99 control noise on a shared machine was 101%. A gate whose
 * noise floor exceeds its budget cannot fire, so it is not a gate. */
#define TAIL_PERCENTILE 95.0
/* Frames discarded at the head of every block, in every arm. Tearing the
 * collector down frees its buffers and joins its thread, and the frames
 * immediately after that pay for the re-faulted pages. Measured: without this,
 * the off-vs-off control tail reads 101% purely because the control block is
 * the one that follows a shutdown. Dropping the transition symmetrically is
 * what makes the arms comparable. */
#define WARMUP_FRAMES 100

static double g_work[WORKSET_DOUBLES];
static double g_frames[FRAMES_PER_BLOCK];
static FILE* g_frame_log;
static int g_block_index;
static int g_all_metrics;
typedef struct
{
    double frames[FRAMES_PER_BLOCK];
    double wall_ms, thread_ms;
    int instrumented, cpu_start, cpu_end;
    long voluntary_switches, involuntary_switches;
} block_trace;
static block_trace g_traces[2 + BLOCKS * 3];

static double mono(void)
{
    struct timespec ts;
#if defined(__APPLE__)
    /* Darwin's CLOCK_MONOTONIC counts whole microseconds, half a percent of
     * a 0.2 ms frame and too coarse for a 1% budget; this one ticks at
     * 41.7 ns. */
    clock_gettime(CLOCK_UPTIME_RAW, &ts);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Fixed work per frame, so the frame time is the measurement. Kept dependent
 * on its own output to stop the optimiser hoisting it out of the loop.
 * Keep one compiled workload body for both arms: inlining into the separate
 * ON/OFF paths can change loop layout and measure code generation as overhead.
 * The OFF-vs-OFF control cannot detect that systematic difference. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static double frame_work(double seed)
{
    double acc = seed;
    for (int pass = 0; pass < PASSES_PER_FRAME; ++pass)
    {
        for (int i = 0; i < WORKSET_DOUBLES; ++i)
        {
            acc = acc * 0.9999999 + g_work[i];
            g_work[i] = acc * 1e-9;
        }
    }
    return acc;
}

static int cmp_double(const void* a, const void* b)
{
    const double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

static double percentile(double* v, int n, double q)
{
    qsort(v, (size_t)n, sizeof *v, cmp_double);
    long k = (long)ceil(q / 100.0 * n) - 1;
    if (k < 0)
    {
        k = 0;
    }
    if (k >= n)
    {
        k = n - 1;
    }
    return v[k];
}

typedef struct
{
    double median_ms;
    double tail_ms;
    double throughput_fps;
    /* CPU used by every thread but the frame loop's, in percent of one core:
     * with collection on, essentially the sampler. Reported, not gated. */
    double others_cpu_pct;
} block_result;

static double seconds_between(struct timespec from, struct timespec to)
{
    return (double)(to.tv_sec - from.tv_sec) + (double)(to.tv_nsec - from.tv_nsec) * 1e-9;
}

/* One block of frames. `instrumented` decides whether the collector is up and
 * whether the loop calls into it, because both are part of the cost. */
static block_result run_block(int instrumented, double* seed)
{
    /* Start every arm in the same numeric regime. Carrying the decaying state
     * across all blocks reaches subnormals in the final control block. */
    for (int i = 0; i < WORKSET_DOUBLES; ++i)
    {
        g_work[i] = 1.0 + (double)i * 1e-7;
    }
    *seed = 1.0;

    int32_t counter_slot = -1;
    if (instrumented)
    {
        ovpc_result_t initialized;
        if (g_all_metrics)
        {
            static const char component[] = "overhead-bench";
            const ovpc_metric_rule_t every = {{"*", 1}, OVPC_METRIC_RULE_ENABLED | OVPC_METRIC_RULE_HZ, true, 10.0};
            const ovpc_config_entry_t entries[] = {
                ovpc_config_entry_component((ovpc_string_t){component, sizeof component - 1}),
                ovpc_config_entry_sample_hz(10.0),
                ovpc_config_entry_metric_rule(&every),
            };
            const ovpc_config_t all = {entries, sizeof entries / sizeof entries[0]};
            initialized = ovpc_initialize(&all);
        }
        else
        {
            ovpc_config cfg = ovpc_config_default();
            cfg.component = "overhead-bench";
            cfg.sample_hz = 10.0;
            initialized = ovpc_initialize_struct(&cfg);
        }
        if (initialized.status != OVPC_API_SUCCESS ||
            ovpc_start_collection().status != OVPC_API_SUCCESS)
        {
            fputs("could not start collector for the instrumented block\n", stderr);
            ovpc_shutdown();
            exit(EXIT_COULD_NOT_RUN);
        }
        counter_slot = ovpc_metric("bench.frame_index", "count");
    }

    struct rusage usage_start, usage_end;
    struct timespec thread_start, thread_end;
    int cpu_start = -1;
    double wall_start = 0.0;
    if (g_frame_log)
    {
        if (getrusage(TRACE_USAGE, &usage_start) != 0 ||
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &thread_start) != 0)
        {
            perror("block diagnostics");
            exit(EXIT_COULD_NOT_RUN);
        }
        cpu_start = current_cpu();
        wall_start = mono();
    }

    struct timespec process_from = {0, 0}, thread_from = {0, 0};
    double others_from = 0.0;
    for (int f = 0; f < FRAMES_PER_BLOCK; ++f)
    {
        if (REPORT_OTHER_THREADS && f == WARMUP_FRAMES)
        {
            /* From the end of warmup, so collection start-up falls in the
             * frames discarded anyway. Outside the frame's own timing. */
            clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &process_from);
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &thread_from);
            others_from = mono();
        }
        const double t0 = mono();
        uint64_t scope = 0;
        if (instrumented)
        {
            scope = ovpc_scope_begin(0, "frame", 0, 1);
        }
        *seed = frame_work(*seed);
        if (instrumented)
        {
            ovpc_record(counter_slot, (double)f);
            ovpc_scope_end(scope);
            ovpc_frame_tick(0, "bench", 0);
        }
        g_frames[f] = (mono() - t0) * 1000.0;
    }
    double others_cpu_pct = 0.0;
    if (REPORT_OTHER_THREADS)
    {
        struct timespec process_to, thread_to;
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &thread_to);
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &process_to);
        others_cpu_pct = (seconds_between(process_from, process_to) - seconds_between(thread_from, thread_to)) /
            (mono() - others_from) * 100.0;
    }

    if (g_frame_log)
    {
        block_trace* trace = &g_traces[g_block_index];
        trace->wall_ms = (mono() - wall_start) * 1000.0;
        trace->cpu_end = current_cpu();
        if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &thread_end) != 0 ||
            getrusage(TRACE_USAGE, &usage_end) != 0)
        {
            perror("block diagnostics");
            exit(EXIT_COULD_NOT_RUN);
        }
        trace->thread_ms = (double)(thread_end.tv_sec - thread_start.tv_sec) * 1000.0 +
                           (double)(thread_end.tv_nsec - thread_start.tv_nsec) * 1e-6;
        trace->instrumented = instrumented;
        trace->cpu_start = cpu_start;
        trace->voluntary_switches = usage_end.ru_nvcsw - usage_start.ru_nvcsw;
        trace->involuntary_switches = usage_end.ru_nivcsw - usage_start.ru_nivcsw;
    }

    if (instrumented)
    {
        ovpc_shutdown();
    }

    if (g_frame_log)
    {
        /* Preserve order before percentile() sorts, including warmup frames.
         * Defer formatting and I/O until every block has finished, so tracing
         * does not introduce I/O pauses between the measured arms. */
        memcpy(g_traces[g_block_index].frames, g_frames, sizeof g_frames);
        ++g_block_index;
    }

    double* kept = g_frames + WARMUP_FRAMES;
    const int n = FRAMES_PER_BLOCK - WARMUP_FRAMES;
    double total = 0.0;
    for (int f = 0; f < n; ++f)
    {
        total += kept[f];
    }
    block_result r;
    r.others_cpu_pct = others_cpu_pct;
    r.throughput_fps = n / (total / 1000.0);
    /* percentile() sorts in place, so read the tail first and the median
     * second -- both read from the same sorted array. */
    r.tail_ms = percentile(kept, n, TAIL_PERCENTILE);
    r.median_ms = percentile(kept, n, 50);
    return r;
}

static double median_of(double* v, int n)
{
    return percentile(v, n, 50);
}

static double pct_delta(double base, double other)
{
    return base > 0.0 ? (other - base) / base * 100.0 : 0.0;
}

typedef struct
{
    double delta_pct;
    double noise_pct;
} block_change;

static block_change compare_blocks(const double* off, const double* on, const double* control)
{
    double changes[BLOCKS], noise[BLOCKS];
    for (int b = 0; b < BLOCKS; ++b)
    {
        changes[b] = pct_delta(off[b], on[b]);
        /* Opposite control deviations are both noise; they must not cancel. */
        noise[b] = fabs(pct_delta(off[b], control[b]));
    }
    const block_change result = {median_of(changes, BLOCKS), median_of(noise, BLOCKS)};
    return result;
}

static int overhead_verdict(double d_med, double d_tail, double d_fps,
                           double noise, double noise_tail, double noise_fps)
{
    /* Each metric uses its matching OFF/OFF control, never the ON arm, as its floor. */
    const double gate_med = fmax(BUDGET_FRAME_MEDIAN_PCT, noise);
    const double gate_tail = fmax(BUDGET_FRAME_TAIL_PCT, noise_tail);
    const double gate_fps = fmax(BUDGET_THROUGHPUT_PCT, noise_fps);
    int failed = 0;
    if (d_med > gate_med)
    {
        printf("OVER BUDGET: frame time median +%.2f%% > %.2f%%\n", d_med, gate_med);
        failed = 1;
    }
    if (d_tail > gate_tail)
    {
        printf("OVER BUDGET: frame time p95 +%.2f%% > %.2f%%\n", d_tail, gate_tail);
        failed = 1;
    }
    if (d_fps > gate_fps)
    {
        printf("OVER BUDGET: throughput -%.2f%% > %.2f%%\n", d_fps, gate_fps);
        failed = 1;
    }
    /* Noise in one control must not hide an exceedance in another metric. */
    if (failed)
    {
        return 1;
    }
    if (noise > MAX_CONTROL_NOISE_PCT || noise_fps > MAX_CONTROL_NOISE_PCT)
    {
        printf("\nINCONCLUSIVE: off-vs-off median %.2f%% or throughput %.2f%% exceeds the %.2f%% ceiling.\n",
               noise, noise_fps, MAX_CONTROL_NOISE_PCT);
        return 2;
    }
    return 0;
}

int main(int argc, char** argv)
{
    const char* json_path = NULL;
    const char* frames_path = NULL;
    for (int i = 1; i < argc; ++i)
    {
        if (strcmp(argv[i], "--json") == 0 && i + 1 < argc)
        {
            json_path = argv[++i];
        }
        else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc)
        {
            frames_path = argv[++i];
        }
#ifdef __APPLE__
        else if (strcmp(argv[i], "--all-metrics") == 0)
        {
            g_all_metrics = 1;
        }
#endif
    }
    if (frames_path)
    {
        g_frame_log = fopen(frames_path, "w");
        if (!g_frame_log)
        {
            perror(frames_path);
            return EXIT_COULD_NOT_RUN;
        }
        fputs("block,instrumented,frame,ms\n", g_frame_log);
    }

    double seed = 1.0;

    /* Warm the caches and let the frequency governor settle before anything
     * counts. A cold first block otherwise lands entirely on whichever arm
     * runs first. */
    run_block(0, &seed);
    run_block(1, &seed);

    double off_med[BLOCKS], on_med[BLOCKS], ctl_med[BLOCKS];
    double off_tail[BLOCKS], on_tail[BLOCKS], ctl_tail[BLOCKS];
    double off_fps[BLOCKS], on_fps[BLOCKS], ctl_fps[BLOCKS];
    double off_others[BLOCKS], on_others[BLOCKS];

    for (int b = 0; b < BLOCKS; ++b)
    {
        /* Counterbalanced. A fixed OFF -> ON order lets any monotonic drift --
         * clocks settling, the package warming -- land entirely on whichever
         * arm runs second, where it reads as instrumentation cost. Alternating
         * which arm goes first cancels a linear drift instead of measuring
         * it. The control block stays last in both orders: it is there to size
         * the noise, not to be compared against a position. */
        block_result off, on;
        if (b % 2 == 0)
        {
            off = run_block(0, &seed);
            on = run_block(1, &seed);
        }
        else
        {
            on = run_block(1, &seed);
            off = run_block(0, &seed);
        }
        const block_result ctl = run_block(0, &seed);
        off_med[b] = off.median_ms;
        off_tail[b] = off.tail_ms;
        off_fps[b] = off.throughput_fps;
        on_med[b] = on.median_ms;
        on_tail[b] = on.tail_ms;
        on_fps[b] = on.throughput_fps;
        off_others[b] = off.others_cpu_pct;
        on_others[b] = on.others_cpu_pct;
        ctl_med[b] = ctl.median_ms;
        ctl_tail[b] = ctl.tail_ms;
        ctl_fps[b] = ctl.throughput_fps;
        fprintf(stderr, "block %d/%d  off %.3f ms  on %.3f ms  ctl %.3f ms\n", b + 1, BLOCKS,
                off.median_ms, on.median_ms, ctl.median_ms);
    }

    if (g_frame_log)
    {
        /* Blocks 0 and 1 warm up; subsequent triples follow the order above. */
        fprintf(stderr, "trace covers all %d frames, including %d warmup frames; "
                        "CPU IDs are endpoints, not migration counts\n",
                FRAMES_PER_BLOCK, WARMUP_FRAMES);
        for (int b = 0; b < g_block_index; ++b)
        {
            const block_trace* trace = &g_traces[b];
            fprintf(stderr,
                    "trace block %d instrumented %d cpu %d->%d wall %.6f ms thread %.6f ms "
                    "switches %ld voluntary %ld involuntary\n",
                    b, trace->instrumented, trace->cpu_start, trace->cpu_end,
                    trace->wall_ms, trace->thread_ms,
                    trace->voluntary_switches, trace->involuntary_switches);
            for (int f = 0; f < FRAMES_PER_BLOCK; ++f)
            {
                fprintf(g_frame_log, "%d,%d,%d,%.9f\n", b, trace->instrumented, f, trace->frames[f]);
            }
        }
        const int write_failed = ferror(g_frame_log);
        if (fclose(g_frame_log) != 0 || write_failed)
        {
            fputs("could not write frame measurements\n", stderr);
            return EXIT_COULD_NOT_RUN;
        }
    }

    const block_change frame = compare_blocks(off_med, on_med, ctl_med);
    const block_change tail = compare_blocks(off_tail, on_tail, ctl_tail);
    const block_change throughput = compare_blocks(off_fps, on_fps, ctl_fps);

    const double base_med = median_of(off_med, BLOCKS);
    const double inst_med = median_of(on_med, BLOCKS);
    const double ctrl_med = median_of(ctl_med, BLOCKS);
    const double ctrl_tail = median_of(ctl_tail, BLOCKS);
    const double base_tail = median_of(off_tail, BLOCKS);
    const double inst_tail = median_of(on_tail, BLOCKS);
    const double base_fps = median_of(off_fps, BLOCKS);
    const double inst_fps = median_of(on_fps, BLOCKS);
    const double ctrl_fps = median_of(ctl_fps, BLOCKS);
    const double base_others = REPORT_OTHER_THREADS ? median_of(off_others, BLOCKS) : 0.0;
    const double inst_others = REPORT_OTHER_THREADS ? median_of(on_others, BLOCKS) : 0.0;

    const double d_med = frame.delta_pct;
    const double d_tail = tail.delta_pct;
    const double d_fps = -throughput.delta_pct; /* positive = loss */
    const double noise = frame.noise_pct;
    /* A tail is noisier than a median, so the tail gets its own noise floor.
     * Sharing the median's would make the p99 gate fire on scheduler jitter
     * that has nothing to do with this library. */
    const double noise_tail = tail.noise_pct;
    /* Throughput depends on every frame, so its control is not the frame median. */
    const double noise_fps = throughput.noise_pct;

    printf("\novperf_collector overhead, host workload\n");
    printf("  %d frames per block (first %d discarded), %d blocks, work set %d KiB%s\n",
           FRAMES_PER_BLOCK, WARMUP_FRAMES, BLOCKS,
           (int)(WORKSET_DOUBLES * sizeof(double) / 1024),
           g_all_metrics ? ", every metric at 10 Hz" : "");
    puts("  deltas and control noise are medians of matched block changes; arm medians are descriptive");
    printf("  %-22s %10s %10s %9s %9s\n", "measure", "baseline", "collecting", "delta", "budget");
    printf("  %-22s %9.4f %10.4f %8.2f%% %8.2f%%\n", "frame time median (ms)", base_med, inst_med,
           d_med, BUDGET_FRAME_MEDIAN_PCT);
    printf("  %-22s %9.4f %10.4f %8.2f%% %8.2f%%\n", "frame time p95 (ms)", base_tail, inst_tail,
           d_tail, BUDGET_FRAME_TAIL_PCT);
    printf("  %-22s %9.2f %10.2f %8.2f%% %8.2f%%\n", "throughput (fps)", base_fps, inst_fps, d_fps,
           BUDGET_THROUGHPUT_PCT);
    printf("  %-22s %9s %10.4f %8.2f%% %8.2f%%\n", "control median", "", ctrl_med, noise,
           MAX_CONTROL_NOISE_PCT);
    printf("  %-22s %9s %10.4f %8.2f%% %8s\n", "control p95", "", ctrl_tail, noise_tail, "-");
    printf("  %-22s %9s %10.2f %8.2f%% %8.2f%%\n", "control throughput", "", ctrl_fps, noise_fps,
           MAX_CONTROL_NOISE_PCT);
    if (REPORT_OTHER_THREADS)
    {
        printf("  %-22s %8.3f%% %9.3f%%   of one core, not gated\n", "other threads' CPU", base_others,
               inst_others);
    }

    if (json_path)
    {
        FILE* f = fopen(json_path, "w");
        if (f)
        {
            fprintf(f, "{\"schema\":\"ovperf_collector.overhead.v1\",");
            if (g_all_metrics) fprintf(f, "\"metrics\":\"all\",");
            fprintf(f,
                    "\"estimator\":\"median_of_paired_changes\",\"frames_per_block\":%d,\"blocks\":%d,"
                    "\"baseline\":{\"frame_median_ms\":%.6f,\"frame_p95_ms\":%.6f,\"fps\":%.4f},"
                    "\"collecting\":{\"frame_median_ms\":%.6f,\"frame_p95_ms\":%.6f,\"fps\":%.4f},"
                    "\"delta_pct\":{\"frame_median\":%.4f,\"frame_p95\":%.4f,\"throughput_loss\":"
                    "%.4f},\"control_noise_pct\":%.4f,\"control_noise_p95_pct\":%.4f,"
                    "\"control_noise_throughput_pct\":%.4f,"
                    "\"budget_pct\":{\"frame_median\":%.2f,\"frame_p95\":%.2f,\"throughput_loss\":"
                    "%.2f,\"max_control_noise\":%.2f}",
                    FRAMES_PER_BLOCK, BLOCKS, base_med, base_tail, base_fps, inst_med, inst_tail,
                    inst_fps, d_med, d_tail, d_fps, noise, noise_tail, noise_fps, BUDGET_FRAME_MEDIAN_PCT,
                    BUDGET_FRAME_TAIL_PCT, BUDGET_THROUGHPUT_PCT, MAX_CONTROL_NOISE_PCT);
            if (REPORT_OTHER_THREADS)
            {
                fprintf(f, ",\"other_threads_cpu_pct\":{\"baseline\":%.4f,\"collecting\":%.4f}", base_others,
                        inst_others);
            }
            fprintf(f, "}\n");
            fclose(f);
        }
    }

    const int verdict = overhead_verdict(d_med, d_tail, d_fps, noise, noise_tail, noise_fps);
    printf("\n%s\n", verdict == 0 ? "PASS" : verdict == 2 ? "INCONCLUSIVE" : "FAIL");
    return verdict;
}
