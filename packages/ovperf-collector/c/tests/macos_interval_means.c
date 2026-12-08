/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
/* The summary means of the IOReport series, from a recording of the whole
 * collector with the reader scripted.
 *
 * A CPU clock, the GPU's active residency and the GPU's clock are means over
 * the interval a read closed, and the reader states how long it was. The
 * summary must weigh each value by that length: not by the time between
 * samples, and not at all for a read that had no value for a series. The
 * reader below stands in for ovpc_ioreport_macos.c, so the linker takes
 * nothing from that file: it returns a fixed sequence of values with lengths
 * that have nothing to do with when it is read. The sampler, the GPU and
 * frequency sources above it, the registry and the summary are the
 * library's own. The lengths are a few milliseconds, so each interval lies
 * inside the recording and inside the session, and the reader has no value
 * before the session has begun. A second recording, long enough for the
 * series to be thinned, holds the mean of the whole recording to every
 * value and not to the ones retained.
 *
 * The same binary then records readings under the name of an IOReport series
 * with the source turned off: those are readings, and their mean is the one
 * any other series of readings has. */
#include "ovpc_internal.h"
#include "ovperf_collector/ovperf_collector_config.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef __APPLE__
int main(void)
{
    return 0;
}
#elif defined(OVPC_MACOS_NO_IOREPORT)
/* A build without the reader has stubs of its own in place of this one. */
int main(void)
{
    puts("macos_interval_means: built without IOReport");
    return 0;
}
#else
#define CORES 2

typedef struct
{
    double core[CORES]; /* NAN: the cluster stayed idle for the interval */
    double seconds;
} cpu_read;

typedef struct
{
    double active; /* share of the interval the GPU was powered */
    double mhz;    /* NAN: off for the whole interval */
    double seconds;
} gpu_read;

static const cpu_read CPU[] = {
    {{3000.0, 1000.0}, 0.004}, {{1000.0, NAN}, 0.016}, {{2000.0, 3000.0}, 0.002},
    {{NAN, 500.0}, 0.008},     {{4000.0, 4000.0}, 0.001}, {{1500.0, NAN}, 0.032},
};
static const gpu_read GPU[] = {{0.25, 800.0, 0.004}, {0.0, NAN, 0.012}, {0.75, 400.0, 0.002}};
#define CPU_READS ((int)(sizeof CPU / sizeof CPU[0]))
#define GPU_READS ((int)(sizeof GPU / sizeof GPU[0]))

struct ovpc_ioreport
{
    bool gpu;
};
static struct ovpc_ioreport g_cpu_reader = {false};
static struct ovpc_ioreport g_gpu_reader = {true};
static atomic_int g_cpu_read;
static atomic_int g_gpu_read;
static atomic_bool g_gpu_subscribed;
static atomic_bool g_reading; /* the script is being read */
static atomic_int g_cpu_reads; /* how many CPU reads have a value: the script, repeated */
static unsigned int g_gpu_accelerator;
static double g_cpu_seconds;
static double g_gpu_seconds;

/* ----------------------------------------------- the reader, scripted */
bool ovpc_ioreport_available(ovpc_ioreport_kind kind)
{
    (void)kind;
    return true;
}

ovpc_ioreport* ovpc_ioreport_open_cpu(void)
{
    return &g_cpu_reader;
}

/* The script is one GPU's: a second accelerator has no reader. */
ovpc_ioreport* ovpc_ioreport_open_gpu(unsigned int accelerator)
{
    if (atomic_load(&g_gpu_subscribed) && accelerator != g_gpu_accelerator) return NULL;
    g_gpu_accelerator = accelerator;
    atomic_store(&g_gpu_subscribed, true);
    return &g_gpu_reader;
}

void ovpc_ioreport_close(ovpc_ioreport* r)
{
    (void)r;
}

int ovpc_ioreport_count(const ovpc_ioreport* r)
{
    return r && !r->gpu ? CORES : 1;
}

bool ovpc_ioreport_usable(const ovpc_ioreport* r)
{
    return r != NULL;
}

/* One value of the script for each read of the sampler once the test says
 * so, then none: the read a stop makes finds nothing more. A query has no
 * values. */
bool ovpc_ioreport_read(ovpc_ioreport* r, int baseline, double* mhz, double* active_ratio)
{
    if (!r || baseline != OVPC_IOREPORT_SAMPLER || !atomic_load(&g_reading)) return false;
    if (r->gpu)
    {
        const int at = atomic_load(&g_gpu_read);
        if (at >= GPU_READS) return false;
        mhz[0] = GPU[at].mhz;
        if (active_ratio) active_ratio[0] = GPU[at].active;
        g_gpu_seconds = GPU[at].seconds;
        atomic_store(&g_gpu_read, at + 1);
        return true;
    }
    const int at = atomic_load(&g_cpu_read);
    if (at >= atomic_load(&g_cpu_reads)) return false;
    for (int i = 0; i < CORES; ++i) mhz[i] = CPU[at % CPU_READS].core[i];
    g_cpu_seconds = CPU[at % CPU_READS].seconds;
    atomic_store(&g_cpu_read, at + 1);
    return true;
}

double ovpc_ioreport_interval(const ovpc_ioreport* r, int baseline)
{
    if (!r || baseline != OVPC_IOREPORT_SAMPLER) return 0.0;
    return r->gpu ? g_gpu_seconds : g_cpu_seconds;
}

void ovpc_ioreport_reset(ovpc_ioreport* r, int baseline)
{
    (void)r, (void)baseline;
}

void ovpc_ioreport_preload(void)
{
}

void ovpc_ioreport_fork_child(void)
{
}

/* --------------------------------------------------------- the summary */
static char* summary_of(uint64_t session)
{
    const size_t length = ovpc_summary_json(NULL, 0, session);
    char* text = (char*)malloc(length + 1);
    assert(text && ovpc_summary_json(text, length + 1, session) == length);
    return text;
}

/* The sample count and the mean a summary holds for a series; false where
 * it holds none. */
static bool summarized(const char* summary, const char* name, long* n, double* mean)
{
    char key[160];
    snprintf(key, sizeof key, "\"%s\":{\"n\":", name);
    const char* entry = strstr(summary, key);
    if (!entry) return false;
    char* end = NULL;
    *n = strtol(entry + strlen(key), &end, 10);
    assert(strncmp(end, ",\"mean\":", 8) == 0);
    *mean = strtod(end + 8, NULL);
    return true;
}

static void expect(const char* summary, const char* name, long count, double area, double span)
{
    long n = 0;
    double mean = 0.0;
    if (!summarized(summary, name, &n, &mean))
    {
        fprintf(stderr, "%s: not in the summary %s\n", name, summary);
        assert(0);
    }
    if (n != count || fabs(mean - area / span) > 1e-6 * (area / span))
    {
        fprintf(stderr, "%s: n %ld mean %.6f, expected n %ld mean %.6f\n", name, n, mean, count, area / span);
        assert(0);
    }
}

static void initialize(const char* const* names, int count, uint64_t max_samples)
{
    ovpc_metric_rule_t rules[8];
    ovpc_config_entry_t entries[12] = {
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_double(OVPC_CONFIG_SAMPLE_HZ, 20.0),
        ovpc_config_entry_uint64(OVPC_CONFIG_MAX_SAMPLES, max_samples),
        ovpc_config_entry_string(OVPC_CONFIG_METRIC_DISABLE, (ovpc_string_t){"*", 1}),
    };
    assert(count <= 8);
    for (int i = 0; i < count; ++i)
    {
        rules[i] = (ovpc_metric_rule_t){
            {names[i], strlen(names[i])}, OVPC_METRIC_RULE_ENABLED | OVPC_METRIC_RULE_HZ, true, 20.0};
        entries[4 + i] = ovpc_config_entry_metric_rule(&rules[i]);
    }
    const ovpc_config_t config = {entries, (size_t)(4 + count)};
    assert(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
}

/* The script is read from now on, from its beginning, `reads` times for the
 * CPU clocks. */
static void script(int reads)
{
    atomic_store(&g_cpu_read, 0);
    atomic_store(&g_gpu_read, 0);
    atomic_store(&g_cpu_reads, reads);
    atomic_store(&g_reading, true);
}

/* Every value the script holds, recorded by the sampler and summarized. */
static void means_weigh_the_length_the_reader_states(void)
{
    static const char* const selected[] = {
        "cpu.frequency_mhz.min", "cpu.frequency_mhz.mean", "cpu.frequency_mhz.max",
        "cpu.frequency_mhz.per_core", "gpu.utilization_ratio", "gpu.clock_sm_mhz",
    };
    initialize(selected, 6, 0);
    /* The GPU is subscribed at initialization where this host has one. */
    const bool gpu = atomic_load(&g_gpu_subscribed);
    if (!gpu) puts("macos_interval_means: no GPU on this host, the CPU clocks only");
    assert(ovpc_start_collection().status == OVPC_API_SUCCESS);
    const uint64_t session = ovpc_session_begin("all of it");
    /* No value is read before the session has begun, however long this
     * thread took to begin it, and the first one some milliseconds after it:
     * its interval lies inside the session. */
    usleep(10000);
    script(CPU_READS);
    /* The CPU clocks are read twenty times a second, the GPU about once. */
    for (int waited = 0; atomic_load(&g_cpu_read) < CPU_READS || (gpu && atomic_load(&g_gpu_read) < GPU_READS);
         ++waited)
    {
        assert(waited < 3000);
        usleep(10000);
    }
    ovpc_session_end(session);
    /* The sampler is joined before the read that closes the open interval,
     * which finds the script at its end. */
    assert(ovpc_stop_collection().status == OVPC_API_SUCCESS);
    atomic_store(&g_reading, false);
    assert(atomic_load(&g_cpu_read) == CPU_READS && (!gpu || atomic_load(&g_gpu_read) == GPU_READS));

    double area[3] = {0}, span = 0.0, core_area[CORES] = {0}, core_span[CORES] = {0};
    long core_count[CORES] = {0};
    for (int k = 0; k < CPU_READS; ++k)
    {
        double low = INFINITY, high = -INFINITY, total = 0.0;
        int active = 0;
        for (int i = 0; i < CORES; ++i)
        {
            const double mhz = CPU[k].core[i];
            if (isnan(mhz)) continue;
            low = fmin(low, mhz);
            high = fmax(high, mhz);
            total += mhz;
            ++active;
            core_area[i] += mhz * CPU[k].seconds;
            core_span[i] += CPU[k].seconds;
            ++core_count[i];
        }
        area[0] += low * CPU[k].seconds;
        area[1] += total / active * CPU[k].seconds;
        area[2] += high * CPU[k].seconds;
        span += CPU[k].seconds;
    }
    double active_area = 0.0, active_span = 0.0, clock_area = 0.0, clock_span = 0.0;
    long clocks = 0;
    for (int k = 0; k < GPU_READS; ++k)
    {
        active_area += GPU[k].active * GPU[k].seconds;
        active_span += GPU[k].seconds;
        if (isnan(GPU[k].mhz)) continue;
        clock_area += GPU[k].mhz * GPU[k].seconds;
        clock_span += GPU[k].seconds;
        ++clocks;
    }
    /* The whole recording and a session that holds all of it. */
    const uint64_t windows[] = {0, session};
    for (int w = 0; w < 2; ++w)
    {
        char* summary = summary_of(windows[w]);
        expect(summary, "cpu.frequency_mhz.min", CPU_READS, area[0], span);
        expect(summary, "cpu.frequency_mhz.mean", CPU_READS, area[1], span);
        expect(summary, "cpu.frequency_mhz.max", CPU_READS, area[2], span);
        /* A core weighs the intervals it has a value for, and no other. */
        expect(summary, "cpu.frequency_mhz.core0", core_count[0], core_area[0], core_span[0]);
        expect(summary, "cpu.frequency_mhz.core1", core_count[1], core_area[1], core_span[1]);
        if (gpu)
        {
            expect(summary, "gpu.0.utilization_ratio", GPU_READS, active_area, active_span);
            expect(summary, "gpu.0.clock_sm_mhz", clocks, clock_area, clock_span);
        }
        free(summary);
    }
    assert(ovpc_shutdown().status == OVPC_API_SUCCESS);
}

/* A series that holds more samples than it may retain is thinned: half of
 * what it retains goes, again and again. The mean of the whole recording is
 * still that of every value, each over its own length, and the samples that
 * are left give another. */
static void thinned_series_keep_the_mean_of_every_value(void)
{
    static const char* const selected[] = {"cpu.frequency_mhz.mean"};
    enum { READS = 300 };
    initialize(selected, 1, 256);
    assert(ovpc_start_collection().status == OVPC_API_SUCCESS);
    script(READS);
    for (int waited = 0; atomic_load(&g_cpu_read) < READS; ++waited)
    {
        assert(waited < 9000);
        usleep(10000);
    }
    assert(ovpc_stop_collection().status == OVPC_API_SUCCESS);
    atomic_store(&g_reading, false);
    double area = 0.0, span = 0.0;
    for (int k = 0; k < READS; ++k)
    {
        const cpu_read* read = &CPU[k % CPU_READS];
        double total = 0.0;
        int active = 0;
        for (int i = 0; i < CORES; ++i)
        {
            if (isnan(read->core[i])) continue;
            total += read->core[i];
            ++active;
        }
        area += total / active * read->seconds;
        span += read->seconds;
    }
    char* summary = summary_of(0);
    long n = 0;
    double mean = 0.0;
    assert(summarized(summary, "cpu.frequency_mhz.mean", &n, &mean));
    if (n >= READS || n < 100 || fabs(mean - area / span) > 1e-6 * (area / span))
    {
        fprintf(stderr, "thinned: n %ld mean %.6f, expected fewer than %d samples and mean %.6f\n", n, mean, READS,
                area / span);
        assert(0);
    }
    free(summary);
    assert(ovpc_shutdown().status == OVPC_API_SUCCESS);
}

/* With the source turned off, the name of an IOReport series is a name like
 * any other: what an application records under it are readings, and their
 * mean is that of the same readings under another name. */
static void readings_under_the_name_of_an_interval_series(void)
{
    static const char* const selected[] = {"cpu.frequency_mhz.mean"};
    static const double values[] = {1000.0, 1000.0, 1000.0, 1000.0, 3000.0};
    assert(setenv("OVPC_CPU_FREQ_SOURCE", "none", 1) == 0);
    initialize(selected, 1, 0);
    assert(ovpc_start_collection().status == OVPC_API_SUCCESS);
    const int32_t named = ovpc_metric("cpu.frequency_mhz.mean", "MHz");
    const int32_t other = ovpc_metric("application.frequency_mhz", "MHz");
    assert(named >= 0 && other >= 0);
    for (int i = 0; i < 5; ++i)
    {
        ovpc_record(named, values[i]);
        ovpc_record(other, values[i]);
        usleep(20000);
    }
    assert(ovpc_stop_collection().status == OVPC_API_SUCCESS);
    char* summary = summary_of(0);
    long n = 0, same = 0;
    double mean = 0.0, expected = 0.0;
    assert(summarized(summary, "cpu.frequency_mhz.mean", &n, &mean));
    assert(summarized(summary, "application.frequency_mhz", &same, &expected));
    /* The two are recorded microseconds apart, twenty milliseconds after the
     * pair before: the last value is far from both means. */
    if (n != 5 || same != 5 || fabs(mean - expected) > 5.0 || mean > 2000.0)
    {
        fprintf(stderr, "readings: n %ld mean %.3f, under another name n %ld mean %.3f\n", n, mean, same, expected);
        assert(0);
    }
    free(summary);
    assert(ovpc_shutdown().status == OVPC_API_SUCCESS);
    assert(unsetenv("OVPC_CPU_FREQ_SOURCE") == 0);
}

int main(void)
{
    means_weigh_the_length_the_reader_states();
    thinned_series_keep_the_mean_of_every_value();
    readings_under_the_name_of_an_interval_series();
    puts("macos_interval_means: ok");
    return 0;
}
#endif
