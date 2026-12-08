/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include "ovpc_internal.h"

#include <assert.h>
#include <mach/mach_time.h>
#include <malloc/malloc.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <unistd.h>

static double monotonic_now(void)
{
    struct timespec now;
    assert(clock_gettime(CLOCK_MONOTONIC, &now) == 0);
    return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

static double cpu_seconds(const ovpc_proc_sample* sample)
{
    assert(sample->has_cpu_seconds);
    return sample->cpu_user_seconds + sample->cpu_system_seconds;
}

static double own_cpu_seconds(void)
{
    struct rusage usage;
    assert(getrusage(RUSAGE_SELF, &usage) == 0);
    return (double)usage.ru_utime.tv_sec + (double)usage.ru_utime.tv_usec * 1e-6 +
           (double)usage.ru_stime.tv_sec + (double)usage.ru_stime.tv_usec * 1e-6;
}

/* Spin until this process has consumed `seconds` of CPU, however long an
 * oversubscribed machine takes to schedule it. */
static void exercise_cpu(double seconds)
{
    const double start = own_cpu_seconds();
    volatile unsigned value = 0;
    do
    {
        for (unsigned i = 0; i < 10000; ++i) value += i;
    } while (own_cpu_seconds() - start < seconds);
    (void)value;
}

static void test_process_sources(void)
{
    ovpc_proc_sampler* proc = ovpc_proc_open();
    assert(proc);
    ovpc_proc_sample first, query, recorded, later;
    ovpc_proc_read_selected_query(proc, 1.0, OVPC_SOURCE_PROC, true, true, false, &first);
    assert(first.has_rss && first.rss_bytes > 0);
    assert(!first.has_cpu && first.has_system_cpu == false && !first.has_cgroup_cpu);
    assert(first.cpu_cgroup_ratio == -1.0);
    /* Waited-for children have the Linux meaning here, unlike Windows. */
    assert(first.has_cpu_children);
    assert(first.cpu_children_user_seconds >= 0.0 && first.cpu_children_system_seconds >= 0.0);
    /* Storage bytes are measured; there is no logical transfer counter. */
    assert(first.has_io && first.io_valid[0] && first.io_valid[1]);
    assert(!first.io_valid[2] && !first.io_valid[3]);
    exercise_cpu(0.08);
    ovpc_proc_read_selected_query(proc, 2.0, OVPC_SOURCE_PROC, true, true, true, &query);
    assert(!query.has_cpu && !query.has_system_cpu);
    ovpc_proc_read_selected_query(proc, 3.0, OVPC_SOURCE_PROC, true, true, false, &recorded);
    const double cores = ovpc_effective_cores();
    assert(cores == (double)sysconf(_SC_NPROCESSORS_ONLN));
    assert(recorded.has_cpu && recorded.has_system_cpu);
    const double expected = (cpu_seconds(&recorded) - cpu_seconds(&first)) / (2.0 * cores);
    assert(fabs(recorded.cpu_process_ratio - expected) < 1e-12);
    assert(recorded.cpu_system_ratio >= 0.0 && recorded.cpu_system_ratio <= 1.0);
    ovpc_proc_read_selected_query(proc, 4.0, OVPC_SOURCE_PROC_STAT, true, false, true, &later);
    assert(fabs(later.cpu_process_ratio - (cpu_seconds(&later) - cpu_seconds(&query)) / (2.0 * cores)) < 1e-12);
    assert(cpu_seconds(&later) > cpu_seconds(&first));
    ovpc_proc_reset_rates(proc);
    ovpc_proc_read_selected_query(proc, 5.0, OVPC_SOURCE_PROC_STAT, true, false, false, &later);
    assert(!later.has_cpu);
    ovpc_proc_read_selected_query(proc, 6.0, OVPC_SOURCE_PROC_STAT, true, false, true, &later);
    assert(later.has_cpu);

    /* Storage reads count bytes that reached the device, so only check that
     * the cumulative counters never move backwards. */
    ovpc_proc_sample io;
    ovpc_proc_read_selected_query(proc, 7.0, OVPC_SOURCE_IO, false, false, false, &io);
    assert(io.has_io && io.io[0] >= first.io[0] && io.io[1] >= first.io[1]);

    uint64_t detail[4];
    bool present[4];
    assert(ovpc_proc_status_read(proc, detail, present, true) >= 1);
    assert(!present[0] && !present[1] && !present[2]);
    assert(present[3] && detail[3] >= first.rss_bytes);
    assert(ovpc_proc_status_read(proc, detail, present, false) == -1 && present[3]);
    assert(ovpc_proc_thread_count(proc) >= 1);
    ovpc_proc_close(proc);

    ovpc_proc_sample none;
    ovpc_proc_sampler* io_only = ovpc_proc_open_selected(OVPC_SOURCE_IO);
    ovpc_proc_read_selected_query(io_only, 1.0, OVPC_SOURCE_PROC, true, true, false, &none);
    assert(none.has_io && !none.has_rss && !none.has_cpu_seconds);
    assert(ovpc_proc_thread_count(io_only) == -1);
    ovpc_proc_close(io_only);
    assert(ovpc_proc_open_selected(OVPC_SOURCE_MEMINFO) == NULL);
}

static void test_monotonic_clock(void)
{
    /* The collector's monotonic clock is mach_absolute_time, the clock
     * Python's time.monotonic() reads on macOS, not Darwin's sleep-inclusive
     * CLOCK_MONOTONIC (which libc++'s steady_clock follows). */
    mach_timebase_info_data_t timebase;
    assert(mach_timebase_info(&timebase) == KERN_SUCCESS && timebase.denom);
    const double before = (double)mach_absolute_time() * timebase.numer / timebase.denom * 1e-9;
    const double sampled = monotonic_now();
    const double after = (double)mach_absolute_time() * timebase.numer / timebase.denom * 1e-9;
    assert(before - 1e-6 <= sampled && sampled <= after + 1e-6);
}

static void test_start_time(void)
{
    double realtime, monotonic;
    assert(ovpc_proc_start_time(&realtime, &monotonic));
    struct timespec wall;
    assert(clock_gettime(CLOCK_REALTIME, &wall) == 0);
    const double now = (double)wall.tv_sec + (double)wall.tv_nsec * 1e-9;
    const double mono = monotonic_now();
    /* This process started moments ago, in both clock domains. The two
     * kernel creation records are independent, so their ages must agree. */
    assert(realtime <= now && now - realtime < 60.0);
    assert(monotonic <= mono && mono - monotonic < 60.0);
    assert(fabs((now - realtime) - (mono - monotonic)) < 0.05);
}

static void test_system_edges(void)
{
    uint64_t total, idle, next_total, next_idle;
    assert(ovpc_read_system_cpu(&total, &idle).status == OVPC_API_SUCCESS);
    assert(idle <= total && total > 0);
    exercise_cpu(0.05);
    assert(ovpc_read_system_cpu(&next_total, &next_idle).status == OVPC_API_SUCCESS);
    assert(next_total >= total && next_idle >= idle);
    assert(next_total - total >= next_idle - idle);
    assert(ovpc_read_system_cpu(NULL, NULL).status == OVPC_API_ERROR_INVALID_ARGUMENT);
    assert(ovpc_read_system_cpu(&total, NULL).status == OVPC_API_ERROR_INVALID_ARGUMENT);
}

static void test_cpu_seconds_edges(void)
{
    double user, system, children_user = NAN, children_system = NAN;
    assert(ovpc_read_cpu_seconds(&user, &system, &children_user, &children_system).status == OVPC_API_SUCCESS);
    assert(user >= 0.0 && system >= 0.0);
    assert(isfinite(children_user) && isfinite(children_system));
    exercise_cpu(0.05);
    double next_user, next_system;
    assert(ovpc_read_cpu_seconds(&next_user, &next_system, NULL, NULL).status == OVPC_API_SUCCESS);
    assert(next_user + next_system > user + system);
    assert(ovpc_read_cpu_seconds(NULL, NULL, NULL, NULL).status == OVPC_API_SUCCESS);

    /* A reaped child's CPU appears in the children outputs only. The child
     * starts with zero CPU of its own and spins until it has used 0.15 s. */
    const pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0)
    {
        exercise_cpu(0.15);
        _exit(0);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    double after_user, after_system;
    assert(ovpc_read_cpu_seconds(NULL, NULL, &after_user, &after_system).status == OVPC_API_SUCCESS);
    assert(after_user + after_system >= children_user + children_system + 0.1);
}

static void test_tree_lifetime(void)
{
    ovpc_tree_sampler* tree = ovpc_tree_open();
    assert(tree);
    uint64_t before, with_child, after;
    int count;
    assert(ovpc_tree_read(tree, &before, &count) && count == 1);

    int ready[2], stop[2];
    assert(pipe(ready) == 0 && pipe(stop) == 0);
    const size_t size = 64u * 1024u * 1024u;
    const pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0)
    {
        close(ready[0]);
        close(stop[1]);
        unsigned char* memory = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (memory == MAP_FAILED) _exit(2);
        for (size_t i = 0; i < size; i += 4096) memory[i] = 1;
        char byte = 1;
        if (write(ready[1], &byte, 1) != 1) _exit(3);
        if (read(stop[0], &byte, 1) < 0) _exit(4);
        _exit(0);
    }
    close(ready[1]);
    close(stop[0]);
    char byte = 0;
    assert(read(ready[0], &byte, 1) == 1);
    ovpc_tree_refresh(tree);
    const bool child_read = ovpc_tree_read(tree, &with_child, &count);
    /* Always release the worker before reporting a failed parent assertion. */
    close(stop[1]);
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    close(ready[0]);
    assert(child_read && count == 2);
    assert(with_child >= before + size / 2);
    /* The exited child is no longer counted, and the tree heals itself. */
    assert(ovpc_tree_read(tree, &after, &count) && count == 1);
    assert(ovpc_tree_read(tree, &after, &count) && count == 1);
    ovpc_tree_close(tree);
}

static void test_host_records(void)
{
    ovpc_osinfo os;
    ovpc_osinfo_read(&os);
    assert(strcmp(os.id, "macos") == 0);
    assert(os.version_id[0] && strncmp(os.pretty, "macOS ", 6) == 0);
    assert(strncmp(os.kernel, "Darwin ", 7) == 0);
    assert(os.arch[0] && os.hostname[0]);
    assert(strlen(os.boot_id) == 36);
    assert(os.uptime_s > 0.0);

    ovpc_meminfo mem;
    ovpc_meminfo_read(&mem);
    uint64_t memsize = 0;
    size_t size = sizeof memsize;
    assert(sysctlbyname("hw.memsize", &memsize, &size, NULL, 0) == 0);
    assert(mem.total == memsize);
    assert(mem.has_available && mem.available > 0 && mem.available <= mem.total);
    assert(mem.free <= mem.available);
    assert(mem.hugepages_total == 0);

    ovpc_cgroup cg;
    ovpc_cgroup_read(&cg);
    assert(!cg.in_container && cg.version == 0 && !cg.v2);
    assert(cg.cpu_quota_cores == -1.0 && cg.memory_max == -1 && cg.cpuset_cores == -1);

    /* IOReport where the power manager publishes cluster states this library
     * maps (macos_ioreport tests it); none on a VM. The hardware record's
     * probe agrees either way, and an absent sampler is accepted by every
     * call. */
    ovpc_freq_sampler* freq = ovpc_freq_open();
    assert(strcmp(ovpc_freq_source(freq), ovpc_freq_probe_source()) == 0);
    assert(strcmp(ovpc_freq_source(freq), freq ? "ioreport" : "none") == 0);
    assert((ovpc_freq_count(freq) > 0) == (freq != NULL));
    ovpc_freq_close(freq);
    double lo, mean, hi;
    assert(!ovpc_freq_read(NULL, &lo, &mean, &hi, NULL));
    ovpc_freq_reset(NULL);
    ovpc_freq_set_query(NULL, true);
    assert(!ovpc_freq_held(NULL, true) && !ovpc_freq_held(NULL, false));
    assert(ovpc_freq_count(NULL) == 0 && strcmp(ovpc_freq_source(NULL), "none") == 0);
}

static void test_gpu(void)
{
    ovpc_gpu_device devices[OVPC_MAX_GPUS];
    char error[256] = "";
    const int n = ovpc_macos_gpu_discover(devices, OVPC_MAX_GPUS, error, sizeof error);
    /* A virtual machine may publish no accelerator statistics at all. */
    assert(n >= 0 && n <= OVPC_MAX_GPUS);
    for (int i = 0; i < n; ++i)
    {
        ovpc_gpu_device* device = &devices[i];
        assert(device->name[0] && device->handle && device->index == (unsigned int)i);
        /* Utilization is named where the GPU has a performance-state table;
         * a VM's paravirtual GPU has none. */
        assert(device->util_source ==
               (ovpc_ioreport_available(OVPC_IOREPORT_GPU) ? OVPC_GPU_UTIL_IOREPORT : OVPC_GPU_UTIL_NONE));
        assert(!device->uuid[0] && !device->pci_id[0] && device->total_memory == 0);
        /* In-use memory is a level: it reads at any time, back to back. */
        uint64_t in_use = 0;
        uint64_t again = 0;
        const bool has_memory = ovpc_macos_gpu_memory(device, &in_use);
        assert(ovpc_macos_gpu_memory(device, &again) == has_memory);
        if (has_memory) assert(in_use > 0 && again > 0);
        /* The first power read subscribes and sets both baselines. */
        ovpc_macos_gpu_power power;
        assert(ovpc_macos_gpu_power_held(device, false) && ovpc_macos_gpu_power_held(device, true));
        assert(!ovpc_macos_gpu_power_read(device, OVPC_GPU_READ_SAMPLER, &power));
        assert(!power.has_active_ratio && !power.has_mhz);
        if (device->power)
        {
            /* The sampler reads about once a second and keeps its value
             * meanwhile. A query closes an interval once it is long enough to
             * say something, measured from the previous query, without
             * moving the sampler's interval. */
            assert(ovpc_macos_gpu_power_held(device, false));
            assert(!ovpc_macos_gpu_power_read(device, OVPC_GPU_READ_SAMPLER, &power));
            usleep(150000);
            assert(!ovpc_macos_gpu_power_held(device, true));
            assert(ovpc_macos_gpu_power_read(device, OVPC_GPU_READ_QUERY, &power) && power.has_active_ratio);
            assert(power.active_ratio >= 0.0 && power.active_ratio <= 1.0);
            /* The interval the values are means of: since the subscription. */
            assert(power.seconds >= 0.15 && power.seconds < 30.0);
            assert(power.has_mhz == (power.active_ratio > 0.0));
            if (power.has_mhz) assert(power.mhz >= 50.0 && power.mhz <= 10000.0);
            assert(!ovpc_macos_gpu_power_read(device, OVPC_GPU_READ_QUERY, &power));
            assert(!ovpc_macos_gpu_power_read(device, OVPC_GPU_READ_SAMPLER, &power));
            /* A final read closes the sampler's open interval without waiting
             * for the second to pass. */
            assert(ovpc_macos_gpu_power_read(device, OVPC_GPU_READ_FINAL, &power) && power.has_active_ratio);
            assert(power.seconds >= 0.15 && power.seconds < 30.0);
            /* After a reset no interval is open: a final read has nothing to
             * close, and the next scheduled read opens one. */
            ovpc_macos_gpu_power_reset(device);
            assert(!ovpc_macos_gpu_power_read(device, OVPC_GPU_READ_FINAL, &power));
            assert(!ovpc_macos_gpu_power_read(device, OVPC_GPU_READ_SAMPLER, &power));
            assert(ovpc_macos_gpu_power_held(device, false));
        }
        else
        {
            assert(device->util_source == OVPC_GPU_UTIL_NONE);
            assert(!ovpc_macos_gpu_power_held(device, false) && !ovpc_macos_gpu_power_held(device, true));
            assert(!ovpc_macos_gpu_power_read(device, OVPC_GPU_READ_QUERY, &power));
        }
        ovpc_macos_gpu_release(device);
        assert(!device->handle);
    }
    /* This test never touches the GPU, so its own graphics memory is ~0. */
    uint64_t bytes = UINT64_MAX;
    if (ovpc_macos_gpu_process_memory(&bytes)) assert(bytes < (64u << 20));
}

static void test_monotonic_wait(void)
{
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t wake;
    pthread_condattr_t attr;
    assert(pthread_condattr_init(&attr) == 0);
    assert(pthread_condattr_setclock(&attr, CLOCK_MONOTONIC) == 0);
    assert(pthread_condattr_setclock(&attr, CLOCK_REALTIME) == EINVAL);
    assert(pthread_cond_init(&wake, &attr) == 0);
    assert(pthread_condattr_destroy(&attr) == 0);
    struct timespec deadline;
    assert(clock_gettime(CLOCK_MONOTONIC, &deadline) == 0);
    assert(pthread_mutex_lock(&lock) == 0);
    /* A passed deadline times out without waiting. */
    assert(pthread_cond_timedwait(&wake, &lock, &deadline) == ETIMEDOUT);
    /* A future one is honoured in the monotonic domain, not wall clock. */
    const double start = monotonic_now();
    deadline.tv_nsec += 50000000L;
    if (deadline.tv_nsec >= 1000000000L)
    {
        deadline.tv_nsec -= 1000000000L;
        ++deadline.tv_sec;
    }
    int result;
    while ((result = pthread_cond_timedwait(&wake, &lock, &deadline)) == 0) {}
    const double waited = monotonic_now() - start;
    assert(result == ETIMEDOUT);
    assert(waited >= 0.045 && waited < 2.0);
    assert(pthread_mutex_unlock(&lock) == 0);
    assert(pthread_cond_destroy(&wake) == 0);
}

/* Only Linux can observe another process; macOS observes the caller and
 * refuses any other target, as Windows does. */
static void test_target_process(void)
{
    const int64_t self = (int64_t)getpid();
    assert(ovpc_proc_subject() == (int)self);
    assert(ovpc_proc_set_target(0));
    assert(!ovpc_proc_set_target(self) && !ovpc_proc_set_target(1));
    assert(ovpc_proc_observes(0) && ovpc_proc_observes(self) && !ovpc_proc_observes(1));
}

/* A series of interval means weighs each value by its own interval, so its
 * mean is the time average whatever the spacing of the reads. The same values
 * as readings at instants take the trapezoid between them. */
static void test_interval_series(void)
{
    ovpc_registry registry;
    ovpc_registry_init(&registry, 1);
    const int32_t means = ovpc_registry_slot(&registry, "test.interval", "MHz");
    const int32_t points = ovpc_registry_slot(&registry, "test.point", "MHz");
    assert(means >= 0 && points >= 0);
    ovpc_registry_interval(&registry, means);
    const ovpc_series* mean = registry.slots[means & OVPC_SLOT_MASK];
    const ovpc_series* point = registry.slots[points & OVPC_SLOT_MASK];
    assert(mean->interval && !point->interval);
    /* 3000 for 0.1 s, 1000 for a second, 2000 for half a second. A series
     * that is not marked takes the same calls as readings. */
    const double at[] = {10.1, 11.1, 11.6};
    const double value[] = {3000.0, 1000.0, 2000.0};
    const double seconds[] = {0.1, 1.0, 0.5};
    for (int i = 0; i < 3; ++i)
    {
        ovpc_registry_record_mean(&registry, means, value[i], at[i], seconds[i]);
        ovpc_registry_record_mean(&registry, points, value[i], at[i], seconds[i]);
    }
    assert(fabs(mean->mean_span - 1.6) < 1e-9);
    assert(fabs(mean->mean_area / mean->mean_span - 2300.0 / 1.6) < 1e-6);
    assert(point->mean_span == 0.0 && fabs(point->span - 1.5) < 1e-9);
    assert(fabs(point->area / point->span - 2750.0 / 1.5) < 1e-6);
    /* A reading, and a mean of no time, of a time that is no number or of
     * a negative one, is kept and weighs nothing. */
    ovpc_registry_record(&registry, means, 9000.0, 11.7);
    ovpc_registry_record_mean(&registry, means, 9000.0, 11.8, 0.0);
    ovpc_registry_record_mean(&registry, means, 9000.0, 11.9, NAN);
    ovpc_registry_record_mean(&registry, means, 9000.0, 12.0, INFINITY);
    ovpc_registry_record_mean(&registry, means, 9000.0, 12.1, -1.0);
    assert(mean->n == 8 && mean->max == 9000.0);
    assert(fabs(mean->mean_span - 1.6) < 1e-9 && fabs(mean->mean_area - 2300.0) < 1e-6);
    for (size_t i = 3; i < mean->n; ++i) assert(mean->d[i] == 0.0);

    double area = 0.0;
    double span = 0.0;
    ovpc_series_interval_area(mean, -INFINITY, INFINITY, &area, &span);
    assert(fabs(span - 1.6) < 1e-9 && fabs(area - 2300.0) < 1e-6);
    /* A window holds the part of each interval inside it: half a second of
     * the 1000 and all of the 2000. */
    ovpc_series_interval_area(mean, 10.6, 11.6, &area, &span);
    assert(fabs(span - 1.0) < 1e-9 && fabs(area - 1500.0) < 1e-6);
    /* A value read after the window ends is not in it. */
    ovpc_series_interval_area(mean, 10.0, 11.0, &area, &span);
    assert(fabs(span - 0.1) < 1e-9 && fabs(area - 300.0) < 1e-6);
    ovpc_series_interval_area(mean, 12.5, 13.0, &area, &span);
    assert(span == 0.0 && area == 0.0);

    /* A read that had no value for a series lies between two of its values:
     * 1000 for the first second, nothing for the next, 3000 for the third.
     * Each weighs its own second, not the time since the value before it. */
    const int32_t gaps = ovpc_registry_slot(&registry, "test.gap", "MHz");
    ovpc_registry_interval(&registry, gaps);
    const ovpc_series* gap = registry.slots[gaps & OVPC_SLOT_MASK];
    ovpc_registry_record_mean(&registry, gaps, 1000.0, 1.0, 1.0);
    ovpc_registry_record_mean(&registry, gaps, NAN, 2.0, 1.0);
    ovpc_registry_record_mean(&registry, gaps, 3000.0, 3.0, 1.0);
    assert(gap->n == 2 && fabs(gap->mean_span - 2.0) < 1e-9);
    assert(fabs(gap->mean_area / gap->mean_span - 2000.0) < 1e-6);
    ovpc_series_interval_area(gap, -INFINITY, INFINITY, &area, &span);
    assert(fabs(span - 2.0) < 1e-9 && fabs(area / span - 2000.0) < 1e-6);
    /* The window that ends in the gap holds the first value alone, and the
     * one that begins in it the second, over its own second. */
    ovpc_series_interval_area(gap, 0.0, 1.5, &area, &span);
    assert(fabs(span - 1.0) < 1e-9 && fabs(area - 1000.0) < 1e-6);
    ovpc_series_interval_area(gap, 1.5, 3.0, &area, &span);
    assert(fabs(span - 1.0) < 1e-9 && fabs(area - 3000.0) < 1e-6);

    /* A marked series that only takes readings is a series of readings: no
     * interval holds any of it, and what adds up is what adds up for a
     * series that is not marked. */
    const int32_t readings = ovpc_registry_slot(&registry, "test.readings", "MHz");
    ovpc_registry_interval(&registry, readings);
    const ovpc_series* reading = registry.slots[readings & OVPC_SLOT_MASK];
    for (int i = 0; i < 3; ++i) ovpc_registry_record(&registry, readings, value[i], at[i]);
    ovpc_series_interval_area(reading, -INFINITY, INFINITY, &area, &span);
    assert(span == 0.0 && area == 0.0 && reading->mean_span == 0.0);
    assert(reading->span == point->span && reading->area == point->area);
    double untouched = -1.0;
    assert(!ovpc_series_interval_mean(reading, -INFINITY, INFINITY, &untouched) && untouched == -1.0);
    assert(!ovpc_series_interval_mean(point, -INFINITY, INFINITY, &untouched) && untouched == -1.0);
    /* The mean of the series of means, whole and over a window. */
    double whole = 0.0;
    double part = 0.0;
    assert(ovpc_series_interval_mean(mean, -INFINITY, INFINITY, &whole) && fabs(whole - 2300.0 / 1.6) < 1e-6);
    assert(ovpc_series_interval_mean(mean, 10.6, 11.6, &part) && fabs(part - 1500.0) < 1e-6);
    assert(!ovpc_series_interval_mean(mean, 12.5, 13.0, &untouched) && untouched == -1.0);

    /* A series marked after it holds samples has no interval for them. */
    ovpc_registry_record(&registry, points, 500.0, 12.0);
    ovpc_registry_interval(&registry, points);
    assert(point->interval && point->d);
    for (size_t i = 0; i < point->n; ++i) assert(point->d[i] == 0.0);
    ovpc_registry_record_mean(&registry, points, 700.0, 13.0, 0.25);
    assert(point->d[point->n - 1] == 0.25 && point->mean_span == 0.25 && point->mean_area == 175.0);
    ovpc_registry_free(&registry);

    /* The lengths grow with the samples, past the first allocation. */
    ovpc_registry_init(&registry, 3);
    const int32_t long_run = ovpc_registry_slot(&registry, "test.grown", "MHz");
    ovpc_registry_interval(&registry, long_run);
    const ovpc_series* grown = registry.slots[long_run & OVPC_SLOT_MASK];
    for (int i = 0; i < 1500; ++i)
        ovpc_registry_record_mean(&registry, long_run, (double)i, (double)(i + 1), 0.001 * (i % 9 + 1));
    assert(grown->n == 1500 && grown->cap >= 1500 && grown->stride < 2);
    assert(malloc_size(grown->d) >= grown->cap * sizeof *grown->d);
    for (size_t i = 0; i < grown->n; ++i) assert(fabs(grown->d[i] - 0.001 * (double)(i % 9 + 1)) < 1e-12);
    ovpc_registry_free(&registry);

    /* Thinned to its budget, a series keeps each retained value with the
     * length of its own interval, and the accumulators stay exact. */
    ovpc_registry_init(&registry, 2);
    registry.max_samples = 256;
    const int32_t many = ovpc_registry_slot(&registry, "test.thinned", "MHz");
    ovpc_registry_interval(&registry, many);
    const ovpc_series* thinned = registry.slots[many & OVPC_SLOT_MASK];
    double total = 0.0;
    double weighted = 0.0;
    for (int i = 0; i < 2000; ++i)
    {
        const double length = 0.05 + 0.001 * (i % 7);
        ovpc_registry_record_mean(&registry, many, 1000.0 + i, (double)(i + 1), length);
        total += length;
        weighted += (1000.0 + i) * length;
    }
    assert(thinned->stride > 1 && thinned->n <= 256 && thinned->seen == 2000);
    assert(fabs(thinned->mean_span - total) < 1e-9 && fabs(thinned->mean_area - weighted) < 1e-6);
    /* The whole recording is the sums of every value; what was retained is a
     * part of them and has another mean, which a window is taken from. */
    double exact = 0.0;
    double retained = 0.0;
    double kept_area = 0.0;
    double kept_span = 0.0;
    assert(ovpc_series_interval_mean(thinned, -INFINITY, INFINITY, &exact));
    assert(fabs(exact - weighted / total) < 1e-9);
    ovpc_series_interval_area(thinned, -INFINITY, INFINITY, &kept_area, &kept_span);
    assert(fabs(kept_area / kept_span - exact) > 1e-3);
    assert(ovpc_series_interval_mean(thinned, 0.0, 1e9, &retained) && fabs(retained - kept_area / kept_span) < 1e-9);
    for (size_t i = 0; i < thinned->n; ++i)
    {
        const int index = (int)thinned->t[i] - 1;
        assert(thinned->v[i] == 1000.0 + index);
        assert(fabs(thinned->d[i] - (0.05 + 0.001 * (index % 7))) < 1e-12);
    }
    /* A recording that starts again starts the sums over with its first
     * value: the fields below are what a start resets. */
    ovpc_series* again = registry.slots[many & OVPC_SLOT_MASK];
    again->n = 0;
    again->seen = 0;
    again->stride = 1;
    ovpc_registry_record_mean(&registry, many, 500.0, 1.0, 0.5);
    ovpc_registry_record_mean(&registry, many, 700.0, 2.0, 1.5);
    assert(again->mean_span == 2.0 && again->mean_area == 1300.0);
    /* And a reading that begins a recording leaves none of the one before. */
    again->n = 0;
    again->seen = 0;
    ovpc_registry_record(&registry, many, 900.0, 1.0);
    assert(again->mean_span == 0.0 && again->mean_area == 0.0);
    ovpc_registry_free(&registry);
}

int main(void)
{
    test_target_process();
    test_process_sources();
    test_monotonic_clock();
    test_start_time();
    test_system_edges();
    test_cpu_seconds_edges();
    test_tree_lifetime();
    test_host_records();
    test_gpu();
    test_monotonic_wait();
    test_interval_series();
    puts("macos_host: ok");
    return 0;
}
