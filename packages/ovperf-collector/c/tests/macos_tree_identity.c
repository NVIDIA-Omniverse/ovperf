/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Process-tree identity under PID reuse. A real PID race is not reproducible,
 * so the macOS backend is compiled here with libproc and the Mach clock
 * replaced by a scripted process table.
 */
#include <libproc.h>
#include <mach/mach_time.h>

static int fake_rusage(int pid, int flavor, rusage_info_t* out);
static int fake_pidinfo(int pid, int flavor, uint64_t arg, void* buffer, int bytes);
static int fake_children(pid_t parent, void* out, int bytes);
static uint64_t fake_clock(void);
#define proc_pid_rusage fake_rusage
#define proc_pidinfo fake_pidinfo
#define proc_listchildpids fake_children
#define mach_absolute_time fake_clock
/* The IOReport reader the frequency sampler holds, scripted below. */
#define ovpc_ioreport_open_cpu fake_open_cpu
#define ovpc_ioreport_count fake_count
#define ovpc_ioreport_read fake_read
#define ovpc_ioreport_interval fake_interval
#define ovpc_ioreport_reset fake_reset
#define ovpc_ioreport_usable fake_usable
#define ovpc_ioreport_close fake_close
#include "ovpc_proc_macos.c"
#undef ovpc_ioreport_open_cpu
#undef ovpc_ioreport_count
#undef ovpc_ioreport_read
#undef ovpc_ioreport_interval
#undef ovpc_ioreport_reset
#undef ovpc_ioreport_usable
#undef ovpc_ioreport_close
#undef proc_pid_rusage
#undef proc_pidinfo
#undef proc_listchildpids
#undef mach_absolute_time

#include <assert.h>
#include <stdio.h>
#include <sys/wait.h>

/* Darwin's TSan runtime can deadlock itself in a fork from a process with
 * several threads (see categories.c), so the one test that needs such a fork
 * runs in every other build. */
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define OVPC_TEST_NO_THREADED_FORK 1
#endif
#endif

#define MAX_FAKE 8
typedef struct
{
    pid_t pid;
    pid_t parent;
    uint64_t started;
    uint64_t resident;
} fake_process;

static fake_process g_procs[MAX_FAKE];
static int g_count;
static uint64_t g_clock;
/* Once `g_swap_parent`'s children have been listed, the process holding PID
 * `g_swap.pid` is replaced: the race window between enumeration and reads. */
static pid_t g_swap_parent;
static fake_process g_swap;

static fake_process* lookup(pid_t pid)
{
    for (int i = 0; i < g_count; ++i)
        if (g_procs[i].pid == pid) return &g_procs[i];
    return NULL;
}

static int fake_rusage(int pid, int flavor, rusage_info_t* out)
{
    assert(flavor == RUSAGE_INFO_V0);
    const fake_process* process = lookup(pid);
    if (!process) return -1;
    struct rusage_info_v0* usage = (struct rusage_info_v0*)out;
    memset(usage, 0, sizeof *usage);
    usage->ri_proc_start_abstime = process->started;
    usage->ri_resident_size = process->resident;
    return 0;
}

static int fake_pidinfo(int pid, int flavor, uint64_t arg, void* buffer, int bytes)
{
    (void)arg;
    assert(flavor == PROC_PIDTBSDINFO && bytes == (int)sizeof(struct proc_bsdinfo));
    const fake_process* process = lookup(pid);
    if (!process) return 0;
    struct proc_bsdinfo* info = buffer;
    memset(info, 0, sizeof *info);
    info->pbi_pid = (uint32_t)pid;
    info->pbi_ppid = (uint32_t)process->parent;
    return bytes;
}

static int fake_children(pid_t parent, void* out, int bytes)
{
    pid_t* pids = out;
    int n = 0;
    for (int i = 0; i < g_count; ++i)
        if (g_procs[i].parent == parent && (n + 1) * (int)sizeof *pids <= bytes) pids[n++] = g_procs[i].pid;
    if (g_swap_parent && parent == g_swap_parent)
    {
        fake_process* replaced = lookup(g_swap.pid);
        assert(replaced);
        *replaced = g_swap;
        g_swap_parent = 0;
    }
    return n;
}

static uint64_t fake_clock(void)
{
    return g_clock;
}

ovpc_result_t ovpc_read_system_cpu(uint64_t* total, uint64_t* idle)
{
    (void)total;
    (void)idle;
    return (ovpc_result_t){OVPC_API_ERROR_IO};
}

static void scenario(const fake_process* procs, int count, uint64_t clock)
{
    memcpy(g_procs, procs, (size_t)count * sizeof *procs);
    g_count = count;
    g_clock = clock;
    g_swap_parent = 0;
}

/* Members are seeded directly: ovpc_tree_open() would anchor on getpid(). */
static void tree_with(ovpc_tree_sampler* t, const ovpc_tree_member* members, int count)
{
    memset(t, 0, sizeof *t);
    pthread_mutex_init(&t->lock, NULL);
    atomic_init(&t->stale, false);
    t->root = members[0].pid;
    t->count = count;
    memcpy(t->members, members, (size_t)count * sizeof *members);
}

static void read_tree(ovpc_tree_sampler* t, int expected_count, uint64_t expected_rss)
{
    uint64_t rss = 0;
    int count = 0;
    assert(ovpc_tree_read(t, &rss, &count));
    if (count != expected_count || rss != expected_rss)
    {
        fprintf(stderr, "tree: count %d rss %llu, expected %d and %llu\n", count,
                (unsigned long long)rss, expected_count, (unsigned long long)expected_rss);
        assert(0);
    }
    pthread_mutex_destroy(&t->lock);
}

static void test_genuine_child_is_admitted(void)
{
    const fake_process procs[] = {{100, 1, 100, 1000}, {200, 100, 200, 4000}};
    scenario(procs, 2, 250);
    ovpc_tree_sampler t;
    tree_with(&t, (ovpc_tree_member[]){{100, 100}}, 1);
    ovpc_tree_refresh(&t);
    read_tree(&t, 2, 5000);
}

static void test_reused_child_pid_is_not_admitted(void)
{
    /* Child 200 is listed, exits, and an unrelated process takes its PID. The
     * clock is generous, so its parent, not its start time, excludes it. */
    const fake_process procs[] = {{100, 1, 100, 1000}, {200, 100, 200, 4000}};
    scenario(procs, 2, 1000);
    g_swap_parent = 100;
    g_swap = (fake_process){200, 999, 300, 9000};
    ovpc_tree_sampler t;
    tree_with(&t, (ovpc_tree_member[]){{100, 100}}, 1);
    ovpc_tree_refresh(&t);
    read_tree(&t, 1, 1000);
}

static void test_child_newer_than_the_walk_waits_for_the_next_refresh(void)
{
    const fake_process procs[] = {{100, 1, 100, 1000}, {200, 100, 300, 4000}};
    scenario(procs, 2, 250);
    ovpc_tree_sampler t;
    tree_with(&t, (ovpc_tree_member[]){{100, 100}}, 1);
    ovpc_tree_refresh(&t);
    uint64_t rss = 0;
    int count = 0;
    assert(ovpc_tree_read(&t, &rss, &count) && count == 1 && rss == 1000);
    g_clock = 400;
    ovpc_tree_refresh(&t);
    read_tree(&t, 2, 5000);
}

static void test_reused_parent_pid_lends_no_children(void)
{
    /* Member 150 exits after the prune and an unrelated process, with a child
     * of its own, takes its PID. Both started before the walk's cutoff, so
     * only re-verifying the parent keeps the stranger's child out. */
    const fake_process procs[] = {
        {100, 1, 100, 1000}, {150, 100, 150, 2000}, {400, 150, 190, 6000}};
    scenario(procs, 3, 500);
    g_swap_parent = 100;
    g_swap = (fake_process){150, 999, 180, 7000};
    ovpc_tree_sampler t;
    tree_with(&t, (ovpc_tree_member[]){{100, 100}, {150, 150}}, 2);
    ovpc_tree_refresh(&t);
    read_tree(&t, 1, 1000);
}

/* A reader of two cores that reads until the channels change their layout. */
static int g_reader;
static bool g_layout_changed;
/* How many readers were opened: each one is a subscription. */
static int g_opened;
/* While `g_hold[0]` is a pipe, opening a reader tells it has begun and then
 * waits for a byte on `g_release[0]`: a subscription caught halfway. */
static int g_hold[2] = {-1, -1};
static int g_release[2] = {-1, -1};

ovpc_ioreport* fake_open_cpu(void)
{
    ++g_opened;
    char byte = 1;
    if (g_hold[1] >= 0) assert(write(g_hold[1], &byte, 1) == 1 && read(g_release[0], &byte, 1) == 1);
    g_layout_changed = false;
    return (ovpc_ioreport*)&g_reader;
}

int fake_count(const ovpc_ioreport* r)
{
    (void)r;
    return 2;
}

bool fake_usable(const ovpc_ioreport* r)
{
    return r && !g_layout_changed;
}

bool fake_read(ovpc_ioreport* r, int baseline, double* mhz, double* active_ratio)
{
    (void)r, (void)baseline, (void)active_ratio;
    if (g_layout_changed) return false;
    mhz[0] = 2000.0;
    mhz[1] = NAN;
    return true;
}

/* A quarter of a second for the sampler's baseline, nine for a query's. */
double fake_interval(const ovpc_ioreport* r, int baseline)
{
    (void)r;
    return baseline == OVPC_IOREPORT_SAMPLER ? 0.25 : 9.0;
}

void fake_reset(ovpc_ioreport* r, int baseline)
{
    (void)r, (void)baseline;
}

void fake_close(ovpc_ioreport* r)
{
    (void)r;
}

static void test_reader_that_stopped_is_no_source_from_then_on(void)
{
    /* Before a reader is open there is none. */
    ovpc_freq_sampler without = {0};
    assert(strcmp(ovpc_freq_source(NULL), "none") == 0 && strcmp(ovpc_freq_source(&without), "none") == 0);
    /* The hardware record names the source the sampler has: none once a read
     * found the channels in another layout, whatever was read before. */
    ovpc_freq_sampler* f = ovpc_freq_open();
    assert(f && strcmp(ovpc_freq_probe_source(), OVPC_IOREPORT_SOURCE) == 0);
    assert(strcmp(ovpc_freq_source(f), OVPC_IOREPORT_SOURCE) == 0);
    double lo = 0.0, mean = 0.0, hi = 0.0;
    usleep(60000);
    assert(ovpc_freq_read(f, &lo, &mean, &hi, NULL) && lo == 2000.0 && hi == 2000.0);
    /* The interval a value is the mean of is the sampler's, also while the
     * reads serve a query. */
    assert(ovpc_freq_interval(f) == 0.25 && ovpc_freq_interval(NULL) == 0.0);
    ovpc_freq_set_query(f, true);
    assert(ovpc_freq_interval(f) == 0.25);
    ovpc_freq_set_query(f, false);
    usleep(60000);
    g_layout_changed = true;
    assert(!ovpc_freq_read(f, &lo, &mean, &hi, NULL));
    assert(strcmp(ovpc_freq_probe_source(), "none") == 0 && strcmp(ovpc_freq_source(f), "none") == 0);
    ovpc_freq_close(f);
}

/* The probe behind the hardware record runs once per process, so each case
 * that needs a process that has not probed yet runs in a child of its own. */
static void in_a_fresh_process(void (*scenario)(void))
{
    fflush(NULL);
    const pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0)
    {
        scenario();
        _exit(0);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void probe_subscribes_only_where_a_source_is_wanted(void)
{
    /* Turned off, the source is "none" and nothing is subscribed to: not by
     * the probe, not by opening the sampler, however often either is asked. */
    const char* off[] = {"none", "cpufreq", "cpuinfo"};
    for (int i = 0; i < 3; ++i)
    {
        setenv("OVPC_CPU_FREQ_SOURCE", off[i], 1);
        assert(strcmp(ovpc_freq_probe_source(), "none") == 0 && !ovpc_freq_open());
        assert(strcmp(ovpc_freq_probe_source(), "none") == 0 && g_opened == 0);
    }
    /* The first call that wants a source subscribes, once for the process. */
    unsetenv("OVPC_CPU_FREQ_SOURCE");
    assert(strcmp(ovpc_freq_probe_source(), OVPC_IOREPORT_SOURCE) == 0 && g_opened == 1);
    assert(strcmp(ovpc_freq_probe_source(), OVPC_IOREPORT_SOURCE) == 0 && g_opened == 1);
    /* Turned off and on again, the answer follows and nothing more is
     * subscribed to. */
    setenv("OVPC_CPU_FREQ_SOURCE", "none", 1);
    assert(strcmp(ovpc_freq_probe_source(), "none") == 0 && g_opened == 1);
    setenv("OVPC_CPU_FREQ_SOURCE", "ioreport", 1);
    assert(strcmp(ovpc_freq_probe_source(), OVPC_IOREPORT_SOURCE) == 0 && g_opened == 1);
}

static void probe_leaves_it_to_a_sampler_that_has_opened(void)
{
    /* The sampler's own subscription has told what the probe would. */
    ovpc_freq_sampler* f = ovpc_freq_open();
    assert(f && g_opened == 1);
    assert(strcmp(ovpc_freq_probe_source(), OVPC_IOREPORT_SOURCE) == 0 && g_opened == 1);
    ovpc_freq_close(f);
}

#ifndef OVPC_TEST_NO_THREADED_FORK
static void* probe_on_a_thread(void* unused)
{
    (void)unused;
    assert(strcmp(ovpc_freq_probe_source(), OVPC_IOREPORT_SOURCE) == 0);
    return NULL;
}

static void probe_caught_by_a_fork_starts_over_in_the_child(void)
{
    /* Another thread is inside the probe's subscription when this one forks.
     * That thread does not exist in the child, which would wait for it
     * forever; the fork handler starts the probe over instead. */
    assert(pipe(g_hold) == 0 && pipe(g_release) == 0);
    pthread_t thread;
    assert(pthread_create(&thread, NULL, probe_on_a_thread, NULL) == 0);
    char byte = 0;
    assert(read(g_hold[0], &byte, 1) == 1 && g_opened == 1);
    const pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0)
    {
        alarm(5);
        g_hold[1] = -1;
        ovpc_proc_fork_child();
        _exit(strcmp(ovpc_freq_probe_source(), OVPC_IOREPORT_SOURCE) == 0 && g_opened == 2 ? 0 : 1);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    /* The parent's probe finishes as if nothing had happened. */
    assert(write(g_release[1], &byte, 1) == 1 && pthread_join(thread, NULL) == 0 && g_opened == 1);
}
#endif

int main(void)
{
    /* An exported OVPC_CPU_FREQ_SOURCE=none would turn the reader off. */
    unsetenv("OVPC_CPU_FREQ_SOURCE");
    in_a_fresh_process(probe_subscribes_only_where_a_source_is_wanted);
    in_a_fresh_process(probe_leaves_it_to_a_sampler_that_has_opened);
#ifndef OVPC_TEST_NO_THREADED_FORK
    in_a_fresh_process(probe_caught_by_a_fork_starts_over_in_the_child);
#endif
    test_reader_that_stopped_is_no_source_from_then_on();
    test_genuine_child_is_admitted();
    test_reused_child_pid_is_not_admitted();
    test_child_newer_than_the_walk_waits_for_the_next_refresh();
    test_reused_parent_pid_lends_no_children();
    puts("macos_tree_identity: ok");
    return 0;
}
