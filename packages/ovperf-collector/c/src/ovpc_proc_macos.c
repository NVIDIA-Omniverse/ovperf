/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Native macOS host sources: Mach task info, libproc, getrusage and sysctl;
 * CPU frequency comes from IOReport (ovpc_ioreport_macos.c). Linux cgroup
 * accounting, procfs-only memory splits and logical I/O transfer counters
 * have no macOS source and stay absent.
 */
/* Everything below is macOS only. Elsewhere the file compiles to nothing, so a
 * build that takes every source in this directory still links. */
#ifdef __APPLE__
#ifndef __arm64__
/* Kernel times are converted with this process's Mach timebase, which a
 * translated x86_64 process does not share with the kernel, and nothing here
 * has run on an Intel Mac. */
#error "The macOS collector supports Apple silicon (arm64) only"
#endif
#include "ovpc_internal.h"

#include <libproc.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/proc_info.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <sys/utsname.h>
#include <unistd.h>

static double timeval_seconds(struct timeval value)
{
    return (double)value.tv_sec + (double)value.tv_usec * 1e-6;
}

static double timespec_seconds(struct timespec value)
{
    return (double)value.tv_sec + (double)value.tv_nsec * 1e-9;
}

/* Empty on failure, including a value longer than the buffer. */
static bool sysctl_text(const char* name, char* out, size_t cap)
{
    size_t size = cap;
    if (sysctlbyname(name, out, &size, NULL, 0) != 0 || size == 0)
    {
        out[0] = '\0';
        return false;
    }
    out[cap - 1] = '\0';
    return out[0] != '\0';
}

double ovpc_effective_cores(void)
{
    /* macOS has no CPU affinity mask or quota that confines a process:
     * affinity tags are scheduling hints, and Apple silicon ignores them.
     * Every online processor is the allowance; background QoS can still keep
     * work on the efficiency cores. 0 means unknown. */
    const long online = sysconf(_SC_NPROCESSORS_ONLN);
    return online > 0 ? (double)online : 0.0;
}

bool ovpc_proc_set_target(int64_t pid)
{
    /* Observing another process is Linux-only. */
    return pid == 0;
}

int ovpc_proc_subject(void)
{
    return (int)getpid();
}

bool ovpc_proc_observes(int64_t pid)
{
    return pid == 0 || pid == (int64_t)getpid();
}

static void probe_fork_child(void);

void ovpc_proc_fork_child(void)
{
    ovpc_ioreport_fork_child();
    probe_fork_child();
}

void ovpc_cgroup_read(ovpc_cgroup* out)
{
    memset(out, 0, sizeof *out);
    out->cpu_quota_cores = -1.0;
    out->memory_max = out->memory_high = out->memory_current = out->memory_peak = -1;
    out->cpuset_cores = -1;
}

void ovpc_osinfo_read(ovpc_osinfo* out)
{
    memset(out, 0, sizeof *out);
    snprintf(out->id, sizeof out->id, "macos");
    char version[64];
    char build[64];
    const bool has_version = sysctl_text("kern.osproductversion", version, sizeof version);
    const bool has_build = sysctl_text("kern.osversion", build, sizeof build);
    if (has_version)
    {
        snprintf(out->version_id, sizeof out->version_id, "%s", version);
        if (has_build)
            snprintf(out->pretty, sizeof out->pretty, "macOS %s (%s)", version, build);
        else
            snprintf(out->pretty, sizeof out->pretty, "macOS %s", version);
    }
    struct utsname u;
    if (uname(&u) == 0)
    {
        snprintf(out->kernel, sizeof out->kernel, "%s %s", u.sysname, u.release);
        snprintf(out->arch, sizeof out->arch, "%s", u.machine);
        snprintf(out->hostname, sizeof out->hostname, "%s", u.nodename);
    }
    /* A fresh UUID per boot, like Linux /proc/sys/kernel/random/boot_id. */
    sysctl_text("kern.bootsessionuuid", out->boot_id, sizeof out->boot_id);
    struct timeval boot;
    size_t size = sizeof boot;
    struct timespec now;
    if (sysctlbyname("kern.boottime", &boot, &size, NULL, 0) == 0 && size == sizeof boot &&
        clock_gettime(CLOCK_REALTIME, &now) == 0)
    {
        const double uptime = timespec_seconds(now) - timeval_seconds(boot);
        if (uptime > 0.0) out->uptime_s = uptime;
    }
}

void ovpc_meminfo_read(ovpc_meminfo* out)
{
    memset(out, 0, sizeof *out);
    uint64_t total = 0;
    size_t size = sizeof total;
    if (sysctlbyname("hw.memsize", &total, &size, NULL, 0) != 0 || size != sizeof total || total == 0)
        return;
    out->total = total;
    mach_port_t host = mach_host_self();
    vm_size_t page = 0;
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const bool has_vm = host_page_size(host, &page) == KERN_SUCCESS && page > 0 &&
        host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count) == KERN_SUCCESS;
    mach_port_deallocate(mach_task_self(), host);
    if (has_vm)
    {
        /* There is no MemAvailable. Free (which includes speculative pages)
         * plus inactive pages is the estimate psutil reports; inactive pages
         * can be anonymous memory that needs compression or swap to reclaim.
         * Free alone excludes the speculative read-ahead pages, as vm_stat
         * prints it. */
        const uint64_t available = ((uint64_t)vm.free_count + vm.inactive_count) * page;
        const uint64_t speculative = vm.speculative_count < vm.free_count ? vm.speculative_count : vm.free_count;
        out->free = ((uint64_t)vm.free_count - speculative) * page;
        out->available = available < total ? available : total;
        out->has_available = true;
    }
    /* Swap files grow on demand, so there is no capacity matching Linux
     * SwapTotal; the hardware record leaves it null. */
}

typedef struct
{
    double process_t, process_s;
    uint64_t system_total, system_idle;
    bool has_process, has_system;
} ovpc_proc_rates;

struct ovpc_proc_sampler
{
    pid_t pid;
    unsigned sources;
    double cores;
    ovpc_proc_rates rates[2];
};

ovpc_proc_sampler* ovpc_proc_open(void)
{
    return ovpc_proc_open_selected(OVPC_SOURCE_PROC);
}

ovpc_proc_sampler* ovpc_proc_open_selected(unsigned int sources)
{
    if (!(sources & OVPC_SOURCE_PROC)) return NULL;
    ovpc_proc_sampler* p = calloc(1, sizeof *p);
    if (!p) return NULL;
    p->pid = getpid();
    p->sources = sources;
    p->cores = ovpc_effective_cores();
    return p;
}

void ovpc_proc_close(ovpc_proc_sampler* p)
{
    free(p);
}

void ovpc_proc_reset_rates(ovpc_proc_sampler* p)
{
    if (p) memset(&p->rates[0], 0, sizeof p->rates[0]);
}

void ovpc_proc_read(ovpc_proc_sampler* p, double now, ovpc_proc_sample* out)
{
    ovpc_proc_read_selected(p, now, OVPC_SOURCE_PROC, true, true, out);
}

void ovpc_proc_read_selected(ovpc_proc_sampler* p, double now, unsigned int sources,
                             bool process_ratio, bool cgroup_ratio, ovpc_proc_sample* out)
{
    ovpc_proc_read_selected_query(p, now, sources, process_ratio, cgroup_ratio, false, out);
}

static bool task_basic(struct mach_task_basic_info* info)
{
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    return task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)info, &count) == KERN_SUCCESS;
}

void ovpc_proc_read_selected_query(ovpc_proc_sampler* p, double now, unsigned int sources,
                                   bool process_ratio, bool cgroup_ratio, bool query,
                                   ovpc_proc_sample* out)
{
    (void)cgroup_ratio;
    memset(out, 0, sizeof *out);
    out->cpu_cgroup_ratio = -1.0;
    if (!p) return;
    sources &= p->sources;
    ovpc_proc_rates* rate = &p->rates[query ? 1 : 0];
    if (sources & OVPC_SOURCE_PROC_STAT)
    {
        struct rusage self;
        if (getrusage(RUSAGE_SELF, &self) == 0)
        {
            out->cpu_user_seconds = timeval_seconds(self.ru_utime);
            out->cpu_system_seconds = timeval_seconds(self.ru_stime);
            out->has_cpu_seconds = true;
            const double seconds = out->cpu_user_seconds + out->cpu_system_seconds;
            if (process_ratio)
            {
                const double elapsed = now - rate->process_t;
                if (rate->has_process && elapsed > 0.0 && p->cores > 0.0 &&
                    seconds >= rate->process_s)
                {
                    out->cpu_process_ratio = (seconds - rate->process_s) / (elapsed * p->cores);
                    out->has_cpu = true;
                }
                rate->process_t = now;
                rate->process_s = seconds;
                rate->has_process = true;
            }
        }
        /* Waited-for children, the same accounting as Linux cutime/cstime. */
        struct rusage children;
        if (getrusage(RUSAGE_CHILDREN, &children) == 0)
        {
            out->cpu_children_user_seconds = timeval_seconds(children.ru_utime);
            out->cpu_children_system_seconds = timeval_seconds(children.ru_stime);
            out->has_cpu_children = true;
        }
    }
    if (sources & OVPC_SOURCE_SYS_STAT)
    {
        uint64_t total, idle;
        if (ovpc_read_system_cpu(&total, &idle).status == OVPC_API_SUCCESS)
        {
            if (rate->has_system && total > rate->system_total && idle >= rate->system_idle)
            {
                const uint64_t elapsed = total - rate->system_total;
                const uint64_t idle_delta = idle - rate->system_idle;
                if (idle_delta <= elapsed)
                {
                    out->cpu_system_ratio = (double)(elapsed - idle_delta) / (double)elapsed;
                    out->has_system_cpu = true;
                }
            }
            rate->system_total = total;
            rate->system_idle = idle;
            rate->has_system = true;
        }
    }
    if (sources & OVPC_SOURCE_STATM)
    {
        struct mach_task_basic_info info;
        if (task_basic(&info))
        {
            out->rss_bytes = info.resident_size;
            out->has_rss = true;
        }
    }
    if (sources & OVPC_SOURCE_IO)
    {
        struct rusage_info_v2 usage;
        if (proc_pid_rusage(p->pid, RUSAGE_INFO_V2, (rusage_info_t*)&usage) == 0)
        {
            /* Physical bytes this process's threads submitted to block
             * devices, page-ins and filesystem metadata included, counted
             * when the I/O is issued: the layer of Linux read_bytes and
             * write_bytes. The kernel counts logical writes too but not
             * logical reads, so rchar/wchar have no counterpart. */
            out->io[0] = usage.ri_diskio_bytesread;
            out->io[1] = usage.ri_diskio_byteswritten;
            out->io_valid[0] = out->io_valid[1] = out->has_io = true;
        }
    }
}

int ovpc_proc_thread_count(const ovpc_proc_sampler* p)
{
    if (!p || !(p->sources & OVPC_SOURCE_STATUS)) return -1;
    struct proc_taskinfo info;
    if (proc_pidinfo(p->pid, PROC_PIDTASKINFO, 0, &info, sizeof info) != (int)sizeof info) return -1;
    return info.pti_threadnum > 0 && info.pti_threadnum < 1000000 ? info.pti_threadnum : -1;
}

int ovpc_proc_status_read(const ovpc_proc_sampler* p, uint64_t out[4], bool present[4], bool want_threads)
{
    memset(out, 0, 4 * sizeof *out);
    memset(present, 0, 4 * sizeof *present);
    if (!p || !(p->sources & OVPC_SOURCE_STATUS)) return -1;
    /* The kernel's resident high-water mark, like VmHWM. Darwin has no
     * anonymous/file/shared resident split matching Linux RssAnon/RssFile/
     * RssShmem, so those stay absent rather than approximated. */
    struct mach_task_basic_info info;
    if (task_basic(&info))
    {
        out[3] = info.resident_size_max;
        present[3] = true;
    }
    return want_threads ? ovpc_proc_thread_count(p) : -1;
}

void ovpc_proc_memory_detail(const ovpc_proc_sampler* p, uint64_t out[4], bool present[4])
{
    (void)ovpc_proc_status_read(p, out, present, false);
}

bool ovpc_proc_start_time(double* realtime_s, double* monotonic_s)
{
    /* The kernel keeps both creation records: wall clock in the BSD info, and
     * mach_absolute_time in the usage info, which is the sampler's clock
     * (CLOCK_UPTIME_RAW), so no correlation through "now" is needed. */
    struct proc_bsdinfo info;
    struct rusage_info_v0 usage;
    mach_timebase_info_data_t timebase;
    if (proc_pidinfo(getpid(), PROC_PIDTBSDINFO, 0, &info, sizeof info) != (int)sizeof info ||
        proc_pid_rusage(getpid(), RUSAGE_INFO_V0, (rusage_info_t*)&usage) != 0 ||
        mach_timebase_info(&timebase) != KERN_SUCCESS || timebase.denom == 0)
        return false;
    const double start = (double)info.pbi_start_tvsec + (double)info.pbi_start_tvusec * 1e-6;
    const double started = (double)usage.ri_proc_start_abstime * timebase.numer / timebase.denom * 1e-9;
    struct timespec wall, now;
    if (clock_gettime(CLOCK_REALTIME, &wall) != 0 || clock_gettime(OVPC_CLOCK_UPTIME_RAW, &now) != 0)
        return false;
    if (!(start > 0.0) || start > timespec_seconds(wall) || !(started > 0.0) ||
        started > timespec_seconds(now))
        return false;
    if (realtime_s) *realtime_s = start;
    if (monotonic_s) *monotonic_s = started;
    return true;
}

ovpc_result_t ovpc_read_cpu_seconds(double* user, double* system, double* children_user,
                                    double* children_system)
{
    struct rusage self, children;
    if (getrusage(RUSAGE_SELF, &self) != 0 || getrusage(RUSAGE_CHILDREN, &children) != 0)
        return (ovpc_result_t){OVPC_API_ERROR_IO};
    if (user) *user = timeval_seconds(self.ru_utime);
    if (system) *system = timeval_seconds(self.ru_stime);
    if (children_user) *children_user = timeval_seconds(children.ru_utime);
    if (children_system) *children_system = timeval_seconds(children.ru_stime);
    return (ovpc_result_t){OVPC_API_SUCCESS};
}

/* Match the Linux tree bound. A PID alone can be reused after exit, so each
 * member keeps its kernel start time and every read checks it is unchanged
 * and still running before counting its memory. */
#define TREE_MAX_PIDS 256
typedef struct
{
    pid_t pid;
    uint64_t started; /* ri_proc_start_abstime */
} ovpc_tree_member;

struct ovpc_tree_sampler
{
    pthread_mutex_t lock;
    atomic_bool stale;
    pid_t root;
    int count;
    ovpc_tree_member members[TREE_MAX_PIDS];
};

/* Resident bytes of a live process, or false once it has exited (a zombie
 * keeps its PID until reaped) or cannot be read by this user. */
static bool tree_usage(pid_t pid, uint64_t* started, uint64_t* resident)
{
    struct rusage_info_v0 usage;
    if (proc_pid_rusage(pid, RUSAGE_INFO_V0, (rusage_info_t*)&usage) != 0 ||
        usage.ri_proc_exit_abstime != 0 || usage.ri_proc_start_abstime == 0)
        return false;
    *started = usage.ri_proc_start_abstime;
    if (resident) *resident = usage.ri_resident_size;
    return true;
}

/* The current parent of a process, or 0 when it cannot be read. */
static pid_t tree_parent(pid_t pid)
{
    struct proc_bsdinfo info;
    if (proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, sizeof info) != (int)sizeof info) return 0;
    return (pid_t)info.pbi_ppid;
}

static bool tree_member_alive(const ovpc_tree_member* member, uint64_t* resident)
{
    uint64_t started;
    return tree_usage(member->pid, &started, resident) && started == member->started;
}

static void tree_prune(ovpc_tree_sampler* t)
{
    int alive = 0;
    for (int i = 0; i < t->count; ++i)
    {
        if (tree_member_alive(&t->members[i], NULL))
            t->members[alive++] = t->members[i];
        else
            atomic_store_explicit(&t->stale, true, memory_order_relaxed);
    }
    t->count = alive;
}

static int tree_find(const ovpc_tree_sampler* t, pid_t pid)
{
    for (int i = 0; i < t->count; ++i)
        if (t->members[i].pid == pid) return i;
    return -1;
}

ovpc_tree_sampler* ovpc_tree_open(void)
{
    ovpc_tree_sampler* t = calloc(1, sizeof *t);
    if (!t) return NULL;
    pthread_mutex_init(&t->lock, NULL);
    atomic_init(&t->stale, false);
    t->root = getpid();
    if (!tree_usage(t->root, &t->members[0].started, NULL))
    {
        pthread_mutex_destroy(&t->lock);
        free(t);
        return NULL;
    }
    t->members[0].pid = t->root;
    t->count = 1;
    ovpc_tree_refresh(t);
    return t;
}

void ovpc_tree_close(ovpc_tree_sampler* t)
{
    if (!t) return;
    pthread_mutex_destroy(&t->lock);
    free(t);
}

void ovpc_tree_refresh(ovpc_tree_sampler* t)
{
    if (!t) return;
    pthread_mutex_lock(&t->lock);
    tree_prune(t);
    atomic_store_explicit(&t->stale, false, memory_order_relaxed);
    /* Breadth first over members, including ones appended by this walk. A
     * listed PID can exit and be reused before it is read. A candidate must
     * still be the held parent's child and must have started before the walk
     * began: an unrelated reuser fails the first, and the child of a parent
     * PID reused after the re-verification below fails the second. A
     * genuinely new child waits for the next refresh. A parent is re-verified
     * after listing, so its children belong to the process held. */
    const uint64_t cutoff = mach_absolute_time();
    pid_t children[TREE_MAX_PIDS];
    for (int parent = 0; parent < t->count && t->count < TREE_MAX_PIDS; ++parent)
    {
        const ovpc_tree_member held = t->members[parent];
        const int listed = proc_listchildpids(held.pid, children, (int)sizeof children);
        if (listed <= 0) continue;
        if (!tree_member_alive(&held, NULL))
        {
            atomic_store_explicit(&t->stale, true, memory_order_relaxed);
            continue;
        }
        const int n = listed < TREE_MAX_PIDS ? listed : TREE_MAX_PIDS;
        for (int i = 0; i < n && t->count < TREE_MAX_PIDS; ++i)
        {
            if (children[i] <= 0 || tree_find(t, children[i]) >= 0) continue;
            ovpc_tree_member member = {children[i], 0};
            if (!tree_usage(member.pid, &member.started, NULL) || member.started < held.started ||
                member.started > cutoff || tree_parent(member.pid) != held.pid)
                continue;
            t->members[t->count++] = member;
        }
    }
    pthread_mutex_unlock(&t->lock);
}

bool ovpc_tree_read(ovpc_tree_sampler* t, uint64_t* rss_bytes, int* processes)
{
    if (!t || !rss_bytes || !processes) return false;
    if (atomic_load_explicit(&t->stale, memory_order_relaxed)) ovpc_tree_refresh(t);
    pthread_mutex_lock(&t->lock);
    uint64_t total = 0;
    int count = 0;
    bool root_seen = false;
    for (int i = 0; i < t->count; ++i)
    {
        uint64_t resident = 0;
        if (tree_member_alive(&t->members[i], &resident))
        {
            total += resident;
            ++count;
            root_seen = root_seen || t->members[i].pid == t->root;
        }
        else
            atomic_store_explicit(&t->stale, true, memory_order_relaxed);
    }
    pthread_mutex_unlock(&t->lock);
    if (!root_seen) return false;
    *rss_bytes = total;
    *processes = count;
    return true;
}

/* No public interface reports an Apple silicon clock (hw.cpufrequency is
 * absent). IOReport's performance-state residency does: every core reports
 * the mean frequency its cluster ran at while active since the previous
 * read; see ovpc_ioreport_macos.c. */
struct ovpc_freq_sampler
{
    ovpc_ioreport* clocks;
    int count;
    double* values;
    bool query;      /* the next reads serve a snapshot, not the sampler */
    double query_at; /* when a query last closed an interval */
    double read_at;  /* when the sampler's open interval began */
};

static double uptime_seconds(void)
{
    struct timespec now;
    clock_gettime(OVPC_CLOCK_UPTIME_RAW, &now);
    return timespec_seconds(now);
}

/* OVPC_CPU_FREQ_SOURCE=none turns the series off. Linux's cpufreq and
 * cpuinfo do not exist here, so naming either does too; anything else,
 * including ioreport or unset, means the best one available. */
static bool freq_wanted(void)
{
    const char* forced = getenv("OVPC_CPU_FREQ_SOURCE");
    return !forced || (strcmp(forced, "none") != 0 && strcmp(forced, "cpufreq") != 0 &&
                       strcmp(forced, "cpuinfo") != 0);
}

/* Whether a subscription to the CPU clocks works on this host: 0 until one
 * was tried, then 1 or -1. */
static atomic_int g_clocks_usable;

ovpc_freq_sampler* ovpc_freq_open(void)
{
    if (!freq_wanted()) return NULL;
    ovpc_ioreport* clocks = ovpc_ioreport_open_cpu();
    atomic_store(&g_clocks_usable, clocks ? 1 : -1);
    if (!clocks) return NULL;
    ovpc_freq_sampler* f = (ovpc_freq_sampler*)calloc(1, sizeof *f);
    const int count = ovpc_ioreport_count(clocks);
    double* values = f ? (double*)calloc((size_t)count, sizeof *values) : NULL;
    if (!values)
    {
        free(f);
        ovpc_ioreport_close(clocks);
        return NULL;
    }
    f->clocks = clocks;
    f->count = count;
    f->values = values;
    f->query_at = f->read_at = uptime_seconds();
    return f;
}

void ovpc_freq_close(ovpc_freq_sampler* f)
{
    if (!f) return;
    ovpc_ioreport_close(f->clocks);
    free(f->values);
    free(f);
}

int ovpc_freq_count(const ovpc_freq_sampler* f)
{
    return f ? f->count : 0;
}

const char* ovpc_freq_source(const ovpc_freq_sampler* f)
{
    /* As for the GPU: a reader that stopped at a changed layout is no source. */
    return f && ovpc_ioreport_usable(f->clocks) ? OVPC_IOREPORT_SOURCE : "none";
}

/* The hardware record must name the source the sampler would get, and the
 * layout checks only run on a subscription, so the probe opens one, once per
 * process, unless the sampler already has. */
static pthread_once_t g_probe_once = PTHREAD_ONCE_INIT;

static void probe_clocks(void)
{
    if (atomic_load(&g_clocks_usable)) return;
    ovpc_ioreport* clocks = ovpc_ioreport_open_cpu();
    atomic_store(&g_clocks_usable, clocks ? 1 : -1);
    ovpc_ioreport_close(clocks);
}

/* In a forked child: a probe another thread of the parent was in starts
 * over. What a finished one found stands, so that one subscribes to nothing. */
static void probe_fork_child(void)
{
    g_probe_once = (pthread_once_t)PTHREAD_ONCE_INIT;
}

const char* ovpc_freq_probe_source(void)
{
    /* Turned off, the source is "none" whatever this host has, so nothing is
     * subscribed to find out, and the probe is left for the first call that
     * wants a source. */
    if (!freq_wanted()) return "none";
    /* Initialization calls this under the lock a fork waits for, so a fork
     * does not catch the probe halfway. A call that first wants a source
     * later, from a thread that only asks for the hardware record, runs the
     * probe without that lock; ovpc_proc_fork_child starts it over. */
    pthread_once(&g_probe_once, probe_clocks);
    return atomic_load(&g_clocks_usable) > 0 ? OVPC_IOREPORT_SOURCE : "none";
}

void ovpc_freq_reset(ovpc_freq_sampler* f)
{
    if (!f) return;
    ovpc_ioreport_reset(f->clocks, OVPC_IOREPORT_SAMPLER);
    f->read_at = uptime_seconds();
}

void ovpc_freq_set_query(ovpc_freq_sampler* f, bool query)
{
    if (f) f->query = query;
}

bool ovpc_freq_held(const ovpc_freq_sampler* f, bool query)
{
    if (!f) return false;
    if (query) return uptime_seconds() - f->query_at < OVPC_MACOS_MIN_INTERVAL_S;
    return uptime_seconds() - f->read_at < OVPC_MACOS_MIN_INTERVAL_S - OVPC_MACOS_MIN_INTERVAL_SLACK_S;
}

double ovpc_freq_interval(const ovpc_freq_sampler* f)
{
    return f ? ovpc_ioreport_interval(f->clocks, OVPC_IOREPORT_SAMPLER) : 0.0;
}

bool ovpc_freq_read(ovpc_freq_sampler* f, double* lo, double* mean, double* hi, double* per_core)
{
    if (!f) return false;
    if (f->query)
    {
        if (ovpc_freq_held(f, true)) return false;
        f->query_at = uptime_seconds();
    }
    else
    {
        /* A scheduled read, or the one at stop, closes the sampler's
         * interval. One that comes sooner than the minimum after the interval
         * began is not taken and the interval stays open: the first sweep of
         * a recording, a millisecond after its start, would report the one
         * or two states a cluster passed through, and the read at stop would
         * repeat the last sample. */
        if (ovpc_freq_held(f, false)) return false;
        f->read_at = uptime_seconds();
    }
    if (!ovpc_ioreport_read(f->clocks, f->query ? OVPC_IOREPORT_QUERY : OVPC_IOREPORT_SAMPLER, f->values, NULL))
    {
        /* A reader that stopped at a changed layout is no source from here
         * on, and the hardware record says so, as it does for the GPU. */
        if (!ovpc_ioreport_usable(f->clocks)) atomic_store(&g_clocks_usable, -1);
        return false;
    }
    /* The cores of a cluster that stayed idle for the whole interval ran at
     * no clock: they are NAN per core and left out of the aggregates. */
    double minimum = INFINITY, maximum = -INFINITY, total = 0.0;
    int active = 0;
    for (int i = 0; i < f->count; ++i)
    {
        const double mhz = f->values[i];
        if (per_core) per_core[i] = mhz;
        if (isnan(mhz)) continue;
        minimum = fmin(minimum, mhz);
        maximum = fmax(maximum, mhz);
        total += mhz;
        ++active;
    }
    if (!active) return false;
    *lo = minimum;
    *mean = total / active;
    *hi = maximum;
    return true;
}
#else
typedef int ovpc_macos_source; /* a translation unit needs one declaration */
#endif /* __APPLE__ */
