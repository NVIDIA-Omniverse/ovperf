/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Native Windows host sources. Unsupported Linux accounting stays absent.
 */
#include "ovpc_internal.h"

#include <windows.h>
#include <limits.h>
#include <math.h>
#include <powrprof.h>
#include <psapi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tlhelp32.h>

static uint64_t filetime_ticks(FILETIME value)
{
    return ((uint64_t)value.dwHighDateTime << 32) | value.dwLowDateTime;
}

static bool process_creation(HANDLE process, uint64_t* created)
{
    FILETIME creation, exit_time, kernel, user;
    if (!GetProcessTimes(process, &creation, &exit_time, &kernel, &user)) return false;
    *created = filetime_ticks(creation);
    return true;
}

double ovpc_effective_cores(void)
{
    /* A mask is only a complete process allowance on a single-group host.
     * Windows 11 can span groups implicitly, and a primary-group mask must
     * not turn that into an apparently known denominator. */
    if (GetActiveProcessorGroupCount() != 1) return 0.0;
    DWORD_PTR process_mask, system_mask;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask)) return 0.0;
    unsigned count = 0;
    for (; process_mask; process_mask &= process_mask - 1) ++count;
    return (double)count;
}

bool ovpc_proc_set_target(int64_t pid)
{
    /* Observing another process is Linux-only. */
    return pid == 0;
}

int ovpc_proc_subject(void)
{
    return (int)GetCurrentProcessId();
}

bool ovpc_proc_observes(int64_t pid)
{
    return pid == 0 || pid == (int64_t)GetCurrentProcessId();
}

void ovpc_proc_fork_child(void)
{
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
    snprintf(out->id, sizeof out->id, "windows");
    snprintf(out->pretty, sizeof out->pretty, "Microsoft Windows");
    snprintf(out->kernel, sizeof out->kernel, "Windows NT");
    /* RtlGetVersion returns the installed version without the executable
     * manifest compatibility behavior of GetVersionEx. */
    typedef LONG (WINAPI *rtl_get_version)(OSVERSIONINFOW*);
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    rtl_get_version version = ntdll ? (rtl_get_version)GetProcAddress(ntdll, "RtlGetVersion") : NULL;
    OSVERSIONINFOW info = {0};
    info.dwOSVersionInfoSize = sizeof info;
    if (version && version(&info) == 0)
    {
        snprintf(out->version_id, sizeof out->version_id, "%lu.%lu.%lu",
                 (unsigned long)info.dwMajorVersion, (unsigned long)info.dwMinorVersion,
                 (unsigned long)info.dwBuildNumber);
        snprintf(out->kernel, sizeof out->kernel, "Windows NT %s", out->version_id);
        snprintf(out->pretty, sizeof out->pretty, "Microsoft Windows %s", out->version_id);
    }
    SYSTEM_INFO system;
    GetNativeSystemInfo(&system);
    const char* arch = NULL;
    switch (system.wProcessorArchitecture)
    {
    case PROCESSOR_ARCHITECTURE_AMD64: arch = "x86_64"; break;
    case PROCESSOR_ARCHITECTURE_ARM64: arch = "aarch64"; break;
    case PROCESSOR_ARCHITECTURE_INTEL: arch = "x86"; break;
    case PROCESSOR_ARCHITECTURE_ARM: arch = "arm"; break;
    }
    if (arch) snprintf(out->arch, sizeof out->arch, "%s", arch);
    WCHAR hostname[128];
    DWORD length = (DWORD)(sizeof hostname / sizeof hostname[0]);
    if (GetComputerNameExW(ComputerNameDnsHostname, hostname, &length))
        WideCharToMultiByte(CP_UTF8, 0, hostname, -1, out->hostname, sizeof out->hostname, NULL, NULL);
    out->uptime_s = (double)GetTickCount64() / 1000.0;
    /* There is no measured Linux-style boot UUID in this backend. */
}

void ovpc_meminfo_read(ovpc_meminfo* out)
{
    memset(out, 0, sizeof *out);
    MEMORYSTATUSEX state = {0};
    state.dwLength = sizeof state;
    if (GlobalMemoryStatusEx(&state))
    {
        out->total = state.ullTotalPhys;
        out->available = state.ullAvailPhys;
        out->has_available = true;
    }
    /* ullTotalPageFile is a commit limit, not swap capacity. Free pages and
     * hugepage counts also have no matching source here; JSON uses null. */
}

typedef struct
{
    double process_t, process_s;
    uint64_t system_total, system_idle;
    bool has_process, has_system;
} ovpc_proc_rates;

struct ovpc_proc_sampler
{
    HANDLE process;
    DWORD pid;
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
    p->process = GetCurrentProcess();
    p->pid = GetCurrentProcessId();
    p->sources = sources;
    p->cores = ovpc_effective_cores();
    return p;
}

void ovpc_proc_close(ovpc_proc_sampler* p)
{
    /* GetCurrentProcess returns a pseudo-handle; it is not owned. */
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
        FILETIME creation, exit_time, kernel, user;
        if (GetProcessTimes(p->process, &creation, &exit_time, &kernel, &user))
        {
            out->cpu_user_seconds = (double)filetime_ticks(user) / 1e7;
            out->cpu_system_seconds = (double)filetime_ticks(kernel) / 1e7;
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
        PROCESS_MEMORY_COUNTERS memory = {0};
        memory.cb = sizeof memory;
        if (GetProcessMemoryInfo(p->process, &memory, sizeof memory))
        {
            out->rss_bytes = (uint64_t)memory.WorkingSetSize;
            out->has_rss = true;
        }
    }
    if (sources & OVPC_SOURCE_IO)
    {
        IO_COUNTERS io;
        if (GetProcessIoCounters(p->process, &io))
        {
            /* These count logical transfers, including cached and non-file
             * I/O. They cannot stand in for Linux read_bytes/write_bytes. */
            out->io[2] = io.ReadTransferCount;
            out->io[3] = io.WriteTransferCount;
            out->io_valid[2] = out->io_valid[3] = out->has_io = true;
        }
    }
}

int ovpc_proc_thread_count(const ovpc_proc_sampler* p)
{
    if (!p || !(p->sources & OVPC_SOURCE_STATUS)) return -1;
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snapshot == INVALID_HANDLE_VALUE) return -1;
    PROCESSENTRY32W entry = {0};
    entry.dwSize = sizeof entry;
    int count = -1;
    if (Process32FirstW(snapshot, &entry))
    {
        do
        {
            if (entry.th32ProcessID == p->pid)
            {
                if (entry.cntThreads > 0 && entry.cntThreads <= INT_MAX) count = (int)entry.cntThreads;
                break;
            }
        } while (Process32NextW(snapshot, &entry));
    }
    CloseHandle(snapshot);
    return count;
}

int ovpc_proc_status_read(const ovpc_proc_sampler* p, uint64_t out[4], bool present[4], bool want_threads)
{
    memset(out, 0, 4 * sizeof *out);
    memset(present, 0, 4 * sizeof *present);
    if (!p || !(p->sources & OVPC_SOURCE_STATUS)) return -1;
    PROCESS_MEMORY_COUNTERS memory = {0};
    memory.cb = sizeof memory;
    if (GetProcessMemoryInfo(p->process, &memory, sizeof memory))
    {
        out[3] = (uint64_t)memory.PeakWorkingSetSize;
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
    uint64_t creation;
    if (!process_creation(GetCurrentProcess(), &creation)) return false;
    struct timespec before, after;
    if (clock_gettime(CLOCK_MONOTONIC, &before) != 0) return false;
    FILETIME current;
    GetSystemTimePreciseAsFileTime(&current);
    if (clock_gettime(CLOCK_MONOTONIC, &after) != 0) return false;
    const uint64_t now = filetime_ticks(current);
    const uint64_t unix_epoch = UINT64_C(116444736000000000);
    if (creation < unix_epoch || creation > now) return false;
    const double age = (double)(now - creation) / 1e7;
    /* Map creation's FILETIME into the sampler's QPC domain. GetTickCount64
     * has a different origin and must not be used as a QPC timestamp. The
     * adjacent QPC reads bound the wall-clock correlation uncertainty. */
    const double qpc_now = ((double)before.tv_sec + (double)after.tv_sec) * 0.5 +
                           ((double)before.tv_nsec + (double)after.tv_nsec) * 0.5e-9;
    /* Uptime bounds a plausible process age; it is not the QPC epoch. Allow
     * one second for uptime quantization and nearby clock reads. */
    if (age > (double)GetTickCount64() / 1000.0 + 1.0) return false;
    if (realtime_s) *realtime_s = (double)(creation - unix_epoch) / 1e7;
    if (monotonic_s) *monotonic_s = qpc_now - age;
    return true;
}

ovpc_result_t ovpc_read_cpu_seconds(double* user, double* system, double* children_user,
                                    double* children_system)
{
    FILETIME creation, exit_time, kernel, user_time;
    if (!GetProcessTimes(GetCurrentProcess(), &creation, &exit_time, &kernel, &user_time))
        return (ovpc_result_t){OVPC_API_ERROR_IO};
    if (user) *user = (double)filetime_ticks(user_time) / 1e7;
    if (system) *system = (double)filetime_ticks(kernel) / 1e7;
    /* Windows has no reaped-child accounting source corresponding to Linux
     * cutime/cstime. NaN preserves that distinction in this fixed C ABI. */
    if (children_user) *children_user = NAN;
    if (children_system) *children_system = NAN;
    return (ovpc_result_t){OVPC_API_SUCCESS};
}

/* Match the existing Linux tree bound. A held handle retains process identity
 * even after exit; every sample checks liveness before measuring its memory. */
#define TREE_MAX_PIDS 256
typedef struct
{
    DWORD pid;
    HANDLE process;
    uint64_t created;
} ovpc_tree_member;

struct ovpc_tree_sampler
{
    pthread_mutex_t lock;
    atomic_bool stale;
    DWORD root;
    int count;
    ovpc_tree_member members[TREE_MAX_PIDS];
};

static bool tree_member_open(ovpc_tree_member* member, DWORD pid)
{
    HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, FALSE, pid);
    uint64_t created;
    if (!process) return false;
    if (WaitForSingleObject(process, 0) != WAIT_TIMEOUT || !process_creation(process, &created))
    {
        CloseHandle(process);
        return false;
    }
    *member = (ovpc_tree_member){pid, process, created};
    return true;
}

static void tree_prune(ovpc_tree_sampler* t)
{
    int alive = 0;
    for (int i = 0; i < t->count; ++i)
    {
        if (WaitForSingleObject(t->members[i].process, 0) == WAIT_TIMEOUT)
            t->members[alive++] = t->members[i];
        else
        {
            CloseHandle(t->members[i].process);
            atomic_store_explicit(&t->stale, true, memory_order_relaxed);
        }
    }
    t->count = alive;
}

static int tree_find(const ovpc_tree_sampler* t, DWORD pid)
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
    t->root = GetCurrentProcessId();
    if (!tree_member_open(&t->members[0], t->root))
    {
        pthread_mutex_destroy(&t->lock);
        free(t);
        return NULL;
    }
    t->count = 1;
    ovpc_tree_refresh(t);
    return t;
}

void ovpc_tree_close(ovpc_tree_sampler* t)
{
    if (!t) return;
    for (int i = 0; i < t->count; ++i) CloseHandle(t->members[i].process);
    pthread_mutex_destroy(&t->lock);
    free(t);
}

void ovpc_tree_refresh(ovpc_tree_sampler* t)
{
    if (!t) return;
    pthread_mutex_lock(&t->lock);
    tree_prune(t);
    FILETIME boundary;
    /* The coarse clock may lag a live child's creation timestamp and reject
     * that child as newer than the snapshot. Compare precise UTC timestamps. */
    GetSystemTimePreciseAsFileTime(&boundary);
    const uint64_t cutoff = filetime_ticks(boundary);
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snapshot != INVALID_HANDLE_VALUE)
    {
        /* Repeat this immutable snapshot only while another generation is
         * found. A newly opened PID must already have existed at the snapshot
         * boundary and be younger than its held parent: stale parent/PID
         * entries cannot attach a replacement process to our tree. */
        int previous;
        do
        {
            previous = t->count;
            PROCESSENTRY32W entry = {0};
            entry.dwSize = sizeof entry;
            if (Process32FirstW(snapshot, &entry))
            {
                do
                {
                    if (t->count == TREE_MAX_PIDS) break;
                    const int parent = tree_find(t, entry.th32ParentProcessID);
                    if (parent < 0 || tree_find(t, entry.th32ProcessID) >= 0) continue;
                    ovpc_tree_member member;
                    if (!tree_member_open(&member, entry.th32ProcessID)) continue;
                    if (member.created < t->members[parent].created || member.created > cutoff)
                        CloseHandle(member.process);
                    else
                        t->members[t->count++] = member;
                } while (Process32NextW(snapshot, &entry));
            }
        } while (t->count > previous && t->count < TREE_MAX_PIDS);
        CloseHandle(snapshot);
        atomic_store_explicit(&t->stale, false, memory_order_relaxed);
    }
    pthread_mutex_unlock(&t->lock);
}

bool ovpc_tree_read(ovpc_tree_sampler* t, uint64_t* rss_bytes, int* processes)
{
    if (!t || !rss_bytes || !processes) return false;
    if (atomic_load_explicit(&t->stale, memory_order_relaxed)) ovpc_tree_refresh(t);
    pthread_mutex_lock(&t->lock);
    tree_prune(t);
    uint64_t total = 0;
    int count = 0;
    bool root_seen = false;
    for (int i = 0; i < t->count; ++i)
    {
        PROCESS_MEMORY_COUNTERS memory = {0};
        memory.cb = sizeof memory;
        if (GetProcessMemoryInfo(t->members[i].process, &memory, sizeof memory) &&
            WaitForSingleObject(t->members[i].process, 0) == WAIT_TIMEOUT)
        {
            total += (uint64_t)memory.WorkingSetSize;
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

/* The SDK historically omitted PROCESSOR_POWER_INFORMATION. Keep the
 * documented layout under a private name, independent of SDK typedefs. */
typedef struct
{
    ULONG Number, MaxMhz, CurrentMhz, MhzLimit, MaxIdleState, CurrentIdleState;
} ovpc_processor_power;

struct ovpc_freq_sampler
{
    int count;
    ovpc_processor_power* processors;
};

static bool freq_query(ovpc_freq_sampler* f)
{
    if (!f || f->count <= 0 ||
        CallNtPowerInformation(ProcessorInformation, NULL, 0, f->processors,
                               (ULONG)((size_t)f->count * sizeof *f->processors)) != 0)
        return false;
    for (int i = 0; i < f->count; ++i)
        if (f->processors[i].Number != (ULONG)i || f->processors[i].CurrentMhz == 0) return false;
    return true;
}

ovpc_freq_sampler* ovpc_freq_open(void)
{
    ovpc_freq_sampler* f = calloc(1, sizeof *f);
    if (!f) return NULL;
    const char* forced = getenv("OVPC_CPU_FREQ_SOURCE");
    if ((forced && (strcmp(forced, "none") == 0 || strcmp(forced, "cpufreq") == 0 ||
                    strcmp(forced, "cpuinfo") == 0)) ||
        GetActiveProcessorGroupCount() != 1) return f;
    const DWORD count = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (count == 0 || count > 64) return f;
    f->processors = calloc(count, sizeof *f->processors);
    if (!f->processors) return f;
    f->count = (int)count;
    if (!freq_query(f)) f->count = 0;
    return f;
}

void ovpc_freq_close(ovpc_freq_sampler* f)
{
    if (!f) return;
    free(f->processors);
    free(f);
}

int ovpc_freq_count(const ovpc_freq_sampler* f)
{
    return f ? f->count : 0;
}

const char* ovpc_freq_source(const ovpc_freq_sampler* f)
{
    return f && f->count > 0 ? "processor_power_information" : "none";
}

const char* ovpc_freq_probe_source(void)
{
    ovpc_freq_sampler* f = ovpc_freq_open();
    const char* source = ovpc_freq_source(f);
    ovpc_freq_close(f);
    return source;
}

bool ovpc_freq_read(ovpc_freq_sampler* f, double* lo, double* mean, double* hi, double* per_core)
{
    if (!freq_query(f)) return false;
    double minimum = (double)f->processors[0].CurrentMhz, maximum = minimum, total = 0.0;
    for (int i = 0; i < f->count; ++i)
    {
        const double mhz = (double)f->processors[i].CurrentMhz;
        if (mhz < minimum) minimum = mhz;
        if (mhz > maximum) maximum = mhz;
        total += mhz;
        if (per_core) per_core[i] = mhz;
    }
    *lo = minimum;
    *mean = total / f->count;
    *hi = maximum;
    return true;
}
