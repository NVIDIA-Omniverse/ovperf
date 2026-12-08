/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 *
 * Host counters from /proc, sysfs and cgroup v2.
 *
 * Every file is opened once and re-read with lseek(0) + read(). Measured on an
 * EPYC 9124: 1.9 us per read this way against 27.2 us for open/read/close.
 *
 * Utilisation is reported against the process's own CPU allowance, not against
 * the host's total. Inside a container with a quota those two differ by the
 * ratio of host cores to quota, so dividing by the host -- which is what
 * /proc/stat gives you -- reports a number that is wrong by that factor and
 * wrong silently. The host-wide figure is still published, under a name that
 * says so.
 */

#define _GNU_SOURCE

#include "ovpc_internal.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/utsname.h>
#include <unistd.h>

#define CGROUP_ROOT "/sys/fs/cgroup"

static double path_quota(const char* root, const char* path, bool v1);

/* ------------------------------------------------------------- held files */
typedef struct
{
    int fd;
    size_t size;
} held;

static bool held_open(held* h, const char* path, size_t size)
{
    h->fd = open(path, O_RDONLY | O_CLOEXEC);
    h->size = size;
    return h->fd >= 0;
}

static void held_close(held* h)
{
    if (h->fd >= 0)
    {
        close(h->fd);
        h->fd = -1;
    }
}

static ssize_t held_read(const held* h, char* buf, size_t cap)
{
    if (h->fd < 0)
    {
        return -1;
    }
    if (lseek(h->fd, 0, SEEK_SET) < 0)
    {
        return -1;
    }
    const ssize_t n = read(h->fd, buf, cap - 1);
    if (n < 0)
    {
        return -1;
    }
    buf[n] = '\0';
    return n;
}

/* ------------------------------------------------------------- one-shot io */
static bool slurp(const char* path, char* buf, size_t cap)
{
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
    {
        return false;
    }
    const ssize_t n = read(fd, buf, cap - 1);
    close(fd);
    if (n < 0)
    {
        return false;
    }
    buf[n] = '\0';
    return true;
}

static void trim(char* s, size_t cap)
{
    size_t n = ovpc_bounded_strlen(s, cap);
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r' || s[n - 1] == ' '))
    {
        s[--n] = '\0';
    }
}

/* Value of `key` in a "key: value" or "key value" file. */
static bool field_after(const char* text, size_t text_size, const char* key, size_t klen,
                          char sep, char* out, size_t cap)
{
    if (!text || !key || !out || cap == 0)
    {
        return false;
    }
    const char* end = text + ovpc_bounded_strlen(text, text_size);
    for (const char* p = text; p < end;)
    {
        const char* e = memchr(p, '\n', (size_t)(end - p));
        const char* line_end = e ? e : end;
        if ((size_t)(line_end - p) > klen && memcmp(p, key, klen) == 0 &&
            (p[klen] == sep || p[klen] == ' '))
        {
            const char* q = p + klen;
            while (q < line_end && (*q == sep || *q == ' ' || *q == '\t'))
            {
                q++;
            }
            size_t n = (size_t)(line_end - q);
            if (n >= cap)
            {
                n = cap - 1;
            }
            memcpy(out, q, n);
            out[n] = '\0';
            trim(out, n);
            return true;
        }
        p = e ? e + 1 : end;
    }
    return false;
}

/* ----------------------------------------------------------------- target */
/* 0 observes this process. Set only while no sampler is open, but read from
 * any thread at any time (hardware_info), so it is atomic and each use loads
 * it once. */
static _Atomic int g_target_pid;

/* The target as it was when set. Its start time tells it apart from a later
 * process that reuses the PID; its allowance and cgroup describe it once it
 * has exited, when /proc/<pid> no longer does. */
static pthread_mutex_t g_target_lock = PTHREAD_MUTEX_INITIALIZER;
static struct
{
    char start[32];
    ovpc_cgroup cgroup;
    double cores;
    int affinity;
} g_target;

static int target_pid(void)
{
    return atomic_load_explicit(&g_target_pid, memory_order_acquire);
}

/* Field 22 of /proc/<pid>/stat, the start time in clock ticks after boot. */
static bool start_ticks(int pid, char* out, size_t cap)
{
    char path[32];
    char stat[4096];
    snprintf(path, sizeof path, "/proc/%d/stat", pid);
    if (!slurp(path, stat, sizeof stat))
    {
        return false;
    }
    const char* p = strrchr(stat, ')'); /* comm may contain spaces and parentheses */
    for (int field = 2; field < 22; ++field)
    {
        if (!p)
        {
            return false;
        }
        p = strchr(p + 1, ' ');
    }
    if (!p)
    {
        return false;
    }
    const size_t n = strspn(p + 1, "0123456789");
    if (!n || n >= cap)
    {
        return false;
    }
    memcpy(out, p + 1, n);
    out[n] = '\0';
    return true;
}

/* Whether `target` is still the process recorded when it was set. */
static bool target_current(int target)
{
    char now[32];
    pthread_mutex_lock(&g_target_lock);
    char recorded[sizeof g_target.start];
    memcpy(recorded, g_target.start, sizeof recorded);
    pthread_mutex_unlock(&g_target_lock);
    return start_ticks(target, now, sizeof now) && strcmp(now, recorded) == 0;
}

static void target_recorded(ovpc_cgroup* cgroup, double* cores, int* affinity)
{
    pthread_mutex_lock(&g_target_lock);
    if (cgroup) *cgroup = g_target.cgroup;
    if (cores) *cores = g_target.cores;
    if (affinity) *affinity = g_target.affinity;
    pthread_mutex_unlock(&g_target_lock);
}

static void cgroup_read_for(int target, ovpc_cgroup* out);
static double effective_cores_for(int target, const ovpc_cgroup* cg);
static int affinity_for(int target);

bool ovpc_proc_set_target(int64_t pid)
{
    if (pid < 0 || pid > INT_MAX)
    {
        return false;
    }
    char start[sizeof g_target.start] = {0};
    ovpc_cgroup cgroup;
    double cores = 0.0;
    int affinity = 0;
    if (pid)
    {
        if (!start_ticks((int)pid, start, sizeof start))
        {
            return false;
        }
        cgroup_read_for((int)pid, &cgroup);
        cores = effective_cores_for((int)pid, &cgroup);
        affinity = affinity_for((int)pid);
    }
    pthread_mutex_lock(&g_target_lock);
    memcpy(g_target.start, start, sizeof start);
    if (pid) g_target.cgroup = cgroup;
    g_target.cores = cores;
    g_target.affinity = affinity;
    atomic_store_explicit(&g_target_pid, (int)pid, memory_order_release);
    pthread_mutex_unlock(&g_target_lock);
    return true;
}

int ovpc_proc_subject(void)
{
    const int target = target_pid();
    return target ? target : (int)getpid();
}

/* Open first, then verify the configured process identity. Reads relative to
 * this directory cannot follow a recycled PID onto a different process. */
int ovpc_proc_subject_dir(void)
{
    const int target = target_pid();
    char path[48];
    snprintf(path, sizeof path, "/proc/%d", target ? target : (int)getpid());
    const int fd = open(path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd >= 0 && target && !target_current(target))
    {
        close(fd);
        return -1;
    }
    return fd;
}

bool ovpc_proc_observes(int64_t pid)
{
    return (pid ? pid : (int64_t)getpid()) == ovpc_proc_subject();
}

void ovpc_proc_fork_child(void)
{
    /* A child observes itself until it initializes; the lock may have been
     * held by another thread of the parent at fork. */
    pthread_mutex_init(&g_target_lock, NULL);
    atomic_store_explicit(&g_target_pid, 0, memory_order_release);
}

/* ------------------------------------------------------------------ cgroup */
/* /proc/self/cgroup names the path inside the hierarchy. Inside a cgroup
 * namespace that path is "/" and the files sit at the mount root; on a host it
 * is a subtree, so try the subtree first and the root second. A target's
 * unreadable subtree is never the root's: that would be the whole host, so the
 * file stays empty and its metrics unavailable. */
static void cgroup_file(const ovpc_cgroup* cg, const char* leaf, char* out, size_t cap)
{
    const bool subtree = cg->path[0] && strcmp(cg->path, "/") != 0;
    if (subtree)
    {
        snprintf(out, cap, CGROUP_ROOT "%s/%s", cg->path, leaf);
        if (access(out, R_OK) == 0)
        {
            return;
        }
    }
    if (cg->target_pid && (subtree || !cg->path[0]))
    {
        out[0] = '\0';
        return;
    }
    snprintf(out, cap, CGROUP_ROOT "/%s", leaf);
}

static bool cgroup_slurp(const ovpc_cgroup* cg, const char* leaf, char* buf, size_t cap)
{
    char path[OVPC_CGROUP_FILE];
    cgroup_file(cg, leaf, path, sizeof path);
    return slurp(path, buf, cap);
}

static int64_t cgroup_int(const ovpc_cgroup* cg, const char* leaf)
{
    char buf[128];
    if (!cgroup_slurp(cg, leaf, buf, sizeof buf))
    {
        return -1;
    }
    trim(buf, sizeof buf);
    if (strcmp(buf, "max") == 0)
    {
        return -1;
    }
    return strtoll(buf, NULL, 10);
}

/* "0-3,8,10-11" -> 7. */
static int64_t count_cpu_list(char* buf, size_t cap)
{
    trim(buf, cap);
    if (!buf[0])
    {
        return -1;
    }
    int64_t total = 0;
    char* save = NULL;
    for (const char* tok = strtok_r(buf, ",", &save); tok; tok = strtok_r(NULL, ",", &save))
    {
        long a = 0;
        long b = 0;
        if (sscanf(tok, "%ld-%ld", &a, &b) == 2)
        {
            total += b - a + 1;
        }
        else if (sscanf(tok, "%ld", &a) == 1)
        {
            total += 1;
        }
    }
    return total ? total : -1;
}

static int64_t cpuset_count(const ovpc_cgroup* cg)
{
    char buf[512];
    if (!cgroup_slurp(cg, "cpuset.cpus.effective", buf, sizeof buf))
    {
        return -1;
    }
    return count_cpu_list(buf, sizeof buf);
}

/* ---- cgroup v1 (legacy hierarchies) ----
 * Still what a Docker daemon on an older host, or a container told to use
 * cgroupfs v1, gives a process. The controllers are separate trees under
 * /sys/fs/cgroup/<controller>/<path>; inside a container the path is usually
 * invisible and the files sit at the controller root, so the same
 * subtree-then-root probe as v2 applies. */
static bool cgroup_v1_has_controller(const char* begin, const char* end,
                                     const char* controller, size_t want)
{
    /* The controller list between the colons, comma separated. */
    for (const char* tok = begin; tok < end;)
    {
        const char* comma = memchr(tok, ',', (size_t)(end - tok));
        const char* token_end = comma ? comma : end;
        if ((size_t)(token_end - tok) == want && strncmp(tok, controller, want) == 0)
        {
            return true;
        }
        tok = token_end + 1;
    }
    return false;
}

bool ovpc_cgroup_v1_path(const char* text, size_t text_size, const char* controller,
                         size_t controller_len, char* out, size_t cap)
{
    if (!text || !controller || !out || cap == 0)
    {
        return false;
    }
    out[0] = '\0';
    if (controller_len == 0)
    {
        return false;
    }
    const char* end = text + ovpc_bounded_strlen(text, text_size);
    for (const char* line = text; line < end;)
    {
        const char* eol = memchr(line, '\n', (size_t)(end - line));
        const size_t len = (size_t)((eol ? eol : end) - line);
        const char* c1 = memchr(line, ':', len);
        const char* c2 = c1 ? memchr(c1 + 1, ':', (size_t)(line + len - c1 - 1)) : NULL;
        if (c1 && c2 && c2 > c1 + 1 &&
            cgroup_v1_has_controller(c1 + 1, c2, controller, controller_len))
        {
            size_t n = (size_t)(line + len - c2 - 1);
            if (n >= cap)
            {
                n = cap - 1;
            }
            memcpy(out, c2 + 1, n);
            out[n] = '\0';
            return true;
        }
        line = eol ? eol + 1 : end;
    }
    return false;
}

/* `root` is /sys/fs/cgroup in production and a scratch directory in the unit
 * test, which is the only place the v1 layout can be exercised on a v2 host.
 * As for v2, a target's unreadable subtree is never the controller root's:
 * that would be the whole host. */
static bool cgroup_v1_file(const char* root, const char* controller, const char* path,
                           const char* leaf, bool target, char* out, size_t cap)
{
    const bool subtree = path[0] == '/' && path[1] != '\0';
    if (subtree)
    {
        snprintf(out, cap, "%s/%s%s/%s", root, controller, path, leaf);
        if (access(out, R_OK) == 0)
        {
            return true;
        }
    }
    if (target && (subtree || !path[0]))
    {
        out[0] = '\0';
        return false;
    }
    snprintf(out, cap, "%s/%s/%s", root, controller, leaf);
    return access(out, R_OK) == 0;
}

static int64_t cgroup_v1_int(const char* root, const char* controller, const char* path,
                             const char* leaf, bool target)
{
    char file[OVPC_CGROUP_FILE];
    char buf[128];
    if (!cgroup_v1_file(root, controller, path, leaf, target, file, sizeof file) ||
        !slurp(file, buf, sizeof buf))
    {
        return -1;
    }
    trim(buf, sizeof buf);
    char* end = buf;
    const long long v = strtoll(buf, &end, 10);
    /* Nothing numeric, a negative (v1's own "no quota" is -1), or v1's
     * spelling of "unlimited", a number near 2^63 rounded to the page size:
     * all of them mean "no figure", which -1 is everywhere in this record. */
    if (end == buf || v < 0 || v >= (1LL << 60))
    {
        return -1;
    }
    return v;
}

static void cgroup_v1_read_cpu(const char* proc_self_cgroup, size_t text_size, const char* root,
                               const char* cpu, ovpc_cgroup* out)
{
    /* The controller is mounted as "cpu,cpuacct" on most hosts with "cpu"
     * and "cpuacct" symlinked to it, and as two separate trees on some.
     * Try the name, then the combined mount. */
    const char* cpu_dirs[] = {"cpu", "cpu,cpuacct"};
    int64_t quota = -1;
    int64_t period = -1;
    for (size_t i = 0; i < sizeof cpu_dirs / sizeof cpu_dirs[0]; ++i)
    {
        quota = cgroup_v1_int(root, cpu_dirs[i], cpu, "cpu.cfs_quota_us", out->target_pid);
        period = cgroup_v1_int(root, cpu_dirs[i], cpu, "cpu.cfs_period_us", out->target_pid);
        if (quota >= 0)
        {
            break;
        }
    }
    if (quota > 0 && period > 0)
    {
        out->cpu_quota_cores = (double)quota / (double)period;
    }
    /* As for v2, an ancestor's quota binds too, walked from a visible cgroup. */
    for (size_t i = 0; i < sizeof cpu_dirs / sizeof cpu_dirs[0] && cpu[0] == '/' && cpu[1]; ++i)
    {
        char tree[512];
        char leaf[512 + OVPC_CGROUP_PATH];
        snprintf(tree, sizeof tree, "%s/%s", root, cpu_dirs[i]);
        snprintf(leaf, sizeof leaf, "%s%s", tree, cpu);
        if (access(leaf, F_OK) != 0) continue;
        const double inherited = path_quota(tree, cpu, true);
        if (inherited > 0.0 && (out->cpu_quota_cores <= 0.0 || inherited < out->cpu_quota_cores))
        {
            out->cpu_quota_cores = inherited;
        }
        break;
    }
    /* cpuacct usually shares the cpu hierarchy; ask for it by its own
     * name first in case it does not. */
    char acct[OVPC_CGROUP_PATH] = {0};
    const char* acct_path =
        ovpc_cgroup_v1_path(proc_self_cgroup, text_size, "cpuacct", sizeof "cpuacct" - 1,
                             acct, sizeof acct) ? acct : cpu;
    char usage[sizeof out->cpu_usage_file] = {0};
    if (cgroup_v1_file(root, "cpuacct", acct_path, "cpuacct.usage", out->target_pid, usage, sizeof usage) ||
        cgroup_v1_file(root, "cpu,cpuacct", acct_path, "cpuacct.usage", out->target_pid, usage, sizeof usage))
    {
        memcpy(out->cpu_usage_file, usage, sizeof usage);
        out->cpu_usage_is_ns = true;
    }
    else
    {
        out->cpu_usage_file[0] = '\0';
        out->cpu_usage_is_ns = false;
    }
}

void ovpc_cgroup_read_v1_at(const char* proc_self_cgroup, size_t text_size,
                            const char* root, ovpc_cgroup* result)
{
    if (!proc_self_cgroup || !root || !result)
    {
        return;
    }
    char cpu[OVPC_CGROUP_PATH] = {0};
    char mem[OVPC_CGROUP_PATH] = {0};
    char cpuset[OVPC_CGROUP_PATH] = {0};
    const bool has_cpu = ovpc_cgroup_v1_path(proc_self_cgroup, text_size, "cpu", sizeof "cpu" - 1,
                                            cpu, sizeof cpu);
    const bool has_mem = ovpc_cgroup_v1_path(proc_self_cgroup, text_size, "memory", sizeof "memory" - 1,
                                            mem, sizeof mem);
    const bool has_cpuset = ovpc_cgroup_v1_path(proc_self_cgroup, text_size, "cpuset", sizeof "cpuset" - 1,
                                               cpuset, sizeof cpuset);
    if (!has_cpu && !has_mem && !has_cpuset)
    {
        return;
    }
    /* Filled in a local and stored whole at the end. With -fsanitize=undefined
     * GCC otherwise follows the instrumented "pointer is null" path into the
     * snprintf below and rejects the build under -Werror=format-truncation. */
    ovpc_cgroup local = *result;
    ovpc_cgroup* out = &local;
    out->version = 1;
    /* The unified line is absent on a pure v1 host, so the record's path is
     * the one the limits were read from. */
    if (!out->path[0] || strcmp(out->path, "/") == 0)
    {
        const char* from = cpuset;
        if (has_mem)
        {
            from = mem;
        }
        else if (has_cpu)
        {
            from = cpu;
        }
        snprintf(out->path, sizeof out->path, "%s", from);
    }
    if (has_cpu)
    {
        cgroup_v1_read_cpu(proc_self_cgroup, text_size, root, cpu, out);
    }
    if (has_mem)
    {
        out->memory_max = cgroup_v1_int(root, "memory", mem, "memory.limit_in_bytes", out->target_pid);
        out->memory_current = cgroup_v1_int(root, "memory", mem, "memory.usage_in_bytes", out->target_pid);
        out->memory_peak = cgroup_v1_int(root, "memory", mem, "memory.max_usage_in_bytes", out->target_pid);
    }
    if (has_cpuset)
    {
        char file[OVPC_CGROUP_FILE];
        char buf[512];
        if ((cgroup_v1_file(root, "cpuset", cpuset, "cpuset.effective_cpus", out->target_pid, file, sizeof file) ||
             cgroup_v1_file(root, "cpuset", cpuset, "cpuset.cpus", out->target_pid, file, sizeof file)) &&
            slurp(file, buf, sizeof buf))
        {
            out->cpuset_cores = count_cpu_list(buf, sizeof buf);
        }
    }
    *result = local;
}

static void cgroup_read_proc_metadata(const char* buf, size_t text_size, ovpc_cgroup* out)
{
    /* cgroup v2 always has a single "0::<path>" line. */
    const char* p = strstr(buf, "0::");
    if (p)
    {
        p += 3;
        const size_t left = text_size - (size_t)(p - buf);
        const size_t len = ovpc_bounded_strlen(p, left);
        const char* e = memchr(p, '\n', len);
        size_t n = e ? (size_t)(e - p) : len;
        if (n >= sizeof out->path)
        {
            n = sizeof out->path - 1;
        }
        memcpy(out->path, p, n);
        out->path[n] = '\0';
    }
    if (strstr(buf, "docker"))
    {
        snprintf(out->runtime, sizeof out->runtime, "docker");
    }
    else if (strstr(buf, "kubepods"))
    {
        snprintf(out->runtime, sizeof out->runtime, "kubepods");
    }
    else if (strstr(buf, "containerd"))
    {
        snprintf(out->runtime, sizeof out->runtime, "containerd");
    }
    else if (strstr(buf, "lxc"))
    {
        snprintf(out->runtime, sizeof out->runtime, "lxc");
    }
}

/* A v2 cgroup's CPU quota in cores (-1 without one): its own cpu.max, or an
 * ancestor's tighter one -- a process in a pod's unlimited child cgroup (its
 * init.scope, say) shares the pod's quota. Ancestors are walked only from a
 * visible cgroup, for the reason cgroup_file gives. */
static double cgroup_v2_cpu_quota(const ovpc_cgroup* out)
{
    double cores = -1.0;
    char cpumax[128];
    char quota[64] = {0};
    long period = 0;
    if (cgroup_slurp(out, "cpu.max", cpumax, sizeof cpumax) &&
        sscanf(cpumax, "%63s %ld", quota, &period) == 2 && period > 0 && strcmp(quota, "max") != 0)
        cores = strtod(quota, NULL) / (double)period;
    char leaf[OVPC_CGROUP_FILE];
    snprintf(leaf, sizeof leaf, CGROUP_ROOT "%s", strcmp(out->path, "/") ? out->path : "");
    if (out->path[0] != '/' || access(leaf, F_OK) != 0) return cores;
    const double inherited = path_quota(CGROUP_ROOT, out->path, false);
    return inherited > 0.0 && (cores <= 0.0 || inherited < cores) ? inherited : cores;
}

static void cgroup_read_for(int target, ovpc_cgroup* out)
{
    memset(out, 0, sizeof *out);
    out->target_pid = target;
    out->cpu_quota_cores = -1.0;
    out->memory_max = out->memory_high = out->memory_peak = -1;
    out->memory_current = -1;
    out->cpuset_cores = -1;

    char buf[4096];
    char proc_cgroup[40] = "/proc/self/cgroup";
    if (target)
    {
        snprintf(proc_cgroup, sizeof proc_cgroup, "/proc/%d/cgroup", target);
    }
    const bool have_proc_cgroup = slurp(proc_cgroup, buf, sizeof buf);
    if (have_proc_cgroup)
    {
        cgroup_read_proc_metadata(buf, sizeof buf, out);
    }
    out->v2 = access(CGROUP_ROOT "/cgroup.controllers", F_OK) == 0;
    out->version = out->v2 ? 2 : 0;

    /* A cgroup namespace hides the runtime name from /proc/self/cgroup, so the
     * marker files and the environment are the second and third opinions. */
    /* The marker file and environment describe the caller, not a target. */
    const char* env = target ? NULL : getenv("container");
    if (!target && access("/.dockerenv", F_OK) == 0)
    {
        out->in_container = true;
        if (!out->runtime[0])
        {
            snprintf(out->runtime, sizeof out->runtime, "docker");
        }
    }
    else if (env && *env)
    {
        out->in_container = true;
        if (!out->runtime[0])
        {
            snprintf(out->runtime, sizeof out->runtime, "%s", env);
        }
    }
    else if (out->runtime[0])
    {
        out->in_container = true;
    }

    if (!out->v2)
    {
        if (have_proc_cgroup)
        {
            ovpc_cgroup_read_v1_at(buf, sizeof buf, CGROUP_ROOT, out);
        }
        return;
    }

    out->cpu_quota_cores = cgroup_v2_cpu_quota(out);
    out->memory_max = cgroup_int(out, "memory.max");
    out->memory_high = cgroup_int(out, "memory.high");
    out->memory_current = cgroup_int(out, "memory.current");
    out->memory_peak = cgroup_int(out, "memory.peak"); /* kernel >= 5.19 */
    out->cpuset_cores = cpuset_count(out);
    cgroup_file(out, "cpu.stat", out->cpu_usage_file, sizeof out->cpu_usage_file);
    out->cpu_usage_is_ns = false;
}

/* The subject's own record while it is still the recorded process; otherwise,
 * for a target that exited or whose PID was reused, the record taken when it
 * was set. Checked after the read, so a target that exits during it counts. */
void ovpc_cgroup_read(ovpc_cgroup* out)
{
    const int target = target_pid();
    cgroup_read_for(target, out);
    if (target && !target_current(target))
    {
        target_recorded(out, NULL, NULL);
    }
}

static int affinity_for(int target)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    return sched_getaffinity(target, sizeof set, &set) == 0 ? CPU_COUNT(&set) : 0;
}

int ovpc_affinity_cores(void)
{
    const int target = target_pid();
    int affinity = affinity_for(target);
    if (target && !target_current(target))
    {
        target_recorded(NULL, NULL, &affinity);
    }
    return affinity;
}

static double effective_cores_for(int target, const ovpc_cgroup* cg)
{
    /* Two independent limits, and the tighter one binds. A container with a
     * two core quota running a process pinned to one core can use one core,
     * not two; preferring the quota would report half the real utilisation.
     * The affinity mask already folds in cpuset.cpus as well as taskset. */
    double cores = (double)affinity_for(target);
    if (cores <= 0.0)
    {
        const long n = sysconf(_SC_NPROCESSORS_ONLN);
        cores = n > 0 ? (double)n : 1.0;
    }
    if (cg->cpu_quota_cores > 0.0 && cg->cpu_quota_cores < cores)
    {
        cores = cg->cpu_quota_cores;
    }
    return cores;
}

double ovpc_effective_cores(void)
{
    const int target = target_pid();
    ovpc_cgroup cg;
    cgroup_read_for(target, &cg);
    double cores = effective_cores_for(target, &cg);
    if (target && !target_current(target))
    {
        target_recorded(NULL, &cores, NULL);
    }
    return cores;
}

/* ---------------------------------------------------------- node capacity */
#define CAPACITY_DEPTH 32

/* The directories of cgroup `path` under the mount `root`, leaf first and the
 * mount root last: "/a/b" gives root/a/b, root/a, root. A path whose leaf is
 * not under this mount (another namespace's view of it) gives the root alone,
 * which is then the caller's own cgroup as the namespace shows it. */
static int capacity_dirs(const char* root, const char* path, char dirs[][OVPC_CGROUP_FILE], int cap)
{
    char rel[OVPC_CGROUP_PATH];
    snprintf(rel, sizeof rel, "%s", path && path[0] == '/' ? path : "/");
    int n = 0;
    char leaf[OVPC_CGROUP_FILE];
    snprintf(leaf, sizeof leaf, "%s%s", root, strcmp(rel, "/") ? rel : "");
    if (strcmp(rel, "/") != 0 && access(leaf, F_OK) != 0)
    {
        rel[1] = '\0';
    }
    for (;;)
    {
        if (n == cap - 1 && strcmp(rel, "/") != 0)
        {
            rel[1] = '\0'; /* deeper than the bound: keep the mount root */
        }
        snprintf(dirs[n++], OVPC_CGROUP_FILE, "%s%s", root, strcmp(rel, "/") ? rel : "");
        if (strcmp(rel, "/") == 0 || n == cap)
        {
            return n;
        }
        char* slash = strrchr(rel, '/');
        if (slash == rel)
        {
            rel[1] = '\0';
        }
        else if (slash)
        {
            *slash = '\0';
        }
    }
}

/* -1 when unlimited or unreadable. */
/* `dir`/`leaf` into `out`; false when it does not fit: a name cut short would
 * point at another file, so the caller reads nothing rather than that. */
static bool cgroup_join(char* out, size_t cap, const char* dir, const char* leaf)
{
    const int n = snprintf(out, cap, "%s/%s", dir, leaf);
    return n >= 0 && (size_t)n < cap;
}

static double capacity_quota(const char* dir, bool v1)
{
    char file[OVPC_CGROUP_FILE + 64];
    char buf[128];
    if (v1)
    {
        if (!cgroup_join(file, sizeof file, dir, "cpu.cfs_quota_us") || !slurp(file, buf, sizeof buf)) return -1.0;
        const double quota = strtod(buf, NULL);
        if (!cgroup_join(file, sizeof file, dir, "cpu.cfs_period_us") || !slurp(file, buf, sizeof buf)) return -1.0;
        const double period = strtod(buf, NULL);
        return quota > 0.0 && period > 0.0 ? quota / period : -1.0;
    }
    if (!cgroup_join(file, sizeof file, dir, "cpu.max") || !slurp(file, buf, sizeof buf)) return -1.0;
    char quota[64] = {0};
    long period = 0;
    if (sscanf(buf, "%63s %ld", quota, &period) == 2 && period > 0 && strcmp(quota, "max") != 0)
    {
        const double cores = strtod(quota, NULL) / (double)period;
        return cores > 0.0 ? cores : -1.0;
    }
    return -1.0;
}

static int64_t capacity_cpuset(const char* dir, bool v1)
{
    char file[OVPC_CGROUP_FILE + 64];
    char buf[1024];
    if (!cgroup_join(file, sizeof file, dir, v1 ? "cpuset.effective_cpus" : "cpuset.cpus.effective") ||
        !slurp(file, buf, sizeof buf))
    {
        return -1;
    }
    return count_cpu_list(buf, sizeof buf);
}

/* The tightest quota on the path from `path` up to the mount root; -1 when
 * none. Every ancestor's limit binds its descendants: a process in a pod's
 * unlimited child cgroup still shares the pod's quota. */
static double path_quota(const char* root, const char* path, bool v1)
{
    char dirs[CAPACITY_DEPTH][OVPC_CGROUP_FILE];
    const int n = capacity_dirs(root, path, dirs, CAPACITY_DEPTH);
    double tightest = -1.0;
    for (int i = 0; i < n; ++i)
    {
        const double quota = capacity_quota(dirs[i], v1);
        if (quota > 0.0 && (tightest < 0.0 || quota < tightest)) tightest = quota;
    }
    return tightest;
}

/* The cgroup tree holding the CPU limits and the process's path in it: v2's
 * unified path; v1's cpu controller tree, where cpuacct usually shares the
 * directory. False without either. */
static bool capacity_tree(const char* root, const char* proc_self_cgroup, size_t text_size,
                          char path[OVPC_CGROUP_PATH], char base[512], bool* v1)
{
    *v1 = false;
    const char* unified = strstr(proc_self_cgroup, "0::");
    snprintf(base, 512, "%s/cgroup.controllers", root);
    if (unified && access(base, F_OK) == 0)
    {
        const char* p = unified + 3;
        const size_t len = ovpc_bounded_strlen(p, text_size - (size_t)(p - proc_self_cgroup));
        const char* e = memchr(p, '\n', len);
        size_t n = e ? (size_t)(e - p) : len;
        if (n >= OVPC_CGROUP_PATH) n = OVPC_CGROUP_PATH - 1;
        memcpy(path, p, n);
        path[n] = '\0';
        snprintf(base, 512, "%s", root);
        return true;
    }
    if (!ovpc_cgroup_v1_path(proc_self_cgroup, text_size, "cpu", sizeof "cpu" - 1, path, OVPC_CGROUP_PATH)) return false;
    *v1 = true;
    snprintf(base, 512, "%s/cpu", root);
    if (access(base, F_OK) != 0) snprintf(base, 512, "%s/cpu,cpuacct", root);
    return true;
}

/* One directory's limit in cores (-1 without one) and its basis: its quota, or
 * its cpuset when tighter. A v1 cpuset is a separate tree whose usage cpuacct
 * cannot give. */
static double capacity_here(const char* dir, bool v1, const char** why)
{
    const double quota = capacity_quota(dir, v1);
    const int64_t cpuset = v1 ? -1 : capacity_cpuset(dir, false);
    double here = -1.0;
    *why = NULL;
    if (quota > 0.0)
    {
        here = quota;
        *why = "cgroup_cpu_max";
    }
    if (cpuset > 0 && (here < 0.0 || (double)cpuset < here))
    {
        here = (double)cpuset;
        *why = "cgroup_cpuset";
    }
    return here;
}

/* The directory whose limit binds, leaf to root (-1 when none is below the
 * logical cores); an equal limit further up wins, because that cgroup holds
 * every process the limit applies to. */
static int capacity_binding(char dirs[][OVPC_CGROUP_FILE], int n, bool v1, int logical, double* limit, const char** basis)
{
    int found = -1;
    for (int i = 0; i < n; ++i)
    {
        const char* why;
        const double here = capacity_here(dirs[i], v1, &why);
        if (here <= 0.0 || here >= (double)logical || (found >= 0 && here > *limit)) continue;
        found = i;
        *limit = here;
        *basis = why;
    }
    return found;
}

/* The binding cgroup's name under its tree and its usage file, when readable. */
static void capacity_usage(const char* root, const char* base, const char* dir, bool v1, ovpc_cpu_capacity* out)
{
    const size_t prefix = strnlen(base, 512);
    snprintf(out->cgroup, sizeof out->cgroup, "%s", dir[prefix] ? dir + prefix : "/");
    char file[OVPC_CGROUP_FILE + 64];
    if (!cgroup_join(file, sizeof file, dir, v1 ? "cpuacct.usage" : "cpu.stat")) return;
    if (v1 && access(file, R_OK) != 0)
    {
        const int n = snprintf(file, sizeof file, "%s/cpuacct%s/cpuacct.usage", root, strcmp(out->cgroup, "/") ? out->cgroup : "");
        if (n < 0 || (size_t)n >= sizeof file) return;
    }
    const size_t length = strnlen(file, sizeof file);
    if (access(file, R_OK) != 0 || length >= sizeof out->usage_file) return;
    memcpy(out->usage_file, file, length + 1);
    out->usage_is_ns = v1;
}

void ovpc_cpu_capacity_at(const char* root, const char* proc_self_cgroup, size_t text_size,
                          int logical, int affinity, ovpc_cpu_capacity* out)
{
    if (!out) return;
    memset(out, 0, sizeof *out);
    out->logical_cores = logical;
    out->cores = logical > 0 ? (double)logical : 1.0;
    out->basis = "logical_cores";
    if (!root || !proc_self_cgroup) return;

    char path[OVPC_CGROUP_PATH] = {0};
    char base[512];
    bool v1;
    if (capacity_tree(root, proc_self_cgroup, text_size, path, base, &v1))
    {
        char dirs[CAPACITY_DEPTH][OVPC_CGROUP_FILE];
        const int n = capacity_dirs(base, path, dirs, CAPACITY_DEPTH);
        double limit = 0.0;
        const char* basis = NULL;
        const int found = capacity_binding(dirs, n, v1, logical, &limit, &basis);
        if (found >= 0)
        {
            out->cores = limit;
            out->basis = basis;
            capacity_usage(root, base, dirs[found], v1, out);
            return;
        }
    }
    if (affinity > 0 && affinity < logical)
    {
        out->cores = (double)affinity;
        out->basis = "sched_getaffinity";
    }
}

void ovpc_cpu_capacity_read(ovpc_cpu_capacity* out)
{
    char buf[4096];
    const long logical = sysconf(_SC_NPROCESSORS_ONLN);
    if (!slurp("/proc/self/cgroup", buf, sizeof buf)) buf[0] = '\0';
    ovpc_cpu_capacity_at(CGROUP_ROOT, buf, sizeof buf, logical > 0 ? (int)logical : 1, affinity_for(0), out);
}

/* ------------------------------------------------------------ os / memory */
static void os_release_field(const char* text, size_t text_size, const char* key, size_t key_len,
                              char* out, size_t cap)
{
    char raw[256];
    if (!field_after(text, text_size, key, key_len, '=', raw, sizeof raw))
    {
        return;
    }
    /* Values are optionally double quoted. */
    char* v = raw;
    const size_t n = ovpc_bounded_strlen(raw, sizeof raw);
    if (n >= 2 && v[0] == '"' && v[n - 1] == '"')
    {
        v[n - 1] = '\0';
        v++;
    }
    snprintf(out, cap, "%s", v);
}

void ovpc_osinfo_read(ovpc_osinfo* out)
{
    memset(out, 0, sizeof *out);
    char buf[8192];
    if (slurp("/etc/os-release", buf, sizeof buf) || slurp("/usr/lib/os-release", buf, sizeof buf))
    {
        struct
        {
            const char* key;
            size_t key_len;
            char* dst;
            size_t cap;
        } want[] = {
            {"ID", sizeof "ID" - 1, out->id, sizeof out->id},
            {"VERSION_ID", sizeof "VERSION_ID" - 1, out->version_id, sizeof out->version_id},
            {"PRETTY_NAME", sizeof "PRETTY_NAME" - 1, out->pretty, sizeof out->pretty},
        };
        for (size_t i = 0; i < sizeof want / sizeof want[0]; ++i)
        {
            os_release_field(buf, sizeof buf, want[i].key, want[i].key_len, want[i].dst, want[i].cap);
        }
    }
    struct utsname u;
    if (uname(&u) == 0)
    {
        snprintf(out->kernel, sizeof out->kernel, "%s", u.release);
        snprintf(out->arch, sizeof out->arch, "%s", u.machine);
        snprintf(out->hostname, sizeof out->hostname, "%s", u.nodename);
    }
    if (slurp("/proc/sys/kernel/random/boot_id", buf, sizeof buf))
    {
        trim(buf, sizeof buf);
        /* A boot id is 36 characters. The precision states the bound, which
         * is what GCC 13's -Wformat-truncation wants to see when the source
         * is an 8 KiB buffer and the destination is not. */
        snprintf(out->boot_id, sizeof out->boot_id, "%.*s", (int)sizeof out->boot_id - 1, buf);
    }
    if (slurp("/proc/uptime", buf, sizeof buf))
    {
        out->uptime_s = strtod(buf, NULL);
    }
}

void ovpc_meminfo_read(ovpc_meminfo* out)
{
    memset(out, 0, sizeof *out);
    char buf[8192];
    if (!slurp("/proc/meminfo", buf, sizeof buf))
    {
        return;
    }
    struct
    {
        const char* key;
        size_t key_len;
        uint64_t* dst;
        uint64_t scale;
    } want[] = {
        {"MemTotal", sizeof "MemTotal" - 1, &out->total, 1024},
        {"MemAvailable", sizeof "MemAvailable" - 1, &out->available, 1024},
        {"MemFree", sizeof "MemFree" - 1, &out->free, 1024},
        {"SwapTotal", sizeof "SwapTotal" - 1, &out->swap_total, 1024},
        {"HugePages_Total", sizeof "HugePages_Total" - 1, &out->hugepages_total, 1},
    };
    for (size_t i = 0; i < sizeof want / sizeof want[0]; ++i)
    {
        char raw[64];
        if (field_after(buf, sizeof buf, want[i].key, want[i].key_len, ':', raw, sizeof raw))
        {
            *want[i].dst = strtoull(raw, NULL, 10) * want[i].scale;
            if (want[i].dst == &out->available)
            {
                out->has_available = true;
            }
        }
    }
}

/* ------------------------------------------------------------ process cpu */
typedef struct
{
    double prev_proc_t;
    double prev_cg_t;
    double prev_proc_s;
    double prev_cg_s;
    uint64_t prev_sys_busy;
    uint64_t prev_sys_total;
    bool has_prev_proc;
    bool has_prev_sys;
    bool has_prev_cg;
    double prev_node_t;
    double prev_node_s;
    uint64_t prev_node_busy;
    uint64_t prev_node_total;
    bool has_prev_node;
} ovpc_proc_rates;

struct ovpc_proc_sampler
{
    pid_t pid;
    held statm;
    held stat;
    held status;
    held io;
    held sys_stat;
    held cg_cpu_stat;
    /* The node's usage: its limiting cgroup's accounting file, or /proc/stat
     * (every CPU, or the allowed ones when only the affinity mask limits). */
    held node_stat;
    bool node_cgroup;
    bool node_usage_is_ns;
    bool node_subset;
    double node_cores;
    cpu_set_t node_cpus;
    char* node_buf;
    size_t node_buf_cap;
    long clk_tck;
    long page_size;
    double cores;
    bool cg_usage_is_ns; /* cpuacct.usage (v1) rather than cpu.stat usage_usec (v2) */
    /* Held descriptors are shared; query and recording intervals are not. */
    ovpc_proc_rates rates[2];
};

/* The node is where the collector runs, whichever process it observes. */
static void proc_open_node(ovpc_proc_sampler* p)
{
    ovpc_cpu_capacity capacity;
    ovpc_cpu_capacity_read(&capacity);
    p->node_cores = capacity.cores;
    if (capacity.cgroup[0])
    {
        /* No usage file: the node's usage is unavailable, never the machine's. */
        p->node_cgroup = true;
        p->node_usage_is_ns = capacity.usage_is_ns;
        if (capacity.usage_file[0]) held_open(&p->node_stat, capacity.usage_file, 1024);
        return;
    }
    p->node_subset = strcmp(capacity.basis, "sched_getaffinity") == 0;
    CPU_ZERO(&p->node_cpus);
    if (p->node_subset && sched_getaffinity(0, sizeof p->node_cpus, &p->node_cpus) != 0) p->node_subset = false;
    /* The per-CPU lines follow the aggregate one; the interrupt counts after
     * them are never read. */
    p->node_buf_cap = p->node_subset ? 65536 : 8192;
    p->node_buf = (char*)malloc(p->node_buf_cap);
    if (p->node_buf) held_open(&p->node_stat, "/proc/stat", p->node_buf_cap);
}

ovpc_proc_sampler* ovpc_proc_open(void)
{
    return ovpc_proc_open_selected(OVPC_SOURCE_PROC);
}

ovpc_proc_sampler* ovpc_proc_open_selected(unsigned int sources)
{
    if (!(sources & OVPC_SOURCE_PROC)) return NULL;
    ovpc_proc_sampler* p = (ovpc_proc_sampler*)calloc(1, sizeof *p);
    if (!p)
    {
        return NULL;
    }
    p->pid = ovpc_proc_subject();
    p->clk_tck = sysconf(_SC_CLK_TCK);
    p->page_size = sysconf(_SC_PAGESIZE);
    /* Only CPU ratios need the cgroup/affinity denominator. */
    p->cores = (sources & (OVPC_SOURCE_PROC_STAT | OVPC_SOURCE_CG_STAT))
        ? ovpc_effective_cores() : 1.0;
    p->statm.fd = p->stat.fd = p->status.fd = p->io.fd = p->sys_stat.fd = p->cg_cpu_stat.fd = -1;
    p->node_stat.fd = -1;

    char path[512];
    snprintf(path, sizeof path, "/proc/%d/statm", (int)p->pid);
    if (sources & OVPC_SOURCE_STATM) held_open(&p->statm, path, 256);
    snprintf(path, sizeof path, "/proc/%d/stat", (int)p->pid);
    if (sources & OVPC_SOURCE_PROC_STAT) held_open(&p->stat, path, 2048);
    snprintf(path, sizeof path, "/proc/%d/status", (int)p->pid);
    if (sources & OVPC_SOURCE_STATUS) held_open(&p->status, path, 4096);
    /* /proc/<pid>/io is unreadable when the process is not ours. */
    snprintf(path, sizeof path, "/proc/%d/io", (int)p->pid);
    if (sources & OVPC_SOURCE_IO) held_open(&p->io, path, 512);
    if (sources & OVPC_SOURCE_SYS_STAT) held_open(&p->sys_stat, "/proc/stat", 8192);

    if (sources & OVPC_SOURCE_CG_STAT)
    {
        ovpc_cgroup cg;
        ovpc_cgroup_read(&cg);
        if (cg.cpu_usage_file[0])
        {
            held_open(&p->cg_cpu_stat, cg.cpu_usage_file, 1024);
            p->cg_usage_is_ns = cg.cpu_usage_is_ns;
        }
    }
    if (sources & OVPC_SOURCE_NODE_STAT) proc_open_node(p);
    return p;
}

void ovpc_proc_close(ovpc_proc_sampler* p)
{
    if (!p)
    {
        return;
    }
    held_close(&p->statm);
    held_close(&p->stat);
    held_close(&p->status);
    held_close(&p->io);
    held_close(&p->sys_stat);
    held_close(&p->cg_cpu_stat);
    held_close(&p->node_stat);
    free(p->node_buf);
    free(p);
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

void ovpc_proc_reset_rates(ovpc_proc_sampler* p)
{
    if (p) memset(&p->rates[0], 0, sizeof p->rates[0]);
}

static void proc_parse_rss(const char* buf, long page_size, ovpc_proc_sample* out)
{
    /* field 1 is resident pages, cheaper than parsing status. */
    const char* q = strchr(buf, ' ');
    if (!q)
    {
        return;
    }
    while (*q == ' ' || *q == '\t') ++q;
    char* end = NULL;
    errno = 0;
    const uint64_t pages = strtoull(q, &end, 10);
    const uint64_t bytes_per_page = (uint64_t)page_size;
    if (end != q && q[0] != '-' && errno != ERANGE &&
        (*end == '\0' || *end == ' ' || *end == '\t' || *end == '\n' || *end == '\r') &&
        bytes_per_page && pages <= UINT64_MAX / bytes_per_page)
    {
        out->rss_bytes = pages * bytes_per_page;
        out->has_rss = true;
    }
}

static int proc_stat_fields(char* buf, long long* values, int cap)
{
    /* comm can contain spaces and parentheses; split on the last ") ". */
    const char* close = strrchr(buf, ')');
    if (!close || close[1] != ' ')
    {
        return 0;
    }
    const size_t offset = (size_t)(close - buf) + 2; /* skip ") " */
    int got = 0;
    char* save = NULL;
    /* Tokenization writes into the caller's mutable scratch buffer. */
    const char* tok = strtok_r(buf + offset, " ", &save);
    while (tok && got < cap)
    {
        values[got++] = strtoll(tok, NULL, 10);
        tok = strtok_r(NULL, " ", &save);
    }
    return got;
}

static bool proc_parse_cpu_seconds(char* buf, long clk_tck, ovpc_proc_sample* out)
{
    /* proc(5) numbers fields from 1, and this tokeniser starts at
     * `state`, which is field 3. So field N sits at index N - 3:
     * utime is field 14 -> index 11, stime is field 15 -> index 12.
     * Taking 12 and 13 instead reads stime and cutime, and a
     * user-space busy loop then reports a utilisation of zero. */
    enum
    {
        UTIME = 14 - 3,
        STIME = 15 - 3,
        /* Reaped children only, which is what the kernel offers and
         * what getrusage(RUSAGE_CHILDREN) reports too. A benchmark
         * that renders in worker processes has most of its CPU here. */
        CUTIME = 16 - 3,
        CSTIME = 17 - 3
    };
    long long v[16];
    const int got = proc_stat_fields(buf, v, 16);
    if (got > STIME)
    {
        out->cpu_user_seconds = (double)v[UTIME] / (double)clk_tck;
        out->cpu_system_seconds = (double)v[STIME] / (double)clk_tck;
        out->has_cpu_seconds = true;
    }
    if (got > CSTIME)
    {
        out->cpu_children_user_seconds = (double)v[CUTIME] / (double)clk_tck;
        out->cpu_children_system_seconds = (double)v[CSTIME] / (double)clk_tck;
        out->has_cpu_children = true;
    }
    return got > STIME;
}

static bool proc_parse_system_cpu(const char* buf, uint64_t* busy, uint64_t* total)
{
    if (strncmp(buf, "cpu ", 4) != 0)
    {
        return false;
    }
    uint64_t f[10] = {0};
    int got = 0;
    const char* q = buf + 4;
    while (got < 10)
    {
        char* end = NULL;
        const unsigned long long x = strtoull(q, &end, 10);
        if (end == q)
        {
            break;
        }
        f[got++] = x;
        q = end;
    }
    if (got < 5)
    {
        return false;
    }
    uint64_t sum = 0;
    /* guest and guest_nice (fields 9/10) are included in user/nice already. */
    for (int i = 0; i < got && i < 8; ++i)
    {
        sum += f[i];
    }
    /* idle is field 4, iowait field 5 (0-based 3 and 4). iowait is
     * time the CPU was free, so it is not busy time. */
    *total = sum;
    *busy = sum - f[3] - f[4];
    return true;
}

static bool proc_parse_cgroup_cpu(const char* buf, size_t text_size, bool usage_is_ns, double* seconds)
{
    if (usage_is_ns)
    {
        /* cpuacct.usage is one number: nanoseconds for the whole cgroup. */
        *seconds = strtod(buf, NULL) / 1e9;
        return true;
    }
    char raw[64];
    if (!field_after(buf, text_size, "usage_usec", sizeof "usage_usec" - 1, ' ', raw, sizeof raw))
    {
        return false;
    }
    *seconds = strtod(raw, NULL) / 1e6;
    return true;
}

static void proc_update_process_ratio(ovpc_proc_rates* rate, double now, double cores,
                                       double proc_s, ovpc_proc_sample* out)
{
    const double dt = now - rate->prev_proc_t;
    if (rate->has_prev_proc && dt > 0.0)
    {
        out->cpu_process_ratio = (proc_s - rate->prev_proc_s) / (dt * cores);
        out->has_cpu = true;
    }
    rate->prev_proc_t = now;
    rate->prev_proc_s = proc_s;
    rate->has_prev_proc = true;
}

static void proc_update_cgroup_ratio(ovpc_proc_rates* rate, double now, double cores,
                                      double cg_s, ovpc_proc_sample* out)
{
    const double dt = now - rate->prev_cg_t;
    if (rate->has_prev_cg && dt > 0.0)
    {
        out->cpu_cgroup_ratio = (cg_s - rate->prev_cg_s) / (dt * cores);
        out->has_cgroup_cpu = true;
    }
    rate->prev_cg_t = now;
    rate->prev_cg_s = cg_s;
    rate->has_prev_cg = true;
}

static void proc_update_system_ratio(ovpc_proc_rates* rate, uint64_t busy, uint64_t total,
                                      ovpc_proc_sample* out)
{
    const double delta = (double)(total - rate->prev_sys_total);
    if (rate->has_prev_sys && delta > 0.0)
    {
        out->cpu_system_ratio = (double)(busy - rate->prev_sys_busy) / delta;
        out->has_system_cpu = true;
    }
    rate->prev_sys_busy = busy;
    rate->prev_sys_total = total;
    rate->has_prev_sys = true;
}

/* One "cpuN" line's busy and total jiffies (its fields after the name); false
 * with fewer than the five that define idle and iowait. */
static bool proc_cpu_line(const char* fields, uint64_t* busy, uint64_t* total)
{
    uint64_t f[10] = {0};
    int got = 0;
    for (const char* q = fields; got < 10;)
    {
        char* stop = NULL;
        const unsigned long long x = strtoull(q, &stop, 10);
        if (stop == q) break;
        f[got++] = x;
        q = stop;
    }
    if (got < 5) return false;
    uint64_t sum = 0;
    /* guest and guest_nice are included in user/nice already. */
    for (int i = 0; i < got && i < 8; ++i) sum += f[i];
    *total = sum;
    *busy = sum - f[3] - f[4];
    return true;
}

/* Busy and total jiffies of the allowed CPUs' "cpuN" lines. */
static bool proc_parse_cpu_subset(const char* buf, const cpu_set_t* cpus, uint64_t* busy, uint64_t* total)
{
    *busy = *total = 0;
    bool any = false;
    for (const char* line = buf; line && strncmp(line, "cpu", 3) == 0;)
    {
        const char* next = strchr(line, '\n');
        char* end = NULL;
        const long cpu = strtol(line + 3, &end, 10);
        uint64_t line_busy = 0;
        uint64_t line_total = 0;
        if (end != line + 3 && cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET((int)cpu, cpus) &&
            proc_cpu_line(end, &line_busy, &line_total))
        {
            *busy += line_busy;
            *total += line_total;
            any = true;
        }
        line = next ? next + 1 : NULL;
    }
    return any;
}

static void proc_read_node(ovpc_proc_sampler* p, ovpc_proc_rates* rate, double now, ovpc_proc_sample* out)
{
    if (p->node_cgroup)
    {
        char buf[1024];
        double seconds = 0.0;
        if (held_read(&p->node_stat, buf, sizeof buf) <= 0 ||
            !proc_parse_cgroup_cpu(buf, sizeof buf, p->node_usage_is_ns, &seconds)) return;
        const double dt = now - rate->prev_node_t;
        if (rate->has_prev_node && dt > 0.0 && p->node_cores > 0.0)
        {
            out->cpu_node_ratio = (seconds - rate->prev_node_s) / (dt * p->node_cores);
            out->has_node_cpu = true;
        }
        rate->prev_node_t = now;
        rate->prev_node_s = seconds;
        rate->has_prev_node = true;
        return;
    }
    uint64_t busy = 0;
    uint64_t total = 0;
    if (!p->node_buf || held_read(&p->node_stat, p->node_buf, p->node_buf_cap) <= 0) return;
    bool have;
    if (p->node_subset)
    {
        const char* first = strchr(p->node_buf, '\n'); /* The per-CPU lines follow the aggregate one. */
        have = proc_parse_cpu_subset(first ? first + 1 : "", &p->node_cpus, &busy, &total);
    }
    else
    {
        have = proc_parse_system_cpu(p->node_buf, &busy, &total);
    }
    if (!have) return;
    const double delta = (double)(total - rate->prev_node_total);
    if (rate->has_prev_node && delta > 0.0)
    {
        out->cpu_node_ratio = (double)(busy - rate->prev_node_busy) / delta;
        out->has_node_cpu = true;
    }
    rate->prev_node_busy = busy;
    rate->prev_node_total = total;
    rate->has_prev_node = true;
}

static void proc_parse_io(const char* buf, size_t text_size, ovpc_proc_sample* out)
{
    static const struct
    {
        const char* key;
        size_t key_len;
    } keys[4] = {
        {"read_bytes", sizeof "read_bytes" - 1},
        {"write_bytes", sizeof "write_bytes" - 1},
        {"rchar", sizeof "rchar" - 1},
        {"wchar", sizeof "wchar" - 1},
    };
    for (int i = 0; i < 4; ++i)
    {
        char raw[64];
        if (field_after(buf, text_size, keys[i].key, keys[i].key_len, ':', raw, sizeof raw))
        {
            char* end = NULL;
            errno = 0;
            const unsigned long long value = strtoull(raw, &end, 10);
            if (end != raw && !*end && raw[0] != '-' && errno != ERANGE)
            {
                out->io[i] = value;
                out->io_valid[i] = out->has_io = true;
            }
        }
    }
}

void ovpc_proc_read_selected_query(ovpc_proc_sampler* p, double now, unsigned int sources,
                                   bool process_ratio, bool cgroup_ratio, bool query,
                                   ovpc_proc_sample* out)
{
    memset(out, 0, sizeof *out);
    out->cpu_cgroup_ratio = -1.0;
    if (!p)
    {
        return;
    }
    ovpc_proc_rates* rate = &p->rates[query ? 1 : 0];
    char buf[8192];

    if ((sources & OVPC_SOURCE_STATM) && held_read(&p->statm, buf, sizeof buf) > 0)
    {
        proc_parse_rss(buf, p->page_size, out);
    }

    double proc_s = 0.0;
    bool have_proc = false;
    if ((sources & OVPC_SOURCE_PROC_STAT) && held_read(&p->stat, buf, sizeof buf) > 0)
    {
        have_proc = proc_parse_cpu_seconds(buf, p->clk_tck, out);
        proc_s = out->cpu_user_seconds + out->cpu_system_seconds;
    }

    uint64_t sys_busy = 0;
    uint64_t sys_total = 0;
    bool have_sys = false;
    if ((sources & OVPC_SOURCE_SYS_STAT) && held_read(&p->sys_stat, buf, sizeof buf) > 0)
    {
        have_sys = proc_parse_system_cpu(buf, &sys_busy, &sys_total);
    }

    double cg_s = 0.0;
    bool have_cg = false;
    if ((sources & OVPC_SOURCE_CG_STAT) && held_read(&p->cg_cpu_stat, buf, sizeof buf) > 0)
    {
        have_cg = proc_parse_cgroup_cpu(buf, sizeof buf, p->cg_usage_is_ns, &cg_s);
    }

    /* A shared stat read for a fast cumulative counter must not shorten a
     * slower utilization metric's integration interval. Each ratio advances
     * its own baseline only when that output is due and the read succeeds. */
    if (process_ratio && have_proc)
    {
        proc_update_process_ratio(rate, now, p->cores, proc_s, out);
    }
    if (cgroup_ratio && have_cg)
    {
        proc_update_cgroup_ratio(rate, now, p->cores, cg_s, out);
    }
    if (have_sys)
    {
        proc_update_system_ratio(rate, sys_busy, sys_total, out);
    }
    if (sources & OVPC_SOURCE_NODE_STAT)
    {
        proc_read_node(p, rate, now, out);
    }

    if ((sources & OVPC_SOURCE_IO) && held_read(&p->io, buf, sizeof buf) > 0)
    {
        proc_parse_io(buf, sizeof buf, out);
    }
}

void ovpc_proc_memory_detail(const ovpc_proc_sampler* p, uint64_t out[4], bool present[4])
{
    (void)ovpc_proc_status_read(p, out, present, false);
}

/* Memory detail and Threads share /proc/<pid>/status. Parse one read when
 * either family is due; callers decide which returned values to record. */
int ovpc_proc_status_read(const ovpc_proc_sampler* p, uint64_t out[4], bool present[4], bool want_threads)
{
    static const struct
    {
        const char* key;
        size_t key_len;
    } keys[4] = {
        {"RssAnon", sizeof "RssAnon" - 1},
        {"RssFile", sizeof "RssFile" - 1},
        {"RssShmem", sizeof "RssShmem" - 1},
        {"VmHWM", sizeof "VmHWM" - 1},
    };
    for (int i = 0; i < 4; ++i)
    {
        out[i] = 0;
        present[i] = false;
    }
    if (!p)
    {
        return -1;
    }
    char buf[8192];
    if (held_read(&p->status, buf, sizeof buf) <= 0)
    {
        return -1;
    }
    for (int i = 0; i < 4; ++i)
    {
        char raw[64];
        if (field_after(buf, sizeof buf, keys[i].key, keys[i].key_len, ':', raw, sizeof raw))
        {
            out[i] = strtoull(raw, NULL, 10) * 1024;
            present[i] = true;
        }
    }
    if (!want_threads) return -1;
    char raw[32];
    if (!field_after(buf, sizeof buf, "Threads", sizeof "Threads" - 1, ':', raw, sizeof raw)) return -1;
    const long n = strtol(raw, NULL, 10);
    return n > 0 && n < 1000000 ? (int)n : -1;
}

int ovpc_proc_thread_count(const ovpc_proc_sampler* p)
{
    if (!p)
    {
        return -1;
    }
    char buf[8192];
    if (held_read(&p->status, buf, sizeof buf) <= 0)
    {
        return -1;
    }
    char raw[32];
    if (!field_after(buf, sizeof buf, "Threads", sizeof "Threads" - 1, ':', raw, sizeof raw))
    {
        return -1;
    }
    const long n = strtol(raw, NULL, 10);
    return n > 0 && n < 1000000 ? (int)n : -1;
}

bool ovpc_proc_start_time(double* realtime_s, double* since_boot_s)
{
    char stat[4096];
    char path[32] = "/proc/self/stat";
    const int target = target_pid();
    if (target)
    {
        snprintf(path, sizeof path, "/proc/%d/stat", target);
    }
    if (!slurp(path, stat, sizeof stat))
    {
        return false;
    }
    /* comm may contain spaces and parentheses; every field after it is
     * numeric, so parse from the last ')' onward. starttime is field 22, the
     * 20th field after comm. */
    const char* p = strrchr(stat, ')');
    if (!p)
    {
        return false;
    }
    p++;
    unsigned long long start_ticks = 0;
    for (int field = 3; field <= 22; ++field)
    {
        while (*p == ' ')
        {
            p++;
        }
        if (!*p)
        {
            return false;
        }
        if (field == 22)
        {
            char* end = NULL;
            start_ticks = strtoull(p, &end, 10);
            if (end == p)
            {
                return false;
            }
            break;
        }
        while (*p && *p != ' ')
        {
            p++;
        }
    }
    const long clk_tck = sysconf(_SC_CLK_TCK);
    if (clk_tck <= 0)
    {
        return false;
    }
    /* btime follows the per-CPU and interrupt rows. On large hosts it lies
     * beyond 16 KiB, so a fixed whole-file buffer silently loses the anchor.
     * Stream through bounded chunks; continuation chunks of numeric rows
     * cannot be mistaken for the btime label. This runs once at startup. */
    FILE* sysstat = fopen("/proc/stat", "r");
    if (!sysstat)
    {
        return false;
    }
    char line[256];
    double btime = 0.0;
    while (fgets(line, sizeof line, sysstat))
    {
        if (sscanf(line, "btime %lf", &btime) == 1)
        {
            break;
        }
    }
    fclose(sysstat);
    if (!(btime > 0.0))
    {
        return false;
    }
    const double since_boot = (double)start_ticks / (double)clk_tck;
    if (since_boot_s)
    {
        *since_boot_s = since_boot;
    }
    if (realtime_s)
    {
        *realtime_s = btime + since_boot;
    }
    return true;
}

/* ----------------------------------------------------------- process tree */
/* Bounded: a tree this wide is not a benchmark harness, and the walk must stay
 * cheap enough to run at a window boundary on the caller's thread. */
#define TREE_MAX_PIDS 256

struct ovpc_tree_sampler
{
    pthread_mutex_t lock; /* refresh and read come from different threads */
    pid_t root;
    long page_size;
    int count;
    pid_t pids[TREE_MAX_PIDS];
    held statm[TREE_MAX_PIDS];
    /* A member vanished; the next read refreshes first. Atomic because the
     * sampler sets it while a session boundary on another thread reads it. */
    atomic_bool stale;
};

static bool tree_has(const pid_t* pids, int count, pid_t pid)
{
    for (int i = 0; i < count; ++i)
    {
        if (pids[i] == pid)
        {
            return true;
        }
    }
    return false;
}

/* Children of every thread of `pid`, appended to `pids`. Children are listed
 * under the thread that forked them, so every task directory is read, not
 * only the main thread's. */
static void tree_children_of(pid_t pid, pid_t* pids, int* count)
{
    char path[64];
    snprintf(path, sizeof path, "/proc/%d/task", (int)pid);
    DIR* tasks = opendir(path);
    if (!tasks)
    {
        return;
    }
    struct dirent* e;
    while ((e = readdir(tasks)) != NULL && *count < TREE_MAX_PIDS)
    {
        if (e->d_name[0] < '0' || e->d_name[0] > '9')
        {
            continue;
        }
        /* Sized for the longest d_name, so -Wformat-truncation has nothing
         * to say and a long name cannot become a different path. */
        char cpath[NAME_MAX + 48];
        snprintf(cpath, sizeof cpath, "/proc/%d/task/%s/children", (int)pid, e->d_name);
        /* A thread with thousands of children overflows this; the first 4 KiB
         * of pids are still counted, which is the bounded answer, not none. */
        char buf[4096];
        if (!slurp(cpath, buf, sizeof buf))
        {
            continue;
        }
        const char* q = buf;
        while (*count < TREE_MAX_PIDS)
        {
            char* end = NULL;
            const long v = strtol(q, &end, 10);
            if (end == q)
            {
                break;
            }
            q = end;
            if (v > 0 && !tree_has(pids, *count, (pid_t)v))
            {
                pids[(*count)++] = (pid_t)v;
            }
        }
    }
    closedir(tasks);
}

ovpc_tree_sampler* ovpc_tree_open(void)
{
    ovpc_tree_sampler* t = (ovpc_tree_sampler*)calloc(1, sizeof *t);
    if (!t)
    {
        return NULL;
    }
    pthread_mutex_init(&t->lock, NULL);
    t->root = ovpc_proc_subject();
    t->page_size = sysconf(_SC_PAGESIZE);
    ovpc_tree_refresh(t);
    return t;
}

void ovpc_tree_close(ovpc_tree_sampler* t)
{
    if (!t)
    {
        return;
    }
    for (int i = 0; i < t->count; ++i)
    {
        held_close(&t->statm[i]);
    }
    pthread_mutex_destroy(&t->lock);
    free(t);
}

void ovpc_tree_refresh(ovpc_tree_sampler* t)
{
    if (!t)
    {
        return;
    }
    /* Breadth first from the root: the array doubles as the queue. */
    pid_t found[TREE_MAX_PIDS];
    int count = 0;
    found[count++] = t->root;
    int next_pid = 0;
    while (next_pid < count && count < TREE_MAX_PIDS)
    {
        tree_children_of(found[next_pid], found, &count);
        ++next_pid;
    }

    pthread_mutex_lock(&t->lock);
    /* Keep the descriptor of a pid that is still here, open one for a
     * newcomer, close one whose process is gone. A held descriptor is what
     * makes the per-tick read cheap; reopening all of them each second would
     * cost more than the discovery walk. */
    held next[TREE_MAX_PIDS];
    for (int i = 0; i < count; ++i)
    {
        next[i].fd = -1;
        next[i].size = 0;
        for (int j = 0; j < t->count; ++j)
        {
            if (t->pids[j] == found[i] && t->statm[j].fd >= 0)
            {
                next[i] = t->statm[j];
                t->statm[j].fd = -1;
                break;
            }
        }
        if (next[i].fd < 0)
        {
            char path[64];
            snprintf(path, sizeof path, "/proc/%d/statm", (int)found[i]);
            held_open(&next[i], path, 256);
        }
    }
    for (int j = 0; j < t->count; ++j)
    {
        held_close(&t->statm[j]);
    }
    memcpy(t->pids, found, (size_t)count * sizeof found[0]);
    memcpy(t->statm, next, (size_t)count * sizeof next[0]);
    t->count = count;
    atomic_store_explicit(&t->stale, false, memory_order_relaxed);
    pthread_mutex_unlock(&t->lock);
}

bool ovpc_tree_read(ovpc_tree_sampler* t, uint64_t* rss_bytes, int* processes)
{
    if (!t)
    {
        return false;
    }
    if (atomic_load_explicit(&t->stale, memory_order_relaxed))
    {
        ovpc_tree_refresh(t);
    }
    pthread_mutex_lock(&t->lock);
    uint64_t total = 0;
    int seen = 0;
    bool root_seen = false;
    for (int i = 0; i < t->count; ++i)
    {
        char buf[256];
        if (held_read(&t->statm[i], buf, sizeof buf) <= 0)
        {
            /* Exited. The descriptor stays valid but reads nothing. */
            atomic_store_explicit(&t->stale, true, memory_order_relaxed);
            continue;
        }
        const char* q = strchr(buf, ' ');
        if (!q)
        {
            continue;
        }
        total += strtoull(q + 1, NULL, 10) * (uint64_t)t->page_size;
        seen++;
        root_seen = root_seen || t->pids[i] == t->root;
    }
    pthread_mutex_unlock(&t->lock);
    if (!root_seen)
    {
        return false;
    }
    *rss_bytes = total;
    *processes = seen;
    return true;
}

/* ------------------------------------------------------------------- freq */
struct ovpc_freq_sampler
{
    int count;
    held* files;
    /* Fallback when cpufreq is not exposed, which is most VMs: the "cpu MHz"
     * lines of /proc/cpuinfo. On a VM they may be the nominal clock rather
     * than a live one; the hardware record says which source was used. */
    held cpuinfo;
    char* scratch;
    size_t scratch_cap;
};

int ovpc_cpuinfo_mhz(const char* text, double* per_core, int cap, double* lo, double* mean,
                     double* hi)
{
    int seen = 0;
    double mn = 1e30;
    double mx = -1e30;
    double sum = 0.0;
    for (const char* line = text; line && *line;)
    {
        const char* eol = strchr(line, '\n');
        const char* next = eol ? eol + 1 : NULL;
        const char* colon = strncmp(line, "cpu MHz", 7) == 0 ? strchr(line, ':') : NULL;
        if (!colon || (eol && colon > eol))
        {
            line = next;
            continue;
        }
        line = next;
        const double mhz = strtod(colon + 1, NULL);
        if (!(mhz > 0.0))
        {
            continue;
        }
        if (per_core && seen < cap)
        {
            per_core[seen] = mhz;
        }
        if (mhz < mn)
        {
            mn = mhz;
        }
        if (mhz > mx)
        {
            mx = mhz;
        }
        sum += mhz;
        seen++;
    }
    if (seen)
    {
        *lo = mn;
        *hi = mx;
        *mean = sum / seen;
    }
    return seen;
}

/* OVPC_CPU_FREQ_SOURCE=cpufreq|cpuinfo|none pins the clock source. A test
 * seam first -- the cpuinfo path is otherwise reachable only on a VM -- and
 * an operator's way out where a hypervisor publishes a cpufreq that lies.
 * Anything else, including unset, means "the best one available". */
static const char* freq_forced_source(void)
{
    const char* v = getenv("OVPC_CPU_FREQ_SOURCE");
    if (v && (strcmp(v, "cpufreq") == 0 || strcmp(v, "cpuinfo") == 0 || strcmp(v, "none") == 0))
    {
        return v;
    }
    return NULL;
}

static bool cpuinfo_has_mhz(void)
{
    FILE* f = fopen("/proc/cpuinfo", "r");
    if (!f)
    {
        return false;
    }
    bool found = false;
    char line[512];
    while (!found && fgets(line, sizeof line, f))
    {
        found = strncmp(line, "cpu MHz", 7) == 0;
    }
    fclose(f);
    return found;
}

const char* ovpc_freq_probe_source(void)
{
    const char* forced = freq_forced_source();
    if ((!forced || strcmp(forced, "cpufreq") == 0) &&
        access("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", R_OK) == 0)
    {
        return "cpufreq";
    }
    if ((!forced || strcmp(forced, "cpuinfo") == 0) && cpuinfo_has_mhz())
    {
        return "cpuinfo";
    }
    return "none";
}

ovpc_freq_sampler* ovpc_freq_open(void)
{
    ovpc_freq_sampler* f = (ovpc_freq_sampler*)calloc(1, sizeof *f);
    if (!f)
    {
        return NULL;
    }
    /* Before any early return: a zero fd here would read as "cpuinfo in use"
     * and close stdin on teardown. */
    f->cpuinfo.fd = -1;
    const long n = sysconf(_SC_NPROCESSORS_CONF);
    if (n <= 0 || n > 65536)
    {
        return f;
    }
    f->files = (held*)calloc((size_t)n, sizeof *f->files);
    if (!f->files)
    {
        return f;
    }
    const char* forced = freq_forced_source();
    const bool want_sysfs = !forced || strcmp(forced, "cpufreq") == 0;
    const bool want_cpuinfo = !forced || strcmp(forced, "cpuinfo") == 0;
    for (long i = 0; want_sysfs && i < n; ++i)
    {
        char path[128];
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%ld/cpufreq/scaling_cur_freq", i);
        if (held_open(&f->files[f->count], path, 32))
        {
            f->count++;
        }
    }
    if (f->count == 0 && want_cpuinfo)
    {
        /* 1 KiB per core is generous for x86; the buffer grows if a read
         * fills it, so a large box is not silently undercounted. */
        f->scratch_cap = (size_t)n * 2048 + 4096;
        f->scratch = (char*)malloc(f->scratch_cap);
        if (f->scratch && held_open(&f->cpuinfo, "/proc/cpuinfo", f->scratch_cap) &&
            held_read(&f->cpuinfo, f->scratch, f->scratch_cap) > 0)
        {
            double lo;
            double mean;
            double hi;
            f->count = ovpc_cpuinfo_mhz(f->scratch, NULL, 0, &lo, &mean, &hi);
            if (f->count > (int)n)
            {
                f->count = (int)n;
            }
        }
        if (f->count == 0)
        {
            held_close(&f->cpuinfo);
            free(f->scratch);
            f->scratch = NULL;
            f->scratch_cap = 0;
        }
    }
    return f;
}

const char* ovpc_freq_source(const ovpc_freq_sampler* f)
{
    if (!f || f->count == 0)
    {
        return "none";
    }
    return f->cpuinfo.fd >= 0 ? "cpuinfo" : "cpufreq";
}

void ovpc_freq_close(ovpc_freq_sampler* f)
{
    if (!f)
    {
        return;
    }
    if (f->cpuinfo.fd < 0)
    {
        for (int i = 0; i < f->count; ++i)
        {
            held_close(&f->files[i]);
        }
    }
    held_close(&f->cpuinfo);
    free(f->scratch);
    free(f->files);
    free(f);
}

int ovpc_freq_count(const ovpc_freq_sampler* f)
{
    return f ? f->count : 0;
}

bool ovpc_freq_read(ovpc_freq_sampler* f, double* lo, double* mean, double* hi, double* per_core)
{
    if (!f || f->count == 0)
    {
        return false;
    }
    if (f->cpuinfo.fd >= 0)
    {
        if (!f->scratch || f->scratch_cap < 2)
        {
            return false;
        }
        const ssize_t got = held_read(&f->cpuinfo, f->scratch, f->scratch_cap);
        if (got <= 0)
        {
            return false;
        }
        if ((size_t)got + 1 >= f->scratch_cap)
        {
            /* Filled the buffer: grow for next time, use what we have now. */
            char* bigger = (char*)realloc(f->scratch, f->scratch_cap * 2);
            if (bigger)
            {
                f->scratch = bigger;
                f->scratch_cap *= 2;
            }
        }
        return ovpc_cpuinfo_mhz(f->scratch, per_core, f->count, lo, mean, hi) > 0;
    }
    double mn = 1e30;
    double mx = -1e30;
    double sum = 0.0;
    int seen = 0;
    for (int i = 0; i < f->count; ++i)
    {
        char buf[32];
        if (held_read(&f->files[i], buf, sizeof buf) <= 0)
        {
            continue;
        }
        const double mhz = strtod(buf, NULL) / 1000.0;
        if (per_core)
        {
            per_core[i] = mhz;
        }
        if (mhz < mn)
        {
            mn = mhz;
        }
        if (mhz > mx)
        {
            mx = mhz;
        }
        sum += mhz;
        seen++;
    }
    if (!seen)
    {
        return false;
    }
    *lo = mn;
    *hi = mx;
    *mean = sum / seen;
    return true;
}


/* Direct read of /proc/self/stat, independent of the sampler. Opens and closes
 * per call: this runs twice per measurement, not ten times a second, so a
 * cached descriptor would buy nothing and add teardown ordering to worry about.
 */
ovpc_result_t ovpc_read_cpu_seconds(double* user, double* system, double* children_user,
                                    double* children_system)
{
    ovpc_result_t r;
    r.status = OVPC_API_ERROR_IO;

    FILE* f = fopen("/proc/self/stat", "re");
    if (!f)
    {
        return r;
    }
    char buf[2048];
    const size_t n = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    if (n == 0)
    {
        return r;
    }
    buf[n] = '\0';

    enum
    {
        UTIME = 14 - 3,
        STIME = 15 - 3,
        CUTIME = 16 - 3,
        CSTIME = 17 - 3
    };
    long long v[20];
    const int got = proc_stat_fields(buf, v, 20);
    if (got <= CSTIME)
    {
        return r;
    }

    const double tck = (double)sysconf(_SC_CLK_TCK);
    if (user)
    {
        *user = (double)v[UTIME] / tck;
    }
    if (system)
    {
        *system = (double)v[STIME] / tck;
    }
    if (children_user)
    {
        *children_user = (double)v[CUTIME] / tck;
    }
    if (children_system)
    {
        *children_system = (double)v[CSTIME] / tck;
    }
    r.status = OVPC_API_SUCCESS;
    return r;
}
