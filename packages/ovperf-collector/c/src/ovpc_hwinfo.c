/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 *
 * The hardware and capability record.
 *
 * The capability block is not decoration. Support is probed at runtime, so
 * when a metric quietly disappears three months from now this is the only
 * record of what the box could do on the day the run happened -- and
 * `gpu_utilization_source` in particular is what distinguishes "the GPU was
 * idle" from "this GPU has no GPM and nobody noticed".
 */

#define _GNU_SOURCE

#include "ovpc_internal.h"

#ifndef _WIN32
#include <sched.h>
#include <unistd.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void key(ovpc_buf* b, const char* k, bool* first)
{
    if (!*first)
    {
        ovpc_buf_putc(b, ',');
    }
    *first = false;
    ovpc_buf_json_str(b, k);
    ovpc_buf_putc(b, ':');
}

static void kv_str(ovpc_buf* b, const char* k, const char* v, bool* first)
{
    key(b, k, first);
    if (v && *v)
    {
        ovpc_buf_json_str(b, v);
    }
    else
    {
        ovpc_buf_literal(b, "null");
    }
}

static void kv_num(ovpc_buf* b, const char* k, double v, bool* first)
{
    key(b, k, first);
    ovpc_buf_json_num(b, v);
}

static void kv_i64(ovpc_buf* b, const char* k, int64_t v, bool* first)
{
    key(b, k, first);
    ovpc_buf_int64(b, v);
}

/* A negative value means "the kernel says unlimited", which is not the same
 * fact as zero and must not serialise as one. */
static void kv_limit(ovpc_buf* b, const char* k, int64_t v, bool* first)
{
    key(b, k, first);
    if (v < 0)
    {
        ovpc_buf_literal(b, "null");
    }
    else
    {
        ovpc_buf_int64(b, v);
    }
}

static void kv_bool(ovpc_buf* b, const char* k, bool v, bool* first)
{
    key(b, k, first);
    ovpc_buf_json_bool(b, v);
}

/* ------------------------------------------------------------------- cpu */
#ifdef _WIN32
void ovpc_windows_cpu_json(ovpc_buf* b);
void ovpc_windows_capability_json(ovpc_buf* b);
#define cpu_object ovpc_windows_cpu_json
#elif defined(__APPLE__)
void ovpc_macos_cpu_json(ovpc_buf* b);
void ovpc_macos_capability_json(ovpc_buf* b);
#define cpu_object ovpc_macos_cpu_json
#else
static void terminate_line(char* text, size_t capacity)
{
    if (!capacity)
    {
        return;
    }
    size_t length = 0;
    while (length < capacity - 1 && text[length] && text[length] != '\n')
    {
        ++length;
    }
    text[length] = '\0';
}

static void cpu_model_from_line(const char* line, char* model, size_t capacity)
{
    const char* value = strchr(line, ':');
    if (!value)
    {
        return;
    }
    ++value;
    if (*value == ' ' || *value == '\t')
    {
        ++value;
    }
    snprintf(model, capacity, "%s", value);
    terminate_line(model, capacity);
}

static void count_cpu_id(const char* line, unsigned char* seen, size_t capacity, long* count)
{
    const char* value = strchr(line, ':');
    if (!value)
    {
        return;
    }
    const long id = strtol(value + 1, NULL, 10);
    if (id >= 0 && id < (long)capacity && !seen[id])
    {
        seen[id] = 1;
        ++*count;
    }
}

static void read_cpuinfo(char* model, size_t capacity, long* physical, long* sockets)
{
    FILE* f = fopen("/proc/cpuinfo", "r");
    if (!f)
    {
        return;
    }
    /* core id and physical id repeat per logical CPU; the distinct counts
     * are the physical core and socket counts. Bitsets keep that O(1) in
     * memory for any plausible id range. */
    unsigned char core_seen[4096] = {0};
    unsigned char pkg_seen[256] = {0};
    char line[512];
    while (fgets(line, sizeof line, f))
    {
        if (!model[0] && strncmp(line, "model name", 10) == 0)
        {
            cpu_model_from_line(line, model, capacity);
        }
        else if (strncmp(line, "core id", 7) == 0)
        {
            count_cpu_id(line, core_seen, sizeof core_seen, physical);
        }
        else if (strncmp(line, "physical id", 11) == 0)
        {
            count_cpu_id(line, pkg_seen, sizeof pkg_seen, sockets);
        }
    }
    fclose(f);
}

static void cpu_object(ovpc_buf* b)
{
    char model[192] = {0};
    char governor[64] = {0};
    long physical = 0;
    long sockets = 0;

    read_cpuinfo(model, sizeof model, &physical, &sockets);
    /* core id is per socket, so distinct ids counted once undercount a
     * multi-socket box by the socket factor. */
    if (sockets > 1)
    {
        physical *= sockets;
    }
    /* A VM that reports one core id per socket makes the product overshoot;
     * a physical core count above the logical one is never right. */
    const long logical = sysconf(_SC_NPROCESSORS_ONLN);
    if (logical > 0 && physical > logical)
    {
        physical = logical;
    }
    /* arm64 /proc/cpuinfo has neither "core id" nor "model name": Grace, Tegra
     * and the Jetson line all report zero cores and an empty model through the
     * x86 parse above. No SMT is the rule on those parts, so one core per
     * logical CPU is the right count, and the device tree names the board. */
    if (physical == 0 && logical > 0)
    {
        physical = logical;
    }
    if (!model[0])
    {
        FILE* f = fopen("/sys/firmware/devicetree/base/model", "r");
        if (f)
        {
            const size_t n = fread(model, 1, sizeof model - 1, f);
            model[n] = '\0';
            terminate_line(model, sizeof model);
            fclose(f);
        }
    }

    FILE* f = fopen("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", "r");
    if (f)
    {
        if (fgets(governor, sizeof governor, f))
        {
            terminate_line(governor, sizeof governor);
        }
        fclose(f);
    }

    /* The observed process's mask: a target's, recorded if it has exited. */
    const int affinity = ovpc_affinity_cores();

    bool first = true;
    ovpc_buf_putc(b, '{');
    kv_str(b, "model", model, &first);
    kv_i64(b, "logical_cores", logical, &first);
    kv_i64(b, "physical_cores", physical, &first);
    kv_i64(b, "sockets", sockets ? sockets : 1, &first);
    kv_i64(b, "affinity_cores", affinity, &first);
    /* The denominator every utilisation ratio in this run was divided by. */
    kv_num(b, "effective_cores", ovpc_effective_cores(), &first);
    kv_str(b, "governor", governor, &first);
    /* The node the collector runs on: what cpu.node.utilization_ratio is a
     * ratio of. In a pod with a CPU quota that is the quota, not the machine. */
    ovpc_cpu_capacity capacity;
    ovpc_cpu_capacity_read(&capacity);
    key(b, "node", &first);
    bool node_first = true;
    ovpc_buf_putc(b, '{');
    kv_num(b, "capacity_cores", capacity.cores, &node_first);
    kv_str(b, "capacity_basis", capacity.basis, &node_first);
    kv_str(b, "cgroup", capacity.cgroup[0] ? capacity.cgroup : NULL, &node_first);
    kv_i64(b, "logical_cores", capacity.logical_cores, &node_first);
    ovpc_buf_putc(b, '}');
    ovpc_buf_putc(b, '}');
}
#endif

/* ------------------------------------------------------------------- gpus */
static const char* util_source_name(ovpc_gpu_util_source s)
{
    switch (s)
    {
    case OVPC_GPU_UTIL_GPM: return "gpm";
    case OVPC_GPU_UTIL_RATES: return "utilization_rates";
#ifdef __APPLE__
    case OVPC_GPU_UTIL_IOREPORT: return OVPC_IOREPORT_SOURCE;
#endif
    default: return "none";
    }
}

static void gpu_telemetry_object(ovpc_buf* b, const ovpc_gpu_device* d)
{
    ovpc_buf_putc(b, '{');
    bool telemetry_first = true;
    if (d->telemetry.reasons_selected)
    {
        kv_i64(b, "supported_reasons_status", d->telemetry.supported_reasons_status, &telemetry_first);
        key(b, "supported_reasons_mask", &telemetry_first);
        if (d->telemetry.supported_reasons_status == 0)
            ovpc_buf_uint64(b, d->telemetry.supported_reasons_mask);
        else ovpc_buf_literal(b, "null");
    }
    if (d->telemetry.temperature_selected)
    {
        kv_i64(b, "gpu_max_temperature_status", d->telemetry.gpu_max_temperature_status, &telemetry_first);
        kv_limit(b, "gpu_max_operating_temperature_c",
                 d->telemetry.gpu_max_temperature_status == 0 ? (int64_t)d->telemetry.gpu_max_temperature : -1, &telemetry_first);
    }
    if (d->telemetry.memory_temperature_selected)
    {
        kv_i64(b, "memory_max_temperature_status", d->telemetry.memory_max_temperature_status, &telemetry_first);
        kv_limit(b, "memory_max_operating_temperature_c",
                 d->telemetry.memory_max_temperature_status == 0 ? (int64_t)d->telemetry.memory_max_temperature : -1, &telemetry_first);
    }
    ovpc_buf_putc(b, '}');
}

static void gpu_object(ovpc_buf* b, const ovpc_gpu_device* d)
{
    bool first = true;
    ovpc_buf_putc(b, '{');
    kv_i64(b, "index", d->index, &first);
    kv_str(b, "pci_bus_id", d->pci_id, &first);
    kv_str(b, "name", d->name, &first);
    kv_str(b, "uuid", d->uuid, &first);
    kv_str(b, "driver_model", d->driver_model, &first);
#ifdef __APPLE__
    /* Unified memory: an Apple GPU has no dedicated memory total. */
    kv_limit(b, "total_memory_bytes", d->total_memory ? (int64_t)d->total_memory : -1, &first);
#else
    kv_i64(b, "total_memory_bytes", (int64_t)d->total_memory, &first);
#endif
    key(b, "compute_capability", &first);
    if (d->cc_major >= 0)
    {
        ovpc_buf_putc(b, '"');
        ovpc_buf_int64(b, d->cc_major);
        ovpc_buf_putc(b, '.');
        ovpc_buf_int64(b, d->cc_minor);
        ovpc_buf_putc(b, '"');
    }
    else
    {
        ovpc_buf_literal(b, "null");
    }
    kv_limit(b, "pcie_gen", d->pcie_gen, &first);
    kv_limit(b, "pcie_width", d->pcie_width, &first);
    kv_limit(b, "persistence_mode", d->persistence_mode, &first);
    kv_limit(b, "accounting_mode", d->accounting_mode, &first);
    if (d->gpm_support_known)
        kv_bool(b, "gpm_supported", d->gpm, &first);
    else
    {
        key(b, "gpm_supported", &first);
        ovpc_buf_literal(b, "null");
    }
    kv_str(b, "utilization_source", util_source_name(d->util_source), &first);
    kv_limit(b, "nvml_utilization_status", d->utilization.status, &first);
    kv_str(b, "nvml_utilization_error",
           d->utilization.error[0] ? d->utilization.error : NULL, &first);
    if (d->telemetry.enabled)
    {
        key(b, "gpu_telemetry", &first);
        gpu_telemetry_object(b, d);
    }
    kv_i64(b, "mig_mode", d->mig.mode, &first);
    key(b, "mig_instances", &first);
    ovpc_buf_putc(b, '[');
    for (int j = 0; j < d->mig.count; ++j)
    {
        if (j) ovpc_buf_putc(b, ',');
        ovpc_buf_literal(b, "{\"gi\":");
        ovpc_buf_uint64(b, d->mig.gi[j]);
        ovpc_buf_literal(b, ",\"ci\":");
        ovpc_buf_uint64(b, d->mig.ci[j]);
        ovpc_buf_literal(b, ",\"index\":");
        ovpc_buf_uint64(b, d->mig.index[j]);
        ovpc_buf_literal(b, ",\"uuid\":");
        if (d->mig.uuid[j][0]) ovpc_buf_json_str(b, d->mig.uuid[j]);
        else ovpc_buf_literal(b, "null");
        ovpc_buf_literal(b, ",\"total_memory_bytes\":");
        ovpc_buf_uint64(b, d->mig.total_memory[j]);
        /* Its memory series: <series_prefix>.memory.used_bytes. */
        ovpc_buf_literal(b, ",\"series_prefix\":");
        char prefix[sizeof d->series_id + 24];
        snprintf(prefix, sizeof prefix, "gpu.%s.mig%u", d->series_id, d->mig.index[j]);
        ovpc_buf_json_str(b, prefix);
        ovpc_buf_putc(b, '}');
    }
    ovpc_buf_putc(b, ']');
    ovpc_buf_putc(b, '}');
}

static void gpu_array(ovpc_buf* b, const ovpc_gpu* g)
{
    ovpc_buf_putc(b, '[');
    for (int i = 0; i < ovpc_gpu_count(g); ++i)
    {
        if (i) ovpc_buf_putc(b, ',');
        gpu_object(b, ovpc_gpu_device_at(g, i));
    }
    ovpc_buf_putc(b, ']');
}

/* ------------------------------------------------------------------ entry */
/* Run identity the hardware cannot report: what kind of machine the run is
 * on and which CI job started it. Every field is an environment variable
 * the job sets, and an unset one is omitted rather than written as null, so a
 * laptop run carries no empty CI scaffolding.
 *
 * The keys machine_kind, machine_os and platform_type are stable names: a
 * consumer that groups or joins run documents on them depends on the exact
 * spelling, so they are not to be renamed. */
static const char* platform_type(void)
{
    /* OVPC_PLATFORM_TYPE, or one of its older spellings when it is unset. The
     * first one set decides, and set but empty records nothing. Windows
     * removes a variable set to an empty string, so there an empty value
     * counts as unset and the next name is read. */
    static const char* const names[] = {"OVPC_PLATFORM_TYPE", "OMNIPERF_PLATFORM_TYPE", "PLATFORM_TYPE"};
    for (size_t i = 0; i < sizeof names / sizeof names[0]; ++i)
    {
        const char* v = getenv(names[i]);
        if (v) return *v ? v : NULL;
    }
    return NULL;
}

static void provenance_object(ovpc_buf* b, const ovpc_gpu* g)
{
    static const struct
    {
        const char* key;
        const char* env;
    } fields[] = {
        {"machine_kind", "MACHINE_KIND"},
        {"machine_os", "MACHINE_OS"},
        {"machine_driver", "MACHINE_DRIVER"},
        {"ci_project_path", "CI_PROJECT_PATH"},
        {"ci_pipeline_id", "CI_PIPELINE_ID"},
        {"ci_job_id", "CI_JOB_ID"},
        {"ci_job_name", "CI_JOB_NAME"},
        {"ci_commit_sha", "CI_COMMIT_SHA"},
        {"ci_commit_branch", "CI_COMMIT_REF_NAME"},
        {"ci_runner_description", "CI_RUNNER_DESCRIPTION"},
        /* One process per GPU is how Isaac Lab trains (torchrun sets these).
         * Without them, N documents from one job are indistinguishable except
         * by pid, and a reader cannot tell which GPU in the gpus array was
         * this process's. */
        {"rank", "RANK"},
        {"local_rank", "LOCAL_RANK"},
        {"world_size", "WORLD_SIZE"},
        {"cuda_visible_devices", "CUDA_VISIBLE_DEVICES"},
        {"nvidia_visible_devices", "NVIDIA_VISIBLE_DEVICES"},
    };

    bool f2 = true;
    ovpc_buf_putc(b, '{');
    const char* platform = platform_type();
    if (platform)
    {
        kv_str(b, "platform_type", platform, &f2);
    }
    for (size_t i = 0; i < sizeof fields / sizeof fields[0]; ++i)
    {
        const char* v = getenv(fields[i].env);
        if (v && (*v || !strcmp(fields[i].env, "CUDA_VISIBLE_DEVICES") ||
                  !strcmp(fields[i].env, "NVIDIA_VISIBLE_DEVICES")))
        {
            kv_str(b, fields[i].key, v, &f2);
        }
    }
    /* Stored explicitly because a consumer filtering on GPU count should not
     * have to parse the gpus array to get it. */
    kv_i64(b, "gpu_count", ovpc_gpu_count(g), &f2);
    ovpc_buf_putc(b, '}');
}

static void os_object(ovpc_buf* b, const ovpc_osinfo* os)
{
    bool f2 = true;
    ovpc_buf_putc(b, '{');
    kv_str(b, "id", os->id, &f2);
    kv_str(b, "version_id", os->version_id, &f2);
    kv_str(b, "pretty_name", os->pretty, &f2);
    kv_str(b, "kernel", os->kernel, &f2);
    kv_str(b, "arch", os->arch, &f2);
    kv_str(b, "hostname", os->hostname, &f2);
    kv_str(b, "boot_id", os->boot_id, &f2);
    kv_num(b, "uptime_s", os->uptime_s, &f2);
    ovpc_buf_putc(b, '}');
}

static void memory_object(ovpc_buf* b, const ovpc_meminfo* mem, const ovpc_cgroup* cg)
{
    bool f2 = true;
    ovpc_buf_putc(b, '{');
#ifdef _WIN32
    kv_limit(b, "total_bytes", mem->has_available ? (int64_t)mem->total : -1, &f2);
#else
    kv_i64(b, "total_bytes", (int64_t)mem->total, &f2);
#endif
    /* MemAvailable, not MemFree: the kernel's own estimate of what a new
     * allocation can get without swapping. MemFree excludes reclaimable
     * page cache and reads far too low on any box that has done work. */
    key(b, "available_bytes", &f2);
    if (mem->has_available)
    {
        ovpc_buf_uint64(b, mem->available);
    }
    else
    {
        ovpc_buf_literal(b, "null");
    }
#ifdef _WIN32
    /* Available physical memory is measured, but the Windows source does
     * not provide Linux MemFree, swap capacity or hugepage counts. */
    kv_str(b, "free_bytes", NULL, &f2);
    kv_str(b, "swap_total_bytes", NULL, &f2);
    kv_str(b, "hugepages_total", NULL, &f2);
#elif defined(__APPLE__)
    /* Free pages come from the same VM statistics as available memory.
     * Darwin swap files grow on demand, so no swap capacity exists, and
     * there is no hugepage pool. */
    kv_limit(b, "free_bytes", mem->has_available ? (int64_t)mem->free : -1, &f2);
    kv_str(b, "swap_total_bytes", NULL, &f2);
    kv_str(b, "hugepages_total", NULL, &f2);
#else
    kv_i64(b, "free_bytes", (int64_t)mem->free, &f2);
    kv_i64(b, "swap_total_bytes", (int64_t)mem->swap_total, &f2);
    kv_i64(b, "hugepages_total", (int64_t)mem->hugepages_total, &f2);
#endif

    /* /proc/meminfo is not namespaced, so the two fields above report the
     * host even inside a 1 GiB container. These two answer the question a
     * consumer is actually asking -- how much memory may this process use,
     * and how much of it is left -- in both environments. */
    int64_t limit = (int64_t)mem->total;
    int64_t usable = mem->has_available ? (int64_t)mem->available : (int64_t)mem->free;
    if (cg->memory_max > 0)
    {
        limit = cg->memory_max;
        const int64_t headroom =
            cg->memory_current >= 0 ? cg->memory_max - cg->memory_current : cg->memory_max;
        if (headroom < usable)
        {
            usable = headroom < 0 ? 0 : headroom;
        }
    }
#ifdef _WIN32
    kv_limit(b, "effective_limit_bytes", mem->has_available ? limit : -1, &f2);
    kv_limit(b, "effective_available_bytes", mem->has_available ? usable : -1, &f2);
#elif defined(__APPLE__)
    /* Without the VM statistics nothing says how much is left. */
    kv_i64(b, "effective_limit_bytes", limit, &f2);
    kv_limit(b, "effective_available_bytes", mem->has_available ? usable : -1, &f2);
#else
    kv_i64(b, "effective_limit_bytes", limit, &f2);
    kv_i64(b, "effective_available_bytes", usable, &f2);
#endif
    ovpc_buf_putc(b, '}');
}

static void container_object(ovpc_buf* b, const ovpc_cgroup* cg)
{
    bool f2 = true;
    ovpc_buf_putc(b, '{');
#ifdef _WIN32
    kv_str(b, "in_container", NULL, &f2); /* Windows container detection is not probed. */
#else
    kv_bool(b, "in_container", cg->in_container, &f2);
#endif
    kv_str(b, "runtime", cg->runtime, &f2);
    kv_bool(b, "cgroup_v2", cg->v2, &f2);
    /* 2, 1 (legacy hierarchies: quota from cpu.cfs_quota_us, limit from
     * memory.limit_in_bytes) or 0 when neither is mounted. */
    kv_i64(b, "cgroup_version", cg->version, &f2);
    kv_str(b, "cgroup_path", cg->path, &f2);
    key(b, "cpu_max_cores", &f2);
    if (cg->cpu_quota_cores > 0.0)
    {
        ovpc_buf_json_num(b, cg->cpu_quota_cores);
    }
    else
    {
        ovpc_buf_literal(b, "null");
    }
    kv_limit(b, "cpuset_cores", cg->cpuset_cores, &f2);
    kv_limit(b, "memory_max_bytes", cg->memory_max, &f2);
    kv_limit(b, "memory_high_bytes", cg->memory_high, &f2);
    kv_limit(b, "memory_current_bytes", cg->memory_current, &f2);
    /* memory.peak needs kernel >= 5.19; Ubuntu 22.04 GA ships 5.15. */
    kv_limit(b, "memory_peak_bytes", cg->memory_peak, &f2);
    ovpc_buf_putc(b, '}');
}

static void software_object(ovpc_buf* b, const ovpc_gpu* g)
{
    bool f2 = true;
    ovpc_buf_putc(b, '{');
    kv_str(b, "ovperf_collector", ovpc_version(), &f2);
    kv_str(b, "driver", ovpc_gpu_available(g) ? ovpc_gpu_driver(g) : NULL, &f2);
    kv_str(b, "nvml", ovpc_gpu_available(g) ? ovpc_gpu_nvml_version(g) : NULL, &f2);
    ovpc_buf_putc(b, '}');
}

static void capability_object(ovpc_buf* b, const ovpc_gpu* g, const ovpc_cgroup* cg)
{
    bool any_gpm = false;
    ovpc_gpu_util_source src = OVPC_GPU_UTIL_NONE;
    for (int i = 0; i < ovpc_gpu_count(g); ++i)
    {
        const ovpc_gpu_device* d = ovpc_gpu_device_at(g, i);
        any_gpm = any_gpm || d->gpm;
        if (src == OVPC_GPU_UTIL_NONE)
        {
            src = d->util_source;
        }
    }
#ifndef __APPLE__ /* the procfs and affinity probes below are Linux's */
#ifndef _WIN32
    /* Probe the sampler's parser, not just permissions on /proc/<pid>/io:
     * a readable file need not expose both storage and transfer counters. */
    ovpc_proc_sampler* proc = ovpc_proc_open_selected(OVPC_SOURCE_IO);
    ovpc_proc_sample proc_sample;
    ovpc_proc_read_selected(proc, 0.0, OVPC_SOURCE_IO, false, false, &proc_sample);
    ovpc_proc_close(proc);
    uint64_t total;
    uint64_t idle;
    const bool has_system_cpu = ovpc_read_system_cpu(&total, &idle).status == OVPC_API_SUCCESS;
    const char* allowance_source = NULL;
    /* Match ovpc_effective_cores(): affinity already includes cpuset,
     * and any quota is an additional upper bound, never a replacement. */
    if (ovpc_affinity_cores() > 0)
        allowance_source = cg->cpu_quota_cores > 0.0
            ? "sched_getaffinity+cgroup_quota" : "sched_getaffinity";
    else if (sysconf(_SC_NPROCESSORS_ONLN) > 0)
        allowance_source = cg->cpu_quota_cores > 0.0
            ? "online_cpu_count+cgroup_quota" : "online_cpu_count";
    /* If neither probe works, the sampler's one-core fallback is an
     * assumption, so it cannot establish a measured allowance source. */
    /* CONFIG_PROC_CHILDREN. Without it the tree series reports only this
     * process, and a consumer should know that before trusting it. */
    char children_path[64];
    snprintf(children_path, sizeof children_path, "/proc/%d/task/%d/children", (int)getpid(),
             (int)getpid());
#endif
#endif

    bool f2 = true;
    ovpc_buf_putc(b, '{');
#ifdef __APPLE__
    /* The Apple GPU backend is IOKit; NVML itself never exists here. */
    kv_bool(b, "nvml", false, &f2);
    kv_str(b, "nvml_error", "NVML is not available on macOS", &f2);
#else
    kv_bool(b, "nvml", ovpc_gpu_available(g), &f2);
    kv_str(b, "nvml_error", ovpc_gpu_available(g) ? NULL : ovpc_gpu_error(g), &f2);
#endif
    kv_str(b, "gpu_discovery", ovpc_gpu_discovery(g), &f2);
    kv_str(b, "gpu_discovery_error", g && ovpc_gpu_error(g)[0] ? ovpc_gpu_error(g) : NULL, &f2);
    kv_bool(b, "gpm", any_gpm, &f2);
    kv_str(b, "gpu_utilization_source", util_source_name(src), &f2);
    /* Where the clock series comes from. cpufreq is the live governor
     * value; on a VM it is usually absent and /proc/cpuinfo "cpu MHz"
     * stands in, which there may be the nominal clock. A reader of the
     * frequency series should know which it is looking at. Same probe
     * the sampler uses to choose, so the record cannot disagree with it. */
    const char* freq_source = ovpc_freq_probe_source();
    kv_bool(b, "cpu_frequency", strcmp(freq_source, "none") != 0, &f2);
    kv_str(b, "cpu_frequency_source", freq_source, &f2);
#ifdef _WIN32
    ovpc_windows_capability_json(b);
#elif defined(__APPLE__)
    ovpc_macos_capability_json(b);
#else
    kv_bool(b, "process_io", proc_sample.has_io, &f2);
    kv_bool(b, "process_tree", access(children_path, R_OK) == 0, &f2);
    kv_str(b, "process_io_source", proc_sample.has_io ? "procfs" : NULL, &f2);
    kv_bool(b, "process_io_storage_bytes", proc_sample.io_valid[0] && proc_sample.io_valid[1], &f2);
    kv_bool(b, "process_io_transfer_bytes", proc_sample.io_valid[2] && proc_sample.io_valid[3], &f2);
    kv_bool(b, "system_cpu", has_system_cpu, &f2);
    kv_str(b, "process_cpu_allowance_source", allowance_source, &f2);
    kv_str(b, "job_object_limits", NULL, &f2);
#endif
    kv_bool(b, "cgroup_limits", cg->version != 0, &f2);
    kv_bool(b, "nvtx", ovpc_nvtx_enabled() != 0, &f2);
    ovpc_buf_putc(b, '}');
}

void ovpc_hwinfo_json(ovpc_buf* b, const ovpc_gpu* g, bool may_open,
                      const ovpc_benchmark_settings* start, const ovpc_benchmark_settings* stop)
{
    ovpc_osinfo os;
    ovpc_osinfo_read(&os);
    ovpc_meminfo mem;
    ovpc_meminfo_read(&mem);
    ovpc_cgroup cg;
    ovpc_cgroup_read(&cg);

    /* Owned only when the caller has no sampler running -- hardware_info() is
     * documented to work before init(). A running sampler configured without a
     * GPU also has no handle, and must not get one opened behind its back.
     *
     * Serialised because this open is transient: it ends in nvmlShutdown() and
     * dlclose(), and two threads doing that at once tears the library out from
     * under the one still inside it. hardware_info() is documented as callable
     * any time, so "any time" has to include from several threads. */
    ovpc_gpu* owned = NULL;
    const bool transient = !g && may_open;
    if (transient)
    {
        ovpc_api_probe_begin();
        owned = ovpc_gpu_open(true);
        g = owned;
    }

    bool first = true;
    ovpc_buf_putc(b, '{');

    key(b, "os", &first);
    os_object(b, &os);

    key(b, "cpu", &first);
    cpu_object(b);

    key(b, "memory", &first);
    memory_object(b, &mem, &cg);

    key(b, "container", &first);
    container_object(b, &cg);

    key(b, "gpus", &first);
    gpu_array(b, g);

    key(b, "provenance", &first);
    provenance_object(b, g);

    key(b, "software", &first);
    software_object(b, g);

    key(b, "capability", &first);
    capability_object(b, g, &cg);

    ovpc_buf_literal(b, ",\"gpu_devices\":");
    ovpc_gpu_manifest_json(b, g);
    ovpc_benchmark_write(b, g, start, stop);
    ovpc_buf_putc(b, '}');

    if (transient)
    {
        ovpc_gpu_close(owned);
        ovpc_api_probe_end();
    }
}
