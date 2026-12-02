/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * Host-side collector watcher. Linux only.
 *
 *   --target PID   observes one running process (a container's init) from the
 *                  host: its container cgroup CPU and process-tree RSS. Exits
 *                  when the target exits. The workload itself is unchanged.
 *   --start-ticks  the target's expected start time (/proc/PID/stat field 22);
 *                  a different process holding the PID is refused.
 *   --observer     observes the selected physical GPUs of this host.
 *   --node-cpu     with --observer, also the node's CPU against its capacity.
 *   --mig          with --observer, also each MIG instance's used memory.
 *
 * Both flush to --output and stop on SIGTERM/SIGINT or after --deadline.
 */
#define _GNU_SOURCE
#include <ovperf_collector/ovperf_collector_config.h>
#include <errno.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

/* Kept in step with LAUNCHER_MAX_DEADLINE_S in coordination.py, which checks run_s against it. */
#define LAUNCHER_MAX_DEADLINE_S (7 * 86400)

#ifndef OVPERF_METADATA_PREFIX
#define OVPERF_METADATA_PREFIX "runtime"
#endif

static volatile sig_atomic_t interrupted;
static void on_signal(int value) { interrupted = value; }
static double now(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return (double)time.tv_sec + (double)time.tv_nsec * 1e-9;
}
/* Concatenation requires a literal: sizeof must never measure a pointer. */
#define LITERAL_VIEW(s) ((ovpc_string_t){"" s, sizeof("" s) - 1})
#define RULE(s, enabled) ovpc_config_entry_metric(LITERAL_VIEW(s), enabled)

/* Field 22 of /proc/<pid>/stat: the process start time, in clock ticks after boot. */
static bool start_ticks(long pid, unsigned long long* ticks) {
    char path[64];
    char line[4096];
    snprintf(path, sizeof path, "/proc/%ld/stat", pid);
    FILE* file = fopen(path, "r");
    if (!file) return false;
    size_t length = fread(line, 1, sizeof line - 1, file);
    fclose(file);
    line[length] = 0;
    char* field = strrchr(line, ')');  /* The command name may contain spaces and parentheses. */
    if (!field) return false;
    char* save = NULL;
    field = strtok_r(field + 1, " ", &save);  /* Field 3. */
    int index = 3;
    while (field && index < 22) {
        field = strtok_r(NULL, " ", &save);
        ++index;
    }
    char* end;
    if (!field) return false;
    *ticks = strtoull(field, &end, 10);
    return end != field;
}

/* Every refusal says why: the watcher's log is the only evidence on the node. */
static int usage(const char* reason, const char* value) {
    fprintf(stderr, "Collector launcher: %s%s%s\n", reason, value ? ": " : "", value ? value : "");
    return 2;
}

static bool positive(const char* text, double maximum, double* out) {
    char* end;
    *out = strtod(text, &end);
    return !*end && isfinite(*out) && *out > 0 && *out <= maximum;
}

struct options {
    const char* output;
    ovpc_string_t devices[16];
    int device_count;
    long target;
    unsigned long long expected_start;
    bool observer;
    bool gpm;
    bool node_cpu;
    bool mig;
    double hz;
    double deadline;
};

/* Only original, NUL-terminated argv values reach here. Their storage survives
 * collector initialization. ARG_MAX bounds scanning without imposing a shorter
 * device identifier limit; it is not a capacity for arbitrary caller buffers. */
static int add_device(const char* value, struct options* options) {
    if (options->device_count == 16) return usage("at most 16 --gpu devices", NULL);
    long limit = sysconf(_SC_ARG_MAX);
    if (limit <= 0) return usage("cannot determine argument size limit", NULL);
    size_t length = strnlen(value, (size_t)limit);
    if (length == (size_t)limit) return usage("GPU argument exceeds argument size limit", NULL);
    options->devices[options->device_count++] = (ovpc_string_t){value, length};
    return 0;
}

static int parse_value(const char* argument, const char* value, struct options* options) {
    if (!strcmp(argument, "--output")) options->output = value;
    else if (!strcmp(argument, "--hz")) {
        if (!positive(value, 1000, &options->hz)) return usage("--hz must be in (0, 1000]", value);
    } else if (!strcmp(argument, "--deadline")) {
        if (!positive(value, LAUNCHER_MAX_DEADLINE_S, &options->deadline)) return usage("--deadline must be in (0, 7 days] seconds", value);
    } else if (!strcmp(argument, "--target")) {
        char* end;
        options->target = strtol(value, &end, 10);
        if (*end || options->target <= 0 || options->target > 0x7fffffff) return usage("--target must be a positive PID", value);
    } else if (!strcmp(argument, "--start-ticks")) {
        char* end;
        options->expected_start = strtoull(value, &end, 10);
        if (*end || !options->expected_start) return usage("--start-ticks must be a positive start time", value);
    } else if (!strcmp(argument, "--gpu")) {
        return add_device(value, options);
    } else return usage("invalid argument", argument);
    return 0;
}

static int parse_arguments(int argc, char** argv, struct options* options) {
    int i = 1;
    while (i < argc) {
        const char* argument = argv[i++];
        if (!strcmp(argument, "--observer")) options->observer = true;
        else if (!strcmp(argument, "--gpm")) options->gpm = true;
        else if (!strcmp(argument, "--node-cpu")) options->node_cpu = true;
        else if (!strcmp(argument, "--mig")) options->mig = true;
        else {
            if (i == argc) return usage("invalid argument", argument);
            int error = parse_value(argument, argv[i++], options);
            if (error) return error;
        }
    }
    if (!options->output) return usage("--output is required", NULL);
    if (options->observer == (options->target > 0)) return usage("exactly one of --observer and --target is required", NULL);
    if (options->observer && !options->device_count) return usage("--observer needs at least one --gpu", NULL);
    if (!options->observer && (options->device_count || options->gpm || options->node_cpu || options->mig))
        return usage("--gpu, --gpm, --node-cpu and --mig need --observer", NULL);
    if (options->expected_start && !options->target) return usage("--start-ticks needs --target", NULL);
    return 0;
}

static size_t configure(const struct options* options, ovpc_config_entry_t entries[40]) {
    size_t n = 0;
    entries[n++] = ovpc_config_entry_sample_hz(options->hz);
    entries[n++] = ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, options->observer);
    entries[n++] = ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPM, options->gpm);
    entries[n++] = ovpc_config_entry_component(options->observer ? LITERAL_VIEW("runtime-device-observer")
                                                                      : LITERAL_VIEW("runtime-process-watcher"));
    entries[n++] = RULE("*", false);
    if (options->observer) {
        const ovpc_string_t selected[] = {LITERAL_VIEW("gpu.nvml_*"), LITERAL_VIEW("gpu.memory.*"),
                                         LITERAL_VIEW("gpu.process.*"), LITERAL_VIEW("gpu.clock_sm_mhz"),
                                         LITERAL_VIEW("gpu.clock_events.*"), LITERAL_VIEW("gpu.temperature_c")};
        for (size_t i = 0; i < sizeof selected / sizeof selected[0]; ++i)
            entries[n++] = ovpc_config_entry_metric(selected[i], true);
        /* Opt-in: the node's CPU against its capacity (a pod's quota, not the machine), beside its GPUs. */
        if (options->node_cpu) entries[n++] = RULE("cpu.node.utilization_ratio", true);
        /* Opt-in: each MIG instance's own used memory (unprivileged, the physical GPU reports none). */
        if (options->mig) entries[n++] = RULE("gpu.mig.memory.used_bytes", true);
        if (options->gpm) {
            entries[n++] = RULE("gpu.sm_occupancy_ratio", true);
            entries[n++] = RULE("gpu.graphics_util_ratio", true);
            entries[n++] = RULE("gpu.dram_bw_util_ratio", true);
        }
        for (int i = 0; i < options->device_count; ++i) entries[n++] = ovpc_config_entry_gpu_device(options->devices[i]);
    } else {
        entries[n++] = ovpc_config_entry_target_pid(options->target);
        entries[n++] = RULE("cpu.cgroup.utilization_ratio", true);
        entries[n++] = RULE("process.tree.*", true);
        entries[n++] = RULE("process.memory.rss_bytes", true);
        entries[n++] = RULE("cpu.process.*", true);
    }
    return n;
}

static int wait_for_stop(int pidfd, double deadline) {
    int infrastructure_error = 0;
    const double stop_at = deadline > 0 ? now() + deadline : INFINITY;
    while (!infrastructure_error && !interrupted && now() < stop_at) {
        if (pidfd >= 0) {
            /* Readable once the target has exited. */
            struct pollfd exited = {.fd = pidfd, .events = POLLIN};
            const int ready = poll(&exited, 1, 20);
            if (ready > 0) break;
            if (ready < 0 && errno != EINTR) infrastructure_error = 1;
        } else {
            const struct timespec pause = {.tv_nsec = 20000000};
            nanosleep(&pause, NULL);
        }
    }
    return infrastructure_error;
}

int main(int argc, char** argv) {
    struct options options = {.hz = 10};
    int argument_error = parse_arguments(argc, argv, &options);
    if (argument_error) return argument_error;
    struct sigaction action = {0};
    action.sa_handler = on_signal;
    sigemptyset(&action.sa_mask);
    sigaction(SIGTERM, &action, NULL);
    sigaction(SIGINT, &action, NULL);
    /* A pidfd cannot be confused with a later process that reuses the PID. */
    int pidfd = -1;
    if (options.target) {
        pidfd = (int)syscall(SYS_pidfd_open, (pid_t)options.target, 0);
        if (pidfd < 0) { fprintf(stderr, "Target process %ld unavailable: %s\n", options.target, strerror(errno)); return 125; }
        /* Checked after pidfd_open: a match means the pidfd holds the expected process,
         * not one that took over the PID after the caller looked it up. */
        unsigned long long started;
        if (options.expected_start && (!start_ticks(options.target, &started) || started != options.expected_start)) {
            fprintf(stderr, "Target process %ld is no longer the expected process\n", options.target);
            return 125;
        }
    }
    ovpc_config_entry_t entries[40];
    ovpc_config_t config = {entries, configure(&options, entries)};
    if (ovpc_initialize(&config).status != OVPC_API_SUCCESS) {
        const char* error = ovpc_get_last_error().ptr;  /* May be NULL by contract. */
        fprintf(stderr, "Collector initialization failed: %s\n", error ? error : "no detail");
        return 125;
    }
    char identity[80];
    if (options.target) {
        snprintf(identity, sizeof identity, "%ld", options.target);
        ovpc_set_metadata(OVPERF_METADATA_PREFIX ".role_pid", identity);
        ovpc_set_metadata(OVPERF_METADATA_PREFIX ".cpu_scope", "role container cgroup, observed from the host");
        ovpc_set_metadata(OVPERF_METADATA_PREFIX ".rss_scope", "process tree rooted at the role container's init process");
    }
    snprintf(identity, sizeof identity, "%.9f", now() - ovpc_now());
    ovpc_set_metadata(OVPERF_METADATA_PREFIX ".monotonic_origin_s", identity);
    /* Each auto-flush rewrites the whole recording on the sampling thread, so its
     * cost grows with the recording. At one second it outgrew a 100 ms sample
     * slot after ~8 minutes and dropped a sample every flush; at 30 s a long
     * recording still misses a slot per flush, 30 times less often. Stop and
     * deadline still flush everything. */
    int infrastructure_error = ovpc_set_auto_flush(options.output, 30).status != OVPC_API_SUCCESS;
    infrastructure_error |= ovpc_start_collection().status != OVPC_API_SUCCESS;
    if (!infrastructure_error) infrastructure_error = wait_for_stop(pidfd, options.deadline);
    ovpc_stop_collection();
    infrastructure_error |= ovpc_flush_now().status != OVPC_API_SUCCESS;
    ovpc_shutdown();
    if (pidfd >= 0) close(pidfd);
    return infrastructure_error ? 125 : 0;
}
