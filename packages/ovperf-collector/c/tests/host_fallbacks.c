/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 *
 * The two host fallbacks -- cgroup v1 and the /proc/cpuinfo clock -- driven
 * from fixture text and a scratch cgroup tree. Registered with ctest as
 * host_fallbacks.
 *
 * Neither fallback runs on a typical current host: those are cgroup v2 and
 * expose cpufreq, so ovpc_cgroup_read's v1 branch never executes there and the
 * cpuinfo path only where cpufreq is absent, as in a VM. This is what stands in:
 * the /proc/self/cgroup and cpuinfo parsers on fixed text, and the whole v1
 * reader on a tree built under mkdtemp() in the layouts real hosts have
 * (combined cpu,cpuacct mount with symlinks; files at the controller root
 * only, as a container sees them; nothing readable at all). What the test
 * cannot supply is a v1 kernel; what it does check is that none of these
 * shapes crashes, misreads a limit, or invents a figure.
 *
 * Standalone, outside ctest:
 *
 *   gcc -Ic/include -Ic/src -Ithird_party c/tests/host_fallbacks.c \
 *       c/src/ovpc_*.c -o fallbacks -lpthread -ldl -lm \
 *       -Wl,--wrap=fopen -Wl,--wrap=open && ./fallbacks
 */

#define _GNU_SOURCE 1 /* mkdtemp, symlink */
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ovpc_internal.h"

static int failures = 0;

static void expect_path_span(const char* text, size_t text_size, const char* controller,
                              size_t controller_len, const char* want)
{
    char got[256] = "unset";
    const bool found = ovpc_cgroup_v1_path(text, text_size, controller, controller_len,
                                          got, sizeof got);
    if (!want)
    {
        if (found)
        {
            printf("FAIL: %.*s -> found \"%s\", expected no match\n", (int)controller_len,
                   controller, got);
            failures++;
        }
        return;
    }
    if (!found || strcmp(got, want) != 0)
    {
        printf("FAIL: %.*s -> %s\"%s\", expected \"%s\"\n", (int)controller_len, controller,
               found ? "" : "(not found) ", got, want);
        failures++;
    }
}

/* The existing fixtures and controller names are arrays or string literals. */
#define expect_path(text, controller, want) \
    expect_path_span((text), sizeof(text) - 1, (controller), sizeof(controller) - 1, (want))

static void path_span_tests(void)
{
    /* The span boundary, rather than a NUL or newline, terminates the record. */
    const char text[] = {'7', ':', 'c', 'p', 'u', ':', '/', 'x'};
    const char controller[] = {'c', 'p', 'u'};
    expect_path_span(text, sizeof text, controller, sizeof controller, "/x");
    expect_path_span(text, sizeof text - 1, controller, sizeof controller, "/");
    expect_path_span(text, 0, controller, sizeof controller, NULL);
    expect_path_span(text, 1, controller, sizeof controller, NULL);
    expect_path_span(text, 4, controller, sizeof controller, NULL);
    expect_path_span(text, sizeof text, controller, sizeof controller - 1, NULL);

    /* Data beyond the supplied span, or after an embedded NUL, is ignored. */
    static const char extra[] = "7:cpu:/x\n8:memory:/hidden";
    expect_path_span(extra, sizeof "7:cpu:/x" - 1, "memory", sizeof "memory" - 1, NULL);
    static const char embedded[] = "7:cpu:/x\0\n8:memory:/hidden";
    expect_path_span(embedded, sizeof embedded - 1, "cpu", sizeof "cpu" - 1, "/x");
    expect_path_span(embedded, sizeof embedded - 1, "memory", sizeof "memory" - 1, NULL);

    char one[2] = {'x', 'y'};
    if (!ovpc_cgroup_v1_path(text, sizeof text, controller, sizeof controller, one, 1) ||
        one[0] != '\0' || one[1] != 'y')
    {
        printf("FAIL: one-byte output was not terminated within capacity\n");
        failures++;
    }
}

/* ---- scratch cgroup tree ---- */
#define MAX_MADE 64
static char made[MAX_MADE][512];
static int made_count = 0;
static int made_kind[MAX_MADE]; /* 0 file/symlink, 1 dir */

static void note(const char* path, int kind)
{
    if (made_count < MAX_MADE)
    {
        snprintf(made[made_count], sizeof made[0], "%s", path);
        made_kind[made_count++] = kind;
    }
}

static void make_dir(const char* root, const char* rel)
{
    char path[512];
    snprintf(path, sizeof path, "%s/%s", root, rel);
    if (mkdir(path, 0700) == 0)
    {
        note(path, 1);
    }
}

static void make_file(const char* root, const char* rel, const char* content)
{
    char path[512];
    snprintf(path, sizeof path, "%s/%s", root, rel);
    FILE* f = fopen(path, "w");
    if (!f)
    {
        printf("FAIL: cannot create %s\n", path);
        failures++;
        return;
    }
    fputs(content, f);
    fclose(f);
    note(path, 0);
}

static void make_link(const char* root, const char* target, const char* rel)
{
    char path[512];
    snprintf(path, sizeof path, "%s/%s", root, rel);
    if (symlink(target, path) == 0)
    {
        note(path, 0);
    }
}

static void remove_all(const char* root)
{
    for (int i = made_count - 1; i >= 0; --i)
    {
        if (made_kind[i])
        {
            rmdir(made[i]);
        }
        else
        {
            unlink(made[i]);
        }
    }
    made_count = 0;
    rmdir(root);
}

static void expect_i64(const char* what, int64_t got, int64_t want)
{
    if (got != want)
    {
        printf("FAIL: %s = %lld, expected %lld\n", what, (long long)got, (long long)want);
        failures++;
    }
}

/* mkdtemp() rewrites its template in place, so a fresh copy each time. */
static bool fresh_root(char* root, size_t cap)
{
    snprintf(root, cap, "%s", "/tmp/ovpc_v1_XXXXXX");
    if (!mkdtemp(root))
    {
        printf("FAIL: mkdtemp\n");
        failures++;
        return false;
    }
    return true;
}

static void v1_tree_tests(void)
{
    char root[64];
    if (!fresh_root(root, sizeof root))
    {
        return;
    }
    static const char proc[] =
        "11:cpu,cpuacct:/docker/abc\n"
        "10:memory:/docker/abc\n"
        "9:cpuset:/docker/abc\n"
        "1:name=systemd:/docker/abc\n";
    ovpc_cgroup cg;

    /* 1. The common host layout: a combined cpu,cpuacct mount with "cpu" and
     *    "cpuacct" symlinked to it, the container's subtree visible. */
    make_dir(root, "cpu,cpuacct");
    make_dir(root, "cpu,cpuacct/docker");
    make_dir(root, "cpu,cpuacct/docker/abc");
    make_link(root, "cpu,cpuacct", "cpu");
    make_link(root, "cpu,cpuacct", "cpuacct");
    make_file(root, "cpu,cpuacct/docker/abc/cpu.cfs_quota_us", "200000\n");
    make_file(root, "cpu,cpuacct/docker/abc/cpu.cfs_period_us", "100000\n");
    make_file(root, "cpu,cpuacct/docker/abc/cpuacct.usage", "123456789000\n");
    make_dir(root, "memory");
    make_dir(root, "memory/docker");
    make_dir(root, "memory/docker/abc");
    make_file(root, "memory/docker/abc/memory.limit_in_bytes", "1073741824\n");
    make_file(root, "memory/docker/abc/memory.usage_in_bytes", "52428800\n");
    make_file(root, "memory/docker/abc/memory.max_usage_in_bytes", "9223372036854771712\n");
    make_dir(root, "cpuset");
    make_dir(root, "cpuset/docker");
    make_dir(root, "cpuset/docker/abc");
    make_file(root, "cpuset/docker/abc/cpuset.effective_cpus", "0-3,8,10-11\n");

    memset(&cg, 0, sizeof cg);
    cg.cpu_quota_cores = -1.0;
    cg.memory_max = cg.memory_high = cg.memory_current = cg.memory_peak = -1;
    cg.cpuset_cores = -1;
    /* Reading library-owned CPU lists must not disturb the application's
     * tokenizer. This also detects the shared state that concurrent reads
     * would otherwise overwrite, without relying on thread scheduling. */
    char application_tokens[] = "before,after";
    const char* token = strtok(application_tokens, ",");
    if (!token || strcmp(token, "before") != 0)
    {
        printf("FAIL: application tokenizer setup\n");
        failures++;
    }
    ovpc_cgroup_read_v1_at(proc, sizeof proc - 1, root, &cg);
    token = strtok(NULL, ",");
    if (!token || strcmp(token, "after") != 0)
    {
        printf("FAIL: cgroup read changed application tokenizer state\n");
        failures++;
    }
    expect_i64("version", cg.version, 1);
    if (cg.cpu_quota_cores < 1.999 || cg.cpu_quota_cores > 2.001)
    {
        printf("FAIL: cpu_quota_cores = %g, expected 2\n", cg.cpu_quota_cores);
        failures++;
    }
    expect_i64("memory_max", cg.memory_max, 1073741824);
    expect_i64("memory_current", cg.memory_current, 52428800);
    expect_i64("memory_peak (v1 unlimited sentinel)", cg.memory_peak, -1);
    expect_i64("cpuset_cores", cg.cpuset_cores, 7);
    expect_i64("cpu_usage_is_ns", cg.cpu_usage_is_ns, 1);
    if (!strstr(cg.cpu_usage_file, "/docker/abc/cpuacct.usage"))
    {
        printf("FAIL: cpu_usage_file = \"%s\"\n", cg.cpu_usage_file);
        failures++;
    }
    if (strcmp(cg.path, "/docker/abc") != 0)
    {
        printf("FAIL: path = \"%s\"\n", cg.path);
        failures++;
    }

    /* 2. Inside the container: the subtree is invisible and the files sit at
     *    each controller's root. Quota -1 (none), memory unlimited. */
    remove_all(root);
    if (!fresh_root(root, sizeof root))
    {
        return;
    }
    make_dir(root, "cpu");
    make_dir(root, "cpuacct");
    make_file(root, "cpu/cpu.cfs_quota_us", "-1\n");
    make_file(root, "cpu/cpu.cfs_period_us", "100000\n");
    make_file(root, "cpuacct/cpuacct.usage", "42\n");
    make_dir(root, "memory");
    make_file(root, "memory/memory.limit_in_bytes", "9223372036854771712\n");
    make_file(root, "memory/memory.usage_in_bytes", "garbage\n");
    memset(&cg, 0, sizeof cg);
    cg.cpu_quota_cores = -1.0;
    cg.memory_max = cg.memory_high = cg.memory_current = cg.memory_peak = -1;
    cg.cpuset_cores = -1;
    ovpc_cgroup_read_v1_at(proc, sizeof proc - 1, root, &cg);
    expect_i64("version (root-only)", cg.version, 1);
    if (cg.cpu_quota_cores != -1.0)
    {
        printf("FAIL: cpu_quota_cores = %g, expected -1 (no quota)\n", cg.cpu_quota_cores);
        failures++;
    }
    expect_i64("memory_max (unlimited)", cg.memory_max, -1);
    expect_i64("memory_current (garbage)", cg.memory_current, -1);
    expect_i64("memory_peak (absent)", cg.memory_peak, -1);
    expect_i64("cpuset_cores (absent)", cg.cpuset_cores, -1);
    expect_i64("cpu_usage_is_ns (root cpuacct)", cg.cpu_usage_is_ns, 1);

    /* 2b. The same subtree-less tree read for another process (a host-side
     *     watcher whose target's cgroup is gone): the controller roots are
     *     the whole host's, so nothing may be taken from them. */
    make_file(root, "cpu/cpu.cfs_quota_us", "400000\n");
    make_file(root, "memory/memory.limit_in_bytes", "1073741824\n");
    memset(&cg, 0, sizeof cg);
    cg.target_pid = 4242;
    cg.cpu_quota_cores = -1.0;
    cg.memory_max = cg.memory_high = cg.memory_current = cg.memory_peak = -1;
    cg.cpuset_cores = -1;
    ovpc_cgroup_read_v1_at(proc, sizeof proc - 1, root, &cg);
    if (cg.cpu_quota_cores != -1.0)
    {
        printf("FAIL: target read the host root quota %g\n", cg.cpu_quota_cores);
        failures++;
    }
    expect_i64("memory_max (target, no root fallback)", cg.memory_max, -1);
    if (cg.cpu_usage_file[0] != '\0' || cg.cpu_usage_is_ns)
    {
        printf("FAIL: target names the host root usage file \"%s\"\n", cg.cpu_usage_file);
        failures++;
    }
    /* The caller itself, inside a container, still reads the roots. */
    memset(&cg, 0, sizeof cg);
    cg.cpu_quota_cores = -1.0;
    cg.memory_max = cg.memory_high = cg.memory_current = cg.memory_peak = -1;
    cg.cpuset_cores = -1;
    ovpc_cgroup_read_v1_at(proc, sizeof proc - 1, root, &cg);
    if (cg.cpu_quota_cores < 3.999 || cg.cpu_quota_cores > 4.001)
    {
        printf("FAIL: caller cpu_quota_cores = %g, expected 4 from the root\n", cg.cpu_quota_cores);
        failures++;
    }
    expect_i64("memory_max (caller, root)", cg.memory_max, 1073741824);

    /* 3. Nothing readable at all: every figure stays "unknown", no crash. */
    remove_all(root);
    if (!fresh_root(root, sizeof root))
    {
        return;
    }
    memset(&cg, 0, sizeof cg);
    cg.cpu_quota_cores = -1.0;
    cg.memory_max = cg.memory_high = cg.memory_current = cg.memory_peak = -1;
    cg.cpuset_cores = -1;
    ovpc_cgroup_read_v1_at(proc, sizeof proc - 1, root, &cg);
    expect_i64("version (empty tree)", cg.version, 1);
    expect_i64("memory_max (empty tree)", cg.memory_max, -1);
    expect_i64("cpuset_cores (empty tree)", cg.cpuset_cores, -1);
    if (cg.cpu_usage_file[0] != '\0' || cg.cpu_usage_is_ns)
    {
        printf("FAIL: empty tree still names a usage file \"%s\"\n", cg.cpu_usage_file);
        failures++;
    }
    /* A root that does not exist, and NULL arguments, are ignored too. */
    ovpc_cgroup_read_v1_at(proc, sizeof proc - 1, "/nonexistent/ovpc", &cg);
    ovpc_cgroup_read_v1_at(NULL, 0, root, &cg);
    ovpc_cgroup_read_v1_at(proc, sizeof proc - 1, NULL, &cg);
    ovpc_cgroup_read_v1_at(proc, sizeof proc - 1, root, NULL);
    /* A v2 text leaves the record alone: version stays what the caller set. */
    cg.version = 2;
    ovpc_cgroup_read_v1_at("0::/user.slice\n", sizeof "0::/user.slice\n" - 1, root, &cg);
    expect_i64("version untouched by v2 text", cg.version, 2);
    remove_all(root);
}

static char cpu_text[1024];
static char model_text[512];
static char governor_text[128];
static bool use_hwinfo_fixture;
static char proc_stat_text[2048];
static size_t proc_stat_size;
static bool use_proc_stat_fixture;
static bool count_cgroup_reads;
static int cgroup_reads;
static const char* settings_dir;
static char* settings_clock;

FILE* __real_fopen(const char* path, const char* mode);
int __real_open(const char* path, int flags, ...);

int __wrap_open(const char* path, int flags, ...)
{
    if (settings_dir && (flags & O_DIRECTORY) && strncmp(path, "/proc/", 6) == 0)
        return __real_open(settings_dir, flags);
    if (count_cgroup_reads && strstr(path, "cgroup")) ++cgroup_reads;
    if (flags & O_CREAT)
    {
        va_list args;
        va_start(args, flags);
        mode_t mode = (mode_t)va_arg(args, int);
        va_end(args);
        return __real_open(path, flags, mode);
    }
    return __real_open(path, flags);
}

FILE* __wrap_fopen(const char* path, const char* mode)
{
    if (settings_dir && strncmp(path, "/sys/", 5) == 0)
    {
        char* value = NULL;
        if (strstr(path, "/cpu2/cpufreq/") || strstr(path, "/cpu1025/cpufreq/")) value = "performance";
        if (strstr(path, "/cpu7/cpufreq/")) value = "powersave";
        if (strstr(path, "/current_clocksource")) value = settings_clock;
        return value ? fmemopen(value, strlen(value), "r") : NULL;
    }
    if (use_proc_stat_fixture && strcmp(path, "/proc/self/stat") == 0)
        return fmemopen(proc_stat_text, proc_stat_size, mode);
    if (!use_hwinfo_fixture) return __real_fopen(path, mode);
    if (strcmp(path, "/proc/cpuinfo") == 0)
        return fmemopen(cpu_text, strlen(cpu_text), mode);
    if (strcmp(path, "/sys/firmware/devicetree/base/model") == 0)
        return fmemopen(model_text, strlen(model_text), mode);
    if (strcmp(path, "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") == 0)
        return fmemopen(governor_text, strlen(governor_text), mode);
    return __real_fopen(path, mode);
}

static void io_only_probe_test(void)
{
    count_cgroup_reads = true;
    ovpc_proc_sampler* proc = ovpc_proc_open_selected(OVPC_SOURCE_IO);
    ovpc_proc_sample sample;
    ovpc_proc_read_selected(proc, 0.0, OVPC_SOURCE_IO, false, false, &sample);
    ovpc_proc_close(proc);
    count_cgroup_reads = false;
    expect_i64("I/O-only probe cgroup reads", cgroup_reads, 0);
    expect_i64("I/O-only probe available", sample.has_io, true);
}

static void proc_stat_text_tests(void)
{
    static const char valid[] =
        "123 (fixture ) with spaces)) R 1 2 3 4 5 6 7 8 9 10 11 12 13 14 20 0 1 0 1 1 1";
    static const char bad_separator[] =
        "123 (fixture)xR 1 2 3 4 5 6 7 8 9 10 11 12 13 14 20 0 1 0 1 1 1";
    double user = -1.0, system = -1.0, children_user = -1.0, children_system = -1.0;
    use_proc_stat_fixture = true;
    memcpy(proc_stat_text, valid, sizeof valid);
    proc_stat_size = sizeof valid - 1;
    const double ticks = (double)sysconf(_SC_CLK_TCK);
    if (ovpc_read_cpu_seconds(&user, &system, &children_user, &children_system).status !=
            OVPC_API_SUCCESS ||
        user != 11.0 / ticks || system != 12.0 / ticks ||
        children_user != 13.0 / ticks || children_system != 14.0 / ticks)
    {
        printf("FAIL: valid process name or final line without newline was misparsed\n");
        failures++;
    }
    memcpy(proc_stat_text, bad_separator, sizeof bad_separator);
    proc_stat_size = sizeof bad_separator - 1;
    if (ovpc_read_cpu_seconds(NULL, NULL, NULL, NULL).status != OVPC_API_ERROR_IO)
    {
        printf("FAIL: process stat accepted a closing parenthesis without a space\n");
        failures++;
    }
    /* fread fills all but the last byte of the real reader's scratch buffer.
     * Skipping two bytes from this ')' would start tokenizing past that buffer. */
    memset(proc_stat_text, 'x', sizeof proc_stat_text - 1);
    memcpy(proc_stat_text, "123 (", sizeof "123 (" - 1);
    proc_stat_text[sizeof proc_stat_text - 2] = ')';
    proc_stat_text[sizeof proc_stat_text - 1] = '\0';
    proc_stat_size = sizeof proc_stat_text - 1;
    if (ovpc_read_cpu_seconds(NULL, NULL, NULL, NULL).status != OVPC_API_ERROR_IO)
    {
        printf("FAIL: process stat accepted ')' at the end of the input buffer\n");
        failures++;
    }
    use_proc_stat_fixture = false;
}

static int expect_field(const char* json, const char* name, const char* value)
{
    char expected[256];
    if (value)
        snprintf(expected, sizeof expected, "\"%s\":\"%s\"", name, value);
    else
        snprintf(expected, sizeof expected, "\"%s\":null", name);
    if (strstr(json, expected)) return 0;
    fprintf(stderr, "Missing hardware field: %s\n", expected);
    return 1;
}

static int hardware_text_test(const char* mode)
{
    use_hwinfo_fixture = true;
    snprintf(cpu_text, sizeof cpu_text,
             "model name : Example CPU\ncore id : 0\nphysical id : 0\n");
    snprintf(model_text, sizeof model_text, "Board fallback\nignored suffix");
    snprintf(governor_text, sizeof governor_text, "performance\nignored suffix");
    char expected_model[192] = "Example CPU";
    char expected_governor[64] = "performance";
    if (strcmp(mode, "no_space") == 0)
        snprintf(cpu_text, sizeof cpu_text, "model name:Example CPU\n");
    else if (strcmp(mode, "colon_tail") == 0)
    {
        /* The colon is the last byte that fits before fgets' terminator.
         * Advancing two bytes from it would read past the line buffer. */
        memset(cpu_text, ' ', 511);
        memcpy(cpu_text, "model name", 10);
        cpu_text[510] = ':';
        cpu_text[511] = '\0';
        snprintf(expected_model, sizeof expected_model, "Board fallback");
    }
    else if (strcmp(mode, "truncated") == 0)
    {
        cpu_text[0] = '\0';
        memset(model_text, 'm', sizeof model_text - 1);
        memset(governor_text, 'g', sizeof governor_text - 1);
        memset(expected_model, 'm', sizeof expected_model - 1);
        memset(expected_governor, 'g', sizeof expected_governor - 1);
    }
    else if (strcmp(mode, "empty") == 0)
    {
        snprintf(cpu_text, sizeof cpu_text, "model name :\n");
        snprintf(model_text, sizeof model_text, "\n");
        snprintf(governor_text, sizeof governor_text, "\n");
        expected_model[0] = '\0';
        expected_governor[0] = '\0';
    }
    else if (strcmp(mode, "normal") != 0) return 2;

    ovpc_buf b = {0};
    ovpc_hwinfo_json(&b, NULL, false, NULL, NULL);
    char* json = malloc(b.len + 1);
    if (!json) return 2;
    int failed = !ovpc_buf_emit(&b, json, b.len + 1);
    failed += expect_field(json, "model", expected_model[0] ? expected_model : NULL);
    failed += expect_field(json, "governor", expected_governor[0] ? expected_governor : NULL);
    free(json);
    ovpc_buf_free(&b);
    return failed ? 1 : 0;
}

static int check_json_string(const char* input, const char* expected)
{
    ovpc_buf b = {0};
    char result[256];
    ovpc_buf_json_str(&b, input);
    const size_t length = ovpc_buf_emit(&b, result, sizeof result);
    const int failed = length != strlen(expected) || strcmp(result, expected) != 0;
    if (failed) fprintf(stderr, "JSON string mismatch: expected %s\n", expected);
    ovpc_buf_free(&b);
    return failed;
}

static int json_string_tests(void)
{
    int failed = check_json_string(NULL, "\"\"");
    failed += check_json_string("", "\"\"");
    failed += check_json_string("text", "\"text\"");
    failed += check_json_string("\"\\\n\r\t\x01", "\"\\\"\\\\\\n\\r\\t\\u0001\"");
    failed += check_json_string("\xc3\xa9", "\"\xc3\xa9\"");
    ovpc_buf b = {0};
    b.oom = true;
    ovpc_buf_json_str(&b, NULL);
    if (!b.oom || b.data || b.len || ovpc_buf_emit(&b, NULL, 0)) failed++;
    return failed ? 1 : 0;
}

static int benchmark_settings_test(void)
{
    char root[] = "settings-XXXXXX";
    if (!mkdtemp(root)) return 1;
    make_file(root, "status", "Cpus_allowed_list:\t\r\nCpus_allowed_list:  \t2,7,1025\r\n"
              "Mems_allowed_list:\t0-1");
    make_file(root, "numa_maps", "1000 prefer (many):0-1 file=/private/path\n"
              "2000 weighted interleave:0-1 anon=1\n3000 prefer (many):0-1 heap\n");
    settings_dir = root;
    settings_clock = "tsc";
    ovpc_benchmark_settings start = {0}, stop = {0};
    ovpc_benchmark_capture(&start, NULL, true);
    settings_clock = NULL;
    /* A truncated maps entry has no address. Never record a path as a policy. */
    make_file(root, "numa_maps", " \tfile=/private/path");
    ovpc_benchmark_capture(&stop, NULL, true);
    settings_dir = NULL;
    ovpc_buf doc = {0};
    ovpc_benchmark_write(&doc, NULL, &start, &stop);
    ovpc_buf_putc(&doc, '\0');
    int result = doc.oom || !doc.data ||
        !strstr(doc.data, "\"cpufreq_governors\":{\"performance\":\"2,1025\",\"powersave\":\"7\"}") ||
        !strstr(doc.data, "\"idle_governor\":null") ||
        !strstr(doc.data, "\"memory_policies\":[\"prefer (many):0-1\",\"weighted interleave:0-1\"]") ||
        !strstr(doc.data, "\"changed_at_stop\":{\"clocksource\":null,\"numa\":{"
                "\"cpus_allowed\":\"2,7,1025\",\"mems_allowed\":\"0-1\",\"memory_policies\":null}}") ||
        strstr(doc.data, "/private/");
    if (result) fprintf(stderr, "Unexpected settings: %s\n", doc.data ? doc.data : "(empty)");
    ovpc_buf_free(&doc);
    ovpc_benchmark_clear(&start);
    ovpc_benchmark_clear(&stop);
    remove_all(root);
    return failures || result;
}

int main(int argc, char** argv)
{
    if (argc == 2)
    {
        if (strcmp(argv[1], "json_strings") == 0) return json_string_tests();
        if (strcmp(argv[1], "benchmark_settings") == 0) return benchmark_settings_test();
        return hardware_text_test(argv[1]);
    }
    if (argc != 1) return 2;
    /* A Docker container on a cgroup v1 host: the process sees its own path. */
    static const char docker[] =
        "12:pids:/docker/1a2b3c\n"
        "11:cpu,cpuacct:/docker/1a2b3c\n"
        "10:memory:/docker/1a2b3c\n"
        "9:cpuset:/docker/1a2b3c\n"
        "8:devices:/docker/1a2b3c\n"
        "1:name=systemd:/docker/1a2b3c\n";
    expect_path(docker, "cpu", "/docker/1a2b3c");
    expect_path(docker, "cpuacct", "/docker/1a2b3c");
    expect_path(docker, "memory", "/docker/1a2b3c");
    expect_path(docker, "cpuset", "/docker/1a2b3c");
    /* "cpu" must match the token, not the prefix of "cpuset" or "cpuacct". */
    static const char only_cpuset[] = "9:cpuset:/set\n4:cpuacct:/acct\n";
    expect_path(only_cpuset, "cpu", NULL);
    expect_path(only_cpuset, "cpuset", "/set");
    expect_path(only_cpuset, "cpuacct", "/acct");
    /* A bare host under v1: every controller at the root. */
    static const char host[] = "11:cpu,cpuacct:/\n10:memory:/\n";
    expect_path(host, "cpu", "/");
    expect_path(host, "memory", "/");
    expect_path(host, "hugetlb", NULL);
    /* A v2 host has a single unified line, which names no controller. */
    static const char v2[] = "0::/user.slice/user-1000.slice/session-2.scope\n";
    expect_path(v2, "cpu", NULL);
    expect_path(v2, "memory", NULL);
    /* Kubernetes-style hybrid: a systemd named hierarchy alongside v1
     * controllers, no trailing newline on the last line. */
    static const char hybrid[] =
        "1:name=systemd:/kubepods/burstable/pod-1/abc\n"
        "0::/\n"
        "3:cpu,cpuacct:/kubepods/burstable/pod-1/abc";
    expect_path(hybrid, "cpu", "/kubepods/burstable/pod-1/abc");
    expect_path(hybrid, "name=systemd", "/kubepods/burstable/pod-1/abc");
    /* Truncation: a path longer than the buffer is cut, never overrun. */
    char tiny[8];
    if (!ovpc_cgroup_v1_path(docker, sizeof docker - 1, "memory", sizeof "memory" - 1,
                             tiny, sizeof tiny) || strcmp(tiny, "/docker") != 0)
    {
        printf("FAIL: truncation gave \"%s\"\n", tiny);
        failures++;
    }
    /* Garbage in: no colons, empty text, a line with an empty controller list,
     * NULLs and a zero-length buffer. */
    expect_path("", "cpu", NULL);
    expect_path("no colons here\n", "cpu", NULL);
    expect_path("5::/empty-controllers\n", "cpu", NULL);
    expect_path(docker, "", NULL);
    char none[4];
    if (ovpc_cgroup_v1_path(NULL, 0, "cpu", sizeof "cpu" - 1, none, sizeof none) ||
        ovpc_cgroup_v1_path(docker, sizeof docker - 1, NULL, 0, none, sizeof none) ||
        ovpc_cgroup_v1_path(docker, sizeof docker - 1, "cpu", sizeof "cpu" - 1, NULL, 4) ||
        ovpc_cgroup_v1_path(docker, sizeof docker - 1, "cpu", sizeof "cpu" - 1, none, 0))
    {
        printf("FAIL: NULL or zero-capacity arguments were accepted\n");
        failures++;
    }

    path_span_tests();
    v1_tree_tests();
    proc_stat_text_tests();
    io_only_probe_test();

    /* ---- /proc/cpuinfo "cpu MHz" ---- */
    static const char cpuinfo[] =
        "processor\t: 0\n"
        "vendor_id\t: GenuineIntel\n"
        "model name\t: Intel(R) Xeon(R) Platinum 8480+\n"
        "cpu MHz\t\t: 2000.000\n"
        "cache size\t: 107520 KB\n"
        "\n"
        "processor\t: 1\n"
        "cpu MHz\t\t: 3800.123\n"
        "\n"
        "processor\t: 2\n"
        "cpu MHz\t\t: 2600.5"; /* no trailing newline */
    double per[8] = {0}, lo = 0, mean = 0, hi = 0;
    const int seen = ovpc_cpuinfo_mhz(cpuinfo, per, 2, &lo, &mean, &hi);
    if (seen != 3 || lo != 2000.0 || hi != 3800.123 || per[0] != 2000.0 || per[1] != 3800.123 ||
        per[2] != 0.0 || mean < 2800.2 || mean > 2800.3)
    {
        printf("FAIL: cpuinfo seen=%d lo=%g mean=%g hi=%g per=[%g %g %g]\n", seen, lo, mean, hi, per[0],
               per[1], per[2]);
        failures++;
    }
    /* An ARM cpuinfo has no "cpu MHz" line at all; a bogus value is skipped. */
    if (ovpc_cpuinfo_mhz("processor\t: 0\nBogoMIPS\t: 50.00\n", NULL, 0, &lo, &mean, &hi) != 0 ||
        ovpc_cpuinfo_mhz("cpu MHz\t\t: 0\ncpu MHz\t\t: abc\n", NULL, 0, &lo, &mean, &hi) != 0)
    {
        printf("FAIL: cpuinfo without usable lines counted something\n");
        failures++;
    }

    if (failures)
    {
        printf("%d failure(s)\n", failures);
        return 1;
    }
    puts("host_fallbacks: ok");
    return 0;
}
