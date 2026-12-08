/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Control kernel inputs beneath the real held-file readers. Link the static
 * core, export its public symbols (-Wl,--export-dynamic), and wrap open/read/
 * __read_chk/pthread_create. Each mode runs in a separate process.
 */
#define _GNU_SOURCE
#include "collection_contract_api.h"
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <unistd.h>

static contract_api api;
static int rss_fd = -1, cpu_fd = -1, io_fd = -1;
static atomic_int rss_reads, cpu_reads, thread_creates;
static atomic_bool rss_failed, rss_zero, fail_create;
static atomic_uint_fast64_t cpu_ticks;
static atomic_bool cpu_bad_separator, cpu_close_at_end;
static atomic_int cpu_observations, ratio_observations;
static double last_ratio;

int __real_open(const char* path, int flags, ...);
ssize_t __real_read(int fd, void* buf, size_t count);
ssize_t __real___read_chk(int fd, void* buf, size_t count, size_t size);
int __real_pthread_create(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*);

int __wrap_open(const char* path, int flags, ...)
{
    va_list args;
    va_start(args, flags);
    const mode_t mode = (flags & O_CREAT) ? (mode_t)va_arg(args, int) : 0;
    va_end(args);
    const int fd = __real_open(path, flags, mode);
    char expected[80];
    snprintf(expected, sizeof expected, "/proc/%d/statm", (int)getpid());
    if (!strcmp(path, expected)) rss_fd = fd;
    snprintf(expected, sizeof expected, "/proc/%d/stat", (int)getpid());
    if (!strcmp(path, expected)) cpu_fd = fd;
    snprintf(expected, sizeof expected, "/proc/%d/io", (int)getpid());
    if (!strcmp(path, expected)) io_fd = fd;
    return fd;
}

static bool controlled_read(int fd, void* output, size_t cap, ssize_t* result)
{
    char data[512];
    if (fd == rss_fd && fd >= 0)
    {
        atomic_fetch_add(&rss_reads, 1);
        if (atomic_load(&rss_failed)) { errno = EIO; *result = -1; return true; }
        snprintf(data, sizeof data, "100 %d\n", atomic_load(&rss_zero) ? 0 : 7);
    }
    else if (fd == cpu_fd && fd >= 0)
    {
        atomic_fetch_add(&cpu_reads, 1);
        if (atomic_load(&cpu_close_at_end))
        {
            if (cap < 6) { errno = ERANGE; *result = -1; return true; }
            memset(output, 'x', cap);
            memcpy(output, "123 (", 5);
            ((char*)output)[cap - 1] = ')';
            *result = (ssize_t)cap;
            return true;
        }
        /* State is field 3, user/system ticks are fields 14/15. */
        snprintf(data, sizeof data,
                 "%d (fixture)%cR 1 2 3 4 5 6 7 8 9 10 %" PRIuFAST64 " 0 0 0 20 0 1 0 1 1 1\n",
                 (int)getpid(), atomic_load(&cpu_bad_separator) ? 'x' : ' ',
                 atomic_load(&cpu_ticks));
    }
    else if (fd == io_fd && fd >= 0)
    {
        snprintf(data, sizeof data, "r\nread_bytes_extra: 700\nread_bytes: \t42  \r\n"
                                   "wchar: 7\t\nwrite_bytes: 99");
    }
    else return false;
    const size_t n = strlen(data);
    if (n > cap) { errno = ERANGE; *result = -1; return true; }
    memcpy(output, data, n);
    *result = (ssize_t)n;
    return true;
}

ssize_t __wrap_read(int fd, void* buf, size_t count)
{
    ssize_t result;
    return controlled_read(fd, buf, count, &result) ? result : __real_read(fd, buf, count);
}

ssize_t __wrap___read_chk(int fd, void* buf, size_t count, size_t size)
{
    ssize_t result;
    return controlled_read(fd, buf, count, &result) ? result : __real___read_chk(fd, buf, count, size);
}

int __wrap_pthread_create(pthread_t* thread, const pthread_attr_t* attr,
                          void* (*function)(void*), void* arg)
{
    atomic_fetch_add(&thread_creates, 1);
    if (atomic_exchange(&fail_create, false)) return EAGAIN;
    return __real_pthread_create(thread, attr, function, arg);
}

static int rss_validity(void)
{
    CHECK(contract_load(&api) == 0);
    CHECK(contract_initialize("process.memory.rss_bytes", false, false).status == OVPC_API_SUCCESS);
    CHECK(atomic_load(&rss_reads) == 0 && atomic_load(&thread_creates) == 0);
    contract_snapshot* first = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &first).status == OVPC_API_SUCCESS);
    CHECK(atomic_load(&rss_reads) == 1); /* One acquisition, including JSON creation. */
    const contract_observation* v = contract_find(&api, first, "process.memory.rss_bytes");
    CHECK(v && v->valid && v->value == 7.0 * (double)sysconf(_SC_PAGESIZE));
    const double first_t = v->timestamp;
    for (int i = 0; i < 10; ++i)
    {
        contract_snapshot* latest = NULL;
        CHECK(api.capture(CONTRACT_LATEST, &latest).status == OVPC_API_SUCCESS);
        v = contract_find(&api, latest, "process.memory.rss_bytes");
        CHECK(v && v->valid && !v->fresh && v->timestamp == first_t);
        CHECK(api.json(latest) && api.json(latest));
        api.destroy(latest);
    }
    CHECK(atomic_load(&rss_reads) == 1);
    atomic_store(&rss_failed, true);
    contract_snapshot* failed = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &failed).status == OVPC_API_SUCCESS);
    v = contract_find(&api, failed, "process.memory.rss_bytes");
    CHECK(v && !v->valid && isnan(v->value));
    CHECK(strstr(api.json(failed), "\"value\":null"));
    CHECK(strstr(api.json(failed), "\"available\":false"));
    api.destroy(failed);
    atomic_store(&rss_failed, false);
    atomic_store(&rss_zero, true);
    contract_snapshot* zero = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &zero).status == OVPC_API_SUCCESS);
    v = contract_find(&api, zero, "process.memory.rss_bytes");
    CHECK(v && v->valid && v->fresh && v->value == 0.0);
    CHECK(atomic_load(&rss_reads) == 3 && atomic_load(&thread_creates) == 0);
    api.destroy(zero);
    char* run = contract_run();
    CHECK(run && strstr(run, "\"series\":[]"));
    free(run);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    /* A later failure and shutdown cannot mutate an already returned object. */
    v = contract_find(&api, first, "process.memory.rss_bytes");
    CHECK(v && v->valid && v->timestamp == first_t);
    api.destroy(first);
    return 0;
}

static int cpu_source_validity(void)
{
    CHECK(contract_load(&api) == 0);
    contract_snapshot* first = NULL;
    contract_snapshot* failed = NULL;
    const contract_observation* v = NULL;
    CHECK(contract_initialize("cpu.process.user_s", false, false).status == OVPC_API_SUCCESS);
    atomic_store(&cpu_ticks, 11);
    CHECK(api.capture(CONTRACT_FRESH, &first).status == OVPC_API_SUCCESS);
    v = contract_find(&api, first, "cpu.process.user_s");
    CHECK(v && v->valid && v->value == 11.0 / (double)sysconf(_SC_CLK_TCK));
    api.destroy(first);
    atomic_store(&cpu_bad_separator, true);
    CHECK(api.capture(CONTRACT_FRESH, &failed).status == OVPC_API_SUCCESS);
    v = contract_find(&api, failed, "cpu.process.user_s");
    CHECK(v && !v->valid && isnan(v->value));
    api.destroy(failed);
    atomic_store(&cpu_bad_separator, false);
    atomic_store(&cpu_close_at_end, true);
    CHECK(api.capture(CONTRACT_FRESH, &failed).status == OVPC_API_SUCCESS);
    v = contract_find(&api, failed, "cpu.process.user_s");
    CHECK(v && !v->valid && isnan(v->value));
    api.destroy(failed);
    atomic_store(&cpu_close_at_end, false);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int io_source_validity(void)
{
    CHECK(contract_load(&api) == 0);
    contract_snapshot* first = NULL;
    const contract_observation* v = NULL;
    CHECK(contract_initialize("process.io.*", false, false).status == OVPC_API_SUCCESS);
    CHECK(api.capture(CONTRACT_FRESH, &first).status == OVPC_API_SUCCESS);
    v = contract_find(&api, first, "process.io.read_bytes");
    CHECK(v && v->valid && v->value == 42.0);
    v = contract_find(&api, first, "process.io.write_bytes");
    CHECK(v && v->valid && v->value == 99.0);
    v = contract_find(&api, first, "process.io.rchar_bytes");
    CHECK(v && !v->valid);
    v = contract_find(&api, first, "process.io.wchar_bytes");
    CHECK(v && !v->valid); /* Trailing tabs are not trimmed. */
    api.destroy(first);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int source_reinitialize(void)
{
    CHECK(contract_load(&api) == 0);
    const char* metrics[] = {"process.memory.rss_bytes", "cpu.process.user_s", "process.io.read_bytes"};
    const double values[] = {7.0 * (double)sysconf(_SC_PAGESIZE), 11.0 / (double)sysconf(_SC_CLK_TCK), 42.0};
    atomic_store(&cpu_ticks, 11);
    for (size_t i = 0; i < sizeof metrics / sizeof metrics[0]; ++i)
    {
        rss_fd = cpu_fd = io_fd = -1;
        CHECK(contract_initialize(metrics[i], false, false).status == OVPC_API_SUCCESS);
        contract_snapshot* snapshot = NULL;
        CHECK(api.capture(CONTRACT_FRESH, &snapshot).status == OVPC_API_SUCCESS);
        const contract_observation* v = contract_find(&api, snapshot, metrics[i]);
        CHECK(v && v->valid && v->fresh && v->value == values[i]);
        api.destroy(snapshot);
        CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    }
    return 0;
}

static void cpu_callback(const ovpc_gauge_event_t* event, void* data)
{
    (void)data;
    if (event->name.length == strlen("cpu.process.user_s") &&
        !strncmp(event->name.ptr, "cpu.process.user_s", event->name.length))
        atomic_fetch_add(&cpu_observations, 1);
    if (event->name.length == strlen("cpu.process.utilization_ratio") &&
        !strncmp(event->name.ptr, "cpu.process.utilization_ratio", event->name.length))
    {
        last_ratio = event->value;
        atomic_fetch_add_explicit(&ratio_observations, 1, memory_order_release);
    }
}

static int rate_isolation(void)
{
    CHECK(contract_load(&api) == 0);
    const ovpc_metric_rule_t rate = {{"cpu.process.*", 13}, OVPC_METRIC_RULE_HZ, false, 2.0};
    ovpc_config_entry_t entries[] = {
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, false),
        ovpc_config_entry_metric((ovpc_string_t){"*", 1}, false),
        ovpc_config_entry_metric((ovpc_string_t){"cpu.process.user_s", 18}, true),
        ovpc_config_entry_metric((ovpc_string_t){"cpu.process.utilization_ratio", 29}, true),
        ovpc_config_entry_metric_rule(&rate)
    };
    const ovpc_config_t config = {entries, sizeof entries / sizeof entries[0]};
    CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
    CHECK(ovpc_set_gauge_callback(cpu_callback, NULL).status == OVPC_API_SUCCESS);
    CHECK(api.start().status == OVPC_API_SUCCESS);
    const double first_deadline = contract_now() + 1.0;
    while (!atomic_load(&cpu_observations) && contract_now() < first_deadline) contract_pause(1000000);
    CHECK(atomic_load(&cpu_observations) == 1);
    atomic_store(&cpu_ticks, 10);
    contract_snapshot* first = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &first).status == OVPC_API_SUCCESS);
    const contract_observation* v = contract_find(&api, first, "cpu.process.utilization_ratio");
    CHECK(v && !v->valid); /* Query rates do not inherit the automatic baseline. */
    api.destroy(first);
    contract_pause(80000000);
    atomic_store(&cpu_ticks, 100);
    contract_snapshot* second = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &second).status == OVPC_API_SUCCESS);
    v = contract_find(&api, second, "cpu.process.utilization_ratio");
    CHECK(v && v->valid && v->value > 0.0);
    api.destroy(second);
    /* Counters now remain constant. A corrupted automatic baseline would
     * produce zero; its true start-to-next-tick interval includes all 100 ticks. */
    const double deadline = contract_now() + 1.5;
    while (!atomic_load_explicit(&ratio_observations, memory_order_acquire) && contract_now() < deadline)
        contract_pause(1000000);
    CHECK(api.stop().status == OVPC_API_SUCCESS);
    CHECK(atomic_load(&ratio_observations) >= 1 && last_ratio > 0.0 && isfinite(last_ratio));
    CHECK(ovpc_set_gauge_callback(NULL, NULL).status == OVPC_API_SUCCESS);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int start_failure(void)
{
    CHECK(contract_load(&api) == 0);
    CHECK(contract_initialize("process.memory.rss_bytes", false, false).status == OVPC_API_SUCCESS);
    atomic_store(&fail_create, true);
    CHECK(api.start().status == OVPC_API_ERROR_IO);
    CHECK(api.initialized() && !api.collecting());
    contract_snapshot* snapshot = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &snapshot).status == OVPC_API_SUCCESS);
    const contract_observation* v = contract_find(&api, snapshot, "process.memory.rss_bytes");
    CHECK(v && v->valid);
    api.destroy(snapshot);
    CHECK(api.start().status == OVPC_API_SUCCESS);
    CHECK(api.stop().status == OVPC_API_SUCCESS && !api.collecting());
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

/* Hardware is acquired again during each run export: ASan's export buffers
 * themselves can change cgroup.memory_current_bytes. Exclude only that
 * top-level object; every retained recording field remains byte-for-byte
 * comparable, including sessions/annotations/anchors and summary/series. */
static bool exclude_live_hardware(char* json)
{
    const char key[] = ",\"hardware\":";
    char* field = NULL;
    bool quoted = false, escaped = false;
    int depth = 0;
    for (char* p = json; *p; ++p)
    {
        if (quoted)
        {
            if (escaped) escaped = false;
            else if (*p == '\\') escaped = true;
            else if (*p == '"') quoted = false;
        }
        else if (*p == '"') quoted = true;
        else if (*p == '{' || *p == '[') ++depth;
        else if (*p == '}' || *p == ']') --depth;
        else if (depth == 1 && !strncmp(p, key, sizeof key - 1))
        {
            field = p;
            break;
        }
    }
    if (!field) return false;
    char* value = field + sizeof key - 1;
    if (*value != '{') return false;
    depth = 0;
    quoted = escaped = false;
    for (char* p = value; *p; ++p)
    {
        if (quoted)
        {
            if (escaped) escaped = false;
            else if (*p == '\\') escaped = true;
            else if (*p == '"') quoted = false;
        }
        else if (*p == '"') quoted = true;
        else if (*p == '{' || *p == '[') ++depth;
        else if ((*p == '}' || *p == ']') && --depth == 0)
        {
            memmove(field, p + 1, strlen(p + 1) + 1);
            return true;
        }
    }
    return false;
}

static int restart_failure(void)
{
    CHECK(contract_load(&api) == 0);
    CHECK(contract_initialize("process.memory.rss_bytes", false, false).status == OVPC_API_SUCCESS);
    CHECK(api.start().status == OVPC_API_SUCCESS);
    const int32_t metric = ovpc_metric("contract.retained", "count");
    CHECK(metric >= 0);
    const uint64_t session = ovpc_session_begin("retained-window");
    CHECK(session);
    ovpc_record(metric, 17.0);
    CHECK(ovpc_annotate("retained-note", "keep on failure").status == OVPC_API_SUCCESS);
    ovpc_session_end(session);
    CHECK(api.stop().status == OVPC_API_SUCCESS);
    contract_snapshot* snapshot = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &snapshot).status == OVPC_API_SUCCESS);
    const contract_observation* value = contract_find(&api, snapshot, "process.memory.rss_bytes");
    CHECK(value && value->valid);
    const double observed_at = value->timestamp;
    api.destroy(snapshot);
    char* before = contract_run();
    CHECK(before && contract_sample_count(before, "contract.retained") == 1);
    CHECK(strstr(before, "retained-window") && strstr(before, "retained-note"));
    atomic_store(&fail_create, true);
    CHECK(api.start().status == OVPC_API_ERROR_IO);
    CHECK(api.initialized() && !api.collecting());
    char* after = contract_run();
    const bool comparable = after && exclude_live_hardware(before) && exclude_live_hardware(after);
    const bool identical = comparable && !strcmp(before, after);
    if (!identical)
    {
        size_t offset = 0;
        if (after)
        {
            while (before[offset] && before[offset] == after[offset]) ++offset;
            const size_t context = offset > 100 ? offset - 100 : 0;
            fprintf(stderr, "restart recorded export first difference at byte %zu (before=%zu after=%zu)\n",
                    offset, strlen(before), strlen(after));
            fprintf(stderr, "before: %.300s\nafter:  %.300s\n", before + context, after + context);
        }
        free(before);
        free(after);
        (void)ovpc_shutdown();
    }
    CHECK(identical);
    CHECK(api.capture(CONTRACT_LATEST, &snapshot).status == OVPC_API_SUCCESS);
    value = contract_find(&api, snapshot, "process.memory.rss_bytes");
    CHECK(value && value->valid && value->timestamp == observed_at);
    api.destroy(snapshot);
    free(before);
    free(after);
    CHECK(api.start().status == OVPC_API_SUCCESS);
    ovpc_record(metric, 23.0); /* Existing registrations survive a successful retry. */
    CHECK(api.stop().status == OVPC_API_SUCCESS);
    after = contract_run();
    CHECK(after && contract_sample_count(after, "contract.retained") == 1);
    CHECK(!strstr(after, "retained-window") && !strstr(after, "retained-note"));
    CHECK(ovpc_last(metric) == 23.0);
    free(after);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

int main(int argc, char** argv)
{
    alarm(10);
    CHECK(argc == 2);
    if (!strcmp(argv[1], "rss_validity")) return rss_validity();
    if (!strcmp(argv[1], "cpu_validity")) return cpu_source_validity();
    if (!strcmp(argv[1], "io_validity")) return io_source_validity();
    if (!strcmp(argv[1], "reinitialize")) return source_reinitialize();
    if (!strcmp(argv[1], "rates")) return rate_isolation();
    if (!strcmp(argv[1], "start_failure")) return start_failure();
    if (!strcmp(argv[1], "restart_failure")) return restart_failure();
    fprintf(stderr, "unknown mode: %s\n", argv[1]);
    return 1;
}
