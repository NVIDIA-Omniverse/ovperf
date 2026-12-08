/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Public lifecycle and immutable snapshot contracts. Run each named mode in a
 * separate process. Link the shared collector; no internal production access.
 */
#define _GNU_SOURCE
#include "collection_contract_api.h"
#include <stdatomic.h>
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <execinfo.h>
#include <signal.h>
#endif

static contract_api api;

static int init_only(void)
{
    CHECK(contract_initialize("process.memory.rss_bytes", false, false).status == OVPC_API_SUCCESS);
    /* Initialization alone must not start collection. */
    CHECK(!ovpc_is_running());
    CHECK(contract_load(&api) == 0);
    CHECK(api.initialized() && !api.collecting());
    const int32_t metric = ovpc_metric("contract.manual", "count");
    CHECK(metric >= 0);
    ovpc_record(metric, 3);
    ovpc_record_at(metric, 4, ovpc_now());
    ovpc_frame_tick(0, "contract.frame", 0);
    CHECK(ovpc_session_begin("inactive") == 0);
    CHECK(ovpc_scope_begin(0, "inactive", 0, 0) == 0);
    contract_pause(150000000);
    char* json = contract_run();
    CHECK(json && strstr(json, "\"series\":[]"));
    free(json);
    CHECK(ovpc_now() > 0.1);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(!api.initialized() && !api.collecting());
    return 0;
}

static int ownership(void)
{
    CHECK(contract_load(&api) == 0);
    CHECK(api.start().status == OVPC_API_ERROR_NOT_RUNNING);
    CHECK(api.stop().status == OVPC_API_ERROR_NOT_RUNNING);
    CHECK(contract_initialize(NULL, false, false).status == OVPC_API_SUCCESS);
    CHECK(contract_initialize(NULL, false, false).status == OVPC_API_ERROR_ALREADY_RUNNING);
    const int32_t metric = ovpc_metric("contract.manual", "count");
    CHECK(metric >= 0);
    CHECK(api.start().status == OVPC_API_SUCCESS);
    const uint64_t first_session = ovpc_session_begin("first");
    CHECK(first_session != 0);
    ovpc_record(metric, 1);
    CHECK(api.start().status == OVPC_API_ERROR_ALREADY_RUNNING);
    ovpc_record(metric, 2);
    CHECK(api.stop().status == OVPC_API_SUCCESS);
    CHECK(api.collecting() && ovpc_is_running());
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(api.initialized() && api.collecting());
    ovpc_record(metric, 3);
    CHECK(api.stop().status == OVPC_API_SUCCESS);
    CHECK(api.initialized() && !api.collecting() && !ovpc_is_running());
    ovpc_record(metric, 999);
    char* json = contract_run();
    CHECK(json && contract_sample_count(json, "contract.manual") == 3);
    free(json);
    CHECK(ovpc_summary_json(NULL, 0, first_session) > 0);
    CHECK(api.start().status == OVPC_API_SUCCESS);
    CHECK(ovpc_summary_json(NULL, 0, first_session) == 0);
    ovpc_record(metric, 7); /* Registration survives a recording reset. */
    CHECK(api.stop().status == OVPC_API_SUCCESS);
    CHECK(ovpc_last(metric) == 7);
    json = contract_run();
    CHECK(json && contract_sample_count(json, "contract.manual") == 1);
    free(json);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(!api.initialized());
    return 0;
}

static int snapshots(void)
{
    CHECK(contract_load(&api) == 0);
    contract_snapshot* snapshot = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &snapshot).status == OVPC_API_ERROR_NOT_RUNNING);
    CHECK(snapshot == NULL);
    CHECK(contract_initialize("process.memory.rss_bytes", false, false).status == OVPC_API_SUCCESS);
    CHECK(api.capture(42, &snapshot).status == OVPC_API_ERROR_INVALID_ARGUMENT);
    CHECK(api.capture(CONTRACT_FRESH, NULL).status == OVPC_API_ERROR_INVALID_ARGUMENT);
    CHECK(api.capture(CONTRACT_LATEST, &snapshot).status == OVPC_API_SUCCESS);
    CHECK(api.count(snapshot) == 1);
    const contract_observation* value = contract_find(&api, snapshot, "process.memory.rss_bytes");
    CHECK(value && !value->valid && !value->fresh && isnan(value->value));
    CHECK(api.at(snapshot, api.count(snapshot)) == NULL);
    api.destroy(snapshot);
    const double before = contract_now();
    CHECK(api.capture(CONTRACT_FRESH, &snapshot).status == OVPC_API_SUCCESS);
    const double after = contract_now();
    CHECK(api.time(snapshot) >= before && api.time(snapshot) <= after);
    CHECK(api.count(snapshot) == 1);
    value = contract_find(&api, snapshot, "process.memory.rss_bytes");
    CHECK(value && value->valid && value->fresh && value->value > 0);
    CHECK(!strcmp(value->unit, "B"));
    CHECK(value->timestamp >= before && value->timestamp <= after);
    CHECK(value->age_seconds >= 0.0 && isfinite(value->age_seconds));
    const double first_value = value->value, first_time = value->timestamp;
    const char* borrowed = api.json(snapshot);
    CHECK(borrowed && strstr(borrowed, "ovperf_collector.snapshot.v1"));
    CHECK(strstr(borrowed, "\"mode\":\"fresh\""));
    CHECK(strstr(borrowed, "\"selection\":{") && strstr(borrowed, "\"enabled\":false"));
    CHECK(!strstr(borrowed, "\"series\":") && !strstr(borrowed, "\"summary\":"));
    char* saved_json = strdup(borrowed);
    CHECK(saved_json);
    contract_snapshot* latest = NULL;
    CHECK(api.capture(CONTRACT_LATEST, &latest).status == OVPC_API_SUCCESS);
    const contract_observation* cached = contract_find(&api, latest, "process.memory.rss_bytes");
    CHECK(cached && cached->valid && !cached->fresh);
    CHECK(cached->value == first_value && cached->timestamp == first_time);
    api.destroy(latest);
    for (int i = 0; i < 20; ++i)
    {
        contract_snapshot* next = NULL;
        CHECK(api.capture(CONTRACT_FRESH, &next).status == OVPC_API_SUCCESS);
        api.destroy(next);
    }
    char* run = contract_run();
    CHECK(run && strstr(run, "\"series\":[]"));
    free(run);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    /* Names, observations and JSON belong to the snapshot, not live state. */
    CHECK(!strcmp(saved_json, api.json(snapshot)));
    value = contract_find(&api, snapshot, "process.memory.rss_bytes");
    CHECK(value && value->value == first_value && value->timestamp == first_time);
    free(saved_json);
    api.destroy(snapshot);
    return 0;
}

static int scopes(void)
{
    CHECK(contract_load(&api) == 0);
    CHECK(contract_initialize(NULL, false, false).status == OVPC_API_SUCCESS);
    CHECK(isnan(api.scope_end_elapsed(0)));
    CHECK(api.start().status == OVPC_API_SUCCESS);
    const uint64_t scope = ovpc_scope_begin(0, "elapsed", 0, 0);
    CHECK(scope);
    contract_pause(2000000);
    const double elapsed = api.scope_end_elapsed(scope);
    CHECK(elapsed > 0.0 && isfinite(elapsed));
    const int32_t metric = ovpc_metric("scope.elapsed.duration_ms", "ms");
    CHECK(metric >= 0 && fabs(ovpc_last(metric) / 1000.0 - elapsed) < 1e-12);
    CHECK(isnan(api.scope_end_elapsed(scope)));
    CHECK(api.stop().status == OVPC_API_SUCCESS);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int scopes_full(void)
{
    CHECK(contract_load(&api) == 0);
    CHECK(contract_initialize(NULL, false, false).status == OVPC_API_SUCCESS);
    CHECK(api.start().status == OVPC_API_SUCCESS);
    const int32_t existing = ovpc_metric_typed("scope.existing.duration_ms", "ms", OVPC_METRIC_DURATION);
    CHECK(existing >= 0);
    for (int i = 1; i < 4096; ++i)
    {
        char name[48];
        snprintf(name, sizeof name, "contract.full.%d", i);
        CHECK(ovpc_metric(name, "count") >= 0);
    }
    const uint64_t scope = ovpc_scope_begin(0, "no-slot", 0, 0);
    CHECK(scope == 0); /* No token or claimed recorded duration without storage. */
    CHECK(isnan(api.scope_end_elapsed(scope)));
    for (int i = 0; i < 64; ++i) CHECK(ovpc_scope_begin(0, "no-slot", 0, 0) == 0);
    const uint64_t valid_scope = ovpc_scope_begin(0, "existing", 0, 0);
    CHECK(valid_scope); /* Failed starts must not consume the TLS nesting stack. */
    const double elapsed = api.scope_end_elapsed(valid_scope);
    CHECK(isfinite(elapsed) && elapsed >= 0.0);
    CHECK(fabs(ovpc_last(existing) / 1000.0 - elapsed) < 1e-12);
    CHECK(api.stop().status == OVPC_API_SUCCESS);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int restart_anchors(void)
{
    CHECK(contract_load(&api) == 0);
    CHECK(contract_initialize(NULL, false, false).status == OVPC_API_SUCCESS);
    char* initial = contract_run();
    CHECK(initial);
    const char* anchor = strstr(initial, "{\"label\":\"init\"");
    CHECK(anchor);
    const char* end = strchr(anchor, '}');
    CHECK(end);
    const size_t length = (size_t)(end - anchor) + 1;
    char* retained_anchor = strndup(anchor, length);
    CHECK(retained_anchor);
    free(initial);
    for (int i = 0; i < 10; ++i)
    {
        CHECK(api.start().status == OVPC_API_SUCCESS);
        char* running = contract_run();
        CHECK(running && strstr(running, retained_anchor));
        CHECK(!strstr(running, "\"label\":\"stop\""));
        free(running);
        CHECK(api.stop().status == OVPC_API_SUCCESS);
        char* stopped = contract_run();
        CHECK(stopped && strstr(stopped, retained_anchor));
        const char* stop = strstr(stopped, "\"label\":\"stop\"");
        CHECK(stop && !strstr(stop + 1, "\"label\":\"stop\""));
        free(stopped);
    }
    free(retained_anchor);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static atomic_int callback_count;
static atomic_int callback_errors;
static void callback(const ovpc_gauge_event_t* event, void* data)
{
    (void)event; (void)data;
    contract_snapshot* snapshot = NULL;
    int errors = 0;
    errors += api.start().status != OVPC_API_ERROR_INVALID_ARGUMENT;
    errors += api.stop().status != OVPC_API_ERROR_INVALID_ARGUMENT;
    errors += ovpc_initialize(NULL).status != OVPC_API_ERROR_INVALID_ARGUMENT;
    errors += ovpc_shutdown().status != OVPC_API_ERROR_INVALID_ARGUMENT;
    errors += api.capture(CONTRACT_FRESH, &snapshot).status != OVPC_API_ERROR_INVALID_ARGUMENT;
    errors += snapshot != NULL;
    if (snapshot) api.destroy(snapshot);
    atomic_fetch_add(&callback_errors, errors);
    atomic_fetch_add(&callback_count, 1);
}

static int callbacks(void)
{
    CHECK(contract_load(&api) == 0);
    CHECK(contract_initialize("process.memory.rss_bytes", false, false).status == OVPC_API_SUCCESS);
    CHECK(ovpc_set_gauge_callback(callback, NULL).status == OVPC_API_SUCCESS);
    contract_snapshot* snapshot = NULL;
    CHECK(api.capture(CONTRACT_FRESH, &snapshot).status == OVPC_API_SUCCESS);
    api.destroy(snapshot);
    CHECK(atomic_load(&callback_count) == 0);
    CHECK(api.start().status == OVPC_API_SUCCESS);
    ovpc_record(ovpc_metric("contract.callback", "count"), 1);
    const double deadline = contract_now() + 1.0;
    while (atomic_load(&callback_count) < 2 && contract_now() < deadline) contract_pause(1000000);
    CHECK(api.stop().status == OVPC_API_SUCCESS);
    CHECK(atomic_load(&callback_count) >= 2 && atomic_load(&callback_errors) == 0);
    CHECK(ovpc_set_gauge_callback(NULL, NULL).status == OVPC_API_SUCCESS);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

#ifndef _WIN32
static void fork_progress(const char* message, size_t size)
{
    const ssize_t written = write(STDERR_FILENO, message, size);
    (void)written;
}

#ifdef __APPLE__
/* The forking thread is the only thread in the child, so the alarm interrupts
 * the stalled call itself: its stack names what blocked, which the progress
 * lines alone cannot. backtrace() is first called before the fork, so the
 * handler does not load or allocate anything. */
static void fork_child_stalled(int signal_number)
{
    void* frames[64];
    const int depth = backtrace(frames, 64);
    fork_progress("fork child: stalled at\n", sizeof("fork child: stalled at\n") - 1);
    backtrace_symbols_fd(frames, depth, STDERR_FILENO);
    signal(signal_number, SIG_DFL);
    raise(signal_number);
}
#endif

/* One pass with a parent that is not collecting, then one with a parent that is. */
static int forked(int passes)
{
    CHECK(contract_load(&api) == 0);
#ifdef __APPLE__
    void* warm[1];
    (void)backtrace(warm, 1);
#endif
    for (int running = 0; running < passes; ++running)
    {
        CHECK(contract_initialize(NULL, false, false).status == OVPC_API_SUCCESS);
        CHECK(contract_initialize(NULL, false, false).status == OVPC_API_ERROR_ALREADY_RUNNING);
        if (running) CHECK(api.start().status == OVPC_API_SUCCESS);
        const pid_t child = fork();
        CHECK(child >= 0);
        if (child == 0)
        {
#ifdef __APPLE__
            signal(SIGALRM, fork_child_stalled);
#endif
            alarm(3);
            /* Async-signal-safe progress survives an alarm and identifies the
             * operation that stalled, instead of only reporting wait status. */
            fork_progress("fork child: state\n", sizeof("fork child: state\n") - 1);
            if (api.initialized() || api.collecting() || ovpc_is_running()) _exit(10);
            fork_progress("fork child: initialize\n", sizeof("fork child: initialize\n") - 1);
            if (contract_initialize(NULL, false, false).status != OVPC_API_SUCCESS) _exit(11);
            fork_progress("fork child: start\n", sizeof("fork child: start\n") - 1);
            if (api.start().status != OVPC_API_SUCCESS) _exit(12);
            fork_progress("fork child: stop\n", sizeof("fork child: stop\n") - 1);
            if (api.stop().status != OVPC_API_SUCCESS) _exit(13);
            fork_progress("fork child: shutdown\n", sizeof("fork child: shutdown\n") - 1);
            if (ovpc_shutdown().status != OVPC_API_SUCCESS || api.initialized()) _exit(14);
            _exit(0);
        }
        int status = 0;
        CHECK(waitpid(child, &status, 0) == child);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
            fprintf(stderr, "fork child failed: parent_collecting=%d status=%d signal=%d exit=%d\n",
                    running, status, WIFSIGNALED(status) ? WTERMSIG(status) : 0,
                    WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
        CHECK(api.initialized() && api.collecting() == running);
        if (running) CHECK(api.stop().status == OVPC_API_SUCCESS);
        CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS && api.initialized());
        CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS && !api.initialized());
    }
    return 0;
}
#endif

static atomic_bool race_quit;
static atomic_int race_errors;
static atomic_int race_flushes;
static char race_path[96];
static void* snapshot_worker(void* argument)
{
    (void)argument;
    while (!atomic_load(&race_quit))
    {
        contract_snapshot* snapshot = NULL;
        const ovpc_api_status_t status = api.capture(CONTRACT_FRESH, &snapshot).status;
        if (status == OVPC_API_SUCCESS)
        {
            if (!snapshot || !api.json(snapshot) || !isfinite(api.time(snapshot)))
                atomic_fetch_add(&race_errors, 1);
            if (snapshot)
            {
                for (size_t i = 0; i < api.count(snapshot); ++i)
                {
                    const contract_observation* v = api.at(snapshot, i);
                    if (!v || !v->name || !v->unit || (v->valid && !isfinite(v->value)))
                        atomic_fetch_add(&race_errors, 1);
                }
                api.destroy(snapshot);
            }
            const ovpc_api_status_t flushed = ovpc_flush_now().status;
            if (flushed == OVPC_API_SUCCESS) atomic_fetch_add(&race_flushes, 1);
            else if (flushed != OVPC_API_ERROR_NOT_RUNNING &&
                     flushed != OVPC_API_ERROR_INVALID_ARGUMENT)
                atomic_fetch_add(&race_errors, 1);
        }
        else if (status != OVPC_API_ERROR_NOT_RUNNING || snapshot)
            atomic_fetch_add(&race_errors, 1);
    }
    return NULL;
}

static int snapshot_race(void)
{
    CHECK(contract_load(&api) == 0);
    snprintf(race_path, sizeof race_path, "collection-snapshot-race-%ld.json", (long)getpid());
    pthread_t workers[2];
    for (int i = 0; i < 2; ++i) CHECK(pthread_create(&workers[i], NULL, snapshot_worker, NULL) == 0);
    for (int i = 0; i < 40; ++i)
    {
        CHECK(contract_initialize("process.memory.rss_bytes", false, false).status == OVPC_API_SUCCESS);
        CHECK(ovpc_set_auto_flush(race_path, 0).status == OVPC_API_SUCCESS);
        CHECK(api.start().status == OVPC_API_SUCCESS);
        CHECK(api.start().status == OVPC_API_ERROR_ALREADY_RUNNING);
        const int32_t metric = ovpc_metric("contract.sentinel", "count");
        CHECK(metric >= 0);
        ovpc_record(metric, i + 1);
        contract_pause(3000000);
        CHECK(api.stop().status == OVPC_API_SUCCESS && api.collecting());
        CHECK(api.stop().status == OVPC_API_SUCCESS);
        char* before = contract_run();
        CHECK(before && contract_sample_count(before, "contract.sentinel") == 1);
        contract_snapshot* snapshot = NULL;
        CHECK(api.capture(CONTRACT_FRESH, &snapshot).status == OVPC_API_SUCCESS);
        api.destroy(snapshot);
        char* after = contract_run();
        CHECK(after);
        const char* previous_series = strstr(before, "\"series\":[");
        const char* current_series = strstr(after, "\"series\":[");
        CHECK(previous_series && current_series && !strcmp(previous_series, current_series));
        free(before);
        free(after);
        CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    }
    atomic_store(&race_quit, true);
    for (int i = 0; i < 2; ++i) CHECK(pthread_join(workers[i], NULL) == 0);
    CHECK(atomic_load(&race_errors) == 0 && atomic_load(&race_flushes) > 0);
    FILE* published = fopen(race_path, "rb");
    CHECK(published && fseek(published, 0, SEEK_END) == 0);
    const long size = ftell(published);
    CHECK(size > 0 && fseek(published, 0, SEEK_SET) == 0);
    char* json = malloc((size_t)size + 1);
    CHECK(json && fread(json, 1, (size_t)size, published) == (size_t)size);
    json[size] = '\0';
    CHECK(fclose(published) == 0);
    CHECK(json[0] == '{' && strstr(json, "ovperf_collector.run.v1") && strstr(json, "\"series\":["));
    long last = size - 1;
    while (last > 0 && (json[last] == '\n' || json[last] == '\r')) --last;
    CHECK(json[last] == '}');
    free(json);
    CHECK(ovpc_unlink(race_path) == 0);
    return 0;
}

int main(int argc, char** argv)
{
#ifndef _WIN32
    alarm(10);
#endif
    CHECK(argc == 2);
    if (!strcmp(argv[1], "init")) return init_only();
    if (!strcmp(argv[1], "ownership")) return ownership();
    if (!strcmp(argv[1], "snapshots")) return snapshots();
    if (!strcmp(argv[1], "scopes")) return scopes();
    if (!strcmp(argv[1], "scopes_full")) return scopes_full();
    if (!strcmp(argv[1], "restart_anchors")) return restart_anchors();
    if (!strcmp(argv[1], "callbacks")) return callbacks();
#ifndef _WIN32
    if (!strcmp(argv[1], "fork")) return forked(2);
    if (!strcmp(argv[1], "fork_idle")) return forked(1);
#endif
    if (!strcmp(argv[1], "race")) return snapshot_race();
    fprintf(stderr, "unknown mode: %s\n", argv[1]);
    return 1;
}
