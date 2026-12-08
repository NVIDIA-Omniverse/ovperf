/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * A FIFO reader created by fork must be able to release an already pending
 * export. A slow direct writer must not pin shutdown through automatic or
 * manual flush publication. Only the watchdog uses a timeout: all test
 * interleavings are established by the actual open/write/close boundaries.
 */
#define _GNU_SOURCE
#include <ovperf_collector/ovperf_collector_config.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); exit(1); } } while (0)

enum thread_role { OTHER, MAIN, DIRECT, MANUAL, CHILD };
static _Thread_local enum thread_role role;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
static bool fifo_mode, writer_held, release_writer, flush_closed;
static FILE* flush_stream;
static char target[128], received[128], child_output[128];
static char* documents[2];
static size_t lengths[2];
static int direct_result;
static ovpc_api_status_t manual_status;

FILE* __real_fopen(const char*, const char*);
size_t __real_fwrite(const void*, size_t, size_t, FILE*);
int __real_fclose(FILE*);

FILE* __wrap_fopen(const char* path, const char* mode)
{
    if (role == DIRECT && fifo_mode && !strcmp(path, target))
    {
        CHECK(!strcmp(mode, "w"));
        pthread_mutex_lock(&lock);
        /* The library has entered the direct-open path. No FIFO reader exists
         * until fork succeeds; this real open therefore cannot finish early. */
        writer_held = true;
        pthread_cond_broadcast(&changed);
        pthread_mutex_unlock(&lock);
    }
    return __real_fopen(path, mode);
}

size_t __wrap_fwrite(const void* data, size_t size, size_t count, FILE* stream)
{
    if (role == MAIN || role == CHILD) return __real_fwrite(data, size, count, stream);
    CHECK(size == 1 && count < SIZE_MAX - 1);
    const int index = role == DIRECT ? 0 : 1;
    pthread_mutex_lock(&lock);
    CHECK(!documents[index]);
    documents[index] = malloc(count + 2);
    CHECK(documents[index]);
    memcpy(documents[index], data, count);
    documents[index][count] = '\n';
    documents[index][count + 1] = '\0';
    lengths[index] = count + 1;
    if (index == 1) flush_stream = stream;
    if (role == DIRECT && !fifo_mode)
    {
        writer_held = true;
        pthread_cond_broadcast(&changed);
        while (!release_writer) pthread_cond_wait(&changed, &lock);
    }
    pthread_mutex_unlock(&lock);
    return __real_fwrite(data, size, count, stream);
}

int __wrap_fclose(FILE* stream)
{
    bool closing_flush = false;
    if (role == MANUAL || role == OTHER)
    {
        pthread_mutex_lock(&lock);
        closing_flush = stream == flush_stream;
        pthread_mutex_unlock(&lock);
    }
    const int result = __real_fclose(stream);
    if (closing_flush)
    {
        CHECK(result == 0);
        pthread_mutex_lock(&lock);
        flush_closed = true;
        pthread_cond_broadcast(&changed);
        pthread_mutex_unlock(&lock);
    }
    return result;
}

static void wait_for(const bool* condition)
{
    pthread_mutex_lock(&lock);
    while (!*condition) pthread_cond_wait(&changed, &lock);
    pthread_mutex_unlock(&lock);
}

static void initialize(bool collect)
{
    const ovpc_config_entry_t entries[] = {
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, false),
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_metric((ovpc_string_t){"*", 1}, false),
    };
    const ovpc_config_t config = {entries, sizeof entries / sizeof entries[0]};
    CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
    if (collect) CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
}

static int32_t record_values(int first, int last)
{
    const int32_t metric = ovpc_metric("lifecycle.value", "count");
    CHECK(metric >= 0);
    for (int value = first; value <= last; ++value) ovpc_record(metric, value);
    return metric;
}

static char* read_document(const char* path, size_t* length)
{
    FILE* stream = __real_fopen(path, "rb");
    CHECK(stream && fseek(stream, 0, SEEK_END) == 0);
    const long bytes = ftell(stream);
    CHECK(bytes >= 0 && fseek(stream, 0, SEEK_SET) == 0);
    char* document = malloc((size_t)bytes + 1);
    CHECK(document && fread(document, 1, (size_t)bytes, stream) == (size_t)bytes);
    CHECK(__real_fclose(stream) == 0);
    document[bytes] = '\0';
    *length = (size_t)bytes;
    return document;
}

static void check_samples(const char* document, unsigned count, const char* values)
{
    char count_field[64];
    CHECK(snprintf(count_field, sizeof count_field, "\"lifecycle.value\":{\"n\":%u,", count) > 0);
    CHECK(strstr(document, count_field));
    CHECK(strstr(document, values));
}

static void check_document(const char* path, int index, unsigned samples, const char* values)
{
    size_t length;
    char* actual = read_document(path, &length);
    CHECK(length == lengths[index] && !memcmp(actual, documents[index], length));
    check_samples(actual, samples, values);
    fprintf(stderr, "complete_document=%zu samples=%u\n", length, samples);
    free(actual);
}

static void* direct_export(void* unused)
{
    (void)unused;
    role = DIRECT;
    direct_result = ovpc_export_json(target, 0);
    return NULL;
}

static void* manual_flush(void* unused)
{
    (void)unused;
    role = MANUAL;
    manual_status = ovpc_flush_now().status;
    return NULL;
}

static void copy_fifo(void)
{
    const int input = open(target, O_RDONLY);
    CHECK(input >= 0);
    const int output = open(received, O_WRONLY | O_CREAT | O_EXCL, 0600);
    CHECK(output >= 0);
    char buffer[4096];
    ssize_t count;
    while ((count = read(input, buffer, sizeof buffer)) > 0)
    {
        ssize_t copied = 0;
        while (copied < count)
        {
            const ssize_t written = write(output, buffer + copied, (size_t)(count - copied));
            CHECK(written > 0);
            copied += written;
        }
    }
    CHECK(count == 0 && close(input) == 0 && close(output) == 0);
}

static void fork_independent_child(void)
{
    const pid_t child = fork();
    CHECK(child >= 0);
    if (!child)
    {
        alarm(5);
        role = CHILD;
        CHECK(!ovpc_is_initialized() && !ovpc_is_running());
        /* An idle initialized child exercises output ownership without creating
         * a post-fork thread, which the TSan runtime does not support. */
        initialize(false);
        CHECK(ovpc_is_initialized() && !ovpc_is_running());
        CHECK(ovpc_set_metadata("child.owner", "independent").status == OVPC_API_SUCCESS);
        /* This must finish while the parent's output ownership is still held,
         * including before the child creates the FIFO reader that releases it. */
        CHECK(ovpc_export_json(child_output, 0) == OVPC_OK);
        CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
        size_t length;
        char* document = read_document(child_output, &length);
        CHECK(length > 0 && document[length - 1] == '\n');
        CHECK(strstr(document, "\"child.owner\":\"independent\""));
        CHECK(strstr(document, "\"series\":[]"));
        free(document);
        CHECK(unlink(child_output) == 0);
        if (fifo_mode) copy_fifo();
        _exit(0);
    }
    int status;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void slow_writer_lifecycle(bool automatic, int32_t metric)
{
    ovpc_record(metric, 10);
    ovpc_record(metric, 11);
    CHECK(ovpc_set_auto_flush(target, automatic ? 1 : 0).status == OVPC_API_SUCCESS);
    pthread_t flusher;
    if (!automatic) CHECK(pthread_create(&flusher, NULL, manual_flush, NULL) == 0);
    wait_for(&flush_closed);
    check_samples(documents[0], 3, "\"v\":[7,8,9]");
    check_samples(documents[1], 5, "\"v\":[7,8,9,10,11]");
    fprintf(stderr, "%s snapshot closed; shutdown must finish with direct fwrite held\n",
            automatic ? "automatic" : "manual");
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(!ovpc_is_initialized() && ovpc_run_json(NULL, 0, 0) == 0);
    initialize(true);
    (void)record_values(42, 42);
    CHECK(ovpc_summary_json(NULL, 0, 0) > 0);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    fork_independent_child();
    pthread_mutex_lock(&lock);
    CHECK(!release_writer);
    release_writer = true;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
    if (!automatic)
    {
        CHECK(pthread_join(flusher, NULL) == 0);
        CHECK(manual_status == OVPC_API_SUCCESS);
    }
}

int main(int argc, char** argv)
{
    alarm(15);
    role = MAIN;
    CHECK(argc == 2);
    fifo_mode = !strcmp(argv[1], "fifo");
    const bool automatic = !strcmp(argv[1], "automatic");
    CHECK(fifo_mode || automatic || !strcmp(argv[1], "manual"));
    char directory[] = "ovpc-export-lifecycle-XXXXXX";
    CHECK(mkdtemp(directory));
    CHECK(snprintf(target, sizeof target, "%s/run.json", directory) > 0);
    CHECK(snprintf(received, sizeof received, "%s/received.json", directory) > 0);
    CHECK(snprintf(child_output, sizeof child_output, "%s/child.json", directory) > 0);
    if (fifo_mode) CHECK(mkfifo(target, 0600) == 0);
    initialize(true);
    const int32_t metric = record_values(7, 9);
    pthread_t writer;
    CHECK(pthread_create(&writer, NULL, direct_export, NULL) == 0);
    wait_for(&writer_held);
    if (fifo_mode)
    {
        fprintf(stderr, "FIFO writer pending without a reader; reader child must fork\n");
        fork_independent_child();
    }
    else slow_writer_lifecycle(automatic, metric);
    CHECK(pthread_join(writer, NULL) == 0 && direct_result == OVPC_OK);
    check_document(fifo_mode ? received : target, !fifo_mode && !automatic ? 1 : 0,
                   !fifo_mode && !automatic ? 5 : 3,
                   !fifo_mode && !automatic ? "\"v\":[7,8,9,10,11]" : "\"v\":[7,8,9]");
    if (ovpc_is_initialized()) CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(unlink(target) == 0);
    if (fifo_mode) CHECK(unlink(received) == 0);
    CHECK(rmdir(directory) == 0);
    free(documents[0]);
    free(documents[1]);
    fprintf(stderr, "export_lifecycle_%s=PASS\n", argv[1]);
    return 0;
}
