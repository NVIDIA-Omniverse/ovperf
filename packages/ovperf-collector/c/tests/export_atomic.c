/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#define _GNU_SOURCE
#include <ovperf_collector/ovperf_collector_config.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <sys/wait.h>
#include <time.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
static bool held, released, capture, fail_write, second_started, second_done, first_closed;
static bool mixed;
static _Thread_local bool first;
static FILE* first_stream;
static char path[96];
static char* documents[2];
static size_t lengths[2];
static int first_result, second_result;

size_t __real_fwrite(const void*, size_t, size_t, FILE*);
size_t __wrap_fwrite(const void* data, size_t size, size_t count, FILE* stream)
{
    if (fail_write) { errno = ENOSPC; return 0; }
    if (capture)
    {
        pthread_mutex_lock(&lock);
        int index = first ? 0 : 1;
        lengths[index] = size * count;
        documents[index] = malloc(lengths[index]);
        CHECK(documents[index]);
        memcpy(documents[index], data, lengths[index]);
        if (first)
        {
            first_stream = stream;
            held = true;
            pthread_cond_broadcast(&changed);
            while (!released) pthread_cond_wait(&changed, &lock);
        }
        pthread_mutex_unlock(&lock);
    }
    return __real_fwrite(data, size, count, stream);
}
int __real_fclose(FILE*);
int __wrap_fclose(FILE* stream)
{
    const bool closing_first = first && stream == first_stream;
    const int rc = __real_fclose(stream);
    if (closing_first)
    {
        pthread_mutex_lock(&lock);
        first_closed = true;
        pthread_mutex_unlock(&lock);
    }
    return rc;
}
int __real_rename(const char*, const char*);
int __wrap_rename(const char* from, const char* to)
{
    if (mixed)
    {
        pthread_mutex_lock(&lock);
        CHECK(first_closed);
        pthread_mutex_unlock(&lock);
    }
    return __real_rename(from, to);
}
static void* export_first(void* unused)
{
    (void)unused;
    first = true;
    first_result = ovpc_export_json(path, 0);
    return NULL;
}
static void* export_second(void* unused)
{
    (void)unused;
    pthread_mutex_lock(&lock);
    second_started = true;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
    second_result = mixed ? (int)ovpc_flush_now().status : ovpc_export_json(path, 0);
    pthread_mutex_lock(&lock);
    second_done = true;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
    return NULL;
}
static void release_writer(void)
{
    pthread_mutex_lock(&lock);
    released = true;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&lock);
}
static void* release_later(void* unused)
{
    (void)unused;
    usleep(200000);
    release_writer();
    return NULL;
}
static char* read_document(size_t* size)
{
    FILE* f = fopen(path, "rb");
    CHECK(f && !fseek(f, 0, SEEK_END));
    long n = ftell(f);
    CHECK(n >= 0 && !fseek(f, 0, SEEK_SET));
    char* data = malloc((size_t)n + 1);
    CHECK(data && fread(data, 1, (size_t)n, f) == (size_t)n);
    CHECK(!fclose(f));
    data[n] = 0;
    *size = (size_t)n;
    return data;
}
int main(int argc, char** argv)
{
    alarm(10);
    CHECK(argc == 2);
    snprintf(path, sizeof path, "export-atomic-%ld.json", (long)getpid());
    const ovpc_config_entry_t entries[] = {
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, false),
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_metric((ovpc_string_t){"*", 1}, false),
    };
    const ovpc_config_t config = {entries, sizeof entries / sizeof entries[0]};
    CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    if (!strcmp(argv[1], "concurrent") || !strcmp(argv[1], "mixed") || !strcmp(argv[1], "fork"))
    {
        mixed = !strcmp(argv[1], "mixed");
        if (mixed) CHECK(ovpc_set_auto_flush(path, 60).status == OVPC_API_SUCCESS);
        capture = true;
        pthread_t writer;
        CHECK(!pthread_create(&writer, NULL, export_first, NULL));
        pthread_mutex_lock(&lock);
        while (!held) pthread_cond_wait(&changed, &lock);
        pthread_mutex_unlock(&lock);
        if (!strcmp(argv[1], "fork"))
        {
            pthread_t releaser;
            CHECK(!pthread_create(&releaser, NULL, release_later, NULL));
            pid_t child = fork();
            CHECK(child >= 0);
            if (!child)
            {
                alarm(3);
                capture = false;
                CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
                CHECK(ovpc_export_json(path, 0) == OVPC_OK);
                CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
                _exit(0);
            }
            int status;
            CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
            CHECK(!pthread_join(releaser, NULL) && !pthread_join(writer, NULL));
            CHECK(first_result == OVPC_OK);
            free(documents[0]);
            capture = false;
            goto cleanup;
        }
        int32_t metric = ovpc_metric("export.growth", "count");
        CHECK(metric >= 0);
        for (int i = 0; i < 2000; ++i) ovpc_record(metric, i);
        pthread_t second;
        CHECK(!pthread_create(&second, NULL, export_second, NULL));
        pthread_mutex_lock(&lock);
        while (!second_started) pthread_cond_wait(&changed, &lock);
        /* The second direct write may wait for the first. Allow an
         * unsynchronized implementation to finish its overlapping write. */
        struct timespec deadline;
        CHECK(!clock_gettime(CLOCK_REALTIME, &deadline));
        deadline.tv_nsec += 200000000;
        if (deadline.tv_nsec >= 1000000000) { ++deadline.tv_sec; deadline.tv_nsec -= 1000000000; }
        int waited = 0;
        while (!second_done && waited != ETIMEDOUT)
        {
            waited = pthread_cond_timedwait(&changed, &lock, &deadline);
            CHECK(!waited || waited == ETIMEDOUT);
        }
        pthread_mutex_unlock(&lock);
        release_writer();
        CHECK(!pthread_join(writer, NULL) && first_result == OVPC_OK);
        CHECK(!pthread_join(second, NULL) && second_result == 0);
        CHECK(lengths[1] > lengths[0] + 1000);
        capture = false;
        size_t size;
        char* actual = read_document(&size);
        bool complete = false;
        for (int i = 0; i < 2; ++i)
            complete |= size == lengths[i] + 1 && !memcmp(actual, documents[i], lengths[i]) && actual[size - 1] == '\n';
        fprintf(stderr, "published=%zu first=%zu second=%zu complete=%d\n", size, lengths[0], lengths[1], complete);
        CHECK(complete);
        free(actual);
        free(documents[0]);
        free(documents[1]);
    }
    else
    {
        CHECK(!strcmp(argv[1], "failure"));
        const char previous[] = "{\"previous_complete_document\":true}\n";
        FILE* f = fopen(path, "wb");
        CHECK(f && __real_fwrite(previous, 1, sizeof previous - 1, f) == sizeof previous - 1 && !fclose(f));
        fail_write = true;
        CHECK(ovpc_export_json(path, 0) == OVPC_ERR_IO);
        fail_write = false;
        size_t size;
        char* actual = read_document(&size);
        /* Direct export has always allowed partial output on I/O failure.
         * Require the actual error and successful recovery, not atomicity. */
        free(actual);
        CHECK(ovpc_export_json(path, 0) == OVPC_OK);
        actual = read_document(&size);
        CHECK(size > sizeof previous && actual[0] == '{' && actual[size - 1] == '\n');
        free(actual);
    }
cleanup:
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(!unlink(path));
    return 0;
}
