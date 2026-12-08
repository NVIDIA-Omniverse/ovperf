/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Hold a complete smaller snapshot after opening its temporary, then publish
 * a larger snapshot before releasing it. Every published file must be one
 * complete document, never an overwritten prefix plus another writer's tail.
 */
#define _GNU_SOURCE
#include <ovperf_collector/ovperf_collector_config.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); exit(1); } } while (0)
enum failure { NONE, OPEN, FDOPEN, WRITE, NEWLINE, CLOSE, RENAME };
static enum failure fail_at;
static char target[512];
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t wake = PTHREAD_COND_INITIALIZER;
static FILE* streams[4];
static int pending_fd = -1, failed_fd = -1;
static int capture_count;
static int capture, held, release_first;
static char* snapshots[2];
static size_t lengths[2];
static ovpc_result_t first_result;

FILE* __real_fopen(const char*, const char*);
FILE* __real_fdopen(int, const char*);
int __real_mkstemp(char*);
size_t __real_fwrite(const void*, size_t, size_t, FILE*);
int __real_fputc(int, FILE*);
int __real_fclose(FILE*);
int __real_rename(const char*, const char*);

static int temporary(const char* path)
{
    size_t n = strlen(target);
    return n && !strncmp(path, target, n) && !strncmp(path + n, ".tmp", 4);
}
static void register_stream(FILE* f)
{
    if (!f) return;
    pthread_mutex_lock(&lock);
    for (int i = 0; i < 4; ++i)
        if (!streams[i]) { streams[i] = f; pthread_mutex_unlock(&lock); return; }
    CHECK(0);
}
static int is_stream(FILE* f)
{
    int found = 0;
    pthread_mutex_lock(&lock);
    for (int i = 0; i < 4; ++i) found |= streams[i] == f;
    pthread_mutex_unlock(&lock);
    return found;
}
FILE* __wrap_fopen(const char* path, const char* mode)
{
    const int selected = temporary(path);
    if (selected && fail_at == OPEN) { errno = EACCES; return NULL; }
    FILE* f = __real_fopen(path, mode);
    if (selected) register_stream(f);
    return f;
}
int __wrap_mkstemp(char* path)
{
    const int selected = temporary(path);
    if (selected && fail_at == OPEN) { errno = EACCES; return -1; }
    int fd = __real_mkstemp(path);
    if (selected)
    {
        pthread_mutex_lock(&lock);
        pending_fd = fd;
        pthread_mutex_unlock(&lock);
    }
    return fd;
}
FILE* __wrap_fdopen(int fd, const char* mode)
{
    pthread_mutex_lock(&lock);
    const int selected = fd == pending_fd;
    if (selected) pending_fd = -1;
    pthread_mutex_unlock(&lock);
    if (selected && fail_at == FDOPEN)
    {
        failed_fd = fd;
        errno = ENOMEM;
        return NULL;
    }
    FILE* f = __real_fdopen(fd, mode);
    if (selected) register_stream(f);
    return f;
}
size_t __wrap_fwrite(const void* data, size_t size, size_t count, FILE* f)
{
    if (!is_stream(f)) return __real_fwrite(data, size, count, f);
    if (fail_at == WRITE)
    {
        errno = ENOSPC;
        return count ? __real_fwrite(data, size, count - 1, f) : 0;
    }
    pthread_mutex_lock(&lock);
    if (capture)
    {
        CHECK(capture_count < 2 && size == 1);
        const int index = capture_count++;
        snapshots[index] = malloc(count + 1);
        CHECK(snapshots[index]);
        memcpy(snapshots[index], data, count);
        snapshots[index][count] = '\n';
        lengths[index] = count + 1;
        if (!index)
        {
            held = 1;
            pthread_cond_broadcast(&wake);
            while (!release_first) pthread_cond_wait(&wake, &lock);
        }
    }
    pthread_mutex_unlock(&lock);
    return __real_fwrite(data, size, count, f);
}
int __wrap_fputc(int c, FILE* f)
{
    if (is_stream(f) && fail_at == NEWLINE) { errno = ENOSPC; return EOF; }
    return __real_fputc(c, f);
}
int __wrap_fclose(FILE* f)
{
    int selected = 0;
    pthread_mutex_lock(&lock);
    for (int i = 0; i < 4; ++i)
        if (streams[i] == f) { streams[i] = NULL; selected = 1; }
    pthread_mutex_unlock(&lock);
    int rc = __real_fclose(f);
    if (selected && fail_at == CLOSE) { errno = ENOSPC; return EOF; }
    return rc;
}
int __wrap_rename(const char* from, const char* to)
{
    if (!strcmp(to, target) && fail_at == RENAME) { errno = EACCES; return -1; }
    return __real_rename(from, to);
}

static char* read_target(size_t* size)
{
    FILE* f = __real_fopen(target, "rb");
    CHECK(f && !fseek(f, 0, SEEK_END));
    long n = ftell(f);
    CHECK(n >= 0 && !fseek(f, 0, SEEK_SET));
    char* data = malloc((size_t)n + 1);
    CHECK(data && fread(data, 1, (size_t)n, f) == (size_t)n);
    CHECK(!__real_fclose(f));
    *size = (size_t)n;
    return data;
}
static void* flush_first(void* unused)
{
    (void)unused;
    first_result = ovpc_flush_now();
    return NULL;
}
static void concurrent_flush(int automatic)
{
    capture = 1;
    CHECK(ovpc_set_auto_flush(target, automatic ? 1 : 0).status == OVPC_API_SUCCESS);
    pthread_t writer;
    if (!automatic) CHECK(!pthread_create(&writer, NULL, flush_first, NULL));
    struct timespec deadline;
    CHECK(!clock_gettime(CLOCK_REALTIME, &deadline));
    deadline.tv_sec += 8;
    pthread_mutex_lock(&lock);
    while (!held) CHECK(!pthread_cond_timedwait(&wake, &lock, &deadline));
    pthread_mutex_unlock(&lock);
    /* Stop further automatic flushes while retaining the manual flush path. */
    CHECK(ovpc_set_auto_flush(target, 0).status == OVPC_API_SUCCESS);
    int32_t metric = ovpc_metric("flush.growth", "count");
    CHECK(metric >= 0);
    for (int i = 0; i < 2000; ++i) ovpc_record(metric, i);
    CHECK(ovpc_flush_now().status == OVPC_API_SUCCESS);
    size_t published_size;
    char* published = read_target(&published_size);
    CHECK(published_size == lengths[1] && !memcmp(published, snapshots[1], published_size));
    free(published);
    pthread_mutex_lock(&lock);
    CHECK(capture_count == 2 && lengths[1] > lengths[0] + 1000);
    release_first = 1;
    pthread_cond_broadcast(&wake);
    pthread_mutex_unlock(&lock);
    if (!automatic)
    {
        CHECK(!pthread_join(writer, NULL));
        CHECK(first_result.status == OVPC_API_SUCCESS);
    }
    /* Shutdown joins the automatic writer before inspecting its final file. */
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    size_t size;
    char* actual = read_target(&size);
    int complete = 0;
    for (int i = 0; i < 2; ++i)
        complete |= size == lengths[i] && !memcmp(actual, snapshots[i], size);
    fprintf(stderr, "published=%zu smaller=%zu larger=%zu complete=%d\n",
            size, lengths[0], lengths[1], complete);
    CHECK(complete);
    free(actual);
    free(snapshots[0]);
    free(snapshots[1]);
}
static void failed_flush(enum failure fault)
{
    const char prior[] = "{\"previous_complete_document\":true}\n";
    FILE* f = __real_fopen(target, "wb");
    CHECK(f && __real_fwrite(prior, 1, sizeof prior - 1, f) == sizeof prior - 1);
    CHECK(!__real_fclose(f));
    CHECK(ovpc_set_auto_flush(target, 0).status == OVPC_API_SUCCESS);
    fail_at = fault;
    const ovpc_result_t result = ovpc_flush_now();
    CHECK(result.status == OVPC_API_ERROR_IO);
    CHECK(ovpc_get_last_error().length > 0);
    fail_at = NONE;
    size_t size;
    char* actual = read_target(&size);
    CHECK(size == sizeof prior - 1 && !memcmp(actual, prior, size));
    free(actual);
    if (fault == FDOPEN)
        CHECK(failed_fd >= 0 && fcntl(failed_fd, F_GETFD) == -1 && errno == EBADF);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
}
int main(int argc, char** argv)
{
    CHECK(argc == 2);
    char directory[] = "ovpc-flush-XXXXXX";
    CHECK(mkdtemp(directory));
    CHECK(snprintf(target, sizeof target, "%s/run.json", directory) > 0);
    const ovpc_config_entry_t entries[] = {
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, false),
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_metric((ovpc_string_t){"*", 1}, false),
    };
    const ovpc_config_t config = {entries, sizeof entries / sizeof entries[0]};
    CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    if (!strcmp(argv[1], "manual_manual")) concurrent_flush(0);
    else if (!strcmp(argv[1], "auto_manual")) concurrent_flush(1);
    else
    {
        const char* modes[] = {"", "open", "fdopen", "write", "newline", "close", "rename"};
        enum failure fault = NONE;
        for (int i = OPEN; i <= RENAME; ++i)
            if (!strcmp(argv[1], modes[i])) fault = (enum failure)i;
        CHECK(fault != NONE);
        failed_flush(fault);
    }
    CHECK(!unlink(target));
    /* Any leaked temporary makes this fail, without deleting unknown files. */
    CHECK(!rmdir(directory));
    return 0;
}
