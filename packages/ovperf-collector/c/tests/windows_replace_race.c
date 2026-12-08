/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Public flush and direct export must serialize publication, including path
 * aliases. The private rename adapter relies on that caller-owned gate.
 */
#include "ovpc_platform.h"
#include <ovperf_collector/ovperf_collector_config.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s (Win32 %lu, errno %d)\n", __LINE__, #c, GetLastError(), errno); exit(2); } } while (0)
enum { WRITERS = 16, WRITES = 500 };
static volatile LONG failures, move_failures, snapshot_count;
static HANDLE start;
static char target[512], alias[512];
static _Thread_local int capture;
static struct { char* data; size_t size; } snapshots[WRITERS * WRITES];

static size_t __cdecl observed_write(const void* data, size_t size, size_t count, FILE* f)
{
    typedef size_t (__cdecl *fn_t)(const void*, size_t, size_t, FILE*);
    fn_t real = (fn_t)GetProcAddress(GetModuleHandleW(L"ucrtbase.dll"), "fwrite");
    CHECK(real);
    if (capture)
    {
        LONG index = InterlockedIncrement(&snapshot_count) - 1;
        CHECK(index < WRITERS * WRITES && size == 1);
        snapshots[index].data = malloc(count + 1);
        CHECK(snapshots[index].data);
        memcpy(snapshots[index].data, data, count);
        snapshots[index].data[count] = '\n';
        snapshots[index].size = count + 1;
    }
    return real(data, size, count, f);
}
size_t (__cdecl* __imp_fwrite)(const void*, size_t, size_t, FILE*) = observed_write;
size_t fwrite(const void* data, size_t size, size_t count, FILE* f)
{ return observed_write(data, size, count, f); }

static BOOL WINAPI observed_move(LPCWSTR from, LPCWSTR to, DWORD flags)
{
    typedef BOOL (WINAPI *fn_t)(LPCWSTR, LPCWSTR, DWORD);
    fn_t real = (fn_t)GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "MoveFileExW");
    CHECK(real);
    BOOL ok = real(from, to, flags);
    DWORD error = GetLastError();
    if (!ok && InterlockedIncrement(&move_failures) < 12)
        fprintf(stderr, "MoveFileExW tid=%lu error=%lu from=%ls to=%ls\n",
                GetCurrentThreadId(), error, from, to);
    SetLastError(error);
    return ok;
}
BOOL (WINAPI* __imp_MoveFileExW)(LPCWSTR, LPCWSTR, DWORD) = observed_move;

static void* writer(void* opaque)
{
    const unsigned index = (unsigned)(uintptr_t)opaque;
    CHECK(WaitForSingleObject(start, 10000) == WAIT_OBJECT_0);
    char value[512];
    memset(value, 'a' + index, sizeof value - 1);
    value[sizeof value - 1] = '\0';
    for (int i = 0; i < WRITES; ++i)
    {
        CHECK(ovpc_set_metadata("publication", i % 2 ? value : "").status == OVPC_API_SUCCESS);
        capture = 1;
        int ok = index % 2 ? ovpc_export_json(index % 4 == 1 ? alias : target, 0) == OVPC_OK
                           : ovpc_flush_now().status == OVPC_API_SUCCESS;
        capture = 0;
        if (!ok) InterlockedIncrement(&failures);
    }
    return NULL;
}
int main(void)
{
    CHECK(snprintf(target, sizeof target, "windows-replace-%lu.json", GetCurrentProcessId()) > 0);
    CHECK(GetFullPathNameA(target, sizeof alias, alias, NULL));
    /* Absolute/case aliases must participate in the same output ownership. */
    for (char* p = alias; *p; ++p) if (*p >= 'a' && *p <= 'z') *p -= 'a' - 'A';
    const ovpc_config_entry_t entries[] = {
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, false),
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_metric((ovpc_string_t){"*", 1}, false),
    };
    const ovpc_config_t config = {entries, sizeof entries / sizeof entries[0]};
    CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    CHECK(ovpc_set_auto_flush(target, 0).status == OVPC_API_SUCCESS);
    pthread_t threads[WRITERS];
    start = CreateEventW(NULL, TRUE, FALSE, NULL);
    CHECK(start);
    for (unsigned i = 0; i < WRITERS; ++i) CHECK(!pthread_create(&threads[i], NULL, writer, (void*)(uintptr_t)i));
    CHECK(SetEvent(start));
    for (unsigned i = 0; i < WRITERS; ++i)
    {
        CHECK(WaitForSingleObject(threads[i], 60000) == WAIT_OBJECT_0);
        CHECK(!pthread_join(threads[i], NULL));
    }
    CHECK(CloseHandle(start));
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(snapshot_count == WRITERS * WRITES);
    FILE* f = fopen(target, "rb");
    CHECK(f && !fseek(f, 0, SEEK_END));
    long length = ftell(f);
    CHECK(length > 0 && !fseek(f, 0, SEEK_SET));
    char* document = malloc((size_t)length);
    CHECK(document && fread(document, 1, (size_t)length, f) == (size_t)length && !fclose(f));
    int complete = 0;
    size_t smallest = SIZE_MAX, largest = 0;
    for (int i = 0; i < snapshot_count; ++i)
    {
        complete |= snapshots[i].size == (size_t)length && !memcmp(document, snapshots[i].data, (size_t)length);
        if (snapshots[i].size < smallest) smallest = snapshots[i].size;
        if (snapshots[i].size > largest) largest = snapshots[i].size;
        free(snapshots[i].data);
    }
    CHECK(complete && largest > smallest + 100);
    free(document);
    CHECK(!ovpc_unlink(target));
    char pattern[560];
    CHECK(snprintf(pattern, sizeof pattern, "%s.tmp.*", target) > 0);
    WIN32_FIND_DATAA entry;
    HANDLE search = FindFirstFileA(pattern, &entry);
    CHECK(search == INVALID_HANDLE_VALUE && GetLastError() == ERROR_FILE_NOT_FOUND);
    fprintf(stderr, "publications=%d failures=%ld transient_move_errors=%ld snapshot_sizes=%zu..%zu\n",
            WRITERS * WRITES, failures, move_failures, smallest, largest);
    return failures ? 1 : 0;
}
