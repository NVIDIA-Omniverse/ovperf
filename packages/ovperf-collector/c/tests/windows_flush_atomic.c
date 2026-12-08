/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include "ovpc_platform.h"
#include <ovperf_collector/ovperf_collector_config.h>
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s (Win32 %lu, errno %d)\n", __LINE__, #c, GetLastError(), errno); exit(1); } } while (0)
enum failure { NONE, OPEN, FDOPEN, WRITE, NEWLINE, CLOSE, RENAME };
static enum failure fail_at;
static char target[512];
static wchar_t wide_target[512];
static SRWLOCK lock = SRWLOCK_INIT;
static FILE* streams[4];
static int pending_fd = -1, failed_fd = -1;
static int capture, capture_count;
static int crash_during_write;
static HANDLE held, release_first;
static char* snapshots[2];
static size_t lengths[2];
static ovpc_result_t first_result;
static HANDLE reader_blocked, reader_to_release;
static unsigned reader_move_calls;
static DWORD reader_move_error;
static int capture_snapshot;
static char* expected_snapshot;
static size_t expected_length;
static const DWORD* retry_errors;
static unsigned retry_error_count, retry_calls, retry_sleeps, retry_delay;
static HANDLE retry_started;
static int capture_direct, direct_result;
static FILE* direct_stream;
static HANDLE flush_closed;
static ovpc_result_t shutdown_result;

static FARPROC kernel(const char* name)
{
    FARPROC fn = GetProcAddress(GetModuleHandleW(L"kernel32.dll"), name);
    CHECK(fn);
    return fn;
}
static FARPROC crt(const char* name)
{
    FARPROC fn = GetProcAddress(GetModuleHandleW(L"ucrtbase.dll"), name);
    CHECK(fn);
    return fn;
}
static int selected(FILE* f)
{
    int found = 0;
    AcquireSRWLockExclusive(&lock);
    for (int i = 0; i < 4; ++i) found |= streams[i] == f;
    ReleaseSRWLockExclusive(&lock);
    return found;
}
static HANDLE WINAPI controlled_create(LPCWSTR path, DWORD access, DWORD share,
    LPSECURITY_ATTRIBUTES security, DWORD disposition, DWORD flags, HANDLE template_file)
{
    typedef HANDLE (WINAPI *fn_t)(LPCWSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE);
    if (fail_at == OPEN && disposition == CREATE_NEW && wcsstr(path, L".tmp"))
    { SetLastError(ERROR_ACCESS_DENIED); return INVALID_HANDLE_VALUE; }
    return ((fn_t)kernel("CreateFileW"))(path, access, share, security, disposition, flags, template_file);
}
static int __cdecl controlled_open_handle(intptr_t handle, int flags)
{
    typedef int (__cdecl *fn_t)(intptr_t, int);
    int fd = ((fn_t)crt("_open_osfhandle"))(handle, flags);
    AcquireSRWLockExclusive(&lock);
    pending_fd = fd;
    ReleaseSRWLockExclusive(&lock);
    return fd;
}
static FILE* __cdecl controlled_fdopen(int fd, const char* mode)
{
    typedef FILE* (__cdecl *fn_t)(int, const char*);
    AcquireSRWLockExclusive(&lock);
    int tracked = fd == pending_fd;
    if (tracked) pending_fd = -1;
    ReleaseSRWLockExclusive(&lock);
    if (tracked && fail_at == FDOPEN)
    { failed_fd = fd; errno = ENOMEM; return NULL; }
    FILE* f = ((fn_t)crt("_fdopen"))(fd, mode);
    if (tracked && f)
    {
        AcquireSRWLockExclusive(&lock);
        int i;
        for (i = 0; i < 4 && streams[i]; ++i) {}
        CHECK(i < 4);
        streams[i] = f;
        ReleaseSRWLockExclusive(&lock);
    }
    return f;
}
static FILE* __cdecl controlled_fopen(const wchar_t* path, const wchar_t* mode)
{
    typedef FILE* (__cdecl *fn_t)(const wchar_t*, const wchar_t*);
    FILE* f = ((fn_t)crt("_wfopen"))(path, mode);
    if (f && capture_direct && !_wcsicmp(path, wide_target))
    {
        AcquireSRWLockExclusive(&lock);
        CHECK(!streams[0]);
        streams[0] = direct_stream = f;
        ReleaseSRWLockExclusive(&lock);
    }
    return f;
}
static size_t __cdecl controlled_write(const void* data, size_t size, size_t count, FILE* f)
{
    typedef size_t (__cdecl *fn_t)(const void*, size_t, size_t, FILE*);
    fn_t real = (fn_t)crt("fwrite");
    if (!selected(f)) return real(data, size, count, f);
    if (crash_during_write)
    {
        CHECK(size == 1 && count > 2 && real(data, size, count / 2, f) == count / 2);
        CHECK(!fflush(f));
        ExitProcess(23);
    }
    if (fail_at == WRITE)
    { errno = ENOSPC; return count ? real(data, size, count - 1, f) : 0; }
    if (capture_snapshot)
    {
        CHECK(!expected_snapshot && size == 1);
        expected_snapshot = malloc(count + 1);
        CHECK(expected_snapshot);
        memcpy(expected_snapshot, data, count);
        expected_snapshot[count] = '\n';
        expected_length = count + 1;
    }
    int first = 0;
    AcquireSRWLockExclusive(&lock);
    if (capture)
    {
        CHECK(capture_count < 2 && size == 1);
        int index = capture_count++;
        snapshots[index] = malloc(count + 1);
        CHECK(snapshots[index]);
        memcpy(snapshots[index], data, count);
        snapshots[index][count] = '\n';
        lengths[index] = count + 1;
        first = index == 0;
    }
    ReleaseSRWLockExclusive(&lock);
    if (first)
    {
        CHECK(SetEvent(held));
        CHECK(WaitForSingleObject(release_first, 10000) == WAIT_OBJECT_0);
    }
    return real(data, size, count, f);
}
static int __cdecl controlled_newline(int c, FILE* f)
{
    typedef int (__cdecl *fn_t)(int, FILE*);
    if (selected(f) && fail_at == NEWLINE) { errno = ENOSPC; return EOF; }
    return ((fn_t)crt("fputc"))(c, f);
}
static int __cdecl controlled_close(FILE* f)
{
    typedef int (__cdecl *fn_t)(FILE*);
    int tracked = 0;
    AcquireSRWLockExclusive(&lock);
    for (int i = 0; i < 4; ++i)
        if (streams[i] == f) { streams[i] = NULL; tracked = 1; }
    ReleaseSRWLockExclusive(&lock);
    const int closing_flush = tracked && f != direct_stream && flush_closed;
    int rc = ((fn_t)crt("fclose"))(f);
    if (tracked && fail_at == CLOSE) { errno = ENOSPC; return EOF; }
    if (closing_flush) CHECK(SetEvent(flush_closed));
    return rc;
}
static BOOL WINAPI controlled_move(LPCWSTR from, LPCWSTR to, DWORD flags)
{
    typedef BOOL (WINAPI *fn_t)(LPCWSTR, LPCWSTR, DWORD);
    if (retry_errors)
    {
        CHECK(retry_calls < retry_error_count);
        DWORD error = retry_errors[retry_calls++];
        if (error)
        {
            if (retry_started) CHECK(SetEvent(retry_started));
            SetLastError(error);
            return FALSE;
        }
    }
    if (fail_at == RENAME && !_wcsicmp(to, wide_target))
    { SetLastError(ERROR_ACCESS_DENIED); return FALSE; }
    BOOL ok = ((fn_t)kernel("MoveFileExW"))(from, to, flags);
    DWORD error = GetLastError();
    if (reader_blocked && !_wcsicmp(to, wide_target))
    {
        ++reader_move_calls;
        if (!ok)
        {
            reader_move_error = error;
            CHECK(SetEvent(reader_blocked));
        }
    }
    SetLastError(error);
    return ok;
}
static void WINAPI controlled_sleep(DWORD delay)
{
    typedef void (WINAPI *fn_t)(DWORD);
    if (retry_errors)
    {
        ++retry_sleeps;
        retry_delay += delay;
        CHECK(delay == 10 && retry_sleeps <= 10);
        SetLastError(ERROR_INVALID_DATA);
        return;
    }
    ((fn_t)kernel("Sleep"))(delay);
}

/* Override only this executable's imports; the production DLL has no hooks. */
HANDLE (WINAPI* __imp_CreateFileW)(LPCWSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE) = controlled_create;
int (__cdecl* __imp__open_osfhandle)(intptr_t, int) = controlled_open_handle;
FILE* (__cdecl* __imp__fdopen)(int, const char*) = controlled_fdopen;
FILE* (__cdecl* __imp__wfopen)(const wchar_t*, const wchar_t*) = controlled_fopen;
size_t (__cdecl* __imp_fwrite)(const void*, size_t, size_t, FILE*) = controlled_write;
int (__cdecl* __imp_fputc)(int, FILE*) = controlled_newline;
int (__cdecl* __imp_fclose)(FILE*) = controlled_close;
BOOL (WINAPI* __imp_MoveFileExW)(LPCWSTR, LPCWSTR, DWORD) = controlled_move;
void (WINAPI* __imp_Sleep)(DWORD) = controlled_sleep;

/* MinGW's stdio helpers also reference the direct symbols. Supply those
 * thunks here so linking them cannot pull a second CRT import definition. */
size_t fwrite(const void* data, size_t size, size_t count, FILE* f)
{ return controlled_write(data, size, count, f); }
int fputc(int c, FILE* f) { return controlled_newline(c, f); }
int fclose(FILE* f) { return controlled_close(f); }

static char* read_target(size_t* size)
{
    FILE* f = fopen(target, "rb");
    CHECK(f && !fseek(f, 0, SEEK_END));
    long n = ftell(f);
    CHECK(n >= 0 && !fseek(f, 0, SEEK_SET));
    char* data = malloc((size_t)n + 1);
    CHECK(data && fread(data, 1, (size_t)n, f) == (size_t)n);
    CHECK(!fclose(f));
    *size = (size_t)n;
    return data;
}
static void no_temporaries(void)
{
    wchar_t pattern[560];
    CHECK(swprintf(pattern, 560, L"%ls.tmp*", wide_target) > 0);
    WIN32_FIND_DATAW entry;
    HANDLE search = FindFirstFileW(pattern, &entry);
    CHECK(search == INVALID_HANDLE_VALUE && GetLastError() == ERROR_FILE_NOT_FOUND);
}
static void* first_writer(void* unused)
{
    (void)unused;
    first_result = ovpc_flush_now();
    return NULL;
}
static void concurrent_flush(int automatic)
{
    capture = 1;
    held = CreateEventW(NULL, TRUE, FALSE, NULL);
    release_first = CreateEventW(NULL, TRUE, FALSE, NULL);
    CHECK(held && release_first);
    CHECK(ovpc_set_auto_flush(target, automatic ? 1 : 0).status == OVPC_API_SUCCESS);
    pthread_t writer;
    if (!automatic) CHECK(!pthread_create(&writer, NULL, first_writer, NULL));
    CHECK(WaitForSingleObject(held, 10000) == WAIT_OBJECT_0);
    CHECK(ovpc_set_auto_flush(target, 0).status == OVPC_API_SUCCESS);
    int32_t metric = ovpc_metric("flush.growth", "count");
    CHECK(metric >= 0);
    for (int i = 0; i < 2000; ++i) ovpc_record(metric, i);
    CHECK(ovpc_flush_now().status == OVPC_API_SUCCESS);
    size_t size;
    char* published = read_target(&size);
    CHECK(size == lengths[1] && !memcmp(published, snapshots[1], size));
    free(published);
    CHECK(capture_count == 2 && lengths[1] > lengths[0] + 1000);
    CHECK(SetEvent(release_first));
    if (!automatic)
    {
        CHECK(WaitForSingleObject(writer, 10000) == WAIT_OBJECT_0);
        CHECK(!pthread_join(writer, NULL));
        CHECK(first_result.status == OVPC_API_SUCCESS);
    }
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    char* actual = read_target(&size);
    int complete = 0;
    for (int i = 0; i < 2; ++i)
        complete |= size == lengths[i] && !memcmp(actual, snapshots[i], size);
    CHECK(complete);
    free(actual);
    free(snapshots[0]); free(snapshots[1]);
    CHECK(CloseHandle(held) && CloseHandle(release_first));
    no_temporaries();
}
static void* direct_writer(void* unused)
{
    (void)unused;
    direct_result = ovpc_export_json(target, 0);
    return NULL;
}
static void* shutdown_collector(void* unused)
{
    (void)unused;
    shutdown_result = ovpc_shutdown();
    return NULL;
}
static void flush_lifecycle(int automatic)
{
    capture = capture_direct = 1;
    held = CreateEventW(NULL, TRUE, FALSE, NULL);
    release_first = CreateEventW(NULL, TRUE, FALSE, NULL);
    flush_closed = CreateEventW(NULL, TRUE, FALSE, NULL);
    CHECK(held && release_first && flush_closed);
    CHECK(ovpc_set_auto_flush(target, 0).status == OVPC_API_SUCCESS);
    pthread_t direct, writer, shutdown;
    CHECK(!pthread_create(&direct, NULL, direct_writer, NULL));
    CHECK(WaitForSingleObject(held, 10000) == WAIT_OBJECT_0);
    int32_t metric = ovpc_metric("flush.growth", "count");
    CHECK(metric >= 0);
    for (int i = 0; i < 2000; ++i) ovpc_record(metric, i);
    if (automatic) CHECK(ovpc_set_auto_flush(target, 1).status == OVPC_API_SUCCESS);
    else CHECK(!pthread_create(&writer, NULL, first_writer, NULL));
    CHECK(WaitForSingleObject(flush_closed, 10000) == WAIT_OBJECT_0);
    CHECK(ovpc_set_auto_flush(target, 0).status == OVPC_API_SUCCESS);
    CHECK(capture_count == 2 && lengths[1] > lengths[0] + 1000);
    CHECK(!pthread_create(&shutdown, NULL, shutdown_collector, NULL));
    DWORD stopped_while_blocked = WaitForSingleObject(shutdown, 3000);
    fprintf(stderr, "flush lifecycle automatic=%d shutdown_wait=%lu\n", automatic, stopped_while_blocked);
    if (automatic && stopped_while_blocked == WAIT_OBJECT_0) no_temporaries();
    CHECK(SetEvent(release_first));
    CHECK(WaitForSingleObject(direct, 10000) == WAIT_OBJECT_0);
    CHECK(!pthread_join(direct, NULL) && direct_result == OVPC_OK);
    if (!automatic)
    {
        CHECK(WaitForSingleObject(writer, 10000) == WAIT_OBJECT_0);
        CHECK(!pthread_join(writer, NULL) && first_result.status == OVPC_API_SUCCESS);
    }
    CHECK(WaitForSingleObject(shutdown, 10000) == WAIT_OBJECT_0);
    CHECK(!pthread_join(shutdown, NULL) && shutdown_result.status == OVPC_API_SUCCESS);
    CHECK(stopped_while_blocked == WAIT_OBJECT_0);
    size_t size;
    char* actual = read_target(&size);
    const int final_snapshot = automatic ? 0 : 1;
    CHECK(size == lengths[final_snapshot] && !memcmp(actual, snapshots[final_snapshot], size));
    free(actual);
    free(snapshots[0]); free(snapshots[1]);
    CHECK(CloseHandle(held) && CloseHandle(release_first) && CloseHandle(flush_closed));
    flush_closed = NULL;
    no_temporaries();
}
static void failed_flush(enum failure fault, int external_reader, int readonly)
{
    const char prior[] = "{\"previous_complete_document\":true}\n";
    FILE* f = fopen(target, "wb");
    CHECK(f && fwrite(prior, 1, sizeof prior - 1, f) == sizeof prior - 1 && !fclose(f));
    CHECK(ovpc_set_auto_flush(target, 0).status == OVPC_API_SUCCESS);
    HANDLE reader = INVALID_HANDLE_VALUE;
    if (external_reader)
    {
        reader = CreateFileW(wide_target, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, 0, NULL);
        CHECK(reader != INVALID_HANDLE_VALUE);
    }
    if (readonly) CHECK(SetFileAttributesW(wide_target, FILE_ATTRIBUTE_READONLY));
    fail_at = fault;
    CHECK(ovpc_flush_now().status == OVPC_API_ERROR_IO);
    fail_at = NONE;
    if (external_reader) CHECK(CloseHandle(reader));
    if (readonly) CHECK(SetFileAttributesW(wide_target, FILE_ATTRIBUTE_NORMAL));
    if (failed_fd >= 0)
    {
        /* _get_osfhandle would invoke UCRT's invalid-parameter handler for a
         * closed descriptor. The next open must reuse the released slot. */
        int fd = _open(target, _O_RDONLY | _O_BINARY);
        CHECK(fd == failed_fd);
        CHECK(!_close(fd));
    }
    size_t size;
    char* actual = read_target(&size);
    CHECK(size == sizeof prior - 1 && !memcmp(actual, prior, size));
    free(actual);
    no_temporaries();
    CHECK(ovpc_flush_now().status == OVPC_API_SUCCESS);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    no_temporaries();
}
static void* release_reader(void* unused)
{
    (void)unused;
    CHECK(WaitForSingleObject(reader_blocked, 10000) == WAIT_OBJECT_0);
    Sleep(20);
    CHECK(CloseHandle(reader_to_release));
    return NULL;
}
static void transient_reader(void)
{
    const char prior[] = "{\"previous_complete_document\":true}\n";
    FILE* f = fopen(target, "wb");
    CHECK(f && fwrite(prior, 1, sizeof prior - 1, f) == sizeof prior - 1 && !fclose(f));
    CHECK(ovpc_set_auto_flush(target, 0).status == OVPC_API_SUCCESS);
    reader_to_release = CreateFileW(wide_target, GENERIC_READ, FILE_SHARE_READ,
                                   NULL, OPEN_EXISTING, 0, NULL);
    CHECK(reader_to_release != INVALID_HANDLE_VALUE);
    reader_blocked = CreateEventW(NULL, TRUE, FALSE, NULL);
    CHECK(reader_blocked);
    pthread_t reader;
    CHECK(!pthread_create(&reader, NULL, release_reader, NULL));
    capture_snapshot = 1;
    ovpc_result_t result = ovpc_flush_now();
    capture_snapshot = 0;
    CHECK(WaitForSingleObject(reader, 10000) == WAIT_OBJECT_0);
    CHECK(!pthread_join(reader, NULL));
    CHECK(CloseHandle(reader_blocked));
    reader_blocked = NULL;
    fprintf(stderr, "transient reader: MoveFileExW calls=%u error=%lu status=%d\n",
            reader_move_calls, reader_move_error, result.status);
    CHECK(reader_move_error == ERROR_SHARING_VIOLATION || reader_move_error == ERROR_ACCESS_DENIED);
    CHECK(result.status == OVPC_API_SUCCESS && reader_move_calls > 1);
    size_t size;
    char* actual = read_target(&size);
    CHECK(size == expected_length && !memcmp(actual, expected_snapshot, size));
    free(actual);
    free(expected_snapshot);
    no_temporaries();
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
}
static void retry_case(const DWORD* errors, unsigned count, unsigned sleeps, DWORD final_error, bool retry)
{
    const char prior[] = "{\"previous_complete_document\":true}\n";
    const char next[] = "{\"replacement_complete_document\":true}\n";
    char source[560];
    CHECK(snprintf(source, sizeof source, "%s.tmp.retry", target) > 0);
    FILE* f = fopen(target, "wb");
    CHECK(f && fwrite(prior, 1, sizeof prior - 1, f) == sizeof prior - 1 && !fclose(f));
    f = fopen(source, "wb");
    CHECK(f && fwrite(next, 1, sizeof next - 1, f) == sizeof next - 1 && !fclose(f));
    retry_errors = errors;
    retry_error_count = count;
    retry_calls = retry_sleeps = retry_delay = 0;
    /* The helper requires caller serialization. This policy probe is single
     * threaded; public concurrent publication is covered by replace_race. */
    int rc = ovpc_rename(source, target, retry);
    DWORD error = GetLastError();
    retry_errors = NULL;
    CHECK(rc == (final_error ? -1 : 0));
    CHECK(retry_calls == count && retry_sleeps == sleeps && retry_delay == sleeps * 10);
    if (final_error)
    {
        CHECK(error == final_error);
        f = fopen(source, "rb");
        char data[sizeof next];
        CHECK(f && fread(data, 1, sizeof data, f) == sizeof next - 1 && !fclose(f));
        CHECK(!memcmp(data, next, sizeof next - 1));
        CHECK(!ovpc_unlink(source));
    }
    else CHECK(GetFileAttributesA(source) == INVALID_FILE_ATTRIBUTES && GetLastError() == ERROR_FILE_NOT_FOUND);
    size_t size;
    char* actual = read_target(&size);
    const char* wanted = final_error ? prior : next;
    CHECK(size == strlen(wanted) && !memcmp(actual, wanted, size));
    free(actual);
    no_temporaries();
}
static void retry_policy(void)
{
    const DWORD sharing_then_success[] = {ERROR_SHARING_VIOLATION, ERROR_SHARING_VIOLATION, 0};
    const DWORD denied_then_success[] = {ERROR_ACCESS_DENIED, ERROR_ACCESS_DENIED, 0};
    const DWORD permanent[] = {ERROR_PATH_NOT_FOUND};
    const DWORD becomes_permanent[] = {ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION, ERROR_FILE_NOT_FOUND};
    DWORD exhausted[11];
    retry_case(sharing_then_success, 3, 2, 0, true);
    retry_case(denied_then_success, 3, 2, 0, true);
    retry_case(permanent, 1, 0, ERROR_PATH_NOT_FOUND, true);
    retry_case(becomes_permanent, 3, 2, ERROR_FILE_NOT_FOUND, true);
    for (unsigned i = 0; i < 11; ++i) exhausted[i] = ERROR_SHARING_VIOLATION;
    retry_case(exhausted, 11, 10, ERROR_SHARING_VIOLATION, true);
    retry_case(exhausted, 1, 0, ERROR_SHARING_VIOLATION, false);
    for (unsigned i = 0; i < 11; ++i) exhausted[i] = ERROR_ACCESS_DENIED;
    retry_case(exhausted, 11, 10, ERROR_ACCESS_DENIED, true);
    retry_case(exhausted, 1, 0, ERROR_ACCESS_DENIED, false);
}
static void public_retry_policy(int automatic, DWORD error)
{
    const char prior[] = "{\"previous_complete_document\":true}\n";
    FILE* f = fopen(target, "wb");
    CHECK(f && fwrite(prior, 1, sizeof prior - 1, f) == sizeof prior - 1 && !fclose(f));
    CHECK(ovpc_set_auto_flush(target, 0).status == OVPC_API_SUCCESS);
    DWORD failures[11];
    for (unsigned i = 0; i < 11; ++i) failures[i] = error;
    retry_errors = failures;
    retry_error_count = 11;
    retry_calls = retry_sleeps = retry_delay = 0;
    retry_started = CreateEventW(NULL, TRUE, FALSE, NULL);
    CHECK(retry_started);
    if (automatic)
    {
        CHECK(ovpc_set_auto_flush(target, 1).status == OVPC_API_SUCCESS);
        CHECK(WaitForSingleObject(retry_started, 10000) == WAIT_OBJECT_0);
        CHECK(ovpc_set_auto_flush(target, 0).status == OVPC_API_SUCCESS);
    }
    else CHECK(ovpc_flush_now().status == OVPC_API_ERROR_IO);
    /* Joining the sampler completes this publication and synchronizes the
     * counters before the injected failures and event leave scope. */
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    retry_errors = NULL;
    CHECK(CloseHandle(retry_started));
    retry_started = NULL;
    fprintf(stderr, "public retry automatic=%d error=%lu calls=%u sleeps=%u delay=%u\n",
            automatic, error, retry_calls, retry_sleeps, retry_delay);
    CHECK(retry_calls == (automatic ? 1u : 11u));
    CHECK(retry_sleeps == (automatic ? 0u : 10u));
    CHECK(retry_delay == (automatic ? 0u : 100u));
    size_t size;
    char* actual = read_target(&size);
    CHECK(size == sizeof prior - 1 && !memcmp(actual, prior, size));
    free(actual);
    no_temporaries();
}
static void interrupted_flush(void)
{
    const char prior[] = "{\"previous_complete_document\":true}\n";
    FILE* f = fopen(target, "wb");
    CHECK(f && fwrite(prior, 1, sizeof prior - 1, f) == sizeof prior - 1 && !fclose(f));
    wchar_t executable[512], command[1200];
    CHECK(GetModuleFileNameW(NULL, executable, 512));
    CHECK(swprintf(command, 1200, L"\"%ls\" crash-child %ls", executable, wide_target) > 0);
    STARTUPINFOW startup = {0};
    startup.cb = sizeof startup;
    PROCESS_INFORMATION child;
    CHECK(CreateProcessW(NULL, command, NULL, NULL, FALSE, 0, NULL, NULL, &startup, &child));
    CHECK(WaitForSingleObject(child.hProcess, 10000) == WAIT_OBJECT_0);
    DWORD code;
    CHECK(GetExitCodeProcess(child.hProcess, &code) && code == 23);
    CHECK(CloseHandle(child.hThread) && CloseHandle(child.hProcess));
    size_t size;
    char* actual = read_target(&size);
    CHECK(size == sizeof prior - 1 && !memcmp(actual, prior, size));
    free(actual);
    wchar_t pattern[560];
    CHECK(swprintf(pattern, 560, L"%ls.tmp*", wide_target) > 0);
    WIN32_FIND_DATAW entry;
    HANDLE search = FindFirstFileW(pattern, &entry);
    CHECK(search != INVALID_HANDLE_VALUE);
    CHECK(entry.nFileSizeHigh || entry.nFileSizeLow);
    /* A terminated process may leave its private temporary; the OS must
     * release its handle so the owner can remove that known partial file. */
    CHECK(DeleteFileW(entry.cFileName));
    CHECK(!FindNextFileW(search, &entry) && GetLastError() == ERROR_NO_MORE_FILES);
    CHECK(FindClose(search));
    no_temporaries();
}
int main(int argc, char** argv)
{
    CHECK(argc == 2 || (argc == 3 && !strcmp(argv[1], "crash-child")));
    if (argc == 3) CHECK(snprintf(target, sizeof target, "%s", argv[2]) > 0);
    else CHECK(snprintf(target, sizeof target, "windows-flush-%lu.json", GetCurrentProcessId()) > 0);
    CHECK(MultiByteToWideChar(CP_UTF8, 0, target, -1, wide_target, 512));
    if (!strcmp(argv[1], "crash") || !strcmp(argv[1], "retry-policy"))
    {
        if (!strcmp(argv[1], "crash")) interrupted_flush();
        else retry_policy();
        CHECK(!ovpc_unlink(target));
        fprintf(stderr, "windows_flush_atomic %s passed\n", argv[1]);
        return 0;
    }
    const ovpc_config_entry_t entries[] = {
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, false),
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_metric((ovpc_string_t){"*", 1}, false),
    };
    const ovpc_config_t config = {entries, sizeof entries / sizeof entries[0]};
    CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    if (!strcmp(argv[1], "crash-child"))
    {
        CHECK(ovpc_set_auto_flush(target, 0).status == OVPC_API_SUCCESS);
        crash_during_write = 1;
        ovpc_flush_now();
        CHECK(0);
    }
    else if (!strcmp(argv[1], "manual")) concurrent_flush(0);
    else if (!strcmp(argv[1], "automatic")) concurrent_flush(1);
    else if (!strcmp(argv[1], "lifecycle-manual")) flush_lifecycle(0);
    else if (!strcmp(argv[1], "lifecycle-automatic")) flush_lifecycle(1);
    else if (!strcmp(argv[1], "retry-automatic-sharing")) public_retry_policy(1, ERROR_SHARING_VIOLATION);
    else if (!strcmp(argv[1], "retry-automatic-denied")) public_retry_policy(1, ERROR_ACCESS_DENIED);
    else if (!strcmp(argv[1], "retry-manual-sharing")) public_retry_policy(0, ERROR_SHARING_VIOLATION);
    else if (!strcmp(argv[1], "retry-manual-denied")) public_retry_policy(0, ERROR_ACCESS_DENIED);
    else if (!strcmp(argv[1], "reader")) failed_flush(NONE, 1, 0);
    else if (!strcmp(argv[1], "readonly")) failed_flush(NONE, 0, 1);
    else if (!strcmp(argv[1], "reader-release")) transient_reader();
    else
    {
        const char* names[] = {"", "open", "fdopen", "write", "newline", "close", "rename"};
        int fault;
        for (fault = OPEN; fault <= RENAME && strcmp(argv[1], names[fault]); ++fault) {}
        CHECK(fault <= RENAME);
        failed_flush((enum failure)fault, 0, 0);
    }
    CHECK(!ovpc_unlink(target));
    fprintf(stderr, "windows_flush_atomic %s passed\n", argv[1]);
    return 0;
}
