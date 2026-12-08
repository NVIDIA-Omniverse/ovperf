/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include "ovpc_platform.h"
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

int ovpc_clock_gettime(int clock, struct timespec* value)
{
    if (!value) return EINVAL;
    if (clock == CLOCK_REALTIME)
    {
        FILETIME ft;
        GetSystemTimePreciseAsFileTime(&ft);
        const uint64_t ticks = ((uint64_t)ft.dwHighDateTime << 32) | ft.dwLowDateTime;
        const uint64_t unix_ticks = ticks - UINT64_C(116444736000000000);
        value->tv_sec = (time_t)(unix_ticks / UINT64_C(10000000));
        value->tv_nsec = (long)((unix_ticks % UINT64_C(10000000)) * 100);
        return 0;
    }
    if (clock != CLOCK_MONOTONIC) return EINVAL;
    LARGE_INTEGER count, frequency;
    if (!QueryPerformanceCounter(&count) || !QueryPerformanceFrequency(&frequency) ||
        frequency.QuadPart <= 0) return EIO;
    value->tv_sec = (time_t)(count.QuadPart / frequency.QuadPart);
    value->tv_nsec = (long)((count.QuadPart % frequency.QuadPart) * INT64_C(1000000000) /
                            frequency.QuadPart);
    return 0;
}

int pthread_condattr_setclock(pthread_condattr_t* attr, int clock)
{
    if (clock != CLOCK_MONOTONIC) return EINVAL;
    *attr = clock;
    return 0;
}

int pthread_cond_init(pthread_cond_t* c, const pthread_condattr_t* attr)
{
    (void)attr;
    c->wake = CreateEventW(NULL, FALSE, FALSE, NULL);
    /* CREATE_WAITABLE_TIMER_HIGH_RESOLUTION is supported since Windows 10
     * 1803. Older Windows 10 builds retain a lower-resolution fallback. */
    c->timer = CreateWaitableTimerExW(NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                     TIMER_MODIFY_STATE | SYNCHRONIZE);
    if (!c->timer)
        c->timer = CreateWaitableTimerExW(NULL, NULL, 0, TIMER_MODIFY_STATE | SYNCHRONIZE);
    if (c->wake && c->timer) return 0;
    if (c->wake) CloseHandle(c->wake);
    if (c->timer) CloseHandle(c->timer);
    c->wake = c->timer = NULL;
    return EIO;
}

int pthread_cond_destroy(pthread_cond_t* c)
{
    const bool wake_closed = CloseHandle(c->wake) != 0;
    const bool timer_closed = CloseHandle(c->timer) != 0;
    c->wake = c->timer = NULL;
    return wake_closed && timer_closed ? 0 : EIO;
}

int pthread_cond_signal(pthread_cond_t* c)
{ return SetEvent(c->wake) ? 0 : EIO; }

int pthread_cond_timedwait(pthread_cond_t* c, pthread_mutex_t* m, const struct timespec* deadline)
{
    struct timespec now;
    if (ovpc_clock_gettime(CLOCK_MONOTONIC, &now)) return EIO;
    const double remaining_ms = (double)(deadline->tv_sec - now.tv_sec) * 1000.0 +
                               (double)(deadline->tv_nsec - now.tv_nsec) * 1e-6;
    if (remaining_ms <= 0) return ETIMEDOUT;
    /* Relative timer deadlines use 100 ns ticks. Round up and bound the
     * conversion; no process-wide timeBeginPeriod setting is required. */
    const double ticks = remaining_ms >= (double)(INFINITE - 1) ? (double)(INFINITE - 1) * 10000.0 :
        remaining_ms * 10000.0;
    LARGE_INTEGER due;
    due.QuadPart = -(LONGLONG)ticks - ((double)(LONGLONG)ticks < ticks);
    if (!SetWaitableTimer(c->timer, &due, 0, NULL, NULL, FALSE)) return EIO;
    HANDLE handles[] = {c->wake, c->timer};
    ReleaseSRWLockExclusive(m);
    const DWORD status = WaitForMultipleObjects(2, handles, FALSE, INFINITE);
    AcquireSRWLockExclusive(m);
    CancelWaitableTimer(c->timer);
    if (status == WAIT_OBJECT_0) return 0;
    return status == WAIT_OBJECT_0 + 1 ? ETIMEDOUT : EIO;
}

/* Explicit writer preference preserves the lifetime guard's shutdown
 * guarantee. Native SRW shared locks alone do not promise this ordering. */
int pthread_rwlock_rdlock(pthread_rwlock_t* rw)
{
    AcquireSRWLockExclusive(&rw->lock);
    while (rw->writer || rw->waiting_writers)
        SleepConditionVariableSRW(&rw->changed, &rw->lock, INFINITE, 0);
    ++rw->readers;
    ReleaseSRWLockExclusive(&rw->lock);
    return 0;
}

int pthread_rwlock_wrlock(pthread_rwlock_t* rw)
{
    AcquireSRWLockExclusive(&rw->lock);
    ++rw->waiting_writers;
    while (rw->writer || rw->readers)
        SleepConditionVariableSRW(&rw->changed, &rw->lock, INFINITE, 0);
    --rw->waiting_writers;
    rw->writer = true;
    ReleaseSRWLockExclusive(&rw->lock);
    return 0;
}

int pthread_rwlock_unlock(pthread_rwlock_t* rw)
{
    AcquireSRWLockExclusive(&rw->lock);
    if (rw->writer) rw->writer = false;
    else --rw->readers;
    WakeAllConditionVariable(&rw->changed);
    ReleaseSRWLockExclusive(&rw->lock);
    return 0;
}

typedef struct { void* (*fn)(void*); void* arg; } thread_start;
static unsigned __stdcall run_thread(void* opaque)
{
    const thread_start start = *(thread_start*)opaque;
    free(opaque);
    start.fn(start.arg);
    return 0;
}

int pthread_create(pthread_t* thread, const void* attr, void* (*fn)(void*), void* arg)
{
    (void)attr;
    thread_start* start = malloc(sizeof *start);
    if (!start) return ENOMEM;
    *start = (thread_start){fn, arg};
    const uintptr_t handle = _beginthreadex(NULL, 0, run_thread, start, 0, NULL);
    if (!handle) { free(start); return EAGAIN; }
    *thread = (HANDLE)handle;
    return 0;
}

int pthread_join(pthread_t thread, void** result)
{
    const DWORD status = WaitForSingleObject(thread, INFINITE);
    if (status != WAIT_OBJECT_0) return EIO;
    if (result) *result = NULL;
    return CloseHandle(thread) ? 0 : EIO;
}

static wchar_t* wide_path(const char* path)
{
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
    if (!n) return NULL;
    wchar_t* wide = malloc((size_t)n * sizeof *wide);
    if (wide && !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, n))
    { free(wide); return NULL; }
    return wide;
}

FILE* ovpc_fopen(const char* path, const char* mode)
{
    (void)mode; /* The only caller writes a complete UTF-8 JSON document. */
    wchar_t* wide = wide_path(path);
    FILE* f = wide ? _wfopen(wide, L"wb") : NULL;
    free(wide);
    return f;
}

int ovpc_mkstemp(char* path)
{
    const size_t n = strlen(path);
    if (n < 6 || strcmp(path + n - 6, "XXXXXX")) { errno = EINVAL; return -1; }
    /* CREATE_NEW is the security boundary, not the name generator. Never
     * truncate or follow an existing file, and retain the exact open handle. */
    static volatile LONG sequence;
    for (unsigned attempt = 0; attempt < 128; ++attempt)
    {
        const unsigned value = ((unsigned)InterlockedIncrement(&sequence) ^ GetCurrentProcessId()) & 0xffffff;
        snprintf(path + n - 6, 7, "%06x", value);
        wchar_t* wide = wide_path(path);
        if (!wide) return -1;
        HANDLE file = CreateFileW(wide, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_DELETE,
                                 NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
        const DWORD error = GetLastError();
        free(wide);
        if (file != INVALID_HANDLE_VALUE)
        {
            const int fd = _open_osfhandle((intptr_t)file, _O_WRONLY | _O_BINARY);
            if (fd < 0) { CloseHandle(file); ovpc_unlink(path); }
            return fd;
        }
        if (error != ERROR_FILE_EXISTS && error != ERROR_ALREADY_EXISTS) return -1;
    }
    errno = EEXIST;
    return -1;
}

int ovpc_rename(const char* from, const char* to, bool retry)
{
    /* The caller owns the process-lifetime output gate. A reader or scanner
     * outside that gate may briefly deny replacement, including with access
     * denied. Synchronous callers retry only those errors, with at most ten
     * 10 ms sleeps; automatic flush makes one attempt. Failures return the
     * final Win32 error and leave both files intact. */
    wchar_t* src = wide_path(from);
    wchar_t* dst = src ? wide_path(to) : NULL;
    bool ok = false;
    DWORD error = GetLastError();
    if (src && dst)
        for (unsigned attempt = 0; ; ++attempt)
        {
            ok = MoveFileExW(src, dst, MOVEFILE_REPLACE_EXISTING) != 0;
            if (ok) break;
            error = GetLastError();
            if (!retry || (error != ERROR_SHARING_VIOLATION && error != ERROR_ACCESS_DENIED) || attempt == 10)
                break;
            Sleep(10);
        }
    free(src); free(dst);
    if (!ok) SetLastError(error);
    return ok ? 0 : -1;
}

int ovpc_unlink(const char* path)
{
    wchar_t* wide = wide_path(path);
    const bool ok = wide && DeleteFileW(wide);
    free(wide);
    return ok ? 0 : -1;
}

static _Thread_local char loader_error[160];
void* ovpc_nvml_library_open(void)
{
    /* Driver DLLs must not be resolved from the application's working directory. */
    HMODULE library = LoadLibraryExW(L"nvml.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!library)
    {
        wchar_t program_files[MAX_PATH], path[MAX_PATH];
        const DWORD n = GetEnvironmentVariableW(L"ProgramW6432", program_files, MAX_PATH);
        if (n && n < MAX_PATH &&
            swprintf(path, MAX_PATH, L"%ls\\NVIDIA Corporation\\NVSMI\\nvml.dll", program_files) > 0)
            library = LoadLibraryExW(path, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    }
    if (!library)
        snprintf(loader_error, sizeof loader_error, "nvml.dll unavailable (Windows error %lu)", GetLastError());
    return (void*)library;
}

void* ovpc_library_symbol(void* library, const char* name)
{ return (void*)GetProcAddress((HMODULE)library, name); }
void ovpc_library_close(void* library) { FreeLibrary((HMODULE)library); }
const char* ovpc_library_error(void) { return loader_error; }
