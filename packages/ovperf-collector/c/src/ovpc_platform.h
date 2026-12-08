/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Private OS primitives. The Windows adapter implements only the pthread
 * operations used by the collector, without a winpthreads runtime dependency;
 * macOS supplies a sampler timer and the POSIX extensions Darwin lacks.
 * None of these types is exposed by the installed C/C++ headers.
 */
#ifndef OVPC_PLATFORM_H
#define OVPC_PLATFORM_H

#include <stdio.h>
#include <stdbool.h>
#include <time.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#include <io.h>

typedef SRWLOCK pthread_mutex_t;
/* Only the sampler waits on this condition. The event preserves wakeups
 * across releasing the mutex; the timer gives sub-tick deadlines. */
typedef struct { HANDLE wake, timer; } pthread_cond_t;
typedef HANDLE pthread_t;
typedef int pthread_condattr_t;
typedef struct
{
    SRWLOCK lock;
    CONDITION_VARIABLE changed;
    unsigned readers, waiting_writers;
    bool writer;
} pthread_rwlock_t;

#define PTHREAD_MUTEX_INITIALIZER SRWLOCK_INIT
#define PTHREAD_RWLOCK_WRITER_NONRECURSIVE_INITIALIZER_NP \
    { SRWLOCK_INIT, CONDITION_VARIABLE_INIT, 0, 0, false }

static inline int pthread_mutex_init(pthread_mutex_t* m, const void* attr)
{ (void)attr; InitializeSRWLock(m); return 0; }
static inline int pthread_mutex_destroy(pthread_mutex_t* m) { (void)m; return 0; }
static inline int pthread_mutex_lock(pthread_mutex_t* m) { AcquireSRWLockExclusive(m); return 0; }
static inline int pthread_mutex_unlock(pthread_mutex_t* m) { ReleaseSRWLockExclusive(m); return 0; }
static inline int pthread_condattr_init(pthread_condattr_t* a) { *a = 0; return 0; }
static inline int pthread_condattr_destroy(pthread_condattr_t* a) { (void)a; return 0; }
int pthread_cond_init(pthread_cond_t* c, const pthread_condattr_t* a);
int pthread_cond_destroy(pthread_cond_t* c);
int pthread_cond_signal(pthread_cond_t* c);

int pthread_condattr_setclock(pthread_condattr_t* attr, int clock);
int pthread_cond_timedwait(pthread_cond_t* c, pthread_mutex_t* m, const struct timespec* deadline);
int pthread_rwlock_rdlock(pthread_rwlock_t* lock);
int pthread_rwlock_wrlock(pthread_rwlock_t* lock);
int pthread_rwlock_unlock(pthread_rwlock_t* lock);
int pthread_create(pthread_t* thread, const void* attr, void* (*fn)(void*), void* arg);
int pthread_join(pthread_t thread, void** result);

#ifndef CLOCK_MONOTONIC
#define CLOCK_MONOTONIC 1
#define CLOCK_REALTIME 0
#endif
#ifndef CLOCK_MONOTONIC_RAW
#define CLOCK_MONOTONIC_RAW CLOCK_MONOTONIC
#endif
int ovpc_clock_gettime(int clock, struct timespec* value);
#define clock_gettime ovpc_clock_gettime
#define getpid _getpid
#define strcasecmp _stricmp

FILE* ovpc_fopen(const char* path, const char* mode);
int ovpc_mkstemp(char* path);
int ovpc_rename(const char* from, const char* to, bool retry);
int ovpc_unlink(const char* path);
#define ovpc_fdopen _fdopen
#define ovpc_close _close

void* ovpc_nvml_library_open(void);
void* ovpc_library_symbol(void* library, const char* name);
void ovpc_library_close(void* library);
const char* ovpc_library_error(void);

#define OVPC_LIFECYCLE_MUTEX_INITIALIZER PTHREAD_MUTEX_INITIALIZER
static inline void ovpc_lifecycle_mutex_init(pthread_mutex_t* mutex)
{ pthread_mutex_init(mutex, NULL); }

#else
#include <pthread.h>
#include <unistd.h>

/* NVML can fork a helper while initialization/shutdown owns these mutexes.
 * Prepare takes an extra acquisition on the same thread; parent releases only
 * that acquisition. Other threads still wait for the lifecycle operation. */
#if defined(__APPLE__)
/* Darwin's spelling of the static recursive initializer. */
#define OVPC_LIFECYCLE_MUTEX_INITIALIZER PTHREAD_RECURSIVE_MUTEX_INITIALIZER
#else
#define OVPC_LIFECYCLE_MUTEX_INITIALIZER PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP
#endif
static inline void ovpc_lifecycle_mutex_init(pthread_mutex_t* mutex)
{
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(mutex, &attr);
    pthread_mutexattr_destroy(&attr);
}

#define ovpc_fopen fopen
#define ovpc_mkstemp mkstemp
static inline int ovpc_rename(const char* from, const char* to, bool retry)
{ (void)retry; return rename(from, to); }
#define ovpc_unlink unlink
#define ovpc_fdopen fdopen
#define ovpc_close close

#if defined(__APPLE__)
#include <errno.h>
#include <dispatch/dispatch.h>
#include <stdatomic.h>
#include <stdint.h>

/* Linux CLOCK_MONOTONIC and CLOCK_MONOTONIC_RAW stop during suspend. Darwin's
 * keep counting through sleep, so they would drift from Python's
 * time.monotonic() by every sleep since boot, and from the process-start
 * anchor. Those read CLOCK_UPTIME_RAW (mach_absolute_time), which excludes
 * sleep and is never slewed, like Linux MONOTONIC_RAW, so it serves both.
 * (libc++'s steady_clock reads Darwin's CLOCK_MONOTONIC_RAW and does count
 * sleep.) The build defines _DARWIN_C_SOURCE, so <time.h> and <pthread.h>
 * declare these extensions even in a file that asks for strict POSIX. */
#define OVPC_CLOCK_UPTIME_RAW CLOCK_UPTIME_RAW
#define OVPC_CLOCK_MONOTONIC_RAW CLOCK_MONOTONIC_RAW

static inline int ovpc_clock_gettime(clockid_t clock, struct timespec* value)
{
    if (clock == CLOCK_MONOTONIC || clock == OVPC_CLOCK_MONOTONIC_RAW) clock = OVPC_CLOCK_UPTIME_RAW;
    return clock_gettime(clock, value);
}

#define clock_gettime ovpc_clock_gettime

/* Apple's <math.h> and <ctype.h> define isfinite, isnan, signbit and isxdigit
 * as inline functions, so calling them compiles code from Apple's headers into
 * the library. The compiler's builtins, and the ASCII test that isxdigit is in
 * every locale, keep the library to the collector's own code, so that its
 * compiled objects hold no function from another source. */
#include <ctype.h>
#include <math.h>
#undef isfinite
#undef isnan
#undef signbit
#define isfinite(value) __builtin_isfinite(value)
#define isnan(value) __builtin_isnan(value)
#define signbit(value) __builtin_signbit(value)
static inline int ovpc_isxdigit(int c)
{
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
#define isxdigit ovpc_isxdigit

/* Darwin has neither the glibc writer-preference attribute nor
 * pthread_condattr_setclock. Keep ordinary mutex/condition synchronization,
 * and use a strict Dispatch timer only to signal the single sampler waiter.
 * Native condition timeouts remain the fallback if a timer is unavailable.
 * No collector-owned file descriptor is involved in a wait or its cleanup. */
#define PTHREAD_RWLOCK_WRITER_NONRECURSIVE_INITIALIZER_NP PTHREAD_RWLOCK_INITIALIZER

typedef struct
{
    pthread_mutex_t lock;
    pthread_cond_t changed;
    dispatch_queue_t queue;
    dispatch_source_t timer;
    bool canceled;
} ovpc_macos_condition;

static _Atomic(pid_t) ovpc_macos_wait_owner;
static inline void ovpc_cond_process_init(void)
{
    pid_t unset = 0;
    atomic_compare_exchange_strong(&ovpc_macos_wait_owner, &unset, getpid());
}

static inline void ovpc_cond_timer_fired(void* context)
{
    ovpc_macos_condition* c = context;
    pthread_mutex_lock(&c->lock);
    pthread_cond_signal(&c->changed);
    pthread_mutex_unlock(&c->lock);
}

static inline void ovpc_cond_timer_canceled(void* context)
{
    ovpc_macos_condition* c = context;
    pthread_mutex_lock(&c->lock);
    c->canceled = true;
    pthread_cond_signal(&c->changed);
    pthread_mutex_unlock(&c->lock);
}

static inline int ovpc_cond_init(ovpc_macos_condition* c, const pthread_condattr_t* attr)
{
    (void)attr;
    c->queue = NULL;
    c->timer = NULL;
    c->canceled = false;
    int status = pthread_mutex_init(&c->lock, NULL);
    if (status != 0) return status;
    status = pthread_cond_init(&c->changed, NULL);
    if (status != 0)
    {
        pthread_mutex_destroy(&c->lock);
        return status;
    }
    /* Dispatch cannot be used again in a fork child. This identity survives
     * the collector's atfork state reset and shutdown/reinitialization. A
     * child uses fresh native conditions, without touching inherited queues. */
    ovpc_cond_process_init();
    if (atomic_load(&ovpc_macos_wait_owner) != getpid()) return 0;

    c->queue = dispatch_queue_create("ovperf.collector.timer", DISPATCH_QUEUE_SERIAL);
    if (!c->queue) return 0;
    c->timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, DISPATCH_TIMER_STRICT, c->queue);
    if (!c->timer)
    {
        dispatch_release(c->queue);
        c->queue = NULL;
        return 0;
    }
    dispatch_set_context(c->timer, c);
    dispatch_source_set_event_handler_f(c->timer, ovpc_cond_timer_fired);
    dispatch_source_set_cancel_handler_f(c->timer, ovpc_cond_timer_canceled);
    dispatch_source_set_timer(c->timer, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER, 0);
    dispatch_resume(c->timer);
    return 0;
}

static inline int ovpc_cond_destroy(ovpc_macos_condition* c)
{
    if (c->timer)
    {
        dispatch_source_cancel(c->timer);
        pthread_mutex_lock(&c->lock);
        /* Cancellation runs on the same serial queue, after every event
         * handler. Keep the condition storage alive until it has finished. */
        while (!c->canceled) pthread_cond_wait(&c->changed, &c->lock);
        pthread_mutex_unlock(&c->lock);
        dispatch_release(c->timer);
        dispatch_release(c->queue);
        c->timer = NULL;
        c->queue = NULL;
    }
    const int status = pthread_cond_destroy(&c->changed);
    pthread_mutex_destroy(&c->lock);
    return status;
}

static inline int ovpc_cond_signal(ovpc_macos_condition* c)
{
    pthread_mutex_lock(&c->lock);
    const int status = pthread_cond_signal(&c->changed);
    pthread_mutex_unlock(&c->lock);
    return status;
}

static inline int ovpc_condattr_setclock(pthread_condattr_t* attr, int clock)
{
    (void)attr;
    return clock == CLOCK_MONOTONIC ? 0 : EINVAL;
}

static inline int ovpc_cond_wait_error(pthread_mutex_t* m)
{
    /* An error must not turn the sampler loop into a busy loop. Release the
     * caller's mutex so shutdown can progress, then retry its same deadline. */
    struct timespec delay = {0, 10000000};
    pthread_mutex_unlock(m);
    while (nanosleep(&delay, &delay) != 0 && errno == EINTR) {}
    pthread_mutex_lock(m);
    return 0;
}

static inline int ovpc_cond_timedwait(ovpc_macos_condition* c, pthread_mutex_t* m,
                                      const struct timespec* deadline)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) return ovpc_cond_wait_error(m);
    struct timespec remaining = {deadline->tv_sec - now.tv_sec, deadline->tv_nsec - now.tv_nsec};
    if (remaining.tv_nsec < 0) { remaining.tv_nsec += 1000000000L; --remaining.tv_sec; }
    if (remaining.tv_sec < 0 || (remaining.tv_sec == 0 && remaining.tv_nsec == 0)) return ETIMEDOUT;
    const int64_t ns = remaining.tv_sec > (INT64_MAX - remaining.tv_nsec) / 1000000000L ?
        INT64_MAX : (int64_t)remaining.tv_sec * 1000000000L + remaining.tv_nsec;

    pthread_mutex_lock(&c->lock);
    if (c->timer)
        dispatch_source_set_timer(c->timer, dispatch_time(DISPATCH_TIME_NOW, ns), DISPATCH_TIME_FOREVER, 0);
    /* Hold the private lock across releasing the caller's lock so a stop
     * signal or timer callback cannot be lost before the native wait starts. */
    pthread_mutex_unlock(m);
    const int status = pthread_cond_timedwait_relative_np(&c->changed, &c->lock, &remaining);
    if (c->timer)
        dispatch_source_set_timer(c->timer, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER, 0);
    pthread_mutex_unlock(&c->lock);
    pthread_mutex_lock(m);
    if (status != 0 && status != ETIMEDOUT) return ovpc_cond_wait_error(m);
    /* A timer callback can arrive early, or belong to a canceled earlier
     * deadline. Treat it like a spurious condition wake, never an early tick. */
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) return ovpc_cond_wait_error(m);
    return now.tv_sec > deadline->tv_sec ||
        (now.tv_sec == deadline->tv_sec && now.tv_nsec >= deadline->tv_nsec) ? ETIMEDOUT : 0;
}

#define pthread_cond_t ovpc_macos_condition
#define pthread_cond_init ovpc_cond_init
#define pthread_cond_destroy ovpc_cond_destroy
#define pthread_cond_signal ovpc_cond_signal
#define pthread_condattr_setclock ovpc_condattr_setclock
#define pthread_cond_timedwait ovpc_cond_timedwait

#endif
#endif
#endif
