/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <time.h>
#include <dispatch/dispatch.h>
static atomic_bool fail_queue, fail_timer;
static dispatch_queue_t timer_queue(const char* label, dispatch_queue_attr_t attr)
{
    if (atomic_exchange(&fail_queue, false)) return NULL;
    return dispatch_queue_create(label, attr);
}
static dispatch_source_t timer_source(dispatch_source_type_t type, uintptr_t handle,
                                       unsigned long mask, dispatch_queue_t queue)
{
    if (atomic_exchange(&fail_timer, false)) return NULL;
    return dispatch_source_create(type, handle, mask, queue);
}
#define dispatch_queue_create timer_queue
#define dispatch_source_create timer_source
static atomic_bool fail_wait;
static atomic_bool spurious_wait, timer_only_wait;
static atomic_uint timer_callbacks;
static int relative_wait(pthread_cond_t* c, pthread_mutex_t* m, const struct timespec* duration)
{
    if (atomic_exchange(&fail_wait, false)) return EINVAL;
    if (atomic_exchange(&spurious_wait, false)) return 0;
    if (atomic_load(&timer_only_wait)) return pthread_cond_wait(c, m);
    return pthread_cond_timedwait_relative_np(c, m, duration);
}
#define pthread_cond_timedwait_relative_np relative_wait
static void install_timer_handler(dispatch_source_t source, dispatch_function_t handler);
#define dispatch_source_set_event_handler_f install_timer_handler
#include "ovpc_platform.h"
#undef dispatch_source_set_event_handler_f
#include <assert.h>
#include <fcntl.h>
#include <sched.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <sys/event.h>
#include <sys/wait.h>

static void observed_timer_fired(void* context)
{
    atomic_fetch_add(&timer_callbacks, 1);
    ovpc_cond_timer_fired(context);
}

static void install_timer_handler(dispatch_source_t source, dispatch_function_t handler)
{
    assert(handler == ovpc_cond_timer_fired);
    dispatch_source_set_event_handler_f(source, observed_timer_fired);
}

static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t condition;
static atomic_bool entered;
static bool stop;

static struct timespec deadline_after(long nanoseconds)
{
    struct timespec deadline;
    assert(clock_gettime(CLOCK_MONOTONIC, &deadline) == 0);
    deadline.tv_nsec += nanoseconds;
    deadline.tv_sec += deadline.tv_nsec / 1000000000L;
    deadline.tv_nsec %= 1000000000L;
    return deadline;
}

static void* wait_for_stop(void* unused)
{
    (void)unused;
    const struct timespec deadline = deadline_after(5000000000L);
    assert(pthread_mutex_lock(&mutex) == 0);
    atomic_store(&entered, true);
    while (!stop) assert(pthread_cond_timedwait(&condition, &mutex, &deadline) == 0);
    assert(pthread_mutex_unlock(&mutex) == 0);
    return NULL;
}

static double seconds(clockid_t clock)
{
    struct timespec now;
    assert(clock_gettime(clock, &now) == 0);
    return (double)now.tv_sec + (double)now.tv_nsec / 1000000000.0;
}

static void wait_until(const struct timespec* deadline)
{
    assert(pthread_mutex_lock(&mutex) == 0);
    int status;
    do { status = pthread_cond_timedwait(&condition, &mutex, deadline); } while (status == 0);
    assert(status == ETIMEDOUT);
    struct timespec returned;
    assert(clock_gettime(CLOCK_MONOTONIC, &returned) == 0);
    assert(returned.tv_sec > deadline->tv_sec ||
           (returned.tv_sec == deadline->tv_sec && returned.tv_nsec >= deadline->tv_nsec));
    assert(pthread_mutex_unlock(&mutex) == 0);
}

/* Run in a separate, unsanitized process: the host application owns the fd
 * table, while sanitizer runtimes may themselves keep descriptors there. */
static int close_descriptors(bool reuse, bool active)
{
    assert(pthread_cond_init(&condition, NULL) == 0);
    struct timespec deadline = deadline_after(1000000L);
    wait_until(&deadline);
    pthread_t waiting;
    if (active)
    {
        assert(pthread_create(&waiting, NULL, wait_for_stop, NULL) == 0);
        while (!atomic_load(&entered)) sched_yield();
        /* The waiter has released the caller mutex before descriptors close. */
        assert(pthread_mutex_lock(&mutex) == 0);
        assert(pthread_mutex_unlock(&mutex) == 0);
    }
    for (int fd = 3; fd < 256; ++fd) close(fd);
    int files[12];
    if (reuse)
        for (int i = 0; i < 12; ++i)
        {
            files[i] = i % 3 == 0 ? open("/dev/null", O_RDONLY) :
                       i % 3 == 1 ? socket(AF_UNIX, SOCK_STREAM, 0) : kqueue();
            assert(files[i] >= 3);
        }
    const double cpu = seconds(CLOCK_PROCESS_CPUTIME_ID);
    const double start = seconds(CLOCK_MONOTONIC);
    deadline = deadline_after(250000000L);
    if (active)
    {
        struct timespec delay = {0, 250000000};
        while (nanosleep(&delay, &delay) != 0 && errno == EINTR) {}
    }
    else wait_until(&deadline);
    const double wall = seconds(CLOCK_MONOTONIC) - start;
    /* A broken timer must not replace a wait with a CPU-consuming retry. */
    assert((seconds(CLOCK_PROCESS_CPUTIME_ID) - cpu) / wall < 0.1);
    if (active)
    {
        assert(pthread_mutex_lock(&mutex) == 0);
        stop = true;
        assert(pthread_cond_signal(&condition) == 0);
        assert(pthread_mutex_unlock(&mutex) == 0);
        assert(pthread_join(waiting, NULL) == 0);
    }
    assert(pthread_cond_destroy(&condition) == 0);
    if (reuse)
        for (int i = 0; i < 12; ++i)
        {
            assert(fcntl(files[i], F_GETFD) >= 0);
            assert(close(files[i]) == 0);
        }
    return 0;
}

static void application_work(void* unused) { (void)unused; }

static int fork_restart(bool initialized)
{
    pthread_t waiting;
    if (initialized)
    {
        assert(pthread_cond_init(&condition, NULL) == 0);
        assert(pthread_create(&waiting, NULL, wait_for_stop, NULL) == 0);
        while (!atomic_load(&entered)) sched_yield();
    }
    else
    {
        /* The application may have used Dispatch before the first sampler. */
        dispatch_queue_t queue = dispatch_queue_create("application.worker", NULL);
        dispatch_async_f(queue, NULL, application_work);
        dispatch_sync_f(queue, NULL, application_work);
        dispatch_release(queue);
    }
    const pid_t child = fork();
    assert(child >= 0);
    if (child == 0)
    {
        alarm(3);
        /* As with the collector's child reset, abandon inherited storage. */
        memset(&condition, 0, sizeof condition);
        memset(&mutex, 0, sizeof mutex);
        assert(pthread_mutex_init(&mutex, NULL) == 0);
        assert(pthread_cond_init(&condition, NULL) == 0);
        struct timespec deadline = deadline_after(50000000L);
        wait_until(&deadline);
        assert(pthread_cond_destroy(&condition) == 0);
        _exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    if (initialized)
    {
        assert(pthread_mutex_lock(&mutex) == 0);
        stop = true;
        assert(pthread_cond_signal(&condition) == 0);
        assert(pthread_mutex_unlock(&mutex) == 0);
        assert(pthread_join(waiting, NULL) == 0);
        assert(pthread_cond_destroy(&condition) == 0);
    }
    return 0;
}

int main(int argc, char** argv)
{
    /* The shared collector calls this from its library constructor. */
    ovpc_cond_process_init();
    if (argc > 1 && !strcmp(argv[1], "close")) return close_descriptors(false, false);
    if (argc > 1 && !strcmp(argv[1], "reuse")) return close_descriptors(true, false);
    if (argc > 1 && !strcmp(argv[1], "active-close")) return close_descriptors(true, true);
    if (argc > 1 && !strcmp(argv[1], "fork")) return fork_restart(true);
    if (argc > 1 && !strcmp(argv[1], "fork-first")) return fork_restart(false);
    pthread_condattr_t attr;
    assert(pthread_condattr_init(&attr) == 0);
    assert(pthread_condattr_setclock(&attr, CLOCK_MONOTONIC) == 0);
    for (int failure = 0; failure < 2; ++failure)
    {
        atomic_store(failure == 0 ? &fail_queue : &fail_timer, true);
        assert(pthread_cond_init(&condition, &attr) == 0);
        assert(condition.timer == NULL);
        const double start = seconds(CLOCK_MONOTONIC);
        struct timespec deadline = deadline_after(10000000L);
        wait_until(&deadline);
        assert(seconds(CLOCK_MONOTONIC) - start >= 0.009);
        assert(pthread_cond_destroy(&condition) == 0);
    }
    /* The native condition has no timeout in this case, so only the real
     * Dispatch event can complete the wait. CTest bounds a broken timer. */
    assert(pthread_cond_init(&condition, &attr) == 0);
    assert(condition.queue && condition.timer);
    const unsigned callbacks_before = atomic_load(&timer_callbacks);
    atomic_store(&timer_only_wait, true);
    do
    {
        /* A scheduling pause can expire the deadline before the timer is
         * armed. Retry until an actual Dispatch event has been observed. */
        struct timespec timer_deadline = deadline_after(10000000L);
        wait_until(&timer_deadline);
    } while (atomic_load(&timer_callbacks) == callbacks_before);
    atomic_store(&timer_only_wait, false);
    assert(atomic_load(&timer_callbacks) > callbacks_before);
    assert(pthread_cond_destroy(&condition) == 0);
    /* Also exercise cancellation before any callback has been requested. */
    for (int iteration = 0; iteration < 100; ++iteration)
    {
        assert(pthread_cond_init(&condition, &attr) == 0);
        assert(pthread_cond_destroy(&condition) == 0);
    }
    for (int iteration = 0; iteration < 100; ++iteration)
    {
        assert(pthread_cond_init(&condition, &attr) == 0);
        assert(pthread_mutex_lock(&mutex) == 0);
        struct timespec expired = {0, 0};
        assert(pthread_cond_timedwait(&condition, &mutex, &expired) == ETIMEDOUT);
        struct timespec deadline;
        atomic_store(&spurious_wait, true);
        int status;
        do
        {
            deadline = deadline_after(1000000L);
            do { status = pthread_cond_timedwait(&condition, &mutex, &deadline); } while (status == 0);
            assert(status == ETIMEDOUT);
            /* An already-expired deadline bypasses the injected wakeup. */
        } while (atomic_load(&spurious_wait));
        struct timespec returned;
        assert(clock_gettime(CLOCK_MONOTONIC, &returned) == 0);
        assert(returned.tv_sec > deadline.tv_sec ||
               (returned.tv_sec == deadline.tv_sec && returned.tv_nsec >= deadline.tv_nsec));
        assert(pthread_mutex_unlock(&mutex) == 0);

        /* Error handling still waits, and lets the caller check its stop flag
         * and original deadline before trying the native wait again. */
        if (iteration == 0)
        {
            assert(pthread_mutex_lock(&mutex) == 0);
            for (int failure = 0; failure < 5; ++failure)
            {
                const double before_error = seconds(CLOCK_MONOTONIC);
                atomic_store(&fail_wait, true);
                do
                {
                    deadline = deadline_after(50000000L);
                    status = pthread_cond_timedwait(&condition, &mutex, &deadline);
                    assert(status == 0 || status == ETIMEDOUT);
                } while (atomic_load(&fail_wait));
                assert(status == 0);
                assert(seconds(CLOCK_MONOTONIC) - before_error >= 0.009);
            }
            assert(pthread_mutex_unlock(&mutex) == 0);
        }

        stop = false;
        atomic_store(&entered, false);
        pthread_t thread;
        assert(pthread_create(&thread, NULL, wait_for_stop, NULL) == 0);
        while (!atomic_load(&entered)) sched_yield();
        assert(pthread_mutex_lock(&mutex) == 0);
        stop = true;
        assert(pthread_cond_signal(&condition) == 0);
        assert(pthread_mutex_unlock(&mutex) == 0);
        assert(pthread_join(thread, NULL) == 0);
        /* A canceled long timer must not affect a later short wait. */
        assert(pthread_mutex_lock(&mutex) == 0);
        deadline = deadline_after(1000000L);
        do { status = pthread_cond_timedwait(&condition, &mutex, &deadline); } while (status == 0);
        assert(status == ETIMEDOUT);
        assert(pthread_mutex_unlock(&mutex) == 0);
        assert(pthread_cond_destroy(&condition) == 0);
    }
    assert(pthread_condattr_destroy(&attr) == 0);
    return 0;
}
