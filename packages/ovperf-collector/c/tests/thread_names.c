/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include <ovperf_collector/ovperf_collector.h>
#include <stdio.h>
#include <string.h>
#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <pthread.h>
#else
#include <pthread.h>
#include <sys/prctl.h>
#endif

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)

static int named(const char* expected)
{
#ifdef _WIN32
    PWSTR actual = NULL;
    if (FAILED(GetThreadDescription(GetCurrentThread(), &actual)))
        return 0;
    char utf8[256];
    const int count = WideCharToMultiByte(CP_UTF8, 0, actual, -1, utf8, sizeof utf8, NULL, NULL);
    LocalFree(actual);
    return count > 0 && strcmp(utf8, expected) == 0;
#elif defined(__APPLE__)
    char actual[64];
    return pthread_getname_np(pthread_self(), actual, sizeof actual) == 0 && strcmp(actual, expected) == 0;
#else
    char actual[16];
    return prctl(PR_GET_NAME, (unsigned long)actual, 0UL, 0UL, 0UL) == 0 && strcmp(actual, expected) == 0;
#endif
}

#ifdef _WIN32
static DWORD WINAPI worker(void* unused)
#else
static void* worker(void* unused)
#endif
{
    int* result = unused;
    *result = ovpc_set_thread_name("ovpc-worker").status == OVPC_API_SUCCESS && named("ovpc-worker");
    return 0;
}

int main(void)
{
    CHECK(!ovpc_is_initialized());
    CHECK(ovpc_set_thread_name("ovpc-main").status == OVPC_API_SUCCESS);
    CHECK(named("ovpc-main"));
    const char* invalid[] = {NULL, "", "\xc0\xaf", "\xed\xa0\x80", "\xf4\x90\x80\x80", "\xe2\x82", "\x80", "\xf8\x80\x80\x80\x80"};
    for (size_t i = 0; i < sizeof invalid / sizeof invalid[0]; ++i)
    {
        CHECK(ovpc_set_thread_name(invalid[i]).status == OVPC_API_ERROR_INVALID_ARGUMENT);
        CHECK(named("ovpc-main"));
    }
    int worker_ok = 0;
#ifdef _WIN32
    HANDLE thread = CreateThread(NULL, 0, worker, &worker_ok, 0, NULL);
    CHECK(thread != NULL);
    CHECK(WaitForSingleObject(thread, INFINITE) == WAIT_OBJECT_0);
    CloseHandle(thread);
#else
    pthread_t thread;
    CHECK(pthread_create(&thread, NULL, worker, &worker_ok) == 0);
    CHECK(pthread_join(thread, NULL) == 0);
#endif
    CHECK(worker_ok && named("ovpc-main"));
    const char* long_name = "abcdefghijklm\xe2\x82\xac-tail";
    CHECK(ovpc_set_thread_name(long_name).status == OVPC_API_SUCCESS);
#if defined(_WIN32) || defined(__APPLE__)
    CHECK(named(long_name));
#else
    CHECK(named("abcdefghijklm"));
#endif
    CHECK(ovpc_set_thread_name("abcdefghijkl\xe2\x82\xac-tail").status == OVPC_API_SUCCESS);
#if defined(_WIN32) || defined(__APPLE__)
    CHECK(named("abcdefghijkl\xe2\x82\xac-tail"));
#else
    CHECK(named("abcdefghijkl\xe2\x82\xac"));
#endif
#ifdef __APPLE__
    /* macOS keeps 63 bytes: a three-byte character ending at byte 64 is
     * dropped whole rather than split. */
    char apple_long[80];
    memset(apple_long, 'a', 61);
    memcpy(apple_long + 61, "\xe2\x82\xac-tail", sizeof "\xe2\x82\xac-tail");
    CHECK(ovpc_set_thread_name(apple_long).status == OVPC_API_SUCCESS);
    apple_long[61] = '\0';
    CHECK(named(apple_long));
#endif
    ovpc_config config = ovpc_config_default();
    config.collect_gpu = 0;
    config.nvtx = 1;
    CHECK(ovpc_initialize_struct(&config).status == OVPC_API_SUCCESS);
    CHECK(ovpc_set_thread_name("ovpc-nvtx").status == OVPC_API_SUCCESS);
    CHECK(named("ovpc-nvtx") && !ovpc_is_collecting());
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(named("ovpc-nvtx"));
    CHECK(ovpc_set_thread_name("ovpc-final").status == OVPC_API_SUCCESS);
    CHECK(named("ovpc-final"));
    return 0;
}
