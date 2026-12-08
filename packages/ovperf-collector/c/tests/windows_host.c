/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include "ovpc_internal.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

static FILETIME stale_coarse_clock;
static bool use_stale_coarse_clock;

static void WINAPI controlled_coarse_clock(LPFILETIME value)
{
    if (use_stale_coarse_clock)
        *value = stale_coarse_clock;
    else
    {
        typedef void (WINAPI *clock_function)(LPFILETIME);
        clock_function real_clock = (clock_function)GetProcAddress(
            GetModuleHandleW(L"kernel32.dll"), "GetSystemTimeAsFileTime");
        assert(real_clock);
        real_clock(value);
    }
}

/* Replace only this test executable's Win32 import slot. The static collector
 * sees a deterministic coarse clock lag without production test hooks or
 * changing the system clock. The precise API remains the real Windows clock. */
void (WINAPI* __imp_GetSystemTimeAsFileTime)(LPFILETIME) = controlled_coarse_clock;

static double cpu_seconds(const ovpc_proc_sample* sample)
{
    assert(sample->has_cpu_seconds);
    return sample->cpu_user_seconds + sample->cpu_system_seconds;
}

static void exercise_cpu(void)
{
    LARGE_INTEGER start, now, frequency;
    assert(QueryPerformanceFrequency(&frequency));
    assert(QueryPerformanceCounter(&start));
    volatile unsigned value = 0;
    do
    {
        for (unsigned i = 0; i < 10000; ++i) value += i;
        assert(QueryPerformanceCounter(&now));
    } while ((double)(now.QuadPart - start.QuadPart) / frequency.QuadPart < 0.08);
    (void)value;
}

static void test_process_sources(void)
{
    ovpc_proc_sampler* proc = ovpc_proc_open();
    assert(proc);
    ovpc_proc_sample first, query, recorded, later;
    ovpc_proc_read_selected_query(proc, 1.0, OVPC_SOURCE_PROC, true, true, false, &first);
    assert(first.has_rss && first.rss_bytes > 0);
    assert(!first.has_cpu && !first.has_system_cpu && !first.has_cgroup_cpu);
    assert(!first.has_cpu_children && first.cpu_cgroup_ratio == -1.0);
    assert(first.has_io && !first.io_valid[0] && !first.io_valid[1]);
    assert(first.io_valid[2] && first.io_valid[3]);
    exercise_cpu();
    ovpc_proc_read_selected_query(proc, 2.0, OVPC_SOURCE_PROC, true, true, true, &query);
    assert(!query.has_cpu && !query.has_system_cpu);
    ovpc_proc_read_selected_query(proc, 3.0, OVPC_SOURCE_PROC, true, true, false, &recorded);
    const double cores = ovpc_effective_cores();
    if (cores > 0.0)
    {
        assert(recorded.has_cpu);
        const double expected = (cpu_seconds(&recorded) - cpu_seconds(&first)) / (2.0 * cores);
        assert(fabs(recorded.cpu_process_ratio - expected) < 1e-12);
    }
    ovpc_proc_read_selected_query(proc, 4.0, OVPC_SOURCE_PROC_STAT, true, false, true, &later);
    if (cores > 0.0)
        assert(fabs(later.cpu_process_ratio -
                    (cpu_seconds(&later) - cpu_seconds(&query)) / (2.0 * cores)) < 1e-12);
    assert(cpu_seconds(&later) > cpu_seconds(&first));
    ovpc_proc_reset_rates(proc);
    ovpc_proc_read_selected_query(proc, 5.0, OVPC_SOURCE_PROC_STAT, true, false, false, &later);
    assert(!later.has_cpu);
    ovpc_proc_read_selected_query(proc, 6.0, OVPC_SOURCE_PROC_STAT, true, false, true, &later);
    assert(later.has_cpu == (cores > 0.0));

    uint64_t detail[4];
    bool present[4];
    assert(ovpc_proc_status_read(proc, detail, present, true) > 0);
    assert(!present[0] && !present[1] && !present[2]);
    assert(present[3] && detail[3] >= first.rss_bytes);
    double realtime, uptime;
    assert(ovpc_proc_start_time(&realtime, &uptime));
    assert(realtime > 0.0 && uptime >= 0.0);
    ovpc_proc_close(proc);
}

static void test_affinity_and_system_edges(void)
{
    if (GetActiveProcessorGroupCount() == 1)
    {
        DWORD_PTR original, system;
        assert(GetProcessAffinityMask(GetCurrentProcess(), &original, &system));
        assert(original);
        const DWORD_PTR one = original & (~original + 1);
        assert(SetProcessAffinityMask(GetCurrentProcess(), one));
        const double cores = ovpc_effective_cores();
        assert(SetProcessAffinityMask(GetCurrentProcess(), original));
        assert(cores == 1.0);
        uint64_t total, idle, next_total, next_idle;
        assert(ovpc_read_system_cpu(&total, &idle).status == OVPC_API_SUCCESS);
        assert(ovpc_read_system_cpu(&next_total, &next_idle).status == OVPC_API_SUCCESS);
        assert(idle <= total && next_total >= total && next_idle >= idle);
    }
    else
    {
        uint64_t total, idle;
        assert(ovpc_read_system_cpu(&total, &idle).status != OVPC_API_SUCCESS);
    }
    assert(ovpc_read_system_cpu(NULL, NULL).status == OVPC_API_ERROR_INVALID_ARGUMENT);
}

static void test_cpu_seconds_edges(void)
{
    double user, system, children_user = 123.0, children_system = 456.0;
    assert(ovpc_read_cpu_seconds(&user, &system, &children_user, &children_system).status == OVPC_API_SUCCESS);
    assert(user >= 0.0 && system >= 0.0);
    assert(isnan(children_user) && isnan(children_system));
    exercise_cpu();
    double next_user, next_system;
    assert(ovpc_read_cpu_seconds(&next_user, &next_system, NULL, NULL).status == OVPC_API_SUCCESS);
    assert(next_user >= user && next_system >= system);
    assert(next_user + next_system > user + system);
    assert(ovpc_read_cpu_seconds(NULL, NULL, NULL, NULL).status == OVPC_API_SUCCESS);
}

static int child(const char* ready_arg, const char* stop_arg)
{
    HANDLE ready = (HANDLE)(uintptr_t)strtoull(ready_arg, NULL, 10);
    HANDLE stop = (HANDLE)(uintptr_t)strtoull(stop_arg, NULL, 10);
    unsigned char* memory = VirtualAlloc(NULL, 16u * 1024u * 1024u,
                                         MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    assert(memory);
    for (size_t i = 0; i < 16u * 1024u * 1024u; i += 4096) memory[i] = 1;
    assert(SetEvent(ready));
    assert(WaitForSingleObject(stop, 10000) == WAIT_OBJECT_0);
    assert(VirtualFree(memory, 0, MEM_RELEASE));
    CloseHandle(ready);
    CloseHandle(stop);
    return 0;
}

static void test_tree_lifetime(void)
{
    ovpc_tree_sampler* tree = ovpc_tree_open();
    assert(tree);
    uint64_t before, with_child, after;
    int count;
    assert(ovpc_tree_read(tree, &before, &count) && count == 1);
    SECURITY_ATTRIBUTES inherit = {sizeof inherit, NULL, TRUE};
    HANDLE ready = CreateEventA(&inherit, TRUE, FALSE, NULL);
    HANDLE stop = CreateEventA(&inherit, TRUE, FALSE, NULL);
    assert(ready && stop);
    char path[32768], command[32864];
    assert(GetModuleFileNameA(NULL, path, sizeof path));
    snprintf(command, sizeof command, "\"%s\" --child %llu %llu", path,
             (unsigned long long)(uintptr_t)ready, (unsigned long long)(uintptr_t)stop);
    STARTUPINFOA startup = {0};
    startup.cb = sizeof startup;
    PROCESS_INFORMATION process = {0};
    assert(CreateProcessA(path, command, NULL, NULL, TRUE, 0, NULL, NULL, &startup, &process));
    assert(WaitForSingleObject(ready, 5000) == WAIT_OBJECT_0);
    FILETIME creation, exit_time, kernel, user;
    assert(GetProcessTimes(process.hProcess, &creation, &exit_time, &kernel, &user));
    const uint64_t created = ((uint64_t)creation.dwHighDateTime << 32) | creation.dwLowDateTime;
    assert(created > 0);
    /* A real coarse clock can lag a child's higher-resolution creation time.
     * That must not make the already-ready child look newer than the snapshot. */
    stale_coarse_clock.dwHighDateTime = (DWORD)((created - 1) >> 32);
    stale_coarse_clock.dwLowDateTime = (DWORD)(created - 1);
    use_stale_coarse_clock = true;
    ovpc_tree_refresh(tree);
    const bool child_read = ovpc_tree_read(tree, &with_child, &count);
    use_stale_coarse_clock = false;
    /* Always release the worker before reporting a failed parent assertion. */
    assert(SetEvent(stop));
    assert(WaitForSingleObject(process.hProcess, 5000) == WAIT_OBJECT_0);
    assert(child_read && count == 2);
    assert(with_child > before + 8u * 1024u * 1024u);
    assert(ovpc_tree_read(tree, &after, &count) && count == 1);
    assert(after < with_child);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    /* A read that observes an exited member must make the next read discover
     * replacement workers, without waiting for the periodic tree refresh. */
    assert(ResetEvent(ready) && ResetEvent(stop));
    snprintf(command, sizeof command, "\"%s\" --child %llu %llu", path,
             (unsigned long long)(uintptr_t)ready, (unsigned long long)(uintptr_t)stop);
    assert(CreateProcessA(path, command, NULL, NULL, TRUE, 0, NULL, NULL, &startup, &process));
    assert(WaitForSingleObject(ready, 5000) == WAIT_OBJECT_0);
    const bool replacement_read = ovpc_tree_read(tree, &with_child, &count);
    assert(SetEvent(stop));
    assert(WaitForSingleObject(process.hProcess, 5000) == WAIT_OBJECT_0);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    CloseHandle(ready);
    CloseHandle(stop);
    ovpc_tree_close(tree);
    assert(replacement_read && count == 2);
}

int main(int argc, char** argv)
{
    if (argc == 4 && strcmp(argv[1], "--child") == 0) return child(argv[2], argv[3]);
    test_process_sources();
    test_affinity_and_system_edges();
    test_cpu_seconds_edges();
    test_tree_lifetime();
    puts("Windows host sources passed");
    return 0;
}
