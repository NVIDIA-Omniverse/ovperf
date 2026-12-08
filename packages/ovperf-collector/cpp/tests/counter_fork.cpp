// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Pause header cache refresh before the native lifetime guard is entered.
// Native atfork handlers cannot repair a mutex held here by the vanished thread.
#include <ovperf_collector/ovperf_collector.hpp>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <thread>
#include <sys/wait.h>
#include <unistd.h>

struct TestState
{
    std::atomic<std::uint32_t> generation{1};
    std::atomic<bool> pause_resolve{false};
    std::atomic<bool> entered{false};
    std::atomic<bool> release_resolve{false};
    std::atomic<unsigned> counter_registrations{0};
    std::atomic<std::uint64_t> sampled_counter{0};
};

static TestState& test_state()
{
    static TestState state;
    return state;
}

extern "C" {
std::uint32_t ovpc_generation(void) { return test_state().generation.load(); }
int ovpc_is_initialized(void) { return 1; }
int ovpc_is_collecting(void) { return 1; }
int ovpc_nvtx_enabled(void) { return 1; }
void ovpc_record(std::int32_t, double)
{
    // This probe checks cache ownership across fork; metric storage is irrelevant.
}
std::uint64_t ovpc_nvtx_counter(std::uint32_t, const char*, const char*)
{
    ++test_state().counter_registrations;
    return UINT64_C(0xfedcba9876540000) + test_state().generation.load();
}
void ovpc_nvtx_counter_sample(std::uint32_t, std::uint64_t counter, double)
{
    test_state().sampled_counter.store(counter);
}
std::int32_t ovpc_metric_typed(const char*, const char*, ovpc_metric_kind_t)
{
    auto& state = test_state();
    const auto current = state.generation.load();
    if (state.pause_resolve.load())
    {
        state.entered.store(true);
        while (!state.release_resolve.load()) std::this_thread::yield();
    }
    return static_cast<std::int32_t>(current);
}
}

int main()
{
    ovpc::Counter counter{"fork.shared"};
    auto& state = test_state();
    state.generation.store(2);
    state.pause_resolve.store(true);
    std::thread worker([&counter] { (void)counter.slot(); });
    while (!state.entered.load()) std::this_thread::yield();
    const auto child = fork();
    if (child == 0)
    {
        alarm(3);
        state.pause_resolve.store(false);
        state.generation.store(3);
        counter.set(1);
        counter.set(2);
        const bool recovered = counter.slot() == 3 && state.counter_registrations.load() == 1 &&
            state.sampled_counter.load() == UINT64_C(0xfedcba9876540003);
        _exit(recovered ? 0 : 2);
    }
    int status = 0;
    pid_t waited;
    do { waited = child < 0 ? -1 : waitpid(child, &status, 0); }
    while (waited < 0 && errno == EINTR);
    state.release_resolve.store(true);
    worker.join();
    if (waited != child || child < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
    {
        std::fprintf(stderr, "Counter child did not recover: child=%ld wait=%ld status=%d\n",
                     static_cast<long>(child), static_cast<long>(waited), status);
        return 1;
    }
    std::puts("counter_fork: child recovered during paused parent cache refresh");
    return 0;
}
