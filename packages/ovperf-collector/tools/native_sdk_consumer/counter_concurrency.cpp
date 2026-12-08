// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <ovperf_collector/ovperf_collector.hpp>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)

int main()
{
    ovpc::Config config;
    config.collect_gpu = false;
    config.nvtx = 1;
    config.metrics = {{"*", false, std::nullopt}};
    CHECK(ovpc::init(config) == OVPC_API_SUCCESS);
    ovpc::Counter counter{"sdk.shared", "count", ovpc::MetricKind::Counter};
    for (const unsigned threads : {1u, 2u, 4u, 8u, 16u, 32u})
    {
        CHECK(ovpc::start_collection() == OVPC_API_SUCCESS);
        std::mutex gate;
        std::condition_variable changed;
        unsigned ready = 0;
        bool go = false;
        std::atomic<unsigned> errors{0};
        std::vector<std::thread> workers;
        for (unsigned i = 0; i < threads; ++i)
            workers.emplace_back([&] {
                {
                    std::unique_lock<std::mutex> lock(gate);
                    ++ready;
                    changed.notify_all();
                    changed.wait(lock, [&] { return go; });
                }
                for (unsigned n = 0; n < 200; ++n)
                {
                    counter.set(n);
                    if (counter.slot() < 0 || !std::isfinite(counter.last())) ++errors;
                }
            });
        {
            std::unique_lock<std::mutex> lock(gate);
            changed.wait(lock, [&] { return ready == threads; });
            go = true;
        }
        changed.notify_all();
        for (auto& worker : workers) worker.join();
        CHECK(errors.load() == 0);
        CHECK(ovpc::stop_collection() == OVPC_API_SUCCESS);
        const auto summary = ovpc::summary();
        const std::string key = "\"sdk.shared\":{\"n\":";
        const auto position = summary.find(key);
        CHECK(position != std::string::npos);
        CHECK(std::strtoul(summary.c_str() + position + key.size(), nullptr, 10) == threads * 200);
        CHECK(counter.last() == 199);
        auto copied = counter;
        auto moved = std::move(copied);
        CHECK(moved.name() == counter.name() && moved.slot() == counter.slot());
        CHECK(ovpc::shutdown() == OVPC_API_SUCCESS);
        CHECK(ovpc::init(config) == OVPC_API_SUCCESS);
    }
    // Overlap cache refresh with final shutdown/reinitialize. No sample count
    // is promised across these lifecycle boundaries; check memory safety and
    // successful recovery into the final initialized generation instead.
    CHECK(ovpc::start_collection() == OVPC_API_SUCCESS);
    std::atomic<bool> done{false};
    std::vector<std::thread> workers;
    for (unsigned i = 0; i < 4; ++i)
        workers.emplace_back([&] {
            while (!done.load())
            {
                counter.set(7);
                (void)counter.last();
                (void)counter.slot();
            }
        });
    for (unsigned round = 0; round < 8; ++round)
    {
        // Workers must always be joined before reporting lifecycle failures.
        if (ovpc::shutdown() != OVPC_API_SUCCESS || ovpc::init(config) != OVPC_API_SUCCESS ||
            ovpc::start_collection() != OVPC_API_SUCCESS)
        {
            done.store(true);
            for (auto& worker : workers) worker.join();
            return 2;
        }
    }
    done.store(true);
    for (auto& worker : workers) worker.join();
    counter.set(42);
    CHECK(counter.last() == 42);
    CHECK(ovpc::stop_collection() == OVPC_API_SUCCESS);
    CHECK(ovpc::shutdown() == OVPC_API_SUCCESS);
    std::puts("counter_concurrency: sample counts, copies, moves and restart passed");
    return 0;
}
