// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Isolate the header's cache from native state. ThreadSanitizer must instrument
// this target; the C ABI substitutes are atomic and never own collector state.
#include <ovperf_collector/ovperf_collector.hpp>
#include <atomic>
#include <cstdio>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

static std::atomic<std::uint32_t> generation{1};
static std::atomic<int> registrations{0};
static std::atomic<int> errors{0};
static std::atomic<double> last_value{0};
static std::atomic<bool> initialized{true};
static std::atomic<std::uint32_t> registered_generation{0};
static std::atomic<unsigned> registration_calls{0};
static std::atomic<unsigned> accepted_samples{0};
static std::atomic<bool> pause_slot{false};
static std::atomic<bool> pause_nvtx{false};
static std::atomic<bool> paused{false};
static std::atomic<bool> resume{false};

struct CounterIdentity
{
    std::string_view name;
    std::string_view unit;
    ovpc_metric_kind_t kind = OVPC_METRIC_GAUGE;
    std::uint32_t domain = 0;
    unsigned metric_calls = 0;
    bool active = false;
};

static CounterIdentity& expected_identity()
{
    static CounterIdentity identity;
    return identity;
}

struct MetricRegistrationState
{
    std::atomic<unsigned> calls{0};
    std::atomic<std::int32_t> error{OVPC_OK};
};

static MetricRegistrationState& metric_registration_state()
{
    static MetricRegistrationState state;
    return state;
}

static void pause_once(std::atomic<bool>& requested)
{
    if (requested.exchange(false))
    {
        paused.store(true);
        while (!resume.load()) std::this_thread::yield();
    }
}

static std::uint64_t backend_counter_id(std::uint32_t current)
{
    return UINT64_C(0xfedcba9876540000) + current;
}

extern "C" {
std::uint32_t ovpc_generation(void) { return generation.load(); }
int ovpc_is_initialized(void) { return initialized.load(); }
std::int32_t ovpc_metric_typed(const char* name, const char* unit, ovpc_metric_kind_t kind)
{
    auto& registration = metric_registration_state();
    ++registration.calls;
    auto& identity = expected_identity();
    if (identity.active)
    {
        ++identity.metric_calls;
        if (identity.name != name || identity.unit != unit || identity.kind != kind) ++errors;
    }
    const auto error = initialized.load() ? registration.error.load() : OVPC_ERR_NOT_RUNNING;
    const auto slot = error == OVPC_OK ? static_cast<std::int32_t>(generation.load()) : error;
    pause_once(pause_slot);
    return slot;
}
void ovpc_record(std::int32_t slot, double value)
{
    if (slot < 0) return;
    if (slot != static_cast<std::int32_t>(generation.load())) ++errors;
    last_value.store(value);
}
double ovpc_last(std::int32_t slot)
{
    if (slot < 0) return 0;
    if (slot != static_cast<std::int32_t>(generation.load())) ++errors;
    return last_value.load();
}
int ovpc_is_collecting(void) { return initialized.load(); }
int ovpc_nvtx_enabled(void) { return 1; }
std::uint32_t ovpc_nvtx_domain(const char* name)
{
    return std::string_view(name) == "source.domain" ? 11 : 22;
}
std::uint64_t ovpc_nvtx_counter(std::uint32_t domain, const char* name, const char* unit)
{
    const auto& identity = expected_identity();
    if (identity.active &&
        (identity.name != name || identity.unit != unit || identity.domain != domain)) ++errors;
    ++registration_calls;
    const auto current = generation.load();
    auto previous = registered_generation.load();
    // Model backend deduplication, with a full-width opaque ID whose upper
    // bits do not encode the collector generation.
    if (previous != current && registered_generation.compare_exchange_strong(previous, current))
        ++registrations;
    pause_once(pause_nvtx);
    return backend_counter_id(current);
}
void ovpc_nvtx_counter_sample(std::uint32_t domain, std::uint64_t counter, double)
{
    const auto& identity = expected_identity();
    if (identity.active && identity.domain != domain) ++errors;
    // The native bridge passes this ID through without interpreting its bits.
    if (counter != 0)
    {
        if (counter != backend_counter_id(generation.load())) ++errors;
        ++accepted_samples;
    }
}
}

static_assert(std::is_copy_constructible<ovpc::Counter>::value, "Counter remains copyable");
static_assert(std::is_copy_assignable<ovpc::Counter>::value, "Counter remains assignable");
static_assert(std::is_nothrow_move_constructible<ovpc::Counter>::value, "Counter move remains noexcept");
static_assert(std::is_nothrow_move_assignable<ovpc::Counter>::value, "Counter move assignment remains noexcept");

static void check_counter_identity(ovpc::Counter& counter)
{
    auto& identity = expected_identity();
    identity = {"source.metric.with.owned.string.storage", "source-units-with-owned-storage",
                OVPC_METRIC_DURATION, 11, 0, true};
    const auto calls = registration_calls.load();
    counter.set(31);
    if (counter.name() != identity.name || counter.last() != 31 ||
        identity.metric_calls != 0 || registration_calls.load() != calls) ++errors;
    // A restart must resolve the copied/moved identity, not the destination's
    // previous name, units, kind or domain. Both caches are rebuilt once.
    ++generation;
    counter.set(32);
    if (counter.name() != identity.name || counter.last() != 32 ||
        identity.metric_calls != 1 || registration_calls.load() != calls + 1) ++errors;
    identity.active = false;
}

static void assign_counter(ovpc::Counter& destination, ovpc::Counter& source, bool move)
{
    if (move) destination = std::move(source);
    else destination = source;
}

static void check_counter_value_semantics()
{
    const ovpc::Domain source_domain{"source.domain"};
    const ovpc::Domain destination_domain{"destination.domain"};
    ovpc::Counter source{source_domain, "source.metric.with.owned.string.storage",
                         "source-units-with-owned-storage", ovpc::MetricKind::Duration};
    source.set(1);
    ovpc::Counter copied{source};
    check_counter_identity(copied);
    ovpc::Counter moved{std::move(copied)};
    check_counter_identity(moved);

    for (const bool move : {false, true})
    {
        source.set(2);
        ovpc::Counter destination{destination_domain, "destination.metric.with.owned.storage",
                                  "destination-byte-units", ovpc::MetricKind::Counter};
        destination.set(3);
        assign_counter(destination, source, move);
        check_counter_identity(destination);
        // Assigning through aliases exercises self-assignment without assuming
        // a self-moved string retains its value. Reassignment must remain valid.
        assign_counter(destination, destination, false);
        check_counter_identity(destination);
        assign_counter(destination, destination, true);
        source = ovpc::Counter{source_domain, "source.metric.with.owned.string.storage",
                               "source-units-with-owned-storage", ovpc::MetricKind::Duration};
        source.set(4);
        destination = source;
        check_counter_identity(destination);
    }
}

static void check_uninitialized_counter()
{
    auto& registration = metric_registration_state();
    initialized.store(false);
    ++generation;
    ovpc::Counter counter{"disabled", "count"};
    auto calls = registration.calls.load();
    for (unsigned i = 0; i < 64; ++i) counter.set(i);
    const auto disabled_calls = registration.calls.load() - calls;
    std::printf("disabled_counter_registrations=%u expected=0\n", disabled_calls);
    if (disabled_calls != 0 || counter.slot() != OVPC_ERR_NOT_RUNNING || counter.last() != 0) ++errors;

    // Initialization can reuse the generation cached during the preceding gap.
    initialized.store(true);
    calls = registration.calls.load();
    counter.set(41);
    if (counter.last() != 41 || registration.calls.load() != calls + 1) ++errors;

    // Shutdown invalidates the old positive slot once. The stable gap must not
    // repeatedly attempt registration, and the next init must recover again.
    initialized.store(false);
    ++generation;
    calls = registration.calls.load();
    for (unsigned i = 0; i < 64; ++i) counter.set(i);
    const auto shutdown_calls = registration.calls.load() - calls;
    std::printf("shutdown_gap_registrations=%u expected=1\n", shutdown_calls);
    if (shutdown_calls != 1) ++errors;
    initialized.store(true);
    calls = registration.calls.load();
    counter.set(42);
    if (counter.last() != 42 || registration.calls.load() != calls + 1) ++errors;
}

static void check_registration_failure_recovery()
{
    auto& registration = metric_registration_state();
    registration.error.store(OVPC_ERR_NOT_RUNNING);
    ovpc::Counter counter{"registration.failure", "count"};
    auto calls = registration.calls.load();
    if (counter.slot() != OVPC_ERR_NOT_RUNNING) ++errors;
    counter.set(51);
    if (registration.calls.load() != calls + 2) ++errors;
    registration.error.store(OVPC_OK);
    calls = registration.calls.load();
    counter.set(52);
    if (counter.last() != 52 || registration.calls.load() != calls + 1) ++errors;
}

static void check_terminal_registration_errors()
{
    auto& registration = metric_registration_state();
    for (const auto error : {OVPC_ERR_ALREADY_RUNNING, OVPC_ERR_INVALID, OVPC_ERR_IO,
                             OVPC_ERR_NOMEM, OVPC_ERR_FULL})
    {
        registration.error.store(error);
        ovpc::Counter counter{"registration.terminal", "count"};
        auto calls = registration.calls.load();
        for (unsigned i = 0; i < 64; ++i)
        {
            counter.set(i);
            if (counter.slot() != error || counter.last() != 0) ++errors;
        }
        const auto retries = registration.calls.load() - calls;
        std::printf("terminal_registration_error=%d retries=%u expected=0\n", error, retries);
        if (retries != 0) ++errors;

        // A terminal result is cached only for its collector lifetime.
        ++generation;
        calls = registration.calls.load();
        if (counter.slot() != error || counter.slot() != error ||
            registration.calls.load() != calls + 1) ++errors;
        registration.error.store(OVPC_OK);
        calls = registration.calls.load();
        if (counter.slot() != error || registration.calls.load() != calls) ++errors;
        ++generation;
        counter.set(61);
        if (counter.last() != 61 || registration.calls.load() != calls + 1) ++errors;
    }
}

int main()
{
    ovpc::Counter counter{"shared", "count"};
    unsigned cached_registration_retries = 0;
    for (unsigned round = 1; round <= 12; ++round)
    {
        generation.store(round);
        registrations.store(0);
        std::atomic<unsigned> ready{0};
        std::atomic<bool> go{false};
        std::vector<std::thread> workers;
        for (unsigned thread = 0; thread < 8; ++thread)
            workers.emplace_back([&, thread] {
                ++ready;
                while (!go.load()) std::this_thread::yield();
                for (unsigned i = 0; i < 200; ++i)
                {
                    if (thread % 3 == 0) counter.set(i);
                    else if (thread % 3 == 1) (void)counter.last();
                    else if (counter.slot() != static_cast<std::int32_t>(round)) ++errors;
                }
            });
        while (ready.load() != 8) std::this_thread::yield();
        go.store(true);
        for (auto& worker : workers) worker.join();
        if (registrations.load() != 1) ++errors;
        const auto calls = registration_calls.load();
        for (unsigned i = 0; i < 64; ++i) counter.set(i);
        cached_registration_retries += registration_calls.load() - calls;
    }
    std::printf("nvtx_cached_registration_retries=%u expected=0\n", cached_registration_retries);
    if (cached_registration_retries != 0) ++errors;
    ovpc::Counter copied(counter);
    ovpc::Counter moved(std::move(copied));
    copied = counter;
    moved = std::move(copied);
    moved.set(10);
    moved.add(2);
    if (moved.last() != 12 || moved.name() != "shared") ++errors;
    // Shutdown advances generation before the next init. A lookup in that
    // gap must not permanently cache the uninitialized error for the new run.
    ++generation;
    initialized.store(false);
    if (counter.slot() != OVPC_ERR_NOT_RUNNING) ++errors;
    initialized.store(true);
    if (counter.slot() != static_cast<std::int32_t>(generation.load())) ++errors;
    // Delay first use while another thread publishes a valid backend ID for
    // the same lifetime. Both calls must leave a reusable cache entry.
    pause_nvtx.store(true);
    std::thread first_registration([&] { counter.set(20); });
    while (!paused.load()) std::this_thread::yield();
    counter.set(21);
    resume.store(true);
    first_registration.join();
    auto samples = accepted_samples.load();
    const auto cached_calls = registration_calls.load();
    counter.set(22);
    if (accepted_samples.load() != samples + 1 || registration_calls.load() != cached_calls) ++errors;

    // A delayed slot resolver must not clear the independent new NVTX cache.
    ++generation;
    paused.store(false);
    resume.store(false);
    pause_slot.store(true);
    std::thread old_slot([&] { (void)counter.slot(); });
    while (!paused.load()) std::this_thread::yield();
    ++generation;
    counter.set(23);
    const auto calls = registration_calls.load();
    resume.store(true);
    old_slot.join();
    samples = accepted_samples.load();
    counter.set(24);
    if (accepted_samples.load() != samples + 1 || registration_calls.load() != calls) ++errors;
    check_counter_value_semantics();
    check_uninitialized_counter();
    check_registration_failure_recovery();
    check_terminal_registration_errors();
    std::printf("counter_cache_errors=%d sizeof=%zu alignof=%zu\n",
                errors.load(), sizeof(ovpc::Counter), alignof(ovpc::Counter));
    return errors.load() ? 1 : 0;
}
