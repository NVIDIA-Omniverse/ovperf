// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <ovperf_collector/regions.hpp>
#include <ovperf_collector/ovperf_collector_config.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)

static_assert(!std::is_copy_constructible<ovpc::Region>::value, "active regions must not be copied");
static_assert(!std::is_copy_assignable<ovpc::Region>::value, "active regions must not be copied");
static_assert(std::is_nothrow_move_constructible<ovpc::Region>::value, "moving must transfer ownership");

static int sample_count(const char* name)
{
    size_t required = ovpc_run_json(nullptr, 0, 0);
    std::vector<char> json(required + 1);
    if (!ovpc_run_json(json.data(), json.size(), 0)) return -1;
    char key[256];
    std::snprintf(key, sizeof key, "\"scope.%s.duration_ms\":{\"n\":", name);
    const char* summary = std::strstr(json.data(), "\"summary\":{");
    const char* found = summary ? std::strstr(summary, key) : nullptr;
    return found ? std::atoi(found + std::strlen(key)) : 0;
}

static int early_return(ovpc::Category category)
{
    OVPC_FUNCTION(category, OVPC_INSTRUMENT_RECORD);
    return 42;
}

static void throw_after_begin(ovpc::Category category)
{
    OVPC_REGION(category, OVPC_INSTRUMENT_RECORD, std::string("exception"));
    throw std::runtime_error("test unwinding");
}

int main()
{
    ovpc::Category category("cpp.library");
    CHECK(category.valid());
    CHECK(ovpc::Category().id() == 0);
    CHECK(!ovpc::Category("invalid..category").valid());
    int calls = 0;
    CHECK(ovpc::set_category_filter(OVPC_INSTRUMENT_ALL, "") == OVPC_API_SUCCESS);
    {
        OVPC_REGION(category, OVPC_INSTRUMENT_ALL, (++calls, std::string("disabled")));
        auto disabled = ovpc::Region::lazy(category, [&]() { ++calls; return "disabled_direct"; });
        CHECK(disabled.modes() == 0 && std::isnan(disabled.end()));
    }
    CHECK(calls == 0);
    CHECK(ovpc::set_category_filter(OVPC_INSTRUMENT_ALL) == OVPC_API_SUCCESS);
    {
        ovpc::Region timing(category, "standalone", OVPC_INSTRUMENT_TIMING);
        CHECK(timing.modes() == OVPC_INSTRUMENT_TIMING);
        CHECK(std::isfinite(timing.end()));
    }
    CHECK(!ovpc_is_initialized());
    ovpc_config_entry_t entries[] = {
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, false),
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_metric({"*", 1}, false)
    };
    ovpc_config_t config = { entries, 3 };
    CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    CHECK(early_return(category) == 42);
    CHECK(sample_count("early_return") == 1);
    CHECK(sample_count("operator()") == 0);
    try { throw_after_begin(category); CHECK(false); }
    catch (const std::runtime_error&) {}
    CHECK(sample_count("exception") == 1);
    {
        auto first = ovpc::Region::lazy(category, [&]() { ++calls; return std::string("moved"); },
                                         OVPC_INSTRUMENT_RECORD);
        CHECK(calls == 1);
        ovpc::Region moved(std::move(first));
        CHECK(std::isnan(first.end()));
        double elapsed = moved.end();
        CHECK(std::isfinite(elapsed));
        CHECK(moved.end() == elapsed && moved.elapsed_seconds() == elapsed);
        CHECK(sample_count("moved") == 1);
        CHECK(ovpc_last(ovpc_metric("scope.moved.duration_ms", "ms")) == elapsed * 1000.0);
    }
    CHECK(sample_count("moved") == 1);
    {
        ovpc::Region active(category, "policy_changed", OVPC_INSTRUMENT_RECORD);
        CHECK(ovpc::set_category_filter(OVPC_INSTRUMENT_ALL, "") == OVPC_API_SUCCESS);
        CHECK(std::isfinite(active.end()));
        OVPC_REGION(category, OVPC_INSTRUMENT_ALL, (++calls, "excluded_after_change"));
        CHECK(calls == 1);
    }
    CHECK(sample_count("policy_changed") == 1);
    CHECK(sample_count("excluded_after_change") == 0);
    CHECK(ovpc::set_category_filter(OVPC_INSTRUMENT_ALL) == OVPC_API_SUCCESS);
    {
        ovpc::Region outer(category, "outer", OVPC_INSTRUMENT_RECORD);
        { OVPC_REGION(category, OVPC_INSTRUMENT_RECORD, "inner"); }
    }
    CHECK(sample_count("outer") == 1 && sample_count("inner") == 1);
    for (bool stop : {false, true})
    {
        for (std::uint32_t requested : {OVPC_INSTRUMENT_RECORD,
                static_cast<ovpc_instrument_mode_t>(OVPC_INSTRUMENT_RECORD | OVPC_INSTRUMENT_TIMING)})
        {
            int status = -1;
            auto changed = ovpc::Region::lazy(category, [&]() {
                status = stop ? ovpc_stop_collection().status :
                    ovpc::set_category_filter(OVPC_INSTRUMENT_RECORD, "");
                return "changed_during_label";
            }, requested);
            CHECK(status == OVPC_API_SUCCESS);
            CHECK(changed.modes() == (requested & OVPC_INSTRUMENT_TIMING));
            CHECK(std::isfinite(changed.end()) == !!(requested & OVPC_INSTRUMENT_TIMING));
            CHECK(sample_count("changed_during_label") == 0);
            CHECK(ovpc::set_category_filter(OVPC_INSTRUMENT_ALL) == OVPC_API_SUCCESS);
            if (stop) CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
        }
    }
    CHECK(ovpc_stop_collection().status == OVPC_API_SUCCESS);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(category.id() == ovpc::Category("cpp.library").id());
    return 0;
}
