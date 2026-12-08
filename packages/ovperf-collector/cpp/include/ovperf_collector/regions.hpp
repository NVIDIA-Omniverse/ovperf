// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ovperf_collector/ovperf_regions.h>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

namespace ovpc
{
/// Register once per library or subsystem. Handles survive collector shutdown.
class Category
{
public:
    Category() noexcept = default;
    explicit Category(const char* name) noexcept : m_id(ovpc_category_register(name)) {}
    ovpc_category_t id() const noexcept { return m_id; }
    bool valid() const noexcept { return m_id >= 0; }
    std::uint32_t enabled_modes() const noexcept { return ovpc_category_enabled_modes(m_id); }
private:
    ovpc_category_t m_id = 0;
};

inline int set_category_filter(std::uint32_t modes, const char* include = nullptr,
                               const char* exclude = nullptr) noexcept
{
    return ovpc_category_set_filter(modes, include, exclude).status;
}

/// One region with independently selected timing, recording, and NVTX output.
/// The application owns collector initialization and collection lifetime.
class Region
{
public:
    Region(Category category, const char* name, std::uint32_t modes = OVPC_INSTRUMENT_ALL,
           std::uint32_t domain = 0, std::uint32_t color = 0) noexcept
    {
        ovpc_region_begin_into(&m_region, category.id(), name, modes, domain, color);
    }
    Region(Category category, const std::string& name, std::uint32_t modes = OVPC_INSTRUMENT_ALL,
           std::uint32_t domain = 0, std::uint32_t color = 0) noexcept
        : Region(category, name.c_str(), modes, domain, color) {}
    ~Region() { end(); }
    Region(const Region&) = delete;
    Region& operator=(const Region&) = delete;
    Region& operator=(Region&&) = delete;
    Region(Region&& other) noexcept : m_region(other.m_region) { other.m_region.active = 0; }

    /// Call the name factory only if an operation can execute. Accepts a
    /// const char* or std::string result, including temporary strings
    /// returned by value. A const char* must outlive the factory call:
    /// returning temp().c_str() from it leaves a dangling pointer.
    template<class NameFactory>
    static Region lazy(Category category, NameFactory&& name,
                       std::uint32_t modes = OVPC_INSTRUMENT_ALL,
                       std::uint32_t domain = 0, std::uint32_t color = 0)
    {
        modes &= ovpc_region_enabled_modes(category.id(), modes);
        if (!modes)
            return Region();
        return Region(category, std::forward<NameFactory>(name)(), modes, domain, color);
    }

    double end() noexcept { return m_region.active ? ovpc_region_end(&m_region) : m_region.elapsed; }
    double elapsed_seconds() const noexcept { return m_region.elapsed; }
    std::uint32_t modes() const noexcept { return m_region.modes; }
private:
    Region() noexcept : m_region{} { m_region.elapsed = std::numeric_limits<double>::quiet_NaN(); }
    ovpc_region_t m_region;
};
} // namespace ovpc

#define OVPC_DETAIL_JOIN_IMPL(a, b) a##b
#define OVPC_DETAIL_JOIN(a, b) OVPC_DETAIL_JOIN_IMPL(a, b)
#if OVPC_ENABLE_INSTRUMENTATION
// Use this declaration for categories referenced only by annotation macros.
// Explicit Category/Region APIs retain the same definitions in every TU.
#define OVPC_CATEGORY(variable, name) static const ::ovpc::Category variable(name)
#define OVPC_REGION(category, modes, name) \
    auto OVPC_DETAIL_JOIN(ovpc_region_, __COUNTER__) = \
        ::ovpc::Region::lazy((category), [&]() { return (name); }, (modes))
// Capture __func__ at the call site, not inside a lambda where it is operator().
#define OVPC_FUNCTION(category, modes) \
    ::ovpc::Region OVPC_DETAIL_JOIN(ovpc_function_, __COUNTER__)((category), __func__, (modes))
#else
#define OVPC_CATEGORY(variable, name)
#define OVPC_REGION(category, modes, name) ((void)0)
#define OVPC_FUNCTION(category, modes) ((void)0)
#endif
