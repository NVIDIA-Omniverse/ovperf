/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include <ovperf_collector/ovperf_regions.h>
#include <ovperf_collector/ovperf_timing.h>
#include <math.h>
#include "ovpc_internal.h"

uint32_t ovpc_region_enabled_modes(ovpc_category_t category, uint32_t modes)
{
    if (modes & ~OVPC_INSTRUMENT_ALL)
        return 0;
    modes &= ovpc_category_enabled_modes(category);
    if ((modes & OVPC_INSTRUMENT_RECORD) && !ovpc_is_collecting())
        modes &= ~OVPC_INSTRUMENT_RECORD;
    if ((modes & OVPC_INSTRUMENT_NVTX) && !ovpc_nvtx_enabled())
        modes &= ~OVPC_INSTRUMENT_NVTX;
    if (modes & OVPC_INSTRUMENT_RECORD)
        modes |= OVPC_INSTRUMENT_TIMING;
    return modes;
}

static void region_begin(ovpc_region_t* region, ovpc_category_t category,
                         const char* name, uint32_t modes, uint32_t domain, uint32_t color)
{
    *region = (ovpc_region_t){0};
    region->elapsed = NAN;
    region->modes = ovpc_region_enabled_modes(category, modes);
    if (!region->modes)
        return;
    region->active = 1;
    region->domain = domain;
    if (region->modes & OVPC_INSTRUMENT_NVTX)
    {
        region->generation = ovpc_generation();
        region->range = ovpc_nvtx_range_start(domain, name, ovpc_payload_none(), color);
    }
    if (region->modes & OVPC_INSTRUMENT_RECORD)
    {
        region->scope = ovpc_scope_begin_timed(domain, name, color, &region->started);
        if (!region->scope)
            region->modes &= ~OVPC_INSTRUMENT_RECORD;
    }
    /* Successful recording supplied the same start used by its duration.
     * Keep an independent clock only for local timing or a failed begin. */
    if ((region->modes & OVPC_INSTRUMENT_TIMING) && !region->scope)
        region->started = ovpc_monotonic_seconds();
}

ovpc_region_t ovpc_region_begin(ovpc_category_t category, const char* name,
                               uint32_t modes, uint32_t domain, uint32_t color)
{
    ovpc_region_t region;
    region_begin(&region, category, name, modes, domain, color);
    return region;
}

void ovpc_region_begin_into(ovpc_region_t* region, ovpc_category_t category,
                            const char* name, uint32_t modes, uint32_t domain, uint32_t color)
{
    if (region)
        region_begin(region, category, name, modes, domain, color);
}

double ovpc_region_end(ovpc_region_t* region)
{
    if (!region)
        return NAN;
    if (!region->active)
        return region->elapsed;
    region->active = 0;
    if (region->scope)
        region->elapsed = ovpc_scope_end_elapsed(region->scope);
    if ((region->modes & OVPC_INSTRUMENT_TIMING) && isnan(region->elapsed))
    {
        const double elapsed = ovpc_monotonic_seconds() - region->started;
        region->elapsed = isfinite(elapsed) && elapsed >= 0 ? elapsed : NAN;
    }
    if (region->range && region->generation == ovpc_generation())
        ovpc_nvtx_range_end(region->domain, region->range);
    region->scope = region->range = 0;
    return region->elapsed;
}
