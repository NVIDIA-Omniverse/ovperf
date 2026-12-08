/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#ifndef OVPC_REGIONS_H
#define OVPC_REGIONS_H

#include <ovperf_collector/ovperf_categories.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Caller-owned region. Do not copy an active region. Recording regions must
 * end on the starting thread in stack order, like ovpc_scope_begin/end.
 * Initialize with ovpc_region_begin, then end exactly once (repeated end is
 * harmless). Fields are read-only snapshots, not configuration inputs. */
typedef struct ovpc_region
{
    double started;
    double elapsed;
    uint64_t scope;
    uint64_t range;
    uint32_t domain;
    uint32_t generation;
    uint32_t modes;
    uint32_t active;
} ovpc_region_t;

/* Category filtering happens before checking runtime availability. Recording
 * requires active collection and implies timing, even if the timing filter
 * excludes this category. NVTX requires initialization and an enabled gate,
 * but does not require collection. Timing alone works before initialization.
 * Unknown bits and invalid categories disable the request. */
OVPC_API uint32_t ovpc_region_enabled_modes(ovpc_category_t category, uint32_t modes);

/* Begin a region using the current category policy. Changes to that policy
 * apply to subsequent begins, not to active regions. name is used only when
 * recording or emitting NVTX. The function does not retain the caller's name.
 * domain and color have the same meaning as in ovpc_scope_begin.
 * No operation starts/stops collection or acquires lifecycle ownership. */
OVPC_API ovpc_region_t ovpc_region_begin(ovpc_category_t category, const char* name,
                                      uint32_t modes, uint32_t domain, uint32_t color);

/* Same operation with reusable caller-owned storage. Overwrites an inactive
 * state; do not overwrite an active region. A NULL output is a no-op. */
OVPC_API void ovpc_region_begin_into(ovpc_region_t* region, ovpc_category_t category,
                                   const char* name, uint32_t modes,
                                   uint32_t domain, uint32_t color);

/* Returns seconds, or NaN when timing is disabled or the local clock fails
 * or moves backwards. When recording succeeds,
 * returns the exact recorded duration. If collection stops before end, returns
 * local elapsed time without adding a sample to a later recording. Final
 * shutdown retires NVTX state; never end a range in a replacement runtime.
 * NVTX ranges are independent from duration scopes and survive a collection
 * stop. Explicit application teardown must wait for active instrumentation. */
OVPC_API double ovpc_region_end(ovpc_region_t* region);

/* C has no portable RAII. These macros pair explicit begin/end calls while
 * avoiding evaluation of name when all requested operations are disabled.
 * category and modes expressions execute once. Do not return/goto past END.
 * C++ consumers should use the RAII macros in regions.hpp instead. */
#ifndef OVPC_ENABLE_INSTRUMENTATION
#define OVPC_ENABLE_INSTRUMENTATION 1
#endif
#if OVPC_ENABLE_INSTRUMENTATION != 0 && OVPC_ENABLE_INSTRUMENTATION != 1
#error "OVPC_ENABLE_INSTRUMENTATION must be 0 or 1"
#endif

#if OVPC_ENABLE_INSTRUMENTATION
#define OVPC_REGION_BEGIN(variable, category, modes, name) \
    const ovpc_category_t variable##_category = (category); \
    const uint32_t variable##_requested = (modes); \
    const uint32_t variable##_modes = \
        ovpc_region_enabled_modes(variable##_category, variable##_requested) & variable##_requested; \
    ovpc_region_t variable = ovpc_region_begin(variable##_category, \
        variable##_modes ? (name) : NULL, \
        variable##_modes, 0, 0)
#define OVPC_FUNCTION_BEGIN(variable, category, modes) \
    OVPC_REGION_BEGIN(variable, category, modes, __func__)
#define OVPC_REGION_END(variable) ovpc_region_end(&(variable))
#else
/* Arguments are intentionally absent, even at -O0. No region variable is
 * declared: use the paired macros only, not its state or end result. */
#define OVPC_REGION_BEGIN(variable, category, modes, name) ((void)0)
#define OVPC_FUNCTION_BEGIN(variable, category, modes) ((void)0)
#define OVPC_REGION_END(variable) ((void)0)
#endif

#ifdef __cplusplus
}
#endif
#endif
