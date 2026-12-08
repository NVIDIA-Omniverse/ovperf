/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#ifndef OVPC_CATEGORIES_H
#define OVPC_CATEGORIES_H

#include <ovperf_collector/ovperf_collector.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t ovpc_category_t;

typedef enum ovpc_instrument_mode_t
{
    OVPC_INSTRUMENT_TIMING = 1,
    OVPC_INSTRUMENT_RECORD = 2,
    OVPC_INSTRUMENT_NVTX = 4,
    OVPC_INSTRUMENT_ALL = 7
} ovpc_instrument_mode_t;

/* Register once, then cache the handle. Names have 1..127 ASCII bytes and
 * nonempty dot-separated components made of letters, digits, '_' and '-'.
 * Names are case-sensitive. Handle 0 is the category "default". At most 256
 * categories, including "default", can be registered in one process.
 * Repeated registration returns the same handle, including after shutdown.
 * Registration does not require initialization. Returns OVPC_ERR_INVALID,
 * OVPC_ERR_FULL or OVPC_ERR_IO on failure. Categories are never unregistered. */
OVPC_API ovpc_category_t ovpc_category_register(const char* name);

/* Replace the filters for the selected mode bits. Other modes are unchanged.
 * include NULL means all; include "" means none. exclude NULL or "" means
 * none. Lists are comma-separated category names or the standalone token '*'.
 * A name matches itself and its dot-separated descendants. Exclusion wins.
 * Whitespace, empty list elements, and other wildcard forms are invalid.
 * Each list has at most 32 elements and 4095 bytes, excluding the terminator.
 * Invalid input leaves every filter unchanged. Copies input strings.
 * New registrations inherit current filters. Handles and filters survive
 * collection restart and shutdown. All mode bits initially permit all names.
 * Updates publish one complete mask per category. They are not an atomic
 * transaction across different categories. Apply filters before starting
 * worker threads when all threads need the same configuration boundary. */
OVPC_API ovpc_result_t ovpc_category_set_filter(uint32_t modes, const char* include,
                                              const char* exclude);

/* One atomic load, with no registry lock, allocation, or string comparison.
 * Returns zero for invalid/unregistered handles. This is the filter mask,
 * not runtime availability: collection and NVTX can still be disabled.
 * Callers snapshot this mask when a zone begins. A later filter change must
 * not prevent the matching end operation for a zone already begun. */
OVPC_API uint32_t ovpc_category_enabled_modes(ovpc_category_t category);

#ifdef __cplusplus
}
#endif
#endif
