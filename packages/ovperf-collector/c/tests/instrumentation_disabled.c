/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include <ovperf_collector/ovperf_regions.h>

int main(void)
{
    OVPC_REGION_BEGIN(region, missing_category(), missing_modes(), missing_label());
    OVPC_REGION_END(region);
    OVPC_FUNCTION_BEGIN(function, missing_category(), missing_modes());
    OVPC_REGION_END(function);
    return 0;
}
