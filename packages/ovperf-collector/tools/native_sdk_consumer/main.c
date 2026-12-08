/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include <ovperf_collector/ovperf_collector.h>
#include <ovperf_collector/ovperf_timing.h>
#include <ovperf_collector/ovperf_regions.h>
#include <math.h>

int main(void)
{
    ovpc_timer_t timer = {0};
    if (ovpc_timer_start(&timer) <= 0 || ovpc_timer_stop(&timer) < 0.0)
        return 1;
    if (ovpc_set_thread_name("sdk-c").status != OVPC_API_SUCCESS)
        return 2;
    ovpc_config config = ovpc_config_default();
    config.collect_gpu = 0;
    config.nvtx = 1;
    if (ovpc_initialize_struct(&config).status != OVPC_API_SUCCESS)
        return 3;
    if (ovpc_start_collection().status != OVPC_API_SUCCESS)
        return 4;
    uint64_t scope = ovpc_scope_begin(0, "sdk.c", 0, 1);
    const double elapsed = ovpc_scope_end_elapsed(scope);
    if (!scope || !isfinite(elapsed) || elapsed < 0.0)
        return 5;
    int32_t slot = ovpc_metric("sdk.value", "count");
    if (slot < 0)
        return 6;
    ovpc_record(slot, 42.0);
    if (ovpc_last(slot) != 42.0)
        return 7;
    ovpc_category_t category = ovpc_category_register("sdk.consumer.c");
    if (category < 0)
        return 11;
    OVPC_REGION_BEGIN(region, category, OVPC_INSTRUMENT_ALL, "sdk.c.region");
    if (!isfinite(OVPC_REGION_END(region)))
        return 12;
    ovpc_region_begin_into(&region, category, "sdk.c.reused", OVPC_INSTRUMENT_ALL, 0, 0);
    if (!isfinite(ovpc_region_end(&region)))
        return 13;
    ovpc_nvtx_mark(0, "sdk-c", ovpc_payload_none(), 0);
    if (ovpc_stop_collection().status != OVPC_API_SUCCESS)
        return 8;
    if (ovpc_export_json("sdk-c.json", 0) != 0)
        return 9;
    return ovpc_shutdown().status == OVPC_API_SUCCESS ? 0 : 10;
}
