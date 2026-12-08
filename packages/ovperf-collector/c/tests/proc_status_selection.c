/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include "ovpc_internal.h"

#include <assert.h>
#include <stdio.h>

int main(void)
{
    ovpc_proc_sampler* proc = ovpc_proc_open_selected(OVPC_SOURCE_STATUS);
    assert(proc);
    uint64_t detail[4];
    bool present[4];
    /* A memory-only request keeps peak RSS valid without returning a thread
     * count. Windows can omit its independent Toolhelp snapshot entirely. */
    assert(ovpc_proc_status_read(proc, detail, present, false) == -1);
    assert(present[3] && detail[3] > 0);
    const uint64_t peak = detail[3];
    assert(ovpc_proc_status_read(proc, detail, present, true) > 0);
    assert(present[3] && detail[3] >= peak);
    ovpc_proc_memory_detail(proc, detail, present);
    assert(present[3] && detail[3] >= peak);
    ovpc_proc_close(proc);

    assert(ovpc_proc_status_read(NULL, detail, present, false) == -1);
    for (int i = 0; i < 4; ++i) assert(!present[i] && detail[i] == 0);
    puts("Status selection preserves memory and optional thread counts");
    return 0;
}
