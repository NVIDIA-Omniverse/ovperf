/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * macOS hardware probes; the hardware/GPU JSON schema remains shared.
 */
/* Everything below is macOS only. Elsewhere the file compiles to nothing, so a
 * build that takes every source in this directory still links. */
#ifdef __APPLE__
#include "ovpc_internal.h"

#include <libproc.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <unistd.h>

static int64_t sysctl_count(const char* name)
{
    int value = 0;
    size_t size = sizeof value;
    if (sysctlbyname(name, &value, &size, NULL, 0) != 0 || size != sizeof value) return -1;
    return value;
}

static void nullable_count(ovpc_buf* b, const char* name, size_t name_len, int64_t count)
{
    ovpc_buf_literal(b, ",\"");
    ovpc_buf_write(b, name, name_len);
    ovpc_buf_literal(b, "\":");
    if (count > 0) ovpc_buf_int64(b, count);
    else ovpc_buf_literal(b, "null");
}

void ovpc_macos_cpu_json(ovpc_buf* b)
{
    char model[192];
    size_t size = sizeof model;
    if (sysctlbyname("machdep.cpu.brand_string", model, &size, NULL, 0) != 0 || size == 0)
        model[0] = '\0';
    model[sizeof model - 1] = '\0';
    const double effective = ovpc_effective_cores();
    ovpc_buf_literal(b, "{\"model\":");
    if (model[0]) ovpc_buf_json_str(b, model);
    else ovpc_buf_literal(b, "null");
    nullable_count(b, "logical_cores", sizeof "logical_cores" - 1, sysctl_count("hw.logicalcpu"));
    nullable_count(b, "physical_cores", sizeof "physical_cores" - 1, sysctl_count("hw.physicalcpu"));
    nullable_count(b, "sockets", sizeof "sockets" - 1, sysctl_count("hw.packages"));
    /* No affinity mask exists to narrow it: the allowance is every online CPU. */
    nullable_count(b, "affinity_cores", sizeof "affinity_cores" - 1, (int64_t)effective);
    ovpc_buf_literal(b, ",\"effective_cores\":");
    if (effective > 0.0) ovpc_buf_json_num(b, effective);
    else ovpc_buf_literal(b, "null");
    ovpc_buf_literal(b, ",\"governor\":null}");
}

/* Appends fields after the common capability block's nonempty prefix. */
void ovpc_macos_capability_json(ovpc_buf* b)
{
    struct rusage_info_v2 usage;
    const bool has_io = proc_pid_rusage(getpid(), RUSAGE_INFO_V2, (rusage_info_t*)&usage) == 0;
    /* What the tree sampler needs of every member; listing children cannot
     * fail in a way that tells. */
    struct rusage_info_v0 own;
    const bool has_tree = proc_pid_rusage(getpid(), RUSAGE_INFO_V0, (rusage_info_t*)&own) == 0;
    uint64_t total, idle;
    const bool has_system_cpu = ovpc_read_system_cpu(&total, &idle).status == OVPC_API_SUCCESS;
    ovpc_buf_literal(b, ",\"process_io\":");
    ovpc_buf_json_bool(b, has_io);
    ovpc_buf_literal(b, ",\"process_tree\":");
    ovpc_buf_json_bool(b, has_tree);
    ovpc_buf_literal(b, ",\"process_io_source\":");
    if (has_io) ovpc_buf_json_str(b, "proc_pid_rusage");
    else ovpc_buf_literal(b, "null");
    /* Storage-device bytes, the Linux read_bytes/write_bytes meaning. */
    ovpc_buf_literal(b, ",\"process_io_storage_bytes\":");
    ovpc_buf_json_bool(b, has_io);
    ovpc_buf_literal(b, ",\"process_io_transfer_bytes\":false,\"system_cpu\":");
    ovpc_buf_json_bool(b, has_system_cpu);
    ovpc_buf_literal(b, ",\"process_cpu_allowance_source\":");
    if (ovpc_effective_cores() > 0.0) ovpc_buf_json_str(b, "online_cpu_count");
    else ovpc_buf_literal(b, "null");
    ovpc_buf_literal(b, ",\"job_object_limits\":null");
}
#else
typedef int ovpc_macos_source; /* a translation unit needs one declaration */
#endif /* __APPLE__ */
