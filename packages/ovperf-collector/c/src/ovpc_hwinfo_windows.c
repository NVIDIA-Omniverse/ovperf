/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Windows hardware probes; the hardware/GPU JSON schema remains shared.
 */
#include "ovpc_internal.h"

#include <stddef.h>
#include <stdlib.h>
#include <windows.h>
#include <tlhelp32.h>

static void topology(int* cores, int* sockets)
{
    *cores = *sockets = -1;
    DWORD size = 0;
    if (GetLogicalProcessorInformationEx(RelationAll, NULL, &size) ||
        GetLastError() != ERROR_INSUFFICIENT_BUFFER || !size || size > 4u * 1024u * 1024u)
        return;
    unsigned char* buffer = malloc(size);
    if (!buffer) return;
    if (GetLogicalProcessorInformationEx(RelationAll,
            (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buffer, &size))
    {
        int physical = 0, packages = 0;
        DWORD offset = 0;
        const size_t header_size = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor);
        while (size - offset >= header_size)
        {
            const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* entry =
                (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)(buffer + offset);
            if (entry->Size < header_size || entry->Size > size - offset) break;
            if (entry->Relationship == RelationProcessorCore) ++physical;
            if (entry->Relationship == RelationProcessorPackage) ++packages;
            offset += entry->Size;
        }
        if (offset == size)
        {
            if (physical) *cores = physical;
            if (packages) *sockets = packages;
        }
    }
    free(buffer);
}

static void nullable_count(ovpc_buf* b, const char* name, size_t name_len, int64_t count)
{
    ovpc_buf_literal(b, ",\"");
    ovpc_buf_write(b, name, name_len);
    ovpc_buf_literal(b, "\":");
    if (count > 0) ovpc_buf_int64(b, count);
    else ovpc_buf_literal(b, "null");
}

void ovpc_windows_cpu_json(ovpc_buf* b)
{
    WCHAR wide_model[192] = {0};
    char model[768] = {0};
    DWORD size = sizeof wide_model;
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                     L"ProcessorNameString", RRF_RT_REG_SZ, NULL, wide_model, &size) == ERROR_SUCCESS)
        WideCharToMultiByte(CP_UTF8, 0, wide_model, -1, model, sizeof model, NULL, NULL);
    int physical, sockets;
    topology(&physical, &sockets);
    const DWORD logical = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    const double effective = ovpc_effective_cores();
    ovpc_buf_literal(b, "{\"model\":");
    if (model[0]) ovpc_buf_json_str(b, model);
    else ovpc_buf_literal(b, "null");
    nullable_count(b, "logical_cores", sizeof "logical_cores" - 1, logical);
    nullable_count(b, "physical_cores", sizeof "physical_cores" - 1, physical);
    nullable_count(b, "sockets", sizeof "sockets" - 1, sockets);
    nullable_count(b, "affinity_cores", sizeof "affinity_cores" - 1, (int64_t)effective);
    ovpc_buf_literal(b, ",\"effective_cores\":");
    if (effective > 0.0) ovpc_buf_json_num(b, effective);
    else ovpc_buf_literal(b, "null");
    ovpc_buf_literal(b, ",\"governor\":null}");
}

/* Appends fields after the common capability block's nonempty prefix. */
void ovpc_windows_capability_json(ovpc_buf* b)
{
    IO_COUNTERS io;
    const bool has_io = GetProcessIoCounters(GetCurrentProcess(), &io) != 0;
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    const bool has_tree = snapshot != INVALID_HANDLE_VALUE;
    if (has_tree) CloseHandle(snapshot);
    uint64_t total, idle;
    const bool has_system_cpu = ovpc_read_system_cpu(&total, &idle).status == OVPC_API_SUCCESS;
    ovpc_buf_literal(b, ",\"process_io\":");
    ovpc_buf_json_bool(b, has_io);
    ovpc_buf_literal(b, ",\"process_tree\":");
    ovpc_buf_json_bool(b, has_tree);
    ovpc_buf_literal(b, ",\"process_io_source\":");
    if (has_io) ovpc_buf_json_str(b, "get_process_io_counters");
    else ovpc_buf_literal(b, "null");
    ovpc_buf_literal(b, ",\"process_io_storage_bytes\":false,\"process_io_transfer_bytes\":");
    ovpc_buf_json_bool(b, has_io);
    ovpc_buf_literal(b, ",\"system_cpu\":");
    ovpc_buf_json_bool(b, has_system_cpu);
    ovpc_buf_literal(b, ",\"process_cpu_allowance_source\":");
    if (ovpc_effective_cores() > 0.0) ovpc_buf_json_str(b, "process_affinity_mask");
    else ovpc_buf_literal(b, "null");
    ovpc_buf_literal(b, ",\"job_object_limits\":false");
}
