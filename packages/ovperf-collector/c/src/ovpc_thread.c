/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "ovpc_internal.h"
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#elif defined(__APPLE__)
#include <pthread.h>
#include <sys/proc_info.h>
#else
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

/* The longest thread name the OS keeps, without its terminator. macOS: the
 * kernel's limit, because pthread_setname_np refuses a longer name. Linux: 15.
 * Windows keeps the whole name and does not use the prefix. */
#ifdef __APPLE__
#define OVPC_THREAD_NAME_BYTES (MAXTHREADNAMESIZE - 1)
#else
#define OVPC_THREAD_NAME_BYTES 15
#endif

/* Validate before changing either OS or profiler state. Track the longest
 * prefix the OS keeps without splitting a multibyte character. Reject overlong
 * encodings, surrogate code points, incomplete sequences, and values above
 * U+10FFFF. */
static int name_prefix(const char* name, size_t* prefix)
{
    if (!name || !*name)
        return 0;
    const unsigned char* p = (const unsigned char*)name;
    *prefix = 0;
    while (*p)
    {
        const unsigned char lead = *p++;
        uint32_t code;
        unsigned remaining;
        uint32_t minimum;
        if (lead < 0x80)
        {
            code = lead;
            remaining = 0;
            minimum = 0;
        }
        else if (lead >= 0xc2 && lead <= 0xdf)
        {
            code = lead & 0x1f;
            remaining = 1;
            minimum = 0x80;
        }
        else if (lead >= 0xe0 && lead <= 0xef)
        {
            code = lead & 0x0f;
            remaining = 2;
            minimum = 0x800;
        }
        else if (lead >= 0xf0 && lead <= 0xf4)
        {
            code = lead & 0x07;
            remaining = 3;
            minimum = 0x10000;
        }
        else
            return 0;
        for (unsigned i = 0; i < remaining; ++i)
        {
            if ((*p & 0xc0) != 0x80)
                return 0;
            code = (code << 6) | (*p++ & 0x3f);
        }
        if (code < minimum || code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff))
            return 0;
        const size_t bytes = (size_t)(p - (const unsigned char*)name);
        if (bytes <= OVPC_THREAD_NAME_BYTES)
            *prefix = bytes;
    }
    return 1;
}

ovpc_result_t ovpc_set_thread_name(const char* name)
{
    size_t prefix;
    if (!name_prefix(name, &prefix))
        return (ovpc_result_t){OVPC_API_ERROR_INVALID_ARGUMENT};
#ifdef _WIN32
    const int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, name, -1, NULL, 0);
    if (!count)
        return (ovpc_result_t){OVPC_API_ERROR_INVALID_ARGUMENT};
    wchar_t* wide = malloc((size_t)count * sizeof *wide);
    if (!wide)
        return (ovpc_result_t){OVPC_API_ERROR_OUT_OF_MEMORY};
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, name, -1, wide, count))
    {
        free(wide);
        return (ovpc_result_t){OVPC_API_ERROR_INVALID_ARGUMENT};
    }
    const HRESULT result = SetThreadDescription(GetCurrentThread(), wide);
    if (SUCCEEDED(result) && ovpc_nvtx_enabled())
        ovpc_nvtx_thread_name(GetCurrentThreadId(), wide);
    free(wide);
    if (FAILED(result))
        return (ovpc_result_t){OVPC_API_ERROR_IO};
#elif defined(__APPLE__)
    char truncated[OVPC_THREAD_NAME_BYTES + 1];
    memcpy(truncated, name, prefix);
    truncated[prefix] = '\0';
    if (pthread_setname_np(truncated) != 0)
        return (ovpc_result_t){OVPC_API_ERROR_IO};
    if (ovpc_nvtx_enabled())
    {
        /* NVTX names a macOS thread by its kernel thread ID, the value
         * SYS_thread_selfid returns, in 32 bits as the NVTX API takes it. */
        uint64_t thread_id = 0;
        pthread_threadid_np(NULL, &thread_id);
        ovpc_nvtx_thread_name((uint32_t)thread_id, name);
    }
#else
    char truncated[OVPC_THREAD_NAME_BYTES + 1];
    memcpy(truncated, name, prefix);
    truncated[prefix] = '\0';
    if (prctl(PR_SET_NAME, (unsigned long)truncated, 0UL, 0UL, 0UL) != 0)
        return (ovpc_result_t){OVPC_API_ERROR_IO};
    if (ovpc_nvtx_enabled())
        ovpc_nvtx_thread_name((uint32_t)syscall(SYS_gettid), name);
#endif
    return (ovpc_result_t){OVPC_API_SUCCESS};
}
