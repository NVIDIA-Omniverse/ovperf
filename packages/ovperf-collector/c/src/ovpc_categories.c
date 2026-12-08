/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include <ovperf_collector/ovperf_categories.h>
#include "ovpc_platform.h"
#include <stdatomic.h>
#include <string.h>

enum { CATEGORY_CAPACITY = 256, NAME_CAPACITY = 128, PATTERN_CAPACITY = 32,
       LIST_CAPACITY = 4096 };

_Static_assert(NAME_CAPACITY - 1 <= UINT8_MAX, "Pattern lengths must fit in uint8_t");

typedef struct category_patterns
{
    int all;
    size_t count;
    char names[PATTERN_CAPACITY][NAME_CAPACITY];
    uint8_t lengths[PATTERN_CAPACITY];
} category_patterns;

typedef struct category_filter
{
    category_patterns include;
    category_patterns exclude;
} category_filter;

static pthread_mutex_t g_category_lock = PTHREAD_MUTEX_INITIALIZER;
static char g_category_names[CATEGORY_CAPACITY][NAME_CAPACITY] = { "default" };
static size_t g_category_count = 1;
static atomic_uint g_category_modes[CATEGORY_CAPACITY] = { OVPC_INSTRUMENT_ALL };
static category_filter g_category_filters[3] = {
    { .include = { .all = 1 } },
    { .include = { .all = 1 } },
    { .include = { .all = 1 } }
};

#if !defined(_WIN32)
static pthread_once_t g_category_fork_once = PTHREAD_ONCE_INIT;
static int g_category_fork_status;

static void category_fork_prepare(void)
{
    pthread_mutex_lock(&g_category_lock);
}

static void category_fork_release(void)
{
    pthread_mutex_unlock(&g_category_lock);
}

static void category_fork_install(void)
{
    /* The core installs this before its own handlers, so reverse prepare
     * order takes lifecycle locks before the category lock. Standalone static
     * category users also install it lazily. Both processes keep the registry. */
    g_category_fork_status = pthread_atfork(category_fork_prepare,
                                           category_fork_release,
                                           category_fork_release);
}

int ovpc_categories_fork_init(void)
{
    if (pthread_once(&g_category_fork_once, category_fork_install) != 0) return -1;
    return g_category_fork_status;
}
#endif

static int category_lock(void)
{
#if !defined(_WIN32)
    if (ovpc_categories_fork_init() != 0) return -1;
#endif
    return pthread_mutex_lock(&g_category_lock);
}

static size_t bounded_length(const char* value, size_t limit)
{
    size_t length = 0;
    while (length < limit && value[length]) ++length;
    return length;
}

static int valid_name(const char* name, size_t length)
{
    if (!length || length >= NAME_CAPACITY || name[0] == '.' || name[length - 1] == '.')
        return 0;
    for (size_t i = 0; i < length; ++i)
    {
        const unsigned char c = (unsigned char)name[i];
        if (c == '.')
        {
            if (i && name[i - 1] == '.') return 0;
        }
        else if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                   (c >= '0' && c <= '9') || c == '_' || c == '-')) return 0;
    }
    return 1;
}

static int parse_patterns(const char* text, int null_means_all, category_patterns* out)
{
    memset(out, 0, sizeof *out);
    if (!text)
    {
        out->all = null_means_all;
        return 1;
    }
    size_t length = bounded_length(text, LIST_CAPACITY);
    if (length == LIST_CAPACITY) return 0;
    if (!length) return 1;
    size_t begin = 0;
    for (size_t end = 0; end <= length; ++end)
    {
        if (end != length && text[end] != ',') continue;
        size_t count = end - begin;
        if (out->count == PATTERN_CAPACITY) return 0;
        if (count == 1 && text[begin] == '*') out->all = 1;
        else if (!valid_name(text + begin, count)) return 0;
        memcpy(out->names[out->count], text + begin, count);
        out->lengths[out->count] = (uint8_t)count;
        out->names[out->count++][count] = '\0';
        begin = end + 1;
    }
    return 1;
}

static int matches(const category_patterns* patterns, const char* name)
{
    if (patterns->all) return 1;
    for (size_t i = 0; i < patterns->count; ++i)
    {
        size_t length = patterns->lengths[i];
        if (!strncmp(name, patterns->names[i], length) &&
            (name[length] == '\0' || name[length] == '.')) return 1;
    }
    return 0;
}

static uint32_t category_mask(const char* name)
{
    uint32_t mask = 0;
    for (unsigned i = 0; i < 3; ++i)
        if (matches(&g_category_filters[i].include, name) &&
            !matches(&g_category_filters[i].exclude, name)) mask |= 1u << i;
    return mask;
}

ovpc_category_t ovpc_category_register(const char* name)
{
    if (!name) return OVPC_ERR_INVALID;
    size_t length = bounded_length(name, NAME_CAPACITY);
    if (!valid_name(name, length)) return OVPC_ERR_INVALID;
    if (category_lock() != 0) return OVPC_ERR_IO;
    for (size_t i = 0; i < g_category_count; ++i)
    {
        if (!strcmp(name, g_category_names[i]))
        {
            pthread_mutex_unlock(&g_category_lock);
            return (ovpc_category_t)i;
        }
    }
    if (g_category_count == CATEGORY_CAPACITY)
    {
        pthread_mutex_unlock(&g_category_lock);
        return OVPC_ERR_FULL;
    }
    size_t slot = g_category_count++;
    memcpy(g_category_names[slot], name, length + 1);
    atomic_store_explicit(&g_category_modes[slot], category_mask(name), memory_order_release);
    pthread_mutex_unlock(&g_category_lock);
    return (ovpc_category_t)slot;
}

ovpc_result_t ovpc_category_set_filter(uint32_t modes, const char* include, const char* exclude)
{
    category_filter next;
    if (!modes || (modes & ~(uint32_t)OVPC_INSTRUMENT_ALL) ||
        !parse_patterns(include, 1, &next.include) ||
        !parse_patterns(exclude, 0, &next.exclude))
        return (ovpc_result_t){ OVPC_API_ERROR_INVALID_ARGUMENT };
    if (category_lock() != 0) return (ovpc_result_t){ OVPC_API_ERROR_IO };
    for (unsigned i = 0; i < 3; ++i)
        if (modes & (1u << i)) g_category_filters[i] = next;
    for (size_t i = 0; i < g_category_count; ++i)
        atomic_store_explicit(&g_category_modes[i], category_mask(g_category_names[i]),
                              memory_order_release);
    pthread_mutex_unlock(&g_category_lock);
    return (ovpc_result_t){ OVPC_API_SUCCESS };
}

uint32_t ovpc_category_enabled_modes(ovpc_category_t category)
{
    if (category < 0 || category >= CATEGORY_CAPACITY) return 0;
    return atomic_load_explicit(&g_category_modes[category], memory_order_acquire);
}
