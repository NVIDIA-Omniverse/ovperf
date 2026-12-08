/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 *
 * NVTX bridge.
 *
 * NVTX3 is vendored (see third_party/), so the instrumentation path is always
 * compiled in and a consumer needs neither the CUDA toolkit nor Nsight
 * Systems to build ovperf_collector. NVTX itself is self-disabling: with no injection
 * library loaded every entry point resolves to a no-op stub.
 *
 * A second gate sits in front of that one. Reaching NVTX's own stub still
 * costs an atomic load, a branch and an indirect call through the export
 * table; the flag here collapses that to one relaxed load and a predicted
 * branch when no profiler is attached, which is the case in production.
 *
 * Measured, Python bindings on an RTX PRO 6000: push+pop 305 ns unprofiled
 * against 1149 ns under nsys, and a dynamic f-string message 2854 ns. That
 * ratio is why a message is passed as a pointer here and never formatted
 * unless a profiler is listening.
 */

#include "ovpc_internal.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#include "nvtx3/nvToolsExt.h"
#include "nvtx3/nvToolsExtCounters.h"

#define OVPC_MAX_DOMAINS 32

#ifdef _WIN32
void ovpc_nvtx_thread_name(uint32_t thread_id, const wchar_t* name)
{
    nvtxNameOsThreadW(thread_id, name);
}
#else
void ovpc_nvtx_thread_name(uint32_t thread_id, const char* name)
{
    nvtxNameOsThreadA(thread_id, name);
}
#endif

static atomic_bool g_enabled = false;
static _Atomic(nvtxDomainHandle_t) g_domain[OVPC_MAX_DOMAINS];
static char g_domain_name[OVPC_MAX_DOMAINS][64];
static int g_domain_count = 0;
static pthread_mutex_t g_domain_lock = PTHREAD_MUTEX_INITIALIZER;

/* Keep backend domains alive while lock-free emissions may still use them.
 * Only this name cache persists; public slots are reset for every initialization.
 * Cache operations and name/slot registration are protected by g_domain_lock. */
typedef struct domain_cache
{
    struct domain_cache* next;
    nvtxDomainHandle_t handle;
    char name[64];
} domain_cache;
static domain_cache* g_domain_cache;

static nvtxDomainHandle_t cached_domain(const char* name)
{
    for (domain_cache* entry = g_domain_cache; entry; entry = entry->next)
    {
        if (strcmp(entry->name, name)) continue;
        if (!entry->handle) entry->handle = nvtxDomainCreateA(name);
        return entry->handle;
    }
    domain_cache* entry = malloc(sizeof *entry);
    if (!entry) return NULL;
    snprintf(entry->name, sizeof entry->name, "%s", name);
    entry->handle = nvtxDomainCreateA(entry->name);
    if (!entry->handle)
    {
        free(entry);
        return NULL;
    }
    entry->next = g_domain_cache;
    g_domain_cache = entry;
    return entry->handle;
}

#ifndef _WIN32
void ovpc_nvtx_fork_prepare(void)
{
    pthread_mutex_lock(&g_domain_lock);
}

void ovpc_nvtx_fork_release(void)
{
    pthread_mutex_unlock(&g_domain_lock);
}

void ovpc_nvtx_fork_child(void)
{
    /* Keep inherited dispatch; recreate cached handles on child initialization. */
    for (domain_cache* entry = g_domain_cache; entry; entry = entry->next)
        entry->handle = NULL;
    pthread_mutex_unlock(&g_domain_lock);
}
#endif

static bool profiler_attached(void)
{
    /* nsys exports this into the whole target process tree. */
    const char* v = getenv("NSYS_PROFILING_SESSION_ID");
    return v && *v;
}

void ovpc_nvtx_startup(const char* component, int force)
{
    pthread_mutex_lock(&g_domain_lock);
    for (int i = 0; i < OVPC_MAX_DOMAINS; ++i)
        atomic_store_explicit(&g_domain[i], NULL, memory_order_relaxed);
    snprintf(g_domain_name[0], sizeof g_domain_name[0], "%s",
             (component && *component) ? component : "ovperf_collector");
    g_domain_count = 1;
    const bool on = (force < 0) ? profiler_attached() : (force != 0);
    if (on)
    {
        /* Creating the domain is what first pulls NVTX in, so do it only when
         * something is listening. */
        atomic_store_explicit(&g_domain[0], cached_domain(g_domain_name[0]), memory_order_release);
    }
    atomic_store_explicit(&g_enabled, on, memory_order_release);
    pthread_mutex_unlock(&g_domain_lock);
}

void ovpc_nvtx_teardown(void)
{
    pthread_mutex_lock(&g_domain_lock);
    atomic_store_explicit(&g_enabled, false, memory_order_release);
    /* Do not destroy backend handles or clear slots that an admitted call may
     * still read. The next startup resets the public slot map. */
    g_domain_count = 0;
    pthread_mutex_unlock(&g_domain_lock);
}

int ovpc_nvtx_enabled(void)
{
    return atomic_load_explicit(&g_enabled, memory_order_acquire) ? 1 : 0;
}

uint32_t ovpc_nvtx_domain(const char* name)
{
    if (!name || !*name)
    {
        return 0;
    }
    pthread_mutex_lock(&g_domain_lock);
    for (int i = 0; i < g_domain_count; ++i)
    {
        if (strcmp(g_domain_name[i], name) == 0)
        {
            pthread_mutex_unlock(&g_domain_lock);
            return (uint32_t)i;
        }
    }
    if (g_domain_count >= OVPC_MAX_DOMAINS)
    {
        pthread_mutex_unlock(&g_domain_lock);
        return 0;
    }
    const int i = g_domain_count++;
    snprintf(g_domain_name[i], sizeof g_domain_name[i], "%s", name);
    if (atomic_load_explicit(&g_enabled, memory_order_acquire))
    {
        atomic_store_explicit(&g_domain[i], cached_domain(g_domain_name[i]), memory_order_release);
    }
    pthread_mutex_unlock(&g_domain_lock);
    return (uint32_t)i;
}

static nvtxDomainHandle_t domain_of(uint32_t d)
{
    return (d < (uint32_t)OVPC_MAX_DOMAINS)
        ? atomic_load_explicit(&g_domain[d], memory_order_acquire) : NULL;
}

/* Names cover what a call site actually reaches for; anything else is passed
 * as packed 0xAARRGGBB. Mid-tone values, because Nsight draws range text on
 * top of the fill and a light one loses the label. */
static const struct
{
    const char* name;
    uint32_t argb;
} g_colors[] = {
    {"red", 0xFFE53935u},     {"green", 0xFF43A047u},  {"blue", 0xFF1E88E5u},
    {"yellow", 0xFFFDD835u},  {"orange", 0xFFFB8C00u}, {"purple", 0xFF8E24AAu},
    {"cyan", 0xFF00ACC1u},    {"magenta", 0xFFD81B60u}, {"teal", 0xFF00897Bu},
    {"gray", 0xFF757575u},    {"grey", 0xFF757575u},   {"black", 0xFF000000u},
    {"white", 0xFFFFFFFFu},
};

uint32_t ovpc_color(const char* name)
{
    if (!name || !*name)
    {
        return 0;
    }
    for (size_t i = 0; i < sizeof g_colors / sizeof g_colors[0]; ++i)
    {
        if (strcmp(g_colors[i].name, name) == 0)
        {
            return g_colors[i].argb;
        }
    }
    return 0;
}

static void fill(nvtxEventAttributes_t* a, const char* message, ovpc_payload p, uint32_t color)
{
    memset(a, 0, sizeof *a);
    a->version = NVTX_VERSION;
    a->size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    a->messageType = NVTX_MESSAGE_TYPE_ASCII;
    a->message.ascii = message ? message : "";
    if (color)
    {
        a->colorType = NVTX_COLOR_ARGB;
        a->color = color;
    }
    switch (p.type)
    {
    case OVPC_PAYLOAD_I64:
        a->payloadType = NVTX_PAYLOAD_TYPE_INT64;
        a->payload.llValue = p.value.i64;
        break;
    case OVPC_PAYLOAD_U64:
        a->payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
        a->payload.ullValue = p.value.u64;
        break;
    case OVPC_PAYLOAD_F64:
        a->payloadType = NVTX_PAYLOAD_TYPE_DOUBLE;
        a->payload.dValue = p.value.f64;
        break;
    case OVPC_PAYLOAD_NONE:
    default:
        a->payloadType = NVTX_PAYLOAD_UNKNOWN;
        break;
    }
}

ovpc_payload ovpc_payload_none(void)
{
    ovpc_payload p;
    memset(&p, 0, sizeof p);
    p.type = OVPC_PAYLOAD_NONE;
    return p;
}

ovpc_payload ovpc_payload_i64(int64_t v)
{
    ovpc_payload p;
    memset(&p, 0, sizeof p);
    p.type = OVPC_PAYLOAD_I64;
    p.value.i64 = v;
    return p;
}

ovpc_payload ovpc_payload_u64(uint64_t v)
{
    ovpc_payload p;
    memset(&p, 0, sizeof p);
    p.type = OVPC_PAYLOAD_U64;
    p.value.u64 = v;
    return p;
}

ovpc_payload ovpc_payload_f64(double v)
{
    ovpc_payload p;
    memset(&p, 0, sizeof p);
    p.type = OVPC_PAYLOAD_F64;
    p.value.f64 = v;
    return p;
}

void ovpc_nvtx_mark(uint32_t domain, const char* message, ovpc_payload payload,
                   uint32_t color)
{
    if (!atomic_load_explicit(&g_enabled, memory_order_acquire))
    {
        return;
    }
    nvtxDomainHandle_t d = domain_of(domain);
    nvtxEventAttributes_t a;
    fill(&a, message, payload, color);
    nvtxDomainMarkEx(d, &a);
}

void ovpc_nvtx_range_push(uint32_t domain, const char* message, ovpc_payload payload,
                         uint32_t color)
{
    if (!atomic_load_explicit(&g_enabled, memory_order_acquire))
    {
        return;
    }
    nvtxDomainHandle_t d = domain_of(domain);
    nvtxEventAttributes_t a;
    fill(&a, message, payload, color);
    nvtxDomainRangePushEx(d, &a);
}

void ovpc_nvtx_range_pop(uint32_t domain)
{
    if (!atomic_load_explicit(&g_enabled, memory_order_acquire))
    {
        return;
    }
    nvtxDomainRangePop(domain_of(domain));
}

void ovpc_nvtx_session_push(const char* name, uint64_t id)
{
    if (!atomic_load_explicit(&g_enabled, memory_order_acquire))
    {
        return;
    }
    nvtxDomainHandle_t d = domain_of(0);
    nvtxEventAttributes_t a;
    fill(&a, name, ovpc_payload_u64(id), 0);
    a.messageType = NVTX_MESSAGE_TYPE_REGISTERED;
    a.message.registered = nvtxDomainRegisterStringA(d, name);
    nvtxDomainRangePushEx(d, &a);
}

uint64_t ovpc_nvtx_range_start(uint32_t domain, const char* message, ovpc_payload payload,
                              uint32_t color)
{
    if (!atomic_load_explicit(&g_enabled, memory_order_acquire))
    {
        return 0;
    }
    nvtxDomainHandle_t d = domain_of(domain);
    nvtxEventAttributes_t a;
    fill(&a, message, payload, color);
    return (uint64_t)nvtxDomainRangeStartEx(d, &a);
}

void ovpc_nvtx_range_end(uint32_t domain, uint64_t range)
{
    if (!range || !atomic_load_explicit(&g_enabled, memory_order_acquire))
    {
        return;
    }
    nvtxDomainRangeEnd(domain_of(domain), (nvtxRangeId_t)range);
}

/* -------------------------------------------------------------- counters --
 *
 * A counter is a value sampled at a timestamp. Nsight draws it as its own
 * plotted track under the domain, so a value recorded mid-run is readable at
 * the instant it changed, against the ranges around it.
 *
 * This is not a marker with the number in its label. A marker is a point event
 * whose text the UI shows on hover; a counter is a series the UI plots, can
 * scale, and can correlate with GPU activity on the same time axis.
 *
 * Registration is per (domain, name) and is done once. The sample path takes
 * an already-resolved id, so it never touches a string.
 */

uint64_t ovpc_nvtx_counter(uint32_t domain, const char* name, const char* unit)
{
    if (!ovpc_nvtx_enabled() || !name)
    {
        return 0;
    }
    nvtxDomainHandle_t d = domain_of(domain);
    if (!d)
    {
        return 0;
    }

    nvtxCounterAttr_t attr;
    memset(&attr, 0, sizeof attr);
    attr.structSize = sizeof attr;
    /* Every series this library holds is a double, so one schema covers all of
     * them and no per-counter schema registration is needed. */
    attr.schemaId = NVTX_PAYLOAD_ENTRY_TYPE_DOUBLE;
    attr.name = name;
    attr.description = (unit && *unit) ? unit : NULL;
    attr.scopeId = NVTX_SCOPE_NONE;
    /* NONE asks the tool to allocate the id: a static id has to be unique
     * across the whole domain, which a library cannot promise for names its
     * callers choose. */
    attr.counterId = NVTX_COUNTER_ID_NONE;

    const uint64_t id = nvtxCounterRegister(d, &attr);
    return id;
}

void ovpc_nvtx_counter_sample(uint32_t domain, uint64_t counter, double value)
{
    if (!ovpc_nvtx_enabled() || !counter)
    {
        return;
    }
    nvtxDomainHandle_t d = domain_of(domain);
    if (d)
    {
        nvtxCounterSampleFloat64(d, counter, value);
    }
}
