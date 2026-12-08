/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 *
 * Slot table and column storage.
 *
 * A metric is an integer slot, not a string. Names are hashed once at
 * registration; recording is a bounds check and two array appends. One mutex
 * covers the whole record path: uncontended it costs ~20 ns, which is under
 * the noise floor of anything this library is asked to measure, and it buys
 * correctness for the case that actually happens -- the sampler thread and an
 * application thread writing different slots at the same instant.
 */

#include "ovpc_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define INDEX_MASK (OVPC_MAX_SLOTS * 2 - 1)

static uint64_t hash_name(const char* s)
{
    /* FNV-1a. */
    uint64_t h = 1469598103934665603ULL;
    for (const unsigned char* p = (const unsigned char*)s; *p; ++p)
    {
        h ^= *p;
        h *= 1099511628211ULL;
    }
    return h;
}

void ovpc_registry_init(ovpc_registry* r, uint32_t generation)
{
    r->generation = generation & OVPC_GEN_MASK;
    memset(r->slots, 0, sizeof r->slots);
    for (size_t i = 0; i < sizeof r->index / sizeof r->index[0]; ++i)
    {
        r->index[i] = -1;
    }
    r->count = 0;
    r->max_samples = 0; /* the caller sets this from the config */
    pthread_mutex_init(&r->lock, NULL);
}

void ovpc_registry_free(ovpc_registry* r)
{
    for (int32_t i = 0; i < r->count; ++i)
    {
        if (r->slots[i])
        {
            free(r->slots[i]->t);
            free(r->slots[i]->v);
#ifdef __APPLE__
            free(r->slots[i]->d);
#endif
            free(r->slots[i]);
            r->slots[i] = NULL;
        }
    }
    r->count = 0;
    pthread_mutex_destroy(&r->lock);
}

static int32_t lookup_locked(const ovpc_registry* r, const char* name, uint64_t h)
{
    size_t i = (size_t)(h & INDEX_MASK);
    for (;;)
    {
        const int32_t slot = r->index[i];
        if (slot < 0)
        {
            return -1;
        }
        if (strcmp(r->slots[slot]->name, name) == 0)
        {
            return slot;
        }
        i = (i + 1) & INDEX_MASK;
    }
}

const char* ovpc_metric_kind_name(ovpc_metric_kind_t kind)
{
    switch (kind)
    {
    case OVPC_METRIC_COUNTER:
        return "counter";
    case OVPC_METRIC_DURATION:
        return "duration";
    case OVPC_METRIC_GAUGE:
    case OVPC_METRIC_KIND_COUNT:
    default:
        return "gauge";
    }
}

int32_t ovpc_registry_slot(ovpc_registry* r, const char* name, const char* unit)
{
    return ovpc_registry_slot_kind(r, name, unit, OVPC_METRIC_GAUGE);
}

int32_t ovpc_registry_slot_kind(ovpc_registry* r, const char* name, const char* unit,
                                ovpc_metric_kind_t kind)
{
    if (!name || !*name)
    {
        return OVPC_ERR_INVALID;
    }
    if ((unsigned)kind >= (unsigned)OVPC_METRIC_KIND_COUNT)
    {
        return OVPC_ERR_INVALID;
    }
    /* The stored name is the identity of the series everywhere downstream, so
     * a name that does not fit cannot be truncated to fit: two distinct names
     * would become two slots sharing one stored name, and an export would
     * carry the same key twice. Refusing is the only answer that keeps the
     * name a key. */
    const size_t name_len = ovpc_bounded_strlen(name, OVPC_NAME_MAX);
    if (name_len >= OVPC_NAME_MAX)
    {
        return OVPC_ERR_INVALID;
    }
    const uint64_t h = hash_name(name);

    pthread_mutex_lock(&r->lock);
    int32_t slot = lookup_locked(r, name, h);
    if (slot >= 0)
    {
        pthread_mutex_unlock(&r->lock);
        return (int32_t)((r->generation << OVPC_SLOT_BITS) | (uint32_t)slot);
    }
    if (r->count >= OVPC_MAX_SLOTS)
    {
        pthread_mutex_unlock(&r->lock);
        return OVPC_ERR_FULL;
    }
    ovpc_series* s = (ovpc_series*)calloc(1, sizeof *s);
    if (!s)
    {
        pthread_mutex_unlock(&r->lock);
        return OVPC_ERR_NOMEM;
    }
    memcpy(s->name, name, name_len + 1);
    snprintf(s->unit, sizeof s->unit, "%s", unit ? unit : "");
    s->min = INFINITY;
    s->max = -INFINITY;
    s->stride = 1;
    s->kind = (uint8_t)kind;

    slot = r->count++;
    r->slots[slot] = s;
    size_t i = (size_t)(h & INDEX_MASK);
    while (r->index[i] >= 0)
    {
        i = (i + 1) & INDEX_MASK;
    }
    r->index[i] = slot;
    pthread_mutex_unlock(&r->lock);
    return (int32_t)((r->generation << OVPC_SLOT_BITS) | (uint32_t)slot);
}

/* Returns the index a handle refers to, or -1 if it belongs to a previous
 * collection run. */
static int32_t resolve(const ovpc_registry* r, int32_t handle)
{
    if (handle < 0)
    {
        return -1;
    }
    if ((((uint32_t)handle >> OVPC_SLOT_BITS) & OVPC_GEN_MASK) != r->generation)
    {
        return -1;
    }
    const int32_t index = handle & OVPC_SLOT_MASK;
    return index < r->count ? index : -1;
}

/* Halve a series in place, keeping every second sample, and double its stride.
 * The first and last samples are preserved, so the retained series still spans
 * the whole run -- the resolution drops, the time range does not. This is what
 * lets a hundred-hour capture stay inside a fixed budget instead of being
 * truncated to its first N hours or having its oldest hours dropped. */
static void decimate(ovpc_series* s)
{
    size_t k = 0;
    for (size_t i = 0; i < s->n; i += 2)
    {
        s->t[k] = s->t[i];
        s->v[k] = s->v[i];
#ifdef __APPLE__
        if (s->interval) s->d[k] = s->d[i];
#endif
        ++k;
    }
    s->n = k;
    s->stride = s->stride ? s->stride * 2 : 2;
}

#ifdef __APPLE__
void ovpc_registry_record(ovpc_registry* r, int32_t handle, double value, double t)
{
    /* A reading at an instant is the mean of no interval. */
    ovpc_registry_record_mean(r, handle, value, t, 0.0);
}

void ovpc_registry_record_mean(ovpc_registry* r, int32_t handle, double value, double t, double seconds)
#else
void ovpc_registry_record(ovpc_registry* r, int32_t handle, double value, double t)
#endif
{
    /* A NaN or an infinity is not a sample. Accumulated, one of them turns the
     * running mean into NaN for the rest of the run and the exported statistic
     * into JSON null, which a consumer summing means then trips over. NVML's
     * GPM path has returned NaN with a success code for a metric in a sample
     * pair; whatever the source, it carries no information and is dropped
     * here, once, for every series. */
    if (!isfinite(value) || !isfinite(t))
    {
        return;
    }
    pthread_mutex_lock(&r->lock);
    const int32_t slot = resolve(r, handle);
    ovpc_series* s = (slot >= 0) ? r->slots[slot] : NULL;
    if (!s)
    {
        pthread_mutex_unlock(&r->lock);
        return;
    }

    /* Every sample is counted and accumulated into the statistics below; only
     * retention is thinned, so min, max and the time-weighted mean stay exact
     * whatever the stride. */
    ++s->seen;
    const bool keep = s->stride < 2 || (s->seen % s->stride) == 0;
    if (!keep)
    {
        goto accumulate;
    }

    if (s->n == s->cap && r->max_samples && s->cap >= r->max_samples)
    {
        decimate(s);
    }
    if (s->n == s->cap)
    {
        const size_t want = s->cap ? s->cap * 2 : 256;
        double* nt = (double*)realloc(s->t, want * sizeof *nt);
        if (nt)
        {
            /* Adopt it immediately. realloc may have moved the block, so the
             * old s->t is already dangling and must not be reachable, and the
             * new one must never be freed: it holds the samples so far. */
            s->t = nt;
        }
        double* nv = nt ? (double*)realloc(s->v, want * sizeof *nv) : NULL;
        if (!nv)
        {
            /* Drop this sample rather than abort the host process. Both
             * buffers stay live and cap is unchanged, so the two columns keep
             * the same length and the next append retries the growth. */
            goto accumulate;
        }
        s->v = nv;
#ifdef __APPLE__
        if (s->interval)
        {
            /* The third column grows with the other two, or the sample is
             * dropped as above. */
            double* nd = (double*)realloc(s->d, want * sizeof *nd);
            if (!nd) goto accumulate;
            s->d = nd;
        }
#endif
        s->cap = want;
    }
    s->t[s->n] = t;
    s->v[s->n] = value;
#ifdef __APPLE__
    if (s->interval) s->d[s->n] = seconds > 0.0 && isfinite(seconds) ? seconds : 0.0;
#endif
    s->n++;

accumulate:
    if (value < s->min)
    {
        s->min = value;
    }
    if (value > s->max)
    {
        s->max = value;
    }
#ifdef __APPLE__
    if (s->interval)
    {
        /* The first value of a recording starts the sums over. */
        if (s->seen == 1) s->mean_area = s->mean_span = 0.0;
        /* A mean weighs as much as the interval it is the mean of is long,
         * whatever the time since the previous value: a read that had no
         * value for this series lies between them. */
        if (seconds > 0.0 && isfinite(seconds))
        {
            s->mean_area += value * seconds;
            s->mean_span += seconds;
        }
    }
#endif
    if (s->has_last)
    {
        /* Time-weighted: sampler intervals jitter, and an unweighted mean
         * under-weights exactly the stalls worth finding. */
        const double dt = t - s->last_t;
        if (dt > 0.0)
        {
            s->area += (value + s->last_v) * 0.5 * dt;
            s->span += dt;
        }
    }
    s->last_v = value;
    s->last_t = t;
    s->has_last = true;
    /* The name array lives inside the series and the series outlives the run,
     * so this pointer stays valid after the unlock. */
    const char* name = s->name;
    pthread_mutex_unlock(&r->lock);

    /* Emitted outside the registry lock, so a slow subscriber does not block
     * every other writer. It does NOT protect the sampler: this runs on
     * whichever thread recorded the sample, and for the built-in series that
     * thread is the sampler. A callback that sleeps 300 ms at 5 Hz delays the
     * next tick by 300 ms, measurably. Until the emission is handed to its own
     * thread, "callbacks must not block" is a contract the caller has to keep,
     * and ovperf_collector.h says so. */
    ovpc_emit_gauge(name, value, t);
}

#ifdef __APPLE__
void ovpc_registry_interval(ovpc_registry* r, int32_t handle)
{
    pthread_mutex_lock(&r->lock);
    const int32_t slot = resolve(r, handle);
    ovpc_series* s = (slot >= 0) ? r->slots[slot] : NULL;
    if (s && !s->interval)
    {
        /* A series that already holds samples gets a length of zero for each:
         * the column is as long as the other two from here on. One it cannot
         * be allocated for stays a series of readings. */
        double* d = s->cap ? (double*)calloc(s->cap, sizeof *d) : NULL;
        if (d || !s->cap)
        {
            s->d = d;
            s->interval = true;
        }
    }
    pthread_mutex_unlock(&r->lock);
}

void ovpc_series_interval_area(const ovpc_series* s, double t0, double t1, double* area, double* span)
{
    *area = *span = 0.0;
    for (size_t i = 0; i < s->n; ++i)
    {
        if (s->t[i] < t0 || s->t[i] > t1) continue;
        double dt = s->d[i];
        if (s->t[i] - dt < t0) dt = s->t[i] - t0;
        if (dt > 0.0)
        {
            *area += s->v[i] * dt;
            *span += dt;
        }
    }
}

bool ovpc_series_interval_mean(const ovpc_series* s, double t0, double t1, double* mean)
{
    double area = 0.0;
    double span = 0.0;
    if (!s->interval) return false;
    if (t0 == -INFINITY && t1 == INFINITY)
    {
        /* The whole recording: the sums kept on every value, which stay
         * exact when the series is thinned and what is retained is a part
         * of the values. */
        area = s->mean_area;
        span = s->mean_span;
    }
    else
    {
        ovpc_series_interval_area(s, t0, t1, &area, &span);
    }
    if (!(span > 0.0)) return false;
    *mean = area / span;
    return true;
}
#endif

/* The series name for a handle, or NULL. The name array lives inside the
 * series, which outlives the run, so the pointer stays valid after the
 * unlock -- callers use it to label telemetry events without copying. */
const char* ovpc_registry_name(ovpc_registry* r, int32_t handle)
{
    const char* out = NULL;
    pthread_mutex_lock(&r->lock);
    const int32_t slot = resolve(r, handle);
    if (slot >= 0 && r->slots[slot])
    {
        out = r->slots[slot]->name;
    }
    pthread_mutex_unlock(&r->lock);
    return out;
}

const char* ovpc_registry_unit(ovpc_registry* r, int32_t handle)
{
    const char* out = NULL;
    pthread_mutex_lock(&r->lock);
    const int32_t slot = resolve(r, handle);
    if (slot >= 0 && r->slots[slot])
    {
        out = r->slots[slot]->unit;
    }
    pthread_mutex_unlock(&r->lock);
    return out;
}

double ovpc_registry_last(ovpc_registry* r, int32_t handle)
{
    double out = 0.0;
    pthread_mutex_lock(&r->lock);
    const int32_t slot = resolve(r, handle);
    if (slot >= 0 && r->slots[slot] && r->slots[slot]->has_last)
    {
        out = r->slots[slot]->last_v;
    }
    pthread_mutex_unlock(&r->lock);
    return out;
}
