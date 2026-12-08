/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include "ovpc_internal.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

#define DESCRIPTOR(id, name, unit, kind, sources, enabled, hz) \
    {name, unit, OVPC_METRIC_##kind, OVPC_SOURCE_##sources, enabled, hz},
const ovpc_builtin_descriptor ovpc_builtin_metrics[OVPC_BUILTIN_COUNT] = {
    OVPC_BUILTIN_METRICS(DESCRIPTOR)
};
#undef DESCRIPTOR

void ovpc_metrics_defaults(ovpc_metric_selection* selection, bool per_core)
{
    memset(selection, 0, sizeof *selection);
    for (int i = 0; i < OVPC_BUILTIN_COUNT; ++i)
    {
        selection->enabled[i] = ovpc_builtin_metrics[i].default_enabled;
        selection->hz[i] = ovpc_builtin_metrics[i].default_hz;
    }
    selection->enabled[OVPC_M_FREQ_PER_CORE] = per_core;
}

/* Only '*' is special. Resolve rules once, never on a sampling path. */
static bool matches(const char* pattern, const char* name)
{
    const char* star = NULL;
    const char* retry = NULL;
    while (*name)
    {
        if (*pattern == '*') { star = pattern++; retry = name; }
        else if (*pattern == *name) { ++pattern; ++name; }
        else if (star) { pattern = star + 1; name = ++retry; }
        else return false;
    }
    while (*pattern == '*') ++pattern;
    return *pattern == '\0';
}

bool ovpc_metrics_apply(ovpc_metric_selection* selection, ovpc_string_t selector, bool enabled)
{
    const ovpc_metric_rule_t rule = {selector, OVPC_METRIC_RULE_ENABLED, enabled, 0};
    return ovpc_metrics_apply_rule(selection, &rule);
}

bool ovpc_metrics_apply_rule(ovpc_metric_selection* selection, const ovpc_metric_rule_t* rule)
{
    if (!rule || !rule->fields ||
        (rule->fields & ~(OVPC_METRIC_RULE_ENABLED | OVPC_METRIC_RULE_HZ))) return false;
    if ((rule->fields & OVPC_METRIC_RULE_HZ) &&
        (!isfinite(rule->hz) || rule->hz <= 0 || rule->hz > OVPC_MAX_SAMPLE_HZ)) return false;
    const ovpc_string_t selector = rule->selector;
    if (!selector.ptr || !selector.length || selector.length >= OVPC_NAME_MAX ||
        memchr(selector.ptr, '\0', selector.length)) return false;
    char pattern[OVPC_NAME_MAX];
    memcpy(pattern, selector.ptr, selector.length);
    pattern[selector.length] = '\0';
    bool found = false;
    for (int i = 0; i < OVPC_BUILTIN_COUNT; ++i)
    {
        if (matches(pattern, ovpc_builtin_metrics[i].name))
        {
            if (rule->fields & OVPC_METRIC_RULE_ENABLED) selection->enabled[i] = rule->enabled;
            if (rule->fields & OVPC_METRIC_RULE_HZ) selection->hz[i] = rule->hz;
            found = true;
        }
    }
    return found;
}

/* Legacy knobs seed defaults before explicit metric rules. -1 denotes an
 * omitted telemetry knob, so its new opt-in fields retain their 1 Hz default. */
void ovpc_metrics_legacy_rates(ovpc_metric_selection* selection, double sample_hz, double gpu_hz)
{
    if (!(sample_hz > 0.0)) sample_hz = 10.0;
    for (int i = 0; i < OVPC_BUILTIN_COUNT; ++i)
    {
        const ovpc_builtin_descriptor* metric = &ovpc_builtin_metrics[i];
        double hz = metric->default_hz == 10.0 ? sample_hz : fmin(metric->default_hz, sample_hz);
        if (metric->sources == OVPC_SOURCE_GPU_TELEMETRY && gpu_hz >= 0.0)
        {
            if (gpu_hz == 0.0) selection->enabled[i] = false;
            else hz = fmin(gpu_hz, sample_hz);
        }
        selection->hz[i] = hz;
    }
}

void ovpc_schedule_init(ovpc_metric_schedule* schedule, const ovpc_metric_selection* selection, double epoch)
{
    for (int i = 0; i < OVPC_BUILTIN_COUNT; ++i)
    {
        schedule->next[i] = selection->enabled[i] ? epoch : INFINITY;
        schedule->period[i] = selection->enabled[i] ? 1.0 / selection->hz[i] : INFINITY;
    }
}

unsigned int ovpc_schedule_due(const ovpc_metric_schedule* schedule, double now, ovpc_metric_selection* due)
{
    unsigned int sources = 0;
    for (int i = 0; i < OVPC_BUILTIN_COUNT; ++i)
    {
        due->enabled[i] = isfinite(schedule->next[i]) && now >= schedule->next[i];
        if (due->enabled[i]) sources |= ovpc_builtin_metrics[i].sources;
    }
    return sources;
}

double ovpc_schedule_advance(ovpc_metric_schedule* schedule, double completed, const ovpc_metric_selection* attempted)
{
    double next = INFINITY;
    for (int i = 0; i < OVPC_BUILTIN_COUNT; ++i)
    {
        double* deadline = &schedule->next[i];
        if (attempted->enabled[i] && isfinite(*deadline) && *deadline <= completed)
        {
            const double period = schedule->period[i];
            /* Skip elapsed periods only for attempted metrics. A different
             * metric becoming due during this read still needs one sample. */
            *deadline = isfinite(period)
                ? *deadline + (floor((completed - *deadline) / period) + 1.0) * period
                : INFINITY;
        }
        if (*deadline < next) next = *deadline;
    }
    return next;
}

unsigned int ovpc_metrics_sources(const ovpc_metric_selection* selection)
{
    unsigned int sources = 0;
    for (int i = 0; i < OVPC_BUILTIN_COUNT; ++i)
        if (selection->enabled[i]) sources |= ovpc_builtin_metrics[i].sources;
    return sources;
}

void ovpc_metric_name(ovpc_builtin_id id, const char* device, unsigned int instance,
                      char* out, size_t cap)
{
    if (id == OVPC_M_FREQ_PER_CORE)
        snprintf(out, cap, "cpu.frequency_mhz.core%u", instance);
    else if (id == OVPC_M_GPU_PROCESS_MEMORY)
        snprintf(out, cap, "gpu.%s.process.pid%u.memory_bytes", device, instance);
    else if (id == OVPC_M_GPU_MIG_MEMORY_USED)
        snprintf(out, cap, "gpu.%s.mig%u.memory.used_bytes", device, instance);
    else if (strncmp(ovpc_builtin_metrics[id].name, "gpu.", 4) == 0)
        snprintf(out, cap, "gpu.%s.%s", device, ovpc_builtin_metrics[id].name + 4);
    else snprintf(out, cap, "%s", ovpc_builtin_metrics[id].name);
}

void ovpc_metrics_json(ovpc_buf* out, const ovpc_metric_selection* selection)
{
    ovpc_buf_putc(out, '[');
    bool comma = false;
    for (int i = 0; i < OVPC_BUILTIN_COUNT; ++i)
    {
        if (!selection->enabled[i]) continue;
        if (comma) ovpc_buf_putc(out, ',');
        comma = true;
        ovpc_buf_json_str(out, ovpc_builtin_metrics[i].name);
    }
    ovpc_buf_putc(out, ']');
}

void ovpc_metric_config_json(ovpc_buf* out, const ovpc_metric_selection* selection)
{
    ovpc_buf_putc(out, '[');
    for (int i = 0; i < OVPC_BUILTIN_COUNT; ++i)
    {
        if (i) ovpc_buf_putc(out, ',');
        ovpc_buf_literal(out, "{\"name\":");
        ovpc_buf_json_str(out, ovpc_builtin_metrics[i].name);
        ovpc_buf_literal(out, ",\"enabled\":");
        ovpc_buf_json_bool(out, selection->enabled[i]);
        ovpc_buf_literal(out, ",\"hz\":");
        ovpc_buf_json_num(out, selection->hz[i]);
        ovpc_buf_putc(out, '}');
    }
    ovpc_buf_putc(out, ']');
}

size_t ovpc_metric_catalog_json(char* out, size_t cap)
{
    ovpc_buf b = {0};
    ovpc_buf_putc(&b, '[');
    for (int i = 0; i < OVPC_BUILTIN_COUNT; ++i)
    {
        const ovpc_builtin_descriptor* metric = &ovpc_builtin_metrics[i];
        if (i) ovpc_buf_putc(&b, ',');
        ovpc_buf_literal(&b, "{\"name\":");
        ovpc_buf_json_str(&b, metric->name);
        ovpc_buf_literal(&b, ",\"series\":");
        char name[OVPC_NAME_MAX];
        ovpc_metric_name((ovpc_builtin_id)i, "<device>", 0, name, sizeof name);
        if (i == OVPC_M_FREQ_PER_CORE) snprintf(name, sizeof name, "cpu.frequency_mhz.core<N>");
        if (i == OVPC_M_GPU_PROCESS_MEMORY) snprintf(name, sizeof name, "gpu.<device>.process.pid<PID>.memory_bytes");
        /* One series per MIG instance, present only on a MIG-enabled GPU. */
        if (i == OVPC_M_GPU_MIG_MEMORY_USED) snprintf(name, sizeof name, "gpu.<device>.mig<N>.memory.used_bytes");
        ovpc_buf_json_str(&b, name);
        ovpc_buf_literal(&b, ",\"unit\":");
        ovpc_buf_json_str(&b, metric->unit);
        ovpc_buf_literal(&b, ",\"kind\":");
        ovpc_buf_json_str(&b, ovpc_metric_kind_name(metric->kind));
        ovpc_buf_literal(&b, ",\"default_enabled\":");
        ovpc_buf_json_bool(&b, metric->default_enabled);
        ovpc_buf_literal(&b, ",\"default_hz\":");
        ovpc_buf_json_num(&b, metric->default_hz);
        ovpc_buf_putc(&b, '}');
    }
    ovpc_buf_putc(&b, ']');
    const size_t size = ovpc_buf_emit(&b, out, cap);
    ovpc_buf_free(&b);
    return size;
}
