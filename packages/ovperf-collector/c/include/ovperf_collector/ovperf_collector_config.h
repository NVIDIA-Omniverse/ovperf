/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 *
 * Helpers for building ovpc_config_t entries passed to ovpc_initialize().
 *
 * The same shape ovstage_config.h has, for the same reason: a caller already
 * configuring ovrtx or ovstage should not have to learn a second idiom.
 */

#ifndef OVPC_CONFIG_H
#define OVPC_CONFIG_H

#include "ovperf_collector.h"

#ifdef __cplusplus
extern "C" {
#endif

static inline ovpc_config_entry_t ovpc_config_entry_bool(ovpc_config_bool_t key, bool value)
{
    ovpc_config_entry_t e;
    e.key_type = OVPC_CONFIG_KEY_TYPE_BOOL;
    e.key.bool_key = key;
    e.value.bool_value = value;
    return e;
}

static inline ovpc_config_entry_t ovpc_config_entry_int64(ovpc_config_int64_t key, int64_t value)
{
    ovpc_config_entry_t e;
    e.key_type = OVPC_CONFIG_KEY_TYPE_INT64;
    e.key.int64_key = key;
    e.value.int_value = value;
    return e;
}

static inline ovpc_config_entry_t ovpc_config_entry_uint64(ovpc_config_uint64_t key, uint64_t value)
{
    ovpc_config_entry_t e;
    e.key_type = OVPC_CONFIG_KEY_TYPE_UINT64;
    e.key.uint64_key = key;
    e.value.uint_value = value;
    return e;
}

static inline ovpc_config_entry_t ovpc_config_entry_double(ovpc_config_double_t key, double value)
{
    ovpc_config_entry_t e;
    e.key_type = OVPC_CONFIG_KEY_TYPE_DOUBLE;
    e.key.double_key = key;
    e.value.double_value = value;
    return e;
}

/* `value.ptr` must stay valid until the ovpc_initialize() call returns; the
 * collector copies what it retains. Same contract as ovstage. */
static inline ovpc_config_entry_t ovpc_config_entry_string(ovpc_config_string_t key,
                                                           ovpc_string_t value)
{
    ovpc_config_entry_t e;
    e.key_type = OVPC_CONFIG_KEY_TYPE_STRING;
    e.key.string_key = key;
    e.value.string_value = value;
    return e;
}

/** The rule and its selector must stay valid until ovpc_initialize returns. */
static inline ovpc_config_entry_t ovpc_config_entry_metric_rule(const ovpc_metric_rule_t* rule)
{
    ovpc_config_entry_t e;
    e.key_type = OVPC_CONFIG_KEY_TYPE_BLOB;
    e.key.blob_key = OVPC_CONFIG_METRIC_RULE;
    e.value.blob_value.data = rule;
    e.value.blob_value.size = sizeof *rule;
    return e;
}

static inline ovpc_config_entry_t ovpc_config_entry_gpu_device(ovpc_string_t device)
{
    return ovpc_config_entry_string(OVPC_CONFIG_GPU_DEVICE, device);
}

/* Named shorthands for the keys a caller reaches for most. */
static inline ovpc_config_entry_t ovpc_config_entry_component(ovpc_string_t name)
{
    return ovpc_config_entry_string(OVPC_CONFIG_COMPONENT, name);
}
static inline ovpc_config_entry_t ovpc_config_entry_target_pid(int64_t pid)
{
    return ovpc_config_entry_int64(OVPC_CONFIG_TARGET_PID, pid);
}
static inline ovpc_config_entry_t ovpc_config_entry_sample_hz(double hz)
{
    return ovpc_config_entry_double(OVPC_CONFIG_SAMPLE_HZ, hz);
}
static inline ovpc_config_entry_t ovpc_config_entry_max_samples(uint64_t samples)
{
    return ovpc_config_entry_uint64(OVPC_CONFIG_MAX_SAMPLES, samples);
}
static inline ovpc_config_entry_t ovpc_config_entry_gpu_telemetry_hz(double hz)
{
    return ovpc_config_entry_double(OVPC_CONFIG_GPU_TELEMETRY_HZ, hz);
}
static inline ovpc_config_entry_t ovpc_config_entry_metric(ovpc_string_t selector, bool enabled)
{
    return ovpc_config_entry_string(enabled ? OVPC_CONFIG_METRIC_ENABLE : OVPC_CONFIG_METRIC_DISABLE,
                                    selector);
}

#ifdef __cplusplus
}
#endif

#endif /* OVPC_CONFIG_H */
