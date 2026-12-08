/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include <ovperf_collector/ovperf_collector_config.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)

static int initialize(void)
{
    const ovpc_config_entry_t entries[] = {
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, false),
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPM, false),
        ovpc_config_entry_metric((ovpc_string_t){"*", 1}, false)
    };
    const ovpc_config_t config = {entries, sizeof entries / sizeof entries[0]};
    CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
    CHECK(ovpc_start_collection().status == OVPC_API_SUCCESS);
    return 0;
}

static char* stop_and_export(void)
{
    if (ovpc_stop_collection().status != OVPC_API_SUCCESS) return NULL;
    /* Summary data is stable after stop; the full run re-probes hardware. */
    const size_t size = ovpc_summary_json(NULL, 0, 0);
    char* json = size ? (char*)malloc(size + 1) : NULL;
    if (json)
    {
        const size_t written = ovpc_summary_json(json, size + 1, 0);
        if (!written || written > size) { free(json); return NULL; }
    }
    return json;
}

static int samples(const char* json, const char* label)
{
    char key[256];
    const int length = snprintf(key, sizeof key, "\"rate.%s.interval_ms\":{\"n\":", label);
    if (length < 0 || (size_t)length >= sizeof key) return -1;
    const char* found = strstr(json, key);
    return found ? atoi(found + length) : 0;
}

static int label_boundaries(void)
{
    /* With the rate prefix/suffix, 142 bytes fill the 159-byte metric name. */
    char short_name[48], long_name[49], maximum[143], rejected[144];
    memset(short_name, 's', sizeof short_name - 1); short_name[sizeof short_name - 1] = '\0';
    memset(long_name, 'l', sizeof long_name - 1); long_name[sizeof long_name - 1] = '\0';
    memset(maximum, 'm', sizeof maximum - 1); maximum[sizeof maximum - 1] = '\0';
    memset(rejected, 'r', sizeof rejected - 1); rejected[sizeof rejected - 1] = '\0';
    const char* names[] = {short_name, long_name, maximum, rejected};
    CHECK(initialize() == 0);
    for (size_t i = 0; i < sizeof names / sizeof names[0]; ++i)
    {
        ovpc_frame_tick(0, names[i], 0);
        ovpc_frame_tick_n(0, names[i], 0, 3);
    }
    char* json = stop_and_export();
    CHECK(json);
    CHECK(samples(json, short_name) == 3);
    CHECK(samples(json, long_name) == 3);
    CHECK(samples(json, maximum) == 3);
    CHECK(samples(json, rejected) == 0);
    free(json);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int distinct_labels(void)
{
    char first[49], second[49], prefix[48];
    memset(first, 'p', sizeof first - 1); first[sizeof first - 1] = '\0';
    memcpy(second, first, sizeof second);
    memcpy(prefix, first, sizeof prefix - 1); prefix[sizeof prefix - 1] = '\0';
    first[47] = 'a'; second[47] = 'b';
    CHECK(initialize() == 0);
    ovpc_frame_tick(0, first, 0);
    ovpc_frame_tick(0, second, 0);
    ovpc_frame_tick(0, prefix, 0);
    ovpc_frame_tick_n(0, first, 0, 2);
    ovpc_frame_tick_n(0, second, 0, 3);
    ovpc_frame_tick_n(0, prefix, 0, 4);
    char* json = stop_and_export();
    CHECK(json);
    CHECK(samples(json, first) == 2);
    CHECK(samples(json, second) == 3);
    CHECK(samples(json, prefix) == 4);
    free(json);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

static int reuse_slots(void)
{
    char label[49];
    memset(label, 'f', sizeof label - 1); label[sizeof label - 1] = '\0';
    CHECK(initialize() == 0);
    for (int i = 0; i < 40; ++i) ovpc_frame_tick(0, label, 0);
    /* Repeated ticks must leave the remaining 31 frame-name slots available. */
    for (int i = 0; i < 31; ++i)
    {
        char other[32];
        snprintf(other, sizeof other, "other.%d", i);
        ovpc_frame_tick(0, other, 0);
        ovpc_frame_tick(0, other, 0);
    }
    char* json = stop_and_export();
    CHECK(json);
    CHECK(samples(json, label) == 39);
    for (int i = 0; i < 31; ++i)
    {
        char other[32];
        snprintf(other, sizeof other, "other.%d", i);
        CHECK(samples(json, other) == 1);
    }
    free(json);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

typedef struct
{
    const char* name;
    size_t length;
    double delta;
    int calls;
    bool valid;
} capture;

static void on_counter(const ovpc_counter_event_t* event, void* data)
{
    capture* seen = (capture*)data;
    ++seen->calls;
    seen->valid = seen->valid && event->name.length == seen->length &&
                  event->name.ptr[event->name.length] == '\0' &&
                  memcmp(event->name.ptr, seen->name, seen->length) == 0 &&
                  event->delta == seen->delta;
}

static int full_callback_labels(void)
{
    char label[8194];
    memset(label, 'c', sizeof label - 1); label[sizeof label - 1] = '\0';
    capture seen = {label, sizeof label - 1, 2, 0, true};
    CHECK(initialize() == 0);
    CHECK(ovpc_set_counter_callback(on_counter, &seen).status == OVPC_API_SUCCESS);
    /* Callback labels are not limited by the rate-series name capacity. */
    ovpc_frame_tick_n(0, label, 0, 2);
    CHECK(seen.calls == 1 && seen.valid);
    seen.name = "frame"; seen.length = sizeof "frame" - 1; seen.delta = 1;
    ovpc_frame_tick_n(0, "", 0, 0);
    CHECK(seen.calls == 2 && seen.valid);
    seen.delta = 4096;
    ovpc_frame_tick_n(0, NULL, 0, 5000);
    CHECK(seen.calls == 3 && seen.valid);
    CHECK(ovpc_set_counter_callback(NULL, NULL).status == OVPC_API_SUCCESS);
    CHECK(ovpc_stop_collection().status == OVPC_API_SUCCESS);
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    return 0;
}

int main(int argc, char** argv)
{
    if (argc != 2) return 2;
    if (!strcmp(argv[1], "boundaries")) return label_boundaries();
    if (!strcmp(argv[1], "distinct")) return distinct_labels();
    if (!strcmp(argv[1], "slots")) return reuse_slots();
    if (!strcmp(argv[1], "callbacks")) return full_callback_labels();
    return 2;
}
