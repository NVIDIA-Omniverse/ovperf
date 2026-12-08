/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include "../src/ovpc_internal.h"
#include <stdio.h>
#include <string.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; } } while (0)

static int bounded_inputs(void)
{
    const char bytes[] = {'a', 'b', 'c'};
    CHECK(ovpc_bounded_strlen(NULL, 0) == 0);
    CHECK(ovpc_bounded_strlen(NULL, sizeof bytes) == 0);
    CHECK(ovpc_bounded_strlen(bytes, 0) == 0);
    CHECK(ovpc_bounded_strlen(bytes, sizeof bytes) == sizeof bytes);
    CHECK(ovpc_bounded_strlen("a", 20) == 1);

    ovpc_registry registry;
    ovpc_registry_init(&registry, 0);
    char name[OVPC_NAME_MAX];
    memset(name, 'n', sizeof name);
    CHECK(ovpc_registry_slot(&registry, name, "count") == OVPC_ERR_INVALID);
    name[sizeof name - 1] = '\0';
    const int32_t slot = ovpc_registry_slot(&registry, name, "count");
    CHECK(slot >= 0);
    CHECK(strcmp(ovpc_registry_name(&registry, slot), name) == 0);
    ovpc_registry_free(&registry);

    static const char uuid[] = "GPU-11111111-2222-3333-4444-555555555555";
    CHECK(ovpc_gpu_selector_valid(uuid));
    char overlong[sizeof uuid];
    memcpy(overlong, uuid, sizeof uuid - 1);
    overlong[sizeof overlong - 1] = 'x';
    CHECK(!ovpc_gpu_selector_valid(overlong));
    CHECK(!ovpc_gpu_selector_valid("GPU-"));
    CHECK(!ovpc_gpu_selector_valid(NULL));
    return 0;
}

typedef struct
{
    int calls;
    bool valid;
    ovpc_string_t expected;
} capture;

static void gauge_callback(const ovpc_gauge_event_t* event, void* data)
{
    capture* seen = (capture*)data;
    ++seen->calls;
    seen->valid = seen->valid && event->name.length == seen->expected.length &&
                  memcmp(event->name.ptr, seen->expected.ptr, seen->expected.length) == 0;
}

static int filter_truncation(void)
{
    char name[OVPC_NAME_MAX];
    memset(name, 'n', sizeof name - 1);
    name[sizeof name - 1] = '\0';
    char prefix[OVPC_NAME_MAX * 2];
    memset(prefix, 'n', sizeof prefix - 1);
    prefix[sizeof prefix - 1] = '\0';
    capture seen = {0, true, {name, sizeof name - 1}};
    ovpc_set_gauge_callback(gauge_callback, &seen);
    /* Keep the existing prefix truncation contract for a full-length name. */
    ovpc_set_metrics_filter(prefix);
    ovpc_emit_gauge(name, 1.0, 2.0);
    CHECK(seen.calls == 1 && seen.valid);
    ovpc_set_metrics_filter("other");
    ovpc_emit_gauge(name, 1.0, 2.0);
    CHECK(seen.calls == 1);
    ovpc_set_metrics_filter(NULL);
    ovpc_emit_gauge(name, 1.0, 2.0);
    CHECK(seen.calls == 2 && seen.valid);
    ovpc_set_gauge_callback(NULL, NULL);
    return 0;
}

static void counter_callback(const ovpc_counter_event_t* event, void* data)
{
    capture* seen = (capture*)data;
    ++seen->calls;
    seen->valid = seen->valid && event->name.length == seen->expected.length &&
                  memcmp(event->name.ptr, seen->expected.ptr, seen->expected.length) == 0 &&
                  event->name.ptr[event->name.length] == '\0';
}

static int untruncated_counter_labels(void)
{
    char label[8194];
    const size_t lengths[] = {OVPC_NAME_MAX * 3 - 1, 4095, 4096, 4097, sizeof label - 1};
    /* Frame counter labels retain their full content and terminating NUL,
     * including labels longer than 4 KiB. */
    for (size_t i = 0; i < sizeof lengths / sizeof lengths[0]; ++i)
    {
        memset(label, 'f', lengths[i]);
        label[lengths[i]] = '\0';
        capture seen = {0, true, {label, lengths[i]}};
        ovpc_set_counter_callback(counter_callback, &seen);
        ovpc_emit_counter(label, 1.0, 2.0);
        CHECK(seen.calls == 1 && seen.valid);
        ovpc_set_counter_callback(NULL, NULL);
    }
    return 0;
}

int main(void)
{
    return bounded_inputs() || filter_truncation() || untruncated_counter_labels();
}
