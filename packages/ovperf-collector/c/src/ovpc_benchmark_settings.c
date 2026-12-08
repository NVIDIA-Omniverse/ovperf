/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */

#define _GNU_SOURCE
#include "ovpc_internal.h"
#include <stdlib.h>
#include <string.h>

#ifdef __linux__
#include <errno.h>
#include <fcntl.h>
#include <glob.h>
#include <limits.h>
#include <stdio.h>
#include <unistd.h>
#endif

void ovpc_benchmark_clear(ovpc_benchmark_settings* settings)
{
    for (size_t i = 0; i < settings->count; ++i) free(settings->values[i].json);
    *settings = (ovpc_benchmark_settings){0};
}

#ifdef __linux__
static const char* const field_names[] = {
    "cpufreq_governors", "idle_governor", "clocksource", "numa", "gpu_irq_effective_cpus"
};
_Static_assert(sizeof field_names / sizeof field_names[0] ==
               sizeof ((ovpc_benchmark_settings*)0)->values / sizeof(ovpc_benchmark_value), "settings field count");

bool ovpc_benchmark_details_requested(void)
{
    const char* value = getenv("OVPC_BENCHMARK_DETAILS");
    return value && strcmp(value, "1") == 0;
}

static FILE* proc_stream(int dir, const char* name)
{
    if (dir < 0) return NULL;
    const int fd = openat(dir, name, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return NULL;
    FILE* stream = fdopen(fd, "r");
    if (!stream) close(fd);
    return stream;
}

static bool read_kernel_line(FILE* stream, char** line, size_t* cap)
{
    const ssize_t length = getline(line, cap, stream);
    if (length < 0) return false;
    char* end = memchr(*line, '\r', (size_t)length);
    if (!end) end = memchr(*line, '\n', (size_t)length);
    if (end) *end = '\0';
    return true;
}

static char* read_line(const char* path)
{
    FILE* stream = fopen(path, "re");
    if (!stream) return NULL;
    char* line = NULL;
    size_t cap = 0;
    const bool ok = read_kernel_line(stream, &line, &cap);
    fclose(stream);
    if (ok && *line) return line;
    free(line);
    return NULL;
}

static void nullable_string(ovpc_buf* out, const char* text)
{
    if (text) ovpc_buf_json_str(out, text);
    else ovpc_buf_literal(out, "null");
}

/* Kernel CPU lists can contain disjoint ranges and CPU IDs beyond CPU_SETSIZE.
 * Grow to the largest observed ID; keep IRQ unions independent of vector order. */
typedef struct
{
    unsigned char* used;
    size_t size;
} cpu_mask;

static bool include_cpus(cpu_mask* mask, size_t first, size_t last)
{
    if (last >= mask->size)
    {
        const size_t size = last + 1 > 2 * mask->size ? last + 1 : 2 * mask->size;
        unsigned char* next = realloc(mask->used, size);
        if (!next) return false;
        memset(next + mask->size, 0, size - mask->size);
        mask->used = next;
        mask->size = size;
    }
    memset(mask->used + first, 1, last - first + 1);
    return true;
}

static bool parse_id(const char** cursor, long* id)
{
    if (**cursor < '0' || **cursor > '9') return false;
    char* end;
    errno = 0;
    *id = strtol(*cursor, &end, 10);
    *cursor = end;
    return !errno && *id < INT_MAX;
}

static bool add_cpu_list(cpu_mask* mask, const char* text)
{
    if (!text) return false;
    for (;;)
    {
        long first;
        if (!parse_id(&text, &first)) return false;
        long last = first;
        if (*text == '-')
        {
            ++text;
            if (!parse_id(&text, &last) || last < first) return false;
        }
        if (!include_cpus(mask, (size_t)first, (size_t)last)) return false;
        if (!*text) return true;
        if (*text++ != ',') return false;
    }
}

static void write_cpu_list(ovpc_buf* out, const cpu_mask* mask)
{
    ovpc_buf_putc(out, '"');
    bool first = true;
    for (size_t i = 0; i < mask->size; ++i)
    {
        if (!mask->used[i]) continue;
        const size_t begin = i;
        while (i + 1 < mask->size && mask->used[i + 1]) ++i;
        if (!first) ovpc_buf_putc(out, ',');
        first = false;
        ovpc_buf_uint64(out, begin);
        if (i != begin)
        {
            ovpc_buf_putc(out, '-');
            ovpc_buf_uint64(out, i);
        }
    }
    ovpc_buf_putc(out, '"');
}

/* Sorted distinct names make equal settings compare equal across snapshots.
 * Governor entries also carry the CPUs on which the policy is active. */
typedef struct setting_group
{
    char* name;
    cpu_mask cpus;
    struct setting_group* next;
} setting_group;

static setting_group* get_group(setting_group** link, const char* name)
{
    while (*link && strcmp((*link)->name, name) < 0) link = &(*link)->next;
    if (*link && strcmp((*link)->name, name) == 0) return *link;
    setting_group* group = calloc(1, sizeof *group);
    if (!group) return NULL;
    group->name = strdup(name);
    if (!group->name)
    {
        free(group);
        return NULL;
    }
    group->next = *link;
    *link = group;
    return group;
}

static void finish_groups(ovpc_buf* out, setting_group* groups, bool complete, bool with_cpus)
{
    if (complete) ovpc_buf_putc(out, with_cpus ? '{' : '[');
    else ovpc_buf_literal(out, "null");
    while (groups)
    {
        setting_group* next = groups->next;
        if (complete)
        {
            ovpc_buf_json_str(out, groups->name);
            if (with_cpus)
            {
                ovpc_buf_putc(out, ':');
                write_cpu_list(out, &groups->cpus);
            }
            if (next) ovpc_buf_putc(out, ',');
        }
        free(groups->cpus.used);
        free(groups->name);
        free(groups);
        groups = next;
    }
    if (complete) ovpc_buf_putc(out, with_cpus ? '}' : ']');
}

static void governors(ovpc_buf* out, const char* allowed)
{
    cpu_mask mask = {0};
    setting_group* groups = NULL;
    bool complete = add_cpu_list(&mask, allowed);
    for (size_t i = 0; complete && i < mask.size; ++i)
    {
        if (!mask.used[i]) continue;
        char path[128];
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%zu/cpufreq/scaling_governor", i);
        char* name = read_line(path);
        setting_group* group = name ? get_group(&groups, name) : NULL;
        complete = group && include_cpus(&group->cpus, i, i);
        free(name);
    }
    free(mask.used);
    finish_groups(out, groups, complete, true);
}

static char* skip_blanks(char* text)
{
    while (*text == ' ' || *text == '\t') ++text;
    return text;
}

typedef struct
{
    char* cpus;
    char* nodes;
} allowed_lists;

static allowed_lists read_allowed_lists(int dir)
{
    allowed_lists allowed = {0};
    FILE* stream = proc_stream(dir, "status");
    if (!stream) return allowed;
    char* line = NULL;
    size_t cap = 0;
    while (read_kernel_line(stream, &line, &cap))
    {
        char* colon = strchr(line, ':');
        if (!colon) continue;
        *colon = '\0';
        const char* value = skip_blanks(colon + 1);
        if (!*value) continue;
        if (!allowed.cpus && strcmp(line, "Cpus_allowed_list") == 0) allowed.cpus = strdup(value);
        else if (!allowed.nodes && strcmp(line, "Mems_allowed_list") == 0) allowed.nodes = strdup(value);
        if (allowed.cpus && allowed.nodes) break;
    }
    free(line);
    fclose(stream);
    return allowed;
}

/* numa_maps starts with an address and a policy. The rest may contain file paths. */
static char* numa_policy(char* line)
{
    const char* address = strsep(&line, " \t");
    if (!line || !*address) return NULL;
    char* policy = skip_blanks(line);
    if (!*policy) return NULL;
    /* Keep spaces in the two compound names, and any flags or node list. */
    char* suffix = policy;
    if (strncmp(policy, "prefer (many)", sizeof "prefer (many)" - 1) == 0)
        suffix += sizeof "prefer (many)" - 1;
    else if (strncmp(policy, "weighted interleave", sizeof "weighted interleave" - 1) == 0)
        suffix += sizeof "weighted interleave" - 1;
    (void)strsep(&suffix, " \t");
    return policy;
}

static void memory_policies(ovpc_buf* out, int dir)
{
    FILE* stream = proc_stream(dir, "numa_maps");
    if (!stream)
    {
        ovpc_buf_literal(out, "null");
        return;
    }
    setting_group* policies = NULL;
    char* line = NULL;
    size_t cap = 0;
    bool complete = false;
    while (read_kernel_line(stream, &line, &cap))
    {
        const char* policy = numa_policy(line);
        complete = policy && get_group(&policies, policy);
        if (!complete) break;
    }
    complete = complete && feof(stream);
    finish_groups(out, policies, complete, false);
    free(line);
    fclose(stream);
}

static void gpu_irq_mask(ovpc_buf* out, const char* pci)
{
    char pattern[128];
    snprintf(pattern, sizeof pattern, "/sys/bus/pci/devices/%s/msi_irqs/[0-9]*", pci);
    glob_t paths = {0};
    cpu_mask mask = {0};
    bool complete = glob(pattern, GLOB_NOSORT | GLOB_ERR, NULL, &paths) == 0;
    for (size_t i = 0; complete && i < paths.gl_pathc; ++i)
    {
        const char* slash = strrchr(paths.gl_pathv[i], '/');
        const char* irq = slash ? slash + 1 : "";
        /* Linux IRQ numbers have at most ten decimal digits. */
        const size_t length = ovpc_bounded_strlen(irq, 11);
        char path[128];
        if (!length || length > 10 || strspn(irq, "0123456789") != length)
        {
            complete = false;
            break;
        }
        snprintf(path, sizeof path, "/proc/irq/%s/effective_affinity_list", irq);
        char* cpus = read_line(path);
        complete = add_cpu_list(&mask, cpus);
        free(cpus);
    }
    globfree(&paths);
    if (complete) write_cpu_list(out, &mask);
    else ovpc_buf_literal(out, "null");
    free(mask.used);
}

static void gpu_irqs(ovpc_buf* out, const ovpc_gpu* gpu)
{
    const char* discovery = ovpc_gpu_discovery(gpu);
    if (strcmp(discovery, "failed") == 0 || strcmp(discovery, "partial") == 0) return;
    ovpc_buf_putc(out, '{');
    for (int i = 0; i < ovpc_gpu_count(gpu); ++i)
    {
        const ovpc_gpu_device* device = ovpc_gpu_device_at(gpu, i);
        unsigned domain;
        unsigned bus;
        unsigned slot;
        unsigned function;
        int end = 0;
        if (!device || sscanf(device->pci_id, "%8x:%2x:%2x.%1x%n", &domain, &bus, &slot, &function, &end) != 4 ||
            device->pci_id[end] || domain > 0xffff || slot > 31 || function > 7)
        {
            out->len = 0; /* Unknown device identity: the map would be incomplete. */
            return;
        }
        char pci[24];
        snprintf(pci, sizeof pci, "%04x:%02x:%02x.%x", domain, bus, slot, function);
        if (i) ovpc_buf_putc(out, ',');
        ovpc_buf_json_str(out, pci);
        ovpc_buf_putc(out, ':');
        gpu_irq_mask(out, pci);
    }
    ovpc_buf_putc(out, '}');
}

static void save_value(ovpc_benchmark_settings* settings, ovpc_buf* value)
{
    ovpc_benchmark_value* field = &settings->values[settings->count++];
    field->len = sizeof "null" - 1;
    if (value->len && !value->oom)
    {
        field->json = malloc(value->len + 1);
        if (field->json) field->len = ovpc_buf_emit(value, field->json, value->len + 1);
    }
    value->len = 0;
    value->oom = false;
}

void ovpc_benchmark_capture(ovpc_benchmark_settings* settings, const ovpc_gpu* gpu, bool detailed)
{
    ovpc_benchmark_clear(settings);
    const int dir = ovpc_proc_subject_dir();
    const allowed_lists allowed = read_allowed_lists(dir);
    ovpc_buf value = {0};
    governors(&value, allowed.cpus);
    save_value(settings, &value);
    char* idle = read_line("/sys/devices/system/cpu/cpuidle/current_governor_ro");
    if (!idle) idle = read_line("/sys/devices/system/cpu/cpuidle/current_governor");
    nullable_string(&value, idle);
    free(idle);
    save_value(settings, &value);
    char* clock = read_line("/sys/devices/system/clocksource/clocksource0/current_clocksource");
    nullable_string(&value, clock);
    free(clock);
    save_value(settings, &value);
    if (detailed)
    {
        ovpc_buf_literal(&value, "{\"cpus_allowed\":");
        nullable_string(&value, allowed.cpus);
        ovpc_buf_literal(&value, ",\"mems_allowed\":");
        nullable_string(&value, allowed.nodes);
        ovpc_buf_literal(&value, ",\"memory_policies\":");
        memory_policies(&value, dir);
        ovpc_buf_putc(&value, '}');
        save_value(settings, &value);
        gpu_irqs(&value, gpu);
        save_value(settings, &value);
    }
    if (dir >= 0) close(dir);
    free(allowed.cpus);
    free(allowed.nodes);
    ovpc_buf_free(&value);
}

static void write_fields(ovpc_buf* out, const ovpc_benchmark_settings* settings,
                         const ovpc_benchmark_settings* baseline)
{
    bool first = true;
    for (size_t i = 0; i < settings->count; ++i)
    {
        const ovpc_benchmark_value* field = &settings->values[i];
        const char* value = field->json ? field->json : "null";
        if (baseline && strcmp(value, baseline->values[i].json ? baseline->values[i].json : "null") == 0) continue;
        if (!first) ovpc_buf_putc(out, ',');
        else if (baseline) ovpc_buf_literal(out, ",\"changed_at_stop\":{");
        first = false;
        ovpc_buf_json_str(out, field_names[i]);
        ovpc_buf_putc(out, ':');
        ovpc_buf_write(out, value, field->len);
    }
    if (baseline && !first) ovpc_buf_putc(out, '}');
}

void ovpc_benchmark_write(ovpc_buf* out, const ovpc_gpu* gpu, const ovpc_benchmark_settings* start,
                          const ovpc_benchmark_settings* stop)
{
    ovpc_benchmark_settings live = {0};
    if (!start || !start->count)
    {
        ovpc_benchmark_capture(&live, gpu, ovpc_benchmark_details_requested());
        start = &live;
    }
    ovpc_buf_literal(out, ",\"benchmark_settings\":{");
    write_fields(out, start, NULL);
    if (stop) write_fields(out, stop, start);
    ovpc_buf_putc(out, '}');
    ovpc_benchmark_clear(&live);
}
#else
bool ovpc_benchmark_details_requested(void) { return false; }
void ovpc_benchmark_capture(ovpc_benchmark_settings* settings, const ovpc_gpu* gpu, bool detailed)
{
    (void)settings; (void)gpu; (void)detailed;
}
void ovpc_benchmark_write(ovpc_buf* out, const ovpc_gpu* gpu, const ovpc_benchmark_settings* start,
                          const ovpc_benchmark_settings* stop)
{
    (void)out; (void)gpu; (void)start; (void)stop;
}
#endif
