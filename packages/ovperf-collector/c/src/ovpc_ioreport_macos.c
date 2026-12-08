/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Apple silicon CPU clock, GPU clock and GPU utilization from IOReport.
 *
 * IOReport is the private library behind powermetrics; it needs no privilege.
 * Drivers publish cumulative residency, in ticks, for each state of a
 * channel, and every subscriber takes its own differences, so one reader
 * never disturbs another.
 *
 * - CPU: each cluster of cores shares one clock. The power manager publishes
 *   two channels for every cluster ("CPU Complex Performance States") and
 *   its IORegistry node lists each state's frequency. Every core reports its
 *   cluster's clock.
 *   The hardware channel (ECPM, PCPM, PCPM1) holds the state the cluster ran
 *   in, which is below the requested one when several cores are busy (3576
 *   MHz run against 4056 MHz requested with six busy performance cores on an
 *   M3 Pro). It does not count the time spent in the highest states, which a
 *   performance cluster only reaches with one or two cores busy: with one
 *   busy core it covers about a tenth of the interval.
 *   The requested channel (ECPU, PCPU, PCPU1) holds the state macOS asked
 *   for and covers the whole interval. The time the hardware channel leaves
 *   out is taken from it, highest state first. That time can read high by
 *   the spread of the uncounted states (4056 against 3960 MHz with two busy
 *   cores on an M3 Pro, 2.4%). The per-core channels are requests too and
 *   are not used.
 * - GPU: the accelerator publishes its performance states ("GPU Performance
 *   States", channel GPUPH). The share of an interval spent in a powered
 *   state is the GPU's active residency, the figure powermetrics reports
 *   under that name, and the residency-weighted mean frequency of those
 *   states is its clock.
 *
 * Both are interval means between two reads, not instantaneous readings.
 * Nothing here has a header or a compatibility promise. Every symbol is
 * resolved at run time and every table, channel name and state layout is
 * checked before use, as is the type of every value the library and the
 * IORegistry return; anything unexpected leaves the series unavailable
 * rather than guessed.
 */
/* Everything below is macOS only. Elsewhere the file compiles to nothing, so a
 * build that takes every source in this directory still links. */
#ifdef __APPLE__
#include "ovpc_internal.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <mach/mach_time.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

/* -------------------------------------------------------------- pure parts */
int ovpc_ioreport_parse_dvfs(const uint8_t* bytes, size_t length, double mhz[OVPC_IOREPORT_MAX_STATES])
{
    if (!bytes || length == 0 || length % 8 != 0) return 0;
    uint32_t raw[OVPC_IOREPORT_MAX_STATES];
    int count = 0;
    uint32_t largest = 0;
    for (size_t offset = 0; offset < length; offset += 8)
    {
        const uint32_t frequency = (uint32_t)bytes[offset] | (uint32_t)bytes[offset + 1] << 8 |
            (uint32_t)bytes[offset + 2] << 16 | (uint32_t)bytes[offset + 3] << 24;
        if (frequency == 0)
        {
            /* Only the first entry may be the off state, as in a GPU table. A
             * zero anywhere else would shift every later state by one. */
            if (offset != 0) return 0;
            continue;
        }
        if (count == OVPC_IOREPORT_MAX_STATES) return 0;
        raw[count++] = frequency;
        if (frequency > largest) largest = frequency;
    }
    /* Hz on M1-M3 and for every GPU table seen; kHz for the CPU tables of
     * later chips. The two are told apart by magnitude, and anything else is
     * not a frequency table. */
    const double scale = largest >= 100000000u ? 1e-6 : largest >= 100000u ? 1e-3 : 0.0;
    if (count == 0 || scale == 0.0) return 0;
    for (int i = 0; i < count; ++i)
    {
        mhz[i] = (double)raw[i] * scale;
        if (mhz[i] < 50.0 || mhz[i] > 10000.0) return 0;
    }
    return count;
}

static bool inactive_state(const char* name)
{
    return strcmp(name, "IDLE") == 0 || strcmp(name, "OFF") == 0 || strcmp(name, "DOWN") == 0;
}

static const char* digits(const char* text)
{
    const char* end = text;
    while (*end >= '0' && *end <= '9') ++end;
    return end == text ? NULL : end;
}

/* A performance state is named P<n> (GPU) or V<m>P<n> (CPU cluster). */
static bool performance_state(const char* name)
{
    if (name[0] == 'V')
    {
        name = digits(name + 1);
        if (!name) return false;
    }
    if (name[0] != 'P') return false;
    name = digits(name + 1);
    return name && *name == '\0';
}

int ovpc_ioreport_map_states(const char* const* names, int states, int frequencies, int8_t* map)
{
    if (states <= 0 || states > OVPC_IOREPORT_MAX_STATES || frequencies <= 0) return -1;
    int active = 0;
    for (int k = 0; k < states; ++k)
    {
        if (inactive_state(names[k]))
        {
            map[k] = -1;
            continue;
        }
        /* An unknown name could be an inactive state this file has not seen;
         * counting it as a performance state would shift the ones after it. */
        if (!performance_state(names[k])) return -1;
        map[k] = active < frequencies ? (int8_t)active : -2;
        ++active;
    }
    return active >= frequencies ? active : -1;
}

/* The differences of one channel's residencies; false for a reading that is
 * IOReport's invalid value, went backwards or does not fit a sum. */
static bool residency_deltas(const int64_t* previous, const int64_t* current, int states, int64_t* delta,
                             int64_t* total)
{
    *total = 0;
    for (int k = 0; k < states; ++k)
    {
        /* A negative residency is IOReport's invalid value (INT64_MIN); its
         * difference would overflow and pass for a long interval. */
        if (current[k] < 0 || previous[k] < 0) return false;
        delta[k] = current[k] - previous[k];
        /* Backwards, or more than a sum of residencies can hold. */
        if (delta[k] < 0 || delta[k] > INT64_MAX - *total) return false;
        *total += delta[k];
    }
    return true;
}

int ovpc_ioreport_window(const int64_t* previous, const int64_t* current, const int64_t* asked_previous,
                         const int64_t* asked_current, const int8_t* map, int states, const double* mhz,
                         int64_t limit, double* mean_mhz, double* active_ratio)
{
    int64_t delta[OVPC_IOREPORT_MAX_STATES];
    int64_t total = 0;
    if (states <= 0 || states > OVPC_IOREPORT_MAX_STATES || !residency_deltas(previous, current, states, delta, &total))
        return -1;
    int64_t active = 0;
    double weighted = 0.0;
    for (int k = 0; k < states; ++k)
    {
        if (delta[k] == 0 || map[k] == -1) continue;
        if (map[k] < 0) return -1;
        active += delta[k];
        weighted += (double)delta[k] * mhz[map[k]];
    }
    if (asked_current)
    {
        /* The requested states cover the whole interval. What the hardware
         * channel did not count was spent in its highest states, so it takes
         * the highest states that were asked for. */
        int64_t asked[OVPC_IOREPORT_MAX_STATES];
        int64_t interval = 0;
        if (!residency_deltas(asked_previous, asked_current, states, asked, &interval)) return -1;
        int64_t uncounted = interval - total;
        for (int k = states - 1; k >= 0 && uncounted > 0; --k)
        {
            if (asked[k] == 0 || map[k] == -1) continue;
            if (map[k] < 0) return -1;
            const int64_t part = asked[k] < uncounted ? asked[k] : uncounted;
            active += part;
            weighted += (double)part * mhz[map[k]];
            uncounted -= part;
        }
        if (interval > total) total = interval;
    }
    /* More residency than the time that passed is not this interval's: a
     * reading taken as its start was not one, and the mean would reach back
     * to boot. */
    if (limit > 0 && total > limit) return OVPC_IOREPORT_OVER_LIMIT;
    if (total <= 0) return 0;
    *mean_mhz = active ? weighted / (double)active : NAN;
    *active_ratio = (double)active / (double)total;
    return 1;
}

int ovpc_ioreport_residency_unit(const int64_t* residency, int states, uint64_t since_boot)
{
    int64_t total = 0;
    for (int k = 0; k < states; ++k)
    {
        if (residency[k] < 0 || residency[k] > INT64_MAX - total) return 0;
        total += residency[k];
    }
    if (total == 0 || since_boot == 0) return 0;
    const uint64_t half = since_boot / 2;
    return (uint64_t)total >= half && (uint64_t)total - half <= since_boot ? 1 : -1;
}

int ovpc_ioreport_interval_unit(int64_t gained, uint64_t least, uint64_t most)
{
    if (gained <= 0 || least < 240000 || most < least) return 0;
    return (uint64_t)gained >= least / 2 && (uint64_t)gained <= most + most / 2 ? 1 : -1;
}

int ovpc_ioreport_cluster_channel(const char* name, char* type, bool* asked)
{
    /* ECPM, PCPM, PCPM1: the state a cluster ran in. ECPU, PCPU, PCPU1: the
     * state macOS asked for. Any other name (DIE_0_PCPM on a two-die chip,
     * MCPM on a chip with a third core type) is a layout this file does not
     * map, so nothing is reported for it. */
    if ((name[0] != 'E' && name[0] != 'P') || name[1] != 'C' || name[2] != 'P' ||
        (name[3] != 'M' && name[3] != 'U'))
        return -1;
    int index = 0;
    const char* suffix = name + 4;
    for (; *suffix >= '0' && *suffix <= '9'; ++suffix)
    {
        index = index * 10 + (*suffix - '0');
        if (index >= OVPC_IOREPORT_MAX_CLUSTERS) return -1;
    }
    if (*suffix != '\0') return -1;
    *type = name[0];
    *asked = name[3] == 'U';
    return index;
}

#ifdef OVPC_MACOS_NO_IOREPORT
/* Built with OVPC_MACOS_IOREPORT=OFF: the library is neither loaded nor
 * named, and every series that needs it is unavailable. */
bool ovpc_ioreport_available(ovpc_ioreport_kind kind)
{
    (void)kind;
    return false;
}

ovpc_ioreport* ovpc_ioreport_open_cpu(void)
{
    return NULL;
}

ovpc_ioreport* ovpc_ioreport_open_gpu(unsigned int accelerator)
{
    (void)accelerator;
    return NULL;
}

int ovpc_ioreport_count(const ovpc_ioreport* r)
{
    (void)r;
    return 0;
}

bool ovpc_ioreport_read(ovpc_ioreport* r, int baseline, double* mhz, double* active_ratio)
{
    (void)r, (void)baseline, (void)mhz, (void)active_ratio;
    return false;
}

double ovpc_ioreport_interval(const ovpc_ioreport* r, int baseline)
{
    (void)r, (void)baseline;
    return 0.0;
}

void ovpc_ioreport_reset(ovpc_ioreport* r, int baseline)
{
    (void)r, (void)baseline;
}

void ovpc_ioreport_preload(void)
{
}

void ovpc_ioreport_fork_child(void)
{
}

bool ovpc_ioreport_usable(const ovpc_ioreport* r)
{
    (void)r;
    return false;
}

double ovpc_ioreport_highest(const ovpc_ioreport* r, char type)
{
    (void)r, (void)type;
    return NAN;
}

void ovpc_ioreport_close(ovpc_ioreport* r)
{
    (void)r;
}
#else
/* ------------------------------------------------------- library and tables */
/* The macOS SDK has no header for these functions; declare their signatures
 * here for runtime symbol lookup. */
typedef struct
{
    CFDictionaryRef (*copy_driver_channels)(io_service_t, uint64_t, uint64_t);
    CFStringRef (*channel_group)(CFDictionaryRef);
    CFStringRef (*channel_subgroup)(CFDictionaryRef);
    CFStringRef (*channel_name)(CFDictionaryRef);
    CFTypeRef (*create_subscription)(void*, CFMutableDictionaryRef, CFMutableDictionaryRef*, uint64_t,
                                     CFTypeRef);
    CFDictionaryRef (*create_samples)(CFTypeRef, CFMutableDictionaryRef, CFTypeRef);
    int32_t (*state_count)(CFDictionaryRef);
    CFStringRef (*state_name)(CFDictionaryRef, int32_t);
    int64_t (*state_residency)(CFDictionaryRef, int32_t);
} ioreport_api;

typedef struct
{
    int count;
    double mhz[OVPC_IOREPORT_MAX_STATES];
} dvfs_table;

enum
{
    TABLE_ECPU,
    TABLE_PCPU,
    TABLE_GPU,
    TABLE_COUNT
};

static pthread_once_t g_load_once = PTHREAD_ONCE_INIT;
static bool g_loaded;
static ioreport_api g_api;
static dvfs_table g_tables[TABLE_COUNT];

static void read_table(io_registry_entry_t pmgr, const char* key, dvfs_table* table, bool ascending)
{
    CFStringRef name = CFStringCreateWithCString(kCFAllocatorDefault, key, kCFStringEncodingASCII);
    CFTypeRef data = name ? IORegistryEntryCreateCFProperty(pmgr, name, kCFAllocatorDefault, 0) : NULL;
    if (data && CFGetTypeID(data) == CFDataGetTypeID())
    {
        table->count = ovpc_ioreport_parse_dvfs(CFDataGetBytePtr((CFDataRef)data),
                                                (size_t)CFDataGetLength((CFDataRef)data), table->mhz);
    }
    /* A CPU cluster's states climb in frequency. The GPU table does not (1312
     * then 1242 MHz near the top on an M3 Pro), so it is not held to that. */
    for (int i = 1; ascending && i < table->count; ++i)
        if (table->mhz[i] <= table->mhz[i - 1]) table->count = 0;
    if (data) CFRelease(data);
    if (name) CFRelease(name);
}

static bool resolve(void* library, const char* symbol, void* field, size_t size)
{
    void* address = dlsym(library, symbol);
    _Static_assert(sizeof g_api.create_samples == sizeof address, "library function pointer size");
    if (!address || size != sizeof address) return false;
    memcpy(field, &address, sizeof address);
    return true;
}

static void load(void)
{
    /* A system library: on current macOS it lives in the shared cache, where
     * this path still resolves. Never unloaded once open. */
    void* library = dlopen("/usr/lib/libIOReport.dylib", RTLD_LAZY | RTLD_LOCAL);
    if (!library) return;
/* An object pointer copied into a function pointer of the same size, as the
 * NVML loader does: ISO C has no cast between the two. */
#define RESOLVE(field, symbol) resolve(library, symbol, &g_api.field, sizeof g_api.field)
    const bool resolved = RESOLVE(copy_driver_channels, "IOReportCopyChannelsForDriver") &&
        RESOLVE(channel_group, "IOReportChannelGetGroup") &&
        RESOLVE(channel_subgroup, "IOReportChannelGetSubGroup") &&
        RESOLVE(channel_name, "IOReportChannelGetChannelName") &&
        RESOLVE(create_subscription, "IOReportCreateSubscription") &&
        RESOLVE(create_samples, "IOReportCreateSamples") &&
        RESOLVE(state_count, "IOReportStateGetCount") &&
        RESOLVE(state_name, "IOReportStateGetNameForIndex") &&
        RESOLVE(state_residency, "IOReportStateGetResidency");
#undef RESOLVE
    if (!resolved) return;
    /* MACH_PORT_NULL is the default main port; see ovpc_gpu_macos.c. */
    io_registry_entry_t pmgr = IOServiceGetMatchingService(MACH_PORT_NULL, IOServiceNameMatching("pmgr"));
    if (!pmgr) return;
    /* Frequency tables of the efficiency cluster, the performance clusters
     * and the GPU, under the property names M1 to M4 and the base M5 use.
     * Without a table under those names (M5 Pro and Max) no clock is
     * reported, and without a power manager node (a VM) nothing is read. */
    read_table(pmgr, "voltage-states1-sram", &g_tables[TABLE_ECPU], true);
    read_table(pmgr, "voltage-states5-sram", &g_tables[TABLE_PCPU], true);
    read_table(pmgr, "voltage-states9", &g_tables[TABLE_GPU], false);
    IOObjectRelease(pmgr);
    g_loaded = true;
}

void ovpc_ioreport_preload(void)
{
    pthread_once(&g_load_once, load);
}

void ovpc_ioreport_fork_child(void)
{
    /* A thread of the parent may have been inside the load when it forked;
     * that thread does not exist here, so the child starts the load over. */
    g_load_once = (pthread_once_t)PTHREAD_ONCE_INIT;
    g_loaded = false;
}

bool ovpc_ioreport_available(ovpc_ioreport_kind kind)
{
    pthread_once(&g_load_once, load);
    if (!g_loaded) return false;
    if (kind == OVPC_IOREPORT_GPU) return g_tables[TABLE_GPU].count > 0;
    return g_tables[TABLE_ECPU].count > 0 && g_tables[TABLE_PCPU].count > 0;
}

/* ------------------------------------------------------------ subscription */
typedef struct
{
    CFStringRef name; /* retained; each later sample must list the same channel */
    int states;
    int8_t map[OVPC_IOREPORT_MAX_STATES];
    const dvfs_table* table;
    /* A CPU cluster's hardware channel names the channel of its requested
     * states; that one, and the GPU's only channel, hold -1. */
    int asked;
    bool hardware;
    char type;   /* a CPU cluster's core type, 'E' or 'P' */
    int cluster; /* and its index among that type */
    /* The start of the next interval, for the sampler and for queries, and
     * whether it is one: a reading that could not be interpreted is not. */
    int64_t previous[OVPC_IOREPORT_BASELINES][OVPC_IOREPORT_MAX_STATES];
    bool seeded[OVPC_IOREPORT_BASELINES];
} channel_state;

struct ovpc_ioreport
{
    ovpc_ioreport_kind kind;
    int channel_count;
    int outputs;  /* logical CPUs, or 1 for the GPU */
    bool failed;  /* the published channels stopped matching their layout */
    CFTypeRef subscription;
    CFMutableDictionaryRef subscribed;
    channel_state* channels;
    int* output_channel; /* the channel each output reads */
    /* The sample being read, per channel. Reads of one subscription are
     * serialized by the sampling lock, for the sampler and for queries. */
    int64_t (*current)[OVPC_IOREPORT_MAX_STATES];
    /* When the reading of each baseline began and ended, and whether
     * residency counts the ticks of that clock: 1 where it does, -1 where it
     * does not, 0 until the readings have told. See
     * ovpc_ioreport_interval_unit. */
    uint64_t read_at[OVPC_IOREPORT_BASELINES];
    uint64_t read_until[OVPC_IOREPORT_BASELINES];
    int unit;
    /* How long the interval was that the last reading kept for each baseline
     * closed, in ticks of that clock. */
    uint64_t closed[OVPC_IOREPORT_BASELINES];
};

/* CFEqual compares the types first: a value that is no string equals none. */
static bool equals(CFStringRef value, CFStringRef expected)
{
    return value && CFEqual(value, expected);
}

/* The library's prototypes are this file's own declarations, so what a call
 * returns is used as a dictionary, an array or a string only where it is
 * one. The channel list of a sample, or of what a driver publishes; NULL
 * when `holder` is no dictionary or holds no array under that key. */
static CFArrayRef channel_list(CFTypeRef holder)
{
    if (!holder || CFGetTypeID(holder) != CFDictionaryGetTypeID()) return NULL;
    CFTypeRef channels = CFDictionaryGetValue((CFDictionaryRef)holder, CFSTR("IOReportChannels"));
    return channels && CFGetTypeID(channels) == CFArrayGetTypeID() ? (CFArrayRef)channels : NULL;
}

/* An entry of a channel list; NULL when it is no dictionary. */
static CFDictionaryRef channel_at(CFArrayRef channels, CFIndex index)
{
    CFTypeRef channel = CFArrayGetValueAtIndex(channels, index);
    return channel && CFGetTypeID(channel) == CFDictionaryGetTypeID() ? (CFDictionaryRef)channel : NULL;
}

/* A name the library returned; NULL when it is no string. */
static CFStringRef string_of(CFTypeRef value)
{
    return value && CFGetTypeID(value) == CFStringGetTypeID() ? (CFStringRef)value : NULL;
}

typedef struct
{
    char type;   /* 'E' or 'P' */
    int cluster; /* logical-cluster-id */
} cpu_place;

static bool integer_property(io_registry_entry_t entry, CFStringRef key, int* value)
{
    CFTypeRef property = IORegistryEntryCreateCFProperty(entry, key, kCFAllocatorDefault, 0);
    bool found = false;
    if (property && CFGetTypeID(property) == CFNumberGetTypeID())
        found = CFNumberGetValue((CFNumberRef)property, kCFNumberIntType, value);
    else if (property && CFGetTypeID(property) == CFDataGetTypeID() && CFDataGetLength((CFDataRef)property) == 4)
    {
        memcpy(value, CFDataGetBytePtr((CFDataRef)property), sizeof *value);
        found = true;
    }
    if (property) CFRelease(property);
    return found;
}

/* The cluster of each logical CPU, where the device tree places every one. */
static bool cpu_places(cpu_place* places, int count)
{
    memset(places, 0, (size_t)count * sizeof *places);
    io_registry_entry_t cpus = IORegistryEntryFromPath(MACH_PORT_NULL, "IODeviceTree:/cpus");
    io_iterator_t children = 0;
    if (!cpus || IORegistryEntryGetChildIterator(cpus, kIODeviceTreePlane, &children) != KERN_SUCCESS)
    {
        if (cpus) IOObjectRelease(cpus);
        return false;
    }
    int seen = 0;
    io_registry_entry_t cpu;
    while ((cpu = IOIteratorNext(children)))
    {
        int logical = -1;
        int cluster = -1;
        CFTypeRef type = IORegistryEntryCreateCFProperty(cpu, CFSTR("cluster-type"), kCFAllocatorDefault, 0);
        if (integer_property(cpu, CFSTR("logical-cpu-id"), &logical) &&
            integer_property(cpu, CFSTR("logical-cluster-id"), &cluster) && logical >= 0 && logical < count &&
            cluster >= 0 && type && CFGetTypeID(type) == CFDataGetTypeID() &&
            CFDataGetLength((CFDataRef)type) >= 1 && !places[logical].type)
        {
            places[logical].type = (char)CFDataGetBytePtr((CFDataRef)type)[0];
            places[logical].cluster = cluster;
            ++seen;
        }
        if (type) CFRelease(type);
        IOObjectRelease(cpu);
    }
    IOObjectRelease(children);
    IOObjectRelease(cpus);
    return seen == count;
}

/* The logical-cluster-id of the `index`-th cluster of `type`, in ascending
 * id order, or -1. */
static int nth_cluster(const cpu_place* places, int count, char type, int index)
{
    int previous = -1;
    for (int n = 0; n <= index; ++n)
    {
        int next = -1;
        for (int i = 0; i < count; ++i)
            if (places[i].type == type && places[i].cluster > previous && (next < 0 || places[i].cluster < next))
                next = places[i].cluster;
        if (next < 0) return -1;
        previous = next;
    }
    return previous;
}

/* A channel's name, with its text in `name`; NULL when it has none, the name
 * is no string or its text does not fit. */
static CFStringRef channel_text(CFDictionaryRef channel, char* name, size_t cap)
{
    const CFStringRef value = string_of(g_api.channel_name(channel));
    return value && CFStringGetCString(value, name, (CFIndex)cap, kCFStringEncodingUTF8) ? value : NULL;
}

/* The channels `driver` publishes in `group`/`subgroup`, as a subscription
 * request. With `name`, only that channel. Without, the CPU clusters'
 * hardware and requested channels, and nothing at all when the subgroup
 * holds a name this file does not map. Nothing either when the driver's list
 * holds an entry that is no channel. Driver-scoped: the system-wide lookup walks every
 * channel of every driver, about 10,000 on an M3 Pro and 90 ms of CPU, where
 * one driver's few hundred take 2-4 ms. */
static CFMutableDictionaryRef create_request(io_service_t driver, CFStringRef group, CFStringRef subgroup,
                                             CFStringRef name)
{
    CFDictionaryRef published = g_api.copy_driver_channels(driver, 0, 0);
    CFArrayRef channels = channel_list(published);
    CFMutableDictionaryRef request = NULL;
    CFMutableArrayRef kept = CFArrayCreateMutable(kCFAllocatorDefault, 0, &kCFTypeArrayCallBacks);
    bool mapped = true;
    if (kept && channels)
    {
        for (CFIndex i = 0; i < CFArrayGetCount(channels); ++i)
        {
            CFDictionaryRef channel = channel_at(channels, i);
            if (!channel)
            {
                mapped = false;
                break;
            }
            if (!equals(g_api.channel_group(channel), group) || !equals(g_api.channel_subgroup(channel), subgroup))
                continue;
            if (name)
            {
                if (equals(g_api.channel_name(channel), name)) CFArrayAppendValue(kept, channel);
                continue;
            }
            char text[32];
            char type;
            bool asked;
            if (channel_text(channel, text, sizeof text) && ovpc_ioreport_cluster_channel(text, &type, &asked) >= 0)
                CFArrayAppendValue(kept, channel);
            else
                mapped = false;
        }
        /* The driver's other keys stay; only its channel list is narrowed. */
        if (mapped && CFArrayGetCount(kept))
            request = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, published);
        if (request) CFDictionarySetValue(request, CFSTR("IOReportChannels"), kept);
    }
    if (kept) CFRelease(kept);
    if (published) CFRelease(published);
    return request;
}

/* Reads a channel's state names and residencies; false for a layout this
 * file does not understand. */
static bool describe_states(channel_state* c, CFDictionaryRef channel, bool exact)
{
    c->states = g_api.state_count(channel);
    if (c->states <= 0 || c->states > OVPC_IOREPORT_MAX_STATES) return false;
    char names[OVPC_IOREPORT_MAX_STATES][32];
    const char* pointers[OVPC_IOREPORT_MAX_STATES];
    for (int k = 0; k < c->states; ++k)
    {
        const CFStringRef state = string_of(g_api.state_name(channel, k));
        if (!state || !CFStringGetCString(state, names[k], sizeof names[k], kCFStringEncodingUTF8)) return false;
        pointers[k] = names[k];
        const int64_t residency = g_api.state_residency(channel, k);
        for (int b = 0; b < OVPC_IOREPORT_BASELINES; ++b) c->previous[b][k] = residency;
    }
    for (int b = 0; b < OVPC_IOREPORT_BASELINES; ++b) c->seeded[b] = true;
    c->asked = -1;
    /* A CPU cluster has exactly one state per table entry. The GPU channel
     * has spare states (P14 and P15 beside 13 frequencies on an M3 Pro) that
     * never hold residency; if one ever does, that interval is dropped. */
    const int active = ovpc_ioreport_map_states(pointers, c->states, c->table->count, c->map);
    return active >= 0 && (!exact || active == c->table->count);
}

/* Learns the channel layout from the first sample and keeps it as both
 * baselines. False when the layout is not one this file understands. */
static bool describe(ovpc_ioreport* r, CFDictionaryRef sample)
{
    CFArrayRef channels = channel_list(sample);
    if (!channels || CFArrayGetCount(channels) < 1 || CFArrayGetCount(channels) > OVPC_IOREPORT_CHANNELS)
        return false;
    r->channel_count = (int)CFArrayGetCount(channels);
    r->channels = (channel_state*)calloc((size_t)r->channel_count, sizeof *r->channels);
    r->output_channel = (int*)malloc((size_t)r->outputs * sizeof *r->output_channel);
    r->current = calloc((size_t)r->channel_count, sizeof *r->current);
    if (!r->channels || !r->output_channel || !r->current) return false;
    for (int i = 0; i < r->outputs; ++i) r->output_channel[i] = -1;
    if (r->kind == OVPC_IOREPORT_GPU)
    {
        if (r->channel_count != 1) return false;
        CFDictionaryRef channel = channel_at(channels, 0);
        channel_state* c = &r->channels[0];
        const CFStringRef name = channel ? string_of(g_api.channel_name(channel)) : NULL;
        c->table = &g_tables[TABLE_GPU];
        if (!name || !describe_states(c, channel, false)) return false;
        c->name = (CFStringRef)CFRetain(name);
        c->hardware = true;
        r->output_channel[0] = 0;
        return true;
    }
    /* Every core in a cluster shares the cluster's clock. The k-th hardware
     * channel of a core type (PCPM, PCPM1) is that type's k-th cluster in
     * the device tree's logical order; every cluster must have its channel
     * and every channel its cluster. */
    cpu_place places[OVPC_IOREPORT_MAX_CHANNELS];
    if (!cpu_places(places, r->outputs)) return false;
    for (int i = 0; i < r->channel_count; ++i)
    {
        CFDictionaryRef channel = channel_at(channels, i);
        channel_state* c = &r->channels[i];
        char text[32];
        bool asked = false;
        const CFStringRef name = channel ? channel_text(channel, text, sizeof text) : NULL;
        c->cluster = name ? ovpc_ioreport_cluster_channel(text, &c->type, &asked) : -1;
        if (c->cluster < 0) return false;
        c->table = &g_tables[c->type == 'P' ? TABLE_PCPU : TABLE_ECPU];
        if (!describe_states(c, channel, true)) return false;
        c->name = (CFStringRef)CFRetain(name);
        c->hardware = !asked;
    }
    for (int i = 0; i < r->channel_count; ++i)
    {
        channel_state* c = &r->channels[i];
        /* Each cluster has one channel of either kind, with the same states
         * in the same order: the uncounted time of one is read from the other. */
        int partner = -1;
        for (int j = 0; j < r->channel_count; ++j)
        {
            const channel_state* other = &r->channels[j];
            if (j == i || other->type != c->type || other->cluster != c->cluster) continue;
            if (partner >= 0 || other->hardware == c->hardware || other->states != c->states ||
                memcmp(other->map, c->map, (size_t)c->states * sizeof c->map[0]) != 0)
                return false;
            partner = j;
        }
        if (partner < 0) return false;
        if (!c->hardware) continue;
        c->asked = partner;
        const int cluster = nth_cluster(places, r->outputs, c->type, c->cluster);
        if (cluster < 0) return false;
        for (int cpu = 0; cpu < r->outputs; ++cpu)
        {
            if (places[cpu].type != c->type || places[cpu].cluster != cluster) continue;
            if (r->output_channel[cpu] >= 0) return false;
            r->output_channel[cpu] = i;
        }
    }
    for (int cpu = 0; cpu < r->outputs; ++cpu)
        if (r->output_channel[cpu] < 0) return false;
    return true;
}

/* What a reading tells: the one the channels were described from
 * (`baseline` negative) or the one in `r->current`, read no less than `least`
 * and no more than `most` ticks after the start of `baseline`. `usable` is
 * set for every channel that holds residency. False for a reading that tells
 * nothing: no channel that covers all of the time holds residency, or one of
 * them holds what the start held, which is that reading given again.
 *
 * The readings settle the unit of residency, once. A channel that covers all
 * of the time gains the time that passes where it counts the clock's ticks:
 * an interval that holds it settles that. Where an interval does not, and
 * the channel holds the time since boot neither at its start nor at its end,
 * it counts something else. Less settles nothing: the counters start some
 * seconds after the clock, and one reading may be off. A cluster's hardware
 * channel leaves the time in its highest states out and is not asked. */
static bool tells(ovpc_ioreport* r, int baseline, uint64_t taken, uint64_t least, uint64_t most, bool* usable)
{
    int unit = 1;
    bool any = false;
    for (int i = 0; i < r->channel_count; ++i)
    {
        const channel_state* c = &r->channels[i];
        const int64_t* reading = baseline < 0 ? c->previous[0] : r->current[i];
        const int since_boot = ovpc_ioreport_residency_unit(reading, c->states, taken);
        usable[i] = since_boot != 0;
        if (!usable[i] || (c->hardware && c->asked >= 0)) continue;
        any = true;
        int interval = 0, started = 0;
        int64_t delta[OVPC_IOREPORT_MAX_STATES];
        int64_t gained = 0;
        if (baseline >= 0 && c->seeded[baseline] &&
            residency_deltas(c->previous[baseline], reading, c->states, delta, &gained))
        {
            /* The reading the interval started from, given again. Within
             * ten milliseconds of that one the counters may just not have
             * moved: a recording that starts as another stops reads so. */
            if (gained == 0 && least >= 240000) return false;
            interval = ovpc_ioreport_interval_unit(gained, least, most);
            started = ovpc_ioreport_residency_unit(c->previous[baseline], c->states, r->read_until[baseline]);
        }
        if (interval < 0 && since_boot < 0 && started < 0) unit = -1;
        else if (interval <= 0 && unit > 0) unit = 0;
    }
    if (!any) return false;
    if (r->unit != 0) return true;
    /* Residency is counted in 24 MHz ticks, the clock mach_absolute_time
     * reads on Apple silicon. Only there can the two be compared. */
    mach_timebase_info_data_t timebase;
    if (mach_timebase_info(&timebase) != KERN_SUCCESS || timebase.numer != 125 || timebase.denom != 3) unit = -1;
    r->unit = unit;
    return true;
}

/* The clusters a reading holds nothing for: both channels of a cluster when
 * either holds no residency. */
static void without_residency(const ovpc_ioreport* r, const bool* usable, bool* skip)
{
    for (int i = 0; i < r->channel_count; ++i) skip[i] = false;
    for (int i = 0; i < r->channel_count; ++i)
    {
        const channel_state* c = &r->channels[i];
        if (!c->hardware || (usable[i] && (c->asked < 0 || usable[c->asked]))) continue;
        skip[i] = true;
        if (c->asked >= 0) skip[c->asked] = true;
    }
}

/* Takes the reading the channels were described from as both baselines. A
 * cluster it holds nothing for has no start; in a reading that tells nothing
 * that is every one. */
static void start(ovpc_ioreport* r)
{
    const uint64_t taken = mach_absolute_time();
    bool usable[OVPC_IOREPORT_CHANNELS];
    bool skip[OVPC_IOREPORT_CHANNELS];
    (void)tells(r, -1, taken, 0, 0, usable);
    without_residency(r, usable, skip);
    for (int b = 0; b < OVPC_IOREPORT_BASELINES; ++b)
    {
        r->read_at[b] = r->read_until[b] = taken;
        for (int i = 0; i < r->channel_count; ++i)
            if (skip[i]) r->channels[i].seeded[b] = false;
    }
}

/* Describes the channels from the first sample and starts from it. False
 * when its layout is not one this file understands. */
static bool begin(ovpc_ioreport* r, CFDictionaryRef sample)
{
    if (!sample || !describe(r, sample)) return false;
    start(r);
    return true;
}

static ovpc_ioreport* open_channels(ovpc_ioreport_kind kind, int outputs, io_service_t driver, CFStringRef group,
                                    CFStringRef subgroup, CFStringRef name)
{
    ovpc_ioreport* r = (ovpc_ioreport*)calloc(1, sizeof *r);
    if (!r) return NULL;
    r->kind = kind;
    r->outputs = outputs;
    CFMutableDictionaryRef request = create_request(driver, group, subgroup, name);
    r->subscription = request ? g_api.create_subscription(NULL, request, &r->subscribed, 0, NULL) : NULL;
    CFDictionaryRef sample =
        r->subscription && r->subscribed ? g_api.create_samples(r->subscription, r->subscribed, NULL) : NULL;
    const bool usable = begin(r, sample);
    if (sample) CFRelease(sample);
    if (request) CFRelease(request);
    if (usable) return r;
    ovpc_ioreport_close(r);
    return NULL;
}

ovpc_ioreport* ovpc_ioreport_open_cpu(void)
{
    int count = 0;
    size_t size = sizeof count;
    if (!ovpc_ioreport_available(OVPC_IOREPORT_CPU) ||
        sysctlbyname("hw.logicalcpu", &count, &size, NULL, 0) != 0 || count <= 0 ||
        count > OVPC_IOREPORT_MAX_CHANNELS)
        return NULL;
    /* A power manager driver (AppleT6030PMGR on an M3 Pro) publishes the
     * cluster channels; the first that does is used. */
    io_iterator_t managers = 0;
    if (IOServiceGetMatchingServices(MACH_PORT_NULL, IOServiceMatching("IOPMGR"), &managers) != KERN_SUCCESS)
        return NULL;
    ovpc_ioreport* r = NULL;
    io_service_t pmgr;
    while ((pmgr = IOIteratorNext(managers)))
    {
        if (!r)
            r = open_channels(OVPC_IOREPORT_CPU, count, pmgr, CFSTR("CPU Stats"),
                              CFSTR("CPU Complex Performance States"), NULL);
        IOObjectRelease(pmgr);
    }
    IOObjectRelease(managers);
    return r;
}

ovpc_ioreport* ovpc_ioreport_open_gpu(unsigned int accelerator)
{
    if (!accelerator || !ovpc_ioreport_available(OVPC_IOREPORT_GPU)) return NULL;
    return open_channels(OVPC_IOREPORT_GPU, 1, (io_service_t)accelerator, CFSTR("GPU Stats"),
                         CFSTR("GPU Performance States"), CFSTR("GPUPH"));
}

int ovpc_ioreport_count(const ovpc_ioreport* r)
{
    return r ? r->outputs : 0;
}

/* Takes a sample and, where it tells something, moves `baseline` to it;
 * with `mhz`, reports the interval that closes. */
/* `kept`, when given, tells whether a sample was read and kept as the
 * baseline, whatever it yielded. */
static bool sample(ovpc_ioreport* r, int baseline, double* mhz, double* active_ratio, bool* kept)
{
    if (kept) *kept = false;
    if (!r || r->failed || baseline < 0 || baseline >= OVPC_IOREPORT_BASELINES) return false;
    const uint64_t before = mach_absolute_time();
    CFDictionaryRef sample = g_api.create_samples(r->subscription, r->subscribed, NULL);
    /* A sample the library could not take is retried next time, against the
     * same baseline. */
    if (!sample) return false;
    const uint64_t taken = mach_absolute_time();
    /* The time since the start of the interval: no less than from the end of
     * that reading to the beginning of this one, no more than from its
     * beginning to the end of this one. */
    const uint64_t least = before > r->read_until[baseline] ? before - r->read_until[baseline] : 0;
    const uint64_t most = taken - r->read_at[baseline];
    CFArrayRef channels = channel_list(sample);
    bool layout = channels && CFArrayGetCount(channels) == r->channel_count;
    int64_t (*current)[OVPC_IOREPORT_MAX_STATES] = r->current;
    for (int i = 0; layout && i < r->channel_count; ++i)
    {
        CFDictionaryRef channel = channel_at(channels, i);
        const channel_state* c = &r->channels[i];
        if (!channel || !equals(g_api.channel_name(channel), c->name) || g_api.state_count(channel) != c->states)
        {
            layout = false;
            break;
        }
        for (int k = 0; k < c->states; ++k) current[i][k] = g_api.state_residency(channel, k);
    }
    CFRelease(sample);
    /* A sample whose channels changed is not guessed at, now or later. */
    if (!layout)
    {
        r->failed = true;
        return false;
    }
    /* A reading that tells nothing is as good as none: the interval stays
     * open, and the next reading closes all of it. */
    bool usable[OVPC_IOREPORT_CHANNELS];
    bool skip[OVPC_IOREPORT_CHANNELS];
    if (!tells(r, baseline, taken, least, most, usable)) return false;
    without_residency(r, usable, skip);
    /* From the middle of the reading that began the interval to the middle
     * of this one. */
    r->closed[baseline] = least / 2 + most / 2;
    r->read_at[baseline] = before;
    r->read_until[baseline] = taken;
    if (kept) *kept = true;
    /* What an interval can hold at most: the time since its start was read,
     * half as much again, and a tenth of a second for the reads themselves.
     * There is no such limit only where residency counts something else. */
    const int64_t limit = r->unit >= 0 ? (int64_t)(most / 2 * 3) + 2400000 : 0;
    double value[OVPC_IOREPORT_CHANNELS];
    double ratio[OVPC_IOREPORT_CHANNELS];
    bool read[OVPC_IOREPORT_CHANNELS];
    bool seeded[OVPC_IOREPORT_CHANNELS];
    for (int i = 0; i < r->channel_count; ++i)
    {
        read[i] = false;
        seeded[i] = true;
    }
    for (int i = 0; i < r->channel_count; ++i)
    {
        const channel_state* c = &r->channels[i];
        const channel_state* asked = c->asked >= 0 ? &r->channels[c->asked] : NULL;
        if (!c->hardware || !mhz || !c->seeded[baseline] || (asked && !asked->seeded[baseline])) continue;
        const int interval = ovpc_ioreport_window(
            c->previous[baseline], current[i], asked ? asked->previous[baseline] : NULL,
            asked ? current[c->asked] : NULL, c->map, c->states, c->table->mhz, limit, &value[i], &ratio[i]);
        read[i] = interval > 0;
        /* A reading that cannot be interpreted is no place to measure from
         * either: the next one only starts an interval. */
        if (interval < 0)
        {
            seeded[i] = false;
            if (asked) seeded[c->asked] = false;
        }
    }
    for (int i = 0; i < r->channel_count; ++i)
    {
        channel_state* c = &r->channels[i];
        /* A cluster the reading holds nothing for has no start in it. */
        if (!skip[i]) memcpy(c->previous[baseline], current[i], (size_t)c->states * sizeof current[i][0]);
        c->seeded[baseline] = seeded[i] && !skip[i];
    }
    if (!mhz) return false;
    bool any = false;
    for (int output = 0; output < r->outputs; ++output)
    {
        const int i = r->output_channel[output];
        mhz[output] = read[i] ? value[i] : NAN;
        if (active_ratio) active_ratio[output] = read[i] ? ratio[i] : NAN;
        /* An interval read but spent entirely idle has a share and no clock. */
        any = any || (active_ratio ? read[i] : !isnan(mhz[output]));
    }
    return any;
}

bool ovpc_ioreport_read(ovpc_ioreport* r, int baseline, double* mhz, double* active_ratio)
{
    return mhz && sample(r, baseline, mhz, active_ratio, NULL);
}

double ovpc_ioreport_interval(const ovpc_ioreport* r, int baseline)
{
    mach_timebase_info_data_t timebase;
    if (!r || baseline < 0 || baseline >= OVPC_IOREPORT_BASELINES) return 0.0;
    if (mach_timebase_info(&timebase) != KERN_SUCCESS || !timebase.denom) return 0.0;
    return (double)r->closed[baseline] * timebase.numer / timebase.denom * 1e-9;
}

void ovpc_ioreport_reset(ovpc_ioreport* r, int baseline)
{
    if (!r || baseline < 0 || baseline >= OVPC_IOREPORT_BASELINES) return;
    bool kept = false;
    (void)sample(r, baseline, NULL, NULL, &kept);
    /* A start that could not be read is no start: the baseline still holds an
     * earlier reading, and an interval measured from it would span what this
     * reset was to leave out. The next reading only starts an interval. */
    for (int i = 0; !kept && r->channels && i < r->channel_count; ++i) r->channels[i].seeded[baseline] = false;
}

bool ovpc_ioreport_usable(const ovpc_ioreport* r)
{
    return r && !r->failed;
}

double ovpc_ioreport_highest(const ovpc_ioreport* r, char type)
{
    double highest = NAN;
    for (int i = 0; r && i < r->channel_count; ++i)
    {
        const channel_state* c = &r->channels[i];
        for (int k = 0; c->type == type && c->table && k < c->table->count; ++k)
            if (isnan(highest) || c->table->mhz[k] > highest) highest = c->table->mhz[k];
    }
    return highest;
}

void ovpc_ioreport_close(ovpc_ioreport* r)
{
    if (!r) return;
    for (int i = 0; r->channels && i < r->channel_count; ++i)
        if (r->channels[i].name) CFRelease(r->channels[i].name);
    if (r->subscribed) CFRelease(r->subscribed);
    if (r->subscription) CFRelease(r->subscription);
    free(r->channels);
    free(r->output_channel);
    free(r->current);
    free(r);
}
#endif /* OVPC_MACOS_NO_IOREPORT */
#else
typedef int ovpc_macos_source; /* a translation unit needs one declaration */
#endif /* __APPLE__ */
