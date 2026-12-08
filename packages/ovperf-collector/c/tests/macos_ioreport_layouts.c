/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * How the IOReport reader maps CPU clusters in layouts this Mac does not
 * have, and what it does with a value of another type than the library's
 * interface names. The reader is compiled here with the device tree, the
 * power manager's services, the Mach clock and the library's calls scripted,
 * so every layout is the test's own and the test runs where none is
 * published (a VM). The names are the ones macOS uses; the numbers are made
 * up.
 */
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <stdio.h>
#include <sys/sysctl.h>

#ifdef OVPC_MACOS_NO_IOREPORT
/* A build without the reader has no layouts to map. */
int main(void)
{
    puts("macos_ioreport_layouts: built without IOReport");
    return 0;
}
#else
static uint64_t fake_clock(void);
static kern_return_t fake_timebase(mach_timebase_info_t info);
static int fake_once(pthread_once_t* once, void (*routine)(void));
static int fake_sysctl(const char* name, void* value, size_t* size, void* unused, size_t none);
static kern_return_t fake_services(mach_port_t port, CFDictionaryRef matching, io_iterator_t* iterator);
static io_registry_entry_t fake_entry(mach_port_t port, const io_string_t path);
static kern_return_t fake_children(io_registry_entry_t entry, const io_name_t plane, io_iterator_t* iterator);
static io_object_t fake_next(io_iterator_t iterator);
static CFTypeRef fake_property(io_registry_entry_t entry, CFStringRef key, CFAllocatorRef allocator,
                               IOOptionBits options) CF_RETURNS_RETAINED;
static kern_return_t fake_release(io_object_t object);
#define mach_absolute_time fake_clock
#define mach_timebase_info fake_timebase
#define pthread_once fake_once
#define sysctlbyname fake_sysctl
#define IOServiceGetMatchingServices fake_services
#define IORegistryEntryFromPath fake_entry
#define IORegistryEntryGetChildIterator fake_children
#define IOIteratorNext fake_next
#define IORegistryEntryCreateCFProperty fake_property
#define IOObjectRelease fake_release
#include "ovpc_ioreport_macos.c"
#undef mach_absolute_time
#undef mach_timebase_info
#undef pthread_once
#undef sysctlbyname
#undef IOServiceGetMatchingServices
#undef IORegistryEntryFromPath
#undef IORegistryEntryGetChildIterator
#undef IOIteratorNext
#undef IORegistryEntryCreateCFProperty
#undef IOObjectRelease

#include <assert.h>

enum
{
    MAX_CORES = 12,
    MAX_SLOTS = 32,
    MAX_STATES = 4,
    /* The IOKit objects of the scripted host. */
    TREE = 0x1000,     /* IODeviceTree:/cpus */
    CORES = 0x1001,    /* the iterator over its children */
    CORE = 0x2000,     /* the first of them */
    MANAGERS = 0x3000, /* the iterator over the power manager drivers */
    MANAGER = 0x4000,  /* the first of two */
    ACCELERATOR = 0x5000
};
#define SECOND 24000000ll /* ticks of the Mach clock on Apple silicon */
#define TENTH (SECOND / 10)

/* ------------------------------------------------------------ device tree */
enum
{
    AS_PUBLISHED,
    TYPE_IS_A_STRING, /* cluster-type, which the device tree holds as bytes */
    ID_IS_A_STRING    /* logical-cpu-id, which it holds as four bytes */
};
typedef struct
{
    int logical; /* logical-cpu-id */
    int cluster; /* logical-cluster-id */
    char type;   /* cluster-type; 0 for a core that has none */
    int odd;
} core;
static core g_cores[MAX_CORES];
static int g_core_count;
static int g_reported; /* hw.logicalcpu */
static int g_next_core;
static bool g_unlisted; /* the tree's cores cannot be listed */
static int g_managers;
static int g_next_manager;
/* The IOKit objects the reader holds: it releases each one it is given. */
static int g_objects;

static uint64_t g_now;

static uint64_t fake_clock(void)
{
    return g_now;
}

static kern_return_t fake_timebase(mach_timebase_info_t info)
{
    info->numer = 125;
    info->denom = 3;
    return KERN_SUCCESS;
}

/* The library and its tables are the test's, so nothing is loaded. */
static int fake_once(pthread_once_t* once, void (*routine)(void))
{
    (void)once, (void)routine;
    return 0;
}

static int fake_sysctl(const char* name, void* value, size_t* size, void* unused, size_t none)
{
    (void)unused, (void)none;
    assert(strcmp(name, "hw.logicalcpu") == 0 && *size == sizeof(int));
    memcpy(value, &g_reported, sizeof g_reported);
    return 0;
}

static kern_return_t fake_services(mach_port_t port, CFDictionaryRef matching, io_iterator_t* iterator)
{
    (void)port;
    /* IOKit lists the power manager drivers for their class, and takes the
     * matching dictionary. */
    const void* class = matching ? CFDictionaryGetValue(matching, CFSTR(kIOProviderClassKey)) : NULL;
    const bool managers = class && CFEqual(class, CFSTR("IOPMGR"));
    if (matching) CFRelease(matching);
    if (!managers) return KERN_FAILURE;
    g_next_manager = 0;
    ++g_objects;
    *iterator = MANAGERS;
    return KERN_SUCCESS;
}

static io_registry_entry_t fake_entry(mach_port_t port, const io_string_t path)
{
    (void)port;
    if (strcmp(path, "IODeviceTree:/cpus") != 0) return 0;
    ++g_objects;
    return TREE;
}

static kern_return_t fake_children(io_registry_entry_t entry, const io_name_t plane, io_iterator_t* iterator)
{
    assert(entry == TREE && strcmp(plane, kIODeviceTreePlane) == 0);
    if (g_unlisted) return KERN_FAILURE;
    g_next_core = 0;
    ++g_objects;
    *iterator = CORES;
    return KERN_SUCCESS;
}

static io_object_t fake_next(io_iterator_t iterator)
{
    assert(iterator == CORES || iterator == MANAGERS);
    int* next = iterator == CORES ? &g_next_core : &g_next_manager;
    if (*next == (iterator == CORES ? g_core_count : g_managers)) return 0;
    ++g_objects;
    return (io_object_t)((iterator == CORES ? CORE : MANAGER) + (*next)++);
}

static CFTypeRef fake_property(io_registry_entry_t entry, CFStringRef key, CFAllocatorRef allocator,
                               IOOptionBits options)
{
    (void)allocator, (void)options;
    assert(entry >= CORE && entry < (io_registry_entry_t)(CORE + g_core_count));
    const core* c = &g_cores[entry - CORE];
    if (CFEqual(key, CFSTR("cluster-type")))
    {
        const char text[2] = {c->type, 0};
        if (!c->type) return NULL;
        if (c->odd == TYPE_IS_A_STRING) return CFStringCreateWithCString(NULL, text, kCFStringEncodingASCII);
        return CFDataCreate(NULL, (const UInt8*)text, sizeof text);
    }
    const bool id = CFEqual(key, CFSTR("logical-cpu-id"));
    assert(id || CFEqual(key, CFSTR("logical-cluster-id")));
    const int value = id ? c->logical : c->cluster;
    if (id && c->odd == ID_IS_A_STRING) return CFStringCreateWithCString(NULL, "0", kCFStringEncodingASCII);
    /* The device tree holds four bytes; a number is read as well. */
    if (entry & 1) return CFNumberCreate(NULL, kCFNumberIntType, &value);
    return CFDataCreate(NULL, (const UInt8*)&value, sizeof value);
}

static kern_return_t fake_release(io_object_t object)
{
    assert(object == TREE || object == CORES || object == MANAGERS ||
           (object >= CORE && object < (io_object_t)(CORE + g_core_count)) ||
           (object >= MANAGER && object < (io_object_t)(MANAGER + g_managers)));
    --g_objects;
    return KERN_SUCCESS;
}

/* ---------------------------------------------------------------- library */
/* What each power manager driver publishes, and then the accelerator. */
static CFTypeRef g_published[3];
/* A channel is a dictionary of the test's own: its group, subgroup and name,
 * the names of its states, and the row of `g_residency` that holds them. */
static int64_t g_residency[MAX_SLOTS][MAX_STATES];
static int g_busy[MAX_SLOTS]; /* the state a channel's cluster runs in */
static int g_slots;
static CFNumberRef g_number; /* a value where a name or a list belongs */

static CFTypeRef g_subscription;
static CFMutableDictionaryRef g_subscribed;
static int g_subscriptions;

enum
{
    AS_SUBSCRIBED,    /* the channels that were subscribed to, in that order */
    NO_SAMPLE,
    NOT_A_DICTIONARY, /* a list where the sample belongs */
    LIST_IS_A_NAME,   /* a string where its channel list belongs */
    ENTRY_REPLACED,   /* `g_instead` in place of the channel `g_entry` */
    ENTRY_ADDED       /* `g_instead` after the channels */
};
static int g_sample;
static CFIndex g_entry;
static CFTypeRef g_instead;

/* What the scripted library hands the reader under the Create rule, each with
 * the reference count it has before: releasing it once brings it back there. */
static struct
{
    CFTypeRef object;
    CFIndex count;
    bool created; /* for this one call, rather than kept by the test */
} g_lent[64];
static int g_lent_count;

static CFTypeRef lend(CFTypeRef object, bool created)
{
    assert(g_lent_count < 64);
    g_lent[g_lent_count].object = object;
    g_lent[g_lent_count].count = CFGetRetainCount(object);
    g_lent[g_lent_count++].created = created;
    return CFRetain(object);
}

/* The reader holds nothing any more: every object it was handed is back at
 * its count, released once and not twice, and so is every IOKit object. */
static void settle(void)
{
    for (int i = 0; i < g_lent_count; ++i)
    {
        assert(CFGetRetainCount(g_lent[i].object) == g_lent[i].count);
        if (g_lent[i].created) CFRelease(g_lent[i].object);
    }
    g_lent_count = 0;
    g_subscription = NULL;
    g_subscribed = NULL;
    assert(g_objects == 0);
}

/* The reader hands the library only what the library listed as a channel. */
static CFDictionaryRef listed(CFDictionaryRef channel)
{
    assert(channel && CFGetTypeID(channel) == CFDictionaryGetTypeID() &&
           CFDictionaryContainsKey(channel, CFSTR("slot")));
    return channel;
}

static CFDictionaryRef fake_copy_channels(io_service_t driver, uint64_t options, uint64_t error)
{
    (void)options, (void)error;
    const int index = driver == ACCELERATOR ? 2 : (int)(driver - MANAGER);
    assert(index >= 0 && index < 3);
    return g_published[index] ? (CFDictionaryRef)lend(g_published[index], false) : NULL;
}

static CFStringRef fake_group(CFDictionaryRef channel)
{
    return CFDictionaryGetValue(listed(channel), CFSTR("group"));
}

static CFStringRef fake_subgroup(CFDictionaryRef channel)
{
    return CFDictionaryGetValue(listed(channel), CFSTR("subgroup"));
}

static CFStringRef fake_name(CFDictionaryRef channel)
{
    return CFDictionaryGetValue(listed(channel), CFSTR("name"));
}

static int32_t fake_state_count(CFDictionaryRef channel)
{
    return (int32_t)CFArrayGetCount(CFDictionaryGetValue(listed(channel), CFSTR("states")));
}

static CFStringRef fake_state_name(CFDictionaryRef channel, int32_t state)
{
    return CFArrayGetValueAtIndex(CFDictionaryGetValue(listed(channel), CFSTR("states")), state);
}

static int64_t fake_state_residency(CFDictionaryRef channel, int32_t state)
{
    int slot = -1;
    assert(CFNumberGetValue(CFDictionaryGetValue(listed(channel), CFSTR("slot")), kCFNumberIntType, &slot));
    assert(slot >= 0 && slot < g_slots && state >= 0 && state < MAX_STATES);
    return g_residency[slot][state];
}

/* Subscribes to the request as it is: its channel list is what a sample holds. */
static CFTypeRef fake_subscribe(void* allocator, CFMutableDictionaryRef request, CFMutableDictionaryRef* subscribed,
                                uint64_t channel, CFTypeRef options)
{
    (void)allocator, (void)channel, (void)options;
    assert(request);
    ++g_subscriptions;
    g_subscribed = CFDictionaryCreateMutableCopy(NULL, 0, request);
    g_subscription = CFArrayCreateMutable(NULL, 0, &kCFTypeArrayCallBacks);
    *subscribed = (CFMutableDictionaryRef)lend(g_subscribed, true);
    return lend(g_subscription, true);
}

static uint64_t g_sampling; /* ticks of the clock a sample takes */

static CFDictionaryRef fake_samples(CFTypeRef subscription, CFMutableDictionaryRef subscribed, CFTypeRef options)
{
    (void)options;
    assert(subscription == g_subscription && subscribed == g_subscribed);
    g_now += g_sampling;
    if (g_sample == NO_SAMPLE) return NULL;
    if (g_sample == NOT_A_DICTIONARY)
        return (CFDictionaryRef)lend(CFArrayCreateMutable(NULL, 0, &kCFTypeArrayCallBacks), true);
    CFMutableArrayRef list =
        CFArrayCreateMutableCopy(NULL, 0, CFDictionaryGetValue(subscribed, CFSTR("IOReportChannels")));
    if (g_sample == ENTRY_REPLACED) CFArraySetValueAtIndex(list, g_entry, g_instead);
    if (g_sample == ENTRY_ADDED) CFArrayAppendValue(list, g_instead);
    CFMutableDictionaryRef sample =
        CFDictionaryCreateMutable(NULL, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFDictionarySetValue(sample, CFSTR("IOReportChannels"),
                         g_sample == LIST_IS_A_NAME ? (CFTypeRef)CFSTR("PCPM") : (CFTypeRef)list);
    CFRelease(list);
    return (CFDictionaryRef)lend(sample, true);
}

/* ------------------------------------------------------------ the scripts */
static CFMutableArrayRef names_of(const char* states)
{
    CFStringRef all = CFStringCreateWithCString(NULL, states, kCFStringEncodingASCII);
    CFArrayRef names = CFStringCreateArrayBySeparatingStrings(NULL, all, CFSTR(" "));
    CFMutableArrayRef list = CFArrayCreateMutableCopy(NULL, 0, names);
    assert(CFArrayGetCount(list) <= MAX_STATES);
    CFRelease(names);
    CFRelease(all);
    return list;
}

/* A channel with the states named in `states`, idle since boot. Its cluster
 * runs in its first performance state, and the second performance cluster
 * of a type (PCPM1, PCPU1) in its second. */
static CFMutableDictionaryRef channel(const char* group, const char* subgroup, const char* name, const char* states)
{
    assert(g_slots < MAX_SLOTS);
    CFMutableDictionaryRef made =
        CFDictionaryCreateMutable(NULL, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    const struct
    {
        CFStringRef key;
        const char* text;
    } texts[] = {{CFSTR("group"), group}, {CFSTR("subgroup"), subgroup}, {CFSTR("name"), name}};
    for (int i = 0; i < 3; ++i)
    {
        CFStringRef text = CFStringCreateWithCString(NULL, texts[i].text, kCFStringEncodingASCII);
        CFDictionarySetValue(made, texts[i].key, text);
        CFRelease(text);
    }
    CFMutableArrayRef list = names_of(states);
    CFDictionarySetValue(made, CFSTR("states"), list);
    CFRelease(list);
    CFNumberRef slot = CFNumberCreate(NULL, kCFNumberIntType, &g_slots);
    CFDictionarySetValue(made, CFSTR("slot"), slot);
    CFRelease(slot);
    memset(g_residency[g_slots], 0, sizeof g_residency[g_slots]);
    g_residency[g_slots][0] = (int64_t)g_now;
    g_busy[g_slots++] = name[strlen(name) - 1] == '1' ? 2 : 1;
    return made;
}

/* A driver's channel list with a key beside it, which a request keeps. */
static CFMutableDictionaryRef publication(void)
{
    CFMutableDictionaryRef made =
        CFDictionaryCreateMutable(NULL, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFMutableArrayRef list = CFArrayCreateMutable(NULL, 0, &kCFTypeArrayCallBacks);
    CFDictionarySetValue(made, CFSTR("IOReportChannels"), list);
    CFDictionarySetValue(made, CFSTR("beside"), g_number);
    CFRelease(list);
    return made;
}

static CFMutableArrayRef channels_of(int driver)
{
    return (CFMutableArrayRef)CFDictionaryGetValue(g_published[driver], CFSTR("IOReportChannels"));
}

static void publish(CFMutableDictionaryRef publication, const char* group, const char* subgroup, const char* name,
                    const char* states)
{
    CFMutableDictionaryRef made = channel(group, subgroup, name, states);
    CFArrayAppendValue((CFMutableArrayRef)CFDictionaryGetValue(publication, CFSTR("IOReportChannels")), made);
    CFRelease(made);
}

/* The channel a driver publishes as `name` in the subgroup a reader asks for. */
static CFMutableDictionaryRef published_as(int driver, const char* name)
{
    CFArrayRef list = channels_of(driver);
    CFStringRef wanted = CFStringCreateWithCString(NULL, name, kCFStringEncodingASCII);
    CFMutableDictionaryRef found = NULL;
    for (CFIndex i = 0; !found && i < CFArrayGetCount(list); ++i)
    {
        CFMutableDictionaryRef entry = (CFMutableDictionaryRef)CFArrayGetValueAtIndex(list, i);
        const bool asked =
            CFEqual(CFDictionaryGetValue(entry, CFSTR("group")),
                    driver == 2 ? CFSTR("GPU Stats") : CFSTR("CPU Stats")) &&
            CFEqual(CFDictionaryGetValue(entry, CFSTR("subgroup")),
                    driver == 2 ? CFSTR("GPU Performance States") : CFSTR("CPU Complex Performance States"));
        if (asked && CFEqual(CFDictionaryGetValue(entry, CFSTR("name")), wanted)) found = entry;
    }
    CFRelease(wanted);
    assert(found);
    return found;
}

/* Gives a published channel other states. */
static void restate(CFMutableDictionaryRef channel, const char* states)
{
    CFMutableArrayRef list = names_of(states);
    CFDictionarySetValue(channel, CFSTR("states"), list);
    CFRelease(list);
}

/* A host. `cores` holds a letter for the type of each logical CPU and then,
 * after a colon, the id of its cluster. `clusters` names the cluster
 * channels its power manager publishes: each has an idle state and a state
 * for each of the two frequencies of its type's table. The power manager
 * publishes other channels beside them, which a reader leaves alone: a
 * core's own states, and a cluster's name in another group. The accelerator
 * publishes its states among channels of another subgroup, name and group. */
static void host(const char* cores, const char* clusters)
{
    for (int i = 0; i < 3; ++i)
    {
        if (g_published[i]) CFRelease(g_published[i]);
        g_published[i] = NULL;
    }
    g_now = 1000 * SECOND;
    g_slots = 0;
    g_sample = AS_SUBSCRIBED;
    g_subscriptions = 0;
    g_unlisted = false;
    g_managers = 1;
    const char* ids = strchr(cores, ':');
    assert(ids && ids - cores <= MAX_CORES && strlen(ids + 1) == (size_t)(ids - cores));
    g_reported = g_core_count = (int)(ids - cores);
    for (int i = 0; i < g_core_count; ++i) g_cores[i] = (core){i, ids[1 + i] - '0', cores[i], AS_PUBLISHED};

    CFMutableDictionaryRef manager = publication();
    publish(manager, "CPU Stats", "CPU Core Performance States", "ECPU0", "IDLE V0P1 V1P0");
    char names[128];
    assert(strlen(clusters) < sizeof names);
    strcpy(names, clusters);
    for (char* name = strtok(names, " "); name; name = strtok(NULL, " "))
        publish(manager, "CPU Stats", "CPU Complex Performance States", name, "IDLE V0P1 V1P0");
    publish(manager, "GPU Stats", "CPU Complex Performance States", "PCPM", "IDLE V0P1 V1P0");
    g_published[0] = manager;

    CFMutableDictionaryRef accelerator = publication();
    publish(accelerator, "GPU Stats", "CPU Complex Performance States", "GPUPH", "OFF P1 P2");
    publish(accelerator, "GPU Stats", "GPU Performance States", "GPUPH", "OFF P1 P2");
    publish(accelerator, "GPU Stats", "GPU Performance States", "ECPM", "OFF P1 P2");
    publish(accelerator, "CPU Stats", "GPU Performance States", "GPUPH", "OFF P1 P2");
    g_published[2] = accelerator;
}

/* The layout of this file's own chip, small: one cluster of each type. */
static void plain_host(void)
{
    host("EEPP:0011", "ECPU ECPM PCPU PCPM");
}

/* A tenth of a second in which every cluster and the GPU run. */
static void run(void)
{
    g_now += TENTH;
    for (int slot = 0; slot < g_slots; ++slot) g_residency[slot][g_busy[slot]] += TENTH;
}

static bool g_accelerator; /* the reader under test is the GPU's */

static ovpc_ioreport* opened(void)
{
    return g_accelerator ? ovpc_ioreport_open_gpu(ACCELERATOR) : ovpc_ioreport_open_cpu();
}

/* The request held only channels of the group and subgroup that were asked
 * for, and the driver's other key. */
static void requested(const char* group, const char* subgroup, CFIndex count)
{
    CFStringRef in_group = CFStringCreateWithCString(NULL, group, kCFStringEncodingASCII);
    CFStringRef in_subgroup = CFStringCreateWithCString(NULL, subgroup, kCFStringEncodingASCII);
    CFArrayRef subscribed = CFDictionaryGetValue(g_subscribed, CFSTR("IOReportChannels"));
    assert(CFArrayGetCount(subscribed) == count && CFDictionaryGetValue(g_subscribed, CFSTR("beside")) == g_number);
    for (CFIndex i = 0; i < count; ++i)
    {
        CFDictionaryRef entry = CFArrayGetValueAtIndex(subscribed, i);
        assert(CFEqual(CFDictionaryGetValue(entry, CFSTR("group")), in_group) &&
               CFEqual(CFDictionaryGetValue(entry, CFSTR("subgroup")), in_subgroup));
    }
    CFRelease(in_group);
    CFRelease(in_subgroup);
}

/* The host's clusters are mapped: `reads` names the hardware channel each
 * logical CPU reads, and each one reads the clock its cluster runs at from
 * the table of its own type of core. */
static void mapped(const char* what, const char* reads)
{
    ovpc_ioreport* r = ovpc_ioreport_open_cpu();
    if (!r)
    {
        fprintf(stderr, "%s: refused\n", what);
        assert(0);
    }
    assert(g_subscriptions == 1 && ovpc_ioreport_count(r) == g_core_count && ovpc_ioreport_usable(r));
    requested("CPU Stats", "CPU Complex Performance States", r->channel_count);
    run();
    double mhz[MAX_CORES] = {0};
    assert(ovpc_ioreport_read(r, OVPC_IOREPORT_SAMPLER, mhz, NULL));
    char names[128];
    assert(strlen(reads) < sizeof names);
    strcpy(names, reads);
    int cpu = 0;
    for (char* name = strtok(names, " "); name; name = strtok(NULL, " "), ++cpu)
    {
        assert(cpu < g_core_count);
        const channel_state* c = &r->channels[r->output_channel[cpu]];
        char text[32];
        assert(CFStringGetCString(c->name, text, sizeof text, kCFStringEncodingASCII));
        const dvfs_table* table = &g_tables[name[0] == 'P' ? TABLE_PCPU : TABLE_ECPU];
        if (strcmp(text, name) != 0 || c->table != table || mhz[cpu] != table->mhz[name[strlen(name) - 1] == '1'])
        {
            fprintf(stderr, "%s: logical CPU %d reads %s at %.0f MHz, not %s\n", what, cpu, text, mhz[cpu], name);
            assert(0);
        }
    }
    assert(cpu == g_core_count);
    assert(ovpc_ioreport_highest(r, 'E') == g_tables[TABLE_ECPU].mhz[1]);
    assert(ovpc_ioreport_highest(r, 'P') == g_tables[TABLE_PCPU].mhz[1]);
    ovpc_ioreport_close(r);
    settle();
}

/* The host gives no reader, and nothing is left held. `subscribed` tells
 * whether it was refused only once its channels had been subscribed to and
 * read, or before anything was asked of the library. */
static void refused(const char* what, bool subscribed)
{
    g_subscriptions = 0;
    ovpc_ioreport* r = opened();
    if (r || g_subscriptions != (subscribed ? 1 : 0))
    {
        fprintf(stderr, "%s: %s\n", what,
                r ? "read" : subscribed ? "refused before it was subscribed to" : "subscribed to");
        assert(0);
    }
    settle();
}

static void layouts(void)
{
    /* One cluster of each type, in either order of the cores. */
    plain_host();
    mapped("one cluster of each type", "ECPM ECPM PCPM PCPM");
    host("PPEE:1100", "ECPU ECPM PCPU PCPM");
    mapped("performance cores listed first", "PCPM PCPM ECPM ECPM");
    /* Two performance clusters: PCPM is the one with the lower id, wherever
     * its cores and its channel are listed. */
    host("EEPPPP:001122", "ECPM PCPM PCPM1 ECPU PCPU PCPU1");
    mapped("two performance clusters", "ECPM ECPM PCPM PCPM PCPM1 PCPM1");
    host("EEPPPP:001122", "PCPU1 PCPM1 ECPU PCPM ECPM PCPU");
    mapped("channels in another order", "ECPM ECPM PCPM PCPM PCPM1 PCPM1");
    host("EEPPPP:005533", "ECPM PCPM PCPM1 ECPU PCPU PCPU1");
    mapped("the cluster with the higher id listed first", "ECPM ECPM PCPM1 PCPM1 PCPM PCPM");
    host("PPEEPP:110022", "ECPM PCPM PCPM1 ECPU PCPU PCPU1");
    mapped("efficiency cores between the performance clusters", "PCPM PCPM ECPM ECPM PCPM1 PCPM1");
    /* The first power manager driver that publishes the channels is used. */
    plain_host();
    g_managers = 2;
    g_published[1] = g_published[0];
    g_published[0] = NULL;
    mapped("a power manager driver that publishes nothing comes first", "ECPM ECPM PCPM PCPM");

    /* Every cluster has its channel and every channel its cluster. */
    host("EEPPPP:001111", "ECPM PCPM PCPM1 ECPU PCPU PCPU1");
    refused("two performance channels, one performance cluster", true);
    host("EEPPPP:001122", "ECPU ECPM PCPU PCPM");
    refused("two performance clusters, one performance channel", true);
    host("EEPPPP:001122", "ECPM PCPM PCPM2 ECPU PCPU PCPU2");
    refused("a third performance channel without a second", true);
    /* A cluster has one channel of either kind. */
    host("EEPPPP:001122", "ECPM PCPM PCPM1 ECPU PCPU");
    refused("a hardware channel without the requested states", true);
    host("EEPP:0011", "ECPU ECPM PCPU PCPM PCPM0");
    refused("two hardware channels of one cluster", true);
    /* A third type of core, in the device tree or among the channels: the
     * second is refused before anything is subscribed to. */
    host("EEPPMM:001122", "ECPU ECPM PCPU PCPM");
    refused("a third core type in the device tree", true);
    host("EEPPMM:001122", "ECPU ECPM PCPU PCPM MCPU MCPM");
    refused("a third core type among the channels", false);
    /* The device tree places every logical CPU, once. */
    plain_host();
    g_cores[3].logical = 2;
    refused("a logical CPU id listed twice", true);
    plain_host();
    g_cores[1].type = 0;
    refused("a core without a cluster type", true);
    plain_host();
    g_reported = g_core_count + 1;
    refused("a logical CPU the device tree does not list", true);
    plain_host();
    g_unlisted = true;
    refused("a device tree whose cores cannot be listed", true);
    /* As many logical CPUs as outputs can be held, and at least one. */
    plain_host();
    g_reported = 0;
    refused("no logical CPU", false);
    g_reported = OVPC_IOREPORT_MAX_CHANNELS + 1;
    refused("more logical CPUs than outputs", false);
    /* A cluster has one state for each frequency of its table, the same in
     * both channels and in the same order. */
    plain_host();
    restate(published_as(0, "PCPM"), "IDLE V0P2 V1P1 V2P0");
    restate(published_as(0, "PCPU"), "IDLE V0P2 V1P1 V2P0");
    refused("a state its table has no frequency for", true);
    plain_host();
    restate(published_as(0, "PCPU"), "IDLE DOWN V0P1 V1P0");
    refused("requested states with one more than the hardware channel", true);
    plain_host();
    restate(published_as(0, "PCPU"), "V0P1 IDLE V1P0");
    refused("requested states in another order", true);
    /* The sample lists what was subscribed to: a channel beside it is one
     * this file does not map. */
    plain_host();
    CFMutableDictionaryRef unasked = channel("CPU Stats", "CPU Complex Performance States", "MCPM", "IDLE V0P1 V1P0");
    g_sample = ENTRY_ADDED;
    g_instead = unasked;
    refused("a sample with a channel that was not asked for", true);
    CFRelease(unasked);
}

/* A reader that opened reads once, then a sample of the kind `sample` stops
 * it for good: the series is unavailable from there on, and nothing is read
 * from the value that is of another type. */
static void stopped(const char* what, int sample, CFTypeRef instead)
{
    plain_host();
    ovpc_ioreport* r = opened();
    double mhz[MAX_CORES] = {0};
    double share[MAX_CORES] = {0};
    run();
    if (!r || !ovpc_ioreport_read(r, OVPC_IOREPORT_SAMPLER, mhz, share))
    {
        fprintf(stderr, "%s: not read before it\n", what);
        assert(0);
    }
    run();
    g_sample = sample;
    g_entry = 0;
    g_instead = instead;
    if (ovpc_ioreport_read(r, OVPC_IOREPORT_SAMPLER, mhz, share) || ovpc_ioreport_usable(r))
    {
        fprintf(stderr, "%s: read\n", what);
        assert(0);
    }
    g_sample = AS_SUBSCRIBED;
    run();
    assert(!ovpc_ioreport_read(r, OVPC_IOREPORT_SAMPLER, mhz, share) && !ovpc_ioreport_usable(r));
    assert(!ovpc_ioreport_read(r, OVPC_IOREPORT_QUERY, mhz, share));
    ovpc_ioreport_close(r);
    settle();
}

/* The library's prototypes are the reader's own declarations. A value of
 * another type than they name leaves no reader, or stops one: it is never
 * used as the type it is not. `driver` is the power manager or the
 * accelerator and `name` the first channel a reader of it asks for. */
static void other_types(int driver, const char* name)
{
    g_accelerator = driver == 2;
    /* What the driver publishes: no dictionary, or its channel list no array. */
    plain_host();
    CFRelease(g_published[driver]);
    g_published[driver] = CFArrayCreateMutable(NULL, 0, &kCFTypeArrayCallBacks);
    refused("published channels that are a list", false);
    plain_host();
    CFDictionarySetValue((CFMutableDictionaryRef)g_published[driver], CFSTR("IOReportChannels"), g_number);
    refused("a published channel list that is a number", false);
    /* An entry of that list that is no channel, first, last or between. */
    for (int place = 0; place < 3; ++place)
    {
        plain_host();
        CFMutableArrayRef list = channels_of(driver);
        CFArrayInsertValueAtIndex(list, place * CFArrayGetCount(list) / 2, CFSTR("PCPM"));
        refused("a published channel that is a name", false);
    }
    /* The names of a channel. Without its group or subgroup it is in none,
     * and the reader misses it; without its name it is not one the reader
     * maps. */
    plain_host();
    CFDictionarySetValue(published_as(driver, name), CFSTR("name"), g_number);
    refused("a channel name that is a number", false);
    plain_host();
    CFDictionarySetValue(published_as(driver, name), CFSTR("group"), g_number);
    refused("a channel group that is a number", !g_accelerator);
    plain_host();
    CFDictionarySetValue(published_as(driver, name), CFSTR("subgroup"), g_number);
    refused("a channel subgroup that is a number", !g_accelerator);
    plain_host();
    CFArraySetValueAtIndex((CFMutableArrayRef)CFDictionaryGetValue(published_as(driver, name), CFSTR("states")), 1,
                           g_number);
    refused("a state name that is a number", true);

    /* The first sample, which the channels are described from. */
    plain_host();
    g_sample = NO_SAMPLE;
    refused("no first sample", true);
    g_sample = NOT_A_DICTIONARY;
    refused("a first sample that is a list", true);
    g_sample = LIST_IS_A_NAME;
    refused("a first sample whose channel list is a name", true);
    g_sample = ENTRY_REPLACED;
    g_entry = 0;
    g_instead = CFSTR("PCPM");
    refused("a first sample with a name where a channel belongs", true);
    CFMutableDictionaryRef unnamed =
        channel(g_accelerator ? "GPU Stats" : "CPU Stats",
                g_accelerator ? "GPU Performance States" : "CPU Complex Performance States", name,
                g_accelerator ? "OFF P1 P2" : "IDLE V0P1 V1P0");
    CFDictionarySetValue(unnamed, CFSTR("name"), g_number);
    g_instead = unnamed;
    refused("a first sample with a channel whose name is a number", true);

    /* A later sample. One the library could not take is no reading and is
     * asked for again; the others stop the reader. */
    plain_host();
    ovpc_ioreport* r = opened();
    double mhz[MAX_CORES] = {0};
    double share[MAX_CORES] = {0};
    assert(r);
    run();
    g_sample = NO_SAMPLE;
    assert(!ovpc_ioreport_read(r, OVPC_IOREPORT_SAMPLER, mhz, share) && ovpc_ioreport_usable(r));
    g_sample = AS_SUBSCRIBED;
    assert(ovpc_ioreport_read(r, OVPC_IOREPORT_SAMPLER, mhz, share));
    ovpc_ioreport_close(r);
    settle();
    stopped("a sample that is a list", NOT_A_DICTIONARY, NULL);
    stopped("a sample whose channel list is a name", LIST_IS_A_NAME, NULL);
    stopped("a sample with a name where a channel belongs", ENTRY_REPLACED, CFSTR("PCPM"));
    stopped("a sample with a channel whose name is a number", ENTRY_REPLACED, unnamed);
    CFRelease(unnamed);
    g_accelerator = false;
}

/* The accelerator's one channel, among the others it publishes. */
static void accelerator(void)
{
    plain_host();
    g_accelerator = true;
    assert(!ovpc_ioreport_open_gpu(0));
    ovpc_ioreport* r = opened();
    assert(r && g_subscriptions == 1 && ovpc_ioreport_count(r) == 1);
    requested("GPU Stats", "GPU Performance States", 1);
    assert(CFEqual(CFDictionaryGetValue(CFArrayGetValueAtIndex(
                                            CFDictionaryGetValue(g_subscribed, CFSTR("IOReportChannels")), 0),
                                        CFSTR("name")),
                   CFSTR("GPUPH")));
    run();
    double mhz = 0.0;
    double share = 0.0;
    assert(ovpc_ioreport_read(r, OVPC_IOREPORT_SAMPLER, &mhz, &share));
    assert(mhz == g_tables[TABLE_GPU].mhz[0] && share == 1.0);
    ovpc_ioreport_close(r);
    settle();
    g_accelerator = false;
}

/* A read tells how long the interval it closed was, for its own baseline:
 * from the middle of the reading that began it to the middle of this one.
 * A reading that is not kept closes nothing, and the next one closes all of
 * the time since the last that was kept. */
static void intervals(void)
{
    plain_host();
    g_accelerator = true;
    ovpc_ioreport* r = opened();
    const double tick = 1.0 / SECOND;
    const uint64_t taking = 2400;
    double mhz = 0.0;
    double share = 0.0;
    assert(r && ovpc_ioreport_interval(r, OVPC_IOREPORT_SAMPLER) == 0.0);
    assert(ovpc_ioreport_interval(NULL, OVPC_IOREPORT_SAMPLER) == 0.0);
    assert(ovpc_ioreport_interval(r, -1) == 0.0 && ovpc_ioreport_interval(r, OVPC_IOREPORT_BASELINES) == 0.0);
    g_sampling = taking;
    run();
    assert(ovpc_ioreport_read(r, OVPC_IOREPORT_SAMPLER, &mhz, &share));
    const double first = ovpc_ioreport_interval(r, OVPC_IOREPORT_SAMPLER);
    assert(fabs(first - (TENTH + taking / 2) * tick) < 1e-12);
    assert(ovpc_ioreport_interval(r, OVPC_IOREPORT_QUERY) == 0.0);
    /* A sample that holds what the last one held, a tenth of a second after
     * it, and one the library could not take. */
    g_now += TENTH;
    assert(!ovpc_ioreport_read(r, OVPC_IOREPORT_SAMPLER, &mhz, &share) && ovpc_ioreport_usable(r));
    run();
    g_sample = NO_SAMPLE;
    assert(!ovpc_ioreport_read(r, OVPC_IOREPORT_SAMPLER, &mhz, &share) && ovpc_ioreport_usable(r));
    g_sample = AS_SUBSCRIBED;
    assert(ovpc_ioreport_interval(r, OVPC_IOREPORT_SAMPLER) == first);
    run();
    assert(ovpc_ioreport_read(r, OVPC_IOREPORT_SAMPLER, &mhz, &share));
    /* Three tenths, and the three samples between the two middles. */
    const double second = ovpc_ioreport_interval(r, OVPC_IOREPORT_SAMPLER);
    assert(fabs(second - (3 * TENTH + 3 * taking) * tick) < 1e-12);
    /* A query has measured from the start all along. */
    assert(ovpc_ioreport_read(r, OVPC_IOREPORT_QUERY, &mhz, &share));
    const double query = ovpc_ioreport_interval(r, OVPC_IOREPORT_QUERY);
    assert(fabs(query - (4 * TENTH + 4 * taking + taking / 2) * tick) < 1e-12);
    assert(ovpc_ioreport_interval(r, OVPC_IOREPORT_SAMPLER) == second);
    g_sampling = 0;
    ovpc_ioreport_close(r);
    settle();
    g_accelerator = false;
}

/* The device tree's values are checked the same way. */
static void other_types_in_the_device_tree(void)
{
    plain_host();
    g_cores[2].odd = TYPE_IS_A_STRING;
    refused("a cluster type that is a string", true);
    plain_host();
    g_cores[2].odd = ID_IS_A_STRING;
    refused("a logical CPU id that is a string", true);
}

int main(void)
{
    g_api.copy_driver_channels = fake_copy_channels;
    g_api.channel_group = fake_group;
    g_api.channel_subgroup = fake_subgroup;
    g_api.channel_name = fake_name;
    g_api.create_subscription = fake_subscribe;
    g_api.create_samples = fake_samples;
    g_api.state_count = fake_state_count;
    g_api.state_name = fake_state_name;
    g_api.state_residency = fake_state_residency;
    /* Two frequencies for each table, no two of them the same. */
    g_tables[TABLE_ECPU] = (dvfs_table){2, {700.0, 1500.0}};
    g_tables[TABLE_PCPU] = (dvfs_table){2, {900.0, 3100.0}};
    g_tables[TABLE_GPU] = (dvfs_table){2, {500.0, 1100.0}};
    g_loaded = true;
    const int seven = 7;
    g_number = CFNumberCreate(NULL, kCFNumberIntType, &seven);
    layouts();
    accelerator();
    intervals();
    other_types(0, "ECPU");
    other_types(2, "GPUPH");
    other_types_in_the_device_tree();
    puts("macos_ioreport_layouts: ok");
    return 0;
}
#endif
