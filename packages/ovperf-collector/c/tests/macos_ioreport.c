/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * IOReport clocks and GPU utilization: the table, state, channel-name and
 * interval arithmetic scripted, then the live channels where this Mac
 * publishes them (a VM publishes none). */
#include "ovpc_internal.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <unistd.h>

/* (frequency, voltage) little-endian uint32 pairs, as pmgr publishes them. */
static size_t table_bytes(const uint32_t* frequencies, int count, uint8_t* out)
{
    for (int i = 0; i < count; ++i)
    {
        const uint32_t words[2] = {frequencies[i], 800};
        for (int w = 0; w < 2; ++w)
            for (int b = 0; b < 4; ++b) out[i * 8 + w * 4 + b] = (uint8_t)(words[w] >> (8 * b));
    }
    return (size_t)count * 8;
}

static void dvfs_tables(void)
{
    uint8_t bytes[8 * 40];
    double mhz[OVPC_IOREPORT_MAX_STATES];
    /* M3 Pro efficiency cluster, in Hz. */
    const uint32_t ecpu[] = {744000000, 1044000000, 1476000000, 2004000000,
                             2268000000, 2448000000, 2640000000, 2748000000};
    assert(ovpc_ioreport_parse_dvfs(bytes, table_bytes(ecpu, 8, bytes), mhz) == 8);
    assert(mhz[0] == 744.0 && mhz[7] == 2748.0);
    /* The GPU table opens with the powered-off zero, which is no state. */
    const uint32_t gpu[] = {0, 338000000, 618000000, 1312000000, 1242000000, 1380000000};
    assert(ovpc_ioreport_parse_dvfs(bytes, table_bytes(gpu, 6, bytes), mhz) == 5);
    assert(mhz[0] == 338.0 && mhz[3] == 1242.0 && mhz[4] == 1380.0);
    /* A kHz table reads the same. */
    const uint32_t khz[] = {900000, 4500000};
    assert(ovpc_ioreport_parse_dvfs(bytes, table_bytes(khz, 2, bytes), mhz) == 2);
    assert(mhz[0] == 900.0 && mhz[1] == 4500.0);
    /* The non-SRAM tables encode 65536e9 / frequency; not a frequency. */
    const uint32_t encoded[] = {88086, 62773, 23848};
    assert(ovpc_ioreport_parse_dvfs(bytes, table_bytes(encoded, 3, bytes), mhz) == 0);
    /* Outside 50 MHz to 10 GHz in either unit. */
    const uint32_t fast[] = {744000, 12000000};
    assert(ovpc_ioreport_parse_dvfs(bytes, table_bytes(fast, 2, bytes), mhz) == 0);
    const uint32_t slow[] = {20000000, 744000000};
    assert(ovpc_ioreport_parse_dvfs(bytes, table_bytes(slow, 2, bytes), mhz) == 0);
    /* Malformed, empty, all off, or too long. */
    assert(ovpc_ioreport_parse_dvfs(bytes, 12, mhz) == 0);
    assert(ovpc_ioreport_parse_dvfs(bytes, 0, mhz) == 0);
    const uint32_t off[] = {0, 0};
    assert(ovpc_ioreport_parse_dvfs(bytes, table_bytes(off, 2, bytes), mhz) == 0);
    /* A zero after the first entry would shift every later state by one. */
    const uint32_t hole[] = {338000000, 0, 796000000};
    assert(ovpc_ioreport_parse_dvfs(bytes, table_bytes(hole, 3, bytes), mhz) == 0);
    uint32_t many[OVPC_IOREPORT_MAX_STATES + 1];
    for (int i = 0; i < OVPC_IOREPORT_MAX_STATES + 1; ++i) many[i] = 700000000u + (uint32_t)i * 1000000u;
    assert(ovpc_ioreport_parse_dvfs(bytes, table_bytes(many, OVPC_IOREPORT_MAX_STATES + 1, bytes), mhz) == 0);
}

static void state_maps(void)
{
    int8_t map[OVPC_IOREPORT_MAX_STATES];
    /* A core: IDLE, then one state per table entry. */
    const char* core[] = {"IDLE", "V0P7", "V1P6", "V2P5", "V3P4", "V4P3", "V5P2", "V6P1", "V7P0"};
    assert(ovpc_ioreport_map_states(core, 9, 8, map) == 8);
    assert(map[0] == -1 && map[1] == 0 && map[8] == 7);
    /* The GPU: OFF, then more P-states than frequencies. */
    const char* gpu[] = {"OFF", "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8",
                         "P9", "P10", "P11", "P12", "P13", "P14", "P15"};
    assert(ovpc_ioreport_map_states(gpu, 16, 13, map) == 15);
    assert(map[0] == -1 && map[1] == 0 && map[13] == 12 && map[14] == -2 && map[15] == -2);
    /* DOWN is inactive too, wherever it appears. */
    const char* down[] = {"IDLE", "DOWN", "V0P1", "V1P0"};
    assert(ovpc_ioreport_map_states(down, 4, 2, map) == 2);
    assert(map[1] == -1 && map[2] == 0 && map[3] == 1);
    /* A table longer than the active states describes something else. */
    assert(ovpc_ioreport_map_states(down, 4, 3, map) == -1);
    assert(ovpc_ioreport_map_states(down, 0, 2, map) == -1);
    /* A state with another name may be an inactive one this library has not
     * seen; counting it as a performance state would shift the rest. */
    const char* unknown[] = {"OFF", "SLEEP", "P1", "P2"};
    assert(ovpc_ioreport_map_states(unknown, 4, 2, map) == -1);
    const char* malformed[] = {"IDLE", "V0P", "VP1", "P", "V1", "P1x"};
    for (int i = 1; i < 6; ++i)
    {
        const char* names[] = {"IDLE", malformed[i]};
        assert(ovpc_ioreport_map_states(names, 2, 1, map) == -1);
    }
}

static void cluster_channels(void)
{
    char type = 0;
    bool asked = true;
    /* The states a cluster ran in, indexed among its core type. */
    assert(ovpc_ioreport_cluster_channel("ECPM", &type, &asked) == 0 && type == 'E' && !asked);
    assert(ovpc_ioreport_cluster_channel("PCPM", &type, &asked) == 0 && type == 'P' && !asked);
    assert(ovpc_ioreport_cluster_channel("PCPM1", &type, &asked) == 1 && type == 'P' && !asked);
    /* The states macOS asked for, of the same clusters. */
    assert(ovpc_ioreport_cluster_channel("ECPU", &type, &asked) == 0 && type == 'E' && asked);
    assert(ovpc_ioreport_cluster_channel("PCPU", &type, &asked) == 0 && type == 'P' && asked);
    assert(ovpc_ioreport_cluster_channel("PCPU1", &type, &asked) == 1 && type == 'P' && asked);
    /* Layouts this library does not map: two dies, a third core type, and
     * anything else. */
    const char* unmapped[] = {"DIE_0_PCPM", "DIE_1_ECPM", "MCPM", "MCPU", "EACC_ECPU0", "PCPMX", "PCPM1a",
                              "PCPM99", "PCPU99", "GPUPH", "ECP", ""};
    for (size_t i = 0; i < sizeof unmapped / sizeof unmapped[0]; ++i)
        assert(ovpc_ioreport_cluster_channel(unmapped[i], &type, &asked) == -1);
}

static void intervals(void)
{
    const double mhz[] = {744.0, 2748.0};
    const int8_t map[] = {-1, 0, 1, -2};
    const int64_t start[] = {1000, 2000, 3000, 4000};
    double out = 0.0;
    double active = 0.0;
    /* Idle time is excluded from the clock; active time weights its state's
     * clock, and its share of the interval is the active residency. */
    const int64_t mixed[] = {1100, 2050, 3150, 4000};
    assert(ovpc_ioreport_window(start, mixed, NULL, NULL, map, 4, mhz, 0, &out, &active) == 1);
    assert(fabs(out - (50.0 * 744.0 + 150.0 * 2748.0) / 200.0) < 1e-9);
    assert(fabs(active - 200.0 / 300.0) < 1e-12);
    /* Never active: an interval with a share of zero, but no clock. */
    const int64_t idle[] = {1500, 2000, 3000, 4000};
    assert(ovpc_ioreport_window(start, idle, NULL, NULL, map, 4, mhz, 0, &out, &active) == 1 && isnan(out) &&
           active == 0.0);
    /* Always active. */
    const int64_t busy[] = {1000, 2000, 3400, 4000};
    assert(ovpc_ioreport_window(start, busy, NULL, NULL, map, 4, mhz, 0, &out, &active) == 1 && out == 2748.0 &&
           active == 1.0);
    /* Nothing elapsed: no interval, and nothing wrong with the readings. */
    assert(ovpc_ioreport_window(start, start, NULL, NULL, map, 4, mhz, 0, &out, &active) == 0);
    /* A counter that went backwards, or time in a state without a
     * frequency: readings that cannot be interpreted. */
    const int64_t backwards[] = {1100, 1999, 3100, 4000};
    assert(ovpc_ioreport_window(start, backwards, NULL, NULL, map, 4, mhz, 0, &out, &active) == -1);
    const int64_t unmapped[] = {1100, 2100, 3100, 4001};
    assert(ovpc_ioreport_window(start, unmapped, NULL, NULL, map, 4, mhz, 0, &out, &active) == -1);
    /* IOReport's invalid value, at either end: its difference would overflow
     * and read as a very long interval. */
    const int64_t invalid[] = {1100, 2100, INT64_MIN, 4000};
    assert(ovpc_ioreport_window(start, invalid, NULL, NULL, map, 4, mhz, 0, &out, &active) == -1);
    assert(ovpc_ioreport_window(invalid, mixed, NULL, NULL, map, 4, mhz, 0, &out, &active) == -1);
    /* A sum of differences that does not fit, and a state count that does
     * not either. */
    const int64_t zero[] = {0, 0, 0, 0};
    const int64_t huge[] = {INT64_MAX, INT64_MAX, 0, 0};
    assert(ovpc_ioreport_window(zero, huge, NULL, NULL, map, 4, mhz, 0, &out, &active) == -1);
    assert(ovpc_ioreport_window(start, mixed, NULL, NULL, map, 0, mhz, 0, &out, &active) == -1);
    assert(ovpc_ioreport_window(start, mixed, NULL, NULL, map, OVPC_IOREPORT_MAX_STATES + 1, mhz, 0, &out, &active) ==
           -1);
}

/* A performance cluster's hardware channel leaves out the time spent in its
 * highest states. The channel of requested states covers the interval, and
 * the uncounted time is taken from its highest states. */
static void uncounted_time(void)
{
    /* IDLE and the five highest states of an M3 Pro's performance cluster. */
    const double mhz[] = {3576.0, 3624.0, 3864.0, 3960.0, 4056.0};
    const int8_t map[] = {-1, 0, 1, 2, 3, 4};
    const int64_t zero[6] = {0};
    double out = 0.0;
    double active = 0.0;
    /* One busy core, as measured: the hardware channel counts 10.3% of the
     * interval, at 3576 and 3624 MHz, and 4056 MHz was asked for throughout.
     * The clock is 4010 MHz, where the counted part alone reads 3613. */
    const int64_t counted[] = {0, 2300, 8000, 0, 0, 0};
    const int64_t asked[] = {0, 0, 0, 0, 0, 100000};
    assert(ovpc_ioreport_window(zero, counted, zero, asked, map, 6, mhz, 0, &out, &active) == 1);
    assert(fabs(out - (2300.0 * 3576.0 + 8000.0 * 3624.0 + 89700.0 * 4056.0) / 100000.0) < 1e-9);
    assert(out > 4009.0 && out < 4011.0 && active == 1.0);
    assert(ovpc_ioreport_window(zero, counted, NULL, NULL, map, 6, mhz, 0, &out, &active) == 1 && out < 3614.0);
    /* Nothing counted at all, as in a short interval: the cluster still has
     * its clock. */
    assert(ovpc_ioreport_window(zero, zero, zero, asked, map, 6, mhz, 0, &out, &active) == 1 && out == 4056.0 &&
           active == 1.0);
    /* Fully counted, as with three or more busy cores: the request, which the
     * cluster did not reach, changes nothing. */
    const int64_t limited[] = {0, 10500, 89500, 0, 0, 0};
    assert(ovpc_ioreport_window(zero, limited, zero, asked, map, 6, mhz, 0, &out, &active) == 1);
    assert(fabs(out - (10500.0 * 3576.0 + 89500.0 * 3624.0) / 100000.0) < 1e-9 && active == 1.0);
    /* The hardware channel may count slightly more than the interval. */
    const int64_t over[] = {0, 0, 103000, 0, 0, 0};
    assert(ovpc_ioreport_window(zero, over, zero, asked, map, 6, mhz, 0, &out, &active) == 1 && out == 3624.0 &&
           active == 1.0);
    /* Uncounted time takes the highest requested states first, and only as
     * much as was asked for: idle time that was asked for is not a clock. */
    const int64_t part[] = {20000, 0, 30000, 0, 0, 0};
    const int64_t request[] = {20000, 0, 40000, 0, 30000, 10000};
    assert(ovpc_ioreport_window(zero, part, zero, request, map, 6, mhz, 0, &out, &active) == 1);
    assert(fabs(out - (30000.0 * 3624.0 + 10000.0 * 4056.0 + 30000.0 * 3960.0 + 10000.0 * 3624.0) / 80000.0) < 1e-9);
    assert(fabs(active - 0.8) < 1e-12);
    const int64_t resting[] = {90000, 0, 0, 0, 0, 10000};
    assert(ovpc_ioreport_window(zero, zero, zero, resting, map, 6, mhz, 0, &out, &active) == 1 && out == 4056.0 &&
           fabs(active - 0.1) < 1e-12);
    const int64_t asleep[] = {100000, 0, 0, 0, 0, 0};
    assert(ovpc_ioreport_window(zero, zero, zero, asleep, map, 6, mhz, 0, &out, &active) == 1 && isnan(out) &&
           active == 0.0);
    /* Nothing elapsed in either channel. */
    assert(ovpc_ioreport_window(zero, zero, zero, zero, map, 6, mhz, 0, &out, &active) == 0);
    /* Requested readings that cannot be interpreted spoil the interval:
     * backwards, IOReport's invalid value, or time in an unmapped state. */
    const int64_t later[] = {0, 0, 0, 0, 0, 100};
    assert(ovpc_ioreport_window(zero, counted, later, zero, map, 6, mhz, 0, &out, &active) == -1);
    const int64_t invalid[] = {0, 0, 0, 0, 0, INT64_MIN};
    assert(ovpc_ioreport_window(zero, counted, zero, invalid, map, 6, mhz, 0, &out, &active) == -1);
    const int8_t spare[] = {-1, 0, 1, 2, 3, -2};
    assert(ovpc_ioreport_window(zero, counted, zero, asked, spare, 6, mhz, 0, &out, &active) == -1);
    /* An interval holds no more residency than the time that passed. More is
     * a start that was not one: a reading of zeros taken as the start would
     * make the next value a mean since boot. */
    assert(ovpc_ioreport_window(zero, counted, zero, asked, map, 6, mhz, 100000, &out, &active) == 1);
    assert(ovpc_ioreport_window(zero, counted, zero, asked, map, 6, mhz, 99999, &out, &active) == OVPC_IOREPORT_OVER_LIMIT);
    const int64_t since_boot[] = {0, 0, 24000000000000, 0, 0, 0};
    assert(ovpc_ioreport_window(zero, since_boot, NULL, NULL, map, 6, mhz, 2400000, &out, &active) == OVPC_IOREPORT_OVER_LIMIT);
    assert(ovpc_ioreport_window(zero, since_boot, NULL, NULL, map, 6, mhz, 0, &out, &active) == 1);
    /* The hardware channel alone may exceed the limit too. */
    assert(ovpc_ioreport_window(zero, over, zero, asked, map, 6, mhz, 102999, &out, &active) == OVPC_IOREPORT_OVER_LIMIT);
}

static void residency_units(void)
{
    /* A channel that covers all of the time holds the time since boot: the
     * requested states of an M3 Pro's performance cluster held 8182789070225
     * ticks in all, against a clock of 8183091200000 ticks since boot. */
    const uint64_t boot = 8183091200000u;
    const int64_t measured[] = {7604302115925, 301234567100, 277252387200};
    assert(ovpc_ioreport_residency_unit(measured, 3, boot) == 1);
    /* From half of the clock to one and a half times it. */
    const int64_t low[] = {(int64_t)(boot / 2), 0}, lower[] = {(int64_t)(boot / 2) - 1, 0};
    const int64_t high[] = {(int64_t)boot, (int64_t)(boot / 2)}, higher[] = {(int64_t)boot, (int64_t)(boot / 2) + 1};
    assert(ovpc_ioreport_residency_unit(low, 2, boot) == 1 && ovpc_ioreport_residency_unit(lower, 2, boot) == -1);
    assert(ovpc_ioreport_residency_unit(high, 2, boot) == 1 && ovpc_ioreport_residency_unit(higher, 2, boot) == -1);
    assert(ovpc_ioreport_residency_unit(low, 1, 1) == -1);
    /* Nanoseconds, 125/3 of a tick each, and a counter far behind the clock. */
    const int64_t nanoseconds[] = {(int64_t)(boot / 3 * 125)}, behind[] = {2400000};
    assert(ovpc_ioreport_residency_unit(nanoseconds, 1, boot) == -1);
    assert(ovpc_ioreport_residency_unit(behind, 1, boot) == -1);
    /* A reading that tells nothing: no residency, IOReport's invalid value,
     * more than a sum can hold, or no clock to hold it against. */
    const int64_t zeros[] = {0, 0, 0}, invalid[] = {(int64_t)boot, INT64_MIN}, vast[] = {INT64_MAX, 1};
    assert(ovpc_ioreport_residency_unit(zeros, 3, boot) == 0);
    assert(ovpc_ioreport_residency_unit(invalid, 2, boot) == 0);
    assert(ovpc_ioreport_residency_unit(vast, 2, boot) == 0);
    assert(ovpc_ioreport_residency_unit(measured, 0, boot) == 0);
    assert(ovpc_ioreport_residency_unit(measured, 3, 0) == 0);
    const int64_t most[] = {INT64_MAX};
    assert(ovpc_ioreport_residency_unit(most, 1, UINT64_MAX) == 1);
    assert(ovpc_ioreport_residency_unit(most, 1, boot) == -1);

    /* The same asked of an interval: what the channel gained between two
     * readings against the ticks that passed between them, known only as no
     * less than from the end of the first to the beginning of the second and
     * no more than from the beginning of the first to the end of the second.
     * Soon after boot a channel holds less than the time since boot and
     * still gains a tick a tick. */
    assert(ovpc_ioreport_interval_unit(2400000, 2400000, 2400000) == 1);
    /* From half of the least to one and a half times the most. */
    assert(ovpc_ioreport_interval_unit(1200000, 2400000, 4800000) == 1);
    assert(ovpc_ioreport_interval_unit(1199999, 2400000, 4800000) == -1);
    assert(ovpc_ioreport_interval_unit(7200000, 2400000, 4800000) == 1);
    assert(ovpc_ioreport_interval_unit(7200001, 2400000, 4800000) == -1);
    /* Readings that took most of the time: 12 ms gained between 10 and 40. */
    assert(ovpc_ioreport_interval_unit(288000, 240000, 960000) == 1);
    /* Twice the ticks gain twice the time, nanoseconds 125/3 of it. */
    assert(ovpc_ioreport_interval_unit(4800000, 2400000, 2400000) == -1);
    assert(ovpc_ioreport_interval_unit(100000000, 2400000, 2400000) == -1);
    /* Nothing to tell: nothing gained, less than a hundredth of a second
     * between the readings, or a start that was read after this reading began. */
    assert(ovpc_ioreport_interval_unit(0, 2400000, 2400000) == 0);
    assert(ovpc_ioreport_interval_unit(-2400000, 2400000, 2400000) == 0);
    assert(ovpc_ioreport_interval_unit(240000, 240000, 240000) == 1);
    assert(ovpc_ioreport_interval_unit(240000, 239999, 240000) == 0);
    assert(ovpc_ioreport_interval_unit(4800000, 239999, 240000) == 0);
    assert(ovpc_ioreport_interval_unit(2400000, 2400000, 2399999) == 0);
    assert(ovpc_ioreport_interval_unit(2400000, 0, 2400000) == 0);
}

static atomic_bool g_spin;
/* The logical CPUs the spinning thread has run on since this was cleared. */
static atomic_ullong g_spun_on;

static void* spin(void* unused)
{
    (void)unused;
    volatile double x = 1.0;
    while (atomic_load(&g_spin))
    {
        for (int i = 0; i < 2000; ++i) x = x * 1.0000001 + 1e-9;
        size_t cpu = 0;
        if (pthread_cpu_number_np(&cpu) == 0 && cpu < 64) atomic_fetch_or(&g_spun_on, 1ull << cpu);
    }
    return NULL;
}

/* Whether a library built with the reader must find the CPUs' and the GPU's
 * performance states here: on an Apple M3 Pro, the chip named below, where it
 * is no guest, and wherever OVPC_EXPECT_IOREPORT=1 says so. Other chips are
 * mapped from published layouts, and some publish theirs elsewhere. */
static bool reader_expected(void)
{
#ifdef OVPC_MACOS_NO_IOREPORT
    return false;
#else
    const char* told = getenv("OVPC_EXPECT_IOREPORT");
    if (told) return strcmp(told, "1") == 0;
    char chip[128] = "";
    int guest = 0;
    size_t size = sizeof chip;
    if (sysctlbyname("machdep.cpu.brand_string", chip, &size, NULL, 0) != 0 || strcmp(chip, "Apple M3 Pro") != 0)
        return false;
    size = sizeof guest;
    return sysctlbyname("kern.hv_vmm_present", &guest, &size, NULL, 0) != 0 || !guest;
#endif
}

/* The type of core each logical CPU is, 'E' or 'P', as the device tree has
 * it; 0 where it does not say. Read here apart from the library. */
static void core_types(char* types, int count)
{
    memset(types, 0, (size_t)count);
    io_registry_entry_t cpus = IORegistryEntryFromPath(MACH_PORT_NULL, "IODeviceTree:/cpus");
    io_iterator_t children = 0;
    if (!cpus || IORegistryEntryGetChildIterator(cpus, kIODeviceTreePlane, &children) != KERN_SUCCESS) return;
    io_registry_entry_t cpu;
    while ((cpu = IOIteratorNext(children)))
    {
        CFTypeRef id = IORegistryEntryCreateCFProperty(cpu, CFSTR("logical-cpu-id"), kCFAllocatorDefault, 0);
        CFTypeRef type = IORegistryEntryCreateCFProperty(cpu, CFSTR("cluster-type"), kCFAllocatorDefault, 0);
        int logical = -1;
        if (id && CFGetTypeID(id) == CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef)id, kCFNumberIntType, &logical);
        else if (id && CFGetTypeID(id) == CFDataGetTypeID() && CFDataGetLength((CFDataRef)id) == 4)
            memcpy(&logical, CFDataGetBytePtr((CFDataRef)id), sizeof logical);
        if (logical >= 0 && logical < count && type && CFGetTypeID(type) == CFDataGetTypeID() &&
            CFDataGetLength((CFDataRef)type) >= 1)
            types[logical] = (char)CFDataGetBytePtr((CFDataRef)type)[0];
        if (id) CFRelease(id);
        if (type) CFRelease(type);
        IOObjectRelease(cpu);
    }
    IOObjectRelease(children);
    IOObjectRelease(cpus);
}

/* A core's clock is a mean over the states of its own cluster: never above
 * the fastest state of its type of core. A core read from another type's
 * cluster shows here, where a performance cluster runs faster than an
 * efficiency core can. */
static bool plausible(const ovpc_ioreport* clocks, const char* types, int cpu, double mhz)
{
    const double highest = ovpc_ioreport_highest(clocks, types[cpu]);
    return mhz >= 50.0 && mhz <= 10000.0 && (!types[cpu] || (!isnan(highest) && mhz <= highest * 1.005));
}

static void live_cpu(void)
{
    if (!ovpc_ioreport_available(OVPC_IOREPORT_CPU))
    {
        assert(!reader_expected());
        assert(!ovpc_ioreport_open_cpu());
        assert(strcmp(ovpc_freq_probe_source(), "none") == 0);
        puts("macos_ioreport: no CPU performance states on this host (VM?)");
        return;
    }
    int logical = 0;
    size_t size = sizeof logical;
    assert(sysctlbyname("hw.logicalcpu", &logical, &size, NULL, 0) == 0);
    ovpc_ioreport* clocks = ovpc_ioreport_open_cpu();
    if (!clocks)
    {
        /* Frequency tables without a cluster layout this library maps, such
         * as a two-die chip: nothing is reported rather than guessed. */
        assert(strcmp(ovpc_freq_probe_source(), "none") == 0 && !ovpc_freq_open());
        assert(!reader_expected());
        puts("macos_ioreport: CPU cluster channels on this chip are not mapped");
        return;
    }
    assert(ovpc_ioreport_count(clocks) == logical && ovpc_ioreport_usable(clocks));
    double* mhz = calloc((size_t)logical, sizeof *mhz);
    char* types = calloc((size_t)logical, 1);
    assert(mhz && types);
    core_types(types, logical);
    assert(isnan(ovpc_ioreport_highest(clocks, 'x')) && isnan(ovpc_ioreport_highest(NULL, 'P')));
    atomic_store(&g_spin, true);
    pthread_t thread;
    assert(pthread_create(&thread, NULL, spin, NULL) == 0);
    usleep(200000);
    /* Both baselines were taken at open; this interval has a busy core, so
     * its cluster has a clock, shared by every core in it. */
    assert(ovpc_ioreport_read(clocks, OVPC_IOREPORT_SAMPLER, mhz, NULL));
    int active = 0;
    for (int i = 0; i < logical; ++i)
    {
        if (isnan(mhz[i])) continue;
        assert(plausible(clocks, types, i, mhz[i]));
        ++active;
    }
    assert(active >= 1);
    /* The sampler's read did not move the query baseline: a query still
     * measures from open. */
    assert(ovpc_ioreport_read(clocks, OVPC_IOREPORT_QUERY, mhz, NULL));
    /* A cluster with a busy core has a clock in every interval, however
     * short. With one or two busy cores a performance cluster spends most of
     * its time in states its hardware channel does not count, so a short
     * interval can hold none that it does. */
    for (int interval = 0; interval < 40; ++interval)
    {
        atomic_store(&g_spun_on, 0);
        usleep(15000);
        /* Cores seen well inside the interval: one first reached at its very
         * end may belong to a cluster that was idle until then. */
        const unsigned long long cores = atomic_exchange(&g_spun_on, 0);
        usleep(5000);
        assert(ovpc_ioreport_read(clocks, OVPC_IOREPORT_SAMPLER, mhz, NULL));
        for (int cpu = 0; cpu < logical && cpu < 64; ++cpu)
            assert(!(cores & (1ull << cpu)) || plausible(clocks, types, cpu, mhz[cpu]));
    }
    /* A reset starts the sampler's next interval at once. */
    ovpc_ioreport_reset(clocks, OVPC_IOREPORT_SAMPLER);
    usleep(100000);
    assert(ovpc_ioreport_read(clocks, OVPC_IOREPORT_SAMPLER, mhz, NULL));
    assert(!ovpc_ioreport_read(clocks, OVPC_IOREPORT_BASELINES, mhz, NULL));
    atomic_store(&g_spin, false);
    assert(pthread_join(thread, NULL) == 0);
    ovpc_ioreport_close(clocks);
    free(mhz);
    free(types);

    /* The frequency sampler on top: per-core values with NAN for the cores
     * of an idle cluster, aggregates over the rest. */
    assert(strcmp(ovpc_freq_probe_source(), "ioreport") == 0);
    ovpc_freq_sampler* f = ovpc_freq_open();
    assert(f && strcmp(ovpc_freq_source(f), "ioreport") == 0 && ovpc_freq_count(f) == logical);
    double* per_core = calloc((size_t)logical, sizeof *per_core);
    assert(per_core);
    usleep(100000);
    double lo = 0.0, mean = 0.0, hi = 0.0;
    assert(ovpc_freq_read(f, &lo, &mean, &hi, per_core));
    assert(lo <= mean && mean <= hi && lo >= 50.0 && hi <= 10000.0);
    /* The values are means of the tenth of a second since the open. */
    assert(ovpc_freq_interval(f) >= 0.1 && ovpc_freq_interval(f) < 30.0);
    for (int i = 0; i < logical; ++i) assert(isnan(per_core[i]) || (per_core[i] >= lo && per_core[i] <= hi));
    /* A query reads on its own baseline, here since open, and not again
     * until its next interval is long enough. */
    ovpc_freq_set_query(f, true);
    assert(!ovpc_freq_held(f, true) && ovpc_freq_read(f, &lo, &mean, &hi, NULL));
    assert(ovpc_freq_held(f, true) && !ovpc_freq_read(f, &lo, &mean, &hi, NULL));
    ovpc_freq_set_query(f, false);
    ovpc_freq_reset(f);
    usleep(100000);
    /* A scheduled read is held the same way, on the sampler's interval. */
    assert(!ovpc_freq_held(f, false) && ovpc_freq_read(f, &lo, &mean, &hi, NULL));
    assert(ovpc_freq_interval(f) >= 0.1 && ovpc_freq_interval(f) < 30.0);
    assert(ovpc_freq_held(f, false) && !ovpc_freq_read(f, &lo, &mean, &hi, NULL));
    ovpc_freq_close(f);
    free(per_core);

    /* OVPC_CPU_FREQ_SOURCE=none, cpufreq and cpuinfo leave it off. */
    const char* forced[] = {"none", "cpufreq", "cpuinfo"};
    for (int i = 0; i < 3; ++i)
    {
        setenv("OVPC_CPU_FREQ_SOURCE", forced[i], 1);
        assert(!ovpc_freq_open() && strcmp(ovpc_freq_probe_source(), "none") == 0);
    }
    setenv("OVPC_CPU_FREQ_SOURCE", "ioreport", 1);
    f = ovpc_freq_open();
    assert(f && strcmp(ovpc_freq_probe_source(), "ioreport") == 0);
    ovpc_freq_close(f);
    unsetenv("OVPC_CPU_FREQ_SOURCE");
    printf("macos_ioreport: %d cores, %.0f..%.0f MHz\n", logical, lo, hi);
}

static void live_gpu(void)
{
    ovpc_gpu_device devices[OVPC_MAX_GPUS];
    char error[256];
    const int n = ovpc_macos_gpu_discover(devices, OVPC_MAX_GPUS, error, sizeof error);
    if (n < 1 || !ovpc_ioreport_available(OVPC_IOREPORT_GPU))
    {
        assert(!reader_expected());
        for (int i = 0; i < n; ++i) ovpc_macos_gpu_release(&devices[i]);
        puts("macos_ioreport: no GPU performance states on this host (VM?)");
        return;
    }
    assert(!ovpc_ioreport_open_gpu(0));
    ovpc_ioreport* power = ovpc_ioreport_open_gpu((unsigned int)(uintptr_t)devices[0].handle);
    assert(power && ovpc_ioreport_count(power) == 1);
    /* Every interval has an active share. A GPU that stayed off throughout
     * has a share of zero and no clock; one that ran has both. */
    double mhz = 0.0;
    double active = -1.0;
    usleep(200000);
    assert(ovpc_ioreport_read(power, OVPC_IOREPORT_SAMPLER, &mhz, &active));
    assert(active >= 0.0 && active <= 1.0);
    if (active > 0.0) assert(mhz >= 50.0 && mhz <= 10000.0);
    else assert(isnan(mhz));
    /* The query baseline still stands at open, so its interval is longer. */
    double query_active = -1.0;
    assert(ovpc_ioreport_read(power, OVPC_IOREPORT_QUERY, &mhz, &query_active));
    assert(query_active >= 0.0 && query_active <= 1.0);
    printf("macos_ioreport: GPU active %.0f%% of 0.2 s\n", active * 100.0);
    ovpc_ioreport_close(power);
    for (int i = 0; i < n; ++i) ovpc_macos_gpu_release(&devices[i]);
}

int main(void)
{
    /* An exported OVPC_CPU_FREQ_SOURCE=none would turn the live checks off. */
    unsetenv("OVPC_CPU_FREQ_SOURCE");
    dvfs_tables();
    state_maps();
    cluster_channels();
    intervals();
    uncounted_time();
    residency_units();
    live_cpu();
    live_gpu();
    puts("macos_ioreport: ok");
    return 0;
}
