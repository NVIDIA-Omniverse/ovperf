/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * What the IOReport reader does with readings a Mac cannot be made to give:
 * a sample the library could not take, a reading of zeros, an old reading
 * given again, a chip that counts residency in another unit, a start just
 * after boot. The reader is compiled here with the Mach clock and the
 * library's calls scripted, so every reading is the test's own.
 */
#include <CoreFoundation/CoreFoundation.h>
#include <mach/mach_time.h>

static uint64_t fake_clock(void);
static kern_return_t fake_timebase(mach_timebase_info_t info);
#define mach_absolute_time fake_clock
#define mach_timebase_info fake_timebase
#include "ovpc_ioreport_macos.c"
#undef mach_absolute_time
#undef mach_timebase_info

#include <assert.h>
#include <stdio.h>

#ifdef OVPC_MACOS_NO_IOREPORT
int main(void)
{
    puts("macos_ioreport_readings: built without IOReport");
    return 0;
}
#else
enum
{
    CHANNELS = 4, /* two clusters: the states each ran in, then the states requested of it */
    STATES = 3,   /* IDLE, P1, P2 */
    IDLE = 0,
    P1 = 1,
    P2 = 2
};
enum
{
    AS_COUNTED, /* the residency the script counted */
    ZEROS,
    OLD,     /* what it was when remember() was called */
    DOUBLED, /* twice it: what another unit would hold */
    HOLLOW,  /* without the idle state's */
    INVALID  /* IOReport's invalid value in one state */
};
static const int NOTHING[] = {ZEROS, INVALID}; /* the readings that tell nothing */
#define SECOND 24000000ll /* ticks of the Mach clock on Apple silicon */
#define TENTH (SECOND / 10)
#define UPTIME (1000 * SECOND)

static uint64_t g_now;
static uint64_t g_sampling; /* how long the library takes over a sample */
static uint32_t g_numer, g_denom;
static bool g_no_timebase;
static CFDictionaryRef g_listed[CHANNELS]; /* a sample's channels, told apart by address */
static CFStringRef g_name[CHANNELS];
static int g_channels;
static int32_t g_states;
static int64_t g_residency[CHANNELS][STATES];
static int64_t g_old[CHANNELS][STATES];
static int64_t g_first[CHANNELS][STATES]; /* what the channels were opened with */
static int g_reading;
static int g_only = -1; /* the one channel `g_reading` applies to; every channel when negative */
static bool g_no_sample;

static uint64_t fake_clock(void)
{
    return g_now;
}

static kern_return_t fake_timebase(mach_timebase_info_t info)
{
    info->numer = g_numer;
    info->denom = g_denom;
    return g_no_timebase ? KERN_FAILURE : KERN_SUCCESS;
}

static int listed(CFDictionaryRef channel)
{
    for (int i = 0; i < CHANNELS; ++i)
        if (channel == g_listed[i]) return i;
    assert(!"a channel of the scripted sample");
    return 0;
}

static CFDictionaryRef fake_samples(CFTypeRef subscription, CFMutableDictionaryRef channels, CFTypeRef options)
{
    (void)subscription, (void)channels, (void)options;
    g_now += g_sampling;
    if (g_no_sample) return NULL;
    const void* key = CFSTR("IOReportChannels");
    const void* value = CFArrayCreate(NULL, (const void**)g_listed, g_channels, &kCFTypeArrayCallBacks);
    CFDictionaryRef sample =
        CFDictionaryCreate(NULL, &key, &value, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFRelease(value);
    return sample;
}

static CFStringRef fake_channel_name(CFDictionaryRef channel)
{
    return g_name[listed(channel)];
}

static int32_t fake_state_count(CFDictionaryRef channel)
{
    (void)channel;
    return g_states;
}

static CFStringRef fake_state_name(CFDictionaryRef channel, int32_t state)
{
    (void)channel;
    return state == IDLE ? CFSTR("IDLE") : state == P1 ? CFSTR("P1") : CFSTR("P2");
}

static int64_t fake_state_residency(CFDictionaryRef channel, int32_t state)
{
    const int index = listed(channel);
    const int64_t counted = g_residency[index][state];
    const int reading = g_only < 0 || g_only == index ? g_reading : AS_COUNTED;
    if (reading == ZEROS) return 0;
    if (reading == OLD) return g_old[index][state];
    if (reading == DOUBLED) return counted * 2;
    if (reading == HOLLOW && state == IDLE) return 0;
    if (reading == INVALID && state == P2) return INT64_MIN;
    return counted;
}

/* The clock stands `uptime` after boot, the counters started `late` after
 * the clock, and `numer / denom` residency ticks pass in each tick of the
 * clock: half of the time idle, a quarter in each performance state. */
static void boot_at(int64_t uptime, int64_t late, int64_t numer, int64_t denom)
{
    g_now = (uint64_t)uptime;
    g_sampling = 0;
    g_numer = 125;
    g_denom = 3;
    g_no_timebase = false;
    g_states = STATES;
    g_reading = AS_COUNTED;
    g_only = -1;
    g_no_sample = false;
    for (int i = 0; i < CHANNELS; ++i)
    {
        g_residency[i][IDLE] = (uptime - late) / 2 * numer / denom;
        g_residency[i][P1] = g_residency[i][P2] = (uptime - late) / 4 * numer / denom;
    }
    memcpy(g_first, g_residency, sizeof g_first);
}

static void boot(int64_t numer, int64_t denom)
{
    boot_at(UPTIME, 0, numer, denom);
}

/* A tenth of a second passes with every channel in `state`. */
static void run(int state, int64_t numer, int64_t denom)
{
    g_now += TENTH;
    for (int i = 0; i < CHANNELS; ++i) g_residency[i][state] += TENTH * numer / denom;
}

/* Keeps the residency counted so far as the old reading, and lets a second pass. */
static void remember(void)
{
    memcpy(g_old, g_residency, sizeof g_old);
    for (int i = 0; i < 10; ++i) run(P2, 1, 1);
}

/* The GPU's subscription, described from the scripted reading as
 * open_channels describes a real one. */
static ovpc_ioreport* gpu(void)
{
    g_channels = 1;
    g_name[0] = CFSTR("GPUPH");
    ovpc_ioreport* r = (ovpc_ioreport*)calloc(1, sizeof *r);
    assert(r);
    r->kind = OVPC_IOREPORT_GPU;
    r->outputs = 1;
    CFDictionaryRef sample = fake_samples(NULL, NULL, NULL);
    assert(sample && begin(r, sample));
    CFRelease(sample);
    return r;
}

/* The channels of `count` clusters, one logical CPU each: for every cluster
 * the states it ran in, then the states requested of it. The device tree
 * places the cores of a real one, so these are put together by hand. */
static ovpc_ioreport* clusters(int count)
{
    static const char* const names[CHANNELS] = {"ECPM", "ECPU", "PCPM", "PCPU"};
    g_channels = 2 * count;
    ovpc_ioreport* r = (ovpc_ioreport*)calloc(1, sizeof *r);
    assert(r && count >= 1 && 2 * count <= CHANNELS);
    r->kind = OVPC_IOREPORT_CPU;
    r->outputs = count;
    r->channel_count = 2 * count;
    r->channels = (channel_state*)calloc((size_t)r->channel_count, sizeof *r->channels);
    r->output_channel = (int*)calloc((size_t)count, sizeof *r->output_channel);
    r->current = calloc((size_t)r->channel_count, sizeof *r->current);
    assert(r->channels && r->output_channel && r->current);
    for (int i = 0; i < r->channel_count; ++i)
    {
        channel_state* c = &r->channels[i];
        g_name[i] = CFStringCreateWithCString(NULL, names[i], kCFStringEncodingASCII);
        c->name = g_name[i];
        c->states = STATES;
        c->map[IDLE] = -1;
        c->map[P1] = 0;
        c->map[P2] = 1;
        c->table = &g_tables[TABLE_PCPU];
        c->type = i < 2 ? 'E' : 'P';
        c->hardware = i % 2 == 0;
        c->asked = c->hardware ? i + 1 : -1;
        if (c->hardware) r->output_channel[i / 2] = i;
        for (int b = 0; b < OVPC_IOREPORT_BASELINES; ++b)
        {
            for (int k = 0; k < STATES; ++k) c->previous[b][k] = fake_state_residency(g_listed[i], k);
            c->seeded[b] = true;
        }
    }
    start(r);
    return r;
}

static double g_mhz[CHANNELS], g_share[CHANNELS];

static bool read_from(ovpc_ioreport* r, int baseline)
{
    for (int i = 0; i < CHANNELS; ++i) g_mhz[i] = g_share[i] = -1.0;
    return ovpc_ioreport_read(r, baseline, g_mhz, g_share);
}

/* Whether every channel, or none, has a start for `baseline`. */
static bool all_seeded(const ovpc_ioreport* r, int baseline)
{
    for (int i = 0; i < r->channel_count; ++i)
        if (!r->channels[i].seeded[baseline]) return false;
    return true;
}

static bool none_seeded(const ovpc_ioreport* r, int baseline)
{
    for (int i = 0; i < r->channel_count; ++i)
        if (r->channels[i].seeded[baseline]) return false;
    return true;
}

/* An interval of one output: its clock and the share of it that was active;
 * NAN for one that has none. */
static bool is(int output, double mhz, double share)
{
    return (isnan(mhz) ? isnan(g_mhz[output]) : fabs(g_mhz[output] - mhz) < 1e-9) &&
           (isnan(share) ? isnan(g_share[output]) : g_share[output] == share);
}

static void counted_in_ticks(void)
{
    /* The first interval tells the unit: it holds the time that passed. */
    boot(1, 1);
    ovpc_ioreport* r = gpu();
    assert(r->unit == 0 && all_seeded(r, 0) && all_seeded(r, 1));
    run(P2, 1, 1);
    assert(read_from(r, 0) && r->unit == 1 && is(0, 800.0, 1.0));
    run(IDLE, 1, 1);
    run(P1, 1, 1);
    assert(read_from(r, 0) && is(0, 400.0, 0.5));
    run(IDLE, 1, 1);
    assert(read_from(r, 0) && is(0, NAN, 0.0));

    /* A sample the library could not take: the interval stays open, and the
     * next reading closes all of it, half a second and a tenth. */
    for (int i = 0; i < 5; ++i) run(P1, 1, 1);
    g_no_sample = true;
    assert(!read_from(r, 0) && all_seeded(r, 0));
    g_no_sample = false;
    run(P2, 1, 1);
    assert(read_from(r, 0) && is(0, (5 * 400.0 + 800.0) / 6, 1.0));

    /* So is the reading the interval started from, given again: when the
     * counters have caught up, the interval holds all the seconds since. */
    for (int times = 1; times <= 3; ++times)
    {
        for (int i = 0; i < times; ++i)
        {
            g_now += SECOND;
            assert(!read_from(r, 0) && all_seeded(r, 0) && all_seeded(r, 1));
        }
        g_now += SECOND;
        g_residency[0][P2] += (times + 1) * SECOND;
        assert(read_from(r, 0) && is(0, 800.0, 1.0));
    }

    /* Within ten milliseconds of the last reading the counters may not have
     * moved, as when a recording starts where another stopped. That is a
     * start all the same, and the next reading closes the interval from it. */
    for (int apart = 0; apart <= 9; apart += 9)
    {
        g_now += TENTH / 100 * apart;
        ovpc_ioreport_reset(r, 0);
        assert(all_seeded(r, 0));
        run(P1, 1, 1);
        assert(read_from(r, 0) && is(0, 400.0, 1.0));
    }
    /* What counts is the time between the two readings, not across them:
     * each takes two milliseconds here, and seven lie between them. */
    g_sampling = TENTH / 100 * 2;
    run(P1, 1, 1);
    assert(read_from(r, 0) && is(0, 400.0, 1.0));
    g_now += TENTH / 100 * 7;
    ovpc_ioreport_reset(r, 0);
    assert(all_seeded(r, 0));
    g_sampling = 0;
    run(P1, 1, 1);
    assert(read_from(r, 0) && is(0, 400.0, 1.0));
    /* Ten milliseconds apart it is the reading given again, and no start. */
    g_now += TENTH / 10;
    ovpc_ioreport_reset(r, 0);
    assert(none_seeded(r, 0));
    run(P1, 1, 1);
    assert(!read_from(r, 0) && all_seeded(r, 0));
    run(P1, 1, 1);
    assert(read_from(r, 0) && is(0, 400.0, 1.0));

    /* A reading that tells nothing, zeros or IOReport's invalid value, is as
     * good as none, however often it comes: the next reading closes all of
     * the interval, and no value reaches back to boot. */
    for (int n = 0; n < 2; ++n)
    {
        for (int times = 1; times <= 3; ++times)
        {
            for (int i = 0; i < times; ++i)
            {
                run(P1, 1, 1);
                g_reading = NOTHING[n];
                assert(!read_from(r, 0) && all_seeded(r, 0) && all_seeded(r, 1));
                g_reading = AS_COUNTED;
            }
            run(P2, 1, 1);
            assert(read_from(r, 0) && is(0, (times * 400.0 + 800.0) / (times + 1), 1.0));
        }
    }

    /* An old reading given again goes backwards and is dropped. Given twice,
     * the second is taken as a start, and the interval from it holds a second
     * more residency than the tenth of a second that passed: the limit drops
     * it. That holds however often it happens. */
    for (int times = 0; times < 5; ++times)
    {
        remember();
        assert(read_from(r, 0) && is(0, 800.0, 1.0));
        g_reading = OLD;
        run(P2, 1, 1);
        assert(!read_from(r, 0) && none_seeded(r, 0));
        run(P2, 1, 1);
        assert(!read_from(r, 0) && all_seeded(r, 0));
        g_reading = AS_COUNTED;
        run(P2, 1, 1);
        assert(!read_from(r, 0) && none_seeded(r, 0) && r->unit == 1);
        run(P2, 1, 1);
        assert(!read_from(r, 0) && all_seeded(r, 0));
        run(P2, 1, 1);
        assert(read_from(r, 0) && is(0, 800.0, 1.0));
    }

    /* The most an interval can hold is the time that passed, half as much
     * again, and a tenth of a second: a quarter of a second here. */
    g_now += TENTH;
    g_residency[0][P2] += TENTH / 2 * 5;
    assert(read_from(r, 0) && is(0, 800.0, 1.0));
    g_now += TENTH;
    g_residency[0][P2] += TENTH / 2 * 5 + 1;
    assert(!read_from(r, 0) && none_seeded(r, 0));
    run(P2, 1, 1);
    assert(!read_from(r, 0) && all_seeded(r, 0));

    /* The time that passed runs from before the start was read to after
     * this reading was: here each read takes a hundredth of a second, so
     * 0.12 s passed and the interval may hold 0.28 s. */
    g_sampling = TENTH / 10;
    run(P2, 1, 1);
    assert(read_from(r, 0) && is(0, 800.0, 1.0));
    g_now += TENTH;
    g_residency[0][P2] += TENTH / 100 * 270;
    assert(read_from(r, 0) && is(0, 800.0, 1.0));
    g_sampling = 0;

    /* The unit is settled once. A later reading that would tell another one
     * does not take the limit away: it is dropped by it. */
    run(P2, 1, 1);
    g_reading = DOUBLED;
    assert(!read_from(r, 0) && r->unit == 1 && none_seeded(r, 0));
    g_reading = AS_COUNTED;
    run(P2, 1, 1);
    assert(!read_from(r, 0) && all_seeded(r, 0));

    /* A start that could not be read is no start: the next reading only
     * starts an interval. One that was read leaves out what came before.
     * Neither touches the other baseline. */
    for (int n = -1; n < 2; ++n)
    {
        run(P1, 1, 1);
        g_no_sample = n < 0;
        g_reading = n < 0 ? AS_COUNTED : NOTHING[n];
        ovpc_ioreport_reset(r, 0);
        g_no_sample = false;
        g_reading = AS_COUNTED;
        assert(none_seeded(r, 0) && all_seeded(r, 1));
        run(P2, 1, 1);
        assert(!read_from(r, 0) && all_seeded(r, 0));
        run(P2, 1, 1);
        assert(read_from(r, 0) && is(0, 800.0, 1.0));
    }
    run(P1, 1, 1);
    ovpc_ioreport_reset(r, 0);
    assert(all_seeded(r, 0));
    run(P2, 1, 1);
    assert(read_from(r, 0) && is(0, 800.0, 1.0));

    /* The other baseline was read from none of this: its interval began when
     * the channels were opened. */
    const int64_t first = g_residency[0][P1] - g_first[0][P1], second = g_residency[0][P2] - g_first[0][P2];
    const int64_t all = g_residency[0][IDLE] - g_first[0][IDLE] + first + second;
    assert(read_from(r, 1) && g_share[0] == (double)(first + second) / (double)all);
    assert(fabs(g_mhz[0] - (400.0 * (double)first + 800.0 * (double)second) / (double)(first + second)) < 1e-9);
    /* And a reading of it that tells nothing leaves the first one alone. */
    run(P2, 1, 1);
    g_reading = ZEROS;
    assert(!read_from(r, 1) && all_seeded(r, 0) && all_seeded(r, 1));
    g_no_sample = true;
    ovpc_ioreport_reset(r, 1);
    g_no_sample = false;
    g_reading = AS_COUNTED;
    assert(all_seeded(r, 0) && none_seeded(r, 1));
    run(P2, 1, 1);
    assert(read_from(r, 0) && is(0, 800.0, 1.0));

    /* Channels that stop matching their layout are not guessed at again. */
    assert(ovpc_ioreport_usable(r));
    g_states = STATES - 1;
    run(P2, 1, 1);
    assert(!read_from(r, 0) && !ovpc_ioreport_usable(r));
    g_states = STATES;
    run(P2, 1, 1);
    assert(!read_from(r, 0) && !read_from(r, 1) && !ovpc_ioreport_usable(r));
    ovpc_ioreport_close(r);
}

static void counted_in_another_unit(void)
{
    /* Twice the clock's ticks, and nanoseconds. The first reading does not
     * hold the time since boot, and the first interval does not hold the
     * time that passed: there is no limit from then on, and the interval is
     * reported. */
    static const int64_t units[][2] = {{2, 1}, {125, 3}};
    for (int u = 0; u < 2; ++u)
    {
        const int64_t numer = units[u][0], denom = units[u][1];
        boot(numer, denom);
        ovpc_ioreport* r = gpu();
        assert(r->unit == 0 && all_seeded(r, 0) && all_seeded(r, 1));
        /* An interval is asked only from a start: after one that could not
         * be read, the next reading is the start. */
        g_no_sample = true;
        ovpc_ioreport_reset(r, 0);
        g_no_sample = false;
        run(P2, numer, denom);
        assert(!read_from(r, 0) && r->unit == 0 && all_seeded(r, 0));
        for (int i = 0; i < 20; ++i) run(P2, numer, denom);
        assert(read_from(r, 0) && r->unit == -1 && is(0, 800.0, 1.0));
        run(P1, numer, denom);
        assert(read_from(r, 0) && is(0, 400.0, 1.0));
        /* A reading of zeros is as good as none here too. */
        for (int i = 0; i < 2; ++i)
        {
            run(P1, numer, denom);
            g_reading = ZEROS;
            assert(!read_from(r, 0) && all_seeded(r, 0));
            g_reading = AS_COUNTED;
        }
        run(P2, numer, denom);
        assert(read_from(r, 0) && r->unit == -1 && is(0, (2 * 400.0 + 800.0) / 3, 1.0));
        /* Settled, the unit stays what it is whatever a later interval holds. */
        run(P2, 1, 1);
        assert(read_from(r, 0) && r->unit == -1 && is(0, 800.0, 1.0));
        /* The other baseline closes its first interval without a limit as well. */
        assert(read_from(r, 1) && g_share[0] == 1.0);
        ovpc_ioreport_close(r);
    }
    /* Ticks of another clock cannot be compared with this one's, nor can
     * those of a clock that does not say what it counts. */
    static const uint32_t clocks[][2] = {{1, 1}, {125, 1}, {1, 3}, {125, 3}};
    for (int c = 0; c < 4; ++c)
    {
        boot(1, 1);
        g_numer = clocks[c][0];
        g_denom = clocks[c][1];
        g_no_timebase = c == 3;
        ovpc_ioreport* r = gpu();
        assert(r->unit == -1);
        ovpc_ioreport_close(r);
    }
}

static void soon_after_boot(void)
{
    /* The counters start some seconds after the clock: twenty seconds after
     * boot a channel holds seven, not the time since boot. The first
     * interval tells that it counts the clock's ticks all the same. */
    boot_at(20 * SECOND, 13 * SECOND, 1, 1);
    ovpc_ioreport* r = gpu();
    assert(r->unit == 0 && all_seeded(r, 0) && all_seeded(r, 1));
    run(P2, 1, 1);
    assert(read_from(r, 0) && r->unit == 1 && is(0, 800.0, 1.0));
    /* So the limit holds: an old reading taken as a start yields no value. */
    remember();
    assert(read_from(r, 0) && is(0, 800.0, 1.0));
    g_reading = OLD;
    for (int i = 0; i < 2; ++i)
    {
        run(P2, 1, 1);
        assert(!read_from(r, 0));
    }
    g_reading = AS_COUNTED;
    run(P2, 1, 1);
    assert(!read_from(r, 0) && none_seeded(r, 0));
    ovpc_ioreport_close(r);

    /* An interval too short to weigh against the reads tells nothing yet. */
    boot_at(20 * SECOND, 13 * SECOND, 1, 1);
    r = gpu();
    g_now += TENTH / 20;
    g_residency[0][P2] += TENTH / 20;
    assert(read_from(r, 0) && r->unit == 0 && is(0, 800.0, 1.0));
    run(P2, 1, 1);
    assert(read_from(r, 0) && r->unit == 1 && is(0, 800.0, 1.0));
    ovpc_ioreport_close(r);

    /* Until the unit is told the limit applies: here the start is a second
     * old and the interval too short to tell. */
    boot_at(20 * SECOND, 13 * SECOND, 1, 1);
    remember();
    g_reading = OLD;
    r = gpu();
    g_reading = AS_COUNTED;
    g_now += TENTH / 20;
    g_residency[0][P2] += TENTH / 20;
    assert(!read_from(r, 0) && r->unit == 0 && none_seeded(r, 0));
    ovpc_ioreport_close(r);

    /* A reading takes time itself, and a recording may start milliseconds
     * after the channels were opened. What counts is the time between the
     * two readings, here four milliseconds, not the twelve across them: too
     * short to tell, and no sign of another unit. */
    boot_at(20 * SECOND, 13 * SECOND, 1, 1);
    r = gpu();
    g_sampling = TENTH / 100 * 8;
    g_now += TENTH / 100 * 4;
    g_residency[0][P2] += TENTH / 100 * 4;
    ovpc_ioreport_reset(r, 0);
    assert(r->unit == 0 && all_seeded(r, 0));
    /* Nor does the time the start itself took count. */
    g_sampling = 0;
    g_now += TENTH / 100 * 4;
    g_residency[0][P2] += TENTH / 100 * 4;
    ovpc_ioreport_reset(r, 0);
    assert(r->unit == 0 && all_seeded(r, 0));
    g_sampling = TENTH / 100 * 8;
    /* Readings that take long still tell, when enough time lies between
     * them: 50 ms here, 58 across them, and a gain of 80 is within a half of
     * the longer. */
    g_now += TENTH / 2;
    g_residency[0][P2] += TENTH / 100 * 80;
    assert(read_from(r, 0) && r->unit == 1 && is(0, 800.0, 1.0));
    g_sampling = 0;
    ovpc_ioreport_close(r);

    /* Each baseline's interval is its own. The sampler has no start and then
     * reads five milliseconds apart, which tells nothing; the first query, a
     * tenth of a second after the channels were opened, tells. */
    for (int sampled = 0; sampled < 2; ++sampled)
    {
        boot_at(20 * SECOND, 13 * SECOND, 1, 1);
        r = gpu();
        g_no_sample = true;
        ovpc_ioreport_reset(r, 0);
        g_no_sample = false;
        run(P2, 1, 1);
        for (int i = 0; sampled && i < 3; ++i)
        {
            assert(read_from(r, 0) == (i > 0) && r->unit == 0);
            g_now += TENTH / 20;
            g_residency[0][P2] += TENTH / 20;
        }
        assert(read_from(r, 1) && r->unit == 1 && is(0, 800.0, 1.0));
        ovpc_ioreport_close(r);
    }

    /* Nor does one reading that is off at the end of the first interval:
     * twice what was counted is neither the time that passed nor the time
     * since boot, but the start held the time since boot. The limit drops
     * it, and the next interval between two readings as counted tells. */
    boot(1, 1);
    r = gpu();
    run(P2, 1, 1);
    g_reading = DOUBLED;
    assert(!read_from(r, 0) && r->unit == 0 && none_seeded(r, 0));
    g_reading = AS_COUNTED;
    run(P2, 1, 1);
    assert(!read_from(r, 0) && r->unit == 0 && all_seeded(r, 0));
    run(P2, 1, 1);
    assert(read_from(r, 0) && r->unit == 1 && is(0, 800.0, 1.0));
    /* The same on the baseline of queries, which had not been read yet. */
    run(P2, 1, 1);
    g_reading = DOUBLED;
    assert(!read_from(r, 1) && r->unit == 1 && none_seeded(r, 1));
    g_reading = AS_COUNTED;
    ovpc_ioreport_close(r);

    /* The start is asked about the time it was read at, not about this
     * reading's: it held the time since boot then, and would not hold it
     * twenty seconds later. */
    boot_at(20 * SECOND, 96 * TENTH, 1, 1);
    r = gpu();
    g_now += 20 * SECOND;
    g_residency[0][P2] += 20 * SECOND;
    g_reading = DOUBLED;
    assert(!read_from(r, 0) && r->unit == 0 && none_seeded(r, 0));
    g_reading = AS_COUNTED;
    ovpc_ioreport_close(r);

    /* Each baseline's start is its own. Opened soon after boot, neither
     * holds the time since boot. Forty seconds later one of them starts anew
     * from a reading as counted, which does: a reading that is off then
     * settles nothing, whatever the other baseline started from. */
    for (int baseline = 0; baseline < OVPC_IOREPORT_BASELINES; ++baseline)
    {
        boot_at(20 * SECOND, 13 * SECOND, 1, 1);
        r = gpu();
        for (int i = 0; i < 400; ++i) run(P2, 1, 1);
        g_no_sample = true;
        ovpc_ioreport_reset(r, baseline);
        g_no_sample = false;
        assert(!read_from(r, baseline) && r->unit == 0 && all_seeded(r, baseline));
        run(IDLE, 1, 1);
        g_reading = DOUBLED;
        assert(!read_from(r, baseline) && r->unit == 0);
        g_reading = AS_COUNTED;
        ovpc_ioreport_close(r);
    }

    /* A first reading that is off settles nothing: twice what was counted,
     * or without one state's residency. The interval from it is dropped, and
     * the first interval between two readings as counted tells the unit. */
    for (int reading = DOUBLED; reading <= HOLLOW; ++reading)
    {
        boot(1, 1);
        if (reading == HOLLOW) g_residency[0][P2] -= UPTIME / 8; /* less than half is left without the idle state */
        g_reading = reading;
        r = gpu();
        g_reading = AS_COUNTED;
        if (reading == HOLLOW) g_residency[0][P2] += UPTIME / 8;
        assert(r->unit == 0 && all_seeded(r, 0));
        run(P2, 1, 1);
        assert(!read_from(r, 0) && r->unit == 0 && none_seeded(r, 0));
        run(P2, 1, 1);
        assert(!read_from(r, 0) && r->unit == 0 && all_seeded(r, 0));
        run(P2, 1, 1);
        assert(read_from(r, 0) && r->unit == 1 && is(0, 800.0, 1.0));
        ovpc_ioreport_close(r);
    }
}

static void first_reading_tells_nothing(void)
{
    for (int n = 0; n < 2; ++n)
    {
        boot(1, 1);
        g_reading = NOTHING[n];
        ovpc_ioreport* r = gpu();
        g_reading = AS_COUNTED;
        /* Nothing is known of the unit, and neither baseline is a start. */
        assert(r->unit == 0 && none_seeded(r, 0) && none_seeded(r, 1));
        run(P2, 1, 1);
        assert(!read_from(r, 0) && r->unit == 0 && all_seeded(r, 0) && none_seeded(r, 1));
        run(P2, 1, 1);
        assert(read_from(r, 0) && r->unit == 1 && is(0, 800.0, 1.0));
        assert(!read_from(r, 1) && all_seeded(r, 1));
        run(P1, 1, 1);
        assert(read_from(r, 1) && is(0, 400.0, 1.0));
        ovpc_ioreport_close(r);
    }
}

static void first_reading_is_old(void)
{
    /* The reading the channels are opened with is a second behind: the
     * interval from it holds more than the time since it was read, for the
     * sampler and for queries. */
    boot(1, 1);
    remember();
    g_reading = OLD;
    ovpc_ioreport* r = gpu();
    g_reading = AS_COUNTED;
    assert(r->unit == 0 && all_seeded(r, 0) && all_seeded(r, 1));
    for (int baseline = 0; baseline < OVPC_IOREPORT_BASELINES; ++baseline)
    {
        run(P2, 1, 1);
        assert(!read_from(r, baseline) && r->unit == baseline && none_seeded(r, baseline));
        run(P2, 1, 1);
        assert(!read_from(r, baseline) && all_seeded(r, baseline));
        run(P2, 1, 1);
        assert(read_from(r, baseline) && is(0, 800.0, 1.0));
    }
    ovpc_ioreport_close(r);
}

/* A tenth of a second in which each cluster counts a tenth of it at P1 and
 * is asked for P2 throughout: 760 MHz. */
static void run_clusters(int64_t numer, int64_t denom)
{
    g_now += TENTH;
    for (int i = 0; i < CHANNELS; i += 2)
    {
        g_residency[i][P1] += TENTH / 10 * numer / denom;
        g_residency[i + 1][P2] += TENTH * numer / denom;
    }
}

static void cluster_channels(void)
{
    /* A hardware channel leaves the time in the highest states out: since
     * boot it holds three tenths of the time here. The channel of the
     * requested states holds all of it, and that one tells the unit. */
    for (int unit = 1; unit <= 2; ++unit)
    {
        boot(1, 1);
        for (int i = 0; i < CHANNELS; i += 2)
            for (int k = 0; k < STATES; ++k)
            {
                g_residency[i][k] = UPTIME / 10;
                g_residency[i + 1][k] *= unit;
            }
        ovpc_ioreport* r = clusters(2);
        assert(r->unit == 0 && all_seeded(r, 0) && all_seeded(r, 1));
        /* What a cluster counted, and the rest from the highest state requested. */
        run_clusters(unit, 1);
        assert(read_from(r, 0) && r->unit == (unit == 1 ? 1 : -1) && is(0, 760.0, 1.0) && is(1, 760.0, 1.0));

        /* A reading that holds nothing for one cluster, in the states it ran
         * in or in those requested of it, is no start for that cluster. The
         * other is read as ever, and no value of the first reaches back to
         * boot, with a limit or without. */
        for (int channel = 2; channel <= 3; ++channel)
        {
            for (int times = 1; times <= 2; ++times)
            {
                for (int i = 0; i < times; ++i)
                {
                    run_clusters(unit, 1);
                    g_reading = ZEROS;
                    g_only = channel;
                    assert(read_from(r, 0) && is(0, 760.0, 1.0) && is(1, NAN, NAN));
                    g_reading = AS_COUNTED;
                    g_only = -1;
                    assert(r->channels[0].seeded[0] && r->channels[1].seeded[0]);
                    assert(!r->channels[2].seeded[0] && !r->channels[3].seeded[0] && all_seeded(r, 1));
                }
                run_clusters(unit, 1);
                assert(read_from(r, 0) && is(0, 760.0, 1.0) && is(1, NAN, NAN) && all_seeded(r, 0));
                run_clusters(unit, 1);
                assert(read_from(r, 0) && is(0, 760.0, 1.0) && is(1, 760.0, 1.0));
            }
        }
        /* At the start of a recording too. */
        run_clusters(unit, 1);
        g_reading = ZEROS;
        g_only = 2;
        ovpc_ioreport_reset(r, 0);
        g_reading = AS_COUNTED;
        g_only = -1;
        assert(r->channels[0].seeded[0] && r->channels[1].seeded[0] && !r->channels[2].seeded[0] &&
               !r->channels[3].seeded[0]);
        run_clusters(unit, 1);
        assert(read_from(r, 0) && is(0, 760.0, 1.0) && is(1, NAN, NAN) && all_seeded(r, 0));

        /* Nothing in any channel of requested states: as good as no reading. */
        run_clusters(unit, 1);
        g_reading = ZEROS;
        assert(!read_from(r, 0) && all_seeded(r, 0));
        g_reading = AS_COUNTED;
        run_clusters(unit, 1);
        assert(read_from(r, 0) && is(0, 760.0, 1.0) && is(1, 760.0, 1.0));
        ovpc_ioreport_close(r);
    }

    /* One cluster's interval says another unit while the other has no start
     * to say anything from, whichever of the two comes first: another unit
     * it is. */
    ovpc_ioreport* r = NULL;
    for (int untold = 1; untold <= 3; untold += 2)
    {
        boot(2, 1);
        g_reading = ZEROS;
        g_only = untold;
        r = clusters(2);
        g_reading = AS_COUNTED;
        g_only = -1;
        assert(r->unit == 0 && r->channels[4 - untold].seeded[0] && !r->channels[untold].seeded[0]);
        run_clusters(2, 1);
        assert(read_from(r, 0) && r->unit == -1 && is(untold == 1 ? 1 : 0, 760.0, 1.0) && is(untold == 1 ? 0 : 1, NAN, NAN));
        if (untold == 1) ovpc_ioreport_close(r);
    }
    /* A start that could not be read is none for any cluster. */
    g_no_sample = true;
    ovpc_ioreport_reset(r, 0);
    g_no_sample = false;
    assert(none_seeded(r, 0) && r->channels[0].seeded[1] && r->channels[1].seeded[1]);
    ovpc_ioreport_close(r);

    /* One cluster counts the clock's ticks and the other something else,
     * whichever comes first: no comparison then. A cluster that holds the
     * time since boot does not speak for the other. */
    for (int other = 1; other <= 3; other += 2)
    {
        boot(1, 1);
        for (int k = 0; k < STATES; ++k) g_residency[other][k] *= 2;
        r = clusters(2);
        assert(r->unit == 0);
        g_now += TENTH;
        for (int i = 1; i < CHANNELS; i += 2) g_residency[i][P2] += i == other ? 2 * TENTH : TENTH;
        (void)read_from(r, 0);
        assert(r->unit == -1);
        ovpc_ioreport_close(r);
    }

    /* A reading that holds nothing for one cluster is a reading for the
     * other: the time that passed runs from it. Here the other cluster then
     * gains three tenths of a second in one. */
    boot(1, 1);
    r = clusters(2);
    run_clusters(1, 1);
    assert(read_from(r, 0) && r->unit == 1);
    run_clusters(1, 1);
    g_reading = ZEROS;
    g_only = 2;
    assert(read_from(r, 0) && is(0, 760.0, 1.0) && is(1, NAN, NAN));
    g_reading = AS_COUNTED;
    g_only = -1;
    run_clusters(1, 1);
    g_residency[1][P2] += 2 * TENTH;
    assert(!read_from(r, 0) && !r->channels[0].seeded[0] && !r->channels[1].seeded[0]);
    ovpc_ioreport_close(r);

    /* The limit holds for the requested states too. */
    boot(1, 1);
    r = clusters(1);
    remember();
    assert(read_from(r, 0) && is(0, 800.0, 1.0));
    g_reading = OLD;
    for (int i = 0; i < 2; ++i)
    {
        run(P2, 1, 1);
        assert(!read_from(r, 0));
    }
    g_reading = AS_COUNTED;
    run(P2, 1, 1);
    assert(!read_from(r, 0) && none_seeded(r, 0));
    ovpc_ioreport_close(r);

    /* Opened with nothing for one cluster: that cluster has no start. With
     * nothing in the requested states of any, nothing is known of the unit. */
    boot(1, 1);
    g_reading = ZEROS;
    g_only = 2;
    r = clusters(2);
    g_reading = AS_COUNTED;
    g_only = -1;
    for (int b = 0; b < OVPC_IOREPORT_BASELINES; ++b)
        assert(r->channels[0].seeded[b] && r->channels[1].seeded[b] && !r->channels[2].seeded[b] &&
               !r->channels[3].seeded[b]);
    assert(r->unit == 0);
    ovpc_ioreport_close(r);
    boot(1, 1);
    for (int i = 1; i < CHANNELS; i += 2)
        for (int k = 0; k < STATES; ++k) g_residency[i][k] = 0;
    r = clusters(2);
    assert(r->unit == 0 && none_seeded(r, 0) && none_seeded(r, 1));
    ovpc_ioreport_close(r);
}

int main(void)
{
    for (int i = 0; i < CHANNELS; ++i)
    {
        g_listed[i] = CFDictionaryCreateMutable(NULL, 0, &kCFTypeDictionaryKeyCallBacks,
                                                &kCFTypeDictionaryValueCallBacks);
        assert(g_listed[i]);
    }
    g_api.create_samples = fake_samples;
    g_api.channel_name = fake_channel_name;
    g_api.state_count = fake_state_count;
    g_api.state_name = fake_state_name;
    g_api.state_residency = fake_state_residency;
    g_tables[TABLE_GPU] = g_tables[TABLE_PCPU] = (dvfs_table){2, {400.0, 800.0}};
    counted_in_ticks();
    counted_in_another_unit();
    soon_after_boot();
    first_reading_tells_nothing();
    first_reading_is_old();
    cluster_channels();
    puts("macos_ioreport_readings: ok");
    return 0;
}
#endif
