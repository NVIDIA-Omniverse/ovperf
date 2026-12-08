/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Apple GPU sources for macOS, used by ovpc_gpu.c in place of NVML.
 *
 * - Utilization and clock: the GPU's performance-state residency from
 *   IOReport (ovpc_ioreport_macos.c). Utilization is the share of an interval
 *   the GPU spent in a powered state, its active residency.
 * - Memory in use: the "PerformanceStatistics" each IOAccelerator publishes
 *   in the IORegistry, readable by any user.
 * - This process's GPU memory: its task ledger.
 *
 * The same statistics carry a "Device Utilization %". It is not used: a read
 * returns the unweighted mean of the values the driver published since the
 * previous read by any process, and zero when it published none. On an M3 Pro
 * the driver publishes every 8 ms under load and every 60 ms to 0.6 s when
 * idle, so a load that is busy 30% of the time (47% with the desktop's own
 * work) read 37% at 50 ms intervals, 41% at 100 ms, 65% at 500 ms and 94% at
 * one second, and a second reader left the first with zeros. The series
 * carry NVML-like names but not NVML definitions.
 */
/* Everything below is macOS only. Elsewhere the file compiles to nothing, so a
 * build that takes every source in this directory still links. */
#ifdef __APPLE__
#include "ovpc_internal.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <mach/mach.h>
#include <math.h>
#include <stddef.h>
#include <time.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static io_object_t service_of(const ovpc_gpu_device* device)
{
    return (io_object_t)(uintptr_t)device->handle;
}

static double monotonic_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* A dictionary entry as a signed integer; false when absent or not a number. */
static bool number(CFDictionaryRef dictionary, CFStringRef key, long long* value)
{
    const void* entry = CFDictionaryGetValue(dictionary, key);
    return entry && CFGetTypeID(entry) == CFNumberGetTypeID() &&
        CFNumberGetValue((CFNumberRef)entry, kCFNumberLongLongType, value);
}

static CFDictionaryRef copy_statistics(io_object_t service)
{
    CFTypeRef statistics = IORegistryEntryCreateCFProperty(service, CFSTR("PerformanceStatistics"),
                                                           kCFAllocatorDefault, 0);
    if (statistics && CFGetTypeID(statistics) != CFDictionaryGetTypeID())
    {
        CFRelease(statistics);
        statistics = NULL;
    }
    return (CFDictionaryRef)statistics;
}

/* The marketing name ("Apple M3 Pro") when the accelerator publishes one,
 * otherwise its driver class. */
static void describe(io_object_t service, char* name, size_t cap)
{
    name[0] = '\0';
    CFTypeRef model = IORegistryEntryCreateCFProperty(service, CFSTR("model"), kCFAllocatorDefault, 0);
    if (model && CFGetTypeID(model) == CFStringGetTypeID())
        CFStringGetCString((CFStringRef)model, name, (CFIndex)cap, kCFStringEncodingUTF8);
    else if (model && CFGetTypeID(model) == CFDataGetTypeID())
        snprintf(name, cap, "%.*s", (int)CFDataGetLength((CFDataRef)model),
                 (const char*)CFDataGetBytePtr((CFDataRef)model));
    if (model) CFRelease(model);
    if (!name[0])
    {
        io_name_t driver_class;
        if (IOObjectGetClass(service, driver_class) == KERN_SUCCESS) snprintf(name, cap, "%s", driver_class);
    }
}

int ovpc_macos_gpu_discover(ovpc_gpu_device* devices, int capacity, char* error, size_t error_cap)
{
    io_iterator_t iterator;
    /* MACH_PORT_NULL selects the default main port. kIOMainPortDefault (the
     * same value) needs macOS 12, older than this library's minimum. */
    if (IOServiceGetMatchingServices(MACH_PORT_NULL, IOServiceMatching("IOAccelerator"), &iterator) !=
        KERN_SUCCESS)
    {
        snprintf(error, error_cap, "IOAccelerator services could not be enumerated");
        return -1;
    }
    int count = 0;
    io_object_t service;
    while ((service = IOIteratorNext(iterator)))
    {
        /* An accelerator is listed when it publishes statistics, as every
         * Apple GPU does, including a VM's paravirtual one. */
        CFDictionaryRef statistics = copy_statistics(service);
        if (!statistics || count == capacity)
        {
            if (statistics) CFRelease(statistics);
            IOObjectRelease(service);
            continue;
        }
        CFRelease(statistics);
        ovpc_gpu_device* device = &devices[count];
        memset(device, 0, sizeof *device);
        device->index = (unsigned int)count;
        snprintf(device->series_id, sizeof device->series_id, "%d", count);
        describe(service, device->name, sizeof device->name);
        /* No PCI location, UUID, compute capability, PCIe link, persistence,
         * accounting or MIG exists for these GPUs. -1 marks each as absent:
         * the hardware record writes null for it, and -1 for the MIG mode. */
        device->cc_major = device->cc_minor = -1;
        device->pcie_gen = device->pcie_width = -1;
        device->persistence_mode = device->accounting_mode = -1;
        device->mig.mode = -1;
        device->utilization.status = -1;
        /* Named from the frequency table alone, so an inventory never pays
         * for a subscription; cleared if the channel's layout is not one
         * this library maps. A VM's paravirtual GPU has no table. */
        device->util_source =
            ovpc_ioreport_available(OVPC_IOREPORT_GPU) ? OVPC_GPU_UTIL_IOREPORT : OVPC_GPU_UTIL_NONE;
        device->handle = (void*)(uintptr_t)service; /* retained until release */
        ++count;
    }
    IOObjectRelease(iterator);
    return count;
}

bool ovpc_macos_gpu_memory(const ovpc_gpu_device* device, uint64_t* in_use)
{
    CFDictionaryRef statistics = copy_statistics(service_of(device));
    if (!statistics) return false;
    /* System memory the GPU holds in use for all its clients, counted once
     * the GPU has touched it: unified memory, so there is no device total or
     * reserved carve-out beside it. */
    long long value;
    const bool found = number(statistics, CFSTR("In use system memory"), &value) && value >= 0;
    if (found) *in_use = (uint64_t)value;
    CFRelease(statistics);
    return found;
}

bool ovpc_macos_gpu_power_read(ovpc_gpu_device* device, ovpc_gpu_read_mode mode, ovpc_macos_gpu_power* out)
{
    const bool query = mode == OVPC_GPU_READ_QUERY;
    memset(out, 0, sizeof *out);
    const double now = monotonic_seconds();
    if (!device->power_opened)
    {
        /* Subscribed on first use, so an inventory-only open (hardware_info()
         * before initialization) never pays for it. Opening reads the start
         * of the first interval of the sampler and of queries. */
        device->power_opened = true;
        device->power = ovpc_ioreport_open_gpu((unsigned int)(uintptr_t)device->handle);
        device->power_rebase = false;
        device->power_read_at = device->power_query_at = now;
        if (!device->power) device->util_source = OVPC_GPU_UTIL_NONE;
        return false;
    }
    if (!device->power) return false;
    if (query)
    {
        if (now - device->power_query_at < OVPC_MACOS_MIN_INTERVAL_S) return false;
        device->power_query_at = now;
    }
    else if (device->power_rebase)
    {
        /* No interval is open yet. A scheduled read opens one; a final read
         * has nothing to close. */
        if (mode == OVPC_GPU_READ_FINAL) return false;
        ovpc_ioreport_reset(device->power, OVPC_IOREPORT_SAMPLER);
        device->power_rebase = false;
        device->power_read_at = now;
        return false;
    }
    else
    {
        const double shortest = mode == OVPC_GPU_READ_FINAL
            ? OVPC_MACOS_MIN_INTERVAL_S - OVPC_MACOS_MIN_INTERVAL_SLACK_S
            : OVPC_MACOS_GPU_POWER_INTERVAL_S - OVPC_MACOS_GPU_POWER_SLACK_S;
        if (now - device->power_read_at < shortest) return false;
        device->power_read_at = now;
    }
    double mhz = NAN;
    double active_ratio = NAN;
    if (!ovpc_ioreport_read(device->power, query ? OVPC_IOREPORT_QUERY : OVPC_IOREPORT_SAMPLER, &mhz,
                            &active_ratio))
    {
        if (!ovpc_ioreport_usable(device->power)) device->util_source = OVPC_GPU_UTIL_NONE;
        return false;
    }
    out->seconds = ovpc_ioreport_interval(device->power, query ? OVPC_IOREPORT_QUERY : OVPC_IOREPORT_SAMPLER);
    out->has_active_ratio = !isnan(active_ratio);
    out->active_ratio = active_ratio;
    out->has_mhz = !isnan(mhz);
    out->mhz = mhz;
    return out->has_active_ratio;
}

bool ovpc_macos_gpu_power_held(const ovpc_gpu_device* device, bool query)
{
    if (!device->power_opened) return true;
    if (!device->power) return false;
    const double now = monotonic_seconds();
    if (query) return now - device->power_query_at < OVPC_MACOS_MIN_INTERVAL_S;
    return device->power_rebase ||
        now - device->power_read_at < OVPC_MACOS_GPU_POWER_INTERVAL_S - OVPC_MACOS_GPU_POWER_SLACK_S;
}

void ovpc_macos_gpu_power_reset(ovpc_gpu_device* device)
{
    /* Deferred to the sampler's next read: a reset at stop then costs
     * nothing, and start does not wait on the GPU driver. */
    device->power_rebase = true;
}

void ovpc_macos_gpu_release(ovpc_gpu_device* device)
{
    ovpc_ioreport_close(device->power);
    device->power = NULL;
    if (device->handle) IOObjectRelease(service_of(device));
    device->handle = NULL;
}

bool ovpc_macos_gpu_process_memory(uint64_t* bytes)
{
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS) return false;
    /* Graphics-tagged memory that is resident, nonvolatile and counted in
     * the footprint; pages the memory compressor holds are not in it. A
     * kernel that returns a shorter revision has no graphics ledger. */
    const size_t needed = offsetof(task_vm_info_data_t, ledger_tag_graphics_footprint) +
        sizeof info.ledger_tag_graphics_footprint;
    if ((size_t)count * sizeof(natural_t) < needed || info.ledger_tag_graphics_footprint < 0) return false;
    *bytes = (uint64_t)info.ledger_tag_graphics_footprint;
    return true;
}
#else
typedef int ovpc_macos_source; /* a translation unit needs one declaration */
#endif /* __APPLE__ */
