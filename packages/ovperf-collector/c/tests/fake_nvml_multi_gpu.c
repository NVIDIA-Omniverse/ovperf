/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Physical identity and query-cost fixture. Uses the build-only NVML header; no driver is required. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <string.h>
#include "fake_nvml_api.h"
static atomic_uint calls[32];
/* Source-level accounting catches duplicate polls hidden by shared metrics. */
static atomic_uint source_calls[32][4]; /* memory, utilization, compute, graphics */
static unsigned value(const char* name, unsigned fallback) { const char* v = getenv(name); return v ? (unsigned)atoi(v) : fallback; }
static unsigned device(void* h) { return (unsigned)(uintptr_t)h - 1; }
unsigned fixture_calls(unsigned i) { return i < 32 ? atomic_load(&calls[i]) : 0; }
unsigned fixture_source_calls(unsigned i, unsigned source) {
    return i < 32 && source < 4 ? atomic_load(&source_calls[i][source]) : 0;
}
void fixture_reset(void) {
    for (int i = 0; i < 32; ++i) {
        atomic_store(&calls[i], 0);
        for (int j = 0; j < 4; ++j) atomic_store(&source_calls[i][j], 0);
    }
}
nvmlReturn_t nvmlInit_v2(void) { return NVML_SUCCESS; }
nvmlReturn_t nvmlShutdown(void) { return NVML_SUCCESS; }
nvmlReturn_t nvmlDeviceGetCount_v2(unsigned* n) { *n = value("MGPU_COUNT", 2); return NVML_SUCCESS; }
nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned i, nvmlDevice_t* h) {
    if (i == value("MGPU_FAILED_HANDLE", 99)) return NVML_ERROR_NO_PERMISSION;
    unsigned n = value("MGPU_COUNT", 2);
    *h = (void*)(uintptr_t)((getenv("MGPU_REORDER") ? n - 1 - i : i) + 1); return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t h, char* s, unsigned n) {
    if (getenv("MGPU_NO_UUID")) return NVML_ERROR_NOT_SUPPORTED;
    unsigned i = device(h);
    if (getenv("MGPU_DUPLICATE_LAST_UUID") && i == 16) i = 15;
    snprintf(s,n,"GPU-00000000-0000-0000-0000-%012u",i); return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetName(nvmlDevice_t h,char* s,unsigned n) { snprintf(s,n,"fixture %u",device(h)); return NVML_SUCCESS; }
nvmlReturn_t nvmlDeviceGetPciInfo_v3(nvmlDevice_t h, nvmlPciInfo_t* info) {
    nvmlPciInfo_t* p = info;
    if (getenv("MGPU_NO_PCI")) return NVML_ERROR_NOT_SUPPORTED;
    snprintf(p->busId,sizeof p->busId,"00000000:%02x:00.0",getenv("MGPU_PCI_COLLISION") ? 1 : device(h)+1); return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetMemoryInfo_v2(nvmlDevice_t h,nvmlMemory_v2_t* m) {
    atomic_fetch_add(&source_calls[device(h)][0],1);
    atomic_fetch_add(&calls[device(h)],1); m->total=1000000; m->reserved=100; m->used=1000*(device(h)+1); m->free=m->total-m->used; return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetUtilizationRates(nvmlDevice_t h,nvmlUtilization_t* v) {
    atomic_fetch_add(&source_calls[device(h)][1],1);
    atomic_fetch_add(&calls[device(h)],1); v->gpu=10*(device(h)+1); v->memory=5; return NVML_SUCCESS;
}
static int processes(void* h,unsigned* n,nvmlProcessInfo_v2_t* p,int graphics) {
    atomic_fetch_add(&source_calls[device(h)][graphics ? 3 : 2],1);
    atomic_fetch_add(&calls[device(h)],1);
    const char* mode = getenv("MGPU_PROCESS_MODE");
    if (mode && !strcmp(mode,"failure") && graphics) return NVML_ERROR_UNKNOWN;
    if (mode && !strcmp(mode,"churn")) { *n += 1; return NVML_ERROR_INSUFFICIENT_SIZE; }
    if (mode && !strcmp(mode,"bad_count")) { *n += 1; return NVML_SUCCESS; }
    unsigned size = value("MGPU_PROCESS_COUNT", 1);
    if (*n < size) { *n=size; return NVML_ERROR_INSUFFICIENT_SIZE; }
    *n=size;
    for(unsigned k=0;k<size;++k) p[k]=(nvmlProcessInfo_v2_t){123+k,100*(device(h)+1),0,0};
    if (size && mode && (!strcmp(mode,"invalid") || (!strcmp(mode,"mixed") && !graphics))) p[0].usedGpuMemory=UINT64_MAX;
    return NVML_SUCCESS;
}
nvmlReturn_t nvmlDeviceGetComputeRunningProcesses_v3(nvmlDevice_t h,unsigned* n,nvmlProcessInfo_v2_t* p) { return processes(h,n,p,0); }
nvmlReturn_t nvmlDeviceGetGraphicsRunningProcesses_v3(nvmlDevice_t h,unsigned* n,nvmlProcessInfo_v2_t* p) { return processes(h,n,p,1); }
