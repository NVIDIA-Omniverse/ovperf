/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * Independent test query using the official build-only header, not a copied
 * ctypes layout. NVML usage terms are retained in LICENSE-NVML.txt and ovpc_gpu.c.
 */
#define NVML_STATIC_IMPORT
#include <nvml.h>
#include <stdio.h>
#ifdef _WIN32
#include <windows.h>
#define SYMBOL(name) GetProcAddress(library, name)
#else
#include <dlfcn.h>
#define SYMBOL(name) dlsym(library, name)
#endif

int main(int argc, char** argv)
{
    if (argc != 2) return 1;
#ifdef _WIN32
    HMODULE library = LoadLibraryW(L"nvml.dll");
#else
    void* library = dlopen("libnvidia-ml.so.1", RTLD_NOW);
#endif
    if (!library) return 2;
    nvmlReturn_t (*init)(void) = (nvmlReturn_t (*)(void))SYMBOL("nvmlInit_v2");
    nvmlReturn_t (*shutdown)(void) = (nvmlReturn_t (*)(void))SYMBOL("nvmlShutdown");
    nvmlReturn_t (*device)(const char*, nvmlDevice_t*) =
        (nvmlReturn_t (*)(const char*, nvmlDevice_t*))SYMBOL("nvmlDeviceGetHandleByUUID");
    nvmlReturn_t (*memory)(nvmlDevice_t, nvmlMemory_v2_t*) =
        (nvmlReturn_t (*)(nvmlDevice_t, nvmlMemory_v2_t*))SYMBOL("nvmlDeviceGetMemoryInfo_v2");
    if (!init || !shutdown || !device || !memory || init() != NVML_SUCCESS) return 3;
    nvmlDevice_t handle;
    if (device(argv[1], &handle) != NVML_SUCCESS) { shutdown(); return 4; }
    nvmlMemory_v2_t value = {0};
    value.version = nvmlMemory_v2;
    nvmlReturn_t status = memory(handle, &value);
    printf("%d %llu\n", (int)status, value.total);
    return shutdown() == NVML_SUCCESS ? 0 : 5;
}
