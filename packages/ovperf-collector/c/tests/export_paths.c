/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#define _GNU_SOURCE
#include <ovperf_collector/ovperf_collector_config.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); exit(1); } } while (0)

static ovpc_result_t initialize(const ovpc_config_entry_t* extra, size_t count)
{
    ovpc_config_entry_t entries[8] = {
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, false),
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_metric((ovpc_string_t){"*", 1}, false),
    };
    for (size_t i = 0; i < count; ++i) entries[3 + i] = extra[i];
    const ovpc_config_t config = {entries, 3 + count};
    return ovpc_initialize(&config);
}

static char* long_path(void)
{
    /* 600 bytes: a valid path on Linux, longer than the flush buffer. */
    char* path = malloc(601);
    CHECK(path);
    memset(path, 'x', 600);
    path[600] = 0;
    return path;
}

/* Flush destinations and retention limits that do not fit are refused before
 * anything changes, instead of being cut short or wrapped. */
static void flush_config(const char* mode)
{
    if (!strcmp(mode, "long_path"))
    {
        CHECK(initialize(NULL, 0).status == OVPC_API_SUCCESS);
        CHECK(ovpc_set_auto_flush("kept.json", 5).status == OVPC_API_SUCCESS);
        char* path = long_path();
        CHECK(ovpc_set_auto_flush(path, 7).status == OVPC_API_ERROR_INVALID_ARGUMENT);
        CHECK(strstr(ovpc_get_last_error().ptr, "511"));
        /* The earlier destination and interval stay in effect. */
        CHECK(ovpc_auto_flush_seconds() == 5);
        CHECK(ovpc_flush_now().status == OVPC_API_SUCCESS);
        CHECK(access("kept.json", F_OK) == 0 && !unlink("kept.json"));
        free(path);
        CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    }
    else if (!strcmp(mode, "typed_long_path"))
    {
        char* path = long_path();
        const ovpc_config_entry_t extra[] = {
            ovpc_config_entry_uint64(OVPC_CONFIG_AUTO_FLUSH_SECONDS, 5),
            ovpc_config_entry_string(OVPC_CONFIG_AUTO_FLUSH_PATH, (ovpc_string_t){path, 600}),
        };
        CHECK(initialize(extra, 2).status == OVPC_API_ERROR_INVALID_ARGUMENT);
        CHECK(!ovpc_is_initialized());
        free(path);
    }
    else if (!strcmp(mode, "typed_nul_path"))
    {
        const ovpc_config_entry_t extra[] = {
            ovpc_config_entry_string(OVPC_CONFIG_AUTO_FLUSH_PATH, (ovpc_string_t){"run.json\0x", 10}),
        };
        CHECK(initialize(extra, 1).status == OVPC_API_ERROR_INVALID_ARGUMENT);
        CHECK(!ovpc_is_initialized());
    }
    else if (!strcmp(mode, "typed_path_only"))
    {
        const ovpc_config_entry_t extra[] = {
            ovpc_config_entry_string(OVPC_CONFIG_AUTO_FLUSH_PATH, (ovpc_string_t){"manual.json", 11}),
        };
        CHECK(initialize(extra, 1).status == OVPC_API_SUCCESS);
        /* No schedule, but the destination is kept for a manual flush. */
        CHECK(ovpc_auto_flush_seconds() == 0);
        CHECK(ovpc_flush_now().status == OVPC_API_SUCCESS);
        CHECK(access("manual.json", F_OK) == 0 && !unlink("manual.json"));
        CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    }
    else
    {
        CHECK(!strcmp(mode, "max_samples"));
        const ovpc_config_entry_t wrapped[] = {
            ovpc_config_entry_uint64(OVPC_CONFIG_MAX_SAMPLES, (uint64_t)UINT32_MAX + 1)};
        CHECK(initialize(wrapped, 1).status == OVPC_API_ERROR_INVALID_ARGUMENT);
        CHECK(!ovpc_is_initialized());
        const ovpc_config_entry_t largest[] = {ovpc_config_entry_uint64(OVPC_CONFIG_MAX_SAMPLES, UINT32_MAX)};
        CHECK(initialize(largest, 1).status == OVPC_API_SUCCESS);
        CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    }
}

int main(int argc, char** argv)
{
    CHECK(argc == 2);
    char directory[] = "export-paths-XXXXXX";
    CHECK(mkdtemp(directory) && !chdir(directory));
    if (!strncmp(argv[1], "flush_", 6))
    {
        flush_config(argv[1] + 6);
        CHECK(!chdir("..") && !rmdir(directory));
        return 0;
    }
    const ovpc_config_entry_t entries[] = {
        ovpc_config_entry_bool(OVPC_CONFIG_COLLECT_GPU, false),
        ovpc_config_entry_int64(OVPC_CONFIG_NVTX_MODE, 0),
        ovpc_config_entry_metric((ovpc_string_t){"*", 1}, false),
    };
    const ovpc_config_t config = {entries, sizeof entries / sizeof entries[0]};
    CHECK(ovpc_initialize(&config).status == OVPC_API_SUCCESS);
    umask(0022);
    if (!strcmp(argv[1], "permissions"))
    {
        CHECK(ovpc_export_json("output", 0) == OVPC_OK);
        struct stat st;
        CHECK(!stat("output", &st) && (st.st_mode & 0777) == 0644);
        CHECK(!chmod("output", 0640));
        CHECK(ovpc_export_json("output", 0) == OVPC_OK);
        CHECK(!stat("output", &st) && (st.st_mode & 0777) == 0640);
        CHECK(!unlink("output"));
    }
    else if (!strcmp(argv[1], "symlink") || !strcmp(argv[1], "hardlink"))
    {
        FILE* f = fopen("target", "w");
        CHECK(f && !fclose(f));
        const int symbolic = !strcmp(argv[1], "symlink");
        CHECK(!(symbolic ? symlink("target", "output") : link("target", "output")));
        CHECK(ovpc_export_json("output", 0) == OVPC_OK);
        struct stat target, output;
        CHECK(!stat("target", &target) && target.st_size > 0);
        CHECK(!lstat("output", &output));
        CHECK(symbolic ? S_ISLNK(output.st_mode) : output.st_ino == target.st_ino);
        CHECK(!unlink("output") && !unlink("target"));
    }
    else
    {
        CHECK(!strcmp(argv[1], "long_name"));
        long maximum = pathconf(".", _PC_NAME_MAX);
        CHECK(maximum > 0 && maximum < 4096);
        char* name = malloc((size_t)maximum + 1);
        CHECK(name);
        memset(name, 'x', (size_t)maximum);
        name[maximum] = 0;
        CHECK(ovpc_export_json(name, 0) == OVPC_OK);
        CHECK(!unlink(name));
        free(name);
    }
    CHECK(ovpc_shutdown().status == OVPC_API_SUCCESS);
    CHECK(!chdir("..") && !rmdir(directory));
    return 0;
}
