/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0
 * The node's CPU capacity from fake cgroup trees: a Kubernetes pod's quota on
 * the namespace root seen from its init.scope, a nested cpuset, a tighter
 * child quota, cgroup v1, an affinity-only limit and no limit at all.
 */
#define _GNU_SOURCE
#include "ovpc_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

static char root[256];

static void put(const char* relative, const char* text)
{
    char path[2048];
    snprintf(path, sizeof path, "%s/%s", root, relative);
    for (char* slash = strchr(path + strlen(root) + 1, '/'); slash; slash = strchr(slash + 1, '/'))
    {
        *slash = '\0';
        mkdir(path, 0700);
        *slash = '/';
    }
    FILE* file = fopen(path, "w");
    if (file)
    {
        fputs(text, file);
        fclose(file);
    }
}

static void fresh(void)
{
    char command[300];
    if (root[0])
    {
        snprintf(command, sizeof command, "rm -rf '%s'", root);
        if (system(command) != 0) abort();
    }
    snprintf(root, sizeof root, "/tmp/ovpc-capacity-XXXXXX");
    if (!mkdtemp(root)) abort();
}

static ovpc_cpu_capacity resolve(const char* cgroup, int logical, int affinity)
{
    ovpc_cpu_capacity out;
    ovpc_cpu_capacity_at(root, cgroup, strlen(cgroup) + 1, logical, affinity, &out);
    return out;
}

static bool ends_with(const char* text, const char* tail)
{
    const size_t n = strlen(text), m = strlen(tail);
    return n >= m && !strcmp(text + n - m, tail);
}

int main(void)
{
    /* A pod: 48 CPUs of quota on its namespace root, the caller in init.scope. */
    fresh();
    put("cgroup.controllers", "cpuset cpu memory\n");
    put("cpu.max", "4800000 100000\n");
    put("cpuset.cpus.effective", "0-191\n");
    put("cpu.stat", "usage_usec 1000\n");
    put("init.scope/cpu.max", "max 100000\n");
    put("init.scope/cpuset.cpus.effective", "0-191\n");
    put("init.scope/cpu.stat", "usage_usec 10\n");
    ovpc_cpu_capacity c = resolve("0::/init.scope\n", 192, 192);
    CHECK(c.cores == 48.0 && !strcmp(c.basis, "cgroup_cpu_max") && !strcmp(c.cgroup, "/"));
    CHECK(c.logical_cores == 192 && ends_with(c.usage_file, "/cpu.stat") && !ends_with(c.usage_file, "init.scope/cpu.stat"));
    CHECK(!c.usage_is_ns);

    /* A tighter quota further down binds the processes under it. */
    put("init.scope/cpu.max", "400000 100000\n");
    c = resolve("0::/init.scope\n", 192, 192);
    CHECK(c.cores == 4.0 && !strcmp(c.cgroup, "/init.scope") && ends_with(c.usage_file, "init.scope/cpu.stat"));

    /* A cgroup missing from this mount (another namespace's path): the mount root alone. */
    c = resolve("0::/elsewhere/child\n", 192, 192);
    CHECK(c.cores == 48.0 && !strcmp(c.cgroup, "/"));

    /* A cpuset restricted on a pod cgroup: the outermost cgroup with that cpuset. */
    fresh();
    put("cgroup.controllers", "cpuset cpu\n");
    put("cpuset.cpus.effective", "0-63\n");
    put("kubepods/cpuset.cpus.effective", "0-63\n");
    put("kubepods/pod/cpuset.cpus.effective", "4-7,12-15\n");
    put("kubepods/pod/cpu.stat", "usage_usec 1\n");
    put("kubepods/pod/c/cpuset.cpus.effective", "4-7,12-15\n");
    put("kubepods/pod/c/cpu.stat", "usage_usec 1\n");
    c = resolve("0::/kubepods/pod/c\n", 64, 8);
    CHECK(c.cores == 8.0 && !strcmp(c.basis, "cgroup_cpuset") && !strcmp(c.cgroup, "/kubepods/pod"));
    CHECK(ends_with(c.usage_file, "kubepods/pod/cpu.stat"));

    /* A quota no tighter than the machine is no limit; a limit without a
     * readable cpu.stat keeps its capacity and leaves the usage unavailable. */
    fresh();
    put("cgroup.controllers", "cpu\n");
    put("svc/cpu.max", "12800000 100000\n");
    put("svc/cpuset.cpus.effective", "0-63\n");
    c = resolve("0::/svc\n", 64, 64);
    CHECK(c.cores == 64.0 && !strcmp(c.basis, "logical_cores") && !c.cgroup[0] && !c.usage_file[0]);
    put("svc/cpu.max", "200000 100000\n");
    c = resolve("0::/svc\n", 64, 64);
    CHECK(c.cores == 2.0 && !strcmp(c.cgroup, "/svc") && !c.usage_file[0]);

    /* Only the affinity mask limits: its CPUs, counted from /proc/stat. */
    fresh();
    put("cgroup.controllers", "cpu\n");
    c = resolve("0::/user.slice\n", 64, 16);
    CHECK(c.cores == 16.0 && !strcmp(c.basis, "sched_getaffinity") && !c.cgroup[0]);

    /* cgroup v1: the cfs quota up the cpu tree, cpuacct.usage beside it. */
    fresh();
    put("cpu,cpuacct/pod/cpu.cfs_quota_us", "200000\n");
    put("cpu,cpuacct/pod/cpu.cfs_period_us", "100000\n");
    put("cpu,cpuacct/pod/cpuacct.usage", "123\n");
    put("cpu,cpuacct/pod/c/cpu.cfs_quota_us", "-1\n");
    put("cpu,cpuacct/pod/c/cpu.cfs_period_us", "100000\n");
    c = resolve("5:cpu,cpuacct:/pod/c\n3:memory:/pod/c\n", 32, 32);
    CHECK(c.cores == 2.0 && !strcmp(c.basis, "cgroup_cpu_max") && !strcmp(c.cgroup, "/pod"));
    CHECK(ends_with(c.usage_file, "pod/cpuacct.usage") && c.usage_is_ns);

    /* No cgroup information at all: every logical CPU. */
    c = resolve("", 8, 8);
    CHECK(c.cores == 8.0 && !strcmp(c.basis, "logical_cores"));

    /* The live host resolves to something sane. */
    ovpc_cpu_capacity live;
    ovpc_cpu_capacity_read(&live);
    CHECK(live.logical_cores > 0 && live.cores > 0.0 && live.cores <= (double)live.logical_cores && live.basis);

    char command[300];
    snprintf(command, sizeof command, "rm -rf '%s'", root);
    CHECK(system(command) == 0);
    /* A container of K3s run in Docker: its path is longer than 256 bytes (two
     * 64-hex ids and a pod UID under the host's slices) and must be read whole. */
    fresh();
    {
        const char* deep = "system.slice/docker-1d5c306cb34b20c68a40bbdb7c9368fa9c162daf7b0979b994b05d3dee5ab05d.scope/"
                           "system.slice/system-k3s.slice/kubepods-pod7e0e921c_8257_42ec_ac2e_3896f8b39340.slice:"
                           "cri-containerd:bd3279f7e67291dfe2831276137351b1b316ad9d0212886da32079e9c9e1bab7xx";
        char file[1024];
        put("cgroup.controllers", "cpuset cpu memory\n");
        snprintf(file, sizeof file, "%s/cpu.max", deep);
        put(file, "300000 100000\n");
        snprintf(file, sizeof file, "%s/cpu.stat", deep);
        put(file, "usage_usec 1000\n");
        char line[1024];
        snprintf(line, sizeof line, "0::/%s\n", deep);
        CHECK(strlen(deep) > 256);
        const ovpc_cpu_capacity c = resolve(line, 64, 64);
        CHECK(c.cores == 3.0 && !strcmp(c.basis, "cgroup_cpu_max"));
        CHECK(ends_with(c.usage_file, "e9c9e1bab7xx/cpu.stat"));
    }

    return 0;
}
