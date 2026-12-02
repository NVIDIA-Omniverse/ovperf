# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The host CPU capacity probe on fake cgroup trees (the collector's native test covers the same cases)."""
from ovperf.multinode.cpu_capacity import cpu_capacity


def tree(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)


def probe(tmp_path, cgroup, logical, affinity):
    (tmp_path / "self-cgroup").write_text(cgroup)
    return cpu_capacity(str(tmp_path / "fs"), str(tmp_path / "self-cgroup"), logical, affinity)


def test_a_pods_quota_on_its_namespace_root_is_the_capacity_seen_from_init_scope(tmp_path):
    tree(tmp_path / "fs", {"cgroup.controllers": "cpu cpuset\n", "cpu.max": "4800000 100000\n",
                           "cpuset.cpus.effective": "0-191\n", "init.scope/cpu.max": "max 100000\n",
                           "init.scope/cpuset.cpus.effective": "0-191\n"})
    assert probe(tmp_path, "0::/init.scope\n", 192, 192) == {"logical_cores": 192, "capacity_cores": 48,
                                                             "basis": "cgroup_cpu_max", "cgroup": "/"}
    # A tighter quota below binds the processes under it.
    tree(tmp_path / "fs", {"init.scope/cpu.max": "250000 100000\n"})
    assert probe(tmp_path, "0::/init.scope\n", 192, 192)["capacity_cores"] == 2.5
    # A path this mount does not hold (another namespace's view): the mount root alone.
    assert probe(tmp_path, "0::/elsewhere\n", 192, 192)["cgroup"] == "/"


def test_a_restricted_cpuset_is_the_outermost_cgroup_holding_it(tmp_path):
    tree(tmp_path / "fs", {"cgroup.controllers": "cpuset\n", "cpuset.cpus.effective": "0-63\n",
                           "pods/p/cpuset.cpus.effective": "4-7,12-15\n", "pods/p/c/cpuset.cpus.effective": "4-7,12-15\n"})
    assert probe(tmp_path, "0::/pods/p/c\n", 64, 8) == {"logical_cores": 64, "capacity_cores": 8,
                                                         "basis": "cgroup_cpuset", "cgroup": "/pods/p"}


def test_cgroup_v1_affinity_and_no_limit(tmp_path):
    tree(tmp_path / "fs", {"cpu,cpuacct/pod/cpu.cfs_quota_us": "200000\n", "cpu,cpuacct/pod/cpu.cfs_period_us": "100000\n",
                           "cpu,cpuacct/pod/c/cpu.cfs_quota_us": "-1\n", "cpu,cpuacct/pod/c/cpu.cfs_period_us": "100000\n"})
    assert probe(tmp_path, "5:cpu,cpuacct:/pod/c\n", 32, 32)["capacity_cores"] == 2
    assert probe(tmp_path, "", 64, 16) == {"logical_cores": 64, "capacity_cores": 16, "basis": "sched_getaffinity", "cgroup": None}
    assert probe(tmp_path, "", 8, 8)["basis"] == "logical_cores"
    # A quota above the machine's cores is no limit.
    tree(tmp_path / "fs2", {"cgroup.controllers": "cpu\n", "svc/cpu.max": "12800000 100000\n"})
    (tmp_path / "self-cgroup").write_text("0::/svc\n")
    assert cpu_capacity(str(tmp_path / "fs2"), str(tmp_path / "self-cgroup"), 64, 64)["basis"] == "logical_cores"


def test_a_pods_memory_limit_is_the_tightest_on_its_path_and_none_without_one(tmp_path):
    from ovperf.multinode.cpu_capacity import memory_limit
    tree(tmp_path / "fs", {"cgroup.controllers": "cpu memory\n", "memory.max": "274877906944\n",
                           "init.scope/memory.max": "max\n"})
    (tmp_path / "self-cgroup").write_text("0::/init.scope\n")
    assert memory_limit(str(tmp_path / "fs"), str(tmp_path / "self-cgroup")) == {"memory_limit_bytes": 256 * 2**30,
                                                                                  "memory_cgroup": "/"}
    tree(tmp_path / "fs", {"init.scope/memory.max": "1073741824\n"})
    assert memory_limit(str(tmp_path / "fs"), str(tmp_path / "self-cgroup"))["memory_limit_bytes"] == 2**30
    # cgroup v1's "no limit" is a huge number; no memory controller at all: no limit either.
    tree(tmp_path / "v1", {"memory/pod/memory.limit_in_bytes": "9223372036854771712\n"})
    (tmp_path / "self-cgroup").write_text("4:memory:/pod\n")
    assert memory_limit(str(tmp_path / "v1"), str(tmp_path / "self-cgroup")) == {}
    (tmp_path / "self-cgroup").write_text("")
    assert memory_limit(str(tmp_path / "fs"), str(tmp_path / "self-cgroup")) == {}
