# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from ovperf.multinode.coordination import Deadlines, Docker, Host, RunSession
from ovperf.multinode.coordination import LocalTransport


@pytest.mark.parametrize("hosts, options", [
    ((), {}), (("invalid",), {}),
    ((Host("same", LocalTransport()), Host("same", LocalTransport())), {}),
    ((Host("local", LocalTransport()),), {"max_concurrency": True}),
    ((Host("local", LocalTransport()),), {"max_concurrency": 0}),
    ((Host("local", LocalTransport()),), {"max_concurrency": 33}),
    ((Host("local", LocalTransport()),), {"deadlines": 10}),
])
def test_invalid_hosts_and_bounds_do_not_create_an_attempt(tmp_path, hosts, options):
    output = tmp_path / "run"
    with pytest.raises(ValueError):
        RunSession(hosts, output, **options)
    assert not output.exists()


@pytest.mark.parametrize("value", [0, -1, True, float("nan"), float("inf")])
def test_deadlines_are_strict(value):
    with pytest.raises(ValueError):
        Deadlines(run_s=value)


def test_private_material_not_in_repr():
    assert "secret" not in repr(Host("node", LocalTransport(), work_root="/private/secret"))


def test_host_rejects_path_traversal_in_identifier():
    with pytest.raises(ValueError):
        Host("../../oops", LocalTransport())


def test_host_rejects_path_traversal_in_work_root():
    with pytest.raises(ValueError):
        Host("node", LocalTransport(), work_root="/tmp/../root")


@pytest.mark.parametrize("change", [
    {"output": "../outside"}, {"output": "/tmp/../outside"}, {"output": 7},
    {"workspace": "yes"}, {"options": "--rm"}, {"argv": "echo arguments"},
])
def test_container_output_and_argument_contracts(change):
    with pytest.raises(ValueError):
        Docker("prepared-image", **change)


@pytest.mark.parametrize("options", [
    ("--name=foreign",), ("--label", "ovperf.run=x"), ("--label-file", "labels"), ("--label-file=labels",),
    ("-lovperf.run=x",), ("-l", "ovperf.run=x"), ("-d",), ("-dit",), ("-itd",), ("--detach=false",),
    ("--rm",), ("--restart=always",), ("--pull=always",), ("--cidfile", "id"),
])
def test_options_cannot_set_ownership_or_lifecycle(options):
    with pytest.raises(ValueError, match="ownership/lifecycle"):
        Docker("prepared-image", options=options)


@pytest.mark.parametrize("options", [
    ("-it",), ("-e", "MODE=debug"), ("-eMODE=debug",), ("-v", "/data:/data"), ("-p", "127.0.0.1:1:1"),
    ("--log-opt", "max-size=50m"), ("--gpus", "device=0"), ("-w", "/work"), ("--entrypoint", "python"),
])
def test_ordinary_options_are_accepted(options):
    assert Docker("prepared-image", options=options).options == options


def test_run_deadline_fits_the_host_watcher():
    from ovperf.multinode.coordination import LAUNCHER_MAX_DEADLINE_S
    Deadlines(run_s=LAUNCHER_MAX_DEADLINE_S)
    with pytest.raises(ValueError, match="7 days"):
        Deadlines(run_s=LAUNCHER_MAX_DEADLINE_S + 1)


@pytest.mark.parametrize("selector, accepted", [
    ("GPU-aBcDeF01-2345-AbCd-6789-aBcDeF012345", True),
    ("gpu-abcdef01-2345-abcd-6789-abcdef012345", False),
    ("Gpu-abcdef01-2345-abcd-6789-abcdef012345", False),
    ("GPU-abcdef0-2345-abcd-6789-abcdef012345", False),
    ("GPU-abcdef01-2345-abcd-6789-abcdef0123456", False),
    ("GPU-abcdef01-2345-abcd-6789-abcdef012345\n", False),
    ("GPU-ａｂｃｄｅｆ01-2345-abcd-6789-abcdef012345", False),
    ("0000:Ab:Cd.7", True), ("ABCDEF01:ab:cd.0", True),
    ("ABCDE:ab:cd.0", True), ("ABCDEF:ab:cd.0", True), ("ABCDEF0:ab:cd.0", True),
    ("000:ab:cd.0", False), ("000000000:ab:cd.0", False),
    ("0000:a:cd.0", False), ("0000:ab:c.0", False),
    ("0000:abc:cd.0", False), ("0000:ab:cde.0", False),
    ("0000:ab:cd.8", False), ("００００:ab:cd.0", False),
    ("0000:ab:cd.0\n", False),
])
def test_gpu_selectors_keep_ascii_widths_and_uppercase_prefix(selector, accepted):
    from ovperf.multinode.config import _gpu_selector
    assert _gpu_selector(selector) is accepted
