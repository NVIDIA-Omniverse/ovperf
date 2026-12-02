# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``allocated`` nodes: peers of a booked node group, named by index."""

import json
from pathlib import Path

import pytest

from ovperf.multinode.config import NODES_FILE_ENV, ConfigError, parse_nodes


def _node_file(tmp_path: Path) -> Path:
    group = tmp_path / "group"
    group.mkdir()
    path = group / "nodes.json"
    path.write_text(json.dumps({
        "schema_version": 1,
        "identity_file": f"{group}/id_ed25519",
        "known_hosts": f"{group}/known_hosts",
        "ssh_config": f"{group}/ssh_config",
        "nodes": [
            {"index": 0, "alias": "node0", "address": "10.0.0.7", "hostname": "HOST-7", "port": 4242,
             "user": "runner", "task_id": 100, "machine_id": 7},
            {"index": 1, "alias": "node1", "address": "10.0.0.8", "hostname": "HOST-8", "port": 4242,
             "user": "runner", "task_id": 101, "machine_id": 8},
        ],
    }))
    return path


def test_allocated_peer_resolves_from_the_node_file(tmp_path, monkeypatch):
    file = _node_file(tmp_path)
    monkeypatch.setenv(NODES_FILE_ENV, str(file))
    nodes = parse_nodes({"primary": {"transport": "local"},
                         "peer": {"transport": "ssh", "allocated": 1, "work_root": "/tmp/ovperf-node-{uid}"}},
                        path=tmp_path / "config.json")
    peer = nodes["peer"]
    assert (peer.host, peer.port, peer.user) == ("10.0.0.8", 4242, "runner")
    assert peer.identity_file == file.parent / "id_ed25519"
    assert peer.known_hosts == file.parent / "known_hosts"
    target = peer.make_transport().target
    command = target.command("true")
    assert f"UserKnownHostsFile={file.parent / 'known_hosts'}" in command
    assert "StrictHostKeyChecking=yes" in command


def test_allocated_node_needs_a_node_group(tmp_path, monkeypatch):
    monkeypatch.delenv(NODES_FILE_ENV, raising=False)
    with pytest.raises(ConfigError, match=f"nodes.peer.allocated: {NODES_FILE_ENV} is unset"):
        parse_nodes({"peer": {"transport": "ssh", "allocated": 1}}, path=tmp_path / "config.json")


@pytest.mark.parametrize("entry, message", [
    ({"transport": "ssh", "allocated": 0}, ">= 1"),
    ({"transport": "ssh", "allocated": 2}, "has no node 2"),
    ({"transport": "ssh", "allocated": True}, "must be an integer"),
    ({"transport": "ssh", "allocated": 1, "host": "10.0.0.8"}, "without host"),
    ({"transport": "local", "allocated": 1}, "transport ssh"),
])
def test_allocated_node_rejects_bad_entries(tmp_path, monkeypatch, entry, message):
    monkeypatch.setenv(NODES_FILE_ENV, str(_node_file(tmp_path)))
    with pytest.raises(ConfigError, match=message):
        parse_nodes({"peer": entry}, path=tmp_path / "config.json")


def test_unreadable_node_file_is_a_config_error(tmp_path, monkeypatch):
    monkeypatch.setenv(NODES_FILE_ENV, str(tmp_path / "missing.json"))
    with pytest.raises(ConfigError, match="unreadable node file"):
        parse_nodes({"peer": {"transport": "ssh", "allocated": 1}}, path=tmp_path / "config.json")


def test_static_ssh_nodes_keep_their_options(tmp_path):
    nodes = parse_nodes({"peer": {"transport": "ssh", "host": "gpu-host", "user": "bench"}},
                        path=tmp_path / "config.json")
    command = nodes["peer"].make_transport().target.command("true")
    assert not any("UserKnownHostsFile" in part for part in command)
