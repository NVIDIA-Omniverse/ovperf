# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict, side-effect-free configuration helpers shared by multi-node recipes."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
from typing import Any

_NAME = re.compile(r"[a-z][a-z0-9_-]{0,47}\Z")
_WORK_ROOT = re.compile(r"(?:[A-Za-z0-9._/-]|\{uid\})+\Z")
# A full local image ID, or a registry reference pinned by manifest digest; either is
# immutable, and preflight checks a digest reference against the host's pulled digests.
# No tag beside the digest: ``name:tag@sha256:...`` never appears in RepoDigests, so it
# could only fail later in preflight. A port is allowed on the registry host only.
_IMAGE = re.compile(r"(?:sha256:[0-9a-f]{64}|(?=[^@]{1,255}@)[a-z0-9][a-z0-9._-]*(?::[0-9]{1,5}(?=/))?"
                    r"(?:/[a-z0-9][a-z0-9._-]*)*@sha256:[0-9a-f]{64})\Z")
_GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_GPU_PCI = re.compile(r"[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]")


class ConfigError(ValueError):
    """Configuration cannot describe a reproducible supported workload."""


def _gpu_selector(value: str) -> bool:
    return bool(_GPU_UUID.fullmatch(value) or _GPU_PCI.fullmatch(value))


def _object(value: Any, where: str, allowed: set[str], required: set[str]) -> dict:
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be an object")
    if not all(isinstance(key, str) for key in value):
        raise ConfigError(f"{where} keys must be strings")
    unknown, missing = set(value) - allowed, required - set(value)
    if unknown or missing:
        raise ConfigError(f"{where}: unknown fields {sorted(unknown)}, missing fields {sorted(missing)}")
    return value


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value or any(ord(c) < 32 for c in value):
        raise ConfigError(f"{where} must be nonempty text without control characters")
    return value


def _number(value: Any, where: str, *, integer: bool = False, minimum: float = 0) -> Any:
    if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
        raise ConfigError(f"{where} must be {'an integer' if integer else 'a number'}")
    if not math.isfinite(value) or value < minimum:
        raise ConfigError(f"{where} must be finite and >= {minimum}")
    return value


def _name(value: Any, where: str) -> str:
    if not _NAME.fullmatch(_text(value, where)):
        raise ConfigError(f"{where} must be a lowercase name (up to 48 characters)")
    return value


def _path(value: Any, base: Path, where: str) -> Path:
    path = Path(_text(value, where)).expanduser()
    return (base / path).resolve()


@dataclass(frozen=True)
class Node:
    transport: str
    host: str | None = None
    user: str | None = None
    port: int = 22
    identity_file: Path | None = None
    # Host keys trusted exclusively, with strict checking, instead of the user's known_hosts.
    known_hosts: Path | None = None
    work_root: str = "/tmp/ovperf-node-{uid}"  # {uid}: the node user's id, so users never share it.

    def make_transport(self):
        from ovperf.multinode.coordination import LocalTransport, SshTransport
        from ovperf.remote import SshTarget
        if self.transport == "local":
            return LocalTransport()
        options = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=10")
        if self.known_hosts is not None:
            options += ("-o", f"UserKnownHostsFile={self.known_hosts}", "-o", "StrictHostKeyChecking=yes")
        return SshTransport(SshTarget(self.host, user=self.user, port=self.port, options=options,
            identity_file=str(self.identity_file) if self.identity_file else None), reuse_connection=True)


@dataclass(frozen=True)
class Endpoint:
    host: str
    port: int

    @property
    def address(self) -> str:
        return f"[{self.host}]:{self.port}" if ":" in self.host else f"{self.host}:{self.port}"


@dataclass(frozen=True)
class Role:
    node: str
    image: str  # Or a recipe's images.Published source, until images.prepare resolves it.
    gpu: str | None = None
    endpoint: Endpoint | None = None
    container_port: int = 50051


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError(f"Duplicate configuration field: {key}")
        result[key] = value
    return result


def _ssh_destination(node: dict, alias: str, path: Path) -> tuple[str, int]:
    host = _text(node.get("host"), f"nodes.{alias}.host")
    if host.startswith("-") or any(c.isspace() for c in host) or "@" in host:
        raise ConfigError(f"Invalid SSH host for {alias}")
    if "user" in node and not re.fullmatch(r"[a-zA-Z0-9_.-]+", _text(node["user"], "SSH user")):
        raise ConfigError("Invalid SSH user")
    port = _number(node.get("port", 22), "SSH port", integer=True, minimum=1)
    if port > 65535:
        raise ConfigError("SSH port must be <= 65535")
    for key in ("identity_file", "known_hosts"):
        if key in node:
            node[key] = _path(node[key], path.parent, key)
    # One gateway may front several hosts on different ports; preflight's boot
    # identity check still catches two aliases of one machine.
    return host.lower(), port


def _validate_work_root(node: dict, alias: str) -> None:
    text = _text(node.get("work_root", Node.work_root), "work_root")
    # Interpolated into --mount (comma-separated) and scp paths: plain path characters only.
    if not _WORK_ROOT.fullmatch(text):
        raise ConfigError("work_root may contain only letters, digits, '.', '_', '-', '/' and {uid}")
    work_root = PurePosixPath(text)
    if not work_root.is_absolute() or ".." in work_root.parts or len(work_root.parts) < 3:
        raise ConfigError("work_root must be an absolute dedicated directory")
    longest = str(work_root).replace("{uid}", str(2**32 - 1))  # The longest Linux uid.
    if len(str(PurePosixPath(longest) / ("f" * 32) / alias / "control.sock").encode()) >= 108:
        raise ConfigError("work_root and node alias exceed the Linux control socket path limit")


_SSH_FIELDS = {"host", "port", "user", "identity_file", "known_hosts"}
NODES_FILE_ENV = "OVPERF_GTL_NODES_FILE"  # A node group's file, written on its primary by the scheduler that booked it.


def _allocated_node(node: dict, alias: str) -> dict:
    """An ``allocated`` peer's SSH fields, from the node group's node file."""
    where = f"nodes.{alias}.allocated"
    index = _number(node.pop("allocated"), where, integer=True, minimum=1)
    if node["transport"] != "ssh" or set(node) & _SSH_FIELDS:
        raise ConfigError(f"{where}: an allocated node is transport ssh without host, port, user, "
                          "identity_file or known_hosts")
    file = os.environ.get(NODES_FILE_ENV)
    if not file:
        raise ConfigError(f"{where}: {NODES_FILE_ENV} is unset; allocated nodes need a node-group file naming the peers")
    try:
        group = json.loads(Path(file).read_text())
        entry = next((n for n in group["nodes"] if n["index"] == index), None)
        fields = entry and {"host": entry["address"], "port": entry["port"], "user": entry["user"],
                            "identity_file": group["identity_file"], "known_hosts": group["known_hosts"]}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ConfigError(f"{where}: unreadable node file {file}: {exc}") from None
    if fields is None:
        raise ConfigError(f"{where}: the node group has no node {index}")
    return {**node, **fields}


def parse_nodes(raw: Any, *, path: Path) -> dict[str, Node]:
    """Validate prepared-host connections; workload roles are parsed separately.

    ``{"transport": "ssh", "allocated": i}`` names node ``i`` of the node group this test
    runs in, read from the JSON file ``OVPERF_GTL_NODES_FILE`` names (``nodes`` with each
    peer's ``index``, ``address``, ``port`` and ``user``, plus the group's ``identity_file``
    and ``known_hosts``); the primary, node 0, is ``local``."""
    nodes = {}
    if not isinstance(raw, dict) or not raw:
        raise ConfigError("nodes must contain at least one entry")
    destinations = set()
    for alias, value in raw.items():
        _name(alias, "node alias")
        node = _object(value, f"nodes.{alias}", set(Node.__dataclass_fields__) | {"allocated"}, {"transport"})
        if node["transport"] not in ("local", "ssh"):
            raise ConfigError(f"nodes.{alias}.transport must be local or ssh")
        node = dict(node)
        if "allocated" in node:
            node = _allocated_node(node, alias)
        if node["transport"] == "local":
            if set(node) & _SSH_FIELDS:
                raise ConfigError("local nodes do not accept SSH connection fields")
            destination = "local"
        else:
            destination = _ssh_destination(node, alias, path)
        if destination in destinations:
            raise ConfigError("Node aliases must identify distinct hosts; colocate roles on one alias")
        destinations.add(destination)
        _validate_work_root(node, alias)
        nodes[alias] = Node(**node)
    return nodes




def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()
