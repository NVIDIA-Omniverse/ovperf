# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import re
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol
from urllib.parse import quote, urlsplit

from .s3 import (
    S3Client,
    S3Error,
    S3Location,
    configured_s3_endpoint,
    env_with_dotenv,
    is_s3_uri,
    s3_config_from_env,
)


ASSET_CACHE_DIR_ENV = "OVPERF_ASSET_CACHE_DIR"
# A dotenv file to read S3 settings from for asset downloads. No file is read
# unless it is named here or passed as ``dotenv_path``; environment values win.
S3_DOTENV_FILE_ENV = "OVPERF_S3_DOTENV_FILE"


@dataclass(frozen=True)
class PerfAssetDownload:
    source_uri: str
    prompt_placeholder: str | None = None
    filename: str | None = None
    cache_dir: Path | None = None


@dataclass(frozen=True)
class DownloadedPerfAsset:
    source_uri: str
    path: Path
    size_bytes: int
    cache_hit: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "source_uri": self.source_uri,
            "path": self.path.as_posix(),
            "size_bytes": self.size_bytes,
            "cache_hit": self.cache_hit,
        }


class _S3DownloadClient(Protocol):
    def download_file(
        self,
        key: str,
        path: Path,
        location: S3Location | None = None,
    ) -> None:
        ...


def download_perf_asset(
    download: PerfAssetDownload,
    *,
    env: Mapping[str, str] | None = None,
    client: _S3DownloadClient | None = None,
    dotenv_path: Path | None = None,
) -> DownloadedPerfAsset:
    """Download an ``s3://`` asset into the cache, or reuse the cached copy.

    S3 settings and credentials come from ``env`` (default: the process
    environment), merged over a dotenv file only when one is named with
    ``dotenv_path`` or ``OVPERF_S3_DOTENV_FILE``. A ``.env`` in the working
    folder is never read implicitly.
    """
    source_uri = download.source_uri.strip()
    if not source_uri:
        raise ValueError("asset download source URI must not be empty")
    if not is_s3_uri(source_uri):
        raise ValueError(f"unsupported asset download URI: {source_uri}")

    source_env = os.environ if env is None else env
    named = dotenv_path or (str(source_env.get(S3_DOTENV_FILE_ENV) or "").strip() or None)
    env = env_with_dotenv(source_env, dotenv_path=Path(named) if named else None, implicit_dotenv=False)
    cache_dir, destination = _asset_cache_entry(download, env=env)
    _require_inside_cache(destination, cache_dir, source_uri)
    # A link is never a cached asset: it can point anywhere.
    if not destination.is_symlink() and destination.is_file():
        return DownloadedPerfAsset(
            source_uri=source_uri,
            path=destination,
            size_bytes=destination.stat().st_size,
            cache_hit=True,
        )

    config = s3_config_from_env(uri=source_uri, env=env, implicit_dotenv=False)
    if config is None:
        raise S3Error(f"could not configure S3 asset source: {source_uri}")
    if not config.location.prefix:
        raise S3Error(f"S3 asset URI must include an object key: {source_uri}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    _require_inside_cache(destination, cache_dir, source_uri)
    temporary_path = destination.with_name(
        f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        s3_client = client or S3Client(config)
        s3_client.download_file(
            config.location.prefix,
            temporary_path,
            location=config.location,
        )
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)

    return DownloadedPerfAsset(
        source_uri=source_uri,
        path=destination,
        size_bytes=destination.stat().st_size,
        cache_hit=False,
    )


def _asset_destination(
    download: PerfAssetDownload,
    *,
    env: Mapping[str, str] | None,
) -> Path:
    return _asset_cache_entry(download, env=env)[1]


def _asset_cache_entry(
    download: PerfAssetDownload,
    *,
    env: Mapping[str, str] | None,
) -> tuple[Path, Path]:
    """(cache folder, cache path) of the asset ``download`` names."""
    cache_dir = (download.cache_dir or _asset_cache_dir(env)).expanduser()
    location = S3Location.parse(download.source_uri.strip())
    parts = [part for part in location.prefix.split("/") if part]
    if not parts:
        raise S3Error(
            f"S3 asset URI must include an object filename: {download.source_uri}"
        )
    # Each key component becomes one encoded path component, so a key can
    # never name a drive, a parent folder or a backslash path on any platform.
    root = cache_dir / "s3"
    _setting, endpoint = configured_s3_endpoint(env or {})
    if endpoint:
        # Another endpoint can hold different bytes under the same bucket/key.
        # The folder is named after host, port and path only: never user info.
        endpoint_parts = urlsplit(endpoint)
        host = endpoint_parts.netloc.rpartition("@")[2]
        root = cache_dir / "s3-endpoints" / _cache_component(host + endpoint_parts.path)
    parent = root / _cache_component(location.bucket)
    for part in parts[:-1]:
        parent = parent / _cache_component(part)
    name = _cache_component(parts[-1])
    if download.filename:
        requested = _safe_filename(download.filename)
        if requested != name:
            # A display-named copy gets a folder of its own beside the key's
            # entry: two keys requested under one display name never share a
            # cache entry, and one object can be cached under both names. An
            # encoded key component never contains "+", so this folder never
            # equals a key's own path.
            parent, name = parent / f"{name}+named", requested
    destination = parent / name
    if not os.path.abspath(destination).startswith(os.path.abspath(cache_dir) + os.sep):
        raise S3Error(f"S3 asset key does not map into the asset cache: {download.source_uri}")
    return cache_dir, destination


def _require_inside_cache(destination: Path, cache_dir: Path, source_uri: str) -> None:
    """Refuse an entry whose real folder lies outside the real cache folder.

    A link anywhere between the cache folder and the entry would make a cache
    hit return, or a download write, a file outside the cache. The cache
    folder itself may be a link (for example to another disk).
    """
    real_cache = os.path.realpath(cache_dir)
    real_folder = os.path.realpath(destination.parent)
    try:
        inside = os.path.commonpath([real_cache, real_folder]) == real_cache
    except ValueError:  # another drive
        inside = False
    if not inside:
        raise S3Error(f"the asset cache entry for {source_uri} leads out of the asset cache through a link")


def _cache_component(value: str) -> str:
    component = quote(value, safe="-_.~")
    if component in {"", ".", ".."}:
        raise S3Error("S3 asset keys must not contain empty, '.' or '..' components")
    return component


def _asset_cache_dir(env: Mapping[str, str] | None) -> Path:
    source_env = os.environ if env is None else env
    configured = str(source_env.get(ASSET_CACHE_DIR_ENV, "")).strip()
    if configured:
        return Path(configured).expanduser()
    return default_asset_cache_dir(source_env)


def ensure_asset_cache_dir(env: Mapping[str, str] | None = None) -> Path:
    """The asset cache ``env`` selects, created by the current user; resolved.

    ``OVPERF_ASSET_CACHE_DIR`` when set, otherwise the private default. A
    privileged capture resolves it before its worker starts as root and passes
    it on as ``OVPERF_ASSET_CACHE_DIR``, so the root worker uses your cache
    instead of rejecting it (it is not root's) or creating a root-owned one.
    The real folder is returned, so a cache folder that is a link names the
    folder the worker writes into, which the ownership hand-back then walks.
    """
    cache = _asset_cache_dir(env)
    cache.mkdir(parents=True, exist_ok=True)
    return Path(os.path.realpath(cache))


def default_asset_cache_dir(env: Mapping[str, str] | None = None) -> Path:
    """The per-user asset cache, created owner-only.

    ``%LOCALAPPDATA%\\ovperf\\assets`` on Windows, otherwise
    ``$XDG_CACHE_HOME/ovperf/assets`` (``~/.cache/ovperf/assets``). Never a
    shared temporary folder: another local user could plant files there that
    a later run would take for downloaded assets.

    The ``assets`` folder must be yours and writable only by you. Its parent
    ``ovperf`` folder is shared with other ovperf tools, which may create it
    with a group-writable umask (user private groups), so it only has to be
    yours and not writable by everyone; links are refused for both.
    """
    source_env = os.environ if env is None else env
    if os.name == "nt":
        base = str(source_env.get("LOCALAPPDATA", "")).strip() or str(Path.home() / "AppData" / "Local")
    else:
        base = str(source_env.get("XDG_CACHE_HOME", "")).strip() or str(Path.home() / ".cache")
    root = Path(base).expanduser() / "ovperf"
    cache = root / "assets"
    for folder, others_may_not_write in ((root, 0o002), (cache, 0o022)):
        try:
            folder.mkdir(mode=0o700, parents=True)
        except FileExistsError:
            pass
        _require_own_folder(folder, others_may_not_write)
    return cache


def _require_own_folder(folder: Path, others_may_not_write: int) -> None:
    """Refuse a link, a folder someone else owns, or one others can write.

    ``others_may_not_write`` holds the write bits that must be clear: 0o022
    for a private folder, 0o002 for a shared parent.
    """
    if os.name == "nt":
        return
    info = folder.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & others_may_not_write:
        rule = "others cannot write" if others_may_not_write & 0o020 else "not every user can write"
        raise S3Error(
            f"asset cache folder {folder} must be a folder you own that {rule}; "
            f"fix its owner or mode, or set {ASSET_CACHE_DIR_ENV}"
        )


def _safe_path_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "asset"


def _safe_filename(value: str) -> str:
    filename = Path(value).name
    return _safe_path_part(filename)
