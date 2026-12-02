# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import re
import shutil
import ssl
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from http.client import HTTPException
from importlib import metadata
from pathlib import Path
from typing import BinaryIO, Callable, Iterator, Mapping
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, build_opener, urlopen

_BUILD_ID_DIRECTORY = '.build-id'
_OVSTAGE_LIBRARY = 'libovstage.so'


READELF_TIMEOUT_SECONDS = 10
NSYS_HELP_TIMEOUT_SECONDS = 10
DOWNLOAD_TIMEOUT_SECONDS = 60
DOWNLOAD_OPERATION_TIMEOUT_SECONDS = 10
MAX_DOWNLOAD_BYTES = 4 * 1024**3
DOWNLOAD_CHUNK_BYTES = 1024**2
_SYSTEM_CA_BUNDLE = Path("/etc/ssl/certs/ca-certificates.crt")
_DEBUG_PATH_DIRECTIVE = re.compile(
    r"(?:^|[\s;,])DbgFileSearchPath\s*=\s*"
    r'(?:"([^"]*)"|\'([^\']*)\'|([^\s;,]+))'
)


class SymbolPreparationError(RuntimeError):
    pass


@dataclass(frozen=True)
class PreparedOvstageSymbols:
    search_path: Path
    build_id: str
    source: str


def breakpad_symbol_id(build_id: str) -> str:
    """Return Breakpad's ELF module identifier for a GNU build ID."""
    raw = bytes.fromhex(build_id)
    if not raw:
        raise ValueError("GNU build ID is empty")
    identifier = (raw + bytes(16))[:16]
    swapped = (
        identifier[:4][::-1]
        + identifier[4:6][::-1]
        + identifier[6:8][::-1]
        + identifier[8:]
    )
    return swapped.hex().upper() + "0"


def gnu_build_id(path: Path, *, readelf: str = "readelf") -> str:
    """Read one complete GNU build ID from an ELF file."""
    try:
        completed = subprocess.run(
            [readelf, "-n", str(path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=READELF_TIMEOUT_SECONDS,
            env={**os.environ, "LC_ALL": "C"},  # The parsed labels are not translated.
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SymbolPreparationError(f"could not run {readelf}: {exc}") from exc
    if completed.returncode:
        detail = (completed.stderr or completed.stdout).strip()
        raise SymbolPreparationError(
            f"{path} is not a readable ELF: {detail or f'{readelf} exited {completed.returncode}'}"
        )
    identifiers = {
        match.lower()
        for match in re.findall(r"Build ID:\s*([0-9a-fA-F]+)", completed.stdout)
    }
    if len(identifiers) != 1:
        raise SymbolPreparationError(
            f"{path} has {'no' if not identifiers else 'multiple'} GNU build IDs"
        )
    build_id = identifiers.pop()
    if len(build_id) % 2:
        raise SymbolPreparationError(f"{path} has a malformed GNU build ID")
    return build_id


def nsys_supports_debug_symbols(nsys: str) -> bool:
    try:
        completed = subprocess.run(
            [nsys, "profile", "--help=symbols"],
            capture_output=True,
            text=True,
            check=False,
            timeout=NSYS_HELP_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0 and "--debug-symbols" in completed.stdout


def _cache_root(env: Mapping[str, str]) -> Path:
    configured = env.get("XDG_CACHE_HOME", "").strip()
    configured_path = Path(configured).expanduser() if configured else None
    base = (
        configured_path
        if configured_path is not None and configured_path.is_absolute()
        else Path.home() / ".cache"
    )
    return base / "ovperf" / "ovstage-symbols"


@contextmanager
def _build_lock(cache_root: Path, build_id: str, deadline: float | None = None) -> Iterator[None]:
    import fcntl

    lock_dir = cache_root / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / f"{build_id}.lock").open("a+b") as lock:
        if deadline is None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        else:
            while True:
                if time.monotonic() >= deadline:
                    raise SymbolPreparationError("symbol-cache lock exceeded the resolution deadline")
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(min(0.05, max(0, deadline - time.monotonic())))
        yield


def _symbol_server_url(env: Mapping[str, str]) -> str:
    server = env.get("OVPERF_SYMBOL_SERVER_URL", "").strip().rstrip("/")
    if not server:
        raise SymbolPreparationError(
            "symbol downloads are disabled; configure OVPERF_SYMBOL_SERVER_URL "
            "or an exact-build DbgFileSearchPath"
        )
    try:
        endpoint = urlsplit(server)
        valid = (endpoint.scheme == "https" and endpoint.hostname
                 and endpoint.port != 0 and endpoint.username is None
                 and endpoint.password is None and "?" not in server
                 and "#" not in server and not any(c.isspace() for c in server))
    except ValueError:
        valid = False
    if not valid:
        raise SymbolPreparationError(
            "OVPERF_SYMBOL_SERVER_URL must be an HTTPS base URL "
            "without credentials, query, or fragment"
        )
    return server


class _HTTPSOnlyRedirect(HTTPRedirectHandler):
    """Follow redirects only to HTTPS, like the configured symbol server."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise SymbolPreparationError("symbol server redirected to a non-HTTPS URL")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download_context(env):
    context = ssl.create_default_context()
    cafile = env.get("SSL_CERT_FILE") or env.get("REQUESTS_CA_BUNDLE") or None
    capath = env.get("SSL_CERT_DIR") or None
    if cafile:
        if not env.get("SSL_CERT_FILE") and Path(cafile).is_dir():
            context.load_verify_locations(capath=cafile)
        else:
            context.load_verify_locations(cafile=cafile)
    if capath:
        context.load_verify_locations(capath=capath)
    # Standalone Python can default to the absent /etc/ssl/cert.pem while
    # the host's installed CA roots live in this system bundle.
    if not cafile and not capath and _SYSTEM_CA_BUNDLE.is_file():
        context.load_verify_locations(cafile=str(_SYSTEM_CA_BUNDLE))
    return context


def _write_download(response, output, deadline, expected_size):
    total = 0
    read = getattr(response, "read1", response.read)
    while True:
        if time.monotonic() >= deadline:
            raise SymbolPreparationError("symbol download exceeded its deadline")
        chunk = read(DOWNLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_DOWNLOAD_BYTES:
            raise SymbolPreparationError(
                f"symbol response exceeds the {MAX_DOWNLOAD_BYTES}-byte limit"
            )
        output.write(chunk)
    if expected_size is not None and total != expected_size:
        raise SymbolPreparationError(
            f"symbol download ended after {total} of {expected_size} bytes"
        )
    output.flush()
    os.fsync(output.fileno())


def _download(
    url: str,
    destination: Path,
    *,
    env: Mapping[str, str],
    opener: Callable[..., BinaryIO],
    deadline: float | None = None,
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    complete = False
    # A caller's deadline (ovperf-profile-symbols --timeout) bounds the whole
    # transfer; without one, each download gets DOWNLOAD_TIMEOUT_SECONDS.
    if deadline is None:
        deadline = time.monotonic() + DOWNLOAD_TIMEOUT_SECONDS
    try:
        context = _download_context(env)
        if opener is urlopen:
            response = build_opener(HTTPSHandler(context=context), _HTTPSOnlyRedirect).open(
                url, timeout=DOWNLOAD_OPERATION_TIMEOUT_SECONDS
            )
        else:
            response = opener(url, timeout=DOWNLOAD_OPERATION_TIMEOUT_SECONDS)
        with response:
            content_length = response.headers.get("Content-Length")
            expected_size = int(content_length) if content_length is not None else None
            if expected_size is not None and expected_size < 0:
                raise SymbolPreparationError("symbol response has a negative size")
            if expected_size is not None and expected_size > MAX_DOWNLOAD_BYTES:
                raise SymbolPreparationError(
                    f"symbol response exceeds the {MAX_DOWNLOAD_BYTES}-byte limit"
                )
            with tempfile.NamedTemporaryFile(
                prefix=f".{destination.name}.",
                dir=destination.parent,
                delete=False,
            ) as output:
                temp_path = Path(output.name)
                _write_download(response, output, deadline, expected_size)
        complete = True
        return temp_path
    except (OSError, ValueError, HTTPException) as exc:
        raise SymbolPreparationError(f"symbol download failed: {exc}") from exc
    finally:
        if temp_path is not None and not complete:
            temp_path.unlink(missing_ok=True)


def _matches_build_id(path: Path, build_id: str, readelf: str) -> bool:
    try:
        return path.is_file() and gnu_build_id(path, readelf=readelf) == build_id
    except (OSError, SymbolPreparationError):
        return False


def _operator_symbol_paths(
    env: Mapping[str, str],
) -> tuple[Path, ...] | None:
    match = _DEBUG_PATH_DIRECTIVE.search(env.get("NSYS_CONFIG_DIRECTIVES", ""))
    if match is None:
        return None
    value = next(group for group in match.groups() if group is not None)
    return tuple(Path(part).expanduser() for part in value.split(os.pathsep) if part)


def _operator_symbols(
    runtime: Path,
    build_id: str,
    roots: tuple[Path, ...],
    readelf: str,
) -> PreparedOvstageSymbols:
    mismatches: list[str] = []
    for root in roots:
        candidates = (
            root / _BUILD_ID_DIRECTORY / build_id[:2] / f"{build_id[2:]}.debug",
            root / runtime.name,
        )
        for candidate in candidates:
            if not candidate.is_file():
                continue
            try:
                candidate_id = gnu_build_id(candidate, readelf=readelf)
            except SymbolPreparationError as exc:
                mismatches.append(f"{candidate}: {exc}")
                continue
            if candidate_id == build_id:
                return PreparedOvstageSymbols(root, build_id, "operator")
            mismatches.append(f"{candidate}: build ID {candidate_id}")
    detail = "; ".join(mismatches) if mismatches else "no candidate in configured paths"
    raise SymbolPreparationError(
        "operator-managed DbgFileSearchPath needs exact library build ID "
        f"{build_id}: {detail}"
    )


def _install_symbol_stage(temporary, stage, backup):
    if backup.exists():
        shutil.rmtree(backup)
    if stage.exists():
        os.replace(stage, backup)
    try:
        os.replace(temporary, stage)
    except OSError:
        if backup.exists() and not stage.exists():
            os.replace(backup, stage)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def _stage(cache_root: Path, build_id: str, cached: Path, readelf: str, module_name: str = _OVSTAGE_LIBRARY) -> Path:
    stage_parent = cache_root / "staged"
    if module_name != _OVSTAGE_LIBRARY:
        stage_parent /= module_name
    stage_parent.mkdir(parents=True, exist_ok=True)
    stage = stage_parent / build_id
    backup = stage_parent / f".{build_id}.previous"
    named = stage / module_name
    build_id_path = stage / _BUILD_ID_DIRECTORY / build_id[:2] / f"{build_id[2:]}.debug"
    if _matches_build_id(named, build_id, readelf) and _matches_build_id(
        build_id_path, build_id, readelf
    ):
        if backup.exists():
            shutil.rmtree(backup)
        return stage

    backup_named = backup / module_name
    backup_build_id = (
        backup / _BUILD_ID_DIRECTORY / build_id[:2] / f"{build_id[2:]}.debug"
    )
    if _matches_build_id(backup_named, build_id, readelf) and _matches_build_id(
        backup_build_id, build_id, readelf
    ):
        if stage.exists():
            shutil.rmtree(stage)
        os.replace(backup, stage)
        return stage

    temporary = Path(tempfile.mkdtemp(prefix=f".{build_id}.", dir=stage_parent))
    try:
        (temporary / _BUILD_ID_DIRECTORY / build_id[:2]).mkdir(parents=True)
        os.link(cached, temporary / module_name)
        os.link(
            cached,
            temporary / _BUILD_ID_DIRECTORY / build_id[:2] / f"{build_id[2:]}.debug",
        )
        _install_symbol_stage(temporary, stage, backup)
        return stage
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def prepare_symbol_directory(
    runtime: Path,
    *,
    env: Mapping[str, str],
    nsys: str | None,
    cache_root: Path | None = None,
    opener: Callable[..., BinaryIO] = urlopen,
    deadline: float | None = None,
) -> PreparedOvstageSymbols:
    """Fetch, validate, and stage exact-build OV-library symbols for Nsight.

    Pass nsys=None for post-capture resolution, which does not use profile flags.
    Downloads require OVPERF_SYMBOL_SERVER_URL in env; local symbols need none.
    """
    readelf = shutil.which("readelf", path=env.get("PATH"))
    if readelf is None:
        raise SymbolPreparationError(
            "readelf was not found on PATH; install GNU binutils"
        )
    build_id = gnu_build_id(runtime, readelf=readelf)
    try:
        operator_paths = _operator_symbol_paths(env)
        if operator_paths is not None:
            return _operator_symbols(runtime, build_id, operator_paths, readelf)
        if nsys is not None and not nsys_supports_debug_symbols(nsys):
            raise SymbolPreparationError(
                f"{nsys} does not advertise the supported --debug-symbols setting"
            )
        root = cache_root or _cache_root(env)
        cached = root / "objects" / f"{build_id}.debug"
        with _build_lock(root, build_id, deadline):
            if _matches_build_id(cached, build_id, readelf):
                source = "cache"
            else:
                server = _symbol_server_url(env)
                key = breakpad_symbol_id(build_id)
                url = f"{server}/{runtime.name}/{key}/{runtime.name}.debug"
                downloaded = _download(url, cached, env=env, opener=opener, deadline=deadline)
                try:
                    candidate_id = gnu_build_id(downloaded, readelf=readelf)
                    if candidate_id != build_id:
                        raise SymbolPreparationError(
                            "downloaded debug ELF build ID mismatch: "
                            f"expected {build_id}, got {candidate_id}"
                        )
                    os.replace(downloaded, cached)
                finally:
                    downloaded.unlink(missing_ok=True)
                source = "download"
            return PreparedOvstageSymbols(
                search_path=_stage(root, build_id, cached, readelf, runtime.name),
                build_id=build_id,
                source=source,
            )
    except (OSError, RuntimeError) as exc:
        raise SymbolPreparationError(
            f"{runtime.name} GNU build ID {build_id}: {exc}"
        ) from exc


def _ovstage_distributions():
    return list(metadata.distributions(name="ovstage"))


def prepare_ovstage_symbols(
    env: Mapping[str, str],
    *,
    nsys: str,
    cache_root: Path | None = None,
    opener: Callable[..., BinaryIO] = urlopen,
) -> PreparedOvstageSymbols:
    """Prepare symbols for the one OVStage runtime installed in this environment."""
    runtimes = {
        Path(distribution.locate_file("ovstage")).resolve()
        / "bin"
        / _OVSTAGE_LIBRARY
        for distribution in _ovstage_distributions()
    }
    if not runtimes:
        raise SymbolPreparationError(
            "no selected OVStage runtime is installed; install the ovstage wheel "
            "the workload uses before capture"
        )
    if len(runtimes) != 1:
        raise SymbolPreparationError(
            "multiple installed OVStage runtimes are ambiguous: "
            + ", ".join(str(path) for path in sorted(runtimes))
        )
    runtime = runtimes.pop()
    if not runtime.is_file():
        raise SymbolPreparationError(
            f"selected OVStage runtime is missing {runtime}"
        )
    return prepare_symbol_directory(
        runtime,
        env=env,
        nsys=nsys,
        cache_root=cache_root,
        opener=opener,
    )
