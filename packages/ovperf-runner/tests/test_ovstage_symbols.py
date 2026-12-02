# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import io
import shutil
import ssl
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.error import HTTPError

import pytest


BUILD_ID = "00112233445566778899aabbccddeeff10213243"


@pytest.mark.parametrize("server", [None, "", "  ", "http://symbols.example.test",
    "file:///symbols", "symbols.example.test", "https:///symbols",
    "https://symbols.example.test?", "https://symbols.example.test#",
    "https://symbols.example.test?token=secret", "https://symbols.example.test#fragment",
    "https://user:secret@symbols.example.test", "https://symbols.example.test:bad",
    "https://symbols.example.test:0", "https://[invalid", "https://sym bols.example.test"])
def test_missing_or_invalid_server_never_downloads(tmp_path, monkeypatch, server):
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    runtime = tmp_path / "libovstage.so"
    runtime.write_bytes(b"runtime")
    monkeypatch.setattr(symbols, "gnu_build_id", lambda *_args, **_kwargs: BUILD_ID)
    monkeypatch.setattr(symbols, "nsys_supports_debug_symbols", lambda _nsys: True)
    # An explicitly supplied mapping must not fall back to the process environment.
    monkeypatch.setenv("OVPERF_SYMBOL_SERVER_URL", "https://ambient.example.test")
    env = {} if server is None else {"OVPERF_SYMBOL_SERVER_URL": server}
    with pytest.raises(symbols.SymbolPreparationError, match="OVPERF_SYMBOL_SERVER_URL") as error:
        symbols.prepare_symbol_directory(
            runtime, env=env, nsys="nsys", cache_root=tmp_path / "cache",
            opener=lambda *_args, **_kwargs: pytest.fail("must not fetch symbols"),
        )
    assert BUILD_ID in str(error.value)
    assert "secret" not in str(error.value)
    assert not list((tmp_path / "cache" / "objects").glob("*.debug*"))


@pytest.mark.parametrize(
    "trust_source",
    [
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE_DIR",
        "system",
        None,
    ],
)
def test_download_verifies_https_with_worker_ca_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trust_source: str | None,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("local HTTPS verification requires openssl")
    for name in ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    certificate, key = tmp_path / "ca.pem", tmp_path / "key.pem"
    subprocess.run(
        [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
         "-subj", "/CN=localhost", "-addext", "subjectAltName=IP:127.0.0.1",
         "-addext", "basicConstraints=critical,CA:TRUE",
         "-addext", "keyUsage=critical,digitalSignature,keyEncipherment,keyCertSign,cRLSign",
         "-keyout", str(key), "-out", str(certificate)],
        check=True, capture_output=True, timeout=15,
    )
    env = {}
    if trust_source == "system":
        monkeypatch.setattr(symbols, "_SYSTEM_CA_BUNDLE", certificate)
        default_context = ssl.create_default_context

        def create_default_context(*args, **kwargs):
            assert not args and not kwargs  # Keep OpenSSL's default trust roots.
            return default_context(*args, **kwargs)

        monkeypatch.setattr(
            symbols.ssl, "create_default_context", create_default_context
        )
    elif trust_source in ("SSL_CERT_DIR", "REQUESTS_CA_BUNDLE_DIR"):
        certificate_dir = tmp_path / "certs"
        certificate_dir.mkdir()
        shutil.copyfile(certificate, certificate_dir / "ca.pem")
        subprocess.run([openssl, "rehash", str(certificate_dir)], check=True,
                       capture_output=True, timeout=10)
        name = (
            "REQUESTS_CA_BUNDLE"
            if trust_source == "REQUESTS_CA_BUNDLE_DIR"
            else trust_source
        )
        env[name] = str(certificate_dir)
    elif trust_source:
        env[trust_source] = str(certificate)
        if trust_source == "SSL_CERT_FILE":
            # The explicit OpenSSL setting wins over the Requests fallback.
            env["REQUESTS_CA_BUNDLE"] = str(tmp_path / "nonexistent.pem")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", "9")
            self.end_headers()
            self.wfile.write(b"debug-elf")

        def log_message(self, *_args) -> None:
            pass

    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(certificate, key)
    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.socket = server_context.wrap_socket(server.socket, server_side=True)
    # serve_forever() only notices shutdown() between polls, and the stdlib
    # default of 0.5s is otherwise paid in full by this test's teardown.
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    runtime = tmp_path / "libovstage.so"
    runtime.write_bytes(b"runtime-elf")
    env["OVPERF_SYMBOL_SERVER_URL"] = f"https://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(symbols, "gnu_build_id", lambda *_args, **_kwargs: BUILD_ID)
    monkeypatch.setattr(symbols, "nsys_supports_debug_symbols", lambda _nsys: True)
    cache_root = tmp_path / "cache"
    try:
        if trust_source is None:
            with pytest.raises(symbols.SymbolPreparationError, match="CERTIFICATE_VERIFY_FAILED"):
                symbols.prepare_symbol_directory(runtime, env=env, nsys="nsys", cache_root=cache_root)
            assert not list((cache_root / "objects").glob("*.debug*"))
        else:
            prepared = symbols.prepare_symbol_directory(
                runtime, env=env, nsys="nsys", cache_root=cache_root
            )
            assert (prepared.search_path / "libovstage.so").read_bytes() == b"debug-elf"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


class _Response(io.BytesIO):
    headers: dict[str, str] = {}

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        self.close()


class _InterruptedResponse(_Response):
    def __init__(self) -> None:
        super().__init__(b"")
        self._reads = 0

    def read(self, _size: int = -1) -> bytes:
        self._reads += 1
        if self._reads == 1:
            return b"partial"
        raise OSError("connection reset")

    def read1(self, size: int = -1) -> bytes:
        return self.read(size)


class _TruncatedChunkedResponse(_Response):
    def read1(self, _size: int = -1) -> bytes:
        raise IncompleteRead(b"partial", 10)


def test_breakpad_symbol_id_matches_upstream_uuid_format() -> None:
    try:
        symbols = importlib.import_module("ovperf.ovstage_symbols")
    except ModuleNotFoundError:
        pytest.fail("OVStage symbol preparation module is missing", pytrace=False)

    assert (
        symbols.breakpad_symbol_id("000102030405060708090a0b0c0d0e0f10111213")
        == "030201000504070608090A0B0C0D0E0F0"
    )


def test_gnu_build_id_reads_the_complete_identifier(tmp_path: Path) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    expected = "00112233445566778899aabbccddeeff10213243"
    readelf = tmp_path / "readelf"
    readelf.write_text(
        f"#!{sys.executable}\nprint('    Build ID: {expected}')\n",
        encoding="utf-8",
    )
    readelf.chmod(0o755)
    elf = tmp_path / "libovstage.so"
    elf.write_bytes(b"\\x7fELF")

    assert symbols.gnu_build_id(elf, readelf=str(readelf)) == expected


@pytest.mark.parametrize("suffix", ["", "/", "///"])
def test_exact_debug_elf_is_cached_and_staged_for_both_nsys_layouts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    runtime = tmp_path / "runtime" / "libovstage.so"
    runtime.parent.mkdir()
    runtime.write_bytes(b"runtime-elf")
    requested: list[str] = []

    def fake_build_id(path: Path, **_kwargs) -> str:
        assert path.read_bytes() in (b"runtime-elf", b"debug-elf")
        return BUILD_ID

    def open_debug(url: str, *, timeout: int) -> _Response:
        assert timeout == symbols.DOWNLOAD_OPERATION_TIMEOUT_SECONDS
        requested.append(url)
        return _Response(b"debug-elf")

    monkeypatch.setattr(symbols, "gnu_build_id", fake_build_id)
    monkeypatch.setattr(symbols, "nsys_supports_debug_symbols", lambda _nsys: True)

    prepared = symbols.prepare_symbol_directory(
        runtime,
        env={"OVPERF_SYMBOL_SERVER_URL": " https://symbols.example.test/store" + suffix + " "},
        nsys="nsys",
        cache_root=tmp_path / "cache",
        opener=open_debug,
    )

    assert prepared.build_id == BUILD_ID
    assert prepared.source == "download"
    assert requested == [
        "https://symbols.example.test/store/libovstage.so/"
        "33221100554477668899AABBCCDDEEFF0/libovstage.so.debug"
    ]
    by_name = prepared.search_path / "libovstage.so"
    by_build_id = (
        prepared.search_path
        / ".build-id"
        / BUILD_ID[:2]
        / f"{BUILD_ID[2:]}.debug"
    )
    assert by_name.read_bytes() == b"debug-elf"
    assert by_build_id.read_bytes() == b"debug-elf"
    assert by_name.samefile(by_build_id)

    cached = symbols.prepare_symbol_directory(
        runtime, env={}, nsys="nsys", cache_root=tmp_path / "cache",
        opener=lambda *_args, **_kwargs: pytest.fail("cached symbols need no server"),
    )
    assert cached.source == "cache"
    assert cached.search_path == prepared.search_path


def test_same_breakpad_key_with_different_full_build_id_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    runtime = tmp_path / "libovstage.so"
    runtime.write_bytes(b"runtime-elf")
    wrong_build_id = BUILD_ID[:32] + "deadbeef"

    def fake_build_id(path: Path, **_kwargs) -> str:
        return BUILD_ID if path.read_bytes() == b"runtime-elf" else wrong_build_id

    monkeypatch.setattr(symbols, "gnu_build_id", fake_build_id)
    monkeypatch.setattr(symbols, "nsys_supports_debug_symbols", lambda _nsys: True)

    with pytest.raises(symbols.SymbolPreparationError, match="build ID mismatch"):
        symbols.prepare_symbol_directory(
            runtime,
            env={"OVPERF_SYMBOL_SERVER_URL": "https://symbols.example.test/store"},
            nsys="nsys",
            cache_root=tmp_path / "cache",
            opener=lambda *_args, **_kwargs: _Response(b"wrong-debug-elf"),
        )

    assert symbols.breakpad_symbol_id(BUILD_ID) == symbols.breakpad_symbol_id(
        wrong_build_id
    )
    assert not list((tmp_path / "cache" / "objects").glob("*.debug"))


def test_corrupt_cached_candidate_is_replaced_only_after_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    runtime = tmp_path / "libovstage.so"
    runtime.write_bytes(b"runtime-elf")
    cache_root = tmp_path / "cache"
    cached = cache_root / "objects" / f"{BUILD_ID}.debug"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"corrupt-cache")

    def fake_build_id(path: Path, **_kwargs) -> str:
        if path.read_bytes() == b"corrupt-cache":
            raise symbols.SymbolPreparationError("malformed cached ELF")
        return BUILD_ID

    monkeypatch.setattr(symbols, "gnu_build_id", fake_build_id)
    monkeypatch.setattr(symbols, "nsys_supports_debug_symbols", lambda _nsys: True)

    prepared = symbols.prepare_symbol_directory(
        runtime,
        env={"OVPERF_SYMBOL_SERVER_URL": "https://symbols.example.test/store"},
        nsys="nsys",
        cache_root=cache_root,
        opener=lambda *_args, **_kwargs: _Response(b"fresh-debug-elf"),
    )

    assert prepared.source == "download"
    assert cached.read_bytes() == b"fresh-debug-elf"


def test_oversized_download_leaves_no_partial_cache_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    runtime = tmp_path / "libovstage.so"
    runtime.write_bytes(b"runtime-elf")
    cache_root = tmp_path / "cache"
    monkeypatch.setattr(symbols, "gnu_build_id", lambda *_args, **_kwargs: BUILD_ID)
    monkeypatch.setattr(symbols, "nsys_supports_debug_symbols", lambda _nsys: True)
    monkeypatch.setattr(symbols, "MAX_DOWNLOAD_BYTES", 4)

    with pytest.raises(symbols.SymbolPreparationError, match="4-byte limit"):
        symbols.prepare_symbol_directory(
            runtime,
            env={"OVPERF_SYMBOL_SERVER_URL": "https://symbols.example.test/store"},
            nsys="nsys",
            cache_root=cache_root,
            opener=lambda *_args, **_kwargs: _Response(b"12345"),
        )

    objects = cache_root / "objects"
    assert not (objects / f"{BUILD_ID}.debug").exists()
    assert not list(objects.glob(f".{BUILD_ID}.debug.*"))


def test_truncated_content_length_is_rejected_before_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    runtime = tmp_path / "libovstage.so"
    runtime.write_bytes(b"runtime-elf")
    cache_root = tmp_path / "cache"
    response = _Response(b"short")
    response.headers = {"Content-Length": "10"}
    monkeypatch.setattr(symbols, "gnu_build_id", lambda *_args, **_kwargs: BUILD_ID)
    monkeypatch.setattr(symbols, "nsys_supports_debug_symbols", lambda _nsys: True)

    with pytest.raises(symbols.SymbolPreparationError, match="ended after 5 of 10"):
        symbols.prepare_symbol_directory(
            runtime,
            env={"OVPERF_SYMBOL_SERVER_URL": "https://symbols.example.test/store"},
            nsys="nsys",
            cache_root=cache_root,
            opener=lambda *_args, **_kwargs: response,
        )

    objects = cache_root / "objects"
    assert not (objects / f"{BUILD_ID}.debug").exists()
    assert not list(objects.glob(f".{BUILD_ID}.debug.*"))


def test_download_deadline_leaves_no_partial_cache_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    runtime = tmp_path / "libovstage.so"
    runtime.write_bytes(b"runtime-elf")
    cache_root = tmp_path / "cache"
    monkeypatch.setattr(symbols, "gnu_build_id", lambda *_args, **_kwargs: BUILD_ID)
    monkeypatch.setattr(symbols, "nsys_supports_debug_symbols", lambda _nsys: True)
    monkeypatch.setattr(symbols, "DOWNLOAD_TIMEOUT_SECONDS", 0)

    with pytest.raises(symbols.SymbolPreparationError, match="download.*deadline"):
        symbols.prepare_symbol_directory(
            runtime,
            env={"OVPERF_SYMBOL_SERVER_URL": "https://symbols.example.test/store"},
            nsys="nsys",
            cache_root=cache_root,
            opener=lambda *_args, **_kwargs: _Response(b"debug-elf"),
        )

    objects = cache_root / "objects"
    assert not (objects / f"{BUILD_ID}.debug").exists()
    assert not list(objects.glob(f".{BUILD_ID}.debug.*"))


def test_relative_xdg_cache_home_is_ignored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    monkeypatch.setattr(symbols.Path, "home", lambda: tmp_path / "home")

    assert symbols._cache_root({"XDG_CACHE_HOME": "relative-cache"}) == (
        tmp_path / "home" / ".cache" / "ovperf" / "ovstage-symbols"
    )


def test_prepare_discovers_the_installed_ovstage_runtime_without_importing_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    package = tmp_path / "site-packages" / "ovstage"
    runtime = package / "bin" / "libovstage.so"
    runtime.parent.mkdir(parents=True)
    runtime.write_bytes(b"runtime-elf")

    class Distribution:
        version = "0.2.0.377349"

        @staticmethod
        def locate_file(name: str) -> Path:
            assert name == "ovstage"
            return package

    monkeypatch.setattr(
        symbols, "_ovstage_distributions", lambda: [Distribution()], raising=False
    )
    monkeypatch.setattr(symbols, "gnu_build_id", lambda *_args, **_kwargs: BUILD_ID)
    monkeypatch.setattr(symbols, "nsys_supports_debug_symbols", lambda _nsys: True)

    prepared = symbols.prepare_ovstage_symbols(
        {"OVPERF_SYMBOL_SERVER_URL": "https://symbols.example.test/store"},
        nsys="nsys",
        cache_root=tmp_path / "cache",
        opener=lambda *_args, **_kwargs: _Response(b"debug-elf"),
    )

    assert prepared.build_id == BUILD_ID
    assert prepared.search_path.name == BUILD_ID


def test_explicit_symbol_directory_is_validated_without_fetch_or_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    package = tmp_path / "site packages" / "ovstage"
    runtime = package / "bin" / "libovstage.so"
    runtime.parent.mkdir(parents=True)
    runtime.write_bytes(b"runtime-elf")
    symbol_dir = tmp_path / "operator symbols"
    candidate = symbol_dir / ".build-id" / BUILD_ID[:2] / f"{BUILD_ID[2:]}.debug"
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(b"debug-elf")

    class Distribution:
        @staticmethod
        def locate_file(_name: str) -> Path:
            return package

    env = {
        "NSYS_CONFIG_DIRECTIVES": (
            f'KeepThis=true DbgFileSearchPath="{symbol_dir}" Another=value'
        ),
        "DEBUGINFOD_URLS": "https://debuginfod.example.test",
    }
    original = dict(env)
    monkeypatch.setattr(symbols, "_ovstage_distributions", lambda: [Distribution()])
    monkeypatch.setattr(symbols, "gnu_build_id", lambda *_args, **_kwargs: BUILD_ID)
    monkeypatch.setattr(
        symbols,
        "nsys_supports_debug_symbols",
        lambda _nsys: pytest.fail("explicit configuration needs no CLI override"),
    )

    prepared = symbols.prepare_ovstage_symbols(
        env,
        nsys="nsys",
        cache_root=tmp_path / "cache",
        opener=lambda *_args, **_kwargs: pytest.fail("must not fetch symbols"),
    )

    assert prepared.search_path == symbol_dir
    assert prepared.source == "operator"
    assert env == original


def test_prepare_reports_missing_worker_readelf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    package = tmp_path / "ovstage"
    runtime = package / "bin" / "libovstage.so"
    runtime.parent.mkdir(parents=True)
    runtime.write_bytes(b"not-an-elf")

    class Distribution:
        @staticmethod
        def locate_file(_name: str) -> Path:
            return package

    monkeypatch.setattr(symbols, "_ovstage_distributions", lambda: [Distribution()])

    with pytest.raises(symbols.SymbolPreparationError, match="readelf.*not found"):
        symbols.prepare_ovstage_symbols(
            {"PATH": str(tmp_path / "empty-bin")},
            nsys="nsys",
            cache_root=tmp_path / "cache",
        )


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("no notes here", "no GNU build ID"),
        ("Build ID: abc", "malformed GNU build ID"),
    ],
)
def test_gnu_build_id_rejects_missing_or_malformed_identifiers(
    tmp_path: Path,
    output: str,
    expected: str,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    readelf = tmp_path / "readelf"
    readelf.write_text(
        f"#!{sys.executable}\nprint({output!r})\n",
        encoding="utf-8",
    )
    readelf.chmod(0o755)
    elf = tmp_path / "candidate"
    elf.write_bytes(b"fixture")

    with pytest.raises(symbols.SymbolPreparationError, match=expected):
        symbols.gnu_build_id(elf, readelf=str(readelf))


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        ("404", "404"),
        ("timeout", "timed out"),
        ("interrupted", "connection reset"),
        ("truncated chunked response", "7 bytes read"),
    ],
)
def test_retrieval_failures_leave_no_partial_cache_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    expected: str,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    runtime = tmp_path / "libovstage.so"
    runtime.write_bytes(b"runtime-elf")
    cache_root = tmp_path / "cache"
    monkeypatch.setattr(symbols, "gnu_build_id", lambda *_args, **_kwargs: BUILD_ID)
    monkeypatch.setattr(symbols, "nsys_supports_debug_symbols", lambda _nsys: True)

    def fail(url: str, **_kwargs):
        if failure == "404":
            raise HTTPError(url, 404, "missing", None, None)
        if failure == "timeout":
            raise TimeoutError("timed out")
        if failure == "truncated chunked response":
            return _TruncatedChunkedResponse()
        return _InterruptedResponse()

    with pytest.raises(symbols.SymbolPreparationError, match=expected) as error:
        symbols.prepare_symbol_directory(
            runtime,
            env={"OVPERF_SYMBOL_SERVER_URL": "https://symbols.example.test/store"},
            nsys="nsys",
            cache_root=cache_root,
            opener=fail,
        )

    assert BUILD_ID in str(error.value)
    objects = cache_root / "objects"
    assert not (objects / f"{BUILD_ID}.debug").exists()
    assert not list(objects.glob(f".{BUILD_ID}.debug.*"))


def test_concurrent_preparations_publish_one_complete_cache_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    runtime = tmp_path / "libovstage.so"
    runtime.write_bytes(b"runtime-elf")
    cache_root = tmp_path / "cache"
    calls = 0
    calls_lock = threading.Lock()
    monkeypatch.setattr(symbols, "gnu_build_id", lambda *_args, **_kwargs: BUILD_ID)
    monkeypatch.setattr(symbols, "nsys_supports_debug_symbols", lambda _nsys: True)

    def open_debug(*_args, **_kwargs) -> _Response:
        nonlocal calls
        with calls_lock:
            calls += 1
        time.sleep(0.05)
        return _Response(b"debug-elf")

    def prepare():
        return symbols.prepare_symbol_directory(
            runtime,
            env={"OVPERF_SYMBOL_SERVER_URL": "https://symbols.example.test/store"},
            nsys="nsys",
            cache_root=cache_root,
            opener=open_debug,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        prepared = list(executor.map(lambda _index: prepare(), range(2)))

    assert calls == 1
    assert sorted(result.source for result in prepared) == ["cache", "download"]
    assert (cache_root / "objects" / f"{BUILD_ID}.debug").read_bytes() == b"debug-elf"
    assert all(result.search_path == prepared[0].search_path for result in prepared)


def test_interrupted_stage_swap_recovers_the_previous_complete_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    cache_root = tmp_path / "cache"
    cached = cache_root / "objects" / f"{BUILD_ID}.debug"
    backup = cache_root / "staged" / f".{BUILD_ID}.previous"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"debug-elf")
    (backup / ".build-id" / BUILD_ID[:2]).mkdir(parents=True)
    (backup / "libovstage.so").write_bytes(b"previous-debug-elf")
    (backup / ".build-id" / BUILD_ID[:2] / f"{BUILD_ID[2:]}.debug").write_bytes(
        b"previous-debug-elf"
    )
    monkeypatch.setattr(symbols, "gnu_build_id", lambda *_args, **_kwargs: BUILD_ID)
    monkeypatch.setattr(
        symbols.tempfile,
        "mkdtemp",
        lambda *_args, **_kwargs: pytest.fail("complete backup should be restored"),
    )

    stage = symbols._stage(cache_root, BUILD_ID, cached, "readelf")

    assert (stage / "libovstage.so").read_bytes() == b"previous-debug-elf"
    assert not backup.exists()


@pytest.mark.parametrize("count", [0, 2])
def test_prepare_rejects_missing_or_ambiguous_installed_runtimes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    count: int,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")

    class Distribution:
        def __init__(self, root: Path) -> None:
            self.root = root

        def locate_file(self, _name: str) -> Path:
            return self.root

    distributions = []
    for index in range(count):
        root = tmp_path / f"ovstage-{index}"
        runtime = root / "bin" / "libovstage.so"
        runtime.parent.mkdir(parents=True)
        runtime.write_bytes(b"runtime")
        distributions.append(Distribution(root))
    monkeypatch.setattr(symbols, "_ovstage_distributions", lambda: distributions)

    with pytest.raises(
        symbols.SymbolPreparationError,
        match="no selected OVStage" if count == 0 else "multiple installed OVStage",
    ):
        symbols.prepare_ovstage_symbols({}, nsys="nsys", cache_root=tmp_path / "cache")


def test_operator_directory_with_wrong_full_build_is_diagnosed_without_fetch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    runtime = tmp_path / "libovstage.so"
    runtime.write_bytes(b"runtime")
    symbol_dir = tmp_path / "symbols"
    candidate = symbol_dir / "libovstage.so"
    candidate.parent.mkdir()
    candidate.write_bytes(b"wrong-debug")
    wrong_build_id = BUILD_ID[:32] + "deadbeef"

    def fake_build_id(path: Path, **_kwargs) -> str:
        return BUILD_ID if path == runtime else wrong_build_id

    monkeypatch.setattr(symbols, "gnu_build_id", fake_build_id)

    with pytest.raises(
        symbols.SymbolPreparationError,
        match=f"expected|{BUILD_ID}",
    ):
        symbols.prepare_symbol_directory(
            runtime,
            env={"NSYS_CONFIG_DIRECTIVES": f'DbgFileSearchPath="{symbol_dir}"'},
            nsys="nsys",
            cache_root=tmp_path / "cache",
            opener=lambda *_args, **_kwargs: pytest.fail("must not fetch"),
        )


def test_explicit_empty_operator_directory_is_not_replaced_by_a_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    runtime = tmp_path / "libovstage.so"
    runtime.write_bytes(b"runtime")
    monkeypatch.setattr(symbols, "gnu_build_id", lambda *_args, **_kwargs: BUILD_ID)

    with pytest.raises(symbols.SymbolPreparationError, match="operator-managed"):
        symbols.prepare_symbol_directory(
            runtime,
            env={"NSYS_CONFIG_DIRECTIVES": 'DbgFileSearchPath=""'},
            nsys="nsys",
            cache_root=tmp_path / "cache",
            opener=lambda *_args, **_kwargs: pytest.fail("must not fetch"),
        )


@pytest.mark.parametrize(
    "env",
    [
        {"XDG_CACHE_HOME": "~ovperf-user-that-does-not-exist/cache"},
        {
            "NSYS_CONFIG_DIRECTIVES": (
                'DbgFileSearchPath="~ovperf-user-that-does-not-exist/symbols"'
            )
        },
    ],
)
def test_unexpandable_symbol_paths_are_recoverable_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    runtime = tmp_path / "libovstage.so"
    runtime.write_bytes(b"runtime")
    monkeypatch.setattr(symbols, "gnu_build_id", lambda *_args, **_kwargs: BUILD_ID)
    monkeypatch.setattr(symbols, "nsys_supports_debug_symbols", lambda _nsys: True)

    with pytest.raises(symbols.SymbolPreparationError, match=BUILD_ID):
        symbols.prepare_symbol_directory(
            runtime,
            env=env,
            nsys="nsys",
            opener=lambda *_args, **_kwargs: pytest.fail("must not fetch"),
        )


def test_unsupported_nsys_symbol_setting_is_diagnosed_before_fetch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbols = importlib.import_module("ovperf.ovstage_symbols")
    runtime = tmp_path / "libovstage.so"
    runtime.write_bytes(b"runtime")
    nsys = tmp_path / "nsys"
    nsys.write_text(f"#!{sys.executable}\nprint('no symbol option')\n", encoding="utf-8")
    nsys.chmod(0o755)
    monkeypatch.setattr(symbols, "gnu_build_id", lambda *_args, **_kwargs: BUILD_ID)

    with pytest.raises(symbols.SymbolPreparationError, match="--debug-symbols"):
        symbols.prepare_symbol_directory(
            runtime,
            env={"OVPERF_SYMBOL_SERVER_URL": "https://symbols.example.test/store"},
            nsys=str(nsys),
            cache_root=tmp_path / "cache",
            opener=lambda *_args, **_kwargs: pytest.fail("must not fetch"),
        )
