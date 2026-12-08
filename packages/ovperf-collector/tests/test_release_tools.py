# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import types
import urllib.error
import zipfile
from pathlib import Path
from urllib.request import BaseHandler, ProxyHandler, build_opener
from urllib.response import addinfourl

import pytest


MODULE_PATH = Path(__file__).parents[1] / "tools" / "collector_release.py"
SPEC = importlib.util.spec_from_file_location("collector_release", MODULE_PATH)
assert SPEC and SPEC.loader
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)


def _package_tree(root: Path, version: str = "0.2.0") -> Path:
    package = root / "collector"
    (package / "src" / "ovperf_collector").mkdir(parents=True)
    (package / "c" / "include" / "ovperf_collector").mkdir(parents=True)
    (package / "pyproject.toml").write_text(
        f'[project]\nname = "ovperf-collector"\nversion = "{version}"\n'
    )
    (package / "setup.py").write_text(f'setup(name="ovperf-collector", version="{version}")\n')
    (package / "CMakeLists.txt").write_text(
        f"project(ovperf_collector VERSION {version} LANGUAGES C CXX)\n"
    )
    (package / "src" / "ovperf_collector" / "_binding.py").write_text(
        f'WRAPPER_VERSION = "{version}"\n'
    )
    major, minor, patch = version.split(".")
    (package / "c" / "include" / "ovperf_collector" / "ovperf_collector.h").write_text(
        f"#define OVPC_VERSION_MAJOR {major}\n"
        f"#define OVPC_VERSION_MINOR {minor}\n"
        f"#define OVPC_VERSION_PATCH {patch}\n"
    )
    return package


def _reader(responses: dict[str, object]):
    return lambda path: responses.get(path)


@pytest.fixture
def github_transport(monkeypatch):
    requests, responses = [], []

    class Transport(BaseHandler):
        handler_order = 400

        def https_open(self, request):
            requests.append(request)
            result = responses.pop(0) if responses else (200, {}, b'{"id": 7}')
            if isinstance(result, Exception):
                raise result
            status, headers, body = result
            response = addinfourl(io.BytesIO(body), headers, request.full_url, status)
            response.msg = "server detail: test-secret"
            return response

        http_open = https_open

    monkeypatch.setattr(release.urllib.request, "_opener", None)
    monkeypatch.setattr(release.urllib.request, "build_opener", lambda *handlers:
                        build_opener(ProxyHandler({}), Transport(), *handlers))
    return requests, responses


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("target", ["https://elsewhere.example/asset", "http://api.github.com/asset"])
def test_github_reader_refuses_authenticated_redirects(github_transport, status, target):
    requests, responses = github_transport
    responses.append((status, {"location": target}, b""))
    read = release.github_reader("https://api.github.com", "owner/repository", "test-secret")
    failure = None
    try:
        read("releases/tags/collector-v0.4.6")
    except release.ReleaseError as error:
        failure = str(error)

    assert [(request.full_url, request.get_header("Authorization"), request.timeout)
            for request in requests] == [(
                "https://api.github.com/repos/owner/repository/releases/tags/collector-v0.4.6",
                "Bearer test-secret", 30,
            )]
    assert failure == f"GitHub preflight failed with HTTP {status}"


def test_github_reader_preserves_authenticated_json_requests(github_transport):
    requests, _ = github_transport
    read = release.github_reader("https://api.github.com/", "owner/repository", "test-secret")
    assert read("") == {"id": 7}
    assert len(requests) == 1
    request = requests[0]
    assert request.full_url == "https://api.github.com/repos/owner/repository"
    assert request.get_header("Authorization") == "Bearer test-secret"
    assert request.get_header("Accept") == "application/vnd.github+json"
    assert request.get_header("X-github-api-version") == "2022-11-28"
    assert request.timeout == 30


@pytest.mark.parametrize("status", [404, 401, 403, 500])
def test_github_reader_preserves_http_error_handling(github_transport, status):
    requests, responses = github_transport
    responses.append((status, {}, b"test-secret"))
    read = release.github_reader("https://api.github.com", "owner/repository", "test-secret")
    if status == 404:
        assert read("") is None
    else:
        with pytest.raises(release.ReleaseError) as failure:
            read("")
        assert str(failure.value) == f"GitHub preflight failed with HTTP {status}"
    assert len(requests) == 1


@pytest.mark.parametrize("error", [TimeoutError("timed out"), urllib.error.URLError("offline")])
def test_github_reader_preserves_transport_errors(github_transport, error):
    requests, responses = github_transport
    responses.append(error)
    read = release.github_reader("https://api.github.com", "owner/repository", "test-secret")
    with pytest.raises(type(error)) as failure:
        read("")
    assert failure.value is error
    assert len(requests) == 1 and requests[0].timeout == 30


def test_static_versions_and_collector_tag_must_match(tmp_path: Path) -> None:
    package = _package_tree(tmp_path)

    versions = release.validate_static_versions(package, "collector-v0.2.0")

    assert versions == {
        "cmake": "0.2.0",
        "project": "0.2.0",
        "setup": "0.2.0",
        "wrapper": "0.2.0",
        "c_api": "0.2.0",
    }
    with pytest.raises(release.ReleaseError, match="collector-v0.2.0"):
        release.validate_static_versions(package, "collector-v0.2.1")


def test_static_version_drift_is_rejected(tmp_path: Path) -> None:
    package = _package_tree(tmp_path)
    binding = package / "src" / "ovperf_collector" / "_binding.py"
    binding.write_text('WRAPPER_VERSION = "0.3.0"\n')

    with pytest.raises(release.ReleaseError, match="version mismatch"):
        release.validate_static_versions(package)


def test_cmake_version_drift_is_rejected(tmp_path: Path) -> None:
    package = _package_tree(tmp_path)
    (package / "CMakeLists.txt").write_text(
        "project(ovperf_collector VERSION 0.2.2 LANGUAGES C CXX)\n"
    )

    with pytest.raises(release.ReleaseError, match=r"cmake=0\.2\.2"):
        release.validate_static_versions(package)


def test_existing_release_is_always_rejected() -> None:
    read = _reader({"releases/tags/collector-v0.2.0": {"id": 7}})

    with pytest.raises(release.ReleaseError, match="already exists"):
        release.validate_release_target(read, "collector-v0.2.0", "abc123")


@pytest.mark.parametrize(
    "target,objects",
    [
        ({"type": "commit", "sha": "abc123"}, {}),
        (
            {"type": "tag", "sha": "tag-object"},
            {"git/tags/tag-object": {"object": {"type": "commit", "sha": "abc123"}}},
        ),
    ],
)
def test_existing_source_tag_may_resolve_to_build_commit(target, objects) -> None:
    responses = {
        "git/ref/tags/collector-v0.2.0": {"object": target},
        **objects,
    }

    release.validate_release_target(_reader(responses), "collector-v0.2.0", "abc123")


def test_annotated_tag_pointing_elsewhere_is_rejected() -> None:
    read = _reader(
        {
            "git/ref/tags/collector-v0.2.0": {
                "object": {"type": "tag", "sha": "tag-object"}
            },
            "git/tags/tag-object": {
                "object": {"type": "commit", "sha": "different"}
            },
        }
    )

    with pytest.raises(release.ReleaseError, match="does not point to build commit"):
        release.validate_release_target(read, "collector-v0.2.0", "abc123")


def test_missing_source_tag_is_rejected() -> None:
    with pytest.raises(release.ReleaseError, match="does not exist"):
        release.validate_release_target(_reader({}), "collector-v0.2.0", "abc123")


LICENSE_PAYLOADS = {"LICENSE": b"Apache-2.0 license text", "LICENSE-NVTX.txt": b"Apache-2.0 WITH LLVM-exception text",
                    "LICENSE-NVML.txt": b"NVIDIA NVML declaration notice",
                    "LICENSE-MINGW-W64.txt": b"MinGW-w64 runtime notices", "LICENSE-LLVM.txt": b"LLVM runtime license",
                    "third_party/nvtx3/LICENSE.txt": b"NVTX copyright notices",
                    "THIRD-PARTY-NOTICES.txt": b"Component attributions"}


def _write_sdist(path: Path, *, include_nvtx_detail: bool = True, include_test_tools: bool = True,
                 prebuilt: str | None = None, version="0.2.0") -> None:
    names = [
        "ovperf_collector-0.2.0/c/include/ovperf_collector/ovperf_collector.h",
        "ovperf_collector-0.2.0/c/src/ovpc_api.c",
        "ovperf_collector-0.2.0/third_party/nvtx3/nvToolsExt.h",
    ]
    if include_nvtx_detail:
        names.append("ovperf_collector-0.2.0/third_party/nvtx3/nvtxDetail/nvtxImplCore.h")
    if include_test_tools:
        names.extend([
            "ovperf_collector-0.2.0/tests/conftest.py",
            "ovperf_collector-0.2.0/tools/collector_release.py",
            "ovperf_collector-0.2.0/tools/nvml_header.py",
            "ovperf_collector-0.2.0/tools/nvml_header.json",
            "ovperf_collector-0.2.0/cmake/nvml.cmake",
        ])
    if prebuilt:
        names.append("ovperf_collector-0.2.0/src/ovperf_collector/" + prebuilt)
    with tarfile.open(path, "w:gz") as archive:
        for suffix, payload in LICENSE_PAYLOADS.items():
            info = tarfile.TarInfo(f"ovperf_collector-{version}/" + suffix)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        for name in names:
            info = tarfile.TarInfo(name.replace("ovperf_collector-0.2.0/", f"ovperf_collector-{version}/"))
            info.size = 1
            archive.addfile(info, io.BytesIO(b"x"))


# The native build inputs among what _write_sdist writes, as a 0.5.0 or newer
# wheel carries them.
NATIVE_SOURCES = {
    name: b"x" for name in ("c/include/ovperf_collector/ovperf_collector.h", "c/src/ovpc_api.c",
                            "third_party/nvtx3/nvToolsExt.h", "third_party/nvtx3/nvtxDetail/nvtxImplCore.h",
                            "tools/nvml_header.py", "tools/nvml_header.json")
} | {"third_party/nvtx3/LICENSE.txt": LICENSE_PAYLOADS["third_party/nvtx3/LICENSE.txt"]}


def _write_wheel(path: Path, native="ovperf_collector/libovperf_collector.so.0", version="0.2.0",
                 wheel_tag=None, sources: dict[str, bytes] | None = None) -> None:
    if sources is None:
        sources = NATIVE_SOURCES if tuple(map(int, version.split("."))) >= (0, 5, 0) else {}
    with zipfile.ZipFile(path, "w") as archive:
        for suffix, payload in LICENSE_PAYLOADS.items():
            archive.writestr(f"ovperf_collector-{version}.dist-info/licenses/" + suffix, payload)
        for name, payload in sources.items():
            archive.writestr("ovperf_collector/sdk/source/" + name, payload)
        if native:
            archive.writestr(native, b"native")
        archive.writestr(
            f"ovperf_collector-{version}.dist-info/METADATA",
            f"Metadata-Version: 2.4\nName: ovperf-collector\nVersion: {version}\n",
        )
        tag = wheel_tag or "-".join(path.stem.rsplit("-", 3)[-3:])
        archive.writestr(f"ovperf_collector-{version}.dist-info/WHEEL",
                         f"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: {tag}\n")


@pytest.mark.parametrize("version", ["0.4.8", "0.5.0", "0.10.0"])
@pytest.mark.parametrize("layout", ["modern", "flat", "duplicate", "missing", "changed"])
def test_license_layout_contract_by_release_version(tmp_path, version, layout):
    sdist = tmp_path / f"ovperf_collector-{version}.tar.gz"
    wheel = tmp_path / f"ovperf_collector-{version}-py3-none-manylinux_2_35_x86_64.whl"
    _write_sdist(sdist, version=version)
    _write_wheel(wheel, version=version)
    prefix = f"ovperf_collector-{version}.dist-info/"
    modern = prefix + "licenses/LICENSE-NVTX.txt"
    with zipfile.ZipFile(wheel) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    if layout in ("flat", "duplicate"):
        entries[prefix + "LICENSE-NVTX.txt"] = entries[modern]
    if layout in ("flat", "missing"):
        del entries[modern]
    if layout == "changed":
        entries[modern] = b"changed attribution"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, payload in entries.items():
            archive.writestr(name, payload)
    if layout == "modern" or (version == "0.4.8" and layout == "flat"):
        release.validate_distributions(sdist, wheel, version)
    else:
        with pytest.raises(release.ReleaseError, match="license"):
            release.validate_distributions(sdist, wheel, version)


@pytest.mark.parametrize("damage", [None, "directories", "missing", "changed", "extra", "nvml", "none"])
def test_wheel_from_050_carries_the_native_build_inputs_of_its_sdist(tmp_path, damage):
    sdist = tmp_path / "ovperf_collector-0.5.0.tar.gz"
    wheel = tmp_path / "ovperf_collector-0.5.0-py3-none-manylinux_2_35_x86_64.whl"
    _write_sdist(sdist, version="0.5.0")
    sources = dict(NATIVE_SOURCES)
    if damage == "missing":
        del sources["third_party/nvtx3/LICENSE.txt"]
    elif damage == "changed":
        sources["c/src/ovpc_api.c"] = b"another build input"
    elif damage == "extra":
        sources["c/src/ovpc_unreviewed.c"] = b"x"
    elif damage == "nvml":
        sources["c/include/nvml.h"] = b"build-only header"
    elif damage == "none":
        sources = {}
    _write_wheel(wheel, version="0.5.0", sources=sources)
    if damage == "directories":
        # Explicit folder entries, as auditwheel writes them, are no files.
        with zipfile.ZipFile(wheel, "a") as archive:
            for folder in ("ovperf_collector/sdk/", "ovperf_collector/sdk/source/", "ovperf_collector/sdk/source/c/"):
                archive.writestr(folder, b"")
    if damage in (None, "directories"):
        assert release.validate_distributions(sdist, wheel, "0.5.0")["wheel"] == wheel.name
    else:
        with pytest.raises(release.ReleaseError, match="native build inputs differ|NVML build"):
            release.validate_distributions(sdist, wheel, "0.5.0")


def test_wheels_before_050_carry_no_native_build_inputs_to_check(tmp_path):
    sdist = tmp_path / "ovperf_collector-0.4.8.tar.gz"
    wheel = tmp_path / "ovperf_collector-0.4.8-py3-none-manylinux_2_35_x86_64.whl"
    _write_sdist(sdist, version="0.4.8")
    _write_wheel(wheel, version="0.4.8")
    assert release.validate_distributions(sdist, wheel, "0.4.8")["wheel"] == wheel.name


@pytest.mark.parametrize("changed", [None, "wheel", "sdist"])
def test_source_free_050_review_requires_both_recorded_archives(tmp_path, monkeypatch, changed):
    sdist = tmp_path / "ovperf_collector-0.5.0.tar.gz"
    wheel = tmp_path / "ovperf_collector-0.5.0-py3-none-manylinux_2_35_x86_64.whl"
    _write_sdist(sdist, version="0.5.0")
    _write_wheel(wheel, version="0.5.0", sources={})
    sdist_hash = hashlib.sha256(sdist.read_bytes()).hexdigest()
    wheel_hash = hashlib.sha256(wheel.read_bytes()).hexdigest()
    monkeypatch.setattr(release, "_PRE_SOURCE_050_WHEELS", {sdist_hash: {wheel_hash}})
    if changed == "wheel":
        with zipfile.ZipFile(wheel, "a") as archive:
            archive.comment = b"repacked"
    elif changed == "sdist":
        with sdist.open("ab") as stream:
            stream.write(b"\0")
    if changed is None:
        assert release.validate_distributions(sdist, wheel, "0.5.0")["wheel"] == wheel.name
    else:
        with pytest.raises(release.ReleaseError, match="native build inputs differ"):
            release.validate_distributions(sdist, wheel, "0.5.0")


def test_installed_050_without_source_api_requires_recorded_package_contents(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(MODULE_PATH.parent))
    import verify_installed_wheel as smoke

    package = tmp_path / "ovperf_collector"
    package.mkdir()
    module = package / "__init__.py"
    module.write_bytes(b"old package")
    module_hash = hashlib.sha256(module.read_bytes()).hexdigest()
    manifest = f"{module_hash}  ovperf_collector/__init__.py\n".encode()
    monkeypatch.setattr(smoke, "_PRE_SOURCE_050_PACKAGES", {hashlib.sha256(manifest).hexdigest()})
    monkeypatch.setattr(smoke, "collector", types.SimpleNamespace(__file__=str(module)))
    (package / "__pycache__").mkdir()
    (package / "__pycache__/example.pyc").write_bytes(b"installer bytecode")
    smoke.verify_native_sources("0.5.0")
    module.write_bytes(b"unrecognized build")
    smoke.verify_native_sources("0.4.8")
    with pytest.raises(AssertionError, match="native_source_dir"):
        smoke.verify_native_sources("0.5.0")


@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
def test_release_rejects_unrepaired_wheel(tmp_path, arch):
    sdist = tmp_path / "ovperf_collector-0.2.0.tar.gz"
    _write_sdist(sdist)
    raw = tmp_path / f"ovperf_collector-0.2.0-py3-none-linux_{arch}.whl"
    _write_wheel(raw)
    with pytest.raises(release.ReleaseError, match="unsupported collector wheel tag"):
        release.validate_distributions(sdist, raw, "0.2.0")


@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
def test_release_rejects_filename_only_retagging(tmp_path, arch):
    sdist = tmp_path / "ovperf_collector-0.2.0.tar.gz"
    _write_sdist(sdist)
    wheel = tmp_path / f"ovperf_collector-0.2.0-py3-none-manylinux_2_35_{arch}.whl"
    _write_wheel(wheel, wheel_tag=f"py3-none-linux_{arch}")
    with pytest.raises(release.ReleaseError, match="WHEEL metadata"):
        release.validate_distributions(sdist, wheel, "0.2.0")


@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
def test_distribution_validation_checks_native_inputs_and_wheel_tag(tmp_path: Path, arch: str) -> None:
    sdist = tmp_path / "ovperf_collector-0.2.0.tar.gz"
    wheel = tmp_path / f"ovperf_collector-0.2.0-py3-none-manylinux_2_35_{arch}.whl"
    _write_sdist(sdist)
    _write_wheel(wheel)

    info = release.validate_distributions(sdist, wheel, "0.2.0")

    assert info == {
        "sdist": sdist.name,
        "wheel": wheel.name,
        "wheel_tag": f"py3-none-manylinux_2_35_{arch}",
    }


@pytest.mark.parametrize("tag", ["py3-none-any", "py3-none-win_arm64", "py3-none-linux_armv7l",
                                "cp312-cp312-manylinux_2_35_aarch64"])
def test_distribution_validation_rejects_unsupported_wheel_tags(tmp_path: Path, tag: str) -> None:
    sdist = tmp_path / "ovperf_collector-0.2.0.tar.gz"
    wheel = tmp_path / f"ovperf_collector-0.2.0-{tag}.whl"
    _write_sdist(sdist)
    _write_wheel(wheel)
    with pytest.raises(release.ReleaseError, match="unsupported collector wheel tag"):
        release.validate_distributions(sdist, wheel, "0.2.0")


def test_distribution_validation_rejects_incomplete_nvtx_vendor_tree(tmp_path: Path) -> None:
    sdist = tmp_path / "ovperf_collector-0.2.0.tar.gz"
    wheel = tmp_path / "ovperf_collector-0.2.0-py3-none-manylinux_2_35_x86_64.whl"
    _write_sdist(sdist, include_nvtx_detail=False)
    _write_wheel(wheel)

    with pytest.raises(release.ReleaseError, match="nvtxImplCore.h"):
        release.validate_distributions(sdist, wheel, "0.2.0")


@pytest.mark.parametrize("prebuilt", ["libovperf_collector.so.0", "collector.dll", "collector.dylib", "collector.lib"])
def test_distribution_validation_rejects_prebuilt_sdist_libraries(tmp_path, prebuilt):
    sdist = tmp_path / "ovperf_collector-0.2.0.tar.gz"
    wheel = tmp_path / "ovperf_collector-0.2.0-py3-none-manylinux_2_35_x86_64.whl"
    _write_sdist(sdist, prebuilt=prebuilt)
    _write_wheel(wheel)
    with pytest.raises(release.ReleaseError, match="prebuilt"):
        release.validate_distributions(sdist, wheel, "0.2.0")


@pytest.mark.parametrize("artifact", ["sdist", "wheel"])
@pytest.mark.parametrize("member", ["nvml.h", "nvml.dll", "nvml.lib", "libnvidia-ml.so.1"])
def test_distributions_reject_nvml_build_and_driver_files(tmp_path, artifact, member):
    sdist = tmp_path / "ovperf_collector-0.2.0.tar.gz"
    wheel = tmp_path / "ovperf_collector-0.2.0-py3-none-manylinux_2_35_x86_64.whl"
    _write_sdist(sdist, prebuilt=member if artifact == "sdist" else None)
    _write_wheel(wheel)
    if artifact == "wheel":
        with zipfile.ZipFile(wheel, "a") as archive:
            archive.writestr("ovperf_collector/" + member, b"must not ship")
    with pytest.raises(release.ReleaseError, match="NVML build/driver"):
        release.validate_distributions(sdist, wheel, "0.2.0")


@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
def test_provenance_records_commit_versions_and_platform(tmp_path: Path, arch: str) -> None:
    package = _package_tree(tmp_path)
    sdist = tmp_path / "ovperf_collector-0.2.0.tar.gz"
    wheel = tmp_path / f"ovperf_collector-0.2.0-py3-none-manylinux_2_35_{arch}.whl"
    _write_sdist(sdist)
    _write_wheel(wheel)

    provenance = release.build_provenance(
        package, sdist, wheel, commit="abc123", build_platform=f"ubuntu-22.04-{arch}"
    )

    assert provenance == {
        "build_platform": f"ubuntu-22.04-{arch}",
        "c_api_version": "0.2.0",
        "package_version": "0.2.0",
        "sdist": sdist.name,
        "source_commit": "abc123",
        "wheel": wheel.name,
        "wheel_tag": f"py3-none-manylinux_2_35_{arch}",
    }


def test_distribution_validation_rejects_missing_test_tools(tmp_path: Path) -> None:
    sdist = tmp_path / "ovperf_collector-0.2.0.tar.gz"
    wheel = tmp_path / "ovperf_collector-0.2.0-py3-none-manylinux_2_35_x86_64.whl"
    _write_sdist(sdist, include_test_tools=False)
    _write_wheel(wheel)
    with pytest.raises(release.ReleaseError, match="conftest.py|collector_release.py"):
        release.validate_distributions(sdist, wheel, "0.2.0")


@pytest.fixture
def index_clock(monkeypatch):
    elapsed = [0.0]
    monkeypatch.setattr(release, "time", types.SimpleNamespace(
        monotonic=lambda: elapsed[0],
        sleep=lambda seconds: elapsed.__setitem__(0, elapsed[0] + seconds),
    ), raising=False)
    return elapsed


@pytest.mark.parametrize("arch", ["aarch64", "x86_64"])
def test_index_wait_requires_the_selected_architecture_and_version(monkeypatch, index_clock, arch):
    wheel = f"ovperf_collector-0.3.2-py3-none-linux_{arch}.whl"
    other = "x86_64" if arch == "aarch64" else "aarch64"
    pages = iter([
        f'<a href="ovperf_collector-0.3.1-py3-none-linux_{arch}.whl">old</a>'
        f'<a href="ovperf_collector-0.3.2-py3-none-linux_{other}.whl">other</a>'
        f'<!-- {wheel} -->',
        f'<a href="../../packages/{wheel}#sha256={"a" * 64}">ready</a>',
    ])
    requests = []
    def read(request, timeout):
        requests.append((request.full_url, request.get_header("Cache-control"), timeout))
        return io.BytesIO(next(pages).encode())
    monkeypatch.setattr(release.urllib.request, "urlopen", read)

    result = release.wait_for_index("https://index.example/simple/", wheel, "a" * 64,
                                    timeout_seconds=30, poll_seconds=5)

    assert result["wheel"] == wheel
    assert len(requests) == 2 and index_clock[0] == 5
    assert requests[0][:2] == ("https://index.example/simple/ovperf-collector/", "no-cache")


def test_index_wait_is_bounded_and_does_not_accept_file_availability(monkeypatch, index_clock):
    calls = []
    def read(request, timeout):
        calls.append(timeout)
        return io.BytesIO(b"<html>No indexed wheels yet</html>")
    monkeypatch.setattr(release.urllib.request, "urlopen", read)

    with pytest.raises(release.ReleaseError, match="not visible.*12"):
        release.wait_for_index("https://index.example/simple", "collector.whl", "a" * 64,
                               timeout_seconds=12, poll_seconds=5)

    assert index_clock[0] == 12
    assert calls == [12, 7, 2]


def test_index_wait_rejects_a_response_received_after_its_deadline(monkeypatch, index_clock):
    def read(request, timeout):
        index_clock[0] += timeout + 1
        return io.BytesIO(b'<a href="collector.whl">ready too late</a>')
    monkeypatch.setattr(release.urllib.request, "urlopen", read)

    with pytest.raises(release.ReleaseError, match="not visible.*12"):
        release.wait_for_index("https://index.example/simple/", "collector.whl", "a" * 64,
                               timeout_seconds=12)


@pytest.mark.parametrize("fragment", ["", "#sha256=" + "a" * 64])
def test_index_wait_accepts_links_without_optional_hash(monkeypatch, index_clock, fragment):
    monkeypatch.setattr(release.urllib.request, "urlopen", lambda request, timeout:
                        io.BytesIO(f'<a href="collector.whl{fragment}">wheel</a>'.encode()))
    release.wait_for_index("https://index.example/simple/", "collector.whl", "a" * 64)
    assert index_clock[0] == 0


def test_index_wait_rejects_conflicting_hash_without_retry(monkeypatch, index_clock):
    monkeypatch.setattr(release.urllib.request, "urlopen", lambda request, timeout:
                        io.BytesIO(f'<a href="collector.whl#sha256={"b" * 64}">wheel</a>'.encode()))
    with pytest.raises(release.ReleaseError, match="checksum"):
        release.wait_for_index("https://index.example/simple/", "collector.whl", "a" * 64)
    assert index_clock[0] == 0


@pytest.mark.parametrize("status", [401, 403, 500])
def test_index_wait_does_not_hide_http_failures(monkeypatch, index_clock, status):
    def read(request, timeout):
        raise urllib.error.HTTPError(request.full_url, status, "failed", {}, None)
    monkeypatch.setattr(release.urllib.request, "urlopen", read)
    with pytest.raises(release.ReleaseError, match=str(status)):
        release.wait_for_index("https://index.example/simple/", "collector.whl", "a" * 64)
    assert index_clock[0] == 0


@pytest.mark.parametrize("native_version,accepted", [
    ((0, 5, 0), True), ((0, 5, 1), True), ((0, 2, 99), False),
    ((0, 3, 0), False), ((0, 3, 2), False), ((0, 3, 3), False),
    ((0, 3, 4), False), ((0, 3, 99), False), ((0, 4, 0), False), ((0, 4, 8), False),
    ((0, 6, 0), False), ((1, 5, 0), False),
])
def test_release_wrapper_native_version_contract(native_version, accepted):
    from ovperf_collector import _binding

    assert _binding.WRAPPER_VERSION == release.read_static_versions(MODULE_PATH.parents[1])["project"]
    class NativeVersion:
        def ovpc_get_version(self, major, minor, patch):
            major._obj.value, minor._obj.value, patch._obj.value = native_version
    if accepted:
        _binding._check_version_skew(NativeVersion(), "collector")
    else:
        with pytest.raises(ImportError, match="version skew"):
            _binding._check_version_skew(NativeVersion(), "collector")


@pytest.mark.parametrize("tag,native", [
    ("manylinux_2_35_x86_64", "libovperf_collector.so.0"),
    ("manylinux_2_35_aarch64", "libovperf_collector.so.0"),
    ("win_amd64", "ovperf_collector.dll"),
])
@pytest.mark.parametrize("damage", [None, "missing", "wrong-os", "duplicate", "empty", "mixed-os", "version"])
def test_native_release_payload_matches_os(tmp_path, tag, native, damage):
    sdist = tmp_path / "ovperf_collector-0.2.0.tar.gz"
    wheel = tmp_path / f"ovperf_collector-0.2.0-py3-none-{tag}.whl"
    other = "libovperf_collector.so.0" if tag == "win_amd64" else "ovperf_collector.dll"
    member = "ovperf_collector/" + native
    _write_sdist(sdist)
    _write_wheel(wheel, native=None if damage == "missing" else
                 "ovperf_collector/" + other if damage == "wrong-os" else member,
                 version="0.3.0" if damage == "version" else "0.2.0")
    if damage in {"duplicate", "empty", "mixed-os"}:
        if damage == "empty":
            with zipfile.ZipFile(wheel) as archive:
                entries = {name: archive.read(name) for name in archive.namelist()}
            entries[member] = b""
            with zipfile.ZipFile(wheel, "w") as archive:
                for name, content in entries.items():
                    archive.writestr(name, content)
        elif damage == "duplicate":
            with pytest.warns(UserWarning, match="Duplicate"):
                with zipfile.ZipFile(wheel, "a") as archive:
                    archive.writestr(member, b"other")
        else:
            with zipfile.ZipFile(wheel, "a") as archive:
                archive.writestr("ovperf_collector/" + other, b"other")
    if damage:
        with pytest.raises(release.ReleaseError):
            release.validate_distributions(sdist, wheel, "0.2.0")
    else:
        assert release.validate_distributions(sdist, wheel, "0.2.0")["wheel_tag"] == "py3-none-" + tag


def _release_candidate(directory, artifact):
    tag = "win_amd64" if artifact == "win_amd64" else "manylinux_2_35_" + artifact
    wheel = directory / f"ovperf_collector-0.4.0-py3-none-{tag}.whl"
    wheel.write_bytes(tag.encode())
    sdist = directory / "ovperf_collector-0.4.0.tar.gz"
    sdist.write_bytes(b"shared source")
    provenance = directory / f"provenance-{artifact}.json"
    provenance.write_text(json.dumps(dict(source_commit="a" * 40, package_version="0.4.0",
        c_api_version="0.4.0", wheel=wheel.name, sdist=sdist.name, wheel_tag="py3-none-"+tag)))
    paths = [wheel, sdist, provenance]
    manifest = directory / f"SHA256SUMS-{artifact}"
    manifest.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.name}\n" for p in paths))
    return wheel, sdist, provenance, manifest


@pytest.mark.parametrize("artifact", ["x86_64", "aarch64", "win_amd64"])
@pytest.mark.parametrize("damage", [None, "wheel", "sdist", "missing", "duplicate", "omitted", "source", "version", "os", "traversal"])
def test_candidate_identity_and_exact_manifest(tmp_path, artifact, damage):
    wheel, sdist, provenance, manifest = _release_candidate(tmp_path, artifact)
    expected = hashlib.sha256(wheel.read_bytes()).hexdigest()
    if damage in {"wheel", "sdist"}:
        (wheel if damage == "wheel" else sdist).write_bytes(b"corrupt")
    elif damage == "missing":
        manifest.unlink()
    elif damage == "duplicate":
        manifest.write_text(manifest.read_text()+manifest.read_text().splitlines()[0]+"\n")
    elif damage == "omitted":
        manifest.write_text("\n".join(manifest.read_text().splitlines()[1:])+"\n")
    elif damage in {"source", "version", "os"}:
        value = json.loads(provenance.read_text())
        key, change = {"source": ("source_commit", "b"*40), "version": ("package_version", "0.3.3"),
                       "os": ("wheel_tag", "py3-none-any")}[damage]
        value[key] = change
        before = hashlib.sha256(provenance.read_bytes()).hexdigest()
        provenance.write_text(json.dumps(value))
        manifest.write_text(manifest.read_text().replace(before, hashlib.sha256(provenance.read_bytes()).hexdigest()))
    elif damage == "traversal":
        manifest.write_text(manifest.read_text().replace("./", "../"))
    if damage:
        with pytest.raises(release.ReleaseError):
            release.verify_candidate(tmp_path, "0.4.0", "a"*40, artifact)
    else:
        result = release.verify_candidate(tmp_path, "0.4.0", "a"*40, artifact)
        assert result["sha256"] == expected and Path(result["wheel"]) == wheel


@pytest.mark.parametrize("damage", [None, "missing-windows", "extra-wheel", "different-sdist", "missing-provenance"])
def test_complete_release_requires_all_three_identical_sources(tmp_path, damage):
    for artifact in ("x86_64", "aarch64", "win_amd64"):
        wheel, sdist, provenance, manifest = _release_candidate(tmp_path, artifact)
    if damage == "missing-windows":
        wheel.unlink()
    elif damage == "extra-wheel":
        (tmp_path / "unexpected.whl").write_bytes(b"extra")
    elif damage == "different-sdist":
        sdist.write_bytes(b"different source")
    elif damage == "missing-provenance":
        provenance.unlink()
    if damage:
        with pytest.raises(release.ReleaseError):
            release.verify_candidates(tmp_path, "0.4.0", "a"*40)
        assert not (tmp_path / "SHA256SUMS").exists()
    else:
        release.verify_candidates(tmp_path, "0.4.0", "a"*40)
        assert len((tmp_path / "SHA256SUMS").read_text().splitlines()) == 7


@pytest.mark.parametrize("system,machine,tag,python_path", [
    ("Linux", "x86_64", "manylinux_2_35_x86_64", "bin/python"),
    ("Linux", "aarch64", "manylinux_2_35_aarch64", "bin/python"),
    ("Windows", "AMD64", "win_amd64", "Scripts/python.exe"),
])
def test_verified_install_isolated_and_hash_required(tmp_path, monkeypatch, system, machine, tag, python_path):
    monkeypatch.setattr(release.platform, "system", lambda: system)
    monkeypatch.setattr(release.platform, "machine", lambda: machine)
    for key in ("OVPC_LIBRARY", "PYTHONPATH", "PYTHONHOME", "UV_INDEX_URL", "UV_FIND_LINKS",
                "UV_NO_INDEX", "UV_NO_VERIFY_HASHES", "UV_INSECURE_HOST", "UV_INDEX_PRIVATE_PASSWORD",
                "UV_INSECURE_NO_ZIP_VALIDATION", "PIP_FIND_LINKS", "PIP_TRUSTED_HOST"):
        monkeypatch.setenv(key, "must-not-leak")
    certificate = str(tmp_path / "ca.pem")
    monkeypatch.setenv("SSL_CERT_FILE", certificate)
    monkeypatch.setenv("SYSTEMROOT", "C:/Windows")
    calls = []
    def run(command, **kwargs):
        calls.append((list(map(str, command)), kwargs))
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(release.subprocess, "run", run)
    release.install_verified("0.4.0", tag, "a"*64, "https://index.example/simple/", tmp_path / "install")
    assert len(calls) == 4
    commands = [command for command, _ in calls]
    assert commands[0][:2] == ["uv", "venv"]
    assert commands[1][1] == "-I" and "wait-index" in commands[1]
    assert calls[1][1]["timeout"] == 900
    install = commands[2]
    assert install[:3] == ["uv", "pip", "install"]
    for flag in ("--no-config", "--no-cache", "--no-deps", "--require-hashes", "--only-binary"):
        assert flag in install
    assert install[install.index("--keyring-provider")+1] == "disabled"
    assert install[install.index("--index-url")+1] == "https://index.example/simple/"
    assert install[install.index("--python")+1].replace(chr(92), "/").endswith(python_path)
    requirement = Path(install[install.index("-r")+1]).read_text()
    assert requirement == "ovperf-collector==0.4.0 --hash=sha256:"+"a"*64+"\n"
    for _, kwargs in calls:
        env = kwargs["env"]
        assert "must-not-leak" not in env.values()
        assert env["SSL_CERT_FILE"] == certificate
        assert env["NETRC"] == os.devnull and env["UV_KEYRING_PROVIDER"] == "disabled"
        assert env["UV_SYSTEM_CERTS"] == "true"
        assert Path(env["UV_CREDENTIALS_DIR"]).is_dir()
        assert not list(Path(env["UV_CREDENTIALS_DIR"]).iterdir())
        assert kwargs["check"] is True
    assert commands[3][1] == "-I" and commands[3][2].endswith("verify_installed_wheel.py")
    if system == "Windows":
        assert calls[3][1]["env"]["PATH"].replace(chr(92), "/") == "C:/Windows/System32;C:/Windows"


@pytest.mark.parametrize("version,tag,digest,url", [
    ("0.4.0", "win_amd64", "a"*64, "https://index.example/simple"),
    ("0.4.0", "manylinux_2_35_x86_64", "bad", "https://index.example/simple"),
    ("0.4.0", "manylinux_2_35_x86_64", "a"*64, "https://user:secret@index.example/simple"),
    ("0.4.0", "manylinux_2_35_x86_64", "a"*64, "http://index.example/simple"),
    ("0.4.0\nother-package", "manylinux_2_35_x86_64", "a"*64, "https://index.example/simple"),
])
def test_verified_install_rejects_invalid_inputs_before_execution(tmp_path, monkeypatch, version, tag, digest, url):
    monkeypatch.setattr(release.platform, "system", lambda: "Linux")
    monkeypatch.setattr(release.platform, "machine", lambda: "x86_64")
    def forbidden(*args, **kwargs):
        pytest.fail("invalid input reached subprocess")
    monkeypatch.setattr(release.subprocess, "run", forbidden)
    with pytest.raises(release.ReleaseError):
        release.install_verified(version, tag, digest, url, tmp_path / "install")
    assert not (tmp_path / "install").exists()


@pytest.mark.parametrize("failure", ["timeout", "install", "smoke"])
def test_verified_install_never_continues_after_failure(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(release.platform, "system", lambda: "Linux")
    monkeypatch.setattr(release.platform, "machine", lambda: "x86_64")
    calls = []
    target = {"timeout": 2, "install": 3, "smoke": 4}[failure]
    def run(command, **kwargs):
        calls.append(command)
        if len(calls) == target:
            if failure == "timeout":
                raise subprocess.TimeoutExpired(command, kwargs["timeout"])
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(release.subprocess, "run", run)
    with pytest.raises(release.ReleaseError):
        release.install_verified("0.4.0", "manylinux_2_35_x86_64", "a"*64, "https://index.example/simple/", tmp_path / "install")
    assert len(calls) == target


@pytest.mark.parametrize("tag", ["manylinux_2_35_x86_64", "manylinux_2_35_aarch64", "win_amd64"])
@pytest.mark.parametrize("license_name", list(LICENSE_PAYLOADS))
@pytest.mark.parametrize("damage", ["missing", "changed"])
def test_release_wheel_preserves_every_distributed_license(tmp_path, tag, license_name, damage):
    sdist = tmp_path / "ovperf_collector-0.2.0.tar.gz"
    wheel = tmp_path / f"ovperf_collector-0.2.0-py3-none-{tag}.whl"
    _write_sdist(sdist)
    native = "ovperf_collector.dll" if tag == "win_amd64" else "libovperf_collector.so.0"
    _write_wheel(wheel, native="ovperf_collector/"+native)
    member = "ovperf_collector-0.2.0.dist-info/licenses/"+license_name
    with zipfile.ZipFile(wheel) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    if damage == "missing":
        del entries[member]
    else:
        entries[member] = b"truncated license"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, payload in entries.items():
            archive.writestr(name, payload)
    with pytest.raises(release.ReleaseError, match="license"):
        release.validate_distributions(sdist, wheel, "0.2.0")


FOUR_PLATFORM_TAGS = {
    "x86_64": "manylinux_2_35_x86_64", "aarch64": "manylinux_2_35_aarch64",
    "win_amd64": "win_amd64", "macos_arm64": "macosx_15_0_arm64",
}
MAC_NATIVE = "ovperf_collector/libovperf_collector.0.dylib"


@pytest.mark.parametrize("version", ["0.2.0", "0.4.6", "0.4.99", "0.5.0", "0.10.0", "1.0.0"])
def test_artifact_tags_preserve_legacy_releases(version):
    legacy = {key: value for key, value in FOUR_PLATFORM_TAGS.items() if key != "macos_arm64"}
    expected = legacy if version in {"0.2.0", "0.4.6", "0.4.99"} else FOUR_PLATFORM_TAGS
    assert release.ARTIFACT_TAGS == legacy
    assert release.artifact_tags(version) == expected
    release.artifact_tags(version).clear()
    assert release.artifact_tags(version) == expected
    assert release.ARTIFACT_TAGS == legacy


@pytest.mark.parametrize("version", ["0.5", "0.5.0rc1", "0.5.0+local", "../0.5.0", "0.5.0\n"])
def test_artifact_tags_reject_nonrelease_versions(version):
    with pytest.raises(release.ReleaseError, match="version"):
        release.artifact_tags(version)


@pytest.mark.parametrize("damage", [None, "missing", "wrong-os", "mixed-os", "empty", "retagged", "license"])
def test_macos_release_archive_and_provenance(tmp_path, damage):
    version = "0.5.0"
    package = _package_tree(tmp_path, version)
    sdist = tmp_path / f"ovperf_collector-{version}.tar.gz"
    wheel = tmp_path / f"ovperf_collector-{version}-py3-none-macosx_15_0_arm64.whl"
    _write_sdist(sdist, version=version)
    native = None if damage == "missing" else "ovperf_collector/ovperf_collector.dll" if damage == "wrong-os" else MAC_NATIVE
    _write_wheel(wheel, native=native, version=version,
                 wheel_tag="py3-none-macosx_14_0_arm64" if damage == "retagged" else None)
    with zipfile.ZipFile(wheel) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    if damage == "mixed-os":
        entries["ovperf_collector/libovperf_collector.so.0"] = b"other OS"
    elif damage == "empty":
        entries[MAC_NATIVE] = b""
    elif damage == "license":
        entries[f"ovperf_collector-{version}.dist-info/licenses/LICENSE"] = b"changed"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    if damage:
        with pytest.raises(release.ReleaseError):
            release.validate_distributions(sdist, wheel, version)
    else:
        info = release.build_provenance(package, sdist, wheel, commit="a" * 40, build_platform="macos-15-arm64")
        assert info == dict(build_platform="macos-15-arm64", c_api_version=version, package_version=version,
                            sdist=sdist.name, source_commit="a" * 40, wheel=wheel.name,
                            wheel_tag="py3-none-macosx_15_0_arm64")


@pytest.mark.parametrize("version,tag", [
    ("0.4.6", "macosx_15_0_arm64"), ("0.4.99", "macosx_15_0_arm64"),
    ("0.5.0", "macosx_14_0_arm64"), ("0.5.0", "macosx_15_0_x86_64"),
    ("0.5.0", "macosx_15_0_universal2"), ("0.5.0", "macosx_16_0_arm64"),
])
def test_macos_release_accepts_only_the_versioned_target(tmp_path, version, tag):
    sdist = tmp_path / f"ovperf_collector-{version}.tar.gz"
    wheel = tmp_path / f"ovperf_collector-{version}-py3-none-{tag}.whl"
    _write_sdist(sdist, version=version)
    _write_wheel(wheel, native=MAC_NATIVE, version=version)
    with pytest.raises(release.ReleaseError, match="unsupported collector wheel tag"):
        release.validate_distributions(sdist, wheel, version)


def _four_platform_release(directory):
    sdist = directory / "ovperf_collector-0.5.0.tar.gz"
    _write_sdist(sdist, version="0.5.0")
    for artifact, tag in FOUR_PLATFORM_TAGS.items():
        wheel = directory / f"ovperf_collector-0.5.0-py3-none-{tag}.whl"
        native = MAC_NATIVE if artifact == "macos_arm64" else (
            "ovperf_collector/ovperf_collector.dll" if artifact == "win_amd64"
            else "ovperf_collector/libovperf_collector.so.0")
        _write_wheel(wheel, native=native, version="0.5.0")
        provenance = directory / f"provenance-{artifact}.json"
        provenance.write_text(json.dumps(dict(source_commit="a" * 40, package_version="0.5.0",
            c_api_version="0.5.0", wheel=wheel.name, sdist=sdist.name, wheel_tag="py3-none-" + tag)))
        (directory / f"SHA256SUMS-{artifact}").write_text("".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in (wheel, sdist, provenance)))


@pytest.mark.parametrize("damage", [None, "missing-macos", "missing-provenance", "extra", "checksum",
                                    "source", "platform", "duplicate", "omitted"])
def test_four_platform_release_requires_exact_files_hashes_and_provenance(tmp_path, damage):
    _four_platform_release(tmp_path)
    mac = tmp_path / "ovperf_collector-0.5.0-py3-none-macosx_15_0_arm64.whl"
    provenance = tmp_path / "provenance-macos_arm64.json"
    manifest = tmp_path / "SHA256SUMS-macos_arm64"
    if damage == "missing-macos":
        mac.unlink()
    elif damage == "missing-provenance":
        provenance.unlink()
    elif damage == "extra":
        (tmp_path / "unexpected.whl").write_bytes(b"extra")
    elif damage == "checksum":
        mac.write_bytes(b"corrupt")
    elif damage in {"source", "platform"}:
        original = hashlib.sha256(provenance.read_bytes()).hexdigest()
        info = json.loads(provenance.read_text())
        info["source_commit" if damage == "source" else "wheel_tag"] = "b" * 40 if damage == "source" else "py3-none-win_amd64"
        provenance.write_text(json.dumps(info))
        manifest.write_text(manifest.read_text().replace(original, hashlib.sha256(provenance.read_bytes()).hexdigest()))
    elif damage == "duplicate":
        manifest.write_text(manifest.read_text() + manifest.read_text().splitlines()[0] + "\n")
    elif damage == "omitted":
        manifest.write_text("\n".join(manifest.read_text().splitlines()[1:]) + "\n")
    if damage:
        (tmp_path / "SHA256SUMS").write_text("stale success")
        with pytest.raises(release.ReleaseError):
            release.verify_candidates(tmp_path, "0.5.0", "a" * 40)
        assert not (tmp_path / "SHA256SUMS").exists()
    else:
        release.verify_candidates(tmp_path, "0.5.0", "a" * 40)
        lines = (tmp_path / "SHA256SUMS").read_text().splitlines()
        expected = {p.name for p in tmp_path.iterdir() if not p.name.startswith("SHA256SUMS")}
        assert len(lines) == 9 and {line.split("  ")[1] for line in lines} == expected
        for line in lines:
            digest, name = line.split("  ")
            assert digest == hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        for artifact, tag in FOUR_PLATFORM_TAGS.items():
            wheel = tmp_path / f"ovperf_collector-0.5.0-py3-none-{tag}.whl"
            release.validate_distributions(tmp_path / "ovperf_collector-0.5.0.tar.gz", wheel, "0.5.0")
            assert Path(release.verify_candidate(tmp_path, "0.5.0", "a" * 40, artifact)["wheel"]) == wheel


def test_macos_candidate_cli_writes_verified_outputs(tmp_path):
    _four_platform_release(tmp_path)
    output = tmp_path / "step-output"
    assert release.main(["verify-candidate", "--directory", str(tmp_path), "--version", "0.5.0",
                         "--commit", "a" * 40, "--artifact", "macos_arm64", "--github-output", str(output)]) == 0
    wheel = tmp_path / "ovperf_collector-0.5.0-py3-none-macosx_15_0_arm64.whl"
    assert output.read_text() == f"wheel={wheel}\nsha256={hashlib.sha256(wheel.read_bytes()).hexdigest()}\n"


@pytest.mark.parametrize("system,machine,os_version,version,tag,accepted", [
    ("Darwin", "arm64", "15.0", "0.5.0", "macosx_15_0_arm64", True),
    ("Darwin", "arm64", "15.7.2", "0.5.0", "macosx_15_0_arm64", True),
    ("Darwin", "arm64", "26.1", "0.10.0", "macosx_15_0_arm64", True),
    ("Darwin", "arm64", "14.9.9", "0.5.0", "macosx_15_0_arm64", False),
    ("Darwin", "arm64", "", "0.5.0", "macosx_15_0_arm64", False),
    ("Darwin", "arm64", "unknown", "0.5.0", "macosx_15_0_arm64", False),
    ("Darwin", "x86_64", "15.0", "0.5.0", "macosx_15_0_arm64", False),
    ("Darwin", "arm64", "15.0", "0.4.6", "macosx_15_0_arm64", False),
    ("Linux", "aarch64", "15.0", "0.5.0", "macosx_15_0_arm64", False),
    ("Darwin", "arm64", "15.0", "0.5.0", "manylinux_2_35_aarch64", False),
    ("Darwin", "arm64", "15.0", "0.5.0", "macosx_14_0_arm64", False),
])
def test_macos_install_checks_native_host_before_execution(tmp_path, monkeypatch, system, machine,
                                                          os_version, version, tag, accepted):
    monkeypatch.setattr(release.platform, "system", lambda: system)
    monkeypatch.setattr(release.platform, "machine", lambda: machine)
    monkeypatch.setattr(release.platform, "mac_ver", lambda: (os_version, ("", "", ""), machine))
    calls = []
    monkeypatch.setattr(release.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))
    output = tmp_path / "install"
    if accepted:
        assert release.main(["install-verified", "--version", version, "--wheel-tag", tag,
                             "--sha256", "A" * 64, "--index-url", "https://index.example/simple/",
                             "--output", str(output)]) == 0
        assert len(calls) == 4
        assert calls[0][0][:2] == ["uv", "venv"]
        assert calls[1][0][0] == str(output / "venv/bin/python")
        assert "--require-hashes" in calls[2][0] and "--only-binary" in calls[2][0]
        assert (output / "requirements.txt").read_text() == f"ovperf-collector=={version} --hash=sha256:{'a' * 64}\n"
        assert calls[-1][0][2].endswith("verify_installed_wheel.py")
    else:
        with pytest.raises(release.ReleaseError):
            release.install_verified(version, tag, "a" * 64, "https://index.example/simple/", output)
        assert not calls and not output.exists()
