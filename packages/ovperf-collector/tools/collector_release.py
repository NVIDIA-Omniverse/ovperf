# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate and describe standalone ovperf-collector release artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import runpy
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path


class ReleaseError(RuntimeError):
    """A release precondition was not met."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


Reader = Callable[[str], object | None]

NATIVE_MEMBERS = {
    "py3-none-manylinux_2_35_x86_64": "ovperf_collector/libovperf_collector.so.0",
    "py3-none-manylinux_2_35_aarch64": "ovperf_collector/libovperf_collector.so.0",
    "py3-none-win_amd64": "ovperf_collector/ovperf_collector.dll",
    "py3-none-macosx_15_0_arm64": "ovperf_collector/libovperf_collector.0.dylib",
}
# Keep the historical mapping for callers describing releases before 0.5.0.
ARTIFACT_TAGS = {"x86_64": "manylinux_2_35_x86_64", "aarch64": "manylinux_2_35_aarch64", "win_amd64": "win_amd64"}
LICENSE_FILES = ("LICENSE", "LICENSE-NVTX.txt", "LICENSE-NVML.txt", "LICENSE-MINGW-W64.txt", "LICENSE-LLVM.txt", "third_party/nvtx3/LICENSE.txt", "THIRD-PARTY-NOTICES.txt")
# Wheels with native build inputs mirror the files selected by tools/native_sdk.py.
NATIVE_SOURCE_FOLDER = "ovperf_collector/sdk/source/"
# Two 0.5.0 review builds predate source bundling. Key each set of four
# original wheel SHA-256 values by the SHA-256 of its matching build sdist.
_PRE_SOURCE_050_WHEELS = {
    "56864f1d2ed8bcba9cd2ac10ef371da0f4731685960bad7f816f8d8ec43c0313": {
        "df95e5af67e5993029b478fdb3dbe174f54bd9762d9781fe9477acac6ce322f8",
        "1fcab71a84b6283aaae384dddb7284f6faccf4a01643504e262e6606da5b9854",
        "c4c01802811b3ecaf5ced3a6947cd0a4cd84a3163a71791f75de4d90cf264df8",
        "de9d5631defa466f09ea6907ab1bc2c97ac8e95a9658bf22ecffdf7537e38a43",
    },
    "4e06e664e56aba4a7e4bc19b866a0116bb137d1928e4c2c7a9cf63e88c1258ae": {
        "12492903bbeeb306d0db290ec13ecacceacd418dd38481e92fc8ca95ade30ad0",
        "78a870cddb919a450106cf859ec249022ff0bc3d0dca9caca0c225e389e827a9",
        "a0bc13293b529a1ea4f209d223990bef62c93c6efe7d1780c3709177b3c5eea3",
        "7976131b919424d5ae9b0c28b1d3b921db5875ddf70f3b451d3f8aa0f6d77bbf",
    },
}


def artifact_tags(version: str) -> dict[str, str]:
    """Return the exact native platforms for a stable collector release."""
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ReleaseError("unsupported release version; expected three numeric components")
    tags = dict(ARTIFACT_TAGS)
    if tuple(map(int, version.split("."))) >= (0, 5, 0):
        tags["macos_arm64"] = "macosx_15_0_arm64"
    return tags


class _IndexLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)


def wait_for_index(
    index_url: str, wheel: str, sha256: str, *,
    timeout_seconds: float = 900, poll_seconds: float = 10,
) -> dict[str, str]:
    """Wait for the index to list the wheel, not just for its uploaded bytes."""
    if timeout_seconds <= 0 or poll_seconds <= 0:
        raise ReleaseError("index wait timeout and poll interval must be positive")
    package_url = index_url.rstrip("/") + "/ovperf-collector/"
    deadline = time.monotonic() + timeout_seconds
    timeout_message = (
        f"{wheel} not visible in {package_url} after {timeout_seconds:g}s; "
        "an uploaded wheel is not yet one the index lists"
    )
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ReleaseError(timeout_message)
        request = urllib.request.Request(
            package_url, headers={"Accept": "text/html", "Cache-Control": "no-cache"},
        )
        try:
            # urllib uses the process's SSL_CERT_FILE and does not load netrc
            # or a keyring. HTTP/authentication/TLS errors are not retried.
            with urllib.request.urlopen(request, timeout=min(30, remaining)) as response:
                page = response.read().decode("utf-8")
        except urllib.error.URLError as error:
            raise ReleaseError(f"cannot read the package index: {error}") from None
        if time.monotonic() >= deadline:
            raise ReleaseError(timeout_message)
        links = _IndexLinks()
        links.feed(page)
        for href in links.links:
            target = urllib.parse.urlsplit(urllib.parse.urljoin(package_url, href))
            if Path(urllib.parse.unquote(target.path)).name != wheel:
                continue
            advertised = dict(urllib.parse.parse_qsl(target.fragment)).get("sha256")
            if advertised is not None and advertised.lower() != sha256.lower():
                raise ReleaseError(f"the package index's checksum conflicts with release wheel {wheel}")
            # Hashes in Simple API links are optional. The following pip
            # --require-hashes installation remains the byte-integrity gate.
            return {"index": package_url, "wheel": wheel}
        remaining = deadline - time.monotonic()
        if remaining > 0:
            print(f"Waiting for {wheel} in the package index ({remaining:.0f}s left)",
                  file=sys.stderr, flush=True)
            time.sleep(min(poll_seconds, remaining))


def _match(path: Path, pattern: str, label: str) -> str:
    match = re.search(pattern, path.read_text(encoding="utf-8"), re.MULTILINE)
    if not match:
        raise ReleaseError(f"cannot read {label} version from {path}")
    return match.group(1)


def read_static_versions(package_root: Path) -> dict[str, str]:
    """Read each copy of the package/API version without importing the package."""
    project = _match(package_root / "pyproject.toml", r'^version\s*=\s*["\']([^"\']+)', "project")
    setup = _match(package_root / "setup.py", r'\bversion\s*=\s*["\']([^"\']+)', "setup")
    cmake = _match(
        package_root / "CMakeLists.txt",
        r"^project\(ovperf_collector\s+VERSION\s+([^\s)]+)",
        "CMake",
    )
    wrapper = _match(
        package_root / "src/ovperf_collector/_binding.py",
        r'^WRAPPER_VERSION\s*=\s*["\']([^"\']+)',
        "wrapper",
    )
    header = package_root / "c/include/ovperf_collector/ovperf_collector.h"
    components = [
        _match(header, rf"^#define OVPC_VERSION_{name}\s+(\d+)", f"C API {name.lower()}")
        for name in ("MAJOR", "MINOR", "PATCH")
    ]
    return {
        "cmake": cmake,
        "project": project,
        "setup": setup,
        "wrapper": wrapper,
        "c_api": ".".join(components),
    }


def validate_static_versions(package_root: Path, tag: str | None = None) -> dict[str, str]:
    versions = read_static_versions(package_root)
    if len(set(versions.values())) != 1:
        detail = ", ".join(f"{name}={value}" for name, value in versions.items())
        raise ReleaseError(f"collector version mismatch: {detail}")
    expected_tag = f"collector-v{versions['project']}"
    if tag is not None and tag != expected_tag:
        raise ReleaseError(f"tag {tag!r} does not match required {expected_tag!r}")
    return versions


def _wheel_tag(wheel: Path) -> str:
    parts = wheel.name.removesuffix(".whl").rsplit("-", 3)
    if len(parts) != 4:
        raise ReleaseError(f"cannot parse wheel tag from {wheel.name}")
    return "-".join(parts[-3:])


def _metadata_version(wheel: Path) -> str:
    with zipfile.ZipFile(wheel) as archive:
        metadata = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        if len(metadata) != 1:
            raise ReleaseError(f"expected one METADATA file in {wheel.name}, found {len(metadata)}")
        message = BytesParser().parsebytes(archive.read(metadata[0]))
    version = message.get("Version")
    if not version:
        raise ReleaseError(f"wheel {wheel.name} has no Version metadata")
    return version


def validate_distributions(sdist: Path, wheel: Path, expected_version: str) -> dict[str, str]:
    """Check that the built archives are usable standalone collector artifacts."""
    if sdist.name != f"ovperf_collector-{expected_version}.tar.gz":
        raise ReleaseError(f"unexpected sdist name {sdist.name!r} for version {expected_version}")
    if not wheel.name.startswith(f"ovperf_collector-{expected_version}-"):
        raise ReleaseError(f"unexpected wheel name {wheel.name!r} for version {expected_version}")
    tag = _wheel_tag(wheel)
    if tag not in {"py3-none-" + value for value in artifact_tags(expected_version).values()}:
        raise ReleaseError(f"unsupported collector wheel tag {tag!r}")
    modern = tuple(int(part) for part in expected_version.split(".")) >= (0, 5, 0)
    check_sources = modern
    if expected_version == "0.5.0":
        reviewed_wheels = _PRE_SOURCE_050_WHEELS.get(_digest(sdist))
        if reviewed_wheels is not None:
            check_sources = _digest(wheel) not in reviewed_wheels

    required_sdist = (
        "/c/include/ovperf_collector/ovperf_collector.h",
        "/c/src/ovpc_api.c",
        "/third_party/nvtx3/nvToolsExt.h",
        "/third_party/nvtx3/nvtxDetail/nvtxImplCore.h",
        "/tests/conftest.py",
        "/tools/collector_release.py",
        "/tools/nvml_header.py",
        "/tools/nvml_header.json",
        "/cmake/nvml.cmake",
    )
    with tarfile.open(sdist) as archive:
        names = archive.getnames()
        _reject_bundled_nvml(names)
        licenses = {}
        for name in LICENSE_FILES:
            member = f"ovperf_collector-{expected_version}/{name}"
            if names.count(member) != 1 or not archive.getmember(member).isfile():
                raise ReleaseError(f"sdist is missing a regular license file: {name}")
            with archive.extractfile(member) as stream:
                licenses[name] = stream.read()
            if not licenses[name]:
                raise ReleaseError(f"sdist contains an empty license file: {name}")
        sources = _native_sources(archive, expected_version) if check_sources else {}
    prebuilt = [name for name in names if ".so" in Path(name).name
                or name.endswith((".dll", ".dylib", ".lib", ".o", ".obj"))]
    if prebuilt:
        raise ReleaseError(f"sdist contains prebuilt native output {prebuilt[0]}")
    missing = [suffix for suffix in required_sdist if not any(name.endswith(suffix) for name in names)]
    if missing:
        raise ReleaseError(f"sdist is missing required build/test input {missing[0]}")

    with zipfile.ZipFile(wheel) as archive:
        native = NATIVE_MEMBERS[tag]
        names = archive.namelist()
        _reject_bundled_nvml(names)
        metadata = [name for name in names if name.endswith(".dist-info/WHEEL")]
        if len(metadata) != 1:
            raise ReleaseError("wheel must contain exactly one WHEEL metadata file")
        message = BytesParser().parsebytes(archive.read(metadata[0]))
        if message.get_all("Tag") != [tag] or message.get("Root-Is-Purelib") != "false":
            raise ReleaseError("WHEEL metadata must match the native wheel filename tag")
        if names.count(native) != 1 or not archive.getinfo(native).file_size:
            raise ReleaseError(f"wheel {wheel.name} must contain exactly one nonempty {native}")
        if any(name in names for name in set(NATIVE_MEMBERS.values()) - {native}):
            raise ReleaseError(f"wheel {wheel.name} contains a native library for another OS")
        for source, payload in licenses.items():
            # Older artifacts may flatten license paths. From 0.5.0 the build
            # requires setuptools 77+ and its PEP 639 licenses directory.
            suffixes = (f".dist-info/licenses/{source}", f".dist-info/{Path(source).name}")
            matches = [name for name in names if name.endswith(suffixes)]
            if (len(matches) != 1 or
                    (modern and not matches[0].endswith(suffixes[0])) or
                    archive.read(matches[0]) != payload):
                raise ReleaseError(f"wheel license missing, duplicated or changed: {source}")
        if check_sources:
            carried = {name for name in names if name.startswith(NATIVE_SOURCE_FOLDER) and not name.endswith("/")}
            differences = sorted(carried ^ sources.keys()) or [
                name for name, payload in sources.items() if archive.read(name) != payload]
            if differences:
                raise ReleaseError(f"wheel native build inputs differ from the sdist: {differences[0]}")
    wheel_version = _metadata_version(wheel)
    if wheel_version != expected_version:
        raise ReleaseError(
            f"wheel metadata version {wheel_version!r} does not match {expected_version!r}"
        )
    return {"sdist": sdist.name, "wheel": wheel.name, "wheel_tag": tag}


def _native_sources(archive: tarfile.TarFile, version: str) -> dict[str, bytes]:
    """The native build inputs the sdist ships, by where a wheel carries them."""
    selected = runpy.run_path(str(Path(__file__).with_name("native_sdk.py")))["is_native_source"]
    root = f"ovperf_collector-{version}/"
    found = {}
    for member in archive.getmembers():
        relative = member.name.removeprefix(root)
        if member.isfile() and member.name.startswith(root) and selected(relative):
            with archive.extractfile(member) as stream:
                found[NATIVE_SOURCE_FOLDER + relative] = stream.read()
    return found


def _reject_bundled_nvml(names: list[str]) -> None:
    for name in names:
        leaf = Path(name).name.lower()
        if leaf in {"nvml.h", "nvml.dll", "nvml.lib"} or leaf.startswith("libnvidia-ml."):
            raise ReleaseError(f"NVML build/driver files must not be distributed: {name}")


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_candidate(directory: Path, version: str, commit: str, artifact: str) -> dict[str, str]:
    """Verify complete checksum coverage and provenance, not only listed hashes."""
    tags = artifact_tags(version)
    if artifact not in tags:
        raise ReleaseError("unsupported release version or artifact")
    tag = "py3-none-" + tags[artifact]
    wheel = f"ovperf_collector-{version}-{tag}.whl"
    sdist = f"ovperf_collector-{version}.tar.gz"
    provenance = f"provenance-{artifact}.json"
    expected = {wheel, sdist, provenance}
    try:
        hashes = {}
        for line in (directory / f"SHA256SUMS-{artifact}").read_text(encoding="utf-8").splitlines():
            match = re.fullmatch(r"([0-9a-fA-F]{64})  (?:\./)?([^/\\]+)", line)
            if not match or match[2] not in expected or match[2] in hashes:
                raise ReleaseError(f"invalid or duplicate checksum entry for {artifact}")
            hashes[match[2]] = match[1].lower()
        if set(hashes) != expected:
            raise ReleaseError(f"incomplete checksum manifest for {artifact}")
        for name, checksum in hashes.items():
            path = directory / name
            if path.is_symlink() or not path.stat().st_size or _digest(path) != checksum:
                raise ReleaseError(f"candidate checksum mismatch: {name}")
        info = json.loads((directory / provenance).read_text(encoding="utf-8"))
        identity = {"source_commit": commit, "package_version": version, "c_api_version": version,
                    "wheel": wheel, "sdist": sdist, "wheel_tag": tag}
        if not isinstance(info, dict) or any(info.get(k) != v for k, v in identity.items()):
            raise ReleaseError(f"candidate provenance mismatch: {provenance}")
    except (OSError, ValueError) as exc:
        raise ReleaseError(f"cannot verify {artifact} candidate: {exc}") from exc
    return {"wheel": str(directory / wheel), "sha256": hashes[wheel]}


def verify_candidates(directory: Path, version: str, commit: str) -> dict[str, str]:
    """Require every platform for the release before creating its manifest."""
    tags = artifact_tags(version)
    manifest = directory / "SHA256SUMS"
    manifest.unlink(missing_ok=True)
    expected = {f"ovperf_collector-{version}-py3-none-{tag}.whl" for tag in tags.values()}
    expected |= {f"ovperf_collector-{version}.tar.gz"}
    expected |= {f"provenance-{artifact}.json" for artifact in tags}
    inputs = expected | {f"SHA256SUMS-{artifact}" for artifact in tags}
    if {p.name for p in directory.iterdir()} != inputs:
        count = "three" if len(tags) == 3 else "four"
        raise ReleaseError(f"release must contain exactly {count} native candidates and their manifests")
    for artifact in tags:
        verify_candidate(directory, version, commit, artifact)
    manifest.write_text("".join(f"{_digest(directory / name)}  {name}\n" for name in sorted(expected)),
                        encoding="utf-8")
    return {"manifest": str(manifest)}


def install_verified(version: str, wheel_tag: str, sha256: str, index_url: str, output: Path) -> dict[str, str]:
    """Install the published wheel on its native host without inherited package sources."""
    tags = artifact_tags(version)
    system = platform.system()
    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    host = {("Linux", "x86_64"): tags["x86_64"], ("Linux", "aarch64"): tags["aarch64"],
            ("Windows", "x86_64"): tags["win_amd64"]}.get((system, arch))
    if system == "Darwin" and arch == "aarch64":
        mac_version = platform.mac_ver()[0]
        if (re.fullmatch(r"\d+\.\d+(?:\.\d+)?", mac_version)
                and tuple(map(int, mac_version.split("."))) >= (15, 0)):
            host = tags.get("macos_arm64")
    url = urllib.parse.urlsplit(index_url)
    if (wheel_tag != host or wheel_tag not in tags.values()
            or not re.fullmatch(r"[0-9a-fA-F]{64}", sha256)
            or url.scheme != "https" or not url.hostname or url.username is not None
            or url.password is not None or url.query or url.fragment):
        raise ReleaseError("invalid version, checksum, HTTPS index, or native wheel platform")
    output = output.resolve()
    # Fresh directories prevent cached auth, packages or success evidence from a retry.
    output.mkdir(parents=True, exist_ok=False)
    auth = output / "credentials"
    auth.mkdir()
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(("UV_", "PIP_"))
           and key.upper() not in {"OVPC_LIBRARY", "PYTHONPATH", "PYTHONHOME"}}
    env.update(NETRC=os.devnull, UV_CREDENTIALS_DIR=str(auth), UV_KEYRING_PROVIDER="disabled",
               UV_SYSTEM_CERTS="true")
    # urllib honors SSL_CERT_FILE; preserve an explicitly selected custom CA.
    if not env.get("SSL_CERT_FILE") and env.get("REQUESTS_CA_BUNDLE"):
        env["SSL_CERT_FILE"] = env["REQUESTS_CA_BUNDLE"]
    python = output / "venv" / ("Scripts/python.exe" if system == "Windows" else "bin/python")
    tool = Path(__file__).resolve()
    wheel = f"ovperf_collector-{version}-py3-none-{wheel_tag}.whl"
    requirement = output / "requirements.txt"
    requirement.write_text(f"ovperf-collector=={version} --hash=sha256:{sha256.lower()}\n", encoding="utf-8")

    def run(command, timeout, environment=env):
        try:
            # subprocess.run kills and waits for the child on timeout on both OSes.
            subprocess.run(list(map(str, command)), env=environment, check=True, timeout=timeout)
        except (subprocess.SubprocessError, OSError) as exc:
            raise ReleaseError(f"verified installation failed during {Path(str(command[0])).name}: "
                               f"{type(exc).__name__}") from None

    run(["uv", "venv", "--no-config", "--no-cache", "--python", sys.executable, python.parent.parent], 180)
    run([python, "-I", tool, "wait-index", "--index-url", index_url, "--wheel", wheel,
         "--sha256", sha256, "--timeout-seconds", "900"], 900)
    run(["uv", "pip", "install", "--python", python, "--no-config", "--no-cache", "--no-deps",
         "--require-hashes", "--only-binary", ":all:", "--keyring-provider", "disabled",
         "--index-url", index_url, "-r", requirement], 600)
    smoke_env = dict(env)
    if system == "Windows":
        root = env.get("SYSTEMROOT") or env.get("SystemRoot")
        if not root:
            raise ReleaseError("Windows installation smoke requires SystemRoot")
        smoke_env["PATH"] = str(Path(root) / "System32") + ";" + root
    smoke = output / "collector-smoke.json"
    run([python, "-I", tool.with_name("verify_installed_wheel.py"), "--expected-version", version,
         "--output", smoke], 120, smoke_env)
    return {"wheel": wheel, "sha256": sha256.lower(), "smoke": str(smoke)}


def build_provenance(
    package_root: Path,
    sdist: Path,
    wheel: Path,
    *,
    commit: str,
    build_platform: str,
) -> dict[str, str]:
    versions = validate_static_versions(package_root)
    artifacts = validate_distributions(sdist, wheel, versions["project"])
    return {
        "build_platform": build_platform,
        "c_api_version": versions["c_api"],
        "package_version": versions["project"],
        "sdist": artifacts["sdist"],
        "source_commit": commit,
        "wheel": artifacts["wheel"],
        "wheel_tag": artifacts["wheel_tag"],
    }


def validate_release_target(read: Reader, tag: str, commit: str) -> None:
    """Reject release reuse and resolve lightweight or nested annotated tags."""
    encoded = urllib.parse.quote(tag, safe="")
    if read(f"releases/tags/{encoded}") is not None:
        raise ReleaseError(f"release {tag} already exists")
    ref = read(f"git/ref/tags/{encoded}")
    if ref is None:
        raise ReleaseError(f"source tag {tag} does not exist")
    try:
        target = ref["object"]  # type: ignore[index]
    except (KeyError, TypeError) as error:
        raise ReleaseError(f"source tag {tag} returned an invalid ref") from error

    seen: set[str] = set()
    while target.get("type") == "tag":
        sha = target.get("sha")
        if not sha or sha in seen:
            raise ReleaseError(f"cannot resolve annotated source tag {tag}")
        seen.add(sha)
        annotated = read(f"git/tags/{sha}")
        if not isinstance(annotated, dict) or not isinstance(annotated.get("object"), dict):
            raise ReleaseError(f"cannot resolve annotated source tag {tag}")
        target = annotated["object"]
    if target.get("type") != "commit" or target.get("sha") != commit:
        raise ReleaseError(f"source tag {tag} does not point to build commit {commit}")


def github_reader(api_url: str, repository: str, token: str) -> Reader:
    base = f"{api_url.rstrip('/')}/repos/{repository}"
    opener = urllib.request.build_opener(NoRedirect())

    def read(path: str) -> object | None:
        request = urllib.request.Request(
            f"{base}/{path}" if path else base,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        try:
            with opener.open(request, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            raise ReleaseError(f"GitHub preflight failed with HTTP {error.code}") from None

    return read


def _parser() -> argparse.ArgumentParser:
    package_default = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    static = subparsers.add_parser("validate-static")
    static.add_argument("--package-root", type=Path, default=package_default)
    static.add_argument("--tag")

    archives = subparsers.add_parser("validate-distributions")
    archives.add_argument("--sdist", type=Path, required=True)
    archives.add_argument("--wheel", type=Path, required=True)
    archives.add_argument("--expected-version", required=True)

    index = subparsers.add_parser("wait-index")
    index.add_argument("--index-url", required=True)
    index.add_argument("--wheel", required=True)
    index.add_argument("--sha256", required=True)
    index.add_argument("--timeout-seconds", type=float, default=900)
    index.add_argument("--poll-seconds", type=float, default=10)

    for name in ("verify-candidate", "verify-candidates"):
        candidate = subparsers.add_parser(name)
        candidate.add_argument("--directory", type=Path, required=True)
        candidate.add_argument("--version", required=True)
        candidate.add_argument("--commit", required=True)
        if name == "verify-candidate":
            candidate.add_argument("--artifact", choices=artifact_tags("0.5.0"), required=True)
            candidate.add_argument("--github-output", type=Path, nargs="?", const=Path("-"),
                                   help="write step outputs; default path is GITHUB_OUTPUT")

    install = subparsers.add_parser("install-verified")
    install.add_argument("--version", required=True)
    install.add_argument("--wheel-tag", choices=artifact_tags("0.5.0").values(), required=True)
    install.add_argument("--sha256", required=True)
    install.add_argument("--index-url", required=True)
    install.add_argument("--output", type=Path, required=True)

    provenance = subparsers.add_parser("provenance")
    provenance.add_argument("--package-root", type=Path, default=package_default)
    provenance.add_argument("--sdist", type=Path, required=True)
    provenance.add_argument("--wheel", type=Path, required=True)
    provenance.add_argument("--commit", required=True)
    provenance.add_argument("--build-platform", required=True)
    provenance.add_argument("--output", type=Path, required=True)

    preflight = subparsers.add_parser("preflight")
    preflight.add_argument("--package-root", type=Path, default=package_default)
    preflight.add_argument("--tag", required=True)
    preflight.add_argument("--commit", required=True)
    preflight.add_argument("--api-url", default=os.environ.get("GITHUB_API_URL"))
    preflight.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "validate-static":
        result = validate_static_versions(args.package_root, args.tag)
    elif args.command == "validate-distributions":
        result = validate_distributions(args.sdist, args.wheel, args.expected_version)
    elif args.command == "provenance":
        result = build_provenance(
            args.package_root,
            args.sdist,
            args.wheel,
            commit=args.commit,
            build_platform=args.build_platform,
        )
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    elif args.command == "wait-index":
        result = wait_for_index(
            args.index_url, args.wheel, args.sha256,
            timeout_seconds=args.timeout_seconds, poll_seconds=args.poll_seconds,
        )
    elif args.command == "verify-candidate":
        result = verify_candidate(args.directory, args.version, args.commit, args.artifact)
        if args.github_output:
            path = (Path(os.environ["GITHUB_OUTPUT"]) if args.github_output == Path("-")
                    else args.github_output)
            with path.open("a", encoding="utf-8") as stream:
                stream.write("".join(f"{key}={value}\n" for key, value in result.items()))
    elif args.command == "verify-candidates":
        result = verify_candidates(args.directory, args.version, args.commit)
    elif args.command == "install-verified":
        result = install_verified(args.version, args.wheel_tag, args.sha256, args.index_url, args.output)
    else:
        token = os.environ.get("GH_TOKEN")
        if not args.api_url or not args.repository or not token:
            raise ReleaseError("preflight requires GITHUB_API_URL, GITHUB_REPOSITORY, and GH_TOKEN")
        validate_static_versions(args.package_root, args.tag)
        read = github_reader(args.api_url, args.repository, token)
        if read("") is None:
            raise ReleaseError("cannot read the release repository with this token")
        validate_release_target(read, args.tag, args.commit)
        result = {"source_commit": args.commit, "tag": args.tag}
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ReleaseError as error:
        print(f"collector release validation failed: {error}", file=sys.stderr)
        raise SystemExit(1) from None
