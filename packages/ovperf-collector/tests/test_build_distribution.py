# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Distribution contracts, including a dirty editable-install source tree."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shlex
import re
import runpy
import shutil
import struct
import subprocess
import sys
import tarfile
import zipfile
from email.parser import BytesParser

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
# The project license: beside the package, or, in the public source snapshot,
# once at the snapshot's root, where a build of the package takes it from.
LICENSE = PACKAGE / "LICENSE" if (PACKAGE / "LICENSE").is_file() else PACKAGE.parents[1] / "LICENSE"


@pytest.fixture(scope="module", autouse=True)
def distribution_dependencies():
    # Check only when a distribution test is selected. A collection-time skip
    # also appears in GPU/Nsight-only runs and violates their no-skips contract.
    pytest.importorskip("setuptools", reason="distribution tests require build-time setuptools")
    # Preload commands on the real host before tests simulate another OS.
    # Load command implementations before tests simulate another platform.
    from setuptools.command import build_ext  # noqa: F401
    try:
        from setuptools.command import bdist_wheel  # noqa: F401
    except ImportError:
        from wheel import bdist_wheel  # noqa: F401


@pytest.mark.parametrize("platform", ["freebsd14", "sunos5"])
@pytest.mark.parametrize("legacy_sdk", [None, "1"])
def test_unsupported_platform_build_declares_no_native_extension(monkeypatch, platform, legacy_sdk):
    if legacy_sdk is None:
        monkeypatch.delenv("OVPC_INCLUDE_SDK", raising=False)
    else:
        monkeypatch.setenv("OVPC_INCLUDE_SDK", legacy_sdk)
    import setuptools
    captured = {}
    monkeypatch.setattr(setuptools, "setup", lambda **options: captured.update(options))
    original_platform = sys.platform
    monkeypatch.setattr(sys, "platform", platform)
    runpy.run_path(str(PACKAGE / "setup.py"))
    assert captured["ext_modules"] == []
    # Tag computation belongs to setuptools on the real host. Only extension
    # selection above simulates an OS, not Python's own sysconfig installation.
    monkeypatch.setattr(sys, "platform", original_platform)
    monkeypatch.chdir(PACKAGE)
    distribution = captured.pop("distclass")(captured)
    wheel = distribution.get_command_obj("bdist_wheel")
    wheel.ensure_finalized()
    assert not wheel.root_is_pure
    assert wheel.get_tag()[:2] == ("py3", "none")
    assert wheel.get_tag()[2] != "any", "timing-only wheel must not install on native Linux"


def test_dirty_source_distribution_excludes_prebuilt_libraries(tmp_path):
    checkout = tmp_path / "collector"
    shutil.copytree(PACKAGE, checkout, ignore=shutil.ignore_patterns(
        "__pycache__", "build", "dist", "*.egg-info", "*.so*", "*.dll", "*.dylib"))
    shutil.copyfile(LICENSE, checkout / "LICENSE")
    poison = checkout / "src/ovperf_collector/libovperf_collector.so.0"
    poison.write_bytes(b"stale editable-install library, never a source input")
    (checkout / "c/src/nvml.h").write_text("build-only header must not ship")
    (checkout / "c/src/ovpc_api.o").write_bytes(b"stale object, never a source input")
    staged = checkout / "src/ovperf_collector/sdk/source/tools/nvml_header.py"
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_text("# Staged by an editable install, never a source input.\n")
    # Newer timestamps must not let generated package data win over source.
    os.utime(poison, (2_000_000_000, 2_000_000_000))
    result = subprocess.run(
        [sys.executable, "setup.py", "sdist", "--dist-dir", str(tmp_path / "dist")],
        cwd=checkout, text=True, capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    sdist, = (tmp_path / "dist").glob("*.tar.gz")
    with tarfile.open(sdist) as archive:
        names = archive.getnames()
    assert not any(".so" in Path(name).name or name.endswith((".dll", ".dylib")) for name in names)
    assert not any(Path(name).name == "nvml.h" for name in names)
    assert not any("/src/ovperf_collector/sdk/" in name for name in names)
    assert any(name.endswith("/c/src/ovpc_core.c") for name in names)
    with tarfile.open(sdist) as archive:
        root = names[0].split("/", 1)[0]
        for relative in ("README.pypi.md", "LICENSE", "LICENSE-NVTX.txt", "LICENSE-NVML.txt", "LICENSE-MINGW-W64.txt", "LICENSE-LLVM.txt", "third_party/nvtx3/LICENSE.txt", "third_party/README.md"):
            member = archive.extractfile(f"{root}/{relative}")
            assert member is not None, f"sdist is missing distribution file {relative}"
            assert member.read() == (LICENSE if relative == "LICENSE" else PACKAGE / relative).read_bytes()
    # A wheel carries exactly the native build inputs this source distribution ships.
    native = runpy.run_path(str(PACKAGE / "tools/native_sdk.py"))["native_source_files"](checkout)
    assert _native_sources_of(sdist) == {name: path.read_bytes() for name, path in native.items()}


def _native_sources_of(sdist):
    selected = runpy.run_path(str(PACKAGE / "tools/native_sdk.py"))["is_native_source"]
    with tarfile.open(sdist) as archive:
        root = archive.getnames()[0].split("/", 1)[0] + "/"
        return {member.name.removeprefix(root): archive.extractfile(member).read()
                for member in archive.getmembers()
                if member.isfile() and selected(member.name.removeprefix(root))}


def _package_without_license(checkout):
    shutil.copytree(PACKAGE, checkout, ignore=shutil.ignore_patterns(
        "__pycache__", "build", "dist", "*.egg-info", "*.so*", "*.dll", "*.dylib", "LICENSE"))
    assert not (checkout / "LICENSE").exists()
    return checkout


def _source_snapshot(root, modules=({"name": "ovperf-collector", "path": "packages/ovperf-collector"},)):
    # Laid out as the public source snapshot: the license and the manifest at
    # the root, the package two levels below it with no license of its own.
    checkout = _package_without_license(root / "packages" / "ovperf-collector")
    (root / "LICENSE").write_bytes(b"the license at the root\n")
    (root / "public-manifest.json").write_text(json.dumps({"modules": list(modules), "schema_version": 1}))
    return checkout


def _setup(checkout, *arguments):
    return subprocess.run([sys.executable, "setup.py", *arguments], cwd=checkout, text=True, capture_output=True,
                          timeout=120)


def _sdist_license(dist):
    sdist, = dist.glob("*.tar.gz")
    with tarfile.open(sdist) as archive:
        root = archive.getnames()[0].split("/", 1)[0]
        metadata = BytesParser().parsebytes(archive.extractfile(f"{root}/PKG-INFO").read())
        assert "LICENSE" in metadata.get_all("License-File")
        return archive.extractfile(f"{root}/LICENSE").read()


def test_build_in_the_source_snapshot_takes_the_license_from_its_root(tmp_path):
    checkout = _source_snapshot(tmp_path / "snapshot")
    # A query makes nothing and leaves the tree as it is.
    for question in ("--version", "--name"):
        query = _setup(checkout, question)
        assert query.returncode == 0, query.stdout + query.stderr
        assert not (checkout / "LICENSE").exists()
    built = _setup(checkout, "sdist", "--dist-dir", str(tmp_path / "first"))
    assert built.returncode == 0, built.stdout + built.stderr
    assert _sdist_license(tmp_path / "first") == b"the license at the root\n"
    assert (checkout / "LICENSE").read_bytes() == b"the license at the root\n"
    # The copy follows the root's.
    (tmp_path / "snapshot/LICENSE").write_bytes(b"the license at the root, changed\n")
    built = _setup(checkout, "sdist", "--dist-dir", str(tmp_path / "second"))
    assert built.returncode == 0, built.stdout + built.stderr
    assert _sdist_license(tmp_path / "second") == b"the license at the root, changed\n"


@pytest.mark.parametrize("layout", ["a-module-that-is-not-there-first", "the-package-under-another-name",
                                    "setup-reached-through-a-link"])
def test_source_snapshot_is_recognised_by_the_directory_its_manifest_names(tmp_path, layout):
    # The manifest names directories. The package is the one whose directory
    # this is, whatever is listed before it, under whatever name it is
    # reached, and through whatever link setup.py is started.
    if os.name == "nt" and layout != "a-module-that-is-not-there-first":
        pytest.skip("needs a symbolic link")
    root = tmp_path / "snapshot"
    package = {"name": "ovperf-collector", "path": "packages/ovperf-collector"}
    if layout == "a-module-that-is-not-there-first":
        checkout = _source_snapshot(root, modules=({"name": "absent", "path": "packages/absent"}, package))
        command = [sys.executable, "setup.py"]
    elif layout == "the-package-under-another-name":
        checkout = _source_snapshot(root, modules=({"name": "ovperf-collector", "path": "packages/alias"},))
        (root / "packages/alias").symlink_to(checkout, target_is_directory=True)
        command = [sys.executable, "setup.py"]
    else:
        checkout = _source_snapshot(root)
        (tmp_path / "link").symlink_to(checkout, target_is_directory=True)
        command = [sys.executable, str(tmp_path / "link/setup.py")]
    built = subprocess.run([*command, "sdist", "--dist-dir", str(tmp_path / "dist")], cwd=checkout, text=True,
                           capture_output=True, timeout=120)
    assert built.returncode == 0, built.stdout + built.stderr
    assert _sdist_license(tmp_path / "dist") == b"the license at the root\n"


@pytest.mark.parametrize("surroundings", ["alone", "another-package", "no-license", "[1, 2]", "{}", "not JSON",
                                          '{"modules": [{"name": "ovperf-collector"}]}'])
def test_build_without_the_license_stops(tmp_path, surroundings):
    # A copy of the package directory alone, or one below a root that is not
    # this package's snapshot, has no license to carry.
    if surroundings == "alone":
        checkout = _package_without_license(tmp_path / "collector")
    elif surroundings == "another-package":
        checkout = _source_snapshot(tmp_path / "root", modules=({"name": "other", "path": "packages/other"},))
        (tmp_path / "root/packages/other").mkdir()
    else:
        checkout = _source_snapshot(tmp_path / "root")
        if surroundings == "no-license":
            (tmp_path / "root/LICENSE").unlink()
        else:
            (tmp_path / "root/public-manifest.json").write_text(surroundings)
    built = _setup(checkout, "sdist", "--dist-dir", str(tmp_path / "dist"))
    assert built.returncode != 0
    assert "LICENSE is missing" in built.stderr, built.stderr
    assert not list((tmp_path / "dist").glob("*")) and not (checkout / "LICENSE").exists()
    # With the license beside it the same copy builds, whatever is above it.
    shutil.copyfile(LICENSE, checkout / "LICENSE")
    built = _setup(checkout, "sdist", "--dist-dir", str(tmp_path / "dist"))
    assert built.returncode == 0, built.stdout + built.stderr
    assert _sdist_license(tmp_path / "dist") == LICENSE.read_bytes()


def test_license_that_cannot_be_copied_stops_the_build_with_the_reason(tmp_path):
    if os.name == "nt" or os.geteuid() == 0:
        pytest.skip("needs a directory this user cannot write to")
    checkout = _source_snapshot(tmp_path / "snapshot")
    checkout.chmod(0o555)
    try:
        built = _setup(checkout, "sdist", "--dist-dir", str(tmp_path / "dist"))
    finally:
        checkout.chmod(0o755)
    assert built.returncode != 0
    assert "cannot copy" in built.stderr and "Traceback" not in built.stderr, built.stderr


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="native Linux wheel")
@pytest.mark.parametrize("legacy_sdk", [None, "0"])
def test_native_wheel_rebuilds_newer_stale_build_output(tmp_path, legacy_sdk):
    checkout = tmp_path / "collector"
    shutil.copytree(PACKAGE, checkout, ignore=shutil.ignore_patterns(
        "__pycache__", "build", "dist", "*.egg-info", "*.so*"))
    shutil.copyfile(LICENSE, checkout / "LICENSE")
    command = [sys.executable, "setup.py", "bdist_wheel", "--dist-dir", str(tmp_path / "dist")]
    environment = dict(os.environ)
    environment.pop("OVPC_REQUIRE_BUILD", None)
    environment.pop("OVPC_INCLUDE_SDK", None)
    if legacy_sdk is not None:
        environment["OVPC_INCLUDE_SDK"] = legacy_sdk
    first = subprocess.run(command, cwd=checkout, env=environment, text=True, capture_output=True, timeout=120)
    assert first.returncode == 0, first.stdout + first.stderr
    built, = (checkout / "build").glob("lib*/ovperf_collector/libovperf_collector.so.0")
    built.write_bytes(b"stale build output")
    built.with_name("libovperf_collector.so").write_bytes(b"stale alias picked first by loader")
    sdk = built.parent / "sdk"
    assert (sdk / "include/ovperf_collector/ovperf_collector.h").is_file(), "native build omitted the SDK"
    (sdk / "stale-header.h").write_bytes(b"stale SDK output")
    os.utime(built, (2_000_000_000, 2_000_000_000))
    second = subprocess.run(command, cwd=checkout, env=environment, text=True, capture_output=True, timeout=120)
    assert second.returncode == 0, second.stdout + second.stderr
    wheel, = (tmp_path / "dist").glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        library = archive.read("ovperf_collector/libovperf_collector.so.0")
        assert [name for name in archive.namelist() if ".so" in name] == [
            "ovperf_collector/libovperf_collector.so.0"
        ], "wheel retained an older native alias alongside the rebuilt library"
    assert library.startswith(b"\x7fELF"), "wheel reused the stale build output"
    extracted = tmp_path / "extracted"
    with zipfile.ZipFile(wheel) as archive:
        assert "ovperf_collector/sdk/stale-header.h" not in archive.namelist()
        expected = runpy.run_path(str(PACKAGE / "tools/native_sdk.py"))["sdk_text_files"](
            PACKAGE, wheel.name.split("-")[1], False)
        for name, data in expected.items():
            assert archive.read("ovperf_collector/sdk/" + name) == data
        archive.extractall(extracted)
    result = subprocess.run(
        [sys.executable, str(PACKAGE / "tools/verify_native_sdk.py"),
         "--package-root", str(extracted / "ovperf_collector"),
         "--work-dir", str(tmp_path / "wheel-consumer")],
        text=True, capture_output=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    with zipfile.ZipFile(wheel) as archive:
        # Current builds use the PEP 639 layout required by setuptools 77+.
        for relative in ("LICENSE", "LICENSE-NVTX.txt", "LICENSE-NVML.txt", "LICENSE-MINGW-W64.txt", "LICENSE-LLVM.txt", "third_party/nvtx3/LICENSE.txt"):
            matches = [name for name in archive.namelist()
                       if name.endswith(".dist-info/licenses/" + relative)]
            assert len(matches) == 1, f"wheel must carry exactly one copy of {relative}: {matches}"
            assert archive.read(matches[0]) == (LICENSE if relative == "LICENSE" else PACKAGE / relative).read_bytes()
        metadata, = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        description = BytesParser().parsebytes(archive.read(metadata)).get_payload()
        assert description.strip() == (PACKAGE / "README.pypi.md").read_text().strip()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="native Linux build")
def test_inplace_build_stages_sdk_beside_native_library(tmp_path):
    checkout = tmp_path / "collector"
    shutil.copytree(PACKAGE, checkout, ignore=shutil.ignore_patterns(
        "__pycache__", "build", "dist", "*.egg-info", "*.so*"))
    shutil.copyfile(LICENSE, checkout / "LICENSE")
    environment = dict(os.environ)
    environment.pop("OVPC_INCLUDE_SDK", None)
    environment.pop("OVPC_REQUIRE_BUILD", None)
    result = subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"],
                            cwd=checkout, env=environment, text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    package = checkout / "src/ovperf_collector"
    assert (package / "libovperf_collector.so.0").is_file()
    for directory in (checkout / "c/include", checkout / "cpp/include"):
        for header in directory.rglob("*"):
            if header.is_file() and header.suffix in {".h", ".hpp"}:
                assert (package / "sdk/include" / header.relative_to(directory)).read_bytes() == header.read_bytes()
    assert (package / "sdk/lib/cmake/ovperf_collector/ovperf_collectorConfig.cmake").is_file()
    assert (package / "sdk/lib/cmake/ovperf_collector/ovperf_collectorConfigVersion.cmake").is_file()
    native = runpy.run_path(str(PACKAGE / "tools/native_sdk.py"))["native_source_files"](checkout)
    staged = package / "sdk/source"
    assert {path.relative_to(staged).as_posix(): path.read_bytes() for path in staged.rglob("*") if path.is_file()} \
        == {name: path.read_bytes() for name, path in native.items()}


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="native Linux wheel")
def test_wheel_built_from_the_sdist_installs_the_native_build_inputs_it_ships(tmp_path):
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv creates the fresh environment the wheel is installed in")
    checkout = tmp_path / "collector"
    shutil.copytree(PACKAGE, checkout, ignore=shutil.ignore_patterns(
        "__pycache__", "build", "dist", "*.egg-info", "*.so*", "sdk"))
    shutil.copyfile(LICENSE, checkout / "LICENSE")
    (checkout / "c/src/nvml.h").write_text("build-only header must not ship")
    environment = {key: value for key, value in os.environ.items() if key not in {
        "OVPC_REQUIRE_BUILD", "OVPC_INCLUDE_SDK", "OVPC_LIBRARY", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV",
        "UV_PROJECT_ENVIRONMENT"}}

    def run(*command, cwd=tmp_path, timeout=120):
        result = subprocess.run(command, cwd=cwd, env=environment, text=True, capture_output=True, timeout=timeout)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    run(sys.executable, "setup.py", "sdist", "--dist-dir", str(tmp_path / "sdist"), cwd=checkout)
    sdist, = (tmp_path / "sdist").glob("*.tar.gz")
    with tarfile.open(sdist) as archive:
        # Only the data filter where this Python has it; its sdist is ours.
        archive.extractall(tmp_path / "unpacked", **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    unpacked, = (tmp_path / "unpacked").iterdir()
    run(sys.executable, "setup.py", "bdist_wheel", "--dist-dir", str(tmp_path / "dist"), cwd=unpacked, timeout=300)
    wheel, = (tmp_path / "dist").glob("*.whl")
    shipped = _native_sources_of(sdist)
    assert {"c/src/ovpc_api.c", "c/src/ovpc_internal.h", "c/include/ovperf_collector/ovperf_collector.h",
            "third_party/README.md", "third_party/nvtx3/LICENSE.txt", "tools/nvml_header.py",
            "tools/nvml_header.json"} <= set(shipped)
    folder = "ovperf_collector/sdk/source/"
    with zipfile.ZipFile(wheel) as archive:
        carried = {name.removeprefix(folder): archive.read(name) for name in archive.namelist()
                   if name.startswith(folder) and not name.endswith("/")}
    assert carried == shipped
    assert not any(Path(name).name == "nvml.h" for name in carried)

    environment_folder = tmp_path / "fresh environment"
    run(uv, "venv", "--no-config", "--python", sys.executable, str(environment_folder))
    python = environment_folder / "bin/python"
    run(uv, "pip", "install", "--no-config", "--offline", "--no-deps", "--python", str(python), str(wheel))
    verify = [str(python), "-I", str(PACKAGE / "tools/verify_installed_wheel.py"),
              "--expected-version", wheel.name.split("-")[1], "--output", str(tmp_path / "smoke.json")]
    run(*verify)
    found, package = map(Path, json.loads(run(str(python), "-I", "-c", (
        "import json, pathlib, ovperf_collector as pc; "
        "print(json.dumps([str(pc.native_source_dir()), str(pathlib.Path(pc.__file__).resolve().parent)]))"))))
    assert found == package / "sdk" / "source"
    assert {path.relative_to(found).as_posix(): path.read_bytes() for path in found.rglob("*") if path.is_file()} \
        == shipped
    (found / "c/src/ovpc_internal.h").unlink()
    result = subprocess.run(verify, cwd=tmp_path, env=environment, text=True, capture_output=True, timeout=120)
    assert result.returncode != 0 and "ovpc_internal.h" in result.stderr


def test_linux_native_build_failure_is_fatal_without_opt_in(monkeypatch):
    import setuptools
    from setuptools.command.build_ext import build_ext
    captured = {}
    monkeypatch.setattr(setuptools, "setup", lambda **options: captured.update(options))
    monkeypatch.delenv("OVPC_INCLUDE_SDK", raising=False)
    monkeypatch.delenv("OVPC_REQUIRE_BUILD", raising=False)
    original_platform = sys.platform
    monkeypatch.setattr(sys, "platform", "linux")
    runpy.run_path(str(PACKAGE / "setup.py"))
    monkeypatch.setattr(sys, "platform", original_platform)

    def unavailable_toolchain(command):
        raise OSError("Native compiler unavailable")

    monkeypatch.setattr(build_ext, "run", unavailable_toolchain)
    build = captured["cmdclass"]["build_ext"](captured.pop("distclass")(captured))
    with pytest.raises(OSError, match="Native compiler unavailable"):
        build.run()


def test_windows_build_selects_native_windows_sources(monkeypatch):
    import setuptools
    captured = {}
    monkeypatch.setattr(setuptools, "setup", lambda **options: captured.update(options))
    monkeypatch.setattr(sys, "platform", "win32")
    runpy.run_path(str(PACKAGE / "setup.py"))
    extension, = captured["ext_modules"]
    names = {Path(source).name for source in extension.sources}
    assert {"ovpc_proc_windows.c", "ovpc_cpu_edges_windows.c", "ovpc_platform_windows.c"} <= names
    assert "ovpc_proc.c" not in names and "ovpc_cpu_edges.c" not in names


def test_macos_build_selects_native_macos_sources(monkeypatch):
    import setuptools
    captured = {}
    monkeypatch.setattr(setuptools, "setup", lambda **options: captured.update(options))
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    runpy.run_path(str(PACKAGE / "setup.py"))
    extension, = captured["ext_modules"]
    names = {Path(source).name for source in extension.sources}
    assert {"ovpc_proc_macos.c", "ovpc_cpu_edges_macos.c", "ovpc_hwinfo_macos.c"} <= names
    assert "ovpc_proc.c" not in names and "ovpc_cpu_edges.c" not in names
    assert not any(name.endswith("_windows.c") for name in names)


@pytest.mark.parametrize("python_target, requested, expected", [
    ("11.0", None, "15.0"), ("14.0", None, "15.0"),
    ("15.0", None, "15.0"), ("26.0", None, "26.0"),
    ("14.0", "26.1", "26.0"), ("26.0", "15.0", "26.0"),
    (None, None, "15.0"),
])
def test_macos_support_floor_and_python_target(monkeypatch, python_target, requested, expected):
    import setuptools
    import sysconfig
    monkeypatch.setattr(setuptools, "setup", lambda **options: None)
    namespace = runpy.run_path(str(PACKAGE / "setup.py"))
    monkeypatch.setattr(sysconfig, "get_config_var", lambda name: python_target)
    monkeypatch.delenv("MACOSX_DEPLOYMENT_TARGET", raising=False)
    if requested is not None:
        monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", requested)
    assert namespace["macos_deployment_target"]() == expected


@pytest.mark.parametrize("requested", ["14.0", "10.15", "garbage", "-15", "15.bad"])
def test_macos_rejects_unsupported_explicit_target(monkeypatch, requested):
    import setuptools
    monkeypatch.setattr(setuptools, "setup", lambda **options: None)
    namespace = runpy.run_path(str(PACKAGE / "setup.py"))
    monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", requested)
    with pytest.raises(SystemExit, match="MACOSX_DEPLOYMENT_TARGET.*15"):
        namespace["macos_deployment_target"]()


def test_intel_macos_build_has_no_native_library(monkeypatch):
    # Apple silicon only: an Intel Mac, or an x86_64 Python under Rosetta,
    # installs the package without a library, like any unsupported platform.
    import setuptools
    captured = {}
    monkeypatch.setattr(setuptools, "setup", lambda **options: captured.update(options))
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    runpy.run_path(str(PACKAGE / "setup.py"))
    assert captured["ext_modules"] == []


@pytest.mark.parametrize("machine, reported, tag", [
    ("arm64", "macosx_11_0_universal2", "macosx_15_0_arm64"),
    ("x86_64", "macosx_10_13_universal2", "macosx_10_13_x86_64"),
    ("arm64", "macosx_11_0_arm64", "macosx_15_0_arm64"),
    ("x86_64", "macosx_10_13_x86_64", "macosx_10_13_x86_64"),
])
def test_macos_wheel_of_a_universal_interpreter_is_tagged_for_its_machine(monkeypatch, machine, reported, tag):
    # A universal2 interpreter runs as either architecture and reports
    # universal2 as both. The wheel is one architecture's: an arm64 build
    # carries the arm64 library, and an x86_64 build carries none, which an
    # arm64 interpreter, that takes a universal2 wheel, must not be offered.
    import setuptools
    captured = {}
    monkeypatch.setattr(setuptools, "setup", lambda **options: captured.update(options))
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: machine)
    runpy.run_path(str(PACKAGE / "setup.py"))
    assert bool(captured["ext_modules"]) is (machine == "arm64")
    wheel = captured["cmdclass"]["bdist_wheel"]
    import sysconfig
    monkeypatch.delenv("MACOSX_DEPLOYMENT_TARGET", raising=False)
    monkeypatch.setattr(sysconfig, "get_config_var", lambda name: "11.0")
    # What the interpreter reports, as the base command reads it.
    monkeypatch.setattr(wheel.__mro__[1], "get_tag", lambda self: ("cp313", "cp313", reported))
    assert wheel.get_tag(object.__new__(wheel)) == ("py3", "none", tag)


def test_linux_build_selects_no_other_os_sources(monkeypatch):
    import setuptools
    captured = {}
    monkeypatch.setattr(setuptools, "setup", lambda **options: captured.update(options))
    monkeypatch.setattr(sys, "platform", "linux")
    runpy.run_path(str(PACKAGE / "setup.py"))
    extension, = captured["ext_modules"]
    names = {Path(source).name for source in extension.sources}
    assert {"ovpc_proc.c", "ovpc_cpu_edges.c"} <= names
    assert not any(name.endswith(("_windows.c", "_macos.c")) for name in names)


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_cmake_native_build_failure_is_fatal(monkeypatch, platform):
    import setuptools
    from setuptools.command.build_ext import build_ext

    captured = {}
    monkeypatch.setattr(setuptools, "setup", lambda **options: captured.update(options))
    original_platform = sys.platform
    monkeypatch.setattr(sys, "platform", platform)
    if platform == "darwin":
        # The parameter shadows the module; Apple silicon is the macOS build.
        monkeypatch.setattr(sys.modules["platform"], "machine", lambda: "arm64")
    runpy.run_path(str(PACKAGE / "setup.py"))
    monkeypatch.setattr(sys, "platform", original_platform)
    monkeypatch.delenv("OVPC_REQUIRE_BUILD", raising=False)

    def unavailable_toolchain(command):
        raise OSError("native compiler unavailable")

    monkeypatch.setattr(build_ext, "run", unavailable_toolchain)
    build = captured["cmdclass"]["build_ext"](captured.pop("distclass")(captured))
    with pytest.raises(OSError, match="native compiler unavailable"):
        build.run()


@pytest.mark.parametrize("value, expected", [
    (None, True), ("", True), ("1", True), ("ON", True), (" yes ", True), ("True", True),
    ("0", False), ("OFF", False), ("off", False), ("no", False), ("False", False),
])
def test_macos_ioreport_option_reads_on_and_off(monkeypatch, value, expected):
    import setuptools
    monkeypatch.setattr(setuptools, "setup", lambda **options: None)
    option = runpy.run_path(str(PACKAGE / "setup.py"))["macos_ioreport"]
    if value is None:
        monkeypatch.delenv("OVPC_MACOS_IOREPORT", raising=False)
    else:
        monkeypatch.setenv("OVPC_MACOS_IOREPORT", value)
    assert option() is expected


@pytest.mark.parametrize("value", ["of", "2", "none", "disabled", "-"])
def test_macos_ioreport_option_rejects_any_other_value(monkeypatch, value):
    # A build that must not load the library cannot be decided by a
    # misspelling that silently reads as "on".
    import setuptools
    monkeypatch.setattr(setuptools, "setup", lambda **options: None)
    option = runpy.run_path(str(PACKAGE / "setup.py"))["macos_ioreport"]
    monkeypatch.setenv("OVPC_MACOS_IOREPORT", value)
    with pytest.raises(SystemExit, match="OVPC_MACOS_IOREPORT must be ON or OFF"):
        option()


def _macho_dylib(data: bytes) -> tuple[int, str, str, int, bool]:
    """(filetype, install name, minimum OS, debug-map symbols, DWARF segment)
    of a thin 64-bit Mach-O image."""
    magic, _cpu, _subtype, filetype, ncmds = struct.unpack_from("<IiiII", data, 0)
    assert magic == 0xFEEDFACF, "not a thin 64-bit little-endian Mach-O image"
    offset, install_name, minos, stabs, dwarf = 32, "", "", 0, False
    for _ in range(ncmds):
        command, size = struct.unpack_from("<II", data, offset)
        if command == 0xD:  # LC_ID_DYLIB
            name_offset, = struct.unpack_from("<I", data, offset + 8)
            install_name = data[offset + name_offset:offset + size].split(b"\0", 1)[0].decode()
        elif command == 0x32:  # LC_BUILD_VERSION
            version, = struct.unpack_from("<I", data, offset + 12)
            minos = f"{version >> 16}.{(version >> 8) & 0xFF}"
        elif command == 0x2:  # LC_SYMTAB: count STABS entries (N_SO, N_OSO, ...)
            symbols, count = struct.unpack_from("<II", data, offset + 8)
            stabs = sum(1 for index in range(count) if data[symbols + 16 * index + 4] & 0xE0)
        elif command == 0x19:  # LC_SEGMENT_64
            dwarf = dwarf or data[offset + 8:offset + 24].rstrip(b"\0") == b"__DWARF"
        offset += size
    return filetype, install_name, minos, stabs, dwarf


def _configure_native(source, build, *options, deployment=None):
    environment = dict(os.environ)
    environment.pop("MACOSX_DEPLOYMENT_TARGET", None)
    if deployment is not None:
        environment["MACOSX_DEPLOYMENT_TARGET"] = deployment
    environment["PATH"] = os.pathsep.join([
        str(Path(sys.executable).parent), environment.get("PATH", "")])
    return subprocess.run([
        "cmake", "-S", str(source), "-B", str(build), "-G", "Ninja",
        "-DBUILD_TESTING=OFF", "-DOVPC_BUILD_BENCH=OFF",
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", *options,
    ], env=environment, text=True, capture_output=True, timeout=120)


@pytest.mark.skipif(sys.platform != "darwin", reason="native macOS CMake")
@pytest.mark.parametrize("via_toolchain", [False, True])
def test_macos_host_linux_target_ignores_macos_deployment_floor(tmp_path, via_toolchain):
    if via_toolchain:
        toolchain = tmp_path / "linux.cmake"
        toolchain.write_text('set(CMAKE_SYSTEM_NAME Linux)\n')
        options = [f"-DCMAKE_TOOLCHAIN_FILE={toolchain}"]
    else:
        options = ["-DCMAKE_SYSTEM_NAME=Linux"]
    # Configure target selection with the host compiler, without claiming a
    # Linux binary build. Older CMake does not discover the host SDK for this
    # synthetic Linux target. Avoid Ninja's ELF-only install-RPATH relinking.
    sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()
    flags = "-isysroot " + shlex.quote(sdk)
    result = _configure_native(PACKAGE, tmp_path / "build", *options,
                               f"-DCMAKE_C_FLAGS={flags}", f"-DCMAKE_CXX_FLAGS={flags}",
                               "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", deployment="13.0")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(sys.platform != "darwin", reason="native macOS CMake")
@pytest.mark.parametrize("explicit, environment, expected", [
    (None, None, "15.0"), ("14.0", None, None), (None, "14.0", None),
    ("invalid", None, None), ("26.0", None, "26.0"), (None, "26.0", "26.0"),
])
def test_macos_cmake_deployment_target_contract(tmp_path, explicit, environment, expected):
    options = [] if explicit is None else [f"-DCMAKE_OSX_DEPLOYMENT_TARGET={explicit}"]
    build = tmp_path / "build"
    result = _configure_native(PACKAGE, build, *options, deployment=environment)
    if expected is None:
        assert result.returncode != 0
        assert "requires CMAKE_OSX_DEPLOYMENT_TARGET >= 15.0" in result.stderr
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        commands = json.loads((build / "compile_commands.json").read_text())
        assert commands
        assert all(f"-mmacosx-version-min={expected}" in row["command"] for row in commands)


@pytest.mark.skipif(sys.platform != "darwin", reason="native macOS CMake")
@pytest.mark.parametrize("parent_target", [None, "13.0", "14.0", "15.0", "26.0"])
def test_macos_subdirectory_preserves_parent_deployment_target(tmp_path, parent_target):
    source = tmp_path / "parent"
    source.mkdir()
    (source / "empty.c").write_text("int example(void) { return 0; }\n")
    (source / "CMakeLists.txt").write_text(
        'cmake_minimum_required(VERSION 3.22)\nproject(parent LANGUAGES C CXX)\n'
        'get_property(before CACHE CMAKE_OSX_DEPLOYMENT_TARGET PROPERTY VALUE)\n'
        'file(WRITE "${CMAKE_BINARY_DIR}/parent-before.txt" "${before}")\n'
        'add_library(before STATIC empty.c)\n'
        f'add_subdirectory("{PACKAGE.as_posix()}" collector)\n'
        'get_property(after CACHE CMAKE_OSX_DEPLOYMENT_TARGET PROPERTY VALUE)\n'
        'file(WRITE "${CMAKE_BINARY_DIR}/parent-after.txt" "${after}")\n'
        'add_library(after STATIC empty.c)\n')
    build = tmp_path / "build"
    options = [] if parent_target is None else [f"-DCMAKE_OSX_DEPLOYMENT_TARGET={parent_target}"]
    result = _configure_native(source, build, *options)
    if parent_target in ("13.0", "14.0"):
        assert result.returncode != 0
        assert "requires CMAKE_OSX_DEPLOYMENT_TARGET >= 15.0" in result.stderr
        assert re.search(r"^CMAKE_OSX_DEPLOYMENT_TARGET:[^=]+=" + re.escape(parent_target) + r"$",
                         (build / "CMakeCache.txt").read_text(), re.M)
        return
    assert result.returncode == 0, result.stdout + result.stderr
    assert (build / "parent-before.txt").read_text() == (build / "parent-after.txt").read_text()
    commands = json.loads((build / "compile_commands.json").read_text())
    for target in ("before", "after"):
        command, = [row["command"] for row in commands if f"CMakeFiles/{target}.dir/" in row["command"]]
        expected = parent_target or (build / "parent-before.txt").read_text()
        if expected:
            assert f"-mmacosx-version-min={expected}" in command
        else:
            assert "-mmacosx-version-min=" not in command
    environment = {**os.environ, "PATH": os.pathsep.join([
        str(Path(sys.executable).parent), os.environ.get("PATH", "")])}
    result = subprocess.run(["cmake", "--build", str(build), "--target", "ovpc_core", "--parallel", "3"],
                            env=environment, text=True, capture_output=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    library = (build / "collector/libovperf_collector.0.dylib").read_bytes()
    assert _macho_dylib(library)[2] == (parent_target or "15.0")


@pytest.mark.skipif(sys.platform != "darwin", reason="native macOS wheel")
def test_macos_wheel_carries_a_dylib_matching_its_tag(tmp_path):
    checkout = tmp_path / "collector"
    shutil.copytree(PACKAGE, checkout, ignore=shutil.ignore_patterns(
        "__pycache__", "build", "dist", "*.egg-info", "*.so*", "*.dylib"))
    shutil.copyfile(LICENSE, checkout / "LICENSE")
    # CMake and Ninja are build requirements, usually installed beside Python.
    # CFLAGS=-g asks for debug information, whose debug map would record this
    # build's absolute paths; the wheel's library must carry none either way.
    environment = {**os.environ, "CFLAGS": "-g",
                   "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")])}
    if not all(shutil.which(tool, path=environment["PATH"]) for tool in ("cmake", "ninja")):
        pytest.skip("CMake and Ninja build requirements are not installed")
    result = subprocess.run(
        [sys.executable, "setup.py", "bdist_wheel", "--dist-dir", str(tmp_path / "dist")],
        cwd=checkout, env=environment, text=True, capture_output=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    wheel, = (tmp_path / "dist").glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        native = [name for name in archive.namelist() if name.endswith(".dylib") or ".so" in name]
        assert native == ["ovperf_collector/libovperf_collector.0.dylib"]
        expected = runpy.run_path(str(PACKAGE / "tools/native_sdk.py"))["sdk_text_files"](
            PACKAGE, wheel.name.split("-")[1], False, True)
        assert {name for name in archive.namelist() if name.startswith("ovperf_collector/sdk/")} == {
            "ovperf_collector/sdk/" + name for name in expected}
        for name, data in expected.items():
            assert archive.read("ovperf_collector/sdk/" + name) == data
        library = archive.read(native[0])
        filetype, install_name, minos, stabs, dwarf = _macho_dylib(library)
    assert filetype == 6, "the wheel must carry an MH_DYLIB, not a loadable bundle"
    assert b"IOReport" in library, "the default build reads the IOReport sources"
    assert stabs == 0 and not dwarf, "the wheel's library carries debug information"
    assert str(tmp_path.resolve()).encode() not in library and str(tmp_path).encode() not in library
    assert install_name == "@rpath/libovperf_collector.0.dylib"
    tag = wheel.name.rsplit("-", 1)[1].removesuffix(".whl")
    major, minor = minos.split(".")
    # dyld refuses an image whose minimum OS is newer than the host, so the
    # tag must not promise an older macOS than the library was built for.
    assert tag == f"macosx_{major}_{minor}_{platform.machine()}"


@pytest.mark.skipif(sys.platform != "darwin", reason="native macOS wheel")
def test_macos_wheel_built_without_ioreport_does_not_name_the_library(tmp_path):
    checkout = tmp_path / "collector"
    shutil.copytree(PACKAGE, checkout, ignore=shutil.ignore_patterns(
        "__pycache__", "build", "dist", "*.egg-info", "*.so*", "*.dylib"))
    shutil.copyfile(LICENSE, checkout / "LICENSE")
    environment = {**os.environ, "OVPC_MACOS_IOREPORT": "0",
                   "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")])}
    if not all(shutil.which(tool, path=environment["PATH"]) for tool in ("cmake", "ninja")):
        pytest.skip("CMake and Ninja build requirements are not installed")
    result = subprocess.run(
        [sys.executable, "setup.py", "bdist_wheel", "--dist-dir", str(tmp_path / "dist")],
        cwd=checkout, env=environment, text=True, capture_output=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    wheel, = (tmp_path / "dist").glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        library = archive.read("ovperf_collector/libovperf_collector.0.dylib")
    assert b"IOReport" not in library


@pytest.mark.skipif(sys.platform != "darwin", reason="native macOS wheel")
def test_macos_evidence_build_keeps_what_it_linked_and_ships_the_same_library(tmp_path):
    checkout = tmp_path / "collector"
    shutil.copytree(PACKAGE, checkout, ignore=shutil.ignore_patterns(
        "__pycache__", "build", "dist", "*.egg-info", "*.so*", "*.dylib"))
    shutil.copyfile(LICENSE, checkout / "LICENSE")
    environment = {**os.environ,
                   "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")])}
    environment.pop("CFLAGS", None)
    if not all(shutil.which(tool, path=environment["PATH"]) for tool in ("cmake", "ninja")):
        pytest.skip("CMake and Ninja build requirements are not installed")
    libraries = {}
    # What an earlier build left there is not this build's evidence, and the
    # trace keeps Ninja's own prefix whatever the environment asks for.
    for stale in ("ir/stale.c.ll", "deps/stale.c.d"):
        (tmp_path / "evidence" / stale).parent.mkdir(parents=True)
        (tmp_path / "evidence" / stale).write_text("stale\n")
    for name, extra in (("plain", {}), ("evidence", {"OVPC_LINK_EVIDENCE_DIR": str(tmp_path / "evidence"),
                                                     "NINJA_STATUS": "[%f/%t %es] "})):
        result = subprocess.run(
            [sys.executable, "setup.py", "bdist_wheel", "--dist-dir", str(tmp_path / name)],
            cwd=checkout, env={**environment, **extra}, text=True, capture_output=True, timeout=300,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        wheel, = (tmp_path / name).glob("*.whl")
        with zipfile.ZipFile(wheel) as archive:
            libraries[name] = archive.read("ovperf_collector/libovperf_collector.0.dylib")
    evidence = tmp_path / "evidence"
    # The library the build linked, its map, and what built it.
    assert (evidence / "libovperf_collector.0.dylib").read_bytes() == libraries["evidence"]
    assert (evidence / "ovperf_collector.map").stat().st_size > 0
    filetype, _, _, stabs, dwarf = _macho_dylib(libraries["evidence"])
    assert filetype == 6 and stabs == 0 and not dwarf
    record = json.loads((evidence / "build.json").read_text())
    # The record holds the digest of every other file of the evidence, as
    # written; the wheel this test had built into the same directory is none.
    written = {path.relative_to(evidence).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
               for path in evidence.rglob("*") if path.is_file() and path.name != "build.json" and path.suffix != ".whl"}
    assert record["evidence"] == written and {"ovperf_collector.map", "link-trace.txt"} < set(written)
    assert set(record) == {"source_root", "python", "setuptools", "wheel", "cmake", "ninja", "cmake_reports",
                           "ninja_reports", "compiler", "sdk", "sdk_paths", "compiler_headers", "intermediate_commands",
                           "evidence"}
    # Where the build found the SDK and the compiler's headers: the files the compiler read lie there.
    sdk = subprocess.run(["xcrun", "--show-sdk-path"], text=True, capture_output=True).stdout.strip()
    assert sdk in record["sdk_paths"] and os.path.realpath(sdk) in record["sdk_paths"] and len(record["sdk_paths"]) <= 2
    assert all(path.endswith("/include") and "/usr/lib/clang/" in path for path in record["compiler_headers"])
    listed = (evidence / "deps/ovpc_core.c.d").read_text()
    assert any(path + "/usr/include/" in listed for path in record["sdk_paths"])
    assert any(path + "/" in listed for path in record["compiler_headers"])
    assert Path(record["source_root"]).resolve() == checkout.resolve()
    assert record["python"] == platform.python_version() and "clang" in record["compiler"] and record["sdk"][0].isdigit()
    assert record["sdk"] == subprocess.run(["xcrun", "--show-sdk-version"], text=True, capture_output=True).stdout.strip()
    for tool in ("setuptools", "wheel", "cmake", "ninja"):
        # The version of the distribution installed here; empty for a tool that is none.
        installed = [found.version for found in importlib.metadata.distributions() if found.metadata["Name"] == tool]
        assert record[tool] == (installed[0] if installed else ""), tool
    # What the programs the build ran say they are, not what is installed beside them.
    for tool in ("cmake", "ninja"):
        reported = subprocess.run([tool, "--version"], env=environment, text=True, capture_output=True).stdout
        assert record[tool + "_reports"] == reported.splitlines()[0].removeprefix("cmake version ").strip()
    sources = sorted(path.name for path in (PACKAGE / "c/src").glob("*.c")
                     if not path.name.endswith("_windows.c") and path.name not in ("ovpc_proc.c", "ovpc_cpu_edges.c"))
    # The compiler's intermediate code of each source, before optimization and
    # with debug information, and the list of the files the compiler read.
    assert sorted(path.name for path in (evidence / "ir").iterdir()) == [name + ".ll" for name in sources]
    assert sorted(path.name for path in (evidence / "deps").iterdir()) == [name + ".d" for name in sources]
    code = (evidence / "ir/ovpc_api.c.ll").read_text()
    assert "\ndefine " in code and "@ovpc_initialize(" in code and "!DISubprogram(" in code
    assert f'directory: "{record["source_root"]}"' in code
    # A function the optimizer folds into its callers is still defined there:
    # the code is the compiler's output before any pass ran. The library's
    # symbols do not have it.
    folded = re.search(r"^define internal [^@\n]*@(ovpc_isxdigit)\(", (evidence / "ir/ovpc_gpu.c.ll").read_text(), re.M)
    assert folded is not None
    assert b"ovpc_isxdigit" not in libraries["evidence"]
    read = (evidence / "deps/ovpc_api.c.d").read_text()
    assert read.startswith("ovpc_api.c:") and "c/src/ovpc_internal.h" in read and "/usr/include/" in read
    # Each was written by the command the build ran for that source, with the
    # same definitions, include paths and optimization level, and only the
    # output changed. The trace holds the commands the build ran.
    trace = (evidence / "link-trace.txt").read_text()
    assert sorted(record["intermediate_commands"]) == sources
    for name, command in record["intermediate_commands"].items():
        ran = next(line for line in trace.splitlines()
                   if line.endswith(f"-c {checkout.resolve()}/c/src/{name}") and "CMakeFiles/ovpc_core.dir/" in line)
        words = shlex.split(ran.split("] ", 1)[1])
        kept = [word for index, word in enumerate(words)
                if word not in ("-c", "-MD", "-o", "-MT", "-MF") and words[index - 1] not in ("-o", "-MT", "-MF")]
        assert command[:len(kept)] == kept, name
        assert command[len(kept):] == ["-g", "-S", "-emit-llvm", "-Xclang", "-disable-llvm-passes", "-MD", "-MF",
                                       str(evidence / "deps" / (name + ".d")), "-MT", name,
                                       "-o", str(evidence / "ir" / (name + ".ll"))], name
        assert "-O3" in command and "-DOVPC_BUILDING" in command and command[0] == words[0]
        assert re.match(r"\[\d+/\d+\] ", ran), ran
    # The compiler the record names is the one those commands ran.
    compiler = record["intermediate_commands"]["ovpc_buf.c"][0]
    assert record["compiler"] == subprocess.run([compiler, "--version"], text=True, capture_output=True).stdout.strip()
    # And the intermediate code is what the recorded command writes: run again, it writes the same.
    again = [str(tmp_path / "again.ll") if word.endswith("/ir/ovpc_buf.c.ll") else
             str(tmp_path / "again.d") if word.endswith("/deps/ovpc_buf.c.d") else word
             for word in record["intermediate_commands"]["ovpc_buf.c"]]
    native = next(checkout.glob("build/temp.*/native"))
    assert subprocess.run(again, cwd=native, text=True, capture_output=True).returncode == 0
    assert (tmp_path / "again.ll").read_bytes() == (evidence / "ir/ovpc_buf.c.ll").read_bytes()
    assert (tmp_path / "again.d").read_text() == (evidence / "deps/ovpc_buf.c.d").read_text()
    # Keeping the evidence does not change what ships: the library is the same, byte for byte.
    assert libraries["plain"] == libraries["evidence"]
