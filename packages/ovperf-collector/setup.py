# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the C core into the Python package.

The wheel carries a real shared library, not a Python extension module: the
same `libovperf_collector.so.0` (`libovperf_collector.0.dylib` on macOS,
`ovperf_collector.dll` on Windows) a C++ consumer links against. That is what
lets a process load one copy and have both languages share a sampler.

The metadata lives in pyproject.toml. This file holds what declarative
metadata cannot express: building a plain shared library under an exact name,
the wheel's platform tag, the license of a build from the source snapshot and
an optional record of a macOS build.
"""

from __future__ import annotations

import glob
import json
import os
import platform
import re
import runpy
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import Distribution, Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py

try:  # setuptools >= 70 vendors it; older setuptools needs the wheel package
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:  # pragma: no cover - depends on the build environment
    from wheel.bdist_wheel import bdist_wheel

# Anchored to this file, not to the working directory. pip builds from a copy
# in a temporary tree and does not promise to chdir there first, so a relative
# glob silently finds nothing and the wheel ships a library with no code in it.
HERE = os.path.dirname(os.path.abspath(__file__))
# The public source snapshot keeps the project license once, at its root, beside
# the manifest that names this package. The package metadata names LICENSE in
# this directory, so a build from that snapshot takes it from there.
SNAPSHOT_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(HERE)))
SNAPSHOT_MANIFEST = "public-manifest.json"
WINDOWS = sys.platform == "win32"
# Apple silicon only. An Intel Mac, and an x86_64 Python under Rosetta, are
# unsupported platforms like any other: the package installs without a library.
MACOS = sys.platform == "darwin" and platform.machine() == "arm64"
NATIVE_SUPPORTED = sys.platform.startswith("linux") or WINDOWS or MACOS
# Windows and macOS build through the SDK's CMake project; Linux uses setuptools.
CMAKE_BUILD = WINDOWS or MACOS
MACOS_MINIMUM = (15, 0)

# Globbed, not listed. A hand-kept copy of the CMake source list drifts the
# moment a file is added, and the failure it produces is an undefined symbol
# at import time, far from the omission.
SOURCES = runpy.run_path(os.path.join(HERE, "tools", "native_sdk.py"))["native_sources"](
    Path(HERE), WINDOWS, MACOS)
if not SOURCES:
    raise SystemExit(f"no sources under {HERE}/c/src")

if WINDOWS:
    SONAME = "ovperf_collector.dll"
elif MACOS:
    SONAME = "libovperf_collector.0.dylib"
else:
    SONAME = "libovperf_collector.so.0"


def _snapshot_license() -> str | None:
    """The license at the root of the source snapshot this package is in, if it is in one."""
    def here(module: object) -> bool:
        # A module whose directory is not there is another one.
        try:
            return os.path.samefile(os.path.join(SNAPSHOT_ROOT, module["path"]), HERE)
        except (OSError, ValueError, KeyError, TypeError):
            return False

    try:
        with open(os.path.join(SNAPSHOT_ROOT, SNAPSHOT_MANIFEST), encoding="utf-8") as stream:
            named = any(here(module) for module in json.load(stream)["modules"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    path = os.path.join(SNAPSHOT_ROOT, "LICENSE")
    return path if named and os.path.isfile(path) else None


def take_license() -> None:
    """Make this directory hold the project license before anything is built.

    In the source snapshot it is copied from the root, again whenever the
    root's has changed. Anywhere else it is part of the tree, and a build
    without it stops: what it made would carry no license.
    """
    here = os.path.join(HERE, "LICENSE")
    root = _snapshot_license()
    if root is None:
        if not os.path.isfile(here):
            raise SystemExit(
                f"{here} is missing: build from the whole source tree or from a source distribution")
        return
    try:
        with open(root, "rb") as stream:
            text = stream.read()
        if os.path.isfile(here):
            with open(here, "rb") as stream:
                if stream.read() == text:
                    return
        # A copy that was cut short differs from the root's and is written
        # again by the next build.
        with open(here, "wb") as stream:
            stream.write(text)
    except OSError as error:
        raise SystemExit(f"cannot copy {root} to {here}: {error}") from error


class LicensedDistribution(Distribution):
    """Takes the license before setuptools collects the metadata's license files."""

    def parse_config_files(self, *args, **kwargs):
        # A query such as --version names no command, makes nothing and
        # leaves the tree as it is.
        if any(not argument.startswith("-") for argument in self.script_args or ()):
            take_license()
        super().parse_config_files(*args, **kwargs)


def _wheel_macos_version(text: str) -> tuple[int, int] | None:
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+){0,2}", text):
        return None
    try:
        parts = [int(part) for part in text.split(".")[:2]]
    except ValueError:
        return None
    if not parts:
        return None
    major, minor = parts[0], parts[1] if len(parts) > 1 else 0
    # macOS 11 and newer wheel tags carry only the major version.
    return (major, 0) if major > 10 else (major, minor)


def macos_deployment_target() -> str:
    """Match the library and wheel targets, with a macOS 15.0 support floor.

    Python or an explicit deployment target can raise the floor. Wheel tags
    use major versions, so both the library and tag use that granularity.
    """
    requested = os.environ.get("MACOSX_DEPLOYMENT_TARGET")
    if requested:
        parsed = _wheel_macos_version(requested)
        if parsed is None or parsed < MACOS_MINIMUM:
            raise SystemExit("MACOSX_DEPLOYMENT_TARGET must be a macOS version of 15.0 or newer")
    candidates = [
        _wheel_macos_version(str(value))
        for value in (sysconfig.get_config_var("MACOSX_DEPLOYMENT_TARGET"),
                      os.environ.get("MACOSX_DEPLOYMENT_TARGET"))
        if value
    ]
    major, minor = max([MACOS_MINIMUM, *(version for version in candidates if version)])
    return f"{major}.{minor}"


def macos_ioreport() -> bool:
    """Whether the macOS library reads Apple silicon clocks and GPU residency
    from the system's IOReport library (OVPC_MACOS_IOREPORT, default on). A
    value that is neither on nor off stops the build: a build that must not
    load the library cannot be decided by a misspelling."""
    value = os.environ.get("OVPC_MACOS_IOREPORT", "").strip().lower()
    if value in {"", "1", "on", "true", "yes", "y"}:
        return True
    if value in {"0", "off", "false", "no", "n"}:
        return False
    raise SystemExit(f"OVPC_MACOS_IOREPORT must be ON or OFF, not {value!r}")


def macos_build_record(compiler: str, commands: dict) -> dict:
    """What built the macOS library, for the wheel's link evidence: the source
    directory its intermediate code names, the compiler, the build tools and
    the command that wrote each source's intermediate code."""
    from importlib import metadata

    def distribution(name: str) -> str:
        # Empty for a tool that is not an installed distribution of this
        # environment, such as a CMake found elsewhere on PATH.
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return ""

    def reports(*command: str) -> str:
        try:
            return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError) as error:
            # A compiler named as two programs, a cache and the compiler, is
            # asked here as the first of them, which does not answer.
            raise SystemExit(f"link evidence: {' '.join(command)} did not answer ({error}); "
                             "the build's tools must each be one program")

    def places(path: str) -> list:
        # As the tools name the directory and as the file system resolves it:
        # the compiler names the files it read in one of the two forms.
        return sorted({path, os.path.realpath(path)})

    return {
        "source_root": HERE,
        "python": platform.python_version(),
        **{name: distribution(name) for name in ("setuptools", "wheel", "cmake", "ninja")},
        # What the programs the build ran say they are.
        "cmake_reports": reports("cmake", "--version").splitlines()[0].removeprefix("cmake version ").strip(),
        "ninja_reports": reports("ninja", "--version").splitlines()[0],
        "compiler": reports(compiler, "--version"),
        "sdk": reports("xcrun", "--show-sdk-version"),
        "sdk_paths": places(reports("xcrun", "--show-sdk-path")),
        "compiler_headers": places(os.path.join(reports(compiler, "-print-resource-dir"), "include")),
        "intermediate_commands": commands,
    }


# What turns a compile command of the build into the one that writes the
# source's intermediate code: the compiler's output before any optimization,
# with debug information, and the list of every file the compiler read.
MACOS_INTERMEDIATE_FLAGS = ("-g", "-S", "-emit-llvm", "-Xclang", "-disable-llvm-passes")


def macos_intermediate_code(native: Path, evidence: Path) -> tuple[str, dict]:
    """Compile each source of the library once more to the compiler's
    intermediate code, before any optimization, with the commands the build
    just ran and debug information added. It lists every function the library
    can contain, with the file that defines it: a function a header defines
    inline shows there even where the optimizer leaves no trace of it in the
    object. Beside it goes the list of the files the compiler read. Returns
    the compiler the build used and the command run for each source."""
    import json
    import shlex

    for name in ("ir", "deps"):
        shutil.rmtree(evidence / name, ignore_errors=True)
        (evidence / name).mkdir(parents=True)
    compiler, commands = "", {}
    for entry in json.loads((native / "compile_commands.json").read_text()):
        output = entry.get("output", "")
        if "CMakeFiles/ovpc_core.dir/" not in output:
            continue
        words, command, skip = shlex.split(entry["command"]), [], 0
        for word in words:
            if skip:
                skip -= 1
            elif word in ("-o", "-MT", "-MF"):
                skip = 1
            elif word not in ("-c", "-MD"):
                command.append(word)
        compiler, name = command[0], Path(entry["file"]).name
        command += [*MACOS_INTERMEDIATE_FLAGS, "-MD", "-MF", str(evidence / "deps" / (name + ".d")), "-MT", name,
                    "-o", str(evidence / "ir" / (name + ".ll"))]
        subprocess.run(command, cwd=entry["directory"], check=True)
        commands[name] = command
    return compiler, commands


class BuildPythonPackage(build_py):
    """Never retain native package data from a previous distribution build."""

    def run(self):
        super().run()
        sdk = Path(self.build_lib) / "ovperf_collector/sdk"
        if sdk.exists():
            shutil.rmtree(sdk)
        # exclude-package-data prevents new copies but cannot remove aliases
        # left in build/lib by an older setup.py. They can win the loader search.
        for pattern in ("*.so*", "*.dll", "*.dylib"):
            for output in glob.glob(os.path.join(self.build_lib, "ovperf_collector", pattern)):
                if os.path.isfile(output) or os.path.islink(output):
                    os.unlink(output)


class BuildSharedLibrary(build_ext):
    """Emit libovperf_collector.so.0 instead of a CPython extension module."""

    def run(self):
        # Native wheels always carry a matching runtime and its SDK. A missing
        # toolchain must fail the build rather than produce an incomplete wheel.
        # Source/header edits and copied build trees must never reuse an older
        # library just because its timestamp is newer than the source archive.
        self.force = True
        super().run()
        # Editable/in-place builds copy the runtime into src only after
        # build_extension returns. Stage the SDK beside that final location.
        sdk_builder = runpy.run_path(os.path.join(HERE, "tools", "native_sdk.py"))
        for ext in self.extensions:
            output = Path(self.get_ext_fullpath(ext.name)).resolve().parent
            sdk_builder["stage_sdk"](Path(HERE), output, self.distribution.get_version(),
                                     WINDOWS, Path(self.build_temp).resolve(), MACOS)

    def build_extension(self, ext):
        if MACOS:
            release = platform.mac_ver()[0]
            if release and (_wheel_macos_version(release) or (0, 0)) < MACOS_MINIMUM:
                raise SystemExit("ovperf-collector native source builds require macOS 15.0 or newer")
        # If a build fails, do not retain an older successful build's library.
        output = self.get_ext_fullpath(ext.name)
        if os.path.isfile(output):
            os.unlink(output)
        if CMAKE_BUILD:
            # Reuse the SDK build and its OS source/link rules: on macOS that is
            # a real MH_DYLIB with an @rpath install name, not the Mach-O bundle
            # setuptools links for extension modules. CMake and Ninja are
            # Windows/macOS build dependencies, never runtime dependencies.
            native = Path(self.build_temp).resolve() / "native"
            if MACOS:
                # Configure fresh: a cache left by an earlier isolated build
                # names that build's own CMake and Ninja, which no longer
                # exist, and the build is --clean-first anyway.
                shutil.rmtree(native, ignore_errors=True)
            evidence = os.environ.get("OVPC_LINK_EVIDENCE_DIR")
            evidence_dir = Path(evidence).resolve() if evidence else None
            evidence_args = []
            if evidence_dir:
                evidence_dir.mkdir(parents=True, exist_ok=True)
                evidence_args = [f"-DOVPC_LINK_MAP={evidence_dir / 'ovperf_collector.map'}"]
            configure = [
                "cmake", "-S", HERE, "-B", str(native), "-G", "Ninja",
                "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF",
                "-DOVPC_BUILD_EXAMPLES=OFF", "-DOVPC_BUILD_BENCH=OFF",
                *evidence_args,
            ]
            if MACOS:
                # One architecture, the one get_tag() names.
                configure.append(f"-DCMAKE_OSX_ARCHITECTURES={platform.machine()}")
                # No debug map: with CFLAGS=-g it would record the absolute
                # source and object paths of this build.
                configure.append("-DCMAKE_SHARED_LINKER_FLAGS_RELEASE=-Wl,-S")
                if macos_deployment_target():
                    configure.append(f"-DCMAKE_OSX_DEPLOYMENT_TARGET={macos_deployment_target()}")
                if not macos_ioreport():
                    # A library that neither loads nor names the private
                    # IOReport library; see docs/platforms.md.
                    configure.append("-DOVPC_MACOS_IOREPORT=OFF")
                if evidence_dir:
                    # The compile commands, to repeat them for the evidence.
                    configure.append("-DCMAKE_EXPORT_COMPILE_COMMANDS=ON")
            subprocess.run(configure, check=True)
            build = ["cmake", "--build", str(native), "--config", "Release",
                     "--target", "ovpc_core", "--clean-first"]
            if MACOS and evidence_dir:
                # The trace then holds the compile and link commands themselves.
                build.append("--verbose")
            if evidence_dir:
                # Keep Ninja's default status prefix, so each command in the
                # trace can be found by it.
                status = {**os.environ, "NINJA_STATUS": "[%f/%t] "} if MACOS else None
                with (evidence_dir / "link-trace.txt").open("w", encoding="utf-8") as trace:
                    subprocess.run(build, stdout=trace, stderr=subprocess.STDOUT, check=True, env=status)
            else:
                subprocess.run(build, check=True)
            os.makedirs(os.path.dirname(output), exist_ok=True)
            shutil.copy2(native / SONAME, output)
            if MACOS and evidence_dir:
                # The library this link produced, beside its map, so the
                # wheel's copy can be compared with it byte for byte. With
                # it, every function its sources define and what built it.
                shutil.copy2(native / SONAME, evidence_dir / SONAME)
                compiler, commands = macos_intermediate_code(native, evidence_dir)
                import hashlib
                import json
                record = macos_build_record(compiler, commands)
                # Each file of the evidence by its digest, as this build wrote
                # it, so a later change to any of them can be detected.
                written = [evidence_dir / SONAME, evidence_dir / "ovperf_collector.map", evidence_dir / "link-trace.txt",
                           *(evidence_dir / "ir").iterdir(), *(evidence_dir / "deps").iterdir()]
                record["evidence"] = {path.relative_to(evidence_dir).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                                      for path in sorted(written)}
                (evidence_dir / "build.json").write_text(json.dumps(record, indent=2) + "\n")
            if WINDOWS:
                # Toolchain runtime objects carry their build paths in DWARF.
                # Keep them in the evidence directory only, never in the
                # wheel. A macOS dylib links no static runtime and is linked
                # without a debug map (above).
                if evidence_dir:
                    shutil.copy2(native / SONAME, evidence_dir / "ovperf_collector-unstripped.dll")
                subprocess.run(["llvm-strip", "--strip-debug", output], check=True)
                if evidence_dir:
                    # This is the exact DLL copied into the wheel, not a second
                    # diagnostic build. Evidence never enters the package tree.
                    shutil.copy2(output, evidence_dir / SONAME)
                    shutil.copy2(native / "build.ninja", evidence_dir / "build.ninja")
        else:
            resolver = runpy.run_path(os.path.join(HERE, "tools", "nvml_header.py"))
            ext.include_dirs.append(str(resolver["include_dir"](Path(self.build_temp).resolve())))
            super().build_extension(ext)

    def get_export_symbols(self, ext):
        # No PyInit_: this is a C library, loaded with ctypes, never imported.
        return []

    def get_ext_filename(self, ext_name):
        parts = ext_name.split(".")
        parts[-1] = SONAME
        return os.path.join(*parts)


class PlatformWheel(bdist_wheel):
    """Tag the wheel py3-none-<platform>, not cp3XX.

    The library is loaded with ctypes, never imported, so it links against no
    CPython ABI. Left to the default, a wheel built on 3.13 refuses to install
    on 3.11 with "not a supported wheel on this platform", which is false: the
    same .so serves every Python this package supports.
    """

    def finalize_options(self):
        super().finalize_options()
        # Every wheel carries one OS's native library and must not be reused on
        # another, so keep OS wheel tags even though no CPython ABI is linked.
        self.root_is_pure = False

    def get_tag(self):
        _python, _abi, plat = super().get_tag()
        if MACOS:
            plat = "macosx_" + macos_deployment_target().replace(".", "_") + "_arm64"
        if plat.endswith("_universal2"):
            # A universal2 interpreter reports universal2 as either
            # architecture, but the wheel is this machine's only: an arm64
            # build carries the arm64 library, and an x86_64 build carries
            # none, which an arm64 interpreter must not be offered.
            plat = plat[: -len("universal2")] + platform.machine()
        return "py3", "none", plat


setup(
    # Repeated from pyproject.toml on purpose. setuptools older than 61 ignores
    # [project] entirely, and a build that lands on one of those -- pip's
    # --no-build-isolation against a distribution's own setuptools, say --
    # produces a wheel named UNKNOWN-0.0.0 with the Python package missing.
    # Naming it here means the worst case is an out-of-date wheel, not a
    # nameless one.
    name="ovperf-collector",
    version="0.5.0",
    packages=["ovperf_collector"],
    package_dir={"": "src"},
    distclass=LicensedDistribution,
    cmdclass={"build_py": BuildPythonPackage, "build_ext": BuildSharedLibrary, "bdist_wheel": PlatformWheel},
    ext_modules=[
        Extension(
            name="ovperf_collector.libovperf_collector",
            sources=SOURCES,
            include_dirs=[
                os.path.join(HERE, "c", "include"),
                os.path.join(HERE, "c", "src"),
                os.path.join(HERE, "third_party"),
            ],
            define_macros=[("OVPC_BUILDING", "1"), ("_GNU_SOURCE", "1")],
            # dl for NVML and for the NVTX injection loader, m for percentiles.
            libraries=[] if CMAKE_BUILD else ["dl", "pthread", "m"],
            extra_compile_args=["-std=c11", "-O2", "-fvisibility=hidden", "-Wall", "-Wextra"],
            extra_link_args=[] if CMAKE_BUILD else [f"-Wl,-soname,{SONAME}", "-Wl,--strip-debug"],
        )
    ] if NATIVE_SUPPORTED else [],
)
