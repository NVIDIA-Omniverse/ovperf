# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Package public headers, a relocatable CMake SDK and the native build inputs
beside the built runtime."""
from __future__ import annotations

import fnmatch
from pathlib import Path
import re
import shutil
import subprocess

# The native build inputs a wheel carries in sdk/source, laid out as in the
# source tree and selected as MANIFEST.in selects them for the source
# distribution: the C sources and private headers, the public C headers, the
# vendored NVTX headers with their license and README, and the script that
# fetches the build-only NVML header with its pin. Neither the NVML header nor
# a build output is ever among them.
SOURCE_FOLDERS = {"c/src": ("*.c", "*.cpp", "*.h"), "c/include": ("*.c", "*.cpp", "*.h"),
                  "third_party": ("*.h", "LICENSE*", "README.md")}
SOURCE_FILES = ("tools/nvml_header.py", "tools/nvml_header.json")
SOURCE_EXCLUDED = ("*.so*", "*.dll", "*.dylib", "*.o", "*.obj", "*.lib", "nvml.h")


def native_sources(package: Path, windows: bool, macos: bool = False) -> list[str]:
    """Select the native build inputs without maintaining a second file list."""
    return sorted(
        path.relative_to(package).as_posix() for path in (package / "c/src").glob("*.c")
        if (windows or not path.name.endswith("_windows.c"))
        and (macos or not path.name.endswith("_macos.c"))
        and (not (windows or macos) or path.name not in {"ovpc_proc.c", "ovpc_cpu_edges.c"})
    )


def header_sources(package: Path) -> dict[str, Path]:
    result = {}
    for directory in (package / "c/include", package / "cpp/include"):
        for source in sorted(directory.rglob("*")):
            if source.is_file() and source.suffix in {".h", ".hpp"}:
                relative = source.relative_to(directory).as_posix()
                if relative in result:
                    raise ValueError(f"Duplicate public SDK header: {relative}")
                result[relative] = source
    if "ovperf_collector/ovperf_collector.h" not in result:
        raise ValueError("Public collector API header is missing")
    return result


def is_native_source(name: str) -> bool:
    """Whether `name`, a path relative to the package, is a native build input
    that a wheel carries."""
    leaf = name.rsplit("/", 1)[-1]
    if any(fnmatch.fnmatchcase(leaf.lower(), pattern) for pattern in SOURCE_EXCLUDED):
        return False
    return name in SOURCE_FILES or any(
        name.startswith(folder + "/") and any(fnmatch.fnmatchcase(leaf, pattern) for pattern in patterns)
        for folder, patterns in SOURCE_FOLDERS.items())


def native_source_files(package: Path) -> dict[str, Path]:
    """The native build inputs a wheel carries, by their path in the package.
    A wheel never carries part of them: a missing part stops the build."""
    found = {name: package / name for name in SOURCE_FILES if (package / name).is_file()}
    for folder in SOURCE_FOLDERS:
        for path in (package / folder).rglob("*"):
            name = path.relative_to(package).as_posix()
            if path.is_file() and is_native_source(name):
                found[name] = path
    missing = [part for part in (*SOURCE_FOLDERS, *SOURCE_FILES)
               if not any(name == part or name.startswith(part + "/") for name in found)]
    if missing:
        raise ValueError("Native build inputs are missing: " + ", ".join(missing))
    return dict(sorted(found.items()))


def sdk_text_files(package: Path, version: str, windows: bool, macos: bool = False) -> dict[str, bytes]:
    """Return matching headers, CMake files and native build inputs for a native wheel."""
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("SDK version must contain three numeric components")
    if windows and macos:
        raise ValueError("An SDK is built for one operating system")
    major, minor, _ = version.split(".")
    if windows:
        runtime, platform = "ovperf_collector.dll", "Windows x64"
        library = 'IMPORTED_IMPLIB "${_ovpc_sdk}/lib/ovperf_collector.lib"'
    elif macos:
        runtime, platform = "libovperf_collector.0.dylib", "macOS 15.0 or newer on Apple silicon"
        # The library's install name. With it CMake adds the runtime's
        # directory to a consumer's build rpath, as it does for a Linux soname.
        library = f'IMPORTED_SONAME "@rpath/{runtime}"'
    else:
        runtime, platform = "libovperf_collector.so.0", "Linux"
        library = f'IMPORTED_SONAME "{runtime}"'
    config = (package / "cmake/wheel-sdk-config.cmake.in").read_text(encoding="utf-8")
    replacements = {
        "SDK_WINDOWS": "TRUE" if windows else "FALSE",
        "SDK_SYSTEM": "Darwin" if macos else "Linux",
        # The macOS runtime is arm64 only; without this a consumer built for
        # another architecture fails at link time with undefined symbols.
        "SDK_ARCHITECTURE_CHECK": ('if(CMAKE_OSX_ARCHITECTURES AND NOT CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")\n'
                                   '    message(FATAL_ERROR "This ovperf_collector SDK is built for arm64, not '
                                   '${CMAKE_OSX_ARCHITECTURES}")\nendif()\n') if macos else "",
        "SDK_PLATFORM": platform,
        "SDK_RUNTIME": runtime,
        "SDK_REQUIRED_IMPLIB": '"${_ovpc_sdk}/lib/ovperf_collector.lib"' if windows else "",
        "SDK_LIBRARY_PROPERTIES": library,
    }
    for key, value in replacements.items():
        config = config.replace(f"@{key}@", value)
    # Match the source SDK's SameMinorVersion compatibility policy. Keep this
    # text relocatable and independent of the build machine's Python/CMake path.
    version_config = f'''# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set(PACKAGE_VERSION "{version}")
set(PACKAGE_VERSION_COMPATIBLE FALSE)
set(PACKAGE_VERSION_EXACT FALSE)
if(PACKAGE_FIND_VERSION VERSION_LESS_EQUAL PACKAGE_VERSION
   AND PACKAGE_FIND_VERSION_MAJOR EQUAL {major}
   AND PACKAGE_FIND_VERSION_MINOR EQUAL {minor})
    set(PACKAGE_VERSION_COMPATIBLE TRUE)
endif()
if(PACKAGE_FIND_VERSION VERSION_EQUAL PACKAGE_VERSION)
    set(PACKAGE_VERSION_EXACT TRUE)
endif()
if(DEFINED CMAKE_SIZEOF_VOID_P AND NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(PACKAGE_VERSION_UNSUITABLE TRUE)
endif()
'''
    files = {f"include/{name}": path.read_bytes() for name, path in header_sources(package).items()}
    files["lib/cmake/ovperf_collector/ovperf_collectorConfig.cmake"] = config.encode()
    files["lib/cmake/ovperf_collector/ovperf_collectorConfigVersion.cmake"] = version_config.encode()
    # The same on every platform: each wheel carries every operating system's sources.
    files.update({f"source/{name}": path.read_bytes() for name, path in native_source_files(package).items()})
    return files


def export_names(output: str) -> list[str]:
    """Require named C exports from llvm-readobj --coff-exports output."""
    names = re.findall(r"^\s+Name: (\S+)\s*$", output, flags=re.MULTILINE)
    if not names or any(not re.fullmatch(r"ovpc_[A-Za-z0-9_]+", name) for name in names):
        raise ValueError("DLL exports must be named ovpc_ C API symbols")
    if len(set(names)) != len(names) or "ovpc_version" not in names:
        raise ValueError("DLL export table is duplicated or missing the collector API")
    return sorted(names)


def create_import_library(runtime: Path, output: Path, temporary: Path) -> None:
    """Build an MSVC-compatible COFF import archive, not a second native core."""
    exports = subprocess.run(["llvm-readobj", "--coff-exports", str(runtime)],
                             text=True, capture_output=True, check=True).stdout
    names = export_names(exports)
    temporary.mkdir(parents=True, exist_ok=True)
    definition = temporary / "ovperf_collector.def"
    definition.write_text("LIBRARY ovperf_collector.dll\nEXPORTS\n" + "\n".join(names) + "\n", encoding="ascii")
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["llvm-dlltool", "-m", "i386:x86-64", "-d", str(definition),
                    "-l", str(output)], check=True)
    if not output.is_file() or output.stat().st_size == 0:
        raise ValueError("Windows import-library generation produced no output")


def stage_sdk(package: Path, output_package: Path, version: str, windows: bool, temporary: Path,
              macos: bool = False) -> None:
    sdk = output_package / "sdk"
    if sdk.exists():
        shutil.rmtree(sdk)
    for name, data in sdk_text_files(package, version, windows, macos).items():
        destination = sdk / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    if windows:
        create_import_library(output_package / "ovperf_collector.dll", sdk / "lib/ovperf_collector.lib", temporary)
