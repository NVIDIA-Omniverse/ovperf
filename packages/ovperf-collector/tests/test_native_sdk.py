# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Relocatable SDK payload and fail-closed import library generation."""
from __future__ import annotations

from pathlib import Path
import importlib.metadata
import json
import os
import runpy
import shutil
import subprocess
import sys
from urllib.parse import urlsplit
from urllib.request import url2pathname

import pytest

import ovperf_collector as ovpc

PACKAGE = Path(__file__).resolve().parents[1]
SDK = runpy.run_path(str(PACKAGE / "tools/native_sdk.py"))
# The parts of the native build inputs, as the source tree lays them out.
PARTS = ("c/src", "c/include", "third_party", "tools/nvml_header.py", "tools/nvml_header.json")


def test_sdk_contains_exact_public_headers_and_relative_runtime():
    for windows, macos in ((False, False), (True, False), (False, True)):
        payload = SDK["sdk_text_files"](PACKAGE, "0.4.6", windows, macos)
        actual = {name.removeprefix("include/"): value for name, value in payload.items()
                  if name.startswith("include/")}
        expected = {name: path.read_bytes() for name, path in SDK["header_sources"](PACKAGE).items()}
        assert actual == expected
        # Vendored code and the NVML header script travel only as build inputs.
        assert not any("third_party" in name or "nvml" in name for name in payload
                       if not name.startswith("source/"))
        for name, data in payload.items():
            assert str(PACKAGE).encode() not in data
        config = payload["lib/cmake/ovperf_collector/ovperf_collectorConfig.cmake"]
        assert b"find_package(Python" not in config
        assert b"add_subdirectory" not in config
        assert b"IMPORTED_IMPLIB" in config if windows else b"IMPORTED_SONAME" in config
        runtime = (b"ovperf_collector.dll" if windows else
                   b"libovperf_collector.0.dylib" if macos else b"libovperf_collector.so.0")
        assert b'"${_ovpc_sdk}/../' + runtime + b'"' in config
        # A consumer on another operating system is refused, not left to fail at link time.
        system = b"Darwin" if macos else b"Linux"
        assert b'NOT CMAKE_SYSTEM_NAME STREQUAL "' + system + b'"' in config
        assert (b'IMPORTED_SONAME "@rpath/libovperf_collector.0.dylib"' in config) == macos
    with pytest.raises(ValueError):
        SDK["sdk_text_files"](PACKAGE, "0.4.6", True, True)


def test_sdk_carries_every_native_build_input_the_same_on_every_platform():
    inputs = {name: path.read_bytes() for name, path in SDK["native_source_files"](PACKAGE).items()}
    for windows, macos in ((False, False), (True, False), (False, True)):
        payload = SDK["sdk_text_files"](PACKAGE, "0.5.0", windows, macos)
        assert {name.removeprefix("source/"): data for name, data in payload.items()
                if name.startswith("source/")} == inputs
    # Every operating system's sources, the private and public headers, NVTX
    # with its license and README, and the NVML header script with its pin.
    expected = {path.relative_to(PACKAGE).as_posix() for folder, suffixes in (
        ("c/src", {".c", ".h"}), ("c/include", {".h"}), ("third_party", {".h"}))
        for path in (PACKAGE / folder).rglob("*") if path.suffix in suffixes}
    expected |= {"third_party/README.md", "third_party/nvtx3/LICENSE.txt",
                 "tools/nvml_header.py", "tools/nvml_header.json"}
    assert set(inputs) == expected
    assert {"c/src/ovpc_proc.c", "c/src/ovpc_proc_windows.c", "c/src/ovpc_proc_macos.c"} <= set(inputs)


@pytest.mark.parametrize("name, carried", [
    ("c/src/ovpc_api.c", True), ("c/src/ovpc_internal.h", True),
    ("c/include/ovperf_collector/ovperf_collector.h", True), ("third_party/nvtx3/nvtxDetail/nvtxImplCore.h", True),
    ("third_party/nvtx3/LICENSE.txt", True), ("third_party/README.md", True), ("tools/nvml_header.py", True),
    ("tools/nvml_header.json", True), ("c/include/NVML.h", False), ("third_party/nvml.h", False),
    ("c/src/ovpc_api.obj", False), ("c/src/libovperf_collector.so.0", False), ("c/tests/buf_bounds.c", False),
    ("cpp/include/ovperf_collector/ovperf_collector.hpp", False), ("third_party/nvtx3/notes.txt", False),
    ("tools/native_sdk.py", False),
])
def test_native_build_inputs_are_selected_as_the_source_distribution_selects_them(name, carried):
    assert SDK["is_native_source"](name) is carried


@pytest.mark.parametrize("part", PARTS)
def test_a_build_missing_a_native_build_input_stops(tmp_path, part):
    package = tmp_path / "collector"
    for name, path in SDK["native_source_files"](PACKAGE).items():
        if name != part and not name.startswith(part + "/"):
            (package / name).parent.mkdir(parents=True, exist_ok=True)
            (package / name).write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="Native build inputs are missing: " + part):
        SDK["native_source_files"](package)


def _source_tree(folder: Path) -> Path:
    for name in ("c/src/ovpc_api.c", "c/include/ovperf_collector/ovperf_collector.h",
                 "third_party/nvtx3/nvToolsExt.h", "tools/nvml_header.py", "tools/nvml_header.json"):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text("build input\n")
    return folder


def _installation(site: Path, project: Path | None, *, name="ovperf_collector-0.5.0.dist-info",
                  url: str | None = None, record: str | None = None) -> None:
    """An installation's metadata in `site`: by default an editable install of `project`."""
    info = site / name
    info.mkdir(parents=True)
    if record is None:
        record = json.dumps({"url": url or project.as_uri(), "dir_info": {"editable": True}})
    (info / "direct_url.json").write_text(record, encoding="utf-8")


@pytest.fixture()
def layout(tmp_path):
    """A project folder with every build input, its package, and an empty search path folder."""
    project = _source_tree(tmp_path / "project")
    package = project / "src" / "ovperf_collector"
    package.mkdir(parents=True)
    site = tmp_path / "site-packages"
    site.mkdir()
    return project.resolve(), package.resolve(), site


def test_editable_install_names_its_project_folder(layout):
    project, package, site = layout
    _installation(site, project)
    assert ovpc._binding._native_source_dir(package, [str(site)]) == project
    # The project folder comes before a copy an in-place build stages beside the package.
    _source_tree(package / "sdk" / "source")
    assert ovpc._binding._native_source_dir(package, [str(site)]) == project


def test_installed_wheel_names_the_copy_it_carries(layout, monkeypatch, tmp_path):
    _, package, site = layout
    monkeypatch.chdir(site)
    assert ovpc._binding._native_source_dir(package, [str(site)]) is None
    copy = _source_tree(package / "sdk" / "source")
    # Search path entries that are no folder, or are gone, are passed over.
    search = [str(site), str(tmp_path / "missing"), "", str(copy / "c/src/ovpc_api.c")]
    assert ovpc._binding._native_source_dir(package, search) == copy
    # An installation from a wheel file names that file, not an editable folder.
    wheel = (tmp_path / "ovperf_collector-0.5.0-py3-none-any.whl").as_uri()
    _installation(site, None, record=json.dumps({"url": wheel, "archive_info": {}}))
    assert ovpc._binding._native_source_dir(package, search) == copy


@pytest.mark.parametrize("part", PARTS)
@pytest.mark.parametrize("where", ["project", "copy"])
def test_a_folder_missing_a_part_is_never_returned(layout, part, where):
    project, package, site = layout
    if where == "project":
        _installation(site, project)
        folder = project
    else:
        folder = _source_tree(package / "sdk" / "source")
    target = folder / part
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink()
    assert ovpc._binding._native_source_dir(package, [str(site)]) is None


@pytest.mark.parametrize("record", [
    "not JSON", "[]", json.dumps({"url": "file:///nowhere"}),
    json.dumps({"url": "file:///nowhere", "dir_info": {}}),
    json.dumps({"url": "file:///nowhere", "dir_info": {"editable": "true"}}),
    json.dumps({"url": 1, "dir_info": {"editable": True}}),
])
def test_records_that_name_no_editable_folder_are_ignored(layout, record):
    _, package, site = layout
    _installation(site, None, record=record)
    assert ovpc._binding._native_source_dir(package, [str(site)]) is None


@pytest.mark.parametrize("url", ["https://example.invalid/project", "file://build-host/project"])
def test_only_a_local_file_url_names_a_project(layout, url):
    _, package, site = layout
    _installation(site, None, url=url)
    assert ovpc._binding._native_source_dir(package, [str(site)]) is None


def test_a_project_counts_only_when_the_running_package_is_in_it(layout, tmp_path):
    project, package, site = layout
    other = _source_tree(tmp_path / "other")
    _installation(site, other)
    assert ovpc._binding._native_source_dir(package, [str(site)]) is None
    # Another distribution, or its legacy metadata, is never read.
    for name in ("ovperf_collector_extra-1.0.dist-info", "ovperf_collector-0.5.0.egg-info"):
        _installation(site, project, name=name)
    assert ovpc._binding._native_source_dir(package, [str(site)]) is None
    later = tmp_path / "later"
    _installation(later, project, name="Ovperf.Collector-0.5.0.dist-info")
    assert ovpc._binding._native_source_dir(package, [str(site), str(later)]) == project


def test_this_environment_names_the_editable_project_or_the_installed_copy():
    package = Path(ovpc.__file__).resolve().parent
    try:
        record = importlib.metadata.distribution("ovperf-collector").read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        record = None
    origin = json.loads(record) if record else {}
    project = None
    if origin.get("dir_info", {}).get("editable"):
        project = Path(url2pathname(urlsplit(origin["url"]).path)).resolve()
    found = ovpc.native_source_dir()
    if project is not None and package.is_relative_to(project):
        # The repository environment: an editable install of this project.
        assert found == project == PACKAGE.resolve()
    elif (package / "sdk/source/tools/nvml_header.py").is_file():
        assert found == package / "sdk" / "source"
    else:
        # The tests of a source tree run without installing it.
        assert found is None


@pytest.mark.parametrize("exports", ["", "  Name: ovpc_version\n  Name: private_export\n",
                                    "  Name: ovpc_version\n  Name: ovpc_version\n",
                                    "  Name: ovpc_initialize\n"])
def test_invalid_export_tables_are_rejected(exports):
    with pytest.raises(ValueError):
        SDK["export_names"](exports)


def test_import_library_is_generated_from_final_runtime_exports(monkeypatch, tmp_path):
    commands = []
    output = tmp_path / "sdk/lib/ovperf_collector.lib"
    runtime = tmp_path / "ovperf_collector.dll"
    runtime.write_bytes(b"final stripped runtime")

    def run(command, **kwargs):
        commands.append(command)
        assert kwargs["check"]
        if command[0] == "llvm-readobj":
            assert command == ["llvm-readobj", "--coff-exports", str(runtime)]
            return subprocess.CompletedProcess(command, 0, stdout="  Name: ovpc_version\n  Name: ovpc_initialize\n")
        assert command[0] == "llvm-dlltool"
        definition = Path(command[command.index("-d") + 1]).read_text()
        assert definition == "LIBRARY ovperf_collector.dll\nEXPORTS\novpc_initialize\novpc_version\n"
        assert command[command.index("-m") + 1] == "i386:x86-64"
        Path(command[command.index("-l") + 1]).write_bytes(b"!<arch>\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run)
    SDK["create_import_library"](runtime, output, tmp_path / "temporary")
    assert len(commands) == 2 and output.is_file()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux exported Threads dependency")
@pytest.mark.parametrize("source_layout", ["package", "snapshot"])
def test_cmake_installed_sdk_can_move_and_link_without_prior_find_threads(tmp_path, source_layout):
    if not shutil.which("cmake") or not shutil.which("c++"):
        pytest.skip("CMake and a C++ compiler are required")
    source = PACKAGE
    license_path = PACKAGE / "LICENSE"
    if not license_path.is_file():
        license_path = PACKAGE.parents[1] / "LICENSE"
    if source_layout == "snapshot":
        root = tmp_path / "snapshot"
        source = root / "packages/ovperf-collector"
        shutil.copytree(PACKAGE, source, ignore=shutil.ignore_patterns("build", "dist", "__pycache__", "*.egg-info"))
        (source / "LICENSE").unlink(missing_ok=True)
        (root / "LICENSE").write_bytes(license_path.read_bytes())
        (root / "public-manifest.json").write_text(json.dumps({"modules": [{"path": "packages/ovperf-collector"}]}))
    build, prefix = tmp_path / "build", tmp_path / "prefix"
    commands = [
        ["cmake", "-S", str(source), "-B", str(build), "-DOVPC_BUILD_EXAMPLES=OFF",
         "-DOVPC_BUILD_BENCH=OFF", "-DBUILD_TESTING=OFF", f"-DCMAKE_INSTALL_PREFIX={prefix}"],
        ["cmake", "--build", str(build), "--parallel", "2"],
        ["cmake", "--install", str(build)],
    ]
    for command in commands:
        result = subprocess.run(command, text=True, capture_output=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
    notices = prefix / "share/licenses/ovperf_collector"
    for name in ("LICENSE", "THIRD-PARTY-NOTICES.txt", "LICENSE-NVTX.txt",
                 "LICENSE-NVML.txt", "LICENSE-MINGW-W64.txt", "LICENSE-LLVM.txt"):
        expected = license_path if name == "LICENSE" else PACKAGE / name
        assert (notices / name).read_bytes() == expected.read_bytes()
    moved = tmp_path / "relocated prefix"
    prefix.rename(moved)
    consumer = tmp_path / "consumer"
    commands = [
        ["cmake", "-S", str(PACKAGE / "tools/native_sdk_consumer"), "-B", str(consumer),
         f"-DCMAKE_PREFIX_PATH={moved}"],
        ["cmake", "--build", str(consumer), "--parallel", "2"],
        ["ctest", "--test-dir", str(consumer), "--output-on-failure", "--no-tests=error"],
    ]
    for command in commands:
        result = subprocess.run(command, text=True, capture_output=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
    _check_disabled_consumer(tmp_path / "disabled", moved)


def _check_disabled_consumer(directory, prefix):
    directory.mkdir()
    (directory / "main.cpp").write_text('''#include <ovperf_collector/regions.hpp>
OVPC_CATEGORY(category, nonexistent_name());
int main() {
    OVPC_FUNCTION(category, nonexistent_modes());
    OVPC_REGION(category, nonexistent_modes(), nonexistent_label());
    return 0;
}
''')
    (directory / "CMakeLists.txt").write_text('''cmake_minimum_required(VERSION 3.22)
project(disabled_consumer LANGUAGES CXX)
find_package(ovperf_collector CONFIG REQUIRED)
add_executable(disabled main.cpp)
target_link_libraries(disabled PRIVATE ovperf_collector::instrumentation_disabled)
''')
    build = directory / "build"
    for command in [
        ["cmake", "-S", str(directory), "-B", str(build),
         f"-DCMAKE_PREFIX_PATH={prefix}", "-DCMAKE_BUILD_TYPE=Debug"],
        ["cmake", "--build", str(build)],
        [str(build / "disabled")],
    ]:
        result = subprocess.run(command, text=True, capture_output=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
    if sys.platform == "darwin":
        dynamic = subprocess.check_output(["otool", "-L", str(build / "disabled")], text=True)
        assert "libovperf_collector" not in dynamic
    elif shutil.which("readelf"):
        dynamic = subprocess.check_output(["readelf", "-d", str(build / "disabled")], text=True)
        assert "libovperf_collector" not in dynamic


@pytest.mark.skipif(not sys.platform.startswith("linux") and sys.platform != "darwin",
                    reason="Linux and macOS wheel SDK consumer")
def test_wheel_sdk_disabled_consumer_has_no_collector_dependency(tmp_path):
    if not shutil.which("cmake") or not shutil.which("c++"):
        pytest.skip("CMake and a C++ compiler are required")
    import ovperf_collector

    macos = sys.platform == "darwin"
    package = tmp_path / "relocated wheel" / "ovperf_collector"
    sdk = package / "sdk"
    for name, payload in SDK["sdk_text_files"](PACKAGE, "0.4.7", False, macos).items():
        target = sdk / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    shutil.copyfile(ovperf_collector.library_path(),
                    package / ("libovperf_collector.0.dylib" if macos else "libovperf_collector.so.0"))
    _check_disabled_consumer(tmp_path / "disabled", sdk)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="ELF disassembly evidence")
def test_disabled_annotation_instructions_equal_uninstrumented_at_o0(tmp_path):
    if not shutil.which("c++") or not shutil.which("objdump"):
        pytest.skip("C++ compiler and objdump are required")
    baseline = tmp_path / "baseline.cpp"
    baseline.write_text("int disabledWork(int value) { return value + 1; }\n")
    instructions = []
    for index, source in enumerate((baseline, PACKAGE / "cpp/tests/instrumentation_disabled.cpp")):
        output = tmp_path / f"case{index}.o"
        subprocess.run([
            "c++", "-std=c++17", "-O0", "-c", str(source), "-o", str(output),
            "-DOVPC_ENABLE_INSTRUMENTATION=0", "-DOVPC_MIXED_TRANSLATION_UNITS",
            f"-I{PACKAGE / 'c/include'}", f"-I{PACKAGE / 'cpp/include'}",
        ], check=True, capture_output=True, timeout=60)
        assembly = subprocess.check_output(["objdump", "-d", str(output)], text=True, timeout=30)
        section = assembly.partition("Disassembly of section .text:\n")
        assert section[1], assembly
        instructions.append(section[2])
    assert instructions[0] == instructions[1]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="single-configuration Makefile generator")
def test_add_subdirectory_keeps_the_parent_build_type(tmp_path):
    """Adding the collector to a project must not switch that project to
    Release, which would also drop its assertions."""
    if not shutil.which("cmake") or not shutil.which("cc") or not shutil.which("c++"):
        pytest.skip("CMake and C/C++ compilers are required")
    if not (PACKAGE / "c/src").is_dir():
        pytest.skip("needs the package source tree")
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "main.c").write_text("int main(void) { return 0; }\n")
    (parent / "CMakeLists.txt").write_text(f'''cmake_minimum_required(VERSION 3.22)
project(parent C CXX)
set(OVPC_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(OVPC_BUILD_BENCH OFF CACHE BOOL "" FORCE)
add_subdirectory("{PACKAGE.as_posix()}" ovperf_collector)
add_executable(app main.c)
target_link_libraries(app PRIVATE ovperf_collector::core)
''')
    build = tmp_path / "build"
    # CMake 3.22+ takes CMAKE_BUILD_TYPE from the environment when it is set
    # there; the parent here must start with none.
    environment = {key: value for key, value in os.environ.items() if key != "CMAKE_BUILD_TYPE"}
    result = subprocess.run(["cmake", "-S", str(parent), "-B", str(build), "-G", "Unix Makefiles",
                             "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"],
                            text=True, capture_output=True, timeout=120, env=environment)
    assert result.returncode == 0, result.stdout + result.stderr
    cache = (build / "CMakeCache.txt").read_text()
    assert "CMAKE_BUILD_TYPE:STRING=\n" in cache
    flags = {Path(entry["file"]).name: entry["command"].split()
             for entry in json.loads((build / "compile_commands.json").read_text())}
    assert "-DNDEBUG" not in flags["main.c"]
    # The collector's own sources keep their optimized default.
    assert "-DNDEBUG" in flags["ovpc_api.c"]
