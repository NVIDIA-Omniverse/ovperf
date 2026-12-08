# Native SDK in the Python wheel

C and C++ consumers can build against the runtime packaged in the wheel. The
wheel includes matching headers, CMake files, and a Windows import library.
Consumers can then compile and link their code without rebuilding the
collector core.

Starting with 0.4.7, all Linux and Windows wheels include the SDK
alongside Python modules, one shared runtime, and license notices.
The 0.4.6 wheels do not include the SDK.

Source builds include the SDK automatically; no environment setting is needed.
On a supported platform a build fails if the native runtime or SDK cannot be
built; elsewhere (an Intel Mac, FreeBSD) it produces a package without a native
library. Source builds for macOS 15.0 or newer on Apple silicon carry the same
SDK, which is also included in the macOS arm64 release wheel from 0.5.0.

The native SDK supports Linux x86-64, Linux aarch64, Windows x64, and macOS
15.0 or newer on Apple silicon (arm64).
The macOS runtime may require a newer OS when built with a higher deployment
target; use the wheel tag and the runtime's minimum OS for deployment.
An application can use the SDK without starting Python or compiling the
collector core. Install the wheel with pip or Pixi, or extract the wheel into
a package directory.

A native wheel has this package layout:

```text
ovperf_collector/
  libovperf_collector.so.0                # Linux runtime
  ovperf_collector.dll                    # Windows runtime
  libovperf_collector.0.dylib             # macOS runtime
  sdk/
    include/ovperf_collector/             # Public C and C++ headers
    lib/ovperf_collector.lib              # Windows COFF import library
    lib/cmake/ovperf_collector/
      ovperf_collectorConfig.cmake
      ovperf_collectorConfigVersion.cmake
    source/                               # Native build inputs (0.5.0 and newer)
      c/src/  c/include/  third_party/
      tools/nvml_header.py  tools/nvml_header.json
```

Only the runtime for the wheel's platform is present. The Windows `.lib`
contains import records. It does not contain another copy of the collector
implementation. The wheel does not include a static collector library.
SDK builds include headers and CMake files on every platform.

`sdk/source` holds the native library's build inputs as the source
distribution ships them, the same in every native wheel: every operating
system's C sources and private headers, the public C headers, the vendored
NVTX headers with their license and README, and the script that downloads the
build-only NVML header with its pin. It holds no `nvml.h`; an installer that
compiles Python files may add a `__pycache__` folder under `tools`.
`ovperf_collector.native_source_dir()` returns this folder, or the project
folder of an editable install, which also holds that project's other files and
build outputs. Either way the build inputs are exactly `c/src`, `c/include`,
`third_party`, `tools/nvml_header.py` and `tools/nvml_header.json`; read only
those. CMake consumers of the SDK do not use them.

## Build a wheel with the SDK

Build the wheel with the SDK included automatically:

```sh
python -m build --outdir sdk-dist packages/ovperf-collector
```

On Windows, use the producer toolchain described below.

## Use the SDK

Pass the absolute `ovperf_collector/sdk` directory to `CMAKE_PREFIX_PATH`.
Alternatively, set `ovperf_collector_DIR` to its `lib/cmake/ovperf_collector`
directory. CMake does not need to find or execute Python.

```cmake
find_package(ovperf_collector CONFIG REQUIRED)

# C consumer
add_library(my_c_library SHARED library.c)
target_link_libraries(my_c_library PRIVATE ovperf_collector::core)

# C++ consumer; this target supplies the C++17 requirement.
add_library(my_cpp_library SHARED library.cpp)
target_link_libraries(my_cpp_library PRIVATE ovperf_collector::ovperf_collector)
```

Keep the runtime and SDK in their relative package locations. The CMake
package derives all imported paths from its own location. You can move the
complete package before configuring a consumer build. Reconfigure an existing
consumer build after moving the package.

Deploy the runtime with the application. On Windows, place the DLL beside
the executable or use the application's DLL search-path policy. On Linux,
use the application's runtime search-path policy. On macOS the library's
install name is `@rpath/libovperf_collector.0.dylib`: CMake adds the runtime's
directory to a consumer's build run path, and a deployed application adds its
own. The same dynamic runtime
can serve Python and native consumers in one process. Avoid loading separate
copies when those consumers must share collector state.

Preserve the wheel's `.dist-info` license files when redistributing the
package. The SDK has no NVTX development-package, CUDA SDK, Carbonite,
MinGW-toolchain, or Python runtime requirement. The runtime retains its
existing platform and optional driver dependencies.

## Windows producer and consumer toolchains

The producer still compiles the collector DLL with the pinned LLVM-MinGW
toolchain. After the DLL is stripped, the producer reads its exported C API
symbols with `llvm-readobj`. It uses `llvm-dlltool` to generate an x64 COFF
import library from those exports. These tools run only while building the
wheel. An MSVC consumer links the supplied import library directly.

With this packaging an MSVC consumer no longer has to derive an import library
with `dumpbin`, a `.def` file and the MSVC librarian. It does not rebuild the
core with MSVC or add a second native runtime.

## Validation

The SDK verifier copies the installed package to a different directory,
configures a consumer project, compiles C and C++ executables, and runs them.
The CMake project checks that its imported runtime belongs to the relocated
package. The consumers exercise timing, collection, recorded scopes, filtered
regions, NVTX calls, and native thread naming. The C++ consumer also checks lazy
labels and function instrumentation. The C consumer exports a report.

Run the verifier from the package directory against the installed wheel. It
needs CMake and a C/C++ compiler; `--msvc` requires an MSVC x64 consumer build
on Windows, and `--package-root` selects another installed `ovperf_collector`
directory:

```sh
python tools/verify_native_sdk.py --work-dir /path/to/work-directory
```

The distribution tests reject stale SDK files and check public header bytes.
They compare SDK headers and CMake files with their source.
They check that default source builds and builds with `OVPC_INCLUDE_SDK=0` in
the environment, a setting the build does not read, both include the SDK, and
that rebuilds remove obsolete SDK files.

The source-build CMake installation remains available. Its package config
resolves `Threads::Threads` on Linux and macOS before loading its exported targets.
Consumers do not need a preceding `find_package(Threads)` call.
It also installs `LICENSE`, `THIRD-PARTY-NOTICES.txt`, and the NVTX, NVML,
MinGW-w64 and LLVM license texts under
`${CMAKE_INSTALL_DATAROOTDIR}/licenses/ovperf_collector` (normally
`share/licenses/ovperf_collector`). Keep this directory with a redistributed
installation prefix. A direct build from the public source snapshot takes
the project license from the snapshot root identified by `public-manifest.json`.

The CMake project takes these options: `OVPC_BUILD_EXAMPLES` and
`OVPC_BUILD_BENCH` (both on by default), `OVPC_SANITIZE` (`address,undefined`
or `thread`, for running the tests under a sanitizer), `OVPC_NVML_INCLUDE_DIR`
(a directory that already holds `nvml.h`, in place of the download),
`OVPC_MACOS_IOREPORT` (macOS, on by default; see [platforms](platforms.md)) and
`OVPC_LINK_MAP` (a file the linker writes its map to on Windows and macOS). A
wheel build on Windows or macOS with `OVPC_LINK_EVIDENCE_DIR=<directory>` in
its environment keeps that map and the library it linked in that directory,
and on macOS a record of the build, so that the wheel's library can be
compared with what the build linked.
