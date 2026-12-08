# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ovperf_collector: one C core, a C++ header over it, and a Python package that loads
# the same shared object. Nothing here needs the CUDA toolkit -- NVTX3 is
# vendored and NVML is opened with dlopen() at runtime.
cmake_minimum_required(VERSION 3.22)
# Resolve the toolchain's target system before applying macOS policy, while
# leaving compiler initialization until after the deployment target is set.
project(ovperf_collector VERSION 0.5.0 LANGUAGES NONE)
if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    if(NOT DEFINED CMAKE_OSX_DEPLOYMENT_TARGET OR CMAKE_OSX_DEPLOYMENT_TARGET STREQUAL "")
        if(DEFINED ENV{MACOSX_DEPLOYMENT_TARGET} AND NOT "$ENV{MACOSX_DEPLOYMENT_TARGET}" STREQUAL "")
            set(CMAKE_OSX_DEPLOYMENT_TARGET "$ENV{MACOSX_DEPLOYMENT_TARGET}")
        else()
            set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0")
        endif()
        # A subdirectory's default is local: do not change the parent's cache
        # or the deployment target of its other libraries and applications.
        if(PROJECT_IS_TOP_LEVEL)
            set(CMAKE_OSX_DEPLOYMENT_TARGET "${CMAKE_OSX_DEPLOYMENT_TARGET}" CACHE STRING "Minimum macOS version" FORCE)
        endif()
    endif()
    if(NOT CMAKE_OSX_DEPLOYMENT_TARGET MATCHES "^[0-9]+(\\.[0-9]+)*$" OR
       CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS "15.0")
        message(FATAL_ERROR "ovperf-collector requires CMAKE_OSX_DEPLOYMENT_TARGET >= 15.0")
    endif()
endif()
enable_language(C CXX)
if(APPLE)
    if((CMAKE_OSX_ARCHITECTURES AND NOT CMAKE_OSX_ARCHITECTURES STREQUAL "arm64") OR
       (NOT CMAKE_OSX_ARCHITECTURES AND NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64"))
        message(FATAL_ERROR "ovperf-collector native macOS builds require Apple silicon (arm64)")
    endif()
endif()

include(GNUInstallDirs)
include(CTest)
include(cmake/nvml.cmake)
if(APPLE)
    # The macOS backend uses Darwin extensions (CLOCK_UPTIME_RAW, the relative
    # condition wait) from the SDK's own headers, which hide them from a file
    # that asks for strict POSIX unless this is defined.
    add_compile_definitions(_DARWIN_C_SOURCE)
endif()
if(NOT WIN32)
    find_package(Threads REQUIRED)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
    else()
        # Added with add_subdirectory: optimize this directory's targets only.
        # A cache entry would switch the parent project to Release too, and
        # disable its assertions, just for adding this dependency.
        set(CMAKE_BUILD_TYPE Release)
    endif()
endif()

# -DOVPC_SANITIZE=address,undefined or -DOVPC_SANITIZE=thread. Set on the whole
# tree, tests included, because a race in the library is reported in the test
# that drives it. Build both; a concurrency bug that only shows at -O2
# (see c/tests/summary_race_repro.c) is what these exist to catch earlier.
set(OVPC_SANITIZE "" CACHE STRING "Comma-separated sanitizers to build with (address,undefined | thread)")
if(OVPC_SANITIZE)
    add_compile_options(-fsanitize=${OVPC_SANITIZE} -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=${OVPC_SANITIZE})
endif()

set(OVPC_SOURCES
    c/src/ovpc_api.c
    c/src/ovpc_benchmark_settings.c
    c/src/ovpc_buf.c
    c/src/ovpc_categories.c
    c/src/ovpc_core.c
    c/src/ovpc_metrics.c
    c/src/ovpc_gpu.c
    c/src/ovpc_hwinfo.c
    c/src/ovpc_regions.c
    c/src/ovpc_nvtx.c
    c/src/ovpc_series.c
    c/src/ovpc_timing.c
    c/src/ovpc_thread.c)

if(WIN32)
    list(APPEND OVPC_SOURCES c/src/ovpc_platform_windows.c c/src/ovpc_proc_windows.c
         c/src/ovpc_cpu_edges_windows.c c/src/ovpc_hwinfo_windows.c)
elseif(APPLE)
    list(APPEND OVPC_SOURCES c/src/ovpc_proc_macos.c c/src/ovpc_cpu_edges_macos.c
         c/src/ovpc_hwinfo_macos.c c/src/ovpc_gpu_macos.c c/src/ovpc_ioreport_macos.c)
else()
    list(APPEND OVPC_SOURCES c/src/ovpc_proc.c c/src/ovpc_cpu_edges.c)
endif()

# OFF builds a library that neither loads nor names the private IOReport
# library; CPU frequency and the Apple GPU's utilization and clock are then
# unavailable, and every other series is unchanged.
if(APPLE)
    option(OVPC_MACOS_IOREPORT "Read Apple silicon clocks and GPU residency from the system's IOReport library" ON)
endif()

# ------------------------------------------------------------------- core
add_library(ovpc_core SHARED ${OVPC_SOURCES})
set(OVPC_LINK_MAP "" CACHE FILEPATH "Linker map file to write for the Windows and macOS wheels")
if(OVPC_LINK_MAP)
    if(WIN32 AND MINGW)
        target_link_options(ovpc_core PRIVATE "-Wl,-Map,${OVPC_LINK_MAP}" "-Wl,--verbose")
    elseif(APPLE)
        target_link_options(ovpc_core PRIVATE "-Wl,-map,${OVPC_LINK_MAP}")
    else()
        message(FATAL_ERROR "OVPC_LINK_MAP requires the supported Windows MinGW or macOS toolchain")
    endif()
endif()
add_library(ovperf_collector::core ALIAS ovpc_core)
set_target_properties(ovpc_core PROPERTIES
    OUTPUT_NAME ovperf_collector
    VERSION ${PROJECT_VERSION}
    SOVERSION 0)

add_library(ovpc_core_static STATIC ${OVPC_SOURCES})
set_target_properties(ovpc_core_static PROPERTIES OUTPUT_NAME ovperf_collector)
if(WIN32)
    target_compile_definitions(ovpc_core_static PUBLIC OVPC_STATIC)
    set_target_properties(ovpc_core PROPERTIES PREFIX "")
    set_target_properties(ovpc_core_static PROPERTIES OUTPUT_NAME ovperf_collector_static)
endif()

foreach(target ovpc_core ovpc_core_static)
    target_include_directories(${target}
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/c/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        PRIVATE
            ${OVPC_NVML_INCLUDE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/c/src
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_definitions(${target} PRIVATE OVPC_BUILDING)
    # No -Wpedantic: ISO C has no legal spelling for dlsym()'s object-to-
    # function-pointer conversion, which POSIX requires and which both the NVML
    # loader and the vendored NVTX headers depend on.
    #
    # Compiler diagnostics apply to every native backend.
    target_compile_options(${target} PRIVATE
        $<$<C_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Werror>
        $<$<C_COMPILER_ID:MSVC>:/W4 /WX>)
    # dl for NVML and for NVTX's injection loader, m for the percentile maths.
    if(WIN32)
        target_compile_definitions(${target} PRIVATE _WIN32_WINNT=0x0A00)
        target_link_libraries(${target} PRIVATE psapi powrprof advapi32)
    elseif(APPLE)
        # IOKit and CoreFoundation for the Apple GPU statistics.
        target_link_libraries(${target} PUBLIC ${CMAKE_DL_LIBS} Threads::Threads m
                              "-framework IOKit" "-framework CoreFoundation")
        if(NOT OVPC_MACOS_IOREPORT)
            target_compile_definitions(${target} PRIVATE OVPC_MACOS_NO_IOREPORT)
        endif()
    else()
        target_link_libraries(${target} PUBLIC ${CMAKE_DL_LIBS} Threads::Threads m)
    endif()
endforeach()

# --------------------------------------------------------------------- c++
# Header only: the C++ surface is a wrapper, so there is nothing to compile
# beyond what a consumer already compiles.
add_library(ovperf_collector INTERFACE)
add_library(ovperf_collector::ovperf_collector ALIAS ovperf_collector)
target_include_directories(ovperf_collector INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(ovperf_collector INTERFACE cxx_std_17)
target_link_libraries(ovperf_collector INTERFACE ovperf_collector::core)

# A consumer can select this target for macro-only instrumentation without
# acquiring a native runtime dependency. Explicit APIs still require the core.
add_library(instrumentation_disabled INTERFACE)
add_library(ovperf_collector::instrumentation_disabled ALIAS instrumentation_disabled)
target_include_directories(instrumentation_disabled INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/c/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_definitions(instrumentation_disabled INTERFACE OVPC_ENABLE_INSTRUMENTATION=0)
target_compile_features(instrumentation_disabled INTERFACE cxx_std_17)

# ----------------------------------------------------------------- install
# The public snapshot keeps the project license at its manifest-bound root;
# package archives keep it beside this file. Install the complete notices in
# either layout so a relocated native SDK can be redistributed with them.
set(ovpc_project_license "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
get_filename_component(ovpc_snapshot_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." REALPATH)
if(EXISTS "${ovpc_snapshot_root}/public-manifest.json")
    file(READ "${ovpc_snapshot_root}/public-manifest.json" ovpc_snapshot_manifest)
    string(JSON ovpc_module_count ERROR_VARIABLE ovpc_manifest_error
           LENGTH "${ovpc_snapshot_manifest}" modules)
    if(NOT ovpc_manifest_error AND ovpc_module_count GREATER 0)
        math(EXPR ovpc_module_last "${ovpc_module_count} - 1")
        foreach(ovpc_module RANGE 0 ${ovpc_module_last})
            string(JSON ovpc_module_path ERROR_VARIABLE ovpc_module_error
                   GET "${ovpc_snapshot_manifest}" modules ${ovpc_module} path)
            if(NOT ovpc_module_error)
                get_filename_component(ovpc_module_root "${ovpc_snapshot_root}/${ovpc_module_path}" REALPATH)
                if(ovpc_module_root STREQUAL CMAKE_CURRENT_SOURCE_DIR)
                    set(ovpc_project_license "${ovpc_snapshot_root}/LICENSE")
                endif()
            endif()
        endforeach()
    endif()
endif()
if(NOT EXISTS "${ovpc_project_license}")
    message(FATAL_ERROR "Collector LICENSE is missing; use the complete source snapshot or package archive")
endif()
install(FILES "${ovpc_project_license}" THIRD-PARTY-NOTICES.txt LICENSE-NVTX.txt
              LICENSE-NVML.txt LICENSE-MINGW-W64.txt LICENSE-LLVM.txt
        DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/licenses/ovperf_collector")
install(DIRECTORY c/include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY cpp/include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS ovpc_core ovpc_core_static ovperf_collector instrumentation_disabled
        EXPORT ovperf_collectorTargets
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(EXPORT ovperf_collectorTargets NAMESPACE ovperf_collector::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ovperf_collector
        FILE ovperf_collectorTargets.cmake)
install(FILES cmake/ovperf_collectorConfig.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ovperf_collector)

# Pre-1.0 minor versions can change lifecycle semantics; do not silently accept
# a consumer built for one minor version against an installation of another.
include(CMakePackageConfigHelpers)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/ovperf_collectorConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/ovperf_collectorConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ovperf_collector)

# -------------------------------------------------------------- executables
option(OVPC_BUILD_EXAMPLES "Build the examples and the self test" ON)
option(OVPC_BUILD_BENCH "Build the overhead and per-source cost benchmarks" ON)

if(OVPC_BUILD_EXAMPLES)
    add_subdirectory(cpp/examples)
endif()

if(BUILD_TESTING)
    add_executable(ovpc_instrumentation_disabled_cpp cpp/tests/instrumentation_disabled.cpp)
    target_link_libraries(ovpc_instrumentation_disabled_cpp PRIVATE instrumentation_disabled)
    add_test(NAME instrumentation_disabled_cpp COMMAND ovpc_instrumentation_disabled_cpp)
    add_executable(ovpc_instrumentation_disabled_c c/tests/instrumentation_disabled.c)
    target_link_libraries(ovpc_instrumentation_disabled_c PRIVATE instrumentation_disabled)
    add_test(NAME instrumentation_disabled_c COMMAND ovpc_instrumentation_disabled_c)
    add_library(ovpc_instrumentation_disabled_object OBJECT cpp/tests/instrumentation_disabled.cpp)
    target_link_libraries(ovpc_instrumentation_disabled_object PRIVATE instrumentation_disabled)
    target_compile_definitions(ovpc_instrumentation_disabled_object PRIVATE OVPC_MIXED_TRANSLATION_UNITS)
    add_executable(ovpc_instrumentation_mixed cpp/tests/instrumentation_mixed.cpp
        $<TARGET_OBJECTS:ovpc_instrumentation_disabled_object>)
    target_link_libraries(ovpc_instrumentation_mixed PRIVATE ovperf_collector)
    add_test(NAME instrumentation_mixed COMMAND ovpc_instrumentation_mixed)
    add_executable(ovpc_regions c/tests/regions.c)
    target_link_libraries(ovpc_regions PRIVATE ovpc_core_static)
    add_test(NAME regions COMMAND ovpc_regions)
    add_executable(ovpc_regions_cpp cpp/tests/regions.cpp)
    target_link_libraries(ovpc_regions_cpp PRIVATE ovperf_collector)
    add_test(NAME regions_cpp COMMAND ovpc_regions_cpp)
    set_tests_properties(regions regions_cpp PROPERTIES TIMEOUT 15)
    # GNU ld --wrap interposition, as in the Linux-only tests below.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(ovpc_regions_nvtx c/tests/regions.c)
        target_compile_definitions(ovpc_regions_nvtx PRIVATE OVPC_TEST_NVTX_WRAP)
        target_link_libraries(ovpc_regions_nvtx PRIVATE ovpc_core_static)
        target_link_options(ovpc_regions_nvtx PRIVATE
            "-Wl,--wrap=ovpc_nvtx_enabled" "-Wl,--wrap=ovpc_nvtx_range_start"
            "-Wl,--wrap=ovpc_nvtx_range_end" "-Wl,--wrap=ovpc_monotonic_seconds"
            "-Wl,--wrap=clock_gettime")
        add_test(NAME regions_nvtx COMMAND ovpc_regions_nvtx)
        set_tests_properties(regions_nvtx PROPERTIES TIMEOUT 15)
    endif()

    add_executable(ovpc_categories c/tests/categories.c)
    target_link_libraries(ovpc_categories PRIVATE ovpc_core_static)
    add_test(NAME category_filters COMMAND ovpc_categories)
    set_tests_properties(category_filters PROPERTIES TIMEOUT 15)

    add_executable(ovpc_thread_names c/tests/thread_names.c)
    target_link_libraries(ovpc_thread_names PRIVATE ovpc_core)
    add_test(NAME thread_names COMMAND ovpc_thread_names)
    set_tests_properties(thread_names PROPERTIES TIMEOUT 15)

    add_executable(ovpc_thread_names_cpp cpp/tests/thread_names.cpp)
    target_link_libraries(ovpc_thread_names_cpp PRIVATE ovperf_collector)
    add_test(NAME thread_names_cpp COMMAND ovpc_thread_names_cpp)
    set_tests_properties(thread_names_cpp PROPERTIES TIMEOUT 15)

    add_executable(ovpc_frame_labels c/tests/frame_labels.c)
    target_link_libraries(ovpc_frame_labels PRIVATE ovpc_core_static)
    foreach(mode boundaries distinct slots callbacks)
        add_test(NAME frame_labels_${mode} COMMAND ovpc_frame_labels ${mode})
        set_tests_properties(frame_labels_${mode} PROPERTIES TIMEOUT 15)
    endforeach()

    add_executable(ovpc_metric_schedule c/tests/metric_schedule.c)
    target_link_libraries(ovpc_metric_schedule PRIVATE ovpc_core_static)
    add_test(NAME metric_schedule COMMAND ovpc_metric_schedule)
    set_tests_properties(metric_schedule PROPERTIES TIMEOUT 15)

    add_executable(ovpc_string_bounds c/tests/string_bounds.c)
    target_link_libraries(ovpc_string_bounds PRIVATE ovpc_core_static)
    add_test(NAME string_bounds COMMAND ovpc_string_bounds)
    set_tests_properties(string_bounds PROPERTIES TIMEOUT 15)

    # The test includes the writer with a portable allocation-failure shim.
    add_executable(ovpc_buf_bounds c/tests/buf_bounds.c)
    target_link_libraries(ovpc_buf_bounds PRIVATE ovpc_core_static)
    add_test(NAME buf_bounds COMMAND ovpc_buf_bounds)
    set_tests_properties(buf_bounds PROPERTIES TIMEOUT 15)
endif()

if(BUILD_TESTING AND OVPC_BUILD_EXAMPLES)
    add_executable(ovpc_proc_status_selection c/tests/proc_status_selection.c)
    target_include_directories(ovpc_proc_status_selection PRIVATE c/src)
    target_compile_options(ovpc_proc_status_selection PRIVATE $<$<C_COMPILER_ID:GNU,Clang,AppleClang>:-UNDEBUG> $<$<C_COMPILER_ID:MSVC>:/UNDEBUG>)
    target_link_libraries(ovpc_proc_status_selection PRIVATE ovpc_core_static)
    add_test(NAME proc_status_selection COMMAND ovpc_proc_status_selection)
    set_tests_properties(proc_status_selection PROPERTIES TIMEOUT 15)
endif()

if(BUILD_TESTING AND OVPC_BUILD_EXAMPLES)
    # These exercise the public DLL/SO, including native Windows synchronization.
    add_executable(ovpc_counter_cache_race cpp/tests/counter_cache_race.cpp)
    target_include_directories(ovpc_counter_cache_race PRIVATE c/include cpp/include)
    target_compile_definitions(ovpc_counter_cache_race PRIVATE OVPC_STATIC)
    if(NOT WIN32)
        target_link_libraries(ovpc_counter_cache_race PRIVATE Threads::Threads)
    endif()
    add_test(NAME cpp_counter_cache_race COMMAND ovpc_counter_cache_race)
    set_tests_properties(cpp_counter_cache_race PROPERTIES TIMEOUT 60)

    add_executable(ovpc_counter_concurrency tools/native_sdk_consumer/counter_concurrency.cpp)
    target_link_libraries(ovpc_counter_concurrency PRIVATE ovperf_collector::ovperf_collector)
    add_test(NAME cpp_counter_concurrency COMMAND ovpc_counter_concurrency)
    # Instrumented 32-thread waves can take over two minutes under TSan.
    set_tests_properties(cpp_counter_concurrency PROPERTIES TIMEOUT 240)

    add_executable(ovpc_collection_contract c/tests/collection_contract.c)
    target_link_libraries(ovpc_collection_contract PRIVATE ovpc_core)
    set(collection_modes init ownership snapshots scopes scopes_full callbacks race restart_anchors)
    if(NOT WIN32)
        list(APPEND collection_modes fork)
    endif()
    foreach(mode IN LISTS collection_modes)
        add_test(NAME collection_contract_${mode} COMMAND ovpc_collection_contract ${mode})
        set_tests_properties(collection_contract_${mode} PROPERTIES TIMEOUT 30)
    endforeach()
    foreach(test shutdown_race hardware_info_race summary_race)
        set(test_source c/tests/${test}.c)
        if(test STREQUAL "summary_race")
            set(test_source c/tests/summary_race_repro.c)
        endif()
        add_executable(ovpc_${test} ${test_source})
        target_link_libraries(ovpc_${test} PRIVATE ovpc_core)
        add_test(NAME ${test} COMMAND ovpc_${test})
        set_tests_properties(${test} PROPERTIES TIMEOUT 120)
    endforeach()
    if(WIN32)
        # Only test-side thread/clock helpers are compiled into the consumers.
        # All collector API calls still resolve to the shared production DLL.
        foreach(test collection_contract shutdown_race hardware_info_race summary_race)
            target_sources(ovpc_${test} PRIVATE c/src/ovpc_platform_windows.c)
        endforeach()
    endif()
endif()

# POSIX lifecycle contracts: no symbol interposition, procfs or fake NVML.
if(OVPC_BUILD_EXAMPLES AND NOT WIN32)
    # TSan cannot create a new thread in the child of a multithreaded fork.
    # Keep this restart-in-child contract in ordinary and ASan/UBSan builds;
    # all other lifecycle/fork-lock tests remain enabled under TSan.
    if(OVPC_SANITIZE MATCHES "(^|,)thread(,|$)")
        set_tests_properties(collection_contract_fork PROPERTIES DISABLED TRUE)
    endif()
    # On Apple platforms the ASan build leaves it out as well, unless the
    # compiler is AppleClang 21 or newer, whose runtime holds its thread
    # registry lock across fork(). An older one does not, so a child forked
    # while another thread of the parent enters or leaves the registry waits
    # for the lock forever when it starts a thread (seen with AppleClang 17 in
    # the pass whose parent is collecting). The pass whose parent is not
    # collecting, which has started no thread, runs alone there.
    if(APPLE AND TEST collection_contract_fork AND OVPC_SANITIZE MATCHES "(^|,)address(,|$)"
       AND NOT (CMAKE_C_COMPILER_ID STREQUAL "AppleClang"
                AND CMAKE_C_COMPILER_VERSION VERSION_GREATER_EQUAL 21))
        set_tests_properties(collection_contract_fork PROPERTIES DISABLED TRUE)
        add_test(NAME collection_contract_fork_idle COMMAND ovpc_collection_contract fork_idle)
        set_tests_properties(collection_contract_fork_idle PROPERTIES TIMEOUT 30)
    endif()

    add_executable(ovpc_collection_cpp c/tests/collection_cpp.cpp)
    target_link_libraries(ovpc_collection_cpp PRIVATE ovperf_collector::ovperf_collector)
    add_test(NAME collection_cpp COMMAND ovpc_collection_cpp)
    set_tests_properties(collection_cpp PROPERTIES TIMEOUT 15)
endif()

# The remaining native tests are built on Linux only. Most need GNU ld --wrap
# interposition, procfs fixtures or LD_LIBRARY_PATH fake NVML libraries; the
# others in this block are not built for another system.
if(OVPC_BUILD_EXAMPLES AND CMAKE_SYSTEM_NAME STREQUAL "Linux")

    add_executable(ovpc_export_lifecycle c/tests/export_lifecycle.c)
    target_link_libraries(ovpc_export_lifecycle PRIVATE ovpc_core_static)
    target_link_options(ovpc_export_lifecycle PRIVATE "-Wl,--wrap=fopen" "-Wl,--wrap=fwrite" "-Wl,--wrap=fclose")
    foreach(mode fifo automatic manual)
        add_test(NAME export_lifecycle_${mode} COMMAND ovpc_export_lifecycle ${mode})
        set_tests_properties(export_lifecycle_${mode} PROPERTIES TIMEOUT 20)
    endforeach()

    add_executable(ovpc_export_atomic c/tests/export_atomic.c)
    target_link_libraries(ovpc_export_atomic PRIVATE ovpc_core_static)
    target_link_options(ovpc_export_atomic PRIVATE "-Wl,--wrap=fwrite" "-Wl,--wrap=fclose" "-Wl,--wrap=rename")
    foreach(mode concurrent mixed fork failure)
        add_test(NAME export_atomic_${mode} COMMAND ovpc_export_atomic ${mode})
        set_tests_properties(export_atomic_${mode} PROPERTIES TIMEOUT 15)
    endforeach()

    add_executable(ovpc_export_paths c/tests/export_paths.c)
    target_link_libraries(ovpc_export_paths PRIVATE ovpc_core_static)
    foreach(mode permissions symlink hardlink long_name flush_long_path flush_typed_long_path flush_typed_nul_path
                 flush_typed_path_only flush_max_samples)
        add_test(NAME export_paths_${mode} COMMAND ovpc_export_paths ${mode})
        set_tests_properties(export_paths_${mode} PROPERTIES TIMEOUT 15)
    endforeach()


    add_executable(ovpc_counter_fork cpp/tests/counter_fork.cpp)
    target_include_directories(ovpc_counter_fork PRIVATE c/include cpp/include)
    target_compile_definitions(ovpc_counter_fork PRIVATE OVPC_STATIC)
    target_link_libraries(ovpc_counter_fork PRIVATE Threads::Threads)
    add_test(NAME cpp_counter_fork COMMAND ovpc_counter_fork)
    set_tests_properties(cpp_counter_fork PROPERTIES TIMEOUT 15)

    add_executable(ovpc_nvtx_registry c/tests/nvtx_registry.c)
    target_include_directories(ovpc_nvtx_registry PRIVATE third_party)
    target_link_libraries(ovpc_nvtx_registry PRIVATE ovpc_core_static)
    target_link_options(ovpc_nvtx_registry PRIVATE
        "-Wl,--wrap=malloc" "-Wl,--wrap=calloc" "-Wl,--wrap=realloc")
    foreach(mode components counter_ids counter_allocations capacity before_init cache_reuse cache_failure fork)
        add_test(NAME nvtx_registry_${mode} COMMAND ovpc_nvtx_registry ${mode})
        set_tests_properties(nvtx_registry_${mode} PROPERTIES TIMEOUT 30)
    endforeach()

    add_executable(ovpc_nvtx_lifetime c/tests/nvtx_lifetime.c)
    target_include_directories(ovpc_nvtx_lifetime PRIVATE third_party)
    target_link_libraries(ovpc_nvtx_lifetime PRIVATE ovpc_core_static)
    foreach(mode mark push pop start end counter sample domain)
        add_test(NAME nvtx_lifetime_${mode} COMMAND ovpc_nvtx_lifetime ${mode})
        set_tests_properties(nvtx_lifetime_${mode} PROPERTIES TIMEOUT 15)
    endforeach()

    foreach(test hardware_info_oom initialize_flush_race region_generation_race auxiliary_fork_lock)
        add_executable(ovpc_${test} c/tests/${test}.c)
        target_include_directories(ovpc_${test} PRIVATE third_party)
        target_link_libraries(ovpc_${test} PRIVATE ovpc_core_static)
    endforeach()
    target_link_options(ovpc_hardware_info_oom PRIVATE "-Wl,--wrap=ovpc_gpu_open")
    target_link_options(ovpc_initialize_flush_race PRIVATE "-Wl,--wrap=ovpc_set_auto_flush")
    target_link_options(ovpc_auxiliary_fork_lock PRIVATE "-Wl,--wrap=ovpc_gpu_open")
    foreach(test hardware_info_oom initialize_flush_race region_generation_race)
        add_test(NAME ${test} COMMAND ovpc_${test})
        set_tests_properties(${test} PROPERTIES TIMEOUT 15)
    endforeach()
    foreach(mode nvtx hardware)
        add_test(NAME auxiliary_fork_lock_${mode} COMMAND ovpc_auxiliary_fork_lock ${mode})
        set_tests_properties(auxiliary_fork_lock_${mode} PROPERTIES TIMEOUT 15)
    endforeach()

    add_executable(ovpc_scope_registration c/tests/scope_registration.c)
    target_link_libraries(ovpc_scope_registration PRIVATE ovpc_core_static)
    target_link_options(ovpc_scope_registration PRIVATE
        "-Wl,--wrap=ovpc_registry_slot_kind" "-Wl,--wrap=ovpc_registry_name")
    foreach(mode repeated names lifecycle threads)
        add_test(NAME scope_registration_${mode} COMMAND ovpc_scope_registration ${mode})
        set_tests_properties(scope_registration_${mode} PROPERTIES TIMEOUT 15)
    endforeach()

    add_executable(ovpc_collection_fork_lock c/tests/collection_fork_lock.c)
    target_link_libraries(ovpc_collection_fork_lock PRIVATE ovpc_core_static)
    target_link_options(ovpc_collection_fork_lock PRIVATE "-Wl,--export-dynamic" "-Wl,--wrap=pthread_mutex_lock")
    add_test(NAME collection_fork_lock COMMAND ovpc_collection_fork_lock)
    set_tests_properties(collection_fork_lock PROPERTIES TIMEOUT 15)

    add_library(ovpc_fake_nvml_fork SHARED c/tests/fake_nvml_fork.c)
    target_include_directories(ovpc_fake_nvml_fork PRIVATE ${OVPC_NVML_INCLUDE_DIR})
    set_target_properties(ovpc_fake_nvml_fork PROPERTIES
        OUTPUT_NAME nvidia-ml SOVERSION 1 C_VISIBILITY_PRESET default
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/fake-nvml-fork")
    add_executable(ovpc_nvml_fork c/tests/nvml_fork.c)
    target_link_libraries(ovpc_nvml_fork PRIVATE ovpc_core ovpc_fake_nvml_fork)
    foreach(mode init shutdown both)
        add_test(NAME nvml_fork_${mode} COMMAND ovpc_nvml_fork ${mode})
        set_tests_properties(nvml_fork_${mode} PROPERTIES TIMEOUT 15
            ENVIRONMENT "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_fork>;OVPC_FAKE_FORK_AT=${mode}")
    endforeach()

    add_executable(ovpc_collection_nvtx_lifecycle c/tests/collection_nvtx_lifecycle.c)
    target_link_libraries(ovpc_collection_nvtx_lifecycle PRIVATE ovpc_core_static)
    target_link_options(ovpc_collection_nvtx_lifecycle PRIVATE "-Wl,--export-dynamic"
        "-Wl,--wrap=ovpc_nvtx_enabled" "-Wl,--wrap=ovpc_nvtx_session_push"
        "-Wl,--wrap=ovpc_nvtx_range_push" "-Wl,--wrap=ovpc_nvtx_range_pop")
    foreach(mode sessions scopes generation session_generation capacity cached)
        add_test(NAME collection_nvtx_${mode} COMMAND ovpc_collection_nvtx_lifecycle ${mode})
        set_tests_properties(collection_nvtx_${mode} PROPERTIES TIMEOUT 15)
    endforeach()

    add_executable(ovpc_snapshot_sources c/tests/snapshot_sources.c)
    target_link_libraries(ovpc_snapshot_sources PRIVATE ovpc_core_static)
    target_link_options(ovpc_snapshot_sources PRIVATE "-Wl,--export-dynamic"
        "-Wl,--wrap=open" "-Wl,--wrap=read" "-Wl,--wrap=__read_chk" "-Wl,--wrap=pthread_create")
    foreach(mode rss_validity cpu_validity io_validity reinitialize rates start_failure restart_failure)
        add_test(NAME snapshot_sources_${mode} COMMAND ovpc_snapshot_sources ${mode})
        set_tests_properties(snapshot_sources_${mode} PROPERTIES TIMEOUT 15)
    endforeach()

    add_library(ovpc_fake_nvml_multi_gpu SHARED c/tests/fake_nvml_multi_gpu.c)
    set_target_properties(ovpc_fake_nvml_multi_gpu PROPERTIES
        OUTPUT_NAME nvidia-ml SOVERSION 1 C_VISIBILITY_PRESET default
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/fake-nvml-multi-gpu")
    add_executable(ovpc_multi_gpu c/tests/multi_gpu.cpp)
    target_link_libraries(ovpc_multi_gpu PRIVATE ovpc_core)
    target_include_directories(ovpc_multi_gpu PRIVATE cpp/include)
    add_dependencies(ovpc_multi_gpu ovpc_fake_nvml_multi_gpu)
    add_test(NAME multi_gpu_bindings COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_multi_gpu>" $<TARGET_FILE:ovpc_multi_gpu>)

    foreach(mode mixed invalid failure churn bad_count)
        add_test(NAME multi_gpu_process_${mode} COMMAND ${CMAKE_COMMAND} -E env
            "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_multi_gpu>" "MGPU_PROCESS_MODE=${mode}"
            $<TARGET_FILE:ovpc_multi_gpu>)
    endforeach()
    add_test(NAME multi_gpu_process_capacity COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_multi_gpu>" "MGPU_PROCESS_COUNT=256"
        $<TARGET_FILE:ovpc_multi_gpu>)

    add_library(ovpc_fake_nvml_snapshot SHARED c/tests/fake_nvml_snapshot.c)
    set_target_properties(ovpc_fake_nvml_snapshot PROPERTIES
        OUTPUT_NAME nvidia-ml SOVERSION 1 C_VISIBILITY_PRESET default
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/fake-nvml-snapshot")
    add_executable(ovpc_snapshot_gpu c/tests/snapshot_gpu.c)
    target_link_libraries(ovpc_snapshot_gpu PRIVATE ovpc_core)
    add_dependencies(ovpc_snapshot_gpu ovpc_fake_nvml_snapshot)
    foreach(mode telemetry processes gpm unsupported process_churn)
        add_test(NAME snapshot_gpu_${mode} COMMAND ${CMAKE_COMMAND} -E env
            "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_snapshot>"
            $<TARGET_FILE:ovpc_snapshot_gpu> ${mode})
        set_tests_properties(snapshot_gpu_${mode} PROPERTIES TIMEOUT 15)
    endforeach()

    add_library(ovpc_fake_nvml_availability SHARED c/tests/fake_nvml_availability.c)
    set_target_properties(ovpc_fake_nvml_availability PROPERTIES
        OUTPUT_NAME nvidia-ml SOVERSION 1 C_VISIBILITY_PRESET default
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/fake-nvml-availability")
    add_executable(ovpc_gpu_availability c/tests/gpu_availability.c)
    target_link_libraries(ovpc_gpu_availability PRIVATE ovpc_core)
    add_dependencies(ovpc_gpu_availability ovpc_fake_nvml_availability)
    foreach(mode zero empty partial failed sentinel many65 many257 growing partial_present mixed_sentinel
                 periodic anchor discovery_empty discovery_failed discovery_handle_failed discovery_init_failed discovery_partial
                 discovery_ready discovery_disabled)
        add_test(NAME gpu_availability_${mode} COMMAND ${CMAKE_COMMAND} -E env
            "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_availability>"
            $<TARGET_FILE:ovpc_gpu_availability> ${mode})
        set_tests_properties(gpu_availability_${mode} PROPERTIES TIMEOUT 15)
    endforeach()

    add_library(ovpc_fake_nvml_mig SHARED c/tests/fake_nvml_mig.c)
    target_include_directories(ovpc_fake_nvml_mig PRIVATE ${OVPC_NVML_INCLUDE_DIR})
    set_target_properties(ovpc_fake_nvml_mig PROPERTIES
        OUTPUT_NAME nvidia-ml SOVERSION 1 C_VISIBILITY_PRESET default
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/fake-nvml-mig")
    add_executable(ovpc_gpu_mig_memory c/tests/gpu_mig_memory.c)
    target_link_libraries(ovpc_gpu_mig_memory PRIVATE ovpc_core)
    add_dependencies(ovpc_gpu_mig_memory ovpc_fake_nvml_mig)
    add_test(NAME gpu_mig_memory COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_mig>" $<TARGET_FILE:ovpc_gpu_mig_memory>)
    set_tests_properties(gpu_mig_memory PROPERTIES TIMEOUT 15)

    add_executable(ovpc_timing_utilities c/tests/timing_utilities.c)
    target_link_libraries(ovpc_timing_utilities PRIVATE ovpc_core_static)
    target_link_options(ovpc_timing_utilities PRIVATE "-Wl,--wrap=clock_gettime")
    add_test(NAME timing_utilities COMMAND ovpc_timing_utilities)
    set_tests_properties(timing_utilities PROPERTIES TIMEOUT 30)

    add_executable(ovpc_cpu_edges c/tests/cpu_edges.c)
    target_link_libraries(ovpc_cpu_edges PRIVATE ovpc_core_static)
    target_link_options(ovpc_cpu_edges PRIVATE "-Wl,--wrap=fopen")
    add_test(NAME cpu_edges COMMAND ovpc_cpu_edges)
    set_tests_properties(cpu_edges PROPERTIES TIMEOUT 15)

    add_executable(ovpc_proc_cpu_accounting c/tests/proc_cpu_accounting.c)
    target_link_libraries(ovpc_proc_cpu_accounting PRIVATE ovpc_core_static)
    add_test(NAME proc_cpu_accounting COMMAND ovpc_proc_cpu_accounting)
    set_tests_properties(proc_cpu_accounting PROPERTIES TIMEOUT 15)

    # The cgroup v1 and /proc/cpuinfo fallbacks cannot run on most current
    # hosts (cgroup v2, cpufreq present): the parsers are driven from fixture
    # text and the v1 reader from a scratch tree in the real layouts. Links
    # the static core to reach the internal symbols.
    add_executable(ovpc_host_fallbacks c/tests/host_fallbacks.c)
    target_include_directories(ovpc_host_fallbacks PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/c/src)
    target_link_libraries(ovpc_host_fallbacks PRIVATE ovpc_core_static)
    add_test(NAME host_fallbacks COMMAND ovpc_host_fallbacks)
    set_tests_properties(host_fallbacks PROPERTIES TIMEOUT 30)

    target_link_options(ovpc_host_fallbacks PRIVATE "-Wl,--wrap=fopen" "-Wl,--wrap=open")
    add_test(NAME json_strings COMMAND ovpc_host_fallbacks json_strings)
    add_test(NAME benchmark_settings COMMAND ovpc_host_fallbacks benchmark_settings)
    set_tests_properties(json_strings PROPERTIES TIMEOUT 15)
    foreach(mode normal no_space colon_tail truncated empty)
        add_test(NAME hwinfo_text_${mode} COMMAND ovpc_host_fallbacks ${mode})
        set_tests_properties(hwinfo_text_${mode} PROPERTIES TIMEOUT 15)
    endforeach()

    add_executable(ovpc_process_start_time c/tests/process_start_time.c)
    target_include_directories(ovpc_process_start_time PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/c/src)
    target_link_libraries(ovpc_process_start_time PRIVATE ovpc_core_static)
    target_link_options(ovpc_process_start_time PRIVATE "-Wl,--wrap=open" "-Wl,--wrap=fopen")
    add_test(NAME process_start_time COMMAND ovpc_process_start_time)
    set_tests_properties(process_start_time PROPERTIES TIMEOUT 30)

    add_executable(ovpc_proc_rss_validity c/tests/proc_rss_validity.c)
    target_link_libraries(ovpc_proc_rss_validity PRIVATE ovpc_core_static)
    target_link_options(ovpc_proc_rss_validity PRIVATE
        "-Wl,--wrap=open" "-Wl,--wrap=read" "-Wl,--wrap=__read_chk")
    foreach(mode open_failed read_failed malformed malformed_suffix negative token_overflow
                 byte_overflow zero positive recovery)
        add_test(NAME proc_rss_validity_${mode} COMMAND ovpc_proc_rss_validity ${mode})
        set_tests_properties(proc_rss_validity_${mode} PROPERTIES TIMEOUT 30)
    endforeach()

    add_executable(ovpc_target_process c/tests/target_process.c)
    target_link_libraries(ovpc_target_process PRIVATE ovpc_core_static)
    add_test(NAME target_process COMMAND ovpc_target_process)
    set_tests_properties(target_process PROPERTIES TIMEOUT 30)

    add_executable(ovpc_cpu_capacity c/tests/cpu_capacity.c)
    target_include_directories(ovpc_cpu_capacity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/c/src)
    target_link_libraries(ovpc_cpu_capacity PRIVATE ovpc_core_static)
    add_test(NAME cpu_capacity COMMAND ovpc_cpu_capacity)
    set_tests_properties(cpu_capacity PROPERTIES TIMEOUT 30)

    add_executable(ovpc_target_record c/tests/target_record.c)
    target_include_directories(ovpc_target_record PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/c/src)
    target_link_libraries(ovpc_target_record PRIVATE ovpc_core_static)
    add_test(NAME target_record COMMAND ovpc_target_record)
    set_tests_properties(target_record PROPERTIES TIMEOUT 30)

    add_executable(ovpc_flush_atomic c/tests/flush_atomic.c)
    target_link_libraries(ovpc_flush_atomic PRIVATE ovpc_core_static)
    target_link_options(ovpc_flush_atomic PRIVATE
        "-Wl,--wrap=fopen" "-Wl,--wrap=mkstemp" "-Wl,--wrap=fdopen"
        "-Wl,--wrap=fwrite" "-Wl,--wrap=fputc" "-Wl,--wrap=fclose" "-Wl,--wrap=rename")
    foreach(mode manual_manual auto_manual open fdopen write newline close rename)
        add_test(NAME flush_atomic_${mode} COMMAND ovpc_flush_atomic ${mode})
        set_tests_properties(flush_atomic_${mode} PROPERTIES TIMEOUT 30)
    endforeach()

    add_library(ovpc_fake_nvml SHARED c/tests/fake_nvml.c)
    set_target_properties(ovpc_fake_nvml PROPERTIES
        OUTPUT_NAME nvidia-ml SOVERSION 1 C_VISIBILITY_PRESET default
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/fake-nvml")
    add_executable(ovpc_gpu_capabilities c/tests/gpu_capabilities.c)
    target_include_directories(ovpc_gpu_capabilities PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/c/src)
    target_link_libraries(ovpc_gpu_capabilities PRIVATE ovpc_core_static)
    add_dependencies(ovpc_gpu_capabilities ovpc_fake_nvml)
    add_test(NAME gpu_capabilities COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml>" $<TARGET_FILE:ovpc_gpu_capabilities>)
    add_test(NAME gpu_unsupported_rates COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml>"
        $<TARGET_FILE:ovpc_gpu_capabilities> --capability-only)
    add_test(NAME gpu_transient_rates COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml>" "OVPC_FAKE_UTIL_TRANSIENT=1"
        $<TARGET_FILE:ovpc_gpu_capabilities> --capability-only)
    set_tests_properties(gpu_capabilities gpu_unsupported_rates gpu_transient_rates PROPERTIES TIMEOUT 30)
    add_executable(ovpc_gpm_validity c/tests/gpm_validity.c)
    target_link_libraries(ovpc_gpm_validity PRIVATE ovpc_core_static)
    add_dependencies(ovpc_gpm_validity ovpc_fake_nvml)
    foreach(metric IN ITEMS 0 1 2 3 10)
        add_test(NAME gpm_validity_${metric} COMMAND ${CMAKE_COMMAND} -E env
            "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml>"
            "OVPC_FAKE_GPM_FAILED_METRIC=${metric}" $<TARGET_FILE:ovpc_gpm_validity>)
        set_tests_properties(gpm_validity_${metric} PROPERTIES TIMEOUT 30)
    endforeach()
    add_test(NAME gpu_rates_memory_alias COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml>"
        "OVPC_FAKE_GPM_FAILED_METRIC=-1" "OVPC_FAKE_UTIL_TRANSIENT=1"
        $<TARGET_FILE:ovpc_gpm_validity>)
    set_tests_properties(gpu_rates_memory_alias PROPERTIES TIMEOUT 30)

    add_executable(ovpc_gpu_export_race c/tests/gpu_export_race.c)
    target_link_libraries(ovpc_gpu_export_race PRIVATE ovpc_core_static)
    add_dependencies(ovpc_gpu_export_race ovpc_fake_nvml)
    add_test(NAME gpu_export_race COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml>" $<TARGET_FILE:ovpc_gpu_export_race>)
    add_test(NAME gpu_export_gpm_failure COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml>"
        "OVPC_FAKE_GPM_FAILED_METRIC=0" $<TARGET_FILE:ovpc_gpu_export_race> --gpm)
    set_tests_properties(gpu_export_race gpu_export_gpm_failure PROPERTIES TIMEOUT 30)

    add_executable(ovpc_closed_window_snapshot c/tests/closed_window_snapshot.c)
    target_link_libraries(ovpc_closed_window_snapshot PRIVATE ovpc_core_static)
    add_dependencies(ovpc_closed_window_snapshot ovpc_fake_nvml)
    add_test(NAME closed_window_snapshot COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml>" $<TARGET_FILE:ovpc_closed_window_snapshot>)
    set_tests_properties(closed_window_snapshot PROPERTIES TIMEOUT 30)
    add_test(NAME session_begin_timestamp COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml>"
        $<TARGET_FILE:ovpc_closed_window_snapshot> --begin)
    set_tests_properties(session_begin_timestamp PROPERTIES TIMEOUT 30)

    add_library(ovpc_fake_nvml_telemetry SHARED c/tests/fake_nvml_telemetry.c)
    set_target_properties(ovpc_fake_nvml_telemetry PROPERTIES
        OUTPUT_NAME nvidia-ml SOVERSION 1 C_VISIBILITY_PRESET default
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/fake-nvml-telemetry")
    add_executable(ovpc_gpu_telemetry c/tests/gpu_telemetry.c)
    target_link_libraries(ovpc_gpu_telemetry PRIVATE ovpc_core_static)
    add_dependencies(ovpc_gpu_telemetry ovpc_fake_nvml_telemetry)
    add_executable(ovpc_metric_selection c/tests/metric_selection.c)
    target_link_libraries(ovpc_metric_selection PRIVATE ovpc_core_static)
    add_dependencies(ovpc_metric_selection ovpc_fake_nvml_telemetry)
    add_executable(ovpc_default_contract c/tests/default_contract.cpp)
    target_link_libraries(ovpc_default_contract PRIVATE ovperf_collector::ovperf_collector)
    add_dependencies(ovpc_default_contract ovpc_fake_nvml_telemetry)
    foreach(mode flat sized flat_null null empty omitted cpp cpp_rules)
        add_test(NAME default_contract_${mode} COMMAND ${CMAKE_COMMAND} -E env
            "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_telemetry>"
            "OVPC_FAKE_UTIL_TRANSIENT=1" $<TARGET_FILE:ovpc_default_contract> ${mode})
        set_tests_properties(default_contract_${mode} PROPERTIES TIMEOUT 30)
    endforeach()
    add_executable(ovpc_metric_rates c/tests/metric_rates.c)
    target_link_libraries(ovpc_metric_rates PRIVATE ovpc_core_static)
    add_dependencies(ovpc_metric_rates ovpc_fake_nvml_telemetry)
    foreach(mode defaults mixed invalid ratio gpm)
        add_test(NAME metric_rates_${mode} COMMAND ${CMAKE_COMMAND} -E env
            "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_telemetry>"
            "OVPC_FAKE_UTIL_TRANSIENT=1"
            $<TARGET_FILE:ovpc_metric_rates> ${mode})
        set_tests_properties(metric_rates_${mode} PROPERTIES TIMEOUT 30)
    endforeach()
    add_executable(ovpc_gpm_metric_rates c/tests/gpm_metric_rates.c)
    target_link_libraries(ovpc_gpm_metric_rates PRIVATE ovpc_core_static)
    add_dependencies(ovpc_gpm_metric_rates ovpc_fake_nvml_telemetry)
    foreach(mode mixed equal alloc_failure sample_failure)
        add_test(NAME gpm_metric_rates_${mode} COMMAND ${CMAKE_COMMAND} -E env
            "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_telemetry>"
            $<TARGET_FILE:ovpc_gpm_metric_rates> ${mode})
        set_tests_properties(gpm_metric_rates_${mode} PROPERTIES TIMEOUT 30)
    endforeach()
    foreach(mode defaults reasons thermal brake residual pid gpm gpm_memory gpm_dram gpm_fallback system process rss none unknown)
        add_test(NAME metric_selection_${mode} COMMAND ${CMAKE_COMMAND} -E env
            "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_telemetry>" "OVPC_FAKE_GPM_FAILED_METRIC=2"
            $<TARGET_FILE:ovpc_metric_selection> ${mode})
        set_tests_properties(metric_selection_${mode} PROPERTIES TIMEOUT 30)
    endforeach()
    add_test(NAME gpu_telemetry COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_telemetry>" $<TARGET_FILE:ovpc_gpu_telemetry>)
    add_test(NAME gpu_telemetry_disabled COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_telemetry>" $<TARGET_FILE:ovpc_gpu_telemetry> --disabled)
    add_test(NAME gpu_telemetry_defaults COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_telemetry>" $<TARGET_FILE:ovpc_gpu_telemetry> --defaults)
    set_tests_properties(gpu_telemetry gpu_telemetry_disabled PROPERTIES TIMEOUT 30)
    add_test(NAME gpu_telemetry_stall COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_telemetry>" $<TARGET_FILE:ovpc_gpu_telemetry> --stall)
    set_tests_properties(gpu_telemetry_stall PROPERTIES TIMEOUT 30)
    foreach(mode batch-error cadence rate-cap)
        add_test(NAME gpu_telemetry_${mode} COMMAND ${CMAKE_COMMAND} -E env
            "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_telemetry>" $<TARGET_FILE:ovpc_gpu_telemetry> --${mode})
        set_tests_properties(gpu_telemetry_${mode} PROPERTIES TIMEOUT 30)
    endforeach()
    foreach(variant legacy missing_fields)
        add_library(ovpc_fake_nvml_${variant} SHARED c/tests/fake_nvml_telemetry.c)
        set_target_properties(ovpc_fake_nvml_${variant} PROPERTIES
            OUTPUT_NAME nvidia-ml SOVERSION 1 C_VISIBILITY_PRESET default
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/fake-nvml-${variant}")
        add_dependencies(ovpc_gpu_telemetry ovpc_fake_nvml_${variant})
    endforeach()
    target_compile_definitions(ovpc_fake_nvml_legacy PRIVATE OVPC_FAKE_LEGACY_REASONS)
    target_compile_definitions(ovpc_fake_nvml_missing_fields PRIVATE OVPC_FAKE_MISSING_FIELDS)
    add_test(NAME gpu_telemetry_legacy COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_legacy>" $<TARGET_FILE:ovpc_gpu_telemetry>)
    add_test(NAME gpu_telemetry_missing_fields COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_missing_fields>" $<TARGET_FILE:ovpc_gpu_telemetry> --missing-fields)
    set_tests_properties(gpu_telemetry_legacy gpu_telemetry_missing_fields PROPERTIES TIMEOUT 30)
endif()
# The overhead and per-source cost benchmarks run on Linux and macOS.
if(OVPC_BUILD_BENCH AND (CMAKE_SYSTEM_NAME STREQUAL "Linux" OR APPLE))
    add_subdirectory(bench)
endif()

if(APPLE AND BUILD_TESTING)
    add_executable(ovpc_macos_wait c/tests/macos_wait.c)
    target_include_directories(ovpc_macos_wait PRIVATE c/src)
    target_compile_options(ovpc_macos_wait PRIVATE -UNDEBUG)
    add_test(NAME macos_wait COMMAND ovpc_macos_wait)
    set_tests_properties(macos_wait PROPERTIES TIMEOUT 15)
    # Sanitizer runtimes own descriptors too. Exercise arbitrary application
    # closure separately; the ordinary lifecycle test still runs sanitized.
    if(NOT OVPC_SANITIZE)
        add_test(NAME macos_wait_close COMMAND ovpc_macos_wait close)
        add_test(NAME macos_wait_reuse COMMAND ovpc_macos_wait reuse)
        add_test(NAME macos_wait_active_close COMMAND ovpc_macos_wait active-close)
        add_test(NAME macos_wait_fork COMMAND ovpc_macos_wait fork)
        add_test(NAME macos_wait_fork_first COMMAND ovpc_macos_wait fork-first)
        set_tests_properties(macos_wait_close macos_wait_reuse macos_wait_active_close
                             macos_wait_fork macos_wait_fork_first PROPERTIES TIMEOUT 15)
    endif()

    add_executable(ovpc_macos_host c/tests/macos_host.c)
    target_include_directories(ovpc_macos_host PRIVATE c/src)
    target_compile_options(ovpc_macos_host PRIVATE -UNDEBUG)
    target_link_libraries(ovpc_macos_host PRIVATE ovpc_core_static)
    add_test(NAME macos_host COMMAND ovpc_macos_host)
    set_tests_properties(macos_host PROPERTIES TIMEOUT 30)

    # Compiles the backend itself with libproc and the Mach clock scripted,
    # so PID reuse during tree discovery is deterministic.
    # The frequency sampler in the same file links the real IOReport source.
    add_executable(ovpc_macos_tree_identity c/tests/macos_tree_identity.c c/src/ovpc_ioreport_macos.c)
    target_include_directories(ovpc_macos_tree_identity PRIVATE c/src c/include)
    target_compile_options(ovpc_macos_tree_identity PRIVATE -UNDEBUG)
    target_link_libraries(ovpc_macos_tree_identity PRIVATE "-framework IOKit" "-framework CoreFoundation")
    if(NOT OVPC_MACOS_IOREPORT)
        target_compile_definitions(ovpc_macos_tree_identity PRIVATE OVPC_MACOS_NO_IOREPORT)
    endif()
    add_test(NAME macos_tree_identity COMMAND ovpc_macos_tree_identity)
    set_tests_properties(macos_tree_identity PROPERTIES TIMEOUT 15)

    # The summary means of the IOReport series, from a recording with the
    # reader scripted: the test's reader stands in for ovpc_ioreport_macos.c,
    # so the linker takes nothing from that member of the library. It needs
    # no IOReport channels, so it runs on a VM too.
    add_executable(ovpc_macos_interval_means c/tests/macos_interval_means.c)
    target_include_directories(ovpc_macos_interval_means PRIVATE c/src)
    target_compile_options(ovpc_macos_interval_means PRIVATE -UNDEBUG)
    target_link_libraries(ovpc_macos_interval_means PRIVATE ovpc_core_static)
    if(NOT OVPC_MACOS_IOREPORT)
        target_compile_definitions(ovpc_macos_interval_means PRIVATE OVPC_MACOS_NO_IOREPORT)
    endif()
    add_test(NAME macos_interval_means COMMAND ovpc_macos_interval_means)
    set_tests_properties(macos_interval_means PROPERTIES TIMEOUT 120)

    # DVFS table parsing, state mapping and interval arithmetic scripted, then
    # the live CPU and GPU channels where this Mac publishes them.
    add_executable(ovpc_macos_ioreport c/tests/macos_ioreport.c)
    target_include_directories(ovpc_macos_ioreport PRIVATE c/src)
    target_compile_options(ovpc_macos_ioreport PRIVATE -UNDEBUG)
    target_link_libraries(ovpc_macos_ioreport PRIVATE ovpc_core_static)
    if(NOT OVPC_MACOS_IOREPORT)
        target_compile_definitions(ovpc_macos_ioreport PRIVATE OVPC_MACOS_NO_IOREPORT)
    endif()
    add_test(NAME macos_ioreport COMMAND ovpc_macos_ioreport)
    set_tests_properties(macos_ioreport PROPERTIES TIMEOUT 30)

    # Compiles the IOReport reader itself with the Mach clock and the
    # library's calls scripted: readings no Mac can be made to give.
    if(OVPC_MACOS_IOREPORT)
        add_executable(ovpc_macos_ioreport_readings c/tests/macos_ioreport_readings.c)
        target_include_directories(ovpc_macos_ioreport_readings PRIVATE c/src c/include)
        target_compile_options(ovpc_macos_ioreport_readings PRIVATE -UNDEBUG)
        target_link_libraries(ovpc_macos_ioreport_readings PRIVATE "-framework IOKit" "-framework CoreFoundation")
        add_test(NAME macos_ioreport_readings COMMAND ovpc_macos_ioreport_readings)
        set_tests_properties(macos_ioreport_readings PROPERTIES TIMEOUT 15)
    endif()

    # Compiles the IOReport reader with the device tree, the power manager's
    # services and the library's calls scripted: the cluster layouts of other
    # chips, and values of a type the library's interface does not name. It
    # needs no IOReport channels, so it runs on a VM too.
    add_executable(ovpc_macos_ioreport_layouts c/tests/macos_ioreport_layouts.c)
    target_include_directories(ovpc_macos_ioreport_layouts PRIVATE c/src c/include)
    target_compile_options(ovpc_macos_ioreport_layouts PRIVATE -UNDEBUG)
    target_link_libraries(ovpc_macos_ioreport_layouts PRIVATE "-framework IOKit" "-framework CoreFoundation")
    if(NOT OVPC_MACOS_IOREPORT)
        target_compile_definitions(ovpc_macos_ioreport_layouts PRIVATE OVPC_MACOS_NO_IOREPORT)
    endif()
    add_test(NAME macos_ioreport_layouts COMMAND ovpc_macos_ioreport_layouts)
    set_tests_properties(macos_ioreport_layouts PROPERTIES TIMEOUT 15)
endif()

if(WIN32 AND BUILD_TESTING)
    foreach(test windows_replace_race windows_flush_atomic)
        add_executable(ovpc_${test} c/tests/${test}.c)
        target_include_directories(ovpc_${test} PRIVATE c/src)
        target_compile_options(ovpc_${test} PRIVATE $<$<C_COMPILER_ID:GNU,Clang>:-UNDEBUG> $<$<C_COMPILER_ID:MSVC>:/UNDEBUG>)
        target_link_libraries(ovpc_${test} PRIVATE ovpc_core_static)
    endforeach()
    add_test(NAME windows_replace_race COMMAND ovpc_windows_replace_race)
    set_tests_properties(windows_replace_race PROPERTIES TIMEOUT 90)
    foreach(mode manual automatic open fdopen write newline close rename reader crash reader-release readonly retry-policy lifecycle-manual lifecycle-automatic
                 retry-automatic-sharing retry-automatic-denied retry-manual-sharing retry-manual-denied)
        add_test(NAME windows_flush_atomic_${mode} COMMAND ovpc_windows_flush_atomic ${mode})
        set_tests_properties(windows_flush_atomic_${mode} PROPERTIES TIMEOUT 30)
    endforeach()
    add_executable(ovpc_windows_host c/tests/windows_host.c)
    target_include_directories(ovpc_windows_host PRIVATE c/src)
    target_compile_options(ovpc_windows_host PRIVATE $<$<C_COMPILER_ID:GNU,Clang>:-UNDEBUG> $<$<C_COMPILER_ID:MSVC>:/UNDEBUG>)
    target_link_libraries(ovpc_windows_host PRIVATE ovpc_core_static)
    add_test(NAME windows_host COMMAND ovpc_windows_host)
    set_tests_properties(windows_host PROPERTIES TIMEOUT 30)
endif()

# Driver fixtures and their assertions use the same official declarations.
get_property(ovpc_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(target IN LISTS ovpc_targets)
    if(target MATCHES "^ovpc_(fake_nvml.*|metric_selection|metric_rates|gpm_metric_rates|gpu_telemetry|snapshot_gpu)$")
        target_include_directories(${target} PRIVATE ${OVPC_NVML_INCLUDE_DIR})
    endif()
endforeach()
