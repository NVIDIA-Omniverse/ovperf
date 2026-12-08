# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(ovpc_overhead overhead.c)
target_link_libraries(ovpc_overhead PRIVATE ovperf_collector::core)
target_include_directories(ovpc_overhead PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../c/include)

# The gate, not just the measurement: this test fails the build when collection
# costs the host workload more than the thresholds in overhead.c allow.
add_test(NAME overhead_gate COMMAND ovpc_overhead)
set_tests_properties(overhead_gate PROPERTIES TIMEOUT 600)

if(BUILD_TESTING)
    add_executable(ovpc_overhead_controls ../c/tests/overhead_controls.c)
    target_link_libraries(ovpc_overhead_controls PRIVATE ovperf_collector::core)
    add_test(NAME benchmark_controls COMMAND ovpc_overhead_controls)
    set_tests_properties(benchmark_controls PROPERTIES TIMEOUT 15)
endif()

# Per-source cost. Links the objects directly rather than the shared library:
# it times internal samplers, which the public ABI deliberately does not export.
add_executable(ovpc_cost cost.c)
target_include_directories(ovpc_cost PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../c/include ${CMAKE_CURRENT_SOURCE_DIR}/../c/src)
target_link_libraries(ovpc_cost PRIVATE ovpc_core_static)
target_compile_options(ovpc_cost PRIVATE
    $<$<C_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Werror>
    $<$<C_COMPILER_ID:MSVC>:/W4 /WX>)

if(TARGET ovpc_fake_nvml_availability)
    add_dependencies(ovpc_cost ovpc_fake_nvml_availability)
    add_test(NAME cost_gpu_smoke COMMAND ${CMAKE_COMMAND} -E env
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:ovpc_fake_nvml_availability>"
        $<TARGET_FILE:ovpc_cost>)
    set_tests_properties(cost_gpu_smoke PROPERTIES TIMEOUT 60)
endif()
