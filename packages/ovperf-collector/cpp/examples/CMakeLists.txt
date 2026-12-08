# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(ovpc_selftest selftest.cpp)
target_link_libraries(ovpc_selftest PRIVATE ovperf_collector::ovperf_collector)

# Proves the headline claim: a C++ process with no Python in it collects the
# full resource time series and writes it as JSON.
add_executable(ovpc_standalone standalone.cpp)
target_link_libraries(ovpc_standalone PRIVATE ovperf_collector::ovperf_collector)

add_test(NAME cpp_selftest COMMAND ovpc_selftest)
add_test(NAME cpp_standalone COMMAND ovpc_standalone)

add_executable(ovpc_library_example ${CMAKE_CURRENT_SOURCE_DIR}/../../examples/04_cpp_library.cpp)
target_link_libraries(ovpc_library_example PRIVATE ovperf_collector::ovperf_collector)
add_test(NAME cpp_library_example COMMAND ovpc_library_example)
