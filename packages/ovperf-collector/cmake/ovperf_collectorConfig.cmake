# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
include(CMakeFindDependencyMacro)
if(NOT WIN32)
    find_dependency(Threads)
endif()
include("${CMAKE_CURRENT_LIST_DIR}/ovperf_collectorTargets.cmake")
if(NOT TARGET ovperf_collector::core)
    add_library(ovperf_collector::core ALIAS ovperf_collector::ovpc_core)
endif()
