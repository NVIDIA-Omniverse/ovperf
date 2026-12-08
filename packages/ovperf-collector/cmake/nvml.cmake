# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Share the exact source/hash pin with the setuptools build. The header is
# private build input, never an installed SDK header or a runtime dependency.
file(READ "${CMAKE_CURRENT_LIST_DIR}/../tools/nvml_header.json" nvml_pin)
foreach(key url archive_sha256 member header_sha256)
    string(JSON nvml_${key} GET "${nvml_pin}" ${key})
endforeach()
set(OVPC_NVML_INCLUDE_DIR "$ENV{OVPC_NVML_INCLUDE_DIR}" CACHE PATH "Directory containing the pinned official nvml.h (offline builds)")
if(NOT OVPC_NVML_INCLUDE_DIR)
    set(nvml_build "${CMAKE_CURRENT_BINARY_DIR}/nvml")
    get_filename_component(nvml_member_dir "${nvml_member}" DIRECTORY)
    set(OVPC_NVML_INCLUDE_DIR "${nvml_build}/${nvml_member_dir}")
    if(NOT EXISTS "${OVPC_NVML_INCLUDE_DIR}/nvml.h")
        file(MAKE_DIRECTORY "${nvml_build}")
        file(DOWNLOAD "${nvml_url}" "${nvml_build}/header.tar.xz"
            EXPECTED_HASH "SHA256=${nvml_archive_sha256}" TLS_VERIFY ON TIMEOUT 60)
        file(ARCHIVE_EXTRACT INPUT "${nvml_build}/header.tar.xz"
            DESTINATION "${nvml_build}" PATTERNS "${nvml_member}")
        file(REMOVE "${nvml_build}/header.tar.xz")
    endif()
endif()
file(SHA256 "${OVPC_NVML_INCLUDE_DIR}/nvml.h" nvml_actual_sha256)
if(NOT nvml_actual_sha256 STREQUAL nvml_header_sha256)
    message(FATAL_ERROR "OVPC_NVML_INCLUDE_DIR must contain the pinned, unmodified nvml.h")
endif()
