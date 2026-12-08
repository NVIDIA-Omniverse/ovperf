// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <ovperf_collector/regions.hpp>

// None of these names exists: disabled annotations must not evaluate, declare
// state, or reference their arguments, even without optimizer assistance.
OVPC_CATEGORY(globalCategory, missingCategoryName());

int disabledWork(int value)
{
    OVPC_CATEGORY(localCategory, missingCategoryName());
    OVPC_FUNCTION(localCategory, missingModes());
    OVPC_REGION(globalCategory, missingModes(), missingLabel());
    return value + 1;
}

#if !defined(OVPC_MIXED_TRANSLATION_UNITS)
int main()
{
    return disabledWork(41) == 42 ? 0 : 1;
}
#endif
