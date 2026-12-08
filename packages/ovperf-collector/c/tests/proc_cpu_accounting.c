/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
#include "../src/ovpc_proc.c"

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, #condition); return 1; \
} } while (0)

int main(void)
{
    static const struct { const char* fields; uint64_t busy, total; } cases[] = {
        {"50 0 0 50 0 0 0 0 50 0", 50, 100},
        {"0 50 0 50 0 0 0 0 0 50", 50, 100},
        {"10 20 30 40 50 60 70 80 5 10", 270, 360},
        {"10 20 30 40 50 60 70 80", 270, 360},
        {"10 20 30 40 50", 60, 150},
        {"0 0 0 0 0 0 0 0 0 0", 0, 0}
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; ++i)
    {
        uint64_t busy = 0, total = 0;
        char line[256];
        snprintf(line, sizeof line, "cpu %s\n", cases[i].fields);
        CHECK(proc_parse_system_cpu(line, &busy, &total));
        CHECK(busy == cases[i].busy && total == cases[i].total);
        CHECK(proc_cpu_line(cases[i].fields, &busy, &total));
        CHECK(busy == cases[i].busy && total == cases[i].total);
    }
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    CPU_SET(1, &allowed);
    CPU_SET(3, &allowed);
    uint64_t busy = 0, total = 0;
    CHECK(proc_parse_cpu_subset(
        "cpu 100 50 0 150 0 0 0 0 100 50\n"
        "cpu0 10 0 0 0 0 0 0 0 0 0\n"
        "cpu1 50 0 0 50 0 0 0 0 50 0\n"
        "cpu2 10 0 0 0 0 0 0 0 0 0\n"
        "cpu3 0 50 0 50 0 0 0 0 0 50\n", &allowed, &busy, &total));
    CHECK(busy == 100 && total == 200);
    CHECK(!proc_parse_system_cpu("cpu 1 2 3 4", &busy, &total));
    CHECK(!proc_cpu_line("1 2 3 4", &busy, &total));
    puts("Guest CPU time is counted once in aggregate and CPU subsets");
    return 0;
}
