/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */

/* Exercise the real verdict without sampling hardware or timing a workload. */
#define main benchmark_main
#include "../../bench/overhead.c"
#undef main

static int check_recorded_blocks(void)
{
    /* Block medians recorded on a host whose speed changed and on a quiet host.
     * Each case must reproduce its recorded delta and noise and pass the gate. */
    const struct
    {
        double off[BLOCKS], on[BLOCKS], control[BLOCKS];
        double delta, noise;
    } cases[] = {
        {{0.454334, 0.465243, 0.449189, 0.463212, 0.455571, 0.449523, 0.465347},
         {0.464413, 0.465007, 0.464190, 0.449000, 0.463960, 0.452812, 0.447647},
         {0.463217, 0.463561, 0.456495, 0.463283, 0.450578, 0.463429, 0.457185},
         0.7316644532, 1.6264868463},
        {{0.343789, 0.343739, 0.343359, 0.343308, 0.343609, 0.343349, 0.343529},
         {0.344149, 0.344429, 0.344239, 0.344528, 0.344379, 0.343889, 0.344429},
         {0.343568, 0.343889, 0.343269, 0.343459, 0.343429, 0.343178, 0.343329},
         0.2240919184, 0.0498035527},
    };
    for (size_t c = 0; c < sizeof cases / sizeof *cases; ++c)
    {
        const block_change change = compare_blocks(cases[c].off, cases[c].on, cases[c].control);
        if (fabs(change.delta_pct - cases[c].delta) > 1e-8 ||
            fabs(change.noise_pct - cases[c].noise) > 1e-8 ||
            overhead_verdict(change.delta_pct, 0.0, 0.0, change.noise_pct, 0.0, 0.0) != 0)
        {
            fprintf(stderr, "recorded case %zu: delta %.10f noise %.10f\n",
                    c, change.delta_pct, change.noise_pct);
            return 1;
        }
    }
    return 0;
}

static int check_block_comparison(void)
{
    /* Shared block drift plus one disturbed ON block must not move the
     * estimate for the other six pairs. Independent arm medians report 7.7%. */
    const double off[BLOCKS] = {100, 110, 120, 130, 140, 150, 160};
    const double disturbed[BLOCKS] = {100, 110, 120, 140, 140, 150, 160};
    const block_change unchanged = compare_blocks(off, disturbed, off);
    if (fabs(unchanged.delta_pct) > 1e-9 || unchanged.noise_pct != 0.0)
    {
        fprintf(stderr, "paired drift: expected 0%%, got %.6f%%\n", unchanged.delta_pct);
        return 1;
    }

    double on[BLOCKS], control[BLOCKS];
    const struct
    {
        double change, control_change;
        int metric, expected;
    } cases[] = {
        {0.5, 0.0, 0, 0},  /* Below the unchanged median budget. */
        {-2.0, 0.5, 0, 0}, /* Faster collection is not a regression. */
        {2.0, 0.0, 0, 1},  /* Real median regression, despite common drift. */
        {4.0, 0.0, 1, 1},  /* The 3% tail budget remains enforced. */
        {-2.0, 0.0, 2, 1}, /* Throughput loss has the opposite sign. */
        {2.0, 4.0, 0, 2},  /* A noisy control cannot produce a pass. */
        {5.0, 4.0, 0, 1},  /* A regression exceeding that control still fails. */
    };
    for (size_t c = 0; c < sizeof cases / sizeof *cases; ++c)
    {
        for (int b = 0; b < BLOCKS; ++b)
        {
            on[b] = off[b] * (1.0 + cases[c].change / 100.0);
            /* Opposing control changes must not cancel the measured noise. */
            const double direction = b % 2 == 0 ? 1.0 : -1.0;
            control[b] = off[b] * (1.0 + direction * cases[c].control_change / 100.0);
        }
        const block_change change = compare_blocks(off, on, control);
        const int metric = cases[c].metric;
        const int actual = overhead_verdict(metric == 0 ? change.delta_pct : 0.0,
                                           metric == 1 ? change.delta_pct : 0.0,
                                           metric == 2 ? -change.delta_pct : 0.0,
                                           change.noise_pct, 0.0, 0.0);
        if (fabs(change.delta_pct - cases[c].change) > 1e-9 ||
            fabs(change.noise_pct - cases[c].control_change) > 1e-9 ||
            actual != cases[c].expected)
        {
            fprintf(stderr, "paired case %zu: delta %.6f noise %.6f verdict %d\n",
                    c, change.delta_pct, change.noise_pct, actual);
            return 1;
        }
    }
    return 0;
}

int main(void)
{
    if (check_recorded_blocks() != 0 || check_block_comparison() != 0)
    {
        return 1;
    }
    const struct
    {
        double median, tail, loss, median_noise, tail_noise, throughput_noise;
        int expected;
    } cases[] = {
        {0.5, 2.8, 1.4, 0.0, 5.0, 1.96, 0},
        {0.5, 2.8, 1.4, 0.0, 5.0, 0.0, 1},
        {0.5, 2.8, 8.0, 0.0, 5.0, 1.96, 1},
        {0.5, 2.8, 2.0, 0.0, 5.0, 4.0, 2},
        {2.0, 2.8, 2.0, 0.0, 5.0, 4.0, 1},
        {0.5, 6.0, 2.0, 0.0, 5.0, 4.0, 1},
        {3.0, 0.0, 0.0, 4.0, 0.0, 0.0, 2},
        {5.0, 0.0, 0.0, 4.0, 0.0, 0.0, 1},
        /* A run recorded as failing must still be judged a failure. */
        {0.2702, 4.4311, 1.0624, 0.0931, 5.4779, 1.052220159183257, 1},
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; ++i)
    {
        const int actual = overhead_verdict(cases[i].median, cases[i].tail, cases[i].loss,
                                           cases[i].median_noise, cases[i].tail_noise,
                                           cases[i].throughput_noise);
        if (actual != cases[i].expected)
        {
            fprintf(stderr, "control case %zu: expected %d, got %d\n", i, cases[i].expected, actual);
            return 1;
        }
    }
    return 0;
}
