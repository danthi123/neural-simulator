# S0 retry on the reader cortex (2026-12-25, host dant123-wk 3090, g1l-1.5B + reader _tu_reader_g1l15 merged (rank 8, 24 layers, fp32, rounding loss 7e-7), seed 42, dev lives 03/04/05, cp 7+14; 48 UU + 24 control probes; 7.4 min)
Same S0 bars (S0_BARS.md, unchanged), same script plus `--reader-path` (default off; mu/budget cache key suffixed with the reader sha). EXPLORE, one seed.
Artifact: `_scratch_tu/res/s0_g1l15_reader_s42.json` (+ .log). Note the previous S0 read was g1n-1.5B base; this one is the brain's own cortex (g1l) with the reader.

Verdict: KILL W1 again (instrument valid: M_ctx 42.7 nats [36.1, 48.6] >= 0.10; by life 43.9 / 34.0 / 50.0). Trigger: no gated g has dNLL <= 0.10; also at every gated g Q < 0.10 or ID < 0.40.

| g | M_bank [95% CI] | Q | ID | Quiet | dNLL | oracle M |
|---|---|---|---|---|---|---|
| 0.5 | +5.12 [-5.12, +14.88] | 0.120 | 0.354 | 95.4 | +3.699 | +47.2 |
| 1 | +2.24 [-6.35, +10.81] | 0.053 | 0.396 | 155.3 | +5.798 | +24.0 |
| 2 | -1.57 [-7.73, +4.73] | -0.037 | 0.312 | 166.5 | +6.449 | -16.1 |
| 4 | -2.74 [-9.54, +4.20] | -0.064 | 0.271 | 174.8 | +6.705 | -17.1 |
| 0.1 (report-only) | +2.59 [+0.81, +4.22] | 0.061 | 0.479 | 4.1 | +0.540 | +16.6 |
| 0.25 (report-only) | +6.05 [-0.30, +12.14] | 0.142 | 0.438 | 24.6 | +1.810 | +37.2 |

Reading: indistinguishable from the g1n base read (S0_RESULT.md); the reader does not make the W1 bank quiet or person-specific. Per PLAN.md the W2 variant was already tried (S0_W2_RESULT.md); the bank-write family stays killed on both cortices.
