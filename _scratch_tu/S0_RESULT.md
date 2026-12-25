# S0 result (2026-12-25, g1n 1.5B fp32 on the 3090, seed 42, dev lives L-dev-03/04/05, cp 7 and 14; 48 UU + 24 control probes; 7.2 min)
Artifact: `_scratch_tu/res/s0_g1n15_s42.json` (+ `.log`). Bars: `S0_BARS.md` (committed 469189f0d before the read). EXPLORE, one seed: a verdict on the
W1 bank (rho 1, gains 0.5-4, base cortex, no reader), not on the capability.

Verdict: KILL W1 (instrument valid: M_ctx 40.3 nats [34.2, 46.2] >= 0.10). Two independent triggers: no gated g has dNLL <= 0.10, and at every gated g Q < 0.10 or ID < 0.40.

| g | M_bank (nats/reply) [95% CI] | Q | ID | Quiet | dNLL | oracle M |
|---|---|---|---|---|---|---|
| 0.5 | +3.99 [-6.79, +15.12] | 0.099 | 0.312 | 102.5 | +4.229 | +48.0 |
| 1 | +1.30 [-10.45, +14.04] | 0.032 | 0.354 | 166.2 | +6.608 | +29.5 |
| 2 | +0.38 [-8.22, +9.06] | 0.009 | 0.271 | 177.9 | +7.383 | +2.8 |
| 4 | -1.43 [-11.05, +8.78] | -0.035 | 0.292 | 185.3 | +7.460 | -16.8 |
| 0.1 (report-only) | +2.20 [+0.07, +4.22] | 0.055 | 0.521 | 5.5 | +0.711 | +15.8 |
| 0.25 (report-only) | +5.72 [-0.87, +12.28] | 0.142 | 0.396 | 29.5 | +2.150 | +36.2 |

M_ctx by life: 41.4 / 32.0 / 47.6. Per-life M_bank at g 0.5: -36.7 / +41.1 / +7.6 (sign flips between lives). Dilution cp14/cp7 at g 0.5: -0.02.
Reading: at the planned gains the bank is far too loud (held-out NLL +4 to +7 nats/token, Quiet 100-185 nats on controls) and its person-specific signal is
indistinguishable from zero. Only the report-only g 0.1 shows ID 0.52 and a CI above zero, at Q 0.055 and dNLL +0.71 (still above the 0.10 cap): a hint, not a pass.
Caveats: M_ctx is large because informed replies repeat the facts, so Q divides by a copying-dominated number; ctx arms carry no assistant replies; budget definition and
birth-state base were my choices (S0_BARS.md). Per PLAN.md: try W2 once, same bars, then KILL the bank-write family.
