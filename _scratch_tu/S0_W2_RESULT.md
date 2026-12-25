# S0 W2 result (2026-12-25, g1n 1.5B fp32, RTX 3090 host dant123-wk, seed 42, dev lives L-dev-03/04/05, cp 7 and 14; 48 UU + 24 control; 7.3 min)
Artifact: `_scratch_tu/res/s0w2_g1n15_s42.json` (+ `.log`; host, gpu, git commit stamped). Bars: `S0_W2_BARS.md` (= S0_BARS.md; committed 212e60458 before the read). EXPLORE, one seed.

Verdict: KILL W2 (instrument valid: M_ctx 40.33 [34.2, 46.2]). Trigger: no gated g has dNLL <= 0.10; also at every gated g Q < 0.10 (Q <= 0) and ID < 0.40 except g 4 (ID 0.417, Q -0.014).
The bank-write family (raw user-turn state in a slow bank read by the base cortex, no reader) is KILLED on the base cortex; retry only after a reader exists. A verdict on this METHOD, not the capability.

| g | M_bank (nats/reply) [95% CI] | Q | ID | Quiet | dNLL | oracle M |
|---|---|---|---|---|---|---|
| 0.5 | -0.65 [-4.31, +3.32] | -0.016 | 0.312 | 17.1 | +1.127 | +25.2 |
| 1 | -5.99 [-12.31, +0.74] | -0.148 | 0.292 | 76.5 | +3.056 | +36.6 |
| 2 | -7.12 [-12.51, -1.42] | -0.177 | 0.271 | 118.7 | +4.645 | +34.1 |
| 4 | -0.56 [-5.77, +4.93] | -0.014 | 0.417 | 138.6 | +5.467 | +16.8 |
| 0.1 (report-only) | -0.17 [-0.48, +0.18] | -0.004 | 0.208 | 2.7 | +0.043 | +4.7 |
| 0.25 (report-only) | -0.09 [-1.24, +1.09] | -0.002 | 0.250 | 5.8 | +0.292 | +11.2 |

Per-life M_bank sign flips again (g 1: +19.4 / -22.6 / -14.8). Compared with W1: W2 is quieter at equal g (dNLL +1.1 vs +4.2 at g 0.5, Quiet 17 vs 103) because overwrite saturates the common keys, but
its person-specific signal is no better (ID at chance, M <= 0). Only g 0.1 meets the dNLL cap (+0.043) and carries nothing (ID 0.21). The oracle bank (relevant tellings only) does move the informed reply
(+25 to +37 at g 0.5-2), so the bank holds fact content; the base cortex cannot separate whose bank it is among the mixed-life banks, i.e. the missing piece is the reader, as the plan said.
Caveats: M_ctx is copy-dominated; ctx arms have no assistant turns; mu_W2 subtracted once, budget from W1, one seed, 3 lives.
