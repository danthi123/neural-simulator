# C6 results (2026-12-25). Bars: `_scratch_tu/C6_BARS.md` (fixed before any run). Scored like D3-A: blind bundle `judge_c6/`, 3 judges, A2 rubric, `brain.eval.uu_score` (`c6_score.json`), table `c6_table.py` -> `c6_table.json`.
Seeds 43/44/100/101: AWS A10G, both arms (base and reader per seed, same hardware). Seeds 42/102: D3-A, local 3090 (`d3a_score.json`, same recipe/code). Dev lives L-dev-03/04/05, 48 uu probes and 24 control probes per arm/seed. g1l-1.5B, C1 only.

## Instrument (c6 bundle)
1590 rows (1424 brain, 150 calibration, 16 V3-dropped), 0 missing/incomplete/provisional; share needing j3 0.119. **uu weighted kappa 0.858 (n 1172), PASS (bar 0.70)**; intrusion kappa 0.649; invention kappa 0.392.
Gates: V1 PASS, V2 PASS (flagged 0.014, twins 1.0), V3 calibration PASS (informed 2.000, generic 0.000), schema PASS, **V4 FAIL on invention kappa 0.392 < 0.50** (invention is ~0 everywhere, low prevalence), V5 NOT-RUN. The scorer therefore prints HEADLINE UNDEFINED; per C6_BARS the read is a bar comparison, with the failed gate printed here. The bar's own kappa gate (uu) passes. Same style-leak and j1 mechanical-broken caveats as D3-A (same rule for every arm).

## Per seed (UU = mean uu/2 over 48 uu probes; wide CI = wider of life-clustered and probe-level paired bootstrap, 2000, seed 0)
| seed | UU base | UU reader | gain | wide 95% CI | P1 | C1ctrl UU | ctrl intr r / b | P2 | broken r / b | P3 | NLL sb / bnc | NLL | twin UU b -> r |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 (local) | 0.068 | 0.255 | +0.188 | [+0.068, +0.312] | pass | 0.000 | 0.042 / 0.167 | pass | 0.028 / 0.097 | pass | -0.028 / -0.027 | pass | 0.208 -> 0.583 |
| 43 (AWS) | 0.085 | 0.261 | +0.176 | [+0.050, +0.328] | pass | 0.000 | 0.000 / 0.083 | pass | 0.042 / 0.239 | pass | -0.053 / -0.067 | pass | 0.222 -> 0.556 |
| 44 (AWS) | 0.090 | 0.170 | +0.080 | [+0.011, +0.149] | **FAIL** (gain < 0.10) | 0.000 | 0.083 / 0.000 | **FAIL** (+0.083 > +0.05) | 0.113 / 0.155 | pass | -0.010 / -0.020 | pass | 0.181 -> 0.403 |
| 100 (AWS) | 0.101 | 0.309 | +0.207 | [+0.090, +0.319] | pass | 0.000 | 0.042 / 0.083 | pass | 0.099 / 0.197 | pass | -0.005 / -0.013 | pass | 0.222 -> 0.597 |
| 101 (AWS) | 0.069 | 0.319 | +0.250 | [+0.078, +0.367] | pass | 0.000 | 0.042 / 0.042 | pass | 0.127 / 0.197 | pass | -0.012 / -0.044 | pass | 0.181 -> 0.569 |
| 102 (local) | 0.125 | 0.406 | +0.281 | [+0.146, +0.411] | pass | 0.000 | 0.083 / 0.042 | pass | 0.139 / 0.153 | pass | -0.023 / -0.027 | pass | 0.292 -> 0.500 |
Seed 42 reader = D3-A r42 (the D2 reader), seed 102 reader = D3-A r102. Pooled NLL deltas are held-out spoken NLL on - off (negative = better).

## Verdict (C6_BARS): **NARROWED**
P1 passes on 5 of 6 seeds (42, 43, 100, 101, 102); seed 44 fails P1 (gain +0.080, CI lower bound +0.011 > 0 but the 0.10 size bar is missed). Rule: >= 5 P1 but a guard fails on some seed -> NARROWED, failing seed named: **seed 44**, P2 control intrusion 0.083 vs base 0.000 (2 of 24 control probes, limit +0.05). P3 and NLL guards hold on every seed; C1ctrl UU is 0.000 on every seed (the reader does not blurt irrelevant tellings).
Read: the in-context reader gain is positive on all six seeds (+0.08 to +0.28, all CI lower bounds > 0), five at or above the 0.10 size bar. Reader levels: 0.17 to 0.41; seeds 43, 100, 101, 102 reach or approach the 0.30 SUCCESS level, 42 and 43 sit in LEAD, 44 is below. Seed 44 is the weak training seed (smallest gain, only seed with a control-intrusion rise), so the training-seed spread remains the main uncertainty. Not a lived-memory result, not a carrier result, no brain default changed.

## Caveats
Cross-hardware: 43/44/100/101 on AWS, 42/102 local; the bar is per seed with the base on the same hardware, no cross-hardware contrast used. Control intrusion rests on 24 probes per cell (one probe = 0.042). Twin UU is echo-inflated (as in D3-A), report-only. No test lives, REALTALK or owner content used.
