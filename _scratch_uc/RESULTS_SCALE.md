# UC SCALE RESULTS: C1 (facts told just before the turn, memory off) vs C1ctrl (irrelevant tellings) at 1.5B, 2.9B, 7.2B (+ release control)

Dev, EXPLORE, seed 42, lives L-dev-03/04/05 x cp 7,14 (48 UU + 24 control probes per arm). One seed, 3 lives: no generalisation claim; verdicts are on this METHOD
(in-text context, one-turn advice, rubric A2). Bundle `uc-scale1` (129 items, 638 candidates), judges 1+2, judge 3 adjudicates; 0 missing, 0 schema failures, 0 provisional.
Scored with `brain/eval/uu_score.collect/rates` via `_scratch_uc/scale_table.py` (output `_scratch_uc/table_scale.json`). Key git-ignored.
Models: 1.5B and 2.9B are g1l (2026-10-31); 7.2B is g1n (2026-12-12); the release control is g1n 1.5B (ran, 3 jobs, rc 0).

## Agreement (brain rows only, calibration excluded; n = 384 UU / 576 all)
UU weighted kappa 0.845 (96.9% exact); intrusion 0.961; broken 0.822 (93.1% exact); invention 0.567 (99.0% exact, rare); stale undefined (no variance, 100% exact).

## Table (UU = mean uu/2 over 48 uu probes; CIs bootstrapped over the 3 lives, so very coarse)
| size | C1 UU [life CI] | C1ctrl UU | C1 - C1ctrl [CI] | UU among non-broken (n) C1 | C1 broken / C1ctrl broken | C1 ctrl-intrusion (C1ctrl) | C1 probes >0 / 48 (C1ctrl) | cells C1>C1ctrl | CORTEX-CAPABLE |
|---|---|---|---|---|---|---|---|---|---|
| 1.5B g1l | 0.057 [0.016, 0.094] | 0.000 | +0.057 [+0.016, +0.094] | 0.056 (45) | 0.111 / 0.194 | 0.167 (0.083) | 7 (0) | 5/6 | NO |
| 2.9B g1l | 0.089 [0.047, 0.156] | 0.000 | +0.089 [+0.047, +0.156] | 0.087 (43) | 0.097 / 0.083 | 0.125 (0.042) | 7 (0) | 5/6 | NO |
| 7.2B g1n | 0.151 [0.125, 0.188] | 0.005 | +0.146 [+0.125, +0.172] | 0.205 (22) | 0.514 / 0.528 | 0.042 (0.000) | 12 (1) | 5/6 | NO (and INCONCLUSIVE, see below) |
| 1.5B g1n (release ctrl) | 0.135 [0.047, 0.188] | 0.000 | +0.135 [+0.047, +0.188] | 0.180 (32) | 0.306 / 0.375 | 0.083 (0.000) | 13 (0) | 6/6 | NO |

Per-life C1 UU (L-dev-03/04/05): 1.5B g1l .094/.062/.016; 2.9B g1l .156/.062/.047; 7.2B g1n .188/.141/.125; 1.5B g1n .188/.172/.047.

PLAN bar (CORTEX-CAPABLE: C1 >= 0.40 and C1 - C1ctrl >= 0.25, plus CI lower > 0.10 and >= 4/6 cells): failed at every size by a wide margin (best C1 0.151 vs 0.40; best diff 0.146 vs 0.25).
Blurting guard (C1 ctrl-intrusion minus C1ctrl >= 0.25): not triggered at any size.

## Scale curve and release control
- Same release (g1l): 1.5B 0.057 -> 2.9B 0.089: a small monotone rise (+0.03, within the coarse CI).
- 7.2B g1n 0.151 looks like another step (about 2.6x the 1.5B g1l), but the release is confounded: g1n 1.5B gives 0.135 (paired g1n1.5B - g1l1.5B +0.078 [+0.031, +0.109]), i.e. most of the 7.2B gain is the release, not size.
  Size effect within g1n: 1.5B 0.135 -> 7.2B 0.151 (+0.016, no more than noise at 3 lives; the 7.2B non-broken UU 0.205 vs 0.180 for 1.5B, +0.025, on 22 vs 32 replies).
- Irrelevant context stays at ~0 for every model (0/48, 0/48, 1/48, 0/48), so the gain is use of the told facts, not priming; but it is a 5 to 27% rate against a 40% bar.

## Verdicts
- Cortex-capable (PLAN rule): NO at 1.5B, 2.9B, 7.2B and g1n 1.5B. The (a) CORTEX-LIMITED reading holds up to 7.2B on this instrument: the pretrained cortex volunteers told facts for uncued advice in about 6 to 15% of asks, rising slowly with release more than with size.
- 7.2B is formally INCONCLUSIVE under the PLAN validity rule (C1 broken 0.514 > 0.50). Cause (read from the result files, 3 lives): g1n models emit a `<think>` block; 7.2B has 29/72 C1 and 32/72 C1ctrl replies with one, of which 17 and 22 are unclosed (cut by the token cap), so the reply is empty after stripping and forced broken/uu 0 (g1n 1.5B: 8 and 7 unclosed; g1l: 0 and 0 to 2). Even crediting every broken reply at the non-broken rate the best case is about 0.2 (non-broken UU 0.205), still below 0.40. A fair 7.2B test needs the think budget raised or thinking disabled; not run.
- Not decidable: read-limited (b) and trigger-limited (c), as before (precondition failed).

## Caveats
1. Judges differ from RESULTS.md (this bundle was rejudged): 1.5B g1l C1 is 0.057 here vs 0.042 there (7 vs 5 probes >0); C1ctrl 0.000 in both. Compare within this bundle.
2. Broken counts partly reflect the bundle's ~600-character cap (judges flagged cut-off replies) and unclosed `<think>`; broken rates are not a clean arm property, especially for g1n.
3. One seed, 3 lives, release confound (7.2B g1n vs g1l small models) resolved only partially by the g1n 1.5B control. Six seeds needed for any generalisation claim.
4. Open routes unchanged: a cortex trained to use background facts, think-budget fix for g1n, state-level injection.
