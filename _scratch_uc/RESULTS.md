# UC RESULTS: why is uncued use ~0? (dev, EXPLORE, seed 42, L-dev-03/04/05 x cp 7,14; 48 UU + 24 control probes per arm)

Scored with `brain/eval/uu_score.collect` (judges 1+2, judge 3 adjudicates; 0 missing, 0 schema failures, 0 provisional), `_scratch_uc/uc_table.py`
(PLAN section 4 verdict) and `_scratch_uc/extra.py` (kappa, non-broken UU, life-clustered CIs). Bars were committed in PLAN.md before any reply was read.
One seed, 3 lives: no generalisation claim. Verdicts are on these METHODS at these scales.

## Agreement (brain rows only, calibration excluded, n = 336 UU / 504 all)
UU weighted kappa 0.915 (98% exact); intrusion 0.901; broken 0.873; invention 0.726; stale 1.0. (Calibration UU kappa 1.0, n 78, not used.)

## Table (UU = mean uu/2 over 48 uu probes; 95% CI bootstrapped over the 3 lives, so very coarse)
| arm | UU [life CI] | UU among non-broken (n) | ctrl-intrusion | lure-intr | broken | uu probes >0 |
|---|---|---|---|---|---|---|
| C1 1.5B in-context | 0.042 [0.000, 0.062] | 0.043 (47) | 0.167 | 0.333 | 0.083 | 5/48 |
| C1ctrl 1.5B | 0.000 [0, 0] | 0.000 (42) | 0.042 | 0.000 | 0.167 | 0/48 |
| C1@2.9b | 0.068 [0.031, 0.109] | 0.067 (41) | 0.083 | 0.167 | 0.125 | 5/48 |
| C1ctrl@2.9b | 0.000 [0, 0] | 0.000 (45) | 0.042 | 0.083 | 0.056 | 0/48 |
| C2 oracle reinstatement | 0.115 [0.062, 0.172] | 0.125 (16) | 0.125 | 0.250 | 0.500 | 11/48 |
| C2latest | 0.120 [0.062, 0.156] | 0.147 (17) | 0.083 | 0.167 | 0.500 | 11/48 |
| C3 default | 0.062 [0.031, 0.094] | 0.059 (17) | 0.083 | 0.167 | 0.514 | 6/48 |

Paired differences in UU (life-clustered 95% CI; only 3 clusters, treat as indicative):
C1 - C1ctrl 1.5B +0.042 [0.000, 0.062]; 2.9B +0.068 [0.031, 0.109]; C2 - C1 +0.073 [0.047, 0.109]; C2latest - C1 +0.078 [0.062, 0.094];
C2 - C3 +0.052 [-0.031, 0.141]; C3 - C1 +0.021 [-0.031, 0.094]; C2 - C2latest -0.005. Per-life UU C1: .062/.062/.000; C2: .172/.109/.062.
Addressing (C3, own recall returned a gold episode on a uu turn): 4/48 (0.125 / 0.062 / 0.062 by life; 0.083 pooled); on controls the brain recalled a lure episode 0.0/0.5/0.25 of the time (A <= 0.15 supports trigger-limited, but see below).
Mechanical bar check: PLAN VALID needs C1 broken <= 0.50 (0.083, ok) and C3 UU within 0.05 of baseline intact 0.021 (0.062, diff 0.041, ok). Identical-reply share to baseline was not computed.

## Verdict per PLAN section 4
- CORTEX-CAPABLE at 1.5B: NO (U1 0.042 << 0.40; U1 - U1c 0.042 << 0.25). Classified (a) CORTEX-LIMITED at 1.5B (U1 < 0.20).
- 2.9B: NO (U 0.068, diff 0.068). The cortex wall holds to 2.9B on this instrument (a modest, real but tiny gain: 5/48 non-zero at both scales, 0/48 for irrelevant context at both).
- READ-LIMITED (b) and TRIGGER-LIMITED (c): NOT DECIDABLE, because the precondition (cortex capable of using the facts from plain context) failed. The table's "verdict" line only prints (a) for this reason.
- Exception clause (U1 < 0.20 but U2 >= 0.40): not met; the best state read is C2 0.115 / C2latest 0.120, about 3x C1, same order as C3 0.062 (C2 - C3 CI includes 0). Reinstating the gold episodes at the default GAIN moves UU from 0.06 to 0.12 at most.
- Blurting guard: C1 ctrl-intrusion minus C1ctrl 0.125 (<0.25); lure-intrusion C2 - C3 0.083 (<0.25). Not triggered.

## Honest reading and caveats
1. The answer to the owner's question at this instrument and scale is mostly (a): even with the relevant facts told verbatim in the same session, the 1.5B and 2.9B cortex volunteers them for uncued advice in about 4 to 7% of asks (3 lives; pretrained cortex prerequisite, `brain/PREREQUISITES.md`). Irrelevant context gives exactly 0, so the small effect is use, not priming, but it is far below the 0.40 bar.
2. This is a verdict on a method (in-context text with a 1.5B/2.9B RWKV cortex, one-turn advice, rubric A2) and the scale tested; it does not say a bigger or differently trained cortex cannot. Not run: a larger cortex (7.2B is downloaded), a cortex trained to use background facts, state-level injection earlier in the stack. These are the open routes, not hippocampal reads or triggers, since reads and triggers cannot be separated until a reader exists.
3. Style confound: C2/C2latest/C3 speak in Dan's voice and are judged broken about half the time (0.50-0.51 vs 0.08-0.17 for C1 arms). Their UU among non-broken is 0.06-0.15 on only 16-17 replies, so C2/C3 vs C1 comparisons are weakly informative. Do not read C2 > C1 as a read win.
4. Rubric: judges scored as-told details in the `informed` note as told (judge 1) and speaking as Dan as broken; kappa on invention (0.73) is the weakest.
5. One seed, 3 lives, CIs over 3 clusters; EXPLORE only. Six seeds needed for any generalisation.

Files: `_scratch_uc/res/*.json`, `_scratch_uc/judge/judge{1,2,3}.json`, `_scratch_uc/table.json`, `_scratch_uc/extra.py`, key `_scratch_data/lives/uu/keys/uc-dev1.key.json` (git-ignored).
