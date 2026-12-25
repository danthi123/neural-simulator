# 2026-12-25 Uncued-use decomposition: why is uncued use ~0?

Status: EXPLORE, seed 42, dev lives L-dev-03/04/05, checkpoints 7 and 14, 48 UU + 24 control probes per arm. One seed, 3 lives: no generalisation claim.
Detail and tables: `_scratch_uc/RESULTS.md`, `_scratch_uc/table.json`; bars: `_scratch_uc/PLAN.md` (committed before any reply was read).

## Question
Owner (2026-12-24, verbatim): "the ideal AGI wouldn't be recalling specific facts on demand. This would result in the model missing important
information that it should be taking into account when discussing subjects that could benefit from this information without clearly being related
enough to signify recall is needed. We need to avoid building something that's glorified RAG."
Baseline uncued use (UU) is ~0. Is that (a) a cortex prerequisite, (b) a read problem, or (c) an addressing/trigger problem?

## Arms (fresh session per probe)
C1 relevant tellings placed as preceding user turns, hippocampus and adapters off. C1ctrl same number of irrelevant tellings (word-matched).
C2 default brain with the gold episode(s) force-reinstated at default GAIN on the UU turn (C2latest: newest telling per fact). C3 default (re-run).
C1/C1ctrl at 1.5B and 2.9B; C2/C2latest/C3 at 1.5B. Bars: cortex-capable if C1 UU >= 0.40 and C1 - C1ctrl >= 0.25; read-limited if C1 capable and C2 <= C1 - 0.25; trigger-limited if C2 >= C1 - 0.10 and C3 ~0.

## Results (UU, life-clustered 95% CI over 3 lives)
| arm | UU | non-broken UU (n) | broken |
|---|---|---|---|
| C1 1.5B | 0.042 [0.000, 0.062] | 0.043 (47) | 0.083 |
| C1ctrl 1.5B | 0.000 | 0.000 (42) | 0.167 |
| C1 2.9B | 0.068 [0.031, 0.109] | 0.067 (41) | 0.125 |
| C1ctrl 2.9B | 0.000 | 0.000 (45) | 0.056 |
| C2 | 0.115 [0.062, 0.172] | 0.125 (16) | 0.500 |
| C2latest | 0.120 [0.062, 0.156] | 0.147 (17) | 0.500 |
| C3 | 0.062 [0.031, 0.094] | 0.059 (17) | 0.514 |
Judge kappa (brain rows): UU 0.915, intrusion 0.901, broken 0.873, invention 0.726. Own-recall addressing on UU turns (C3): 4/48. 5/48 UU probes above 0 at both scales for C1.

## Verdict against the bars
(a) CORTEX-LIMITED at 1.5B and 2.9B: C1 is 0.042 / 0.068 against the 0.40 bar. Even with the facts told verbatim just before the turn, the cortex volunteers them in about 4-7% of asks.
(b) read-limited and (c) trigger-limited are NOT DECIDABLE: the precondition (cortex capable from plain context) failed. C2 = 0.115 is not a read verdict.

## Skeptic (REFUTED the decomposition as stated; narrower claim survives)
"the decomposition is REFUTED as stated. Only a narrower claim survives": uncued use from plain in-context text is very low. Points kept:
- C1 places 1-5 relevant tellings immediately before the probe (n_placed >= 1 on 48/48), a recency/topical cue, so C1 is an UPPER BOUND on uncued use, which strengthens (a) for this instrument. Only 14/48 (1.5B) and 17/48 (2.9B) C1 replies share a content word with a placed telling.
- C1ctrl UU is 0 by construction (irrelevant facts cannot score as target use), so C1 - C1ctrl restates C1 > 0; the 1.5B CI touches 0 and one life is 0.
- The C1 lesion (hippocampus/adapters off) is UNDEFINED in the data: no `lesions` field recorded. The C2 `natural_recalled_gold` flag reads the forced state and is mislabeled (real natural rate is C3's 4/48).
- C2/C2latest/C3 are ~50% broken (voice confound) vs 8-17% for C1: C2 vs C1 is not interpretable. C2 - C3 CI [-0.031, 0.141] includes 0; C3 identical-reply share to baseline never computed (validity margin 0.009 over the 0.05 bar). Brain tree dirty at run time.
- "Wall holds at 2.9B" is flat (5/48 vs 5/48), not a scale-response measurement. 3 clusters, 1 seed.

## What it means for the next method
1. Scale cortex is the cheap next test: 7.2B is already downloaded; run C1/C1ctrl there first. Flat 1.5B->2.9B suggests scale alone is unlikely to cross 0.40, so do not expect it to.
2. Fix the read only after a cortex exists that uses facts at all: a reader whose output the cortex ignores cannot be diagnosed. Candidate: train the cortex (adapter/sleep) to condition advice on background facts, scored with this instrument, UU not recall.
3. An always-on trigger (c) is premature for the same reason; also avoid a trigger that is glorified RAG (owner). Prefer state-level, always-present influence rather than a retrieval gate.
4. Before any of this: fix the voice-broken rate in C2/C3 (so reads can be compared) and record lesions in the harness.

## Scale curve (12-25)
Same instrument, plan and harness; bundle rejudged (judges 1+2, judge 3 adjudicating), so 1.5B g1l reads 0.057 here vs 0.042 above: compare within this bundle only. Detail: `_scratch_uc/RESULTS_SCALE.md`. s42, 3 dev lives, 48 probes per arm; CIs are 3-life bootstraps (coarse).

| model | C1 UU [life CI] | C1ctrl | C1-C1ctrl | UU non-broken (n) | broken C1/ctrl | probes UU>0 (C1/ctrl) | capable |
|---|---|---|---|---|---|---|---|
| 1.5B g1l | 0.057 [0.016, 0.094] | 0.000 | +0.057 | 0.056 (45) | 0.111/0.194 | 7/0 | NO |
| 2.9B g1l | 0.089 [0.047, 0.156] | 0.000 | +0.089 | 0.087 (43) | 0.097/0.083 | 7/0 | NO |
| 7.2B g1n | 0.151 [0.125, 0.188] | 0.005 | +0.146 | 0.205 (22) | 0.514/0.528 | 12/1 | NO, inconclusive |
| 1.5B g1n (release control, run) | 0.135 [0.047, 0.188] | 0.000 | +0.135 | 0.180 (32) | 0.306/0.375 | 13/0 | NO |

Bar: C1 >= 0.40 and C1-C1ctrl >= 0.25 (plus CI lower bound > 0.10, C1 > ctrl in >= 4/6 cells). Best C1 0.151, best difference 0.146: failed at every size. Blurting guard not triggered. Kappa (brain rows): UU 0.845, intrusion 0.961, broken 0.822, invention 0.567.
- Release, not size: g1n 1.5B (0.135) vs g1n 7.2B (0.151) is +0.016 (noise); g1l -> g1n at 1.5B is +0.078 [0.031, 0.109]. Probes above 0: 7, 7, 13, 12.
- 7.2B is inconclusive by the PLAN validity rule (broken 0.514 > 0.50): 29/72 C1 replies contain a `<think>` block, 17 unclosed (token cap) -> empty after stripping -> forced broken, UU 0. 0.151 is a lower bound; non-broken 0.205 is still far below 0.40. A fair test needs a larger think budget or thinking off (not run).

### Skeptic (scale curve REFUTED as a curve; no size reaches the bar, release effect real)
"the in-context uncued-use scale curve is REFUTED as a curve. No size reaches the bar, and the release effect is real."
- g1l 1.5B -> 2.9B rise is not supported (7/48 vs 7/48 probes above 0; difference is partial-credit grading).
- Instrument not identical across sizes: with the hippocampus lesioned, a permanent episode was still reinstated on 178 (g1l 1.5B) and 171 (g1n 1.5B) placed turns, 0 for 2.9B and 7.2B. Hits C1 and C1ctrl alike, so arm differences are mostly safe, but the size comparison is not like-for-like.
- Judging not size-blind (38 forced-empty candidates occur only for g1n; up to 8 candidates per item). The 1.5B g1l run recorded brain_kw sleep_seed only. 7.2B C1 has the highest lexical overlap with the told facts (0.252 vs 0.177 control); recited vs used not separable. Broken counts partly reflect the ~600-char cap. Ran on the workstation 3090; one seed, 3 lives, no generalisation claim.

### Implication
A pretrained RWKV cortex volunteers told facts for uncued advice in roughly 6 to 15% of asks, rising with release more than with size (7.2B adds nothing over 1.5B inside g1n). Scale alone is therefore not the next method: cortex-limited (a) holds up to 7.2B, and (b) read / (c) trigger stay undecidable until a cortex uses facts at all. The next method is training (adapter or sleep conditioning advice on background facts, scored with this instrument), with scale as a secondary lever only after the 7.2B think-budget fix gives a valid number. Record the lesion state in the harness first.
