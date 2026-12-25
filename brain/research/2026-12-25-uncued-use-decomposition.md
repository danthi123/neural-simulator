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
