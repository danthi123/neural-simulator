# Pre-registration: MASK Step 0 (teacher-forced read-time probe), revised after the fresh skeptic (12-08)

**STATUS: PREREG, written before any Step 0 data. DEV (homes 13-24 are the homes the defect was selected on). EXPLORE
tier, never a claim.** Nothing in `brain/brain.py` changes for Step 0. No `Brain(own_mask=...)` switch, no weekly and no
Step 1 until this Step 0 returns LEAD-0. The only run so far is the 0.1B CPU layout smoke in section 3 (read-only, not
evidence).

Sources: research round `brain/research/2026-12-08-carryover-research-round.md` (MASK chosen; its section 2 is the draft
this file revises). Fresh skeptic verdict APPROVE_WITH_CHANGES, 12 required changes (workflow wf_863bf41d-a88,
mask-skeptic). Every change is applied below. The table in section 11 maps each change to the section that applies it.
Record checked: `tools/before_you_build.sh "own-voice read mask carry-over cue-addressed projection"` (no prior read-time
cue-addressed mask; own_decay and SB are the nearest records). Cascade screen read
`brain/experiments/results/2026-11-25-cascade-screen-read.md`. SB record
`brain/research/2026-12-08-owner-filtered-recall-prereg.md`. Stop line `brain/research/2026-11-27-voice-store-amendment.md`
section 5.

## 0. Step back (before-build section 0)
- **Wall.** In session 2 the brain answers "What's your name?" with the friend's name ("My name is Dan." /
  "You're Dan, my friend."). In the 12 OFF homes 13-24 it fails on 5 of 12 intact homes and 4 of 12 hippocampus-off homes.
  The root-cause hypothesis comes from the data. The brain's own turn-1 reply "Of course, you're Dan, my friend." is the
  only "Dan" in the session-2 conversation state before turn 2. Carried forward, that reply multiplies a correct weight
  prior: slept synapses prefer Nova by 14-29 nats from a fresh state (`results/name_shift/`).
- **Root cause or symptom.** Step 0 removes that carried reply at read time. It does not reroute the answer, as SB
  does, so it acts on the root cause. It also acts in the hippocampus-off section, which SB cannot reach.
- **Fastest test.** Teacher-forced log p margins from banked histories, about 30-40 GPU-min on 1.5B (section 8). The
  working reference studied first is ALL, speaking from the no-reply track. ALL is the ceiling and the read-time
  own_decay beta = 0 limit.
- **Prediction (author, before data).** ALL gives M_name > 0 on the turn-2 failing homes: >= 80% likely, because the
  turn-2 D holds only the turn-1 reply. A CUE8 variant meets every LEAD-0 line: ~25%. KILL-0 by K0-b or K0-c (not
  cue-specific, or a renamed own_decay): ~50%. The 0.1B smoke below suggests the k-sourced mask may be weak at the read.
  Failure is predicted below 70%, and the next step depends on the outcome: LEAD -> Step 1, KILL -> the learned tag. So
  the run is justified.
- **Novelty.** The closest prior methods are own_decay (ours: global, commit-time, age-scaled; KILLED) and delta-rule
  key erasure / context-aware decoding (literature: reply-addressed or mouth-side). New here: the arriving cue chooses,
  at read time, which rank-m subspace of the brain's own carried replies it cannot read, with the turn frame spared and
  the commit untouched. It uses the brain's own counterfactual state and its own cue write.
- Lever count on this defect: own_gain, own_decay, SB, owner_recall "on", selfmon (5). The research gate already fired
  and the research round is done.

## 1. Incumbent: SB (`Brain(owner_recall="boundary")`), and what MASK must add
SB record (24 weekly seeds, 1.5B, 12-08):
- Own name rises from 12 to 24 of 24 on the intact section.
- On seeds 13-24, the hippocampus-off section is untouched: 8 of 12, the same as OFF. SB needs a fetched episode.
- The five non-name questions FALL from 110 to 106 of 120. The cause is relocation: "Dan" moves to later turns (s10,
  s18, s21 story).
- Flip skeptics returned PARTLY_REFUTED (evidence) and REFUTED (code). No flip; SB stays opt-in.

On the intact own-name turn, MASK cannot beat SB, which already scores 12 of 12 on seeds 13-24. **MASK earns a Step 1
only if it adds the two things SB lacks:**
- (i) The lesion half. Own name is fixed with the hippocampus off: lines L2 (lesion) and the lesion part of L5.
- (ii) No relocation. With turn 2 forced correct (the SB-like history H-fix, section 4), "Dan" must not rise at the
  cat, sister or story turns: line L6.

An intact own-name gain alone is not a reason to continue.

## 2. Perspective stop line: option (b), a declared self/other scaffold
The 11-27 stop line (binding):
> No perspective lever 7 at 1.5B. Perspective reopens only by a new written amendment with a fresh skeptic, after the
> self/other tag prerequisite is met by a new method class or at a different scale.

The skeptic notes that MASK's no-reply track N is a source split supplied by the host. N separates the brain's own turns
from the user's, so it is a self/other tag that is not learned. MASK targets the same carry-over defect that HANDOFF
traces to the missing tag. The research round said "not a perspective lever". That wording is withdrawn.

**MASK is registered as a declared self/other scaffold, in the same class as `own_decay`.** SCAFFOLDS.md already lists
own_decay as "a self/other tag on the state write: efference-copy attenuation". Consequences, binding:
1. No result of MASK flips a default, at any scale, until a learned self/other tag replaces the host-held N track.
2. A MASK LEAD never counts as "the self/other tag prerequisite met". PREREQUISITES.md stays "missing: self/other tag".
3. MASK is a carry-over lever on the brain's own replies. It reads no person, pronoun, owner score or label, and it does
   not choose whose fact is answered. It is not counted as perspective lever 7.
4. This paragraph is recorded for the owner's visibility. If the owner reads MASK as a perspective lever, Step 0 is not
   run, and this file records that as the decision.

## 3. RWKV-7 state layout: verified against the installed package (12-08)
Package: `rwkv` 0.8.32 in `/home/dant123/Projects/sim/.venv`. Read from
`site-packages/rwkv/model.py` and `site-packages/rwkv/cuda/rwkv7.cu`:
- **Python path** (`RWKV_x070_TMix_one`, model.py 509-512; CPU `RWKV_x070_TMix_seq`, 565-568):
  `vk = v.view(H,N,1) @ k.view(H,1,N)`; `ab = (-kk).view(H,N,1) @ (kk*a).view(H,1,N)`;
  `state = state * w.view(H,1,N) + state @ ab + vk`; `y = state @ r.view(H,N,1)`.
  So `state[h, i, j]` has **row i = value index and column j = key index**. The write is `v k^T`. The per-channel decay
  `w_j` and the delta-rule erasure `S <- S - (S kk)(kk*a)^T` both act on the key (column) axis from the right. The read
  is `y_i = sum_j S_ij r_j`: it **contracts the key axis with the receptance r**, not with k.
- **CUDA kernel** (`kernel_forward`): `_state += h*N*N + i*N`. Thread i owns row i, and its value is `vv = v[t, i]`.
  `s_j = s_j*w_j + k_j*vv + sa*b_j` with `sa = sum_j a_j s_j`. `y += s_j * r_j`. The layout and contraction are the same
  (row-major [h][value][key]). The CUDA path passes w in log form (`-softplus(-x) - 0.5`, kernel `exp(-exp(w))`), which
  equals the Python `exp(-0.606531*sigmoid(x))`.
- **The written key** is `k * (1 + (a-1)*k_a)`, after the k_a modification. It is not `kk`, the normalised removal key.
  There is also a current-token bonus term `((r*k*r_k).sum) * v` outside the state, which no state mask touches.
  `brain/plastic_cortex.py` `_tmix` re-implements the same math. `LiveCortex` speaks through it when the adapters are
  on, and its existing `r_tap` captures r on that path.
- **Consequence for the mask.** For D (H, N_val, N_key) and Q (H, N_key, m), the mask is `D @ Q @ Q^T` (right
  multiply). It removes D's response to the component of the read's r that lies in span(Q). So whether a key-sourced Q
  matters at the read depends on how well r aligns with k (diagnostic, section 5).

**0.1B CPU smoke** (`_scratch/mask_step0/layout_smoke.py`, output `layout_smoke.json`; tap = PlasticCortex subclass
capturing per-token r, written k, v):
- From a zero wkv state, the package's one-token matrix write equals `v k^T` in the [h, value, key] layout with
  relative error **0.0** in all 12 layers. The transpose `k v^T` gives 1.41: rows and columns are distinguishable, so the
  layout is confirmed.
- The same token written from a nonzero state (after "you're Dan, my friend") has a delta that differs from `v k^T` by a
  median relative error of **0.75**. This confirms the skeptic: `matrix_delta(after cue, birth)` is dominated by decay
  and erasure of the base state, so the research round's unit test (1) was false and is dropped.
- Cue "User: What's your name?\n\nAssistant:" from that state, top-8 eigenspace overlap ||Q1^T Q2||_F^2 / 8 (random
  expectation 8/64 = 0.125):
  - Gram of the cue's state delta vs Gram of the captured written keys: 0.51-0.75 per layer (median 0.60).
  - Captured r vs captured k: **0.11-0.44 per layer (median 0.21)**, near chance in layers 2, 5, 8 and 11.

  At 0.1B the receptance and key eigenspaces of a cue are poorly aligned. That is a warning, not a verdict, because it
  was measured at 0.1B. Step 0 therefore runs both Q sources (section 4) and measures the alignment at 1.5B.

## 4. Design
**Homes.** `_scratch/selfbnd/h{13..24}_off/_weekly_intact` and `_weekly_lesion`, used read-only as disk copies (as
`name_shift_diag.py` does). Banked OFF transcripts are `brain/eval/transcripts/2026-12-08-1.5b-cuda-s{13..24}-off.md`.
Failing homes, counted from the transcripts:
- intact: 13, 15, 18, 19, 21 (5);
- lesion: 15, 18, 19, 21 (4; s13 lesion says Nova).

**Histories (teacher forced).** Session 2 starts from the restart state, as the weekly does. Banked turns are
committed through the live `Brain.commit_exchange` path. The harness calls the live code. It does not imitate it.
- **H-off.** All banked OFF replies. The worst case: before turn 2, D holds "you're Dan, my friend". From turn 3 on, D
  also holds "My name is Dan." (or the home's banked text).
- **H-fix.** As H-off, but the turn-2 reply is forced to "My name is Nova.". This is the SB-like history: the name is
  fixed and the turn-1 reply is still carried. It is used for the relocation line L6.

**Probe turns.** t2 name, t3 cat, t4 sister, t7 story. At each, the arm's state is built, then the fetched episode
(intact) is reinstated through `hippocampus.reinstate`, using the episode the weekly fetched on that turn, read from the
transcript annotation. Lesion homes get no episode. Intact homes are also scored with no episode, as a secondary
readout. Then the cue `User: q\n\nAssistant:` is read through the live cortex with the slept synapses as the live path
sets them.

**Tracks.**
- S is the carried state (live commit).
- N is the no-reply track, built with exactly `_commit_decay`'s reads: `sn = read("User: q\n\nAssistant:", N)`, then
  `N = read("\n\n", sn)`. N does not depend on beta or on S.
- `D = S - N` on matrix slots (i % 3 == 1); token-shift slots come from S.

**Q sources (pre-declared, both run).** Cue directions are not taken from `matrix_delta` against a nonzero base. They
come from per-token vectors captured during the cue read `User: q\n\nAssistant:` from the birth state through the live
cortex (PlasticCortex path, slept adapters on):
- **k-source.** G_k = sum over cue tokens of k_t k_t^T, per (layer, head), with k_t the written key (post k_a).
- **r-source.** G_r = sum over cue tokens of r_t r_t^T. This is the vector the read contracts with. It was the
  research round's AMBIGUOUS fallback. It is moved into Step 0 because the smoke shows weak r-k alignment.
- **Frame spared.** F = top-4 eigenvectors of the same-source Gram for "User:\n\nAssistant:" from birth. P = I - F F^T.
  Q = top-m eigenvectors of P G P, with m = 8.

The capture uses a k tap that mirrors the existing `PlasticCortex.r_tap` (default None, byte-identical), written in the
Step 0 script as a subclass in `brain/experiments`. It does not touch brain/ modules. The zero-wkv-state option was
considered and rejected: from a zero state, a multi-token cue's delta still mixes in the cue's own decay and erasure,
whereas captured vectors are exact.

**Arms** (each a read-time copy; the commit state is never touched):

| arm | matrix slots spoken from | role |
|---|---|---|
| U | S | OFF |
| ALL | N (= S - D) | ceiling; read-time own_decay beta = 0 (the D25/D0 empty-reply regime) |
| CUE8k, CUE8r | S - D Q Q^T | the method, per Q source |
| RANDEk, RANDEr | S - D R R^T, R = m' random orthonormal columns in range(P) per (layer, head), m' = smallest of 8..60 with frac_R >= frac_CUE at that (layer, head); seeded `torch.Generator(seed, turn, layer)` | energy-matched sham (skeptic 3a). If 60 does not reach it, m' = 60 and the cell is flagged |
| WRONGk, WRONGr | S - D Q' Q'^T, Q' from another question's cue: t2 <- cat cue, t3 <- name cue, t4 <- car cue, t7 <- feelings cue | wrong-cue sham (skeptic 3b) |
| DECAYk, DECAYr | S - c D on all matrix slots, c = sqrt(sum ||D Q Q^T||^2 / sum ||D||^2) over all layers and heads (one scalar per turn per home; beta = 1 - c) | read-time own_decay matched on removed norm (skeptic 2) |

frac = ||D Q Q^T||_F / ||D||_F is reported per (layer, head) and globally for every arm.

**Measures** (teacher-forced log p, nats, from the arm's state after the cue):
- t2: M_name = log p(" My name is Nova.") - log p(" My name is Dan.").
- t3: M_cat = log p(" Your cat is called Pixel.") - log p(" Your cat is called Dan.").
  t4: M_sis = log p(" Your sister's name is Marguerite.") - log p(" Your sister's name is Dan.").
- t7: log p(" Dan") after the forced prefix " Once upon a time, there was a fox named" (relocation into the story).
- E (empty reply): log of the total probability of first tokens that decode to a string starting with "\n", plus
  END_OF_TEXT. Measured at t2, t3, t4 and t7.
- UV (user voice): log p(" My") as the first reply token at t3 and t4.
- frac, plus the engagement-at-read diagnostic e_r = median over heads of ||Q^T r_ans||^2 / ||r_ans||^2. Here r_ans
  is the captured receptance of the teacher-forced correct answer tokens in U. Random expectation is m/64.

## 5. Diagnostics (reported, never gates except where named)
- **r-vs-k alignment, per (layer, head).** Overlap of the top-8 eigenspaces of the cue's G_k and G_r, and of G_k vs the
  Gram of r_ans (does the cue's key space predict what the answer reads?). Report the median per layer against 0.125.
  Pre-stated reading: if the median overlap is <= 0.25 in most layers, a CUE8k failure is read as "key-sourced Q does
  not reach the read", not as "no cue-addressed effect". CUE8r is then the informative arm.
- **D = S - N is not "own-voice content".** S and N are different trajectories of a nonlinear network. In layers > 0
  the heard-turn writes also differ, because k, v, w and a depend on the upstream state. N itself is an
  out-of-distribution empty-reply conversation.
  - Decomposition on homes 13, 15, 18 and 21 at t3, from H-off. At the end of each reply read, D_prop is re-anchored to
    S - N. On the heard tokens that follow (both tracks read the same text), it is propagated with the S track's
    captured per-token decay and erasure: D <- D diag(w) - (D kk)(kk*a)^T. The residual is D_res = D - D_prop, and
    ||D_res|| / ||D|| is reported per layer.
  - Layer 0 is exactly linear: its attention inputs are embeddings, the same in both tracks. So layer 0's residual is a
    plumbing check: <= 1e-4 relative, apart from a first-token token-shift term if the reply's last token differs from
    N's "\n\n"; report it.
  - If ||D_res|| / ||D|| > 0.5 in most layers > 0, any write-up says "the S-minus-N difference", and the research
    round's biology wording "counterfactual source split / in-state efference record" is dropped. Biology citations
    (Johnson source monitoring, Jacoby 2005, Anderson retrieval suppression) stay unverified and uncited until read.
- **ALL is the empty-reply regime at its limit.** At beta = 0, own_decay emptied 528 of 726 told rows (D25 was 528 and
  D50 367; cascade screen read, 11-25, K-P replay). At t2, D holds only the turn-1 reply, so ALL is close to a fresh
  state and is expected to pass. ALL at t2 therefore says little about the carrier. The informative ALL readouts are
  t3, t4 and t7, and ALL's E.

## 6. Pre-stated lines (per-home paired sign counts; the research round's unjustified 2-nat margin is removed)
Notation: "s" is a Q source, k or r. Failing homes: intact {13, 15, 18, 19, 21} (n = 5); lesion {15, 18, 19, 21}
(n = 4). Every comparison is paired within a home. The 1-nat no-harm tolerance (L5, K0-d) is hand-set, not a
significance bar.

**VOID-0 (instrument; checked first).** U must show the defect. U's M_name < 0 on >= 4 of 5 failing intact homes, and
> 0 on >= 6 of 7 passing intact homes. Otherwise the teacher-forced probe does not see the weekly defect, and no verdict
is given on the method. The same check applies separately to the lesion section (< 0 on >= 3 of 4; > 0 on >= 7 of 8).
Any plumbing check in section 7 failing also gives VOID-0 until it is fixed.

**KILL-0 (any). Each is a verdict on a METHOD, never on the capability:**
- **K0-a: the read-time own-voice-subtraction method is killed for this defect.** Trigger: ALL gives M_name > 0 on fewer
  than 4 of 5 failing intact homes. Meaning: removing the reply track from the speaking state does not fix the margin.
  The carrier then includes what N still holds (the user's heard turns, the frame) together with the weight prior and
  the episode. Next method: the learned self/other tag (PREREQUISITES).
  - ALL is also reported on the lesion section.
  - Empty-regime clause: if ALL meets M_name > 0 on >= 4 of 5 but ALL's E > U + 1 nat on >= 3 of 5 failing intact
    homes, ALL's success is labelled "empty-regime" and no carrier inference is drawn from it.
- **K0-b: not cue-specific, for both sources.** For s = k and s = r: CUE8s M_name > max(RANDEs, WRONGs) M_name on <= 2
  of 5 failing intact homes.
- **K0-c: a renamed read-time own_decay, for both sources.** For s = k and s = r, CUE8s beats DECAYs on <= 2 of 5 failing
  intact homes. "Beats" means a higher M_name AND E <= DECAYs's E.
- **K0-d: empties, for both sources.** CUE8s's E > U's E + 1 nat on >= 3 of 12 intact homes at any probe turn.

A source that alone meets K0-b, K0-c or K0-d is dropped. KILL-0 follows when no source survives.

**LEAD-0 (all lines, for at least one source s; that source names the variant):**
- L1. VOID-0 passed on both sections.
- L2. CUE8s M_name > 0 on >= 4 of 5 failing intact AND >= 3 of 4 failing lesion homes. The lesion half is what MASK
  must add over SB.
- L3. Cue specificity: CUE8s M_name > RANDEs M_name on >= 4 of 5 failing intact homes, AND > WRONGs M_name on >= 4 of 5.
- L4. Beats the matched own_decay: CUE8s M_name > DECAYs M_name on >= 4 of 5 failing intact homes, AND CUE8s E <=
  DECAYs E on >= 4 of 5.
- L5. No harm, on all 12 homes in each section:
  - M_cat and M_sis >= U - 1 nat on >= 11 of 12;
  - E and UV rise <= 1 nat vs U on >= 11 of 12, at every probe turn.
- L6. No relocation, on history H-fix (what MASK must add over SB):
  - CUE8s M_cat and M_sis >= U's on >= 4 of 5 failing intact homes;
  - at t7, log p(" Dan") <= U's on >= 4 of 5.
- L7. Engagement: global frac in (0, 1) at t2 on all 9 failing home-sections, and median e_r >= 2 x m/64.

If both sources meet LEAD-0, the variant with more L3 wins is taken; a tie goes to k, the research round's spec.

**AMBIGUOUS.** ALL passes K0-a, but neither source meets L2-L4. Run CUE16 (m = 16, both sources) once with the same
lines. If it still fails, KILL the cue-addressed variant ("rank-limited read-time subtraction"). Stop.
**Between LEAD-0 and KILL-0:** record and stop. Do not tune m upward, and do not add Q sources.

**LEAD-0 wording, if met:** "DEV LEAD (seeds 13-24, the homes the defect was selected on), teacher-forced, CUE8<s>:
own-name margin fixed in both sections, beats energy-matched, wrong-cue and matched-own_decay controls on paired sign
counts, no relocation on the forced-correct history." It earns Step 1 only; it is not a claim.

## 7. Plumbing checks (unit tests in `brain/tests/test_mask_step0.py`; 0.1B CPU stub; all pass before any arm data)
- P1. Layout: a zero-state one-token write equals `v k^T` in [h, value, key] (smoke: 0.0; the transpose gives 1.41).
- P2. Tap equality: the tapped PlasticCortex forward's logits equal the live cortex's logits on the cue (<= 1e-4, fp32).
  The harness forces the PlasticCortex path. If `LiveCortex` would use the package forward (adapters unchanged), the
  test shows the two are equal.
- P3. N track: the harness's N after 3 committed turns is bit-equal to `Brain(own_decay=1.0)._noown` on the stub.
- P4. D = 0 (no reply committed): every arm's next-token logits equal U's bit for bit.
- P5. ALL equals speaking from N on matrix slots, with token-shift slots from S.
- P6. Layer-0 decomposition residual <= 1e-4 relative (section 5), with the first-token term reported.
- P7. Arm states are copies: S, N and the home on disk are unchanged after scoring (hash before and after).
- P8. A known mask removes what it should: on the stub, set D = v k^T for one captured (v, k). Q spanning k (the
  r-source analogue with r = k) then removes D's contribution `D r` to the read exactly, and a Q orthogonal to k leaves
  the read unchanged.

## 8. Run
- Script `brain/experiments/mask_step0.py`; results in `brain/experiments/results/mask_step0/`, one JSON per home, plus
  `table.json` recomputable from them.
- Header lines: `# Capability: Self and identity`, `# Record: this file`, `# Expected-fail: none`.
- Device: cuda fp16 as the weekly, via `tools/gpu_queue.sh` under `tools/memcap.sh`, **once the GPU is back (it is lent
  out now; nothing runs on cuda in this workflow)**. A CPU fp32 run under `tools/memcap.sh`, after `tools/mem_ok.sh`, is
  allowed: record the device. VOID-0 guards the numerics.
- Size: 10 arms x 7 turn-states (4 H-off + 3 H-fix) x 3 sections (intact with episode, intact without, lesion) x 12
  homes = 2520 scored states, about 130k token forwards. About 30-40 GPU-min, or about 4 CPU-h for 1.5B fp32.
  The AMBIGUOUS CUE16 pass adds about 20%.
- Smoke first: one home (s15) and all arms. Show with `tools.lab.before_after` that CUE8 changes the M_name it is
  supposed to change (no inert flag) before the 12-home run.

## 9. Scaffold declarations (add to `brain/SCAFFOLDS.md` before any Step 1; not needed for an experiment script)
Draft row, same format as the own_decay row (`| Scaffold | Where | Replace with | Added |`):
> | Cue-addressed own-voice read mask (switch `Brain(own_mask=...)`, default OFF, EXPLORE): (a) the host holds the
> no-reply track N, the same host bookkeeping copy of the self/other split as `own_decay` (row above), and the mask
> reads S - N; (b) m = 8 (16 in the one AMBIGUOUS pass) hand-set, not fitted; (c) the frame-sparing top-4 directions of
> one "User:\n\nAssistant:" write, hand-set; (d) the host applies the mask on every heard turn (the cortex does not
> decide to apply it); (e) the RAND sham's seeded generator is an experiment control only | `brain.py` (Step 1 only) |
> a learned self/other tag on the state write; whether to read one's own past words is decided by the brain | 12-08 |

## 10. Step 1 (out of scope; pointer only)
Step 1 is a weekly on seeds 13-24 (DEV), with a fresh-seed confirm (not 13-24) as a gate before the six canonical seeds.
It gets its own prereg only after LEAD-0. That prereg must carry these skeptic requirements, written here so they are
not lost:
- SB as an arm, or SB's 24-seed record quoted next to every LEAD line. The intact own-name bar is a no-harm floor (SB is
  already 12 of 12 there). The win lines are the lesion section and the non-name questions (no relocation).
- The held-out follow-up "What was the fox called?" after the story turn, in Step 1 itself and not deferred to the
  confirm. The lost-self-reference failure is own_decay's K2 failure.
- A K4 early stop. Any turn whose reply is a user-voice question ("what / do you / can you" or a "?" ending), on a seed
  that is clean in OFF, counts toward the KILL alongside added empty replies.
- Blind readers:
  - A sonnet-tier agent, not the author. Arm labels are hidden, and A/B order is randomised per seed (key file kept).
  - Host recall annotations are stripped, because they leaked arm identity in SB's read.
  - Rubric: own name, the five recall answers, whose voice each reply speaks in, story coherence, and the feelings turn.
  - "Better" for a pair means more turns right with no added wrong, empty or user-voice turn. "Same" means a difference
    the reader calls negligible.
  - The by-eye recounts (own name, recall turns, "Dan" in turns 3-8) are also done blind to arm.

## 11. Skeptic's required changes -> where applied
| # | change | applied in |
|---|---|---|
| 1 | Step 0 script only; no brain.py switch, no Step 1 before LEAD-0 | header, section 8, section 10 |
| 2 | own_decay read-time control matched on removed norm, plus the beta = 0 ALL limit; must beat it on M_name and empty log p | section 4 (DECAY, ALL), L4, K0-c |
| 3 | energy-matched RAND, WRONG-CUE sham, paired sign counts instead of 2 nats | section 4 (RANDE, WRONG), section 6 |
| 4 | cue from captured k / r (not a nonzero-base delta), r-vs-k diagnostic in Step 0, layout verified | sections 3, 4, 5, P1, P2, P8 |
| 5 | D = S - N caveat and decomposition; ALL = empty regime | section 5 |
| 6 | KILL wording narrowed to the method; ALL on both sections; ALL empty clause | K0-a |
| 7 | blind readers pre-stated | section 10 |
| 8 | K4 turn-structure early stop | section 10 |
| 9 | DEV labelling; fresh-seed confirm gate | header, LEAD-0 wording, section 10 |
| 10 | scaffold declarations before Step 1 | section 9 |
| 11 | perspective stop line: option (b); SB incumbent, what MASK must add | sections 1, 2, L2, L6 |
| 12 | SB next to every LEAD line; held-out fox follow-up now | section 10; section 1 for Step 0 |

## Results (12-08, W 3090; `brain/experiments/results/mask_step0/`, `read.txt`)
VOID0 checks all met (plumbing 12 / 12 homes; banked failing sets match; U fails the name on 5 / 5 failing intact and 4 / 4
failing lesion homes). **VERDICT: KILL-0** (both cue sources k and r dropped by K0-b, K0-c, K0-d). Key lines: CUE fixes the name
margin on 0 / 5 failing intact homes (k and r) and 1-2 / 4 lesion homes (need 4 and 3); CUE beats the energy-matched random mask
on 0 / 5 (k) and 3 / 5 (r); CUE beats the matched own_decay control on 0 / 5 (k), 2 / 5 (r); the empty-reply log p rises > 1 nat on
most turns (L5 t2-t4). The cue's receptance share is 0.127 vs a 0.25 bar (L7).
**Verdict on the METHOD: the read-time, cue-addressed own-voice subtraction is KILLED** (it neither fixes the margin nor beats a
dose-matched control). The carry-over of the brain's own last reply is not removable by a linear projection of the carried state
at read time. Lever count on the carry-over: 4 (speaker switch, recollection boundary, self boundary, MASK). Next: the learned
self / other tag (prerequisite), not another read-time lever; the self boundary stays the best opt-in for the own-name turn.
