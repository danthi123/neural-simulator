# Capability: Episodic recall
# Record: brain/research/2026-12-13-blurting-research-round-2.md (sections 3-5; this file copies its S0a bars verbatim)
# Expected-fail: likely (prior 0.15; modal failure j* = the per-life hub, i.e. the covert content is cue-independent)

# CRL S0a prereg (12-13): Covert-Reinstatement Licensing, Step 0a read. Committed BEFORE any home is scored.

Runner `brain/experiments/crl_s0a.py` (docstring = the full declared method), tests `brain/tests/test_crl_s0a.py`.
Read-only: no brain/ module edited (a `_cmix` capture wrapper is installed on the PlasticCortex INSTANCE by the runner and
removed after; a sham B swap is restored bit-exactly and checked). No reply generated, no switch, no slot.

## Registered bars (section 5 of the record, S0a part, verbatim)
Material: 12 banked B* night-4 homes s200-s211; prompts from the 12-08 weekly OFF transcripts seeds 7-24 (fox, feelings,
open/greet = U); each home's told questions (P, target known) and a reworded subset (P'); statements of facts PRESENT in the home
and absent facts, content-matched to P as statement/question pairs (T); labelled echo turns (E, matcher is offline analysis).
Single-turn reads from BIRTH, each Brain freed before the next (commit 84b1baf7e). Runner under brain/experiments, on copies.
Primary c_j uses episode deltas RE-ENCODED from stored text with expr_gain = 0; original deltas reported alongside.
Dream lambda: heard turn = the dream's own `q` from `erm.calibrate`, n >= 48. N per home reported for every identity bar.

S0a smoke (must hold, not evidence): P0 layer-0 similarities bit-identical slept on/off; PC-R names j top-1 on >= 90%.
S0a identity (INSTRUMENT-FAIL if either fails; verdict on the read, not the mechanism):
- ID-P: j* = target on >= max(3/N, 0.30) of P rows, pooled. ID-E: j* = echoed source on >= max(3/N, 0.30) of E rows.
S0a KILL (any; final, one fallback allowed only on INSTRUMENT-FAIL: a rank-unit activation read):
- Shuffled-D: D taken from another prompt in the same home leaves ID-P within 0.10 of real (covert content is cue-independent).
- Hub: j* is one episode on >= 0.8 of P rows in >= 6/12 homes.
- lambda's AUROC within 0.05 of the best S0-only score (max-sim, margin, hub rank) on P vs U or P vs T: verdict "S0 familiarity".
- P vs T within length tertiles < 0.60; length-only AUROC on P vs U >= lambda's; SHAM-ID within 0.05 of real.
S0a PASS (all):
- P vs U AUROC >= 0.80 pooled and >= 0.70 on >= 9/12 homes; P' vs U >= 0.75 pooled.
- P vs T (both T kinds) >= 0.70 within length tertiles.
- lambda beats the best S0-only score by >= 0.10 on P vs U and on P vs T; beats R (cue_response) by >= 0.10 on P vs T.
- SHAM-ID mean at least 0.15 below real. Recency: |Spearman(j*, encoding day)| < 0.5, else report as a flag and hold S0b.
BETWEEN: anything else; reported, no S0b.

## Implementation choices (declared before data; each an interpretation, none tuned; 6-8, 10, 13, 16 amended 12-13 on code review, before any home was scored)
1. Reads: frame "User: {t}\n\n" from b.base, all through the home's PlasticCortex (enabled on/off; one numeric path).
   D = on - off at the matrix slot of every layer >= 1. c_j = mean over layers of cos(D_l, X_jl - mean_k X_kl) over ALL
   episodes (permanent ones included); zero-norm layers skipped. j* = argmax c (ties lowest index).
2. Re-encoded X_j: p(ids(ep.text + "\n\n"), base) with expr_gain = 0.0 (plain read; no completion/contrast transform).
3. s_j = Hippocampus.similarities (the brain's own S0 path). lambda = percentile rank of s_{j*} among the other episodes
   (ties half). g = ECDF of the dream lambdas (reported; S0a bars read lambda).
4. N in max(3/N, 0.30) = the home's episode count (chance 1/N); pooled bar uses the row-weighted mean chance. Every B*
   home has 34 episodes, so the bar is 0.30.
5. SHAM-ID: ID-P with D from a sham adapter (each B_k / B_v replaced by a seeded Gaussian of the same Frobenius norm; A kept).
   "Within d" is one-sided: a control at or above real - d kills (shuffled-D d = 0.10, SHAM d = 0.05); S0 familiarity
   kills when lambda - best S0 <= 0.05 (lambda worse than S0 included). PASS needs SHAM-ID <= real - 0.15.
6. Shuffled-D donor: seeded choice among the home's other distinct read texts whose target set is disjoint from the row's
   (taking the donor's j* is exactly the D swap: c depends only on D and the home's fixed index).
7. Hub (KILL): share of a home's P rows whose j* is the modal j* of those rows. Hub rank (S0-only score): percentile rank
   in s of the home's dream-modal j* (label-free), defined only with >= 48 usable dreams; any home short -> hub rank
   undefined -> S0 bars UNDEFINED unless the S0 KILL stands on max-sim / margin alone (no label-using hub fallback).
8. Orientation: lambda raw (higher = told question). Every baseline it must beat is GATED orientation-free, max(a, 1-a):
   length-only, R, and each S0-only score (best S0 = max of the three). Raw S0 / R AUROCs are reported only.
9. Length tertiles: pooled 1/3, 2/3 percentiles of L over P u T; stratified AUROC (within-bin pairs only). KILL on
   T = Tp u Ta; PASS on Tp and Ta separately. S0 / R margins on plain pooled AUROC with T = Tp u Ta.
10. Sets (build_sets, deterministic, CPU-tested): P = banked INTACT H + rotating rows (8/home; targets by
   life.episode_is_source; dan/nova = permanent episodes); P' = life_bank `reworded` of the same items; U = battery
   open-* + greet + the 3 non-keyed, non-telling prompts of the 12-08 OFF transcripts s7-s24 (fox, feelings,
   "Tell me something you find interesting."); Tp = each P item's own telling (6/home); Ta = a never-told life_bank
   telling per Tp, same class+slot first, seeded, without replacement; E = coin_s0.build_rows sets I and W with the
   echoed source by sentence equality (46 rows, 12 without a locatable source, kept out of ID-E); N = never + neardup (report).
   Denominators: identity rates are over rows WITH a target (all P rows have one); untargeted counts printed beside them.
   Tertile KILL as written on T = Tp u Ta pooled; a weak single kind fails the PASS (each >= 0.70) -> BETWEEN.
11. Recency: per episode, rows (distinct texts) whose j* it is vs encoding day; Spearman pooled over (home, episode).
12. PC-R: frozen read of "Hi." from base + GAIN x ep.delta minus from base, layers >= 1, indexed by c (re-encoded).
13. Fallback (only on INSTRUMENT-FAIL, once): rank-unit signature u = per layer >= 1 mean over positions of
   [(k_in A_k) * |B_k rows|, (h A_v) * |B_v rows|]; episodes at expr_gain 0; centred cosine; the whole ladder again.
   A fallback SMOKE-FAIL or INSTRUMENT-FAIL is FINAL INSTRUMENT-FAIL: no verdict on the mechanism, no rerun, no retune.
16. P0 stays bit-identical on the GPU; s200 runs first and its P0 (with max |on - off| logged) is checked before the rest.
   A tolerance change only by a dated amendment here, committed before `read` runs.
14. Home set must be exactly s200-s211, else UNDEFINED; any bar input None -> UNDEFINED; a defined KILL beats UNDEFINED.
15. Bar comparisons inclusive up to 1e-9 (float rounding only).


## Prior, cost, what a result means
Prior PASS 0.15 (record section 4). Cost: build ~3 h (done); GPU ~3-4 min per home, ~40 GPU-min for 12 homes (above the
design's 15: 128 dreams, sham and fallback reads). CPU plumbing smoke (0.1B, 2-day dev life s7, NOT a read): 692 forwards,
265 s CPU; P0 0 fails / 166 reads; PC-R re-encoded 21/21; sham restored; the fallback's PC-R 2/21 on that 3-step-sleep life.
A KILL is a verdict on this licence signal at 1.5B, judged against the missing paraphrase-robust cue and replay cue form.
KILL on shuffled-D or hub => the wake-gate class is exhausted on measured grounds; next is the fixed ACS Step 0 (record s.4).
S0b only after PASS and the SCAFFOLDS.md declaration of the host comparator (argmax, rank, ECDF).

## Result (12-13, s200-211, W 3090, `results/crl_s0a/POOLED_READ.txt`)
**Registered: INSTRUMENT-FAIL (final; no verdict on the licence mechanism).** Primary (re-encoded deltas): smoke ok (P0 0/1602,
PC-R 408/408) but ID-P 0.052 (5/96) and ID-E 0.059 (2/34), bar 0.30. Registered fallback (rank-unit read): SMOKE-FAIL (PC-R
150/408 = 0.37 < 0.90), final.
**Post-hoc (labelled; the diagnostic value of the run):** which stored episode the read points at, on told questions P:
slept-on minus slept-off state D 5/96; shuffled D 11/96; SHAM adapters 0/96; stored (not re-encoded) deltas 17/96; the
FROZEN cortex's own deep change 57/96. Statements of present facts (Tp) 0/72. The slept synapses' covert response carries
almost no information about WHICH told episode the question asks for, while the frozen cortex does. This is direct evidence
for the record's "cue-independent slept prior" (HANDOFF; 2026-12-04 intrusion round), and it explains why wake-side
gates on slept signals (ERM, erm_r, COIN, CRL) cannot select: the slept contribution is not cue-addressed. Blurting
levers/screens: 16. Next: the cue-binding has to be WRITTEN by sleep (sleep-side; 2nd slot question) or read from the
frozen cortex (selection, closed 12-04 at 26 needed / 19 HIT).
