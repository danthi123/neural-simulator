# Track B, round 2 (12-24): adapter credit by ablation + the per-night instrument

## 0. Status
Section 1 (definitions, bars) was written and committed BEFORE the GPU job read anything. Results are appended below it (section 3 on).
Object: the saved day-40 adapters of L-dev-04 s42 (`brain_data/_d1_L-dev-04_on_s42/trunk/cortex_adapters.pt`, norm 979, held-out KL 2.71).
One life, one seed, one trunk: directions only, no generalisation claim.

## 1. Definitions (fixed before the read)
Components: for each of 24 layers and each projection (k, v) take the SVD of the product A B (exact, via QR of A); each singular triplet is one
component, 24 x 2 x 8 = 384. Removing component c = zeroing its singular value in A' = U S, B' = Vh. Norm of a subset = the project's
adapter_norm (sum over (layer, proj) of the Frobenius norm of the kept part = sqrt(sum of kept s^2)).
- Memory credit M(S) = sum over spans of log p(span tokens | text before the span), adapters = subset S, hippocampus not involved. Spans: 48
  stored tellings (episodes of the day-40 store, seeded sample, seed 0) in which a ledger key of the L-dev-04 life occurs (first such key, extended to the word
  end, >= 4 tokens of prefix). Credit of a subset C(S) = M(S) - M(adapters off). Credit of a component m_c = C(full) - C(full without c).
  Caveat (stated now): this is credit on the text the adapters were trained on (a memory-in-weights measure), not recall in question form.
- Damage (held-out): 24 frozen held-out dialogues (life_heldout, 24 texts). d_c = KL(full) - KL(full without c), KL as life_langguard.measure
  (adapters-on vs pretrained, mean over the 24). Positive = the component raises the KL.
  First-person rate (cheap proxy, no generation): fp = mean over the 48 "Assistant:" turn starts of the next-token probability mass on the
  first tokens of " I", " I'm", " I've", " My". Reported for every ablation (d_fp). The generated first-person rate is read only in stage 3.
- Ranking "ratio": m_c+ / (d_c+ + delta), delta = median of the positive d_c; components with m_c <= 0 rank last. Controls: "memory" (by m_c alone),
  "sv" (by singular value = norm only), "random" (3 permutations, seeds 1-3).
- Joint evaluation (not additive, so measured, not summed): for the top-k of each ranking, install exactly those components and read C, KL, fp, norm.
  k40 = the largest k whose subset norm <= 0.40 of the full norm. Uniform control: all components scaled by g = norm ratio of the ratio-k40 subset.
- Preconditions P0: C(full) > 0 with >= 60% of spans improved; the SVD re-parametrised full adapters reproduce the loaded adapters (credit within
  0.05 nat, KL within 0.1%); all components off gives KL < 1e-3. If P0 fails there is no verdict.
- P1 (separable at the stated bar): ratio-k40 retains >= 0.80 of C(full) at norm <= 0.40.
- P2 (selective, not just smaller): ratio-k40 retained credit >= uniform-matched retained + 0.10 AND >= mean of the 3 random k40 retained + 0.10
  AND KL(ratio-k40) <= KL(uniform-matched).
- Verdict "memory and damage live in separable components" = P0 and P1 and P2. Otherwise "not separable at this granularity" (a verdict on this method:
  rank-1 SVD components of A B, memory read from stored tellings).
- Stage 3 (descriptive, no bar): the day-40 50-question probe (hippocampus-off, as probe_collapse H0, no "?"), for full, ratio-k40, sv-k40, memory-k40, uniform-matched:
  R rows right (of 39), first-person starts (of 50), mean words, held-out KL, norm.
- Time guard: the single-ablation loop stops at 125 min (then "partial"; a partial run gives no verdict). Amended 12-24 after the first AWS launch measured 17 s per ablation (the python-loop plastic forward); that launch was terminated after stage 0 and 48 single ablations, whose values were not read. Random rankings are evaluated only at their k40 point. Job: `_scratch_mn/r2_ablation.py`, output `_scratch_mn/r2_ablation.json`
  (host, device, commit, adapter/life/heldout sha256 stamped).

## 2. Instrument (built, not run on a life yet)
`life_long --night-log` (default OFF): after each night, `life_langguard.night_read(..., with_norm=True)` on a disk copy of the slept trunk, stored in
`nights[i].night_log` = {kl, nll_on, nll_off, n_texts, seconds, adapter_norm}; `res["night_log"]=True`. Off: no read, no key (test
`brain/tests/test_life_long_nightlog.py`: off result equals the flag-absent result and calls nothing; on adds only its keys). Pins: base commit ed12c7d18.
