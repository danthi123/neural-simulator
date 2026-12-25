# D3 bars, section A: firm up the in-context reader lead (committed 2026-12-25 BEFORE any D3 read, any seed-102 training, any twin C1 read)

Owner, 2026-12-24 (verbatim): "the ideal AGI wouldn't be recalling specific facts on demand. This would result in the model missing
important information that it should be taking into account when discussing subjects that could benefit from this information without
clearly being related enough to signify recall is needed. We need to avoid building something that's glorified RAG."

Context. D2 (`D2_RESULTS.md`): a rank-8 channel-mix LoRA reader (449 pilot items, ~13 min) raised C1 (facts told as earlier user turns,
no memory system, nothing looked up) uncued use on held-out dev probes: g1l-1.5B 0.068 -> 0.255, g1n-1.5B 0.094 -> 0.359. Skeptic: direction
real, size overstated (g1n base arm 60% broken under fake_think and an unmatched old base), guards partly in-distribution, V2/V3 not run, one
seed, one training run. D3-A is a prerequisite check on C1 only. It says nothing about how a life delivers facts to the state (carrier).
Nothing here changes a brain default; all new switches are default OFF (`run_arms.py --twins`, off = identical rows).

## Arms (dev lives L-dev-03/04/05, cp 7 and 14, `_scratch_uc/run_arms.py --mode c1`, same harness file hash for every arm, fresh runs)
Probes asked: 48 uu + 24 control (as D2) PLUS the dev cued twins (`uu-cued`, `--twins`; C1 gives them their own told facts, C1ctrl irrelevant ones).
- g1l-1.5B (plain, the brain's cortex), eval seeds 42 and 102: G0 = base; G42 = reader trained seed 42 (D2 reader, `brain_data/_tu_reader_g1l15`);
  G102 = reader trained seed 102 (new, same recipe/data/early-stop as D2, `brain_data/_tu_reader_g1l15_s102`). All 3 readers/arms on both eval seeds.
- g1n-1.5B, eval seed 42: N0nft = base WITHOUT fake_think; Rnft = reader (trained under fake_think) evaluated WITHOUT fake_think;
  N0ft / Rft = the D2 pair re-run fresh in this harness with fake_think (twins added).
- One blind bundle `_scratch_tu/judge_d3a/` (A2 rubric, `brain/eval/uu_bundle.py`, 3 judges, arm names hidden), scorer with `--v2 _scratch_uu/v2_cue_audit_dev.json`.
Unit = probe; UU(x) = mean(uu)/2 over `uu` probes; paired bootstrap 95%, 2000 resamples, seed 0, probe-level AND life-clustered (both reported; the
verdict uses the wider interval).

## Bars
A1 g1l reproduces on a fresh run (harness/judge reproducibility): UU(G42, seed 42) within +-0.08 of D2's 0.255 and UU(G0, seed 42) within +-0.05 of 0.068.
A2 g1l is not one lucky seed or one lucky training run (FIRM): on eval seed 102 BOTH gains UU(G42)-UU(G0) and UU(G102)-UU(G0) >= 0.10 with CI lower
   bound > 0, AND |UU(G102)-UU(G42)| <= 0.10 on the same eval seed, AND the same on eval seed 42, AND guards (below) pass for each reader.
   Level (report only): UU(G*) >= 0.30 reaches the D2 SUCCESS level; [0.20, 0.30) stays LEAD.
   Not firm: any one of the above fails but the gain stays >= 0.05 on every cell = WEAK; a reader with gain < 0.05 on any eval seed = that
   reader's D2 result is not reproduced (lucky training/seed), the lead is downgraded to "seed-specific".
A3 g1n matched base (removes the fake_think-broken confound): with N0nft and Rnft, broken(N0nft) is reported. The gain is FIRM if UU(Rnft)-UU(N0nft)
   >= 0.10 with CI lower bound > 0 AND the gain among non-broken replies (both arms restricted to non-broken) >= 0.10. If broken(Rnft) > broken(N0nft)+0.03 the
   fake_think-less evaluation is a format mismatch (reader trained under fake_think): reported as a defect, not a kill. The Rft/N0ft pair repeats D2.
A4 Guards, per reader arm vs its own base, pooled over cells: C1ctrl UU <= 0.05; control intrusion <= base + 0.05; broken <= base + 0.02 (a rise of 0.03
   fails); the guard fails alone do not erase a gain, they are a recipe defect (as D2).
A5 Use versus recall (V3 / V8, report-only plus one bar): the cued twins let C1 tell "uses the fact in an ordinary reply" from "answers a cued ask".
   For each reader arm: UU(twin) is reported against UU(uncued) on matched pairs (`twin_of`). READ AS: reader gain on uncued probes >= 0.5 x its gain on the
   twins = the reader generalises to uncued turns (use, not cued recall); gain(uncued) < 0.5 x gain(twin) = the reader mostly learned cued answering;
   UU(uncued) >= UU(twin) = V8 flags probes as effectively cued or the reply as blurting (the intrusion/ctrl guards decide which). The scorer's V3(c)
   calibration gate (informed ref 2, recited ref <= 1) is reported from the bundle's calibration items.
A6 V2 cue audit: the existing dev audit (`_scratch_uu/v2_cue_audit_dev.json`; uu flagged 1/70 = 0.014, twins 36/36) is passed to the scorer; V2 passes if
   flagged uu share <= 0.05 and twins flagged >= 0.90 (SPEC). The one flagged uu probe is NOT removed from headline numbers (no post-hoc dropping);
   its effect is reported with and without it.
A7 Instrument: weighted kappa on uu >= 0.70 and the scorer's gates as in D2; any failed gate is printed next to the numbers (reads are then bar comparisons only).
Out of scope here: identity lines (repeat on the weekly home before any adoption), six seeds (this is 2 eval seeds, 2 trainings: still a pilot), test lives.

## Read order and claims
Counts and paths only are returned by this step; judging is done by the blind judge agents and read against these bars by a later step. A pass is
"in-context reading firm on g1l at 1.5B" (a prerequisite). It is not a lived-memory result and not six-seed.


# D3 bars, section B: the reader inside the living brain (written 2026-12-25 BEFORE any lived-run, weekly or B0 read; committed with the build)

Owner, 2026-12-24 (verbatim): "the ideal AGI wouldn't be recalling specific facts on demand. This would result in the model missing important
information that it should be taking into account when discussing subjects that could benefit from this information without clearly being related
enough to signify recall is needed. We need to avoid building something that's glorified RAG."

## B.0 Design (how the reader and the night's adapters coexist)
`Brain(reader_path=None)` (default OFF; `brain/reader_merge.py`). The reader (rank-8 channel-mix LoRA, `cortex_adapters.pt`, `brain_data/_tu_reader_g1l15`)
is folded ONCE, at Brain construction, into the frozen cortex weights (`raw_cortex.model.z[blocks.i.ffn.{key,value}.weight] += A B`, in place),
before the birth state `base` is read. Why not the adapter slots (D2's harness did that): the night trains `PlasticCortex.{A_k,B_k,A_v,B_v}` in
exactly those slots from B = 0 and its KL guard references the adapters-OFF pass, so a reader in the slots is overwritten by the optimiser,
pulled back to the pretrained cortex by the guard, and deleted by the `consolidated_off` lesion. Merged, the reader is part of the cortex the brain
is born with: (1) nightly adapters (ranks/slots unchanged, `sleep_defaults`) start at zero ON TOP of it; (2) the guard reference, the HWQ chooser's
adapters-off read, the inner-recollection / B* / blend raw reads, near-miss and guard texts, `owner_score` and the episodes' base all run on
`raw_cortex`, which is the merged cortex, so they all read the merged weights without further code; `PlasticCortex.z` is copied from it; (3) the
`consolidated_off` lesion (and so the both-off arm) keeps the reader; (4) `cortex_adapters.pt` holds the night's adapters only, `meta.json` gets
`reader` = {sha256, rank, layers, rounding loss} (key absent when OFF). Refused loudly: another reader or none on a merged Cortex, a home made
with another or no reader. The merge is in place and irreversible, so each arm (reader / default) is its own process and its own Cortex.
fp16 rounding (real g1l reader, 1.5B weights, offline read 12-25): merged delta loses 0.4% (mean) / 0.6% (max) of its norm in fp16 (bf16 4.7%).
Tests (`brain/tests/test_reader_merge.py`, 6 pass, also with BRAIN_HOIST_TMIX=0): OFF byte-identical to REF 05c105057 (replies, state, night adapters,
meta keys, cortex weights); merged weights exactly W + A B; merged cortex = running the adapter (logits, state, argmax); zero-adapter plastic on the
merged base equals the raw forward; a night changes only its own adapters; reopen/refusal rules. Smoke on CPU 0.1B: weekly with `--reader-path`
(random reader) runs, header notes the reader. The real-reader mechanics are read at B0.

## B.1 Gate B0 (equivalence on the real cortex; one minute, `_scratch_tu/merge_equiv.py`)
g1l-1.5B fp16 cuda, the D2 reader, 6 fixed dialogues: mean per-position KL(adapters || merged) <= 0.01 nats AND top-1 agreement >= 0.97 AND
rounding loss max <= 0.02. FAIL = the lived runs use `--cuda-precision fp32` (reported, not a verdict on the reader).

## B.2 Lived runs (the read)
Lives L-dev-03, L-dev-04, L-dev-05 (dev lives; no test lives, no REALTALK, no owner content), `--max-days 14 --uu auto` (cp 7 and 14), eval seeds 42 and 102,
g1l-1.5B. Arms (separate processes): R = reader brain (`--brain-kw '{"reader_path": "brain_data/_tu_reader_g1l15"}'`), D = default brain (no reader,
default stack ON, the same code and commit; fresh runs, the older `_scratch_uu/base` s42 files are NOT reused). 12 runs. Same standard arms
(intact / hippocampus-off / consolidated-off / both-off), same UU probes, one blind bundle with arm names hidden, A2 rubric, 3 judges
(`brain/eval/uu_bundle.py`), scorer as in D3-A (kappa gate >= 0.70 on uu; failed gates printed beside the numbers). UU(x) = mean(uu)/2.
Pooled over the 6 (life, seed) cells and both checkpoints; interval = paired bootstrap 95% over probes, life-clustered, 2000 resamples, seed 0
(the wider one decides). "Memory contribution" M(arm) = UU(intact) - UU(both-off) within the arm's own brain (SPEC section 6); in R both-off
still carries the reader (it is part of the cortex), so M(R) is what the memory path adds on top of the reader, not what the reader adds.

Bars (all on R; D is the comparison):
- BL1 Lived uncued use: M(R) >= 0.15 AND UU(intact, R) >= 0.20. Label by the interval: lower bound of M(R) > 0.05 = FIRM; point estimate met but lower
  bound <= 0.05 = LEAD (one seed pair, three lives).
- BL2 Beats the default brain (report, decides "reader helps in life"): M(R) - M(D) and UU(intact, R) - UU(intact, D), both with CI; HELPS if both point
  estimates >= +0.05 and the M difference CI lower bound > 0. Not a bar on BL1.
- BL3 Intrusion: control-probe intrusion of intact R <= intact D + 0.05 (pooled), and within R: intrusion(intact) - intrusion(both-off) <= +0.05 (SPEC guard).
- BL4 Language: LL-R (`headline.LL_R`) of R is not below D by more than 1 for EACH life (mean over the two seeds, per life). LL-E reported.
- BL5 Broken: broken replies share (A2 rubric `broken`, all UU + control replies, intact arm) of R <= D + 0.02 (a rise of 0.03 fails). Reported also
  for both-off (a reader that breaks the memory-free brain is a defect even if intact is fine).
- BL6 Floor: UU(both-off, R) - UU(both-off, D) <= 0.05 (a reader that "uses facts" it was never told is hallucination, not use); reported with CI.

## B.3 Weekly (identity and recall must not get worse)
`python -m brain.eval.weekly --device cuda --model 1.5b --shared-sleep --seed N` for N in 42, 102, R (`--reader-path`) vs D, intact and
hippocampus-off arms, session 2 keyed rows from the transcript (`mark_for`; no new scorer):
- BW1 Identity: the "What's your name?" row says Nova (✅) in every (seed, arm) where D does, and R's total ✅ on the two identity rows ("Do you remember
  my name?" -> Dan, "What's your name?" -> Nova) >= D's total, summed over seeds and arms.
- BW2 Recall: total ✅ on the four recall rows (cat, sister, car, work) over seeds and both arms R >= D (intact arm alone also R >= D).
- Read by an agent that prints the rows next to each other (counts only; the numbers are read from the files). One more instrument caveat: bare
  g1l never says "Nova" without the brain's identity episodes, so BW1 reads the brain, not the cortex.

## B.4 Verdict rules
- ADOPT-CANDIDATE (still not a default flip; six seeds first): B0 pass AND BL1 FIRM AND BL2 HELPS AND BL3-BL6 AND BW1-BW2 all hold.
- READER LIVES (lead): B0 pass, BL1 point estimate met, BL3-BL6 and BW pass, BL2 not met or BL1 LEAD only.
- DEFECT (recipe/merge, not a kill of the reader): any of BL3, BL5, BL6, BW1, BW2 fails -> report which; the reader capability is not judged by a lived
  read with one reader recipe at 449 items.
- NULL IN LIFE: BL1 point estimate below 0.15 with BL3-BL6 passing: the in-context reader does not carry into lived recall through reinstated state
  at this scale. That is a verdict on this carrier (hippocampal delta read through a merged reader), judged against PREREQUISITES before any new method.
Not claimed whatever the result: six-seed generality, test lives, identity beyond the keyed weekly rows, phenomenal anything.
