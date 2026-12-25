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
