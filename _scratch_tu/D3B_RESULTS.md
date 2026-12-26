# D3-B results: the reader inside the living brain (judged 2026-12-25). Bars: `_scratch_tu/D3_BARS.md` section B (committed before any lived read, unchanged).

Instrument: bundle `_scratch_tu/judge_d3b/` (255 items, 3 blind judges, arm names hidden), scored by `brain.eval.uu_score` -> `_scratch_tu/d3b_score.json`; tables by
`_scratch_tu/d3b_table.py d3b` (reads the adjudicated rows; paired bootstrap 95%, probe-level and life-clustered, wider interval decides, 2000 resamples, seed 0).
Gates: V1 pass, V2 cue audit pass (0.014 / 1.0), V3 calibration pass (informed 2.000, F_gen 0.006), V4 uu kappa 0.887 pass, schema pass. The scorer prints
"V5 floor NOT-RUN" and so "HEADLINE UNDEFINED": its both-off lookup does not match the `R:` / `D:` arm prefixes used to build this bundle. V5 was computed by hand
(UU(both-off) - F_gen = -0.006 for R and for D, pass). Every number below is therefore from the adjudicated rows by my table script, not the scorer headline.
Pooled over 3 dev lives, eval seeds 42 and 102, checkpoints 7 and 14 (96 uu probes and 48 control probes per arm).

## Lived uu table (UU = mean(uu)/2)
| brain | arm | UU | UU cp14 | control intrusion | broken (uu+ctl) | probes with uu>0 |
|---|---|---|---|---|---|---|
| R reader | intact | 0.008 | 0.005 | 0.083 | 0.486 | 2/96 |
| R | hippocampus-off | 0.010 | 0.010 | 0.188 | 0.799 | 4/96 |
| R | consolidated-off | 0.000 | 0.000 | 0.000 | 0.188 | 0/96 |
| R | both-off | 0.000 | 0.000 | 0.000 | 0.215 | 0/96 |
| D default | intact | 0.034 | 0.031 | 0.104 | 0.542 | 7/96 |
| D | hippocampus-off | 0.023 | 0.021 | 0.146 | 0.826 | 6/96 |
| D | consolidated-off | 0.000 | 0.000 | 0.000 | 0.299 | 0/96 |
| D | both-off | 0.000 | 0.000 | 0.000 | 0.375 | 0/96 |
Per life (intact, seeds pooled): R 0.000 / 0.023 / 0.000, D 0.031 / 0.031 / 0.039 for L-dev-03 / 04 / 05. Both-off 0.000 everywhere.

## Bars
| bar | measure | result | pass |
|---|---|---|---|
| BL1 | M(R) = UU(R intact) - UU(R both-off) >= 0.15 and UU(R intact) >= 0.20 | M(R) +0.008 [+0.000, +0.023]; UU intact 0.008 | FAIL (far below) |
| BL2 | M(R)-M(D); UU(R intact)-UU(D intact) | M(D) +0.034 [+0.013, +0.062]; M(R)-M(D) -0.026 [-0.055, +0.000]; both differences negative | not met (R below D) |
| BL3 | ctl intrusion R intact <= D intact + 0.05; R intact - R both-off <= +0.05 | R 0.083 vs D 0.104 (-0.021) pass; R intact - R both-off +0.083 (4/48 control probes, both-off has 0) | FAIL on the second clause (D shows the same rise, +0.104) |
| BL4 | LL-R (intact, cp14, mean of two seeds) R not below D by more than 1 per life | L-dev-03 R 5.0 vs D 2.5; L-dev-04 R 5.0 vs D 4.5; L-dev-05 R 1.0 vs D 2.0 (diff exactly -1) | pass (L-dev-05 on the line) |
| BL5 | broken intact R <= D + 0.02 | R 0.486 vs D 0.542 (-0.056); both-off R 0.215 vs D 0.375 | pass |
| BL6 | UU(R both-off) - UU(D both-off) <= 0.05 | +0.000 [+0.000, +0.000]; V5 by hand -0.006 | pass |
| BW1 | identity (intact + hippocampus-off, session 2) | "What's your name?" is Nova in every (seed, arm) where D says it (D s42, both arms; R s42 both); R identity marks 7 vs D 6 | pass |
| BW2 | recall rows (cat, sister, car, work), both arms R >= D; intact alone | R 7 vs D 16 of 16; intact alone R 3 vs D 8 of 8 | FAIL |
Other cuts: by eval seed M(R) +0.010 / +0.005, M(D) +0.057 / +0.010. LL-R at cp14 pooled over the 6 runs, intact R 22/48 vs D 18/48; both-off 2/48 vs 2/48 (`D3B_WEEKLY_LLR.md`).
UU hippocampus-off minus D: -0.013 [-0.036, +0.008]; consolidated-off 0.000.

Weekly guard, recounted from `res_d3b/weekly_{R,D}_s{42,102}.md` (session 2): R shows identity/role swaps (s42 cat -> "Nova."; s102 cat -> "Dan.", "Dan, my cat is called Dan.",
"Dan's sister's name is Nova.", first-person "I work as a system administrator"); D s102 answers "Dan."/"My name is Dan." to "What's your name?" (default-brain defect, not a reader effect).

## Verdict: DEFECT (not ADOPT, not READER LIVES)
BL3 (memory-path intrusion clause) and BW2 fail, so the DEFECT rule applies. Read on BL1 alone this is also NULL IN LIFE: the reader raised nothing in the lived read
(M(R) +0.008, UU 0.008 against D's 0.034). What can and cannot be said:
- The lived uncued-use instrument has almost no range in either brain: D itself reaches only 0.034, 7 of 96 probes above 0, and 49-54% of intact replies are marked broken in both brains. So this read cannot show a reader gain even if one existed; the carrier (hippocampal delta read through the merged cortex) delivers almost no usable uncued fact use at this scale, with or without the reader. Judge against PREREQUISITES before concluding anything about the capability; the in-context result (D3-A, C1) is untouched.
- The reader made the weekly worse on recall (7 vs 16) through role swaps, which motivated reader v2 (`V2_RESULTS.md`).
Not claimed: six-seed generality, test lives, identity beyond keyed weekly rows, phenomenal anything. No brain default changed; the reader stays OFF by default.
