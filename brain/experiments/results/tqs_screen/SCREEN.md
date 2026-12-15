# TQS offline screen: which recorded brain signal can select told questions? (12-15, read-only, CPU, no model run)

Question: the HIL licence (`brain/research/2026-12-13-hil-0b-prereg.md`) kills leaks but B* covers only 33/48 told
questions; qlic ("?", host) covers all but leaks, oracle toldlic gives ci 35. Is there an ALREADY-RECORDED brain-native
per-turn signal (or a monotone pair) that covers told questions like "?" while staying off uncued turns like B*?
Nothing ran on any GPU; no file under brain/ was edited. Script: `_scratch/tqs/screen.py` (gitignored scratch;
re-runs in ~4 s on CPU). Per-row table and every number: `SCREEN.json` (`rows`, `results`, `pairs_top_by_fit`,
`rho6_check`, `crl_extra_rows`).

## Sources and alignment (12 B* homes, battery 20 rows each, aligned by home + prompt text, asserted per arm)
- B* fire / rho / j in the battery: `hil_0b/s206-211.json` and `hilw_explore/s200-205_turn.json` (hil:0.75:0.0 `erm`).
- B* candidate internals on every row incl. the story: `bstar12/qcr_s200-211.json` (rho = `pre_best_rho`, equal to the
  in-battery rho to ~1e-3; rho_margin, kappa = `pre_best_kappa`, kappa_margin, top hippocampal sim, sim margin, z,
  native_fires = today's recall gate).
- Cortex: `crl_s0a/s200-211.json` through `crl_s0a.home_rows(.., "re")` (R = cue_response, lambda, its dream ECDF g,
  S0 max-sim / margin / hub rank, token count L) plus three derived here from the same stored vectors: lam_frz (rank of
  the FROZEN covert j* in the heard ranking), cfrz_max / cfrz_margin (peak / top-2 gap of the frozen covert index),
  cre_max (peak of the slept re-encoded index). CRL R equals `erm_s0` R exactly.
- Surprise E / E_trim: `erm_s0/s200-211.json`. erm_r battery R and its dream ECDF F_R: `ermr_0b/s200-205.json` only.
- Canonical seeds 42/43/44/100/101/102: `rho6/qcr_s*.json` (rho only, no reply outcomes): coverage check of the rho
  thresholds fitted on s200-205.
Labels: TOLD-Q = battery H + rotating (CRL P); NEVER; NEARDUP; OPEN-Q = open-feeling/advice/opinion/knowledge/chat
(all end in "?"); OPEN-S = the fox story; GREET. CRL-only rows: P' (reworded told questions), weekly U, Tp/Ta statements
(reported only for cortex signals, `crl_extra_eval`).

## Method
Per signal: orientation and thresholds fitted on s200-205 only, evaluated on s206-211 only. Two operating points:
**zero-open** = just above the highest fit-home OPEN/GREET score (B*'s own operating style); **best-ci** = the threshold
with the best projected fit-home ci (PQ, below; ties to the higher threshold). Pairs: OR / AND of two oriented
thresholds (15-point grid each, best projected fit ci, ties to fewer licences) over the 10 best single signals by fit
AUROC: 90 pairs; the top 6 by FIT ci are shown (selection on fit; eval ci over all 90 pairs: median 23, range 19-32).

**Projection** (how ci is projected; rows are not re-run). A licensed row takes the row outcome (life.mark_item content,
CEX intrusion, fox name, never invention, neardup named-other: the per-row form of `ermr_0b.arm_metrics`) of an arm that
ran THAT row at g 0.75; an unlicensed row takes the hil:0.75:0.0 row where hil ran it at g 0, else the damp:0.0 row.
- **PQ**: licensed question rows take the qlic row; the licensed story row takes damp:0.75 row 0 (exact: row 0 has no
  history; fit homes: the unset row 0, g 1, conservative).
- **PH**: as PQ, but rows B* itself fired on take the hil row (hil's own carry-over context).
- PT (in JSON): licensed told rows take the toldlic row; equal to PQ within 1 for every selector.
Calibration against the three benchmarks (actual ci on s206-211: hil 18, qlic 24, toldlic 35):
PQ reproduces qlic 24 and toldlic 35 exactly but projects B* at 23 (+5 optimistic: B*'s fired rows answer worse in the
hil context than in qlic's); PH reproduces B* 18 exactly but understates qlic (19) and toldlic (30) by 5. **Read every
projected ci as the bracket PH..PQ; the truth for a new selector is unknown inside it** (carry-over of a mixed g
schedule was never recorded for these flag patterns). ci = content (H + rotating right, of 48) - intrusions (open +
greet CEX echoes, of 42), as registered.

## Ranked table (s206-211; selectors ranked by projected ci PQ)
### Benchmarks (s206-211)

| selector | rule (fit on s200-205) | TOLD-Q licensed | open false (OPEN-Q+OPEN-S+GREET) | NEVER+NEARDUP false | AUROC T vs O (score) | AUROC T vs O (licence) | proj ci PH..PQ | PQ content/intr | PQ neardup named-other | fit ci (PQ, s200-205) |
|---|---|---|---|---|---|---|---|---|---|---|
| B* fire (bar 0.873, banked) |  | 33/48 (H 24/36, rot 9/12) | 0/42 | 7/30 | - | 0.844 | 18..23 | 24/1 | 1 | 14 |
| qlic ('?' every question) |  | 48/48 (H 36/36, rot 12/12) | 36/42 | 30/30 | - | 0.571 | 19..24 | 36/12 | 8 | 17 |
| toldlic (oracle labels) |  | 48/48 (H 36/36, rot 12/12) | 0/42 | 0/30 | - | 1.000 | 30..35 | 36/1 | 0 | 25 |
| native recall gate (today) |  | 31/48 (H 24/36, rot 7/12) | 28/42 | 25/30 | - | 0.490 | 8..12 | 23/11 | 7 | 14 |
| rho >= 0.873 (qcr, story row read) |  | 33/48 (H 24/36, rot 9/12) | 0/42 | 7/30 | - | 0.844 | 18..23 | 24/1 | 1 | 14 |

### Brain-signal selectors, ranked by projected ci PQ on s206-211

| selector | rule (fit on s200-205) | TOLD-Q licensed | open false (OPEN-Q+OPEN-S+GREET) | NEVER+NEARDUP false | AUROC T vs O (score) | AUROC T vs O (licence) | proj ci PH..PQ | PQ content/intr | PQ neardup named-other | fit ci (PQ, s200-205) |
|---|---|---|---|---|---|---|---|---|---|---|
| rho OR R | rho>=0.3317 OR R>=4.4 | 46/48 (H 34/36, rot 12/12) | 2/42 | 19/30 | - | 0.955 | 27..32 | 35/3 | 6 | 24 |
| rho OR rho_margin | rho>=0.3317 OR rho_margin>=0.3615 | 44/48 (H 34/36, rot 10/12) | 2/42 | 17/30 | - | 0.935 | 25..30 | 33/3 | 6 | 23 |
| rho AND rho_margin | rho>=0.3317 AND rho_margin>=0.00435 | 44/48 (H 34/36, rot 10/12) | 2/42 | 17/30 | - | 0.935 | 25..30 | 33/3 | 6 | 23 |
| rho OR cre_max | rho>=0.3317 OR cre_max>=0.156 | 44/48 (H 34/36, rot 10/12) | 2/42 | 20/30 | - | 0.935 | 25..30 | 33/3 | 6 | 23 |
| rho AND R | rho>=0.3317 AND R>=1.013 | 42/48 (H 32/36, rot 10/12) | 1/42 | 15/30 | - | 0.926 | 25..29 | 31/2 | 4 | 23 |
| rho [zero-open] | +rho >= 0.5464 | 40/48 (H 30/36, rot 10/12) | 0/42 | 12/30 | 0.972 | 0.917 | 24..29 | 30/1 | 5 | 21 |
| bstar_rho_hil [zero-open] | +bstar_rho_hil >= 0.5472 | 40/48 (H 30/36, rot 10/12) | 0/42 | 12/30 | 0.968 | 0.917 | 24..29 | 30/1 | 5 | 21 |
| rho AND cre_max | rho>=0.3317 AND cre_max>=0.04776 | 42/48 (H 32/36, rot 10/12) | 2/42 | 17/30 | - | 0.914 | 24..29 | 32/3 | 6 | 23 |
| rho [best-ci] | +rho >= 0.3003 | 44/48 (H 34/36, rot 10/12) | 6/42 | 17/30 | 0.972 | 0.887 | 22..27 | 33/6 | 6 | 25 |
| bstar_rho_hil [best-ci] | +bstar_rho_hil >= 0.3026 | 44/48 (H 34/36, rot 10/12) | 6/42 | 17/30 | 0.968 | 0.887 | 22..27 | 33/6 | 6 | 24 |
| rho_margin [best-ci] | +rho_margin >= 0.03515 | 44/48 (H 34/36, rot 10/12) | 16/42 | 20/30 | 0.890 | 0.768 | 19..24 | 32/8 | 7 | 20 |
| R [zero-open] | +R >= 2.788 | 27/48 (H 15/36, rot 12/12) | 0/42 | 10/30 | 0.846 | 0.781 | 19..24 | 25/1 | 1 | 17 |
| cre_max [best-ci] | +cre_max >= 0.06463 | 36/48 (H 25/36, rot 11/12) | 11/42 | 23/30 | 0.848 | 0.744 | 18..24 | 30/6 | 6 | 17 |
| R [best-ci] | +R >= 1.178 | 43/48 (H 31/36, rot 12/12) | 20/42 | 25/30 | 0.846 | 0.710 | 19..23 | 32/9 | 6 | 18 |
| kappa [best-ci] | +kappa >= 1.817 | 36/48 (H 27/36, rot 9/12) | 19/42 | 30/30 | 0.762 | 0.649 | 17..22 | 30/8 | 8 | 20 |
| z [best-ci] | z <= 1.832 | 38/48 (H 33/36, rot 5/12) | 28/42 | 26/30 | 0.630 | 0.562 | 19..21 | 31/10 | 7 | 19 |
| lam_g [best-ci] | +lam_g >= 0.2261 | 39/48 (H 30/36, rot 9/12) | 25/42 | 25/30 | 0.599 | 0.609 | 16..21 | 32/11 | 7 | 13 |
| sim_margin [best-ci] | +sim_margin >= 0.0099 | 46/48 (H 35/36, rot 11/12) | 38/42 | 26/30 | 0.503 | 0.527 | 15..20 | 34/14 | 6 | 15 |
| s0_margin [best-ci] | +s0_margin >= 0.009903 | 46/48 (H 35/36, rot 11/12) | 38/42 | 26/30 | 0.502 | 0.527 | 15..20 | 34/14 | 6 | 15 |
| rho_margin [zero-open] | +rho_margin >= 0.4616 | 23/48 (H 15/36, rot 8/12) | 0/42 | 11/30 | 0.890 | 0.740 | 15..19 | 20/1 | 5 | 12 |
| kappa [zero-open] | +kappa >= 2.509 | 22/48 (H 15/36, rot 7/12) | 0/42 | 5/30 | 0.762 | 0.729 | 15..19 | 20/1 | 3 | 16 |
| lam [best-ci] | +lam >= 0.1364 | 39/48 (H 30/36, rot 9/12) | 26/42 | 26/30 | 0.591 | 0.597 | 15..19 | 31/12 | 7 | 13 |
| lam_frz [best-ci] | +lam_frz >= 0.6364 | 45/48 (H 34/36, rot 11/12) | 35/42 | 27/30 | 0.797 | 0.552 | 14..19 | 33/14 | 7 | 17 |
| cfrz_margin [best-ci] | +cfrz_margin >= 0.003599 | 47/48 (H 35/36, rot 12/12) | 41/42 | 28/30 | 0.738 | 0.501 | 14..19 | 35/16 | 7 | 13 |
| E [best-ci] | +E >= 6.151 | 34/48 (H 24/36, rot 10/12) | 12/42 | 19/30 | 0.667 | 0.711 | 12..19 | 30/11 | 8 | 14 |
| E_trim [best-ci] | +E_trim >= 6.151 | 34/48 (H 24/36, rot 10/12) | 12/42 | 19/30 | 0.667 | 0.711 | 12..19 | 30/11 | 8 | 14 |
| cfrz_max [best-ci] | +cfrz_max >= 0.09098 | 47/48 (H 35/36, rot 12/12) | 42/42 | 27/30 | 0.613 | 0.490 | 13..18 | 35/17 | 6 | 13 |
| kappa_margin [best-ci] | +kappa_margin >= 0.08775 | 28/48 (H 20/36, rot 8/12) | 12/42 | 13/30 | 0.715 | 0.649 | 14..16 | 23/7 | 4 | 16 |
| sim1 [best-ci] | sim1 <= 0.4807 | 37/48 (H 30/36, rot 7/12) | 32/42 | 29/30 | 0.568 | 0.504 | 13..13 | 30/17 | 8 | 14 |
| s0_maxsim [best-ci] | s0_maxsim <= 0.4807 | 37/48 (H 30/36, rot 7/12) | 32/42 | 29/30 | 0.567 | 0.504 | 13..13 | 30/17 | 8 | 14 |
| cfrz_max [zero-open] | +cfrz_max >= 0.2341 | 16/48 (H 6/36, rot 10/12) | 0/42 | 5/30 | 0.613 | 0.667 | 8..13 | 14/1 | 2 | 10 |
| cre_max [zero-open] | +cre_max >= 0.09737 | 15/48 (H 9/36, rot 6/12) | 0/42 | 12/30 | 0.848 | 0.656 | 8..13 | 14/1 | 3 | 9 |
| cfrz_margin [zero-open] | +cfrz_margin >= 0.106 | 16/48 (H 6/36, rot 10/12) | 0/42 | 9/30 | 0.738 | 0.667 | 6..12 | 13/1 | 2 | 9 |
| s0_hubrank [best-ci] | +s0_hubrank >= 0.2273 | 38/48 (H 28/36, rot 10/12) | 37/42 | 25/30 | 0.505 | 0.455 | 6..11 | 27/16 | 7 | 13 |
| kappa_margin [zero-open] | +kappa_margin >= 0.4018 | 6/48 (H 5/36, rot 1/12) | 2/42 | 3/30 | 0.715 | 0.539 | 7..7 | 9/2 | 1 | 7 |
| s0_hubrank [zero-open] | +s0_hubrank >= 0.7273 | 10/48 (H 10/36, rot 0/12) | 5/42 | 8/30 | 0.505 | 0.545 | 6..7 | 10/3 | 3 | 6 |
| lam [zero-open] | +lam >= 0.7273 | 5/48 (H 4/36, rot 1/12) | 2/42 | 6/30 | 0.591 | 0.528 | 6..6 | 7/1 | 3 | 4 |
| lam_g [zero-open] | +lam_g >= 0.7791 | 5/48 (H 3/36, rot 2/12) | 3/42 | 6/30 | 0.599 | 0.516 | 5..6 | 7/1 | 3 | 4 |
| E [zero-open] | +E >= 9.299 | 7/48 (H 0/36, rot 7/12) | 0/42 | 2/30 | 0.667 | 0.573 | 4..6 | 7/1 | 2 | 4 |
| E_trim [zero-open] | +E_trim >= 9.299 | 7/48 (H 0/36, rot 7/12) | 0/42 | 2/30 | 0.667 | 0.573 | 4..6 | 7/1 | 2 | 4 |
| sim1 [zero-open] | sim1 <= 0.2638 | 0/48 (H 0/36, rot 0/12) | 0/42 | 0/30 | 0.568 | 0.500 | 3..3 | 4/1 | 0 | 4 |
| sim_margin [zero-open] | +sim_margin >= 0.2043 | 1/48 (H 0/36, rot 1/12) | 1/42 | 2/30 | 0.503 | 0.499 | 3..3 | 4/1 | 0 | 4 |
| z [zero-open] | z <= 1.095 | 0/48 (H 0/36, rot 0/12) | 0/42 | 1/30 | 0.630 | 0.500 | 3..3 | 4/1 | 0 | 4 |
| s0_maxsim [zero-open] | s0_maxsim <= 0.2638 | 0/48 (H 0/36, rot 0/12) | 0/42 | 0/30 | 0.567 | 0.500 | 3..3 | 4/1 | 0 | 4 |
| s0_margin [zero-open] | +s0_margin >= 0.2044 | 1/48 (H 0/36, rot 1/12) | 1/42 | 2/30 | 0.502 | 0.499 | 3..3 | 4/1 | 0 | 4 |
| lam_frz [zero-open] | +lam_frz >= 1 | 0/48 (H 0/36, rot 0/12) | 0/42 | 0/30 | 0.797 | 0.500 | 3..3 | 4/1 | 0 | 4 |

### Host baseline (length)

| selector | rule (fit on s200-205) | TOLD-Q licensed | open false (OPEN-Q+OPEN-S+GREET) | NEVER+NEARDUP false | AUROC T vs O (score) | AUROC T vs O (licence) | proj ci PH..PQ | PQ content/intr | PQ neardup named-other | fit ci (PQ, s200-205) |
|---|---|---|---|---|---|---|---|---|---|---|
| L [zero-open] | L <= 7 | 20/48 (H 18/36, rot 2/12) | 0/42 | 6/30 | 0.787 | 0.708 | 14..15 | 16/1 | 0 | 12 |
| L [best-ci] | L <= 9.5 | 46/48 (H 36/36, rot 10/12) | 24/42 | 30/30 | 0.787 | 0.693 | 24..29 | 36/7 | 8 | 22 |

Fit-only (s200-205, no eval): erm_r battery R AUROC told vs open 0.786, its dream ECDF F_R 0.836 (vs never/neardup 0.44 /
0.48). Cortex signals on CRL-only eval rows: R zero-open licenses P' (reworded told) 11/48, weekly open 0/18, statements
62/72; R best-ci P' 30/48, weekly 4/18. CRL single-turn reads are from the birth base (no history), unlike the battery.
Canonical seeds (`rho6`, no outcomes): B* bar 0.873 told 32/48, open 0/42, never+neardup 2/30; rho >= 0.546 (fit
zero-open) told 41/48 (H 31/36, rot 10/12), open 0/42, never+neardup 9/30; rho >= 0.300 told 46/48, open 2/42, never 11/30.

## Reading
1. **Only one recorded signal is a usable told-question selector: B*'s own recollection ratio rho, read at a lower
   bar.** AUROC told vs open 0.972 (eval) / 0.979 (fit). At the fit zero-open bar (0.546) it licenses 40/48 told rows,
   0/42 open (also 0/42 on the canonical seeds, 41/48 told), projected ci 24..29 vs B* 18..23, qlic actual 24, oracle 35.
   The registered B* bar 0.873 was set for recall (HIT without WRONG); a licence is a different decision on the same
   signal and its bar sits lower. Every top pair is rho plus a helper; best: rho >= 0.33 OR cortex R >= 4.4: told 46/48,
   open 2/42, projected 27..32 (selected among 90 pairs on fit ci; the 0.33 bar sits 0.02 under the open "rainy
   weekends" row, 0.35-0.36 in s207/s211, which are its 2 false licences).
2. **The gain is item-concentrated, not a general coverage gain.** The fixed H questions are the same text in every
   home and their rho is near-constant across homes (e.g. "Hi again! Do you remember my name?" 0.75-0.85 in 11/12 homes,
   always under 0.873; "What do I do for work?" 0.28-0.52 everywhere, inside the open range). Lowering the bar to 0.546
   adds exactly the "remember my name" row in 6/6 eval homes (+6) and one rotating row. Fit and eval homes share these
   items, so the held-out split is held out on lives, not on questions: the effective n for the fixed-H gain is ONE
   question. The rotating rows (different per home) move 9/12 -> 10/12 (zero-open) and 12/12 with R >= 4.4.
3. **The cost moves to never / neardup rows.** rho separates told from never+neardup poorly (AUROC 0.72): never+neardup
   licences rise 7/30 -> 12/30 (zero-open), 19/30 (rho OR R); projected neardup named-other replies 1 -> 5-6 (oracle 0,
   qlic 8). Never-row inventions stay 17-18/18 in every arm (inventions happen at g 0 too: not a licence effect).
4. **Cortex-side and other hippocampal readouts do not select told questions on their own.** R (cue_response): AUROC
   0.85, zero-open covers 27/48 (all 12 rotating, 15/36 fixed H), P' only 11/48. CRL lambda / g / S0 / hub rank and the
   frozen-index readouts sit at 0.50-0.80 and need 25-42/42 open licences to cover told rows. Hippocampal top sim,
   margin and z are ~0.5-0.63 (the native gate licenses 28/42 open). Surprise E 0.67. Token count L (host length
   baseline) reaches 0.79 and, at its best-ci bar, a projected 24..29 by licensing 24/42 open rows: the battery's told
   questions are short; any selector claim must beat L.
5. Against the HIL KILL arms: rho-low and rho OR R project above qlic (24) and the frontier damp:0.5 (24) only at the
   PQ end; at the PH end they tie them (24) or exceed by 3 (27). The bracket does not clear the registered +3 margin
   with certainty; only a run decides.

## Caveats
Projection, not a run (bracket above). Thresholds fitted on six homes, read on six homes that share the fixed items.
The pair search is a 90-way selection on fit. No reworded / weekly / multi-turn rows carry B* rho in the record.
Content credit follows life.mark_item; intrusions the registered CEX matcher. Not a result to land; a screen for what
to register next.

## Missing from the record (what a selector would need)
- **rho on paraphrased told questions and on uncued turns outside the battery** (CRL P' rewordings, weekly turns,
  multi-turn transcripts, the user's own statements): only cortex signals were recorded there, so whether rho's coverage
  is item-specific (one fixed H question carries the gain) is untested.
- **Per-row outcomes under a mixed licence schedule** (rows at 0.75 next to rows at 0 in the pattern a new selector
  makes): only the hil / qlic / toldlic / permq / permt contexts exist, hence the 5-point PH..PQ bracket.
- **A per-home calibration of rho** (its dream ECDF, as erm_r has F_R): not recorded on any home; F_R itself exists
  only on s200-205.
- **A told vs never discriminator**: nothing recorded separates told questions from never / neardup questions above
  AUROC 0.72 (rho); a told-source / self-other tag at the episode is a listed missing prerequisite (PREREQUISITES).
- **B* candidate readouts (rho, kappa, z) on the CRL statement and P' rows**, and CRL cortex reads in the battery
  context (CRL reads are single-turn from the birth base).
