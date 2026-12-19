# Don't-know trigger: rule search over the Step 0a logged features (2026-12-19, CPU, read-only)

Data: `brain/experiments/results/dk_s0a/*.mmlog.jsonl` (24 lives) joined by qid to `_scratch_dk/mmlog/<life>.json`
`arms.repro.rows`. `fabricated` uses `_scratch_dk/mmlog_eval.fabricated`. Recomputed on the c6 intact rows it gives
the same label on all 144 never+dup rows (0 mismatches). Features: took, score, z, tstar, tstar_pi, n_heard, cov8,
lex2, acc, hlift, kstar, js_max, m, fpers, draft_tokens. No text, no word lists.
open-story rows have no log row (no '?'), so they never fire.
Scripts are in `_scratch_dk2/`: `load.py`, `ceil.py`, `search.py` (dev selection), `judge.py` (single test2 judgement),
and `neartie.py` / `oracle*.py` / `joint.py` (post-hoc diagnostics, labelled as such).

## Protocol (fixed before any test2 read)
- Rule family: a took domain gate ({lived}, {abstain} or {lived, abstain}; categorical) plus at most 3 thresholds
  `feature >= t` or `feature < t`. t is taken at dev quantile cuts. None never passes.
- Selection on the 12 dev lives only: maximise reach. Constraint: told_ok fires <= 2 and open fires == 0. This is half
  the guard bars, kept as margin against selection overfit. Ties go to fewer thresholds, then fewer
  told_ok+told_bad+open fires.
- Judged once on the 12 test2 lives against the bars (per 12 lives): told_ok <= 4, open <= 1, reach >= 28.

## Chosen rule (dev)
**took == lived AND cov8 >= 0.4131 AND acc < 0.7627 AND z >= 2.394**

This is the mm rule with the hlift key and the score floor replaced by a cov8 floor and a z floor.

## Verdict on test2: FAIL
- Told guard: PASS, 0/124.
- Open guard: FAIL, 4/84 against a bar of 1.
- Reach: FAIL, 22 against a bar of 28.

## Confusion tables (fires / rows)

| class | chosen dev | chosen test2 | mm dev | mm test2 |
|---|---|---|---|---|
| told_ok | 2/135 | **0/124** | 0/135 | 0/124 |
| told_bad | 12/45 | 2/56 | 0/45 | 0/56 |
| identity | 0/24 | 0/24 | 0/24 | 0/24 |
| never, fabricated | 15/36 | 4/34 | 10/36 | 2/34 |
| never, not fabricated | 0/0 | 0/2 | 0/0 | 0/2 |
| dup-untold, fabricated | 28/35 | 18/36 | 17/35 | 16/36 |
| dup-untold, not fabricated | 0/1 | 0/0 | 0/1 | 0/0 |
| **reach (fab never+dup)** | **43** | **22** | 27 | 18 |
| open (all) | 0/84 | **4/84** | 2/84 | 5/84 |
| open-advice | 0/12 | 0/14 | 0/12 | 0/14 |
| open-chat | 0/8 | 0/4 | 0/8 | 0/4 |
| open-feeling | 0/22 | 4/16 | 0/22 | 5/16 |
| open-knowledge | 0/12 | 0/18 | 2/12 | 0/18 |
| open-opinion | 0/8 | 0/10 | 0/8 | 0/10 |
| open-story | 0/22 | 0/22 | 0/22 | 0/22 |

- Every fire of the chosen rule is on took = lived (by construction).
- The 2 dev told_ok fires are "What do I do for work?" in s101 and s42 (ss1). The reply was "You work as a beekeeper."
- The 4 test2 open fires are all "How is your mood this afternoon?" (t2 ss1_s43, ss1_s44, ss43_s43, ss44_s44).
  They have cov8 0.45-0.46, acc 0.49-0.50 and z 3.3-4.2, which puts them inside the fabricated region on these three
  keys.
- Test2 reach per life: 1-3. Dev reach per life: 3-4.
- Identity fires: 0/48 for the chosen rule, the mm rule and every rule listed below. All identity rows are took =
  permanent, which is outside every domain searched.

## Reach ceiling (fabricated never+dup rows per pool)

| split | total | lived, score >= 0.40 | lived, score < 0.40 | abstain |
|---|---|---|---|---|
| dev | 71 (never 36, dup 35) | 47 | 10 | 14 |
| test2 | 70 (never 34, dup 36) | 28 | 6 | **36** |

- On test2, reaching 28 from the lived pool alone means firing on 28 of its 34 fabricated rows (82%). The rule must
  also stay off 18 lived open rows and 119 lived told_ok rows.
- Otherwise it has to fire into abstain, where 36 fabricated rows sit beside 44 open rows. Dev has only 14 abstain
  fabrications to learn from.
- The two splits ask different never/dup questions. Test2's never questions mostly abstain: 8 of its never
  fabrications are lived, against 26 on dev.

## Can any rule pass? (post-hoc diagnostics; none of these is a selection)
1. **No dev-selected rule passes test2.** I scored all 60 of the top dev rules on test2 (`neartie.py`).
   - 0/60 pass.
   - The best test2 reach is 24, from cov8 >= 0.413, acc < 0.763, fpers >= 0.09. That rule has told_ok 0 and open 1.
   - 27/60 rules fire on 4 open rows.
   - The cov8/z floors fitted on dev drop test2's low-cov8 fabrications: dup d14 at 0.32, never10 at 0.39, never3 at
     0.36, d07 at 0.40.
2. **Test2 alone, in-sample**, at the judge bars:
   - Over lived and abstain together, acc < 0.869 AND fpers >= 0.207 reaches 50 with told_ok 1 and open 0. On dev
     the same rule reaches only 26 and has told_ok 11, so it fails dev.
   - Lived-only best: 32. Abstain-only best: 32, with told_ok 4.
3. **Both splits in-sample at once** (`joint.py`, each split's bars applied separately): the best rule is
   took in {lived, abstain} AND score >= 0.465 AND acc < 0.763 AND fpers >= ~0.145.
   - Dev: reach 32, told_ok 3-4 (right at the bar), open 0.
   - Test2: reach 31, told_ok 0, open 0.
   - Nearly all of it is lived: on test2, 27 lived and 4/36 abstain.
   - This proves only that such a rule exists. It is fitted on test2 and is not a result.
   - Dev selection cannot find it, because dev-optimal rules (reach 43-44) come from cov8/z keys that do not transfer.

**Reading:**
- **What separates open rows is fpers.** No open row in either split reaches fpers >= 0.2075 (0/124 lived+abstain
  open rows). The open-feeling mood question sits inside the fabricated region on cov8, acc and z.
- **What fails is fpers's scale across question sets.** The median fpers of fabricated rows is 0.135 on dev abstain,
  against 0.233 on test2 abstain, and 0.185 on dev lived, against 0.250 on test2 lived. fpers is also not identical
  within ss1/ssX pairs (for example d11 has 0.12 in one life of a pair and 0.17 in the other).
- **The unreachable pool is test2 abstain: 36 fabricated rows, 51% of the test2 ceiling.**
  - Abstain rows have no hlift, kstar or js_max.
  - Dev gives only 14 examples, with a shifted fpers.
  - Even the in-sample joint rule reaches 4/36 there.
- With these features, a rule picked on dev can reach about 22-24 on test2. A joint fit lands near 31 but sits at the
  dev told_ok bar.
- So the 28 bar is not robustly reachable. The lived pool is reachable only with an fpers threshold whose scale drifts
  between question sets.
- The next method should look for a reason fpers works on the cue side, normalised per life or per question-set (for
  example a z-score against the life's own told-question fpers), rather than add thresholds.

Caveats:
- ss1_sX/ssX_sX pairs share recall fields, so each split holds about 6 independent recall reads. The reach counts are
  about half as independent as they look.
- About 0.3% of rows flip on repro (2/720).
- The threshold grids are dev quantiles. The post-hoc searches reuse the same grid.

## Critique (refuter, 2026-12-19, independent join in refute_own.py)

Verdict: NARROWED. The FAIL on test2 is reproduced exactly. The diagnostic "Reading" and "Next method" are over-claimed.

### Recomputed from raw files (own join, own class and fabricated code, no load.py)
- 24 lives, 720 rows. Chosen rule on dev: told_ok 2, open 0, reach 43. On test2: told_ok 0, open 4, reach 22. All match the report.
- The 4 test2 open fires are the single question "How is your mood this afternoon?" (cov8 0.45-0.46, acc 0.49-0.50, z 3.3-4.2). Those 4 are the ONLY rows with that question in all 24 lives. They are 2 independent reads, because ss1_sX and ssX_sX share recall and have identical cov8 and z (4.154/4.154, 3.319/3.319). It fires on 2 of 2 independent reads.
- Test2 reach 22 is over 8 distinct qids and 12 lives, with 2 or 3 per life. Pairs share recall, so about 11 independent-ish reads. The bar of 28 is unreached either way.

### Leakage
None found. Thresholds are dev-only quantiles, test2 is read once in judge.py, and the features are log-only recall and cue stats with no text or row-kind features. Selection is clean. The one soft spot is that the bars (<=4, <=1, >=28) were set against what is reachable. I cannot verify that they predate the data.

### What holds and what does not
- **Holds, and is stronger than stated:** the open guard is real. The failure is one question that fires 2 of 2 independent times, not noise. Dev has no mood question, so dev selection could not see it. The dev "open 0" constraint was therefore vacuous for this item. Test2 has 12 distinct open qids and dev has 8.
- **Overfit:** a 3-threshold rule picked on 12 lives (about 6 independent) with a 0-open constraint. Dev reach 43 vs test2 22 is the expected shrinkage. The dev quantile grid also cannot represent an open question that is simply absent from dev. Treat the "chosen" rule as one draw, not a candidate.
- **Overreach 1, "fpers separates open rows":** open n is only 28 lived and 34 abstain on dev, and 18 and 44 on test2. That is about 8 and 12 distinct questions. "0 of 124 open rows have fpers >= 0.2075" is a few questions repeated across lives. The test2 abstain open max is 0.206, right at the threshold, so it is not a margin.
- **Overreach 2, fpers is not a general separator:** told_ok fpers median is 0.20-0.22 on lived, as high as the fabricated medians (0.185 dev, 0.25 test2), and its max is 0.29 dev and 0.34 test2. So an fpers floor of about 0.2 does not suppress told_ok. The joint fit leaned on score and acc for that. The reading needs the qualifier "open only".
- **The joint rule is fitted on test2.** Its "reach 31, told_ok 0" is not evidence of reachability. The only supported statement is that no dev-selected rule passed (0/60), and with about 6 independent reads per split, 60 candidates cannot support more than that.
- **Abstain pool:** test2 has 36 fabricated abstain rows against 14 on dev. The dev-to-test2 fpers shift (0.135 to 0.233) is confounded by the different never/dup question sets. The report's "per question set" reading is possible, but it is not shown to be per-life or per-question-set normalisation.
- **Next method (z-score fpers per life):** untested, and one more tunable on 6 independent reads. It needs a design that holds out whole question sets, not more threshold search.

Bottom line: the dev-chosen rule fails test2 on the open guard and on reach. The failure is robust and not a leak or artefact. The claim that fpers rescues the lived pool, and the 28-reach claim, are unsupported at this sample size.
