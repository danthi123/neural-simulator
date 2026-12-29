# Broken replies in the living brain: diagnosis (12-29, CPU only, existing files)

Verdict after the skeptic pass: **NARROWED**. Slept adapters raise judged-broken replies; "full gain" as the cause is a one-trunk lead; the
reported base-cortex floor is mostly a token-cap artefact; truncation is not established. Nothing here is a six-seed claim.

Sources: `_scratch_br/{PLAN,ANALYSIS,RANK}.md`, `analysis.json`, `table.parquet` (30,234 rows, 13,910 judged). Plans 505e0d2e0 and 3ca2f790d
were committed before their numbers; results 342d1e350, 5f1887768, 8261e9db0.

## 1. What "broken" is
The judge's per-reply flag (`_scratch_uu/SPEC.md`): not a coherent turn (word salad, speaking as Dan, or empty). The judge-free proxy is weak
(agreement .744 against .638 for always-0, precision .739, recall .45; on hippocampus-off rows P(judge broken | proxy 0) = .76), and it has false
positives, so it is **not** a lower bound. Levels from different judge bundles are not comparable (`rm` is more lenient than `d3b` on identical text).

## 2. Numbers
**Component, default condition D** (seeds 42/102, lives L-dev-03/04/05, days 7 and 14, n = 180 per arm, re-read from the table for this note):

| arm | broken | empty | broken among non-empty |
|---|---|---|---|
| intact | .550 | 0 | .550 |
| hippocampus-off (adapters only) | .844 | 0 | .844 |
| consolidated-off (adapters off) | .272 | .189 | .103 |
| both-off | .339 | .233 | .138 |

- Every empty here is think-only: an unclosed `<think>` cut at the 120-token cap (`Cortex.speak`), stripped, then forced to broken. That is a
  harness/decode defect, not base-cortex incoherence.
- The pooled 1045-item figures in `ANALYSIS.md` (.849/.604/.350/.374) mix 10 conditions, including carried state and gist. Quote D.
- The hippocampus helps only where it fetches (post hoc): not fetched, intact equals hippocampus-off on 99.5% of items; fetched a lived episode,
  .361 against .834. The lived winner is spoken at adapter gain 0.5; gain and reinstated text are not separated.

**Onset.** At or before day 7 (6 nights), the first checkpoint: hippocampus-off .756 at day 7, .933 at day 14. Cells at days 25 and 40 are n=15, one
life. The 40-day "onset at day 40" is proxy-only: unjudged. Turns inside the life show no collapse by proxy (unjudged).

**Turn type** (judged, lived arms): uncued-use probes .630, cued .583, control .354 (UU minus control +.275 [.24, .32]). Standard questions: unjudged.

**Form.** Adapter arms break as replies in Dan's voice and style (first-person start .337 broken against .084 non-broken, hippocampus-off).
Adapters-off arms break as empties and stock repeats. "No end punctuation" is **not** truncation: 65% of Dan's scripted turns have none.

**Norm / KL.** One recorded point (L-dev-04 s42, night 29): norm 979, held-out KL 2.71. Gain x0.5 gives KL .97 with recall held; x0.25 KL .45 with recall
down (`_scratch_mn/DIAGNOSIS.md` s6). No kept life has a per-night norm log.

**Switches** (paired): reader v1/v2 -.09; carried state +.40 to +.48 (all four arms break, so a harness/state effect); morning gist +.15; every-turn
reminding about 0; flip #1 stack -.305 (proxy only: unjudged).

## 3. Ranked fixes (judgment on the record, nothing run; detail in `_scratch_br/RANK.md`)
1. **Dream nights v2** (adapters rebuilt nightly from frozen-cortex targets). Expected to remove accumulation and the user-voice gradient.
2. **Homeostatic dose** (one adapter gain per day, set from the brain's own speech drift). Only if #1 reads PARTIAL or NO FIX.
3. **Think-only floor** (keep decoding after an empty post-`</think>` reply; declared scaffold). On D it is .19 to .23 of adapters-off replies, about 0 of intact.
4. Nightly rebuild with plain replay: only as #1's mechanism split.

Excluded as already killed: renorm variants, lower lr / higher rank, keep bank, decode vetoes, cue-licensed gains.

Untested alternative (skeptic, confirmed by reading `brain/sleep.py`: the default replay branch is cross-entropy over all positions, Dan's turn
included): replay teaches the adapters to write as Dan. #1 removes it together with everything else, so #1 cannot isolate it. A replay-loss mask is a
separate cheap arm; check the HFC `frame_bind` record first.

## 4. Step 0 for #1: DV-BR (CPU only, zero GPU)
Bars are in `RANK.md` s3. Run only on a VALID run (E1-E7). **Amendment A1 (12-29, before any DV result file exists):**
- B0: drop the truncated-share marker (it measures Dan's style). Label "adapter damage present" if either remaining marker (first-person start,
  mean words) misses.
- B1 first bar: compute broken(DV-h) - broken(DV-b) paired on items whose DV-b reply is non-empty (<= +.10, CI upper < +.20). Empties flatter the
  contrast. This is stricter than before.
- Report every arm's empty rate as its own column.

FIX also needs DV-h minus D-h <= -.30 and DV-i minus D-i <= -.15 (CI upper < 0), unchanged.

## 5. What it means for dream nights v2 and a second default flip
- Dream nights can fix the adapter share but cannot show a full fix: one seed, 14 days, and its own G2 bar tolerates about .6 broken.
- A collapse onto one stock reply would score as broken, so read the transcript whole.
- No second default flip is ready from this. Route: the design's LEAD plus DV-BR FIX, six seeds (42/43/44/100/101/102), a 40-day life on at least 2
  seeds, the weekly transcript, a skeptic, then the owner's chat and go (`RANK.md` s4). Any lower-dose or adapter-removing fix must also report
  answer rate: adapters-off arms return empties that intact does not.
- State at writing (about 12:35): the 3090 queue held flip #1 long-life replication (L-dev-04, seeds 101/102, 4 jobs), **not** dream nights; dream
  nights had only a CPU smoke running and no GPU result directory.

## 6. Skeptic (fresh context), quoted
> "**Overall: NARROWED.** The adapter contrast survives. The base-cortex floor and the truncation/form reading are REFUTED as stated."

> "On the fresh-session probe harness (dev lives, seeds 42/102, days 7 and 14, default condition), slept adapters raise judged-broken replies from
> about .10 to .14 among non-empty adapters-off replies to .55 intact and .84 with the hippocampus off. This is present at the first checkpoint and
> consists largely of replies in Dan's voice and style."

> "Truncation is not established. Full gain as the cause is a one-trunk lead. Standard-question, in-life and 40-day levels are unjudged, and nothing
> here supports a six-seed claim."

Where run: the D contrast is from `d3b` result files; the skeptic's `tools/where_ran.py` summary for d3b/cs/mg/rm is mixed (workstation 36, AWS 6,
unknown 20 of 62 files). No GPU used for this analysis.
