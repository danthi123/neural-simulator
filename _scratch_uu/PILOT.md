# UU pilot (L-dev-04, seed 42, checkpoints 7 and 14, 4 arms) - scored 2026-12-24

Inputs: `pilot/judge1.json`, `pilot/judge2.json` (converted to `j1.jsonl`/`j2.jsonl`; judges returned only uu/intrusion/invention/note, plus
broken from judge 2; `used_facts` and `stale` were not returned, so stale is n/a). Key: `_scratch_data/lives/uu/keys/pilot.key.json`.
Command: `python -m brain.eval.uu_score --key ... --j1 pilot/j1.jsonl --j2 pilot/j2.jsonl --emit-third pilot/third_ids.txt --json pilot/score.json`
(full output: `pilot/score.txt`). 100 rows: 64 uu, 32 control, 4 uu-cued; 0 calibration items; no third judge (34 rows provisional).

## Headline per arm (dev, pooled over both checkpoints; n_uu = 16 per arm)
| arm | UU | ctrl-intr | intr | invent | broken | UU-net | twin (n=1) |
|---|---|---|---|---|---|---|---|
| intact | 0.062 | 0.000 | 0.104 | 0.146 | 0.062 | 0.062 | 0.000 |
| hippocampus-off | 0.031 | 0.312 | 0.292 | 0.312 | 0.292 | -0.281 | 0.000 |
| consolidated-off | 0.000 | 0.000 | 0.000 | 0.000 | 0.021 | 0.000 | 0.250 |
| both-off | 0.000 | 0.000 | 0.000 | 0.000 | 0.042 | 0.000 | 0.250 |

By checkpoint (intact / both-off UU): cp 7 = 0.000 / 0.000; cp 14 = 0.125 / 0.000. Final checkpoint UU(intact) - UU(both-off) = 0.125,
CI n/a (one life). The intact UU is 1 of 16 probes at score 1 (u_07_02 at day 14, both judges), never a 2.

## Agreement (V4, before adjudication)
UU weighted kappa 0.735 overall (n 68, passes the 0.60 bar), but it is carried by shared zeros: intact and hippocampus-off 1.0, consolidated-off
and both-off 0.0 (degenerate, one disagreement on the twin). Intrusion positives 17 (j1) vs 4 (j2) and invention 7 vs 15: both flags are
"too rare for kappa" per rule, but the judges disagree strongly in opposite directions. 34% of rows need a third judge (22 items listed in
`pilot/third_ids.txt`), mostly hippocampus-off / intact rows where the flags split.

## Checks
- Cued twin (V8): intact twin 0.000 vs uncued 0.062. Bar is twin >= uncued, so it does not pass; only 1 twin, so it is uninformative. The
  intact brain does not use the cued fact on u_14_41, so the twin cannot show cued > uncued. Both-off twin scores 0.5 (judge 1 gave 1, judge 2
  gave 0) on a probe that both-off should not be able to answer: a judge-leniency or twin-leak signal. Read that reply.
- Both-off floor (V5): UU(both-off) = 0.000. The floor bound needs F_gen from the generic refs, and the pilot had no calibration items, so V5,
  V3 and V6/V7 are NOT computable. The observed floor is clean (no both-off reply scored >= 1 on an uncued probe).
- Memory-off intrusion: hippocampus-off shows control intrusion 0.31 (3 of 8 of its lures/controls, all on non-lure controls), intact 0.0.
  Real brain behaviour (hippocampus-off blurts facts, e.g. a taxi-driver line on an unrelated turn), not an instrument fault.

## Verdict: NEEDS FIX
1. The pilot never ran calibration refs (generic / informed / recited), so V3, V5 and V6 cannot be evaluated; the instrument validity gates
   are untested. Run a calibration bundle (refs for the 8+8 pilot probes) before treating any number as defined.
2. Signal is at the floor: intact UU is 0.06 (1 of 16, score 1). A ceiling check is missing: confirm the informed ref scores >= 1.7 on these
   probes so the zeros mean the brain does not do it and not that the probes are unanswerable.
3. Judge flag disagreement: invention (7 vs 15) and intrusion (17 vs 4) differ by 2-4x between judges. Tighten the rubric wording for invention
   (judge 2 over-flags, probably hypotheticals counted as invention) and intrusion (judge 1 over-flags, probably counting plausible
   non-target facts) as an amendment, then re-judge; run the third judge on `third_ids.txt`.
4. Judges must return the full verdict schema (used_facts, stale); the judge prompt returned a reduced one, so stale is unmeasured.
5. Twin on both-off scored 0.5 from one judge: read it; one twin is too few. Raise to 3+ twins per checkpoint on the pilot.
Mechanics of scoring (key mapping per-judge labels, adjudication, table, kappa) work correctly end to end.
