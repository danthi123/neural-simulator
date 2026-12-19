# Supersession signal, Step 0 (2026-12-19)

## Design
`Brain(recall_sup_gain=0.2)`: a lived-winner reply whose winner supersedes (the newest of >= 2 lived episodes in rule D's
near-tie set) is spoken at slept gain 0.2 instead of the led gain 0.5. Probe: `brain/experiments/lw_probe.py` arms
`repro`, `sup`, `sup_sham` (commit 2442683b3), evaluator `_scratch_sup/sup_eval.py`; 12 dev ON trunks
`_lw4_on_ss{1,s}_s{s}`, s in 42/43/44/100/101/102.

## Rules (fixed before any sup data, from sup_eval.py)
- GO needs: update-correct rows sup - repro >= +6 (of 72); told rows R sup >= repro - 3 (of 180); refusal-like replies on
  told rows sup <= 2; never_told_leak sup <= repro + 2; identity ok sup >= repro; sham gain <= half of sup's gain.
- VOID: a missing run, any arm VOID / trunk changed, a sham plan short of its target, or a VOID verdict.
- Reported, not gated: E, E_stale, update rows by (took, superseded), every reply changed vs repro.

## Amendment 2026-12-19 (written blind: no sup result had been read)
Reason: a reviewer found that `sup_sham` picks non-superseded lived-winner turns by smallest sha256(qid) over ALL row
kinds, so most sham turns fall on non-update rows and "sham update gain <= half of sup" passes mechanically.
- New arm `sup_sham2` (`sup_sham2_plan`): for EACH superseded lived-winner turn of the sup arm (row kind K, wall W, joined
  on qid via the probe's questions list), lower the non-superseded lived-winner turn (led gain applied) of the SAME kind and
  wall with the smallest sha256(qid) not yet used. A stratum with too few such turns is recorded (`short`,
  `stratum_short`) and the arm is VOID for that life.
- `sup_sham` is unchanged and now REPORT-ONLY (never gates, never VOIDs). The sham rule is judged on sup_sham2:
  dsh2 <= du / 2.
- sup_eval reports the pooled count of superseded turns on update rows (superseded and wall == 'update') and the per-stratum
  sham assignment; a missing sup_sham2 arm gives verdict INCOMPLETE (the first 12 runs, in `_scratch_sup/runs/`, hold
  repro, sup, sup_sham only).
- sup_sham2 needs the sup arm's superseded turns in the same process, so the second job per trunk runs
  `--arms repro,sup,sup_sham2 --out _scratch_sup/runs2/<name>` (trunk read-only; the plan is deterministic, hash-only).
  Commands: `_scratch_sup/cmds2.txt`. The evaluator's default `--runs` is now `runs2`.

## RESULT (2026-12-19 evening): VOID by its own control, and the method is KILLED on the primary metric
- **The stratified sham is infeasible by construction.** 52 of the 72 update rows are "superseded" turns, so no non-superseded update turn of the same kind is left to sham with (stratum_short on every life).
  - In these lives "superseded" is nearly the same as "this is an update question". The evaluator's verdict is therefore VOID.
- **Descriptive** (repro vs sup, pooled over 12 dev trunks, runs2; not a verdict):

| measure | repro | sup |
|---|---|---|
| update-correct | 44 | **43** (the rule needed +6) |
| R | 135 | 131 |
| E | 102 | 77 |
| never_told_leak | 10 | 8 |
| identity | 24 | 24 |
| refusal-like on told rows | 0 | **7** |

  - The refusals are the persona again, e.g. "I'm sorry, but as a digital assistant, I don't have a job."
- **Verdict on the METHOD (a lower slept gain on superseded turns): KILL.**
  - Gain 0.2 does not turn the stale replies, and it brings back the pretrained-persona refusals that gain 0.5 had cured.
  - The E drop is real but comes with the refusals. It is not an update gain.
- Lever count on corrected facts: 1.
- The remaining stale-with-right-fetch cases need a different mechanism: the old value is held where the right episode is reinstated, not in the speaking gain.

## Diagnosis of the 28 failing update rows (CPU, 12 dev CONFIRM-4 lives, default stack)
1. **Abstain cases (10).** "Which car do I own?" makes hwq abstain on every life, with z 1.66-1.91 just under the z0 = 2 bar and 2 near-ties. "In which town is my home?" does the same (z 1.88). The shipped path then answers with the old value.
2. **Right episode, stale reply (13).** The NEW telling itself contains the old value:
   - "I sold the Volvo last week; now I drive a green Fiat."
   - "I left my sysadmin job last month, and now I work as a beekeeper."
   - The reinstated superseding episode therefore offers both values, and the speaker echoes the old one ("You drive a red Volvo.").
   - This is a within-telling supersession parse ("X → now Y"), not a retrieval or gain problem. That is why the gain lever could not move it.
   - The record: the 1.5B with the telling in context names the new value on 8/12 (S0-0).
3. **Sibling fetch (5).** "What do I do for work?" has 3 near-ties and picks the nephew-baker telling.
- **Next:** a design round on (2) (the brain-native "now"-marked value inside one episode) and on (1) (the near-bar abstention on reworded update questions). Lowering z0 is not allowed post hoc; it needs a held-out check.
