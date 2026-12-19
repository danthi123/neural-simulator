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
