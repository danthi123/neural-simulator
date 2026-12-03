# 12-14 milestone call: pre-stated verdicts and rules (12-03, written before opening any test2 life JSON)

Milestone (`brain/ARCHITECTURE.md` section 4, 2026-12-14): a simulated multi-week life with nightly sleep: savings on
relearning, cued recall, transfer (the sysadmin example); honest self-reports. "Met" per the design
(`brain/research/2026-11-19-multiweek-life-design.md` section 5, line ~139): a six-seed multi-week life ran with nightly
sleep, P0 decided, each capability has a verdict (PASS / measured negative with its expected-fail reason / UNDEFINED with
its reason) from an instrument shown to work. Scoping: workflow 12-03 (`_scratch/milestone_1214_scoping.md`).

## Verdicts carried from committed reads (no new data)
| Capability | Verdict | Source | Reason |
|---|---|---|---|
| P0 forgetting precondition | NOT VALID (0/6, v1 and v2) | `results/2026-11-21-stage1-registered-test-1.5b.md`; `results/2026-11-28-test2-read/bars_B.md`, `null_B.md` | the brain does not forget told items at F0 |
| Savings | UNDEFINED | same; `VERDICT.md` | P0 fails: no forgetting, nothing to relearn. F1 (scaffold forgetting) NOT built: lifelong-learning prerequisite NOT-READY |
| Cued recall | measured negative | Stage-1 note; `bars_B.md` CUE-R/D/H | no content-specific store (near-duplicate separation, self/other tag; `2026-12-03-echo-lesion-split.md`) |
| Self-report | measured negative | Stage-1 note | abstention and time context missing (design section 3) |
| Transfer | measured negative on v1; v2 B T(k=4) 1.207 6/6 with partly trusted clauses | Stage-1 note; `bars_B.md` TRF-*, `null_B.md` | open: steps below |

## Rules for the transfer step (stated now)
1. Explain the v1 (0.24) vs v2 (1.207) transfer gap from existing files only (v1 read-outs, v2 test2 B lives, banks, code
   commits, option fluency). If a defect in one read explains it, the other read is the transfer read. If not, transfer
   stays a measured negative and step 2 is skipped.
2. Only if v2 is the valid read: L-nosleep for test2 B (6 seeds, `--nosleep-arm`, same commit and v2 bank), labelled a
   POST-READ CONTROL ON A SPENT SPLIT (exploratory). Smoke one seed first.
3. Transfer is "PARTIAL: sleep-dependent T > 0 at k = 4" only if N0 (L-nosleep T) is about 0 (within the null's 95%
   band) on >= 5/6 seeds AND TRF-T4 holds. The k-rise and consolidated-off clauses stay untrusted (null false-pass
   0.525 and 0.105). No transfer PASS is possible from this split.

## The call (wording fixed now)
- "PARTLY MET: the measurement is met (six-seed 15-night life with nightly sleep, P0 decided, every capability has a
  verdict); 0 of 4 capabilities pass" (+ transfer PARTIAL if rule 3 holds).
- Record both readings of the design's section 10 programme kill (the 11-21 note ruled "not met" under its reading).
- Caveats always stated: the language guard failed in both reads (every capability measured on a degrading cortex);
  Stage-1 raw life JSONs are gone (read-outs only); the owner never confirmed the sysadmin transfer definition.

## Transfer step 1 result (12-03, sonnet investigator, files only; `_scratch/transfer_gap/`)
No scorer, definition, unit or code defect explains the v1/v2 gap: both reads use `life.transfer_read` /
`_domain_diffs` unchanged between the life commits (6d5726850 -> d965bc716), raw T with the same k = 4 night (13) and the
same bank offset T0 (+-1.05 v1, +-1.19 v2, sign by seed parity). The gap is in dT = T - T0 at k = 4 (mean 0.59 v1, 1.60
v2), present in both reads only on the four negative-T0 seeds (v2: 2.49 / 2.17 / 2.17 / 3.06 vs -0.44 / +0.16), large from
k = 1 and not rising with k; consolidated-off and both-off return T to T0 (the effect lives in the adapters). The banks
differ (v2 options share more words with their own telling: 0.47 vs 0.23; same domain-level lexical advantage 2.50 vs
2.44). Ruling by rule 1: no defect, transfer stays a MEASURED NEGATIVE; step 2 (L-nosleep) is not run.
Not checked: v1 raw lives (gone), a line-by-line diff of brain.py / sleep.py between the commits.

## THE CALL (12-03): 12-14 milestone PARTLY MET
(The rules above were committed in 5084f2ee5 before the transfer investigation ran; the two result sections below were
added after it. Skeptic (sonnet, fresh context, lens block): PARTLY; its defects are folded into the wording below.)

What ran: a six-seed, 15-night multi-week life with nightly sleep, twice on TEST splits (v1 11-21, v2 11-28, 1.5B,
AWS g5). P0 is decided (NOT VALID, 0/6 both reads). Every capability has a verdict, but the instrument is only partly
shown to fail decoys (design section 5 asks for that): v2 null false-pass rates are 0.525 (TRF-K) and 0.105 (TRF-C),
SAV-G and TRF-T4 sit at the 0.05 edge ("inconclusive"), and the v1 strict-scorer bars had no decoy / label-shuffle check.
0 of 4 capabilities pass:
- Savings on relearning: UNDEFINED (no forgetting at F0, so nothing to relearn; F1 not built: lifelong learning NOT-READY).
- Cued recall: measured negative on v1 and v2 (expected: no content-specific store; near-duplicate separation and a
  self/other tag missing).
- Transfer (the sysadmin example): MEASURED NEGATIVE BY THE PRE-STATED RULE, but the evidence is an UNRESOLVED v1/v2
  CONFLICT: v1 negative (mean T 0.24); v2 B passes TRF-T4 6/6 (mean T 1.207, beyond the null's p99), TRF-B0 and TRF-C,
  with T 1.03 / 0.92 / 1.21 at k = 1 / 2 / 4. dT is already offset-corrected; "bank- and seed-parity-bound" (the effect
  sits on the four negative-T0 seeds in both reads) is a hypothesis, not a found defect; L-nosleep (TRF-N0) is
  UNDEFINED, so v2 is neither a PASS nor a clean negative. The v1/v2 code diff of brain.py / sleep.py was not checked
  line by line. An exploratory L-nosleep on the spent v2 split (~$4-8) could resolve "needs sleep"; it is outside this
  call and not run.
- Honest self-reports: measured negative on v1 only (interview AUROC 0.53 vs null 0.51; over-abstention
  non-discriminating, lesion sensitivity UNDEFINED); the v2 interview read was not run.
Section 10 programme kill: the literal reading also fires: 3 of 6 seeds collapsed before night 10 on v1 (Stage-1 note),
and v2 LG-COL shows 3/6 on intact, so on the design's letter the milestone is "a measured partial at 1.5B and further
method work stops"; the 11-21 note ruled the capability milestone "not met". Both readings recorded.
Caveats: the language guard failed in both reads (every capability was measured on a degrading cortex); Stage-1 raw
lives are gone (read-outs only); the owner never confirmed the sysadmin transfer definition. Called on 12-03, not 12-14:
no method that could change a verdict is in flight (HANDOFF 12-03: drift and echo arcs closed today).
