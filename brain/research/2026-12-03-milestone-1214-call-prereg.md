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
