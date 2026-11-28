# Translation S1a read (11-28): BARRIER-DEV (expected-fail, declared)

Prereg `brain/research/2026-11-28-translation-s1a-prereg.md`. Lives KR s319/s320/s321 (1.5B, DEV split), layer 12, 67 item-lives.
Engine run at commit 18d5f162 (pinned worktree `_scratch/wt-eng-translation_s1a`; pool40 s319/s321, pool42 s320, CPU).
The first engine verdict was UNDEFINED (s321 OFF/C written against a stale reference on pool40;
`2026-11-28-translation-s1a-undefined-diagnosis.md`). After the fix, s321 OFF and C were recomputed only (the other 53 s321
units unchanged, spec-hash resumed); the new OFF unit reproduces the banked rows 20/20 (onsets 20/20). Scored through the
spec's own delegate (`tools.engine.specs.translation_s1a.verdict`); `harness_verdict.json` here, the UNDEFINED one kept as
`verdict_noref_UNDEFINED.json`.

## Registered verdict: BARRIER-DEV (`acts`: true)
- Primary H1 DENSE - OFF: diff 0 (b 4, c 4, exact p 1.0; bootstrap 5th pct -4.59). Failed clauses: H1, H3 (DENSE vs SHAM-DENSE),
  H4 (DENSE not below DELTA-NOTEXT by the margin), H5 (refusals).
- Correct replies of 67 (`arms` in harness_verdict.json): OFF 32, C 44, DELTA 39, DELTA-NOTEXT 39, SHAM-DELTA 34, DENSE 32,
  SHAM-DENSE 31, SPARSE-RAW 31, SHAM-SPARSE-RAW 31, SPARSE-PROJ 33, SHAM-SPARSE-PROJ 34; ORACLE-RES (report) 23.
- Every residual write (dense, sparse raw, sparse projected) is at OFF and at its own sham. The delta write (the matrix memory)
  gives +7 over OFF; in-context C gives +12.

## What it means
- A verdict on writing a pooled telling vector into the layer-12 residual stream of the 1.5B cortex: it carries no told fact
  into the reply. Per prereg section 5.5, S0 (dictionary training) is not run. Per section 2, a 1.5B BARRIER does not end
  residual writing by itself (the design's kill needs 0.4B too).
- It agrees with the kv form gate and the local-rule reads: a told fact stored next to the telling is not retrieved by the
  question. The delta write, which writes the matrix memory the question reads, is the only write that helps.
- Seeds: 3 DEV lives, so a lead, not a generalisation.
- Fresh skeptic: pending (to run with the test2 read skeptics after the 12-01 usage reset).
