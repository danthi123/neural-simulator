# Translation S1a read (11-28): BARRIER-DEV (expected-fail, declared)

Prereg `brain/research/2026-11-28-translation-s1a-prereg.md`. Lives KR s319/s320/s321 (1.5B, DEV split), layer 12, 67 item-lives.
Engine run at commit 18d5f162 (pinned worktree `_scratch/wt-eng-translation_s1a`; pool40 s319/s321, pool42 s320, CPU).
The first engine verdict was UNDEFINED (s321 OFF/C written against a stale reference on pool40;
`2026-11-28-translation-s1a-undefined-diagnosis.md`). After the fix, s321 OFF and C were recomputed only (the other 53 s321
units unchanged, spec-hash resumed); the new OFF unit reproduces the banked rows 20/20 (onsets 20/20). Scored through the
spec's own delegate (`tools.engine.specs.translation_s1a.verdict`); `harness_verdict.json` here, the UNDEFINED one kept as
`verdict_noref_UNDEFINED.json`.

## Verdict: BARRIER-DEV (`acts`: true), post-fix hand rescore via the delegate, not an engine verdict
- Primary H1 DENSE - OFF: diff 0 (b 4, c 4, exact p 1.0; bootstrap 5th pct -4.59). Failed clauses: H1, H3 (DENSE vs SHAM-DENSE),
  H4 (DENSE not below DELTA-NOTEXT by the margin), H5 (refusals).
- Correct replies of 67 (`arms` in harness_verdict.json): OFF 32, C 44, DELTA 39, DELTA-NOTEXT 39, SHAM-DELTA 34, DENSE 32,
  SHAM-DENSE 31, SPARSE-RAW 31, SHAM-SPARSE-RAW 31, SPARSE-PROJ 33, SHAM-SPARSE-PROJ 34; ORACLE-RES (report) 23.
- Every residual write (dense, sparse raw, sparse projected) is at OFF and at its own sham. The delta write (the matrix memory)
  gives +7 over OFF (exact p 0.118) and +5 over SHAM-DELTA (p 0.23, bootstrap 5th pct -0.96): a lead only; in-context C
  gives +12. DELTA-NOTEXT is identical to DELTA (text path 0 rows), so it carries no independent information.

## What it means
- A verdict on writing a pooled telling vector into the layer-12 residual stream of the 1.5B cortex: no reply gain at the
  ppl-guarded gain 0.5 (above it, at gain 2, DENSE carries told content: knows 51 against SHAM 20, echo 26 against 7, and ok falls to 20). Per prereg section 5.5, S0 (dictionary training) is not run. Per section 2, a 1.5B BARRIER does not end
  residual writing by itself (the design's kill needs 0.4B too).
- It agrees with the kv form gate and the local-rule reads: a told fact stored next to the telling is not retrieved by the
  question. The delta write, which writes the matrix memory the question reads, is the only write with a lead (+7, not significant).
- Seeds: 3 DEV lives (67 item-lives clustered in 3 lives), so a lead, not a generalisation.
- Fresh skeptic: pending (to run with the test2 read skeptics after the 12-01 usage reset).

Skeptic (12-01, sonnet): PARTLY-REFUTED. Numbers match `harness_verdict.json`. Corrected above: (1) "carries no told fact into the reply" held only at the ppl-guarded gain 0.5; at gain 2 DENSE carries told content (knows 51 vs SHAM 20, echo_verbatim 26 vs 7) and ok falls to 20; (2) "only write that helps" overreached: DELTA-OFF +7 (exact p 0.118) and DELTA-SHAM +5 (p 0.23, bootstrap 5th pct -0.96) are a lead only, and recall-per-drift read 5 reuses the +7 with the same caveat; (3) DELTA-NOTEXT is identical to DELTA in every column (text path 0 rows), no independent information; (4) `translation_s1a/verdict.json` still says ERROR-SMOKE (stale) and `harness_verdict.json` is a hand rescore through the delegate (no commit or host recorded, s321 OFF and C recomputed after the stale-reference fix), not an engine verdict; (5) 67 item-lives are clustered in 3 lives. where_ran reports unknown; recorded fields give nodes pool40 (s319, s321) and pool42 (s320), CPU, per ENGINE_STATE; pool40 held a stale reference file for s321 (the cause of the first UNDEFINED).
