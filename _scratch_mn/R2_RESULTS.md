# R2 results (12-24): day-14 lives not run, no Step 0 passed

Rule (R2_DESIGN.md): a day-14 life runs only after a Step-0 PASS. Neither track passed, so no life ran, no default arm
was needed, no combined s42 run applies, GPU queue untouched, AWS spend $0.

| Track | Switch | Step 0 read (from JSON) | Bar clause hit | Verdict |
|---|---|---|---|---|
| A: SRC (recall_schema) | `Brain(recall_schema=True)` | d1 day-40 top1 on 39 R rows 7 -> 9 (+2); d1b 7 -> 9; d7 2 -> 2; identity kept; engagement 84% linked, parity 50/50. `_scratch_mn/r2_src_step0.json`, `r2_src_step0_read.json` (dant123-wk, RTX 3090, git a335c13e9) | d1 gain <= +2 | KILL |
| B2: XCR (sleep_habit_contract) | `Brain(sleep_habit_contract=True)` | rho~ 0.053 (pre-kill < 0.25), phi 0.021 (pre-kill < 0.30). `_scratch_mn/xcr_step0.json` (dant123-wk, commit 0e9087820) | pre-kill 1 and 2 | KILL (fresh-night partition only; part (b) not measured) |

Scope: both verdicts are on the method on one trunk/one seed (L-dev-04 s42), not on the capability. Six seeds would be owed
before any generalization. Both switches stay default OFF with passing off-identity tests.
Combined SRC+XCR run: undefined (no single candidate passed per track).
