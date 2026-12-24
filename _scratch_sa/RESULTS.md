# CAE (cortical act expectation) - RESULTS

Verdict: KILL. Step 0 (birth read, 1.5B raw cortex) failed K1, K3, K4. Per DESIGN.md the EXPLORE bar runs only if Step 0 passes, so nothing further was run (no life_long arms, no life_weekly A2, no AWS spend, no generic or owner-chat replay).

| Bar | Value | Needed | Result |
|---|---|---|---|
| K1 ASK rate, S1 (337 no-'?' life asks) | 0.911 | >= 0.95 | FAIL |
| K2 TELL rate, S3 (560 stored tellings) | 0.977 | >= 0.97 | pass |
| K3 ASK rate, S2 (394 typed-'?' probes) | 0.939 | >= 0.97 | FAIL |
| K4 generic S4 accuracy (with fallback) | 0.721 (host 0.488) | >= 0.80 | FAIL |
| K5 abstain rate S1+S3+S5 | 0.017 | <= 0.10 | pass |

EXPLORE X1-X4: not run (gated on Step 0). Details: section 7 of _scratch_sa/DESIGN.md and _scratch_sa/step0_cae.json.
Switch stays default OFF; next method for imperatives/creative: C (memory dependence).
