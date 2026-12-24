# RESULTS v3: cae3 (act_read='cae3'), 12-24

Verdict: KILL. EXPLORE was not run (rule: if the build KILLed, run nothing). No local queue entries, no AWS spend,
no generic or owner-chat replay beyond the Step 0 generic set already scored. Switch stays default OFF.

Step 0 TEST (bars identical to cae2; source: `_scratch_sa/step0_cae3.json`, `brain/research/2026-12-24-cae3.md`):
| Bar | cae3 | cae2 | Needed | Result |
|---|---|---|---|---|
| T1 ASK, no-'?' test asks (169) | 0.935 (158) | 0.929 (157) | >= 0.93 | pass |
| T2 TELL, test tellings (632) | 0.968 (612) | 0.973 (615) | >= 0.97 | FAIL (613 needed) |
| T3 typed-'?' test probes (454) | 1.000 | 1.000 | >= 0.99 | pass |
| T4 generic accuracy (43) | 0.744 (32) | 0.744 (32) | >= 0.75 | FAIL (one short) |

EXPLORE (E1-E4): not run (UNDEFINED by design, gated on Step 0).
Why: the frozen cortex's reply-start expectation is mostly style tokens; r3 on missed asks (0.41-0.86) overlaps top tellings (0.76-0.85).
Next method class: memory dependence for imperatives only, or calibration from the brain's own lived outcomes.
