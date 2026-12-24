# CAE v2 (cae2) EXPLORE: not run (Step 0 KILL)

Rule: EXPLORE runs only if cae2 passed its TEST bars. Source: `_scratch_sa/step0_cae2.json` (commit fb0ecf53c).

| Bar | Value | Needed | Result |
|---|---|---|---|
| T1 ASK on no-'?' test asks | 0.929 (157/169) | >= 0.93 | FAIL (one item short) |
| T2 TELL on test tellings | 0.973 (632) | >= 0.97 | pass |
| T3 ASK on typed-'?' probes | 1.000 (454) | >= 0.99 | pass |
| T4 generic accuracy | 0.744 (32/43; host 0.488) | >= 0.75 | FAIL (one item short) |

Verdict: KILL for Step 0, so EXPLORE verdict is UNDEFINED (not run).

Not run, by rule: the 5 d1b-style life lines (E1-E4), the generic-set replay on/off, the owner-chat replay on/off
(recall-engaged asks, tellings stored, name question from self episode). No GPU queue lines, no AWS spend, no owner
transcript touched. `Brain(act_read='cae2')` stays default OFF.
Remaining misses are imperatives (4), creative requests (3), one correction, 3 tell_looks_q: the memory-dependence idea (C).
