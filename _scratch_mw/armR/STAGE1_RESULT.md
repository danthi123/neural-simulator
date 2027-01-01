# Branch R stage 1 (reader2 s42 file, six seeds): FAIL -> NO-FLIP. Plan stops (stages 3/5/6 not queued). 2027-01-01 08:45

Scorer: `_scratch_mw/six_read.py --branch R`, sha256 4be222d9... (frozen at arming, unchanged). Full printout:
`SIX_READ_stage1.txt`. Staleness: all six OFF runs at HEAD equal the ss=seed nulls (42 11/11, 43 12/9, 44 11/9,
100 11/9, 101 12/7, 102 11/7), so the bands stand. Engagement: every ON log merges ce68768ed739 and its meta.json
records it; every shuffled log merges f73809c67034.

| seed | ON R/E | OFF R/E | dR | dE | no-harm |
|---|---|---|---|---|---|
| 43 | 12/11 | 12/9 | 0 | +2 | fail |
| 44 | 12/10 | 11/9 | +1 | +1 | fail |
| 100 | 11/8 | 11/9 | 0 | -1 | pass |
| 101 | 15/6 | 12/7 | +3 | -1 | pass |
| 42 seen | 15/8 | 11/11 | +4 | -3 | (not counted) |
| 102 seen | 13/8 | 11/7 | +2 | +1 | (not counted) |

- Rule 1 (unseen 43/44/100/101): mean dR **+1.00** < +1.5 bar; min dR 0 ok; mean dE +0.25 ok. **FAIL.**
  +1.00 is inside the null-vs-null noise floor for these four seeds (dR 1.25).
- Rule 2 (no-harm per seed, 4/4 needed): **2/4. FAIL.** Literal A1: 1/4.
- Rule 4 (shuffled): real six-seed mean dR +1.67 vs shuffled -0.50 (passes), but the shuffled runs break the intact
  arm (6a), so the content control is UNDEFINED per N1. Loops 0 everywhere; abstain/empty rises 0.
- Stage 2 weekly (`_scratch_tu/v2_weekly_check.py`, 12 files): per-seed guard FAILS (s43 recall 7 vs 8 and xbind 1 vs 0;
  s44 identity 3 vs 4, fp 1, xbind 1 vs 0; s100 fp 1). Pooled, ON is cleaner on role errors: first-person claims of
  the user's facts 2 vs 9, cross-bindings 2 vs 4, identity 23/24 vs 20/24.

Verdict: reader2 is a NO-FLIP on the METHOD "one LoRA reader merged into the cortex". Its s42/s102 gains were mostly
seed-specific; on unseen seeds the memory gain is within noise. What it does carry: fewer role swaps (the brain stops
claiming the user's facts as its own) — consistent with SKEPTIC_RESULT's "mostly my/your fixes". The capability
(speak the recalled episode: in-life 31/36 right episodes not spoken, `_scratch_d1s/RESULT.md`) stays open.
