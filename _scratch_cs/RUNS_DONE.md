# Carried-state round, runs done (2026-12-26, host: workstation 3090, seed 42, no AWS)
All 11 queued runs finished, no crashes. LL-R (lived-recall rows hit, of 8) from each run's log; D = reused D3-B default reset arm.

| run | intact | intact-birth | hippo-off | cons-off | both-off |
|---|---|---|---|---|---|
| RC L03 | 3 | 5 | 3 | 3 | 1 |
| RC L04 | 5 | 4 | 0 | 4 | 3 |
| RC L05 | 2 | 0 | 1 | 2 | 2 |
| DC L03 | 0 | 3 | 0 | 1 | 1 |
| DC L04 | 1 | 6 | 0 | 0 | 0 |
| DC L05 | 0 | 2 | 0 | 0 | 0 |
| R2 L03 | 5 | - | 4 | 3 | 1 |
| R2 L04 | 4 | - | 1 | 2 | 0 |
| R2 L05 | 0 | - | 0 | 0 | 0 |
| D L03 | 3 | - | 1 | 2 | 1 |
| D L04 | 6 | - | 3 | 2 | 0 |
| D L05 | 2 | - | 0 | 0 | 0 |

Weekly (v2_weekly_check.py): RC identity 4/4, recall 8/8, fp_claims 2 (fox story named Pixel, intact and lesion), xbind 0, transcript total 14.
DC identity 3/4, recall 8/8, fp_claims 0, xbind 0, transcript total 13.
Blind bundle: _scratch_cs/cs_bundle.sh -> _scratch_cs/judge/ (90 brain items, 75 calibration), key _scratch_data/lives/uu/keys/cs.key.json (git-ignored).
Not yet judged or scored.
