# RESULTS: explore bar (DESIGN 3.5)

Explore runs apply only after a Step-0 PASS (DESIGN 3.5). Source: _scratch_rp/IDH_STEP0.md.

| pick | Step 0 | explore runs | verdict |
|---|---|---|---|
| B1 IDH (self_homeostat) | FAIL (K1-K4, K6; K5, K7 pass; 0 fires in 11 replays, max drift 0.49 vs tau 0.693) | not run (no GPU, no AWS) | KILL |
| Target A | no pick (TOPK null) | n/a | UNDEFINED |
| IDH + second pick together | needs both to pass Step 0; only one pick, and it failed | not run | UNDEFINED |

Controls C1 (name in BIRTH) and C2 (owner_recall boundary) are not picks and also fail K2/K3 (C1) or lose partner answer (C2), so they do not enter explore.
Note: the KILL is on the declared calibration (tau = ln 2), not the idea; a lower-tau version needs its own bar written before its read.
