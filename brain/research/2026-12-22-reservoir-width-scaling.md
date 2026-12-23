# Reservoir width scaling: is n=8192 > n=1024 about width, parameters, or learning rate? (2026-12-22)

**Status.** EXPLORE (no prereg). Seed 42 full-stream (81.8M tokens) unless noted. Follow-up to
`2026-12-22-growth-curve-yardstick.md` (arm `eprop_kp_E`, fixed random dense Wrec, learned Ein/Wout, KP feedback).
Owner question: "If n=8192 was better than n=1024, what about n = a much higher number?"
Code: `brain/experiments/growth_yardstick.py`, `brain/experiments/growth_sparse.py`. Results (when done):
`brain/experiments/results/reservoir_width/`.

## Arms (all queued, full stream)
| arm | n | k active | lr | question it answers |
|---|---|---|---|---|
| dense | 2048 | all | 0.003 | width curve |
| dense | 4096 | all | 0.003 | width curve |
| dense | 1024 | all | 0.001 | lr control (same lr as n=8192) |
| dense | 8192 | all | 0.001 | seeds 42/43/44 (replication) |
| sparse | 8192 | 1024 | 0.01 | sparse vs dense at matched width |
| sparse | 65536 | 1024 | 0.01 | matched per-token compute vs dense n=1024; width x8 beyond 8192 |
| sparse | 65536 | 256 | 0.01 | cost of fewer active units |

Known confounds: (1) lr 0.001 vs 0.01; (2) parameters and per-token compute scale ~2*V*n for dense;
(3) sparse arm changes the optimiser (lazy factored RMS, clip 3), block-64 k-WTA, and bf16+SR at n=65536.
So sparse-vs-dense differences are method differences, not pure width. Single seed except n=8192.

## Predictions (written before any new result is in)
Reference numbers (dense, 81.8M held-out NLL): n=1024 lr0.01 5.222 (slope ~0, first-1M change +0.90); n=8192 lr0.001 4.710
(slope -0.133, first-1M change +0.17); BPTT 4.831.

**H1 - width itself helps.** Dense loss falls monotonically with n at a matched lr: n=2048 ~5.05, 4096 ~4.85, 8192 4.71, with
diminishing returns (a + b*n^-c, c ~ 0.5-1). The n=1024 lr0.001 control still ends clearly worse than 4.71 (>= 4.95). Growth slope
becomes more negative with n (plateau n moves later). Seeds 43/44 at n=8192 land within +-0.03 of 4.710. Sparse n=65536 k=1024
beats dense n=1024 (5.22) by a wide margin at equal per-token compute and beats sparse n=8192 by 0.05-0.20.

**H2 - the gain is parameters/compute, not width per se.** Loss tracks learned parameter count / FLOPs: dense n=2048 and 4096
sit on the line between n=1024 and 8192 in log-params; sparse n=65536 k=1024 (same active compute as dense n=1024, ~1/8 of dense
n=8192) is NOT better than dense n=1024 by more than ~0.1, and k=256 is worse than k=1024. Storing 64k units with 1024 active adds
parameters (V*n) but not compute, so under H2 only compute matters and the sparse arms stay near 5.2.

**H3 - the n=8192 memory advantage was just the learning rate.** Dense n=1024 at lr0.001 forgets as little as n=8192:
first-1M change <= +0.3 (vs +0.90 at lr0.01) and specific memory at 81.8M clearly > 0 (n=8192 +0.008, n=1024 lr0.01 -0.03; so
"> 0.2" counts as an lr effect). Fact uptake (one-shot, 3x, held 1M later) is also lower than n=1024 lr0.01, as at n=8192
(city 3x 1M-later ~ +3 vs +5.2). Final loss under H3 is worse than lr0.01 at first (slower), roughly 5.0-5.3, i.e. width, not lr,
explains the 4.71.

**My expected mixture (point predictions).** n=2048 5.05, n=4096 4.88; lr0.001 n=1024 ends ~5.10 with first-1M change +0.3
(so lr explains about half of the forgetting gap, width explains the loss gap); seeds 43/44 within +-0.03; sparse n=8192 k=1024
~4.95 with first-1M change < +0.5; sparse n=65536 k=1024 ~4.85 (beats dense n=1024 by ~0.3, loses to dense n=8192), k=256 ~4.95;
sparse arms forget less per unit of loss (lazy decay). Per-token time: dense scales ~linearly with n (10/20/83 s/Mtok at
2048/4096/8192); sparse stays ~40 -> 125 s/Mtok from 8192 to 65536 (about 3x for 8x width, not flat, because readout block reads
and bf16 SR cost grow with n).
**Decision rules.** Width helps = dense monotone gain at matched lr AND sparse 65536 < dense 1024 - 0.2. Parameters/compute only =
sparse 65536 k=1024 within 0.1 of dense 1024. LR explains memory = n=1024 lr0.001 first-1M change within 0.1 of n=8192's.
Extrapolation of any fitted curve beyond ~2x the largest dense n is not trusted.
