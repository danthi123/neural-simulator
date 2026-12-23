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

---

# RESULT (2026-12-23, EXPLORE, one seed except n=8192 which has three)

Numbers: `brain/experiments/results/reservoir_width/analysis.json` and `analysis.md` (built by
`brain/experiments/reservoir_width_analyze.py` from the run files in `runs/`). Every figure below is read from those files.

## Plain language
1. **Most of the "n=8192 beats n=1024" gain was the learning rate, not width.** The old n=1024 run used lr 0.01 and ended at
   5.222 (5.244 for seed 42). The same n=1024 network at lr 0.001, the rate n=8192 had, ends at **4.770**. n=8192 ends at 4.710.
   So width bought 0.06 nats at 8x the parameters and compute; the learning rate bought 0.47.
2. **That 4.770 also grows steeply and does not forget.** Slope over the last 3 checkpoints is -0.149 per doubling (n=8192:
   -0.133), and BPTT n=1024 is still ahead on slope (-0.353). The n=1024 lr-0.001 run has not plateaued, so the 0.06 gap could
   shrink or grow with more tokens; we do not know.
3. **What width does buy is fact uptake at a slow learning rate.** At lr 0.001, 3 showings of a new name, tested 1M tokens later:
   gain +0.38 nats at n=1024 against +3.12 at n=8192 (and +2.9 at seeds 43/44). A slow n=1024 network barely learns a new fact in
   one pass; a wide one does. The fast n=1024 (lr 0.01) gets +5.39 but forgets and plateaus. Neither keeps specific early text
   (specific memory at 81.8M is about 0 for every network arm).
4. **n=8192 is not a fluke.** Seeds 42/43/44 end at 4.710 / 4.716 / 4.711 (range 0.006), same slope (-0.131 to -0.134), same
   forgetting (+0.17 to +0.18). Three seeds; the six-seed rule still applies before any general claim.
5. **Going wider in the dense network is not a clean curve.** n=2048 (lr 0.003) ended 4.852 and is slowing (slope -0.031);
   n=4096 (lr 0.003) ended 5.144, rose after 16M and forgets (+1.04). Both used lr picked on the first 2M tokens, which favours
   fast-and-then-stuck rates (the same trap as n=1024 lr 0.01), so they say "lr 0.003 is too high for long streams", not
   "width hurts". The lr-matched width curve has only two points (n=1024 and n=8192 at lr 0.001), so no fit of
   loss = a + b*n^-c is identifiable and no extrapolation to n >> 8192 is supported. Evidence for any gain beyond 8192 dense:
   none; expect at most small returns (0.06 from 8x).
6. **The sparse wide arm did not work in this form.** Sparse n=8192 (k=1024 active) ended 5.345, worse than dense n=1024 at either
   lr. Sparse n=65536 k=1024 was stopped by the main session at 32M tokens (held-out 5.600, against 5.467 for sparse n=8192 and
   4.888 for dense n=8192 at the same 32M). A second attempt (my requeue) was also stopped, at 16M. The k=256 run never ran.
   So the sparse arm gives no width-at-constant-compute win here, and wider sparse was worse, not better, at 32M.
7. **Cost per token did not stay flat for sparse and was not cheaper than dense.** Sparse k=1024: 43 s/Mtok at n=8192 and
   115 s/Mtok at n=65536 (2.7x for 8x width). Dense n=1024 (same 1024 active units) cost 6 s/Mtok. Wall-clock here shares the
   GPU with other sessions' jobs, so absolute values are rough; the ordering is large.

## Tables (seed 42 unless noted; held-out NLL, nats/word)
| run | n | lr | 81.8M NLL | slope/dbl last3 | first-1M right-after -> end | city 3x gain +1M | params M | active units | s/Mtok | VRAM GB (incl. fork) |
|---|---|---|---|---|---|---|---|---|---|---|
| dense | 1024 | 0.01 | 5.244 | +0.019 | 4.39 -> 5.32 (+0.93) | +5.39 | 33 | 1024 | 6 | 2.8 |
| dense | 1024 | 0.001 | **4.770** | -0.149 | 6.04 -> 4.84 (-1.20; still learning) | +0.38 | 33 | 1024 | 8 | 2.8 |
| dense | 2048 | 0.003 | 4.852 | -0.031 | 4.77 -> 4.93 (+0.16) | +2.58 | 66 | 2048 | 11 | 4.6 |
| dense | 4096 | 0.003 | 5.144 | +0.058 | 4.19 -> 5.23 (+1.04) | +4.66 | 131 | 4096 | 21 | 8.0 |
| dense | 8192 | 0.001 | **4.710** (s43 4.716, s44 4.711) | -0.133 | 4.58 -> 4.75 (+0.17) | +3.12 (2.90, 2.88) | 262 | 8192 | 46 | 15.2 |
| BPTT | 1024 | 0.0003 | 4.835 | -0.353 | 6.76 -> 4.91 | +0.36 | 33 | 1024 | 11 | 2.7 |
| sparse | 8192 | 0.01 | 5.345 | -0.090 | 5.10 -> 5.41 (+0.31) | +0.60 | 262 | 1024 | 43 | 6.1 |
| sparse (stopped, 32M) | 65536 | 0.01 | 5.600 at 32M | -0.123 (8-32M) | 5.38 -> 5.64 (+0.27) | +0.74 | 2097 | 1024 | 115 | not logged (nvidia-smi saw 10.2 GB for the process) |

"Params" = 2*V*n learned weights (Ein + Wout, V=16000); Wrec and the sparse recurrence are fixed. The FLOPs estimate in
`analysis.md` (12*V*active MFLOP per token) is crude and ignores recurrence and gather costs; use it for ratios only
(n=8192 dense is 8x n=1024 dense and the sparse k=1024 arms equal n=1024 dense on paper, but not in measured time).

Held-out at every checkpoint (mean of nothing; seed 42): see `analysis.md`. Matched tokens at 32M: dense n=1024 lr0.01 5.236,
n=1024 lr0.001 4.969, n=2048 4.899, n=4096 5.075, n=8192 4.888, sparse 8192 5.467, sparse 65536 5.600, BPTT 5.300.

Plateau points (from the checkpoint series): n=1024 lr0.01 stops improving at 8M (5.327 -> 5.244 by 81.8M); n=4096 lr0.003 at 16M
(5.097, then rises); n=2048 lr0.003 flattens near 32M; n=8192 lr0.001 and n=1024 lr0.001 are still falling at 81.8M.

## Prediction scorecard (predictions above, written before results)
- Seeds within +-0.03: **yes** (0.006).
- n=2048 ~5.05: **missed** (4.852, better). n=4096 ~4.88: **missed** (5.144, worse; lr 0.003 too high).
- H3 "n=1024 lr0.001 ends ~5.10, first-1M change +0.3": **wrong in magnitude** (4.770; first-1M improved). H1's rule "lr0.001
  n=1024 >= 4.95" **failed**: the lr explains most of the loss gap. H3 (lr explains the memory/forgetting difference) is
  supported. H1's width claim survives only as a small (0.06) loss gain and a large fact-uptake gain at the slow lr.
- Sparse n=8192 ~4.95: **wrong** (5.345). Sparse n=65536 k=1024 ~4.85, beats dense n=1024: **wrong** (5.60 at 32M vs dense
  n=1024 5.24 at 32M). Prediction (4) lower forgetting for sparse at equal loss: not testable, the sparse arms never matched the dense loss
  (sparse first-1M change +0.27 to +0.31 is modest but at a worse loss).
- Decision rules: width helps = **partly** (dense 1024 -> 8192 at matched lr: 0.06 nats, large uptake gain; but the sparse
  rule "65536 < dense 1024 - 0.2" failed). Parameters/compute only = not decided. LR explains memory = **yes**.

## Scoring against the yardstick bars (81.8M, final checkpoint)
| arm | B1 loss < 4.71 | B1 slope <= -0.13 | B2 first-1M change <= +0.17 | B2 specific memory > +0.5 | B3 city 1x/3x NLL <= 1.9/0.65 | B3 job 3x gain > 1.9 |
|---|---|---|---|---|---|---|
| dense 8192 lr0.001 (3 seeds) | no (4.710-4.716, ties) | yes (-0.131 to -0.134) | yes (+0.17,+0.18,+0.17; s43 at +0.18 is 0.01 over) | no (+0.01) | no (7.8/7.3) | no (+1.74) |
| dense 1024 lr0.001 | no (4.770) | yes (-0.149) | yes (improved) | no (-0.03) | no (7.8/7.6) | no (+0.35) |
| dense 1024 lr0.01 | no | no | no (+0.93) | no | no (5.0/4.1) | no (+1.82, seed 42) |
| dense 2048 lr0.003 | no | no | yes (+0.16) | no | no | no (+1.27) |
| dense 4096 lr0.003 | no | no | no (+1.04) | no | no | no (+1.75) |
| sparse 8192 | no | no | no (+0.31) | no | no (5.6/4.6) | no |
| sparse 65536 (32M only) | not reached | -0.123 over 8-32M | +0.27 | no | no (6.3/4.6) | no |
Uptake rises with experience (B3 third bullet): dense n=1024 lr0.01 (+2.08 -> +5.39), n=8192 (+1.74 -> +3.12), n=2048, n=4096 yes;
n=1024 lr0.001 no (+0.46 -> +0.38), sparse no. No arm meets more than one bar family; none beats the 4.71 bar.

## Caveats
- One seed for everything except dense n=8192. Sparse n=65536 never finished; k=256 never ran. Two runs of the same sparse n=65536
  config (same seed) differ by up to 0.10 nats at 8M (5.846 vs 5.943): the sparse arm is not deterministic, so its noise floor is
  far above the dense arm's 0.006.
- The sparse arm also changes the optimiser (lazy factored RMS, clip 3), selection (blocks of 64) and, at 65536, storage precision
  (bf16 + stochastic rounding), at the grid-edge lr 0.01. "Sparse lost" is a verdict on this method, not on sparse patterns.
- n=2048/4096 used lr 0.003, so they are not lr-matched to n=8192 or the lr-0.001 n=1024 control. A lr-matched width series
  (n=2048/4096 at lr 0.001) is the missing experiment for a real width curve.
- "1M->end" is not forgetting for networks still learning (lr 0.001 n=1024 and BPTT improve it); specific memory is the cleaner
  read-out and is about 0 for all.
- Timings share the GPU with other jobs. Peak VRAM for dense arms includes the probe fork.
- The first queued sparse n=65536 attempt (stopped 12-22 23:55 at 32M) and my requeue (stopped 12-23 01:38 at 16M) are both kept
  as `runs/*_PARTIAL_a/b.json`; neither is a completed run.

---

# Skeptic (fresh context, 2026-12-23; default REFUTED if unsure; numbers read from the run JSONs and sweep JSONs)

| # | claim | verdict | evidence |
|---|---|---|---|
| 1 | Most of the n=8192 gain was lr, not width (4.770 vs 4.710 vs 5.222) | SURVIVES (direction), NARROWED (size) | The 0.06 gap is one seed at n=1024 lr0.001 and shrinks with tokens: 0.133 (16M), 0.081 (32M), 0.065 (64M), 0.060 (81.8M); n=1024 is still falling faster (-0.149 vs -0.133). Gap may close; "width bought 0.06" is a lower-bound-free estimate, not a width law. n=1024 lr0.001 was never put through the 2M pick grid, and lr 0.003 at n=1024 was never run, so n=1024 may be under-tuned too. |
| 2 | n=8192 is not a fluke (4.710/4.716/4.711) | SURVIVES | Three seeds, spread 0.006; but seeds vary only init (same data stream), and the comparators (n=1024 lr0.001, 2048, 4096, BPTT, sparse) are single seed. Not six seeds. |
| 3 | Width buys fact uptake at slow lr (+0.38 vs +3.12) | NARROWED | Uptake is lr-confounded: n=1024 lr0.01 gets +5.39, n=2048/lr0.003 +2.58. The only lr-matched pair is 0.001, one seed at n=1024. Says "slow lr hurts uptake at n=1024 more than at 8192", not "width gives uptake". |
| 4 | Dense width curve is not clean; n=2048/4096 at lr0.003 are lr-unfair | SURVIVES | Picks came from the 2M window (sweep jsons): n=4096 0.003 preq 5.808 vs 0.001 5.991, yet the 2M pick is exactly the trap claim 1 exposes. Different grids per n (8192: {3e-4,1e-3,3e-3}; 2048/4096: adds 1e-2). Only 2 lr-matched points. Extrapolation beyond 8192 is rightly refused. |
| 5 | "Wider is better" is just more parameters/compute | UNDECIDED (not refuted, not shown) | Params and FLOPs scale 8x with n for dense (33M -> 262M), so any dense gain is confounded; the sparse arm was the only de-confounder and it did not run fairly (see 6). No equal-compute/equal-parameter test exists. |
| 6 | Sparse arm lost (5.345 at n=8192; 5.600 at 65536 32M) | NARROWED to "this lr/optimiser lost" | Sparse lr fixed at grid-edge 0.01 for 8192 (best of 4 by preq, edge never extended to 0.03). At n=65536 the held-out favours 0.003 at both checkpoints (1M 6.172 vs 6.201; 2M 6.035 vs 6.152) while preq favours 0.01 (6.097 vs 6.297): pick was the preq arm, which the doc itself says favours fast-and-stuck. 65536 also uses bf16+SR and was never finished (stopped at 32M, 16M); two runs of one config differ 0.10 at 8M. Not fair to call width-at-constant-compute dead. |
| 7 | Sparse cost not flat in n | SURVIVES (doc already says so) | Measured train_ms/Mtok: sparse 8192 43.1 s (JSON), 65536 ~115 s ((4789-6*186)/32; segment 16-32M: 115; run b ~115). 2.7x for 8x. Sparse 8192 (43 s) is no cheaper than dense 8192 (46 s) and 7x dense n=1024 (6-8 s), although "active units" are equal. Timings are wall-clock; no record of co-tenant jobs in the JSONs (doc says GPU shared), so absolute values unverified. |
| 8 | k-WTA engaged as designed | UNDEFINED in the recorded data | `active_frac` in the JSON is `args.k/args.n` (growth_yardstick.py:596), a computed constant (0.125), NOT a measured count. No run records the realised number of active units or blocks. By construction `topk(kb)` forces exactly k, and CPU test `test_only_k_units_active_and_untouched_blocks_unchanged` covers a toy config, but no engagement trace exists for the 8192/65536 runs. |
| 9 | Lazy optimiser leaves untouched slabs alone | NARROWED | Code (LazyFactored.chunk: moments gated by `act`, decay factor 1 for inactive) and CPU test (torch.equal on untouched blocks, toy size) support it. Not verified on the real runs: no per-run count of untouched slabs or a hash check. Ein rows are handled in a separate path (`_ein_update`), not covered by that test. |
| 10 | lr picks fair across arms | REFUTED | Different grids and edges per arm (see 4, 6); all picked on the first 2M by online loss; n=1024 lr0.01 pick vs the later-found 0.001 shows the 2M pick can be off by 0.47 at the end. |
| 11 | One seed carrying anything | NARROWED | Claims 1, 3, 4, 6 rest on single-seed arms; only n=8192 and n=1024 lr0.01 (5.244/5.234/5.19) have 3 seeds. |

Lenses. (a) Engagement: see 8-9; lesion/permutation not applicable, k-WTA and lazy-skip have no recorded counts (UNDEFINED, not PASS). (b) Answer-rate: not applicable, no default-on candidate or abstention probes in this packet (tools/answer_rate.py not run). (c) Where-ran: `python tools/where_ran.py` on the 11 run files reports host UNKNOWN for all 11 (no host field in the copied run JSONs); the full-stream sources under `_scratch_gy/full/` carry `meta.host = dant123-wk` (sparse 8192 checked), the PARTIAL sparse 65536 JSONs carry no host. Validity depends on the workstation-local `_scratch_gy/data.npz` (sha a33422c859534eb5), which the pool/AWS nodes do not hold.

## Addendum 12-23 04:20: the lr-matched width curve (gap-fillers the skeptic named)

Dense eprop_kp_E at lr 0.001, wd 0.05, full 81.8M stream, seed 42 (n=8192 is seed 42 of the 3-seed set), held-out NLL:

| n | 8M | 16M | 32M | 64M | 81.8M |
|---|---|---|---|---|---|
| 1024 | 5.412 | 5.169 | 4.969 | 4.814 | 4.770 |
| 2048 | 5.264 | 5.052 | 4.877 | 4.741 | 4.703 |
| 4096 | 5.179 | 4.994 | 4.839 | 4.710 | 4.676 |
| 8192 | - | - | - | - | 4.710 |

Width helps a little and saturates: -0.067 (1024->2048), -0.027 (2048->4096), +0.034 (4096->8192). At matched lr the best
width is about n=4096; 8x width buys under 0.1 nats. Single seed below n=8192. Results: `_scratch_gy/full/eprop_kp_E_n{2048,4096}_lr0.001_s42.json`.
