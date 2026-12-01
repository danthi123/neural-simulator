# Three-factor 0.1B, Amendment T2 (low-lr dev) read (11-28): NEGATIVE-DEV, harness KILL-DEV

Engine run at commit 9e713d1e (pinned `_scratch/wt-eng-tf_lowlr`; units record hosts node-dl4g243, node-dl5d243, node-mxl1462drl, CPU fp32; no model hash recorded, only the A=0 objective 2.6089585 on the pool against 2.6089589 locally). Files: `three_factor_sleep_01b_lowlr/`.
All 9 cells killed on both rules; recall 0 in every cell (bar 2 of 12).

| lr | sigma 0.01 | 0.03 | 0.1 |
|---|---|---|---|
| 1e-7: objective 2.609 -> | 2.655 (KL 0.012, cos_w -0.007) | 2.637 (0.011, -0.005) | 2.635 (0.026, 0.001) |
| 3e-7 | 2.884 (0.105, -0.000) | 2.790 (0.100, -0.003) | 2.993 (0.215, -0.013) |
| 1e-6 | 6.028 (1.81, 0.021) | 4.530 (1.19, 0.015) | 5.077 (1.38, 0.034) |

Replay end 2.61-4.22 against the kill line 1.0; generic KL cap 0.0405. Reference arms: gradient 3/12, gradient_rank 10/12, no_sleep 0.

## Against the prediction (Amendment T2, written before data)
- Predicted KILL-DEV: confirmed.
- Predicted the objective below its start at 1e-7 and 3e-7 (model about 2.4) and cos_window about 0.05-0.2: NOT seen. Replay CE did not descend (replay_end minus start +0.00001 to +0.03 at 1e-7; the objective rise includes the keep-KL term, which starts at 0) and cos_window sat at -0.013 to 0.034. The descent signal measured at A = 0 (c 0.0043 +- 0.0022,
  256 steps) did not accumulate over a night (in-night cos_step_mean about 5e-5 at 1e-7, sigma 0.1; the 0.0043 is only 1.95 SE from zero, so "did not accumulate" and "was never there" are not separated); at 1e-7 the night is a small random walk, at 1e-6 a large one.
- So the night model overstated the usable signal. The method does not descend at this budget at any lr tried (3e-8 not
  run; the model said it would barely move).

## What it means and what next
- A verdict on one-perturbation reward-gated learning of the rank units at the 64x forward budget, 0.1B: no lr on the grid
  (1e-7, 3e-7, 1e-6 here; 3e-5, 1e-4, 3e-4 in E0; nothing between 1e-6 and 3e-5) stores anything or lowers its own replay
  CE, one dev seed (7), antithetic, n_pert 1, no SVRG. Not a verdict on reward-gated learning in general
  (biology adds sparse tagging and local reward; PREREQUISITES 'Sleep consolidation').
- The decision table's KILL row allows one SVRG amendment; it needs the per-step cosine to rise about 2.4x and the window
  cosine here is about 0, so its odds are poor. The research gate (lever 3 on this defect) runs first: folded into the Fable
  rescope of the 12-12 gate after the 12-01 usage reset, with the kv form limit and the translation BARRIER beside it.
- Fresh skeptic: pending (with the other reads, after the reset).

Skeptic (12-01, sonnet): PARTLY-REFUTED. All 9 table cells match `harness_pick_dev.json`; engaged (skipped_steps 0, 7680 steps). Corrected above: (1) "objective rose" mixed two quantities: objective_end is replay plus the keep-KL term (keep starts at 0); at 1e-7 sigma 0.1 replay_end is 2.608972 against start 2.608958 (flat), the 0.027 rise is the keep term (0.0264), so the claim is now "replay CE did not descend"; (2) "no lr between 1e-7 and 3e-4" overreached: grid points are 1e-7, 3e-7, 1e-6 (T2) and 3e-5, 1e-4, 3e-4 (E0), one dev seed; (3) added the in-night cosine (about 5e-5) against 0.0043 at A=0, and that 0.0043 is 1.95 SE from zero; (4) hosts named from the units (node-dl4g243, node-dl5d243, node-mxl1462drl, CPU fp32; "pool40/41/42" is not in the units); (5) model-hash caveat restored; (6) reference arms added (gradient 3, gradient_rank 10, no_sleep 0). where_ran reports unknown for all 26 T2 units (no sidecar); hosts are those recorded fields.
