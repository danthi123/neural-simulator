# Three-factor 0.1B, Amendment T2 (low-lr dev) read (11-28): NEGATIVE-DEV, harness KILL-DEV

Engine run at commit 9e713d1e (pinned `_scratch/wt-eng-tf_lowlr`, pool40/41/42 CPU). Files: `three_factor_sleep_01b_lowlr/`.
All 9 cells killed on both rules; recall 0 in every cell (bar 2 of 12).

| lr | sigma 0.01 | 0.03 | 0.1 |
|---|---|---|---|
| 1e-7: objective 2.609 -> | 2.655 (KL 0.012, cos_w -0.007) | 2.637 (0.011, -0.005) | 2.635 (0.026, 0.001) |
| 3e-7 | 2.884 (0.105, -0.000) | 2.790 (0.100, -0.003) | 2.993 (0.215, -0.013) |
| 1e-6 | 6.028 (1.81, 0.021) | 4.530 (1.19, 0.015) | 5.077 (1.38, 0.034) |

Replay end 2.61-4.22 against the kill line 1.0; generic KL cap 0.0405.

## Against the prediction (Amendment T2, written before data)
- Predicted KILL-DEV: confirmed.
- Predicted the objective below its start at 1e-7 and 3e-7 (model about 2.4) and cos_window about 0.05-0.2: NOT seen. The
  objective rose at every lr and cos_window sat at -0.013 to 0.034. The descent signal measured at A = 0 (c 0.0043 +- 0.0022,
  256 steps) did not accumulate over a night; at 1e-7 the night is a small random walk, at 1e-6 a large one.
- So the night model overstated the usable signal. The method does not descend at this budget at any lr tried (3e-8 not
  run; the model said it would barely move).

## What it means and what next
- A verdict on one-perturbation reward-gated learning of the rank units at the 64x forward budget, 0.1B: no lr between
  1e-7 and 3e-4 stores anything or even lowers its own objective. Not a verdict on reward-gated learning in general
  (biology adds sparse tagging and local reward; PREREQUISITES 'Sleep consolidation').
- The decision table's KILL row allows one SVRG amendment; it needs the per-step cosine to rise about 2.4x and the window
  cosine here is about 0, so its odds are poor. The research gate (lever 3 on this defect) runs first: folded into the Fable
  rescope of the 12-12 gate after the 12-01 usage reset, with the kv form limit and the translation BARRIER beside it.
- Fresh skeptic: pending (with the other reads, after the reset).
