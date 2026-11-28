# Three-factor sleep 0.1B dev read (11-28): NEGATIVE-DEV, the lr grid sat above the knee

Prereg `brain/research/2026-11-28-three-factor-sleep-prereg.md`. Spec `three_factor_sleep_01b`, seed 7, commit 71b6e990,
CPU fp32 on the pool: nodes node-dl4g243 (smoke and 10 dev units) and node-dl5d243 (lr 1e-4 sigma 0.1, lr 3e-4 sigma
0.03), from each unit's `host` field (`tools/where_ran.py` does not read that field). Results:
`_scratch/wt-eng-three_factor_sleep_01b/brain/experiments/results/three_factor_sleep_01b/` (`verdict.json`, `pick.json`,
`harness_pick_dev.json`, `dev/`, `dev_units/`). Knee probes (diagnostic only, workstation CPU fp32, no night run):
`results/2026-11-28-three-factor-01b-knee/` (`README.md` lists each file; `stub_knee*.json`, `real_probe.log` (an
incomplete run), `real_probe2.json`, `cos_probe256.json`, `night_model_c.json`, `provenance.json`). The local model file
has sha256 e10d7b19...; the pool units record no model hash. The match rests on the same file name and the same
objective at A = 0 (2.6089589 local, 2.6089585 pool).

## Registered verdict
- `verdict.json`: `"verdict": "NEGATIVE-DEV"`, `"summary": "no dev candidate met the pick rule; six seeds not run"`,
  `"preconditions_status": "GO"`, `"pick": null`. Smoke peak RSS 2.89 GB at memcap 5.
- The harness word (`harness_pick_dev.json`) is `"verdict": "KILL-DEV"`, `n_alive` 0: every one of the 9 cells is
  killed by both kill rules. The engine reports this as NEGATIVE-DEV. Either way the ladder stops: no six seeds, no 0.4B.

## Reference arms (dev seed 7, `harness_pick_dev.json` and `dev_units/ref_*`)
| Arm | recall /12 | generic KL | held-out KL (dev) | answer logprob | replay CE start -> end |
|---|---|---|---|---|---|
| no_sleep | 0 | 0 | 0 | -14.80 | - |
| gradient (Adam 5e-4, 240 steps) | 3 | 0.0324 | 0.122 | -13.35 | 2.609 -> 0.157 |
| gradient_rank (Adam 5e-5, same A-only parameterisation) | 10 | 0.0510 | 0.184 | -14.16 | 2.609 -> 0.164 |

Bar (floor) 2. Caps: generic KL 0.0405, held-out KL 0.153. gradient_rank stores 10/12 with A only and B fixed random,
so the parameterisation can store facts by gradient. The reference is healthy.

## Per-cell table (`harness_pick_dev.json`; |A| and cos_step from `dev_units/`)
All cells: 7680 steps, 30720 forwards (the full 64x budget), P = 368640, objective_start 2.609, recall 0.

| lr | sigma | objective end | replay end | generic KL | held-out KL | cos_window | cos_night | cos_step mean | \|A\| |
|---|---|---|---|---|---|---|---|---|---|
| 3e-5 | 0.01 | 27.99 | 14.48 | 13.51 | 12.60 | 0.0036 | 0.0146 | 0.0014 | 2.15 |
| 3e-5 | 0.03 | 21.74 | 11.72 | 10.03 | 10.13 | 0.0504 | 0.0085 | 0.0015 | 2.11 |
| 3e-5 | 0.1 | 26.18 | 13.73 | 12.45 | 11.95 | 0.0401 | -0.0228 | 0.0013 | 2.26 |
| 1e-4 | 0.01 | 27.61 | 14.36 | 13.25 | 13.17 | 0.0277 | 0.0048 | 0.0007 | 6.75 |
| 1e-4 | 0.03 | 25.66 | 13.60 | 12.06 | 12.07 | 0.0195 | -0.0041 | 0.0001 | 7.38 |
| 1e-4 | 0.1 | 27.49 | 14.80 | 12.69 | 12.53 | 0.0235 | -0.0031 | 0.0009 | 7.10 |
| 3e-4 | 0.01 | 26.70 | 14.12 | 12.59 | 12.32 | 0.0090 | 0.0007 | 0.0001 | 24.68 |
| 3e-4 | 0.03 | 32.06 | 17.00 | 15.06 | 14.47 | 0.0033 | 0.0004 | -0.0000 | 22.28 |
| 3e-4 | 0.1 | 26.19 | 14.22 | 11.97 | 11.35 | 0.0111 | 0.0005 | 0.0002 | 21.45 |

The night made things worse in every cell: the objective rose about 10x, the cortex lost its generic behaviour
(KL 10-15 against a cap of 0.04), and the answers fell (logprob -25 to -30 against no_sleep's -14.8). The result is flat
across a 10x lr range and a 10x sigma range.

## Diagnosis: a random walk far above the knee
The hypothesis was: the step is normalised, so each step moves every parameter by about lr (RMS) whatever the signal.
With a per-step cosine near 0.001, the update is a random walk. Its second-order loss rise grows as lr^2 x steps; its
first-order descent grows as lr x cosine x steps. Above the knee the rise wins. The data support this. Evidence:

1. **|A| is a random walk of the predicted size.** A pure random walk of 7680 steps of RMS lr per parameter has
   |A| = lr sqrt(P x steps) = 1.60 / 5.32 / 15.96 for lr 3e-5 / 1e-4 / 3e-4. Measured |A| is 1.27-1.55 x that (mean
   1.37; the EMA normaliser lets large estimates through larger). It scales linearly with lr. A coherent descent would
   give lr sqrt(P) x steps, about 65 x larger. So the update is almost all walk.
2. **The objective along the walk direction matches the night's end.** `real_probe2.json` / `real_probe.log`: at A = 0,
   along the unit sum of 32 real step directions, the objective is 2.614 / 2.650 / 2.761 / 2.935 / 8.74 / 26.7 / 25.8 /
   28.1 / 29.9 at radius 0.003 / 0.01 / 0.02 / 0.03 / 0.1 / 0.3 / 1.0 / 2.1 / 7.0. The rise is close to quadratic below
   0.03 (rise / r^2 = 512, 415, 381, 362). The dev cells' |A| (2.1-25) sit on the plateau of 26-30. That plateau is
   the measured objective end of 21.7-32.1. Flat across lr and sigma follows: every cell is past the walk's saturation.
3. **The descent direction is real but tiny per step.** Along -G/|G| (the true gradient, |G| = 105) the objective is
   2.508 / 2.327 / 1.928 / 1.975 / 6.46 at r = 0.001 / 0.003 / 0.01 / 0.03 / 0.1. The initial slope (101 per unit r)
   matches |G|. One step along the true direction would cut 0.68 nats.
   The rule's per-step cosine c depends on the state. It is 0.0013-0.0015 in the three lr 3e-5 cells and -0.0000 to
   0.0009 in the 1e-4 and 3e-4 cells (`cos_step_mean`); those cells were already far off A = 0. The first draft took
   c = 0.0014 from them. At A = 0 it was unmeasured: 32 samples gave 0.0007 with SE 0.0065. `cos_probe256.json` now
   measures it with 256 single steps at A = 0 (seed 7, sigma 0.03): **c = 0.0043, SD 0.034, SE 0.0022** (95% range
   about 0.000 to 0.0085). Its first 32 samples repeat 0.0007. Summed steps add up as the window model says: the sum of
   256 unit steps has cosine 0.067 to G, against sqrt(256) x c = 0.069; the sum of the raw steps gives 0.052
   (`night_model_c.json`, `sum_cos`).
4. **The knee, from the real cortex: a model prediction, not a night.** `night_model_c.json` evaluates the objective at
   a modelled end of a night: drift = lr sqrt(P) x 7680 x c along -G, plus a walk of 1.35 lr sqrt(P x 7680) along the
   unit sum of the 256 step directions, made orthogonal to G. K = 1.35 is borrowed from the off-knee dev cells. Start
   2.609.

   | lr | drift / walk at mean c | objective (c -1 SE / mean / +1 SE / +1.96 SE) | replay, mean c | replay, +1.96 SE | keep KL, mean c |
   |---|---|---|---|---|---|
   | 1e-7 | 0.0020 / 0.0072 | 2.54 / 2.45 / 2.37 / 2.29 | 2.43 | 2.27 | 0.017 |
   | 2e-7 | 0.0040 / 0.0144 | 2.55 / 2.39 / 2.26 / 2.17 | 2.32 | 2.08 | 0.069 |
   | 3e-7 | 0.0060 / 0.0215 | 2.63 / 2.43 / 2.29 / 2.20 | 2.28 | 2.00 | 0.151 |
   | 5e-7 | 0.0100 / 0.0359 | 2.98 / 2.74 / 2.62 / 2.58 | 2.35 | 2.10 | 0.392 |
   | 1e-6 | 0.0200 / 0.0718 | 4.87 / 4.60 / 4.52 / 4.59 | 3.20 | 3.00 | 1.397 |

   This straight-line model puts the best night near lr 2e-7 (objective 2.39 at mean c, -0.22 nats) and the knee
   (end = start) near 4e-7. It cannot bend: along a fixed -G the objective bottoms out near r 0.01-0.03, while a real
   night re-estimates its direction. A quadratic model lets the descent continue: gain = lr x |G| sqrt(P) x 7680 x c,
   rise = 400 x (1.35 lr sqrt(P x 7680))^2. At c = 0.0021 / 0.0043 / 0.0064 / 0.0085 it gives a best lr of 2.5e-7 /
   5.1e-7 / 7.6e-7 / 1.0e-6, a best gain of 0.13 / 0.53 / 1.20 / 2.10 nats, and a knee at twice the best lr. The two
   models differ by about 2.5x, and c's error adds about 2x each way. So **the knee is good to about one order of
   magnitude (about 3e-7 to 2e-6), not to 3e-7 exactly.** The registered grid (3e-5 to 3e-4) sat about 30-1000x above
   it. The first draft's table (c = 0.0014, `real_probe2.json`, best gain 0.05 nats) is superseded.
5. **The stub shows the same curve, shifted.** `stub_knee_s{0,1,2}.json`: the harness's own night on the tests' stub
   cortex (P = 96, 1920 steps), lr 1e-7 to 1e-1, 3 seeds. The objective falls linearly with lr up to a knee near 1e-3
   (mean -0.44 of 5.17), then rises (+0.55 at 3e-2). cos_window is 0.37 at low lr and falls past the knee. The stub has
   20 steps per parameter; the 0.1B cortex has 0.021. The E0 grid was chosen partly from a tiny cortex ("3e-4 lowered the
   objective and 1e-3 did too", prereg, Open item 1). That is how the operating point was missed.

## What a lower lr can and cannot buy (model predictions)
- Below the knee the night stops harming the cortex. The replay kill needs replay CE under 1.0, a drop of 1.6 nats.
  The straight-line model's best replay is 2.28 at mean c and 2.00 at the upper 95% c. The quadratic model's best
  objective gain is 0.53 nats at mean c, 1.20 at +1 SE and 2.10 at +1.96 SE. So the replay rule most likely kills,
  but at the upper end of c it may not.
- `cos_window` does not depend on lr. Over a window of 960 steps it is about sqrt(960) x c: 0.13 at mean c (0.066 to
  0.20 over c +- 1 SE; near 0 at the bottom of its 95% range). The raw-sum ratio (0.052 / 0.069) lowers that to about
  0.10. The kill line is 0.1. So the cosine rule sits near its line at the knee and may not fire. c also falls as A moves off 0 (the off-knee cells), so
  late windows would read lower. The first draft's "ceiling 0.043" used c = 0.0014 and is superseded.
- So the predicted word is KILL-DEV, mainly through the replay rule. A surviving cell is possible at the upper end of c.
  It would still need recall at or above the floor of 2 and then six seeds.
- At the best lr the gain grows about linearly with steps (gain is about T c^2 in the quadratic model). Passing the
  replay kill needs about 3x the steps at mean c (about 2.5 h per 0.1B night at the measured 50 min per 64x night) and
  about 12x at c - 1 SE.
- An unnormalised (MeZO-style) step is not proposed. It only maps lr onto a different step size. The drift-to-walk
  ratio (sqrt(7680) x c / 1.35, about 0.28 at mean c) is set by the per-step cosine and the number of steps, not by
  the normaliser. The normaliser is not the defect; the grid's lr was.

## Wall checks (before-build section 6)
- **Operating point or method?** Operating point, for this run. Every cell was about 30-1000x above the knee, so this run
  says nothing about the rule at a sane lr. The probes say the rule is still predicted to fail the kill rule at the
  knee, at this budget. That second claim is a prediction from a local model, not a measurement. Amendment T2 tests it.
- **Missing companion process?** In biology, three-factor learning does not broadcast one scalar to every plastic
  synapse. Eligibility is sparse (synaptic tagging), reward signals differ by region, and learning runs over many
  trials. Here one host scalar drives all 368640 parameters. A smaller eligible set (the T0 carrier layers 0, 4, 5;
  a lower rank) or a per-layer signal would raise the per-step cosine. Those are new methods, not T2.
- **Scale?** P/steps is 48 at 0.1B. MeZO works with far fewer steps per parameter, but on prompted tasks where the
  loss has a low effective rank. Here a random displacement of 0.01 already costs 0.04 nats: the random-direction
  curvature is high. Memorising arbitrary facts is the case MeZO's theory covers least (prereg, Full read). 0.4B has
  more parameters and would be worse, not better.
- **Instrument?** Healthy. gradient and gradient_rank store (3 and 10 of 12). The probe's slope along -G matches |G|.
- **Lever count, counted conservatively.** The pre-data budget raise (30x to 64x, registration review) counts as lever
  1, so T2 is lever 2. The E0 grid was the original design and E1 is an engine early stop; neither is a lever. If T2
  fails, the research gate fires before any SVRG amendment.

## This is a verdict on the operating point, not on reward-gated learning
NEGATIVE-DEV here is a verdict on the registered lr grid with the normalised step, which put every night about
30-1000x above the knee. It is not a verdict on reward-gated (three-factor) learning. It is also not yet a verdict on plain
one-perturbation ZO at this budget: that is predicted, not measured.

## Next step
- Amendment T2 (prereg, PROPOSED, needs a fresh skeptic APPROVE): lr {1e-7, 3e-7, 1e-6} x the same sigmas, the same
  rules and bars. It brackets both models' best lr and knee. It replaced {3e-8, 1e-7, 3e-7} after the c measurement
  (before any T2 data): at mean c, 3e-8 is predicted to do almost nothing. Spec
  `tools/engine/specs/three_factor_sleep_01b_lowlr.yaml` (DRAFT, no ladder chain). The pick accepts this grid as "T2"
  (`DEV_GRIDS` in the harness; tested). Predicted (model, not a result): KILL-DEV through the replay rule (model replay
  end 2.0-2.5), objective end below start in the 1e-7 and 3e-7 cells, keep KL under 0.2 there, cos_window near 0.1,
  |A| about 1.37 lr sqrt(P x 7680). It costs 10 jobs (about 9 x 50 min of pool CPU). If it lands as predicted, the
  KILL is placed at the knee.
- After a KILL at the knee, T2 is lever 2, so the research gate comes first. The KILL row's one SVRG amendment would
  then have a bar: an SVRG step costs twice the forwards, so it gets half the steps. With gain about T c^2, it must
  raise c about 2.4x over 0.0043 (to about 0.0105) to reach the replay bar at mean c. SVRG removes the one-episode
  batch noise, not the one-random-direction noise; with `svrg_full` 1 its anchor term is itself one random
  perturbation. Low odds. A cheaper read first: measure the per-step cosine of an SVRG estimate at A = 0 with the
  method of `cos_probe256.py`, before any SVRG night.
- If both die, the method is retired at this budget. Then candidate 2 of the research note (a key-value write aimed at
  the carrier layers) or a reduced eligible set, per the decision table.
