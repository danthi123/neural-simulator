# night_trace: where inside a night does the language drift happen? (EXPLORE measurement, never claimed; pre-stated 12-02)

Capability: Lifelong learning (`brain/PREREQUISITES.md`). Follows `brain/research/2026-12-02-explore-release.md`.

## Record brief
- explore_release (12-02): every reduced-dose night (REL, RAND, HALF) drifts less than B, but only 0.48-0.80x B
  for 0.33-0.5x the steps; held-out KL is higher at n5 than n1 in every arm. Drift barely scales with dose.
- Seven levers on this one defect so far (K-P, D2-PR2, M-scale, SHY, mix-night, replay release, dose). The research
  gate has fired. Per verify-go: two refuted mechanisms means stop prescribing and measure.
- What a night does (`brain/sleep.py`): a fresh Adam (lr 5e-4, no warmup, no clipping) each night. Adam's first steps
  move every adapter weight by about lr whatever the gradient size. The keep term holds the cortex to its pretrained
  self on the ORDINARY texts only (`brain/brain.py`). Night logs keep only steps 0 and 460, so the within-night course
  has never been seen.
- New: `Brain(sleep_trace=steps)` (measurement, default OFF, read-only, no RNG; tests `brain/tests/test_sleep_trace.py`).
  At the listed steps of every night it reads the held-out KL (the `--lang-guard` set, same function), the keep-set KL
  (ORDINARY), the adapter norm, and every step's update L2 norm.
- Prerequisites: none missing for a measurement. Expected-fail: none.

## Design
`brain.eval.life`, 1.5B, AWS g5.xlarge, dev split, seeds 10/11/12, `--days 4 --full-probe-nights 4 --lang-guard
--sleep-trace 0,1,2,4,8,16,32,64,128,240` (the end of the night, step 480, is always read). Default brain (B) only.

## Read (pre-stated; nights 2-4 x 3 seeds = 9 nights)
Per night: rise = held-out KL at the end minus at step 0; early share = (KL at step 32 - KL at step 0) / rise
(32 steps = the first 6.7% of the night). Nights whose rise is <= 0.02 are reported, not counted.
- **KICK**: early share >= 0.5 on >= 6 of the counted nights. The drift is made at the night's start. Next: a
  pre-stated design for the night start (novel: what the brain carries from night to night), not a warmup tweak.
- **STEADY**: early share <= 0.15 on >= 6. The drift builds step by step. Then read keep-set KL against held-out KL
  through the night: keep-set KL <= 0.25x held-out KL at the night's end on >= 6 means the keep term protects only
  its own texts. Next: the keep side's coverage, pre-stated.
- **Anything else**: state it from the curves; no next run without a new pre-stated read.
- Also reported: mean update norm over steps 0-7 / over steps 240-479; held-out KL at step 0 of night k minus at the
  end of night k-1 (the day changes no adapter, so about 0).
- **Instrument**: traced end-of-night held-out KL within 10% of the explore_release B life for the same seed and
  night (n2: 0.435 / 0.319 / 0.328), else the trace changed the life and the read is void.
