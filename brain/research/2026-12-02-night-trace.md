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

## Result (12-02; EXPLORE, never claimed; `brain/experiments/results/night_trace/` read.md, read.py, lives/)
- **Instrument: VALID.** End-of-night held-out KL equals the untraced explore_release B lives to 6 digits on all 4 nights
  x 3 seeds (n2 0.435 / 0.319 / 0.328), and the 8 probe batteries both lives share are identical (timing fields aside).
  Step 0 of night k = the end of night k-1 (+-0.0001). Ran on AWS g5 (host field in each JSON).
- **By the letter:** KICK 0/9, STEADY 8/9 (early share <= 0.15), keep-set KL <= 0.25x held-out at night end 9/9
  (0.023-0.061x). **Skeptic (sonnet, lens block): NARROWED.** STEADY passes mostly on NEGATIVE shares (-0.28 to -8.16;
  two n4 rises are only +0.04/+0.05, so their shares mean nothing), and "builds step by step" does not describe the curve.
  **Read as ANYTHING ELSE** (the stricter reading; adopted): no next run without a new pre-stated read.
- **The curve, stated from the data:** held-out KL ticks up at step 1 on 5/9 nights (+0.03 to +0.09, gone in 1-3 steps:
  the fresh-Adam kick is real but transient), falls to a minimum of 0.48-0.75x its start by step 4-32 on 9/9 nights
  (KL@32 is above the start on 2/9, both night 2), then climbs to the end. The drift left at the night's end is rebuilt
  after step 64 (e.g. s10 n3 0.453 -> 0.700 over steps 240-480). Update norm 1.8-7.1x higher over steps 0-7 than over
  240-479; the late update norm grows night over night (s10 0.064 / 0.070 / 0.107 / 0.272).
- **Keep term:** the keep set's own KL stays at 0.014-0.06 all night while held-out KL climbs 10-40x higher: the keep term
  holds the texts it sees and little else. This is the gap K-P (keep set sampled from the cortex's own prior,
  `brain/research/2026-11-21-sleep-language-keep-prereg.md`) already closes most of (held-out KL n15 0.118x B); K-P's
  open cost is the refusal habit (`brain/experiments/results/2026-11-28-fresh-refusal-probe/`).
- **What it means for the lever list:** a night's start already undoes a quarter to a half of the carried drift, and the
  long late tail of replay rebuilds it. So the levers to read next act on the late night or on what the keep side covers,
  not on the start. Nothing here is run until a new pre-stated read exists.
