# Replay fairness: does g4c4's lead over the transformer survive? (2026-12-23)

Fairness rules and open gaps: `_scratch_arch/prior_art_replay_2026-12-23.md`. Yardstick: `brain/experiments/growth_yardstick.py`
on `_scratch_gy/data.npz` (WikiText-103, single pass, 81.8M tokens, prequential). NLL = held-out nats/word.
All numbers come from the result JSONs. `python3 _scratch_gs/replay_fairness.py` regenerates them; it reuses the FLOP
accounting in `flops.py`/`FLOPS.md`. None of the runs has NaNs.

**Seeds.** Seed 42 only for every cooldown run and for `g3c3_norep`. The constant-lr g4c4 vs tfm_replay comparison
also has seed 43 (`ctrl/g4c4_s43.json`, `ctrl/tfm_replay_s43.json`). That is two seeds, not six, so nothing here is a
generalization claim.

**Hosts.** `fill/*` and `g4/*` ran on the local 3090. `ctrl/*` and `cool/*` ran on AWS g5.2xlarge (A10G). The same
point differs by 0.001 to 0.01 nats between hosts: tfm_small at 16M is 4.9978 locally and 5.0011 on AWS, and g4c4 is
4.5169 and 4.5161. The A10G is about 1.4x slower, so wall-clock is only compared within one instance type (see Q3).

## The table

"tfm passes/tok" counts transformer steps per stream token, replay steps included. g4c4 also takes 1 e-prop pass per
token. GFLOPs are training matmul FLOPs from `flops.py`, with forward, backward and replay steps counted and eval left
out. Count-table work is not in the FLOPs: it is about 200 element-ops per token, but it costs RAM (more than 10 GB) and
wall-clock. "cool" means a linear lr cooldown to 0 over the last 20% of a schedule that ends at the read point
(`cooldown.py`; e-prop and gate lr are also cooled in g4c4). The late slope is in nats per doubling of stream tokens,
(NLL@81.8M - NLL@16M) / log2(81.8/16). The cooled slope runs between the two cooled endpoints, which come from two
different runs. s/Mtok is train wall-clock on AWS g5.2xlarge (the cooldown-full runs, which share one instance).

| arm | tfm passes/tok (+e-prop) | opt steps/Mtok | GFLOPs/stream tok | PFLOPs @16M / @81.8M | 16M const | 16M cool | 81.8M const | 81.8M cool | slope const | slope cool | s/Mtok (A10G) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tfm_small | 1.00 | 244 | 0.364 | 5.82 / 29.75 | 4.9978 | 4.7907 | 4.4772 | 4.1766 | -0.221 | -0.261 | 14.3 |
| tfm_replay | 2.00 | 488 | 0.727 | 11.64 / 59.51 | 4.6110 | 4.3741 | 4.2284 | 3.8692 | -0.163 | -0.215 | 29.0 |
| g3c3_norep (g4c4, rep 0) | 1.00 + 1 | 488 | 0.464 | 7.43 / 37.97 | 4.7835 | n/a (no run) | 4.2593 | n/a (no run) | -0.223 | n/a | 27.2 * |
| g4c4 | 2.00 + 1 | 732 | 0.828 | 13.24 / 67.72 | 4.5169 | 4.3274 | 4.1053 | 3.8195 | -0.175 | -0.216 | 41.6 |
| tfm_replay s43 | 2.00 | 488 | 0.727 | 11.64 / 59.51 | 4.6103 | n/a | 4.2304 | n/a | -0.161 | n/a | 29.0 |
| g4c4 s43 | 2.00 + 1 | 732 | 0.828 | 13.24 / 67.72 | 4.5246 | n/a | 4.1155 | n/a | -0.174 | n/a | 41.6 |
| (ref) g1c3, counts + e-prop, no tfm | 0 + 1 | 244 | 0.100 | 1.61 / 8.21 | 4.9163 | n/a | 4.5239 | n/a | -0.167 | n/a | 8.1 (3090) |

\* Measured on a different g5.2xlarge instance.

Files:
- Constant lr: `fill/tfm_small_full_s42.json`, `ctrl/tfm_replay_s42.json`, `ctrl/g3c3_norep_s42.json`,
  `fill/g4c4_full_s42.json`, `ctrl/*_s43.json` and `fill/g1c3_full_s42.json`.
- Cooldown: `cool/{tfm_small,tfm_replay,g4c4}_cool16M_s42.json` and `cool/*_cool_full_s42.json`.
- Same-host constant-lr points inside the cool-full runs (before the cooldown starts at 65.4M):
  - 16M: tfm_small 5.0011, tfm_replay 4.6110, g4c4 4.5161.
  - 64M: 4.5557, 4.2736 and 4.1611.
- Cooldown gain against the same-host constant run:
  - At 16M: tfm_small -0.210, tfm_replay -0.237, g4c4 -0.189.
  - At 81.8M, against the constant-lr files: tfm_small -0.301, tfm_replay -0.359, g4c4 -0.286.

## Verdicts

Leads are given as g4c4 minus the comparison arm, in nats; negative means g4c4 is better.

**Q1. Replay-matched transformer (tfm_replay, the same uniform in-stream replay at 2 passes per token): SURVIVES, but
it is small.**
At matched tokens and constant lr, g4c4 leads by 0.094 at 16M and 0.123 at 81.8M. Seed 43 gives 0.086 and 0.115. This
is 0.09 to 0.12 nats of the original 0.48 at 16M.

**Q2. g4c4 with replay off (g3c3_norep): SURVIVES. The hybrid without replay still beats tfm_small.**
- g3c3_norep beats tfm_small by 0.214 at 16M and 0.218 at 81.8M.
- At 16M, replay accounts for 0.267 of g4c4's 0.481 lead over tfm_small (55%). Counts plus e-prop account for 0.214.
- At 81.8M, replay accounts for 0.154 of the 0.372 lead (41%), and counts plus e-prop for 0.218.
- The two parts are not additive. Replay is worth 0.387 at 16M on the bare transformer but only 0.267 on top of the
  hybrid.
- There is no cooled g3c3_norep run, so this split under a cooldown is UNDEFINED.

**Q3. Matched compute.**
- **Equal FLOPs, constant lr (`FLOPS.md`):**
  - Against tfm_small: SURVIVES, 0.185 at 29.75 PFLOPs (g4c4 has seen 37.4M tokens, tfm_small 81.8M).
  - Against tfm_replay: SURVIVES, 0.092 at 59.51 PFLOPs, within a range of 0.047 to 0.136 along the curve.
  - Replay inside the hybrid at equal FLOPs (g4c4 against g3c3_norep) is worth only 0.021 at 37.97 PFLOPs. That
    started at +0.057 (worse) at 0.83 PFLOPs and peaked at 0.099 near 7.4 PFLOPs.
- **Equal wall-clock, constant lr:**
  - Against tfm_small: SURVIVES. It is 0.134 at 850 s with both runs on the local 3090 (`FLOPS.md`), and 0.136 at
    916 s with both on the same A10G.
  - Against tfm_replay, `FLOPS.md` reports 0.122 at 2371 s. That row is **confounded**: g4c4 ran on the 3090 at 29.2
    s/Mtok and tfm_replay on the A10G at 29.0 s/Mtok, while on the same A10G g4c4 needs 41.6 s/Mtok. The g3c3_norep and
    tfm_replay-vs-tfm_small wall-clock rows in `FLOPS.md` also mix hosts.
  - Against tfm_replay on the same instance type: SURVIVES only marginally. The lead is 0.043 at 2371 s for seed 42 and
    0.040 for seed 43. Between about 460 s and 930 s tfm_replay is ahead by 0.004 to 0.014 (seed 43: 0.009 to 0.013).

**Q4. Cooldown ending at the read point, matched tokens: SURVIVES against both, but it halves against tfm_replay.**
- Against tfm_small: 0.463 at 16M and 0.357 at 81.8M.
- Against tfm_replay: 0.047 at 16M and 0.050 at 81.8M, down from 0.094 and 0.123 at constant lr. tfm_replay gains more
  from the cooldown than g4c4 does (0.237 against 0.189 at 16M, 0.359 against 0.286 at 81.8M). So about half or more of
  g4c4's constant-lr lead over tfm_replay was a schedule artifact.
- tfm_small does improve under the cooldown (4.477 to 4.177 at 81.8M), but it stays the worst arm.

**Q3 and Q4 together (the strictest reading: cooled schedules at equal compute).**
Only two cooled points exist per arm (16M and 81.8M), so the other arm is interpolated along the chord between its two
cooled endpoints, linearly in log budget. NLL is convex in log budget (every constant-lr curve here drops less per
doubling as it goes). The chord therefore over-states the interpolated arm's NLL. A lead held by the arm at its real
point is an upper bound, and a lead held by the interpolated arm is a lower bound.
- **Cooled, equal FLOPs:**
  - Against tfm_small: SURVIVES. The lead is at most 0.154 at 13.24 PFLOPs and at least 0.101 at 29.75 PFLOPs.
  - Against tfm_replay: **GONE.** The lead is at most 0.007 at 13.24 PFLOPs and at least 0.010 at 59.51 PFLOPs, so
    about 0.01 nats. That is inside the seed-to-seed spread of g4c4 itself (seed 42 against 43: 0.008 at 16M and
    0.010 at 81.8M).
- **Cooled, equal wall-clock (all six runs on one A10G):**
  - Against tfm_small: SURVIVES, small. The lead is at most 0.066 at 659 s and at least 0.027 at 1171 s.
  - Against tfm_replay: **GONE, reversed.** g4c4 is behind by at least 0.062 at 659 s and by at most 0.062 at 2371 s.
- For reference, plain uniform replay against tfm_small, cooled: at least 0.093 at equal FLOPs (29.75 PFLOPs) and at
  least 0.089 at equal wall-clock (1171 s).

**What remains of the lead.**
- Over tfm_small, the lead survives every control. It is 0.36 to 0.46 at matched tokens with cooldown, 0.10 to 0.15 at
  equal FLOPs with cooldown, and 0.03 to 0.07 at equal wall-clock with cooldown.
- Most of it is uniform replay. Replay alone (tfm_replay) beats tfm_small by 0.31 to 0.42 at matched tokens and by
  about 0.09 to 0.16 at equal compute, with cooldown.
- The non-replay part (counts plus e-prop on top of replay) is worth 0.05 at matched tokens with cooldown, about 0.01
  at equal FLOPs with cooldown, and -0.06 at equal wall-clock with cooldown.

## Stability-gap check (`preq`, 87 points, every ~1M tokens, plus short segments at the checkpoints)

No arm shows an arm-specific sharp rise followed by recovery.
- **The rises are in the stream, not the learner.** All arms see the same stream, and the largest preq rises fall at
  the same token positions in every arm:
  - 16.0 to 17.0M: tfm_small +0.065, tfm_replay +0.086, g3c3_norep +0.083, g4c4 +0.098.
  - 63.96 to 64.0M: +0.065, +0.078, +0.076, +0.084.
  - 80.95 to 81.8M: tfm_small +0.055, tfm_replay +0.058.
  - Each arm has 10 to 12 rises larger than 0.03 out of 86 steps.
  - The 2x-update arms show slightly larger common rises (+0.086 to +0.098 against +0.065).
- **The gap to tfm_small moves smoothly.** Per preq point after 4M, the gap never steps up by more than 0.065 between
  consecutive points (g4c4, at the 8M segment) or 0.035 to 0.042 (tfm_replay and g3c3_norep). The g4c4 gap to tfm_small
  shrinks smoothly: -0.749 at 1M, -0.486 at 5M, -0.336 at the end. tfm_replay goes -0.314, -0.334, -0.215. Seed 43
  gives the same picture (g4c4 -0.483 at 5M and -0.331 at the end).
- **The cooldown never raises preq.** In the cool-full runs, preq minus the constant run over the cooldown window
  (65.4 to 81.8M, 17 points) is at most +0.001 (tfm_small), -0.001 (tfm_replay) and -0.003 (g4c4). By the end it is
  -0.105, -0.193 and -0.150.
- **No plasticity collapse at 2 updates per token.** The constant-lr late slopes are still -0.16 to -0.18 nats per
  doubling for the replay arms, against -0.22 for the non-replay arms. The replay arms' flatter late slopes (-0.163
  against -0.221) mean the replay gain shrinks with stream length. tfm_replay against tfm_small goes 0.387 to 0.249 at
  constant lr and 0.417 to 0.307 with cooldown. These runs cannot tell diminishing returns of repeats apart from slow
  plasticity loss.

## TinyStories shift retention

None of the replay-fairness runs (`ctrl/*` and `cool/*`) includes the shift. It exists only in the 16M local runs.
After 2M TinyStories tokens:

| run | WikiText held-out before -> after | retention loss | TinyStories held-out after 2M |
|---|---|---|---|
| tfm_small (`baselines/tfm_small.json`) | 4.998 -> 6.934 | 1.937 | 2.748 |
| g4c4 (`g4/g4c4.json`) | 4.517 -> 4.687 | 0.170 | 2.605 |
| g1c3 (`g1/g1c3.json`, no replay) | 4.916 -> 5.182 | 0.266 | 3.338 |

The c4.py docstring says g4c4's buffer is mostly WikiText during the shift, so this is raw rehearsal, which is taken
ground (Chaudhry 2019, Rolnick 2019). Without a shift run for tfm_replay and g3c3_norep, it is **UNDEFINED** how much of
the 1.77-nat retention advantage is replay and how much is counts.

## Which open gap the evidence points at

**Gap 5, a benefit that survives equal compute. The gap is still open, and g4c4 does not claim it.**
- The part of g4c4's gain that survives equal compute is uniform replay. Against the plain transformer it holds up at
  equal FLOPs and equal wall-clock even after cooldowns.
- That is Prabhu 2023's finding: plain uniform replay is the compute-matched winner. It is taken ground, not novel.
- Once the transformer gets the same replay ratio and a matched schedule, the hybrid's own part (counts plus e-prop)
  is about 0.01 nats at equal FLOPs and -0.06 at equal wall-clock.

The routes to closing gap 5 are now:
- **Gap 3:** partial, ordered or surprise-weighted replay that beats uniform replay at equal compute and equal schedule.
- **Gap 6:** more updates per token. The 2x arms show no stability gap and no plasticity collapse up to 81.8M, so the
  ratio can be pushed higher, but only with tfm_replay at the same ratio and both arms cooled.

Any new claim needs the cooled, FLOP-matched and wall-clock-matched comparison against tfm_replay, on six seeds.
