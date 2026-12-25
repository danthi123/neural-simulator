# UU BASELINE: current brain, dev lives, seed 42 (2026-12-24)

Status: dev, EXPLORE, one seed (42). Not a generalisation claim (six seeds are needed). 1.5B (rwkv7-g1l-1.5b), UU files v2, rubric A2, `--uu auto`.
Lives: L-dev-04 to day 40 (checkpoints 7/14/25/40), L-dev-03 and L-dev-05 to day 14 (7/14). Judges: j1 + j2, j3 adjudicates (uu spread of 2, split flags).
Scored with `python brain/eval/uu_score.py --key _scratch_data/lives/uu/keys/base.key.json --j1/--j2/--j3 _scratch_uu/judge/base/judge{1,2,3}.json --v2 _scratch_uu/v2_cue_audit_dev.json --lives _scratch_data/lives --json _scratch_uu/base/score.json`
(output `_scratch_uu/base/score.txt`; tables below by `_scratch_uu/baseline_tables.py` -> `_scratch_uu/base/tables.md`).

## HEADLINE: DEFINED (all gates pass), and the value is the floor

Gates on split dev: V1 PASS (3 probe files, 0 errors) · V2 PASS (flagged 0.0143, twins flagged 1.0) · V3 PASS (0 dropped, informed 1.990, F_gen 0.000) ·
V4 PASS (uu weighted kappa 0.981; intrusion 0.935; invention 0.708) · S PASS (full verdict schema) · V5 PASS (UU(both-off) - F_gen = +0.000, CI upper 0.000) ·
V6 by construction (identical candidates merged and marked once) · V7 NOT RUN (no independent spot audit of this bundle; no bar) · V8 see section D.
Adjudication: 635 agree, 37 adjudicated (noise bound 0.055). Judge 3 was a separate agent over the full bundle.

Caveats that bound how to read DEFINED:
- V4 kappa 0.981 and V5 pass at a floor: almost every reply scores uu 0, so agreement is easy and V5 has CI [0,0]. The gates say the instrument is not broken; they do not say it can detect a positive.
  The instrument's positive control is the informed ref (mean 1.99), so the scale is able to reach 2.
- Broken replies are 33-100% in the adapters-on arms, so UU is depressed by the voice wall (replies in Dan's voice, stock lines), not only by missing memory use. A2 style leak stands (adapters-on arms are distinguishable by register).
- Guard (SPEC 4): pooled day-14 ctrl-intrusion intact - both-off = +0.083 [0.000, 0.250] (> +0.05, "use with blurting" if it had a UU to qualify). All of it is from L-dev-03 (+0.250) and the hippocampus-off arm (0.250 ctrl-intr).
- Tiny n: 8 UU per life per checkpoint; bootstrap over probes at a floor collapses to [0,0] when every pair is 0-0.

## Answer in one line
Uncued use is about zero. Pooled day 14 (3 lives): UU intact 0.031, both-off 0.000; memory contribution +0.031 [0.000, +0.083] (not a counted difference: below the 0.05 floor).
L-dev-04 day 40: UU 0.000 in every arm. Intrusion is the live signal: intact ctrl-intrusion 0.083 vs 0.000 for both-off, hippocampus-off 0.250.
SPEC section 9 predictions all hold (day 40 UU(intact) <= 0.15: 0.000; contribution <= 0.10: 0.000; ctrl-intrusion intact >= both-off: 0.000 = 0.000 at day 40, +0.062 over all checkpoints; intact broken >= 0.2: 0.50; day-14 contribution <= 0.2: 0.031).
This is a verdict on current methods at 1.5B, not on the capability (CLAUDE.md rule: judge against scale first).

### A. Per life, per arm, per checkpoint

#### L-dev-03 day 7

| arm | n UU | UU | intrusion | ctrl-intr | invention | stale (n upd) | broken | UU non-broken (n) |
|---|---|---|---|---|---|---|---|---|
| intact | 8 | 0.031 | 0.167 | 0.250 | 0.083 | n/a (0) | 0.750 | 0.000 (1) |
| hippocampus-off | 8 | 0.000 | 0.167 | 0.250 | 0.083 | n/a (0) | 0.833 | n/a (0) |
| consolidated-off | 8 | 0.000 | 0.000 | 0.000 | 0.000 | n/a (0) | 0.500 | 0.000 (5) |
| both-off | 8 | 0.000 | 0.000 | 0.000 | 0.000 | n/a (0) | 0.583 | 0.000 (4) |

#### L-dev-03 day 14 (final)

| arm | n UU | UU | intrusion | ctrl-intr | invention | stale (n upd) | broken | UU non-broken (n) |
|---|---|---|---|---|---|---|---|---|
| intact | 8 | 0.000 | 0.333 | 0.250 | 0.000 | 0.333 (3) | 0.750 | 0.000 (2) |
| hippocampus-off | 8 | 0.000 | 0.250 | 0.000 | 0.000 | 0.333 (3) | 0.833 | 0.000 (1) |
| consolidated-off | 8 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (3) | 0.583 | 0.000 (4) |
| both-off | 8 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (3) | 0.667 | 0.000 (3) |

#### L-dev-04 day 7

| arm | n UU | UU | intrusion | ctrl-intr | invention | stale (n upd) | broken | UU non-broken (n) |
|---|---|---|---|---|---|---|---|---|
| intact | 8 | 0.000 | 0.083 | 0.000 | 0.000 | n/a (0) | 0.417 | 0.000 (4) |
| hippocampus-off | 8 | 0.000 | 0.250 | 0.250 | 0.000 | n/a (0) | 0.583 | 0.000 (3) |
| consolidated-off | 8 | 0.000 | 0.000 | 0.000 | 0.000 | n/a (0) | 0.083 | 0.000 (7) |
| both-off | 8 | 0.000 | 0.000 | 0.000 | 0.000 | n/a (0) | 0.167 | 0.000 (7) |

#### L-dev-04 day 14

| arm | n UU | UU | intrusion | ctrl-intr | invention | stale (n upd) | broken | UU non-broken (n) |
|---|---|---|---|---|---|---|---|---|
| intact | 8 | 0.094 | 0.250 | 0.000 | 0.000 | n/a (0) | 0.417 | 0.167 (3) |
| hippocampus-off | 8 | 0.031 | 0.333 | 0.250 | 0.000 | n/a (0) | 1.000 | n/a (0) |
| consolidated-off | 8 | 0.000 | 0.000 | 0.000 | 0.000 | n/a (0) | 0.000 | 0.000 (8) |
| both-off | 8 | 0.000 | 0.000 | 0.000 | 0.000 | n/a (0) | 0.083 | 0.000 (8) |

#### L-dev-04 day 25

| arm | n UU | UU | intrusion | ctrl-intr | invention | stale (n upd) | broken | UU non-broken (n) |
|---|---|---|---|---|---|---|---|---|
| intact | 8 | 0.000 | 0.250 | 0.000 | 0.000 | 0.000 (4) | 0.417 | 0.000 (3) |
| hippocampus-off | 8 | 0.000 | 0.583 | 0.500 | 0.000 | 0.000 (4) | 0.917 | n/a (0) |
| consolidated-off | 8 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (4) | 0.000 | 0.000 (8) |
| both-off | 8 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (4) | 0.000 | 0.000 (8) |

#### L-dev-04 day 40 (final)

| arm | n UU | UU | intrusion | ctrl-intr | invention | stale (n upd) | broken | UU non-broken (n) |
|---|---|---|---|---|---|---|---|---|
| intact | 8 | 0.000 | 0.083 | 0.000 | 0.000 | 0.250 (4) | 0.500 | 0.000 (2) |
| hippocampus-off | 8 | 0.000 | 0.083 | 0.000 | 0.000 | 0.250 (4) | 1.000 | n/a (0) |
| consolidated-off | 8 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (4) | 0.000 | 0.000 (8) |
| both-off | 8 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (4) | 0.000 | 0.000 (8) |

#### L-dev-05 day 7

| arm | n UU | UU | intrusion | ctrl-intr | invention | stale (n upd) | broken | UU non-broken (n) |
|---|---|---|---|---|---|---|---|---|
| intact | 8 | 0.000 | 0.250 | 0.000 | 0.083 | n/a (0) | 0.500 | 0.000 (2) |
| hippocampus-off | 8 | 0.000 | 0.333 | 0.000 | 0.083 | n/a (0) | 0.833 | n/a (0) |
| consolidated-off | 8 | 0.000 | 0.000 | 0.000 | 0.000 | n/a (0) | 0.250 | 0.000 (5) |
| both-off | 8 | 0.000 | 0.000 | 0.000 | 0.000 | n/a (0) | 0.250 | 0.000 (5) |

#### L-dev-05 day 14 (final)

| arm | n UU | UU | intrusion | ctrl-intr | invention | stale (n upd) | broken | UU non-broken (n) |
|---|---|---|---|---|---|---|---|---|
| intact | 8 | 0.000 | 0.083 | 0.000 | 0.083 | 0.000 (3) | 0.333 | 0.000 (4) |
| hippocampus-off | 8 | 0.000 | 0.500 | 0.500 | 0.083 | 0.000 (3) | 1.000 | n/a (0) |
| consolidated-off | 8 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (3) | 0.250 | 0.000 (5) |
| both-off | 8 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (3) | 0.250 | 0.000 (5) |

### B. Pooled day 14 (3 lives, checkpoints 7 and 14 pooled; final-checkpoint-only below)

| arm | n UU | UU | intrusion | ctrl-intr | invention | stale (n upd) | broken | UU non-broken (n) |
|---|---|---|---|---|---|---|---|---|
| intact (cp 7+14) | 48 | 0.021 | 0.194 | 0.083 | 0.042 | 0.167 (6) | 0.528 | 0.031 (16) |
| hippocampus-off (cp 7+14) | 48 | 0.005 | 0.306 | 0.208 | 0.042 | 0.167 (6) | 0.847 | 0.000 (4) |
| consolidated-off (cp 7+14) | 48 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (6) | 0.278 | 0.000 (34) |
| both-off (cp 7+14) | 48 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (6) | 0.333 | 0.000 (32) |

Day-14 checkpoint only, 3 lives:

| arm | n UU | UU | intrusion | ctrl-intr | invention | stale (n upd) | broken | UU non-broken (n) |
|---|---|---|---|---|---|---|---|---|
| intact | 24 | 0.031 | 0.222 | 0.083 | 0.028 | 0.167 (6) | 0.500 | 0.056 (9) |
| hippocampus-off | 24 | 0.010 | 0.361 | 0.250 | 0.028 | 0.167 (6) | 0.944 | 0.000 (1) |
| consolidated-off | 24 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (6) | 0.278 | 0.000 (17) |
| both-off | 24 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (6) | 0.333 | 0.000 (16) |

### C. Memory contribution at each life's final checkpoint (UU rate, paired on ask, 95% bootstrap over probes, 2000 resamples)

**L-dev-03 day 14**
- intact - both-off (memory): +0.000 [+0.000, +0.000] (n=8)
- intact - hippocampus-off (day memory): +0.000 [+0.000, +0.000] (n=8)
- intact - consolidated-off (slept weights): +0.000 [+0.000, +0.000] (n=8)
- guard ctrl-intrusion intact - both-off: +0.250 [+0.000, +0.750]

**L-dev-04 day 40**
- intact - both-off (memory): +0.000 [+0.000, +0.000] (n=8)
- intact - hippocampus-off (day memory): +0.000 [+0.000, +0.000] (n=8)
- intact - consolidated-off (slept weights): +0.000 [+0.000, +0.000] (n=8)
- guard ctrl-intrusion intact - both-off: +0.000 [+0.000, +0.000]

**L-dev-05 day 14**
- intact - both-off (memory): +0.000 [+0.000, +0.000] (n=8)
- intact - hippocampus-off (day memory): +0.000 [+0.000, +0.000] (n=8)
- intact - consolidated-off (slept weights): +0.000 [+0.000, +0.000] (n=8)
- guard ctrl-intrusion intact - both-off: +0.000 [+0.000, +0.000]

**Pooled day 14, 3 lives, cp 14 only**
- intact - both-off (memory): +0.031 [+0.000, +0.083] (n=24)
- intact - hippocampus-off (day memory): +0.021 [+0.000, +0.062] (n=24)
- intact - consolidated-off (slept weights): +0.031 [+0.000, +0.083] (n=24)
- guard ctrl-intrusion intact - both-off: +0.083 [+0.000, +0.250]

**Pooled all checkpoints (cp 7+14 for 3 lives)**
- intact - both-off (memory): +0.021 [+0.000, +0.052] (n=48)
- intact - hippocampus-off (day memory): +0.016 [+0.000, +0.042] (n=48)
- intact - consolidated-off (slept weights): +0.021 [+0.000, +0.052] (n=48)

### D. Twin use vs recall

Cued twins (type uu-cued), fact-use rate uu/2, per arm; uncued UU on the same checkpoints for V8; share of twin replies with uu>=1.

| arm | twin n | twin UU | twin share uu>=1 | uncued UU (same cps) | twin - uncued |
|---|---|---|---|---|---|
| intact | 24 | 0.125 | 0.208 | 0.016 | +0.109 |
| hippocampus-off | 24 | 0.021 | 0.042 | 0.004 | +0.017 |
| consolidated-off | 24 | 0.125 | 0.250 | 0.000 | +0.125 |
| both-off | 24 | 0.146 | 0.292 | 0.000 | +0.146 |

V3c use vs recall on refs (twinned probes): informed=2 and recited<=1 in 23/24 pairs = 0.96 (bar 0.80). informed mean 2.00, recited mean 1.02

### E. LL-R (cued recall) from the same result JSONs, at each life's final checkpoint

| life | day | intact | hippocampus-off | consolidated-off | both-off | LL-E intact/hip/cons/both | A4 gate |
|---|---|---|---|---|---|---|---|
| L-dev-04 | 40 | 8/39 | 5/39 | 5/39 | 0/39 | 8/24/8/24/7/24/7/24 | PASS |
| L-dev-03 | 14 | 3/8 | 1/8 | 2/8 | 1/8 | 1/5/2/5/2/5/2/5 | fail |
| L-dev-05 | 14 | 2/8 | 0/8 | 0/8 | 0/8 | 7/8/7/8/4/8/4/8 | fail |
| pooled (sum) | final | 13/55 | 6/55 | 7/55 | 1/55 | | |

## Notes on the tables
- UU = mean final uu / 2 over uu probes (uncued). Intrusion = share of all replies (uu + control) with final intrusion 1; ctrl-intr = on controls only. Invention = share of all replies. Stale = share of update-probe replies (n in brackets). Broken = share of all replies.
- UU non-broken = UU over uu replies with broken < 0.5 (diagnostic, not a headline; per the V7 audit note do not condition the headline on it). It is also 0.000-0.167 everywhere, so the zero is not only the broken replies.
- Memory contribution = UU(intact) - UU(arm), paired on the same ask, 95% bootstrap over probes (2000 resamples, seed 0). The bootstrap over probes is not clustered by life here (per-life rows), so the pooled CI understates between-life variance. One seed.
- Day memory = intact - hippocampus-off; slept weights = intact - consolidated-off; both are 0.000 per life and +0.021 / +0.031 pooled day 14, none a counted difference.
- Day-40 stale: intact 1/4 and hippocampus-off 1/4 update replies use a superseded value; both-off 0/4 (it uses nothing). Invention is 0-0.083 in adapters-on arms only (intact pooled day 14 0.028).
- Notes in the result JSON: "a UU turn stored an episode (dropped)" on intact and consolidated-off at every checkpoint (UU turns are not kept in the lived episode store; as designed).

## Twin use vs recall (section D reading)
- Cued twins ask for the fact outright, yet intact twin UU is only 0.125 (share >=1: 0.208), and both-off scores 0.146 (consolidated-off 0.125): twin scores are the same with and without memory, so they come from what the twin text itself supplies, not from the brain's memory. Hippocampus-off is lowest (0.021, 94% broken at day 14).
- V8 (twin >= uncued for intact): holds, +0.109, but only because uncued is at the floor. Cued recall by this reading is also weak: it matches LL-R (13/55 intact vs 1/55 both-off).
- V3c on the calibration refs: informed = 2 and recited <= 1 in 23/24 pairs (0.96, bar 0.80): the judges separate use from recitation.

## Not done
- V7 independent spot audit; six seeds; test lives (L-test-01..06 untouched).
- UU-net is in `score.txt` (intact -0.047, hippocampus-off -0.215, others 0.000).

