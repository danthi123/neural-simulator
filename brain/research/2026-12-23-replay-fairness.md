# Replay fairness: does g4c4's lead over the transformer survive? (2026-12-23)

**Plain language.** g4c4 (a transformer plus e-prop and count tables, with uniform replay at about 2 updates per stream
token) beat the plain transformer (tfm_small) by 0.48 nats at 16M tokens. We gave the plain transformer the same replay
(tfm_replay) and the same learning-rate cooldown. Most of the lead is plain replay, which is already known to work
(Prabhu 2023; Chaudhry 2019; Rolnick 2019). Against tfm_replay the hybrid's own part (counts plus e-prop) is worth
0.09 to 0.12 nats at matched tokens and constant lr, about 0.05 once both are cooled, and it is not demonstrated at equal
FLOPs (within about +/-0.02, unresolved). At equal wall-clock it is mixed, and with cooldown the transformer is ahead.
This is seed 42 for cooldown and for the no-replay control, and two seeds (42, 43) for constant lr. It is not a six-seed
result and is not a generalization claim. Gap 5 (a benefit that survives equal compute) stays open.

Full report with all derivations: `brain/experiments/results/replay_fairness/REPLAY_FAIRNESS.md`
(regenerate: `python3 _scratch_gs/replay_fairness.py`, committed in 7669e3d24). Skeptic review is incorporated below. Prior-art map and fairness rules:
`_scratch_arch/prior_art_replay_2026-12-23.md`. Record check (`tools/before_you_build.sh "replay fairness growth search"`):
only old-track replay findings came back (2026-07-25 gap5 replay AdEx-specific, 2026-08-08 sleep replay), which concern
spiking-substrate replay, not LM replay. Nothing prior on this question.

## Table

NLL = held-out nats/word on WikiText-103 (single pass, 81.8M tokens, prequential). "cool" = linear lr cooldown to 0 over
the last 20% of a schedule ending at the read point. Slope = nats per doubling, 16M to 81.8M. s/Mtok is train wall-clock on
one AWS g5.2xlarge (A10G).

| arm | tfm passes/tok (+e-prop) | GFLOPs/stream tok | 16M const | 16M cool | 81.8M const | 81.8M cool | slope const | slope cool | s/Mtok |
|---|---|---|---|---|---|---|---|---|---|
| tfm_small | 1.00 | 0.364 | 4.9978 | 4.7907 | 4.4772 | 4.1766 | -0.221 | -0.261 | 14.3 |
| tfm_replay | 2.00 | 0.727 | 4.6110 | 4.3741 | 4.2284 | 3.8692 | -0.163 | -0.215 | 29.0 |
| g3c3_norep (g4c4, rep 0) | 1.00 + 1 | 0.464 | 4.7835 | no run | 4.2593 | no run | -0.223 | n/a | 27.2 (other instance) |
| g4c4 | 2.00 + 1 | 0.828 | 4.5169 | 4.3274 | 4.1053 | 3.8195 | -0.175 | -0.216 | 41.6 |
| tfm_replay s43 | 2.00 | 0.727 | 4.6103 | n/a | 4.2304 | n/a | -0.161 | n/a | 29.0 |
| g4c4 s43 | 2.00 + 1 | 0.828 | 4.5246 | n/a | 4.1155 | n/a | -0.174 | n/a | 41.6 |

## The four answers, as narrowed by the skeptic

Leads are g4c4 minus the comparison, negative = g4c4 better; written below as positive lead for g4c4.

1. **Replay-matched transformer (tfm_replay), matched tokens, constant lr: survives, small.** Lead 0.094 at 16M and 0.123 at
   81.8M (seed 43: 0.086 and 0.115), i.e. 0.09 to 0.12 of the original 0.48.
2. **g4c4 with replay off (g3c3_norep): the hybrid still beats tfm_small.** By 0.214 at 16M and 0.218 at 81.8M. At 16M replay
   explains 0.267 of 0.481 (55%), counts plus e-prop 0.214; at 81.8M 41% and 0.218. The parts are not additive. No cooled
   g3c3_norep exists, so the cooled split is undefined.
3. **Matched compute (constant lr).**
   - Equal FLOPs: lead over tfm_small 0.185 at 29.75 PFLOPs; over tfm_replay 0.092 at 59.51 PFLOPs (range 0.047 to 0.136).
   - Equal wall-clock vs tfm_small: 0.134 (both 3090) and 0.136 (both A10G).
   - Equal wall-clock vs tfm_replay: the `FLOPS.md` -0.122 row is confounded (g4c4 on 3090 at 29.2 s/Mtok, tfm_replay on A10G;
     on the same A10G g4c4 is 41.6 s/Mtok). On one instance type the sign is mixed: tfm_replay is ahead by 0.004 to 0.014
     from about 460 to 930 s (seed 43 alike), and g4c4 leads by 0.02 to 0.04 only after about 1300 s (0.043 at 2371 s,
     a lower bound because it uses a chord). Not "marginal survival".
4. **Cooldown ending at the read point.**
   - Matched tokens: lead over tfm_small 0.463 (16M) and 0.357 (81.8M); over tfm_replay 0.047 and 0.050, about half of the
     constant-lr lead, because tfm_replay gains more from cooling (0.237 vs 0.189 at 16M; 0.359 vs 0.286 at 81.8M).
   - Cooled, equal FLOPs vs tfm_replay: **no demonstrated lead, within about +/-0.02, unresolved.** The report's one-sided
     bounds (at most 0.007 at 13.24 PFLOPs, at least 0.010 at 59.51 PFLOPs) point opposite ways, and its convexity premise
     fails for tfm_small and g3c3_norep, so the "gone, about 0.01" wording is not established. vs tfm_small the lead survives
     (0.10 to 0.15).
   - Cooled, equal wall-clock (one A10G): vs tfm_small small lead (0.03 to 0.07); vs tfm_replay **g4c4 is behind** by 0.062 at
     both ends of the chord.

Stability gap: none arm-specific; preq rises fall at the same stream positions in every arm; cooldown never raises preq. No
plasticity collapse at 2 updates/token, but replay arms' flatter late slope cannot separate diminishing repeats from slow
plasticity loss.

## Caveats

- Seeds: 42 for all cooldown runs and g3c3_norep; 42 and 43 for constant-lr g4c4 vs tfm_replay. Not six.
- Hosts: fill/g4/baselines/g1 on the local 3090 (dant123-wk); ctrl on four AWS g5.2xlarge instances; cool on one
  (ip-172-31-44-90). Same point differs 0.001 to 0.006 across hosts. g3c3_norep ran on a different instance from the other
  AWS runs. Wall-clock valid only within `cool/*`. Data hash identical in all runs (`a33422c859534eb5`); no code hash recorded.
- FLOPs flatter g4c4: transformer is bf16, e-prop fp32/tf32 (12.9 s/Mtok for 0.100 GFLOP vs 14.3 s/Mtok for 0.364).
  Count-table work is not in FLOPs and needs over 10 GB RAM.
- Cooled comparisons at intermediate budgets use chords between two cooled endpoints from different runs.
- g4c4's transformer lr during cooldown is not recorded; cooling is inferred (e-prop and gate lr are recorded as cooled).
- No lesion run; answer-rate probes not applicable (held-out NLL). `where_ran.py` reports unknown (jsons carry `meta.host`).

## Still missing

- Six seeds for any claim; cooled g3c3_norep; tfm_replay and g3c3_norep TinyStories shift runs (the 1.77-nat retention
  advantage of g4c4 over tfm_small cannot be split between replay and counts).
- Cooled runs at more budget points (curve, not chord) to settle equal-FLOP and equal-wall-clock sign.
- Same-instance wall-clock for g4c4 vs tfm_replay with seed 43 cooled.
- Gap 3 (ordered or surprise-weighted replay beating uniform at equal compute and schedule) and gap 6 (higher update ratio,
  with tfm_replay at the same ratio, both cooled).

Results: `brain/experiments/results/replay_fairness/` (summary.json holds the `preconditions` block).
