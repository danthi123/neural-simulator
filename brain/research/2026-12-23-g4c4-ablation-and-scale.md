# g4c4 ablation and scale (2026-12-23)

Source table: `_scratch_gs/ABLATE_SCALE.md` (commit abef6b01). Every number is read from the result jsons in `_scratch_gs/{fill,ctrl,abl}`. Seed 42, full 81.8M-token WikiText-103 stream, constant lr, held-out NLL in nats/word (lower is better). A fresh-context skeptic recomputed every cell and delta from the checkpoints and they match to 4 decimals.

## Plain language

g4c4 is the hybrid: a transformer plus counts (slow and fast) plus e-prop, trained with replay. We took each part out and re-ran. We also built bigger (medium) versions of the hybrid and the transformers.

- The counts are what help. Removing them costs about 0.1 nats, and the gap does not close as training goes on.
- E-prop does almost nothing at this scale. Removing it costs 0.002 to 0.009 nats.
- So the hybrid's edge over a replay-matched transformer is mostly counts plus replay. Without counts the hybrid (4.2059) is about level with the transformer (4.2284).
- At medium size the hybrid still wins, by a smaller margin (-0.065 against -0.123 at small). The skeptic says the "smaller" claim is confounded by the learning rate (see finding 5), so it is not established.

## Table (final column = 81.8M tokens)

| arm | 16M | 32M | 64M | 81.8M | s/Mtok | host |
|---|---|---|---|---|---|---|
| g4c4 (small) | 4.5169 | 4.3183 | 4.1643 | 4.1053 | 29.2 | 3090 |
| g4c4 minus counts | 4.6066 | 4.4030 | 4.2582 | 4.2059 | 39.3 | A10G |
| g4c4 minus e-prop | 4.5188 | 4.3193 | 4.1678 | 4.1139 | 32.3 | A10G |
| tfm_replay (small) | 4.6110 | 4.4023 | 4.2736 | 4.2284 | 29.0 | A10G |
| tfm_small | 4.9978 | 4.7404 | 4.5502 | 4.4772 | 10.4 | 3090 |
| g4c4 medium, tlr 1e-3 | 4.7238 | 4.4028 | 4.1507 | 4.0834 | 77.0 | A10G |
| g4c4 medium, tlr 3e-4 | 4.3904 | 4.1529 | 3.9705 | 3.9167 | 77.1 | A10G |
| tfm_replay medium, lr 1e-3 | 4.8321 | 4.4650 | 4.2496 | 4.1921 | 64.4 | A10G |
| tfm_replay medium, lr 3e-4 | 4.4543 | 4.2105 | 4.0396 | 3.9820 | 64.4 | A10G |
| tfm_medium, lr 1e-3 | 5.2209 | 5.3737 | 5.8455 | 5.9829 | 24.0 | 3090 |
| tfm_medium, lr 3e-4 | 4.8362 | 4.5552 | 4.3227 | 4.2417 | 24.3 | 3090 |

s/Mtok is comparable only within a host. `abl/jobs.txt` puts the A10G at about 1.45x slower than the 3090 (an estimate, not measured here). `tlr` is the transformer lr; the e-prop lr stays 1e-3 in the medium hybrids.

## Findings (after the skeptic)

1. **Counts carry about 0.1 nats, not shrinking with tokens (SURVIVES).** nocounts minus g4c4: +0.090 / +0.085 / +0.094 / +0.101. Caveat: one seed, and the arm ran on an A10G while its reference ran on the 3090. The gap is stable across checkpoints and much larger than the s43-vs-s42 jitter, so the GPU difference is minor.
2. **E-prop is nearly inert (SURVIVES).** noeprop minus g4c4: +0.002 / +0.001 / +0.004 / +0.009. This holds only at n=1024 with this training budget. Without counts, g4c4 (4.2059) is within 0.02 of tfm_replay (4.2284).
3. **Small hybrid edge (SURVIVES, constant lr only).** g4c4 minus tfm_replay: -0.094 / -0.084 / -0.109 / -0.123. Reproduced on s43 (4.1155 vs 4.2304, -0.115). Under cooldown the gap is about 0.05 (3.8195 vs 3.8692), so the headline numbers apply to constant lr.
4. **Medium edge at lr 3e-4 (SURVIVES as numbers).** -0.064 / -0.058 / -0.069 / -0.065. This is each side's best lr from a two-point sweep (1e-3, 3e-4). The true optimum could be below 3e-4. At lr 1e-3 on both sides the edge is -0.108 / -0.062 / -0.099 / -0.109 and is noisy across checkpoints.
5. **"The edge shrinks with scale, about 47% (-0.123 to -0.065)" (CAVEAT, not established).** The comparison confounds lr with size. Small arms ran at the baked-in 1e-3, which was never swept. Medium's best is 3e-4 and 1e-3 was clearly too high there. At the same lr of 1e-3 the medium edge is -0.109 against -0.123 small, about 12% smaller. Cooling alone moved small g4c4 from 4.105 to 3.820, below constant-lr medium g4c4 at its best lr (3.917), so the small arms are probably lr-limited. The same confound applies to "the transformer gains more from scale" (small to medium at 3e-4: g4c4 -0.189, tfm_replay -0.246, tfm -0.236). Defensible statement: the edge at medium with tuned lr is -0.065, and at small with an unswept lr it is -0.123. No lr-matched small point exists. Medium g4c4 (3.917) still beats the best medium transformers (3.982 tfm_replay, 4.242 tfm_medium).
6. **Divergence and cost (SURVIVES).** No run has nan set. tfm_medium at lr 1e-3 degraded from 5.22 at 16M to 5.98 at 81.8M. The 1e-3 replay and hybrid medium runs did not rise but finished clearly worse than their 3e-4 twins (4.19 vs 3.98, 4.08 vs 3.92). FLOPs were recorded only for the small arms: 29.75 PFLOPs (tfm_small), 59.51 (tfm_replay), 67.72 (g4c4, of which 8.21 is e-prop), so g4c4 costs 1.14x tfm_replay for a -0.123 gain at constant lr. No FLOPs exist for nocounts, noeprop or medium. The medium 1.2x (77.1 vs 64.4 s/Mtok) is wall-clock on one host, not a compute ratio.

## Engagement and provenance (skeptic checks)

- nocounts and noeprop engaged: the flag is in `plugin_kw` and `plugin_info`; `components` and learned-param count differ as expected (nocounts: ReplayTfm + EpropComp, 82.66M; noeprop: ReplayTfm + SlowCount + FastCount, 33.49M).
- `abl/test_abl.log`: 7 passed. Flags off gives byte-identical output; flags on changes components, gate size and CE.
- Same data in every arm: `data_sha` a33422c859534eb5, fork 1, seed 42, 81,805,312 tokens.
- `where_ran.py` printed "unknown=12" (a tool parsing gap). `meta.host` / `meta.where_ran` do record the hosts: 3090 (`dant123-wk`) for g4c4 small, tfm_small, tfm_medium; AWS g5.2xlarge A10G (separate instance per arm) for the rest.
- Answer-rate not applicable: NLL ablations with default-off research flags, no default flipped, no chat probes.

## Caveats

- One seed for all ablations and medium arms (s43 exists only for g4c4 and tfm_replay small). The six-seed rule is not met, so none of this is a generalization claim.
- No cooldown on any ablation or medium arm.
- Hosts differ across arms; only NLL is comparable across hosts, not s/Mtok.
- The small lr is unswept, so the shrink-with-scale claim is lr-confounded.
- FLOPs exist for the small arms only.

## Conclusion for the project

The hybrid's gain at this scale is the counts plus replay; e-prop contributes nothing measurable. The edge is real at small and medium but modest, and whether it shrinks with scale is open until the small arms get an lr sweep. Under the owner's 12-23 rule this line is closed: no finding survives that is not already taken ground (counts and replay are existing components, e-prop is inert). Verdict: SURVIVES for findings 1, 2, 3, 4, 6; CAVEAT for 5; nothing refuted.
