# Ablation + scale table (seed 42, full 81.8M WikiText-103 stream)

Held-out NLL (nats/word), constant lr, read from the result jsons in _scratch_gs/{fill,ctrl,abl}. 'host' = where it ran (path in json); s/Mtok is not comparable across hosts (A10G ~1.45x slower than 3090 per abl/jobs.txt). FLOPs were recorded (FLOPS.md) only for the small arms: PFLOPs@81.8M tfm_small 29.75, tfm_replay 59.51, g4c4 67.72 (e-prop 8.21). No FLOPs recorded for nocounts, noeprop or medium arms.

| arm | 16M | 32M | 64M | 81.8M | min over ckpts | s/Mtok train | VRAM GB | host |
|---|---|---|---|---|---|---|---|---|
| g4c4 (small) | 4.5169 | 4.3183 | 4.1643 | 4.1053 | 4.1053 | 29.2 | 9.2 | 3090 |
| g4c4 minus counts | 4.6066 | 4.4030 | 4.2582 | 4.2059 | 4.2059 | 39.3 | 6.3 | AWS A10G |
| g4c4 minus e-prop | 4.5188 | 4.3193 | 4.1678 | 4.1139 | 4.1139 | 32.3 | 7.3 | AWS A10G |
| tfm_replay (small) | 4.6110 | 4.4023 | 4.2736 | 4.2284 | 4.2284 | 29.0 | 4.5 | AWS A10G |
| tfm_small | 4.9978 | 4.7404 | 4.5502 | 4.4772 | 4.4772 | 10.4 | 3.7 | 3090 |
| g4c4 med tlr1e-3 | 4.7238 | 4.4028 | 4.1507 | 4.0834 | 4.0834 | 77.0 | 12.2 | AWS A10G |
| g4c4 med tlr3e-4 | 4.3904 | 4.1529 | 3.9705 | 3.9167 | 3.9167 | 77.1 | 12.2 | AWS A10G |
| tfm_replay med lr1e-3 | 4.8321 | 4.4650 | 4.2496 | 4.1921 | 4.1921 | 64.4 | 7.4 | AWS A10G |
| tfm_replay med lr3e-4 | 4.4543 | 4.2105 | 4.0396 | 3.9820 | 3.9820 | 64.4 | 7.4 | AWS A10G |
| tfm_med lr1e-3 | 5.2209 | 5.3737 | 5.8455 | 5.9829 | 5.2209 | 24.0 | 6.5 | 3090 |
| tfm_med lr3e-4 | 4.8362 | 4.5552 | 4.3227 | 4.2417 | 4.2417 | 24.3 | 6.5 | 3090 |

## Deltas (negative = first term better), at 16M / 32M / 64M / 81.8M

- counts carry (nocounts - g4c4): +0.0897 / +0.0847 / +0.0939 / +0.1005
- e-prop carries (noeprop - g4c4): +0.0019 / +0.0011 / +0.0035 / +0.0086
- small hybrid edge (g4c4 - tfm_replay): -0.0941 / -0.0841 / -0.1093 / -0.1231
- medium hybrid edge, lr 3e-4 both sides (best lr each side): -0.0639 / -0.0576 / -0.0691 / -0.0653
- medium hybrid edge, lr 1e-3 both sides: -0.1083 / -0.0622 / -0.0988 / -0.1088
- g4c4 small->medium (3e-4): -0.1886; tfm_replay small->medium (3e-4): -0.2464; tfm small->medium (3e-4): -0.2355

## Diverged / degraded

- No run has nan=true. tfm_med lr1e-3 (no replay) degraded: best 5.22 at 16M, then rose to 5.98 at 81.8M (instability / plasticity loss at high constant lr). The 1e-3 replay and hybrid medium runs did not rise but are worse than their 3e-4 twins (4.19 vs 3.98; 4.08 vs 3.92): 1e-3 is too high at medium, 3e-4 is best for all three medium arms.
- Small arms use the lr baked into their plugins (not swept here); medium lr was swept on both sides, so best-lr comparison is fair at medium but the small comparison is single-lr.
