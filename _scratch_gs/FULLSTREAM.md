# Full-stream follow-up (seed 42)

Held-out NLL (nats/word). slope = mean NLL change per doubling over 16/32/64M (more negative = still improving). Last = final checkpoint.

| run | 8M | 16M | 32M | 64M | last (tokens) | slope16-64 | vs tfm_small last | flag | tfm passes/tok | opt steps/Mtok | PFLOPs@16M | PFLOPs@last |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tfm_small_full_s42 | 5.199 | 4.998 | 4.740 | 4.550 | 4.477 (81.8M) | -0.224 | +0.000 |  | 1.00 | 244 | 5.82 | 29.75 |
| eprop n1024 lr0.001 | 5.412 | 5.169 | 4.969 | 4.814 | 4.770 (81.8M) | -0.178 | +0.292 |  | 0.00 | 244 | 1.61 | 8.21 |
| g3c3_norep_s42 | 4.956 | 4.784 | 4.550 | 4.331 | 4.259 (81.8M) | -0.226 | -0.218 | AHEAD of tfm_small | 1.00 | 488 | 7.43 | 37.97 |
| g4c4_s43 | 4.716 | 4.525 | 4.322 | 4.165 | 4.115 (81.8M) | -0.180 | -0.362 | AHEAD of tfm_small | 2.00 | 732 | 13.24 | 67.72 |
| tfm_replay_s42 | 4.840 | 4.611 | 4.402 | 4.274 | 4.228 (81.8M) | -0.169 | -0.249 | AHEAD of tfm_small | 2.00 | 488 | 11.64 | 59.51 |
| tfm_replay_s43 | 4.829 | 4.610 | 4.413 | 4.274 | 4.230 (81.8M) | -0.168 | -0.247 | AHEAD of tfm_small | 2.00 | 488 | 11.64 | 59.51 |
| g1c3_full_s42 | 5.128 | 4.916 | 4.736 | 4.570 | 4.524 (81.8M) | -0.173 | +0.047 |  | 0.00 | 244 | 1.61 | 8.21 |
| g4c4_full_s42 | 4.718 | 4.517 | 4.318 | 4.164 | 4.105 (81.8M) | -0.176 | -0.372 | AHEAD of tfm_small | 2.00 | 732 | 13.24 | 67.72 |

## Summary (all runs incl. ctrl/ and AWS; s/Mtok = train secs per Mtok; NOT comparable across hosts, A10G ~1.4x slower than the 3090)

| run | 16M | 32M | 64M | 81.8M | slope16-64 | s/Mtok | host | vs tfm_small s42 @81.8M |
|---|---|---|---|---|---|---|---|---|
| tfm_small_full_s42 | 4.998 | 4.740 | 4.550 | 4.477 | -0.224 | 10.4 | 3090 (local) | +0.000 |
| eprop n1024 lr0.001 | 5.169 | 4.969 | 4.814 | 4.770 | -0.178 | n/a | 3090 (local) | +0.292 |
| g3c3_norep_s42 | 4.784 | 4.550 | 4.331 | 4.259 | -0.226 | 27.2 | g5.2xlarge A10G | -0.218 |
| g4c4_s43 | 4.525 | 4.322 | 4.165 | 4.115 | -0.180 | 41.6 | g5.2xlarge A10G | -0.362 |
| tfm_replay_s42 | 4.611 | 4.402 | 4.274 | 4.228 | -0.169 | 29.0 | g5.2xlarge A10G | -0.249 |
| tfm_replay_s43 | 4.610 | 4.413 | 4.274 | 4.230 | -0.168 | 29.0 | g5.2xlarge A10G | -0.247 |
| g1c3_full_s42 | 4.916 | 4.736 | 4.570 | 4.524 | -0.173 | 8.1 | 3090 (local) | +0.047 |
| g4c4_full_s42 | 4.517 | 4.318 | 4.164 | 4.105 | -0.176 | 29.2 | 3090 (local) | -0.372 |
