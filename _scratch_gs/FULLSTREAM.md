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
| g4c5_full_s42 | 4.882 | 4.693 | 4.489 | 4.313 | 4.249 (81.8M) | -0.190 | -0.229 | AHEAD of tfm_small | n/a | n/a | n/a | n/a |
| g5c5_full_s42 | 5.014 | 4.786 | 4.541 | 4.332 | 4.259 (81.8M) | -0.227 | -0.218 | AHEAD of tfm_small | n/a | n/a | n/a | n/a |
| g5c6_full_s42 | 4.964 | 4.787 | 4.567 | 4.370 | 4.305 (81.8M) | -0.208 | -0.172 | AHEAD of tfm_small | n/a | n/a | n/a | n/a |
| g5c1_full_s42 (PARTIAL) | 4.673 | 4.487 | 4.298 | 4.298 | 4.298 (32.0M) | -0.094 | -0.442 | AHEAD of tfm_small | n/a | n/a | n/a | n/a |
| g5c4_full_s42 (PARTIAL) | 4.838 | 4.637 | 4.415 | 4.415 | 4.415 (32.0M) | -0.111 | -0.325 | AHEAD of tfm_small | n/a | n/a | n/a | n/a |

## Summary (all runs incl. ctrl/ and AWS; s/Mtok = train secs per Mtok; NOT comparable across hosts, A10G ~1.4x slower than the 3090)

| run | 16M | 32M | 64M | 81.8M | slope16-64 | s/Mtok | host | vs tfm_small s42 @81.8M | vs tfm_replay_s42 @81.8M |
|---|---|---|---|---|---|---|---|---|---|
| tfm_small_full_s42 | 4.998 | 4.740 | 4.550 | 4.477 | -0.224 | 10.4 | 3090 (local) | +0.000 | +0.249 |
| eprop n1024 lr0.001 | 5.169 | 4.969 | 4.814 | 4.770 | -0.178 | n/a | 3090 (local) | +0.292 | +0.541 |
| g3c3_norep_s42 | 4.784 | 4.550 | 4.331 | 4.259 | -0.226 | 27.2 | g5.2xlarge A10G | -0.218 | +0.031 |
| g4c4_s43 | 4.525 | 4.322 | 4.165 | 4.115 | -0.180 | 41.6 | g5.2xlarge A10G | -0.362 | -0.113 |
| tfm_replay_s42 | 4.611 | 4.402 | 4.274 | 4.228 | -0.169 | 29.0 | g5.2xlarge A10G | -0.249 | +0.000 |
| tfm_replay_s43 | 4.610 | 4.413 | 4.274 | 4.230 | -0.168 | 29.0 | g5.2xlarge A10G | -0.247 | +0.002 |
| g1c3_full_s42 | 4.916 | 4.736 | 4.570 | 4.524 | -0.173 | 8.1 | 3090 (local) | +0.047 | +0.296 |
| g4c4_full_s42 | 4.517 | 4.318 | 4.164 | 4.105 | -0.176 | 29.2 | 3090 (local) | -0.372 | -0.123 |
| g4c5_full_s42 | 4.693 | 4.489 | 4.313 | 4.249 | -0.190 | 31.7 | 3090 (local) | -0.229 | +0.020 |
| g5c5_full_s42 | 4.786 | 4.541 | 4.332 | 4.259 | -0.227 | 28.4 | g5.2xlarge A10G | -0.218 | +0.031 |
| g5c6_full_s42 | 4.787 | 4.567 | 4.370 | 4.305 | -0.208 | 58.0 | AWS A10G | -0.172 | +0.077 |
| g5c1_full_s42 (PARTIAL) | 4.487 | 4.298 | nan | nan | +nan | n/a | 3090 (local) | +nan | +nan |
| g5c4_full_s42 (PARTIAL) | 4.637 | 4.415 | nan | nan | +nan | n/a | AWS A10G | +nan | +nan |

Notes (12-23 AWS batch, g5.2xlarge, seeds 42/43; tfm_small baseline exists for seed 42 only, so s43 rows are vs the s42 baseline).
- s/Mtok on A10G is ~1.4x the 3090 for the same job; compare compute only within a host. g5c6 s/Mtok 58.0 is A10G (json lacks where_ran: copied by hand after pull skipped a stale .done).
- g4c4 vs compute-matched control tfm_replay (same replay, no counts): 16M 4.517 vs 4.611 (-0.094), 81.8M 4.105 vs 4.228 (-0.123); s43: 4.115 vs 4.230 (-0.115). Lead survives, shrinks from -0.37 (vs tfm_small) to -0.12.
- g5c4 PARTIAL: CUDA OOM on the 24 GB A10G after the 32M checkpoint (count tables on GPU); rerun needs more memory.
