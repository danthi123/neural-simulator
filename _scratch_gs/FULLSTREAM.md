# Full-stream follow-up (seed 42)

Held-out NLL (nats/word). slope = mean NLL change per doubling over 16/32/64M (more negative = still improving). Last = final checkpoint.

| run | 8M | 16M | 32M | 64M | last (tokens) | slope16-64 | vs tfm_small last | flag | tfm passes/tok | opt steps/Mtok | PFLOPs@16M | PFLOPs@last |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tfm_small_full_s42 | 5.199 | 4.998 | 4.740 | 4.550 | 4.477 (81.8M) | -0.224 | +0.000 |  | 1.00 | 244 | 5.82 | 29.75 |
| eprop n1024 lr0.001 | 5.412 | 5.169 | 4.969 | 4.814 | 4.770 (81.8M) | -0.178 | +0.292 |  | 0.00 | 244 | 1.61 | 8.21 |
| g1c3_full_s42 | 5.128 | 4.916 | 4.736 | 4.570 | 4.524 (81.8M) | -0.173 | +0.047 |  | 0.00 | 244 | 1.61 | 8.21 |
| g4c4_full_s42 (PARTIAL) | 4.718 | 4.517 | 4.318 | 4.318 | 4.318 (32.0M) | -0.099 | -0.422 | AHEAD of tfm_small | 2.00 | 732 | 13.24 | 26.49 |
