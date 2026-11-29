# EXPLORE explore_where_written_01b

Question: Does writing each told fact into its own most excitable rank units (engram allocation) store more recall per unit of drift at 0.1B, and does the reference line move at 0.4B?

EXPLORE: a map, no prereg, pick rule or verdict; 32/32 jobs done; commit 94940b1f856b, brain/ tree 217e63ad0f3d; smoke memcap 10 GB. Numbers only; read them, then decide the next step.

| variant | seed | model | arm | recall/12 | false_recall | paraphrase | generic_kl | heldout_kl_dev | recall_per_heldout_kl | recall_per_generic_kl | replay_start | replay_end | adapter_norm | answer_logprob | steps_run | seconds | alloc_owned | alloc_overlap | job | params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g_ref | 7 | 0.1b | gradient | 3 | 1 | 1 | 0.0324 | 0.1224 | 24.52 | 92.61 | 2.609 | 0.1567 | 17.31 | -13.35 | 240 | 212.4 |  |  | done | `{m01} --arms gradient` |
| g_ref | 8 | 0.1b | gradient | 6 | 4 | 6 | 0.03651 | 0.1204 | 49.83 | 164.3 | 2.609 | 0.1667 | 15.04 | -13.64 | 240 | 195.6 |  |  | done | `{m01} --arms gradient` |
| r15_ref | 7 | 0.1b | gradient_rank | 6 | 1 | 3 | 0.03812 | 0.1361 | 44.07 | 157.4 | 2.609 | 0.1709 | 12.59 | -14.78 | 240 | 197.7 |  |  | done | `{m01} --arms gradient_rank --grad-rank-lr 1.5e-5` |
| r15_ref | 8 | 0.1b | gradient_rank | 8 | 3 | 1 | 0.04299 | 0.1501 | 53.31 | 186.1 | 2.609 | 0.1811 | 13.07 | -13.4 | 240 | 205.2 |  |  | done | `{m01} --arms gradient_rank --grad-rank-lr 1.5e-5` |
| r5_ref | 7 | 0.1b | gradient_rank | 10 | 2 | 6 | 0.05097 | 0.1835 | 54.48 | 196.2 | 2.609 | 0.1636 | 22.43 | -14.16 | 240 | 202.3 |  |  | done | `{m01} --arms gradient_rank` |
| r5_ref | 8 | 0.1b | gradient_rank | 9 | 3 | 5 | 0.04478 | 0.1734 | 51.9 | 201 | 2.609 | 0.1782 | 21.65 | -13.18 | 240 | 191.1 |  |  | done | `{m01} --arms gradient_rank` |
| r10_ref | 7 | 0.1b | gradient_rank | 8 | 3 | 7 | 0.06142 | 0.2653 | 30.16 | 130.2 | 2.609 | 0.1695 | 37.66 | -12.63 | 240 | 208.1 |  |  | done | `{m01} --arms gradient_rank --grad-rank-lr 1e-4` |
| r10_ref | 8 | 0.1b | gradient_rank | 9 | 4 | 5 | 0.04546 | 0.2266 | 39.72 | 198 | 2.609 | 0.1894 | 34.62 | -12.89 | 240 | 194.7 |  |  | done | `{m01} --arms gradient_rank --grad-rank-lr 1e-4` |
| r5_k4 | 7 | 0.1b | gradient_rank | 5 | 1 | 2 | 0.07966 | 0.3025 | 16.53 | 62.77 | 2.609 | 0.2229 | 24.59 | -14.84 | 240 | 203.5 | 1 | 0.348 | done | `{m01} --arms gradient_rank --alloc-k 4` |
| r5_k4 | 8 | 0.1b | gradient_rank | 3 | 1 | 1 | 0.08336 | 0.355 | 8.45 | 35.99 | 2.609 | 0.2552 | 25.15 | -13.44 | 240 | 207.9 | 1 | 0.35 | done | `{m01} --arms gradient_rank --alloc-k 4` |
| r5_k2 | 7 | 0.1b | gradient_rank | 3 | 0 | 0 | 0.1096 | 0.3683 | 8.15 | 27.38 | 2.609 | 0.4258 | 21.75 | -14.87 | 240 | 210.3 | 0.932 | 0.173 | done | `{m01} --arms gradient_rank --alloc-k 2` |
| r5_k2 | 8 | 0.1b | gradient_rank | 3 | 0 | 0 | 0.1011 | 0.347 | 8.64 | 29.66 | 2.609 | 0.5258 | 21.2 | -14.22 | 240 | 209 | 0.958 | 0.163 | done | `{m01} --arms gradient_rank --alloc-k 2` |
| r5_k4_lock | 7 | 0.1b | gradient_rank | 2 | 1 | 1 | 0.0839 | 0.2401 | 8.33 | 23.84 | 2.609 | 0.4136 | 10.56 | -14.86 | 240 | 215.6 | 1 | 0.358 | done | `{m01} --arms gradient_rank --alloc-k 4 --alloc-lock 0.1` |
| r5_k4_lock | 8 | 0.1b | gradient_rank | 1 | 0 | 0 | 0.08285 | 0.2388 | 4.19 | 12.07 | 2.609 | 0.4203 | 11.99 | -13.93 | 240 | 204.2 | 1 | 0.353 | done | `{m01} --arms gradient_rank --alloc-k 4 --alloc-lock 0.1` |
| r5_k2_lock | 7 | 0.1b | gradient_rank | 0 | 0 | 0 | 0.1175 | 0.3225 | 0 | 0 | 2.609 | 0.6174 | 11.08 | -15.09 | 240 | 203.1 | 1 | 0.164 | done | `{m01} --arms gradient_rank --alloc-k 2 --alloc-lock 0.1` |
| r5_k2_lock | 8 | 0.1b | gradient_rank | 0 | 0 | 0 | 0.1191 | 0.3352 | 0 | 0 | 2.609 | 0.6149 | 11.28 | -14.51 | 240 | 208.1 | 1 | 0.17 | done | `{m01} --arms gradient_rank --alloc-k 2 --alloc-lock 0.1` |
| r10_k4 | 7 | 0.1b | gradient_rank | 5 | 2 | 4 | 0.08542 | 0.4138 | 12.08 | 58.54 | 2.609 | 0.2197 | 35.63 | -13.98 | 240 | 204.1 | 1 | 0.338 | done | `{m01} --arms gradient_rank --grad-rank-lr 1e-4 --alloc-k 4` |
| r10_k4 | 8 | 0.1b | gradient_rank | 7 | 3 | 1 | 0.08874 | 0.3944 | 17.75 | 78.88 | 2.609 | 0.2666 | 36.73 | -12.45 | 240 | 211.3 | 1 | 0.347 | done | `{m01} --arms gradient_rank --grad-rank-lr 1e-4 --alloc-k 4` |
| r10_k2_lock | 7 | 0.1b | gradient_rank | 1 | 0 | 0 | 0.1281 | 0.4316 | 2.32 | 7.8 | 2.609 | 0.5586 | 17.97 | -14.4 | 240 | 209.6 | 1 | 0.148 | done | `{m01} --arms gradient_rank --grad-rank-lr 1e-4 --alloc-k 2 --alloc-lock 0.1` |
| r10_k2_lock | 8 | 0.1b | gradient_rank | 3 | 1 | 0 | 0.1192 | 0.3646 | 8.23 | 25.18 | 2.609 | 0.5428 | 18.74 | -13.33 | 240 | 196.9 | 1 | 0.144 | done | `{m01} --arms gradient_rank --grad-rank-lr 1e-4 --alloc-k 2 --alloc-lock 0.1` |
| r15_k4 | 7 | 0.1b | gradient_rank | 0 | 0 | 0 | 0.06659 | 0.2241 | 0 | 0 | 2.609 | 0.3476 | 12.49 | -14.82 | 240 | 213.4 | 0.995 | 0.377 | done | `{m01} --arms gradient_rank --grad-rank-lr 1.5e-5 --alloc-k 4` |
| r15_k4 | 8 | 0.1b | gradient_rank | 3 | 1 | 1 | 0.08514 | 0.2663 | 11.27 | 35.24 | 2.609 | 0.3699 | 12.58 | -13.98 | 240 | 203.2 | 1 | 0.377 | done | `{m01} --arms gradient_rank --grad-rank-lr 1.5e-5 --alloc-k 4` |
| g_k4 | 7 | 0.1b | gradient | 5 | 3 | 3 | 0.09354 | 0.2937 | 17.02 | 53.46 | 2.609 | 0.1925 | 18.5 | -12.97 | 240 | 195.6 | 0.828 | 0.609 | done | `{m01} --arms gradient --alloc-k 4` |
| g_k4 | 8 | 0.1b | gradient | 2 | 4 | 2 | 0.04527 | 0.2098 | 9.53 | 44.18 | 2.609 | 0.208 | 18 | -13.49 | 240 | 208.9 | 0.807 | 0.655 | done | `{m01} --arms gradient --alloc-k 4` |
| q_g_ref | 7 | 0.4b | gradient | 5 | 2 | 3 | 0.03234 | 0.1064 | 46.99 | 154.6 | 2.579 | 0.1569 | 39.14 | -13.11 | 240 | 528.9 |  |  | done | `--arms gradient` |
| q_g_ref | 8 | 0.4b | gradient | 6 | 3 | 4 | 0.02817 | 0.1092 | 54.96 | 213 | 2.579 | 0.1653 | 35.93 | -12.79 | 240 | 502.6 |  |  | done | `--arms gradient` |
| q_r15_ref | 7 | 0.4b | gradient_rank | 1 | 0 | 0 | 0.0436 | 0.1605 | 6.23 | 22.93 | 2.579 | 0.1662 | 31.62 | -13.71 | 240 | 582.7 |  |  | done | `--arms gradient_rank --grad-rank-lr 1.5e-5` |
| q_r15_ref | 8 | 0.4b | gradient_rank | 6 | 1 | 2 | 0.03864 | 0.1387 | 43.26 | 155.3 | 2.579 | 0.1695 | 31.08 | -13.41 | 240 | 507.8 |  |  | done | `--arms gradient_rank --grad-rank-lr 1.5e-5` |
| q_r3_ref | 7 | 0.4b | gradient_rank | 4 | 0 | 1 | 0.04259 | 0.1412 | 28.34 | 93.92 | 2.579 | 0.161 | 42.85 | -13.56 | 240 | 550.4 |  |  | done | `--arms gradient_rank --grad-rank-lr 3e-5` |
| q_r3_ref | 8 | 0.4b | gradient_rank | 7 | 1 | 4 | 0.03384 | 0.13 | 53.84 | 206.9 | 2.579 | 0.1675 | 42.47 | -13.25 | 240 | 544.6 |  |  | done | `--arms gradient_rank --grad-rank-lr 3e-5` |
| q_r5_ref | 7 | 0.4b | gradient_rank | 7 | 0 | 2 | 0.05229 | 0.1544 | 45.35 | 133.9 | 2.579 | 0.1606 | 56.73 | -13.36 | 240 | 528.9 |  |  | done | `--arms gradient_rank` |
| q_r5_ref | 8 | 0.4b | gradient_rank | 9 | 2 | 6 | 0.03353 | 0.1307 | 68.88 | 268.4 | 2.579 | 0.1701 | 56.01 | -12.8 | 240 | 517 |  |  | done | `--arms gradient_rank` |
