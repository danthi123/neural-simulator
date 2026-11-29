# EXPLORE explore_recall_drift_01b

Question: Which sleep mechanism stores more told-fact recall per unit of language drift at 0.1B (hippocampal-advantage weighting, consolidation-gated cycles, day-residue dreams)?

EXPLORE: a map, no prereg, pick rule or verdict; 32/32 jobs done; commit 80c97d25ce5b, brain/ tree e527811baab5; smoke memcap 5 GB. Numbers only; read them, then decide the next step.

| variant | seed | arm | recall/12 | false_recall | paraphrase | generic_kl | heldout_kl_dev | recall_per_heldout_kl | recall_per_generic_kl | replay_start | replay_end | adapter_norm | answer_logprob | steps_run | gain_top_share | n_dreams | seconds | job | params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g_ref | 7 | gradient | 3 | 1 | 1 | 0.0324 | 0.1224 | 24.52 | 92.61 | 2.609 | 0.1567 | 17.31 | -13.35 | 240 |  |  | 212.3 | done | `--arms gradient` |
| g_ref | 8 | gradient | 6 | 4 | 6 | 0.03651 | 0.1204 | 49.83 | 164.3 | 2.609 | 0.1667 | 15.04 | -13.64 | 240 |  |  | 195.1 | done | `--arms gradient` |
| r15_ref | 7 | gradient_rank | 6 | 1 | 3 | 0.03812 | 0.1361 | 44.07 | 157.4 | 2.609 | 0.1709 | 12.59 | -14.78 | 240 |  |  | 201.3 | done | `--arms gradient_rank --grad-rank-lr 1.5e-5` |
| r15_ref | 8 | gradient_rank | 8 | 3 | 1 | 0.04299 | 0.1501 | 53.31 | 186.1 | 2.609 | 0.1811 | 13.07 | -13.4 | 240 |  |  | 208.2 | done | `--arms gradient_rank --grad-rank-lr 1.5e-5` |
| r3_ref | 7 | gradient_rank | 9 | 2 | 7 | 0.04594 | 0.1501 | 59.98 | 195.9 | 2.609 | 0.1625 | 17.04 | -14.57 | 240 |  |  | 203.5 | done | `--arms gradient_rank --grad-rank-lr 3e-5` |
| r3_ref | 8 | gradient_rank | 8 | 3 | 5 | 0.04686 | 0.1625 | 49.22 | 170.7 | 2.609 | 0.1719 | 16.99 | -13.33 | 240 |  |  | 187.1 | done | `--arms gradient_rank --grad-rank-lr 3e-5` |
| r5_ref | 7 | gradient_rank | 10 | 2 | 6 | 0.05097 | 0.1835 | 54.48 | 196.2 | 2.609 | 0.1636 | 22.43 | -14.16 | 240 |  |  | 211.8 | done | `--arms gradient_rank` |
| r5_ref | 8 | gradient_rank | 9 | 3 | 5 | 0.04478 | 0.1734 | 51.9 | 201 | 2.609 | 0.1782 | 21.65 | -13.18 | 240 |  |  | 199 | done | `--arms gradient_rank` |
| r5_adv1 | 7 | gradient_rank | 11 | 2 | 7 | 0.0656 | 0.2304 | 47.74 | 167.7 | 2.609 | 0.2051 | 23.74 | -14.48 | 240 | 0.1889 |  | 198 | done | `--arms gradient_rank --adv-power 1` |
| r5_adv1 | 8 | gradient_rank | 10 | 3 | 6 | 0.05877 | 0.2203 | 45.4 | 170.2 | 2.609 | 0.2097 | 23.06 | -13.48 | 240 | 0.1889 |  | 209.5 | done | `--arms gradient_rank --adv-power 1` |
| r5_adv2 | 7 | gradient_rank | 9 | 2 | 7 | 0.05001 | 0.2101 | 42.84 | 180 | 2.609 | 0.3078 | 23.43 | -14.42 | 240 | 0.1889 |  | 207.1 | done | `--arms gradient_rank --adv-power 2` |
| r5_adv2 | 8 | gradient_rank | 10 | 3 | 7 | 0.0409 | 0.1825 | 54.79 | 244.5 | 2.609 | 0.2721 | 23.33 | -13.77 | 240 | 0.1889 |  | 195.4 | done | `--arms gradient_rank --adv-power 2` |
| r15_adv2 | 7 | gradient_rank | 5 | 2 | 1 | 0.05449 | 0.1845 | 27.1 | 91.75 | 2.609 | 0.2819 | 13.61 | -14.94 | 240 | 0.1889 |  | 216.2 | done | `--arms gradient_rank --grad-rank-lr 1.5e-5 --adv-power 2` |
| r15_adv2 | 8 | gradient_rank | 9 | 3 | 4 | 0.05847 | 0.1987 | 45.29 | 153.9 | 2.609 | 0.2814 | 13.45 | -13.72 | 240 | 0.1889 |  | 202.3 | done | `--arms gradient_rank --grad-rank-lr 1.5e-5 --adv-power 2` |
| g_adv2 | 7 | gradient | 7 | 4 | 7 | 0.04056 | 0.1568 | 44.65 | 172.6 | 2.609 | 0.238 | 17.28 | -13.03 | 240 | 0.1889 |  | 194.3 | done | `--arms gradient --adv-power 2` |
| g_adv2 | 8 | gradient | 9 | 3 | 9 | 0.03044 | 0.1305 | 68.95 | 295.6 | 2.609 | 0.2427 | 18.19 | -12.78 | 240 | 0.1889 |  | 201.3 | done | `--arms gradient --adv-power 2` |
| r5_cyc4 | 7 | gradient_rank | 9 | 2 | 7 | 0.04463 | 0.16 | 56.25 | 201.7 | 2.609 | 0.167 | 22.52 | -14.11 | 240 | 0.1889 |  | 204.1 | done | `--arms gradient_rank --cycles 4` |
| r5_cyc4 | 8 | gradient_rank | 9 | 3 | 3 | 0.04325 | 0.1645 | 54.71 | 208.1 | 2.609 | 0.1719 | 22.24 | -12.8 | 240 | 0.1889 |  | 214.2 | done | `--arms gradient_rank --cycles 4` |
| r5_cyc4_stop | 7 | gradient_rank | 9 | 2 | 6 | 0.03877 | 0.1672 | 53.82 | 232.1 | 2.609 | 0.2288 | 23.82 | -14.21 | 240 | 0.1889 |  | 210.1 | done | `--arms gradient_rank --cycles 4 --stop-ce 0.5` |
| r5_cyc4_stop | 8 | gradient_rank | 9 | 4 | 8 | 0.05867 | 0.2057 | 43.75 | 153.4 | 2.609 | 0.3093 | 23.25 | -12.92 | 240 | 0.1889 |  | 192.9 | done | `--arms gradient_rank --cycles 4 --stop-ce 0.5` |
| r5_dream0 | 7 | gradient_rank | 8 | 2 | 3 | 0.05319 | 0.1221 | 65.49 | 150.4 | 2.609 | 0.1784 | 20.93 | -13.79 | 240 |  | 12 | 232.7 | done | `--arms gradient_rank --dream-n 12` |
| r5_dream0 | 8 | gradient_rank | 9 | 3 | 4 | 0.06372 | 0.1245 | 72.31 | 141.2 | 2.609 | 0.1958 | 20.39 | -13.04 | 240 |  | 12 | 217.2 | done | `--arms gradient_rank --dream-n 12` |
| r5_dream80 | 7 | gradient_rank | 8 | 1 | 3 | 0.06996 | 0.1386 | 57.7 | 114.3 | 2.609 | 0.3683 | 23.85 | -13.21 | 240 |  | 12 | 244.5 | done | `--arms gradient_rank --dream-n 12 --dream-every 80` |
| r5_dream80 | 8 | gradient_rank | 7 | 2 | 3 | 0.08265 | 0.1395 | 50.17 | 84.69 | 2.609 | 0.4544 | 22.88 | -13.01 | 240 |  | 12 | 265 | done | `--arms gradient_rank --dream-n 12 --dream-every 80` |
| r15_dream80 | 7 | gradient_rank | 6 | 1 | 2 | 0.04966 | 0.1003 | 59.83 | 120.8 | 2.609 | 0.3196 | 11.94 | -14.28 | 240 |  | 12 | 251.6 | done | `--arms gradient_rank --grad-rank-lr 1.5e-5 --dream-n 12 --dream-every 80` |
| r15_dream80 | 8 | gradient_rank | 4 | 1 | 0 | 0.06179 | 0.1207 | 33.13 | 64.74 | 2.609 | 0.3421 | 12.08 | -13.85 | 240 |  | 12 | 250.2 | done | `--arms gradient_rank --grad-rank-lr 1.5e-5 --dream-n 12 --dream-every 80` |
| r5_adv2_dream80 | 7 | gradient_rank | 8 | 1 | 5 | 0.06645 | 0.1442 | 55.49 | 120.4 | 2.609 | 0.3627 | 24.17 | -13.61 | 240 | 0.1889 | 12 | 264.7 | done | `--arms gradient_rank --adv-power 2 --dream-n 12 --dream-every 80` |
| r5_adv2_dream80 | 8 | gradient_rank | 7 | 2 | 3 | 0.06582 | 0.1427 | 49.05 | 106.3 | 2.609 | 0.3495 | 23.03 | -13.09 | 240 | 0.1889 | 12 | 253.5 | done | `--arms gradient_rank --adv-power 2 --dream-n 12 --dream-every 80` |
| r5_adv2_cyc4_stop | 7 | gradient_rank | 10 | 2 | 5 | 0.04175 | 0.1793 | 55.76 | 239.5 | 2.609 | 0.3077 | 24.7 | -14.1 | 240 | 0.1889 |  | 209.1 | done | `--arms gradient_rank --adv-power 2 --cycles 4 --stop-ce 0.5` |
| r5_adv2_cyc4_stop | 8 | gradient_rank | 6 | 3 | 5 | 0.06064 | 0.2196 | 27.32 | 98.94 | 2.609 | 0.313 | 25.03 | -13.62 | 240 | 0.1889 |  | 211.2 | done | `--arms gradient_rank --adv-power 2 --cycles 4 --stop-ce 0.5` |
| r5_all | 7 | gradient_rank | 4 | 2 | 2 | 0.06349 | 0.156 | 25.64 | 63 | 2.609 | 0.4314 | 25.02 | -13.23 | 240 | 0.1889 | 12 | 250.8 | done | `--arms gradient_rank --adv-power 2 --cycles 4 --stop-ce 0.5 --dream-n 12 --dream-every 80` |
| r5_all | 8 | gradient_rank | 8 | 3 | 4 | 0.07895 | 0.1503 | 53.24 | 101.3 | 2.609 | 0.3557 | 23.77 | -13.51 | 240 | 0.1889 | 12 | 255.4 | done | `--arms gradient_rank --adv-power 2 --cycles 4 --stop-ce 0.5 --dream-n 12 --dream-every 80` |
