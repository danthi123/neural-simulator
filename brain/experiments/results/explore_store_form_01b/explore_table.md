# EXPLORE explore_store_form_01b

Question: Why does gradient on the rank units (gradient_rank, recall 10/12 at 0.1B dev seed 7) store told facts so much better than the plain gradient arm (3/12)?

EXPLORE: a map, no prereg, pick rule or verdict; 26/26 jobs done; commit e31c07db1fbe, brain/ tree 5e32a60e6dbb; smoke memcap 5 GB. Numbers only; read them, then decide the next step.

| variant | seed | arm | recall/12 | false_recall | paraphrase | generic_kl | heldout_kl_dev | replay_start | replay_end | adapter_norm | norm_A | norm_B | answer_logprob | seconds | job | params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g_ref | 7 | gradient | 3 | 1 | 1 | 0.0324 | 0.1224 | 2.609 | 0.1567 | 17.31 | 14.46 | 3.539 | -13.35 | 215.1 | done | `--arms gradient` |
| g_ref | 8 | gradient | 6 | 4 | 6 | 0.03651 | 0.1204 | 2.609 | 0.1667 | 15.04 | 14.32 | 3.113 | -13.64 | 195.6 | done | `--arms gradient` |
| r_ref | 7 | gradient_rank | 10 | 2 | 6 | 0.05097 | 0.1835 | 2.609 | 0.1636 | 22.43 | 0.3863 | 215 | -14.16 | 195.6 | done | `--arms gradient_rank` |
| r_ref | 8 | gradient_rank | 9 | 3 | 5 | 0.04478 | 0.1734 | 2.609 | 0.1782 | 21.65 | 0.3755 | 214.7 | -13.18 | 206.7 | done | `--arms gradient_rank` |
| g_lr5e-5 | 7 | gradient | 1 | 1 | 0 | 0.03018 | 0.1179 | 2.609 | 0.1766 | 4.837 | 14.06 | 1.021 | -13.77 | 202.9 | done | `--arms gradient --grad-lr 5e-5` |
| g_lr5e-5 | 8 | gradient | 2 | 2 | 1 | 0.03722 | 0.1371 | 2.609 | 0.1755 | 4.93 | 14.07 | 1.036 | -13.76 | 189.3 | done | `--arms gradient --grad-lr 5e-5` |
| g_lr1.5e-3 | 7 | gradient | 5 | 3 | 1 | 0.1355 | 0.6939 | 2.609 | 0.4226 | 75.78 | 18.64 | 12.08 | -14.04 | 212.2 | done | `--arms gradient --grad-lr 1.5e-3` |
| g_lr1.5e-3 | 8 | gradient | 1 | 2 | 0 | 0.09321 | 0.6896 | 2.609 | 0.2634 | 79.43 | 18.93 | 12.35 | -12.62 | 196.8 | done | `--arms gradient --grad-lr 1.5e-3` |
| g_steps480 | 7 | gradient | 4 | 3 | 1 | 0.03703 | 0.1369 | 2.609 | 0.1621 | 19.13 | 14.65 | 3.91 | -13.06 | 360.6 | done | `--arms gradient --steps 480` |
| g_steps480 | 8 | gradient | 8 | 4 | 4 | 0.03073 | 0.1277 | 2.609 | 0.1603 | 17.26 | 14.55 | 3.574 | -13.44 | 369.8 | done | `--arms gradient --steps 480` |
| r_lr5e-4 | 7 | gradient_rank | 0 | 0 | 0 | 0.6521 | 2.539 | 2.609 | 0.6039 | 217.7 | 3.883 | 215 | -15.11 | 211.8 | done | `--arms gradient_rank --grad-rank-lr 5e-4` |
| r_lr5e-4 | 8 | gradient_rank | 1 | 0 | 1 | 0.7498 | 2.099 | 2.609 | 0.7425 | 189.1 | 3.37 | 214.7 | -16.63 | 198.9 | done | `--arms gradient_rank --grad-rank-lr 5e-4` |
| r_lr1.5e-5 | 7 | gradient_rank | 6 | 1 | 3 | 0.03812 | 0.1361 | 2.609 | 0.1709 | 12.59 | 0.2164 | 215 | -14.78 | 213.6 | done | `--arms gradient_rank --grad-rank-lr 1.5e-5` |
| r_lr1.5e-5 | 8 | gradient_rank | 8 | 3 | 1 | 0.04299 | 0.1501 | 2.609 | 0.1811 | 13.07 | 0.2246 | 214.7 | -13.4 | 191.4 | done | `--arms gradient_rank --grad-rank-lr 1.5e-5` |
| g_freezeA | 7 | gradient | 1 | 0 | 1 | 0.03389 | 0.1318 | 2.609 | 0.1598 | 16.48 | 13.87 | 3.584 | -13.65 | 211.4 | done | `--arms gradient --grad-freeze A` |
| g_freezeA | 8 | gradient | 3 | 3 | 0 | 0.03432 | 0.1374 | 2.609 | 0.162 | 16.5 | 13.88 | 3.575 | -13.95 | 204.1 | done | `--arms gradient --grad-freeze A` |
| r_bfan_lr5e-4 | 7 | gradient_rank | 8 | 2 | 6 | 0.04845 | 0.1597 | 2.609 | 0.164 | 19.24 | 4.171 | 13.86 | -14.28 | 198.1 | done | `--arms gradient_rank --rank-b-init fan --grad-rank-lr 5e-4` |
| r_bfan_lr5e-4 | 8 | gradient_rank | 8 | 3 | 4 | 0.04619 | 0.1698 | 2.609 | 0.176 | 18.84 | 4.089 | 13.85 | -13.24 | 196.6 | done | `--arms gradient_rank --rank-b-init fan --grad-rank-lr 5e-4` |
| r_bfan | 7 | gradient_rank | 2 | 0 | 1 | 0.05814 | 0.1611 | 2.609 | 0.3644 | 7.022 | 1.512 | 13.86 | -15.15 | 222.9 | done | `--arms gradient_rank --rank-b-init fan` |
| r_bfan | 8 | gradient_rank | 2 | 1 | 2 | 0.05959 | 0.1672 | 2.609 | 0.3956 | 7.089 | 1.539 | 13.85 | -14.19 | 194.6 | done | `--arms gradient_rank --rank-b-init fan` |
| r_learnB | 7 | gradient_rank | 11 | 2 | 6 | 0.0499 | 0.182 | 2.609 | 0.1629 | 22.32 | 0.3843 | 215 | -14.11 | 203.7 | done | `--arms gradient_rank --rank-learn-b` |
| r_learnB | 8 | gradient_rank | 9 | 3 | 5 | 0.04459 | 0.1731 | 2.609 | 0.1773 | 21.5 | 0.3729 | 214.7 | -13.18 | 208 | done | `--arms gradient_rank --rank-learn-b` |
| r_learnB_lr5e-4 | 7 | gradient_rank | 3 | 2 | 1 | 0.3092 | 1.948 | 2.609 | 0.2867 | 203.7 | 3.643 | 214.1 | -13.78 | 190.9 | done | `--arms gradient_rank --rank-learn-b --grad-rank-lr 5e-4` |
| r_learnB_lr5e-4 | 8 | gradient_rank | 0 | 1 | 0 | 0.6734 | 2.303 | 2.609 | 0.6933 | 204.3 | 3.67 | 213.8 | -15.78 | 198.2 | done | `--arms gradient_rank --rank-learn-b --grad-rank-lr 5e-4` |
| r_learnB_fan_lr5e-4 | 7 | gradient_rank | 5 | 4 | 3 | 0.03944 | 0.1359 | 2.609 | 0.1528 | 14.95 | 3.115 | 14.32 | -14.02 | 207.1 | done | `--arms gradient_rank --rank-learn-b --rank-b-init fan --grad-rank-lr 5e-4` |
| r_learnB_fan_lr5e-4 | 8 | gradient_rank | 8 | 4 | 6 | 0.03461 | 0.1321 | 2.609 | 0.1645 | 14.13 | 2.968 | 14.28 | -13.52 | 187.9 | done | `--arms gradient_rank --rank-learn-b --rank-b-init fan --grad-rank-lr 5e-4` |
