# EXPLORE explore_standing_state_01b

Question: Does one standing state delta, built at sleep by the hippocampus's own reinstatement of every told episode and applied at the start of every later conversation, store told-fact recall above the weight-change recall-per-drift line at 0.1B?

EXPLORE: a map, no prereg, pick rule or verdict; 23/24 jobs done; commit 2bd2cc60a134, brain/ tree c079c75e2e60; smoke memcap 3 GB. Numbers only; read them, then decide the next step.

| variant | seed | arm | recall/12 | false_recall | paraphrase | generic_kl | heldout_kl_dev | recall_per_heldout_kl | recall_per_generic_kl | answer_logprob | answer_top10 | adapter_norm | backwards | ss_gain | ss_combine | ss_layers | standing_norm | common_share | pairwise_cos | seconds | job | params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ns_ref | 7 | no_sleep | 0 | 0 | 0 | 0 | 0 |  |  | -14.8 | 0 | 0 |  |  |  |  |  |  |  | 36.8 | done | `--arms no_sleep` |
| ns_ref | 8 | no_sleep | 0 | 0 | 0 | 0 | 0 |  |  | -14.8 | 0 | 0 |  |  |  |  |  |  |  | 31.5 | done | `--arms no_sleep` |
| r15_ref | 7 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | failed: rc=137 (memcap 3 GB: OOM kill or kill -9; not retried) | `--arms gradient_rank --grad-rank-lr 1.5e-5` |
| r15_ref | 8 | gradient_rank | 8 | 3 | 1 | 0.04299 | 0.1501 | 53.31 | 186.1 | -13.4 | 0 | 13.07 | 240 |  |  |  |  |  |  | 205.9 | done | `--arms gradient_rank --grad-rank-lr 1.5e-5` |
| r5_ref | 7 | gradient_rank | 10 | 2 | 6 | 0.05097 | 0.1835 | 54.48 | 196.2 | -14.16 | 0 | 22.43 | 240 |  |  |  |  |  |  | 202.3 | done | `--arms gradient_rank` |
| r5_ref | 8 | gradient_rank | 9 | 3 | 5 | 0.04478 | 0.1734 | 51.9 | 201 | -13.18 | 0 | 21.65 | 240 |  |  |  |  |  |  | 187.9 | done | `--arms gradient_rank` |
| m003 | 7 | standing | 0 | 0 | 0 | 0.002787 | 0.004283 | 0 | 0 | -14.61 | 0 | 0 | 0 | 0.03 | mean | all | 4.305 | 0.8775 | 0.7496 | 34 | done | `--arms standing --ss-combine mean --ss-gain 0.03` |
| m003 | 8 | standing | 0 | 0 | 0 | 0.002787 | 0.004283 | 0 | 0 | -14.61 | 0 | 0 | 0 | 0.03 | mean | all | 4.305 | 0.8775 | 0.7496 | 29 | done | `--arms standing --ss-combine mean --ss-gain 0.03` |
| m006 | 7 | standing | 0 | 0 | 0 | 0.009716 | 0.01491 | 0 | 0 | -14.43 | 0 | 0 | 0 | 0.06 | mean | all | 8.609 | 0.8775 | 0.7496 | 29.6 | done | `--arms standing --ss-combine mean --ss-gain 0.06` |
| m006 | 8 | standing | 0 | 0 | 0 | 0.009716 | 0.01491 | 0 | 0 | -14.43 | 0 | 0 | 0 | 0.06 | mean | all | 8.609 | 0.8775 | 0.7496 | 33.3 | done | `--arms standing --ss-combine mean --ss-gain 0.06` |
| m012 | 7 | standing | 0 | 0 | 0 | 0.0303 | 0.04665 | 0 | 0 | -14.08 | 0 | 0 | 0 | 0.12 | mean | all | 17.22 | 0.8775 | 0.7496 | 25.7 | done | `--arms standing --ss-combine mean --ss-gain 0.12` |
| m012 | 8 | standing | 0 | 0 | 0 | 0.0303 | 0.04665 | 0 | 0 | -14.08 | 0 | 0 | 0 | 0.12 | mean | all | 17.22 | 0.8775 | 0.7496 | 26.5 | done | `--arms standing --ss-combine mean --ss-gain 0.12` |
| m025 | 7 | standing | 0 | 0 | 0 | 0.1176 | 0.1801 | 0 | 0 | -13.25 | 0 | 0 | 0 | 0.25 | mean | all | 35.87 | 0.8775 | 0.7496 | 23 | done | `--arms standing --ss-combine mean --ss-gain 0.25` |
| m025 | 8 | standing | 0 | 0 | 0 | 0.1176 | 0.1801 | 0 | 0 | -13.25 | 0 | 0 | 0 | 0.25 | mean | all | 35.87 | 0.8775 | 0.7496 | 23.6 | done | `--arms standing --ss-combine mean --ss-gain 0.25` |
| m05 | 7 | standing | 1 | 0 | 1 | 0.3254 | 0.528 | 1.89 | 3.07 | -12.09 | 0 | 0 | 0 | 0.5 | mean | all | 71.75 | 0.8775 | 0.7496 | 26.4 | done | `--arms standing --ss-combine mean --ss-gain 0.5` |
| m05 | 8 | standing | 1 | 0 | 1 | 0.3254 | 0.528 | 1.89 | 3.07 | -12.09 | 0 | 0 | 0 | 0.5 | mean | all | 71.75 | 0.8775 | 0.7496 | 22.4 | done | `--arms standing --ss-combine mean --ss-gain 0.5` |
| m1 | 7 | standing | 1 | 0 | 1 | 0.6487 | 1.089 | 0.92 | 1.54 | -10.65 | 0 | 0 | 0 | 1 | mean | all | 143.5 | 0.8775 | 0.7496 | 20.4 | done | `--arms standing --ss-combine mean --ss-gain 1` |
| m1 | 8 | standing | 1 | 0 | 1 | 0.6487 | 1.089 | 0.92 | 1.54 | -10.65 | 0 | 0 | 0 | 1 | mean | all | 143.5 | 0.8775 | 0.7496 | 23.2 | done | `--arms standing --ss-combine mean --ss-gain 1` |
| s001 | 7 | standing | 0 | 0 | 0 | 0.0303 | 0.04665 | 0 | 0 | -14.08 | 0 | 0 | 0 | 0.01 | sum | all | 17.22 | 0.8775 | 0.7496 | 25.8 | done | `--arms standing --ss-combine sum --ss-gain 0.01` |
| s001 | 8 | standing | 0 | 0 | 0 | 0.0303 | 0.04665 | 0 | 0 | -14.08 | 0 | 0 | 0 | 0.01 | sum | all | 17.22 | 0.8775 | 0.7496 | 26.5 | done | `--arms standing --ss-combine sum --ss-gain 0.01` |
| m012_lo | 7 | standing | 0 | 0 | 0 | 0.02066 | 0.03064 | 0 | 0 | -14.47 | 0 | 0 | 0 | 0.12 | mean | lo | 7.865 | 0.8775 | 0.7496 | 34.3 | done | `--arms standing --ss-combine mean --ss-gain 0.12 --ss-layers lo` |
| m012_lo | 8 | standing | 0 | 0 | 0 | 0.02066 | 0.03064 | 0 | 0 | -14.47 | 0 | 0 | 0 | 0.12 | mean | lo | 7.865 | 0.8775 | 0.7496 | 28.5 | done | `--arms standing --ss-combine mean --ss-gain 0.12 --ss-layers lo` |
| m012_hi | 7 | standing | 0 | 0 | 0 | 0.006434 | 0.01145 | 0 | 0 | -14.46 | 0 | 0 | 0 | 0.12 | mean | hi | 15.32 | 0.8775 | 0.7496 | 29.8 | done | `--arms standing --ss-combine mean --ss-gain 0.12 --ss-layers hi` |
| m012_hi | 8 | standing | 0 | 0 | 0 | 0.006434 | 0.01145 | 0 | 0 | -14.46 | 0 | 0 | 0 | 0.12 | mean | hi | 15.32 | 0.8775 | 0.7496 | 34.2 | done | `--arms standing --ss-combine mean --ss-gain 0.12 --ss-layers hi` |
