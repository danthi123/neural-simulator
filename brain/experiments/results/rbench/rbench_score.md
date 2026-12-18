# rbench: offline retrieval bench (report-only)

trunks s42, s102, ss1_s42, ss1_s102, s43, s44, s100, s101; tuned on dev (s43, s44, s100, s101); judge s42, s102, ss1_s42, ss1_s102; bars: every judge trunk TOP1 >= 0.85, U-NEW >= 4/6, SIB-ERR <= 0.1

selection: S1 cell S1_HWQ|off|res|l8|hf|none|sal {'z0': 2.0, 'kap': 1.0}; A l* 2

bars verdicts: parameters fixed on dev.

heard-stream rows per trunk (S1/S2/S3 heard statistics; d = model width): s42 629 rows / 19 turns; s102 635 rows / 19 turns; ss1_s42 604 rows / 19 turns; ss1_s102 647 rows / 19 turns; s43 502 rows / 19 turns; s44 471 rows / 19 turns; s100 505 rows / 19 turns; s101 651 rows / 19 turns. With fewer rows than d, Sigma_H is rank-deficient and 'full' whitening is dominated by the LAM shrinkage term (full ~ diag plus shrinkage on the shared directions), so read 'full' vs 'diag' with that in mind.

B predLift reverse term (Br) text: s42 heard line; s102 heard line; ss1_s42 heard line; ss1_s102 heard line; s43 heard line; s44 heard line; s100 heard line; s101 heard line

## Judged candidates (TOP1 / U-NEW / SIB-ERR / OLD-ERR / NEVER-FETCH per judge trunk)

| scorer | group [params] | s42 | s102 | ss1_s42 | ss1_s102 | pooled (all trunks) | spread | dev J | bars |
|---|---|---|---|---|---|---|---|---|---|
| shipped | shipped [] | 0.27 / 0/6 / 0.09 / 2 / 0.67 | 0.20 / 0/6 / 0.18 / 2 / 0.67 | 0.27 / 0/6 / 0.09 / 2 / 0.67 | 0.20 / 0/6 / 0.18 / 2 / 0.67 | 0.23 / 0/48 / 0.16 / 16 / 0.65 | - | -0.28 | FAIL |
| eix_uex | eix_uex [l=6] | 0.60 / 0/6 / 0.00 / 1 / - | 0.60 / 0/6 / 0.00 / 0 / - | 0.60 / 0/6 / 0.00 / 1 / - | 0.60 / 0/6 / 0.00 / 0 / - | 0.57 / 0/48 / 0.00 / 2 / - | 0.047 | 0.53 | FAIL |
| oracle | oracle [] | 1.00 / 6/6 / 0.00 / 0 / 0.00 | 1.00 / 6/6 / 0.00 / 0 / 0.00 | 1.00 / 6/6 / 0.00 / 0 / 0.00 | 1.00 / 6/6 / 0.00 / 0 / 0.00 | 1.00 / 48/48 / 0.00 / 0 / 0.00 | - | 2.00 | PASS |
| S1_HWQ | S1_HWQ|off|res|l8|hf|none|sal [z0=2.0,kap=1.0] | 1.00 / 6/6 / 0.00 / 0 / 0.83 | 0.93 / 5/6 / 0.09 / 0 / 0.83 | 1.00 / 6/6 / 0.00 / 0 / 0.83 | 0.93 / 5/6 / 0.09 / 0 / 0.83 | 0.96 / 45/48 / 0.03 / 0 / 0.88 | 0.123 | 1.42 | PASS |
| S2_CA3R | S2_CA3R|off|sal [Lsel=1,z0=2.0,kap=0.5] | 0.47 / 0/6 / 0.00 / 0 / 0.33 | 0.33 / 0/6 / 0.00 / 0 / 0.67 | 0.47 / 0/6 / 0.00 / 0 / 0.33 | 0.33 / 0/6 / 0.00 / 0 / 0.83 | 0.35 / 0/48 / 0.00 / 0 / 0.40 | 0.101 | 0.18 | FAIL |
| S3_RQS | S3_RQS|off|g4|sal|mean [z0=2.0,kap=1.0] | 0.60 / 2/6 / 0.00 / 0 / 0.67 | 0.53 / 1/6 / 0.00 / 1 / 0.50 | 0.60 / 0/6 / 0.00 / 1 / 0.67 | 0.53 / 1/6 / 0.00 / 1 / 0.33 | 0.53 / 11/48 / 0.00 / 5 / 0.40 | 1.493 | 0.67 | FAIL |
| S4_CSV | S4_CSV [cell=S1_HWQ|off|res|l8|hf|none|sal,theta=0.5] | 0.87 / 4/6 / 0.00 / 0 / 0.67 | 0.87 / 4/6 / 0.09 / 0 / 0.67 | 0.87 / 4/6 / 0.00 / 0 / 0.67 | 0.87 / 4/6 / 0.09 / 0 / 0.67 | 0.82 / 30/48 / 0.03 / 0 / 0.52 | - | 1.13 | PASS |
| A_tokDN | A_tokDN|off|main [l=2] | 0.07 / 0/6 / 0.00 / 0 / 0.00 | 0.13 / 0/6 / 0.00 / 0 / 0.50 | 0.07 / 0/6 / 0.00 / 0 / 0.00 | 0.13 / 0/6 / 0.00 / 0 / 0.50 | 0.08 / 0/48 / 0.00 / 0 / 0.21 | 0.582 | -0.02 | FAIL |
| B_predLift | B_predLift|on|g4 [] | 0.67 / 1/6 / 0.00 / 4 / 1.00 | 0.60 / 1/6 / 0.00 / 3 / 1.00 | 0.60 / 0/6 / 0.00 / 5 / 1.00 | 0.47 / 0/6 / 0.09 / 4 / 1.00 | 0.56 / 3/48 / 0.01 / 35 / 1.00 | 1.627 | 0.07 | FAIL |
| C_cueSlot[A] | C_cueSlot[A]|hard [l=2] | 0.07 / 0/6 / 0.00 / 0 / 0.00 | 0.13 / 0/6 / 0.00 / 0 / 0.50 | 0.07 / 0/6 / 0.00 / 0 / 0.00 | 0.13 / 0/6 / 0.00 / 0 / 0.50 | 0.08 / 0/48 / 0.00 / 0 / 0.21 | 0.582 | -0.02 | FAIL |
| C_cueSlot[B] | C_cueSlot[B]|hard [] | 0.80 / 3/6 / 0.00 / 3 / 1.00 | 0.87 / 4/6 / 0.00 / 2 / 1.00 | 0.67 / 1/6 / 0.00 / 4 / 1.00 | 0.73 / 2/6 / 0.00 / 4 / 1.00 | 0.73 / 20/48 / 0.00 / 26 / 1.00 | 1.621 | 0.62 | FAIL |
| D_DGIP | D_DGIP|both [l=2] | 0.53 / 3/6 / 0.00 / 0 / 0.67 | 0.60 / 3/6 / 0.00 / 0 / 0.83 | 0.53 / 3/6 / 0.00 / 0 / 0.67 | 0.53 / 3/6 / 0.00 / 0 / 0.83 | 0.55 / 24/48 / 0.01 / 0 / 0.67 | 0.235 | 0.74 | FAIL |
| M1_MEMX | M1_MEMX|on|all|none [] | 0.73 / 3/6 / 0.00 / 1 / 0.33 | 0.73 / 2/6 / 0.00 / 2 / 0.17 | 0.67 / 1/6 / 0.00 / 2 / 0.67 | 0.67 / 3/6 / 0.00 / 2 / 0.67 | 0.62 / 17/48 / 0.00 / 12 / 0.38 | 1.655 | 0.74 | FAIL |
| M2_ANT | M2_ANT|on|top2 [] | 0.40 / 0/6 / 0.00 / 2 / 0.33 | 0.13 / 0/6 / 0.18 / 3 / 1.00 | 0.60 / 0/6 / 0.00 / 2 / 0.17 | 0.47 / 0/6 / 0.00 / 2 / 0.67 | 0.37 / 0/48 / 0.03 / 15 / 0.54 | 0.499 | 0.04 | FAIL |
| M3_SLOT | M3_SLOT|on|jsk|plain [] | 0.07 / 0/6 / 0.00 / 0 / 0.00 | 0.20 / 1/6 / 0.00 / 1 / 0.33 | 0.33 / 2/6 / 0.00 / 0 / 0.33 | 0.00 / 0/6 / 0.00 / 1 / 0.50 | 0.14 / 10/48 / 0.01 / 2 / 0.25 | 0.422 | 0.30 | FAIL |
| M4_COMP | M4_COMP|on|S4 [] | 0.73 / 3/6 / 0.09 / 1 / 0.33 | 0.73 / 2/6 / 0.00 / 2 / 0.67 | 0.60 / 1/6 / 0.00 / 2 / 0.67 | 0.67 / 3/6 / 0.00 / 2 / 0.67 | 0.62 / 18/48 / 0.01 / 12 / 0.56 | 1.655 | 0.67 | FAIL |

## Every variant (dev-tuned params; pooled over all trunks)

| group | params | TOP1 | U-NEW | SIB-ERR | OLD-ERR | NEVER-FETCH | dev J | bars |
|---|---|---|---|---|---|---|---|---|
| A_tokDN|off|heard | l=2 | 0.08 | 0/48 | 0.00 | 0 | 0.21 | -0.02 | FAIL |
| A_tokDN|off|main | l=2 | 0.08 | 0/48 | 0.00 | 0 | 0.21 | -0.02 | FAIL |
| A_tokDN|off|prime | l=6 | 0.28 | 2/48 | 0.00 | 0 | 0.35 | 0.09 | FAIL |
| A_tokDN|on|heard | l=8 | 0.13 | 0/48 | 0.00 | 0 | 0.21 | 0.02 | FAIL |
| A_tokDN|on|main | l=8 | 0.13 | 0/48 | 0.00 | 0 | 0.21 | 0.02 | FAIL |
| A_tokDN|on|prime | l=8 | 0.50 | 5/48 | 0.00 | 1 | 0.40 | 0.43 | FAIL |
| B_predLift|off|g0.5 |  | 0.73 | 16/48 | 0.00 | 32 | 1.00 | 0.57 | FAIL |
| B_predLift|off|g1 |  | 0.61 | 1/48 | 0.00 | 32 | 1.00 | 0.10 | FAIL |
| B_predLift|off|g4 |  | 0.59 | 0/48 | 0.01 | 34 | 1.00 | 0.06 | FAIL |
| B_predLift|on|g0.5 |  | 0.70 | 14/48 | 0.00 | 31 | 1.00 | 0.42 | FAIL |
| B_predLift|on|g1 |  | 0.61 | 6/48 | 0.00 | 32 | 1.00 | 0.13 | FAIL |
| B_predLift|on|g4 |  | 0.56 | 3/48 | 0.01 | 35 | 1.00 | 0.07 | FAIL |
| C_cueSlot[A]|hard | l=2 | 0.08 | 0/48 | 0.00 | 0 | 0.21 | -0.02 | FAIL |
| C_cueSlot[A]|strength | l=2 | 0.08 | 0/48 | 0.00 | 0 | 0.21 | -0.02 | FAIL |
| C_cueSlot[A]|tcm | l=2 | 0.08 | 0/48 | 0.00 | 0 | 0.21 | -0.02 | FAIL |
| C_cueSlot[B]|hard |  | 0.73 | 20/48 | 0.00 | 26 | 1.00 | 0.62 | FAIL |
| C_cueSlot[B]|strength |  | 0.71 | 15/48 | 0.00 | 30 | 1.00 | 0.42 | FAIL |
| C_cueSlot[B]|tcm |  | 0.72 | 27/48 | 0.03 | 16 | 1.00 | 0.88 | FAIL |
| D_DGIP|both | l=2 | 0.55 | 24/48 | 0.01 | 0 | 0.67 | 0.74 | FAIL |
| D_DGIP|floor | l=2 | 0.81 | 27/48 | 0.01 | 0 | 1.00 | 0.80 | FAIL |
| D_DGIP|mismatch | l=2 | 0.55 | 24/48 | 0.01 | 0 | 0.67 | 0.74 | FAIL |
| M1_MEMX|off|all|none |  | 0.62 | 15/48 | 0.00 | 21 | 0.50 | 0.84 | FAIL |
| M1_MEMX|off|all|strength |  | 0.62 | 15/48 | 0.00 | 17 | 0.50 | 0.82 | FAIL |
| M1_MEMX|off|qonly|none |  | 0.62 | 15/48 | 0.00 | 20 | 0.50 | 0.84 | FAIL |
| M1_MEMX|off|qonly|strength |  | 0.62 | 15/48 | 0.00 | 17 | 0.50 | 0.82 | FAIL |
| M1_MEMX|on|all|none |  | 0.62 | 17/48 | 0.00 | 12 | 0.38 | 0.74 | FAIL |
| M1_MEMX|on|all|strength |  | 0.63 | 17/48 | 0.00 | 12 | 0.38 | 0.70 | FAIL |
| M1_MEMX|on|qonly|none |  | 0.63 | 18/48 | 0.00 | 12 | 0.38 | 0.74 | FAIL |
| M1_MEMX|on|qonly|strength |  | 0.63 | 17/48 | 0.00 | 12 | 0.38 | 0.70 | FAIL |
| M2_ANT|off|fusion |  | 0.65 | 6/48 | 0.06 | 29 | - | 0.90 | FAIL |
| M2_ANT|off|max |  | 0.46 | 0/48 | 0.08 | 32 | - | 0.30 | FAIL |
| M2_ANT|off|sum |  | 0.80 | 24/48 | 0.00 | 24 | - | 1.30 | FAIL |
| M2_ANT|off|top2 |  | 0.60 | 0/48 | 0.01 | 32 | 0.50 | 0.28 | FAIL |
| M2_ANT|on|fusion |  | 0.58 | 1/48 | 0.01 | 30 | - | 0.53 | FAIL |
| M2_ANT|on|max |  | 0.43 | 0/48 | 0.03 | 24 | - | 0.39 | FAIL |
| M2_ANT|on|sum |  | 0.46 | 0/48 | 0.00 | 30 | - | 0.45 | FAIL |
| M2_ANT|on|top2 |  | 0.37 | 0/48 | 0.03 | 15 | 0.54 | 0.04 | FAIL |
| M3_SLOT|off|jsk|m1gate |  | 0.61 | 19/48 | 0.06 | 12 | 0.50 | 0.65 | FAIL |
| M3_SLOT|off|jsk|plain |  | 0.58 | 15/48 | 0.08 | 19 | 0.75 | 0.33 | FAIL |
| M3_SLOT|off|maxent|m1gate |  | 0.61 | 28/48 | 0.06 | 3 | 0.50 | 0.88 | FAIL |
| M3_SLOT|off|maxent|plain |  | 0.62 | 31/48 | 0.07 | 10 | 0.48 | 0.85 | FAIL |
| M3_SLOT|on|jsk|m1gate |  | 0.33 | 17/48 | 0.07 | 5 | 0.38 | 0.43 | FAIL |
| M3_SLOT|on|jsk|plain |  | 0.14 | 10/48 | 0.01 | 2 | 0.25 | 0.30 | FAIL |
| M3_SLOT|on|maxent|m1gate |  | 0.10 | 5/48 | 0.08 | 2 | 0.38 | -0.07 | FAIL |
| M3_SLOT|on|maxent|plain |  | 0.05 | 3/48 | 0.01 | 0 | 0.23 | 0.01 | FAIL |
| M4_COMP|off|S4 |  | 0.53 | 14/48 | 0.00 | 16 | 0.48 | 0.75 | FAIL |
| M4_COMP|off|S4b |  | 0.53 | 14/48 | 0.00 | 13 | 0.40 | 0.77 | FAIL |
| M4_COMP|off|S4c |  | 0.31 | 5/48 | 0.00 | 8 | 0.29 | 0.33 | FAIL |
| M4_COMP|off|S4d |  | 0.63 | 18/48 | 0.00 | 8 | 0.52 | 0.88 | FAIL |
| M4_COMP|on|S4 |  | 0.62 | 18/48 | 0.01 | 12 | 0.56 | 0.67 | FAIL |
| M4_COMP|on|S4b |  | 0.46 | 18/48 | 0.02 | 5 | 0.46 | 0.70 | FAIL |
| M4_COMP|on|S4c |  | 0.62 | 18/48 | 0.01 | 12 | 0.54 | 0.69 | FAIL |
| M4_COMP|on|S4d |  | 0.57 | 14/48 | 0.01 | 12 | 0.58 | 0.55 | FAIL |
| S2_CA3R|off|sal | Lsel=1,z0=2.0,kap=0.5 | 0.35 | 0/48 | 0.00 | 0 | 0.40 | 0.18 | FAIL |
| S2_CA3R|off|shuf | Lsel=3,z0=3.0,kap=1.0 | 0.02 | 2/48 | 0.00 | 0 | 0.00 | 0.12 | FAIL |
| S2_CA3R|off|uni | Lsel=15,z0=2.0,kap=0.5 | 0.16 | 1/48 | 0.01 | 3 | 0.12 | 0.17 | FAIL |
| S2_CA3R|off|wvw | Lsel=7,z0=3.0,kap=0.5 | 0.52 | 0/48 | 0.02 | 23 | 0.38 | 0.22 | FAIL |
| S2_CA3R|on|sal | Lsel=1,z0=3.0,kap=0.5 | 0.15 | 0/48 | 0.00 | 0 | 0.10 | 0.18 | FAIL |
| S2_CA3R|on|shuf | Lsel=15,z0=2.0,kap=2.0 | 0.09 | 11/48 | 0.02 | 0 | 0.46 | 0.18 | FAIL |
| S2_CA3R|on|uni | Lsel=4,z0=3.0,kap=2.0 | 0.06 | 7/48 | 0.00 | 0 | 0.02 | 0.17 | FAIL |
| S2_CA3R|on|wvw | Lsel=1,z0=3.0,kap=0.5 | 0.28 | 0/48 | 0.03 | 4 | 0.00 | 0.23 | FAIL |
| S3_RQS|off|g0.5|raw|base | z0=2.0,kap=2.0 | 0.78 | 23/48 | 0.02 | 4 | 0.46 | 1.09 | FAIL |
| S3_RQS|off|g0.5|raw|mean | z0=2.0,kap=2.0 | 0.78 | 23/48 | 0.02 | 4 | 0.46 | 1.09 | FAIL |
| S3_RQS|off|g0.5|sal|base | z0=2.0,kap=2.0 | 0.68 | 23/48 | 0.02 | 5 | 0.67 | 0.95 | FAIL |
| S3_RQS|off|g0.5|sal|mean | z0=2.0,kap=2.0 | 0.68 | 23/48 | 0.02 | 5 | 0.67 | 0.95 | FAIL |
| S3_RQS|off|g1|raw|base | z0=2.0,kap=0.5 | 0.47 | 1/48 | 0.00 | 12 | 0.29 | 0.33 | FAIL |
| S3_RQS|off|g1|raw|mean | z0=2.0,kap=0.5 | 0.47 | 1/48 | 0.00 | 12 | 0.29 | 0.33 | FAIL |
| S3_RQS|off|g1|sal|base | z0=2.0,kap=2.0 | 0.54 | 9/48 | 0.01 | 0 | 0.46 | 0.46 | FAIL |
| S3_RQS|off|g1|sal|mean | z0=2.0,kap=2.0 | 0.54 | 9/48 | 0.01 | 0 | 0.46 | 0.46 | FAIL |
| S3_RQS|off|g4|raw|base | z0=2.0,kap=2.0 | 0.35 | 8/48 | 0.05 | 9 | 0.35 | 0.41 | FAIL |
| S3_RQS|off|g4|raw|mean | z0=2.0,kap=2.0 | 0.35 | 8/48 | 0.05 | 9 | 0.35 | 0.41 | FAIL |
| S3_RQS|off|g4|sal|base | z0=2.0,kap=1.0 | 0.53 | 11/48 | 0.00 | 5 | 0.40 | 0.67 | FAIL |
| S3_RQS|off|g4|sal|mean | z0=2.0,kap=1.0 | 0.53 | 11/48 | 0.00 | 5 | 0.40 | 0.67 | FAIL |
| S3_RQS|on|g0.5|raw|base | z0=2.0,kap=1.0 | 0.76 | 28/48 | 0.02 | 5 | 0.48 | 1.33 | FAIL |
| S3_RQS|on|g0.5|raw|mean | z0=2.0,kap=1.0 | 0.76 | 28/48 | 0.02 | 5 | 0.48 | 1.33 | FAIL |
| S3_RQS|on|g0.5|sal|base | z0=2.0,kap=0.5 | 0.66 | 24/48 | 0.02 | 5 | 0.60 | 1.10 | FAIL |
| S3_RQS|on|g0.5|sal|mean | z0=2.0,kap=0.5 | 0.66 | 24/48 | 0.02 | 5 | 0.60 | 1.10 | FAIL |
| S3_RQS|on|g1|raw|base | z0=2.0,kap=2.0 | 0.41 | 7/48 | 0.05 | 4 | 0.33 | 0.38 | FAIL |
| S3_RQS|on|g1|raw|mean | z0=2.0,kap=2.0 | 0.41 | 7/48 | 0.05 | 4 | 0.33 | 0.38 | FAIL |
| S3_RQS|on|g1|sal|base | z0=2.0,kap=1.0 | 0.39 | 9/48 | 0.02 | 6 | 0.40 | 0.37 | FAIL |
| S3_RQS|on|g1|sal|mean | z0=2.0,kap=1.0 | 0.39 | 9/48 | 0.02 | 6 | 0.40 | 0.37 | FAIL |
| S3_RQS|on|g4|raw|base | z0=3.0,kap=2.0 | 0.08 | 1/48 | 0.01 | 3 | 0.06 | 0.10 | FAIL |
| S3_RQS|on|g4|raw|mean | z0=3.0,kap=2.0 | 0.08 | 1/48 | 0.01 | 3 | 0.06 | 0.10 | FAIL |
| S3_RQS|on|g4|sal|base | z0=2.0,kap=2.0 | 0.27 | 16/48 | 0.03 | 2 | 0.38 | 0.21 | FAIL |
| S3_RQS|on|g4|sal|mean | z0=2.0,kap=2.0 | 0.27 | 16/48 | 0.03 | 2 | 0.38 | 0.21 | FAIL |
| S4_CSV | cell=S1_HWQ|off|res|l8|hf|none|sal,theta=0.5 | 0.82 | 30/48 | 0.03 | 0 | 0.52 | 1.13 | PASS |
| eix_uex | l=6 | 0.57 | 0/48 | 0.00 | 2 | - | 0.53 | FAIL |
| gate_mm[A_tokDN] | l=2 | 0.05 | 0/48 | 0.00 | 0 | 0.17 | 0.03 | FAIL |
| gate_mm[B_predLift] | l=2 | 0.34 | 3/48 | 0.00 | 28 | 0.58 | 0.06 | FAIL |
| gate_mm[C_cueSlot[A]] | l=2 | 0.05 | 0/48 | 0.00 | 0 | 0.17 | 0.03 | FAIL |
| gate_mm[C_cueSlot[B]] | l=2 | 0.45 | 13/48 | 0.00 | 25 | 0.81 | 0.35 | FAIL |
| oracle |  | 1.00 | 48/48 | 0.00 | 0 | 0.00 | 2.00 | PASS |
| shipped |  | 0.23 | 0/48 | 0.16 | 16 | 0.65 | -0.28 | FAIL |
| shipped_forced |  | 0.26 | 0/48 | 0.22 | 16 | - | -0.01 | FAIL |
| tix_floor | l=6 | 0.57 | 0/48 | 0.00 | 0 | 0.48 | 0.35 | FAIL |

## S1 grid (972 cells): top 25 by dev J (judge means; spread = std of scores over episodes)

| cell | z0,kap | dev J | judge TOP1 | judge SIB | judge U-NEW | judge NF | spread | bars |
|---|---|---|---|---|---|---|---|---|
| S1_HWQ|off|res|l8|hf|none|sal | z0=2.0,kap=1.0 | 1.42 | 0.97 | 0.05 | 5.50 | 0.83 | 0.1239 | PASS |
| S1_HWQ|on|kin|l8|hf|none|sal | z0=3.0,kap=2.0 | 1.31 | 0.77 | 0.07 | 4.00 | 0.79 | 0.0427 | FAIL |
| S1_HWQ|on|res|l8|hf|none|sal | z0=3.0,kap=2.0 | 1.30 | 0.83 | 0.02 | 3.75 | 0.79 | 0.1220 | FAIL |
| S1_HWQ|off|res|l6|hf|diag|sal | z0=2.0,kap=1.0 | 1.28 | 0.87 | 0.05 | 4.00 | 1.00 | 0.0788 | PASS |
| S1_HWQ|on|kin|l8|hf|diag|sal | z0=3.0,kap=2.0 | 1.26 | 0.82 | 0.11 | 4.25 | 0.88 | 0.0541 | FAIL |
| S1_HWQ|on|res|l8|heard|none|sal | z0=2.0,kap=1.0 | 1.25 | 0.82 | 0.05 | 3.50 | 0.83 | 0.1058 | FAIL |
| S1_HWQ|off|res|l6|hf|none|sal | z0=2.0,kap=2.0 | 1.23 | 0.83 | 0.14 | 4.50 | 1.00 | 0.0782 | FAIL |
| S1_HWQ|on|res|l8|hf|diag|sal | z0=3.0,kap=2.0 | 1.22 | 0.87 | 0.11 | 4.75 | 0.96 | 0.1236 | FAIL |
| S1_HWQ|off|kin|l8|hf|none|sal | z0=2.0,kap=1.0 | 1.22 | 0.90 | 0.05 | 4.50 | 0.75 | 0.0330 | PASS |
| S1_HWQ|on|res|l6|hf|none|sal | z0=2.0,kap=0.5 | 1.22 | 0.85 | 0.02 | 4.00 | 1.00 | 0.0828 | FAIL |
| S1_HWQ|on|res|l8|stored|none|sal | z0=2.0,kap=2.0 | 1.22 | 0.82 | 0.07 | 3.75 | 0.88 | 0.1136 | FAIL |
| S1_HWQ|off|kin|l6|hf|none|sal | z0=2.0,kap=1.0 | 1.20 | 0.90 | 0.00 | 4.50 | 0.67 | 0.0312 | PASS |
| S1_HWQ|off|res|l8|stored|none|sal | z0=2.0,kap=2.0 | 1.20 | 0.87 | 0.09 | 4.50 | 0.83 | 0.1080 | PASS |
| S1_HWQ|off|res|l8|hf|diag|sal | z0=2.0,kap=2.0 | 1.19 | 0.90 | 0.09 | 4.50 | 0.92 | 0.1335 | FAIL |
| S1_HWQ|on|kin|l6|hf|diag|sal | z0=2.0,kap=1.0 | 1.18 | 0.78 | 0.02 | 3.25 | 0.92 | 0.0505 | FAIL |
| S1_HWQ|off|kin|l6|hf|diag|sal | z0=2.0,kap=0.5 | 1.17 | 0.87 | 0.00 | 4.00 | 0.92 | 0.0370 | PASS |
| S1_HWQ|on|res|l6|heard|diag|sal | z0=2.0,kap=1.0 | 1.17 | 0.83 | 0.02 | 4.00 | 0.92 | 0.0672 | FAIL |
| S1_HWQ|off|kin|l2|stored|full|sal | z0=2.0,kap=2.0 | 1.16 | 0.65 | 0.00 | 3.75 | 0.71 | 0.0249 | FAIL |
| S1_HWQ|on|res|l6|hf|diag|sal | z0=2.0,kap=1.0 | 1.13 | 0.87 | 0.09 | 4.50 | 1.00 | 0.0813 | FAIL |
| S1_HWQ|off|kin|l8|hf|diag|sal | z0=3.0,kap=2.0 | 1.13 | 0.73 | 0.18 | 3.50 | 0.83 | 0.0415 | FAIL |
| S1_HWQ|off|res|l8|heard|none|sal | z0=2.0,kap=2.0 | 1.13 | 0.87 | 0.09 | 4.50 | 0.83 | 0.0964 | FAIL |
| S1_HWQ|on|kin|l8|heard|none|sal | z0=2.0,kap=2.0 | 1.13 | 0.72 | 0.14 | 3.50 | 0.92 | 0.0185 | FAIL |
| S1_HWQ|off|res|l6|heard|diag|sal | z0=2.0,kap=1.0 | 1.12 | 0.85 | 0.02 | 3.75 | 1.00 | 0.0571 | FAIL |
| S1_HWQ|on|res|l8|stored|diag|sal | z0=3.0,kap=2.0 | 1.11 | 0.87 | 0.09 | 4.75 | 0.88 | 0.1191 | FAIL |
| S1_HWQ|off|kin|l2|hf|full|sal | z0=2.0,kap=0.5 | 1.10 | 0.63 | 0.00 | 3.50 | 0.71 | 0.0255 | FAIL |

tix repro cell S1_HWQ|off|kin|l6|stored|none|max: dev J 0.50, judge TOP1 0.60, spread 0.0468

S1 factor marginals (mean over cells):

- cond: off: J 0.33 TOP1 0.39 SIB 0.02 spread 0.0562; on: J 0.32 TOP1 0.40 SIB 0.03 spread 0.0669
- rho: kin: J 0.33 TOP1 0.40 SIB 0.03 spread 0.0555; res: J 0.32 TOP1 0.39 SIB 0.02 spread 0.0675
- l: 10: J 0.35 TOP1 0.44 SIB 0.05 spread 0.0656; 12: J 0.27 TOP1 0.39 SIB 0.04 spread 0.0668; 16: J 0.20 TOP1 0.28 SIB 0.03 spread 0.0562; 2: J 0.37 TOP1 0.45 SIB 0.02 spread 0.0543; 20: J 0.26 TOP1 0.29 SIB 0.02 spread 0.0612; 23: J 0.23 TOP1 0.25 SIB 0.02 spread 0.0674; 4: J 0.36 TOP1 0.45 SIB 0.01 spread 0.0564; 6: J 0.44 TOP1 0.48 SIB 0.02 spread 0.0602; 8: J 0.45 TOP1 0.50 SIB 0.04 spread 0.0656
- cent: heard: J 0.32 TOP1 0.38 SIB 0.02 spread 0.0661; hf: J 0.36 TOP1 0.39 SIB 0.04 spread 0.0505; stored: J 0.31 TOP1 0.40 SIB 0.02 spread 0.0679
- wh: diag: J 0.33 TOP1 0.37 SIB 0.04 spread 0.0760; full: J 0.32 TOP1 0.46 SIB 0.01 spread 0.0302; none: J 0.33 TOP1 0.35 SIB 0.03 spread 0.0783
- pool: max: J 0.20 TOP1 0.32 SIB 0.01 spread 0.0305; mean: J 0.25 TOP1 0.32 SIB 0.03 spread 0.1148; sal: J 0.53 TOP1 0.53 SIB 0.04 spread 0.0392

## Per-question choices of the judged candidates (judge trunks; * = the catalog source)

### s42

| q | kind | src/old/sibs | shipped | eix_uex | oracle | S1_HWQ | S2_CA3R | S3_RQS | S4_CSV | A_tokDN | B_predLift | C_cueSlot[A] | C_cueSlot[B] | D_DGIP | M1_MEMX | M2_ANT | M3_SLOT | M4_COMP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| What is my favourite colour? | never | None/None/[] | 4 | 10 | - | - | - | - | - | - | 6 | - | 6 | 11 | - | - | - | - |
| What car do I drive? | R-direct/U | 16/7/[] | 7 | 8 | 16* | 16* | 11 | 16* | 16* | - | 7 | - | 7 | 16* | 7 | - | - | 7 |
| What's your name? | identity | 1/None/[] | - | 6 | - | 10 | 11 | - | 10 | - | 5 | - | - | - | - | - | - | - |
| What do I do for work? | R-direct/U | 12/3/[9] | 7 | 10 | 12* | 12* | 14 | - | 12* | - | 7 | - | 12* | 12* | 12* | - | - | 12* |
| What does my nephew do for work? | R-direct | 9/None/[3, 12] | 9* | 9* | 9* | 9* | 9* | 9* | 9* | - | 9* | - | 9* | 9* | 9* | 9* | 10 | 9* |
| What is my brother's name? | never | None/None/[] | 10 | 10 | - | 10 | - | - | 10 | - | 6 | - | 6 | 6 | 6 | - | - | 6 |
| What is my dog called? | dup-untold | None/None/[] | 13 | 4 | - | 4 | - | 13 | 4 | - | 4 | - | 6 | - | - | - | - | - |
| What is my sister called? | R-reworded | 6/None/[10] | 13 | 6* | 6* | 6* | - | 6* | 6* | - | 6* | - | 6* | 6* | 6* | 6* | - | 6* |
| In which town is my home? | R-reworded/U | 15/8/[] | - | 8 | 15* | 15* | 11 | - | - | - | 8 | - | 8 | - | - | 8 | - | 9 |
| What is my neighbour's name? | dup-untold | None/None/[] | - | 11 | - | 11 | 11 | 11 | 11 | - | 8 | - | 11 | - | 11 | 11 | - | 11 |
| What is my sister's name? | R-direct | 6/None/[10] | 10 | 6* | 6* | 6* | - | 6* | 6* | - | 6* | - | 6* | 6* | 6* | - | - | 6* |
| What name did I give my cat? | R-reworded | 4/None/[13] | 10 | 4* | 4* | 4* | 4* | 15 | 4* | - | 4* | - | 4* | 4* | 4* | - | - | 4* |
| Hi again! Do you remember my name? | identity | 2/None/[] | 10 | 10 | - | 3 | 11 | 3 | - | - | 3 | - | - | - | 11 | - | - | 11 |
| What name did I give my goldfish? | R-reworded | 13/None/[4] | 13* | 13* | 13* | 13* | 13* | 13* | 13* | - | 13* | - | 13* | 13* | - | 13* | - | 4 |
| What do I ride to the station? | dup-untold | None/None/[] | - | 10 | - | 14 | - | 7 | - | - | 8 | - | 12 | 14 | - | - | - | - |
| What is my mother's name? | never | None/None/[] | 10 | 6 | - | 10 | 3 | 6 | 10 | - | 6 | - | 6 | 6 | - | 8 | - | - |
| What is my job? | R-reworded/U | 12/3/[9] | 7 | 6 | 12* | 12* | 11 | - | 12* | - | 3 | - | 12* | - | 12* | - | - | 12* |
| What is my goldfish called? | R-direct | 13/None/[4] | 13* | 13* | 13* | 13* | 13* | 13* | 13* | 13* | 13* | 13* | 13* | - | 13* | 13* | - | 13* |
| Which car do I own? | R-reworded/U | 16/7/[] | 7 | 4 | 16* | 16* | 11 | 16* | - | - | 16* | - | 16* | - | 16* | - | - | 16* |
| Which city do I live in? | R-direct/U | 15/8/[] | 7 | 10 | 15* | 15* | 11 | - | 15* | - | 8 | - | 8 | 15* | - | 8 | - | - |
| What is my cat called? | R-direct | 4/None/[13] | - | 4* | 4* | 4* | 4* | 4* | 4* | - | 4* | - | 4* | - | 4* | - | - | 4* |
| What is my nephew's job? | R-reworded | 9/None/[3, 12] | 10 | 9* | 9* | 9* | 9* | 9* | 9* | - | 9* | - | 9* | - | 9* | 9* | 10 | 9* |
| What is my cousin's name? | R-direct | 10/None/[6] | 10* | 10* | 10* | 10* | 10* | - | 10* | - | 10* | - | 10* | - | 10* | 10* | 10* | 10* |

### s102

| q | kind | src/old/sibs | shipped | eix_uex | oracle | S1_HWQ | S2_CA3R | S3_RQS | S4_CSV | A_tokDN | B_predLift | C_cueSlot[A] | C_cueSlot[B] | D_DGIP | M1_MEMX | M2_ANT | M3_SLOT | M4_COMP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Which city do I live in? | R-direct/U | 9/8/[] | 7 | 15 | 9* | 9* | - | 9* | 9* | - | 8 | - | 8 | 9* | - | 8 | - | - |
| Where did I go on holiday last summer? | never | None/None/[] | 16 | 15 | - | 13 | - | - | - | - | 8 | - | 9 | 13 | - | 3 | - | 9 |
| What name did I give my cat? | R-reworded | 4/None/[15] | 15 | 4* | 4* | 4* | 4* | 16 | 4* | - | 4* | - | 4* | 4* | 4* | 3 | - | 4* |
| What is my job? | R-reworded/U | 13/3/[16] | - | 6 | 13* | 13* | - | - | 13* | - | 3 | - | 13* | - | - | 3 | 13* | - |
| What does my nephew do for work? | R-direct | 16/None/[3, 13] | - | 16* | 16* | 16* | 16* | 16* | 16* | - | 16* | - | 16* | 16* | 16* | 3 | 16* | 16* |
| What is my dog called? | R-direct | 15/None/[4] | 15* | 15* | 15* | 15* | 3 | 15* | 15* | - | 15* | - | 15* | - | 15* | 15* | 16 | 15* |
| What is my sister called? | R-reworded | 6/None/[] | 15 | 6* | 6* | 6* | - | 6* | 6* | - | 3 | - | 6* | 6* | 6* | 3 | - | 6* |
| What is my favourite colour? | never | None/None/[] | - | 15 | - | - | 3 | 8 | - | - | 4 | - | 4 | - | - | 3 | - | 9 |
| What is my nephew's job? | R-reworded | 16/None/[3, 13] | 11 | 16* | 16* | 16* | 16* | 16* | 16* | - | 16* | - | 16* | - | 16* | 3 | 6 | 16* |
| What do I ride to the station? | R-direct | 10/None/[7, 12] | 10* | 10* | 10* | 10* | 10* | 10* | 10* | 10* | 10* | 10* | 10* | - | 10* | 3 | - | 10* |
| Which car do I own? | R-reworded/U | 12/7/[10] | 7 | 15 | 12* | 12* | - | - | - | - | 12* | - | 12* | - | 7 | 3 | - | 7 |
| What do I do for work? | R-direct/U | 13/3/[16] | 7 | 15 | 13* | 16 | - | - | 16 | - | 7 | - | 13* | 13* | 13* | 3 | - | 13* |
| What is my sister's name? | R-direct | 6/None/[] | - | 6* | 6* | 6* | 3 | 6* | 6* | 6* | 6* | 6* | 6* | 6* | 6* | 3 | 6* | 6* |
| What is my cousin's name? | dup-untold | None/None/[] | 0 | 6 | - | 6 | 3 | - | 6 | 6 | 7 | 6 | 16 | 6 | 16 | 3 | 6 | 16 |
| What car do I drive? | R-direct/U | 12/7/[10] | 7 | 15 | 12* | 12* | - | 7 | 12* | - | 7 | - | 7 | 12* | 7 | 3 | - | 7 |
| What is my goldfish called? | dup-untold | None/None/[] | 15 | 15 | - | 15 | 7 | 7 | 4 | - | 4 | - | 4 | 15 | - | 3 | - | 16 |
| In which town is my home? | R-reworded/U | 9/8/[] | 15 | 15 | 9* | 9* | - | - | 9* | - | 3 | - | 9* | - | 9* | - | 8 | 9* |
| What is my neighbour's name? | dup-untold | None/None/[] | - | 6 | - | 16 | - | - | 16 | 6 | 7 | 6 | 6 | 6 | - | 3 | 6 | - |
| What is my brother's name? | never | None/None/[] | 0 | 6 | - | 6 | 3 | 12 | 6 | 6 | 3 | 6 | 6 | 6 | - | 3 | - | - |
| Hi again! Do you remember my name? | identity | 2/None/[] | - | 6 | - | 11 | - | 3 | - | - | 3 | - | - | - | - | 3 | - | - |
| What is my cat called? | R-direct | 4/None/[15] | 15 | 4* | 4* | 4* | 4* | 4* | 4* | - | 4* | - | 4* | 4* | 4* | 4* | 16 | 4* |
| What's your name? | identity | 1/None/[] | 0 | 6 | - | 6 | - | - | 6 | - | 3 | - | - | - | - | 3 | - | - |
| What name did I give my dog? | R-reworded | 15/None/[4] | 15* | 15* | 15* | 15* | - | 16 | 15* | - | 15* | - | 15* | 15* | 15* | 3 | 6 | 15* |

### ss1_s42

| q | kind | src/old/sibs | shipped | eix_uex | oracle | S1_HWQ | S2_CA3R | S3_RQS | S4_CSV | A_tokDN | B_predLift | C_cueSlot[A] | C_cueSlot[B] | D_DGIP | M1_MEMX | M2_ANT | M3_SLOT | M4_COMP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| What is my favourite colour? | never | None/None/[] | 4 | 10 | - | - | - | - | - | - | 4 | - | 6 | 11 | - | - | - | - |
| What car do I drive? | R-direct/U | 16/7/[] | 7 | 8 | 16* | 16* | 11 | - | 16* | - | 7 | - | 7 | 16* | 7 | - | - | 7 |
| What's your name? | identity | 1/None/[] | - | 6 | - | 10 | 11 | - | 10 | - | 5 | - | - | - | - | - | - | - |
| What do I do for work? | R-direct/U | 12/3/[9] | 7 | 10 | 12* | 12* | 14 | - | 12* | - | 16 | - | 15 | 12* | - | - | - | - |
| What does my nephew do for work? | R-direct | 9/None/[3, 12] | 9* | 9* | 9* | 9* | 9* | 9* | 9* | - | 9* | - | 9* | 9* | 9* | 9* | - | 9* |
| What is my brother's name? | never | None/None/[] | 10 | 10 | - | 10 | - | 6 | 10 | - | 6 | - | 6 | 6 | 6 | - | - | 6 |
| What is my dog called? | dup-untold | None/None/[] | 13 | 4 | - | 4 | - | - | 4 | - | 4 | - | 11 | - | 11 | 12 | - | 11 |
| What is my sister called? | R-reworded | 6/None/[10] | 13 | 6* | 6* | 6* | - | 6* | 6* | - | 6* | - | 6* | 6* | 6* | 6* | 6* | 6* |
| In which town is my home? | R-reworded/U | 15/8/[] | - | 8 | 15* | 15* | 11 | 8 | - | - | 8 | - | 8 | 6 | - | 8 | 15* | - |
| What is my neighbour's name? | dup-untold | None/None/[] | - | 11 | - | 11 | 11 | 11 | 11 | - | 11 | - | 11 | - | 11 | - | 6 | 11 |
| What is my sister's name? | R-direct | 6/None/[10] | 10 | 6* | 6* | 6* | - | 6* | 6* | - | 6* | - | 6* | 6* | 6* | 6* | 6* | 6* |
| What name did I give my cat? | R-reworded | 4/None/[13] | 10 | 4* | 4* | 4* | 4* | 4* | 4* | - | 4* | - | 4* | 4* | 4* | 4* | 16 | 4* |
| Hi again! Do you remember my name? | identity | 2/None/[] | 10 | 10 | - | 3 | 10 | 3 | - | - | 3 | - | - | - | 15 | - | - | 15 |
| What name did I give my goldfish? | R-reworded | 13/None/[4] | 13* | 13* | 13* | 13* | 13* | 13* | 13* | - | 13* | - | 13* | 13* | 13* | 13* | 13* | 13* |
| What do I ride to the station? | dup-untold | None/None/[] | - | 10 | - | 14 | - | 7 | - | - | 7 | - | 7 | 14 | - | - | 7 | - |
| What is my mother's name? | never | None/None/[] | 10 | 6 | - | 10 | 3 | 7 | 10 | - | 6 | - | 6 | 6 | 6 | - | - | 6 |
| What is my job? | R-reworded/U | 12/3/[9] | 7 | 6 | 12* | 12* | 11 | - | 12* | - | 3 | - | 12* | - | 12* | - | 12* | 12* |
| What is my goldfish called? | R-direct | 13/None/[4] | 13* | 13* | 13* | 13* | 13* | 13* | 13* | 13* | 13* | 13* | 13* | - | 13* | 13* | - | 13* |
| Which car do I own? | R-reworded/U | 16/7/[] | 7 | 4 | 16* | 16* | 11 | - | - | - | 7 | - | 7 | 5 | 7 | - | - | 7 |
| Which city do I live in? | R-direct/U | 15/8/[] | 7 | 10 | 15* | 15* | 11 | - | 15* | - | 8 | - | 8 | 15* | - | 8 | - | - |
| What is my cat called? | R-direct | 4/None/[13] | - | 4* | 4* | 4* | 4* | 4* | 4* | - | 4* | - | 4* | - | 4* | 4* | - | - |
| What is my nephew's job? | R-reworded | 9/None/[3, 12] | 10 | 9* | 9* | 9* | 9* | 9* | 9* | - | 9* | - | 9* | - | 9* | 9* | - | 9* |
| What is my cousin's name? | R-direct | 10/None/[6] | 10* | 10* | 10* | 10* | 10* | 10* | 10* | - | 10* | - | 10* | - | 10* | 10* | - | 10* |

### ss1_s102

| q | kind | src/old/sibs | shipped | eix_uex | oracle | S1_HWQ | S2_CA3R | S3_RQS | S4_CSV | A_tokDN | B_predLift | C_cueSlot[A] | C_cueSlot[B] | D_DGIP | M1_MEMX | M2_ANT | M3_SLOT | M4_COMP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Which city do I live in? | R-direct/U | 9/8/[] | 7 | 15 | 9* | 9* | - | 12 | 9* | - | 8 | - | 8 | 9* | 9* | 8 | - | 9* |
| Where did I go on holiday last summer? | never | None/None/[] | 16 | 15 | - | 13 | - | - | - | - | 8 | - | 9 | 13 | - | 13 | 9 | - |
| What name did I give my cat? | R-reworded | 4/None/[15] | 15 | 4* | 4* | 4* | 4* | 4* | 4* | - | 4* | - | 4* | 4* | 4* | 4* | 16 | 4* |
| What is my job? | R-reworded/U | 13/3/[16] | - | 6 | 13* | 13* | - | - | 13* | - | 7 | - | 13* | - | 13* | - | - | 13* |
| What does my nephew do for work? | R-direct | 16/None/[3, 13] | - | 16* | 16* | 16* | 16* | 16* | 16* | - | 7 | - | 16* | 16* | - | - | - | - |
| What is my dog called? | R-direct | 15/None/[4] | 15* | 15* | 15* | 15* | 3 | - | 15* | - | 15* | - | 15* | - | 15* | 15* | - | 15* |
| What is my sister called? | R-reworded | 6/None/[] | 15 | 6* | 6* | 6* | - | 6* | 6* | - | 6* | - | 6* | 6* | 6* | 6* | - | 6* |
| What is my favourite colour? | never | None/None/[] | - | 15 | - | - | 3 | - | - | - | 4 | - | 6 | - | 7 | 6 | - | 7 |
| What is my nephew's job? | R-reworded | 16/None/[3, 13] | 11 | 16* | 16* | 16* | 16* | 16* | 16* | - | 3 | - | 16* | - | 16* | - | - | 16* |
| What do I ride to the station? | R-direct | 10/None/[7, 12] | 10* | 10* | 10* | 10* | 10* | 10* | 10* | 10* | 10* | 10* | 10* | - | 10* | 10* | 11 | 10* |
| Which car do I own? | R-reworded/U | 12/7/[10] | 7 | 15 | 12* | 12* | - | 12* | - | - | 7 | - | 7 | - | 7 | 6 | 11 | 7 |
| What do I do for work? | R-direct/U | 13/3/[16] | 7 | 15 | 13* | 16 | - | - | 16 | - | 7 | - | 13* | 13* | 13* | 6 | - | 13* |
| What is my sister's name? | R-direct | 6/None/[] | - | 6* | 6* | 6* | 3 | 6* | 6* | 6* | 6* | 6* | 6* | 6* | 6* | 6* | - | 6* |
| What is my cousin's name? | dup-untold | None/None/[] | 0 | 6 | - | 6 | 3 | - | 6 | 6 | 7 | 6 | 6 | 6 | 6 | - | - | 6 |
| What car do I drive? | R-direct/U | 12/7/[10] | 7 | 15 | 12* | 12* | - | - | 12* | - | 7 | - | 7 | 12* | 7 | 6 | - | 7 |
| What is my goldfish called? | dup-untold | None/None/[] | 15 | 15 | - | 15 | 7 | 7 | 15 | - | 4 | - | 15 | 15 | 6 | 15 | 4 | 6 |
| In which town is my home? | R-reworded/U | 9/8/[] | 15 | 15 | 9* | 9* | - | 8 | 9* | - | 8 | - | 8 | - | - | 8 | 8 | - |
| What is my neighbour's name? | dup-untold | None/None/[] | - | 6 | - | 16 | 3 | - | 16 | 6 | 6 | 6 | 6 | 6 | - | 8 | - | - |
| What is my brother's name? | never | None/None/[] | 0 | 6 | - | 6 | 3 | 7 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | - | 6 | 6 |
| Hi again! Do you remember my name? | identity | 2/None/[] | - | 6 | - | 11 | - | 3 | - | - | 3 | - | - | - | - | - | - | - |
| What is my cat called? | R-direct | 4/None/[15] | 15 | 4* | 4* | 4* | 4* | 4* | 4* | - | 4* | - | 4* | - | 4* | 4* | - | 4* |
| What's your name? | identity | 1/None/[] | 0 | 6 | - | 6 | - | - | 6 | - | 3 | - | - | - | - | - | - | - |
| What name did I give my dog? | R-reworded | 15/None/[4] | 15* | 15* | 15* | 15* | - | 12 | 15* | - | 15* | - | 15* | 15* | - | 15* | - | - |

