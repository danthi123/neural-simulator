# ELW Step 0 (entity-locus write), 2026-12-17

_report-only; cortex 1.5b; device cuda; seeds [42, 43]; steps 30; data root /home/dant123/Projects/sim/_scratch/wt-mixday/brain_data; commit 939c054e4335f4e952ca57b55feafed611c6307e_

**Verdict: KILL** (E1 fails: the entity-locus write still transfers to siblings)

Per seed: s42 KILL, s43 KILL

## Rules (fixed before data)

- E1: ENT TRANSFER-SIB <= 0.4 x U's (KILL if not)
- E2: ENT OWN-Q >= 0.5 x U's (STOP-TRANSFER if E1 holds and E2 fails)
- E3: ENT OWN-T >= 0.5 x U's (STOP-OWN-T if E1, E2 hold and E3 fails)
- E4: ENT-RAND OWN-Q <= 0.5 x ENT's OR ENT-RAND TRANSFER-SIB >= 0.75 x U's (STOP-SPARSE if not)
- seeds: E1-E3 on each seed, else UNSTABLE (a STOP)
- ratios: arm / U on the pooled means (mean of the seed means) and per seed; sibling transfer = TRANSFER-SIB (TRANSFER = sib + identity reported, not judged)
- UNDEFINED: U's pooled TRANSFER-SIB, OWN-Q or OWN-T <= 0
- VOID: U, ENT or ENT-RAND failed engagement
- VAL: diagnostic only

Checks (pooled): {"E1": false, "E2": false, "E3": true, "E4": false, "E4a": false, "E4b": false, "seeds": false}; ENT-RAND OWN-Q / ENT 0.5617, ENT-RAND TRANSFER-SIB / U 0.4003; reversal False

VAL diagnostic (report only): {"transfer_sib_vs_U": 1.00099273220291, "own_q_vs_U": 1.0080997250588584, "reproduces_U_transfer (>= 0.75, report only)": true}

## Absolute gains (nats, dlog p after - before) and ratios vs U

| seed | arm | OWN-T | OWN-Q | TRANSFER-SIB | TRANSFER-ID | TRANSFER | OWN-T/U | OWN-Q/U | SIB/U | cos(dW, dW_U) | norm/U |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | U | 16.94 | 16.51 | 23.58 | 14.53 | 18.01 | 1 | 1 | 1 | 1 | 1 |
| 42 | ONES | 16.94 | 16.51 | 23.58 | 14.53 | 18.01 | 1 | 1 | 1 | 1 | 1 |
| 42 | ENT | 10.62 | 9.811 | 15.32 | 2.656 | 7.526 | 0.6271 | 0.5944 | 0.6497 | 0.5435 | 0.9551 |
| 42 | VAL | 16.85 | 16.62 | 23.68 | 15.07 | 18.38 | 0.9945 | 1.007 | 1.004 | 0.5949 | 0.9412 |
| 42 | RAND-1 | 6.42 | 6.633 | 10.8 | 2.148 | 5.477 | 0.379 | 0.4018 | 0.4582 | 0.5611 | 0.9251 |
| 42 | RAND-2 | 7.23 | 5.014 | 10.44 | 4.031 | 6.494 | 0.4269 | 0.3037 | 0.4426 | 0.5171 | 0.9578 |
| 42 | RAND-3 | 7.508 | 7.549 | 11.65 | 2.283 | 5.887 | 0.4433 | 0.4573 | 0.4943 | 0.5462 | 0.925 |
| 42 | ENT-RAND | 7.053 | 6.398 | 10.96 | 2.821 | 5.953 | 0.4164 | 0.3876 | 0.465 | None | None |
| 43 | U | 14.3 | 15.49 | 14.54 | 10.79 | 12.23 | 1 | 1 | 1 | 1 | 1 |
| 43 | ONES | 14.3 | 15.49 | 14.54 | 10.79 | 12.23 | 1 | 1 | 1 | 1 | 1 |
| 43 | ENT | 7.41 | 6.142 | 7.584 | 3.111 | 4.831 | 0.5181 | 0.3965 | 0.5217 | 0.4936 | 0.917 |
| 43 | VAL | 15.24 | 15.64 | 14.47 | 2.889 | 7.345 | 1.065 | 1.009 | 0.9956 | 0.6105 | 0.925 |
| 43 | RAND-1 | 5.586 | 4.276 | 5.83 | 3.036 | 4.111 | 0.3906 | 0.276 | 0.401 | 0.4824 | 0.9153 |
| 43 | RAND-2 | 2.967 | 2.468 | 4.28 | 3.316 | 3.687 | 0.2074 | 0.1593 | 0.2944 | 0.502 | 0.946 |
| 43 | RAND-3 | 3.01 | 0.9445 | 2.772 | 0.2003 | 1.189 | 0.2105 | 0.06098 | 0.1907 | 0.5257 | 0.9174 |
| 43 | ENT-RAND | 3.854 | 2.563 | 4.294 | 2.184 | 2.996 | 0.2695 | 0.1654 | 0.2954 | None | None |
| pooled | U | 15.62 | 16 | 19.06 | 12.66 | 15.12 | 1 | 1 | 1 | None | None |
| pooled | ENT | 9.016 | 7.977 | 11.45 | 2.884 | 6.179 | 0.5772 | 0.4986 | 0.6009 | None | None |
| pooled | ENT-RAND | 5.453 | 4.481 | 7.629 | 2.502 | 4.474 | 0.3491 | 0.2801 | 0.4003 | None | None |
| pooled | VAL | 16.04 | 16.13 | 19.08 | 8.98 | 12.86 | 1.027 | 1.008 | 1.001 | None | None |

VOID arms (engagement): {}

## Engagement

s42: bit-exact {"U_vs_PLAIN_max_abs": 0.0, "U_equals_PLAIN": true, "U_first_last_loss_equal_PLAIN": true, "PLAIN_steps_run": 30, "ONES_vs_U_max_abs": 0.0, "ONES_equals_U": true}; told episodes 10 of 17 unique (17 replay texts); layers [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]

| arm | mode | steps | draws | masked fwds | kept rows k/v | masked rows k/v | expected kept/masked | draws = U |
|---|---|---|---|---|---|---|---|---|
| U | off | 30 | 30 | 0 | 0/0 | None/None | None/None | True |
| ONES | mask | 30 | 30 | 30 | 9816/9816 | 0/0 | 9816/0 | True |
| ENT | mask | 30 | 30 | 30 | 3312/3312 | 6504/6504 | 3312/6504 | True |
| VAL | mask | 30 | 30 | 30 | 3312/3312 | 6504/6504 | 3312/6504 | True |
| RAND-1 | mask | 30 | 30 | 30 | 3312/3312 | 6504/6504 | 3312/6504 | True |
| RAND-2 | mask | 30 | 30 | 30 | 3312/3312 | 6504/6504 | 3312/6504 | True |
| RAND-3 | mask | 30 | 30 | 30 | 3312/3312 | 6504/6504 | 3312/6504 | True |

| ep | T | told | located (entity word) | ENT rows (tokens) | VAL rows (tokens) | RAND rows | kept per arm |
|---|---|---|---|---|---|---|---|
| 3 | 19 | True | admin (work) | [8] [' work'] | [10] [' a'] | [[5], [15], [3]] | {"ONES": 19, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |
| 4 | 9 | True | pixel (cat) | [3] [' cat'] | [5] [' called'] | [[0], [4], [4]] | {"ONES": 9, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |
| 6 | 12 | True | marguerite (sister) | [3] [' sister'] | [6] [' is'] | [[10], [2], [10]] | {"ONES": 12, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |
| 7 | 10 | True | volvo (drive) | [3] [' drive'] | [4] [' a'] | [[2], [1], [7]] | {"ONES": 10, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |
| 8 | 9 | False |  unlocated ['u_city:old'] | [] [] | [] [] | [[], [], []] | {"ONES": 9, "ENT": 9, "VAL": 9, "RAND-1": 9, "RAND-2": 9, "RAND-3": 9} |
| 9 | 11 | True | d05 (nephew) | [3] [' nephew'] | [6] [' a'] | [[7], [0], [7]] | {"ONES": 11, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |
| 10 | 11 | True | d01 (cousin) | [3] [' cousin'] | [6] [' is'] | [[7], [2], [8]] | {"ONES": 11, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |
| 12 | 21 | True | u_job (work) | [14] [' work'] | [16] [' a'] | [[13], [19], [3]] | {"ONES": 21, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |
| 13 | 11 | True | d06 (goldfish) | [4] ['fish'] | [6] [' called'] | [[8], [2], [7]] | {"ONES": 11, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |
| 15 | 18 | True | u_city (live) | [11] [' live'] | [12] [' in'] | [[10], [7], [8]] | {"ONES": 18, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |
| 16 | 19 | True | u_car (drive) | [12] [' drive'] | [13] [' a'] | [[11], [16], [10]] | {"ONES": 19, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |

s43: bit-exact {"U_vs_PLAIN_max_abs": 0.0, "U_equals_PLAIN": true, "U_first_last_loss_equal_PLAIN": true, "PLAIN_steps_run": 30, "ONES_vs_U_max_abs": 0.0, "ONES_equals_U": true}; told episodes 10 of 17 unique (17 replay texts); layers [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]

| arm | mode | steps | draws | masked fwds | kept rows k/v | masked rows k/v | expected kept/masked | draws = U |
|---|---|---|---|---|---|---|---|---|
| U | off | 30 | 30 | 0 | 0/0 | None/None | None/None | True |
| ONES | mask | 30 | 30 | 30 | 10656/10656 | 0/0 | 10656/0 | True |
| ENT | mask | 30 | 30 | 30 | 2232/2232 | 8424/8424 | 2232/8424 | True |
| VAL | mask | 30 | 30 | 30 | 2232/2232 | 8424/8424 | 2232/8424 | True |
| RAND-1 | mask | 30 | 30 | 30 | 2232/2232 | 8424/8424 | 2232/8424 | True |
| RAND-2 | mask | 30 | 30 | 30 | 2232/2232 | 8424/8424 | 2232/8424 | True |
| RAND-3 | mask | 30 | 30 | 30 | 2232/2232 | 8424/8424 | 2232/8424 | True |

| ep | T | told | located (entity word) | ENT rows (tokens) | VAL rows (tokens) | RAND rows | kept per arm |
|---|---|---|---|---|---|---|---|
| 3 | 19 | True | admin (work) | [8] [' work'] | [10] [' a'] | [[14], [0], [9]] | {"ONES": 19, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |
| 4 | 9 | True | pixel (cat) | [3] [' cat'] | [5] [' called'] | [[2], [4], [0]] | {"ONES": 9, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |
| 6 | 12 | True | marguerite (sister) | [3] [' sister'] | [6] [' is'] | [[0], [5], [0]] | {"ONES": 12, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |
| 7 | 10 | True | volvo (drive) | [3] [' drive'] | [4] [' a'] | [[8], [5], [0]] | {"ONES": 10, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |
| 8 | 9 | False |  unlocated ['u_city:old'] | [] [] | [] [] | [[], [], []] | {"ONES": 9, "ENT": 9, "VAL": 9, "RAND-1": 9, "RAND-2": 9, "RAND-3": 9} |
| 9 | 21 | True | u_job (work) | [14] [' work'] | [16] [' a'] | [[1], [4], [7]] | {"ONES": 21, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |
| 10 | 19 | True | u_car (drive) | [12] [' drive'] | [13] [' a'] | [[11], [10], [2]] | {"ONES": 19, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |
| 12 | 13 | True | d03 (ride) | [3] [' ride'] | [5] [' blue'] | [[4], [8], [6]] | {"ONES": 13, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |
| 13 | 11 | True | d01 (cousin) | [3] [' cousin'] | [6] [' is'] | [[9], [7], [7]] | {"ONES": 11, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |
| 15 | 10 | True | d02 (dog) | [3] [' dog'] | [5] [' called'] | [[4], [7], [1]] | {"ONES": 10, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |
| 16 | 18 | True | u_city (live) | [11] [' live'] | [12] [' in'] | [[15], [13], [9]] | {"ONES": 18, "ENT": 1, "VAL": 1, "RAND-1": 1, "RAND-2": 1, "RAND-3": 1} |

