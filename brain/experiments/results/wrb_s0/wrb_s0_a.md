# WRB-S0 keyread, Stage A, 2026-12-17

_report-only; cortex 1.5b; device cuda; seeds [42, 43]; data root /home/dant123/Projects/sim/_scratch/wt-mixday/brain_data; commit 9b164972c430aa52b26e81df0123147cd0d554b9_

**Verdict: STOP-A** (s43 fails ['A2', 'A3', 'A4']); l_c* = 4

Rules: rows: VOID if fewer than 8 same-frame sibling Q rows resolve on either seed; instrument: VOID if s43 C0 sibling told/told centred cos at l_c* < 0.8; easy: VOID if C0 passes A1-A3 on s43 at l_c*; A1: median OWN >= 0.4; A2: median CAP <= 0.15; A3: WIN >= 0.75; A4: FALSE <= 0.25; GO-A: A1-A4 hold on s43 and on s42 (else UNSTABLE, a STOP), and on each seed WIN > the label null's 95% percentile (1000 draws), else STOP-A; l_c*: argmax over [4, 8, 12, 16, 20] of median(OWN - CAP) over every (sibling Q row, same-frame sibling Y) pair (the doc's CAP is per Y, as in A2's median CAP), s42, C1, condition R, mean over code seeds; ties -> the lower layer. Report-only: the max-sibling-CAP margin and the mean-sibling-CAP margin per layer (l_c_scores_max_cap / l_c_scores_mean_cap)

Centring mu source: brain/experiments/mix_night_screen.py PROMPTS (substitute for the absent frozen_replies prompt list). Code: k-WTA 4 of 128 units, fan-in 16, mean over code seeds [0, 1, 2, 3, 4]; chance overlap 0.03125.

l_c* scores (s42 C1 median over (row, sibling) pairs of OWN - CAP; the doc's rule read verbatim, CAP per sibling Y): {"4": 0.175, "8": 0.025, "12": 0.025, "16": 0.075, "20": 0.075}

Report-only alternatives, not used for selection: median(OWN - max sibling CAP) {"4": 0.175, "8": 0.0, "12": 0.0, "16": 0.05, "20": 0.05}; median(OWN - mean sibling CAP) {"4": 0.175, "8": 0.025, "12": 0.0125, "16": 0.075, "20": 0.0875}

Label null: {"42": {"observed": 0.5142857142857142, "p95": 0.4714285731315613, "null_mean": 0.3020285714285714, "pass": true, "n": 1000, "seed": 20261259, "labels": ["admin", "d05", "u_job", "pixel", "d06", "marguerite", "d01"]}, "43": {"observed": 0.375, "p95": 0.44999998807907104, "null_mean": 0.341375, "pass": false, "n": 1000, "seed": 20261260, "labels": ["pixel", "d02", "marguerite", "d01"]}}

| seed | layer | signal | mu | rows | OWN med | CAP med | WIN | FALSE | OWN-CAP (pairs) | OWN-max CAP | sib cos | upd cos | unrel cos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 4 | C1 | birth | 14 | 0.675 | 0.525 | 0.5143 | 0.5 | 0.175 | 0.175 | 0.8481 | 0.8835 | 0.3526 |
| 42 | 4 | C1 | pool | 14 | 0.525 | 0.275 | 0.5857 | 0.4667 | 0.175 | 0.175 | 0.7894 | 0.8383 | 0.1031 |
| 42 | 4 | C0 | birth | 14 | 0.7 | 0.65 | 0.3286 | 0.4333 | 0.05 | 0.05 | 0.9546 | 0.9422 | 0.223 |
| 42 | 4 | C0 | pool | 14 | 0.725 | 0.65 | 0.3 | 0.3333 | 0.05 | 0.025 | 0.9476 | 0.9338 | 0.09993 |
| 42 | 4 | C2 | birth | 14 | 0.7 | 0.55 | 0.4286 | 0.4667 | 0.125 | 0.075 | None | None | None |
| 42 | 4 | C3 | birth | 12 | 0.725 | 0.1 | 0.8667 | 0.04 | 0.55 | 0.5 | None | None | None |
| 42 | 8 | C1 | birth | 14 | 0.525 | 0.475 | 0.2857 | 0.7667 | 0.025 | 0 | 0.8414 | 0.7556 | 0.4054 |
| 42 | 8 | C1 | pool | 14 | 0.425 | 0.275 | 0.3571 | 0.6333 | 0.05 | 0.025 | 0.7821 | 0.6448 | 0.1655 |
| 42 | 8 | C0 | birth | 14 | 0.45 | 0.425 | 0.3429 | 0.6 | 0.025 | 0 | 0.9125 | 0.8044 | 0.3146 |
| 42 | 8 | C0 | pool | 14 | 0.475 | 0.45 | 0.3143 | 0.5667 | 0.1 | 0.075 | 0.8916 | 0.7595 | 0.1236 |
| 42 | 8 | C2 | birth | 14 | 0.475 | 0.45 | 0.3143 | 0.6333 | 0 | 0 | None | None | None |
| 42 | 8 | C3 | birth | 12 | 0.575 | 0.275 | 0.6167 | 0.48 | 0.275 | 0.225 | None | None | None |
| 42 | 12 | C1 | birth | 14 | 0.425 | 0.375 | 0.2714 | 0.7333 | 0.025 | 0 | 0.8543 | 0.5509 | 0.3572 |
| 42 | 12 | C1 | pool | 14 | 0.35 | 0.3 | 0.1571 | 0.8 | 0 | 0 | 0.7699 | 0.3007 | -0.009428 |
| 42 | 12 | C0 | birth | 14 | 0.475 | 0.45 | 0.3286 | 0.6 | 0 | 0 | 0.9224 | 0.6748 | 0.3581 |
| 42 | 12 | C0 | pool | 14 | 0.425 | 0.4 | 0.2286 | 0.7 | 0.05 | 0.025 | 0.8994 | 0.5718 | 0.1511 |
| 42 | 12 | C2 | birth | 14 | 0.25 | 0.2 | 0.2857 | 0.9667 | 0.025 | 0 | None | None | None |
| 42 | 12 | C3 | birth | 12 | 0.625 | 0.25 | 0.55 | 0.4 | 0.25 | 0.175 | None | None | None |
| 42 | 16 | C1 | birth | 14 | 0.475 | 0.375 | 0.3714 | 0.7333 | 0.075 | 0.05 | 0.9004 | 0.6537 | 0.3513 |
| 42 | 16 | C1 | pool | 14 | 0.5 | 0.425 | 0.3286 | 0.4 | 0.1 | 0.075 | 0.8566 | 0.506 | 0.071 |
| 42 | 16 | C0 | birth | 14 | 0.45 | 0.5 | 0.2286 | 0.6333 | 0 | 0 | 0.9227 | 0.6708 | 0.3463 |
| 42 | 16 | C0 | pool | 14 | 0.5 | 0.45 | 0.3143 | 0.5 | 0.05 | 0.05 | 0.9025 | 0.5638 | 0.1526 |
| 42 | 16 | C2 | birth | 14 | 0.375 | 0.3 | 0.2714 | 0.6333 | 0 | -0.025 | None | None | None |
| 42 | 16 | C3 | birth | 12 | 0.45 | 0.225 | 0.5167 | 0.6 | 0.175 | 0.1 | None | None | None |
| 42 | 20 | C1 | birth | 14 | 0.65 | 0.5 | 0.4143 | 0.7667 | 0.075 | 0.05 | 0.8966 | 0.7152 | 0.3256 |
| 42 | 20 | C1 | pool | 14 | 0.6 | 0.425 | 0.4 | 0.6 | 0.075 | 0.025 | 0.8572 | 0.6538 | 0.1345 |
| 42 | 20 | C0 | birth | 14 | 0.55 | 0.475 | 0.4143 | 0.7667 | 0.1 | 0.075 | 0.8983 | 0.7007 | 0.3124 |
| 42 | 20 | C0 | pool | 14 | 0.55 | 0.5 | 0.3429 | 0.5667 | 0.05 | 0.05 | 0.8695 | 0.627 | 0.1214 |
| 42 | 20 | C2 | birth | 14 | 0.625 | 0.5 | 0.3286 | 0.8667 | 0.1 | 0.075 | None | None | None |
| 42 | 20 | C3 | birth | 12 | 0.375 | 0.25 | 0.4833 | 0.72 | 0.15 | 0.1 | None | None | None |
| 43 | 4 | C1 | birth | 8 | 0.575 | 0.525 | 0.375 | 0.7667 | 0.025 | 0.025 | 0.9696 | 0.8962 | 0.3275 |
| 43 | 4 | C1 | pool | 8 | 0.575 | 0.55 | 0.225 | 0.4 | 0.025 | 0.025 | 0.9591 | 0.8496 | 0.0546 |
| 43 | 4 | C0 | birth | 8 | 0.725 | 0.7 | 0.225 | 0.6667 | 0 | 0 | 0.988 | 0.9443 | 0.2181 |
| 43 | 4 | C0 | pool | 8 | 0.725 | 0.675 | 0.125 | 0.5 | 0 | 0 | 0.9861 | 0.9357 | 0.0939 |
| 43 | 4 | C2 | birth | 8 | 0.775 | 0.55 | 0.575 | 0.4333 | 0.175 | 0.175 | None | None | None |
| 43 | 4 | C3 | birth | 8 | 0.675 | 0.375 | 0.7 | 0 | 0.325 | 0.325 | None | None | None |
| 43 | 8 | C1 | birth | 8 | 0.425 | 0.375 | 0.2 | 0.9333 | 0.025 | 0.025 | 0.944 | 0.7866 | 0.3474 |
| 43 | 8 | C1 | pool | 8 | 0.3 | 0.325 | 0.175 | 0.8667 | 0 | 0 | 0.9265 | 0.7056 | 0.09914 |
| 43 | 8 | C0 | birth | 8 | 0.5 | 0.475 | 0.125 | 0.6667 | 0 | 0 | 0.9663 | 0.8279 | 0.285 |
| 43 | 8 | C0 | pool | 8 | 0.425 | 0.375 | 0.15 | 0.8 | 0.025 | 0.025 | 0.9587 | 0.8053 | 0.1129 |
| 43 | 8 | C2 | birth | 8 | 0.35 | 0.35 | 0.1 | 0.9667 | 0 | 0 | None | None | None |
| 43 | 8 | C3 | birth | 8 | 0.675 | 0.4 | 0.575 | 0.3333 | 0.175 | 0.175 | None | None | None |
| 43 | 12 | C1 | birth | 8 | 0.5 | 0.45 | 0.25 | 0.5333 | 0.025 | 0.025 | 0.9537 | 0.6306 | 0.3247 |
| 43 | 12 | C1 | pool | 8 | 0.5 | 0.45 | 0.2 | 0.3333 | 0 | 0 | 0.9347 | 0.449 | 0.01463 |
| 43 | 12 | C0 | birth | 8 | 0.5 | 0.5 | 0.175 | 0.7667 | 0 | 0 | 0.975 | 0.7722 | 0.3026 |
| 43 | 12 | C0 | pool | 8 | 0.3 | 0.3 | 0.125 | 0.8667 | 0 | 0 | 0.9683 | 0.7247 | 0.1145 |
| 43 | 12 | C2 | birth | 8 | 0.375 | 0.3 | 0.5 | 0.8 | 0.125 | 0.125 | None | None | None |
| 43 | 12 | C3 | birth | 8 | 0.575 | 0.475 | 0.425 | 0.4 | 0.075 | 0.075 | None | None | None |
| 43 | 16 | C1 | birth | 8 | 0.5 | 0.425 | 0.425 | 0.5667 | 0.1 | 0.1 | 0.9309 | 0.8102 | 0.3231 |
| 43 | 16 | C1 | pool | 8 | 0.4 | 0.35 | 0.275 | 0.7667 | 0 | 0 | 0.9086 | 0.724 | 0.03014 |
| 43 | 16 | C0 | birth | 8 | 0.575 | 0.525 | 0.325 | 0.7 | 0.05 | 0.05 | 0.955 | 0.8043 | 0.2867 |
| 43 | 16 | C0 | pool | 8 | 0.575 | 0.475 | 0.375 | 0.5333 | 0.125 | 0.125 | 0.9446 | 0.7563 | 0.1082 |
| 43 | 16 | C2 | birth | 8 | 0.425 | 0.35 | 0.375 | 0.7333 | 0.075 | 0.075 | None | None | None |
| 43 | 16 | C3 | birth | 8 | 0.5 | 0.45 | 0.35 | 0.6 | 0.1 | 0.1 | None | None | None |
| 43 | 20 | C1 | birth | 8 | 0.725 | 0.675 | 0.4 | 0.6 | 0.075 | 0.075 | 0.8689 | 0.8173 | 0.2907 |
| 43 | 20 | C1 | pool | 8 | 0.75 | 0.675 | 0.35 | 0.3667 | 0.05 | 0.05 | 0.8438 | 0.775 | 0.1133 |
| 43 | 20 | C0 | birth | 8 | 0.75 | 0.6 | 0.475 | 0.2 | 0.1 | 0.1 | 0.9305 | 0.8174 | 0.2742 |
| 43 | 20 | C0 | pool | 8 | 0.675 | 0.5 | 0.575 | 0.2333 | 0.175 | 0.175 | 0.9158 | 0.7756 | 0.1164 |
| 43 | 20 | C2 | birth | 8 | 0.8 | 0.7 | 0.275 | 0.5333 | 0.025 | 0.025 | None | None | None |
| 43 | 20 | C3 | birth | 8 | 0.5 | 0.325 | 0.575 | 0.5667 | 0.15 | 0.15 | None | None | None |

## Engaged

```
{"seeds": {"42": {"R": {"q_rows_requested": 14, "d_rows_requested": 6, "told_rows_requested": 11, "told_rows_resolved": 11, "value_row_failures": [], "sibling_q_rows_resolved": 14, "entity_failures_told": ["u_city:old"], "entity_failures_q": ["admin:reworded", "u_job:reworded", "d03:reworded"], "entity_words": {"admin": "work", "d05": "nephew", "u_job": "work", "pixel": "cat", "d06": "goldfish", "marguerite": "sister", "d01": "cousin", "d02": "dog", "d04": "neighbour", "d03": "ride"}, "replay_texts": 17, "calib_texts": 24}, "active_ok": true, "sibling_pairs": [["admin", "d05"], ["d05", "u_job"], ["d06", "pixel"], ["d01", "marguerite"]], "excluded_sibling_pairs": []}, "43": {"R": {"q_rows_requested": 8, "d_rows_requested": 6, "told_rows_requested": 11, "told_rows_resolved": 11, "value_row_failures": [], "sibling_q_rows_resolved": 8, "entity_failures_told": ["u_city:old"], "entity_failures_q": [], "entity_words": {"pixel": "cat", "d02": "dog", "marguerite": "sister", "d01": "cousin", "d06": "goldfish", "d04": "neighbour", "d05": "nephew"}, "replay_texts": 17, "calib_texts": 24}, "active_ok": true, "sibling_pairs": [["d02", "pixel"], ["d01", "marguerite"]], "excluded_sibling_pairs": [["volvo", "d03"], ["u_car", "d03"]]}}, "code_seeds": [0, 1, 2, 3, 4], "mu_source": "brain/experiments/mix_night_screen.py PROMPTS (substitute for the absent frozen_replies prompt list)", "mu_hash": {"42": "7aed0d661277e79190160e8baf8698c3e01edb90144b4013d3a7858e24bb84c7", "43": "61d418108d24de6007aa5fcbbf7713f3ad5f67c4fead9d4a13e26253fe782a5a"}, "base_hash": {"42": "8b4c696e01d3dc6b0b5be3cd011e528e44a24888c192ac18e48cdbdebfc3bd6f", "43": "fad11f3d59577729196c16cd353f2bb83d8d911df693723c81d8689bd4a171bc"}, "code": {"units": 128, "fan_in": 16, "k": 4}, "mu_hash_by_layer": {"42": {"4": "722304f0b528c930f38d970fced2f0283f5c86b43672351fe007dc11106f43b2", "8": "6bee8279a9c17a7af281ef30f35d9035bf3b8c48a9436d6ad34f37722abc6aa1", "12": "8be53d5029b2290a499fadcb897bc3668140a5f605ff3e4c5d02c00c553a303e", "16": "3c6047a1d753d59a90cb7c88863b6f9a07898e83cd4c41b2086a35b6e0d803a2", "20": "342370fa37c9eacfc42c72b4831bf506f53753e97d3188829ca068cd6030f07c"}, "43": {"4": "4bebdffae88c09e4e77d05a2c81733f4fd1fc976529b1023bcc98c7c333eeed7", "8": "1332cf6412f9133374b806a0a2646ad3c3733048f1c4f6a63a71da18ecac1ac1", "12": "45f42202215c88f5fd43e57162e435b67847f087b5485f52e91de7e50004e324", "16": "d8d7e1e37f68c5b0f753e3fec5a7a2eaec81897bda7185dd7cfd0985802d97fc", "20": "4f5c770eff446a20c9dd1c6af0f6e1506307c987d600c44aa92cc0d1dd0df579"}}, "mu_equal_across_seeds": false, "c0_reproduction": {"seed": 43, "layer": 4, "sibling_told_cos_birth_mu": 0.9879860877990723, "sibling_told_cos_pool_mu": 0.9860857129096985}, "harness_commit": "9b164972c430aa52b26e81df0123147cd0d554b9"}
```
