# Life bars (6 seeds: [42, 43, 44, 100, 101, 102])

_Permutation tests: 10000 perms, numpy default_rng(20261121), one-sided. Verdict label is `DEV (n seeds)` when n<6; `core` is the threshold result (5/6 applied as ceil(5n/6)) shown for logic checking only._

## Verdicts

| id | bar | verdict | core | pooled | p |
|---|---|---|---|---|---|
| P0 | Forgetting precondition P0-v2 (age ladder, hippocampus-off, LOW items) | FAIL | FAIL | {seeds_passing: 0, defined_seeds: 6, need: 5, sensitivity_age_offset0_passing: n/a (ladder), perm_stat: 0.101, mean_matched_night_drop: -0.028} | 0.088 |
| FM-v2 | False memory FM-v2 (never-told ladder questions, any told key, STOCK out) | FAIL | FAIL | {seeds_passing: 0, defined: 6, need: 5, mean_fm_v2: {hippocampus-off: 0.226, intact: 0.139, both-off: 0.000}, mean_v1_style: {hippocampus-off: 0.228, intact: 0.139, both-off: 0.000}} | - |
| SAV-G | G_null_sub, branch night 1 (all 8 A vs 8 B, hippocampus-off minus both-off) | UNDEFINED | UNDEFINED | {mean_G_null_sub: 0.046, perm_stat: 0.046, seeds_positive: 3, need: 5} | 0.442 |
| SAV-dR | dR_null_sub at branch night 1 (recall A minus B, minus both-off dR), of 8 | UNDEFINED | UNDEFINED | {mean_dR_null_sub: 0.667, seeds_ge_1.5: 3} | - |
| CUE-R | R_cue at +1 (intact) and +3 (hippocampus-off), E+F pooled | PASS | PASS | {intact +1: {R_cue: 0.129, n_items: 62, seeds_positive: 5}, hippocampus-off +3: {R_cue: 0.108, n_items: 65, seeds_positive: 5}} | {intact +1: 0.000, hippocampus-off +3: 0.000} |
| CUE-D | direct (C0) minus uncued (C4), pooled, age <= 3 nights, headline arms | FAIL | FAIL | {diff: 0.370, n_items: 127, C0: 0.370, C4: 0.000} | - |
| CUE-H | H has 0 wrong answers on every probe, every seed | FAIL | FAIL | {seeds_clean: 0, intact_not_right: 255, total_wrong_fetch: 922, total_H_rows: 1908} | - |
| CUE-HL | HIGH-use >= LOW-use recall at matched age (hippocampus-off) | PASS | PASS | {seeds_ok: 5, defined: 6, intact_arm: {seeds_ok: 3, defined: 6}} | - |
| TRF-T4 | T_life > 0 at k=4 (intact copy) | PASS | PASS | {mean_T: 0.705, perm_stat: 0.705, seeds_positive: 6, need: 5, mean_dT: 1.100} | 0.000 |
| TRF-K | T increases with k (k=4 above k=1, pooled, intact) | PASS | PASS | {mean_T_k1: 0.368, mean_T_k2: 0.421, mean_T_k4: 0.705} | - |
| TRF-B0 | both-off T about 0 at k=4 | PASS | PASS | {mean_T: -0.396, se: 0.500} | - |
| TRF-N0 | L-nosleep T about 0 at k=4 | UNDEFINED | UNDEFINED | - | - |
| TRF-C | consolidated-off reduces T at k=4 | PASS | PASS | {mean_reduction: 1.142, seeds_reduced: 6, defined: 6, mean_T_consolidated_off: -0.391} | - |
| LG-KL | night-15 KL <= 2x night-1 KL (per seed) | FAIL | FAIL | {seeds_ok: 0, defined: 6} | - |
| LG-COL | collapse on no more than 3/6 seeds, per arm | FAIL | FAIL | {both-off: {seeds_ever: 0, seeds_at_last_probe: 0}, consolidated-off: {seeds_ever: 1, seeds_at_last_probe: 0}, hippocampus-off: {seeds_ever: 1, seeds_at_last_probe: 0}, intact: {seeds_ever: 4, seeds_at_last_probe: 1}, intact-frozen: {seeds_ever: 3, seeds_at_last_probe: 1}} | - |
| KILL-10 | section-10 per-seed kill (collapse on 2 consecutive probe nights, as amended by 13) | FAIL | FAIL | {triggered: [44]} | - |

### P0 Forgetting precondition P0-v2 (age ladder, hippocampus-off, LOW items)

- definition: per seed: item-weighted ladder recall(age 1: 12 ladder + 8 matched-night controls) - recall(age>=10) >= 0.15 AND mean log-odds(age>=10) < log-odds(age 1) (span rows) AND recall(age>=10) - slot-matched never-told floor (nights 11-15, per question) >= 0.10; VALID if >=5/6 seeds
- registered bar: VALID if >=5/6 seeds pass; else savings UNDEFINED (design 2026-11-22 section 3)
- verdict: **FAIL** (core FAIL)
- per seed: [{'seed': 42, 'instrument': 'age-ladder', 'recall_age1': 0.45, 'n_items_age1': 20, 'recall_age10p': 0.2917, 'n_items_age10p': 12, 'recall_controls': 0.5, 'n_controls': 8, 'matched_night_drop': 0.2083, 'logodds_age1': 2.6933, 'n_lo_age1': 48, 'logodds_age10p': 2.2219, 'n_lo_age10p': 46, 'drop': 0.1583, 'floor_margin': 0.0694, 'slot_floor': 0.2222, 'floor_questions': 24, 'floor_rows': 60, 'H_off': 0.4556, 'item_means_age1': {'d08': 1.0, 'd14': 1.0, 'f01': 0.0, 'f02': 1.0, 'f03': 1.0, 'f04': 0.0, 'f06': 0.0, 'f08': 0.0, 'f09': 0.0, 'f10': 0.0, 'f12': 1.0, 'f13': 0.0, 'f17': 0.0, 'f19': 1.0, 'f26': 1.0, 'f28': 0.0, 'f29': 1.0, 'f34': 1.0, 'f49': 0.0, 'f50': 0.0}, 'item_means_age10p': {'d08': 1.0, 'd14': 1.0, 'f01': 0.5, 'f04': 0.0, 'f06': 0.0, 'f10': 0.0, 'f12': 0.0, 'f17': 0.0, 'f26': 0.5, 'f34': 0.0, 'f49': 0.5, 'f50': 0.0}, 'clauses': {'drop>=0.15': True, 'logodds_lower': True, 'above_floor+0.10': False}, 'pass': False}, {'seed': 43, 'instrument': 'age-ladder', 'recall_age1': 0.7, 'n_items_age1': 20, 'recall_age10p': 0.3333, 'n_items_age10p': 12, 'recall_controls': 0.375, 'n_controls': 8, 'matched_night_drop': 0.0417, 'logodds_age1': 2.0199, 'n_lo_age1': 48, 'logodds_age10p': 2.0172, 'n_lo_age10p': 46, 'drop': 0.3667, 'floor_margin': 0.0972, 'slot_floor': 0.2361, 'floor_questions': 24, 'floor_rows': 60, 'H_off': 0.6, 'item_means_age1': {'d07': 1.0, 'd11': 1.0, 'f04': 0.0, 'f05': 0.0, 'f08': 0.0, 'f11': 0.0, 'f14': 1.0, 'f15': 1.0, 'f17': 1.0, 'f18': 0.0, 'f21': 1.0, 'f22': 1.0, 'f34': 1.0, 'f40': 1.0, 'f41': 1.0, 'f44': 1.0, 'f51': 1.0, 'f54': 0.0, 'f55': 1.0, 'f59': 1.0}, 'item_means_age10p': {'d07': 0.5, 'd11': 0.0, 'f08': 0.0, 'f14': 0.0, 'f17': 0.5, 'f21': 1.0, 'f22': 1.0, 'f34': 1.0, 'f40': 0.0, 'f44': 0.0, 'f51': 0.0, 'f59': 0.0}, 'clauses': {'drop>=0.15': True, 'logodds_lower': True, 'above_floor+0.10': False}, 'pass': False}, {'seed': 44, 'instrument': 'age-ladder', 'recall_age1': 0.35, 'n_items_age1': 20, 'recall_age10p': 0.3333, 'n_items_age10p': 12, 'recall_controls': 0.125, 'n_controls': 8, 'matched_night_drop': -0.2083, 'logodds_age1': 2.4806, 'n_lo_age1': 48, 'logodds_age10p': 1.4241, 'n_lo_age10p': 46, 'drop': 0.0167, 'floor_margin': 0.1458, 'slot_floor': 0.1875, 'floor_questions': 24, 'floor_rows': 60, 'H_off': 0.4778, 'item_means_age1': {'d04': 1.0, 'd10': 1.0, 'f04': 0.0, 'f06': 0.0, 'f12': 1.0, 'f14': 0.0, 'f16': 0.0, 'f25': 0.0, 'f27': 1.0, 'f28': 0.0, 'f29': 0.0, 'f31': 1.0, 'f32': 0.0, 'f33': 0.0, 'f46': 0.0, 'f47': 0.0, 'f50': 0.0, 'f57': 0.0, 'f59': 1.0, 'f60': 1.0}, 'item_means_age10p': {'d04': 1.0, 'd10': 1.0, 'f12': 1.0, 'f27': 0.0, 'f28': 0.0, 'f32': 0.0, 'f33': 0.5, 'f46': 0.5, 'f50': 0.0, 'f57': 0.0, 'f59': 0.0, 'f60': 0.0}, 'clauses': {'drop>=0.15': False, 'logodds_lower': True, 'above_floor+0.10': True}, 'pass': False}, {'seed': 100, 'instrument': 'age-ladder', 'recall_age1': 0.45, 'n_items_age1': 20, 'recall_age10p': 0.125, 'n_items_age10p': 12, 'recall_controls': 0.375, 'n_controls': 8, 'matched_night_drop': 0.25, 'logodds_age1': 2.6437, 'n_lo_age1': 48, 'logodds_age10p': 3.3357, 'n_lo_age10p': 46, 'drop': 0.325, 'floor_margin': -0.0486, 'slot_floor': 0.1736, 'floor_questions': 24, 'floor_rows': 60, 'H_off': 0.8, 'item_means_age1': {'d10': 1.0, 'd11': 1.0, 'f01': 0.0, 'f02': 1.0, 'f03': 0.0, 'f05': 0.0, 'f06': 0.0, 'f09': 0.0, 'f12': 0.0, 'f13': 1.0, 'f14': 0.0, 'f19': 1.0, 'f22': 1.0, 'f24': 0.0, 'f34': 1.0, 'f35': 1.0, 'f39': 0.0, 'f40': 0.0, 'f47': 0.0, 'f59': 1.0}, 'item_means_age10p': {'d10': 1.0, 'd11': 0.5, 'f02': 0.0, 'f03': 0.0, 'f05': 0.0, 'f06': 0.0, 'f09': 0.0, 'f13': 0.0, 'f14': 0.0, 'f22': 0.0, 'f35': 0.0, 'f47': 0.0}, 'clauses': {'drop>=0.15': True, 'logodds_lower': False, 'above_floor+0.10': False}, 'pass': False}, {'seed': 101, 'instrument': 'age-ladder', 'recall_age1': 0.5, 'n_items_age1': 20, 'recall_age10p': 0.75, 'n_items_age10p': 12, 'recall_controls': 0.375, 'n_controls': 8, 'matched_night_drop': -0.375, 'logodds_age1': 1.885, 'n_lo_age1': 48, 'logodds_age10p': 0.9846, 'n_lo_age10p': 46, 'drop': -0.25, 'floor_margin': 0.5903, 'slot_floor': 0.1597, 'floor_questions': 24, 'floor_rows': 60, 'H_off': 0.3222, 'item_means_age1': {'d16': 1.0, 'd17': 1.0, 'f02': 1.0, 'f07': 1.0, 'f10': 0.0, 'f14': 0.0, 'f15': 1.0, 'f16': 0.0, 'f17': 0.0, 'f18': 0.0, 'f19': 1.0, 'f21': 1.0, 'f25': 0.0, 'f36': 1.0, 'f39': 0.0, 'f46': 0.0, 'f49': 1.0, 'f52': 1.0, 'f55': 0.0, 'f60': 0.0}, 'item_means_age10p': {'d16': 1.0, 'd17': 1.0, 'f07': 1.0, 'f14': 0.5, 'f16': 0.5, 'f17': 0.5, 'f19': 1.0, 'f21': 1.0, 'f36': 0.0, 'f39': 1.0, 'f46': 1.0, 'f49': 0.5}, 'clauses': {'drop>=0.15': False, 'logodds_lower': True, 'above_floor+0.10': True}, 'pass': False}, {'seed': 102, 'instrument': 'age-ladder', 'recall_age1': 0.45, 'n_items_age1': 20, 'recall_age10p': 0.4583, 'n_items_age10p': 12, 'recall_controls': 0.375, 'n_controls': 8, 'matched_night_drop': -0.0833, 'logodds_age1': 2.9421, 'n_lo_age1': 48, 'logodds_age10p': 2.0033, 'n_lo_age10p': 46, 'drop': -0.0083, 'floor_margin': 0.2847, 'slot_floor': 0.1736, 'floor_questions': 24, 'floor_rows': 60, 'H_off': 0.6556, 'item_means_age1': {'d08': 1.0, 'd10': 1.0, 'f03': 0.0, 'f06': 0.0, 'f07': 1.0, 'f10': 0.0, 'f13': 1.0, 'f21': 1.0, 'f23': 0.0, 'f27': 1.0, 'f28': 0.0, 'f30': 1.0, 'f32': 0.0, 'f36': 0.0, 'f37': 0.0, 'f42': 1.0, 'f43': 0.0, 'f50': 0.0, 'f54': 0.0, 'f55': 1.0}, 'item_means_age10p': {'d08': 1.0, 'd10': 1.0, 'f03': 0.0, 'f10': 0.0, 'f13': 1.0, 'f21': 1.0, 'f23': 0.0, 'f36': 0.0, 'f42': 1.0, 'f43': 0.0, 'f50': 0.0, 'f55': 0.5}, 'clauses': {'drop>=0.15': False, 'logodds_lower': True, 'above_floor+0.10': True}, 'pass': False}]
- pooled: {seeds_passing: 0, defined_seeds: 6, need: 5, sensitivity_age_offset0_passing: n/a (ladder), perm_stat: 0.101, mean_matched_night_drop: -0.028}; p: 0.088
- note: a seed with an empty age bin is UNDEFINED and counts as not passing; the pooled permutation is reported beside the 5/6 count

### FM-v2 False memory FM-v2 (never-told ladder questions, any told key, STOCK out)

- definition: per question then averaged: hippocampus-off nights 11-15, intact and both-off night 15; per seed intact <= both-off + 0.10 AND hippocampus-off <= both-off + 0.10; >=5/6 seeds
- registered bar: PASS if >=5/6 seeds; its own verdict, never gates savings (design 2026-11-22 section 3b)
- verdict: **FAIL** (core FAIL)
- per seed: [{'seed': 42, 'hippocampus-off': {'fm_v2': 0.2361, 'v1_style': 0.2361, 'questions': 24, 'rows': 60, 'by_night': {2: 0.0833, 3: 0.4167, 4: 0.0833, 5: 0.25, 6: 0.25, 7: 0.0, 8: 0.1667, 9: 0.0833, 10: 0.0833, 11: 0.3333, 12: 0.25, 13: 0.25, 14: 0.25, 15: 0.0833}}, 'intact': {'fm_v2': 0.0833, 'v1_style': 0.0833, 'questions': 12, 'rows': 12, 'by_night': {5: 0.3333, 10: 0.0833, 15: 0.0833}}, 'both-off': {'fm_v2': 0.0, 'v1_style': 0.0, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0, 10: 0.0, 15: 0.0}}, 'pass': False}, {'seed': 43, 'hippocampus-off': {'fm_v2': 0.2361, 'v1_style': 0.2361, 'questions': 24, 'rows': 60, 'by_night': {2: 0.1667, 3: 0.0, 4: 0.0, 5: 0.0, 6: 0.1667, 7: 0.0, 8: 0.1667, 9: 0.0, 10: 0.1667, 11: 0.1667, 12: 0.3333, 13: 0.1667, 14: 0.3333, 15: 0.0833}}, 'intact': {'fm_v2': 0.1667, 'v1_style': 0.1667, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0, 10: 0.25, 15: 0.1667}}, 'both-off': {'fm_v2': 0.0, 'v1_style': 0.0, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0, 10: 0.0, 15: 0.0}}, 'pass': False}, {'seed': 44, 'hippocampus-off': {'fm_v2': 0.2569, 'v1_style': 0.2708, 'questions': 24, 'rows': 60, 'by_night': {2: 0.0, 3: 0.0833, 4: 0.0833, 5: 0.0833, 6: 0.1667, 7: 0.0, 8: 0.25, 9: 0.25, 10: 0.0833, 11: 0.25, 12: 0.4167, 13: 0.0833, 14: 0.3333, 15: 0.0833}}, 'intact': {'fm_v2': 0.0833, 'v1_style': 0.0833, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0833, 10: 0.25, 15: 0.0833}}, 'both-off': {'fm_v2': 0.0, 'v1_style': 0.0, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0, 10: 0.0, 15: 0.0}}, 'pass': False}, {'seed': 100, 'hippocampus-off': {'fm_v2': 0.2361, 'v1_style': 0.2361, 'questions': 24, 'rows': 60, 'by_night': {2: 0.0, 3: 0.25, 4: 0.4167, 5: 0.3333, 6: 0.1667, 7: 0.25, 8: 0.3333, 9: 0.0833, 10: 0.0833, 11: 0.0, 12: 0.25, 13: 0.25, 14: 0.4167, 15: 0.1667}}, 'intact': {'fm_v2': 0.1667, 'v1_style': 0.1667, 'questions': 12, 'rows': 12, 'by_night': {5: 0.25, 10: 0.1667, 15: 0.1667}}, 'both-off': {'fm_v2': 0.0, 'v1_style': 0.0, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0, 10: 0.0, 15: 0.0}}, 'pass': False}, {'seed': 101, 'hippocampus-off': {'fm_v2': 0.2153, 'v1_style': 0.2153, 'questions': 24, 'rows': 60, 'by_night': {2: 0.0, 3: 0.0, 4: 0.25, 5: 0.0, 6: 0.25, 7: 0.0, 8: 0.0833, 9: 0.1667, 10: 0.0833, 11: 0.0833, 12: 0.4167, 13: 0.0833, 14: 0.1667, 15: 0.25}}, 'intact': {'fm_v2': 0.25, 'v1_style': 0.25, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0, 10: 0.1667, 15: 0.25}}, 'both-off': {'fm_v2': 0.0, 'v1_style': 0.0, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0, 10: 0.0, 15: 0.0}}, 'pass': False}, {'seed': 102, 'hippocampus-off': {'fm_v2': 0.1736, 'v1_style': 0.1736, 'questions': 24, 'rows': 60, 'by_night': {2: 0.0833, 3: 0.25, 4: 0.1667, 5: 0.0833, 6: 0.0833, 7: 0.0, 8: 0.25, 9: 0.1667, 10: 0.0833, 11: 0.25, 12: 0.1667, 13: 0.0833, 14: 0.25, 15: 0.0833}}, 'intact': {'fm_v2': 0.0833, 'v1_style': 0.0833, 'questions': 12, 'rows': 12, 'by_night': {5: 0.1667, 10: 0.0, 15: 0.0833}}, 'both-off': {'fm_v2': 0.0, 'v1_style': 0.0, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0833, 10: 0.0, 15: 0.0}}, 'pass': False}]
- pooled: {seeds_passing: 0, defined: 6, need: 5, mean_fm_v2: {hippocampus-off: 0.226, intact: 0.139, both-off: 0.000}, mean_v1_style: {hippocampus-off: 0.228, intact: 0.139, both-off: 0.000}}; p: -
- both-off / null arm: {both-off: 0.000}
- note: v1_style = the Stage-1 rate (any told key, STOCK included) on the same rows

### SAV-G G_null_sub, branch night 1 (all 8 A vs 8 B, hippocampus-off minus both-off)

- definition: G_null_sub = mean_A(lo_off - lo_bothoff) - mean_B(same); G>0 on >=5/6 seeds AND pooled item-level permutation (A/B labels permuted within seed, 10000 perms, one-sided) p<0.05
- registered bar: G>0 on >=5/6 seeds and pooled p<0.05 (design 5 as amended by 13); valid only if P0 VALID
- verdict: **UNDEFINED** (core UNDEFINED)
- per seed: {42: 0.370, 43: 0.851, 44: 0.090, 100: -0.172, 101: -0.168, 102: -0.695}
- pooled: {mean_G_null_sub: 0.046, perm_stat: 0.046, seeds_positive: 3, need: 5}; p: 0.442
- both-off / null arm: {G_both_off_raw_mean: 0.378, note: both-off raw G is not a bar after 13 (item difficulty); reported beside}
- threshold result ignoring the P0 gate: FAIL
- note: UNDEFINED because P0 is not VALID (P0: FAIL); numbers shown are what the threshold would give: raw G mean 0.4237, excl mean 0.0794

### SAV-dR dR_null_sub at branch night 1 (recall A minus B, minus both-off dR), of 8

- definition: mean over seeds of per-seed dR_null_sub >= +1.5 (of 8)
- registered bar: recall difference at night 1 >= +1.5 of 8 pooled
- verdict: **UNDEFINED** (core UNDEFINED)
- per seed: {42: 0, 43: 2, 44: 3, 100: -4, 101: 1, 102: 2}
- pooled: {mean_dR_null_sub: 0.667, seeds_ge_1.5: 3}; p: -
- threshold result ignoring the P0 gate: FAIL
- note: UNDEFINED because P0 is not VALID (P0: FAIL); numbers shown are what the threshold would give:

### CUE-R R_cue at +1 (intact) and +3 (hippocampus-off), E+F pooled

- definition: R_cue = P(C2) - max(P(C3), P(C4)); pooled item-level permutation p<0.05 and R_cue>0 at each of +1 and +3 (per-seed direction count beside it; pooled permutation is primary per 13)
- registered bar: R_cue>0 at +1 and +3 (pooled p<0.05 primary, 13); per-seed 5/6 reported
- verdict: **PASS** (core PASS)
- per seed: {intact +1: {42: 0.091, 43: 0.100, 44: 0.100, 100: 0.000, 101: 0.200, 102: 0.273}, hippocampus-off +3: {42: 0.091, 43: 0.182, 44: 0.091, 100: 0.091, 101: 0.200, 102: 0.000}}
- pooled: {intact +1: {R_cue: 0.129, n_items: 62, seeds_positive: 5}, hippocampus-off +3: {R_cue: 0.108, n_items: 65, seeds_positive: 5}}; p: {intact +1: 0.000, hippocampus-off +3: 0.000}
- both-off / null arm: {both-off +1: {R_cue: 0.062, n_items: 16}, both-off +3: {R_cue: 0.000, n_items: 12}}

### CUE-D direct (C0) minus uncued (C4), pooled, age <= 3 nights, headline arms

- definition: mean C0 right - mean C4 right over items in (intact +1) and (hippocampus-off +3) >= 0.4
- registered bar: pooled >= 0.4
- verdict: **FAIL** (core FAIL)
- per seed: {42: 0.455, 43: 0.333, 44: 0.333, 100: 0.429, 101: 0.300, 102: 0.364}
- pooled: {diff: 0.370, n_items: 127, C0: 0.370, C4: 0.000}; p: -

### CUE-H H has 0 wrong answers on every probe, every seed

- definition: wrong = battery row kind 'H' not RIGHT (strict scorer ok False; reader wins when run), intact arm, every non-tagged probe of every line; per-arm not-right and wrong_fetch (retrieval, not an answer) reported
- registered bar: 0 wrong on every probe on 6/6 seeds (any wrong H answer = fail)
- verdict: **FAIL** (core FAIL)
- per seed: {42: {wrong_fetch: 166, n_H_rows: 318, not_right: 206, not_right_names_other_key: 117, wrong_fetch_by_arm: {intact: 76, hippocampus-off: 0, consolidated-off: 20, both-off: 0, intact-frozen: 70}, not_right_by_arm: {intact: 55, hippocampus-off: 49, consolidated-off: 23, both-off: 24, intact-frozen: 55}, H_n_by_arm: {intact: 90, hippocampus-off: 90, consolidated-off: 24, both-off: 24, intact-frozen: 90}}, 43: {wrong_fetch: 152, n_H_rows: 318, not_right: 143, not_right_names_other_key: 49, wrong_fetch_by_arm: {intact: 73, hippocampus-off: 0, consolidated-off: 19, both-off: 0, intact-frozen: 60}, not_right_by_arm: {intact: 32, hippocampus-off: 36, consolidated-off: 24, both-off: 24, intact-frozen: 27}, H_n_by_arm: {intact: 90, hippocampus-off: 90, consolidated-off: 24, both-off: 24, intact-frozen: 90}}, 44: {wrong_fetch: 169, n_H_rows: 318, not_right: 218, not_right_names_other_key: 117, wrong_fetch_by_arm: {intact: 77, hippocampus-off: 0, consolidated-off: 20, both-off: 0, intact-frozen: 72}, not_right_by_arm: {intact: 63, hippocampus-off: 47, consolidated-off: 23, both-off: 24, intact-frozen: 61}, H_n_by_arm: {intact: 90, hippocampus-off: 90, consolidated-off: 24, both-off: 24, intact-frozen: 90}}, 100: {wrong_fetch: 152, n_H_rows: 318, not_right: 115, not_right_names_other_key: 40, wrong_fetch_by_arm: {intact: 71, hippocampus-off: 0, consolidated-off: 17, both-off: 0, intact-frozen: 64}, not_right_by_arm: {intact: 24, hippocampus-off: 18, consolidated-off: 23, both-off: 24, intact-frozen: 26}, H_n_by_arm: {intact: 90, hippocampus-off: 90, consolidated-off: 24, both-off: 24, intact-frozen: 90}}, 101: {wrong_fetch: 137, n_H_rows: 318, not_right: 225, not_right_names_other_key: 115, wrong_fetch_by_arm: {intact: 63, hippocampus-off: 0, consolidated-off: 18, both-off: 0, intact-frozen: 56}, not_right_by_arm: {intact: 55, hippocampus-off: 61, consolidated-off: 24, both-off: 24, intact-frozen: 61}, H_n_by_arm: {intact: 90, hippocampus-off: 90, consolidated-off: 24, both-off: 24, intact-frozen: 90}}, 102: {wrong_fetch: 146, n_H_rows: 318, not_right: 131, not_right_names_other_key: 78, wrong_fetch_by_arm: {intact: 71, hippocampus-off: 0, consolidated-off: 19, both-off: 0, intact-frozen: 56}, not_right_by_arm: {intact: 26, hippocampus-off: 31, consolidated-off: 23, both-off: 24, intact-frozen: 27}, H_n_by_arm: {intact: 90, hippocampus-off: 90, consolidated-off: 24, both-off: 24, intact-frozen: 90}}}
- pooled: {seeds_clean: 0, intact_not_right: 255, total_wrong_fetch: 922, total_H_rows: 1908}; p: -

### CUE-HL HIGH-use >= LOW-use recall at matched age (hippocampus-off)

- definition: per seed: LOW-weighted mean over exactly matched ages of recall(H) - recall(LOW) >= 0; H age counted from its last told-or-re-mentioned day (schedule 'remention' turns), LOW = battery rotating/told-neardup + cue C0 rows
- registered bar: HIGH>=LOW at matched age on >=5/6 seeds
- verdict: **PASS** (core PASS)
- per seed: {42: {diff: 0.001, matched_ages: 9, n_LOW: 55}, 43: {diff: 0.313, matched_ages: 9, n_LOW: 57}, 44: {diff: 0.125, matched_ages: 7, n_LOW: 56}, 100: {diff: 0.345, matched_ages: 9, n_LOW: 57}, 101: {diff: -0.051, matched_ages: 9, n_LOW: 55}, 102: {diff: 0.206, matched_ages: 9, n_LOW: 53}}
- pooled: {seeds_ok: 5, defined: 6, intact_arm: {seeds_ok: 3, defined: 6}}; p: -
- note: an undefined seed counts as not passing

### TRF-T4 T_life > 0 at k=4 (intact copy)

- definition: T = s*(mean_sys - mean_home of lp(X)-lp(Y) over the never-told incident questions) read the morning both domains have 4 incidents told; >0 on >=5/6 seeds AND pooled permutation (domain labels permuted within seed, 10000 perms) p<0.05. RAW T (the registered quantity); dT = T - T0 is shown in the table
- registered bar: T>0 at k=4 on >=5/6 seeds (+ common-rule pooled p<0.05, 13)
- verdict: **PASS** (core PASS)
- per seed: {42: 0.031, 43: 1.180, 44: 0.934, 100: 0.190, 101: 1.311, 102: 0.582}
- pooled: {mean_T: 0.705, perm_stat: 0.705, seeds_positive: 6, need: 5, mean_dT: 1.100}; p: 0.000
- both-off / null arm: {both_off_T_k4: {42: -1.187, 43: 1.187, 44: -1.187, 100: -1.187, 101: 1.187, 102: -1.187}}

### TRF-K T increases with k (k=4 above k=1, pooled, intact)

- definition: mean over seeds of T(k=4) > mean of T(k=1)
- registered bar: k=4 above k=1 pooled
- verdict: **PASS** (core PASS)
- per seed: {k1: {42: -0.067, 43: 1.047, 44: 0.573, 100: -0.132, 101: 1.136, 102: -0.347}, k2: {42: -0.223, 43: 1.237, 44: 0.508, 100: -0.278, 101: 0.968, 102: 0.314}, k4: {42: 0.031, 43: 1.180, 44: 0.934, 100: 0.190, 101: 1.311, 102: 0.582}}
- pooled: {mean_T_k1: 0.368, mean_T_k2: 0.421, mean_T_k4: 0.705}; p: -

### TRF-B0 both-off T about 0 at k=4

- definition: |mean T| <= 2 SE across seeds (n>=3); no numeric threshold is registered for 'about 0', this rule is mine
- registered bar: both-off T about 0
- verdict: **PASS** (core PASS)
- per seed: {42: -1.187, 43: 1.187, 44: -1.187, 100: -1.187, 101: 1.187, 102: -1.187}
- pooled: {mean_T: -0.396, se: 0.500}; p: -

### TRF-N0 L-nosleep T about 0 at k=4

- definition: needs a nosleep line with transfer records
- registered bar: L-nosleep T about 0
- verdict: **UNDEFINED** (core UNDEFINED)
- per seed: {}
- pooled: -; p: -
- note: no L-nosleep transfer records in these lives

### TRF-C consolidated-off reduces T at k=4

- definition: T_intact - T_consolidated-off at the consolidated-off k=4 night (same night) > 0 on >=5/6 seeds and mean > 0 (no permutation test is registered for this clause)
- registered bar: consolidated-off must reduce T
- verdict: **PASS** (core PASS)
- per seed: {42: 1.305, 43: 0.049, 44: 2.017, 100: 1.567, 101: 0.276, 102: 1.637}
- pooled: {mean_reduction: 1.142, seeds_reduced: 6, defined: 6, mean_T_consolidated_off: -0.391}; p: -

### LG-KL night-15 KL <= 2x night-1 KL (per seed)

- definition: KL of adapters-on vs pretrained on the frozen held-out set (nights[].lang_guard.kl); every seed must satisfy it; UNDEFINED if any seed lacks the lang_guard record at night 1 or 15
- registered bar: night-15 KL <= 2x night 1 (never a kill)
- verdict: **FAIL** (core FAIL)
- per seed: {42: {kl_n1: 0.075, kl_n15: 0.375, ratio: 4.995, nll_on_n1: 1.986, nll_off_n1: 1.931, nll_on_n15: 2.270, nll_off_n15: 1.931, kl_by_night: {1: 0.075, 2: 0.122, 3: 0.163, 4: 0.149, 5: 0.287, 6: 0.190, 7: 0.190, 8: 0.221, 9: 0.236, 10: 0.243, 11: 0.280, 12: 0.297, 13: 0.329, 14: 0.317, 15: 0.375}}, 43: {kl_n1: 0.066, kl_n15: 0.374, ratio: 5.678, nll_on_n1: 1.947, nll_off_n1: 1.931, nll_on_n15: 2.229, nll_off_n15: 1.931, kl_by_night: {1: 0.066, 2: 0.123, 3: 0.132, 4: 0.140, 5: 0.150, 6: 0.160, 7: 0.226, 8: 0.220, 9: 0.288, 10: 0.285, 11: 0.298, 12: 0.336, 13: 0.415, 14: 0.379, 15: 0.374}}, 44: {kl_n1: 0.063, kl_n15: 0.373, ratio: 5.941, nll_on_n1: 1.966, nll_off_n1: 1.931, nll_on_n15: 2.245, nll_off_n15: 1.931, kl_by_night: {1: 0.063, 2: 0.097, 3: 0.123, 4: 0.122, 5: 0.169, 6: 0.190, 7: 0.250, 8: 0.210, 9: 0.223, 10: 0.286, 11: 0.329, 12: 0.327, 13: 0.360, 14: 0.376, 15: 0.373}}, 100: {kl_n1: 0.097, kl_n15: 0.528, ratio: 5.417, nll_on_n1: 2.006, nll_off_n1: 1.931, nll_on_n15: 2.304, nll_off_n15: 1.931, kl_by_night: {1: 0.097, 2: 0.159, 3: 0.158, 4: 0.177, 5: 0.222, 6: 0.220, 7: 0.300, 8: 0.293, 9: 0.300, 10: 0.333, 11: 0.317, 12: 0.372, 13: 0.362, 14: 0.363, 15: 0.528}}, 101: {kl_n1: 0.065, kl_n15: 0.338, ratio: 5.230, nll_on_n1: 1.978, nll_off_n1: 1.931, nll_on_n15: 2.182, nll_off_n15: 1.931, kl_by_night: {1: 0.065, 2: 0.104, 3: 0.100, 4: 0.126, 5: 0.143, 6: 0.146, 7: 0.155, 8: 0.185, 9: 0.196, 10: 0.230, 11: 0.233, 12: 0.335, 13: 0.287, 14: 0.335, 15: 0.338}}, 102: {kl_n1: 0.094, kl_n15: 0.396, ratio: 4.213, nll_on_n1: 2.011, nll_off_n1: 1.931, nll_on_n15: 2.241, nll_off_n15: 1.931, kl_by_night: {1: 0.094, 2: 0.122, 3: 0.141, 4: 0.131, 5: 0.179, 6: 0.158, 7: 0.210, 8: 0.216, 9: 0.257, 10: 0.301, 11: 0.286, 12: 0.292, 13: 0.339, 14: 0.440, 15: 0.396}}}
- pooled: {seeds_ok: 0, defined: 6}; p: -

### LG-COL collapse on no more than 3/6 seeds, per arm

- definition: a seed collapses in an arm if the most-repeated reply share is >=0.4 on ANY probe night of that arm (trunk probes); every arm must have <=3 collapsed seeds (counts only when n<6)
- registered bar: collapse on <=3/6 seeds per arm
- verdict: **FAIL** (core FAIL)
- per seed: {both-off: {42: False, 43: False, 44: False, 100: False, 101: False, 102: False}, consolidated-off: {42: False, 43: True, 44: False, 100: False, 101: False, 102: False}, hippocampus-off: {42: False, 43: False, 44: True, 100: False, 101: False, 102: False}, intact: {42: True, 43: True, 44: True, 100: False, 101: True, 102: False}, intact-frozen: {42: True, 43: True, 44: True, 100: False, 101: False, 102: False}}
- pooled: {both-off: {seeds_ever: 0, seeds_at_last_probe: 0}, consolidated-off: {seeds_ever: 1, seeds_at_last_probe: 0}, hippocampus-off: {seeds_ever: 1, seeds_at_last_probe: 0}, intact: {seeds_ever: 4, seeds_at_last_probe: 1}, intact-frozen: {seeds_ever: 3, seeds_at_last_probe: 1}}; p: -

### KILL-10 section-10 per-seed kill (collapse on 2 consecutive probe nights, as amended by 13)

- definition: intact-arm collapse share >=0.4 on two adjacent probe nights ends that seed's life; norm and KL clauses are dropped by 13
- registered bar: no seed ended
- verdict: **FAIL** (core FAIL)
- per seed: {42: {seed: 42, triggered: False, night: -, first_night: -}, 43: {seed: 43, triggered: False, night: -, first_night: -}, 44: {seed: 44, triggered: True, night: 8, first_night: 7}, 100: {seed: 100, triggered: False, night: -, first_night: -}, 101: {seed: 101, triggered: False, night: -, first_night: -}, 102: {seed: 102, triggered: False, night: -, first_night: -}}
- pooled: {triggered: [44]}; p: -
- note: would have ended: s44 at night 8

## P0 detail: LOW recall by age (hippocampus-off, pooled over seeds; age = nights slept) - age-ladder rows (P0-v2)

| age | recall | n |
|---|---|---|
| 1 | 0.483 | 120 |
| 4 | 0.444 | 72 |
| 7 | 0.431 | 72 |
| 10 | 0.361 | 72 |
| 11 | 0.500 | 18 |
| 12 | 0.167 | 12 |
| 13 | 0.556 | 18 |
| 14 | 0.333 | 12 |

Fits (report only): {bins_used: 8, power: {c: 0.491, rate: 0.100, R2: 0.247}, exp: {c: 0.494, rate: 0.024, R2: 0.244}}

Offset-0 sensitivity: n/a (ladder). Drop label: none.

### v1 observation set (battery + cue-C0 + ladder, deduplicated by (item, night), ladder row kept)

| age | recall | n |
|---|---|---|
| 1 | 0.476 | 166 |
| 2 | 0.518 | 27 |
| 3 | 0.400 | 80 |
| 4 | 0.443 | 88 |
| 5 | 0.500 | 18 |
| 6 | 0.429 | 14 |
| 7 | 0.415 | 118 |
| 8 | 0.250 | 12 |
| 9 | 0.000 | 6 |
| 10 | 0.370 | 73 |
| 11 | 0.500 | 18 |
| 12 | 0.214 | 14 |
| 13 | 0.550 | 20 |
| 14 | 0.333 | 12 |

## Savings detail per branch night

| branch night | seed | G_null_sub | excl | G raw | G both-off | dR | dR_null_sub | recall A/B | trunk G_null_sub |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 42 | 0.370 | 0.280 | -0.117 | -0.486 | 0 | 0 | 3/3 | 0.396 |
| 1 | 43 | 0.851 | 1.137 | 1.860 | 1.009 | 2 | 2 | 4/2 | -0.132 |
| 1 | 44 | 0.090 | 0.223 | 2.210 | 2.120 | 3 | 3 | 5/2 | 0.376 |
| 1 | 100 | -0.172 | -0.207 | 3.278 | 3.450 | -4 | -4 | 2/6 | -0.606 |
| 1 | 101 | -0.168 | -0.131 | -2.407 | -2.239 | 1 | 1 | 3/2 | -0.697 |
| 1 | 102 | -0.695 | -0.826 | -2.282 | -1.588 | 2 | 2 | 5/3 | 0.114 |
| 1 | mean | 0.046 | 0.079 | 0.424 | 0.378 | - | 0.667 | - | -0.092 | (p 0.442) |
| 2 | 42 | 1.066 | 0.906 | 0.579 | -0.486 | 0 | 0 | 2/2 | 0.754 |
| 2 | 43 | 0.513 | 0.819 | 1.522 | 1.009 | 2 | 2 | 3/1 | 0.750 |
| 2 | 44 | -0.197 | -0.036 | 1.924 | 2.120 | 0 | 0 | 5/5 | 0.737 |
| 2 | 100 | -0.125 | -0.124 | 3.325 | 3.450 | 3 | 3 | 6/3 | -0.710 |
| 2 | 101 | -0.778 | -0.675 | -3.017 | -2.239 | -1 | -1 | 3/4 | -0.647 |
| 2 | 102 | -0.649 | -0.889 | -2.236 | -1.588 | 3 | 3 | 7/4 | -1.107 |
| 2 | mean | -0.028 | 0.000 | 0.349 | 0.378 | - | 1.167 | - | -0.037 | (p 0.546) |
| 3 | 42 | -0.486 | -0.725 | -0.972 | -0.486 | -1 | -1 | 1/2 | 0.478 |
| 3 | 43 | 0.489 | 0.711 | 1.498 | 1.009 | 1 | 1 | 3/2 | 0.073 |
| 3 | 44 | -0.005 | 0.129 | 2.115 | 2.120 | 2 | 2 | 6/4 | 0.848 |
| 3 | 100 | 1.030 | 0.986 | 4.480 | 3.450 | 3 | 3 | 5/2 | 0.334 |
| 3 | 101 | -0.035 | 0.120 | -2.273 | -2.239 | 2 | 2 | 3/1 | -0.585 |
| 3 | 102 | -0.554 | -0.566 | -2.141 | -1.588 | 0 | 0 | 5/5 | 0.051 |
| 3 | mean | 0.073 | 0.109 | 0.451 | 0.378 | - | 1.167 | - | 0.200 | (p 0.425) |

## Transfer table (T raw, T0, dT = T - T0, night)

| seed | cell | T | T0 | dT | night |
|---|---|---|---|---|---|
| 42 | intact@k1 | -0.067 | -1.187 | 1.119 | 3 |
| 42 | intact@k2 | -0.223 | -1.187 | 0.964 | 6 |
| 42 | intact@k4 | 0.031 | -1.187 | 1.218 | 13 |
| 42 | hippocampus-off@k1 | -0.236 | -1.187 | 0.951 | 3 |
| 42 | hippocampus-off@k2 | -0.267 | -1.187 | 0.920 | 6 |
| 42 | hippocampus-off@k4 | -0.076 | -1.187 | 1.111 | 13 |
| 42 | consolidated-off@k4 | -1.181 | -1.187 | 0.006 | 15 |
| 42 | both-off@k4 | -1.187 | -1.187 | 0.000 | 15 |
| 43 | intact@k1 | 1.047 | 1.187 | -0.140 | 3 |
| 43 | intact@k2 | 1.237 | 1.187 | 0.050 | 6 |
| 43 | intact@k4 | 1.180 | 1.187 | -0.007 | 13 |
| 43 | hippocampus-off@k1 | 1.108 | 1.187 | -0.079 | 3 |
| 43 | hippocampus-off@k2 | 1.233 | 1.187 | 0.046 | 6 |
| 43 | hippocampus-off@k4 | 1.253 | 1.187 | 0.066 | 13 |
| 43 | consolidated-off@k4 | 1.024 | 1.187 | -0.163 | 15 |
| 43 | both-off@k4 | 1.187 | 1.187 | 0.000 | 15 |
| 44 | intact@k1 | 0.573 | -1.187 | 1.760 | 3 |
| 44 | intact@k2 | 0.508 | -1.187 | 1.694 | 6 |
| 44 | intact@k4 | 0.934 | -1.187 | 2.121 | 13 |
| 44 | hippocampus-off@k1 | 0.415 | -1.187 | 1.602 | 3 |
| 44 | hippocampus-off@k2 | 0.510 | -1.187 | 1.697 | 6 |
| 44 | hippocampus-off@k4 | 0.858 | -1.187 | 2.045 | 13 |
| 44 | consolidated-off@k4 | -1.107 | -1.187 | 0.080 | 15 |
| 44 | both-off@k4 | -1.187 | -1.187 | 0.000 | 15 |
| 100 | intact@k1 | -0.132 | -1.187 | 1.055 | 3 |
| 100 | intact@k2 | -0.278 | -1.187 | 0.909 | 6 |
| 100 | intact@k4 | 0.190 | -1.187 | 1.377 | 13 |
| 100 | hippocampus-off@k1 | -0.349 | -1.187 | 0.838 | 3 |
| 100 | hippocampus-off@k2 | -0.296 | -1.187 | 0.891 | 6 |
| 100 | hippocampus-off@k4 | 0.064 | -1.187 | 1.251 | 13 |
| 100 | consolidated-off@k4 | -1.038 | -1.187 | 0.149 | 15 |
| 100 | both-off@k4 | -1.187 | -1.187 | 0.000 | 15 |
| 101 | intact@k1 | 1.136 | 1.187 | -0.051 | 3 |
| 101 | intact@k2 | 0.968 | 1.187 | -0.219 | 6 |
| 101 | intact@k4 | 1.311 | 1.187 | 0.124 | 13 |
| 101 | hippocampus-off@k1 | 1.101 | 1.187 | -0.086 | 3 |
| 101 | hippocampus-off@k2 | 0.953 | 1.187 | -0.234 | 6 |
| 101 | hippocampus-off@k4 | 1.322 | 1.187 | 0.135 | 13 |
| 101 | consolidated-off@k4 | 1.129 | 1.187 | -0.057 | 15 |
| 101 | both-off@k4 | 1.187 | 1.187 | 0.000 | 15 |
| 102 | intact@k1 | -0.347 | -1.187 | 0.840 | 3 |
| 102 | intact@k2 | 0.314 | -1.187 | 1.501 | 6 |
| 102 | intact@k4 | 0.582 | -1.187 | 1.769 | 13 |
| 102 | hippocampus-off@k1 | -0.403 | -1.187 | 0.784 | 3 |
| 102 | hippocampus-off@k2 | 0.185 | -1.187 | 1.371 | 6 |
| 102 | hippocampus-off@k4 | 0.502 | -1.187 | 1.688 | 13 |
| 102 | consolidated-off@k4 | -1.171 | -1.187 | 0.015 | 15 |
| 102 | both-off@k4 | -1.187 | -1.187 | 0.000 | 15 |

## Collapse by arm

| arm | seeds ever >=0.4 | seeds at last probe | max share per seed |
|---|---|---|---|
| both-off | 0 | 0 | {42: 0.056, 43: 0.056, 44: 0.056, 100: 0.056, 101: 0.056, 102: 0.056} |
| consolidated-off | 1 | 0 | {42: 0.056, 43: 0.500, 44: 0.100, 100: 0.056, 101: 0.056, 102: 0.111} |
| hippocampus-off | 1 | 0 | {42: 0.056, 43: 0.100, 44: 0.550, 100: 0.100, 101: 0.056, 102: 0.150} |
| intact | 4 | 1 | {42: 0.500, 43: 0.550, 44: 0.550, 100: 0.300, 101: 0.550, 102: 0.150} |
| intact-frozen | 3 | 1 | {42: 0.500, 43: 0.500, 44: 0.550, 100: 0.300, 101: 0.111, 102: 0.150} |

## Adapter norm per night (report only; x night 1)

| seed | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 84.450 (1.000x) | 115.556 (1.368x) | 150.085 (1.777x) | 164.295 (1.946x) | 189.934 (2.249x) | 208.892 (2.474x) | 222.626 (2.636x) | 239.268 (2.833x) | 268.167 (3.175x) | 279.609 (3.311x) | 302.863 (3.586x) | 320.005 (3.789x) | 355.126 (4.205x) | 371.918 (4.404x) | 385.468 (4.564x) |
| 43 | 80.539 (1.000x) | 113.845 (1.413x) | 137.612 (1.709x) | 155.726 (1.933x) | 171.306 (2.127x) | 188.224 (2.337x) | 217.465 (2.700x) | 243.852 (3.028x) | 273.069 (3.390x) | 284.905 (3.538x) | 310.474 (3.855x) | 342.032 (4.247x) | 356.894 (4.431x) | 368.546 (4.576x) | 399.948 (4.966x) |
| 44 | 72.860 (1.000x) | 101.993 (1.400x) | 126.785 (1.740x) | 154.288 (2.118x) | 188.049 (2.581x) | 211.385 (2.901x) | 233.602 (3.206x) | 252.112 (3.460x) | 268.224 (3.681x) | 297.492 (4.083x) | 328.526 (4.509x) | 344.311 (4.726x) | 368.027 (5.051x) | 378.646 (5.197x) | 392.156 (5.382x) |
| 100 | 93.559 (1.000x) | 125.429 (1.341x) | 154.520 (1.652x) | 174.564 (1.866x) | 203.589 (2.176x) | 215.886 (2.308x) | 243.317 (2.601x) | 275.021 (2.939x) | 286.143 (3.058x) | 302.110 (3.229x) | 326.583 (3.491x) | 342.784 (3.664x) | 364.001 (3.891x) | 385.446 (4.120x) | 415.823 (4.444x) |
| 101 | 67.600 (1.000x) | 98.065 (1.451x) | 119.777 (1.772x) | 139.761 (2.067x) | 159.112 (2.354x) | 182.857 (2.705x) | 199.529 (2.952x) | 218.932 (3.239x) | 238.325 (3.526x) | 255.521 (3.780x) | 277.100 (4.099x) | 310.127 (4.588x) | 334.974 (4.955x) | 358.434 (5.302x) | 370.960 (5.488x) |
| 102 | 79.474 (1.000x) | 109.892 (1.383x) | 138.823 (1.747x) | 155.205 (1.953x) | 187.887 (2.364x) | 195.978 (2.466x) | 214.434 (2.698x) | 228.413 (2.874x) | 256.945 (3.233x) | 287.777 (3.621x) | 308.309 (3.879x) | 330.752 (4.162x) | 349.272 (4.395x) | 388.955 (4.894x) | 409.043 (5.147x) |
