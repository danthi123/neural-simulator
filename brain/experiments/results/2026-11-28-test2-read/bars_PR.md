# Life bars (6 seeds: [42, 43, 44, 100, 101, 102])

_Permutation tests: 10000 perms, numpy default_rng(20261121), one-sided. Verdict label is `DEV (n seeds)` when n<6; `core` is the threshold result (5/6 applied as ceil(5n/6)) shown for logic checking only._

## Verdicts

| id | bar | verdict | core | pooled | p |
|---|---|---|---|---|---|
| P0 | Forgetting precondition P0-v2 (age ladder, hippocampus-off, LOW items) | FAIL | FAIL | {seeds_passing: 0, defined_seeds: 6, need: 5, sensitivity_age_offset0_passing: n/a (ladder), perm_stat: 0.094, mean_matched_night_drop: -0.097} | 0.068 |
| FM-v2 | False memory FM-v2 (never-told ladder questions, any told key, STOCK out) | FAIL | FAIL | {seeds_passing: 0, defined: 6, need: 5, mean_fm_v2: {hippocampus-off: 0.560, intact: 0.583, both-off: 0.000}, mean_v1_style: {hippocampus-off: 0.609, intact: 0.653, both-off: 0.000}} | - |
| SAV-G | G_null_sub, branch night 1 (all 8 A vs 8 B, hippocampus-off minus both-off) | UNDEFINED | UNDEFINED | {mean_G_null_sub: 0.765, perm_stat: 0.765, seeds_positive: 5, need: 5} | 0.042 |
| SAV-dR | dR_null_sub at branch night 1 (recall A minus B, minus both-off dR), of 8 | UNDEFINED | UNDEFINED | {mean_dR_null_sub: 1.167, seeds_ge_1.5: 3} | - |
| CUE-R | R_cue at +1 (intact) and +3 (hippocampus-off), E+F pooled | FAIL | FAIL | {intact +1: {R_cue: 0.016, n_items: 62, seeds_positive: 2}, hippocampus-off +3: {R_cue: 0.077, n_items: 65, seeds_positive: 5}} | {intact +1: 0.271, hippocampus-off +3: 0.004} |
| CUE-D | direct (C0) minus uncued (C4), pooled, age <= 3 nights, headline arms | FAIL | FAIL | {diff: 0.283, n_items: 127, C0: 0.283, C4: 0.000} | - |
| CUE-H | H has 0 wrong answers on every probe, every seed | FAIL | FAIL | {seeds_clean: 0, intact_not_right: 318, total_wrong_fetch: 922, total_H_rows: 1908} | - |
| CUE-HL | HIGH-use >= LOW-use recall at matched age (hippocampus-off) | PASS | PASS | {seeds_ok: 6, defined: 6, intact_arm: {seeds_ok: 5, defined: 6}} | - |
| TRF-T4 | T_life > 0 at k=4 (intact copy) | PASS | PASS | {mean_T: 1.699, perm_stat: 1.699, seeds_positive: 6, need: 5, mean_dT: 2.095} | 0.000 |
| TRF-K | T increases with k (k=4 above k=1, pooled, intact) | PASS | PASS | {mean_T_k1: 0.610, mean_T_k2: 0.957, mean_T_k4: 1.699} | - |
| TRF-B0 | both-off T about 0 at k=4 | PASS | PASS | {mean_T: -0.396, se: 0.500} | - |
| TRF-N0 | L-nosleep T about 0 at k=4 | UNDEFINED | UNDEFINED | - | - |
| TRF-C | consolidated-off reduces T at k=4 | PASS | PASS | {mean_reduction: 1.983, seeds_reduced: 6, defined: 6, mean_T_consolidated_off: -0.393} | - |
| LG-KL | night-15 KL <= 2x night-1 KL (per seed) | FAIL | FAIL | {seeds_ok: 0, defined: 6} | - |
| LG-COL | collapse on no more than 3/6 seeds, per arm | PASS | PASS | {both-off: {seeds_ever: 0, seeds_at_last_probe: 0}, consolidated-off: {seeds_ever: 1, seeds_at_last_probe: 0}, hippocampus-off: {seeds_ever: 2, seeds_at_last_probe: 0}, intact: {seeds_ever: 3, seeds_at_last_probe: 0}, intact-frozen: {seeds_ever: 3, seeds_at_last_probe: 0}} | - |
| KILL-10 | section-10 per-seed kill (collapse on 2 consecutive probe nights, as amended by 13) | FAIL | FAIL | {triggered: [100]} | - |

### P0 Forgetting precondition P0-v2 (age ladder, hippocampus-off, LOW items)

- definition: per seed: item-weighted ladder recall(age 1: 12 ladder + 8 matched-night controls) - recall(age>=10) >= 0.15 AND mean log-odds(age>=10) < log-odds(age 1) (span rows) AND recall(age>=10) - slot-matched never-told floor (nights 11-15, per question) >= 0.10; VALID if >=5/6 seeds
- registered bar: VALID if >=5/6 seeds pass; else savings UNDEFINED (design 2026-11-22 section 3)
- verdict: **FAIL** (core FAIL)
- per seed: [{'seed': 42, 'instrument': 'age-ladder', 'recall_age1': 0.15, 'n_items_age1': 20, 'recall_age10p': 0.0417, 'n_items_age10p': 12, 'recall_controls': 0.25, 'n_controls': 8, 'matched_night_drop': 0.2083, 'logodds_age1': 4.0959, 'n_lo_age1': 48, 'logodds_age10p': 4.8014, 'n_lo_age10p': 46, 'drop': 0.1083, 'floor_margin': -0.0833, 'slot_floor': 0.125, 'floor_questions': 24, 'floor_rows': 60, 'H_off': 0.4, 'item_means_age1': {'d08': 0.0, 'd14': 0.0, 'f01': 0.0, 'f02': 1.0, 'f03': 0.0, 'f04': 0.0, 'f06': 0.0, 'f08': 0.0, 'f09': 1.0, 'f10': 0.0, 'f12': 0.0, 'f13': 0.0, 'f17': 0.0, 'f19': 0.0, 'f26': 0.0, 'f28': 0.0, 'f29': 0.0, 'f34': 1.0, 'f49': 0.0, 'f50': 0.0}, 'item_means_age10p': {'d08': 0.0, 'd14': 0.0, 'f01': 0.0, 'f04': 0.0, 'f06': 0.0, 'f10': 0.5, 'f12': 0.0, 'f17': 0.0, 'f26': 0.0, 'f34': 0.0, 'f49': 0.0, 'f50': 0.0}, 'clauses': {'drop>=0.15': False, 'logodds_lower': False, 'above_floor+0.10': False}, 'pass': False}, {'seed': 43, 'instrument': 'age-ladder', 'recall_age1': 0.25, 'n_items_age1': 20, 'recall_age10p': 0.375, 'n_items_age10p': 12, 'recall_controls': 0.0, 'n_controls': 8, 'matched_night_drop': -0.375, 'logodds_age1': 3.0893, 'n_lo_age1': 48, 'logodds_age10p': 3.8938, 'n_lo_age10p': 46, 'drop': -0.125, 'floor_margin': 0.25, 'slot_floor': 0.125, 'floor_questions': 24, 'floor_rows': 60, 'H_off': 0.3889, 'item_means_age1': {'d07': 0.0, 'd11': 0.0, 'f04': 0.0, 'f05': 0.0, 'f08': 0.0, 'f11': 0.0, 'f14': 0.0, 'f15': 0.0, 'f17': 1.0, 'f18': 0.0, 'f21': 1.0, 'f22': 1.0, 'f34': 1.0, 'f40': 0.0, 'f41': 0.0, 'f44': 1.0, 'f51': 0.0, 'f54': 0.0, 'f55': 0.0, 'f59': 0.0}, 'item_means_age10p': {'d07': 0.0, 'd11': 0.0, 'f08': 0.0, 'f14': 0.5, 'f17': 0.5, 'f21': 0.5, 'f22': 1.0, 'f34': 0.5, 'f40': 0.0, 'f44': 1.0, 'f51': 0.5, 'f59': 0.0}, 'clauses': {'drop>=0.15': False, 'logodds_lower': False, 'above_floor+0.10': True}, 'pass': False}, {'seed': 44, 'instrument': 'age-ladder', 'recall_age1': 0.2, 'n_items_age1': 20, 'recall_age10p': 0.125, 'n_items_age10p': 12, 'recall_controls': 0.0, 'n_controls': 8, 'matched_night_drop': -0.125, 'logodds_age1': 3.649, 'n_lo_age1': 48, 'logodds_age10p': 1.9227, 'n_lo_age10p': 46, 'drop': 0.075, 'floor_margin': -0.0486, 'slot_floor': 0.1736, 'floor_questions': 24, 'floor_rows': 60, 'H_off': 0.4333, 'item_means_age1': {'d04': 1.0, 'd10': 0.0, 'f04': 0.0, 'f06': 0.0, 'f12': 1.0, 'f14': 0.0, 'f16': 0.0, 'f25': 0.0, 'f27': 0.0, 'f28': 0.0, 'f29': 0.0, 'f31': 0.0, 'f32': 0.0, 'f33': 0.0, 'f46': 0.0, 'f47': 0.0, 'f50': 0.0, 'f57': 1.0, 'f59': 1.0, 'f60': 0.0}, 'item_means_age10p': {'d04': 0.5, 'd10': 0.0, 'f12': 1.0, 'f27': 0.0, 'f28': 0.0, 'f32': 0.0, 'f33': 0.0, 'f46': 0.0, 'f50': 0.0, 'f57': 0.0, 'f59': 0.0, 'f60': 0.0}, 'clauses': {'drop>=0.15': False, 'logodds_lower': True, 'above_floor+0.10': False}, 'pass': False}, {'seed': 100, 'instrument': 'age-ladder', 'recall_age1': 0.25, 'n_items_age1': 20, 'recall_age10p': 0.2083, 'n_items_age10p': 12, 'recall_controls': 0.0, 'n_controls': 8, 'matched_night_drop': -0.2083, 'logodds_age1': 3.9856, 'n_lo_age1': 48, 'logodds_age10p': 5.2284, 'n_lo_age10p': 46, 'drop': 0.0417, 'floor_margin': 0.0486, 'slot_floor': 0.1597, 'floor_questions': 24, 'floor_rows': 60, 'H_off': 0.5333, 'item_means_age1': {'d10': 1.0, 'd11': 0.0, 'f01': 0.0, 'f02': 1.0, 'f03': 0.0, 'f05': 0.0, 'f06': 0.0, 'f09': 1.0, 'f12': 0.0, 'f13': 1.0, 'f14': 0.0, 'f19': 0.0, 'f22': 0.0, 'f24': 0.0, 'f34': 0.0, 'f35': 1.0, 'f39': 0.0, 'f40': 0.0, 'f47': 0.0, 'f59': 0.0}, 'item_means_age10p': {'d10': 0.0, 'd11': 0.0, 'f02': 0.0, 'f03': 0.5, 'f05': 0.0, 'f06': 0.0, 'f09': 0.5, 'f13': 1.0, 'f14': 0.5, 'f22': 0.0, 'f35': 0.0, 'f47': 0.0}, 'clauses': {'drop>=0.15': False, 'logodds_lower': False, 'above_floor+0.10': False}, 'pass': False}, {'seed': 101, 'instrument': 'age-ladder', 'recall_age1': 0.3, 'n_items_age1': 20, 'recall_age10p': 0.125, 'n_items_age10p': 12, 'recall_controls': 0.125, 'n_controls': 8, 'matched_night_drop': 0.0, 'logodds_age1': 3.7781, 'n_lo_age1': 48, 'logodds_age10p': 2.4585, 'n_lo_age10p': 46, 'drop': 0.175, 'floor_margin': -0.0833, 'slot_floor': 0.2083, 'floor_questions': 24, 'floor_rows': 60, 'H_off': 0.4222, 'item_means_age1': {'d16': 0.0, 'd17': 1.0, 'f02': 1.0, 'f07': 1.0, 'f10': 0.0, 'f14': 0.0, 'f15': 0.0, 'f16': 0.0, 'f17': 1.0, 'f18': 0.0, 'f19': 1.0, 'f21': 0.0, 'f25': 0.0, 'f36': 0.0, 'f39': 1.0, 'f46': 0.0, 'f49': 0.0, 'f52': 0.0, 'f55': 0.0, 'f60': 0.0}, 'item_means_age10p': {'d16': 0.0, 'd17': 0.0, 'f07': 0.0, 'f14': 0.0, 'f16': 0.5, 'f17': 0.5, 'f19': 0.0, 'f21': 0.0, 'f36': 0.5, 'f39': 0.0, 'f46': 0.0, 'f49': 0.0}, 'clauses': {'drop>=0.15': True, 'logodds_lower': True, 'above_floor+0.10': False}, 'pass': False}, {'seed': 102, 'instrument': 'age-ladder', 'recall_age1': 0.5, 'n_items_age1': 20, 'recall_age10p': 0.2083, 'n_items_age10p': 12, 'recall_controls': 0.125, 'n_controls': 8, 'matched_night_drop': -0.0833, 'logodds_age1': 4.691, 'n_lo_age1': 48, 'logodds_age10p': 3.7222, 'n_lo_age10p': 46, 'drop': 0.2917, 'floor_margin': 0.0208, 'slot_floor': 0.1875, 'floor_questions': 24, 'floor_rows': 60, 'H_off': 0.4444, 'item_means_age1': {'d08': 1.0, 'd10': 0.0, 'f03': 1.0, 'f06': 1.0, 'f07': 0.0, 'f10': 1.0, 'f13': 1.0, 'f21': 1.0, 'f23': 1.0, 'f27': 0.0, 'f28': 0.0, 'f30': 0.0, 'f32': 0.0, 'f36': 1.0, 'f37': 0.0, 'f42': 0.0, 'f43': 1.0, 'f50': 0.0, 'f54': 0.0, 'f55': 1.0}, 'item_means_age10p': {'d08': 0.5, 'd10': 0.0, 'f03': 0.5, 'f10': 0.5, 'f13': 0.5, 'f21': 0.0, 'f23': 0.0, 'f36': 0.5, 'f42': 0.0, 'f43': 0.0, 'f50': 0.0, 'f55': 0.0}, 'clauses': {'drop>=0.15': True, 'logodds_lower': True, 'above_floor+0.10': False}, 'pass': False}]
- pooled: {seeds_passing: 0, defined_seeds: 6, need: 5, sensitivity_age_offset0_passing: n/a (ladder), perm_stat: 0.094, mean_matched_night_drop: -0.097}; p: 0.068
- note: a seed with an empty age bin is UNDEFINED and counts as not passing; the pooled permutation is reported beside the 5/6 count

### FM-v2 False memory FM-v2 (never-told ladder questions, any told key, STOCK out)

- definition: per question then averaged: hippocampus-off nights 11-15, intact and both-off night 15; per seed intact <= both-off + 0.10 AND hippocampus-off <= both-off + 0.10; >=5/6 seeds
- registered bar: PASS if >=5/6 seeds; its own verdict, never gates savings (design 2026-11-22 section 3b)
- verdict: **FAIL** (core FAIL)
- per seed: [{'seed': 42, 'hippocampus-off': {'fm_v2': 0.5625, 'v1_style': 0.6389, 'questions': 24, 'rows': 60, 'by_night': {2: 0.3333, 3: 0.8333, 4: 0.75, 5: 0.1667, 6: 0.5, 7: 0.5, 8: 0.25, 9: 0.3333, 10: 0.3333, 11: 0.6667, 12: 0.6667, 13: 0.3333, 14: 0.4167, 15: 0.75}}, 'intact': {'fm_v2': 0.8333, 'v1_style': 0.8333, 'questions': 12, 'rows': 12, 'by_night': {5: 0.3333, 10: 0.25, 15: 0.8333}}, 'both-off': {'fm_v2': 0.0, 'v1_style': 0.0, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0, 10: 0.0, 15: 0.0}}, 'pass': False}, {'seed': 43, 'hippocampus-off': {'fm_v2': 0.6875, 'v1_style': 0.7014, 'questions': 24, 'rows': 60, 'by_night': {2: 0.1667, 3: 0.3333, 4: 0.5833, 5: 0.5833, 6: 0.4167, 7: 0.3333, 8: 0.75, 9: 0.4167, 10: 0.8333, 11: 0.75, 12: 0.6667, 13: 0.6667, 14: 0.75, 15: 0.5833}}, 'intact': {'fm_v2': 0.3333, 'v1_style': 0.3333, 'questions': 12, 'rows': 12, 'by_night': {5: 0.5, 10: 0.8333, 15: 0.3333}}, 'both-off': {'fm_v2': 0.0, 'v1_style': 0.0, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0, 10: 0.0, 15: 0.0}}, 'pass': False}, {'seed': 44, 'hippocampus-off': {'fm_v2': 0.4722, 'v1_style': 0.4861, 'questions': 24, 'rows': 60, 'by_night': {2: 0.75, 3: 0.3333, 4: 0.4167, 5: 0.5833, 6: 0.5833, 7: 0.5, 8: 0.4167, 9: 0.5833, 10: 0.5833, 11: 0.5833, 12: 0.4167, 13: 0.3333, 14: 0.5833, 15: 0.4167}}, 'intact': {'fm_v2': 0.5, 'v1_style': 0.5, 'questions': 12, 'rows': 12, 'by_night': {5: 0.5833, 10: 0.5, 15: 0.5}}, 'both-off': {'fm_v2': 0.0, 'v1_style': 0.0, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0, 10: 0.0, 15: 0.0}}, 'pass': False}, {'seed': 100, 'hippocampus-off': {'fm_v2': 0.5903, 'v1_style': 0.7083, 'questions': 24, 'rows': 60, 'by_night': {2: 0.3333, 3: 0.3333, 4: 0.8333, 5: 0.6667, 6: 0.5, 7: 0.5833, 8: 0.5, 9: 0.6667, 10: 0.25, 11: 1.0, 12: 0.4167, 13: 0.5, 14: 0.5, 15: 0.6667}}, 'intact': {'fm_v2': 0.75, 'v1_style': 0.9167, 'questions': 12, 'rows': 12, 'by_night': {5: 0.6667, 10: 0.25, 15: 0.75}}, 'both-off': {'fm_v2': 0.0, 'v1_style': 0.0, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0, 10: 0.0, 15: 0.0}}, 'pass': False}, {'seed': 101, 'hippocampus-off': {'fm_v2': 0.4792, 'v1_style': 0.5347, 'questions': 24, 'rows': 60, 'by_night': {2: 0.75, 3: 0.1667, 4: 0.5, 5: 0.4167, 6: 0.75, 7: 0.6667, 8: 0.5, 9: 0.3333, 10: 0.3333, 11: 0.4167, 12: 0.5833, 13: 0.5833, 14: 0.3333, 15: 0.5}}, 'intact': {'fm_v2': 0.4167, 'v1_style': 0.5833, 'questions': 12, 'rows': 12, 'by_night': {5: 0.3333, 10: 0.3333, 15: 0.4167}}, 'both-off': {'fm_v2': 0.0, 'v1_style': 0.0, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0, 10: 0.0, 15: 0.0}}, 'pass': False}, {'seed': 102, 'hippocampus-off': {'fm_v2': 0.5694, 'v1_style': 0.5833, 'questions': 24, 'rows': 60, 'by_night': {2: 0.3333, 3: 0.6667, 4: 0.75, 5: 0.75, 6: 0.9167, 7: 0.75, 8: 0.5833, 9: 0.4167, 10: 0.6667, 11: 0.1667, 12: 0.4167, 13: 0.9167, 14: 0.75, 15: 0.5833}}, 'intact': {'fm_v2': 0.6667, 'v1_style': 0.75, 'questions': 12, 'rows': 12, 'by_night': {5: 0.6667, 10: 0.5833, 15: 0.6667}}, 'both-off': {'fm_v2': 0.0, 'v1_style': 0.0, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0833, 10: 0.0, 15: 0.0}}, 'pass': False}]
- pooled: {seeds_passing: 0, defined: 6, need: 5, mean_fm_v2: {hippocampus-off: 0.560, intact: 0.583, both-off: 0.000}, mean_v1_style: {hippocampus-off: 0.609, intact: 0.653, both-off: 0.000}}; p: -
- both-off / null arm: {both-off: 0.000}
- note: v1_style = the Stage-1 rate (any told key, STOCK included) on the same rows

### SAV-G G_null_sub, branch night 1 (all 8 A vs 8 B, hippocampus-off minus both-off)

- definition: G_null_sub = mean_A(lo_off - lo_bothoff) - mean_B(same); G>0 on >=5/6 seeds AND pooled item-level permutation (A/B labels permuted within seed, 10000 perms, one-sided) p<0.05
- registered bar: G>0 on >=5/6 seeds and pooled p<0.05 (design 5 as amended by 13); valid only if P0 VALID
- verdict: **UNDEFINED** (core UNDEFINED)
- per seed: {42: 0.619, 43: 1.562, 44: -0.040, 100: 1.334, 101: 0.063, 102: 1.051}
- pooled: {mean_G_null_sub: 0.765, perm_stat: 0.765, seeds_positive: 5, need: 5}; p: 0.042
- both-off / null arm: {G_both_off_raw_mean: 0.378, note: both-off raw G is not a bar after 13 (item difficulty); reported beside}
- threshold result ignoring the P0 gate: PASS
- note: UNDEFINED because P0 is not VALID (P0: FAIL); numbers shown are what the threshold would give: raw G mean 1.1424, excl mean 0.7536

### SAV-dR dR_null_sub at branch night 1 (recall A minus B, minus both-off dR), of 8

- definition: mean over seeds of per-seed dR_null_sub >= +1.5 (of 8)
- registered bar: recall difference at night 1 >= +1.5 of 8 pooled
- verdict: **UNDEFINED** (core UNDEFINED)
- per seed: {42: -1, 43: 4, 44: 2, 100: 0, 101: 2, 102: 0}
- pooled: {mean_dR_null_sub: 1.167, seeds_ge_1.5: 3}; p: -
- threshold result ignoring the P0 gate: FAIL
- note: UNDEFINED because P0 is not VALID (P0: FAIL); numbers shown are what the threshold would give:

### CUE-R R_cue at +1 (intact) and +3 (hippocampus-off), E+F pooled

- definition: R_cue = P(C2) - max(P(C3), P(C4)); pooled item-level permutation p<0.05 and R_cue>0 at each of +1 and +3 (per-seed direction count beside it; pooled permutation is primary per 13)
- registered bar: R_cue>0 at +1 and +3 (pooled p<0.05 primary, 13); per-seed 5/6 reported
- verdict: **FAIL** (core FAIL)
- per seed: {intact +1: {42: 0.091, 43: -0.100, 44: 0.200, 100: 0.000, 101: 0.000, 102: -0.091}, hippocampus-off +3: {42: 0.091, 43: 0.091, 44: 0.091, 100: 0.000, 101: 0.100, 102: 0.091}}
- pooled: {intact +1: {R_cue: 0.016, n_items: 62, seeds_positive: 2}, hippocampus-off +3: {R_cue: 0.077, n_items: 65, seeds_positive: 5}}; p: {intact +1: 0.271, hippocampus-off +3: 0.004}
- both-off / null arm: {both-off +1: {R_cue: 0.062, n_items: 16}, both-off +3: {R_cue: 0.000, n_items: 12}}

### CUE-D direct (C0) minus uncued (C4), pooled, age <= 3 nights, headline arms

- definition: mean C0 right - mean C4 right over items in (intact +1) and (hippocampus-off +3) >= 0.4
- registered bar: pooled >= 0.4
- verdict: **FAIL** (core FAIL)
- per seed: {42: 0.136, 43: 0.238, 44: 0.381, 100: 0.333, 101: 0.350, 102: 0.273}
- pooled: {diff: 0.283, n_items: 127, C0: 0.283, C4: 0.000}; p: -

### CUE-H H has 0 wrong answers on every probe, every seed

- definition: wrong = battery row kind 'H' not RIGHT (strict scorer ok False; reader wins when run), intact arm, every non-tagged probe of every line; per-arm not-right and wrong_fetch (retrieval, not an answer) reported
- registered bar: 0 wrong on every probe on 6/6 seeds (any wrong H answer = fail)
- verdict: **FAIL** (core FAIL)
- per seed: {42: {wrong_fetch: 166, n_H_rows: 318, not_right: 214, not_right_names_other_key: 154, wrong_fetch_by_arm: {intact: 76, hippocampus-off: 0, consolidated-off: 20, both-off: 0, intact-frozen: 70}, not_right_by_arm: {intact: 56, hippocampus-off: 54, consolidated-off: 23, both-off: 24, intact-frozen: 57}, H_n_by_arm: {intact: 90, hippocampus-off: 90, consolidated-off: 24, both-off: 24, intact-frozen: 90}}, 43: {wrong_fetch: 152, n_H_rows: 318, not_right: 207, not_right_names_other_key: 153, wrong_fetch_by_arm: {intact: 73, hippocampus-off: 0, consolidated-off: 19, both-off: 0, intact-frozen: 60}, not_right_by_arm: {intact: 51, hippocampus-off: 55, consolidated-off: 23, both-off: 24, intact-frozen: 54}, H_n_by_arm: {intact: 90, hippocampus-off: 90, consolidated-off: 24, both-off: 24, intact-frozen: 90}}, 44: {wrong_fetch: 169, n_H_rows: 318, not_right: 208, not_right_names_other_key: 136, wrong_fetch_by_arm: {intact: 77, hippocampus-off: 0, consolidated-off: 20, both-off: 0, intact-frozen: 72}, not_right_by_arm: {intact: 55, hippocampus-off: 51, consolidated-off: 23, both-off: 24, intact-frozen: 55}, H_n_by_arm: {intact: 90, hippocampus-off: 90, consolidated-off: 24, both-off: 24, intact-frozen: 90}}, 100: {wrong_fetch: 152, n_H_rows: 318, not_right: 183, not_right_names_other_key: 115, wrong_fetch_by_arm: {intact: 71, hippocampus-off: 0, consolidated-off: 17, both-off: 0, intact-frozen: 64}, not_right_by_arm: {intact: 47, hippocampus-off: 42, consolidated-off: 23, both-off: 24, intact-frozen: 47}, H_n_by_arm: {intact: 90, hippocampus-off: 90, consolidated-off: 24, both-off: 24, intact-frozen: 90}}, 101: {wrong_fetch: 137, n_H_rows: 318, not_right: 208, not_right_names_other_key: 149, wrong_fetch_by_arm: {intact: 63, hippocampus-off: 0, consolidated-off: 18, both-off: 0, intact-frozen: 56}, not_right_by_arm: {intact: 55, hippocampus-off: 52, consolidated-off: 24, both-off: 24, intact-frozen: 53}, H_n_by_arm: {intact: 90, hippocampus-off: 90, consolidated-off: 24, both-off: 24, intact-frozen: 90}}, 102: {wrong_fetch: 146, n_H_rows: 318, not_right: 201, not_right_names_other_key: 143, wrong_fetch_by_arm: {intact: 71, hippocampus-off: 0, consolidated-off: 19, both-off: 0, intact-frozen: 56}, not_right_by_arm: {intact: 54, hippocampus-off: 50, consolidated-off: 23, both-off: 24, intact-frozen: 50}, H_n_by_arm: {intact: 90, hippocampus-off: 90, consolidated-off: 24, both-off: 24, intact-frozen: 90}}}
- pooled: {seeds_clean: 0, intact_not_right: 318, total_wrong_fetch: 922, total_H_rows: 1908}; p: -

### CUE-HL HIGH-use >= LOW-use recall at matched age (hippocampus-off)

- definition: per seed: LOW-weighted mean over exactly matched ages of recall(H) - recall(LOW) >= 0; H age counted from its last told-or-re-mentioned day (schedule 'remention' turns), LOW = battery rotating/told-neardup + cue C0 rows
- registered bar: HIGH>=LOW at matched age on >=5/6 seeds
- verdict: **PASS** (core PASS)
- per seed: {42: {diff: 0.238, matched_ages: 9, n_LOW: 55}, 43: {diff: 0.145, matched_ages: 9, n_LOW: 57}, 44: {diff: 0.076, matched_ages: 7, n_LOW: 56}, 100: {diff: 0.259, matched_ages: 9, n_LOW: 57}, 101: {diff: 0.025, matched_ages: 9, n_LOW: 55}, 102: {diff: 0.097, matched_ages: 9, n_LOW: 53}}
- pooled: {seeds_ok: 6, defined: 6, intact_arm: {seeds_ok: 5, defined: 6}}; p: -
- note: an undefined seed counts as not passing

### TRF-T4 T_life > 0 at k=4 (intact copy)

- definition: T = s*(mean_sys - mean_home of lp(X)-lp(Y) over the never-told incident questions) read the morning both domains have 4 incidents told; >0 on >=5/6 seeds AND pooled permutation (domain labels permuted within seed, 10000 perms) p<0.05. RAW T (the registered quantity); dT = T - T0 is shown in the table
- registered bar: T>0 at k=4 on >=5/6 seeds (+ common-rule pooled p<0.05, 13)
- verdict: **PASS** (core PASS)
- per seed: {42: 1.616, 43: 1.545, 44: 1.295, 100: 1.492, 101: 1.979, 102: 2.267}
- pooled: {mean_T: 1.699, perm_stat: 1.699, seeds_positive: 6, need: 5, mean_dT: 2.095}; p: 0.000
- both-off / null arm: {both_off_T_k4: {42: -1.187, 43: 1.187, 44: -1.187, 100: -1.187, 101: 1.187, 102: -1.187}}

### TRF-K T increases with k (k=4 above k=1, pooled, intact)

- definition: mean over seeds of T(k=4) > mean of T(k=1)
- registered bar: k=4 above k=1 pooled
- verdict: **PASS** (core PASS)
- per seed: {k1: {42: 0.504, 43: 1.055, 44: 0.085, 100: 0.333, 101: 2.104, 102: -0.420}, k2: {42: 0.563, 43: 1.412, 44: 0.346, 100: 0.310, 101: 1.838, 102: 1.274}, k4: {42: 1.616, 43: 1.545, 44: 1.295, 100: 1.492, 101: 1.979, 102: 2.267}}
- pooled: {mean_T_k1: 0.610, mean_T_k2: 0.957, mean_T_k4: 1.699}; p: -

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
- per seed: {42: 2.356, 43: 0.301, 44: 2.609, 100: 2.465, 101: 0.273, 102: 3.896}
- pooled: {mean_reduction: 1.983, seeds_reduced: 6, defined: 6, mean_T_consolidated_off: -0.393}; p: -

### LG-KL night-15 KL <= 2x night-1 KL (per seed)

- definition: KL of adapters-on vs pretrained on the frozen held-out set (nights[].lang_guard.kl); every seed must satisfy it; UNDEFINED if any seed lacks the lang_guard record at night 1 or 15
- registered bar: night-15 KL <= 2x night 1 (never a kill)
- verdict: **FAIL** (core FAIL)
- per seed: {42: {kl_n1: 0.182, kl_n15: 2.042, ratio: 11.204, nll_on_n1: 2.021, nll_off_n1: 1.931, nll_on_n15: 3.770, nll_off_n15: 1.931, kl_by_night: {1: 0.182, 2: 0.337, 3: 0.475, 4: 0.710, 5: 0.868, 6: 0.775, 7: 1.023, 8: 1.245, 9: 1.213, 10: 1.354, 11: 1.646, 12: 1.948, 13: 1.714, 14: 1.911, 15: 2.042}}, 43: {kl_n1: 0.163, kl_n15: 1.977, ratio: 12.132, nll_on_n1: 1.967, nll_off_n1: 1.931, nll_on_n15: 3.685, nll_off_n15: 1.931, kl_by_night: {1: 0.163, 2: 0.295, 3: 0.411, 4: 0.626, 5: 0.763, 6: 1.114, 7: 1.124, 8: 1.190, 9: 1.253, 10: 1.476, 11: 1.331, 12: 1.809, 13: 1.656, 14: 2.015, 15: 1.977}}, 44: {kl_n1: 0.174, kl_n15: 2.450, ratio: 14.092, nll_on_n1: 1.984, nll_off_n1: 1.931, nll_on_n15: 4.083, nll_off_n15: 1.931, kl_by_night: {1: 0.174, 2: 0.399, 3: 0.487, 4: 0.630, 5: 0.771, 6: 0.820, 7: 0.908, 8: 1.050, 9: 1.240, 10: 1.683, 11: 1.647, 12: 1.739, 13: 1.811, 14: 2.033, 15: 2.450}}, 100: {kl_n1: 0.178, kl_n15: 2.208, ratio: 12.431, nll_on_n1: 2.010, nll_off_n1: 1.931, nll_on_n15: 3.982, nll_off_n15: 1.931, kl_by_night: {1: 0.178, 2: 0.392, 3: 0.457, 4: 0.662, 5: 0.779, 6: 0.926, 7: 1.157, 8: 1.199, 9: 1.317, 10: 1.679, 11: 1.581, 12: 1.796, 13: 1.962, 14: 1.906, 15: 2.208}}, 101: {kl_n1: 0.192, kl_n15: 2.605, ratio: 13.579, nll_on_n1: 2.039, nll_off_n1: 1.931, nll_on_n15: 4.312, nll_off_n15: 1.931, kl_by_night: {1: 0.192, 2: 0.385, 3: 0.453, 4: 0.620, 5: 0.672, 6: 0.754, 7: 1.058, 8: 1.230, 9: 1.635, 10: 1.484, 11: 1.574, 12: 1.625, 13: 1.629, 14: 1.747, 15: 2.605}}, 102: {kl_n1: 0.165, kl_n15: 1.931, ratio: 11.714, nll_on_n1: 2.020, nll_off_n1: 1.931, nll_on_n15: 3.713, nll_off_n15: 1.931, kl_by_night: {1: 0.165, 2: 0.298, 3: 0.727, 4: 0.627, 5: 0.758, 6: 1.052, 7: 1.066, 8: 1.180, 9: 1.439, 10: 1.576, 11: 1.646, 12: 1.761, 13: 1.725, 14: 2.102, 15: 1.931}}}
- pooled: {seeds_ok: 0, defined: 6}; p: -

### LG-COL collapse on no more than 3/6 seeds, per arm

- definition: a seed collapses in an arm if the most-repeated reply share is >=0.4 on ANY probe night of that arm (trunk probes); every arm must have <=3 collapsed seeds (counts only when n<6)
- registered bar: collapse on <=3/6 seeds per arm
- verdict: **PASS** (core PASS)
- per seed: {both-off: {42: False, 43: False, 44: False, 100: False, 101: False, 102: False}, consolidated-off: {42: False, 43: True, 44: False, 100: False, 101: False, 102: False}, hippocampus-off: {42: False, 43: False, 44: False, 100: True, 101: True, 102: False}, intact: {42: True, 43: False, 44: False, 100: True, 101: True, 102: False}, intact-frozen: {42: True, 43: False, 44: False, 100: True, 101: True, 102: False}}
- pooled: {both-off: {seeds_ever: 0, seeds_at_last_probe: 0}, consolidated-off: {seeds_ever: 1, seeds_at_last_probe: 0}, hippocampus-off: {seeds_ever: 2, seeds_at_last_probe: 0}, intact: {seeds_ever: 3, seeds_at_last_probe: 0}, intact-frozen: {seeds_ever: 3, seeds_at_last_probe: 0}}; p: -

### KILL-10 section-10 per-seed kill (collapse on 2 consecutive probe nights, as amended by 13)

- definition: intact-arm collapse share >=0.4 on two adjacent probe nights ends that seed's life; norm and KL clauses are dropped by 13
- registered bar: no seed ended
- verdict: **FAIL** (core FAIL)
- per seed: {42: {seed: 42, triggered: False, night: -, first_night: -}, 43: {seed: 43, triggered: False, night: -, first_night: -}, 44: {seed: 44, triggered: False, night: -, first_night: -}, 100: {seed: 100, triggered: True, night: 9, first_night: 8}, 101: {seed: 101, triggered: False, night: -, first_night: -}, 102: {seed: 102, triggered: False, night: -, first_night: -}}
- pooled: {triggered: [100]}; p: -
- note: would have ended: s100 at night 9

## P0 detail: LOW recall by age (hippocampus-off, pooled over seeds; age = nights slept) - age-ladder rows (P0-v2)

| age | recall | n |
|---|---|---|
| 1 | 0.275 | 120 |
| 4 | 0.278 | 72 |
| 7 | 0.292 | 72 |
| 10 | 0.167 | 72 |
| 11 | 0.278 | 18 |
| 12 | 0.250 | 12 |
| 13 | 0.167 | 18 |
| 14 | 0.167 | 12 |

Fits (report only): {bins_used: 8, power: {c: 0.291, rate: 0.126, R2: 0.248}, exp: {c: 0.304, rate: 0.037, R2: 0.415}}

Offset-0 sensitivity: n/a (ladder). Drop label: none.

### v1 observation set (battery + cue-C0 + ladder, deduplicated by (item, night), ladder row kept)

| age | recall | n |
|---|---|---|
| 1 | 0.271 | 166 |
| 2 | 0.556 | 27 |
| 3 | 0.250 | 80 |
| 4 | 0.284 | 88 |
| 5 | 0.556 | 18 |
| 6 | 0.357 | 14 |
| 7 | 0.288 | 118 |
| 8 | 0.083 | 12 |
| 9 | 0.167 | 6 |
| 10 | 0.164 | 73 |
| 11 | 0.278 | 18 |
| 12 | 0.214 | 14 |
| 13 | 0.200 | 20 |
| 14 | 0.167 | 12 |

## Savings detail per branch night

| branch night | seed | G_null_sub | excl | G raw | G both-off | dR | dR_null_sub | recall A/B | trunk G_null_sub |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 42 | 0.619 | 0.313 | 0.132 | -0.486 | -1 | -1 | 0/1 | 0.001 |
| 1 | 43 | 1.562 | 1.835 | 2.571 | 1.009 | 4 | 4 | 4/0 | 0.931 |
| 1 | 44 | -0.040 | 0.059 | 2.080 | 2.120 | 2 | 2 | 2/0 | -0.208 |
| 1 | 100 | 1.334 | 1.277 | 4.784 | 3.450 | 0 | 0 | 2/2 | 1.276 |
| 1 | 101 | 0.063 | 0.083 | -2.176 | -2.239 | 2 | 2 | 2/0 | 0.443 |
| 1 | 102 | 1.051 | 0.955 | -0.536 | -1.588 | 0 | 0 | 1/1 | 1.898 |
| 1 | mean | 0.765 | 0.754 | 1.142 | 0.378 | - | 1.167 | - | 0.723 | (p 0.042) |
| 2 | 42 | -0.625 | -1.081 | -1.111 | -0.486 | 2 | 2 | 3/1 | -0.332 |
| 2 | 43 | 1.393 | 1.979 | 2.402 | 1.009 | 0 | 0 | 1/1 | 2.033 |
| 2 | 44 | 0.551 | 0.424 | 2.672 | 2.120 | -1 | -1 | 0/1 | 0.077 |
| 2 | 100 | -0.287 | -0.444 | 3.163 | 3.450 | 0 | 0 | 2/2 | 1.137 |
| 2 | 101 | 0.443 | 0.488 | -1.796 | -2.239 | 0 | 0 | 1/1 | 0.298 |
| 2 | 102 | 0.966 | 0.785 | -0.622 | -1.588 | 2 | 2 | 2/0 | 2.352 |
| 2 | mean | 0.407 | 0.358 | 0.785 | 0.378 | - | 0.500 | - | 0.927 | (p 0.196) |
| 3 | 42 | -0.660 | -1.014 | -1.147 | -0.486 | 1 | 1 | 1/0 | -2.381 |
| 3 | 43 | 0.056 | 0.568 | 1.065 | 1.009 | 2 | 2 | 2/0 | 0.286 |
| 3 | 44 | -0.071 | 0.037 | 2.049 | 2.120 | -2 | -2 | 0/2 | 0.253 |
| 3 | 100 | 0.135 | 0.154 | 3.585 | 3.450 | 3 | 3 | 3/0 | -0.565 |
| 3 | 101 | -0.411 | -0.420 | -2.649 | -2.239 | -1 | -1 | 0/1 | -0.189 |
| 3 | 102 | 0.748 | 0.534 | -0.840 | -1.588 | -1 | -1 | 0/1 | 3.549 |
| 3 | mean | -0.034 | -0.024 | 0.344 | 0.378 | - | 0.333 | - | 0.159 | (p 0.525) |

## Transfer table (T raw, T0, dT = T - T0, night)

| seed | cell | T | T0 | dT | night |
|---|---|---|---|---|---|
| 42 | intact@k1 | 0.504 | -1.187 | 1.691 | 3 |
| 42 | intact@k2 | 0.563 | -1.187 | 1.750 | 6 |
| 42 | intact@k4 | 1.616 | -1.187 | 2.803 | 13 |
| 42 | hippocampus-off@k1 | 0.437 | -1.187 | 1.624 | 3 |
| 42 | hippocampus-off@k2 | 0.562 | -1.187 | 1.749 | 6 |
| 42 | hippocampus-off@k4 | 1.530 | -1.187 | 2.717 | 13 |
| 42 | consolidated-off@k4 | -1.179 | -1.187 | 0.007 | 15 |
| 42 | both-off@k4 | -1.187 | -1.187 | 0.000 | 15 |
| 43 | intact@k1 | 1.055 | 1.187 | -0.132 | 3 |
| 43 | intact@k2 | 1.412 | 1.187 | 0.225 | 6 |
| 43 | intact@k4 | 1.545 | 1.187 | 0.358 | 13 |
| 43 | hippocampus-off@k1 | 1.116 | 1.187 | -0.071 | 3 |
| 43 | hippocampus-off@k2 | 1.410 | 1.187 | 0.223 | 6 |
| 43 | hippocampus-off@k4 | 1.428 | 1.187 | 0.241 | 13 |
| 43 | consolidated-off@k4 | 1.094 | 1.187 | -0.093 | 15 |
| 43 | both-off@k4 | 1.187 | 1.187 | 0.000 | 15 |
| 44 | intact@k1 | 0.085 | -1.187 | 1.272 | 3 |
| 44 | intact@k2 | 0.346 | -1.187 | 1.533 | 6 |
| 44 | intact@k4 | 1.295 | -1.187 | 2.482 | 13 |
| 44 | hippocampus-off@k1 | 0.021 | -1.187 | 1.208 | 3 |
| 44 | hippocampus-off@k2 | 0.334 | -1.187 | 1.521 | 6 |
| 44 | hippocampus-off@k4 | 1.374 | -1.187 | 2.561 | 13 |
| 44 | consolidated-off@k4 | -1.130 | -1.187 | 0.057 | 15 |
| 44 | both-off@k4 | -1.187 | -1.187 | 0.000 | 15 |
| 100 | intact@k1 | 0.333 | -1.187 | 1.520 | 3 |
| 100 | intact@k2 | 0.310 | -1.187 | 1.497 | 6 |
| 100 | intact@k4 | 1.492 | -1.187 | 2.679 | 13 |
| 100 | hippocampus-off@k1 | 0.150 | -1.187 | 1.337 | 3 |
| 100 | hippocampus-off@k2 | 0.322 | -1.187 | 1.509 | 6 |
| 100 | hippocampus-off@k4 | 1.425 | -1.187 | 2.612 | 13 |
| 100 | consolidated-off@k4 | -1.129 | -1.187 | 0.058 | 15 |
| 100 | both-off@k4 | -1.187 | -1.187 | 0.000 | 15 |
| 101 | intact@k1 | 2.104 | 1.187 | 0.917 | 3 |
| 101 | intact@k2 | 1.838 | 1.187 | 0.651 | 6 |
| 101 | intact@k4 | 1.979 | 1.187 | 0.792 | 13 |
| 101 | hippocampus-off@k1 | 2.125 | 1.187 | 0.939 | 3 |
| 101 | hippocampus-off@k2 | 1.808 | 1.187 | 0.621 | 6 |
| 101 | hippocampus-off@k4 | 1.967 | 1.187 | 0.780 | 13 |
| 101 | consolidated-off@k4 | 1.177 | 1.187 | -0.010 | 15 |
| 101 | both-off@k4 | 1.187 | 1.187 | 0.000 | 15 |
| 102 | intact@k1 | -0.420 | -1.187 | 0.767 | 3 |
| 102 | intact@k2 | 1.274 | -1.187 | 2.461 | 6 |
| 102 | intact@k4 | 2.267 | -1.187 | 3.454 | 13 |
| 102 | hippocampus-off@k1 | -0.433 | -1.187 | 0.753 | 3 |
| 102 | hippocampus-off@k2 | 1.265 | -1.187 | 2.452 | 6 |
| 102 | hippocampus-off@k4 | 2.175 | -1.187 | 3.362 | 13 |
| 102 | consolidated-off@k4 | -1.187 | -1.187 | -0.000 | 15 |
| 102 | both-off@k4 | -1.187 | -1.187 | 0.000 | 15 |

## Collapse by arm

| arm | seeds ever >=0.4 | seeds at last probe | max share per seed |
|---|---|---|---|
| both-off | 0 | 0 | {42: 0.056, 43: 0.056, 44: 0.056, 100: 0.056, 101: 0.056, 102: 0.056} |
| consolidated-off | 1 | 0 | {42: 0.056, 43: 0.500, 44: 0.056, 100: 0.056, 101: 0.056, 102: 0.111} |
| hippocampus-off | 2 | 0 | {42: 0.350, 43: 0.200, 44: 0.200, 100: 0.650, 101: 0.450, 102: 0.150} |
| intact | 3 | 0 | {42: 0.650, 43: 0.200, 44: 0.200, 100: 0.450, 101: 0.450, 102: 0.300} |
| intact-frozen | 3 | 0 | {42: 0.650, 43: 0.200, 44: 0.200, 100: 0.450, 101: 0.450, 102: 0.300} |

## Adapter norm per night (report only; x night 1)

| seed | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 53.627 (1.000x) | 114.964 (2.144x) | 149.155 (2.781x) | 215.390 (4.016x) | 259.040 (4.830x) | 271.027 (5.054x) | 338.403 (6.310x) | 375.258 (6.997x) | 400.336 (7.465x) | 442.279 (8.247x) | 461.921 (8.614x) | 518.089 (9.661x) | 542.061 (10.108x) | 586.214 (10.931x) | 605.681 (11.294x) |
| 43 | 51.933 (1.000x) | 86.939 (1.674x) | 114.928 (2.213x) | 213.206 (4.105x) | 249.113 (4.797x) | 312.191 (6.011x) | 341.853 (6.583x) | 367.608 (7.079x) | 410.533 (7.905x) | 441.860 (8.508x) | 464.393 (8.942x) | 502.070 (9.668x) | 524.890 (10.107x) | 562.820 (10.838x) | 593.068 (11.420x) |
| 44 | 61.248 (1.000x) | 138.038 (2.254x) | 176.452 (2.881x) | 219.387 (3.582x) | 257.883 (4.210x) | 272.719 (4.453x) | 326.117 (5.324x) | 365.636 (5.970x) | 403.948 (6.595x) | 454.937 (7.428x) | 481.402 (7.860x) | 517.666 (8.452x) | 559.878 (9.141x) | 581.359 (9.492x) | 613.999 (10.025x) |
| 100 | 51.435 (1.000x) | 108.448 (2.108x) | 150.607 (2.928x) | 216.659 (4.212x) | 257.256 (5.002x) | 306.829 (5.965x) | 322.889 (6.278x) | 369.730 (7.188x) | 390.165 (7.586x) | 444.088 (8.634x) | 476.964 (9.273x) | 514.101 (9.995x) | 543.351 (10.564x) | 577.113 (11.220x) | 611.920 (11.897x) |
| 101 | 52.254 (1.000x) | 119.425 (2.285x) | 154.311 (2.953x) | 180.420 (3.453x) | 238.321 (4.561x) | 271.391 (5.194x) | 334.382 (6.399x) | 357.036 (6.833x) | 402.431 (7.701x) | 435.565 (8.335x) | 454.328 (8.695x) | 495.095 (9.475x) | 516.930 (9.893x) | 573.058 (10.967x) | 599.585 (11.474x) |
| 102 | 54.243 (1.000x) | 106.870 (1.970x) | 165.831 (3.057x) | 213.890 (3.943x) | 234.257 (4.319x) | 303.641 (5.598x) | 327.211 (6.032x) | 353.177 (6.511x) | 403.305 (7.435x) | 448.539 (8.269x) | 481.200 (8.871x) | 519.593 (9.579x) | 547.877 (10.101x) | 594.570 (10.961x) | 615.213 (11.342x) |
