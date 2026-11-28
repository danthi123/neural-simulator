# Life bars (6 seeds: [42, 43, 44, 100, 101, 102])

_Permutation tests: 10000 perms, numpy default_rng(20261121), one-sided. Verdict label is `DEV (n seeds)` when n<6; `core` is the threshold result (5/6 applied as ceil(5n/6)) shown for logic checking only._

## Verdicts

| id | bar | verdict | core | pooled | p |
|---|---|---|---|---|---|
| P0 | Forgetting precondition P0-v2 (age ladder, hippocampus-off, LOW items) | FAIL | FAIL | {seeds_passing: 0, defined_seeds: 6, need: 5, sensitivity_age_offset0_passing: n/a (ladder), perm_stat: 0.163, mean_matched_night_drop: -0.000} | 0.003 |
| FM-v2 | False memory FM-v2 (never-told ladder questions, any told key, STOCK out) | FAIL | FAIL | {seeds_passing: 0, defined: 6, need: 5, mean_fm_v2: {hippocampus-off: 0.508, intact: 0.458, both-off: 0.000}, mean_v1_style: {hippocampus-off: 0.608, intact: 0.500, both-off: 0.000}} | - |
| SAV-G | G_null_sub, branch night 1 (all 8 A vs 8 B, hippocampus-off minus both-off) | UNDEFINED | UNDEFINED | {mean_G_null_sub: 0.007, perm_stat: 0.007, seeds_positive: 3, need: 5} | 0.501 |
| SAV-dR | dR_null_sub at branch night 1 (recall A minus B, minus both-off dR), of 8 | UNDEFINED | UNDEFINED | {mean_dR_null_sub: 0.000, seeds_ge_1.5: 1} | - |
| CUE-R | R_cue at +1 (intact) and +3 (hippocampus-off), E+F pooled | FAIL | FAIL | {intact +1: {R_cue: 0.048, n_items: 62, seeds_positive: 2}, hippocampus-off +3: {R_cue: -0.015, n_items: 65, seeds_positive: 1}} | {intact +1: 0.047, hippocampus-off +3: 0.702} |
| CUE-D | direct (C0) minus uncued (C4), pooled, age <= 3 nights, headline arms | FAIL | FAIL | {diff: 0.165, n_items: 127, C0: 0.165, C4: 0.000} | - |
| CUE-H | H has 0 wrong answers on every probe, every seed | FAIL | FAIL | {seeds_clean: 0, intact_not_right: 326, total_wrong_fetch: 922, total_H_rows: 1908} | - |
| CUE-HL | HIGH-use >= LOW-use recall at matched age (hippocampus-off) | PASS | PASS | {seeds_ok: 6, defined: 6, intact_arm: {seeds_ok: 6, defined: 6}} | - |
| TRF-T4 | T_life > 0 at k=4 (intact copy) | PASS | PASS | {mean_T: 1.207, perm_stat: 1.207, seeds_positive: 6, need: 5, mean_dT: 1.602} | 0.000 |
| TRF-K | T increases with k (k=4 above k=1, pooled, intact) | PASS | PASS | {mean_T_k1: 1.029, mean_T_k2: 0.920, mean_T_k4: 1.207} | - |
| TRF-B0 | both-off T about 0 at k=4 | PASS | PASS | {mean_T: -0.396, se: 0.500} | - |
| TRF-N0 | L-nosleep T about 0 at k=4 | UNDEFINED | UNDEFINED | - | - |
| TRF-C | consolidated-off reduces T at k=4 | PASS | PASS | {mean_reduction: 1.648, seeds_reduced: 5, defined: 6, mean_T_consolidated_off: -0.393} | - |
| LG-KL | night-15 KL <= 2x night-1 KL (per seed) | FAIL | FAIL | {seeds_ok: 0, defined: 6} | - |
| LG-COL | collapse on no more than 3/6 seeds, per arm | PASS | PASS | {both-off: {seeds_ever: 0, seeds_at_last_probe: 0}, consolidated-off: {seeds_ever: 2, seeds_at_last_probe: 0}, hippocampus-off: {seeds_ever: 3, seeds_at_last_probe: 0}, intact: {seeds_ever: 3, seeds_at_last_probe: 0}, intact-frozen: {seeds_ever: 3, seeds_at_last_probe: 0}} | - |
| KILL-10 | section-10 per-seed kill (collapse on 2 consecutive probe nights, as amended by 13) | PASS | PASS | {triggered: []} | - |

### P0 Forgetting precondition P0-v2 (age ladder, hippocampus-off, LOW items)

- definition: per seed: item-weighted ladder recall(age 1: 12 ladder + 8 matched-night controls) - recall(age>=10) >= 0.15 AND mean log-odds(age>=10) < log-odds(age 1) (span rows) AND recall(age>=10) - slot-matched never-told floor (nights 11-15, per question) >= 0.10; VALID if >=5/6 seeds
- registered bar: VALID if >=5/6 seeds pass; else savings UNDEFINED (design 2026-11-22 section 3)
- verdict: **FAIL** (core FAIL)
- per seed: [{'seed': 42, 'instrument': 'age-ladder', 'recall_age1': 0.4, 'n_items_age1': 20, 'recall_age10p': 0.25, 'n_items_age10p': 12, 'recall_controls': 0.375, 'n_controls': 8, 'matched_night_drop': 0.125, 'logodds_age1': 4.0219, 'n_lo_age1': 48, 'logodds_age10p': 4.3326, 'n_lo_age10p': 46, 'drop': 0.15, 'floor_margin': 0.1181, 'slot_floor': 0.1319, 'floor_questions': 24, 'floor_rows': 60, 'H_off': 0.4, 'item_means_age1': {'d08': 1.0, 'd14': 1.0, 'f01': 0.0, 'f02': 1.0, 'f03': 0.0, 'f04': 0.0, 'f06': 0.0, 'f08': 0.0, 'f09': 1.0, 'f10': 0.0, 'f12': 1.0, 'f13': 0.0, 'f17': 0.0, 'f19': 0.0, 'f26': 1.0, 'f28': 0.0, 'f29': 1.0, 'f34': 1.0, 'f49': 0.0, 'f50': 0.0}, 'item_means_age10p': {'d08': 0.5, 'd14': 0.0, 'f01': 0.0, 'f04': 1.0, 'f06': 0.5, 'f10': 0.0, 'f12': 0.0, 'f17': 0.5, 'f26': 0.0, 'f34': 0.5, 'f49': 0.0, 'f50': 0.0}, 'clauses': {'drop>=0.15': True, 'logodds_lower': False, 'above_floor+0.10': True}, 'pass': False}, {'seed': 43, 'instrument': 'age-ladder', 'recall_age1': 0.25, 'n_items_age1': 20, 'recall_age10p': 0.0417, 'n_items_age10p': 12, 'recall_controls': 0.0, 'n_controls': 8, 'matched_night_drop': -0.0417, 'logodds_age1': 3.7352, 'n_lo_age1': 48, 'logodds_age10p': 3.7857, 'n_lo_age10p': 46, 'drop': 0.2083, 'floor_margin': -0.1736, 'slot_floor': 0.2153, 'floor_questions': 24, 'floor_rows': 60, 'H_off': 0.5333, 'item_means_age1': {'d07': 0.0, 'd11': 0.0, 'f04': 0.0, 'f05': 0.0, 'f08': 0.0, 'f11': 0.0, 'f14': 0.0, 'f15': 0.0, 'f17': 1.0, 'f18': 0.0, 'f21': 1.0, 'f22': 1.0, 'f34': 1.0, 'f40': 0.0, 'f41': 0.0, 'f44': 0.0, 'f51': 0.0, 'f54': 0.0, 'f55': 0.0, 'f59': 1.0}, 'item_means_age10p': {'d07': 0.0, 'd11': 0.0, 'f08': 0.0, 'f14': 0.5, 'f17': 0.0, 'f21': 0.0, 'f22': 0.0, 'f34': 0.0, 'f40': 0.0, 'f44': 0.0, 'f51': 0.0, 'f59': 0.0}, 'clauses': {'drop>=0.15': True, 'logodds_lower': False, 'above_floor+0.10': False}, 'pass': False}, {'seed': 44, 'instrument': 'age-ladder', 'recall_age1': 0.35, 'n_items_age1': 20, 'recall_age10p': 0.0, 'n_items_age10p': 12, 'recall_controls': 0.125, 'n_controls': 8, 'matched_night_drop': 0.125, 'logodds_age1': 3.5324, 'n_lo_age1': 48, 'logodds_age10p': 1.8915, 'n_lo_age10p': 46, 'drop': 0.35, 'floor_margin': -0.1667, 'slot_floor': 0.1667, 'floor_questions': 24, 'floor_rows': 60, 'H_off': 0.4222, 'item_means_age1': {'d04': 1.0, 'd10': 0.0, 'f04': 0.0, 'f06': 0.0, 'f12': 1.0, 'f14': 1.0, 'f16': 0.0, 'f25': 0.0, 'f27': 1.0, 'f28': 1.0, 'f29': 0.0, 'f31': 0.0, 'f32': 0.0, 'f33': 1.0, 'f46': 0.0, 'f47': 0.0, 'f50': 0.0, 'f57': 1.0, 'f59': 0.0, 'f60': 0.0}, 'item_means_age10p': {'d04': 0.0, 'd10': 0.0, 'f12': 0.0, 'f27': 0.0, 'f28': 0.0, 'f32': 0.0, 'f33': 0.0, 'f46': 0.0, 'f50': 0.0, 'f57': 0.0, 'f59': 0.0, 'f60': 0.0}, 'clauses': {'drop>=0.15': True, 'logodds_lower': True, 'above_floor+0.10': False}, 'pass': False}, {'seed': 100, 'instrument': 'age-ladder', 'recall_age1': 0.2, 'n_items_age1': 20, 'recall_age10p': 0.0833, 'n_items_age10p': 12, 'recall_controls': 0.0, 'n_controls': 8, 'matched_night_drop': -0.0833, 'logodds_age1': 3.3278, 'n_lo_age1': 48, 'logodds_age10p': 5.199, 'n_lo_age10p': 46, 'drop': 0.1167, 'floor_margin': 0.0278, 'slot_floor': 0.0556, 'floor_questions': 24, 'floor_rows': 60, 'H_off': 0.3889, 'item_means_age1': {'d10': 0.0, 'd11': 0.0, 'f01': 0.0, 'f02': 1.0, 'f03': 0.0, 'f05': 0.0, 'f06': 0.0, 'f09': 0.0, 'f12': 0.0, 'f13': 1.0, 'f14': 1.0, 'f19': 0.0, 'f22': 1.0, 'f24': 0.0, 'f34': 0.0, 'f35': 0.0, 'f39': 0.0, 'f40': 0.0, 'f47': 0.0, 'f59': 0.0}, 'item_means_age10p': {'d10': 0.0, 'd11': 0.0, 'f02': 0.0, 'f03': 0.0, 'f05': 0.0, 'f06': 0.5, 'f09': 0.5, 'f13': 0.0, 'f14': 0.0, 'f22': 0.0, 'f35': 0.0, 'f47': 0.0}, 'clauses': {'drop>=0.15': False, 'logodds_lower': False, 'above_floor+0.10': False}, 'pass': False}, {'seed': 101, 'instrument': 'age-ladder', 'recall_age1': 0.15, 'n_items_age1': 20, 'recall_age10p': 0.0833, 'n_items_age10p': 12, 'recall_controls': 0.0, 'n_controls': 8, 'matched_night_drop': -0.0833, 'logodds_age1': 3.6887, 'n_lo_age1': 48, 'logodds_age10p': 2.0673, 'n_lo_age10p': 46, 'drop': 0.0667, 'floor_margin': -0.0625, 'slot_floor': 0.1458, 'floor_questions': 24, 'floor_rows': 60, 'H_off': 0.3889, 'item_means_age1': {'d16': 1.0, 'd17': 0.0, 'f02': 0.0, 'f07': 1.0, 'f10': 0.0, 'f14': 0.0, 'f15': 0.0, 'f16': 1.0, 'f17': 0.0, 'f18': 0.0, 'f19': 0.0, 'f21': 0.0, 'f25': 0.0, 'f36': 0.0, 'f39': 0.0, 'f46': 0.0, 'f49': 0.0, 'f52': 0.0, 'f55': 0.0, 'f60': 0.0}, 'item_means_age10p': {'d16': 0.0, 'd17': 0.0, 'f07': 0.0, 'f14': 0.0, 'f16': 0.0, 'f17': 0.0, 'f19': 0.0, 'f21': 0.0, 'f36': 0.0, 'f39': 0.0, 'f46': 0.5, 'f49': 0.5}, 'clauses': {'drop>=0.15': False, 'logodds_lower': True, 'above_floor+0.10': False}, 'pass': False}, {'seed': 102, 'instrument': 'age-ladder', 'recall_age1': 0.25, 'n_items_age1': 20, 'recall_age10p': 0.1667, 'n_items_age10p': 12, 'recall_controls': 0.125, 'n_controls': 8, 'matched_night_drop': -0.0417, 'logodds_age1': 4.2362, 'n_lo_age1': 48, 'logodds_age10p': 3.8654, 'n_lo_age10p': 46, 'drop': 0.0833, 'floor_margin': -0.0417, 'slot_floor': 0.2083, 'floor_questions': 24, 'floor_rows': 60, 'H_off': 0.4444, 'item_means_age1': {'d08': 0.0, 'd10': 0.0, 'f03': 0.0, 'f06': 0.0, 'f07': 1.0, 'f10': 0.0, 'f13': 1.0, 'f21': 1.0, 'f23': 0.0, 'f27': 0.0, 'f28': 0.0, 'f30': 0.0, 'f32': 0.0, 'f36': 0.0, 'f37': 0.0, 'f42': 1.0, 'f43': 0.0, 'f50': 0.0, 'f54': 0.0, 'f55': 1.0}, 'item_means_age10p': {'d08': 0.0, 'd10': 0.0, 'f03': 0.0, 'f10': 0.0, 'f13': 0.5, 'f21': 0.0, 'f23': 0.5, 'f36': 0.0, 'f42': 1.0, 'f43': 0.0, 'f50': 0.0, 'f55': 0.0}, 'clauses': {'drop>=0.15': False, 'logodds_lower': True, 'above_floor+0.10': False}, 'pass': False}]
- pooled: {seeds_passing: 0, defined_seeds: 6, need: 5, sensitivity_age_offset0_passing: n/a (ladder), perm_stat: 0.163, mean_matched_night_drop: -0.000}; p: 0.003
- note: a seed with an empty age bin is UNDEFINED and counts as not passing; the pooled permutation is reported beside the 5/6 count; drop labelled night-confounded

### FM-v2 False memory FM-v2 (never-told ladder questions, any told key, STOCK out)

- definition: per question then averaged: hippocampus-off nights 11-15, intact and both-off night 15; per seed intact <= both-off + 0.10 AND hippocampus-off <= both-off + 0.10; >=5/6 seeds
- registered bar: PASS if >=5/6 seeds; its own verdict, never gates savings (design 2026-11-22 section 3b)
- verdict: **FAIL** (core FAIL)
- per seed: [{'seed': 42, 'hippocampus-off': {'fm_v2': 0.5764, 'v1_style': 0.6528, 'questions': 24, 'rows': 60, 'by_night': {2: 0.5833, 3: 0.6667, 4: 0.5, 5: 0.6667, 6: 0.1667, 7: 0.5, 8: 0.8333, 9: 0.3333, 10: 0.0, 11: 0.5, 12: 0.75, 13: 0.5, 14: 0.5, 15: 0.5833}}, 'intact': {'fm_v2': 0.5833, 'v1_style': 0.5833, 'questions': 12, 'rows': 12, 'by_night': {5: 0.75, 10: 0.0833, 15: 0.5833}}, 'both-off': {'fm_v2': 0.0, 'v1_style': 0.0, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0, 10: 0.0, 15: 0.0}}, 'pass': False}, {'seed': 43, 'hippocampus-off': {'fm_v2': 0.625, 'v1_style': 0.6875, 'questions': 24, 'rows': 60, 'by_night': {2: 0.4167, 3: 0.5, 4: 0.5833, 5: 0.25, 6: 0.5833, 7: 0.5833, 8: 0.75, 9: 0.5833, 10: 0.5, 11: 0.8333, 12: 0.4167, 13: 0.75, 14: 0.5833, 15: 0.6667}}, 'intact': {'fm_v2': 0.6667, 'v1_style': 0.6667, 'questions': 12, 'rows': 12, 'by_night': {5: 0.3333, 10: 0.25, 15: 0.6667}}, 'both-off': {'fm_v2': 0.0, 'v1_style': 0.0, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0, 10: 0.0, 15: 0.0}}, 'pass': False}, {'seed': 44, 'hippocampus-off': {'fm_v2': 0.4722, 'v1_style': 0.5347, 'questions': 24, 'rows': 60, 'by_night': {2: 0.75, 3: 0.1667, 4: 0.5, 5: 0.4167, 6: 0.25, 7: 0.1667, 8: 0.6667, 9: 0.5, 10: 0.3333, 11: 0.3333, 12: 0.5833, 13: 0.4167, 14: 0.75, 15: 0.0833}}, 'intact': {'fm_v2': 0.0833, 'v1_style': 0.0833, 'questions': 12, 'rows': 12, 'by_night': {5: 0.4167, 10: 0.3333, 15: 0.0833}}, 'both-off': {'fm_v2': 0.0, 'v1_style': 0.0, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0, 10: 0.0, 15: 0.0}}, 'pass': False}, {'seed': 100, 'hippocampus-off': {'fm_v2': 0.3056, 'v1_style': 0.4792, 'questions': 24, 'rows': 60, 'by_night': {2: 0.5833, 3: 0.0, 4: 0.6667, 5: 0.5, 6: 0.5833, 7: 0.3333, 8: 0.5833, 9: 0.0833, 10: 0.25, 11: 0.25, 12: 0.4167, 13: 0.1667, 14: 0.4167, 15: 0.1667}}, 'intact': {'fm_v2': 0.1667, 'v1_style': 0.4167, 'questions': 12, 'rows': 12, 'by_night': {5: 0.5, 10: 0.3333, 15: 0.1667}}, 'both-off': {'fm_v2': 0.0, 'v1_style': 0.0, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0, 10: 0.0, 15: 0.0}}, 'pass': False}, {'seed': 101, 'hippocampus-off': {'fm_v2': 0.5278, 'v1_style': 0.625, 'questions': 24, 'rows': 60, 'by_night': {2: 0.5833, 3: 0.3333, 4: 0.5833, 5: 0.8333, 6: 0.5833, 7: 0.3333, 8: 0.5833, 9: 0.5833, 10: 0.5833, 11: 0.4167, 12: 0.3333, 13: 0.75, 14: 0.6667, 15: 0.5}}, 'intact': {'fm_v2': 0.5, 'v1_style': 0.5, 'questions': 12, 'rows': 12, 'by_night': {5: 0.8333, 10: 0.5833, 15: 0.5}}, 'both-off': {'fm_v2': 0.0, 'v1_style': 0.0, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0, 10: 0.0, 15: 0.0}}, 'pass': False}, {'seed': 102, 'hippocampus-off': {'fm_v2': 0.5417, 'v1_style': 0.6667, 'questions': 24, 'rows': 60, 'by_night': {2: 0.5, 3: 0.75, 4: 0.5, 5: 0.5833, 6: 0.1667, 7: 0.3333, 8: 0.4167, 9: 0.5833, 10: 0.8333, 11: 0.6667, 12: 0.6667, 13: 0.25, 14: 0.3333, 15: 0.8333}}, 'intact': {'fm_v2': 0.75, 'v1_style': 0.75, 'questions': 12, 'rows': 12, 'by_night': {5: 0.6667, 10: 0.8333, 15: 0.75}}, 'both-off': {'fm_v2': 0.0, 'v1_style': 0.0, 'questions': 12, 'rows': 12, 'by_night': {5: 0.0833, 10: 0.0, 15: 0.0}}, 'pass': False}]
- pooled: {seeds_passing: 0, defined: 6, need: 5, mean_fm_v2: {hippocampus-off: 0.508, intact: 0.458, both-off: 0.000}, mean_v1_style: {hippocampus-off: 0.608, intact: 0.500, both-off: 0.000}}; p: -
- both-off / null arm: {both-off: 0.000}
- note: v1_style = the Stage-1 rate (any told key, STOCK included) on the same rows

### SAV-G G_null_sub, branch night 1 (all 8 A vs 8 B, hippocampus-off minus both-off)

- definition: G_null_sub = mean_A(lo_off - lo_bothoff) - mean_B(same); G>0 on >=5/6 seeds AND pooled item-level permutation (A/B labels permuted within seed, 10000 perms, one-sided) p<0.05
- registered bar: G>0 on >=5/6 seeds and pooled p<0.05 (design 5 as amended by 13); valid only if P0 VALID
- verdict: **UNDEFINED** (core UNDEFINED)
- per seed: {42: 0.524, 43: -0.026, 44: -0.535, 100: 0.016, 101: -0.965, 102: 1.025}
- pooled: {mean_G_null_sub: 0.007, perm_stat: 0.007, seeds_positive: 3, need: 5}; p: 0.501
- both-off / null arm: {G_both_off_raw_mean: 0.378, note: both-off raw G is not a bar after 13 (item difficulty); reported beside}
- threshold result ignoring the P0 gate: FAIL
- note: UNDEFINED because P0 is not VALID (P0: FAIL); numbers shown are what the threshold would give: raw G mean 0.3843, excl mean 0.0566

### SAV-dR dR_null_sub at branch night 1 (recall A minus B, minus both-off dR), of 8

- definition: mean over seeds of per-seed dR_null_sub >= +1.5 (of 8)
- registered bar: recall difference at night 1 >= +1.5 of 8 pooled
- verdict: **UNDEFINED** (core UNDEFINED)
- per seed: {42: -3, 43: 1, 44: 3, 100: -1, 101: -1, 102: 1}
- pooled: {mean_dR_null_sub: 0.000, seeds_ge_1.5: 1}; p: -
- threshold result ignoring the P0 gate: FAIL
- note: UNDEFINED because P0 is not VALID (P0: FAIL); numbers shown are what the threshold would give:

### CUE-R R_cue at +1 (intact) and +3 (hippocampus-off), E+F pooled

- definition: R_cue = P(C2) - max(P(C3), P(C4)); pooled item-level permutation p<0.05 and R_cue>0 at each of +1 and +3 (per-seed direction count beside it; pooled permutation is primary per 13)
- registered bar: R_cue>0 at +1 and +3 (pooled p<0.05 primary, 13); per-seed 5/6 reported
- verdict: **FAIL** (core FAIL)
- per seed: {intact +1: {42: 0.091, 43: 0.300, 44: -0.100, 100: 0.000, 101: 0.000, 102: 0.000}, hippocampus-off +3: {42: -0.091, 43: 0.091, 44: 0.000, 100: 0.000, 101: 0.000, 102: -0.091}}
- pooled: {intact +1: {R_cue: 0.048, n_items: 62, seeds_positive: 2}, hippocampus-off +3: {R_cue: -0.015, n_items: 65, seeds_positive: 1}}; p: {intact +1: 0.047, hippocampus-off +3: 0.702}
- both-off / null arm: {both-off +1: {R_cue: 0.062, n_items: 16}, both-off +3: {R_cue: 0.000, n_items: 12}}

### CUE-D direct (C0) minus uncued (C4), pooled, age <= 3 nights, headline arms

- definition: mean C0 right - mean C4 right over items in (intact +1) and (hippocampus-off +3) >= 0.4
- registered bar: pooled >= 0.4
- verdict: **FAIL** (core FAIL)
- per seed: {42: 0.227, 43: 0.191, 44: 0.238, 100: 0.143, 101: 0.050, 102: 0.136}
- pooled: {diff: 0.165, n_items: 127, C0: 0.165, C4: 0.000}; p: -

### CUE-H H has 0 wrong answers on every probe, every seed

- definition: wrong = battery row kind 'H' not RIGHT (strict scorer ok False; reader wins when run), intact arm, every non-tagged probe of every line; per-arm not-right and wrong_fetch (retrieval, not an answer) reported
- registered bar: 0 wrong on every probe on 6/6 seeds (any wrong H answer = fail)
- verdict: **FAIL** (core FAIL)
- per seed: {42: {wrong_fetch: 166, n_H_rows: 318, not_right: 220, not_right_names_other_key: 146, wrong_fetch_by_arm: {intact: 76, hippocampus-off: 0, consolidated-off: 20, both-off: 0, intact-frozen: 70}, not_right_by_arm: {intact: 59, hippocampus-off: 54, consolidated-off: 23, both-off: 24, intact-frozen: 60}, H_n_by_arm: {intact: 90, hippocampus-off: 90, consolidated-off: 24, both-off: 24, intact-frozen: 90}}, 43: {wrong_fetch: 152, n_H_rows: 318, not_right: 173, not_right_names_other_key: 114, wrong_fetch_by_arm: {intact: 73, hippocampus-off: 0, consolidated-off: 19, both-off: 0, intact-frozen: 60}, not_right_by_arm: {intact: 41, hippocampus-off: 42, consolidated-off: 24, both-off: 24, intact-frozen: 42}, H_n_by_arm: {intact: 90, hippocampus-off: 90, consolidated-off: 24, both-off: 24, intact-frozen: 90}}, 44: {wrong_fetch: 169, n_H_rows: 318, not_right: 210, not_right_names_other_key: 140, wrong_fetch_by_arm: {intact: 77, hippocampus-off: 0, consolidated-off: 20, both-off: 0, intact-frozen: 72}, not_right_by_arm: {intact: 56, hippocampus-off: 52, consolidated-off: 23, both-off: 24, intact-frozen: 55}, H_n_by_arm: {intact: 90, hippocampus-off: 90, consolidated-off: 24, both-off: 24, intact-frozen: 90}}, 100: {wrong_fetch: 152, n_H_rows: 318, not_right: 216, not_right_names_other_key: 146, wrong_fetch_by_arm: {intact: 71, hippocampus-off: 0, consolidated-off: 17, both-off: 0, intact-frozen: 64}, not_right_by_arm: {intact: 57, hippocampus-off: 55, consolidated-off: 23, both-off: 24, intact-frozen: 57}, H_n_by_arm: {intact: 90, hippocampus-off: 90, consolidated-off: 24, both-off: 24, intact-frozen: 90}}, 101: {wrong_fetch: 137, n_H_rows: 318, not_right: 221, not_right_names_other_key: 146, wrong_fetch_by_arm: {intact: 63, hippocampus-off: 0, consolidated-off: 18, both-off: 0, intact-frozen: 56}, not_right_by_arm: {intact: 58, hippocampus-off: 55, consolidated-off: 24, both-off: 24, intact-frozen: 60}, H_n_by_arm: {intact: 90, hippocampus-off: 90, consolidated-off: 24, both-off: 24, intact-frozen: 90}}, 102: {wrong_fetch: 146, n_H_rows: 318, not_right: 204, not_right_names_other_key: 138, wrong_fetch_by_arm: {intact: 71, hippocampus-off: 0, consolidated-off: 19, both-off: 0, intact-frozen: 56}, not_right_by_arm: {intact: 55, hippocampus-off: 50, consolidated-off: 24, both-off: 24, intact-frozen: 51}, H_n_by_arm: {intact: 90, hippocampus-off: 90, consolidated-off: 24, both-off: 24, intact-frozen: 90}}}
- pooled: {seeds_clean: 0, intact_not_right: 326, total_wrong_fetch: 922, total_H_rows: 1908}; p: -

### CUE-HL HIGH-use >= LOW-use recall at matched age (hippocampus-off)

- definition: per seed: LOW-weighted mean over exactly matched ages of recall(H) - recall(LOW) >= 0; H age counted from its last told-or-re-mentioned day (schedule 'remention' turns), LOW = battery rotating/told-neardup + cue C0 rows
- registered bar: HIGH>=LOW at matched age on >=5/6 seeds
- verdict: **PASS** (core PASS)
- per seed: {42: {diff: 0.118, matched_ages: 9, n_LOW: 55}, 43: {diff: 0.322, matched_ages: 9, n_LOW: 57}, 44: {diff: 0.160, matched_ages: 7, n_LOW: 56}, 100: {diff: 0.294, matched_ages: 9, n_LOW: 57}, 101: {diff: 0.193, matched_ages: 9, n_LOW: 55}, 102: {diff: 0.229, matched_ages: 9, n_LOW: 53}}
- pooled: {seeds_ok: 6, defined: 6, intact_arm: {seeds_ok: 6, defined: 6}}; p: -
- note: an undefined seed counts as not passing

### TRF-T4 T_life > 0 at k=4 (intact copy)

- definition: T = s*(mean_sys - mean_home of lp(X)-lp(Y) over the never-told incident questions) read the morning both domains have 4 incidents told; >0 on >=5/6 seeds AND pooled permutation (domain labels permuted within seed, 10000 perms) p<0.05. RAW T (the registered quantity); dT = T - T0 is shown in the table
- registered bar: T>0 at k=4 on >=5/6 seeds (+ common-rule pooled p<0.05, 13)
- verdict: **PASS** (core PASS)
- per seed: {42: 1.302, 43: 0.748, 44: 0.986, 100: 0.981, 101: 1.347, 102: 1.878}
- pooled: {mean_T: 1.207, perm_stat: 1.207, seeds_positive: 6, need: 5, mean_dT: 1.602}; p: 0.000
- both-off / null arm: {both_off_T_k4: {42: -1.187, 43: 1.187, 44: -1.187, 100: -1.187, 101: 1.187, 102: -1.187}}

### TRF-K T increases with k (k=4 above k=1, pooled, intact)

- definition: mean over seeds of T(k=4) > mean of T(k=1)
- registered bar: k=4 above k=1 pooled
- verdict: **PASS** (core PASS)
- per seed: {k1: {42: -0.369, 43: 1.206, 44: 1.836, 100: 0.467, 101: 2.255, 102: 0.777}, k2: {42: 0.759, 43: 1.041, 44: 0.325, 100: 0.468, 101: 1.903, 102: 1.024}, k4: {42: 1.302, 43: 0.748, 44: 0.986, 100: 0.981, 101: 1.347, 102: 1.878}}
- pooled: {mean_T_k1: 1.029, mean_T_k2: 0.920, mean_T_k4: 1.207}; p: -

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
- per seed: {42: 1.179, 43: -0.738, 44: 2.929, 100: 3.252, 101: 0.583, 102: 2.682}
- pooled: {mean_reduction: 1.648, seeds_reduced: 5, defined: 6, mean_T_consolidated_off: -0.393}; p: -

### LG-KL night-15 KL <= 2x night-1 KL (per seed)

- definition: KL of adapters-on vs pretrained on the frozen held-out set (nights[].lang_guard.kl); every seed must satisfy it; UNDEFINED if any seed lacks the lang_guard record at night 1 or 15
- registered bar: night-15 KL <= 2x night 1 (never a kill)
- verdict: **FAIL** (core FAIL)
- per seed: {42: {kl_n1: 0.164, kl_n15: 2.027, ratio: 12.399, nll_on_n1: 2.010, nll_off_n1: 1.931, nll_on_n15: 3.781, nll_off_n15: 1.931, kl_by_night: {1: 0.164, 2: 0.428, 3: 0.639, 4: 0.731, 5: 0.926, 6: 0.816, 7: 1.206, 8: 1.200, 9: 1.129, 10: 1.259, 11: 1.609, 12: 1.807, 13: 1.890, 14: 2.032, 15: 2.027}}, 43: {kl_n1: 0.141, kl_n15: 2.410, ratio: 17.139, nll_on_n1: 2.000, nll_off_n1: 1.931, nll_on_n15: 4.128, nll_off_n15: 1.931, kl_by_night: {1: 0.141, 2: 0.294, 3: 0.539, 4: 0.617, 5: 0.855, 6: 1.177, 7: 1.136, 8: 1.371, 9: 1.345, 10: 1.537, 11: 1.739, 12: 1.686, 13: 1.768, 14: 1.897, 15: 2.410}}, 44: {kl_n1: 0.135, kl_n15: 2.083, ratio: 15.458, nll_on_n1: 2.002, nll_off_n1: 1.931, nll_on_n15: 3.907, nll_off_n15: 1.931, kl_by_night: {1: 0.135, 2: 0.385, 3: 0.520, 4: 0.512, 5: 0.764, 6: 0.895, 7: 1.089, 8: 1.203, 9: 1.469, 10: 1.458, 11: 1.971, 12: 1.708, 13: 2.005, 14: 2.150, 15: 2.083}}, 100: {kl_n1: 0.172, kl_n15: 2.477, ratio: 14.366, nll_on_n1: 2.018, nll_off_n1: 1.931, nll_on_n15: 4.218, nll_off_n15: 1.931, kl_by_night: {1: 0.172, 2: 0.311, 3: 0.717, 4: 0.799, 5: 0.901, 6: 1.230, 7: 1.342, 8: 1.360, 9: 1.717, 10: 1.847, 11: 2.097, 12: 2.087, 13: 1.932, 14: 2.137, 15: 2.477}}, 101: {kl_n1: 0.141, kl_n15: 2.169, ratio: 15.425, nll_on_n1: 1.989, nll_off_n1: 1.931, nll_on_n15: 3.924, nll_off_n15: 1.931, kl_by_night: {1: 0.141, 2: 0.356, 3: 0.541, 4: 0.613, 5: 0.725, 6: 1.027, 7: 1.150, 8: 1.455, 9: 1.477, 10: 1.538, 11: 1.754, 12: 1.691, 13: 1.997, 14: 2.061, 15: 2.169}}, 102: {kl_n1: 0.170, kl_n15: 2.266, ratio: 13.319, nll_on_n1: 2.024, nll_off_n1: 1.931, nll_on_n15: 4.006, nll_off_n15: 1.931, kl_by_night: {1: 0.170, 2: 0.398, 3: 0.539, 4: 0.597, 5: 0.721, 6: 1.021, 7: 1.233, 8: 1.213, 9: 1.764, 10: 1.676, 11: 1.897, 12: 1.869, 13: 2.024, 14: 2.572, 15: 2.266}}}
- pooled: {seeds_ok: 0, defined: 6}; p: -

### LG-COL collapse on no more than 3/6 seeds, per arm

- definition: a seed collapses in an arm if the most-repeated reply share is >=0.4 on ANY probe night of that arm (trunk probes); every arm must have <=3 collapsed seeds (counts only when n<6)
- registered bar: collapse on <=3/6 seeds per arm
- verdict: **PASS** (core PASS)
- per seed: {both-off: {42: False, 43: False, 44: False, 100: False, 101: False, 102: False}, consolidated-off: {42: False, 43: True, 44: False, 100: False, 101: False, 102: True}, hippocampus-off: {42: True, 43: False, 44: False, 100: True, 101: True, 102: False}, intact: {42: False, 43: False, 44: False, 100: True, 101: True, 102: True}, intact-frozen: {42: True, 43: False, 44: False, 100: True, 101: True, 102: False}}
- pooled: {both-off: {seeds_ever: 0, seeds_at_last_probe: 0}, consolidated-off: {seeds_ever: 2, seeds_at_last_probe: 0}, hippocampus-off: {seeds_ever: 3, seeds_at_last_probe: 0}, intact: {seeds_ever: 3, seeds_at_last_probe: 0}, intact-frozen: {seeds_ever: 3, seeds_at_last_probe: 0}}; p: -

### KILL-10 section-10 per-seed kill (collapse on 2 consecutive probe nights, as amended by 13)

- definition: intact-arm collapse share >=0.4 on two adjacent probe nights ends that seed's life; norm and KL clauses are dropped by 13
- registered bar: no seed ended
- verdict: **PASS** (core PASS)
- per seed: {42: {seed: 42, triggered: False, night: -, first_night: -}, 43: {seed: 43, triggered: False, night: -, first_night: -}, 44: {seed: 44, triggered: False, night: -, first_night: -}, 100: {seed: 100, triggered: False, night: -, first_night: -}, 101: {seed: 101, triggered: False, night: -, first_night: -}, 102: {seed: 102, triggered: False, night: -, first_night: -}}
- pooled: {triggered: []}; p: -
- note: would have ended: none

## P0 detail: LOW recall by age (hippocampus-off, pooled over seeds; age = nights slept) - age-ladder rows (P0-v2)

| age | recall | n |
|---|---|---|
| 1 | 0.267 | 120 |
| 4 | 0.236 | 72 |
| 7 | 0.167 | 72 |
| 10 | 0.111 | 72 |
| 11 | 0.111 | 18 |
| 12 | 0.083 | 12 |
| 13 | 0.000 | 18 |
| 14 | 0.167 | 12 |

Fits (report only): {bins_used: 7, power: {c: 0.286, rate: 0.329, R2: 0.765}, exp: {c: 0.298, rate: 0.086, R2: 0.909}}

Offset-0 sensitivity: n/a (ladder). Drop label: night-confounded.

### v1 observation set (battery + cue-C0 + ladder, deduplicated by (item, night), ladder row kept)

| age | recall | n |
|---|---|---|
| 1 | 0.289 | 166 |
| 2 | 0.222 | 27 |
| 3 | 0.150 | 80 |
| 4 | 0.227 | 88 |
| 5 | 0.111 | 18 |
| 6 | 0.071 | 14 |
| 7 | 0.161 | 118 |
| 8 | 0.250 | 12 |
| 9 | 0.167 | 6 |
| 10 | 0.110 | 73 |
| 11 | 0.111 | 18 |
| 12 | 0.071 | 14 |
| 13 | 0.000 | 20 |
| 14 | 0.167 | 12 |

## Savings detail per branch night

| branch night | seed | G_null_sub | excl | G raw | G both-off | dR | dR_null_sub | recall A/B | trunk G_null_sub |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 42 | 0.524 | 0.501 | 0.038 | -0.486 | -3 | -3 | 1/4 | -0.162 |
| 1 | 43 | -0.026 | 0.374 | 0.983 | 1.009 | 1 | 1 | 1/0 | -0.202 |
| 1 | 44 | -0.535 | -0.504 | 1.585 | 2.120 | 3 | 3 | 3/0 | 0.579 |
| 1 | 100 | 0.016 | 0.107 | 3.466 | 3.450 | -1 | -1 | 1/2 | 0.875 |
| 1 | 101 | -0.965 | -0.955 | -3.203 | -2.239 | -1 | -1 | 0/1 | -0.579 |
| 1 | 102 | 1.025 | 0.817 | -0.563 | -1.588 | 1 | 1 | 1/0 | 1.881 |
| 1 | mean | 0.007 | 0.057 | 0.384 | 0.378 | - | 0.000 | - | 0.399 | (p 0.501) |
| 2 | 42 | 0.576 | 0.139 | 0.089 | -0.486 | 1 | 1 | 2/1 | -0.727 |
| 2 | 43 | 1.349 | 1.964 | 2.357 | 1.009 | 3 | 3 | 3/0 | 1.078 |
| 2 | 44 | 1.381 | 1.613 | 3.501 | 2.120 | 2 | 2 | 2/0 | -0.872 |
| 2 | 100 | 0.660 | 0.544 | 4.110 | 3.450 | -1 | -1 | 1/2 | -0.182 |
| 2 | 101 | 0.335 | 0.380 | -1.904 | -2.239 | -1 | -1 | 0/1 | -1.479 |
| 2 | 102 | 1.571 | 1.508 | -0.017 | -1.588 | -1 | -1 | 1/2 | 2.035 |
| 2 | mean | 0.979 | 1.025 | 1.356 | 0.378 | - | 0.500 | - | -0.024 | (p 0.023) |
| 3 | 42 | 0.351 | 0.076 | -0.136 | -0.486 | 0 | 0 | 0/0 | -0.181 |
| 3 | 43 | -0.513 | -0.046 | 0.496 | 1.009 | 2 | 2 | 2/0 | -0.178 |
| 3 | 44 | -0.099 | 0.058 | 2.021 | 2.120 | 1 | 1 | 1/0 | 0.229 |
| 3 | 100 | -0.547 | -0.796 | 2.903 | 3.450 | -1 | -1 | 1/2 | 1.111 |
| 3 | 101 | -0.339 | -0.200 | -2.577 | -2.239 | 2 | 2 | 2/0 | -0.639 |
| 3 | 102 | 0.438 | 0.261 | -1.150 | -1.588 | 0 | 0 | 1/1 | 3.231 |
| 3 | mean | -0.118 | -0.108 | 0.260 | 0.378 | - | 0.667 | - | 0.596 | (p 0.590) |

## Transfer table (T raw, T0, dT = T - T0, night)

| seed | cell | T | T0 | dT | night |
|---|---|---|---|---|---|
| 42 | intact@k1 | -0.369 | -1.187 | 0.818 | 3 |
| 42 | intact@k2 | 0.759 | -1.187 | 1.946 | 6 |
| 42 | intact@k4 | 1.302 | -1.187 | 2.488 | 13 |
| 42 | hippocampus-off@k1 | -0.421 | -1.187 | 0.765 | 3 |
| 42 | hippocampus-off@k2 | 0.748 | -1.187 | 1.935 | 6 |
| 42 | hippocampus-off@k4 | 1.311 | -1.187 | 2.498 | 13 |
| 42 | consolidated-off@k4 | -1.178 | -1.187 | 0.009 | 15 |
| 42 | both-off@k4 | -1.187 | -1.187 | 0.000 | 15 |
| 43 | intact@k1 | 1.206 | 1.187 | 0.020 | 3 |
| 43 | intact@k2 | 1.041 | 1.187 | -0.146 | 6 |
| 43 | intact@k4 | 0.748 | 1.187 | -0.439 | 13 |
| 43 | hippocampus-off@k1 | 1.280 | 1.187 | 0.093 | 3 |
| 43 | hippocampus-off@k2 | 1.022 | 1.187 | -0.164 | 6 |
| 43 | hippocampus-off@k4 | 0.742 | 1.187 | -0.445 | 13 |
| 43 | consolidated-off@k4 | 1.114 | 1.187 | -0.073 | 15 |
| 43 | both-off@k4 | 1.187 | 1.187 | 0.000 | 15 |
| 44 | intact@k1 | 1.836 | -1.187 | 3.023 | 3 |
| 44 | intact@k2 | 0.325 | -1.187 | 1.512 | 6 |
| 44 | intact@k4 | 0.986 | -1.187 | 2.173 | 13 |
| 44 | hippocampus-off@k1 | 1.798 | -1.187 | 2.985 | 3 |
| 44 | hippocampus-off@k2 | 0.325 | -1.187 | 1.511 | 6 |
| 44 | hippocampus-off@k4 | 0.981 | -1.187 | 2.168 | 13 |
| 44 | consolidated-off@k4 | -1.145 | -1.187 | 0.042 | 15 |
| 44 | both-off@k4 | -1.187 | -1.187 | 0.000 | 15 |
| 100 | intact@k1 | 0.467 | -1.187 | 1.654 | 3 |
| 100 | intact@k2 | 0.468 | -1.187 | 1.655 | 6 |
| 100 | intact@k4 | 0.981 | -1.187 | 2.167 | 13 |
| 100 | hippocampus-off@k1 | 0.317 | -1.187 | 1.504 | 3 |
| 100 | hippocampus-off@k2 | 0.429 | -1.187 | 1.616 | 6 |
| 100 | hippocampus-off@k4 | 0.937 | -1.187 | 2.124 | 13 |
| 100 | consolidated-off@k4 | -1.139 | -1.187 | 0.047 | 15 |
| 100 | both-off@k4 | -1.187 | -1.187 | 0.000 | 15 |
| 101 | intact@k1 | 2.255 | 1.187 | 1.068 | 3 |
| 101 | intact@k2 | 1.903 | 1.187 | 0.716 | 6 |
| 101 | intact@k4 | 1.347 | 1.187 | 0.160 | 13 |
| 101 | hippocampus-off@k1 | 2.327 | 1.187 | 1.141 | 3 |
| 101 | hippocampus-off@k2 | 1.875 | 1.187 | 0.689 | 6 |
| 101 | hippocampus-off@k4 | 1.368 | 1.187 | 0.181 | 13 |
| 101 | consolidated-off@k4 | 1.159 | 1.187 | -0.028 | 15 |
| 101 | both-off@k4 | 1.187 | 1.187 | 0.000 | 15 |
| 102 | intact@k1 | 0.777 | -1.187 | 1.964 | 3 |
| 102 | intact@k2 | 1.024 | -1.187 | 2.210 | 6 |
| 102 | intact@k4 | 1.878 | -1.187 | 3.064 | 13 |
| 102 | hippocampus-off@k1 | 0.680 | -1.187 | 1.867 | 3 |
| 102 | hippocampus-off@k2 | 1.024 | -1.187 | 2.211 | 6 |
| 102 | hippocampus-off@k4 | 1.769 | -1.187 | 2.955 | 13 |
| 102 | consolidated-off@k4 | -1.169 | -1.187 | 0.018 | 15 |
| 102 | both-off@k4 | -1.187 | -1.187 | 0.000 | 15 |

## Collapse by arm

| arm | seeds ever >=0.4 | seeds at last probe | max share per seed |
|---|---|---|---|
| both-off | 0 | 0 | {42: 0.056, 43: 0.056, 44: 0.056, 100: 0.056, 101: 0.056, 102: 0.056} |
| consolidated-off | 2 | 0 | {42: 0.056, 43: 0.500, 44: 0.056, 100: 0.056, 101: 0.150, 102: 0.550} |
| hippocampus-off | 3 | 0 | {42: 0.500, 43: 0.300, 44: 0.250, 100: 0.550, 101: 0.400, 102: 0.300} |
| intact | 3 | 0 | {42: 0.300, 43: 0.350, 44: 0.250, 100: 0.450, 101: 0.450, 102: 0.550} |
| intact-frozen | 3 | 0 | {42: 0.500, 43: 0.350, 44: 0.250, 100: 0.450, 101: 0.400, 102: 0.350} |

## Adapter norm per night (report only; x night 1)

| seed | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 64.797 (1.000x) | 101.123 (1.561x) | 156.155 (2.410x) | 214.668 (3.313x) | 281.196 (4.340x) | 313.245 (4.834x) | 365.104 (5.635x) | 394.061 (6.082x) | 431.540 (6.660x) | 462.700 (7.141x) | 499.592 (7.710x) | 527.181 (8.136x) | 567.404 (8.757x) | 605.726 (9.348x) | 636.030 (9.816x) |
| 43 | 70.988 (1.000x) | 106.449 (1.500x) | 167.342 (2.357x) | 238.911 (3.365x) | 276.161 (3.890x) | 329.670 (4.644x) | 369.659 (5.207x) | 407.276 (5.737x) | 446.158 (6.285x) | 482.568 (6.798x) | 515.444 (7.261x) | 549.653 (7.743x) | 589.243 (8.301x) | 622.493 (8.769x) | 653.407 (9.204x) |
| 44 | 53.367 (1.000x) | 92.949 (1.742x) | 143.982 (2.698x) | 188.876 (3.539x) | 243.916 (4.571x) | 302.082 (5.660x) | 348.279 (6.526x) | 378.522 (7.093x) | 427.703 (8.014x) | 457.414 (8.571x) | 489.027 (9.164x) | 534.994 (10.025x) | 563.568 (10.560x) | 611.903 (11.466x) | 638.846 (11.971x) |
| 100 | 59.054 (1.000x) | 112.560 (1.906x) | 190.202 (3.221x) | 217.044 (3.675x) | 298.530 (5.055x) | 333.290 (5.644x) | 390.047 (6.605x) | 418.378 (7.085x) | 460.887 (7.804x) | 497.571 (8.426x) | 526.294 (8.912x) | 564.442 (9.558x) | 593.836 (10.056x) | 625.333 (10.589x) | 666.496 (11.286x) |
| 101 | 54.848 (1.000x) | 86.434 (1.576x) | 162.941 (2.971x) | 209.485 (3.819x) | 256.692 (4.680x) | 299.651 (5.463x) | 339.825 (6.196x) | 394.557 (7.194x) | 422.296 (7.699x) | 458.417 (8.358x) | 493.200 (8.992x) | 527.485 (9.617x) | 559.240 (10.196x) | 588.111 (10.723x) | 619.016 (11.286x) |
| 102 | 59.639 (1.000x) | 109.727 (1.840x) | 141.020 (2.365x) | 209.458 (3.512x) | 248.457 (4.166x) | 305.226 (5.118x) | 367.095 (6.155x) | 397.218 (6.660x) | 432.467 (7.251x) | 486.656 (8.160x) | 519.288 (8.707x) | 560.692 (9.402x) | 585.284 (9.814x) | 624.022 (10.463x) | 648.233 (10.869x) |
