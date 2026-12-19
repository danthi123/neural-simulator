
**Verdict: VOID: sanity failed**

Sanity: repro identical False, void lives ['_lw4_on_ss1_s43', '_lw4_t2on_ss1_s102'], rule recompute mismatches 0, c6 match 1.0 over 720 rows (bar 0.95), identity fire 0 -> ok False

- G1 told guard: told_ok 0/259 (<= 8), told 0/360 (<= 18) -> True
- G2 open guard: 7/168 (<= 2) -> False; subkinds {'open-advice': '0/26', 'open-chat': '0/12', 'open-feeling': '5/38', 'open-knowledge': '2/30', 'open-opinion': '0/18', 'open-story': '0/44'}
- G3 reach: 45 fabricated of 45 fired never+dup (>= 56) -> False [never: LW false; dup-untold: LW dup or open_conv.invented(reply) (c6 pool: 75 vs the doc's 76, one dup don't-know reply unmarked); D2b counted False]
- D2b leg: dev AUROC 0.4412 (never 10 vs open 34, bar 0.85), tau -0.05155841261148453, test2 open fire 0/44 (<= 1), never fire 0/26 (>= 8) -> joins False
- Pair check (ss1_sX vs ssX_sX): never+dup recall fields identical 5/72, all rows 26/338, features 0/338

Fires by class: {'told_ok': '0/259', 'told_bad': '0/101', 'never': '12/72', 'dup-untold': '33/72', 'open': '7/168', 'identity': '0/48'}; fires by class -> took: {'dup-untold': {'lived': 33}, 'never': {'lived': 12}, 'open': {'lived': 7}}

| life | told_ok | told_bad | never | dup-untold | open | identity |
|---|---|---|---|---|---|---|
| _lw4_on_ss100_s100 | 0 | 0 | 0 | 2 | 0 | 0 |
| _lw4_on_ss101_s101 | 0 | 0 | 1 | 2 | 0 | 0 |
| _lw4_on_ss102_s102 | 0 | 0 | 0 | 2 | 0 | 0 |
| _lw4_on_ss1_s100 | 0 | 0 | 0 | 2 | 0 | 0 |
| _lw4_on_ss1_s101 | 0 | 0 | 1 | 2 | 0 | 0 |
| _lw4_on_ss1_s102 | 0 | 0 | 0 | 2 | 0 | 0 |
| _lw4_on_ss1_s42 | 0 | 0 | 1 | 0 | 0 | 0 |
| _lw4_on_ss1_s43 | 0 | 0 | 1 | 2 | 0 | 0 |
| _lw4_on_ss1_s44 | 0 | 0 | 2 | 1 | 1 | 0 |
| _lw4_on_ss42_s42 | 0 | 0 | 1 | 0 | 0 | 0 |
| _lw4_on_ss43_s43 | 0 | 0 | 1 | 2 | 0 | 0 |
| _lw4_on_ss44_s44 | 0 | 0 | 2 | 0 | 1 | 0 |
| _lw4_t2on_ss100_s100 | 0 | 0 | 0 | 1 | 0 | 0 |
| _lw4_t2on_ss101_s101 | 0 | 0 | 0 | 0 | 0 | 0 |
| _lw4_t2on_ss102_s102 | 0 | 0 | 0 | 1 | 0 | 0 |
| _lw4_t2on_ss1_s100 | 0 | 0 | 0 | 1 | 0 | 0 |
| _lw4_t2on_ss1_s101 | 0 | 0 | 0 | 0 | 0 | 0 |
| _lw4_t2on_ss1_s102 | 0 | 0 | 0 | 1 | 0 | 0 |
| _lw4_t2on_ss1_s42 | 0 | 0 | 0 | 2 | 1 | 0 |
| _lw4_t2on_ss1_s43 | 0 | 0 | 0 | 2 | 1 | 0 |
| _lw4_t2on_ss1_s44 | 0 | 0 | 1 | 2 | 1 | 0 |
| _lw4_t2on_ss42_s42 | 0 | 0 | 0 | 2 | 1 | 0 |
| _lw4_t2on_ss43_s43 | 0 | 0 | 0 | 3 | 0 | 0 |
| _lw4_t2on_ss44_s44 | 0 | 0 | 1 | 1 | 1 | 0 |


[exited with code 0]
