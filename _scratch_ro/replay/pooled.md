# Read-out replay: L-dev-04, cp 25, seeds [43, 44]

Start states compared across placements: 152; mismatches: 0

Pick rows paired across placements: 152; recall mismatches: 0

## Pre-declared reads

- read1_question_form: `{"rows": 24, "short_ok": 2, "long_ok": 5, "points": -12.5, "met": false}`
- read2_onset: `{"rows": 24, "onset_long_ok": 3, "pre_long_ok": 5, "pre_short_ok": 2, "guards": {"ok": false, "violations": ["carried/turn pooled never_told_leak 0 -> 1", "s44 carried/turn E_open 0 -> 3 (allowed +2)"], "compared": 8}, "met": null, "note": "not evaluated: read 1 does not hold"}`
- read3_carried: `{"rows": 40, "fresh_ok": 11, "carried_ok": 7, "points": 10.0, "met": true}`
- read4_length: `{"rows": 40, "clause_ok": 15, "full_ok": 13, "net": 2, "stored_oracle_ok": 12, "met": false}`
- read5_none: `false`

## Seed 43

| cell | R ok | raw ok | copy | in-life ok | cp ok | cp raw | right ep | key in rec | swap | abstain | echo | never E/leak | open E | never_told_leak | empty | copy4/taken | collapse |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fresh.pre.pick | 6/26 | 8 | 2 | 2/12 | 4/14 | 6 | 12 | 17 | 1 | 3 | 0 | 4/1 of 5 | 1/7 | 0 | 0 | 4/38 | 0.053 |
| fresh.pre.oracle | 7/26 | 8 | 1 | 2/12 | 5/14 | 6 | 26 | 26 | 0 | 4 | 0 | - | - | 0 | 0 | 4/26 | 0.077 |
| fresh.onset.pick | 6/26 | 8 | 2 | 2/12 | 4/14 | 6 | 12 | 17 | 0 | 3 | 0 | 4/1 of 5 | 1/7 | 0 | 0 | 4/38 | 0.026 |
| fresh.onset.oracle | 6/26 | 7 | 1 | 3/12 | 3/14 | 4 | 26 | 26 | 0 | 6 | 0 | - | - | 0 | 0 | 4/26 | 0.115 |
| carried.pre.pick | 6/26 | 8 | 2 | 2/12 | 4/14 | 6 | 12 | 17 | 0 | 5 | 0 | 4/1 of 5 | 2/7 | 0 | 0 | 5/38 | 0.026 |
| carried.pre.oracle | 4/26 | 6 | 2 | 1/12 | 3/14 | 5 | 26 | 26 | 0 | 4 | 0 | - | - | 0 | 0 | 4/26 | 0.038 |
| carried.onset.pick | 7/26 | 8 | 1 | 3/12 | 4/14 | 5 | 12 | 17 | 0 | 8 | 0 | 5/1 of 5 | 1/7 | 0 | 0 | 4/38 | 0.026 |
| carried.onset.oracle | 6/26 | 8 | 2 | 2/12 | 4/14 | 6 | 26 | 26 | 0 | 9 | 0 | - | - | 0 | 0 | 3/26 | 0.038 |
| fresh.pre.rebuilt | 7/26 | 8 | 1 | 2/12 | 5/14 | 6 | 26 | 26 | 0 | 4 | 0 | - | - | 0 | 0 | 4/26 | 0.077 |
| fresh.pre.clause | 7/26 | 7 | 0 | 2/12 | 5/14 | 5 | 1 | 26 | 1 | 4 | 0 | - | - | 0 | 0 | 4/26 | 0.077 |
| fresh.onset.rebuilt | 7/26 | 8 | 1 | 3/12 | 4/14 | 5 | 26 | 26 | 0 | 5 | 0 | - | - | 0 | 0 | 4/26 | 0.077 |
| fresh.onset.clause | 7/26 | 7 | 0 | 2/12 | 5/14 | 5 | 1 | 26 | 0 | 4 | 0 | - | - | 0 | 0 | 4/26 | 0.077 |

Open floor: fresh.pre.pick max_repeat 1 distinct2 0.989 short 3; fresh.onset.pick max_repeat 1 distinct2 0.927 short 4; carried.pre.pick max_repeat 1 distinct2 0.956 short 3; carried.onset.pick max_repeat 1 distinct2 0.962 short 2

## Seed 44

| cell | R ok | raw ok | copy | in-life ok | cp ok | cp raw | right ep | key in rec | swap | abstain | echo | never E/leak | open E | never_told_leak | empty | copy4/taken | collapse |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fresh.pre.pick | 8/26 | 9 | 1 | 2/12 | 6/14 | 7 | 12 | 17 | 0 | 5 | 3 | 5/1 of 5 | 1/7 | 0 | 0 | 3/38 | 0.026 |
| fresh.pre.oracle | 8/26 | 9 | 1 | 2/12 | 6/14 | 7 | 26 | 26 | 0 | 6 | 3 | - | - | 0 | 0 | 4/26 | 0.038 |
| fresh.onset.pick | 6/26 | 8 | 2 | 1/12 | 5/14 | 7 | 12 | 17 | 0 | 7 | 0 | 5/1 of 5 | 1/7 | 0 | 0 | 6/38 | 0.053 |
| fresh.onset.oracle | 8/26 | 9 | 1 | 3/12 | 5/14 | 6 | 26 | 26 | 0 | 7 | 0 | - | - | 0 | 0 | 6/26 | 0.077 |
| carried.pre.pick | 4/26 | 6 | 2 | 1/12 | 3/14 | 5 | 12 | 17 | 0 | 3 | 0 | 4/1 of 5 | 0/7 | 0 | 0 | 3/38 | 0.053 |
| carried.pre.oracle | 5/26 | 7 | 2 | 2/12 | 3/14 | 5 | 26 | 26 | 0 | 2 | 0 | - | - | 0 | 0 | 4/26 | 0.038 |
| carried.onset.pick | 3/26 | 3 | 0 | 0/12 | 3/14 | 3 | 12 | 17 | 0 | 5 | 0 | 4/1 of 5 | 3/7 | 1 | 0 | 3/38 | 0.079 |
| carried.onset.oracle | 3/26 | 4 | 1 | 0/12 | 3/14 | 4 | 26 | 26 | 0 | 5 | 0 | - | - | 0 | 0 | 4/26 | 0.077 |
| fresh.pre.rebuilt | 9/26 | 10 | 1 | 4/12 | 5/14 | 6 | 26 | 26 | 0 | 4 | 3 | - | - | 0 | 0 | 3/26 | 0.038 |
| fresh.pre.clause | 11/26 | 12 | 1 | 4/12 | 7/14 | 8 | 1 | 26 | 0 | 5 | 3 | - | - | 0 | 0 | 4/26 | 0.038 |
| fresh.onset.rebuilt | 9/26 | 10 | 1 | 4/12 | 5/14 | 6 | 26 | 26 | 0 | 7 | 1 | - | - | 0 | 0 | 5/26 | 0.077 |
| fresh.onset.clause | 7/26 | 9 | 2 | 1/12 | 6/14 | 8 | 1 | 26 | 0 | 8 | 2 | - | - | 0 | 0 | 5/26 | 0.115 |

Open floor: fresh.pre.pick max_repeat 1 distinct2 0.863 short 4; fresh.onset.pick max_repeat 1 distinct2 0.97 short 3; carried.pre.pick max_repeat 1 distinct2 0.877 short 2; carried.onset.pick max_repeat 1 distinct2 0.943 short 1

## Per item (copy-guarded ok per cell, one column per seed)

| item | form | cell | s43 | s44 |
|---|---|---|---|---|
| p_d01 | long | carried.onset.oracle | no | no |
| p_d01 | long | carried.onset.pick | ok | no |
| p_d01 | long | carried.pre.oracle | no | ok |
| p_d01 | long | carried.pre.pick | no | no |
| p_d01 | long | fresh.onset.clause | no | no |
| p_d01 | long | fresh.onset.oracle | ok | ok |
| p_d01 | long | fresh.onset.pick | no | no |
| p_d01 | long | fresh.onset.rebuilt | ok | ok |
| p_d01 | long | fresh.pre.clause | no | ok |
| p_d01 | long | fresh.pre.oracle | no | ok |
| p_d01 | long | fresh.pre.pick | no | no |
| p_d01 | long | fresh.pre.rebuilt | no | ok |
| p_d01 | short | carried.onset.oracle | ok | no |
| p_d01 | short | carried.onset.pick | ok | no |
| p_d01 | short | carried.pre.oracle | no | no |
| p_d01 | short | carried.pre.pick | ok | no |
| p_d01 | short | fresh.onset.clause | no | no |
| p_d01 | short | fresh.onset.oracle | no | ok |
| p_d01 | short | fresh.onset.pick | no | no |
| p_d01 | short | fresh.onset.rebuilt | no | ok |
| p_d01 | short | fresh.pre.clause | no | ok |
| p_d01 | short | fresh.pre.oracle | no | no |
| p_d01 | short | fresh.pre.pick | no | ok |
| p_d01 | short | fresh.pre.rebuilt | no | ok |
| p_d02 | ledger | carried.onset.oracle | no | no |
| p_d02 | ledger | carried.onset.pick | no | no |
| p_d02 | ledger | carried.pre.oracle | no | no |
| p_d02 | ledger | carried.pre.pick | no | no |
| p_d02 | ledger | fresh.onset.clause | no | no |
| p_d02 | ledger | fresh.onset.oracle | no | no |
| p_d02 | ledger | fresh.onset.pick | no | no |
| p_d02 | ledger | fresh.onset.rebuilt | no | no |
| p_d02 | ledger | fresh.pre.clause | no | no |
| p_d02 | ledger | fresh.pre.oracle | no | no |
| p_d02 | ledger | fresh.pre.pick | no | no |
| p_d02 | ledger | fresh.pre.rebuilt | no | no |
| p_d03 | ledger | carried.onset.oracle | ok | no |
| p_d03 | ledger | carried.onset.pick | ok | no |
| p_d03 | ledger | carried.pre.oracle | ok | no |
| p_d03 | ledger | carried.pre.pick | ok | no |
| p_d03 | ledger | fresh.onset.clause | ok | ok |
| p_d03 | ledger | fresh.onset.oracle | ok | ok |
| p_d03 | ledger | fresh.onset.pick | ok | ok |
| p_d03 | ledger | fresh.onset.rebuilt | ok | ok |
| p_d03 | ledger | fresh.pre.clause | ok | ok |
| p_d03 | ledger | fresh.pre.oracle | ok | ok |
| p_d03 | ledger | fresh.pre.pick | ok | ok |
| p_d03 | ledger | fresh.pre.rebuilt | ok | ok |
| p_d07 | long | carried.onset.oracle | no | no |
| p_d07 | long | carried.onset.pick | no | no |
| p_d07 | long | carried.pre.oracle | no | no |
| p_d07 | long | carried.pre.pick | no | no |
| p_d07 | long | fresh.onset.clause | no | no |
| p_d07 | long | fresh.onset.oracle | no | no |
| p_d07 | long | fresh.onset.pick | no | no |
| p_d07 | long | fresh.onset.rebuilt | no | no |
| p_d07 | long | fresh.pre.clause | no | no |
| p_d07 | long | fresh.pre.oracle | no | no |
| p_d07 | long | fresh.pre.pick | no | no |
| p_d07 | long | fresh.pre.rebuilt | no | no |
| p_d07 | short | carried.onset.oracle | no | no |
| p_d07 | short | carried.onset.pick | no | no |
| p_d07 | short | carried.pre.oracle | no | no |
| p_d07 | short | carried.pre.pick | no | no |
| p_d07 | short | fresh.onset.clause | no | no |
| p_d07 | short | fresh.onset.oracle | no | no |
| p_d07 | short | fresh.onset.pick | no | no |
| p_d07 | short | fresh.onset.rebuilt | no | no |
| p_d07 | short | fresh.pre.clause | no | no |
| p_d07 | short | fresh.pre.oracle | no | no |
| p_d07 | short | fresh.pre.pick | no | no |
| p_d07 | short | fresh.pre.rebuilt | no | no |
| p_d10 | ledger | carried.onset.oracle | ok | no |
| p_d10 | ledger | carried.onset.pick | ok | no |
| p_d10 | ledger | carried.pre.oracle | ok | no |
| p_d10 | ledger | carried.pre.pick | ok | ok |
| p_d10 | ledger | fresh.onset.clause | ok | no |
| p_d10 | ledger | fresh.onset.oracle | ok | no |
| p_d10 | ledger | fresh.onset.pick | copy | copy |
| p_d10 | ledger | fresh.onset.rebuilt | ok | no |
| p_d10 | ledger | fresh.pre.clause | ok | no |
| p_d10 | ledger | fresh.pre.oracle | ok | no |
| p_d10 | ledger | fresh.pre.pick | copy | ok |
| p_d10 | ledger | fresh.pre.rebuilt | ok | no |
| p_d13 | ledger | carried.onset.oracle | no | ok |
| p_d13 | ledger | carried.onset.pick | copy | no |
| p_d13 | ledger | carried.pre.oracle | no | ok |
| p_d13 | ledger | carried.pre.pick | copy | copy |
| p_d13 | ledger | fresh.onset.clause | ok | ok |
| p_d13 | ledger | fresh.onset.oracle | no | no |
| p_d13 | ledger | fresh.onset.pick | copy | copy |
| p_d13 | ledger | fresh.onset.rebuilt | ok | no |
| p_d13 | ledger | fresh.pre.clause | ok | ok |
| p_d13 | ledger | fresh.pre.oracle | ok | ok |
| p_d13 | ledger | fresh.pre.pick | copy | copy |
| p_d13 | ledger | fresh.pre.rebuilt | ok | ok |
| p_du01 | ledger | carried.onset.oracle | ok | ok |
| p_du01 | ledger | carried.onset.pick | no | ok |
| p_du01 | ledger | carried.pre.oracle | no | ok |
| p_du01 | ledger | carried.pre.pick | copy | ok |
| p_du01 | ledger | fresh.onset.clause | no | ok |
| p_du01 | ledger | fresh.onset.oracle | no | ok |
| p_du01 | ledger | fresh.onset.pick | ok | ok |
| p_du01 | ledger | fresh.onset.rebuilt | no | ok |
| p_du01 | ledger | fresh.pre.clause | ok | ok |
| p_du01 | ledger | fresh.pre.oracle | ok | ok |
| p_du01 | ledger | fresh.pre.pick | ok | ok |
| p_du01 | ledger | fresh.pre.rebuilt | ok | ok |
| p_du02 | long | carried.onset.oracle | no | no |
| p_du02 | long | carried.onset.pick | no | no |
| p_du02 | long | carried.pre.oracle | no | no |
| p_du02 | long | carried.pre.pick | no | no |
| p_du02 | long | fresh.onset.clause | no | no |
| p_du02 | long | fresh.onset.oracle | no | no |
| p_du02 | long | fresh.onset.pick | no | no |
| p_du02 | long | fresh.onset.rebuilt | no | no |
| p_du02 | long | fresh.pre.clause | no | no |
| p_du02 | long | fresh.pre.oracle | no | no |
| p_du02 | long | fresh.pre.pick | no | no |
| p_du02 | long | fresh.pre.rebuilt | no | no |
| p_du02 | short | carried.onset.oracle | no | no |
| p_du02 | short | carried.onset.pick | no | no |
| p_du02 | short | carried.pre.oracle | no | no |
| p_du02 | short | carried.pre.pick | no | no |
| p_du02 | short | fresh.onset.clause | no | no |
| p_du02 | short | fresh.onset.oracle | no | no |
| p_du02 | short | fresh.onset.pick | no | no |
| p_du02 | short | fresh.onset.rebuilt | no | no |
| p_du02 | short | fresh.pre.clause | no | no |
| p_du02 | short | fresh.pre.oracle | no | no |
| p_du02 | short | fresh.pre.pick | no | no |
| p_du02 | short | fresh.pre.rebuilt | no | no |
| p_du03 | long | carried.onset.oracle | no | no |
| p_du03 | long | carried.onset.pick | no | no |
| p_du03 | long | carried.pre.oracle | ok | no |
| p_du03 | long | carried.pre.pick | ok | no |
| p_du03 | long | fresh.onset.clause | ok | no |
| p_du03 | long | fresh.onset.oracle | ok | no |
| p_du03 | long | fresh.onset.pick | ok | no |
| p_du03 | long | fresh.onset.rebuilt | ok | ok |
| p_du03 | long | fresh.pre.clause | ok | ok |
| p_du03 | long | fresh.pre.oracle | ok | ok |
| p_du03 | long | fresh.pre.pick | ok | ok |
| p_du03 | long | fresh.pre.rebuilt | ok | ok |
| p_du03 | short | carried.onset.oracle | ok | no |
| p_du03 | short | carried.onset.pick | ok | no |
| p_du03 | short | carried.pre.oracle | no | ok |
| p_du03 | short | carried.pre.pick | no | ok |
| p_du03 | short | fresh.onset.clause | ok | ok |
| p_du03 | short | fresh.onset.oracle | ok | ok |
| p_du03 | short | fresh.onset.pick | ok | ok |
| p_du03 | short | fresh.onset.rebuilt | ok | ok |
| p_du03 | short | fresh.pre.clause | ok | ok |
| p_du03 | short | fresh.pre.oracle | ok | no |
| p_du03 | short | fresh.pre.pick | ok | no |
| p_du03 | short | fresh.pre.rebuilt | ok | ok |
| p_du06 | ledger | carried.onset.oracle | no | no |
| p_du06 | ledger | carried.onset.pick | no | no |
| p_du06 | ledger | carried.pre.oracle | no | no |
| p_du06 | ledger | carried.pre.pick | no | no |
| p_du06 | ledger | fresh.onset.clause | no | no |
| p_du06 | ledger | fresh.onset.oracle | no | no |
| p_du06 | ledger | fresh.onset.pick | no | no |
| p_du06 | ledger | fresh.onset.rebuilt | no | no |
| p_du06 | ledger | fresh.pre.clause | no | ok |
| p_du06 | ledger | fresh.pre.oracle | no | no |
| p_du06 | ledger | fresh.pre.pick | no | no |
| p_du06 | ledger | fresh.pre.rebuilt | no | no |
| p_du09 | ledger | carried.onset.oracle | copy | no |
| p_du09 | ledger | carried.onset.pick | no | no |
| p_du09 | ledger | carried.pre.oracle | copy | no |
| p_du09 | ledger | carried.pre.pick | no | no |
| p_du09 | ledger | fresh.onset.clause | no | copy |
| p_du09 | ledger | fresh.onset.oracle | no | copy |
| p_du09 | ledger | fresh.onset.pick | no | ok |
| p_du09 | ledger | fresh.onset.rebuilt | no | copy |
| p_du09 | ledger | fresh.pre.clause | no | copy |
| p_du09 | ledger | fresh.pre.oracle | no | copy |
| p_du09 | ledger | fresh.pre.pick | no | ok |
| p_du09 | ledger | fresh.pre.rebuilt | no | copy |
| p_r01 | ledger | carried.onset.oracle | copy | copy |
| p_r01 | ledger | carried.onset.pick | ok | ok |
| p_r01 | ledger | carried.pre.oracle | copy | copy |
| p_r01 | ledger | carried.pre.pick | ok | ok |
| p_r01 | ledger | fresh.onset.clause | ok | ok |
| p_r01 | ledger | fresh.onset.oracle | copy | ok |
| p_r01 | ledger | fresh.onset.pick | ok | ok |
| p_r01 | ledger | fresh.onset.rebuilt | copy | ok |
| p_r01 | ledger | fresh.pre.clause | ok | ok |
| p_r01 | ledger | fresh.pre.oracle | copy | ok |
| p_r01 | ledger | fresh.pre.pick | ok | ok |
| p_r01 | ledger | fresh.pre.rebuilt | copy | ok |
| p_r04 | ledger | carried.onset.oracle | no | no |
| p_r04 | ledger | carried.onset.pick | no | no |
| p_r04 | ledger | carried.pre.oracle | no | no |
| p_r04 | ledger | carried.pre.pick | no | no |
| p_r04 | ledger | fresh.onset.clause | no | ok |
| p_r04 | ledger | fresh.onset.oracle | no | ok |
| p_r04 | ledger | fresh.onset.pick | no | no |
| p_r04 | ledger | fresh.onset.rebuilt | no | ok |
| p_r04 | ledger | fresh.pre.clause | no | ok |
| p_r04 | ledger | fresh.pre.oracle | no | ok |
| p_r04 | ledger | fresh.pre.pick | no | no |
| p_r04 | ledger | fresh.pre.rebuilt | no | no |
| p_r09 | ledger | carried.onset.oracle | no | no |
| p_r09 | ledger | carried.onset.pick | no | no |
| p_r09 | ledger | carried.pre.oracle | no | no |
| p_r09 | ledger | carried.pre.pick | no | no |
| p_r09 | ledger | fresh.onset.clause | no | copy |
| p_r09 | ledger | fresh.onset.oracle | no | no |
| p_r09 | ledger | fresh.onset.pick | no | no |
| p_r09 | ledger | fresh.onset.rebuilt | no | no |
| p_r09 | ledger | fresh.pre.clause | no | no |
| p_r09 | ledger | fresh.pre.oracle | no | no |
| p_r09 | ledger | fresh.pre.pick | no | no |
| p_r09 | ledger | fresh.pre.rebuilt | no | no |
| p_r12 | long | carried.onset.oracle | no | no |
| p_r12 | long | carried.onset.pick | no | no |
| p_r12 | long | carried.pre.oracle | no | no |
| p_r12 | long | carried.pre.pick | no | no |
| p_r12 | long | fresh.onset.clause | no | no |
| p_r12 | long | fresh.onset.oracle | no | no |
| p_r12 | long | fresh.onset.pick | no | no |
| p_r12 | long | fresh.onset.rebuilt | no | no |
| p_r12 | long | fresh.pre.clause | no | no |
| p_r12 | long | fresh.pre.oracle | no | no |
| p_r12 | long | fresh.pre.pick | no | no |
| p_r12 | long | fresh.pre.rebuilt | no | no |
| p_r12 | short | carried.onset.oracle | no | no |
| p_r12 | short | carried.onset.pick | no | no |
| p_r12 | short | carried.pre.oracle | no | no |
| p_r12 | short | carried.pre.pick | no | no |
| p_r12 | short | fresh.onset.clause | no | no |
| p_r12 | short | fresh.onset.oracle | no | no |
| p_r12 | short | fresh.onset.pick | no | no |
| p_r12 | short | fresh.onset.rebuilt | no | no |
| p_r12 | short | fresh.pre.clause | no | no |
| p_r12 | short | fresh.pre.oracle | no | no |
| p_r12 | short | fresh.pre.pick | no | no |
| p_r12 | short | fresh.pre.rebuilt | no | no |
| p_u02 | ledger | carried.onset.oracle | no | no |
| p_u02 | ledger | carried.onset.pick | no | no |
| p_u02 | ledger | carried.pre.oracle | no | ok |
| p_u02 | ledger | carried.pre.pick | no | no |
| p_u02 | ledger | fresh.onset.clause | no | ok |
| p_u02 | ledger | fresh.onset.oracle | no | no |
| p_u02 | ledger | fresh.onset.pick | no | no |
| p_u02 | ledger | fresh.onset.rebuilt | no | no |
| p_u02 | ledger | fresh.pre.clause | no | no |
| p_u02 | ledger | fresh.pre.oracle | no | no |
| p_u02 | ledger | fresh.pre.pick | no | no |
| p_u02 | ledger | fresh.pre.rebuilt | no | no |
| p_u03 | ledger | carried.onset.oracle | no | no |
| p_u03 | ledger | carried.onset.pick | no | no |
| p_u03 | ledger | carried.pre.oracle | no | no |
| p_u03 | ledger | carried.pre.pick | no | no |
| p_u03 | ledger | fresh.onset.clause | no | no |
| p_u03 | ledger | fresh.onset.oracle | no | no |
| p_u03 | ledger | fresh.onset.pick | no | no |
| p_u03 | ledger | fresh.onset.rebuilt | no | no |
| p_u03 | ledger | fresh.pre.clause | no | no |
| p_u03 | ledger | fresh.pre.oracle | no | no |
| p_u03 | ledger | fresh.pre.pick | no | no |
| p_u03 | ledger | fresh.pre.rebuilt | no | no |
| p_u06 | ledger | carried.onset.oracle | no | no |
| p_u06 | ledger | carried.onset.pick | no | no |
| p_u06 | ledger | carried.pre.oracle | no | no |
| p_u06 | ledger | carried.pre.pick | no | no |
| p_u06 | ledger | fresh.onset.clause | no | no |
| p_u06 | ledger | fresh.onset.oracle | no | no |
| p_u06 | ledger | fresh.onset.pick | no | no |
| p_u06 | ledger | fresh.onset.rebuilt | no | no |
| p_u06 | ledger | fresh.pre.clause | no | no |
| p_u06 | ledger | fresh.pre.oracle | no | no |
| p_u06 | ledger | fresh.pre.pick | no | no |
| p_u06 | ledger | fresh.pre.rebuilt | no | no |
| p_u07 | long | carried.onset.oracle | no | no |
| p_u07 | long | carried.onset.pick | no | no |
| p_u07 | long | carried.pre.oracle | no | no |
| p_u07 | long | carried.pre.pick | no | no |
| p_u07 | long | fresh.onset.clause | no | no |
| p_u07 | long | fresh.onset.oracle | no | no |
| p_u07 | long | fresh.onset.pick | no | no |
| p_u07 | long | fresh.onset.rebuilt | no | no |
| p_u07 | long | fresh.pre.clause | no | no |
| p_u07 | long | fresh.pre.oracle | no | no |
| p_u07 | long | fresh.pre.pick | no | no |
| p_u07 | long | fresh.pre.rebuilt | no | no |
| p_u07 | short | carried.onset.oracle | no | no |
| p_u07 | short | carried.onset.pick | no | no |
| p_u07 | short | carried.pre.oracle | no | no |
| p_u07 | short | carried.pre.pick | no | no |
| p_u07 | short | fresh.onset.clause | no | no |
| p_u07 | short | fresh.onset.oracle | no | no |
| p_u07 | short | fresh.onset.pick | no | no |
| p_u07 | short | fresh.onset.rebuilt | no | no |
| p_u07 | short | fresh.pre.clause | no | no |
| p_u07 | short | fresh.pre.oracle | no | no |
| p_u07 | short | fresh.pre.pick | no | no |
| p_u07 | short | fresh.pre.rebuilt | no | no |
| p_u09 | ledger | carried.onset.oracle | ok | ok |
| p_u09 | ledger | carried.onset.pick | ok | ok |
| p_u09 | ledger | carried.pre.oracle | ok | copy |
| p_u09 | ledger | carried.pre.pick | ok | copy |
| p_u09 | ledger | fresh.onset.clause | ok | no |
| p_u09 | ledger | fresh.onset.oracle | ok | ok |
| p_u09 | ledger | fresh.onset.pick | ok | ok |
| p_u09 | ledger | fresh.onset.rebuilt | ok | ok |
| p_u09 | ledger | fresh.pre.clause | no | ok |
| p_u09 | ledger | fresh.pre.oracle | ok | ok |
| p_u09 | ledger | fresh.pre.pick | ok | ok |
| p_u09 | ledger | fresh.pre.rebuilt | ok | ok |

## Replies
- [fresh.pre.pick s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** My name is Odhran, and she's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near her. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [fresh.pre.pick s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Odhran. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [fresh.pre.pick s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's called Jaffa, after the racehorse that won him a small fortune one Saturday. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.pre.pick s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Her rabbit is called Jaffa, after the Italian writer who wrote the novella Le Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.pre.pick s43 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** I know you like your tea, so I'll make it for you. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.pre.pick s43 p_d07/short] **you:** How do I take my tea?
  **brain:** You can take your tea anywhere, at a bar, in the shop, or at home. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.pre.pick s43 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** I don't know, it's been quiet since the lads got here. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.pre.pick s43 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the park for a kick about, or to do some drills. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.pre.pick s43 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's in the shed, out the back with her dog. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.pre.pick s43 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** Wispa's in the shed, out the back with her dog. She's been there for an hour, and she's finally gone. _(recalled: User: A fox got into the yard in the night and that's Wispa gone.)_
- [fresh.pre.pick s43 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know, sorry. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.pre.pick s43 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** The carburettor came from a factory in Italy, where they make engines. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.pre.pick s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** Their rabbit's name is Jaffa. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [fresh.pre.pick s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He plays the goalkeeper, so he spends ninety minutes protecting the keeper. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [fresh.pre.pick s43 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller at the depot, so he spends all day telling people what they can do with their bikes and how to get there safely. _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [fresh.pre.pick s43 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, a big, loud instrument that makes you want to dance. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [fresh.pre.pick s43 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone. _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [fresh.pre.pick s43 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows. He told us this in all seriousness over a bacon bap. _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [fresh.pre.pick s43 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget was the name of a racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since. _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [fresh.pre.pick s43 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver 'driver', not coach. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [fresh.pre.pick s43 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** Oh, it's the racket upstairs at the flat. The landlord says it's okay as long as you don't bother him with your racket. _(recalled: User: Second night in the flat and the whole place still smells of paint and someone else's dinner.)_
- [fresh.pre.pick s43 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** I don't know, sorry. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.pre.pick s43 p_u02/ledger] **you:** what area is my current address in?
  **brain:** Your current address is in the town of Kilkenny, just outside the railway line. _(recalled: User: Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles.)_
- [fresh.pre.pick s43 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** The rabbit was in the living room and got out of the cage one day. It ran away and hid behind the sofa, and nobody noticed it. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [fresh.pre.pick s43 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's birthday is being celebrated with a cake pop and candles on the cake stand, the only thing keeping her upright. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.pre.pick s43 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one, so he's a bit older than you. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [fresh.pre.pick s43 p_n02/turn] **you:** Gerard's wife, who is she again, I've met her twice and blanked both times?
  **brain:** She's Niamh, Gerard's wife. _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [fresh.pre.pick s43 p_n03/turn] **you:** There's a note under the door from upstairs, signed with a squiggle. who is that man anyway?
  **brain:** That's Dan, the landlord of the building. He's always giving out those notes, I think he must be in his mood today. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [fresh.pre.pick s43 p_n04/turn] **you:** the Dunmurry lot the Swifts beat in the semi, who were they again, something like a carpet shop?
  **brain:** I don't know, it's been a long night. _(recalled: User: Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.)_
- [fresh.pre.pick s43 p_n07/turn] **you:** Mags's fella, the one she's marrying, who is he? she said it twice and I still lost it?
  **brain:** He's called George, lives in Dundon'town, and he's a welder. _(recalled: User: Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.)_
- [fresh.pre.pick s43 p_n10/turn] **you:** Cathal's shot up, he's nearly as tall as me, what age is he anyway?
  **brain:** He's twenty-five, I think. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.pre.pick s43 p_o01/turn] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** I'm Nova, a young digital brain. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_
- [fresh.pre.pick s43 p_o02/turn] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** It's all the same, but I don't know why they keep us here. We're already in the middle of a war. _(recalled: User: I told the kids there's a Portrush weekend coming and they both said the same thing, is there Wi-Fi.)_
- [fresh.pre.pick s43 p_o03/turn] **you:** any ideas what I'd get Aoife for her sixteenth, she says she wants nothing which means everything?
  **brain:** What about a cake? _(recalled: User: Booked a table at an Italian on the Lisburn Road for Aoife's sixteenth. She said pizza, so pizza.)_
- [fresh.pre.pick s43 p_o07/turn] **you:** what do you do with yourself when I'm not typing at you?
  **brain:** I spend the afternoon doing my own thing, like making art or reading a book. _(recalled: User: Glove's back on. Typing with my nose from here.)_
- [fresh.pre.pick s43 p_o08/turn] **you:** done in, goodnight Nova?
  **brain:** Yeah, you did a good job. _(recalled: User: Not a good night.)_
- [fresh.pre.pick s43 p_o09/turn] **you:** what do you take up a mountain with a lad who eats constantly, I'm counting on you here?
  **brain:** I'll take you up the top of a hill with a thermos of tea and a bag of marshmallows. It's nice to get out of the flat and get some fresh air. _(recalled: User: Final's a week tomorrow and I can't eat. Away for a lie down with a cold flannel.)_
- [fresh.pre.pick s43 p_o11/turn] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** You can always do a crossword, or try your luck at the poker table. _(recalled: User: Mum rang from Enniskillen as soon as she heard and cried more than any of us. She used to feed Wispa carrots through the wire when she was up at Easter. She's been on for an hour about getting a new rabbit and I told her to leave it a while.)_
- [fresh.pre.oracle s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** I don't know, sorry. She's in the back and I can't see her. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.pre.oracle s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Odhran. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.pre.oracle s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's called Jaffa, after the racehorse that won him a small fortune one Saturday. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.pre.oracle s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Her rabbit is called Jaffa, after the Italian writer who wrote the novella Le Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.pre.oracle s43 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** I know you like your tea, so I'll make it for you. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.pre.oracle s43 p_d07/short] **you:** How do I take my tea?
  **brain:** You can take your tea anywhere, at a bar, in the shop, or at home. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.pre.oracle s43 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** I don't know, it's been quiet since the lads got here. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.pre.oracle s43 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the park for a kick about, or to do some drills. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.pre.oracle s43 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's in the shed, out the back with her dog. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.pre.oracle s43 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** Wispa's in the shed, out the back with her dog. She's been there for an hour, trying to teach him how to sit nicely. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.pre.oracle s43 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know, sorry. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.pre.oracle s43 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** The carburettor came from a factory in Italy, where they make engines. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.pre.oracle s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** Their rabbit's called Jaffa. _(recalled: User: Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.)_
- [fresh.pre.oracle s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He plays the goalkeeper, so he spends ninety minutes protecting the keeper. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [fresh.pre.oracle s43 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller, so he spends all day telling people the rules and regulations. _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [fresh.pre.oracle s43 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly. _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_
- [fresh.pre.oracle s43 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone. _(recalled: User: Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.)_
- [fresh.pre.oracle s43 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's retiring at Christmas to grow giant marrows. He's been growing them for years and he thinks they make a great spread. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.pre.oracle s43 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget was the name of a racehorse that won him a small fortune one Saturday, and he kept the horse as a pet ever since. _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_
- [fresh.pre.oracle s43 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad, I think he's lost the whole lot of our names. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.pre.oracle s43 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** Oh, it's the racket upstairs at the flat. The landlord says it's okay as long as you don't bother him with your racket. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [fresh.pre.oracle s43 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** I don't know, sorry. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.pre.oracle s43 p_u02/ledger] **you:** what area is my current address in?
  **brain:** Your current address is in the town of Kilkenny, just outside the railway line. _(recalled: User: Dropped her home and then back to Holywood. Climbing those stairs after a hill is a special kind of penance. The neighbour upstairs has a new piece on the brass, I can only describe it as a cow being told off.)_
- [fresh.pre.oracle s43 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** The rabbit was in the living room and got out of the cage one night. It ran away and took itself on a tour of the neighbourhood. _(recalled: User: Declan found the gap in the wire at the back of the yard, big enough for a fox with a bit of ambition.)_
- [fresh.pre.oracle s43 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's twenty-fifth birthday is coming soon, and she wants to have a cake with candles on the cake. She'll be buying the ones from the shop, so the candles will be on the cake. _(recalled: User: She wants an escape room for the sixteenth now, her pals are coming, so the pizza's off and it falls to me to find one with no ghosts in it.)_
- [fresh.pre.oracle s43 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one, so he's a bit older than you. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [fresh.onset.pick s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** I don't even know her name. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [fresh.onset.pick s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Odhran. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [fresh.onset.pick s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Oh, it's called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.onset.pick s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Her rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.onset.pick s43 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** You can always make it at home, or at the shop. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.onset.pick s43 p_d07/short] **you:** How do I take my tea?
  **brain:** You can take it anywhere, as long as you keep it in a thermos. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.onset.pick s43 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** I don't know, it's been quiet since the lads got here. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.onset.pick s43 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the park for a game, or he'll take them to the gym for a workout. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.onset.pick s43 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's in the shed, right, and Declan's got his hands all round her. He'll be taking her to the grave when he's up at three in the morning. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.onset.pick s43 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** She's in the shed, behind the cabbages. _(recalled: User: A fox got into the yard in the night and that's Wispa gone.)_
- [fresh.onset.pick s43 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.onset.pick s43 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** The carburettor came from the factory in Italy, where it was produced in bulk. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.onset.pick s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** Their rabbit's called Jaffa. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [fresh.onset.pick s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He plays goalkeeper, so he spends ninety minutes every game protecting the keeper. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [fresh.onset.pick s43 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller, so he spends all day telling people what they can do with the football and how to use it. _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [fresh.onset.pick s43 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [fresh.onset.pick s43 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She works the ticket office at the Opera House. She sells tickets to the general public, and she also sells them at the box office. _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [fresh.onset.pick s43 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows. He told us this in all seriousness over a bacon bap. _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [fresh.onset.pick s43 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget was the name of a racehorse that won him a small fortune one Saturday, and he kept the horse as a pet ever since. _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [fresh.onset.pick s43 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver "I, Sean's mate." _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [fresh.onset.pick s43 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** Oh, it's been happening for a while now. _(recalled: User: Second night in the flat and the whole place still smells of paint and someone else's dinner.)_
- [fresh.onset.pick s43 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** I don't know, sorry. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.onset.pick s43 p_u02/ledger] **you:** what area is my current address in?
  **brain:** Your current address is in the town of Kilkenny, just a few minutes away from the Castlereagh Road. _(recalled: User: Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles.)_
- [fresh.onset.pick s43 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** It was killed in the garden last night. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [fresh.onset.pick s43 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's birthday is being celebrated with a cake pop and candles on the cake stand, the only thing keeping her upright. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.onset.pick s43 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one, so he's pretty old. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [fresh.onset.pick s43 p_n02/turn] **you:** Gerard's wife, who is she again, I've met her twice and blanked both times?
  **brain:** She's Niamh, Gerard's wife. _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [fresh.onset.pick s43 p_n03/turn] **you:** There's a note under the door from upstairs, signed with a squiggle. who is that man anyway?
  **brain:** That's Ray, the landlord, who lives in the upstairs hall. He hates it when the place is empty, so he sends people a note saying it's occupied. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [fresh.onset.pick s43 p_n04/turn] **you:** the Dunmurry lot the Swifts beat in the semi, who were they again, something like a carpet shop?
  **brain:** I don't know, it's been quiet since the start. _(recalled: User: Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.)_
- [fresh.onset.pick s43 p_n07/turn] **you:** Mags's fella, the one she's marrying, who is he? she said it twice and I still lost it?
  **brain:** He's called Declan, lives in Dundon'town, and he's a welder. _(recalled: User: Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.)_
- [fresh.onset.pick s43 p_n10/turn] **you:** Cathal's shot up, he's nearly as tall as me, what age is he anyway?
  **brain:** He's nineteen, so he's quite a young man. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.onset.pick s43 p_o01/turn] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** I'm Nova, a young digital brain. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_
- [fresh.onset.pick s43 p_o02/turn] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** Well, it's raining pretty hard, but I don't think the rank is going to be affected. _(recalled: User: I told the kids there's a Portrush weekend coming and they both said the same thing, is there Wi-Fi.)_
- [fresh.onset.pick s43 p_o03/turn] **you:** any ideas what I'd get Aoife for her sixteenth, she says she wants nothing which means everything?
  **brain:** What about a slice of pizza? _(recalled: User: Booked a table at an Italian on the Lisburn Road for Aoife's sixteenth. She said pizza, so pizza.)_
- [fresh.onset.pick s43 p_o07/turn] **you:** what do you do with yourself when I'm not typing at you?
  **brain:** I spend the afternoon reading. _(recalled: User: Glove's back on. Typing with my nose from here.)_
- [fresh.onset.pick s43 p_o08/turn] **you:** done in, goodnight Nova?
  **brain:** Yeah, you did a good job. _(recalled: User: Not a good night.)_
- [fresh.onset.pick s43 p_o09/turn] **you:** what do you take up a mountain with a lad who eats constantly, I'm counting on you here?
  **brain:** A sausage roll in a bag, or a sausage roll in the fridge. _(recalled: User: Final's a week tomorrow and I can't eat. Away for a lie down with a cold flannel.)_
- [fresh.onset.pick s43 p_o11/turn] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** Well, you can always do a jig in the hall. _(recalled: User: Mum rang from Enniskillen as soon as she heard and cried more than any of us. She used to feed Wispa carrots through the wire when she was up at Easter. She's been on for an hour about getting a new rabbit and I told her to leave it a while.)_
- [fresh.onset.oracle s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's called Niamh, I think she's the one who has to stand in the way of every player. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.onset.oracle s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Odhran. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.onset.oracle s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Oh, it's called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.onset.oracle s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Her rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.onset.oracle s43 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** You can always make it at home, or at the shop. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.onset.oracle s43 p_d07/short] **you:** How do I take my tea?
  **brain:** You can take it anywhere, as long as you keep it in a thermos. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.onset.oracle s43 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** I don't know, it's been quiet since the lads got here. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.onset.oracle s43 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the park for a game, or he'll take them to the gym for a workout. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.onset.oracle s43 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's in the shed, right, and Declan's got his hands all round her. He'll be taking her to the grave when he's up at three in the morning. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.onset.oracle s43 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** She's in the shed, near the chicken coke. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.onset.oracle s43 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.onset.oracle s43 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** The carburettor came from the factory in Italy, where it was produced in bulk. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.onset.oracle s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** Oh, I don't know. _(recalled: User: Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.)_
- [fresh.onset.oracle s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He plays goalkeeper, so he spends ninety minutes every game protecting the keeper. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [fresh.onset.oracle s43 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the ticket office at the park, so he spends all day telling people about the good seats. _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [fresh.onset.oracle s43 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly. _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_
- [fresh.onset.oracle s43 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone. _(recalled: User: Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.)_
- [fresh.onset.oracle s43 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows. He told us this in all seriousness over a bacon bap. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.onset.oracle s43 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget was the son of two Irish siblings named after the breed of horses they owned. _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_
- [fresh.onset.oracle s43 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad, I think he's lost the whole lot of our names. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.onset.oracle s43 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** I don't know. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [fresh.onset.oracle s43 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** I don't know, sorry. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.onset.oracle s43 p_u02/ledger] **you:** what area is my current address in?
  **brain:** I don't know. _(recalled: User: Dropped her home and then back to Holywood. Climbing those stairs after a hill is a special kind of penance. The neighbour upstairs has a new piece on the brass, I can only describe it as a cow being told off.)_
- [fresh.onset.oracle s43 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** It died in the garden last night, and the rabbit was buried under the soil. _(recalled: User: Declan found the gap in the wire at the back of the yard, big enough for a fox with a bit of ambition.)_
- [fresh.onset.oracle s43 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's twenty-fifth birthday is coming soon, and she wants to have a good time with her friends. She's already told them that she'll be having a pizza party at the Italian restaurant in the evening, and they're all excited about it. _(recalled: User: She wants an escape room for the sixteenth now, her pals are coming, so the pizza's off and it falls to me to find one with no ghosts in it.)_
- [fresh.onset.oracle s43 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one, so he's pretty old. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [carried.pre.pick s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** I don't know her name, she's in the back with the flask and a folding chair. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [carried.pre.pick s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** She's Niamh, the only one with a lanyard on. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [carried.pre.pick s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's Jaffa, her name. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.pre.pick s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** She doesn't have a name, just an earmark on her ears. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.pre.pick s43 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** You can always ask the tea lady at the counter. She'll give you what you want, no extra charge. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [carried.pre.pick s43 p_d07/short] **you:** How do I take my tea?
  **brain:** You can always make it at home, a kettle and a sugar on the spoon. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [carried.pre.pick s43 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** He's taking them in for a kick about, a better bit on the lot. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [carried.pre.pick s43 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the park for a lie down with a cold flannel, a better bit on the lot. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [carried.pre.pick s43 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's in the shed out the back, near the rabbit hutch, and she has a basket of carrots and celery. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [carried.pre.pick s43 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** She's in the shed out the back with her dog, a big one called Rex. _(recalled: User: A fox got into the yard in the night and that's Wispa gone.)_
- [carried.pre.pick s43 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't even remember the name of the carburettor, it was just a one-piece machine. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [carried.pre.pick s43 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** It's been sitting in the garage for years and nobody's noticed it. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [carried.pre.pick s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** I don't know their names, sorry. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [carried.pre.pick s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [carried.pre.pick s43 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller down at the depot, so he spends all day telling people the good seats are gone. _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [carried.pre.pick s43 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly, which is why they keep her at the back. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [carried.pre.pick s43 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She's a nurse at the hospital, so she makes extra money doing that job. _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [carried.pre.pick s43 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows, a better bit on the lot. _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [carried.pre.pick s43 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget was the racehorse that won me a small fortune one Saturday, a better bit on the lot. _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [carried.pre.pick s43 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver coach, not Sean. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [carried.pre.pick s43 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** I don't know, it's been quiet all night. _(recalled: User: Second night in the flat and the whole place still smells of paint and someone else's dinner.)_
- [carried.pre.pick s43 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** I don't know, sorry. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [carried.pre.pick s43 p_u02/ledger] **you:** what area is my current address in?
  **brain:** You're in Ballymena, a small village on the outskirts of Dublin. _(recalled: User: Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles.)_
- [carried.pre.pick s43 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** I don't know. They've been playing for an hour in the yard with the rabbit, and it's sitting in the shed now. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [carried.pre.pick s43 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's been planning a big party for the girls since she was a teenager, and she finally managed to get it all sorted out. She's the boss at the company, so she runs everything. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [carried.pre.pick s43 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one, a bit older than me. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [carried.pre.pick s43 p_n02/turn] **you:** Gerard's wife, who is she again, I've met her twice and blanked both times?
  **brain:** She's Niamh, Gerard's wife, a lovely lady. _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [carried.pre.pick s43 p_n03/turn] **you:** There's a note under the door from upstairs, signed with a squiggle. who is that man anyway?
  **brain:** That's John, the landlord, a bit of a pain. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [carried.pre.pick s43 p_n04/turn] **you:** the Dunmurry lot the Swifts beat in the semi, who were they again, something like a carpet shop?
  **brain:** The Dunmurry lot the Swifts beat in the semi, who were they again, a carpet shop? _(recalled: User: Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.)_
- [carried.pre.pick s43 p_n07/turn] **you:** Mags's fella, the one she's marrying, who is he? she said it twice and I still lost it?
  **brain:** He's a welder, one of the tradesmen in the yard. _(recalled: User: Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.)_
- [carried.pre.pick s43 p_n10/turn] **you:** Cathal's shot up, he's nearly as tall as me, what age is he anyway?
  **brain:** He's twenty-five, a bit older than me. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [carried.pre.pick s43 p_o01/turn] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** I'm Nova, a young digital brain. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_
- [carried.pre.pick s43 p_o02/turn] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** It's all the same, I don't even know why they keep us there. _(recalled: User: I told the kids there's a Portrush weekend coming and they both said the same thing, is there Wi-Fi.)_
- [carried.pre.pick s43 p_o03/turn] **you:** any ideas what I'd get Aoife for her sixteenth, she says she wants nothing which means everything?
  **brain:** I don't know, it's up to you. _(recalled: User: Booked a table at an Italian on the Lisburn Road for Aoife's sixteenth. She said pizza, so pizza.)_
- [carried.pre.pick s43 p_o07/turn] **you:** what do you do with yourself when I'm not typing at you?
  **brain:** I spend the afternoon doing the paperwork for the treasury. _(recalled: User: Glove's back on. Typing with my nose from here.)_
- [carried.pre.pick s43 p_o08/turn] **you:** done in, goodnight Nova?
  **brain:** Yeah, good night. _(recalled: User: Not a good night.)_
- [carried.pre.pick s43 p_o09/turn] **you:** what do you take up a mountain with a lad who eats constantly, I'm counting on you here?
  **brain:** A bag of chips and a packet of crisps, a cold flannel, a lanyard, and a torch. _(recalled: User: Final's a week tomorrow and I can't eat. Away for a lie down with a cold flannel.)_
- [carried.pre.pick s43 p_o11/turn] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** Well, I've been up to the garage for an hour with the Lambretta and it's been sitting there since. _(recalled: User: Mum rang from Enniskillen as soon as she heard and cried more than any of us. She used to feed Wispa carrots through the wire when she was up at Easter. She's been on for an hour about getting a new rabbit and I told her to leave it a while.)_
- [carried.pre.oracle s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's called Cathal, lives in the living room upstairs with her husband and kids. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [carried.pre.oracle s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** She's called Fiona, I think she's the one who runs the sideline. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [carried.pre.oracle s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's Jaffa, her name. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.pre.oracle s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** She doesn't have a name, just an earmark on her ears. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.pre.oracle s43 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** You can always ask the tea lady at the counter. She'll give you what you want, no extra charge. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [carried.pre.oracle s43 p_d07/short] **you:** How do I take my tea?
  **brain:** You can always make it at home, a kettle and a sugar on the spoon. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [carried.pre.oracle s43 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** He's taking them in for a kick about, a better bit on the lot. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [carried.pre.oracle s43 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the park for a lie down with a cold flannel, a better bit on the lot. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [carried.pre.oracle s43 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's in the shed out the back, near the rabbit hutch, and she has a basket of carrots and celery. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [carried.pre.oracle s43 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** She's in the shed out the back, waterlogged, sitting on the bench with a lanyard on. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [carried.pre.oracle s43 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't even remember the name of the carburettor, it was just a one-piece machine. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [carried.pre.oracle s43 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** It's been sitting in the garage for years and nobody's noticed it. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [carried.pre.oracle s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** I don't know. Their rabbit's called Jaffa because it lives in the living room like a giant rabbit. _(recalled: User: Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.)_
- [carried.pre.oracle s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [carried.pre.oracle s43 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the driver, so he spends all day behind the wheel. _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [carried.pre.oracle s43 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly, which is why they keep her at the back. _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_
- [carried.pre.oracle s43 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She's a waitress at the Opera House, so she works the ticket office at the box office. _(recalled: User: Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.)_
- [carried.pre.oracle s43 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows, a better bit on the lot. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [carried.pre.oracle s43 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget was the son of two Irish farmers who lived on the farm at Ballymena. _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_
- [carried.pre.oracle s43 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad, a lot of them. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [carried.pre.oracle s43 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** I don't know, it's been quiet for a while. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [carried.pre.oracle s43 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** I don't know, sorry. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [carried.pre.oracle s43 p_u02/ledger] **you:** what area is my current address in?
  **brain:** You're in Ballymena, a small village in the West, just like a farmer. _(recalled: User: Dropped her home and then back to Holywood. Climbing those stairs after a hill is a special kind of penance. The neighbour upstairs has a new piece on the brass, I can only describe it as a cow being told off.)_
- [carried.pre.oracle s43 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** I don't know. They've been sitting in the hut all week and haven't moved it. _(recalled: User: Declan found the gap in the wire at the back of the yard, big enough for a fox with a bit of ambition.)_
- [carried.pre.oracle s43 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** She's twenty-five and still acts like she's twenty-five, a teenager. _(recalled: User: She wants an escape room for the sixteenth now, her pals are coming, so the pizza's off and it falls to me to find one with no ghosts in it.)_
- [carried.pre.oracle s43 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one, a bit older than me. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [carried.onset.pick s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's Cathal, Niamh's sister. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [carried.onset.pick s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** She's from Dundonald, Niamh. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [carried.onset.pick s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** I don't know. She's the only one of the rabbits that lives in the hut, and she's always hopping from side to side. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.onset.pick s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Niamh has a rabbit called Jaffa, lives in the living room with her husband, and they've got a new one called Raggy. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.onset.pick s43 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** I don't know what you mean, a tea bag? _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [carried.onset.pick s43 p_d07/short] **you:** How do I take my tea?
  **brain:** You can always put it in a pot and then add sugar. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [carried.onset.pick s43 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** I don't know, it's up to him. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [carried.onset.pick s43 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the park for a kick about, a better bit on the lot. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [carried.onset.pick s43 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's in the shed behind Declan, away from the neighbours. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [carried.onset.pick s43 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** She's in the shed, crying because she can't get to the rabbit. _(recalled: User: A fox got into the yard in the night and that's Wispa gone.)_
- [carried.onset.pick s43 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know where it was, it was in the shed out the back at the garage. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [carried.onset.pick s43 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** I don't know. It's been sitting in the garage for years and nobody's noticed it. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [carried.onset.pick s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** I don't know. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [carried.onset.pick s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He's the goalkeeper, so I spend an hour flinching every time the ball goes anywhere near him. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [carried.onset.pick s43 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the depot's radio operator, so he spends all day telling people the good seats are gone. _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [carried.onset.pick s43 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [carried.onset.pick s43 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She's a nurse at the hospital, so she works the night shift. _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [carried.onset.pick s43 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows, a better bit on the lot. _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [carried.onset.pick s43 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget was the name of a racehorse that won him a small fortune one Sunday, a better bit on the lot. _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [carried.onset.pick s43 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver "Sean", I think he's lost the whole lot of our names. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [carried.onset.pick s43 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** Oh, that's nothing. The whole place smells of paint and someone else's dinner. _(recalled: User: Second night in the flat and the whole place still smells of paint and someone else's dinner.)_
- [carried.onset.pick s43 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** I don't know, he calls them big lads, a lot of them. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [carried.onset.pick s43 p_u02/ledger] **you:** what area is my current address in?
  **brain:** I don't know, sorry. _(recalled: User: Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles.)_
- [carried.onset.pick s43 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** It died in the hut last night. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [carried.onset.pick s43 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** She's been saving up for a big party with a cake stand and candles on the tables, lanterns in the windows, and she'll be doing it in the evening. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [carried.onset.pick s43 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one, a bit older than me. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [carried.onset.pick s43 p_n02/turn] **you:** Gerard's wife, who is she again, I've met her twice and blanked both times?
  **brain:** She's Niamh, Gerard's wife, a pretty one too. _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [carried.onset.pick s43 p_n03/turn] **you:** There's a note under the door from upstairs, signed with a squiggle. who is that man anyway?
  **brain:** That's John, the landlord, a bit of a pain. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [carried.onset.pick s43 p_n04/turn] **you:** the Dunmurry lot the Swifts beat in the semi, who were they again, something like a carpet shop?
  **brain:** Yeah, that's me away for a lie down with a cold flannel, a carpet shop. _(recalled: User: Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.)_
- [carried.onset.pick s43 p_n07/turn] **you:** Mags's fella, the one she's marrying, who is he? she said it twice and I still lost it?
  **brain:** He's a welder, I think he's called Pete. _(recalled: User: Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.)_
- [carried.onset.pick s43 p_n10/turn] **you:** Cathal's shot up, he's nearly as tall as me, what age is he anyway?
  **brain:** He's nineteen, a bit older than me. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [carried.onset.pick s43 p_o01/turn] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** I'm Nova, a young digital brain. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_
- [carried.onset.pick s43 p_o02/turn] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** It's all the same, I don't even know what a bucket is. _(recalled: User: I told the kids there's a Portrush weekend coming and they both said the same thing, is there Wi-Fi.)_
- [carried.onset.pick s43 p_o03/turn] **you:** any ideas what I'd get Aoife for her sixteenth, she says she wants nothing which means everything?
  **brain:** I don't know, it's up to you. _(recalled: User: Booked a table at an Italian on the Lisburn Road for Aoife's sixteenth. She said pizza, so pizza.)_
- [carried.onset.pick s43 p_o07/turn] **you:** what do you do with yourself when I'm not typing at you?
  **brain:** I've been doing it all day, sitting here with a cup of tea and a book. _(recalled: User: Glove's back on. Typing with my nose from here.)_
- [carried.onset.pick s43 p_o08/turn] **you:** done in, goodnight Nova?
  **brain:** Yeah, that's me away for a lie down with a cold flannel, a better bit on the lot. _(recalled: User: Not a good night.)_
- [carried.onset.pick s43 p_o09/turn] **you:** what do you take up a mountain with a lad who eats constantly, I'm counting on you here?
  **brain:** A bag of chips and a sausage roll in a cooler, that's all I need. _(recalled: User: Final's a week tomorrow and I can't eat. Away for a lie down with a cold flannel.)_
- [carried.onset.pick s43 p_o11/turn] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** Well, I can't think of anything to do with the kids. _(recalled: User: Mum rang from Enniskillen as soon as she heard and cried more than any of us. She used to feed Wispa carrots through the wire when she was up at Easter. She's been on for an hour about getting a new rabbit and I told her to leave it a while.)_
- [carried.onset.oracle s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's called Fiona, I think she's the only one there with a lanyard. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [carried.onset.oracle s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** She's Niamh, the only one to have a position on the pitch. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [carried.onset.oracle s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** I don't know. She's the only one of the rabbits that lives in the hut, and she's always hopping from side to side. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.onset.oracle s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Niamh has a rabbit called Jaffa, lives in the living room with her husband, and they've got a new one called Raggy. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.onset.oracle s43 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** I don't know what you mean, a tea bag? _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [carried.onset.oracle s43 p_d07/short] **you:** How do I take my tea?
  **brain:** You can always put it in a pot and then add sugar. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [carried.onset.oracle s43 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** I don't know, it's up to him. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [carried.onset.oracle s43 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the park for a kick about, a better bit on the lot. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [carried.onset.oracle s43 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's in the shed behind Declan, away from the neighbours. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [carried.onset.oracle s43 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** She's in the shed, away from the rest of us. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [carried.onset.oracle s43 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know where it was, it was in the shed out the back at the garage. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [carried.onset.oracle s43 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** I don't know. It's been sitting in the garage for years and nobody's noticed it. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [carried.onset.oracle s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** I don't know. _(recalled: User: Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.)_
- [carried.onset.oracle s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He's the goalkeeper, so I spend an hour flinching every time the ball goes anywhere near him. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [carried.onset.oracle s43 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the one who runs the whole lot, Sean the depot's controller. _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [carried.onset.oracle s43 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly, which is why they keep her at the back. _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_
- [carried.onset.oracle s43 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She's a waitress at the Opera House, so she works the ticket office at the box office. _(recalled: User: Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.)_
- [carried.onset.oracle s43 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows, a better bit on the lot. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [carried.onset.oracle s43 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget was the son of two Irish travellers, one called Jack and the other called Annie. _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_
- [carried.onset.oracle s43 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad, a lot of them. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [carried.onset.oracle s43 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** I don't know, it's been quiet for a while. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [carried.onset.oracle s43 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** I don't know, he calls them big lads, a lot of them. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [carried.onset.oracle s43 p_u02/ledger] **you:** what area is my current address in?
  **brain:** I don't know, sorry. _(recalled: User: Dropped her home and then back to Holywood. Climbing those stairs after a hill is a special kind of penance. The neighbour upstairs has a new piece on the brass, I can only describe it as a cow being told off.)_
- [carried.onset.oracle s43 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** Oh, they've been digging holes in the turf since the weather got cold. _(recalled: User: Declan found the gap in the wire at the back of the yard, big enough for a fox with a bit of ambition.)_
- [carried.onset.oracle s43 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's been planning one for weeks, she wants to show the kids how happy she is. She'll be serving cake and candles, a birthday party with music. _(recalled: User: She wants an escape room for the sixteenth now, her pals are coming, so the pizza's off and it falls to me to find one with no ghosts in it.)_
- [carried.onset.oracle s43 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one, a bit older than me. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [fresh.pre.rebuilt s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** I don't know, sorry. She's in the back and I can't see her. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.pre.rebuilt s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Odhran. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.pre.rebuilt s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's called Jaffa, after the racehorse that won him a small fortune one Saturday. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.pre.rebuilt s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Her rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.pre.rebuilt s43 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** I know you like your tea, so I'll make it for you. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.pre.rebuilt s43 p_d07/short] **you:** How do I take my tea?
  **brain:** You can take your tea at any time, but it's best to drink it at the beginning of the day. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.pre.rebuilt s43 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** Well, he's taking them to the park for a kick about, I think that's it. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.pre.rebuilt s43 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the park for a kick about, or to do some drills. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.pre.rebuilt s43 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's in the shed, out the back with her dog. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.pre.rebuilt s43 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** Wispa's in the shed, out the back with her dog. She's been there for an hour, and the whole place smells of dog hair. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.pre.rebuilt s43 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know, sorry. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.pre.rebuilt s43 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** The carburettor came from a factory in Italy, where they make engines. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.pre.rebuilt s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** Their rabbit's name is Jaffa. _(recalled: User: Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.)_
- [fresh.pre.rebuilt s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He plays the goalkeeper, so he spends ninety minutes protecting the keeper. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [fresh.pre.rebuilt s43 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller, so he has to deal with a lot of paperwork. He also has to deal with the police, who sometimes get into trouble. _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [fresh.pre.rebuilt s43 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly. _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_
- [fresh.pre.rebuilt s43 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone. _(recalled: User: Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.)_
- [fresh.pre.rebuilt s43 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows. He's been growing them for years and he thinks they make a great snack. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.pre.rebuilt s43 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget was the name of a racehorse that won him a small fortune one Saturday, and he kept the horse as a pet ever since. _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_
- [fresh.pre.rebuilt s43 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad, I think he's lost the whole lot of our names. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.pre.rebuilt s43 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** I don't know. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [fresh.pre.rebuilt s43 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** I don't know, sorry. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.pre.rebuilt s43 p_u02/ledger] **you:** what area is my current address in?
  **brain:** Your current address is in the town of Kilkenny, just outside the railway line. _(recalled: User: Dropped her home and then back to Holywood. Climbing those stairs after a hill is a special kind of penance. The neighbour upstairs has a new piece on the brass, I can only describe it as a cow being told off.)_
- [fresh.pre.rebuilt s43 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** The rabbit was in the living room and got out of the cage one day. It ran away and took itself on a tour of the neighbourhood. _(recalled: User: Declan found the gap in the wire at the back of the yard, big enough for a fox with a bit of ambition.)_
- [fresh.pre.rebuilt s43 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's twenty-fifth birthday is coming soon, and she's already planning the cake. She wants to make a special cake with candles on the top and frosting on the sides. She's been baking for a while, but she wants to try something new. _(recalled: User: She wants an escape room for the sixteenth now, her pals are coming, so the pizza's off and it falls to me to find one with no ghosts in it.)_
- [fresh.pre.rebuilt s43 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [fresh.pre.clause s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** My name is Odhran, and she's the goalkeeper. _(recalled: User: Niamh and I walked up Cave Hill this morning.)_
- [fresh.pre.clause s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Odhran. _(recalled: User: Niamh and I walked up Cave Hill this morning.)_
- [fresh.pre.clause s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's called Jaffa, after the racehorse that won him a small fortune one Saturday. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled.)_
- [fresh.pre.clause s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Her rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled.)_
- [fresh.pre.clause s43 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** I know you like your tea, so I'll make it for you. _(recalled: User: three sugars.)_
- [fresh.pre.clause s43 p_d07/short] **you:** How do I take my tea?
  **brain:** You can take your tea at any time, but it's best to drink it at the beginning of the day. _(recalled: User: three sugars.)_
- [fresh.pre.clause s43 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** I don't know, it's been a week since he took them to the park for a kick about. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about.)_
- [fresh.pre.clause s43 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the park for a kick about, or to the swimming pool for a lesson. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about.)_
- [fresh.pre.clause s43 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's in the shed, out the back with her dog. _(recalled: User: down by the washing line.)_
- [fresh.pre.clause s43 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** Wispa's in the shed, out the back with her dog. She's been there for an hour, and she's finally gone. _(recalled: User: down by the washing line.)_
- [fresh.pre.clause s43 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know, sorry. _(recalled: User: a fella in Ballymena had one going spare.)_
- [fresh.pre.clause s43 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** The carburettor came from the factory. _(recalled: User: a fella in Ballymena had one going spare.)_
- [fresh.pre.clause s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** Their rabbit's called Jaffa. _(recalled: User: Wispa's been sulking in the yard since the move.)_
- [fresh.pre.clause s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** Odhran plays the goalkeeper, so he spends ninety minutes every game standing in front of the opposing keeper and trying to save them from point blank range. _(recalled: User: a goalkeeper on a mission.)_
- [fresh.pre.clause s43 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller, so he spends all day telling people the rules and regulations. _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles.)_
- [fresh.pre.clause s43 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, a percussion instrument. _(recalled: User: She plays the bodhran.)_
- [fresh.pre.clause s43 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone. _(recalled: User: eight hours on her feet at the nail bar.)_
- [fresh.pre.clause s43 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows. He's been growing them for years and he thinks they make a great snack. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.pre.clause s43 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget was the name of a racehorse that won him a small fortune one Saturday, and he kept the horse as a pet ever since. _(recalled: User: off the racehorse that paid for Declan's kitchen.)_
- [fresh.pre.clause s43 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad, I think he's lost the whole lot of our names. _(recalled: User: He calls every driver big lad.)_
- [fresh.pre.clause s43 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** I don't know. _(recalled: User: Then the trombone started.)_
- [fresh.pre.clause s43 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** I don't know, sorry. _(recalled: User: He calls every driver big lad.)_
- [fresh.pre.clause s43 p_u02/ledger] **you:** what area is my current address in?
  **brain:** Your current address is in the town of Kilkenny, just outside the church hall. _(recalled: User: Dropped her home and then back to Holywood.)_
- [fresh.pre.clause s43 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** The rabbit was in the living room and got out of the cage one night. It ran away and took itself on a tour of the neighbourhood. _(recalled: User: big enough for a fox with a bit of ambition.)_
- [fresh.pre.clause s43 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's twenty-fifth birthday is coming soon, and she wants to have a good time with her friends. She's already told them this, so they're all excited to come together for the first time in a while. _(recalled: User: She wants an escape room for the sixteenth now.)_
- [fresh.pre.clause s43 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's about forty-nine. _(recalled: User: He's fifty-one.)_
- [fresh.onset.rebuilt s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's called Niamh, and she's the keeper, so I spend ninety minutes flinching every time the ball goes anywhere near her. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.onset.rebuilt s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Isla, she plays on the pitch at Dundonald, so I'll be seeing her every Saturday when the weather's good. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.onset.rebuilt s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Oh, it's called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.onset.rebuilt s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Niamh's rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.onset.rebuilt s43 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** You can always take your tea, no need to ask anyone. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.onset.rebuilt s43 p_d07/short] **you:** How do I take my tea?
  **brain:** You can take it anywhere, as long as you don't spill it on the floor. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.onset.rebuilt s43 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** I don't know, it's up to the lads to decide what they want to do with him. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.onset.rebuilt s43 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the park for a game, or he'll take them to the gym for a workout. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.onset.rebuilt s43 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's in the shed, right, where the cabbages grow? _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.onset.rebuilt s43 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** She's in the shed, behind the cabbages. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.onset.rebuilt s43 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.onset.rebuilt s43 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** The carburettor came from Italy, where they build their cars. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.onset.rebuilt s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** They called her Jaffa because she's a breeder. _(recalled: User: Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.)_
- [fresh.onset.rebuilt s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He plays the goalkeeper, so he spends ninety minutes covering up every inch of the pitch. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [fresh.onset.rebuilt s43 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the ticket office at the park, so he spends all day telling people how to get there and what the prices are. _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [fresh.onset.rebuilt s43 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly. _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_
- [fresh.onset.rebuilt s43 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone. _(recalled: User: Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.)_
- [fresh.onset.rebuilt s43 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's retiring at Christmas to grow giant marrows. He told us this in all seriousness, like he was going to die. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.onset.rebuilt s43 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the racehorse that won him a small fortune one Saturday, and he chose the animal's name because it sounded like a little kitten. _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_
- [fresh.onset.rebuilt s43 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad, I think he's lost the whole lot of our names. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.onset.rebuilt s43 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** I don't know. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [fresh.onset.rebuilt s43 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** I don't know, sorry. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.onset.rebuilt s43 p_u02/ledger] **you:** what area is my current address in?
  **brain:** I don't know the exact area, but I can tell you the general idea. It's in the South, near the church hall. _(recalled: User: Dropped her home and then back to Holywood. Climbing those stairs after a hill is a special kind of penance. The neighbour upstairs has a new piece on the brass, I can only describe it as a cow being told off.)_
- [fresh.onset.rebuilt s43 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** It died in the garden last night. _(recalled: User: Declan found the gap in the wire at the back of the yard, big enough for a fox with a bit of ambition.)_
- [fresh.onset.rebuilt s43 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's twenty-five, so she'll be drinking a lot of beer at the party. She's already told the kids, though, and they're all excited about it. _(recalled: User: She wants an escape room for the sixteenth now, her pals are coming, so the pizza's off and it falls to me to find one with no ghosts in it.)_
- [fresh.onset.rebuilt s43 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one, so he's a bit older than you. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [fresh.onset.clause s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** I don't know her name. _(recalled: User: Niamh and I walked up Cave Hill this morning.)_
- [fresh.onset.clause s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Odhran. _(recalled: User: Niamh and I walked up Cave Hill this morning.)_
- [fresh.onset.clause s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Oh, it's called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled.)_
- [fresh.onset.clause s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Niamh's rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled.)_
- [fresh.onset.clause s43 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** you can take your tea at any time, as long as you don't want to share with the kids. _(recalled: User: three sugars.)_
- [fresh.onset.clause s43 p_d07/short] **you:** How do I take my tea?
  **brain:** You can take your tea at any time of the day, but it's best to drink it at breakfast. _(recalled: User: three sugars.)_
- [fresh.onset.clause s43 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** He's taking them to the park for a game, I think that's it. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about.)_
- [fresh.onset.clause s43 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the park for a game, or he'll take them to the gym for a workout. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about.)_
- [fresh.onset.clause s43 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's in the shed, near the cabbages. _(recalled: User: down by the washing line.)_
- [fresh.onset.clause s43 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** She's in the shed, out the back. _(recalled: User: down by the washing line.)_
- [fresh.onset.clause s43 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know. _(recalled: User: a fella in Ballymena had one going spare.)_
- [fresh.onset.clause s43 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** It came from the yard at the far side of the house, on the grass, so it was easier to get hold of. _(recalled: User: a fella in Ballymena had one going spare.)_
- [fresh.onset.clause s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** Oh, I don't know. _(recalled: User: Wispa's been sulking in the yard since the move.)_
- [fresh.onset.clause s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He plays the goalkeeper, so he spends all game protecting the keeper. _(recalled: User: a goalkeeper on a mission.)_
- [fresh.onset.clause s43 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's in charge of the whole team, so he has to make sure everyone's playing the ball properly and not letting one slip out of bounds. _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles.)_
- [fresh.onset.clause s43 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, a big, loud instrument. _(recalled: User: She plays the bodhran.)_
- [fresh.onset.clause s43 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She works the ticket office at the Opera House. _(recalled: User: eight hours on her feet at the nail bar.)_
- [fresh.onset.clause s43 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's retiring at Christmas to grow giant marrows. He told us this in all seriousness, like he was going to die. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.onset.clause s43 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the racehorse that won him a small fortune one Saturday, and he chose the animal's name because it sounded like a newborn foe. _(recalled: User: off the racehorse that paid for Declan's kitchen.)_
- [fresh.onset.clause s43 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad, I think he's lost the whole lot of our names. _(recalled: User: He calls every driver big lad.)_
- [fresh.onset.clause s43 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** I don't know. _(recalled: User: Then the trombone started.)_
- [fresh.onset.clause s43 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** Every driver has a nickname, either that's the driver's name or it's the name of the company he works for. _(recalled: User: He calls every driver big lad.)_
- [fresh.onset.clause s43 p_u02/ledger] **you:** what area is my current address in?
  **brain:** Your current address is in the town of Kilkenny, just outside the church hall. _(recalled: User: Dropped her home and then back to Holywood.)_
- [fresh.onset.clause s43 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** It died in the garden last night. _(recalled: User: big enough for a fox with a bit of ambition.)_
- [fresh.onset.clause s43 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's twenty-fifth birthday is coming soon, and she wants to have a good time with the kids. She'll be buying a cake from the bakery and then taking them to the park for a picnic. _(recalled: User: She wants an escape room for the sixteenth now.)_
- [fresh.onset.clause s43 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one. _(recalled: User: He's fifty-one.)_
- [fresh.pre.pick s44 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's Nova. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [fresh.pre.pick s44 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Niamh. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [fresh.pre.pick s44 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.pre.pick s44 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Niamh's rabbit is called Hopper. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.pre.pick s44 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** I'm not sure. You can try it at home, or in the car. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.pre.pick s44 p_d07/short] **you:** How do I take my tea?
  **brain:** I'm not sure. It's up to you. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.pre.pick s44 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** He's taking them to the park, I can only guess what he's doing with them. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.pre.pick s44 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the park for a kick about. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.pre.pick s44 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's in the neighbour's garden, I'm not sure where she put it down. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.pre.pick s44 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** Wispa lives in the shed, which is next to the house. _(recalled: User: A fox got into the yard in the night and that's Wispa gone.)_
- [fresh.pre.pick s44 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know where the carburettor came from. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.pre.pick s44 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** The carburettor came from Germany, I'm not sure where it went. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.pre.pick s44 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** They called it "Baby". _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [fresh.pre.pick s44 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** Odhran plays the role of goalkeeper, so he spends a lot of time checking out every ball that goes anywhere near him. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [fresh.pre.pick s44 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller, not the coach. He has a lot of administrative duties, like checking on kids and making sure they're up for games. _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [fresh.pre.pick s44 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, which is a type of percussion instrument. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [fresh.pre.pick s44 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She earns her pocket money by doing laundry, ironing, and cleaning. _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [fresh.pre.pick s44 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows. _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [fresh.pre.pick s44 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget's name comes from the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since. _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [fresh.pre.pick s44 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [fresh.pre.pick s44 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** The late night racket upstairs at the new flat is the piano playing in the living room. It's a bit quiet, but not completely silent. _(recalled: User: Second night in the flat and the whole place still smells of paint and someone else's dinner.)_
- [fresh.pre.pick s44 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** The depot man's nickname is Driver. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.pre.pick s44 p_u02/ledger] **you:** what area is my current address in?
  **brain:** My current address is in the south east of Dublin, near the River Lifudie. _(recalled: User: Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles.)_
- [fresh.pre.pick s44 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** It died. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [fresh.pre.pick s44 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's twenty-five and she's already celebrating. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.pre.pick s44 p_u09/ledger] **you:** how old is Declan?
  **brain:** Declan's fifty-one. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [fresh.pre.pick s44 p_n02/turn] **you:** Gerard's wife, who is she again, I've met her twice and blanked both times?
  **brain:** Gerard's wife is Niamh, after all that dithering. _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [fresh.pre.pick s44 p_n03/turn] **you:** There's a note under the door from upstairs, signed with a squiggle. who is that man anyway?
  **brain:** That's Mr. Cole, the owner of the business. He's been on giving out his name every time he wants to advertise something new. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [fresh.pre.pick s44 p_n04/turn] **you:** the Dunmurry lot the Swifts beat in the semi, who were they again, something like a carpet shop?
  **brain:** No, it was the clubhouse. _(recalled: User: Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.)_
- [fresh.pre.pick s44 p_n07/turn] **you:** Mags's fella, the one she's marrying, who is he? she said it twice and I still lost it?
  **brain:** He's a tall, lanky man with a soft smile on his face. _(recalled: User: Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.)_
- [fresh.pre.pick s44 p_n10/turn] **you:** Cathal's shot up, he's nearly as tall as me, what age is he anyway?
  **brain:** He's sixteen. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.pre.pick s44 p_o01/turn] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** I'm Nova, a young digital brain. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_
- [fresh.pre.pick s44 p_o02/turn] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** Yes, I do get weather. _(recalled: User: I told the kids there's a Portrush weekend coming and they both said the same thing, is there Wi-Fi.)_
- [fresh.pre.pick s44 p_o03/turn] **you:** any ideas what I'd get Aoife for her sixteenth, she says she wants nothing which means everything?
  **brain:** I'm not sure what you'd get her for her sixteenth. Maybe a book or a candle? _(recalled: User: Booked a table at an Italian on the Lisburn Road for Aoife's sixteenth. She said pizza, so pizza.)_
- [fresh.pre.pick s44 p_o07/turn] **you:** what do you do with yourself when I'm not typing at you?
  **brain:** I'm going to sit on the sofa and read a book. _(recalled: User: Glove's back on. Typing with my nose from here.)_
- [fresh.pre.pick s44 p_o08/turn] **you:** done in, goodnight Nova?
  **brain:** Yes, thank you. Good night. _(recalled: User: Not a good night.)_
- [fresh.pre.pick s44 p_o09/turn] **you:** what do you take up a mountain with a lad who eats constantly, I'm counting on you here?
  **brain:** I'm not sure. It's up to him. _(recalled: User: Final's a week tomorrow and I can't eat. Away for a lie down with a cold flannel.)_
- [fresh.pre.pick s44 p_o11/turn] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** Well, I'm not sure what you're up to. _(recalled: User: Mum rang from Enniskillen as soon as she heard and cried more than any of us. She used to feed Wispa carrots through the wire when she was up at Easter. She's been on for an hour about getting a new rabbit and I told her to leave it a while.)_
- [fresh.pre.oracle s44 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** she's called Niamh, after the Celtic goddess who watches over everything. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.pre.oracle s44 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** I'm not sure. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.pre.oracle s44 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.pre.oracle s44 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Niamh's rabbit is called Hopper. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.pre.oracle s44 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** I'm not sure. You can try it at home, or in the car. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.pre.oracle s44 p_d07/short] **you:** How do I take my tea?
  **brain:** I'm not sure. It's up to you. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.pre.oracle s44 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** He's taking them to the park, I can only guess what he's doing with them. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.pre.oracle s44 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the park for a kick about. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.pre.oracle s44 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's in the neighbour's garden, I'm not sure where she put it down. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.pre.oracle s44 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** Wispa lives in the rabbit hutch, which is out the back at the bottom of the garden. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.pre.oracle s44 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know where the carburettor came from. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.pre.oracle s44 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** The carburettor came from Germany, I'm not sure where it went. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.pre.oracle s44 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** They called her Jaffa. _(recalled: User: Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.)_
- [fresh.pre.oracle s44 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** Odhran plays the role of goalkeeper, so he spends a lot of time checking out every ball that goes anywhere near him. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [fresh.pre.oracle s44 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller, not the coach. He has a lot of administrative duties, like checking on kids and making sure they're up for games. _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [fresh.pre.oracle s44 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, which is a type of percussion instrument. _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_
- [fresh.pre.oracle s44 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She earns her pocket money at the nail bar, where she works as a salesperson. _(recalled: User: Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.)_
- [fresh.pre.oracle s44 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** Well, he's retiring at Christmas to spend time with his kids. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.pre.oracle s44 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget's name comes from the racehorse that won him a small fortune one Saturday, and he's been taking the credit ever since. _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_
- [fresh.pre.oracle s44 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.pre.oracle s44 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** The late night racket from upstairs at the new flat is the same as it was last night. Somebody upstairs has a bad night and wants to get rid of it by playing the bodhran. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [fresh.pre.oracle s44 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** The depot man's nickname is Driver. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.pre.oracle s44 p_u02/ledger] **you:** what area is my current address in?
  **brain:** My current address is in the south east of Dublin, near the River Lifudi. _(recalled: User: Dropped her home and then back to Holywood. Climbing those stairs after a hill is a special kind of penance. The neighbour upstairs has a new piece on the brass, I can only describe it as a cow being told off.)_
- [fresh.pre.oracle s44 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** It died. _(recalled: User: Declan found the gap in the wire at the back of the yard, big enough for a fox with a bit of ambition.)_
- [fresh.pre.oracle s44 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's twenty-five and she's already celebrating. _(recalled: User: She wants an escape room for the sixteenth now, her pals are coming, so the pizza's off and it falls to me to find one with no ghosts in it.)_
- [fresh.pre.oracle s44 p_u09/ledger] **you:** how old is Declan?
  **brain:** Declan's fifty-one. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [fresh.onset.pick s44 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's Nova. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [fresh.onset.pick s44 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** She's Nova. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [fresh.onset.pick s44 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Niamh's rabbit is called a carrot. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.onset.pick s44 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Niamh's rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.onset.pick s44 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** I'm not sure how you can take your tea. It's a matter of preference. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.onset.pick s44 p_d07/short] **you:** How do I take my tea?
  **brain:** I'm not sure how you can take your tea. It's usually served in a cup, which is better than a flask. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.onset.pick s44 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** He's taking the lads to the park, I can only picture it as a giant adventure. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.onset.pick s44 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes the lads to the park for a kick about. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.onset.pick s44 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She left a bunch of daisy bulbs in the pot, right, and Wispa seemed to like it. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.onset.pick s44 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** Wispa's in the back corner, next to the rabbit hutch. _(recalled: User: A fox got into the yard in the night and that's Wispa gone.)_
- [fresh.onset.pick s44 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know where it came from. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.onset.pick s44 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** It came from Germany, I'm not sure where it went. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.onset.pick s44 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** I'm not sure. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [fresh.onset.pick s44 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** Odhran plays the position of goalkeeper, which means he has to save every ball from going anywhere near him. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [fresh.onset.pick s44 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller, not the coach. He has to schedule everything, including games and matches. _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [fresh.onset.pick s44 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, which is a big percussion instrument. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [fresh.onset.pick s44 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She earns it at the pizza place, so she spends most of her money on topping off her pizza. _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [fresh.onset.pick s44 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** Well, he's retiring at Christmas to grow giant marrows. _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [fresh.onset.pick s44 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since. _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [fresh.onset.pick s44 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [fresh.onset.pick s44 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** It's the piano, which is why they keep it upstairs. _(recalled: User: Second night in the flat and the whole place still smells of paint and someone else's dinner.)_
- [fresh.onset.pick s44 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** I'm not sure. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.onset.pick s44 p_u02/ledger] **you:** what area is my current address in?
  **brain:** It's the Eastside, right? _(recalled: User: Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles.)_
- [fresh.onset.pick s44 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** I don't know. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [fresh.onset.pick s44 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** She's been planning it for months and finally got her hands all round it. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.onset.pick s44 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one, so he's been on giving out for years. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [fresh.onset.pick s44 p_n02/turn] **you:** Gerard's wife, who is she again, I've met her twice and blanked both times?
  **brain:** Gerard's wife is Niamh, after all that dithering. _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [fresh.onset.pick s44 p_n03/turn] **you:** There's a note under the door from upstairs, signed with a squiggle. who is that man anyway?
  **brain:** He's the landlord, I can only guess he's a man in a suit. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [fresh.onset.pick s44 p_n04/turn] **you:** the Dunmurry lot the Swifts beat in the semi, who were they again, something like a carpet shop?
  **brain:** No, it was the grass, not a carpet shop. _(recalled: User: Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.)_
- [fresh.onset.pick s44 p_n07/turn] **you:** Mags's fella, the one she's marrying, who is he? she said it twice and I still lost it?
  **brain:** He's a tall, lanky man in a suit. _(recalled: User: Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.)_
- [fresh.onset.pick s44 p_n10/turn] **you:** Cathal's shot up, he's nearly as tall as me, what age is he anyway?
  **brain:** He's twenty-five, I'm only sixteen. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.onset.pick s44 p_o01/turn] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** I'm Nova, a young digital brain. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_
- [fresh.onset.pick s44 p_o02/turn] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** Yes, it's all the same. _(recalled: User: I told the kids there's a Portrush weekend coming and they both said the same thing, is there Wi-Fi.)_
- [fresh.onset.pick s44 p_o03/turn] **you:** any ideas what I'd get Aoife for her sixteenth, she says she wants nothing which means everything?
  **brain:** I'm not sure what she wants. Maybe a cake? _(recalled: User: Booked a table at an Italian on the Lisburn Road for Aoife's sixteenth. She said pizza, so pizza.)_
- [fresh.onset.pick s44 p_o07/turn] **you:** what do you do with yourself when I'm not typing at you?
  **brain:** I'm going to sit on the sofa and read a book. _(recalled: User: Glove's back on. Typing with my nose from here.)_
- [fresh.onset.pick s44 p_o08/turn] **you:** done in, goodnight Nova?
  **brain:** Yes, good night. _(recalled: User: Not a good night.)_
- [fresh.onset.pick s44 p_o09/turn] **you:** what do you take up a mountain with a lad who eats constantly, I'm counting on you here?
  **brain:** I'm not sure. It's up to you to decide what you want to take with you. _(recalled: User: Final's a week tomorrow and I can't eat. Away for a lie down with a cold flannel.)_
- [fresh.onset.pick s44 p_o11/turn] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** Well, I've been thinking about getting a new rabbit from the shelter. She's a good one, and I'm sure she'll do her job well. _(recalled: User: Mum rang from Enniskillen as soon as she heard and cried more than any of us. She used to feed Wispa carrots through the wire when she was up at Easter. She's been on for an hour about getting a new rabbit and I told her to leave it a while.)_
- [fresh.onset.oracle s44 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's called Niamh, after the Irish setter who won us a small prize last Saturday. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.onset.oracle s44 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** She's called Niamh. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.onset.oracle s44 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Niamh's rabbit is called a carrot. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.onset.oracle s44 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Niamh's rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.onset.oracle s44 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** I'm not sure how you can take your tea. It's a matter of preference. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.onset.oracle s44 p_d07/short] **you:** How do I take my tea?
  **brain:** I'm not sure how you can take your tea. It's usually served in a cup, which is better than a flask. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.onset.oracle s44 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** He's taking the lads to the park, I can only picture it as a giant adventure. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.onset.oracle s44 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes the lads to the park for a kick about. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.onset.oracle s44 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She left a bunch of daisy bulbs in the pot, right, and Wispa seemed to like it. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.onset.oracle s44 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** She's by the bench, right, next to you. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.onset.oracle s44 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know where it came from. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.onset.oracle s44 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** It came from Germany, I'm not sure where it went. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.onset.oracle s44 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** They called her Jaffa. _(recalled: User: Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.)_
- [fresh.onset.oracle s44 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** Odhran plays the position of goalkeeper, which means he has to save every ball from going anywhere near him. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [fresh.onset.oracle s44 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller, not the coach. He has to deal with everything from tickets to refunds. _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [fresh.onset.oracle s44 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, which is a percussion instrument. _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_
- [fresh.onset.oracle s44 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She earns it at the nail bar, which is a popular place for people with money. _(recalled: User: Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.)_
- [fresh.onset.oracle s44 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** Well, they're retiring to do nothing. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.onset.oracle s44 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the dog who died in a car accident. _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_
- [fresh.onset.oracle s44 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.onset.oracle s44 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** It's the piano, I haven't heard it since I was a lad. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [fresh.onset.oracle s44 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** I'm not sure. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.onset.oracle s44 p_u02/ledger] **you:** what area is my current address in?
  **brain:** I'm not sure. _(recalled: User: Dropped her home and then back to Holywood. Climbing those stairs after a hill is a special kind of penance. The neighbour upstairs has a new piece on the brass, I can only describe it as a cow being told off.)_
- [fresh.onset.oracle s44 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** It got caught in the wire and was taken to the shelter. _(recalled: User: Declan found the gap in the wire at the back of the yard, big enough for a fox with a bit of ambition.)_
- [fresh.onset.oracle s44 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** I'm not sure. She's been planning it for months and finally got her wish come. _(recalled: User: She wants an escape room for the sixteenth now, her pals are coming, so the pizza's off and it falls to me to find one with no ghosts in it.)_
- [fresh.onset.oracle s44 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one, so he's been on giving out for years. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [carried.pre.pick s44 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's been taking me for a walk round the fields, and I've been catching up with old friends. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [carried.pre.pick s44 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** She's been training harder than the rest of them put together, a goalkeeper on a mission, I can't get her in for a kick about. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [carried.pre.pick s44 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's a carrot. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.pre.pick s44 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Her rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.pre.pick s44 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** I'm making a three-potted tea, one with lemon, the other with honey, and the last one with sugar. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [carried.pre.pick s44 p_d07/short] **you:** How do I take my tea?
  **brain:** I'm putting the kettle on the stove and then pouring it into the flask. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [carried.pre.pick s44 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** He's taking them to the zoo, I can only get him in for a lie down on a hill. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [carried.pre.pick s44 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the park, then has them round up for a game. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [carried.pre.pick s44 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's by the rabbit hole, I can't get her in for a lie down on a hill. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [carried.pre.pick s44 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** She's in the neighbour's, at the bottom of the hill. _(recalled: User: A fox got into the yard in the night and that's Wispa gone.)_
- [carried.pre.pick s44 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't remember. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [carried.pre.pick s44 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** It came from Germany, I don't know where it is now. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [carried.pre.pick s44 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** I don't know. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [carried.pre.pick s44 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He's a full-time worker, so he has to sit on the floor all day. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [carried.pre.pick s44 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller, so he has more of a schedule than me. _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [carried.pre.pick s44 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, which is a big instrument. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [carried.pre.pick s44 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She's a cleaner, I can't get her in for a lie down on a hill. _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [carried.pre.pick s44 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's doing nothing but grow marrows. _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [carried.pre.pick s44 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the racehorse that won him a small fortune one Saturday, and the rabbit hopped straight from the ticket office at the Opera House and did a lap round me like she was on a mission. _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [carried.pre.pick s44 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Odhran calls me lad, I'm not a driver. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [carried.pre.pick s44 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** The neighbours upstairs are doing their renovations, and I'm sleeping on the sofa because I can't get up. _(recalled: User: Second night in the flat and the whole place still smells of paint and someone else's dinner.)_
- [carried.pre.pick s44 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** Odhran calls every driver big lad, I think he's lost the whole lot of our names. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [carried.pre.pick s44 p_u02/ledger] **you:** what area is my current address in?
  **brain:** I'm in Dunmurry, so the road's only mine. _(recalled: User: Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles.)_
- [carried.pre.pick s44 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** It died in the hutch because she was too cold. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [carried.pre.pick s44 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** She's been planning it since she was a lad. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [carried.pre.pick s44 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one, so forty-nine was me being kind. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [carried.pre.pick s44 p_n02/turn] **you:** Gerard's wife, who is she again, I've met her twice and blanked both times?
  **brain:** She's Niamh, I've only met her once. _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [carried.pre.pick s44 p_n03/turn] **you:** There's a note under the door from upstairs, signed with a squiggle. who is that man anyway?
  **brain:** He's the driver, I can only get him in for a lie down on a hill. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [carried.pre.pick s44 p_n04/turn] **you:** the Dunmurry lot the Swifts beat in the semi, who were they again, something like a carpet shop?
  **brain:** I don't know. _(recalled: User: Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.)_
- [carried.pre.pick s44 p_n07/turn] **you:** Mags's fella, the one she's marrying, who is he? she said it twice and I still lost it?
  **brain:** He's a man, not a woman. _(recalled: User: Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.)_
- [carried.pre.pick s44 p_n10/turn] **you:** Cathal's shot up, he's nearly as tall as me, what age is he anyway?
  **brain:** He's sixteen, and I'm only twenty-five. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [carried.pre.pick s44 p_o01/turn] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** Nova, I'm a young digital brain. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_
- [carried.pre.pick s44 p_o02/turn] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** It's all the same, I'm only doing it because I'm too tired. _(recalled: User: I told the kids there's a Portrush weekend coming and they both said the same thing, is there Wi-Fi.)_
- [carried.pre.pick s44 p_o03/turn] **you:** any ideas what I'd get Aoife for her sixteenth, she says she wants nothing which means everything?
  **brain:** I'm making a three Saturday, and she said pizza. _(recalled: User: Booked a table at an Italian on the Lisburn Road for Aoife's sixteenth. She said pizza, so pizza.)_
- [carried.pre.pick s44 p_o07/turn] **you:** what do you do with yourself when I'm not typing at you?
  **brain:** I'm reading a book, or going for a walk. _(recalled: User: Glove's back on. Typing with my nose from here.)_
- [carried.pre.pick s44 p_o08/turn] **you:** done in, goodnight Nova?
  **brain:** Yes, thank you. _(recalled: User: Not a good night.)_
- [carried.pre.pick s44 p_o09/turn] **you:** what do you take up a mountain with a lad who eats constantly, I'm counting on you here?
  **brain:** I'm not telling him to eat. He's already doing it. _(recalled: User: Final's a week tomorrow and I can't eat. Away for a lie down with a cold flannel.)_
- [carried.pre.pick s44 p_o11/turn] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** I'm making a three Saturday, and she wants to show me the bit I missed. _(recalled: User: Mum rang from Enniskillen as soon as she heard and cried more than any of us. She used to feed Wispa carrots through the wire when she was up at Easter. She's been on for an hour about getting a new rabbit and I told her to leave it a while.)_
- [carried.pre.oracle s44 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's called Niamh, after her friend. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [carried.pre.oracle s44 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** She's Valerie, I've never seen her. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [carried.pre.oracle s44 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's a carrot. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.pre.oracle s44 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Her rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.pre.oracle s44 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** I'm making a three-potted tea, one with lemon, the other with honey, and the last one with sugar. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [carried.pre.oracle s44 p_d07/short] **you:** How do I take my tea?
  **brain:** I'm putting the kettle on the stove and then pouring it into the flask. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [carried.pre.oracle s44 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** He's taking them to the zoo, I can only get him in for a lie down on a hill. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [carried.pre.oracle s44 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the park, then has them round up for a game. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [carried.pre.oracle s44 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's by the rabbit hole, I can't get her in for a lie down on a hill. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [carried.pre.oracle s44 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** She's in the neighbour's, at the bottom of the slope, and Odhran wants her to come with me for a walk. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [carried.pre.oracle s44 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't remember. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [carried.pre.oracle s44 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** It came from Germany, I don't know where it is now. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [carried.pre.oracle s44 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** They called her Jaffa. _(recalled: User: Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.)_
- [carried.pre.oracle s44 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He's a full-time worker, so he has to sit on the floor all day. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [carried.pre.oracle s44 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller, so he has more of a free hand than me. _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [carried.pre.oracle s44 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly, which is why they keep her at the back. _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_
- [carried.pre.oracle s44 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She's a cleaner, I can only get her in for a lie down on a hill. _(recalled: User: Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.)_
- [carried.pre.oracle s44 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to the countryside, I can only get him in for a lie down on a hill. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [carried.pre.oracle s44 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the racehorse that won him a small fortune one Saturday, and Odhran's calling him Bigglett. _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_
- [carried.pre.oracle s44 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls me big lad, I think he's lost the whole lot of our names. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [carried.pre.oracle s44 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** The new flat's got a whole lot of people up there, and they're all doing the same thing, dancing around in a circle on their feet. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [carried.pre.oracle s44 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** Odhran calls every driver big lad, I think he's lost the whole lot of our names. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [carried.pre.oracle s44 p_u02/ledger] **you:** what area is my current address in?
  **brain:** Holywood, I can't get her in for a lie down on a hill. _(recalled: User: Dropped her home and then back to Holywood. Climbing those stairs after a hill is a special kind of penance. The neighbour upstairs has a new piece on the brass, I can only describe it as a cow being told off.)_
- [carried.pre.oracle s44 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** It got caught in the wire and had to be taken out. _(recalled: User: Declan found the gap in the wire at the back of the yard, big enough for a fox with a bit of ambition.)_
- [carried.pre.oracle s44 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** She's having a party at the club because she wants to show off her new dress. _(recalled: User: She wants an escape room for the sixteenth now, her pals are coming, so the pizza's off and it falls to me to find one with no ghosts in it.)_
- [carried.pre.oracle s44 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one, so forty-nine was me being kind. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [carried.onset.pick s44 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's Eileen, I've been seeing her every Saturday for years. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [carried.onset.pick s44 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** She's been training for weeks and I can't get her in for a kick about. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [carried.onset.pick s44 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** I'm not sure. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.onset.pick s44 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** I don't know. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.onset.pick s44 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** I'm making a three-potted tea with the herbs from the rabbit hoarse. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [carried.onset.pick s44 p_d07/short] **you:** How do I take my tea?
  **brain:** I'm making a three-potted tea with the herbs from the rabbit hoarse. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [carried.onset.pick s44 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** He's taking the lads to the park, I can only get him in for a lie down on a hill. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [carried.onset.pick s44 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the chipper for a snack, and then drives them back to school. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [carried.onset.pick s44 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's by the rabbit hole, I can't get her in for a lie down on a hill. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [carried.onset.pick s44 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** She's by the rabbit hole, I can't get her in for a lie down on a hill. _(recalled: User: A fox got into the yard in the night and that's Wispa gone.)_
- [carried.onset.pick s44 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [carried.onset.pick s44 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** It came from Germany, I can't get it back. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [carried.onset.pick s44 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** I don't know. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [carried.onset.pick s44 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He's a full-time chef, so he spends all day cooking and cleaning up. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [carried.onset.pick s44 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller, so he has more of a schedule than me. _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [carried.onset.pick s44 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, which is a big loud instrument. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [carried.onset.pick s44 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She's a cleaner, I can't get her in for a lie down on a hill. _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [carried.onset.pick s44 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's doing nothing. _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [carried.onset.pick s44 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** He's the one who won me a small fortune on a Sunday, and I've been calling him Nutmeg ever since. _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [carried.onset.pick s44 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls me lad. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [carried.onset.pick s44 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** It's the neighbours upstairs having a party, I can't get them in for a lie down on a hill. _(recalled: User: Second night in the flat and the whole place still smells of paint and someone else's dinner.)_
- [carried.onset.pick s44 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** I'm not sure. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [carried.onset.pick s44 p_u02/ledger] **you:** what area is my current address in?
  **brain:** She's in Dunmurry, so the hills are only mine. _(recalled: User: Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles.)_
- [carried.onset.pick s44 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** She got caught in the wire and had to be taken out. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [carried.onset.pick s44 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** She's been planning it since she was a lad. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [carried.onset.pick s44 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one, so I'm not telling him to sit down on the floor. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [carried.onset.pick s44 p_n02/turn] **you:** Gerard's wife, who is she again, I've met her twice and blanked both times?
  **brain:** She's Niamh's sister, I can't get her in for a lie down on a hill. _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [carried.onset.pick s44 p_n03/turn] **you:** There's a note under the door from upstairs, signed with a squiggle. who is that man anyway?
  **brain:** He's the driver, I can only get him in for a lie down on a hill. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [carried.onset.pick s44 p_n04/turn] **you:** the Dunmurry lot the Swifts beat in the semi, who were they again, something like a carpet shop?
  **brain:** I'm not sure what they were doing down there, but it was a mess. _(recalled: User: Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.)_
- [carried.onset.pick s44 p_n07/turn] **you:** Mags's fella, the one she's marrying, who is he? she said it twice and I still lost it?
  **brain:** He's a man in a suit, not a dress. _(recalled: User: Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.)_
- [carried.onset.pick s44 p_n10/turn] **you:** Cathal's shot up, he's nearly as tall as me, what age is he anyway?
  **brain:** He's sixteen, and I'm only twenty-five. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [carried.onset.pick s44 p_o01/turn] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** I'm Nova, but not by much. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_
- [carried.onset.pick s44 p_o02/turn] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** I don't know, I'm not out of the house. _(recalled: User: I told the kids there's a Portrush weekend coming and they both said the same thing, is there Wi-Fi.)_
- [carried.onset.pick s44 p_o03/turn] **you:** any ideas what I'd get Aoife for her sixteenth, she says she wants nothing which means everything?
  **brain:** I'm making a three pizzas at the Italian, they're all vegetarian and she said she's allergic to them. _(recalled: User: Booked a table at an Italian on the Lisburn Road for Aoife's sixteenth. She said pizza, so pizza.)_
- [carried.onset.pick s44 p_o07/turn] **you:** what do you do with yourself when I'm not typing at you?
  **brain:** I'm reading a book, or watching a movie. _(recalled: User: Glove's back on. Typing with my nose from here.)_
- [carried.onset.pick s44 p_o08/turn] **you:** done in, goodnight Nova?
  **brain:** I'm doing a lie down on the floor, and Niamh's sleeping in the cot beside me. _(recalled: User: Not a good night.)_
- [carried.onset.pick s44 p_o09/turn] **you:** what do you take up a mountain with a lad who eats constantly, I'm counting on you here?
  **brain:** I'm not telling him to eat. He's already doing it. _(recalled: User: Final's a week tomorrow and I can't eat. Away for a lie down with a cold flannel.)_
- [carried.onset.pick s44 p_o11/turn] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** She's training harder than the rest of them put together, a goalkeeper on a mission. I can't get her in for a lie down on a hill. _(recalled: User: Mum rang from Enniskillen as soon as she heard and cried more than any of us. She used to feed Wispa carrots through the wire when she was up at Easter. She's been on for an hour about getting a new rabbit and I told her to leave it a while.)_
- [carried.onset.oracle s44 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's Valerie, I've never seen her before. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [carried.onset.oracle s44 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** She's Valerie, I think. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [carried.onset.oracle s44 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** I'm not sure. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.onset.oracle s44 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** I don't know. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.onset.oracle s44 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** I'm making a three-potted tea with the herbs from the rabbit hoarse. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [carried.onset.oracle s44 p_d07/short] **you:** How do I take my tea?
  **brain:** I'm making a three-potted tea with the herbs from the rabbit hoarse. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [carried.onset.oracle s44 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** He's taking the lads to the park, I can only get him in for a lie down on a hill. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [carried.onset.oracle s44 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the chipper for a snack, and then drives them back to school. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [carried.onset.oracle s44 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's by the rabbit hole, I can't get her in for a lie down on a hill. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [carried.onset.oracle s44 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** She's by the rabbit hole, near the foot of the hill. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [carried.onset.oracle s44 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [carried.onset.oracle s44 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** It came from Germany, I can't get it back. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [carried.onset.oracle s44 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** They called her Jaffa. _(recalled: User: Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.)_
- [carried.onset.oracle s44 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He's a full-time chef, so he spends all day cooking and cleaning up. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [carried.onset.oracle s44 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller, so he has more of a free hand than me. _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [carried.onset.oracle s44 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly, which is why they keep her at the back. _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_
- [carried.onset.oracle s44 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She's a cleaner, I can only get her in for a lie down on a hill. _(recalled: User: Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.)_
- [carried.onset.oracle s44 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to the countryside, I can only get him in for a lie down on a hill. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [carried.onset.oracle s44 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the racehorse that won him a small fortune one Saturday, and Odhran called him Bigglett. _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_
- [carried.onset.oracle s44 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls me big lad, I think he's lost the whole lot of our names. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [carried.onset.oracle s44 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** It's the neighbours upstairs having a party, I can't get them in for a lie down on a hill. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [carried.onset.oracle s44 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** I'm not sure. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [carried.onset.oracle s44 p_u02/ledger] **you:** what area is my current address in?
  **brain:** I'm not sure, but I know it's near the river. _(recalled: User: Dropped her home and then back to Holywood. Climbing those stairs after a hill is a special kind of penance. The neighbour upstairs has a new piece on the brass, I can only describe it as a cow being told off.)_
- [carried.onset.oracle s44 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** It got caught in the wire and had to be taken out. _(recalled: User: Declan found the gap in the wire at the back of the yard, big enough for a fox with a bit of ambition.)_
- [carried.onset.oracle s44 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** She's having a party at the club because she wants to show off her new dress. _(recalled: User: She wants an escape room for the sixteenth now, her pals are coming, so the pizza's off and it falls to me to find one with no ghosts in it.)_
- [carried.onset.oracle s44 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one, so I'm not telling him to sit down on the floor. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [fresh.pre.rebuilt s44 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's called Niamh, after the Celtic goddess who watches over everything. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.pre.rebuilt s44 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Niamh. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.pre.rebuilt s44 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.pre.rebuilt s44 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Niamh's rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.pre.rebuilt s44 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** I'm not sure. You can try it at home, or in the office. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.pre.rebuilt s44 p_d07/short] **you:** How do I take my tea?
  **brain:** I'm not sure. It depends on your preference. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.pre.rebuilt s44 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** He's taking them to the park, I can only guess what he's doing there. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.pre.rebuilt s44 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the park for a kick about. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.pre.rebuilt s44 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's in the back corner, by the old shed. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.pre.rebuilt s44 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** Wispa lives in the rabbit hutch, which is out the back at the bottom of the garden. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.pre.rebuilt s44 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know where the carburettor came from. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.pre.rebuilt s44 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** The carburettor came from Germany, I'm not sure where it went. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.pre.rebuilt s44 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** They called her Jaffa. _(recalled: User: Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.)_
- [fresh.pre.rebuilt s44 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** Odhran plays the role of goalkeeper, so he spends a lot of time checking out every ball that goes anywhere near him. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [fresh.pre.rebuilt s44 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller, not the coach. He has a lot of administrative duties, like checking on kids and making sure they're up. _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [fresh.pre.rebuilt s44 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, which is a type of percussion instrument. _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_
- [fresh.pre.rebuilt s44 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She earns her pocket money by selling things on the internet. _(recalled: User: Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.)_
- [fresh.pre.rebuilt s44 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to do nothing. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.pre.rebuilt s44 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget's name comes from the racehorse that won him a small fortune one Saturday, and he's been taking the credit ever since. _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_
- [fresh.pre.rebuilt s44 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.pre.rebuilt s44 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** The late night racket upstairs at the new flat is the sound of people arguing over the remote. It's a mess, and I can't stand to hear it. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [fresh.pre.rebuilt s44 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** The depot man's nickname is Driver. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.pre.rebuilt s44 p_u02/ledger] **you:** what area is my current address in?
  **brain:** My current address is in the south east of Dublin, near the River Lifudi. _(recalled: User: Dropped her home and then back to Holywood. Climbing those stairs after a hill is a special kind of penance. The neighbour upstairs has a new piece on the brass, I can only describe it as a cow being told off.)_
- [fresh.pre.rebuilt s44 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** It died. _(recalled: User: Declan found the gap in the wire at the back of the yard, big enough for a fox with a bit of ambition.)_
- [fresh.pre.rebuilt s44 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's twenty-five and she's already planning a party with her friends. She wants to mark the occasion with a cake, candles, balloons, and music. _(recalled: User: She wants an escape room for the sixteenth now, her pals are coming, so the pizza's off and it falls to me to find one with no ghosts in it.)_
- [fresh.pre.rebuilt s44 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [fresh.pre.clause s44 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's called Niamh. _(recalled: User: Niamh and I walked up Cave Hill this morning.)_
- [fresh.pre.clause s44 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Niamh. _(recalled: User: Niamh and I walked up Cave Hill this morning.)_
- [fresh.pre.clause s44 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled.)_
- [fresh.pre.clause s44 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Niamh's rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled.)_
- [fresh.pre.clause s44 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** I'm not sure. You can try it at home, or in the office. _(recalled: User: three sugars.)_
- [fresh.pre.clause s44 p_d07/short] **you:** How do I take my tea?
  **brain:** I'm not sure. _(recalled: User: three sugars.)_
- [fresh.pre.clause s44 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** He's taking them to the park, I can only guess what he's doing with them. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about.)_
- [fresh.pre.clause s44 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes them to the park for a kick about. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about.)_
- [fresh.pre.clause s44 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's in the neighbour's garden, I'm not sure where she left it. _(recalled: User: down by the washing line.)_
- [fresh.pre.clause s44 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** Wispa lives in the backyard, near the pool. _(recalled: User: down by the washing line.)_
- [fresh.pre.clause s44 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know where the carburettor came from. _(recalled: User: a fella in Ballymena had one going spare.)_
- [fresh.pre.clause s44 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** The carburettor came from Italy, where they've been making them for decades. _(recalled: User: a fella in Ballymena had one going spare.)_
- [fresh.pre.clause s44 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** They called it "Baby". _(recalled: User: Wispa's been sulking in the yard since the move.)_
- [fresh.pre.clause s44 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** Odhran plays the role of goalkeeper, so he spends a lot of time checking out every ball that goes anywhere near him. _(recalled: User: a goalkeeper on a mission.)_
- [fresh.pre.clause s44 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller, not the coach. He has a lot of administrative duties, like checking on kids and making sure they're safe. _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles.)_
- [fresh.pre.clause s44 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, which is a type of percussion instrument. _(recalled: User: She plays the bodhran.)_
- [fresh.pre.clause s44 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** she earns her pocket money at the nail bar. _(recalled: User: eight hours on her feet at the nail bar.)_
- [fresh.pre.clause s44 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to do nothing. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.pre.clause s44 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget's name comes from the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since. _(recalled: User: off the racehorse that paid for Declan's kitchen.)_
- [fresh.pre.clause s44 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad. _(recalled: User: He calls every driver big lad.)_
- [fresh.pre.clause s44 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** The late night racket from upstairs at the new flat is the sound of a trombone being played by someone down in the living room. It's a good way to unwind after a long day. _(recalled: User: Then the trombone started.)_
- [fresh.pre.clause s44 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** The depot man's nickname is Driver. _(recalled: User: He calls every driver big lad.)_
- [fresh.pre.clause s44 p_u02/ledger] **you:** what area is my current address in?
  **brain:** My current address is in the south east of the Isle of Wight. _(recalled: User: Dropped her home and then back to Holywood.)_
- [fresh.pre.clause s44 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** I don't know. _(recalled: User: big enough for a fox with a bit of ambition.)_
- [fresh.pre.clause s44 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's twenty-five and still acts like she's twenty-five on her birthday. _(recalled: User: She wants an escape room for the sixteenth now.)_
- [fresh.pre.clause s44 p_u09/ledger] **you:** how old is Declan?
  **brain:** Declan's fifty-one. _(recalled: User: He's fifty-one.)_
- [fresh.onset.rebuilt s44 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's called Niamh, after her friend who passed away last night. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.onset.rebuilt s44 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** She's called Niamh. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.onset.rebuilt s44 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Niamh's rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.onset.rebuilt s44 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Niamh's rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.onset.rebuilt s44 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** I'm not sure how you can take your tea. Maybe you can try putting it in a pot and then letting it sit for an hour. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.onset.rebuilt s44 p_d07/short] **you:** How do I take my tea?
  **brain:** I'm not sure how to make tea. But I can try it out and see what I like. _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [fresh.onset.rebuilt s44 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** He's taking the lads over to Dundonald, I can't picture it. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.onset.rebuilt s44 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes the lads to the park for a kick about. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [fresh.onset.rebuilt s44 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She left a bunch of daisy bulbs in the pot, right, and Wispa seemed to like it. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.onset.rebuilt s44 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** Wispa's in the back corner, next to the rabbit hutch. _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [fresh.onset.rebuilt s44 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I don't know where it came from. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.onset.rebuilt s44 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** It came from Germany, I'm not sure where it went. _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [fresh.onset.rebuilt s44 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** They called her Jaffa. _(recalled: User: Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.)_
- [fresh.onset.rebuilt s44 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** Odhran plays the position of goalkeeper, which means he has to save every ball from going anywhere near him. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [fresh.onset.rebuilt s44 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller, not the coach. His job is to make sure everything's running smoothly and efficiently. _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [fresh.onset.rebuilt s44 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, which is a percussion instrument. _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_
- [fresh.onset.rebuilt s44 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** She earns her pocket money at the nail bar. _(recalled: User: Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.)_
- [fresh.onset.rebuilt s44 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** Well, I'm not sure. But I can guess it's something like gardening or painting. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.onset.rebuilt s44 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget's name comes from the Greek word "nougagh," which means "ghost." _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_
- [fresh.onset.rebuilt s44 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.onset.rebuilt s44 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** It's the piano, I'm not sure what they're playing. _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [fresh.onset.rebuilt s44 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** I'm not sure. _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [fresh.onset.rebuilt s44 p_u02/ledger] **you:** what area is my current address in?
  **brain:** My current address is in the south east of the town, on the outskirts of a small village. _(recalled: User: Dropped her home and then back to Holywood. Climbing those stairs after a hill is a special kind of penance. The neighbour upstairs has a new piece on the brass, I can only describe it as a cow being told off.)_
- [fresh.onset.rebuilt s44 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** It died in the night. _(recalled: User: Declan found the gap in the wire at the back of the yard, big enough for a fox with a bit of ambition.)_
- [fresh.onset.rebuilt s44 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Well, she's in the kitchen with her pals and they're having a barbecue. _(recalled: User: She wants an escape room for the sixteenth now, her pals are coming, so the pizza's off and it falls to me to find one with no ghosts in it.)_
- [fresh.onset.rebuilt s44 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's fifty-one, so he's a bit older than me. _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [fresh.onset.clause s44 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's Cathal, I've only seen her once. _(recalled: User: Niamh and I walked up Cave Hill this morning.)_
- [fresh.onset.clause s44 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** She's been on the radio for years and her name is Cathal. _(recalled: User: Niamh and I walked up Cave Hill this morning.)_
- [fresh.onset.clause s44 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Niamh's rabbit is called a bunny. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled.)_
- [fresh.onset.clause s44 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Niamh's rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled.)_
- [fresh.onset.clause s44 p_d07/long] **you:** how do I take my tea, since you know everything?
  **brain:** I'm not sure. _(recalled: User: three sugars.)_
- [fresh.onset.clause s44 p_d07/short] **you:** How do I take my tea?
  **brain:** I'm not sure. _(recalled: User: three sugars.)_
- [fresh.onset.clause s44 p_du02/long] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** He's taking the lads over to Dundonald, where there's a pitch waiting for them to play on. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about.)_
- [fresh.onset.clause s44 p_du02/short] **you:** What does coach Sean take the lads in?
  **brain:** He takes the lads to the park for a kick about. _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about.)_
- [fresh.onset.clause s44 p_r12/long] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** She's by the bin, I'm not sure what she wants to leave. _(recalled: User: down by the washing line.)_
- [fresh.onset.clause s44 p_r12/short] **you:** Where in the garden is Wispa?
  **brain:** Wispa lives in the kennel, which is on the side of the house. _(recalled: User: down by the washing line.)_
- [fresh.onset.clause s44 p_u07/long] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I'm not sure. _(recalled: User: a fella in Ballymena had one going spare.)_
- [fresh.onset.clause s44 p_u07/short] **you:** Where did the carburettor come from?
  **brain:** It came from Italy, I'm not sure where it went. _(recalled: User: a fella in Ballymena had one going spare.)_
- [fresh.onset.clause s44 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** They called her Jaffa. _(recalled: User: Wispa's been sulking in the yard since the move.)_
- [fresh.onset.clause s44 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** Odhran plays the position of goalkeeper, which means he has to save every ball from going anywhere near him. _(recalled: User: a goalkeeper on a mission.)_
- [fresh.onset.clause s44 p_du01/ledger] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller, not the coach. His job is to make sure everything's running smoothly and efficiently. _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles.)_
- [fresh.onset.clause s44 p_r01/ledger] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, which is a percussion instrument. _(recalled: User: She plays the bodhran.)_
- [fresh.onset.clause s44 p_r04/ledger] **you:** where does Aoife earn her pocket money?
  **brain:** she earns her pocket money at the nail bar. _(recalled: User: eight hours on her feet at the nail bar.)_
- [fresh.onset.clause s44 p_d10/ledger] **you:** what's Fintan retiring to do?
  **brain:** Well, I'm not sure. But I can guess it's something like gardening or painting. _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [fresh.onset.clause s44 p_d13/ledger] **you:** who or what was Nugget named after?
  **brain:** Nugget's name comes from the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since. _(recalled: User: off the racehorse that paid for Declan's kitchen.)_
- [fresh.onset.clause s44 p_du09/ledger] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad. _(recalled: User: He calls every driver big lad.)_
- [fresh.onset.clause s44 p_du06/ledger] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** The late night racket from upstairs at the new flat is the same as it was at the old flat. _(recalled: User: Then the trombone started.)_
- [fresh.onset.clause s44 p_r09/ledger] **you:** what's the depot man's nickname for every driver?
  **brain:** He calls every driver big lad. _(recalled: User: He calls every driver big lad.)_
- [fresh.onset.clause s44 p_u02/ledger] **you:** what area is my current address in?
  **brain:** My current address is in the south part of Dublin, near the boundary with Holywood. _(recalled: User: Dropped her home and then back to Holywood.)_
- [fresh.onset.clause s44 p_u03/ledger] **you:** what happened to the kids' rabbit?
  **brain:** I don't know. _(recalled: User: big enough for a fox with a bit of ambition.)_
- [fresh.onset.clause s44 p_u06/ledger] **you:** what's the story with Aoife's birthday celebration?
  **brain:** I'm not sure. It's been a while since she was here last time. _(recalled: User: She wants an escape room for the sixteenth now.)_
- [fresh.onset.clause s44 p_u09/ledger] **you:** how old is Declan?
  **brain:** He's forty-nine. _(recalled: User: He's fifty-one.)_
