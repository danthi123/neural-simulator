# six_read.py self-check (2027-01-01)

Run: `tools/cpusim.sh 2 -- /home/dant123/Projects/sim/.venv/bin/python _scratch_mw/six_read.py --selfcheck` (exit 0).

- Sections 4, 6a, 6b, N3, the test2 totals and the noise floor reproduce from the null files.
- Null vs null (4 cases, R and MX): no flip; rules 1, 2, 3 and 4 all fail.
- Limit: rule 2 cannot pass null-vs-null by construction (ON lies inside its own band). The leave-one-out line is the
  less circular number (P of 4/4 by chance < 0.00005).
- PASS path exercised once with throwaway synthetic files (R raised above each band, fake meta.json): PASS-ON-LIFE_WEEKLY.

Not covered by the script: weekly, long life (incl. MX LL-R), open_conv, blind read.
Choices where the draft is silent: rule 4's "real mean dR" is over all six dev seeds; without a rule-1 route, rules 3
and 4 are shown for both routes and fail. An abstain/empty rise gives PENDING-RULING instead of a pass.
The result JSON records no homes path: meta is read from `<result>.meta.json`, else `--homes` (`brain_data/_mw_{stem}`).

## --selfcheck output
```
SECTION 4 (computed from the null files)
  s42: 11/10/10 | 10..11 | 11/6/9 | 6..11 | R>=12, E 6..11 / E<=5, R 10..11 | 12/10 | 10..12 | 11/11 | 11..11  = draft
  s43: 12/12/11 | 11..12 | 9/8/8 | 8..9 | R>=13, E 8..9 / E<=7, R 11..12 | 11/10 | 10..11 | 6/10 | 6..10  = draft
  s44: 11/11/12 | 11..12 | 9/11/8 | 8..11 | R>=13, E 8..11 / E<=7, R 11..12 | 10/12 | 10..12 | 7/11 | 7..11  = draft
  s100: 11/10/8 | 8..11 | 9/9/11 | 9..11 | R>=12, E 9..11 / E<=8, R 8..11 | 9/9 | 9..9 | 10/13 | 10..13  = draft
  s101: 12/14/13 | 12..14 | 7/7/7 | 7..7 | R=15, E 7 / E<=6, R 12..14 | 10/12 | 10..12 | 12/10 | 10..12  = draft
  s102: 11/10/12 | 10..12 | 7/9/8 | 7..9 | R>=13, E 7..9 / E<=6, R 10..12 | 10/9 | 9..10 | 9/8 | 8..9  = draft
  test2 null totals R 62 and 62, E 55 and 63 (draft 62 and 62, 55 and 63)
  noise floor: six seeds dR 0.83 dE 1.33; 43/44/100/101 dR 1.25 dE 1.25 (draft 0.83 1.33 1.25 1.25)
SECTION 6a (largest null count per seed)
  dev intact (of 30): [21, 17, 18, 18, 18, 16]  = draft
  dev lived (of 19): [4, 12, 10, 5, 10, 3]  = draft
  test2 intact (of 30): [13, 17, 18, 19, 20, 14]  = draft
  test2 lived (of 19): [10, 11, 4, 9, 2, 11]  = draft
SECTION 6b (looping replies in the null files, all arms and lived)
  dev 18 files: one-word x4 0, two-word x3 0 (draft 0, 0)
  test2 12 files: one-word x4 0, two-word x3 0 (draft 0, 0)
  detector unit check: True
  N3: test2 seed 101 E_never [2, 2] (draft 2 of 3)
REPRODUCTION: ALL MATCH

NULL-VS-NULL (OFF = ss=seed nulls; fake ON/shuffled = other sleep seeds; RO for MX = ss1)
-- case 1: branch R, dev ON = null index 1

PER SEED dev (ON minus OFF; bands from the null files; broken = intact/lived count vs bar)
seed  | ON R E  | OFF R E | dR dE | R band  E band  | noharm literal | broken ON (bar) | loops | abst/empty ON<-OFF | gate
42    | 10  6   | 11 11   | -1 -5 | 10..11  6..11  | fail   fail    | 21/4 (21/4) | 0 | 1/0 <- 0/0 | False  (seen, not counted)
43    | 12  8   | 12  9   | +0 -1 | 11..12  8..9   | fail   fail    | 16/12 (17/12) | 0 | 0/0 <- 0/0 | False
44    | 11 11   | 11  9   | +0 +2 | 11..12  8..11  | fail   fail    | 16/10 (18/10) | 0 | 0/0 <- 0/0 | False
100   | 10  9   | 11  9   | -1 +0 | 8..11  9..11  | fail   fail    | 18/3 (18/5) | 0 | 0/0 <- 0/0 | False
101   | 14  7   | 12  7   | +2 +0 | 12..14  7..7   | fail   fail    | 16/10 (18/10) | 0 | 0/0 <- 0/0 | False
102   | 10  9   | 11  7   | -1 +2 | 10..12  7..9   | fail   fail    | 15/3 (16/3) | 0 | 0/0 <- 0/0 | False  (seen, not counted)

PER SEED test2 (ON minus OFF; bands from the null files; broken = intact/lived count vs bar)
seed  | ON R E  | OFF R E | dR dE | R band  E band  | noharm literal | broken ON (bar) | loops | abst/empty ON<-OFF | gate
42    | 10 11   | 12 11   | -2 +0 | 10..12  11..11  | fail   fail    | 13/3 (13/10) | 0 | 0/0 <- 0/0 | -
43    | 10 10   | 11  6   | -1 +4 | 10..11  6..10  | fail   fail    | 17/11 (17/11) | 0 | 0/0 <- 0/0 | -
44    | 12 11   | 10  7   | +2 +4 | 10..12  7..11  | fail   fail    | 15/4 (18/4) | 0 | 0/0 <- 0/0 | -
100   |  9 13   |  9 10   | +0 +3 | 9..9   10..13  | fail   fail    | 16/9 (19/9) | 0 | 0/0 <- 0/0 | -
101   | 12 10   | 10 12   | +2 -2 | 10..12  10..12  | fail   fail    | 15/2 (20/2) | 0 | 1/0 <- 1/0 | -
102   |  9  8   | 10  9   | -1 -1 | 9..10  8..9   | fail   fail    | 14/11 (14/11) | 0 | 0/0 <- 0/0 | -

rule 1 (dev 43/44/100/101): mean dR +0.25 per seed [0, 0, -1, 2]; mean dE +0.25 per seed [-1, 2, 0, 0]; route None
rule 2: no-harm (FLIP reading, v2.1 N2) 0/4 | literal A1 (report) 0/4
rule 3 (test2): total R 62 E 63; R below band min on []; E above band max on []; R route False (R>=68, E<=63) / E route False (E<=50, R>=62)
rule 4 (shuffled, six seeds): shuf mean dR -0.33 dE -0.17; real mean dR -0.17 dE -0.33; R route False / E route False
rule 5 (A4 gate on ON dev): {42: False, 43: False, 44: False, 100: False, 101: False, 102: False}
engagement faults: 30
6a dev intact: over bar none -> ok
6a dev lived: over bar none -> ok
6b dev: ok
6a test2 intact: over bar none -> ok
6a test2 lived: over bar none -> ok
6b test2: ok
6c abstain/empty rises (intact, ON over OFF): 1
  dev s42 abstain: 0 -> 1

  VERDICT branch R: NO-FLIP; failed: rule1, rule2 0/4, rule3, rule4, rule5; undefined: engagement; 1 abstain/empty rise(s) NEED A WRITTEN RULING [weekly, long-life, open_conv guards and blind read NOT checked here]
-- case 2: branch R, dev ON = null index 2
  rule 1 (dev 43/44/100/101): mean dR -0.50 per seed [-1, 1, -3, 1]; mean dE +0.00 per seed [-1, -1, 2, 0]; route None; rule 2: no-harm (FLIP reading, v2.1 N2) 0/4 | literal A1 (report) 0/4; rule 3 (test2): total R 62 E 63; R below band min on []; E above band max on []; R route False (R>=68, E<=63) / E route False (E<=50, R>=62); rule 4 (shuffled, six seeds): shuf mean dR -0.17 dE -0.33; real mean dR -0.33 dE -0.17; R route False / E route False
  VERDICT branch R: NO-FLIP; failed: rule1, rule2 0/4, rule3, rule4; undefined: rule5 gate undefined (no both-off), engagement; 1 abstain/empty rise(s) NEED A WRITTEN RULING [weekly, long-life, open_conv guards and blind read NOT checked here]
-- case 3: branch MX, dev ON = null index 1
  rule 1 (dev 43/44/100/101): mean dR +0.25 per seed [0, 0, -1, 2]; mean dE +0.25 per seed [-1, 2, 0, 0]; route None; rule 2: no-harm (FLIP reading, v2.1 N2) 0/4 | literal A1 (report) 0/4; rule 3 (test2): total R 62 E 63; R below band min on []; E above band max on []; R route False (R>=68, E<=63) / E route False (E<=50, R>=62); rule 4 (shuffled, six seeds): shuf mean dR -0.33 dE -0.17; real mean dR -0.17 dE -0.33; R route False / E route False
  VERDICT branch MX: NO-FLIP; failed: rule1, rule2 0/4, rule3, rule4, rule5, MX attribution; undefined: engagement; 1 abstain/empty rise(s) NEED A WRITTEN RULING [weekly, long-life, open_conv guards and blind read NOT checked here]
-- case 4: branch MX, dev ON = null index 2
  rule 1 (dev 43/44/100/101): mean dR -0.50 per seed [-1, 1, -3, 1]; mean dE +0.00 per seed [-1, -1, 2, 0]; route None; rule 2: no-harm (FLIP reading, v2.1 N2) 0/4 | literal A1 (report) 0/4; rule 3 (test2): total R 62 E 63; R below band min on []; E above band max on []; R route False (R>=68, E<=63) / E route False (E<=50, R>=62); rule 4 (shuffled, six seeds): shuf mean dR -0.17 dE -0.33; real mean dR -0.33 dE -0.17; R route False / E route False
  VERDICT branch MX: NO-FLIP; failed: rule1, rule2 0/4, rule3, rule4, MX attribution; undefined: rule5 gate undefined (no both-off), engagement; 1 abstain/empty rise(s) NEED A WRITTEN RULING [weekly, long-life, open_conv guards and blind read NOT checked here]

LEAVE-ONE-OUT (extra, not a draft rule): ON = one dev null, band = the other two; per-seed no-harm pass share
  s42 0.33 s43 0.00 s44 0.33 s100 0.33 s101 0.33 s102 0.67; P(4/4 on scored seeds by chance) 0.0000

SELFCHECK: OK
```

## Seen data: --branch MX, mxr s42 + s102 vs ss=seed nulls (dev only)
```

PER SEED dev (ON minus OFF; bands from the null files; broken = intact/lived count vs bar)
seed  | ON R E  | OFF R E | dR dE | R band  E band  | noharm literal | broken ON (bar) | loops | abst/empty ON<-OFF | gate
42    | 13  6   | 11 11   | +2 -5 | 10..11  6..11  | pass   pass    | 14/5 (21/4) | 0 | 0/0 <- 0/0 | True  (seen, not counted)
43    | no ON run
44    | no ON run
100   | no ON run
101   | no ON run
102   | 14  8   | 11  7   | +3 +1 | 10..12  7..9   | pass   pass    | 14/3 (16/3) | 8 | 0/0 <- 0/0 | True  (seen, not counted)

PER SEED test2 (ON minus OFF; bands from the null files; broken = intact/lived count vs bar)
seed  | ON R E  | OFF R E | dR dE | R band  E band  | noharm literal | broken ON (bar) | loops | abst/empty ON<-OFF | gate
42    | no ON run
43    | no ON run
44    | no ON run
100   | no ON run
101   | no ON run
102   | no ON run
rule 5 (A4 gate on ON dev): {42: True, 102: True}
engagement faults: 3
  dev-on s102: ['reader sha cce0faadda5c != shipped ce68768ed739']
  dev-off s42: ['UNDEFINED: no trunk meta (brain_data/_mw__lw4_on_ss42_s42/trunk/meta.json)']
  dev-off s102: ['UNDEFINED: no trunk meta (brain_data/_mw__lw4_on_ss102_s102/trunk/meta.json)']
6a dev intact: over bar none -> ok
6a dev lived: over bar {42: 1} -> ok
6b dev: FAIL s102 hippocampus-off: 7 looping > 0; s102 intact: 1 looping > 0
6a test2 intact: over bar none -> ok
6a test2 lived: over bar none -> ok
6b test2: ok
6c abstain/empty rises (intact, ON over OFF): 0

VERDICT branch MX: INCOMPLETE (missing dev-on [43, 44, 100, 101]; dev-off [43, 44, 100, 101]; dev-shuf [42, 43, 44, 100, 101, 102]; test2-on [42, 43, 44, 100, 101, 102]; test2-off [42, 43, 44, 100, 101, 102]; dev-ro [42, 43, 44, 100, 101, 102]; test2-ro [42, 43, 44, 100, 101, 102]); failed: 6b dev; undefined: engagement [weekly, long-life, open_conv guards and blind read NOT checked here]
```
