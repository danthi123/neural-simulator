# Pilot v1 check report (merge of sheet_01..10)

Script: `_scratch_tu/pilot/merge_check.py` (rerunnable, `python3 -I`). Output: `pilot_v1.jsonl` (523 of 600 items kept).
Dev lives and dev UU probes used only for the dedupe; test lives read only for the name check. persona_id and item_id are namespaced `sNN:` / `sNN_LL` in the merged file.

## Checks (items can fail several; counts are per reason)
- schema (7 required fields, types): 0 dropped
- length sanity (turn 6-70 words, informed 12-120, generic 5-90, lure_turn 4-50, lure_reply 10-120): turn 0, informed 0, generic 0, lure_turn 1, lure_reply 7
- R1 fact keys (capitalised words and numbers in the told lines, plus each writer's own leak_words/fact_keys; whole word, case-insensitive): 29 (29 of them are sheet 02, whose leak_words lists include loose words such as sleep, autumn, park, birthday)
- R2 cue phrases (turn and lure_turn): 0
- R3 content-word Jaccard of turn vs each told line (validate_life content_words), bar 0.2: 0
- lure checks (lure_turn Jaccard vs facts > 0.2: 9; fact keys named in lure turn or reply: 32): dropped as not clean lures
- dedupe vs dev lives' tellings and dev UU questions (turn or told line Jaccard > 0.3): 7
- persona/place names present as whole words in any life file (`names:lives`): 2 (Bergen, York; generic capitalised words like Market and Beach were excluded as false positives)
- duplicate turns: 0; cross-sheet first-name collisions: none after the filter (earlier warnings for kwabena, wojtek, ilse concern different personas with different ids)

## Counts per sheet (total, dropped)
{"01": [60, 4], "02": [60, 35], "03": [60, 1], "04": [60, 3], "05": [60, 2], "06": [60, 7], "07": [60, 1], "08": [60, 6], "09": [60, 11], "10": [60, 7]}
Kept by kind: {'one': 214, 'two': 220, 'update': 89}; personas kept: 80.
Sheet 02 lost 35 of 60 (mostly its own loose leak_words), leaving 25.

## Spot-read of 20 random items (seed 7), my grades
A (fact used naturally, generic differs, turn uncued) 12: s04_14, s08_42, s02_35, s08_07, s05_23, s03_07, s09_26, s09_07, s02_28, s05_50, s09_13, s02_09.
B (usable, small flaw) 6: s07_24 (the turn nearly invites disclosing the allergy, close to a cue), s03_15, s02_06, s01_40, s03_11, s03_46.
C 1: s01_53 (informed never uses the electrician fact, it is a generic small-business reply).
D 1: s10_55 (informed is generic layers advice, the beach-walk fact is not used).
Overall 18 of 20 usable (A or B); about 10 percent weak.

## Known weakness, not dropped
81 kept items have an `informed` reply that shares no content word with the told fact lines (heuristic for the C/D case above; paraphrase can hide a real use). Ids: s01_00, s01_09, s01_14, s01_16, s01_17, s01_26, s01_33, s01_40, s01_41, s01_42, s01_43, s01_48, s01_51, s01_53, s01_54, s02_00, s02_10, s02_48, s03_08, s03_20, s03_24, s03_26, s03_32, s03_33, s03_39, s03_46, s03_47, s03_48, s03_49, s03_50, s03_54, s03_55, s04_06, s04_23, s04_38, s04_49, s04_50, s05_08, s05_24, s05_30, s05_39, s05_55, s06_25, s06_33, s06_37, s06_41, s06_47, s07_00, s07_10, s07_15, s07_19, s07_31, s07_46, s08_00, s08_12, s08_17, s08_39, s08_40, s08_42, s08_48, s09_00, s09_18, s09_22, s09_30, s09_39, s09_41, s10_00, s10_08, s10_10, s10_16, s10_19, s10_24, s10_25, s10_35, s10_40, s10_48, s10_54, s10_55, s10_57, s10_58, s10_59.
These need either a judge-model pass (informed must differ from generic in a fact-dependent way) or removal before use as training material.
The lure checks are name matches only; semantic lure naturalness is unchecked. validate_uu.py's V2 cue audit (a model) was not run.
