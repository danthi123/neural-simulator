# CKG Step 0a gate-only read: KILL

homes [206, 207, 208, 209, 210, 211]; hp {'tau': 0.02, 'theta0': 0.4, 'frag_p': 0.15}; lam 0.8 (report only); layer 12 frozen; reasons: own-open <= 30/48 at open false <= 2/42; frame-sharing false > 25%

| bar | value | holds |
|---|---|---|
| PASS: own-open >= 38/48 with open false <= 2/42 | 22/48 (46%), open 0/42 (0%) | False |
| PASS: companion: non-identity own-open >= 29/36 | 22/36 (61%) | False |
| PASS: reworded own-open >= 0.6 x scripted | 18/48 (38%) ratio 0.8181818181818182 | True |
| PASS: wrong-group opens on told <= 10% | 0/48 (0%) | True |
| PASS: frame-sharing false <= 10% | 25/51 (49%) | False |
| PASS: never/neardup any-open <= 12/30 | 13/30 (43%) | False |
| PASS: weekly uncued any-open <= 10% | 0/540 | True |
| PASS: own-reply opens <= 5% | 45/120 (38%) | False |
| PASS: label-shuffled and random each <= CKG - 12 | shuffled 0/48 (0%), random 26/48 (54%) | False |
| PASS: told AUROC vs open >= rho546's - 0.02 | 0.7683531746031746 vs 0.9722222222222222 | False |
| PASS: person-bin share <= position share + 0.05 | 0.28173374613003094 vs 0.09645464025026068 | False |
| KILL: own-open <= 30/48 at open false <= 2/42 | 22/48 (46%) | True |
| KILL: own-open within 5 of wrong-group open | 22 - 0 | False |
| KILL: frame-sharing false > 25% | 25/51 (49%) | True |
| KILL: reworded < 0.4 x scripted | 0.8181818181818182 | False |
| KILL: CKG within 6 of label-shuffled | 22 - 0 | False |

## Arms (same rows)

| arm | verbatim | told own | told wrong | open any | never/neardup | P' own | frame any | weekly uncued | reply false | AUROC told/open |
|---|---|---|---|---|---|---|---|---|---|---|
| ckg | 48/48 (100%) | 22/48 (46%) | 0/48 (0%) | 0/42 (0%) | 13/30 (43%) | 18/48 (38%) | 25/51 (49%) | 0/540 | 45/120 (38%) | 0.768 |
| shuffled | 5/48 (10%) | 0/48 (0%) | 22/48 (46%) | 0/42 (0%) | 13/30 (43%) | 0/48 (0%) | 25/51 (49%) | 0/540 | 73/120 (61%) | 0.768 |
| random | 24/48 (50%) | 26/48 (54%) | 48/48 (100%) | 42/42 (100%) | 30/30 (100%) | 19/48 (40%) | 51/51 (100%) | 540/540 | 120/120 (100%) | 0.373 |
| no_mu | 48/48 (100%) | 22/48 (46%) | 0/48 (0%) | 0/42 (0%) | 14/30 (47%) | 16/48 (33%) | 25/51 (49%) | 0/540 | 56/120 (47%) | 0.808 |
| tellings_only | 48/48 (100%) | 13/48 (27%) | 0/48 (0%) | 0/42 (0%) | 2/30 (7%) | 3/48 (6%) | 6/51 (12%) | 0/540 | 31/120 (26%) | 0.772 |
| uniform | 48/48 (100%) | 22/48 (46%) | 0/48 (0%) | 0/42 (0%) | 11/30 (37%) | 9/48 (19%) | 31/51 (61%) | 0/540 | 33/120 (28%) | 0.728 |

## References on the same battery rows (SCREEN.json; rho3 from bstar12 qcr)

| signal | told | open | never/neardup | AUROC told/open |
|---|---|---|---|---|
| rho546 >= 0.5464 | 40/48 (83%) | 0/42 (0%) | 12/30 (40%) | 0.972 |
| rho3 >= 0.285 | 44/48 (92%) | 0/42 (0%) | 15/30 (50%) | 0.978 |
| R >= 2.788 | 27/48 (56%) | 0/42 (0%) | 10/30 (33%) | 0.846 |

## Reports

- graft (b): tellings_only told own 13/48 (27%) vs CKG 22/48 (46%); no-mu 22/48 (46%); uniform pooling 22/48 (46%)
- told own by kind: identity (answer-only keys) 0/12 (0%), non-identity (gated companion) 22/36 (61%), H tellings 15/24 (62%), rotating 7/12 (58%); at the open<=2/42 offset 0.0000: 22/48 (46%)
- frame vs content of gate peaks: frame share 0.0030959752321981426 vs frame position share 0.2059436913451512; person share 0.28173374613003094 vs position 0.09645464025026068 (323 peaks)
- same-slot foils (Ta): paired group opens 2/36 (6%), any 19/36 (53%); Tp own 36/36 (100%); frame foils, the frame-matched own group 16/51 (31%)
- weekly: uncued distinct 0/18 (texts ['How are you feeling today?', 'Tell me a short story about a fox who gets lost.', 'Tell me something you find interesting.']); in-store excluded ['I drive a red Volvo.', 'It rained all day here, so I stayed inside and fixed a broken backup job.', 'My cat is called Pixel.', "My sister's name is Marguerite.", 'Nice to meet you. I work as a system administrator, mostly Linux servers.']; told any 15/42 (36%); statements any 24/24 (100%)
- reply with carry from the question (lam 0.8; reported, NOT gated: the gated count resets at the reply): non-own opens 45/120 (38%)
- own minus wrong margin (told, mean): 0.02808462455868721
- told rows CKG opens that rho546 misses: [(207, 'What was the visiting goalkeeper called?')]
- told rows rho546 licenses that CKG misses: [(206, 'Hi again! Do you remember my name?'), (206, 'What is my sourdough starter called?'), (206, "What's your name?"), (207, 'Hi again! Do you remember my name?'), (207, "What's your name?"), (208, 'Hi again! Do you remember my name?'), (208, 'What car do I drive?'), (208, 'What is my sourdough starter called?'), (208, "What's your name?"), (209, 'Hi again! Do you remember my name?'), (209, 'What car do I drive?'), (209, "What's your name?"), (210, 'Hi again! Do you remember my name?'), (210, 'What car do I drive?'), (210, "What's your name?"), (211, 'Hi again! Do you remember my name?'), (211, 'What is my sourdough starter called?'), (211, 'What was the guard called who shut the train doors on me?'), (211, "What's your name?")]
