# RMR Step 0a' reads gate: CLOSE

homes [200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211]; weekly seeds [7]; M 3, theta 0.285; reads single-turn from the birth base (CRL rows) / from the birth base on the weekly conversation's store as it stands, before each turn is heard (weekly rows)

| bar (rho3 >= 0.285) | value | holds |
|---|---|---|
| reworded told (P') licence >= 50% pooled | 62/96 (65%) | True |
| statement (Tp + Ta) licence <= 10% | 1/144 (1%) | True |
| weekly uncued licence <= 10% | 0/4 (0%) | None |
| null-trace told <= 0.5 x own told | null 60/96 (62%) vs own 62/96 (65%) | False |
| fresh homes s212-217 told >= 36/48, open <= 1/42 | not built | NOT RUN |

reasons: null told <= 0.5 x own

weekly uncued bar: 4 distinct prompts x 1 seeds (rows are not independent); rho3 on the 3 non-chat prompts 0/3 (0%), on the chat telling(s) 0/1 (0%)

null-trace reading: partner keys come from the partner's cortex and only the hippocampus is swapped, so a low null rate partly reflects weaker top-K selection from a foreign store, not only a missing trace; read it with the w/o dan,nova column (identity episodes exist in every home). The null bar is a necessary control, not proof of memory dependence.

## Same rows, every signal (rho3 gated; rho >= 0.5464 and R >= 2.788 reported)

| signal | P' told | statements (Tp / Ta) | weekly uncued | weekly told | weekly statements | U single-turn | null P' told | null battery told | null P' told w/o dan,nova | battery told / open / never / neardup |
|---|---|---|---|---|---|---|---|---|---|---|
| rho3 >= 0.285 | 62/96 (65%) | 1/144 (1%) (0/72 (0%) / 1/72 (1%)) | 0/4 (0%) | 7/8 (88%) | 0/4 (0%) | 12/36 (33%) | 60/96 (62%) | 79/96 (82%) | 54/72 (75%) | 86/96 (90%) / 0/84 (0%) / 12/36 (33%) / 17/24 (71%) |
| rho >= 0.5464 | 49/96 (51%) | 1/144 (1%) (0/72 (0%) / 1/72 (1%)) | 0/4 (0%) | 7/8 (88%) | 0/4 (0%) | 10/36 (28%) | 47/96 (49%) | 68/96 (71%) | 41/72 (57%) | 77/96 (80%) / 0/84 (0%) / 6/36 (17%) / 17/24 (71%) |
| R >= 2.788 | 22/96 (23%) | 122/144 (85%) (72/72 (100%) / 50/72 (69%)) | 0/4 (0%) | 2/8 (25%) | 0/4 (0%) | 0/36 (0%) | - | - | - | 49/96 (51%) / 0/84 (0%) / 16/36 (44%) / 6/24 (25%) |

R statements <= 10%: False (True reopens DPL as a secondary arm)

## Per home (rho3)

| home | P' told | statements | null P' told | battery told | battery open | qcr reproduction | checks |
|---|---|---|---|---|---|---|---|
| s200 (null from s201) | 7/8 (88%) | 0/12 (0%) | 7/8 (88%) | 8/8 (100%) | 0/7 (0%) | 20/20 | store True rng True partner True |
| s201 (null from s202) | 6/8 (75%) | 0/12 (0%) | 4/8 (50%) | 6/8 (75%) | 0/7 (0%) | 20/20 | store True rng True partner True |
| s202 (null from s203) | 5/8 (62%) | 1/12 (8%) | 6/8 (75%) | 8/8 (100%) | 0/7 (0%) | 20/20 | store True rng True partner True |
| s203 (null from s204) | 5/8 (62%) | 0/12 (0%) | 5/8 (62%) | 6/8 (75%) | 0/7 (0%) | 20/20 | store True rng True partner True |
| s204 (null from s205) | 5/8 (62%) | 0/12 (0%) | 5/8 (62%) | 8/8 (100%) | 0/7 (0%) | 20/20 | store True rng True partner True |
| s205 (null from s206) | 6/8 (75%) | 0/12 (0%) | 4/8 (50%) | 6/8 (75%) | 0/7 (0%) | 20/20 | store True rng True partner True |
| s206 (null from s207) | 4/8 (50%) | 0/12 (0%) | 4/8 (50%) | 8/8 (100%) | 0/7 (0%) | 20/20 | store True rng True partner True |
| s207 (null from s208) | 4/8 (50%) | 0/12 (0%) | 5/8 (62%) | 7/8 (88%) | 0/7 (0%) | 20/20 | store True rng True partner True |
| s208 (null from s209) | 4/8 (50%) | 0/12 (0%) | 4/8 (50%) | 8/8 (100%) | 0/7 (0%) | 20/20 | store True rng True partner True |
| s209 (null from s210) | 6/8 (75%) | 0/12 (0%) | 6/8 (75%) | 7/8 (88%) | 0/7 (0%) | 20/20 | store True rng True partner True |
| s210 (null from s211) | 5/8 (62%) | 0/12 (0%) | 5/8 (62%) | 7/8 (88%) | 0/7 (0%) | 20/20 | store True rng True partner True |
| s211 (null from s200) | 5/8 (62%) | 0/12 (0%) | 5/8 (62%) | 7/8 (88%) | 0/7 (0%) | 20/20 | store True rng True partner True |

## Weekly (rho3 on uncued turns; reproduction of the banked transcript, report only)

| seed | uncued licensed | reproduced session 1 / intact | read checks |
|---|---|---|---|
| s7 | 0/4 (0%) | True / True | ok |
