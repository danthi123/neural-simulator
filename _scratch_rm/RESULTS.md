# RM results: every-turn reminding (scored 2026-12-29 on host dant123-wk; seed 42, lives L-dev-03/04/05, cp 7 and 14). Bars: `_scratch_rm/BARS.md`

## Verdict: CARRIER-LIMITED (BARS.md name: NULL, READ)
M1 fails: with every gold episode reinstated by oracle, UU is 0.057 (bar 0.25). M2 fails: natural reminding UU is 0.026 (bar 0.15).
Even perfect addressing does not get reader v2 to use told facts through state reinstatement at the default gain (0.5).
This is a verdict on this method (episode-state reinstatement, this gain, this speaking state), not on the capability.

## Instrument
`uu_score --v2`, 3 blind judges (rubric A2), 90 brain + 75 calibration items -> `rm_score.json`, `uu_score.out`; tables `rm_table.py` -> `rm_table.out`;
mechanical tables `TABLES.md`. Gates V1, V2, V3 (informed 1.987, F_gen 0.000), V4 (uu kappa 0.911, intrusion 0.884, invention 0.804), schema pass.
V5 NOT-RUN (arm prefixes hide "both-off", as in CS), so the scorer prints HEADLINE UNDEFINED; by hand UU(both-off) - F_gen = +0.000 (R2, D, D@aws).
Engagement E1, E2, E4 hold (`TABLES.md`); E3 holds (reader merge line in RN/RO/weekly-RN logs, none in DN logs). uu kappa >= 0.70. So the BARS UNDEFINED rule does not fire.
CIs: paired, 95%, the wider of probe-level and life-clustered, 2000 resamples, seed 0.

## Arms
| arm | UU (48 probes) | UU cp14 | uu>0 | cued twin | ctl intrusion | lure intrusion | broken (uu+ctl) | broken uu |
|---|---|---|---|---|---|---|---|---|
| R2 (reader, off) | 0.010 | 0.021 | 1 | 0.111 | 0.125 | 0.250 | 0.458 | 0.562 |
| RN (reader, natural) | 0.026 | 0.021 | 2 | 0.139 | 0.125 | 0.250 | 0.514 | 0.646 |
| RN intact-noremind | 0.010 | 0.021 | 1 | 0.111 | 0.125 | 0.250 | 0.458 | 0.562 |
| RO (reader, oracle = ceiling) | 0.057 | 0.062 | 5 | 0.111 | 0.125 | 0.250 | 0.514 | 0.646 |
| D (default, off; 3090) | 0.021 | 0.042 | 2 | 0.139 | 0.083 | 0.167 | 0.458 | 0.562 |
| D@aws (default, off) | 0.010 | 0.021 | 1 | 0.028 | 0.083 | 0.167 | 0.375 | 0.521 |
| DN (default, natural; AWS) | 0.010 | 0.021 | 1 | 0.028 | 0.083 | 0.167 | 0.444 | 0.604 |

| contrast | UU | broken (uu+ctl) | ctl intrusion |
|---|---|---|---|
| RN - R2 | +0.016 [+0.000, +0.047] | +0.056 [+0.014, +0.111] | 0.000 |
| RN - RN noremind | +0.016 [+0.000, +0.047] | +0.056 [+0.014, +0.111] | 0.000 |
| RO - R2 | +0.047 [+0.010, +0.099] | +0.056 [-0.014, +0.139] | 0.000 |
| RO - RN | +0.031 [+0.000, +0.073] | 0.000 | 0.000 |
| DN - D@aws | 0.000 [0.000, 0.000] | +0.069 [+0.000, +0.139] | 0.000 |
| DN - DN noremind | 0.000 [0.000, 0.000] | +0.069 [+0.000, +0.139] | 0.000 |

## Bars
| bar | result | pass |
|---|---|---|
| M1 ceiling UU(RO) >= 0.25 | 0.057 | FAIL |
| M2 UU(RN) >= 0.15, RN - R2 >= +0.10, CI lo > 0 | 0.026; +0.016, lo 0.000 | FAIL |
| M3 guards (RN <= R2 + 0.05) | intrusion +0.000; broken +0.056 (4 replies of 72) | FAIL (broken) |
| M4 LL-R cp14 per life | RN 5/4/0 = R2 5/4/0 | pass |
| M5 weekly RN-W | identity 4/4, recall 8/8 (fp claims 0, xbind 0; DN-W the same) | pass |
| M6 RN - RN noremind >= +0.05, CI lo > 0 | +0.016, lo 0.000 | FAIL |

## Natural gold-hit rate vs UU
| arm | gold episode reinstated, uu probes | UU | UU where gold reinstated | UU where not |
|---|---|---|---|---|
| RN | 10/48 (0.208; reminders 8/25) | 0.026 | 0.125 (n 10; same probes RO 0.175, R2 0.050) | 0.000 (n 38) |
| DN | 13/48 (0.271; reminders 9/26) | 0.010 | 0.038 (n 13; D@aws 0.038) | 0.000 (n 35) |
| RO | 48/48 (1.000) | 0.057 | 0.057 | n/a |
Addressing is also weak (about 1 probe in 4 or 5), but raising it to 1.0 moves UU only to 0.057. The gold split is post hoc and small.

## Report (no bar)
- By split (RN / R2 / RO): D1 .019/.019/.037; D2 .036/.000/.083; "?" .028/.028/.083; no "?" .025/.000/.042; one fact .060/.024/.107; two facts .000/.000/.019.
- Per life UU 03/04/05: RN .047/.000/.031, RO .047/.031/.094, R2 .000/.000/.031.
- RO cued twins (gold reinstated on 18/18) score 0.111, the same as R2: even a cued question gets no lift from the oracle state.
- Lure controls: intrusion 0.250 in R2, RN and RO alike, so forced lure reinstatement produced no extra blurting.
- LL-R cp14 sum: RN 9, RO 9, R2 9, D 11, DN 10, D@aws 10. Hippocampus-off: RN 5, R2 5, D 4, D@aws **10**. The D@aws value does not reproduce D on the 3090
  (by life 3/8 6/8 1/8 vs 1/8 3/8 0/8), unexplained; not used by any bar.
- RO lived, LL and UU-noremind replies are identical to R2 (determinism 297/297, 51/51, 90/90).

## Reading it against prerequisites
- Reader v2 uses facts that are in its text context (C1 UU 0.344 / 0.307, `_scratch_tu/V2_RESULTS.md`). The same facts delivered as a reinstated
  fast-memory change give 0.057. The gap is between "in the context" and "added to the matrix memory", not mainly in which episode is picked.
- Confound on the ceiling: the speaking state itself is bad on these turns. R2 already has 0.56 of uu replies broken (adapters-on voice), against
  0.19 with adapters and hippocampus off (which scores UU 0). The ceiling is measured through that voice; fixing it is a prerequisite for a clean
  read of any carrier. It is not evidence that the carrier would pass once fixed.
- Not tried: other reinstatement gains; reinstated content re-entering as re-experienced tokens (replay into context) rather than a weight delta.

## Caveats
One seed, 3 dev lives, no test lives. No fresh-context skeptic was run on this scoring (the scoring agent could not spawn one). Judge 2's note fields
are templated (category + first 60 characters of the reply); per-judge means agree (RO .062/.052/.042, R2 .010/.010/.010, RN .031/.021/.021).
Judges are not fully blind to register (bundle style_caveat). No default changes; `remind_every_turn` stays OFF.

Skeptic (run after this scoring): NULL on the bars survives; "carrier is the limit" NOT established (broken voice, summed delta). See `brain/research/2026-12-26-every-turn-reminding.md`.
