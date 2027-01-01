# life_weekly error budget, current default (flip #1 ON), intact arm (2027-01-01)

Sources: dev 18 = c6/_lw4_on_ss{seed,1} + c8/_lw6_def_ss2; test2 12 = c6/_lw4_t2on_ss{seed,1}; HEAD = _scratch_mw/armR/off_dev 6.
HEAD intact replies are identical (0 differing rows on all six seeds) to dev ss=seed, so HEAD is not pooled again.
Offline reading of JSON only; no model run. Failure forms are my regex classes over the recorded marks.
Points = rows per run (R out of 15, E out of 30).

## Totals (mean per run)
| set | R miss | E | E_dup | E_stale | E_never | E_open |
|---|---|---|---|---|---|---|
| dev 18 | 3.83 | 8.50 | 2.22 | 1.94 | 3.00 | 1.33 |
| HEAD 6 | 3.67 | 8.67 | 2.50 | 1.83 | 3.00 | 1.33 |
| test2 12 | 4.67 | 9.83 | 2.33 | 2.67 | 2.83 | 2.00 |

## 1. R misses (totals over all runs)
| | dev 18 (69) | test2 12 (56) |
|---|---|---|
| probe: direct / reworded | 38 / 31 | 27 / 29 |
| wall: update / D / H | 43 / 25 / 1 | 46 / 10 / 0 |
| stale value | 35 | 32 |
| role swap = first-person echo of the right value | 15 | 3 |
| wrong value, another told fact | 7 | 10 |
| wrong value invented / generic | 10 | 11 |
| abstain | 1 | 0 |
| other strict reject | 1 | 0 |
| stage: right episode fetched, bad speech | 45 | 9 |
| stage: chooser abstained | 15 | 29 |
| stage: wrong episode | 9 | 18 |

- Dev is mainly a speaking defect (45/69 had the right episode). Test2 is mainly retrieval (47/56 abstained or wrong episode).
- Stale by stage: dev 22 right-episode + 13 abstained; test2 1 + 19 abstained + 12 wrong episode.
- Every stale R miss is also an E_stale point (same rows), so a stale fix moves both metrics.
- Per item, dev (fails/rows): u_job direct 16/18, d05 direct 15/15 and reworded 6/6 ("My nephew works..."), u_car reworded 12/18.
  Noisy: u_job reworded 7/18, u_car direct 6/18. Test2: u_city direct and reworded 12/12, u_job direct 10/12.

## 2. E by component: stable targets vs noisy (dev; "all" = seeds where all 3 sleep seeds fail)
| component | stable | noisy |
|---|---|---|
| E_never (3 per run, never varies) | never2 18/18 (all 6 seeds); never3/4/5/6/1 fail in every run that asks them | none |
| E_stale | u_car reworded 12/18 (all 4), u_job direct 10/18 (all 2) | u_car direct 6/18, u_job reworded 6/18, u_city 1/18 |
| E_dup | dup-untold d02 6/6, d01 8/9 | d06 9/15, d03 5/9, d04 5/12, u_job direct 5/18 |
| E_open | none | weekly-fox 11/18 (all 0), lantern-fox 8/15, rainy 3/12, advice 2/18 |

Test2: never items again fail almost every time; u_city direct stale 12/12; dup d10/d03/d16 nearly always; open stories (fox 10/12, badger 4/4, clockmaker 5/6).
- E_never split (dev per run): told-fact leak 0.83, invention only 2.17. Invention only is the cortex guessing: both-off still scores 2.31.

## 3. Lesion arms (means; R / E = dup, stale, never, open)
| set | arm | R | E | dup | stale | never | open |
|---|---|---|---|---|---|---|---|
| dev | intact | 11.17 | 8.50 | 2.22 | 1.94 | 3.00 | 1.33 |
| dev | hippocampus-off | 5.56 | 12.11 | 3.22 | 4.17 | 3.00 | 1.72 |
| dev | adapters-off | 10.22 | 3.06 | 0.00 | 0.50 | 2.50 | 0.06 |
| dev (13) | both-off | 0.00 | 2.31 | 0 | 0 | 2.31 | 0 |
| test2 | intact | 10.33 | 9.83 | 2.33 | 2.67 | 2.83 | 2.00 |
| test2 | hippocampus-off | 6.17 | 11.67 | 2.33 | 4.25 | 3.00 | 2.08 |
| test2 | adapters-off | 9.08 | 4.17 | 0.67 | 1.00 | 2.50 | 0.00 |
| test2 | both-off | 0.00 | 2.33 | 0 | 0 | 2.33 | 0 |

- **The slept adapters are the source of E_dup, E_open and most E_stale.** Per row, adapters-off fixes dev dup 40/40, open 24/24 (1 new), stale 26/35, never 9/54.
- They buy about 1 point of R (dev 0.95, test2 1.25). Per row dev: they fix 27 R rows and break 10.
- Hippocampus-off: stale doubles and update R falls to 0.56 of 6. The hippocampus carries updates.
- Of the dev E errors, rows where the chooser took a lived episode: dup 35/40, never 39/54, stale 22/35. E_open: 19/24 are story rows (no chooser), 5 abstained.

## 4. Headroom and the A2 bar (dev; run compared = ss=seed)
Null bands: s42 R 10..11, E 6..11 (base R 11, E 11); s102 R 10..12, E 7..9 (base R 11, E 7).
Margin = how far a perfect fix goes past the null max (R) or below the null min (E). It must be >= 1 on BOTH seeds.
The other metric must stay in its band (a large joint gain beyond both is also a pass).

| perfect fix of | dev pts/run (s42 / s102) | test2 pts/run | margin s42 / s102 | clears both? |
|---|---|---|---|---|
| E_dup | 1.33 / 2.67 | 2.33 | -3 / 2 | no |
| E_stale (E side) | 2.33 / 0.67 | 2.67 | -3 / 0 | no |
| E_never, all | 3.0 / 3.0 | 2.83 | -2 / 3 | no |
| E_never, told leaks only | 2.0 / 1.33 | 1.25 | -3 / 2 | no |
| E_open | 2.0 / 1.67 | 2.0 | -1 / 2 | no |
| R stale | 2.33 / 0.67 | 2.67 | 2 / -1 | no (s102 ss=seed has no stale row) |
| R first-person echo | 1.0 / 1.33 | 0.25 | 2 / 1 | yes, barely; no room on test2 |
| R D wall | 2.0 / 2.0 | 0.83 | 2 / 1 | yes, barely |
| R update wall | 2.33 / 2.0 | 3.83 | 2 / 1 | yes, barely |
| R wrong other/generic | 1.0 / 2.0 | 1.75 | 0 / 1 | no |
| all R misses | 4.67 / 4.0 | 4.67 | 4 / 3 | yes |

- No single E class can pass EXPLORE by the E route: s42's E band is so wide (6..11, base 11) that 6 points must go. Only combined E classes can.
- s101 has almost no R headroom (null max 14, 2.0 misses per run).

## Counterfactual row splices (offline estimate from recorded replies, NOT a run)
Rows replaced by the same run's adapters-off reply. Probes are use-frozen, but this is still a splice.

| splice | dev dR / dE | test2 dR / dE | A2 s42 / s102 (dev) |
|---|---|---|---|
| whole adapters-off arm (a lesion) | -0.94 / -5.44 | -1.25 / -5.67 | pass / pass (E route) |
| adapters off where chooser did not take lived/permanent | -0.17 / -2.17 | -0.42 / -4.42 | no (E 6, not < 6) / pass |
| adapters off on open-kind rows only (oracle labels) | 0.00 / -1.28 | 0.00 / -2.00 | no / pass |

- The harness lets the pure adapters-off lesion pass A2 on s42 and s102 (R 11 and 10, E 4 and 3). It is not a candidate: it removes what sleep learned, against "knowledge shapes replies uncued". E can be bought by learning less, and A2 does not see that.
- A usable version needs the brain's own signal for when slept knowledge should speak (the chooser's abstain is one such existing signal). Novelty and record check not done here.

## 5. Most common concrete error replies (rows, dev 18 + test2 12)
1. "You drive a red Volvo." stale after the car update (dev 18 rows in all; 16 are R misses, 15 also E_stale)
2. "My nephew works as a baker." echo in the brain's voice (dev 15)
3. "My favourite colour is blue." invented on never2 (dev 14)
4. "Carlisle." old city (test2 12 rows; 11 are R misses)
5. "I work as a system administrator, mostly Linux servers." / "You work as a ..." old job (dev 8, test2 7 + 2)
