# Cross-life diversity gate (2026-12-23)

Check: `python3 -I validate_life.py --cross lives/` (read-only, exit 1 on any ERROR). It runs over all 11 lives (pilot1 = L-dev-01, pilot2 = L-dev-02, and the 9 new ones). Per-life validation is unchanged: `python3 -I validate_life.py lives/<life>.json`.

## What the gate checks
| Check | Error rule | Warning rule |
|---|---|---|
| Shared names | any cast name or name token shared by two lives (generic words such as court, cottage, mrs, green, general are ignored); a cast name of one life appearing in the other's turns | capitalised words shared by two lives (real-world words such as Italian, Queen) |
| Shared distinctive values | any non-common key shared by two lives | none |
| Calendar skeleton | a pair hits 2 or more of: same n_days and start weekday; same checkpoints; session-day overlap 0.70 or more; same longest gap (same length, start within 2 days) | one hit |
| Sentence frames | a pair where 4 or more turns of one share a 5-gram frame (at least 2 content words) with the other; any frame present in 3 or more lives | one to three shared frames in a pair |
| Probe-question frames | a 4-gram question frame used in 4 or more lives; a pair where 6 or more probes reuse frames; a 3-word question opener making up 10% or more of all probes | the same frames in 3 lives, or in a single pair |
| Never-question cue words | a word making up 10% or more of never probes and more than 3 times as common in recall probes; a life whose cue phrases (never, did I ever, do you know...) mark never probes over 20% and over twice the recall rate | smaller enrichment |

Thresholds are the `TH` dict in `cross_life()`; the pooled numbers are printed with the stats block.

## Before and after (11 lives)
| Measure | Before | After |
|---|---|---|
| Errors | 46 | 0 |
| Warnings | 104 | 98 |
| Cast name of one life in another life's turns | 1 pair (a car name) | 0 |
| Shared names / shared distinctive keys | 0 / 0 | 0 / 0 |
| Turn frames in 3 or more lives | 4 (cried in the car park; to lie on the floor; bet you can't tell me; the end of the month) | 0 |
| Pairs with 4 or more turns sharing 5-gram frames | 5 | 0 |
| Probe-question 4-gram frames in 4 or more lives | 14 (do for a living in 9 lives; where do I live in 7; the name of the in 6; what's changed for me in 5; and others) | 0 |
| Probe-question frames in exactly 3 lives | 16 | 7 (warnings) |
| Pairs with 6 or more probes reusing frames | 20 | 0 |
| Never-question cue words over the error line | name (17.2% of never probes vs 4.0% of recall), called (16.4% vs 3.9%) | none; surname 7.8% vs 0.0% stays as a warning |
| Pooled never-question cue-phrase share (never vs recall) | 0.047 vs 0.034 | 0.039 vs 0.034 |
| Calendar skeleton clashes | 1 pair (pilot1 and pilot2), exempt | 1 pair, exempt |

Per-life validation after the fixes is unchanged: 0 errors in every life; the earlier warnings remain (L-test-04 no-fact share 0.56, L-test-06 0.53, pilot1 four facts told more than 4 times). `check_pilot1_life.py` reports 0 defects on pilot1 and L-test-03.

## What was changed (text only)
- 84 probe questions were reworded (the in-life ask turn is changed with its probe, the two stay equal). Savings A@14 and A-final pairs were kept identical to each other.
  - Stock recall routes were replaced by varied ones: job asks ("do for a living" became job, line of work, trade, occupation, earns his money), home asks ("where do I live" became address, whereabouts, front door), "what's the name of" (who is, what do they call, what does it go by), "what's changed for me" and "what do you know about me so far".
  - Seven never probes that asked for a name or what something is called were reworded as who-questions, so the never slots are the same and the cue words are not.
  - Five "bet you can't tell me" asks across 5 lives were rewritten, plus "Quiz for you while I find a pen".
  - Rewrites were checked for new clashes: rewrites that created a frame shared by two lives (address am I at, what's different about my life, what do they call, who did I answer to) were varied again.
- 22 non-ask turns were reworded for repeated idioms and similes: the car park cry, lying on the floor, the end of the month, the size of a tablecloth, a face like a disappointed X, a noise like a X, a lot of leaflets, the whole pub went quiet, a cup of tea and, no idea what, and others.
- One shared name removed: L-test-04 mentioned a car that is a cast member in pilot1; it is now a different make.
- Counts by life (probe questions, other turns): L-dev-03 10/1, L-dev-04 10/0, L-dev-05 5/2, L-test-01 13/0, L-test-02 11/2, L-test-03 3/0, L-test-04 6/6, L-test-05 5/1, L-test-06 8/10, pilot1 5/0, pilot2 8/0.
- No key, fact, told record, probe type, placement or day changed, so gaps, buckets, savings pairs and the registry are untouched. The edit script replays from the pre-pass copies in `lives/_orig_div/`: `cd lives && python3 -I _diversity_fix.py` (git-ignored: it holds test-life text).
- Pilot sha256 files were refreshed (pilot1.sha256, pilot2.sha256) because those two lives changed.

## Not fixed: pilot1 and pilot2 share one calendar skeleton
Both are 35 days from a Monday, checkpoints 7/14/28/35, 25 sessions, and a 5-day gap at day 22-23 (session overlap 0.72). It cannot be fixed by editing:
- A +7 day shift after day 7 breaks the spec bounds (skipped days 6..12, the A@14 window).
- Moving the sessions on days 19-21 is not possible: Admiral's burial and the move day are chained by the story, and weekday words are woven through the turns.
- A start-weekday rotation would need edits in about 29 turns with weekday words.
The validator records it as `SKELETON_EXEMPT` (a warning, not an error). Decision for the owner: keep pilot2 as a smoke and dev-only life (not evidence, not part of any 9-life claim), or have it rewritten with a new calendar. The eval set (3 dev and 6 test) uses only L-dev-03/04/05 and L-test-01..06, which share no skeleton signal pair.

## Remaining warnings (98), none blocking
- 7 probe-question frames in exactly 3 lives (what does my dad; what even are you; do I take my; know about my family; if you were listening; I do for work; see if it stuck) and 1 in 3 lives for "was wrong with the".
- Shared capitalised words in 17 pairs, all real-world words or generic place words (Italian, Victorian, Margaret, Fleetwood Mac).
- 'surname' leans toward never probes (7.8% of never probes, none of the recall probes); 'long', 'many', 'people' each under 5%.
- pilot1 has a never cue-phrase share of 0.21 vs 0.12 recall (under the error line).

## Rubric minimum for the final table
Critic means (lowest dimension, after the critic pass): L-dev-03 4.0, L-dev-04 4.72, L-dev-05 4.1, L-test-01 4.0, L-test-02 4.1, L-test-03 4.0, L-test-04 4.0, L-test-05 4.0, L-test-06 4.0. Pilots: 3.6 (diversity), below the bar of 4, so dev-only. Diversity is at 4.0 for six lives with no margin; this pass rewords only probes and idioms and does not raise those scores.
