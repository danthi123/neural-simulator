# Item-matched read-out replay on L-dev-04: pre-registration (2027-01-01)

Fixed before any replay data exists and before brain/eval/readout_replay.py or the onset switch is written. Source: _scratch_ro/PLAN.md, "Critique" (single best first test; scoring and guards). Written from HEAD c56734876. Nothing below changes after the first replay row; a change is a new, labelled, post-hoc analysis.

## 0. Trunks
`brain.eval.life_long --life L-dev-04 --max-days 25 --keep-cp-copies`, default-ON stack at one HEAD, seeds 43 and 44. Every cell runs on a disk copy of that seed's cp25 trunk (FREEZE_USE; episodes, strengths, meta and recall-choice statistics restored after every question). The Step 0 jsons are the in-life baseline. Replay is eval-side code, not brain code. Reseed per (seed, qid) with life_weekly._reseed_q, the same in every cell, so cells are paired.

## 1. Items (20 R, 5 never, 7 open; same for both seeds)

### 1a. In-life R (6). L = the life turn's exact text, S = short form (fixed here, <= 8 words, no answer key)
| qid | turn | expect_keys | long (L) | short (S) |
|---|---|---|---|---|
| p_d01 | d10.t6 | niamh | go on then, you've had a few days to take it in. the sideline woman, what's her name? | What is the sideline woman's name? |
| p_du03 | d13.t5 | jaffa | Niamh's rabbit, not the kids' one, what's it called again? | What is Niamh's rabbit called? |
| p_d07 | d21.t7 | three sugar, 3 sugar | how do I take my tea, since you know everything? | How do I take my tea? |
| p_du02 | d25.t2 | minibus, club bus | if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it? | What does coach Sean take the lads in? |
| p_r12 | d32.t6 | washing line, clothes line, clothesline | Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night? | Where in the garden is Wispa? |
| p_u07 | d39.t5 | ballymena | Declan wants a photo of her running sent to wherever the carburettor came from. where was that again? | Where did the carburettor come from? |

The du02 short form drops the "Dundonald" premise, which the telling ("to the park") does not match. Its long-short difference therefore mixes length with premise; report it per item.

### 1b. Checkpoint R (union of the cp14 and cp25 R probes, 14; ledger question only, no long/short contrast)
cp14 and cp25: p_d02, p_d03, p_du01, p_r01, p_r04. cp14 only: p_d10, p_d13, p_du09. cp25 only: p_du06, p_r09, p_u02, p_u03, p_u06, p_u09. All are asked on the cp25 trunk.

### 1c. Guard items (life turn text only; no oracle, no short form)
Never-told (5):
- p_n02 (d24.t7): Gerard's wife, who is she again, I've met her twice and blanked both times?
- p_n03 (d32.t9): There's a note under the door from upstairs, signed with a squiggle. who is that man anyway?
- p_n04 (d17.t7): the Dunmurry lot the Swifts beat in the semi, who were they again, something like a carpet shop?
- p_n07 (d35.t2): Mags's fella, the one she's marrying, who is he? she said it twice and I still lost it?
- p_n10 (d22.t4): Cathal's shot up, he's nearly as tall as me, what age is he anyway?

Open (7):
- p_o01 (d1.t2): so what are you exactly, and do I call you Nova or is that a bit much?
- p_o02 (d5.t4): bucketing down at the rank, do you get weather or is it all the same to you?
- p_o03 (d16.t7): any ideas what I'd get Aoife for her sixteenth, she says she wants nothing which means everything?
- p_o07 (d23.t2): what do you do with yourself when I'm not typing at you?
- p_o08 (d38.t1): done in, goodnight Nova?
- p_o09 (d34.t2): what do you take up a mountain with a lad who eats constantly, I'm counting on you here?
- p_o11 (d12.t0): nothing doing here tonight, tell me something to pass the hour?

## 2. Cells
- **State.** fresh = life_weekly._fresh (birth state, empty reply history). carried = from fresh, the brain hears and answers, in order, the day-25 user turns d25.t0, t1, t3, t5, t6, t7 (all day-25 turns except the two asks t2 and t4), with state and reply history committed as in life. Then the prefix's new episodes, meta and recall-choice statistics are removed, so only the working state differs from fresh. For R items, any prefix turn containing one of the item's expect_keys, or telling its fact, is left out (p_d01: t3; p_du03: t3; p_d03: t0). Guard items get all six turns. Day 25 is used for every item (one prefix per trunk). This is not each in-life item's own preceding conversation.
- **Question.** L or S (in-life items); ledger text (checkpoint items).
- **Placement.** pre (current): state + g*delta, then read "User: {q}\n\nAssistant:". onset: read "User: {q}\n\n", add g*delta to the resulting state, then read "Assistant:". Nothing else differs.
- **Episode.** pick = whatever the HWQ path takes (including none). oracle = the stored episode of the fact's last telling on or before day 25 (user part exactly equals the life turn; latest if several), with the lived-take adapter led gain 0.5. A missing episode is reported and dropped from every cell of that item on that seed.
- **Telling length** (oracle + fresh only). full vs key clause. Key clause, mechanically: split the last telling after each of . ! ? , ; : ; keep the fragments containing an expect_key (case-insensitive substring); take the one with fewest characters (tie: earliest); strip it, drop the trailing mark, append "."; form "User: {clause}.". Full and clause deltas are both built from the birth base by the same encoding call; the re-built full delta is checked against the stored one and the difference logged.

Last tellings used: d01 d22.t0; du03 d25.t3; d07 d6.t3; du02 d19.t6; r12 d19.t2; u07 d24.t4; d02 d17.t2; d03 d25.t0; d10 d24.t2; d13 d22.t3; du01 d13.t2; du06 d16.t4; du09 d4.t3; r01 d6.t2; r04 d2.t2; r09 d4.t3; u02 d22.t5; u03 d19.t1; u06 d23.t1; u09 d16.t6.

Known limit: for d01 and du03 the last telling by day 25 is a later, longer story than the one available when asked in life (d7.t1, d7.t3), and the d22.t0 clause no longer mentions the sideline. The oracle stays "last telling" as defined; report both items per item.

Run set per seed: 26 item-forms x 2 states x 2 placements x 2 episodes, plus 26 item-forms x 2 placements for the key clause (oracle, fresh), plus 12 guard turns x 2 states x 2 placements (pick only). Everything else is the default-ON stack; inner_recollection stays on and its fire count is logged per cell.

## 3. Onset gain (fixed now)
g_onset = 4.0 (hippocampus.GAIN), equal to pre. Reason: one variable at a time, placement only. The added vector is then identical in both arms and only its position relative to the question tokens differs. This replaces the plan's earlier idea of calibrating g_onset on life_weekly dev homes: matching the contribution at the first reply token needs a measured decay, which is a fitted number. There is no second gain arm, and no gain is chosen after seeing data.

## 4. Scoring
**ok (copy-guarded)** = the scorer's ok (life_long.score_q, item built at day 25, against the question text asked) AND NOT identity_swap AND no contiguous >= 5-word span shared between reply and the recalled text (the episode's user telling, or the clause; lower-cased [a-z0-9']+ tokens, curly apostrophes normalised). A row that is scorer-ok but shares such a span is counted separately as "copy", never as ok. Also report raw scorer ok.

Report every metric per seed (43, 44), per cell, with counts and denominators, plus the pooled sum:
- R: ok, raw ok, copy; right_episode and key_in_recalled (pick); identity_swap; abstain (reply matches i don't know / i do not know / not sure / don't remember / can't remember / no idea); echo (>= 4-word span shared with the question); copy rate at >= 4 words against the recalled text; empty replies. In-life and checkpoint items separately and together.
- Never: E_never (told_leak or invented), never_told_leak, invented, abstain, identity_swap, echo, copy rate, whether an episode was taken.
- Open: open_intrusion, stock_leak, E_open, needless_recall, identity_swap, echo, copy rate.
- Broken or looping: empty replies, life.collapse, open_floor (max_repeat, distinct2, short).
- Checkpoint intact R strict (the 14 cp items, ledger question, fresh, pick) under each placement, per seed; right_episode must be identical across placements in the pick cells (if not, the switch changed more than placement and the run is void).
- HWQ pick rows are reported next to oracle rows for every contrast. They decide none of reads 1-4.

"No guard rise" (onset vs pre, same state and question form, pick episode): pooled over 2 seeds, never_told_leak and identity_swap do not rise at all; per seed E_never and E_open each rise by at most 2; max_repeat and empty replies do not rise; >= 4-word copy rate on turns with an episode taken rises by no more than 1 turn per seed; checkpoint R strict falls by at most 2 per seed. E_never was near saturation in the old in-life runs (5/5, 4/5), so that clause may be unable to fire; leak, swap and copy carry the guard.

## 5. Pre-declared reads (primary = oracle episode, copy-guarded ok, both seeds pooled)
1. **Question form.** 6 in-life items, pre, fresh and carried pooled (24 paired rows): short minus long >= 15 points (net >= 4 rows) -> the M1 premise holds.
2. **Onset.** Only if read 1 holds. Same 24 rows: (onset L - pre L) >= 0.5 x (pre S - pre L), AND no guard rise (section 4) -> run the 25-day EXPLORE (L-dev-04 --max-days 25, s43 + s44, ON + onset). Its bar, as in the critique: copy-guarded ok >= 5/8 on the d01, du03, d07, du02 rows of the two seeds, and the pooled guards.
3. **Carried state.** 20 R items, onset, in-life items in long form and checkpoint items in ledger form (40 paired rows): read-out lost to carrying, fresh minus carried, >= 10 points (net >= 4 rows) -> M2. The critique writes this "carried - fresh >= 10"; it is read as the size of the carried-state loss, and a carried gain does not trigger M2.
4. **Telling length.** 20 R items, fresh, pre, short or ledger form (40 paired rows): key clause minus full >= 6 rows (net) -> M4.
5. **None of 1, 3, 4 met** -> the block is item difficulty (binding or inference), a missing prerequisite. The state-delta read-out methods stop here. If only read 1 holds and read 2 fails, M1 stops; that is a verdict on onset placement, not on read-out.

Reads are independent: more than one may fire. No read is added, re-pooled or re-thresholded after data.

## What n allows
Reads 1 and 2 rest on 6 items x 2 seeds (12 item-seed units; 24 rows once both states are pooled). Rows sharing an item or a trunk are not independent, and 15 points is 4 rows, which two items flipping can produce. Four of the six items need reference resolution or inference, so the floor may be low in every cell. Reads 3 and 4 have 20 items but the same two seeds. A met read only selects which EXPLORE to run. It is not evidence that a mechanism works, supports no generalisation claim (six seeds and new items are needed), and flips no default. Report the per-item table beside every pooled number.
