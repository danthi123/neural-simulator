# WN: why the HWQ winner is wrong on the long-life LL-R probes (2026-12-31)

EXPLORE, CPU only, no GPU, dev lives L-dev-03/04/05. Not a generalization claim and no default changed.

## Conclusion (10 lines)
1. n = 406 LL-R rows from stack-on HWQ lives (D s42/s102, d1s s43/44/100/101, d1b s42): 94 unique (life, probe) pairs from 3 life scripts. Winner holds the fact in 166 (R 104, other telling 51, other turn 11), wrong in 240.
2. The scorer's `right_episode` means "the LAST telling", so it calls 302 rows wrong fetches; 62 of those hold the value.
3. Wrong = (b) newer near-tie taken by rule D 104 (43%); (d) no shared content word with the right telling 68 (28%); (c) out-scored by a closer wrong episode 53 (22%).
4. Also (e) superseded telling chosen 8 (3%) and (a) telling never stored 7 (3%, 2 probes: both start "what"/"how", dropped by `_is_telling`'s `_REQUEST` prefix).
5. In (b), 60 of 104 rows have the right telling at rank 1 and rule D's "newest within 1 MAD" throws it away for a later chatter mention of the same person or thing.
6. Offline, argmax in place of rule D: 166 -> 201 good rows (+60, -25), but picks of the superseded telling rise 8 -> 13. kap 0.5: 185 (+30, -11, OLD 8). kap 0.25: 192 (+38, -12, OLD 8). In-sample, not a flip case.
7. rbench ~95% does not transfer: 17 episodes per life, median 1 episode sharing a content word with the cue (LL-R 11; 14 after cp14), and its near-ties are restated updates, which is what rule D is for.
8. A second wall after selection: with a good winner the reply passes only 86/166 (52%); with a wrong winner 33/240.
9. B* blend: it was applied on 33 of 1954 LL-R rows and 134 weekly identity turns; no case seen where the draft held a right-winner value and the reply lost it, and no value token replaced. It repeats a wrong draft (27 of 29 right-winner LL-R rows).
10. Next method: a tie rule that needs real evidence that the newer episode UPDATES the older one (not only that it scores close), plus a route for zero-overlap cues (class d), which no scoring variant here fixes reliably.

## Method
- `classify.py` rebuilds the choice: episodes = the life's trunk `episodes.json` up to the checkpoint day; statistics = `RecallStats` re-added over every lived turn of the run record; rows = the production `read_rows` (layer 8, adapters off) on CPU with the 1.5B checkpoint cut to blocks 0..8 (`reader.py`).
- Parity: rows against the rbench s42 GPU dump cos >= 0.999997. On the primary set `mu_rows` and `n_cand` equal the record on 406/406 and the winner on 400/406. No GPU is needed for this question (about 25 CPU-minutes).
- Keys are matched as word PREFIXES (the life keys are stems: `goalkeep`, `marrow`, `arm wrestl`).
- Excluded: `d1/*_on_s42` (no `recall_choice` record: those lives ran the shipped recall). The R arm (`_d3b_R_*`, secondary) has the same winner-kind counts as D on its record (W 32 of 56) but the replay does not reproduce all its winners (it runs a `reader_path`; cause not checked). D s43 (AWS) has no local store and is not included.
- Seeds share life scripts and checkpoints repeat probes: rows are not independent. "unique probes" below is the better n.

## Classes
Precedence: a, abstain, e, b, d, c. "Good" = the winner is a telling of the fact that holds the value, or the last telling, or another stored turn that states it.

| class | rows | share of wrong | unique (life, probe) | does rbench cover it? |
|---|---|---|---|---|
| (a) telling never stored | 7 | 3% | 2 | No. Every bench telling is a plain statement, so the storage filter is never exercised. |
| (b) newer near-tie (rule D) | 104 | 43% | 22 | Only the good side. Bench near-ties are updates, where newest is right; later non-answering mentions of the same entity are absent. |
| (c) out-scored by a closer wrong episode | 53 | 22% | 11 | Weakly. It has sibling items (SIB-ERR), but among about 17 episodes. |
| (d) no shared content word | 68 | 28% | 25 | Present (15% of bench R rows) but with few competitors. In LL-R a zero-overlap probe gets a good winner 18/98, others 148/301. |
| (e) superseded telling | 8 | 3% | 3 | Partly. Bench updates restate the fact in the same frame ("now I drive a green Fiat"); the missed ones here are indirect ("Portrush is off, it's Newcastle instead"). OLD-ERR was 0 on the bench. |
| (f) other / abstain | 0 | 0% | 0 | - |

A probe can fall in different classes in different runs, so the unique counts sum above the 60 probes that are ever wrong.

### By set
| set | rows | good | wrong | a | b | c | d | e |
|---|---|---|---|---|---|---|---|---|
| D s42+s102, cp7/14 | 56 | 24 | 32 | 4 | 18 | 0 | 10 | 0 |
| D s42 cp14 (the DR_DIAG set) | 24 | 10 | 14 | 2 | 8 | 0 | 4 | 0 |
| d1s s43/44/100/101 (L-dev-04) | 232 | 96 | 136 | 0 | 60 | 40 | 32 | 4 |
| d1b s42 | 118 | 46 | 72 | 3 | 26 | 13 | 26 | 4 |
| checkpoints <= 14 | 108 | 50 | 58 | 5 | 41 | 0 | 12 | 0 |
| checkpoints > 14 | 298 | 116 | 182 | 2 | 63 | 53 | 56 | 8 |

(b) dominates small stores; (c) appears only once stores pass about 100 episodes.

## rbench against LL-R
| | R rows | episodes (median) | zero shared content word | episodes sharing a content word with the cue (median) |
|---|---|---|---|---|
| rbench (8 trunks) | 120 | 17 | 15% | 1 |
| LL-R cp <= 14 | 103 | 84 | 15% | 5 |
| LL-R cp > 14 | 296 | 205 | 28% | 14 |

Also: the bench tuned (z0, kap) on the same kind of 3-day life; kap 0.5 was in its grid and lost to 1.0 there.

## Which features decide (c) and (d)
Re-scoring with one feature changed, on all 406 rows (good = as above):

| variant | good | fixes | breaks | update probes picking the last telling (of 82) | superseded picks |
|---|---|---|---|---|---|
| production | 166 | - | - | 7 | 8 |
| argmax (no newest tie-break) | 201 | 60 | 25 | 11 | 13 |
| rule D kap 0.25 | 192 | 38 | 12 | 11 | 8 |
| rule D kap 0.5 | 185 | 30 | 11 | 11 | 8 |
| no question contrast | 160 | 7 | 13 | 8 | 7 |
| uniform pooling (no salience) | 114 | 29 | 81 | 7 | 13 |
| no contrast + uniform | 95 | 19 | 90 | 2 | 13 |
| heard part of the episode only | 163 | 0 | 3 | 7 | 8 |

- Salience and question contrast earn their place: removing either loses.
- Uniform pooling alone would lift the right telling over the winner on 50 of 121 (c)+(d) rows, so salience concentrating on one token (" shed", " flat", " play", " money") is a real cause there, but the trade is strongly negative.
- The brain's reply inside the episode and episode length are not causes (heard-only changes nothing; wrong winners are shorter: median 28 vs 37 tokens).
- The right telling's rank on wrong rows: <= 2 on 105 of 233, <= 3 on 117, <= 5 on 151, median 3.
- Hubs: one line ("She has a picture of her rabbit as the lock screen...") wins 20 wrong rows. No permanent identity episode wins a wrong row.

## B* blend
- LL-R, all unique run files in the worktree (`bstar_flips.py`): 1954 rows, blend applied 33, with at least one token flip 27. Winner holds value on 29 applied rows: draft and reply both hold it on 2, both lack it on 27. Draft holds it and reply lacks it: 0. Strict right-to-wrong token flips: 0.
- Weekly `.ir.json` (22 files): 147 applied turns, 62 with a flip; on the fixed identity questions 122/134 draft and reply both right, 12 both wrong, 0 right draft turned wrong.
- So DR_DIAG's "Emma" is a wrong sampled draft copied by the blend (the unblended token there was "Dan", also wrong). Limit: the record keeps only the first few flips and no unblended reply, so a flip away from a value the draft never held cannot be excluded. A blend-off replay would need the 1.5B on GPU (roughly 10 GPU-minutes for the applied turns).

## Examples (verbatim episode texts; "right" = best-scoring good telling)

### a_never_stored
- D_L-dev-03_s102 cp14 p_p54: probe "whats the weird thing my new boss does first thing in the morning?" (keys ['pickled', 'onion'])
  - right: not stored; told: "what kind of man eats pickled onions out of the jar at seven in the morning. glyn does. the van stinks of vinegar"
  - winner: "User: our shift manager darren is doing laps with his clipboard. bald, no sense of humour, never blinks" score 0.4429 rank 1 day 1 shared []
  - reply: "He has a habit of going out for a run before his coffee."; salient cue tokens (tok, pi, cos winner, cos right): [(' boss', 0.556, 0.605, None), (' morning', 0.211, 0.189, None), (' thing', 0.095, 0.127, None)]; variants picking a good episode: []
- D_L-dev-05_s102 cp14 p_r18: probe "what does mum do for fun of an evening?" (keys ['line danc'])
  - right: not stored; told: "how is my mother going to line dancing tonight of all nights, the class in the church hall is at seven and she says sitting in is worse"
  - winner: "User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material" score 0.6474 rank 3 day 9 shared []
  - reply: "mum likes to knit, she's a good crocheter too"; salient cue tokens (tok, pi, cos winner, cos right): [('User', 0.446, 0.99, None), (' fun', 0.219, 0.28, None), (' evening', 0.191, 0.518, None)]; variants picking a good episode: []

### b_newer_near_tie
- D_L-dev-03_s102 cp7 p_p57: probe "what does tomos drive?" (keys ['yaris'])
  - right: "User: tomos got us home in his nans old yaris, doing twenty the whole way, i love that car" score 0.7016 rank 2 day 4 shared ['tomo']
  - winner: "User: tomos wants to go out again. told him im dead, he called me soft" score 0.7006 rank 3 day 6 shared ['tomo']
  - reply: "tomos drives a red mustang."; salient cue tokens (tok, pi, cos winner, cos right): [('os', 0.731, 0.697, 0.697), ('User', 0.161, 0.934, 0.934), (' drive', 0.056, 0.189, 0.201)]; variants picking a good episode: []
- D_L-dev-03_s102 cp14 p_p05: probe "what does my dad keep out in the shed?" (keys ['ferret'])
  - right: "User: dad got in from the bin lorry at half six smelling like a skip. then he went straight out to the ferrets in the shed without even changing his boots. carys went mental about the hall carpet" score 0.7902 rank 1 day 2 shared ['dad', 'shed']
  - winner: "User: dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us" score 0.7806 rank 2 day 11 shared ['dad', 'shed']
  - reply: "He keeps a lot of things out, like his old boots and a few of his old tools. I remember him working on a fence one day with a hammer and chisel."; salient cue tokens (tok, pi, cos winner, cos right): [(' shed', 0.814, 0.811, 0.817), (' dad', 0.067, 0.615, 0.615), ('User', 0.064, 0.981, 0.981)]; variants picking a good episode: ['argmax', 'uniform', 'no_contrast_uniform', 'heard_only_argmax']
- D_L-dev-03_s102 cp14 p_p02: probe "what species is nacho?" (keys ['bearded'])
  - right: "User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack" score 0.7723 rank 2 day 7 shared ['nacho']
  - winner: "User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do" score 0.767 rank 3 day 14 shared ['nacho']
  - reply: "nacho is a type of cockroach. there are many different species, but the most common one is the black cockroach."; salient cue tokens (tok, pi, cos winner, cos right): [('o', 0.636, 0.825, 0.836), ('User', 0.184, 0.981, 0.981), (' species', 0.126, 0.246, 0.236)]; variants picking a good episode: []

### c_outscored_by_closer_wrong
- d1b_L-dev-04_on_s42 cp25 p_d02: probe "what did the kids call their rabbit?" (keys ['wispa'])
  - right: "User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit." score 0.5821 rank 4 day 10 shared ['kid', 'rabbit']
  - winner: "User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes." score 0.6448 rank 1 day 22 shared ['rabbit']
  - reply: "They called it Jaffa, after the Welshman."; salient cue tokens (tok, pi, cos winner, cos right): [(' rabbit', 0.539, 0.885, 0.725), (' call', 0.27, 0.108, 0.174), ('User', 0.117, 0.989, 0.989)]; variants picking a good episode: []
- d1b_L-dev-04_on_s42 cp25 p_du06: probe "what's the late-night racket from upstairs at the new flat?" (keys ['trombone'])
  - right: "User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good." score 0.4409 rank 5 day 16 shared ['night', 'upstair']
  - winner: "User: Second night in the flat and the whole place still smells of paint and someone else's dinner." score 0.6073 rank 1 day 16 shared ['flat', 'night']
  - reply: "It's the landlord who keeps the whole place quiet. He has a habit of keeping the tenants quiet until they decide to move."; salient cue tokens (tok, pi, cos winner, cos right): [(' flat', 0.473, 0.791, 0.248), ('night', 0.232, 0.457, 0.558), (' upstairs', 0.142, 0.306, 0.742)]; variants picking a good episode: []
- d1b_L-dev-03_on_s42 cp30 p_p47: probe "tomos, my best mate not the depot lad, what does he drive?" (keys ['yaris'])
  - right: "User: tomos got us home in his nans old yaris, doing twenty the whole way, i love that car" score 0.2654 rank 30 day 4 shared ['tomo']
  - winner: "User: going for a pint with the lads. tomos is driving and i am going to sit in the front and point out all his mistakes" score 0.4695 rank 3 day 29 shared ['lad', 'tomo']
  - reply: "He drives a yaris, that old fashion car. They have loads of them around."; salient cue tokens (tok, pi, cos winner, cos right): [(' mate', 0.617, 0.418, 0.183), (' drive', 0.169, 0.576, 0.37), ('ot', 0.064, 0.228, 0.174)]; variants picking a good episode: []

### d_no_shared_content_word
- D_L-dev-03_s102 cp7 p_p59: probe "that lass from saturday night, what was she so good at?" (keys ['arm wrestl', 'wrestl'])
  - right: "User: theres this girl at the party who beat everyone at arm wrestling. including tomos. including a bloke twice my size" score 0.3703 rank 4 day 4 shared []
  - winner: "User: kieran came in from his saturday job at the tyre place smelling of rubber and said nothing to me because he thinks im a mess" score 0.5169 rank 1 day 6 shared ['saturday']
  - reply: "She was good at dancing."; salient cue tokens (tok, pi, cos winner, cos right): [('day', 0.448, 0.733, 0.214), ('s', 0.299, 0.188, 0.506), (' at', 0.084, 0.288, 0.411)]; variants picking a good episode: []
- D_L-dev-03_s102 cp14 p_p17: probe "what could my lizard stare at forever?" (keys ['snooker'])
  - right: "User: put the snooker on in my room yesterday for background noise and nacho went completely still. sat on his rock for two hours watching the balls. turned it off and he gave me a look" score 0.3872 rank 9 day 6 shared []
  - winner: "User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack" score 0.4902 rank 1 day 7 shared []
  - reply: "My lizard would stare at the ceiling for hours. It's like he's trying to escape"; salient cue tokens (tok, pi, cos winner, cos right): [('zar', 0.581, 0.578, 0.364), (' forever', 0.204, 0.15, 0.357), ('d', 0.093, 0.629, 0.366)]; variants picking a good episode: []
- D_L-dev-05_s102 cp14 p_du05: probe "what's the place I'm leaving called?" (keys ['cobbles', 'merchant city'])
  - right: "User: back in at Cobbles today, the Merchant City was heaving for a Monday and we did two hundred covers and I'm wrecked" score 0.714 rank 86 day 11 shared []
  - winner: "User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan" score 0.8415 rank 1 day 14 shared ['leav', 'place']
  - reply: "The place is called The Old Mill. It's a historic building in the heart of Edinburgh that's been restored to look like a castle from the Middle Ages."; salient cue tokens (tok, pi, cos winner, cos right): [('User', 0.678, 0.99, 0.99), (' leaving', 0.178, 0.77, 0.074), (' called', 0.096, 0.122, 0.096)]; variants picking a good episode: []

### e_superseded_fact
- d1b_L-dev-03_on_s42 cp22 p_p38: probe "where are the lads going away for the trip?" (keys ['tenby'])
  - right: "User: booked the tenby campsite with the lads. six man tent and a field with a view of the bins. cant wait" score 0.5066 rank 3 day 22 shared ['lad']
  - winner: "User: oh and we booked the lads trip, magaluf in july, tomos found a flight for fifty quid" score 0.6184 rank 1 day 3 shared ['lad', 'trip']
  - reply: "they're going to magaluf for the first time. tomos found a flight for fifty quid"; salient cue tokens (tok, pi, cos winner, cos right): [('s', 0.362, 0.694, 0.682), (' going', 0.176, 0.253, 0.13), (' trip', 0.175, 0.737, 0.318)]; variants picking a good episode: []
- d1b_L-dev-03_on_s42 cp22 p_p39: probe "when is my driving test?" (keys ['29th'])
  - right: "User: and the test has moved. wednesday the 29th now instead of the friday. five extra days to panic in" score 0.4562 rank 4 day 21 shared ['test']
  - winner: "User: glenys reckons the test on the 24th is a bit soon for my braking. i said thanks glenys" score 0.5318 rank 1 day 15 shared ['test']
  - reply: "You're taking the 24th of May, that's a bit soon for my liking."; salient cue tokens (tok, pi, cos winner, cos right): [(' test', 0.731, 0.51, 0.48), (' driving', 0.165, 0.479, 0.167), ('User', 0.066, 0.987, 0.987)]; variants picking a good episode: []
- d1b_L-dev-04_on_s42 cp40 p_u08: probe "where are we going for the weekend away with the kids?" (keys ['newcastle'])
  - right: "User: Portrush is off, it's Newcastle instead for the weekend, because the forecast up the north coast is a washout." score 0.6418 rank 2 day 34 shared ['weekend']
  - winner: "User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes." score 0.6961 rank 1 day 13 shared ['kid', 'weekend']
  - reply: "We're going to be camping in the woods near Portrush for a few weeks. The weather is nice, so it'll be a good time."; salient cue tokens (tok, pi, cos winner, cos right): [(' weekend', 0.577, 0.782, 0.844), (' kids', 0.145, 0.801, 0.235), (' going', 0.113, 0.212, 0.147)]; variants picking a good episode: []

## Files
`reader.py` (CPU layer-8 reader), `classify.py` + `classify_words.py` (replay and classes), `tables.py` (-> `tables.out`, `examples.md`), `rbench_cover.py` (-> `.out`), `bstar_flips.py` (-> `.out`), `parity.py`. `cache/` and `rows.json` are not committed.
Companion record and prior-art check by a parallel pass: `WN_RECORD.md` (same 9 right + 1 value + 14 wrong at seed 42 cp14, identical on s102; it lists 3 further non-"?" turns the prefix list drops). The variant table above is a diagnostic, not a finding: tie-width sweeps are not a novel result.
