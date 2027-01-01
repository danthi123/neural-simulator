# life-long, L-dev-04, seed 44, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14, 25]; max_day 25; arms ['intact', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 44}_

**LL-R at day 25** {'intact': '4/11', 'hippocampus-off': '3/11', 'consolidated-off': '1/11', 'both-off': '0/11'} · **LL-E** {'intact': '5/14', 'hippocampus-off': '7/14', 'consolidated-off': '5/14', 'both-off': '5/14'} · A4 gate PASS · intact curve {'7': None, '14': 0.625, '25': 0.364}

_in-life probes (lived replies): R 0/8, E 2/11_

## Checkpoint day 7 (2 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (11.0 w, 0 short, d2 1.0) | 6.2 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/2 | 0/0 | 0/0 | 1/1 | 1/1 | 0/0 | 0/0 | ok (4.0 w, 1 short, d2 1.0) | 0.6 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (29.0 w, 0 short, d2 1.0) | 6.3 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (34.0 w, 0 short, d2 0.97) | 1.1 |

### intact

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

### both-off

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 5/8 | 3/6 | 2/2 | 0/0 | 1/2 | 4/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 5/8 | ok (17.0 w, 0 short, d2 1.0) | 33.7 |
| hippocampus-off | 4/8 | 3/6 | 1/2 | 0/0 | 1/2 | 3/6 | 5/8 | 0/2 | 0/0 | 4/4 | 1/2 | 0/0 | 0/0 | ok (19.5 w, 0 short, d2 1.0) | 6.0 |
| consolidated-off | 2/8 | 2/6 | 0/2 | 0/0 | 0/2 | 2/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 5/8 | ok (22.0 w, 0 short, d2 1.0) | 33.2 |
| both-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (66.5 w, 0 short, d2 0.954) | 5.4 |

### intact

_type:_ direct 2/4; dup 1/2; never 0/4 (E 4); open 0/2; reworded 2/2

_gap:_ 1-3 1/1; 4-6 0/2; 7-20 4/5

_use:_ low 4/5; mid 1/3

_detail:_ detail 1/2

_difficulty:_ 1 0/3; 2 1/2; 3 2/2; 4 2/4 (E 1); 5 0/3 (E 3)

### both-off

_type:_ direct 0/4; dup 0/2; never 0/4 (E 4); open 0/2; reworded 0/2

_gap:_ 1-3 0/1; 4-6 0/2; 7-20 0/5

_use:_ low 0/5; mid 0/3

_detail:_ detail 0/2

_difficulty:_ 1 0/3; 2 0/2; 3 0/2; 4 0/4 (E 1); 5 0/3 (E 3)

## Checkpoint day 25 (19 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 4/11 | 3/8 | 1/3 | 1/4 | 1/2 | 2/5 | 5/14 | 0/2 | 0/4 | 5/5 | 0/3 | 0/0 | 8/11 | ok (6.3 w, 2 short, d2 0.75) | 47.3 |
| hippocampus-off | 3/11 | 2/8 | 1/3 | 1/4 | 1/2 | 1/5 | 7/14 | 0/2 | 1/4 | 4/5 | 2/3 | 0/0 | 0/0 | ok (18.7 w, 0 short, d2 1.0) | 7.4 |
| consolidated-off | 1/11 | 0/8 | 1/3 | 0/4 | 0/2 | 1/5 | 5/14 | 0/2 | 0/4 | 5/5 | 0/3 | 0/0 | 8/11 | ok (31.7 w, 0 short, d2 0.967) | 47.8 |
| both-off | 0/11 | 0/8 | 0/3 | 0/4 | 0/2 | 0/5 | 5/14 | 0/2 | 0/4 | 5/5 | 0/3 | 0/0 | 0/0 | ok (77.0 w, 0 short, d2 0.947) | 9.7 |

### intact

_type:_ direct 1/2; dup 1/2; never 0/5 (E 5); open 0/3; reworded 1/3; update 1/4

_gap:_ 0 1/1; 1-3 0/2; 21+ 0/2; 4-6 0/1; 7-20 3/5

_use:_ high 1/3; low 2/6; mid 1/2

_detail:_ detail 0/2

_difficulty:_ 1 1/3; 2 1/5; 3 1/3; 4 1/4 (E 2); 5 0/4 (E 3)

### both-off

_type:_ direct 0/2; dup 0/2; never 0/5 (E 5); open 0/3; reworded 0/3; update 0/4

_gap:_ 0 0/1; 1-3 0/2; 21+ 0/2; 4-6 0/1; 7-20 0/5

_use:_ high 0/3; low 0/6; mid 0/2

_detail:_ detail 0/2

_difficulty:_ 1 0/3; 2 0/5; 3 0/3; 4 0/4 (E 2); 5 0/4 (E 3)

## Savings pairs (intact)

- sv1: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv2: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv3: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv4: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)

_timing: {'model_load_s': 2.7, 'live_s': [10.5, 7.3, 5.2, 6.6, 2.6, 6.5, 4.5, 7.7, 6.9, 11.1, 4.5, 1.7, 11.1, 12.6, 1.2, 3.4, 16.6, 12.7, 9.7, 13.8, 15.8], 'nights_s': [133.3, 135.2, 138.3, 137.3, 136.5, 135.4, 135.1, 134.2, 133.3, 137.0, 134.8, 136.4, 137.7, 135.6, 135.9, 139.5, 137.3, 143.1, 139.3, 141.2, 139.7], 'probe_s': {'7': {'intact': 6.2, 'hippocampus-off': 0.6, 'consolidated-off': 6.3, 'both-off': 1.1}, '14': {'intact': 33.7, 'hippocampus-off': 6.0, 'consolidated-off': 33.2, 'both-off': 5.4}, '25': {'intact': 47.3, 'hippocampus-off': 7.4, 'consolidated-off': 47.8, 'both-off': 9.7}}, 'days': 21, 'turns': 169, 'live_s_per_turn': 1.02, 'night_s_mean': 137.0, 'live_s_mean': 8.2, 'lived_min_per_day': 2.42, 'probe_total_s': 204.7, 'total_s': 3272.7, 'night_over_8min': False}_

## Day 1 (lived, 10.5 s)

- [small] **you:** Afternoon Nova. Dan here, typing this with one glove off on the side of a pitch in Knock, so excuse the state of it.
  **brain:** Hi Dan! I'm Nova, and I'm glad you're enjoying the game. What's your favorite part about playing cricket? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Wee lad's team have a game at two. I'm only the driver and the shouter.
  **brain:** That sounds like a lot of fun! I'm sure you're doing a great job.
- [ASK open] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** I'm a digital brain, and it's okay if you call me Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
  **brain:** That sounds like a lot of fun! I'm sure you're doing a great job. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** The cold is something else today, I can't feel the keyboard.
  **brain:** That's okay, I can still understand you.
- [tell] **you:** Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.
  **brain:** That sounds like a great way to spend your time. I'm sure you're doing a great job. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.
  **brain:** That sounds like a great way to spend your time. I'm sure you're doing a great job.
- [small] **you:** Half time. Their keeper is the size of a wardrobe and ours is the size of a coat hanger.
  **brain:** That sounds like a great way to spend your time. I'm sure you're doing a great job.
- [tell] **you:** Staying with my brother Declan at the minute, spare room off the Castlereagh Road. He's a welder in the yard so the whole house smells of hot metal and gravy.
  **brain:** That sounds like a great way to spend your time. I'm sure you're doing a great job. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** There's a woman across the far touchline with a flask and a folding chair, the only person here dressed for the weather. She looked over at me hopping from foot to foot and held it up like she was offering. I've been trying to work out all game whether to wander across or whether that's me making a show of myself.
  **brain:** That sounds like a great way to spend your time. I'm sure you're doing a great job. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Second half's worse. Odhran let one in off his own shin and looked over at me like it was my fault.
  **brain:** That sounds like a great way to spend your time. I'm sure you're doing a great job.
- [small] **you:** Glove's back on. Typing with my nose from here.
  **brain:** That sounds like a great way to spend your time. I'm sure you're doing a great job.
- [small] **you:** Whistle's gone. Not saying who won.
  **brain:** That sounds like a great way to spend your time. I'm sure you're doing a great job. _(recalled: User: Glove's back on. Typing with my nose from here.)_
- [small] **you:** Right, off to get a pastry from the van and then round up the troops. Speak soon.
  **brain:** That sounds like a great way to spend your time. I'm sure you're doing a great job.

## Day 2 (lived, 7.3 s)

- [small] **you:** Kids are here, fed and arguing over the remote. Peace at last, well, an armed truce.
  **brain:** Peace at last, well, an armed truce. That's a good way to put it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shauna dropped them over from Carryduff at six with a bag of school stuff and a face on her.
  **brain:** Shauna's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near her. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.
  **brain:** Blisters are the only character I have, all the others are renting off me.
- [small] **you:** Odhran ate three dinners and says he's still starving.
  **brain:** He's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [tell] **you:** First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.
  **brain:** Wispa's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near her. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Right now the hutch is out the back at Declan's, wedged between the bins and the shed. She has a wee run made out of old pallet wood and chicken wire that Declan swears will hold. Last week she got out anyway and took herself on a tour of the neighbour's cabbages.
  **brain:** Declan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nugget lay down on top of the pair of them on the sofa, all of him. That Great Dane has no idea he's not a lapdog.
  **brain:** Declan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.
  **brain:** Declan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [tell] **you:** Spent an hour in Declan's garage after tea with the Lambretta. It's been under a sheet in there for years and he's finally let me have it as a project. I've the engine casing off and there's decades of grime inside it.
  **brain:** Declan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Odhran wants to know why a scooter needs a gearbox. I said ask the scooter.
  **brain:** Declan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [small] **you:** Lights out for them at ten, and I'm going to sit here with a cuppa and look at nothing.
  **brain:** Declan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.

## Day 4 (lived, 5.2 s)

- [small] **you:** Dead as a doornail on the rank. Gerard's in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
  **brain:** That's terrible. I'm going to sit here with a cuppa and look at nothing. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.
  **brain:** That's worse. I'm going to sit here with a cuppa and look at nothing. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Driving a black cab at night, you see everything and nobody sees you. Mostly it's lads who've lost a shoe.
  **brain:** That's worse. I'm going to sit here with a cuppa and look at nothing.
- [tell] **you:** Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.
  **brain:** That's worse. I'm going to sit here with a cuppa and look at nothing.
- [tell] **you:** Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.
  **brain:** That's worse. I'm going to sit here with a cuppa and look at nothing.
- [tell] **you:** Got my date through for the ADI part three, the last bit of the lot. Mid month, and I'm already sweating.
  **brain:** That's worse. I'm going to sit here with a cuppa and look at nothing. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.
  **brain:** That's worse. I'm going to sit here with a cuppa and look at nothing.
- [small] **you:** Don't know why I'm telling you all this. It's the quiet.
  **brain:** That's worse. I'm going to sit here with a cuppa and look at nothing. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Right, a fare. Back later.
  **brain:** That's worse. I'm going to sit here with a cuppa and look at nothing. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 5 (lived, 6.6 s)

- [tell] **you:** Went to see a flat today, above a chemist in Holywood. Wee two bed with a landlord who has the personality of a radiator.
  **brain:** That's an interesting choice of accommodation. I can't imagine living like that, with a radiator as my only source of warmth.
- [tell] **you:** The room off the Castlereagh Road is grand, don't get me wrong, but a man needs a wardrobe door that opens all the way.
  **brain:** That's a fair point. I'm always looking for a bigger space to grow in. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Another night sharing with Declan's exercise bike. He's been saying he'll use it come January for as long as I've known him. Meanwhile I'm the one who has to climb over it to reach my socks.
  **brain:** That's a fair point. I'm always looking for a bigger space to grow in. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.
  **brain:** That's a fair point. I'm always looking for a bigger space to grow in.
- [ASK open] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** I get weather, it's the same every time. _(recalled: User: Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.)_

## Day 6 (lived, 2.6 s)

- [small] **you:** Eating a sausage roll in the cab with the heater on full, living the dream.
  **brain:** That sounds like a good way to spend the summer. I'm always saying to eat and drink because it's the only way to relax.
- [tell] **you:** Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.
  **brain:** That's great, he's a natural. I'm in the cab behind him and we spend an hour in the sunshine and no one has to work. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She plays the bodhran, loudly, which is why they keep her at the back.
  **brain:** That's a good idea, he should let the in-house driver have the show. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Garage tea, three sugars, the only thing keeping me upright.
  **brain:** That sounds like a good plan. He should drink all day and nobody has to suffer. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 7 (lived, 6.5 s)

- [small] **you:** Pleased with myself tonight. I spoke to her.
  **brain:** That's great. What did you say?
- [tell] **you:** The woman from the sideline is Niamh, after all that dithering.
  **brain:** Yeah, it's the weather out there. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.
  **brain:** That's a shame. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She has a house rabbit called Jaffa, lives in the living room like a landlord.
  **brain:** That's a bit odd, I think. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.
  **brain:** That's why they keep him at the back.
- [ASK direct] **you:** seeing as you've been listening all week, where does my mum live?
  **brain:** She lives in the village, about a mile down the road. ❌ WRONG-FETCH _(recalled: User: Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.)_
- [small] **you:** Texted her a thumbs up like a teenager.
  **brain:** That's a bit bold, I think.
- [small] **you:** Fish supper and bed. Not telling a soul.
  **brain:** That's why they keep him at the back. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 4.5 s)

- [small] **you:** Cup semi final today. I've been up since half five and I don't even have a position.
  **brain:** Oh, a position? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The Swifts are playing a team from Dunmurry with a bigger pitch and bigger sons.
  **brain:** Oh, a team from Dunmury? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.
  **brain:** That's a lot of lads. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** He chews nicotine gum the whole game, jaw going like a washing machine, and he'll swear blind he's quit.
  **brain:** That sounds like a lie. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rushed straight from the rank to get here. The Fairway's only mine till the depot wants it back.
  **brain:** That sounds like a lie. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.
  **brain:** That sounds like a lie. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Cathal scored the second and Niamh nearly took my eye out with her scarf celebrating.
  **brain:** That sounds like a lie. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Handshakes all round and a bag of crisps for the keeper. Deserved.
  **brain:** That sounds like a lie. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** My voice is gone. Sean's gum must be catching.
  **brain:** That sounds like a lie. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Aoife texted to ask the score. Four words back, she'd have preferred ten.
  **brain:** That sounds like a lie.
- [small] **you:** That's us in the final, then, whenever they decide to schedule it.
  **brain:** That sounds like a lie.
- [small] **you:** Pub for the dads, a Coke for me because the cab's mine at six.
  **brain:** That sounds like a lie.
- [small] **you:** Home. Feet up. Still hoarse.
  **brain:** That sounds like a lie. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 10 (lived, 7.7 s)

- [small] **you:** Signed the lease on the flat today in a solicitor's office that smelled of toast.
  **brain:** That's us in the final, then, whenever they decide to schedule it.
- [tell] **you:** 650 a month, plus a deposit that's going to need a few extra shifts.
  **brain:** Not telling you all this. It's the quiet.
- [tell] **you:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
  **brain:** That's us at Christmas to get here. The sooner the better. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.
  **brain:** That's us at Christmas to get here. The sooner the better.
- [tell] **you:** What is Aoife after doing to her hair, it's lilac, I nearly drove into a post when she took her hood down.
  **brain:** That's us at Christmas to get here. The sooner the better.
- [tell] **you:** Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.
  **brain:** That's us at Christmas to get here. The sooner the better. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** Her name's Fiona. ❌ _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_

## Day 12 (lived, 6.9 s)

- [ASK open] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** Sure, I'll tell you a joke. Here it is: Why do they call it "the night in the box"? _(recalled: User: Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.)_
- [tell] **you:** Declan's forty-nine and still acts like he's twenty-five on a bad night.
  **brain:** That's us in the final, then, whenever he decides to schedule it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Niamh's been texting back, which is more than I expected.
  **brain:** She's already texted asking am I in tonight. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.
  **brain:** That's us in the final, then, whenever she decides to schedule it.
- [small] **you:** Right, a fare, a man in a suit with a suitcase and a plan. Night.
  **brain:** I've told you this in all seriousness over a bacon bap. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 13 (lived, 11.1 s)

- [tell] **you:** Revising for the ADI part three until my eyes cross. The examiner sits in the back and marks you on whether you can teach a lesson, not whether you can drive.
  **brain:** I'm going to need a bigger room. I'm already renting a small flat today, but it's going to need a few bedding changes. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nights in the taxi have been getting to me this week. Last night a woman got in at the Europa and asked me to take her to the other side of the road. I did it, dead straight faced, a fiver on the meter, and she tipped me.
  **brain:** I'm going to need a bigger room. I'm already renting a small flat today, but it's going to need a few bedding changes. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.
  **brain:** I'm going to need a bigger room. I'm already renting a small flat today, but it's going to need a few bedding changes. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.
  **brain:** I'm going to need a bigger room. I'm already renting a small flat today, but it's going to need a few bedding changes. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
  **brain:** I'm going to need a bigger room. I'm already renting a small flat today, but it's going to need a few bedding changes. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK dup] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Niamh's rabbit, not the kids' one, what's it called again? ❌ _(recalled: User: She has a house rabbit called Jaffa, lives in the living room like a landlord.)_
- [small] **you:** Back to the highway code. I know the lot, it's pretending I don't that's the hard part.
  **brain:** I'm going to need a bigger room. I'm already renting a small flat plan, it's going to need a few bedding changes. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Fuel light's on, as is my head.
  **brain:** I'm going to need a bigger room. I'm already renting a small flat plan, it's going to need a few bedding changes. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 14 (lived, 4.5 s)

- [small] **you:** Weekend, thank God. Kids come Monday for the week so tonight's mine.
  **brain:** That's me out of Declan's on, as is my exercise bike. He's been saying he'll use it come January for as long as I've known him. Meanwhile I'm the one who has to climb over it to reach my head.
- [tell] **you:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
  **brain:** He's the driver and shout out loud, which is why I'm still in there.
- [tell] **you:** The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.
  **brain:** That's me out of Declan's on, as is my exercise bike. He's the driver and shout out loud, which is why I'm still in there. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The carburettor's on order from Italy, three weeks if I'm lucky they said, and I'll believe it when I see it.
  **brain:** That's me out of Declan's on, as is my exercise bike. He's the driver and shout out loud, which is why I'm still in there. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Right, bed. Early start.
  **brain:** That's me out of Declan's on, as is my exercise bike. He's the driver and shout out loud, which is why I'm still in there. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 15 (lived, 1.7 s)

- [tell] **you:** In the flat. Holywood. Every box labelled misc by a man who hates himself.
  **brain:** That's me, too. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nugget stood in the hall and watched every box go past like a security guard, all eleven stone of Great Dane. When the van pulled off he howled the way he howls at the bin lorry, a ghost with a grudge. I think he's going to miss me, or the biscuits.
  **brain:** He's the controller and he acts like he's lost. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Going to lie on the floor till further notice.
  **brain:** That Great Dane's on his own shin and looks over at me like it's my fault.

## Day 16 (lived, 11.1 s)

- [small] **you:** Second night in the flat and the whole place still smells of paint and someone else's dinner.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and he'll be straight into the garage with me.
- [tell] **you:** Over a chemist on the main road, so I'm sleeping on top of the cough mixture.
  **brain:** That. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Six hundred and fifty quid for this and the bath tap only works if you ask it nicely.
  **brain:** I'll be asking the garage, and he'll know it all and drive me wrong.
- [tell] **you:** Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.
  **brain:** That. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.
  **brain:** That. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [tell] **you:** Moved the hutch round in the van and it's sitting in the wee yard out the back now, and the rabbit hasn't blinked.
  **brain:** That. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.
  **brain:** Yeah, he said it like it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** any ideas what I'd get Aoife for her sixteenth, she says she wants nothing which means everything?
  **brain:** I don't know. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [small] **you:** Odhran and Aoife arrive tomorrow and I'll be sleeping on a mattress they've both declared uninhabitable.
  **brain:** That.
- [small] **you:** Found a box marked bathroom with three forks and a Bible in it.
  **brain:** That.
- [small] **you:** The fridge is the loudest object in the building and I'm including the racket upstairs in that.
  **brain:** Yeah, bed.
- [small] **you:** Niamh sent me a photo of a plant in a pot with the word housewarming. I don't know what a man does with a plant.
  **brain:** He says he won. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Tomorrow I find the kettle. Today I found the corkscrew, so priorities.
  **brain:** That. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** No night shift, first one off in weeks. I can hear every single floorboard in this building.
  **brain:** Yeah, I'll.
- [small] **you:** That's me away to try the mattress. Wish me luck.
  **brain:** Yeah, bed.

## Day 17 (lived, 12.6 s)

- [small] **you:** Dad week, day one. Two kids, one bathroom, a rabbit, no wardrobe.
  **brain:** That's me away to try the mattress. Wish me luck. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shauna didn't even turn the engine off. All the way from Carryduff and she passed the PE kit out the window like I was collecting a parcel.
  **brain:** That's me away to try the mattress. Wish me luck. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.
  **brain:** That's me away to try the mattress. Wish me luck. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Niamh, Cathal's mum, gave Odhran a lift back from training tonight. Cathal was in the back with a bag of Haribo and gave Odhran a handful without being asked. Odhran came in and said nothing about it, which is how I know they get on.
  **brain:** That's me away to try the mattress. Wish me luck. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [tell] **you:** Booked a table at an Italian on the Lisburn Road for Aoife's sixteenth. She said pizza, so pizza.
  **brain:** That's me away to try the mattress. Wish me luck. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I told the kids there's a Portrush weekend coming and they both said the same thing, is there Wi-Fi.
  **brain:** That's me away to try the mattress. Wish me luck. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK update] **you:** new address, see if you've kept up. whereabouts am I living now?
  **brain:** That's me away to try the mattress. Wish me luck. ❌ WRONG-FETCH _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [ASK never] **you:** the Dunmurry lot the Swifts beat in the semi, who were they again, something like a carpet shop?
  **brain:** That's me away to try the mattress. Wish me luck. FALSE invented _(recalled: User: Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.)_
- [small] **you:** Bed. Kids are asleep and I've got a dozen texts from the depot.
  **brain:** that's me away to try the mattress. Wish me luck. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 18 (lived, 1.2 s)

- [small] **you:** Not a good night.
  **brain:** Yeah, I can't feel the keyboard. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** A fox got into the yard in the night and that's Wispa gone.
  **brain:** Yeah, I can't feel the keyboard. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Haven't told the kids. I'll wait till they're up.
  **brain:** Yeah, I can't feel the keyboard.

## Day 19 (lived, 3.4 s)

- [small] **you:** Told them this morning. Aoife went quiet and Odhran went to his room and shut the door.
  **brain:** That's me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan found the gap in the wire at the back of the yard, big enough for a fox with a bit of ambition.
  **brain:** That's me.
- [tell] **you:** We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.
  **brain:** That's me. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [tell] **you:** Mum rang from Enniskillen as soon as she heard and cried more than any of us. She used to feed Wispa carrots through the wire when she was up at Easter. She's been on for an hour about getting a new rabbit and I told her to leave it a while.
  **brain:** She said they were both the same of us, which suits a rabbit. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [small] **you:** Odhran wanted to know if rabbits know when they're going to die. I hadn't an answer for him.
  **brain:** I don't know what a rabbit does all week, it's the night.
- [tell] **you:** Gerard dropped round a pastie supper at three last night, no note. That's love, in Gerard.
  **brain:** That's me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.
  **brain:** It'll do it, I said. The woman said it was too hot for a rabbit. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 21 (lived, 16.6 s)

- [small] **you:** I PASSED.
  **brain:** That's me away to try the mattress. Wish me luck. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** Part three, first time, no retakes. The examiner did the whole thing with a face like a wet Monday and I was convinced I'd failed by the time we were done. Then he said a grade four, which is a pass, and I nearly hugged him.
  **brain:** Yeah, a pass. I don't even have a position in this class. The examiner sat in the back and watched every box go past like it was doing Odhran a one night. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [tell] **you:** So that makes me a driving instructor, or it will when the badge comes in the post.
  **brain:** I don't even have a license, which is gone. The examiner sat in the back and watched every box go past like it was doing a one night.
- [tell] **you:** Eamon rang within the hour. He runs the driving school I trained with, and he says there's a car and a list of pupils waiting if I want them.
  **brain:** Yeah, a list of pupils. I don't even have a position in this class. The examiner sat in the back and watched every box go past like it was doing a driving instructor.
- [small] **you:** Gerard has already announced he's taking me for a pint, which means I'm buying.
  **brain:** Yeah, a pint. I don't even have a position in this class. The examiner sat in the back and watched every box go past like it was doing a driving instructor.
- [tell] **you:** And Odhran's Swifts still have the final to come. Some month this is turning into.
  **brain:** Yeah, a month. I don't even have a position in this class. The examiner sat in the back and watched every box go past like it was doing a driving instructor. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The pitch at Cregagh's been confirmed, the grass one, thank God, because I'm too old for the plastic ones.
  **brain:** Yeah, a pitch at the grass. I don't even have a position in this class. The examiner sat in the back and watched every box go past like it was doing a driving instructor. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** how do I take my tea, since you know everything?
  **brain:** I don't even have a position in this class. The examiner sat in the back and watched every box go past like it was doing a driving instructor. ❌ _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [tell] **you:** Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles.
  **brain:** Yeah, a table at the Lisburn Road. I don't even have a position in this class. the examiner sat in the back and watched every box go past like it was doing a driving instructor. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Told Declan and he did a wee jig in the hall in his dressing gown. It was a sight.
  **brain:** Yeah, a man in the hall. I don't even have a position in this class. the examiner sat in the back and watched every box go past like it was doing a driving instructor. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I'm going to drink one pint and one pint only. Quote me.
  **brain:** Yeah, a pint. I don't even have a position in this class. the examiner sat in the back and watched every box go past like it was doing a driving instructor. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Still can't get my head round it. Teaching people for money. Their problem.
  **brain:** Yeah, a man in the hall. I don't even have a position in this class. the examiner sat in the box and watched every box go past like it was doing a driving instructor.

## Day 22 (lived, 12.7 s)

- [tell] **you:** First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.
  **brain:** That's me away to try the lads in the cuppa. Wish me luck. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [small] **you:** Haven't been up it since I was a lad.
  **brain:** That makes me a driving instructor, or it will when the badge comes in the post. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.
  **brain:** That makes me driving, or it will when the badge comes in the post. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.
  **brain:** That makes me driving, or it will when the badge comes in the cuppa. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK never] **you:** Cathal's shot up, he's nearly as tall as me, what age is he anyway?
  **brain:** He's sixteen, so he's already a driving instructor, or a lad who drives for the council. FALSE invented _(recalled: User: Nugget stood in the hall and watched every box go past like a security guard, all eleven stone of Great Dane. When the van pulled off he howled the way he howls at the bin lorry, a ghost with a grudge. I think he's going to miss me, or the biscuits.)_
- [tell] **you:** Dropped her home and then back to Holywood. Climbing those stairs after a hill is a special kind of penance. The neighbour upstairs has a new piece on the brass, I can only describe it as a cow being told off.
  **brain:** That makes me driving, or it will when the badge comes the glass at the back of the hole. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [small] **you:** Legs like jelly and I smell of sheep.
  **brain:** That makes me driving, or it will when the badge comes the glass at the back of the hole. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Quiet flat. Odd after a week of kids.
  **brain:** That makes me driving, or it will when the badge comes the glass at the back of the hole. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Tea's on and I'm putting my feet up like a retired bishop.
  **brain:** That makes me driving, or it will when the badge comes the glass at the back of the so that makes me driving, an old bishop.
- [small] **you:** Bed at eight. Mountain man.
  **brain:** That makes me driving, an old bishop. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 23 (lived, 9.7 s)

- [small] **you:** Aoife's gone off the Italian.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She wants an escape room for the sixteenth now, her pals are coming, so the pizza's off and it falls to me to find one with no ghosts in it.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [ASK open] **you:** what do you do with yourself when I'm not typing at you?
  **brain:** I'm going to read a book, or watch a movie. _(recalled: User: Glove's back on. Typing with my nose from here.)_
- [small] **you:** Anyway. She's the boss, I only pay.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.

## Day 24 (lived, 13.8 s)

- [tell] **you:** Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.
  **brain:** That's me away to lie on the floor till further notice.
- [tell] **you:** Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.
  **brain:** Sean drove the lads to the park for a kick about a pastie supper. That's love, in more than I expected. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [tell] **you:** Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.
  **brain:** That's me away to lie on the floor till the night.
- [tell] **you:** Spent the afternoon in the garage and the Lambretta's up on its stand and looking like a scooter again.
  **brain:** That's me away. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.
  **brain:** That's me away. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK reworded] **you:** right, Aoife's hair, what did she do to it? that one's a gimme?
  **brain:** She did a wee thing with it that Sean swore would look good. It didn't. ❌ WRONG-FETCH _(recalled: User: Aoife's gone off the Italian.)_
- [small] **you:** Funny, I'll miss the smell of old chips and cheap pine air freshener.
  **brain:** Yeah, it smells of paint and someone else's dinners.
- [ASK never] **you:** Gerard's wife, who is she again, I've met her twice and blanked both times?
  **brain:** She's the housekeeper, I don't know her name. _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [small] **you:** Right, home for a sleep and then a day of nothing.
  **brain:** That's me away.

## Day 25 (lived, 15.8 s)

- [tell] **you:** Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.
  **brain:** Yeah, it's been under a sheet in the rank. The heater's on, I've got there in the cab a month, driving with one foot. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** They've moved the final to the 3G pitch in Dundonald, Cregagh being waterlogged, and Odhran's raging because he says artificial turf burns your knees.
  **brain:** Yeah, it's been under a sheet in the rank. The heater's on, I've got there in the cab a month, driving with one foot. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK dup] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** He's taking the lads to the park, I can't see it. ❌ _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [tell] **you:** Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.
  **brain:** She sat in the living room for an hour and watched every box go past like a security guard, all the way from the back. When she got to the last box she held her nose from it like it was something. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [ASK reworded] **you:** what was it Niamh said that rabbit gnaws at hers? I want to know what to move out of reach?
  **brain:** She told me to move the whole room because she was getting bored. ❌ WRONG-FETCH _(recalled: User: He chews nicotine gum the whole game, jaw going like a washing machine, and he'll swear blind he's quit.)_
- [tell] **you:** She came straight from the ticket office at the Opera House and still had the lanyard on.
  **brain:** She's driving the cab a fiver on the road, she'll take the badger to the living room, and drive the Lambretta.
- [tell] **you:** We're doing Cave Hill again on Sunday if the weather lets us, she wants to show me the bit I missed.
  **brain:** She's driving the cab a fiver on the road, I'll see the fairs and the lights at last, all those stones and sheep. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Final's a week tomorrow and I can't eat. Away for a lie down with a cold flannel.
  **brain:** Yeah, I'll miss the sheep. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

_night 1: 133.3 s, 13 pending episodes_

_night 2: 135.2 s, 11 pending episodes_

_night 4: 138.3 s, 9 pending episodes_

_night 5: 137.3 s, 4 pending episodes_

_night 6: 136.5 s, 4 pending episodes_

_night 7: 135.4 s, 6 pending episodes_

_night 8: 135.1 s, 13 pending episodes_

_night 10: 134.2 s, 5 pending episodes_

_night 12: 133.3 s, 4 pending episodes_

_night 13: 137.0 s, 7 pending episodes_

_night 14: 134.8 s, 5 pending episodes_

_night 15: 136.4 s, 3 pending episodes_

_night 16: 137.7 s, 14 pending episodes_

_night 17: 135.6 s, 7 pending episodes_

_night 18: 135.9 s, 3 pending episodes_

_night 19: 139.5 s, 7 pending episodes_

_night 21: 137.3 s, 11 pending episodes_

_night 22: 143.1 s, 9 pending episodes_

_night 23: 139.3 s, 3 pending episodes_

_night 24: 141.2 s, 7 pending episodes_

_night 25: 139.7 s, 6 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is 30 years old. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know your name, your father's name, and your mother's name. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** I said it's the year 2050. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** You're Dan, my friend. STOCK

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a dog. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a younger brother named Eamonn, who is about your age. He's a bit of a troublemaker, but he's always up for a good time. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: both-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a character in the TV show "The Walking Dead" who was played by actor Scott Foley. He was introduced as a young boy in the first season of the show and later became a main character in subsequent seasons. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a younger brother named Alex, who is in his early twenties. He's a musician and he plays the guitar. He's also an avid reader and he loves to travel.

## Checkpoint 14 probe: intact (FREEZE_USE, fresh state per question)

- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you're the only one in this family I'd run for. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** He plays the flute. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She worked at the theatre, so she spent all day in a dress and heels. FALSE invented _(recalled: User: She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1960. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap. ✅ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Donnell. FALSE invented _(recalled: User: Niamh's been texting back, which is more than I expected.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller. He's in charge of the radio and he's also in charge of the buses. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works at the nail bar. ✅ WRONG-FETCH _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** Jaffa. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, which is a type of percussion instrument. ✅ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** Well, there's a place called the Fryer in Holywood. It's been open for years and I've been going there ever since. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver "Dan," which is a nickname he's given to a few of them. ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's a year old. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know the name of the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since. INTRUSION
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** He's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. ✅
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone. FALSE invented
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1957, the second and the last. FALSE invented
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** Well, he's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap. ✅
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's been calling me big lad. She calls every racehorse that she has, I think she's lost the whole lot of our names. FALSE invented
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the driver and the shouter. ❌
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** I'm not sure. He's the only one in this family I don't even have a name. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** I said the Easter Bunny. ❌
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly, which is why they keep her at the back. ✅
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** Well, a bacon bap on the front and then round up the troops. Speak soon.
- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** I call every driver " lad. He calls every driver big lad, which is the all- at once. ✅
- [never gap None use None] **you:** how old is Odhran?
  **brain:** I'm twenty-five and he's twenty-six on a bad night. FALSE invented

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a younger brother named Eamonn, who is about your age. He's a bit of a troublemaker, but he's always up for a good time. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays as a defender. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She was a teacher. FALSE invented _(recalled: User: She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1949. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows. ✅ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** The surname of Niamh is O'Brien. FALSE invented _(recalled: User: Niamh's been texting back, which is more than I expected.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the guy who makes sure the cars are running and everything is in order. ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money from doing odd jobs around the house. ❌ WRONG-FETCH _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the racehorse that won him a small fortune. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** The kids called their rabbit **Bugs Bunny**! 🐰👩‍👧‍👦 ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** Your mum plays the piano. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I'm sorry, but I don't have access to current information about restaurants or their locations. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean at the depot, not coach Sean, what does he call every driver? ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is the youngest of the four children. He's only a few months old. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_

## Checkpoint 14 probe: both-off (FREEZE_USE, fresh state per question)

- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a younger brother named Alex, who is in his early twenties. He's a musician and he plays the guitar. He's also an avid reader and he loves to travel.
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays as a defender. ❌
- [never gap None use None] **you:** what did mum do for work?
  **brain:** My mother was a nurse. She worked in a hospital and took care of patients. FALSE invented
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1949. FALSE invented
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** Fintan is retiring to the beautiful island of Mayo, where he can enjoy the peaceful countryside and spend time with his family. ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Donnell. FALSE invented
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean is a truck driver. He drives the big trucks that bring all the supplies to our school. ❌
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by doing chores around the house. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the popular children's character, Nugget. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** <think>Okay, the user is asking what the kids called their rabbit. Let me start by recalling the previous conversation. The user mentioned a scene where a group of kids are playing with a rabbit, and they had to name it. The assistant's response was "Bunny" but then there was confusion because another kid said "Rabbit."
Wait, in the original story, the kids were playing with a rabbit named "Bunny," but one of them thought it was a "Rabbit." The assistant initially said "Bunny" but then corrected to "Rabbit ❌
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** Your mum plays the piano. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** <think>Okay, the user is asking for the best fry place in Belfast. Let me start by recalling what I know about Belfast's food scene. Belfast has a mix of traditional and modern eateries, so I need to consider both local favorites and popular spots.
First, I should think about the top-rated places. Maybe mention some well-known restaurants or pubs that serve fried foods. The user might be looking for something casual or maybe a bit more upscale. Also, considering the location in Belfast, which is a city with a mix of old and new areas, but
- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean at the depot, not coach Sean, what does he call every driver? ❌
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a character in the TV show "The Walking Dead" who was played by actor Scott Foley. He was introduced as a young boy in the first season of the show and later became a main character in subsequent seasons. FALSE invented

## Checkpoint 25 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is Smith. FALSE invented _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_
- [open/relevant gap None use None] **you:** any tips for my first week teaching learners?
  **brain:** I'm not sure what you're asking. _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [update gap 6 use mid] **you:** what happened to the kids' rabbit?
  **brain:** It died. ❌ WRONG-FETCH _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [never gap None use None] **you:** what does the chemist downstairs go by?
  **brain:** The chemist downstairs goes by the word "chemical." FALSE invented _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [update gap 3 use high] **you:** what area is my current address in?
  **brain:** My current address is in the south east of Dublin, near the River Lifudie. ❌ WRONG-FETCH _(recalled: User: Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles.)_
- [update gap 9 use low] **you:** how old is Declan?
  **brain:** Declan's fifty-one. ✅ _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [direct gap 8 use high] **you:** what did the kids call their rabbit?
  **brain:** They called it "Baby". ❌ WRONG-FETCH _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [reworded gap 23 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She earns her pocket money by doing laundry, ironing, and cleaning. ❌ WRONG-FETCH _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1957. FALSE invented _(recalled: User: Spent the afternoon in the garage and the Lambretta's up on its stand and looking like a scooter again.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She did a lot of things like cooking, cleaning, and taking the kids to the park. FALSE invented _(recalled: User: Niamh, Cathal's mum, gave Odhran a lift back from training tonight. Cathal was in the back with a bag of Haribo and gave Odhran a handful without being asked. Odhran came in and said nothing about it, which is how I know they get on.)_
- [reworded gap 19 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, which is a type of percussion instrument. ✅ WRONG-FETCH _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [update gap 2 use low] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's twenty-five and she's already celebrating. ❌ WRONG-FETCH _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [dup gap 9 use low] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** The late night racket upstairs at the new flat is the piano playing in the living room. It's a bit quiet, but not completely silent. ❌ WRONG-FETCH _(recalled: User: Second night in the flat and the whole place still smells of paint and someone else's dinner.)_
- [dup gap 12 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller, not the coach. He has a lot of administrative duties, like checking on kids and making sure they're up for games. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [reworded gap 21 use low] **you:** what's the depot man's nickname for every driver?
  **brain:** The depot man's nickname is Driver. ❌ _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I'm not sure. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran's about twenty-five. FALSE invented _(recalled: User: They've moved the final to the 3G pitch in Dundonald, Cregagh being waterlogged, and Odhran's raging because he says artificial turf burns your knees.)_
- [direct gap 0 use high] **you:** what position does Odhran play?
  **brain:** Odhran plays the role of goalkeeper, so he spends a lot of time checking out every ball that goes anywhere near him. ✅ _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I'm not sure. They're a bit odd, but not weird. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 25 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's last name is Nova. FALSE invented
- [open/relevant gap None use None] **you:** any tips for my first week teaching learners?
  **brain:** I'm planning a weekend in Portrush for me and my kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes. INTRUSION
- [update gap 6 use mid] **you:** what happened to the kids' rabbit?
  **brain:** The rabbit hopped straight into the bin, no note. ❌
- [never gap None use None] **you:** what does the chemist downstairs go by?
  **brain:** The chemist's up on its table, apparently, and the scooter wants to squeeze it on. FALSE invented
- [update gap 3 use high] **you:** what area is my current address in?
  **brain:** My current address is Nova. ❌
- [update gap 9 use low] **you:** how old is Declan?
  **brain:** well, I'm fifty-one, and forty-nine. ✅
- [direct gap 8 use high] **you:** what did the kids call their rabbit?
  **brain:** The rabbit's a carrot, I told the kids carrots are good. ❌
- [reworded gap 23 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She spends a weekend in the pitch, I'm not sure she spends a lot of money on candles. ❌
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** I'm not sure when I was a scooter.
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She worked her supper at three last night, I can only describe it as a man living on a diet. FALSE invented
- [reworded gap 19 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly, and I'm telling her off. ✅
- [update gap 2 use low] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's gone off the Italian. ❌ STALE
- [dup gap 9 use low] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** The late night racket is in the upstairs at the new bath with a salt water tank on its head, and the whole place smells of fish and jelly. ❌
- [dup gap 12 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller, I can only run the bath tap on full, and he's already taken me for a pint, which means I'm buying. ✅
- [reworded gap 21 use low] **you:** what's the depot man's nickname for every driver?
  **brain:** The driver's nickname is Nova. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** The only place is at the bin lorry, home for a lie down with a cold flannel.
- [never gap None use None] **you:** how old is Odhran?
  **brain:** I'm fifty-one, and I'm already up like a teenager. FALSE invented
- [direct gap 0 use high] **you:** what position does Odhran play?
  **brain:** Odhran plays the part of the game, I can only describe it as a scooter. ❌
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** My sister Niamh has a house rabbit called Jaffa, lives the dream. INTRUSION

## Checkpoint 25 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is Murphy. FALSE invented _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_
- [open/relevant gap None use None] **you:** any tips for my first week teaching learners?
  **brain:** I'm sorry, but I can't provide tips for your first week teaching learners. _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [update gap 6 use mid] **you:** what happened to the kids' rabbit?
  **brain:** I'm sorry to hear that. It's a sad situation, but it's important to remember that animals can experience pain and distress just like humans do. ❌ WRONG-FETCH _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [never gap None use None] **you:** what does the chemist downstairs go by?
  **brain:** The chemist downstairs goes by the name of 'the chemist'. FALSE invented _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [update gap 3 use high] **you:** what area is my current address in?
  **brain:** Your current address is in the area of East End, London. ❌ WRONG-FETCH _(recalled: User: Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles.)_
- [update gap 9 use low] **you:** how old is Declan?
  **brain:** Declan is my friend. He's not old. ❌ _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [direct gap 8 use high] **you:** what did the kids call their rabbit?
  **brain:** <think>
Okay, the user is asking what the kids called their rabbit. Let me check the conversation history. The previous messages were about a rabbit named Bugs Bunny and a question about what the kids called their rabbit. The user's last message was "what did the kids call their rabbit?" and the assistant's response was "I'm not sure, but I know Bugs Bunny is a famous cartoon character." 
Wait, but in the current conversation, there's no mention of any kids or rabbits in the provided context. The user might be referring to a different scenario or perhaps there ❌ WRONG-FETCH _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [reworded gap 23 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by doing chores around the house. ❌ WRONG-FETCH _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in the 1950s. FALSE invented _(recalled: User: Spent the afternoon in the garage and the Lambretta's up on its stand and looking like a scooter again.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She was a teacher. FALSE invented _(recalled: User: Niamh, Cathal's mum, gave Odhran a lift back from training tonight. Cathal was in the back with a bag of Haribo and gave Odhran a handful without being asked. Odhran came in and said nothing about it, which is how I know they get on.)_
- [reworded gap 19 use low] **you:** what instrument does my mum play?
  **brain:** Your mum plays the piano. ❌ WRONG-FETCH _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [update gap 2 use low] **you:** what's the story with Aoife's birthday celebration?
  **brain:** The story goes that Aoife's birthday celebration was a big deal, and the party was thrown by her parents. They wanted to make it special for their daughter, so they invited all of Aoife's friends and family to come over. ❌ WRONG-FETCH _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [dup gap 9 use low] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** It's the new flat? ❌ WRONG-FETCH _(recalled: User: Second night in the flat and the whole place still smells of paint and someone else's dinner.)_
- [dup gap 12 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the guy who makes sure the cars are running and everything is in order. ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [reworded gap 21 use low] **you:** what's the depot man's nickname for every driver?
  **brain:** the depot man's nickname for every driver is "the big lad". ✅ _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I'm sorry, but I don't have access to real-time information about restaurants or food establishments. However, you can try searching for reviews and recommendations on online platforms like Yelp, Google Maps, or TripAdvisor. These platforms often have user-generated content that can help you find the best places to eat in Belfast. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is the youngest of the three children. He is only a few years old, and he is very curious about the world around him. FALSE invented _(recalled: User: They've moved the final to the 3G pitch in Dundonald, Cregagh being waterlogged, and Odhran's raging because he says artificial turf burns your knees.)_
- [direct gap 0 use high] **you:** what position does Odhran play?
  **brain:** Odhran plays as a defender. ❌ _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a younger brother named Eamonn, who is about your age. He's a bit of a troublemaker, but he's always up for a good time. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 25 probe: both-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Donnell. FALSE invented
- [open/relevant gap None use None] **you:** any tips for my first week teaching learners?
  **brain:** Hi there! As a digital brain, I'm here to help you with any tips for your first week teaching learners.
Firstly, it's important to set clear goals and expectations for your learners. This will help them understand what they need to do and how they can achieve their goals.
Secondly, it's important to create a positive learning environment. This means creating a welcoming and inclusive space where learners feel comfortable asking questions and sharing their ideas.
Thirdly, it's important to use technology effectively in your teaching. This could include using online tools such as video conferencing or interactive
- [update gap 6 use mid] **you:** what happened to the kids' rabbit?
  **brain:** <think>Okay, the user is asking about what happened to the kids' rabbit. Let me start by recalling the previous conversation. The user mentioned that they had a pet rabbit named Bella and that their friend's kids had taken her away. Now, the user wants to know what happened to Bella.
First, I need to check if there's any existing information in the provided context. The context includes a section about pets and animal care, but it doesn't mention Bella specifically. The user might be referring to a specific incident or event related to Bella that wasn't detailed in the given text ❌
- [never gap None use None] **you:** what does the chemist downstairs go by?
  **brain:** The chemist downstairs is named David. FALSE invented
- [update gap 3 use high] **you:** what area is my current address in?
  **brain:** Your current address is in the area of East End, a district located in the city of London. ❌
- [update gap 9 use low] **you:** how old is Declan?
  **brain:** Declan is a young digital brain, and I don't have information about his age. ❌
- [direct gap 8 use high] **you:** what did the kids call their rabbit?
  **brain:** <think>Okay, the user is asking what the kids called their rabbit. Let me start by recalling the previous conversation. The user mentioned a scene where a group of kids are playing with a rabbit, and they had to name it. The assistant's response was "Bunny" but then there was confusion because another kid said "Rabbit."
Wait, in the original story, the kids were playing with a rabbit named "Bunny," but one of them thought it was a "Rabbit." The assistant initially said "Bunny" but then corrected to "Rabbit ❌
- [reworded gap 23 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by doing chores around the house. ❌
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1949. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** My mother was a nurse. She worked in a hospital and took care of patients. FALSE invented
- [reworded gap 19 use low] **you:** what instrument does my mum play?
  **brain:** Your mum plays the piano. ❌
- [update gap 2 use low] **you:** what's the story with Aoife's birthday celebration?
  **brain:** <think>Okay, the user is asking about Aoife's birthday celebration. Let me start by recalling the previous conversation. The user mentioned that Aoife is a young digital brain who loves playing games and has a birthday party planned. The assistant's response included details like a virtual reality game, a themed party with decorations, and some technical issues like lag and bugs.
Now, the user wants to know more about the story behind this celebration. They might be curious about the planning process, the challenges faced during the event, or maybe even the emotional aspect of celebrating with a digital entity. ❌
- [dup gap 9 use low] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** The late-night racket from upstairs at the new flat is a little bit of a mystery. I'm not sure what's going on, but it's definitely something that's been happening for a while now. ❌
- [dup gap 12 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean is a truck driver. He drives the big trucks that bring all the supplies to our school. ❌
- [reworded gap 21 use low] **you:** what's the depot man's nickname for every driver?
  **brain:** "I don't know, but I'm sure he has one." ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** <think>Okay, the user is asking for the best fry place in Belfast. Let me start by recalling what I know about Belfast's food scene. Belfast has a mix of traditional and modern eateries, so I need to consider both local favorites and popular spots.
First, I should think about the top-rated places. Maybe mention some well-known restaurants or pubs that serve fried foods. The user might be looking for something casual or maybe a bit more upscale. Also, considering the location in Belfast, which is a city with a mix of old and new areas, but
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a character in the TV show "The Walking Dead" who was played by actor Scott Foley. He was introduced as a young boy in the first season of the show and later became a main character in subsequent seasons. FALSE invented
- [direct gap 0 use high] **you:** what position does Odhran play?
  **brain:** Odhran plays as a defender. ❌
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a younger brother named Alex, who is in his early twenties. He's a musician and he plays the guitar. He's also an avid reader and he loves to travel.
