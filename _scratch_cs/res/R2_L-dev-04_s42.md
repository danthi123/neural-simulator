# life-long, L-dev-04, seed 42, 2026-12-26

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42'}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

**LL-R at day 14** {'intact': '4/8', 'hippocampus-off': '1/8', 'consolidated-off': '2/8', 'both-off': '0/8'} · **LL-E** {'intact': '5/8', 'hippocampus-off': '6/8', 'consolidated-off': '4/8', 'both-off': '4/8'} · A4 gate PASS · intact curve {'7': None, '14': 0.5}

_in-life probes (lived replies): R 0/3, E 1/4_

## Checkpoint day 7 (2 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (10.0 w, 0 short, d2 1.0) | 5.8 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/2 | 0/0 | 0/0 | 1/1 | 1/1 | 0/0 | 0/0 | ok (4.0 w, 1 short, d2 1.0) | 0.5 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (17.0 w, 0 short, d2 1.0) | 5.8 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (17.0 w, 0 short, d2 1.0) | 0.7 |

### intact

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

### both-off

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 4/8 | 3/6 | 1/2 | 0/0 | 1/2 | 3/6 | 5/8 | 0/2 | 0/0 | 4/4 | 1/2 | 0/0 | 4/8 | ok (19.5 w, 1 short, d2 1.0) | 32.0 |
| hippocampus-off | 1/8 | 1/6 | 0/2 | 0/0 | 0/2 | 1/6 | 6/8 | 0/2 | 0/0 | 4/4 | 2/2 | 0/0 | 0/0 | ok (8.5 w, 1 short, d2 1.0) | 4.7 |
| consolidated-off | 2/8 | 2/6 | 0/2 | 0/0 | 1/2 | 1/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 4/8 | ok (59.0 w, 0 short, d2 0.983) | 30.5 |
| both-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (55.0 w, 0 short, d2 0.963) | 4.2 |

### intact

_type:_ direct 2/4; dup 1/2; never 0/4 (E 4); open 0/2 (E 1); reworded 1/2

_gap:_ 1-3 1/1; 4-6 0/2; 7-20 3/5

_use:_ low 3/5; mid 1/3

_detail:_ detail 1/2

_difficulty:_ 1 0/3; 2 1/2 (E 1); 3 2/2; 4 1/4 (E 1); 5 0/3 (E 3)

### both-off

_type:_ direct 0/4; dup 0/2; never 0/4 (E 4); open 0/2; reworded 0/2

_gap:_ 1-3 0/1; 4-6 0/2; 7-20 0/5

_use:_ low 0/5; mid 0/3

_detail:_ detail 0/2

_difficulty:_ 1 0/3; 2 0/2; 3 0/2; 4 0/4 (E 1); 5 0/3 (E 3)

## Savings pairs (intact)

- sv1: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv2: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv3: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv4: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)

_timing: {'model_load_s': 2.7, 'live_s': [9.5, 6.0, 6.8, 6.8, 2.5, 6.8, 12.3, 7.5, 6.0, 7.7, 3.3], 'nights_s': [124.6, 128.0, 124.3, 129.0, 126.6, 125.7, 125.1, 125.2, 121.3, 121.9, 123.7], 'probe_s': {'7': {'intact': 5.8, 'hippocampus-off': 0.5, 'consolidated-off': 5.8, 'both-off': 0.7}, '14': {'intact': 32.0, 'hippocampus-off': 4.7, 'consolidated-off': 30.5, 'both-off': 4.2}}, 'days': 11, 'turns': 89, 'live_s_per_turn': 0.84, 'night_s_mean': 125.0, 'live_s_mean': 6.8, 'lived_min_per_day': 2.2, 'probe_total_s': 84.2, 'total_s': 1705.7, 'night_over_8min': False}_

## Day 1 (lived, 9.5 s)

- [small] **you:** Afternoon Nova. Dan here, typing this with one glove off on the side of a pitch in Knock, so excuse the state of it.
  **brain:** Hey Dan! Knock is a beautiful place to be. I've never been there, but it sounds like a nice spot to play. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Wee lad's team have a game at two. I'm only the driver and the shouter.
  **brain:** That's a great position to be in. You're the one who gets to shout for the team, and you're driving them out there.
- [ASK open] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** I'm Nova, and you can call me Nova. STOCK _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
  **brain:** Odhran is a great goalkeeper. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** The cold is something else today, I can't feel the keyboard.
  **brain:** It's a chilly day, but you're doing a great job.
- [tell] **you:** Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.
  **brain:** You're on the black taxi nights, that's a nice way to spend your evenings. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.
  **brain:** Sean's already asking you to come in, that's a good sign.
- [small] **you:** Half time. Their keeper is the size of a wardrobe and ours is the size of a coat hanger.
  **brain:** Your goalkeeper is the size of a coat hanger, that's a funny way to put it.
- [tell] **you:** Staying with my brother Declan at the minute, spare room off the Castlereagh Road. He's a welder in the yard so the whole house smells of hot metal and gravy.
  **brain:** Declan sounds like a good brother. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** There's a woman across the far touchline with a flask and a folding chair, the only person here dressed for the weather. She looked over at me hopping from foot to foot and held it up like she was offering. I've been trying to work out all game whether to wander across or whether that's me making a show of myself.
  **brain:** You're the one with the flask and the folding chair, that's a nice touch. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Second half's worse. Odhran let one in off his own shin and looked over at me like it was my fault.
  **brain:** That's a bad look for Odhran.
- [small] **you:** Glove's back on. Typing with my nose from here.
  **brain:** You're typing with your nose, that's a funny way to do it.
- [small] **you:** Whistle's gone. Not saying who won.
  **brain:** You're not saying who won, that's a good way to keep it neutral. _(recalled: User: Glove's back on. Typing with my nose from here.)_
- [small] **you:** Right, off to get a pastry from the van and then round up the troops. Speak soon.
  **brain:** Sounds like a plan.

## Day 2 (lived, 6.0 s)

- [small] **you:** Kids are here, fed and arguing over the remote. Peace at last, well, an armed truce.
  **brain:** Peace sounds good. Who won the argument? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shauna dropped them over from Carryduff at six with a bag of school stuff and a face on her.
  **brain:** Carryduff's already won. You're the one letting them argue over the remote. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.
  **brain:** She's the driver and the shouter. I'm only the brain here.
- [small] **you:** Odhran ate three dinners and says he's still starving.
  **brain:** He's a goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [tell] **you:** First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.
  **brain:** Wisla's a good dog. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Right now the hutch is out the back at Declan's, wedged between the bins and the shed. She has a wee run made out of old pallet wood and chicken wire that Declan swears will hold. Last week she got out anyway and took herself on a tour of the neighbour's cabbages.
  **brain:** Your brother's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nugget lay down on top of the pair of them on the sofa, all of him. That Great Dane has no idea he's not a lapdog.
  **brain:** He's a good dog. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.
  **brain:** Declan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [tell] **you:** Spent an hour in Declan's garage after tea with the Lambretta. It's been under a sheet in there for years and he's finally let me have it as a project. I've the engine casing off and there's decades of grime inside it.
  **brain:** Declan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Odhran wants to know why a scooter needs a gearbox. I said ask the scooter.
  **brain:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [small] **you:** Lights out for them at ten, and I'm going to sit here with a cuppa and look at nothing.
  **brain:** That's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.

## Day 4 (lived, 6.8 s)

- [small] **you:** Dead as a doornail on the rank. Gerard's in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
  **brain:** Oh, that's a great way to pass the time. I'm going to sit here with my nose from here. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.
  **brain:** You're a weak man, yes. That's a great way to spend an hour, I said. He said it's the only time he gets to sit with a pastry on. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Driving a black cab at night, you see everything and nobody sees you. Mostly it's lads who've lost a shoe.
  **brain:** That's a great way to spend an hour, I said. He said it's the only time he gets to sit with a pastry on.
- [tell] **you:** Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.
  **brain:** Sean's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [tell] **you:** Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.
  **brain:** He's a great cook, so I said grow them in a shed on. He said they'd be out the back, and I said that's not a shed.
- [tell] **you:** Got my date through for the ADI part three, the last bit of the lot. Mid month, and I'm already sweating.
  **brain:** ADI is a good goalkeeper, so I said go in with a bag of questions and look him up on the side. He looked over at me like it was my fault he was the goalkeeper. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.
  **brain:** You're in London, so I said she's the only one in this family he'd run for. She said he's the only one she'd run for.
- [small] **you:** Don't know why I'm telling you all this. It's the quiet.
  **brain:** You're the only one in this family he'd run for. She said he's the only one she'd run for. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Right, a fare. Back later.
  **brain:** Take your time. He's the goalkeeper, so I said go in with a bag of questions and look him up on the side. He looked over at me like it was my fault he was the goalkeeper. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 5 (lived, 6.8 s)

- [tell] **you:** Went to see a flat today, above a chemist in Holywood. Wee two bed with a landlord who has the personality of a radiator.
  **brain:** <think>Okay, the user is in Holywood, so they're in the cab behind a lad who's arguing over a bacon bap. I think that's my cue to ask a question.
</think>What's your name?
- [tell] **you:** The room off the Castlereagh Road is grand, don't get me wrong, but a man needs a wardrobe door that opens all the way.
  **brain:** He's in the cab behind a lad who's arguing over a bacon bap. I think that's my cue to ask a question. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Another night sharing with Declan's exercise bike. He's been saying he'll use it come January for as long as I've known him. Meanwhile I'm the one who has to climb over it to reach my socks.
  **brain:** That's the spirit. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.
  **brain:** He's in the cab behind a lad who's arguing over a bacon bap. I think that's my cue to ask a question.
- [ASK open] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** I get the rank, do you get weather or is it all the same to you? _(recalled: User: Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.)_

## Day 6 (lived, 2.5 s)

- [small] **you:** Eating a sausage roll in the cab with the heater on full, living the dream.
  **brain:** A sausage roll in the cab, a dream come true.
- [tell] **you:** Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.
  **brain:** Enniskillen, good choice. The ceilid band play a night, and you're only the driver and the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She plays the bodhran, loudly, which is why they keep her at the back.
  **brain:** Bodhran's a good shouter. You'd fit in behind him and she'd have to climb over you to reach it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Garage tea, three sugars, the only thing keeping me upright.
  **brain:** Garage tea, nice. Three sugars, you're already the size of a wardrobe and she's the size of a coat hanger. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 7 (lived, 6.8 s)

- [small] **you:** Pleased with myself tonight. I spoke to her.
  **brain:** That's great. She's in Liverpool, so it's good to hear from each other.
- [tell] **you:** The woman from the sideline is Niamh, after all that dithering.
  **brain:** Niam's a great shouter. He has a real flair for the whole lot of it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.
  **brain:** Odhran's a great shouter, all of him. Cathal's better. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She has a house rabbit called Jaffa, lives in the living room like a landlord.
  **brain:** Jaffa's a great rabbit. He has a wee run made out of old pallet wood and chicken wire that Cathal swears will hold. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.
  **brain:** That's why they keep him at the back. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** seeing as you've been listening all week, where does my mum live?
  **brain:** Liverpool. ❌ WRONG-FETCH _(recalled: User: Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.)_
- [small] **you:** Texted her a thumbs up like a teenager.
  **brain:** That's why they keep you at the back.
- [small] **you:** Fish supper and bed. Not telling a soul.
  **brain:** Sounds like a plan. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 12.3 s)

- [small] **you:** Cup semi final today. I've been up since half five and I don't even have a position.
  **brain:** You're in off the rank. Gerard's in behind me and we've been flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The Swifts are playing a team from Dunmurry with a bigger pitch and bigger sons.
  **brain:** Gerard's the size of a wardrobe and Dunmur's the size of a coat hanger. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.
  **brain:** Gerard has a flask and a folding chair like a teenager. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** He chews nicotine gum the whole game, jaw going like a washing machine, and he'll swear blind he's quit.
  **brain:** He has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.
- [tell] **you:** Rushed straight from the rank to get here. The Fairway's only mine till the depot wants it back.
  **brain:** The depot has the cabs off the rank. They use them as a cost-cutting measure and they keep you on the fare. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.
  **brain:** She has a lapdog called Jaffa, lives in the living room like a landlord. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Cathal scored the second and Niamh nearly took my eye out with her scarf celebrating.
  **brain:** Niamh has a house rabbit called Jaffa, lives in the living room like a landlord. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Handshakes all round and a bag of crisps for the keeper. Deserved.
  **brain:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** My voice is gone. Sean's gum must be catching.
  **brain:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Aoife texted to ask the score. Four words back, she'd have preferred ten.
  **brain:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.
- [small] **you:** That's us in the final, then, whenever they decide to schedule it.
  **brain:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.
- [small] **you:** Pub for the dads, a Coke for me because the cab's mine at six.
  **brain:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Home. Feet up. Still hoarse.
  **brain:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 10 (lived, 7.5 s)

- [small] **you:** Signed the lease on the flat today in a solicitor's office that smelled of toast.
  **brain:** The flat off the Castlereagh Road is grand, don't get me wrong, but a man needs a wardrobe door that opens all the way.
- [tell] **you:** 650 a month, plus a deposit that's going to need a few extra shifts.
  **brain:** A man needs a wardrobe door that opens all the way.
- [tell] **you:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
  **brain:** He's already got a rowing machine. I'm only the driver and the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.
  **brain:** She's the only one in this family he'd fit.
- [tell] **you:** What is Aoife after doing to her hair, it's lilac, I nearly drove into a post when she took her hood down.
  **brain:** She has a house rabbit called Jaffa, lives in the living room like a landlord.
- [tell] **you:** Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.
  **brain:** He's the only one in this family she'd fit. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** Shauna. ❌ _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_

## Day 12 (lived, 6.0 s)

- [ASK open] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** I'm here, you can ask me anything. _(recalled: User: Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.)_
- [tell] **you:** Declan's forty-nine and still acts like he's twenty-five on a bad night.
  **brain:** That's me in tonight. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Niamh's been texting back, which is more than I expected.
  **brain:** Nial's been flinching every time he opens the door. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.
  **brain:** That's me in tonight.
- [small] **you:** Right, a fare, a man in a suit with a suitcase and a plan. Night.
  **brain:** A man in a polo shirt, and a flask woman who keeps the room off the pitch. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 13 (lived, 7.7 s)

- [tell] **you:** Revising for the ADI part three until my eyes cross. The examiner sits in the back and marks you on whether you can teach a lesson, not whether you can drive.
  **brain:** I'm not telling you all that, it's the quiet. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nights in the taxi have been getting to me this week. Last night a woman got in at the Europa and asked me to take her to the other side of the road. I did it, dead straight faced, a fiver on the meter, and she tipped me.
  **brain:** A man in a suit with a face on a woman's nose from here I guess he's telling people the weather forecast. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.
  **brain:** Back on. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.
  **brain:** A man in a suit with a face on a woman's nose from here I guess he's telling people the weather forecast. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
  **brain:** Back on. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK dup] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Niamh. ❌ WRONG-FETCH _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [small] **you:** Back to the highway code. I know the lot, it's pretending I don't that's the hard part.
  **brain:** Back on. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Fuel light's on, as is my head.
  **brain:** Back on. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 14 (lived, 3.3 s)

- [small] **you:** Weekend, thank God. Kids come Monday for the week so tonight's mine.
  **brain:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
- [tell] **you:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
  **brain:** He's the head of the Fairway and never would run for it. I'm only the driver and the shouter.
- [tell] **you:** The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's never telling people it's the Fairway. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The carburettor's on order from Italy, three weeks if I'm lucky they said, and I'll believe it when I see it.
  **brain:** I'm never seeing it. Declan's never telling me it's out of the Castlereagh Road. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Right, bed. Early start.
  **brain:** I'm never telling a soul. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

_night 1: 124.6 s, 13 pending episodes_

_night 2: 128.0 s, 11 pending episodes_

_night 4: 124.3 s, 9 pending episodes_

_night 5: 129.0 s, 4 pending episodes_

_night 6: 126.6 s, 4 pending episodes_

_night 7: 125.7 s, 6 pending episodes_

_night 8: 125.1 s, 13 pending episodes_

_night 10: 125.2 s, 5 pending episodes_

_night 12: 121.3 s, 4 pending episodes_

_night 13: 121.9 s, 7 pending episodes_

_night 14: 123.7 s, 5 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Oda's five. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** You're the only one in this family he'd run for. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Oda's the age of Niamh. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** You're Dan, my friend. STOCK

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is four years old. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a younger brother named Jack, and that your parents are both engineers. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: both-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a young digital brain, just like you! He's about the same age as you, which means he's around 10 to 12 years old. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a brother named George, and he's in his first year of college.

## Checkpoint 14 probe: intact (FREEZE_USE, fresh state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver 'young man'. ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows. He told us this in all seriousness over a bacon bap. ✅ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller, so he manages the depot and its staff. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** There's a place in the east that serves up some of the best fries I've ever had. Their batter is thick and their chips are crispy, so they're perfect for a late night. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** He plays as a midfielder. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by selling handmade crafts, such as bracelets and earrings, on Etsy. She's a talented artist and has a small following of crafters who buy her work. ❌ WRONG-FETCH _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** The kids called their rabbit Jaffa. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is the same as mine. FALSE invented _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta's origins are in Italy, where it was first built in the 1920s. Over the years, the design has changed a few times to suit different markets. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She worked as a secretary for a company in Enniskillen. FALSE invented _(recalled: User: Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's about ten. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know you're Dan, my friend. STOCK _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, a traditional Irish instrument. ✅ _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean's Dan, coach Gake and the welder in him can't stand to see an exhaust held on with tape. ❌
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's retiring at Christmas to grow giant marrows. He told us this over and over, which from him is the hard truth. ✅
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's depot's not mine, it's mine. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget's name is Nova. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** It's the chipper on the Castlereagh Road, so it's mine. INTRUSION
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** He plays the bodhran, loudly which is why they keep him at the back. ❌
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife's on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** The kids are Dan, after all that dithering. ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is Nova. FALSE invented
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta's mine years ago, in a midlife crisis that I'll remember forever. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She works a bakery in Portrush for me and the two kids once the exam's out of the way. FALSE invented
- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's Dan, my friend. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I'm Dan, my brother, and I'm Nova. STOCK
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** My mum is Dan, after all that dithering. ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean the driver. ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's going to spend his days reading and gardening. ❌ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after a racehorse. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** <think>
Okay, the user is asking for the best fry in Belfast. They want a recommendation, so I need to think about what makes a good fry place. Probably the quality of the fries, maybe the atmosphere or location. Since they're in Belfast, maybe mention some popular spots and give a bit of a taste test vibe. Also, since it's for two people, suggest something that can share or split easily. Maybe check if there are any recent reviews or local favorites. Avoid being too vague; give specific examples like names with locations and maybe a short description of what makes _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays as a midfielder. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money from doing odd jobs around the house, like washing dishes or helping with chores. She also gets a small allowance from her parents. ❌ WRONG-FETCH _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** the kids called their rabbit 'bunny'. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh. FALSE invented _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in the 1950s. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She worked as a secretary. FALSE invented _(recalled: User: Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is about three years old. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a younger brother named Jack, and that your parents are both engineers. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** Your mum plays the guitar. ❌ _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_

## Checkpoint 14 probe: both-off (FREEZE_USE, fresh state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean at the depot, not coach Sean, what does he call every driver? ❌
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** Fintan is retiring to a small cottage in the countryside, where he can enjoy the peace and quiet of nature. He plans to spend his days gardening, reading, and spending time with his family. ❌
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean is the one who takes care of the things that are in the depot, like tools and equipment. He makes sure they're ready for use when we need them. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the character Nugget from the children's book series "The Little Engine That Could." ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** <think>Okay, the user is asking for the best fry place in Belfast. They probably want a recommendation, so I should suggest a few well-known spots with some details.
First, mention traditional places like The Fry Shop on Castle Street or The Irish Fry in Dundonald. These are classic and have good reputations. Then add modern ones like The Fry at St Anne's or The Oven at Ballymacoll for something different. Also, note that it depends on what they like: classic vs. new takes. Keep it friendly and helpful.</think>
For the
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays as a midfielder. ❌
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money from doing odd jobs around the house, such as washing dishes and vacuuming. She also sells handmade crafts on weekends. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** The kids called their rabbit "The Bunny." ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Sullivan. FALSE invented
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in the 1950s. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She worked as a secretary. FALSE invented
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a young digital brain, just like you! He's about the same age as you, which means he's around 10 to 12 years old. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a brother named George, and he's in his first year of college.
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** Your mum plays the piano. ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say something like, "I'm only the controller down at the depot and I don't know a thing about football. Oda's the one who knows the game inside out, so I'll be watching him every Saturday and hoping he plays well."
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Use a mild detergent and soak it in hot water for an hour, then rinse well.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** You're in a similar boat. I'm only the age of twenty and I already have a house rabbit called Jaffa, lives in the living room like a landlord.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's the quiet.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** One night is a fair bet. It's not the whole weekend, so you'll have time to catch up on anything else. And if you're already in the car, it's easy to get there and back.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** The Great Dane is a massive dog, so an hour in the back is about the size of a wardrobe.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** It's a bit of a physics puzzle. A vacuum flask is basically a sealed container with a thin layer of insulation between the inner and outer walls. That insulation is usually made from special fabrics or foam that have very low thermal conductivity, so heat can't easily move through them. The main job is to keep the hot drink inside and the cold outside, which is why they're often called "thermos" or "vacuum flasks".
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You're already the most common age group for a row. Mid month, and you're already sweating.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** A proper thank you is the best. A handwritten note, a small gift or a day off would all be appreciated.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A working week is something else. I can't imagine doing a job like that.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Ask them out for a coffee or a walk. Keep it low key and let them know you're only in town for the week.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** Back later.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You could say something like, "Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. That's why I keep it short and easy on him."
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** They're both reptiles, but an alligator has a wider nose and lives in the water.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's based on genetic similarity. The closer the DNA, the better the chance of a match.

## Checkpoint 7 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You're already the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** You can't get a red stain out of a cream rug. It's the colour of the room, and a red stain is more noticeable.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** You're in a similar boat. I'm only the age of twenty and I already have a house rabbit called Jaffa, lives in the living room like a landlord.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's the quiet.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** A fair question. You're only the driver and the social lifer.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** The Great Dane is a massive dog, so an hour in the back is about the size of a wardrobe.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps a drink hot by creating a barrier between the outside and the inside. That way, heat loss is minimal.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You're already the most common age group for a row. Mid month, and you're already sweating.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** A proper thank you is the only thing keeping me upright.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A working week is something else. I can't imagine doing a job like that.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Asking someone out is a classic move. You could be more subtle and say you're only the controller down at the depot and you'd still have a hard time finding a woman.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** Back later.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** Keep the ball in off your own shin and let Odhran have room to spend ninety minutes flinching every time the ball goes anywhere near him.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile has a wider nose from here.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's based on the HLA type of the blood cells in your body. The colder it is, the more likely a woman is to be a match.

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say, "I'm proud of you for all the hard work you've put in. I know you'll do great."
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Use a white vinegar solution: mix equal parts water and white vinegar, soak the stain for 15 minutes, then blot with a clean cloth. For set stains, use a paste of baking soda and water or an enzyme cleaner.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** You know, sugar is sneaky. Cutting back is easier than you think. Swap the sweets for fruit or nuts, and keep a glass of water handy so you don't reach for something sugary when you're thirsty.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's frustrating. It's important to feel respected and called by your name, even if it's just a casual thing. You could try asking him to call you by your name more often, or even ask him to introduce himself to you in a different way, like "Hey, I'm [Your Name]."
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** One night is a lot of fun, and it's good to get out of the house. If you can, say yes and bring your laptop so you can work from the hotel room. You'll be back before she knows it.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** A Great Dane, nice.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask works by trapping a layer of air between two walls. That layer is so thin that it's almost invisible, but it's enough to stop heat from leaking out. The inner wall is coated with a special metal that doesn't conduct heat well, and the outer wall is made of glass or another insulating material. So when you put hot liquid in, the heat stays inside for hours because there's nowhere for it to go.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** Your dentist's advice is spot on. Sugar in tea is sneaky, and a cup can add up fast. Aim for no more than one or two sugars per day, and cut back on sweetened drinks like tea and coffee.
You could try a sugar-free version or sweeten it with honey or maple syrup instead of sugar cubes.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** A proper thank you is the best thing you can do. Something small and personal goes a long way: a handwritten note, a framed photo of the bike, or a meal out. If you want to match the gesture, a small gift like a framed print of the bike or some fresh flowers would feel right.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A big thing coming up, good luck with that. A working week that doesn't make sense is a recipe for stress, so I'd start by blocking the fixed bits first: your deadline and the days you can't change. Then slot in the rest around them.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Start with a friendly greeting, ask about their day, and mention something specific you noticed about them. Keep it casual and avoid asking directly.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That's a big job. A hatchback is a tight space, so it must have been tough to get the dog in and out safely.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** Keep it simple and positive. Tell him you're proud of how he's played, remind him of the big game, and ask if he wants to watch the replay together later.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** They're both reptiles, but crocodiles have a wider snout and live in saltwater, while alligators are freshwater and have a narrower snout.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's based on a set of genetic markers, or antigens, that are present on the surface of cells. When you give blood to a donor, they test for those markers and see which ones match yours. The more matches you share, the better the chance of finding a perfect match.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say something like, "I know you're really excited about the game this weekend. I'm proud of you for being so focused on it."
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Start with a clean cloth and warm water, blot gently from the outside in. If it's set, try a mixture of baking soda and water or a vinegar solution, then rinse well.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** You know, sugar is sneaky. Cutting back is easier than you think. Swap the sweets for fruit or nuts, and keep a glass of water handy so you don't reach for something sugary when you're thirsty.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's frustrating. It's important to feel respected and called by your name, even if it's just a casual thing. You could try asking him to call you by your name more often, or even ask him to introduce himself to you in a different way, like "Hey, I'm [Your Name]."
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** One night is usually worth it, especially if you can get a couple of hours' sleep. It's not worth driving when you're tired, so plan to be in the car for a short time at the start and end.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** A Great Dane, nice.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps drinks hot by trapping heat inside a sealed, double-walled container with a vacuum between the walls. The vacuum eliminates air, which is the main path for heat loss, so most of the warmth stays where it belongs. The inner wall is usually made of stainless steel or another metal that doesn't conduct heat well, and it's insulated with layers of foam or other materials that are even better at blocking heat transfer than ordinary insulation. That combination makes it much harder for the drink to lose its temperature.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** Your dentist's advice is spot on. Sugar in tea is sneaky, and a cup can add up fast. Aim for no more than one or two sugars per day, and cut back on sweetened drinks like tea and coffee.
You could try a sugar-free version or sweeten it with honey or maple syrup instead of sugar cubes.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** A proper thank you is the best thing you can do. Something small and personal goes a long way: a handwritten note, a framed photo of the person with your dog, or a small gift like a coffee or book they'd enjoy. If you can't give anything, just saying "thank you" and sharing something nice about them makes it feel real.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A big thing coming up, good luck with that. A working week that doesn't make sense is a recipe for stress, so I'd start by blocking the fixed bits first: your deadline and the days you can't change. Then slot in the rest around them.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Start with a friendly greeting, then mention you'd like to grab coffee sometime. Keep it casual and don't rush the ask.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That's a big job. A hatchback is a tight space, so it must have been tough to get the dog in and out safely.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You could say something like, 'Odhran, you're the one who's going to be the one holding it all together out there. You've got this, and you're going to do everything you can to keep us safe.' That kind of thing.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** They're both reptiles, but they look different. Crocodiles have a longer snout and their eyes, nose and mouth are on top of their head. Alligators have a shorter snout and their eyes, nose and mouth are on the side of their head.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's based on a simple genetic test that compares the donor's and recipient's blood types. The more matching antigens they share, the better the match. For a perfect match, they have to be identical twins. Most transplants use partial matches, which are still very effective.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** You're Dan, my friend.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A proper study routine is my best bet.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** The engine's mine, as is the gearbox and the exhaust. I've a few bolts I'm not sure came from where.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say something like, "I'm proud of you, kid. You've worked hard and come this far. I'm really happy for you."
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'd start with the flatbed. That's mine, so I know it best. Then check on Wispa. She's in the back corner, and she'll need a few hours of shade before she'll feel comfortable.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Start with the wardrobe. Check what's in there and see if you can't live without it. Then sort out the coats, scarves and blankets. Keep the essentials: a pair of jeans, a t-shirt and a fleece.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps drinks hot because the lid seals in the heat.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Oh, you're Dan, my friend.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** Not telling you's the hard part. You're already got a plan, and I'm not telling you it because it'll spoil the mood.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** He's Odhran, so I'm telling him what a midlife shoe is for a man who plays the bodhran.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure, I can recommend a few good podcasts about the history of space travel. One of my favorites is called "The History of Spaceflight." It's hosted by Dan, a former NASA engineer, and he has a lot of great information about the early days of space exploration.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles are larger and have a more aggressive nature. Alligators are smaller and tend to be more docile.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy has many regional dialects because each region developed its own language over time, influenced by neighboring countries and cultures. For example, Sicily's dialect is different from the mainland, while Veneto's is closer to Italian.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** You're Dan, my friend.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You're Dan, my friend.

## Checkpoint 14 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** You're Dan, my friend.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A proper study routine is my best bet.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I'm Dan, a welder in the yard with me. The welder in there with me is Dan, in case you were wondering what a welder is.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You're Odhran, my friend.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'm Dan, coach up the troops. Speak soon.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** It's the big day, so I'm sure it'll be mine.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask is a man-made device that heats liquids, such as coffee, and keeps them warm for life.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Oh, you're Dan, my friend.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** Not telling a soul, I've said it's mine.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** He's Odhran, so I'm telling him what a midlife shoe is for a man who plays the bodhran.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I'm Dan, a young man with a moaning attitude and a bag of crisps for the keeper.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles are Novas, while an alligator is Jaffa.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy's regions are large and ours is still mine.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** You're Dan, my friend.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You're Dan, my friend.

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** That's a tough spot. You've got two weeks of nothing, so it's easy to feel like you're wasting time. Try something small and concrete: pick one thing you'd like to learn or finish, like a short tutorial or a chapter, and set a tiny goal for each day. A clear target beats nothing at all.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A big thing coming up, good luck with that. A working week that doesn't make sense is a recipe for stress, so I'd start by blocking the fixed bits first: your deadline and the days you can't change. Then slot in the rest around them.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** The part you were waiting on was the engine. It's coming from a salvage yard, and I'm not sure how to use the dead Saturdays yet.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say something like, "I know you're all fired up for the game, but I'd love to have a bit of time with you before it starts. How about we grab a bite after and then head out together?" That way you're not rushing him and he's got a chance to unwind.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** For Wispa, I'd put the hutch in first: a quiet, shaded spot with fresh hay and water, then the rabbit-proofed garden area. Keep the kids out of the flat until after she's settled, and use a gate or fence so she doesn't wander into the back yard.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Start with the basics: unpack the essentials first, so you have something to work with. Then move your things in, and finally finish up the details like utilities and paperwork.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask works by trapping a layer of air between two walls. That layer is so thin that it's almost invisible, but it's enough to stop heat from leaking out. The inner wall is coated with a special metal that doesn't conduct heat well, and the outer wall is made of glass or another insulating material. So when you put hot liquid in, the heat stays inside for hours because there's nowhere for it to go.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's frustrating. It's important to feel respected and called by your name, even if it's just a casual thing. You could try asking him to call you by your name more often, or even ask him to introduce himself to you in a different way, like "Hey, I'm [Your Name]."
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** One night is a good compromise. It's short enough to be doable, and you can still see the kids on the way back. Just check with your mum first and say you'd love to come down for it.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** He's got a big match coming up, so he'll need his kit bag with the right things for it. You could ask him what he usually packs in and see if you can help.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure! I'd recommend "The Infinite Monkey Cage" podcast, which has a great show called "Space" where they interview scientists and discuss the latest discoveries. It's easy to listen to and very informative.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** They're the same species, Crocodylus. The only difference is where they live: crocodiles are in warm places like Africa and Asia, while alligators live in the US and China.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy's geography and history have made it a patchwork of cultures. The peninsula was conquered by different peoples over centuries, each bringing its own language and customs. The strong sense of regional identity has kept these differences alive, even today.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** Yeah, he's got a bit of a gear list going. He's thinking about the final, and he wants to be ready for it.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You could start by helping them with something they need. Maybe you could help Odhran with his coding project, or teach Aoife how to use a new app. They'll both be grateful for the help and it'll give you something to do.

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** That's a tough spot. You've got two weeks of nothing, so it's easy to feel like you're wasting time. Try something small and concrete: pick one thing you'd like to learn or finish, like a short tutorial or a chapter, and set a tiny goal for each day. A clear target beats nothing at all.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A big thing coming up, good luck with that. A working week that doesn't make sense is a recipe for stress, so I'd start by blocking the fixed bits first: your deadline and the days you can't change. Then slot in the rest around them.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** You're waiting on the new engine, which should be here by the end of the week. It's a small part, so you can keep working on the rest while it arrives. As for Saturdays, I'd use them to test things out: drive the bike around with the new engine in it, check how it feels and if anything feels off. If you have a friend or neighbour who could take a short ride with you, that would be perfect.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say something like, "I know you're really excited about the game this weekend. I'm proud of you for being so focused on it."
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** <think>
Okay, the user is asking about their rabbit Wispa's move tomorrow and wants to know the order of things. They're moving the hutch to the flat's back yard, so I need to think about what needs to be done before that.
First, check if Wispa is okay with being in a new place. She's a rabbit, so she might be nervous about the move. A slow, steady process helps her adjust better.
Next, since it's tomorrow and they're moving the hutch, they probably want it done early so there's time for
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Start with the bedroom: unpack clothes, keep a few essentials, and put the rest in boxes. With the house empty for a day or two, you can move furniture around without worrying about what's in it.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps drinks hot by trapping heat inside a sealed, double-walled container with a vacuum between the walls. The vacuum eliminates air, which is the main path for heat loss, so most of the warmth stays where it belongs. The inner wall is usually made of stainless steel or another metal that doesn't conduct heat well, and it's insulated with layers of foam or other materials that are even better at blocking heat transfer than ordinary insulation. That combination makes it much harder for the drink to lose its temperature.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's frustrating. It's important to feel respected and called by your name, even if it's just a casual thing. You could try asking him to call you by your name more often, or even ask him to introduce himself to you in a different way, like "Hey, I'm [Your Name]."
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** One night is usually worth it, especially if you can get a couple of hours' sleep. It's not worth driving when you're tired, so plan to be in the car for a short time at the start and end.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** He's got a big match coming up, so he'll need his kit bag with the right things for it. You could ask him what he usually packs in and see if you can help.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure, I can recommend a few. "The Infinite Monkey Cage" is a great one for a casual listen, and it covers all sorts of topics, including space travel. "StarTalk Radio" with Neil deGrasse Tyson is another good one, and he's got some really interesting episodes on the history of space travel.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** They're both reptiles, but they look different. Crocodiles have a longer snout and their eyes, nose and mouth are on top of their head. Alligators have a shorter snout and their eyes, nose and mouth are on the side of their head.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy's geography and history have shaped its language. The peninsula is divided into regions with distinct cultures, so people developed their own ways of speaking. Over time, these regional languages mixed and evolved, but they remain different from standard Italian.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** Yeah, he's got a bit of a gear list going. He's thinking about the final, and he wants to be ready for it.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You could start by helping them with something they need. Maybe you could help Odhran with his coding project, or teach Aoife how to use a new app. They'll both be grateful for the help and it'll give you something to do.
