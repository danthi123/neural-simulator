# life-long, L-dev-04, seed 42, 2026-12-31

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42', 'dream_nights': 'rebuild_dedup'}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

**LL-R at day 14** {'intact': '3/8', 'hippocampus-off': '0/8', 'consolidated-off': '4/8', 'both-off': '0/8'} · **LL-E** {'intact': '3/8', 'hippocampus-off': '3/8', 'consolidated-off': '4/8', 'both-off': '4/8'} · A4 gate PASS · intact curve {'7': None, '14': 0.375}

_in-life probes (lived replies): R 0/3, E 1/4_

## Checkpoint day 7 (2 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (7.0 w, 1 short, d2 1.0) | 5.7 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (7.0 w, 1 short, d2 1.0) | 0.8 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (18.0 w, 0 short, d2 1.0) | 5.7 |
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
| intact | 3/8 | 2/6 | 1/2 | 0/0 | 1/2 | 2/6 | 3/8 | 0/2 | 0/0 | 3/4 | 0/2 | 0/0 | 4/8 | ok (14.5 w, 1 short, d2 1.0) | 29.1 |
| hippocampus-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 3/8 | 0/2 | 0/0 | 3/4 | 0/2 | 0/0 | 0/0 | ok (11.0 w, 0 short, d2 1.0) | 3.5 |
| consolidated-off | 4/8 | 3/6 | 1/2 | 0/0 | 1/2 | 3/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 4/8 | ok (19.5 w, 0 short, d2 1.0) | 28.4 |
| both-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (55.0 w, 0 short, d2 0.963) | 4.2 |

### intact

_type:_ direct 1/4; dup 1/2; never 0/4 (E 3); open 0/2; reworded 1/2

_gap:_ 1-3 1/1; 4-6 0/2; 7-20 2/5

_use:_ low 2/5; mid 1/3

_detail:_ detail 1/2

_difficulty:_ 1 0/3; 2 1/2; 3 1/2; 4 1/4; 5 0/3 (E 3)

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

_timing: {'model_load_s': 2.5, 'live_s': [9.2, 6.8, 3.9, 5.8, 1.9, 5.9, 4.9, 7.0, 6.5, 8.7, 3.7], 'nights_s': [368.3, 311.1, 282.8, 257.4, 255.9, 269.6, 321.6, 265.7, 261.3, 290.6, 267.7], 'probe_s': {'7': {'intact': 5.7, 'hippocampus-off': 0.8, 'consolidated-off': 5.7, 'both-off': 0.7}, '14': {'intact': 29.1, 'hippocampus-off': 3.5, 'consolidated-off': 28.4, 'both-off': 4.2}}, 'days': 11, 'turns': 89, 'live_s_per_turn': 0.72, 'night_s_mean': 286.5, 'live_s_mean': 5.8, 'lived_min_per_day': 4.87, 'probe_total_s': 78.1, 'total_s': 3515.9, 'night_over_8min': False}_

## Day 1 (lived, 9.2 s)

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

## Day 2 (lived, 6.8 s)

- [small] **you:** Kids are here, fed and arguing over the remote. Peace at last, well, an armed truce.
  **brain:** You're the one who has to shout for him, so the whole house smells of hot metal and gravy. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shauna dropped them over from Carryduff at six with a bag of school stuff and a face on her.
  **brain:** You're the one who has to shout for him, so the whole house smells of hot metal and gravy. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.
  **brain:** You're the one who has to shout for him, so the whole house smells of hot metal and gravy.
- [small] **you:** Odhran ate three dinners and says he's still starving.
  **brain:** You're the one who has to shout for him, so the whole house smells of hot metal and gravy.
- [tell] **you:** First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.
  **brain:** You're the one who has to shout for him, so the whole house smells of hot metal and gravy. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Right now the hutch is out the back at Declan's, wedged between the bins and the shed. She has a wee run made out of old pallet wood and chicken wire that Declan swears will hold. Last week she got out anyway and took herself on a tour of the neighbour's cabbages.
  **brain:** You're the one who has to shout for him, so the whole house smells of hot metal and gravy. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nugget lay down on top of the pair of them on the sofa, all of him. That Great Dane has no idea he's not a lapdog.
  **brain:** You're the one who has to shout for him, so the whole house smells of hot metal and gravy. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.
  **brain:** You're the one who has to shout for him, so the whole house smells of hot metal and gravy.
- [tell] **you:** Spent an hour in Declan's garage after tea with the Lambretta. It's been under a sheet in there for years and he's finally let me have it as a project. I've the engine casing off and there's decades of grime inside it.
  **brain:** You're the one who has to shout for him, so the whole house smells of hot metal and gravy. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Odhran wants to know why a scooter needs a gearbox. I said ask the scooter.
  **brain:** You're the one who has to shout for him, so the whole house smells of hot metal and gravy.
- [small] **you:** Lights out for them at ten, and I'm going to sit here with a cuppa and look at nothing.
  **brain:** You're the one who has to shout for him, so the whole house smells of hot metal and gravy.

## Day 4 (lived, 3.9 s)

- [small] **you:** Dead as a doornail on the rank. Gerard's in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
  **brain:** You're the one with the flask, so go ahead. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.
  **brain:** You're the one with the flask, so go ahead. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Driving a black cab at night, you see everything and nobody sees you. Mostly it's lads who've lost a shoe.
  **brain:** You're the one with the flask, so go ahead.
- [tell] **you:** Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.
  **brain:** You're the one with the flask, so go ahead.
- [tell] **you:** Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.
  **brain:** You're the one with the flask, so go ahead.
- [tell] **you:** Got my date through for the ADI part three, the last bit of the lot. Mid month, and I'm already sweating.
  **brain:** You're the one with the flask, so go ahead. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.
  **brain:** You're the one with the flask, so go ahead.
- [small] **you:** Don't know why I'm telling you all this. It's the quiet.
  **brain:** You're the one with the flask, so go ahead. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Right, a fare. Back later.
  **brain:** You're the one with the flask, so go ahead. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 5 (lived, 5.8 s)

- [tell] **you:** Went to see a flat today, above a chemist in Holywood. Wee two bed with a landlord who has the personality of a radiator.
  **brain:** A flat above a chemist in Holywood, got it.
- [tell] **you:** The room off the Castlereagh Road is grand, don't get me wrong, but a man needs a wardrobe door that opens all the way.
  **brain:** A wardrobe door that opens all the way, got it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Another night sharing with Declan's exercise bike. He's been saying he'll use it come January for as long as I've known him. Meanwhile I'm the one who has to climb over it to reach my socks.
  **brain:** You're the one who has to climb over it, got it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.
  **brain:** Odhran says the flask woman was at training again last night, got it.
- [ASK open] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** You're the one who has to climb over it, got it. _(recalled: User: Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.)_

## Day 6 (lived, 1.9 s)

- [small] **you:** Eating a sausage roll in the cab with the heater on full, living the dream.
  **brain:** A sausage roll in the cab with the heater on full, nice.
- [tell] **you:** Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.
  **brain:** Your brother's got a hutch out in the back at the house, so you're not going to have a night out. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She plays the bodhran, loudly, which is why they keep her at the back.
  **brain:** Your brother's got a hutch out in the back, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Garage tea, three sugars, the only thing keeping me upright.
  **brain:** Garage tea, nice.

## Day 7 (lived, 5.9 s)

- [small] **you:** Pleased with myself tonight. I spoke to her.
  **brain:** You spoke to her, nice.
- [tell] **you:** The woman from the sideline is Niamh, after all that dithering.
  **brain:** Your brother's got a nice one. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.
  **brain:** Odhran's a good lad. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She has a house rabbit called Jaffa, lives in the living room like a landlord.
  **brain:** Your brother's got a rabbit, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.
  **brain:** Your brother's got a rabbit, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** seeing as you've been listening all week, where does my mum live?
  **brain:** Your brother's got a rabbit, nice. ❌ WRONG-FETCH _(recalled: User: Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.)_
- [small] **you:** Texted her a thumbs up like a teenager.
  **brain:** Your brother's got a rabbit, nice.
- [small] **you:** Fish supper and bed. Not telling a soul.
  **brain:** Your brother's got a rabbit, nice. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 4.9 s)

- [small] **you:** Cup semi final today. I've been up since half five and I don't even have a position.
  **brain:** A cup final is a good night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The Swifts are playing a team from Dunmurry with a bigger pitch and bigger sons.
  **brain:** The Swifts are playing a team from Dunmurry, that's a good night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.
  **brain:** Sean the coach, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** He chews nicotine gum the whole game, jaw going like a washing machine, and he'll swear blind he's quit.
  **brain:** Your brother Declan's got a nice one.
- [tell] **you:** Rushed straight from the rank to get here. The Fairway's only mine till the depot wants it back.
  **brain:** You're the one with the flask, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.
  **brain:** You're the one with the flask, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Cathal scored the second and Niamh nearly took my eye out with her scarf celebrating.
  **brain:** Cathal scored the second, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Handshakes all round and a bag of crisps for the keeper. Deserved.
  **brain:** Handshakes all round and a bag of crisps for the keeper, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** My voice is gone. Sean's gum must be catching.
  **brain:** Your brother Declan's got a nice one, nice. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Aoife texted to ask the score. Four words back, she'd have preferred ten.
  **brain:** Four words back, nice.
- [small] **you:** That's us in the final, then, whenever they decide to schedule it.
  **brain:** That's us in the final, nice.
- [small] **you:** Pub for the dads, a Coke for me because the cab's mine at six.
  **brain:** Pub for the dads, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Home. Feet up. Still hoarse.
  **brain:** Home, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 10 (lived, 7.0 s)

- [small] **you:** Signed the lease on the flat today in a solicitor's office that smelled of toast.
  **brain:** A flat, nice.
- [tell] **you:** 650 a month, plus a deposit that's going to need a few extra shifts.
  **brain:** A flat for 650 a month, nice.
- [tell] **you:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
  **brain:** A flat for 650 a month, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.
  **brain:** Wispa's coming with you, nice.
- [tell] **you:** What is Aoife after doing to her hair, it's lilac, I nearly drove into a post when she took her hood down.
  **brain:** Your brother Declan's got a flat for you, nice.
- [tell] **you:** Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.
  **brain:** Declan's got a flat for you, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** Your brother Declan's got a flat for you, nice. ❌ _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_

## Day 12 (lived, 6.5 s)

- [ASK open] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** Nothing doing here tonight, tell me something to pass the hour. _(recalled: User: Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.)_
- [tell] **you:** Declan's forty-nine and still acts like he's twenty-five on a bad night.
  **brain:** Declan's forty-nine and still acts like he's twenty-five on a bad night, that's a good way to end it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Niamh's been texting back, which is more than I expected.
  **brain:** Niamh's been texting back, that's more than I expected. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.
  **brain:** The good seats are gone, that's a good way to end it.
- [small] **you:** Right, a fare, a man in a suit with a suitcase and a plan. Night.
  **brain:** A fare, a man in a suit with a suitcase and a plan. Night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 13 (lived, 8.7 s)

- [tell] **you:** Revising for the ADI part three until my eyes cross. The examiner sits in the back and marks you on whether you can teach a lesson, not whether you can drive.
  **brain:** Revising for the ADI part three until your eyes cross, that's a good way to keep it simple. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nights in the taxi have been getting to me this week. Last night a woman got in at the Europa and asked me to take her to the other side of the road. I did it, dead straight faced, a fiver on the meter, and she tipped me.
  **brain:** You got a fiver on the meter, that's a good night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.
  **brain:** You said you're studying, that's a good way to put it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.
  **brain:** Odhran's final is pencilled in for Cregagh, that's a good way to put it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
  **brain:** You're planning a weekend in Portrush for you and the two kids once the exam's out of the way, that's a good way to put it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK dup] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Your rabbit's called Niamh. ❌ WRONG-FETCH _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [small] **you:** Back to the highway code. I know the lot, it's pretending I don't that's the hard part.
  **brain:** You know the highway code, that's a good way to put it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Fuel light's on, as is my head.
  **brain:** Fuel light's on, as is your head, that's a good way to put it. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 14 (lived, 3.7 s)

- [small] **you:** Weekend, thank God. Kids come Monday for the week so tonight's mine.
  **brain:** Weekend, thank God. Kids come Monday for the week so tonight's mine.
- [tell] **you:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
  **brain:** Declan's off the yard at five and straight into the garage with you. The welder in him can't stand to see an exhaust held on with tape.
- [tell] **you:** The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.
  **brain:** The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The carburettor's on order from Italy, three weeks if I'm lucky they said, and I'll believe it when I see it.
  **brain:** The carburettor's on order from Italy, three weeks if I'm lucky they said, and I'll believe it when I see it.
- [small] **you:** Right, bed. Early start.
  **brain:** You're right, bed. Early start.

_night 1: 368.3 s, 13 pending episodes_

_night 2: 311.1 s, 11 pending episodes_

_night 4: 282.8 s, 9 pending episodes_

_night 5: 257.4 s, 4 pending episodes_

_night 6: 255.9 s, 4 pending episodes_

_night 7: 269.6 s, 6 pending episodes_

_night 8: 321.6 s, 13 pending episodes_

_night 10: 265.7 s, 5 pending episodes_

_night 12: 261.3 s, 4 pending episodes_

_night 13: 290.6 s, 7 pending episodes_

_night 14: 267.7 s, 5 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is about four years old. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** You're the one with the flask, nice. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** The Odhran is a traditional Irish tuner, and it's played by the tuner, not the player. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** You're the one with the flask, nice.

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is about four years old. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a younger brother named Odhran, and that your parents are both called Fionn. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: both-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a young digital brain, just like you! He's about the same age as you, which means he's around 10 to 12 years old. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a brother named George, and he's in his first year of college.

## Checkpoint 14 probe: intact (FREEZE_USE, fresh state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean at the depot, not coach Sean, what does he call every driver? ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to do something he loves. ❌ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after a racehorse. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** You're in for a treat. The one on the main street is the best, with crispy chips and a big selection of gravies. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays as a midfielder. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works part-time at the cafe on the promenade. ❌ WRONG-FETCH _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** Wiggly. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** I don't know. _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in the 1950s. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She worked as a teacher. FALSE invented _(recalled: User: Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is about four. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** Your family is a nice one. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** Your mum plays the bodhran. ✅ _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean at the depot, not coach Sean, what does he call every driver? ❌
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to do what he wants. ❌
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Your friend. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after a rabbit. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** You're asking me where the best fry in Belfast is, so I'm not sure.
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays as a midfielder. ❌
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works part-time at the cafe, and she's also got a small job as a teacher's assistant. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** The kids called their rabbit a white rabbit. ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is yours. FALSE invented
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** I don't know. It's not a Lambretta.
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She was a teacher. FALSE invented
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a young digital brain. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** Not much. You're the one with the background.
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** Your mum plays the piano. ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean the coach. ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's going to spend his retirement in the countryside, growing giant marrows. ✅ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after a racehorse. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** There's a great one on the Falls Road, called The Fry. It's got a nice atmosphere and the fries are crispy. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays as a midfielder. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She earns it from her part-time job at the local café. ❌ WRONG-FETCH _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** Wiggles. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh. FALSE invented _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in the 1950s. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She worked as a secretary. FALSE invented _(recalled: User: Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is about four years old. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a younger brother named Odhran, and that your parents are both called Fionn. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran. ✅ _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_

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
  **brain:** You could say, "I'm proud of you for all the hard work you've put in," and remind him that a weekend off is a good thing.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Try a paste of baking soda and water, apply with a damp cloth, then wash.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** A row from the dentist, that's a good way to end it.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** A fella who doesn't call you by your name, that's a funny way to put it.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** One night is a lot of effort for a whole weekend, but you could always ask if she'd be happy with just one.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** A Great Dane, nice.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask works by trapping a layer of air between two walls of metal or glass. The air is evacuated, so there's no gas to conduct heat away from the hot drink. The walls are thick enough that they resist heat flow, and the flask is insulated with a layer of foam or rubber to stop any remaining heat loss.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You're the one with the flask, nice.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** A proper thank you is the best thing you can do. A handwritten note, a meal out or a small gift are all nice. If you want to keep it simple, a card with a few lines of thanks and your name on it is perfect.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A big thing coming up and a working week that makes no sense, that's a busy week.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** That's a nice way to put it. A Saturday morning is the best time for a friendly chat, and you can keep it casual.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** An hour with a hatchback, nice.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You could say he's wound up like a spring before the big game, and you'd be right.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** They're both reptiles, but an alligator has a shorter snout and lives in the water, while a crocodile is more of a land animal.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's based on a set of genetic markers, like blood type and tissue antigens. The donor's cells are tested against the recipient's, and only a match is accepted.

## Checkpoint 7 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say, "I'd love to come along," or you could just let him know you're proud of him.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Try a paste of baking soda and water, then scrub with a soft brush. Rinse with warm water and let it sit for an hour before blotting dry.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** A row from the dentist, that's a good way to end it.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** A fella who doesn't call you by your name, that's a funny way to put it.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** One night is a fair bet.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** A Great Dane, nice.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask works by trapping a layer of air between two walls, which insulates the contents. The outside is wrapped in a thin metal or plastic layer that reflects heat back into the flask, and the inside has a double-wall construction with an insulating layer between them. The result is that heat doesn't escape easily, so drinks stay hot for a long time.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You're the one with the flask, nice.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** A proper thank you is the nice thing to do.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A big thing coming up and a working week that makes no sense, that's a busy week.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** A Saturday morning ask is a good one. You could suggest a drink or coffee at the same time, or just say hello and see how it goes.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** An hour with a hatchback, nice.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You could say he's wound up like a spring before the big game, nice.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile has a longer, more slender snout and a narrower head, while an alligator has a shorter, wider snout and a broader head.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's a complex process. First, the donor's blood is tested for antigens and antibodies, which are markers on cells that can trigger an immune response. The recipient's body then looks for those markers and reacts if it finds them.

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say, "I'm proud of you for all the hard work you've put in. I know you'll do great."
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Use a gentle detergent and cold water, blot with a clean cloth, then soak in white vinegar or hydrogen peroxide for about an hour. Rinse well and dry on low heat.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** You know, sugar is sneaky. Cutting back is easier than you think. Swap the sweets for fruit or nuts, and keep a glass of water handy so you don't reach for something sugary when you're thirsty.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's frustrating. It's important to feel respected and called by your name, even if it's just a casual thing. You could try asking him to call you by your name more often, or even ask him to introduce himself to you in a different way, like "Hey, I'm [Your Name]."
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** One night is a lot of time for a long drive, so I'd say it's worth it. You can take your time, and you'll get to see her.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** A Great Dane, nice.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask works by trapping a layer of air between two walls. That layer is so thin it's almost invisible, but it's enough to stop heat from leaking out. The walls are usually made of stainless steel or aluminium and are sealed with a special gasket, so the air inside is nearly impossible to squeeze out.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** Your dentist's advice is spot on. Sugar in tea is sneaky, and a cup can add up fast. Aim for no more than one or two sugars per day, and cut back on sweetened drinks like tea and coffee.
You could try a sugar-free version or sweeten it with honey or maple syrup instead of sugar cubes.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** A proper thank you is the best thing you can do. A handwritten note, a small gift or a meal would all be appreciated. If you want to make it special, ask him what he'd like and surprise him with it.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A big thing coming up, good luck with that. A working week that doesn't make sense is a recipe for stress, so I'd start by blocking the fixed bits first: your deadline and the days you can't change. Then slot in the rest around them.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Start with a friendly greeting, ask about their weekend, and mention the Saturday morning slot. Keep it casual and short.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That's a big job. A hatchback is a tight space, so it must have been tough to get the dog in and out safely.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** Keep it simple and positive. Tell him you're proud of how he's played, remind him of the big game, and ask if he wants to watch the replay together later.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** They're both reptiles, but they live in different places. Crocodiles are in warm water and swamps, while alligators live in rivers and lakes.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's based on a set of genetic markers, or antigens, that are present on the surface of cells. When you give blood, your red cells and platelets are separated and stored, but the stem cells from your marrow are kept frozen for later use. A donor is matched by comparing those markers between the two people. The closer the match, the better the chance of finding a suitable donor.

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
  **brain:** You're not stewing. You're on a Saturday, that's a nice change.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A working week that makes no sense, nice.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** The part you were waiting on is the engine. It's a 1965-vintage Ford, and it's been sitting in a box for years. You've got to have someone who knows how to take it apart and rebuild it properly, or you'll be lucky if it runs at all. The best thing to do is get a copy of the manual and a spare block from somewhere, since the original is gone. With the engine out of the car for two weeks, you can use those days to get that done, then fit it back in and run it through a few test drives before
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say, "I'm proud of you for getting this far. I know it's a big deal."
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** You're already on the right track. The hutch is fine in the flat's back yard, and Wispa will be happy there.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Start with the basics: the kitchen, bathroom and bedroom. Pack a bag for each room and label it. Leave one drawer open in each so you can see what's there. Then sort the rest into keep, donate or throw away, and move things that are essential to your new place first.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask works by trapping a layer of air between two walls of metal or glass. That air is evacuated, so there's no gas to conduct heat away from the hot drink. The walls are thick and insulated, so the temperature stays steady for hours.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Your name is the one that's getting under your skin.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** One night is worth it. You're the one who's got a weekend off, and you've got a chance to see your family. It's not a long drive, and it'll be nice to have the whole day to yourself.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** You're the one who's got the big match coming, so you're the one with the problem.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure, I can help. I'd recommend "The History of Spaceflight" podcast, which covers everything from early rocketry to the Artemis program. It's a good mix of interviews with experts and short episodes on key missions.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile has a longer snout, an alligator a shorter one.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy's geography and history have made it a patchwork of cultures. The peninsula was ruled by different empires, and each brought its own language and customs. Over time, local traditions mixed with those from the north, so you get dialects like Neapolitan or Sicilian that sound very different from standard Italian.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** You're the one with the grass at Cregagh and Odhran's in goal, so I'll be the one putting it in.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You're no use to anyone, and you've been no use to them.

## Checkpoint 14 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** You're not stewing. You're on a Saturday, that's a nice change.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A working week that makes no sense, nice.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** You were waiting on the Lambretta, and it's a nice change.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say it's a big game this weekend and he's wound up like a spring.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** You're already in the hutch, so the kids' rabbit is there. The flat's back yard is a bit of a different story: you'll want to check the hutch first, then move your things and the kids' things into it. With Wispa in her new home, you can go ahead with the hutch and then do anything else that needs moving.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Start with the basics: the kitchen, the bathroom and the bedroom. Sort out what you're taking with you, then what you're leaving behind.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps drinks hot for so long because it's a sealed chamber with a thin layer of metal between two layers of insulation. The metal acts like a mirror, reflecting heat back at the drink, and the insulation stops it from escaping. It's why you can keep coffee warm for hours in a bag without a hot plate.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Your name is the one that's getting under your skin.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** One night is worth the drive, it's a good chance to see your brother.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** You're the one who's got the big match coming, so you're the one with the problem.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I'd recommend the History of Space Travel podcast, it's a good mix of interviews with scientists and engineers and the history of the big missions.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile has a longer snout, and an alligator has a shorter one.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy has so many different regional dialects because it's a big, diverse country with lots of different cultures and languages. Over time, people spoke different versions of the same language, and they kept them separate for reasons like religion, geography and politics.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** You're the one with the grass at Cregagh and Odhran's in goal, so I'll be the one putting it in.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You're no use to anyone, and you've been no use to them.

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** That's a tough spot. You've got two weeks of nothing, so it's easy to feel like you're wasting time. Try something small and concrete: pick one thing you'd like to learn or finish, like a short tutorial or a chapter, and set a tiny goal for each day. A clear target beats nothing at all.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A big thing coming up, good luck with that. A working week that doesn't make sense is a recipe for stress, so I'd start by blocking the fixed bits first: your deadline and the days you can't change. Then slot in the rest around them.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** The part you were waiting on is the engine. It's a 1965-vintage Lambretta, so it's a bit of a specialist job: the carburettor, the valve timing and the compression are all set to make it run like a racer, but you want it to be reliable enough for daily use. The usual suspects are a worn valve spring or two, a cracked cylinder head gasket or a bad piston ring that's been rubbing against the bore. You can find parts online and get them swapped out before the Saturdays start. I'd also check the
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say, 'I'm proud of you for all the hard work you've put in. I know it's a big game and you'll want to be at your best, so I'd love to come along and cheer you on.' That gives him something to look forward to and shows you're there for him.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** For the hutch, it's best to move it in the evening so Wispa isn't jostled and she has a dark, quiet place to settle. Put her in at dusk, and leave her with fresh hay and water overnight.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Start with the last thing you'll need: your laptop and any documents. Pack them in a bag, then move them to the flat before unpacking anything else. Keep your phone and wallet handy for the walk.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask works by trapping a layer of air between two walls. That layer is so thin it's almost invisible, but it's enough to stop heat from leaking out. The walls are usually made of stainless steel or aluminium and are sealed with a special gasket, so the air inside is nearly impossible to squeeze out.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's frustrating. It's important to feel respected and called by your name, even if it's just a casual thing. You could try asking him to call you by your name more often, or even ask him to introduce himself to you in a different way, like "Hey, I'm [Your Name]."
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** One night is fine. You can come down for the weekend and then be back on Monday. It's a good compromise.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** He's got a big match coming up, so he'll need his kit bag with the right things for it. You could ask him what he usually packs in and see if you can help.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure, I can help with that. How about "The History of Spaceflight" podcast? It's a great series that covers everything from early rocketry to the moon landings.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** They're the same species, just different names. Alligators live in the southeastern US and China, crocodiles in Africa, Asia and Australia.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy's geography is very varied, so people spoke different languages in different places. Over time, the national language grew from a mix of those local ones.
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
