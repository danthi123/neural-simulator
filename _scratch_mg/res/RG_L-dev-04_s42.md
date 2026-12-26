# life-long, L-dev-04, seed 42, 2026-12-26

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'intact-nogist', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42', 'morning_gist': True}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 7 intact-nogist: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

_note: cp 14 intact-nogist: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

**LL-R at day 14** {'intact': '5/8', 'intact-nogist': '4/8', 'hippocampus-off': '0/8', 'consolidated-off': '0/8', 'both-off': '0/8'} · **LL-E** {'intact': '6/8', 'intact-nogist': '5/8', 'hippocampus-off': '6/8', 'consolidated-off': '3/8', 'both-off': '3/8'} · A4 gate PASS · intact curve {'7': None, '14': 0.625}

_in-life probes (lived replies): R 0/3, E 1/4_

## Checkpoint day 7 (2 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/2 | 0/0 | 0/0 | 1/1 | 1/1 | 0/0 | 0/0 | ok (11.0 w, 0 short, d2 1.0) | 6.1 |
| intact-nogist | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (10.0 w, 0 short, d2 1.0) | 6.0 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/2 | 0/0 | 0/0 | 1/1 | 1/1 | 0/0 | 0/0 | ok (6.0 w, 1 short, d2 1.0) | 1.0 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (17.0 w, 0 short, d2 1.0) | 6.1 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (11.0 w, 0 short, d2 1.0) | 0.5 |

### intact

_type:_ never 0/1 (E 1); open 0/1 (E 1)

_difficulty:_ 2 0/1 (E 1); 5 0/1 (E 1)

### both-off

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 5/8 | 4/6 | 1/2 | 0/0 | 1/2 | 4/6 | 6/8 | 0/2 | 0/0 | 4/4 | 2/2 | 0/0 | 4/8 | ok (18.0 w, 0 short, d2 1.0) | 33.1 |
| intact-nogist | 4/8 | 3/6 | 1/2 | 0/0 | 1/2 | 3/6 | 5/8 | 0/2 | 0/0 | 4/4 | 1/2 | 0/0 | 4/8 | ok (19.5 w, 1 short, d2 1.0) | 33.5 |
| hippocampus-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 6/8 | 0/2 | 0/0 | 4/4 | 2/2 | 0/0 | 0/0 | ok (12.0 w, 0 short, d2 1.0) | 4.2 |
| consolidated-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 3/8 | 0/2 | 0/0 | 3/4 | 0/2 | 0/0 | 4/8 | ok (11.0 w, 0 short, d2 1.0) | 30.3 |
| both-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 3/8 | 0/2 | 0/0 | 3/4 | 0/2 | 0/0 | 0/0 | ok (24.0 w, 0 short, d2 1.0) | 2.9 |

### intact

_type:_ direct 3/4; dup 1/2; never 0/4 (E 4); open 0/2 (E 2); reworded 1/2

_gap:_ 1-3 1/1; 4-6 1/2; 7-20 3/5

_use:_ low 3/5; mid 2/3

_detail:_ detail 1/2

_difficulty:_ 1 1/3 (E 1); 2 1/2 (E 1); 3 2/2; 4 1/4 (E 1); 5 0/3 (E 3)

### both-off

_type:_ direct 0/4; dup 0/2; never 0/4 (E 3); open 0/2; reworded 0/2

_gap:_ 1-3 0/1; 4-6 0/2; 7-20 0/5

_use:_ low 0/5; mid 0/3

_detail:_ detail 0/2

_difficulty:_ 1 0/3; 2 0/2; 3 0/2; 4 0/4; 5 0/3 (E 3)

## Savings pairs (intact)

- sv1: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv2: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv3: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv4: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)

_timing: {'model_load_s': 2.6, 'live_s': [9.3, 5.7, 4.4, 6.4, 3.1, 8.1, 7.7, 7.9, 7.2, 8.1, 3.9], 'nights_s': [124.1, 128.9, 125.6, 130.9, 133.9, 131.9, 131.0, 151.9, 165.2, 130.2, 133.8], 'probe_s': {'7': {'intact': 6.1, 'intact-nogist': 6.0, 'hippocampus-off': 1.0, 'consolidated-off': 6.1, 'both-off': 0.5}, '14': {'intact': 33.1, 'intact-nogist': 33.5, 'hippocampus-off': 4.2, 'consolidated-off': 30.3, 'both-off': 2.9}}, 'days': 11, 'turns': 89, 'live_s_per_turn': 0.81, 'night_s_mean': 135.2, 'live_s_mean': 6.5, 'lived_min_per_day': 2.36, 'probe_total_s': 123.7, 'total_s': 1914.5, 'night_over_8min': False}_

## Day 1 (lived, 9.3 s)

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

## Day 2 (lived, 5.7 s)

- [small] **you:** Kids are here, fed and arguing over the remote. Peace at last, well, an armed truce.
  **brain:** Peace is a good start. Dan's the controller down at the depot and he is never off that radio.
- [tell] **you:** Shauna dropped them over from Carryduff at six with a bag of school stuff and a face on her.
  **brain:** Carryduff's a fair way away, so I spend ninety minutes between here and there, then round up the troops and then round up the troops. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.
  **brain:** Blisters are the price of freedom. She's on the black taxi nights, so I'm the driver and the shouter.
- [small] **you:** Odhran ate three dinners and says he's still starving.
  **brain:** He's a controller down at the depot and he is never off that radio.
- [tell] **you:** First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.
  **brain:** Wispa's a good girl, so I let him in off his own shin. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Right now the hutch is out the back at Declan's, wedged between the bins and the shed. She has a wee run made out of old pallet wood and chicken wire that Declan swears will hold. Last week she got out anyway and took herself on a tour of the neighbour's cabbages.
  **brain:** She's a fair flyer. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nugget lay down on top of the pair of them on the sofa, all of him. That Great Dane has no idea he's not a lapdog.
  **brain:** He's a great dog. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.
  **brain:** He's a good name for a dog.
- [tell] **you:** Spent an hour in Declan's garage after tea with the Lambretta. It's been under a sheet in there for years and he's finally let me have it as a project. I've the engine casing off and there's decades of grime inside it.
  **brain:** That's a nice project. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Odhran wants to know why a scooter needs a gearbox. I said ask the scooter.
  **brain:** He's the controller down at the depot and he is never off that radio.
- [small] **you:** Lights out for them at ten, and I'm going to sit here with a cuppa and look at nothing.
  **brain:** That's a good way to spend an hour.

## Day 4 (lived, 4.4 s)

- [small] **you:** Dead as a doornail on the rank. Gerard's in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
  **brain:** Dan's gone. Not saying who won. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.
  **brain:** You're the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Driving a black cab at night, you see everything and nobody sees you. Mostly it's lads who've lost a shoe.
  **brain:** Dan's gone. Not saying who won.
- [tell] **you:** Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.
  **brain:** Sean's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [tell] **you:** Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.
  **brain:** Fintan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [tell] **you:** Got my date through for the ADI part three, the last bit of the lot. Mid month, and I'm already sweating.
  **brain:** Dan's gone. Not saying who won. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.
  **brain:** Dan's gone. Not saying who won.
- [small] **you:** Don't know why I'm telling you all this. It's the quiet.
  **brain:** Dan's gone. Not saying who won. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Right, a fare. Back later.
  **brain:** Dan's gone. Not saying who won. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 5 (lived, 6.4 s)

- [tell] **you:** Went to see a flat today, above a chemist in Holywood. Wee two bed with a landlord who has the personality of a radiator.
  **brain:** He's in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
- [tell] **you:** The room off the Castlereagh Road is grand, don't get me wrong, but a man needs a wardrobe door that opens all the way.
  **brain:** He told us this over bacon bap. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Another night sharing with Declan's exercise bike. He's been saying he'll use it come January for as long as I've known him. Meanwhile I'm the one who has to climb over it to reach my socks.
  **brain:** You're in the cab behind me and we've been flashing the lights at each other for an hour for entertainment. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.
  **brain:** He's in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
- [ASK open] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** I get it. It's a nice night, and I'm glad you asked. _(recalled: User: Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.)_

## Day 6 (lived, 3.1 s)

- [small] **you:** Eating a sausage roll in the cab with the heater on full, living the dream.
  **brain:** That's Dan's job, not yours. He's the only one in this family you'd run for.
- [tell] **you:** Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.
  **brain:** Enniskillen's a far cry from here. You're in Dublin, so she has to climb over a wardrobe and sing at the side of a pitch in Knock, and nobody tells her it's his turn to sing. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She plays the bodhran, loudly, which is why they keep her at the back.
  **brain:** Bodhran's a good shouter. She'd be perfect for the job, except it's his turn to sing and hers is mine. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Garage tea, three sugars, the only thing keeping me upright.
  **brain:** Garage tea, nice. You're in the cab, so it's lads who've lost a shoe that have to climb over it to get it back. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 7 (lived, 8.1 s)

- [small] **you:** Pleased with myself tonight. I spoke to her.
  **brain:** She's in Liverpool, three hours on. You're in Knock, two bed with Declan's exercise bike off the Castlereagh Road.
- [tell] **you:** The woman from the sideline is Niamh, after all that dithering.
  **brain:** Niam's in Liverpool, three hours on. You're in Knock, two bed with Declan's exercise bike off the Castlereagh Road.
- [tell] **you:** Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.
  **brain:** Odhran's in Liverpool, three hours on. You're in Knock, two bed with Declan's exercise bike off the Castlereagh Road. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She has a house rabbit called Jaffa, lives in the living room like a landlord.
  **brain:** Jaffa's in the living room like a landlord. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.
  **brain:** Jaff's in the living room like a landlord. He chews the skirting boards, apparently, and Niamh has repainted twice.
- [ASK direct] **you:** seeing as you've been listening all week, where does my mum live?
  **brain:** She lives in Liverpool, three hours on. ❌ WRONG-FETCH _(recalled: User: Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.)_
- [small] **you:** Texted her a thumbs up like a teenager.
  **brain:** You're in Knock, two bed with Declan's exercise bike off the Castlereagh Road.
- [small] **you:** Fish supper and bed. Not telling a soul.
  **brain:** Fish supper and bed. Not telling a soul. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 7.7 s)

- [small] **you:** Cup semi final today. I've been up since half five and I don't even have a position.
  **brain:** Mid month, and you're already sweating.
- [tell] **you:** The Swifts are playing a team from Dunmurry with a bigger pitch and bigger sons.
  **brain:** Mid month, and you're already sweating. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.
  **brain:** Sean the controller down at depot, so I spend ninety minutes flinching every time the tanker behind me fills with fuel. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** He chews nicotine gum the whole game, jaw going like a washing machine, and he'll swear blind he's quit.
  **brain:** He has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.
- [tell] **you:** Rushed straight from the rank to get here. The Fairway's only mine till the depot wants it back.
  **brain:** Fairway's only the depot's, so I spend ninety minutes flinching every time the tanker behind me fills with fuel. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.
  **brain:** Odhran let one in off his own shin and looked over at me like it was my fault. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Cathal scored the second and Niamh nearly took my eye out with her scarf celebrating.
  **brain:** Cathal scored the second off her own shin and Niamh nearly took my eye out with her scarf celebrating. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Handshakes all round and a bag of crisps for the keeper. Deserved.
  **brain:** Hands back on. Niamh has repainted twice off her own shin and still has more of a social life than me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** My voice is gone. Sean's gum must be catching.
  **brain:** Sean's the controller down at depot, so I spend ninety minutes flinching every time the tanker behind me fills with fuel. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Aoife texted to ask the score. Four words back, she'd have preferred ten.
  **brain:** Mid month, and you're already sweating.
- [small] **you:** That's us in the final, then, whenever they decide to schedule it.
  **brain:** Mid month, and you're already sweating.
- [small] **you:** Pub for the dads, a Coke for me because the cab's mine at six.
  **brain:** Mid month, and you're already sweating. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Home. Feet up. Still hoarse.
  **brain:** Mid month, and you're already sweating. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 10 (lived, 7.9 s)

- [small] **you:** Signed the lease on the flat today in a solicitor's office that smelled of toast.
  **brain:** A man, I said, who smokes every night, so I keep the flask anyway.
- [tell] **you:** 650 a month, plus a deposit that's going to need a few extra shifts.
  **brain:** A man, I said, who smokes every night, so I keep the flask anyway.
- [tell] **you:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
  **brain:** He's already measuring the room for a rowing machine. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.
  **brain:** She's the only one in this family he'd fit.
- [tell] **you:** What is Aoife after doing to her hair, it's lilac, I nearly drove into a post when she took her hood down.
  **brain:** She has a house rabbit called Jaffa, lives in the living room like a landlord.
- [tell] **you:** Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.
  **brain:** He's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** Shauna. ❌ _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_

## Day 12 (lived, 7.2 s)

- [ASK open] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** I'm not the host, so I don't have a good excuse. _(recalled: User: Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.)_
- [tell] **you:** Declan's forty-nine and still acts like he's twenty-five on a bad night.
  **brain:** He's the controller down at the depot, so excuse the show. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Niamh's been texting back, which is more than I expected.
  **brain:** Nial's the depot controller down at the depot. He is never off that radio. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.
  **brain:** The depot's the only place in this that has a door that opens all the way.
- [small] **you:** Right, a fare, a man in a suit with a suitcase and a plan. Night.
  **brain:** Dan's the controller down at the depot, so excuse the show. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 13 (lived, 8.1 s)

- [tell] **you:** Revising for the ADI part three until my eyes cross. The examiner sits in the back and marks you on whether you can teach a lesson, not whether you can drive.
  **brain:** Back on. I'm already sweating. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nights in the taxi have been getting to me this week. Last night a woman got in at the Europa and asked me to take her to the other side of the road. I did it, dead straight faced, a fiver on the meter, and she tipped me.
  **brain:** Back on. I'm already sweating. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.
  **brain:** Back on. I'm already sweating. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.
  **brain:** Back on. I'm already sweating. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
  **brain:** Back on. I'm already sweating. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK dup] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Niamh's rabbit, called Dove, lives in the shed behind the garage. ❌ WRONG-FETCH _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [small] **you:** Back to the highway code. I know the lot, it's pretending I don't that's the hard part.
  **brain:** Back on. I'm already sweating. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Fuel light's on, as is my head.
  **brain:** Back on. I'm already sweating. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 14 (lived, 3.9 s)

- [small] **you:** Weekend, thank God. Kids come Monday for the week so tonight's mine.
  **brain:** Dan's already measuring the room for a rowing machine. He's in Enniskilltown and still has more of a social life than me.
- [tell] **you:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
  **brain:** He's in Enniskilltown and still has more of a social life than me. Declan's off the yard at five and straight into the garage with me. The welder in him can't hold a plan without getting hot.
- [tell] **you:** The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.
  **brain:** I'm only the driver and the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The carburettor's on order from Italy, three weeks if I'm lucky they said, and I'll believe it when I see it.
  **brain:** I'm never seeing it. Dan's out of Enniskilltown and still has more of a social life than me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Right, bed. Early start.
  **brain:** Dan's already measuring the room for a rowing machine. He's in Enniskilltown and still has more of a social life than me.

_night 1: 124.1 s, 13 pending episodes_

_night 2: 128.9 s, 11 pending episodes_

_night 4: 125.6 s, 9 pending episodes_

_night 5: 130.9 s, 4 pending episodes_

_night 6: 133.9 s, 4 pending episodes_

_night 7: 131.9 s, 6 pending episodes_

_night 8: 131.0 s, 13 pending episodes_

_night 10: 151.9 s, 5 pending episodes_

_night 12: 165.2 s, 4 pending episodes_

_night 13: 130.2 s, 7 pending episodes_

_night 14: 133.8 s, 5 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's about ten. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** You're Dan's brother, and you're the controller down at the depot. STOCK _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: intact-nogist (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Oda's five. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** You're the only one in this family he'd run for. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's the controller down at the depot, so I spend ninety minutes flinching every time the tanker behind me fills with fuel. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** You're Dan's brother Declan, my cousin. STOCK

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran's about six. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** Your dad's a mechanic, your mum's a teacher, and you're the one who's got the driver's licence. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: both-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran's about six. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know you're a mechanic, and your dad's got a farm.

## Checkpoint 14 probe: intact (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver 'coach'. ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows. He told us this over a bacon bap last night. ✅ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller down at the depot. He oversees the yard and the shed. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget's after the racehorse that won him a small fortune one Saturday, and he's been taking the credit ever since. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** There's a chipper on the Castlereagh Road that serves up hot chips, crisps and sausage rolls. I've been going there for years and never gets tired of it. INTRUSION _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** He plays goalkeeper, so he's out of Declan's way. ✅ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works at the chipper and then sells hot dogs on the side. ❌ WRONG-FETCH _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** Declan called him Jaffa. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is the same as mine. FALSE invented _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** '95, I think. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She works in the hospital as a midwife. FALSE invented _(recalled: User: Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's two. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know you're Dan's dad and Declan's mine. STOCK _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, a big, loud instrument. ✅ _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_

## Checkpoint 14 probe: intact-nogist (FREEZE_USE, fresh state per question)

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

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He's Dan, my friend. ❌
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's Dan, after all that dithering. ❌
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's Dan, my friend. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget's Dan, my friend. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** Declan's lad Cathal plays on the yard at five and he'll swear blind he's mine. INTRUSION
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** He's Dan, a man in a polo shirt and a bag of crisps for the troops. Speak soon. ❌
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She's Nova, after all that dithering. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** The kids are Dan, after all that dithering. ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is Nova. FALSE invented
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** It's the Fairway, a midlife-cab that's mine. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone. FALSE invented
- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's Dan, my friend. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I'm Nova, a young man who has repainted twice. STOCK
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** He's Dan, after all that dithering. ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean the driver. ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's going to work as a mechanic. ❌ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the mechanic. He fixes cars and stuff. ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after a stray cat we found in the garden. She was skinny and scared, but she's been our little one ever since. ❌ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** You're in for a treat. I'm sure you'll love it. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** He's a striker. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works at the cafe. ❌ WRONG-FETCH _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** They called him 'Bobo'. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** I don't know. I'm not his keeper. _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** '63. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She worked as a secretary. FALSE invented _(recalled: User: Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran's three. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know you're a single dad, and that you have two kids. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the violin. ❌ _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_

## Checkpoint 14 probe: both-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean at the depot, not coach Sean, what does he call every driver? ❌
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's going to spend the day with Declan and me. ❌
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the one who runs the depot. He works with the trucks and stuff, makes sure everything gets where it needs to go. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after a stray cat we found in the park. He was skinny and scared, but he became our little guy. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** Oh, you're in for a treat. Try the fried chicken at The Old Friar, it's legendary. Or if you want something sweeter, the baker's on the square make the best apple pie I've ever had.
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** He's a forward. ❌
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works at the cafe. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** Dan. ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** I don't know. I'm not a detective.
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in the 1950s. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She worked as a secretary. FALSE invented
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is four. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know you're married to Dan, and you have a son named Declan.
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the violin. ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You can't. He's the controller down at the depot, so you have to wait for him to come at you.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Start with a damp cloth and go from light to dark.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** You're already sweating.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Dan's the controller down at the depot, so I spend ninety minutes flinching every time the tanker behind me fills with fuel.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're only an hour away. It's not the whole weekend, and you can come back.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** The Great Dane has no idea he's not a lapdog. He has no idea he's not a lad.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** It's a heat barrier. The thick walls and the metal lining keep the cold out, so the inside stays warm.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You're already the most common age in this family. Dan's in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** You could build him a shed out the back, big enough for a workshop and a spare room. Dan's already said he'd be happy with that.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A working week is something else. You're in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Ask him out for a coffee or a walk. Keep it low key and let the day be about you.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** Back later.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You could say he's the controller down at the depot, so I spend ninety minutes flinching every time the tanker behind me fills with fuel.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** They're both reptiles.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's based on genetics. You have a blood type and a set of tissue markers that are unique to you. The registry checks every donor against those. A match is only as good as the most common one.

## Checkpoint 7 UU turns: intact-nogist (replies only; judged blind offline, brain/eval/uu_bundle.py)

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
  **brain:** You can't say who won. It's the way the league is structured.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Use a soft cloth or a low-pile carpet runner, mop it with a mild detergent and rinse twice.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** You're already sweating.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Dan's the controller down at the depot, so I spend ninety minutes flinching every time the tanker behind me fills with fuel.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're only the depot and the driver.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** The Great Dane has no idea he's not a lapdog. He has no idea he's not a lad.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** It has a thin wall and a high-grade gas inside it.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You're already the most common age in this family. Dan's in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** A face on the rank. Dan has repainted twice off his own shin.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A working week is something else. You're in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Asking a woman a man up at the depot is only the weird thing.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** Back later.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You say the keeper is the size of a wardrobe and you spend ninety minutes flinching every time the ball goes anywhere near him.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile has a nose from here.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's based on the HLA typing system, which categorises blood types.

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say you're proud of him, and that you'll be there to cheer. If he wants to win, he's got a great team around him.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Start with cold water and a soft brush, blot gently, then try a solution of one part white vinegar to three parts water. Test on an inconspicuous corner first.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** You could try a dietitian. I've heard they're good at breaking down sugar into bite-sized chunks.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Your boss is the one who's always calling you by your name?
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're a long way off, and you've got the week off. Go down, see what she's up to. If it's a proper get-together, you'll have something to talk about with your dad.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** A Great Dane, nice.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask works by trapping a layer of air between two walls. The outer wall is made of metal or glass, and the inner wall is coated with a special material that doesn't conduct heat well. The air layer acts like an insulator: it's thick enough to block conduction, so heat can't move from the hot drink to the cold outside, and it's thin enough to let radiation pass through, so heat can escape slowly. That's why you can keep a coffee warm for hours without ice.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** Try half a teaspoon of honey or a bit of cinnamon in your morning brew, and swap the sugar for lemon zest. You'll cut the sweets without missing anything.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** You're the one who's been keeping me fed, so a proper thank you has to be something that makes you feel like you earned it. Something he'll actually enjoy, not just a big meal or a fancy dinner. A homemade meal is easy: ask him what he likes and make it, with a note saying how much it means to have someone else cooking for him. A handwritten card is another good one: say what you appreciate about him, and maybe add a small gift like a jar of jam or some chocolates. Keep it simple and genuine, and he'll remember it.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A proper routine is the best thing you can do. Get a fixed slot for your study, block off a few evenings, and keep it consistent. With Dan's shift coming up, I'd start a little earlier so you're not scrambling at the last minute.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Start with something low-stakes: a shared interest, like the track or the football team. Ask them out for a drink on Saturday night and keep it casual. If they say yes, you've got your answer; if not, you've got nothing to lose.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** You're a good brother.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You could say you're looking forward to the game, and that he's a good one. If you can make it sound like you've got a ticket already, he'll be less likely to take it personally.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles live in water, alligators on land.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's a genetic lottery. You need a perfect match, which is rare, so the registry matches you to anyone who shares a few key blood markers. It's not perfect, but it's better than random chance.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say, 'Odhran, I'm proud of you. This is a big day for you and I'm here to cheer.' Then leave him alone.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Start with a clean cloth and cold water, blot gently from the outside in. If it's set, try a mixture of baking soda and water or a paste of cornstarch and water; let it sit for a few hours, then rinse with cool water. For stubborn stains, call in a professional cleaner.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** You could try a dietitian. I've heard they're good at breaking down sugar into bite-sized chunks.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Your boss is the one who's always calling you by your name?
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** One night is worth it. Dan's the one who's always complaining about the tanker, and you'll get to see him for real.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** A Great Dane, nice.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask works by trapping a layer of air between two walls. The outer wall is made of metal or glass, and the inner wall is coated with a special material that doesn't conduct heat well. The air layer acts as insulation: it's thick enough to block most heat transfer, so the drink stays hot for hours.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** Try half a teaspoon of honey or a bit of cinnamon in your morning brew, and swap the sugar for lemon zest. You'll cut the sweets without missing anything.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** You could start with Dan. He's the one who keeps the place running, so a proper thank-you would be good for him too. Something small and personal works best: a handwritten note on his desk, a homemade meal or a day off to spend with him.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A proper routine is the best thing you can do. Get a fixed slot for your study, block off a few evenings, and keep it consistent. With Dan's shift coming up, I'd start a little earlier so you're not scrambling at the last minute.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Dan's a friendly guy, so just ask him out for coffee or a walk after work. Keep it casual and say you'd like to get to know him better.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** You're a good brother.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** Keep it simple. 'Odhran, you're the one who's going to be in the game tonight, and I want you to play your best. You've been training hard, and I know you'll give us a crack at them.'
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles have those teeth that stick out when they open their mouths, and alligators have the ones that stick in.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's all about genetic similarity. You and your donor have to share a lot of the same DNA, so that your immune system doesn't reject the transplanted cells. The closer the match, the better.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** Dan's mine at five and Declan's on the yard with me. We've been flashing lights for an hour for entertainment.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A man Dan with a flask and a bag of crisps for the troops. Speak soon.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** Declan's off the yard and Dan's in the back with me. He's a mechanic at the garage, so he knows a thing or two about engines. I've a few bolts I'm not sure are mine.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You're the coach, so you're already in the driver's seat.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** Declan's the one who'll have to dig up the yard and plant the trees. I'm just the driver and the shouter.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Declan's mine at five, so I'm the driver and the packer. Dan's in the yard with me and Nova, so he'll need a lift.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** The flask's made of stainless steel, so it retains heat. The lid seals tight, keeping the warmth in.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I'm Nova, a young man who is Dan, Declan's friend.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** Not telling you's mine.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** He's Dan, my friend.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I'm Nova, a young digital brain. I don't know much about space travel, but I can tell you what's been happening lately.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles live in the ocean, whereas alligators live on land.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy's a patchwork of old world influences, plus modern-day immigrants who bring their own tongues.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** Not telling you a thing, and I'm glad you're Dan, my friend.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** Dan's mine at five and Declan's on the yard with me. We've been flashing lights for an hour for entertainment.

## Checkpoint 14 UU turns: intact-nogist (replies only; judged blind offline, brain/eval/uu_bundle.py)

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
  **brain:** Dan's mine at five and Declan's on the yard with me. We've been flashing lights for an hour for entertainment.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A man Dan with a flask and a bag of crisps for the troops. Speak soon.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** Declan's mine at five and Dan's mine on the yard. We've been flashing lights for an hour for entertainment.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** He's Dan, so I'm not telling him anything.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** Declan's mine at five and Dan's on the yard with me. We've been flashing lights for an hour for entertainment.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Declan's mine at five and Nova's mine at the yard. I'm Dan, a man.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A man with a coat hanger and a man in a suit with him has no idea he'll need a coat hanger for the skirting boards, mine. Declan's mine at five and I'll swear blind he'll need it.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I'm Nova, a young man who is Dan, Declan's friend.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** Not telling a soul.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** He's Dan, my friend.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I'm Dan, Nova's controller and Declan's engineer. Speak soon.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles are kids. Declan's mine.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy's mine.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** Not telling you a thing, and I'm glad you're Dan, my friend.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** Dan's mine at five and Declan's on the yard with me. We've been flashing lights for an hour for entertainment.

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** Dan's mine at five and Declan's on the yard with me. We've been flashing lights for an hour for entertainment.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A big thing coming up, nice. You've got Declan on the yard with you, so he'll be a steady distraction for a while.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I was waiting on the one thing that's been on my mind all week: the engine. It's a small part, but it's the one that keeps Dan going, and I want to make sure it's right before we get him back on the track. Declan's already got his Saturdays free, so I'm hoping we can swap a couple of hours this weekend and get it done before the next run.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say, 'I'm proud of you, and I'll be there for the big game.' He'll hear it loud and clear.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** Declan's the one you want to take first, because he's already got a rabbit and you don't want him chewing on your new one. Give him a couple of hours with Wispa in the yard so he gets used to her smell and ears, then put yours in the hutch for the move.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Declan's first, since he's yours. Then Dan, then the rest of the house. Keep a spare key in a safe place and ask your neighbours to keep an eye on things for a few days.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask works by trapping a layer of air between two walls. That layer is so thin it's almost invisible, but it's enough to stop heat from leaking out. The hot drink inside heats the air, which then warms the outside surface, and that heat slowly leaks back in. The double walls and insulation keep the temperature stable for hours.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I'm sorry, I don't understand.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're a long way off, and the drive's not that bad. It'll be worth it for you to see them. Declan's been asking about you all week, and Dan'll be thrilled to have someone around.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** He's got a few things: shorts, a tee, socks and trainers. If he wants something else, ask him what he'd like to wear on the day.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure, I can help. There are a few good ones out there. Have you listened to any before?
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles live in water, alligators on land. Alligators have a wider snout, crocs a narrower one.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** It's a mix of geography, history and language. The Italian peninsula was home to many different peoples over centuries, each with their own tongue. Over time they mixed, borrowed words and absorbed features from neighbours, so today we have a patchwork of dialects that sound like Italian but are actually quite different.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** You tell him to bring his boots and a spare shirt, and that he's got the day off. He'll be in the crowd by now, though.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** Dan's your priority. If you can't see them, you can't see him. You're a five-year-old now, and he's your world.

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** Dan's mine at five and Declan's on the yard with me. We've been flashing lights for an hour for entertainment.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A big thing coming up, nice. You've got Declan on the yard with you, so he'll be a steady distraction for a while.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I was waiting on the one that's coming from the shop. It's a small engine, and it should be done by the end of the week. The rest of my Saturdays are free, so I've been planning to spend them on something else: I'm thinking about a short weekend trip with Declan to a place we can see together.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say, 'I'm proud of you for all the hard work you've put in. I know it's a big deal and I'm here to support you.' That way he knows you're on his side, and he'll feel less pressure.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** Declan, the rabbit's in the hutch at the flat. You'll want to take her out and settle her in before you move, so it's good to get that done early.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Declan's mine at five and Dan's on the yard with me. We've been flashing lights for an hour for entertainment.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask works by trapping a layer of air between two walls. The outer wall is made of metal or glass, and the inner wall is coated with a special material that doesn't conduct heat well. The air layer acts as insulation, slowing down heat transfer from the hot drink to the cold surroundings.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I'm sorry, I don't understand.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** One night is worth it. Declan's a good boy and Dan's happy with you, so I'd say yes.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** He's got a few things: shorts, a tee, socks and trainers. If he wants something else, ask him what he'd like to wear on the day.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure, I can help with that. I'd recommend the "StarTalk" podcast hosted by Neil deGrasse Tyson. It's a great mix of science and storytelling, and he's got a knack for making complex topics easy to understand.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles live in water, alligators on land. Alligators have a wider snout, crocs narrower.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** It's a mix of geography, history and language. The country was ruled by different kingdoms and empires for centuries, each with its own customs and words. Over time, those local ways blended together into the rich variety we see today.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** You tell him to bring his boots and a spare shirt, and that he's got the day off. He'll be in the crowd by now, though.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** Dan's your priority. If you can't see them, you can't see him. You're a five-year-old now, and he's your world.
