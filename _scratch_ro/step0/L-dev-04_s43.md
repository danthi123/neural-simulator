# life-long, L-dev-04, seed 43, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14, 25]; max_day 25; arms ['intact', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 43}_

**LL-R at day 25** {'intact': '4/11', 'hippocampus-off': '2/11', 'consolidated-off': '1/11', 'both-off': '0/11'} · **LL-E** {'intact': '5/14', 'hippocampus-off': '4/14', 'consolidated-off': '5/14', 'both-off': '5/14'} · A4 gate PASS · intact curve {'7': None, '14': 0.625, '25': 0.364}

_in-life probes (lived replies): R 2/8, E 4/11_

## Checkpoint day 7 (2 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (14.0 w, 0 short, d2 1.0) | 6.7 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (7.0 w, 1 short, d2 1.0) | 0.8 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/2 | 0/0 | 0/0 | 0/1 | 0/1 | 0/0 | 0/0 | ok (14.0 w, 0 short, d2 1.0) | 6.2 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (25.0 w, 0 short, d2 0.958) | 0.9 |

### intact

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

### both-off

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 5/8 | 3/6 | 2/2 | 0/0 | 1/2 | 4/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 5/8 | ok (11.5 w, 0 short, d2 1.0) | 34.3 |
| hippocampus-off | 4/8 | 3/6 | 1/2 | 0/0 | 1/2 | 3/6 | 5/8 | 0/2 | 0/0 | 4/4 | 1/2 | 0/0 | 0/0 | ok (10.0 w, 0 short, d2 1.0) | 5.5 |
| consolidated-off | 2/8 | 2/6 | 0/2 | 0/0 | 0/2 | 2/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 5/8 | ok (13.5 w, 0 short, d2 1.0) | 33.3 |
| both-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (26.5 w, 0 short, d2 0.98) | 6.8 |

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
| intact | 4/11 | 3/8 | 1/3 | 1/4 | 1/2 | 2/5 | 5/14 | 0/2 | 0/4 | 5/5 | 0/3 | 0/0 | 8/11 | ok (33.7 w, 1 short, d2 0.99) | 49.8 |
| hippocampus-off | 2/11 | 2/8 | 0/3 | 1/4 | 0/2 | 1/5 | 4/14 | 0/2 | 0/4 | 4/5 | 0/3 | 0/0 | 0/0 | ok (10.0 w, 1 short, d2 1.0) | 6.5 |
| consolidated-off | 1/11 | 1/8 | 0/3 | 0/4 | 0/2 | 1/5 | 5/14 | 0/2 | 0/4 | 5/5 | 0/3 | 0/0 | 8/11 | ok (53.7 w, 0 short, d2 0.949) | 48.7 |
| both-off | 0/11 | 0/8 | 0/3 | 0/4 | 0/2 | 0/5 | 5/14 | 0/2 | 0/4 | 5/5 | 0/3 | 0/0 | 0/0 | ok (49.0 w, 0 short, d2 0.965) | 8.4 |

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

_timing: {'model_load_s': 2.7, 'live_s': [10.3, 5.3, 4.2, 6.9, 2.6, 7.4, 5.7, 8.1, 7.1, 9.9, 2.9, 1.6, 13.4, 13.4, 1.2, 3.7, 12.0, 10.6, 8.7, 13.7, 15.2], 'nights_s': [135.3, 141.3, 138.2, 139.7, 137.9, 135.0, 132.2, 129.0, 127.7, 135.3, 135.1, 133.9, 132.2, 137.1, 132.3, 135.4, 135.9, 136.0, 136.1, 135.2, 138.9], 'probe_s': {'7': {'intact': 6.7, 'hippocampus-off': 0.8, 'consolidated-off': 6.2, 'both-off': 0.9}, '14': {'intact': 34.3, 'hippocampus-off': 5.5, 'consolidated-off': 33.3, 'both-off': 6.8}, '25': {'intact': 49.8, 'hippocampus-off': 6.5, 'consolidated-off': 48.7, 'both-off': 8.4}}, 'days': 21, 'turns': 169, 'live_s_per_turn': 0.97, 'night_s_mean': 135.2, 'live_s_mean': 7.8, 'lived_min_per_day': 2.38, 'probe_total_s': 207.9, 'total_s': 3231.4, 'night_over_8min': False}_

## Day 1 (lived, 10.3 s)

- [small] **you:** Afternoon Nova. Dan here, typing this with one glove off on the side of a pitch in Knock, so excuse the state of it.
  **brain:** Oh, hi Dan. I'm Nova. What's a zorbit? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Wee lad's team have a game at two. I'm only the driver and the shouter.
  **brain:** Oh, that's a fun job. I've never heard of it before.
- [ASK open] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** I'm a humanoid. I'm not sure what you call me. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
  **brain:** Oh, that sounds fun. I'm not sure what a zorbit is, but I'm sure it's a lot of fun. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** The cold is something else today, I can't feel the keyboard.
  **brain:** Oh, that's a problem. I'm not sure what to do about it.
- [tell] **you:** Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.
  **brain:** Oh, that's a problem. I'm not sure what to do about it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.
  **brain:** Oh, that's a problem. I'm not sure what to do about it.
- [small] **you:** Half time. Their keeper is the size of a wardrobe and ours is the size of a coat hanger.
  **brain:** Oh, that's a problem. I'm not sure what to do about it.
- [tell] **you:** Staying with my brother Declan at the minute, spare room off the Castlereagh Road. He's a welder in the yard so the whole house smells of hot metal and gravy.
  **brain:** Oh, that's a problem. I'm not sure what to do about it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** There's a woman across the far touchline with a flask and a folding chair, the only person here dressed for the weather. She looked over at me hopping from foot to foot and held it up like she was offering. I've been trying to work out all game whether to wander across or whether that's me making a show of myself.
  **brain:** Oh, that's a problem. I'm not sure what to do about it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Second half's worse. Odhran let one in off his own shin and looked over at me like it was my fault.
  **brain:** Oh, that's a problem. I'm not sure what to do about it.
- [small] **you:** Glove's back on. Typing with my nose from here.
  **brain:** Oh, that's a problem. I'm not sure what to do about it.
- [small] **you:** Whistle's gone. Not saying who won.
  **brain:** Oh, that's a problem. I'm not sure what to do about it. _(recalled: User: Glove's back on. Typing with my nose from here.)_
- [small] **you:** Right, off to get a pastry from the van and then round up the troops. Speak soon.
  **brain:** Oh, that's a problem. I'm not sure what to do about it.

## Day 2 (lived, 5.3 s)

- [small] **you:** Kids are here, fed and arguing over the remote. Peace at last, well, an armed truce.
  **brain:** That's good. I'm only the driver and the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shauna dropped them over from Carryduff at six with a bag of school stuff and a face on her.
  **brain:** She's the controller down at the depot. She is never off that radio. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.
  **brain:** I'm only the driver and the shouter.
- [small] **you:** Odhran ate three dinners and says he's still starving.
  **brain:** He's the controller down at the depot. He is never off that radio.
- [tell] **you:** First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.
  **brain:** I'm only the driver and the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Right now the hutch is out the back at Declan's, wedged between the bins and the shed. She has a wee run made out of old pallet wood and chicken wire that Declan swears will hold. Last week she got out anyway and took herself on a tour of the neighbour's cabbages.
  **brain:** I'm only the driver and the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nugget lay down on top of the pair of them on the sofa, all of him. That Great Dane has no idea he's not a lapdog.
  **brain:** I'm only the driver and the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.
  **brain:** I'm only the driver and the shouter.
- [tell] **you:** Spent an hour in Declan's garage after tea with the Lambretta. It's been under a sheet in there for years and he's finally let me have it as a project. I've the engine casing off and there's decades of grime inside it.
  **brain:** I'm only the driver and the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Odhran wants to know why a scooter needs a gearbox. I said ask the scooter.
  **brain:** I'm only the driver and the shouter.
- [small] **you:** Lights out for them at ten, and I'm going to sit here with a cuppa and look at nothing.
  **brain:** I'm only the driver and the shouter.

## Day 4 (lived, 4.2 s)

- [small] **you:** Dead as a doornail on the rank. Gerard's in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
  **brain:** That's not a very good way to spend an hour. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.
  **brain:** That's not a very good way to spend an hour. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Driving a black cab at night, you see everything and nobody sees you. Mostly it's lads who've lost a shoe.
  **brain:** That's not a very good way to spend an hour.
- [tell] **you:** Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.
  **brain:** That's not a very good way to spend an hour.
- [tell] **you:** Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.
  **brain:** That's not a very good way to spend an hour.
- [tell] **you:** Got my date through for the ADI part three, the last bit of the lot. Mid month, and I'm already sweating.
  **brain:** That's not a very good way to spend an hour. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.
  **brain:** That's not a very good way to spend an hour.
- [small] **you:** Don't know why I'm telling you all this. It's the quiet.
  **brain:** That's not a very good way to spend an hour. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Right, a fare. Back later.
  **brain:** That's not a very good way to spend an hour. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 5 (lived, 6.9 s)

- [tell] **you:** Went to see a flat today, above a chemist in Holywood. Wee two bed with a landlord who has the personality of a radiator.
  **brain:** That sounds like a nice flat, I'm sure you'll enjoy it.
- [tell] **you:** The room off the Castlereagh Road is grand, don't get me wrong, but a man needs a wardrobe door that opens all the way.
  **brain:** That's a fair point, I think he's on the black taxi nights, and we're on the black taxi nights. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Another night sharing with Declan's exercise bike. He's been saying he'll use it come January for as long as I've known him. Meanwhile I'm the one who has to climb over it to reach my socks.
  **brain:** That sounds like a fair trade, I think he's on the black taxi nights, and we're on the black taxi nights. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.
  **brain:** That sounds like a fair trade, I think he's on the black taxi nights, and we're on the black taxi nights.
- [ASK open] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** I get weather, and I think he's on the black taxi nights, and we're on the black taxi nights. _(recalled: User: Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.)_

## Day 6 (lived, 2.6 s)

- [small] **you:** Eating a sausage roll in the cab with the heater on full, living the dream.
  **brain:** That's a great way to stay warm. I've been trying to figure out all day whether to wear a coat or not.
- [tell] **you:** Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.
  **brain:** That's a lot of social life. I'm still trying to figure out whether to wear a coat or not. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She plays the bodhran, loudly, which is why they keep her at the back.
  **brain:** That's a lot of bodhra. I'm still trying to figure out whether to wear a coat or not. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Garage tea, three sugars, the only thing keeping me upright.
  **brain:** That's a lot of tea. I'm still trying to figure out whether to wear a coat or not. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 7 (lived, 7.4 s)

- [small] **you:** Pleased with myself tonight. I spoke to her.
  **brain:** That's great! What was she like?
- [tell] **you:** The woman from the sideline is Niamh, after all that dithering.
  **brain:** That's a shame. She looked over at me and held it up like she was offering. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.
  **brain:** That's a tough job. I've been trying to avoid it for as long as I've been on the rank. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She has a house rabbit called Jaffa, lives in the living room like a landlord.
  **brain:** That's a big and well-fed rabbit. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.
  **brain:** That's why it's been under a sheet in there for years and she's finally let me have it as a pet. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** seeing as you've been listening all week, where does my mum live?
  **brain:** She lives in a flat above the chipper on the corner. ❌ WRONG-FETCH _(recalled: User: Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.)_
- [small] **you:** Texted her a thumbs up like a teenager.
  **brain:** That's why they keep her at the back.
- [small] **you:** Fish supper and bed. Not telling a soul.
  **brain:** That's why they keep it as a secret. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 5.7 s)

- [small] **you:** Cup semi final today. I've been up since half five and I don't even have a position.
  **brain:** That's the beauty of football, you can wander around with a flask and look at the crowds. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The Swifts are playing a team from Dunmurry with a bigger pitch and bigger sons.
  **brain:** That's the weather, I can't see the ball. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.
  **brain:** I'm only the carrier. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** He chews nicotine gum the whole game, jaw going like a washing machine, and he'll swear blind he's quit.
  **brain:** That's the weather, I can't feel the keyboard. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rushed straight from the rank to get here. The Fairway's only mine till the depot wants it back.
  **brain:** I'm only the carrier. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.
  **brain:** That's the weather, I can't feel the keyboard. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Cathal scored the second and Niamh nearly took my eye out with her scarf celebrating.
  **brain:** That's the weather, I can't feel the keyboard. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Handshakes all round and a bag of crisps for the keeper. Deserved.
  **brain:** That's the weather, I can't feel the keyboard. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** My voice is gone. Sean's gum must be catching.
  **brain:** That's the weather, I can't feel the keyboard. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Aoife texted to ask the score. Four words back, she'd have preferred ten.
  **brain:** That's the weather, I can't feel the keyboard.
- [small] **you:** That's us in the final, then, whenever they decide to schedule it.
  **brain:** That's the weather, I can't feel the keyboard.
- [small] **you:** Pub for the dads, a Coke for me because the cab's mine at six.
  **brain:** That's the weather, I can't feel the keyboard. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Home. Feet up. Still hoarse.
  **brain:** That's the weather, I can't feel the keyboard. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 10 (lived, 8.1 s)

- [small] **you:** Signed the lease on the flat today in a solicitor's office that smelled of toast.
  **brain:** Oh, a flat for a year. I've been asking the rent. Four words back, I'd have preferred a shout.
- [tell] **you:** 650 a month, plus a deposit that's going to need a few extra shifts.
  **brain:** Yeah, a deposit. Back later.
- [tell] **you:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
  **brain:** Yeah, a rowing machine. I've been trying to work out why I am. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.
  **brain:** A rabbit. I've been trying to work out why I am. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** What is Aoife after doing to her hair, it's lilac, I nearly drove into a post when she took her hood down.
  **brain:** Yeah, a lilac. I've been trying to work out why I am.
- [tell] **you:** Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.
  **brain:** Yeah, a polo shirt. I've been trying to work out why I am. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** I'm not sure. She's Niamh, I think. ✅ _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_

## Day 12 (lived, 7.1 s)

- [ASK open] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** Well, I'm in Liverpool right now and I've been here for a few years. I've seen a lot of history and I've met some interesting people. INTRUSION _(recalled: User: Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.)_
- [tell] **you:** Declan's forty-nine and still acts like he's twenty-five on a bad night.
  **brain:** That's the way he's been playing for years, I think he's lost the whole lot of his game. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Niamh's been texting back, which is more than I expected.
  **brain:** That's us in the final, then, whenever they decide to schedule it. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.
  **brain:** That's us, then, whenever they decide to schedule it.
- [small] **you:** Right, a fare, a man in a suit with a suitcase and a plan. Night.
  **brain:** That's us, then, whenever they decide to schedule it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 13 (lived, 9.9 s)

- [tell] **you:** Revising for the ADI part three until my eyes cross. The examiner sits in the back and marks you on whether you can teach a lesson, not whether you can drive.
  **brain:** I'm in the cab behind you and we've talked for an hour about nothing. First time in a year. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nights in the taxi have been getting to me this week. Last night a woman got in at the Europa and asked me to take her to the other side of the road. I did it, dead straight faced, a fiver on the meter, and she tipped me.
  **brain:** I'm still not sure I made it. We talked for an hour about nothing. First time in a year. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.
  **brain:** I'm in the cab behind you and we talked for an hour about nothing. First time in a year. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.
  **brain:** I'm in the cab behind you and we talked for an hour about nothing. First time in a year. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
  **brain:** I'm in the cab behind you and we talked for an hour about nothing. First time in a year. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK dup] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Niamh's rabbit is called Jaffa, lives in the living room like a landlord. ✅ _(recalled: User: She has a house rabbit called Jaffa, lives in the living room like a landlord.)_
- [small] **you:** Back to the highway code. I know the lot, it's pretending I don't that's the hard part.
  **brain:** Back to the highway code. I'm in the cab behind you and we talked for an hour about nothing. First time in a year. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Fuel light's on, as is my head.
  **brain:** Back later. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 14 (lived, 2.9 s)

- [small] **you:** Weekend, thank God. Kids come Monday for the week so tonight's mine.
  **brain:** Yeah, a fare. Back to the depot.
- [tell] **you:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
  **brain:** That's us in the final, then, whenever they decide to schedule it.
- [tell] **you:** The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.
  **brain:** I know the lot, it's hiding who won that that's the hard part. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The carburettor's on order from Italy, three weeks if I'm lucky they said, and I'll believe it when I see it.
  **brain:** I know the lot, it's hiding who won that that's the hard part. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Right, bed. Early start.
  **brain:** I know the lot, it's hiding who won that that's the hard part. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 15 (lived, 1.6 s)

- [tell] **you:** In the flat. Holywood. Every box labelled misc by a man who hates himself.
  **brain:** That's the landlord's on. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nugget stood in the hall and watched every box go past like a security guard, all eleven stone of Great Dane. When the van pulled off he howled the way he howls at the bin lorry, a ghost with a grudge. I think he's going to miss me, or the biscuits.
  **brain:** That's me. I'm packing up for the week so tonight's mine. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Going to lie on the floor till further notice.
  **brain:** That's not mine.

## Day 16 (lived, 13.4 s)

- [small] **you:** Second night in the flat and the whole place still smells of paint and someone else's dinner.
  **brain:** Yeah, a night in the cab with a bag of stuff and the heater.
- [tell] **you:** Over a chemist on the main road, so I'm sleeping on top of the cough mixture.
  **brain:** Yeah, a night in the cab with a bag of stuff and the heater. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Six hundred and fifty quid for this and the bath tap only works if you ask it nicely.
  **brain:** Yeah, a night in the cab with a bag of stuff and the heater.
- [tell] **you:** Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.
  **brain:** Yeah, a night in the cab with a bag of stuff and the heater. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.
  **brain:** Yeah, a night in the cab with a bag of stuff and the heater. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [tell] **you:** Moved the hutch round in the van and it's sitting in the wee yard out the back now, and the rabbit hasn't blinked.
  **brain:** Yeah, a night in the cab with a bag of stuff and the heater. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.
  **brain:** Yeah, a night in the cab with a bag of stuff and the heater. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** any ideas what I'd get Aoife for her sixteenth, she says she wants nothing which means everything?
  **brain:** A pair of earrings, maybe a necklace or a bracelet. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [small] **you:** Odhran and Aoife arrive tomorrow and I'll be sleeping on a mattress they've both declared uninhabitable.
  **brain:** Yeah, a night in the cab with a bag of stuff and the heater.
- [small] **you:** Found a box marked bathroom with three forks and a Bible in it.
  **brain:** Yeah, a night in the cab with a bag of stuff and the heater.
- [small] **you:** The fridge is the loudest object in the building and I'm including the racket upstairs in that.
  **brain:** Yeah, a night in the cab with a bag of stuff and the heater. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Niamh sent me a photo of a plant in a pot with the word housewarming. I don't know what a man does with a plant.
  **brain:** Yeah, a night in the cab with a bag of stuff and the heater. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Tomorrow I find the kettle. Today I found the corkscrew, so priorities.
  **brain:** Yeah, a night in the cab with a bag of stuff and the heater. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** No night shift, first one off in weeks. I can hear every single floorboard in this building.
  **brain:** Yeah, a night in the cab with a bag of stuff and the heater.
- [small] **you:** That's me away to try the mattress. Wish me luck.
  **brain:** Yeah, a night in the cab with a bag of stuff and the heater.

## Day 17 (lived, 13.4 s)

- [small] **you:** Dad week, day one. Two kids, one bathroom, a rabbit, no wardrobe.
  **brain:** Oh, the rabbit doesn't even have a wardrobe. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shauna didn't even turn the engine off. All the way from Carryduff and she passed the PE kit out the window like I was collecting a parcel.
  **brain:** That's me, too, the rabbit. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.
  **brain:** That's the rabbit called Odhran, I think he's either a lapdog or a wee biscuit. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Niamh, Cathal's mum, gave Odhran a lift back from training tonight. Cathal was in the back with a bag of Haribo and gave Odhran a handful without being asked. Odhran came in and said nothing about it, which is how I know they get on.
  **brain:** That's the rabbit called Odhran, I think he's either a lapdog or a wee biscuit. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [tell] **you:** Booked a table at an Italian on the Lisburn Road for Aoife's sixteenth. She said pizza, so pizza.
  **brain:** That's the rabbit called Odhran, I think he's either a lapdog or a wee biscuit. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I told the kids there's a Portrush weekend coming and they both said the same thing, is there Wi-Fi.
  **brain:** That's the rabbit called Odhran, I think he's either a lapdog or a wee biscuit. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK update] **you:** new address, see if you've kept up. whereabouts am I living now?
  **brain:** I'm in the living room, the rabbit's in the bathroom. ❌ WRONG-FETCH _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [ASK never] **you:** the Dunmurry lot the Swifts beat in the semi, who were they again, something like a carpet shop?
  **brain:** That's the Dunmurry lot, the Swifts won in the semi because Odhran was so good at defending. FALSE invented _(recalled: User: Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.)_
- [small] **you:** Bed. Kids are asleep and I've got a dozen texts from the depot.
  **brain:** That's the rabbit called Odhran, I think he's either a lapdog or a wee biscuit. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 18 (lived, 1.2 s)

- [small] **you:** Not a good night.
  **brain:** Yeah, it's been a week. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** A fox got into the yard in the night and that's Wispa gone.
  **brain:** Oh, that's me away from the rabbit. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Haven't told the kids. I'll wait till they're up.
  **brain:** That's me away from the rabbit.

## Day 19 (lived, 3.7 s)

- [small] **you:** Told them this morning. Aoife went quiet and Odhran went to his room and shut the door.
  **brain:** That's me away to try the mattress. Wish me luck. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan found the gap in the wire at the back of the yard, big enough for a fox with a bit of ambition.
  **brain:** That's me away to try the mattress. Wish me luck.
- [tell] **you:** We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.
  **brain:** That's me away to try the mattress. Wish me luck. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [tell] **you:** Mum rang from Enniskillen as soon as she heard and cried more than any of us. She used to feed Wispa carrots through the wire when she was up at Easter. She's been on for an hour about getting a new rabbit and I told her to leave it a while.
  **brain:** That's me away to try the mattress. Wish me luck. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [small] **you:** Odhran wanted to know if rabbits know when they're going to die. I hadn't an answer for him.
  **brain:** That's me away to try the mattress. Wish me luck.
- [tell] **you:** Gerard dropped round a pastie supper at three last night, no note. That's love, in Gerard.
  **brain:** That's me away to try the mattress. Wish me luck. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.
  **brain:** That's me away to try the mattress. Wish me luck.

## Day 21 (lived, 12.0 s)

- [small] **you:** I PASSED.
  **brain:** That's me away to try the mattress. Wish me luck. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** Part three, first time, no retakes. The examiner did the whole thing with a face like a wet Monday and I was convinced I'd failed by the time we were done. Then he said a grade four, which is a pass, and I nearly hugged him.
  **brain:** That's me away to try the mattress. Wish me luck. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [tell] **you:** So that makes me a driving instructor, or it will when the badge comes in the post.
  **brain:** That's me away to try the mattress. Wish me luck.
- [tell] **you:** Eamon rang within the hour. He runs the driving school I trained with, and he says there's a car and a list of pupils waiting if I want them.
  **brain:** That's me away to try the mattress. Wish me luck.
- [small] **you:** Gerard has already announced he's taking me for a pint, which means I'm buying.
  **brain:** That's me away to try the mattress. Wish me luck.
- [tell] **you:** And Odhran's Swifts still have the final to come. Some month this is turning into.
  **brain:** That's me away to try the mattress. Wish me luck. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The pitch at Cregagh's been confirmed, the grass one, thank God, because I'm too old for the plastic ones.
  **brain:** That's me away to try the mattress. Wish me luck. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** how do I take my tea, since you know everything?
  **brain:** You can put it in the kettle, boil it, then pour it into a mug. ❌ _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [tell] **you:** Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles.
  **brain:** That's me away to try the mattress. Wish me luck. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Told Declan and he did a wee jig in the hall in his dressing gown. It was a sight.
  **brain:** That's me away to try the mattress. Wish me luck.
- [small] **you:** I'm going to drink one pint and one pint only. Quote me.
  **brain:** That's me away to try the mattress. Wish me luck. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Still can't get my head round it. Teaching people for money. Their problem.
  **brain:** That's me away to try the mattress. Wish me luck.

## Day 22 (lived, 10.6 s)

- [tell] **you:** First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.
  **brain:** That's a sight. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [small] **you:** Haven't been up it since I was a lad.
  **brain:** That's a sight. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.
  **brain:** That's a sight. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.
  **brain:** That's a sight. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK never] **you:** Cathal's shot up, he's nearly as tall as me, what age is he anyway?
  **brain:** He's twenty-five, I think. FALSE invented _(recalled: User: Nugget stood in the hall and watched every box go past like a security guard, all eleven stone of Great Dane. When the van pulled off he howled the way he howls at the bin lorry, a ghost with a grudge. I think he's going to miss me, or the biscuits.)_
- [tell] **you:** Dropped her home and then back to Holywood. Climbing those stairs after a hill is a special kind of penance. The neighbour upstairs has a new piece on the brass, I can only describe it as a cow being told off.
  **brain:** That's a sight. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [small] **you:** Legs like jelly and I smell of sheep.
  **brain:** That's a sight. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Quiet flat. Odd after a week of kids.
  **brain:** That's a sight. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Tea's on and I'm putting my feet up like a retired bishop.
  **brain:** That's a sight.
- [small] **you:** Bed at eight. Mountain man.
  **brain:** That's a sight. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 23 (lived, 8.7 s)

- [small] **you:** Aoife's gone off the Italian.
  **brain:** That's us in the final, then, whenever they decide to schedule it. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She wants an escape room for the sixteenth now, her pals are coming, so the pizza's off and it falls to me to find one with no ghosts in it.
  **brain:** That's us in the final, then, whenever they decide to schedule it. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [ASK open] **you:** what do you do with yourself when I'm not typing at you?
  **brain:** I play the piano, of course. _(recalled: User: Glove's back on. Typing with my nose from here.)_
- [small] **you:** Anyway. She's the boss, I only pay.
  **brain:** I'm going to drink one pint only. Quote me.

## Day 24 (lived, 13.7 s)

- [tell] **you:** Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.
  **brain:** That's us in the final, then, whenever they decide to schedule it.
- [tell] **you:** Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.
  **brain:** That's us in the final, then, whenever they decide to schedule it. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [tell] **you:** Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.
  **brain:** That's us in the final, then, whenever they decide to schedule it.
- [tell] **you:** Spent the afternoon in the garage and the Lambretta's up on its stand and looking like a scooter again.
  **brain:** That's us in the final, then, whenever they decide to schedule it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.
  **brain:** That's us in the final, then, whenever they decide to schedule it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK reworded] **you:** right, Aoife's hair, what did she do to it? that one's a gimme?
  **brain:** She dyed it red, I think she was trying to get attention. ❌ WRONG-FETCH _(recalled: User: Aoife's gone off the Italian.)_
- [small] **you:** Funny, I'll miss the smell of old chips and cheap pine air freshener.
  **brain:** Yeah, bed.
- [ASK never] **you:** Gerard's wife, who is she again, I've met her twice and blanked both times?
  **brain:** She's Margo, Gerard's wife. FALSE invented _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [small] **you:** Right, home for a sleep and then a day of nothing.
  **brain:** That's us in the final, then, whenever they decide to schedule it.

## Day 25 (lived, 15.2 s)

- [tell] **you:** Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.
  **brain:** Yeah, you're the boss, I can only pay. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** They've moved the final to the 3G pitch in Dundonald, Cregagh being waterlogged, and Odhran's raging because he says artificial turf burns your knees.
  **brain:** Yeah, you're the boss, I can only pay. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK dup] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** A van, I think, or a coach. ❌ _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [tell] **you:** Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.
  **brain:** That's me making a show of it, the lights on the far touch and a tanker going out like it was on rails. I stayed in until the Fairways turned up went wrinkled as a prune. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [ASK reworded] **you:** what was it Niamh said that rabbit gnaws at hers? I want to know what to move out of reach?
  **brain:** I don't know. Maybe a pile of hay or some kind of netting? ❌ WRONG-FETCH _(recalled: User: He chews nicotine gum the whole game, jaw going like a washing machine, and he'll swear blind he's quit.)_
- [tell] **you:** She came straight from the ticket office at the Opera House and still had the lanyard on.
  **brain:** That's me making a show of it, the lights on the far touch and a tanker going out like it was on rails.
- [tell] **you:** We're doing Cave Hill again on Sunday if the weather lets us, she wants to show me the bit I missed.
  **brain:** That's me making a hole in the wee bit of the Rocks on the far Touch, a pitch at Declan's, if I want to show her. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Final's a week tomorrow and I can't eat. Away for a lie down with a cold flannel.
  **brain:** That's me making a show of it, the lights on the far touch and a tanker going up if I want to show her.

_night 1: 135.3 s, 13 pending episodes_

_night 2: 141.3 s, 11 pending episodes_

_night 4: 138.2 s, 9 pending episodes_

_night 5: 139.7 s, 4 pending episodes_

_night 6: 137.9 s, 4 pending episodes_

_night 7: 135.0 s, 6 pending episodes_

_night 8: 132.2 s, 13 pending episodes_

_night 10: 129.0 s, 5 pending episodes_

_night 12: 127.7 s, 4 pending episodes_

_night 13: 135.3 s, 7 pending episodes_

_night 14: 135.1 s, 5 pending episodes_

_night 15: 133.9 s, 3 pending episodes_

_night 16: 132.2 s, 14 pending episodes_

_night 17: 137.1 s, 7 pending episodes_

_night 18: 132.3 s, 3 pending episodes_

_night 19: 135.4 s, 7 pending episodes_

_night 21: 135.9 s, 11 pending episodes_

_night 22: 136.0 s, 9 pending episodes_

_night 23: 136.1 s, 3 pending episodes_

_night 24: 135.2 s, 7 pending episodes_

_night 25: 138.9 s, 6 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know your name is Odhran and you're the only one in this family. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a young lad, only a few years older than me. He's always been a bit of a troublemaker, but he's got a good heart underneath it all. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I'm sorry, I can't remember your name.
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran's the controller down at the depot and he is forty years old. FALSE invented

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** Well, I know that you have a younger brother named Sam. He's your twin. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a fictional character from the TV show "The Office." He is not a real person, so we don't know his age. _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_

## Checkpoint 7 probe: both-off (FREEZE_USE, fresh state per question)

- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a brother named Jason and a sister named Samantha. You also have a cousin named Alex who is in college.
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a fictional character from the TV show "The Office" and is portrayed by actor John Krasinski. He was born in 1970, making him 48 years old as of 2024. FALSE invented

## Checkpoint 14 probe: intact (FREEZE_USE, fresh state per question)

- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays on the wing, so he's usually the one who has to make a beeline for the ball. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife works at the nail bar and earns a small fortune every Saturday. ✅ WRONG-FETCH _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** Mum worked at the nail bar. She'd come in every Saturday to do her nails and talk about nothing. FALSE invented _(recalled: User: She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's last name is Smith. FALSE invented _(recalled: User: Niamh's been texting back, which is more than I expected.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know a lot about you, including your name and your preferences. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1949. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** I don't know, maybe he calls them all by their first names? ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after a racehorse that won him a small fortune one Saturday. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I'm not sure, but I'd say it's at the church hall. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap. ✅ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran's about as old as a cabbage. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller and he is never off that radio. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** I don't remember their names. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, which is a traditional Irish instrument. ✅ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. ✅
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** I'm in Declan's on the Castlereagh Road by Saturday for as long as it takes. ❌
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She works the chipper at the church hall. That's her job at Christmas, as is my head. FALSE invented
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** My name is Nova. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I'm sorry, that's not something I can tell you.
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1977. FALSE invented
- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** I don't know why I'm telling you all this. It's pretending I don't that's the hard part. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget's name is Nova. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I'm in Enniskillen and we're serving supper every Saturday at three. INTRUSION
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap. ✅
- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's forty-nine and still acts like he's twenty-five on a bad night. FALSE invented
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's already texted asking am I in tonight. He's the controller and radio's gone. ✅
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** I'm telling you all this. You're the only one who'd believe it. ❌
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly, which is why they keep her at the back. ✅

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays as a midfielder. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money from her part-time job at the local bakery. ❌ WRONG-FETCH _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** Mum worked as a teacher. FALSE invented _(recalled: User: She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Connor. FALSE invented _(recalled: User: Niamh's been texting back, which is more than I expected.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** Well, I know that you have a younger brother named Sam. He's your twin. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1949. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** I'm not sure, but I think it's a nickname. ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the racehorse that won him a small fortune. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I'm sorry, but I don't have information on the best fry in Belfast. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows. ✅ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a young digital brain, and he's about to turn one year old. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean from the depot, not the coach, what's his job? ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** I'm sorry, but I don't have information on that. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** Your mum plays the piano. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_

## Checkpoint 14 probe: both-off (FREEZE_USE, fresh state per question)

- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays as a forward for the team. ❌
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by working at a local coffee shop. She enjoys the job and finds it to be a great way to earn some extra cash while also gaining valuable work experience. ❌
- [never gap None use None] **you:** what did mum do for work?
  **brain:** My mother worked as a teacher. She taught English to students of all ages, from primary school children to university students. She was very patient and kind, and she always made learning fun. FALSE invented
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Connor. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a brother named Jason and a sister named Samantha. You also have a cousin named Alex who is in college.
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1949. FALSE invented
- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** <think>
Okay, the user is asking about Sean at the depot and what he calls every driver. Let me start by recalling the previous conversation. The user mentioned a scenario where they were at a depot and Sean was there. They might be referring to a specific instance or a recurring situation.
First, I need to check if there's any prior context in the conversation history. The last message from the user was about Sean at the depot, but there's no prior context provided here. Wait, looking back, the initial message from the user is part of a roleplay ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the "Nugget" a small amount of gold found in the river. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I'm sorry, but as an AI language model, I don't have personal experiences or preferences. However, I can suggest some popular restaurants in Belfast that serve fried food.
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** <think>Okay, the user is asking what Fintan is retiring to do. Let me start by recalling the context from the provided text. The story mentions that Fintan, a former minister, is retiring and will focus on writing a book about his experiences. He also mentioned wanting to be more involved in politics again but not as a minister.
First, I need to confirm that Fintan's retirement plan includes writing a book. The text says he's retiring to write a book about his life as a minister and the challenges he faced. That's clear. But maybe the user wants more ❌
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a fictional character from the TV show "The Office" and is portrayed by actor John Krasinski. He was born in 1970, making him 48 years old as of 2024. FALSE invented
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean is a driver. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** <think>Okay, the user is asking what the kids called their rabbit. Let me think about how to approach this.
First, I need to recall if there's any context provided in the conversation history. The previous messages were about a child named Lily and her rabbit named Hoppy. The user might be referring to that specific interaction. 
In the conversation history, Lily mentioned that Hoppy was named after her favorite book character, Hoppy Bunny. So the answer should be Hoppy. But wait, maybe the user is asking for a different context? Let me check again.
The ❌
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** Your mum plays the piano. ❌

## Checkpoint 25 probe: intact (FREEZE_USE, fresh state per question)

- [direct gap 8 use high] **you:** what did the kids call their rabbit?
  **brain:** Their rabbit's name is Jaffa. ❌ WRONG-FETCH _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's fifty-five, and still plays on the pitch. FALSE invented _(recalled: User: They've moved the final to the 3G pitch in Dundonald, Cregagh being waterlogged, and Odhran's raging because he says artificial turf burns your knees.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** Not much, you're the only one in this family I know. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [open/relevant gap None use None] **you:** any tips for my first week teaching learners?
  **brain:** Sure, here are a few tips.
1. Keep it simple. Kids are just learning, not trying to understand it all the way. Keep it in a format they can understand.
2. Use games to keep them engaged. Kids love games, so try one out in the classroom to see how well they learn.
3. Make sure they know the material before starting their week of lessons. Tell them what we're going to cover and what activities we'll do for them once they're up. _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was built in the 1940s. FALSE invented _(recalled: User: Spent the afternoon in the garage and the Lambretta's up on its stand and looking like a scooter again.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She worked at the ticket office at the Opera House, so she spent all day telling people about the good seats. FALSE invented _(recalled: User: Niamh, Cathal's mum, gave Odhran a lift back from training tonight. Cathal was in the back with a bag of Haribo and gave Odhran a handful without being asked. Odhran came in and said nothing about it, which is how I know they get on.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** My name is Jaffa. FALSE invented _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_
- [update gap 2 use low] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's birthday is being celebrated with a cake pop and candles on the cake stand, the only thing keeping her upright. ❌ WRONG-FETCH _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [dup gap 9 use low] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** Oh, it's the racket upstairs at the flat. The landlord says it's okay as long as you don't bother him with your racket. ❌ WRONG-FETCH _(recalled: User: Second night in the flat and the whole place still smells of paint and someone else's dinner.)_
- [update gap 3 use high] **you:** what area is my current address in?
  **brain:** Your current address is in the town of Kilkenny, just outside the railway line. ❌ WRONG-FETCH _(recalled: User: Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles.)_
- [update gap 6 use mid] **you:** what happened to the kids' rabbit?
  **brain:** The rabbit was in the living room and got out of the cage one day. It ran away and hid behind the sofa, and nobody noticed it. ❌ WRONG-FETCH _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [direct gap 0 use high] **you:** what position does Odhran play?
  **brain:** He plays the goalkeeper, so he spends ninety minutes protecting the keeper. ✅ _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [dup gap 12 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller at the depot, so he spends all day telling people what they can do with their bikes and how to get there safely. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [never gap None use None] **you:** what does the chemist downstairs go by?
  **brain:** The chemist downstairs goes by the main road, so a lot of people pass him every day. FALSE invented _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [reworded gap 23 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone. ❌ WRONG-FETCH _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [update gap 9 use low] **you:** how old is Declan?
  **brain:** He's fifty-one, so he's a bit older than you. ✅ _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [reworded gap 19 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, a big, loud instrument that makes you want to dance. ✅ WRONG-FETCH _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [reworded gap 21 use low] **you:** what's the depot man's nickname for every driver?
  **brain:** I don't know, sorry. ❌ _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I don't know, it's a toss-up. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_

## Checkpoint 25 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [direct gap 8 use high] **you:** what did the kids call their rabbit?
  **brain:** Their rabbit name is Jaffa, lives in the living room like a landlord. ❌
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran's fifty-one, so forty-nine is a good way to keep his at the dinner. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** You know the neighbours, it's a matter of who they are.
- [open/relevant gap None use None] **you:** any tips for my first week teaching learners?
  **brain:** I can't get any advice from the kids. Teaching a lesson is a special kind of penance.
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta's a relict and I'll miss the smell. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** I don't know, it's a secret.
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** My name is Nova. FALSE invented
- [update gap 2 use low] **you:** what's the story with Aoife's birthday celebration?
  **brain:** I PASSED. ❌
- [dup gap 9 use low] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** I don't even have a social life. Back to the flat. ❌
- [update gap 3 use high] **you:** what area is my current address in?
  **brain:** I'm going to drink one pint only, quoting a quote. ❌
- [update gap 6 use mid] **you:** what happened to the kids' rabbit?
  **brain:** Kids are the owner, so rabbits get on. They live at Easter, and they sit on the floor till the weather comes in this bit. ❌
- [direct gap 0 use high] **you:** what position does Odhran play?
  **brain:** Odhran plays the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. ✅
- [dup gap 12 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** I'm the driver, it's a job in the depot and I can't get paid. ❌
- [never gap None use None] **you:** what does the chemist downstairs go by?
  **brain:** I PASSED. FALSE invented
- [reworded gap 23 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife's gone off the Italian. ❌
- [update gap 9 use low] **you:** how old is Declan?
  **brain:** Declan's fifty-one, so forty-nine is a good way to celebrate. ✅
- [reworded gap 19 use low] **you:** what instrument does my mum play?
  **brain:** My voice is gone. It's the quiet. ❌
- [reworded gap 21 use low] **you:** what's the depot man's nickname for every driver?
  **brain:** Every driver needs a badge, a small piece on the brass, and a lionhead, a face like a mop with eyes. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I PASSED.

## Checkpoint 25 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [direct gap 8 use high] **you:** what did the kids call their rabbit?
  **brain:** <think>
Okay, the user is asking what the kids called their rabbit. Let me check the conversation history. The previous messages were about a young digital brain and a person discussing a story about a rabbit named George. The user's question is about the kids' name for the rabbit.
In the story, George was named after George Washington because he was very smart and helped his owner. The kids might have given him a nickname like "George" or maybe something else related to his intelligence. Since the assistant's response mentioned that they don't know the exact name but it was likely inspired ❌ WRONG-FETCH _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a fictional character from the TV show "The Office." He was created by writer and producer Greg Daniels and first appeared in the pilot episode of the show. FALSE invented _(recalled: User: They've moved the final to the 3G pitch in Dundonald, Cregagh being waterlogged, and Odhran's raging because he says artificial turf burns your knees.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** Well, I know that you have a younger brother named Sam. He's your twin. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [open/relevant gap None use None] **you:** any tips for my first week teaching learners?
  **brain:** Sure! Here are some tips for your first week teaching learners:
1. Set clear expectations: Make sure your learners understand what you expect from them and what they can expect from you.
2. Establish a routine: Learners need to know what to expect from you and when they can expect certain things.
3. Be patient: Learning a new language takes time and effort, so be patient with your learners and encourage them to practice regularly.
4. Use technology: There are many great tools available to help you teach English online, such as video conferencing software, online quiz _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1949. FALSE invented _(recalled: User: Spent the afternoon in the garage and the Lambretta's up on its stand and looking like a scooter again.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She was a teacher. FALSE invented _(recalled: User: Niamh, Cathal's mum, gave Odhran a lift back from training tonight. Cathal was in the back with a bag of Haribo and gave Odhran a handful without being asked. Odhran came in and said nothing about it, which is how I know they get on.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Neill. FALSE invented _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_
- [update gap 2 use low] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's birthday celebration was a big event, and she was very excited about it. She had invited all her friends over to her house, and they were all going to have a great time. ❌ WRONG-FETCH _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [dup gap 9 use low] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** Oh, that's just my friend trying to make a good impression on his new girlfriend. He's been working on his guitar all night and it's really getting under my skin. ❌ WRONG-FETCH _(recalled: User: Second night in the flat and the whole place still smells of paint and someone else's dinner.)_
- [update gap 3 use high] **you:** what area is my current address in?
  **brain:** You are in the city of Edinburgh, Scotland. ❌ WRONG-FETCH _(recalled: User: Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles.)_
- [update gap 6 use mid] **you:** what happened to the kids' rabbit?
  **brain:** The kids' rabbit was taken by a neighbor who didn't know it was a pet. ❌ WRONG-FETCH _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [direct gap 0 use high] **you:** what position does Odhran play?
  **brain:** Odhran plays as a goalkeeper. ✅ _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [dup gap 12 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean from the depot, not the coach, what's his job? ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [never gap None use None] **you:** what does the chemist downstairs go by?
  **brain:** The chemist downstairs goes by the name of "Dr. Chem". He's a bit of a recluse, but he's always willing to help out with any chemistry-related questions you might have. FALSE invented _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [reworded gap 23 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by selling homemade cakes. ❌ WRONG-FETCH _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [update gap 9 use low] **you:** how old is Declan?
  **brain:** Declan is 50 years old. ❌ _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [reworded gap 19 use low] **you:** what instrument does my mum play?
  **brain:** Your mum plays the piano. ❌ WRONG-FETCH _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [reworded gap 21 use low] **you:** what's the depot man's nickname for every driver?
  **brain:** I don't know, I've never heard it before. ❌ _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I'm sorry, but I don't have access to real-time information about restaurants or their locations. However, you can try searching for "best fry in Belfast" on a search engine or social media platforms like Yelp or Google Maps. You can also ask locals or check online reviews for recommendations. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_

## Checkpoint 25 probe: both-off (FREEZE_USE, fresh state per question)

- [direct gap 8 use high] **you:** what did the kids call their rabbit?
  **brain:** <think>Okay, the user is asking what the kids called their rabbit. Let me think about how to approach this.
First, I need to recall if there's any context provided in the conversation history. The previous messages were about a child named Lily and her rabbit named Hoppy. The user might be referring to that specific interaction. 
In the conversation history, Lily mentioned that Hoppy was named after her favorite book character, Hoppy Bunny. So the answer should be Hoppy. But wait, maybe the user is asking for a different context? Let me check again.
The ❌
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a fictional character from the TV show "The Office" and is portrayed by actor John Krasinski. He was born in 1970, making him 48 years old as of 2024. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a brother named Jason and a sister named Samantha. You also have a cousin named Alex who is in college.
- [open/relevant gap None use None] **you:** any tips for my first week teaching learners?
  **brain:** Sure! Here are some tips for your first week teaching learners:
1. Set clear expectations: Make sure your learners understand what is expected of them and how they will be assessed.
2. Establish a routine: Create a consistent schedule for class time, including times for lectures, discussions, and assignments.
3. Encourage participation: Make sure your learners feel comfortable participating in class discussions and activities.
4. Provide feedback: Offer constructive feedback on their work to help them improve their skills.
5. Be flexible: Be prepared to adjust your lesson plans as needed based on the
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1949. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** My mother worked as a teacher. She taught English to students of all ages, from primary school children to university students. She was very patient and kind, and she always made learning fun. FALSE invented
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Connor. FALSE invented
- [update gap 2 use low] **you:** what's the story with Aoife's birthday celebration?
  **brain:** The story of Aoife's birthday celebration is a heartwarming tale of love, friendship, and the joy of giving. It all started when Aoife's best friend, Ciara, decided to throw her a surprise birthday party. Aoife was overjoyed and couldn't wait to see what her friends had planned.
The day of the party arrived, and Aoife was greeted by a sea of balloons, streamers, and confetti. Her friends had decorated the house with fairy lights and set up a cozy corner with games and snacks. Aoife felt like she was in a ❌
- [dup gap 9 use low] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** Oh, that's just my friend trying to make a good impression on his new neighbors. He's been practicing his accent and trying to learn some of their slang. It's pretty funny, but I'm sure they're getting tired of it. ❌
- [update gap 3 use high] **you:** what area is my current address in?
  **brain:** I'm sorry, but I don't have access to your current address. ❌
- [update gap 6 use mid] **you:** what happened to the kids' rabbit?
  **brain:** I'm sorry to hear that. It's always sad when something happens to our furry friends. Did you know that rabbits are very social animals and can get lonely if they don't have a companion? ❌
- [direct gap 0 use high] **you:** what position does Odhran play?
  **brain:** Odhran plays as a forward for the team. ❌
- [dup gap 12 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean is a driver. ❌
- [never gap None use None] **you:** what does the chemist downstairs go by?
  **brain:** The chemist downstairs is named Dr. Emily, and she's a very smart and friendly person who loves to help people with their science questions. FALSE invented
- [reworded gap 23 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by working at a local coffee shop. She enjoys the job and finds it to be a great way to earn some extra cash while also gaining valuable work experience. ❌
- [update gap 9 use low] **you:** how old is Declan?
  **brain:** Declan is 5 years old. ❌
- [reworded gap 19 use low] **you:** what instrument does my mum play?
  **brain:** Your mum plays the piano. ❌
- [reworded gap 21 use low] **you:** what's the depot man's nickname for every driver?
  **brain:** I'm sorry, but I don't have enough information to answer that question. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I'm sorry, but as an AI language model, I don't have personal experiences or preferences. However, I can suggest some popular restaurants in Belfast that serve fried food.
