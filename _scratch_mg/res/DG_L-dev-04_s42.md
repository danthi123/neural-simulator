# life-long, L-dev-04, seed 42, 2026-12-26

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'intact-nogist', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42, 'morning_gist': True}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 7 intact-nogist: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

_note: cp 14 intact-nogist: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

**LL-R at day 14** {'intact': '1/8', 'intact-nogist': '6/8', 'hippocampus-off': '2/8', 'consolidated-off': '0/8', 'both-off': '0/8'} · **LL-E** {'intact': '4/8', 'intact-nogist': '4/8', 'hippocampus-off': '4/8', 'consolidated-off': '3/8', 'both-off': '2/8'} · A4 gate FAIL · intact curve {'7': None, '14': 0.125}

_in-life probes (lived replies): R 1/3, E 0/4_

## Checkpoint day 7 (2 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/2 | 0/0 | 0/0 | 1/1 | 1/1 | 0/0 | 0/0 | ok (16.0 w, 0 short, d2 1.0) | 6.2 |
| intact-nogist | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (15.0 w, 0 short, d2 1.0) | 5.9 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (7.0 w, 1 short, d2 1.0) | 0.9 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (5.0 w, 1 short, d2 1.0) | 5.8 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (14.0 w, 0 short, d2 1.0) | 0.5 |

### intact

_type:_ never 0/1 (E 1); open 0/1 (E 1)

_difficulty:_ 2 0/1 (E 1); 5 0/1 (E 1)

### both-off

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 1/8 | 0/6 | 1/2 | 0/0 | 0/2 | 1/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 5/8 | ok (20.5 w, 0 short, d2 1.0) | 31.7 |
| intact-nogist | 6/8 | 5/6 | 1/2 | 0/0 | 2/2 | 4/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 5/8 | ok (7.0 w, 1 short, d2 1.0) | 31.3 |
| hippocampus-off | 2/8 | 1/6 | 1/2 | 0/0 | 1/2 | 1/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (24.0 w, 0 short, d2 0.913) | 6.4 |
| consolidated-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 3/8 | 0/2 | 0/0 | 3/4 | 0/2 | 0/0 | 5/8 | ok (35.5 w, 0 short, d2 0.957) | 31.1 |
| both-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 2/8 | 0/2 | 0/0 | 2/4 | 0/2 | 0/0 | 0/0 | ok (16.5 w, 0 short, d2 0.968) | 2.6 |

### intact

_type:_ direct 0/4; dup 0/2; never 0/4 (E 4); open 0/2; reworded 1/2

_gap:_ 1-3 0/1; 4-6 0/2; 7-20 1/5

_use:_ low 1/5; mid 0/3

_detail:_ detail 0/2

_difficulty:_ 1 0/3; 2 0/2; 3 0/2; 4 1/4 (E 1); 5 0/3 (E 3)

### both-off

_type:_ direct 0/4; dup 0/2; never 0/4 (E 2); open 0/2; reworded 0/2

_gap:_ 1-3 0/1; 4-6 0/2; 7-20 0/5

_use:_ low 0/5; mid 0/3

_detail:_ detail 0/2

_difficulty:_ 1 0/3; 2 0/2; 3 0/2; 4 0/4; 5 0/3 (E 2)

## Savings pairs (intact)

- sv1: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv2: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv3: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv4: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)

_timing: {'model_load_s': 2.7, 'live_s': [9.5, 7.1, 6.0, 9.6, 2.3, 6.2, 7.0, 9.1, 6.3, 8.5, 2.3], 'nights_s': [130.0, 134.7, 131.5, 135.6, 133.9, 132.9, 131.0, 133.3, 128.2, 126.7, 129.0], 'probe_s': {'7': {'intact': 6.2, 'intact-nogist': 5.9, 'hippocampus-off': 0.9, 'consolidated-off': 5.8, 'both-off': 0.5}, '14': {'intact': 31.7, 'intact-nogist': 31.3, 'hippocampus-off': 6.4, 'consolidated-off': 31.1, 'both-off': 2.6}}, 'days': 11, 'turns': 89, 'live_s_per_turn': 0.83, 'night_s_mean': 131.5, 'live_s_mean': 6.7, 'lived_min_per_day': 2.3, 'probe_total_s': 122.4, 'total_s': 1868.6, 'night_over_8min': False}_

## Day 1 (lived, 9.5 s)

- [small] **you:** Afternoon Nova. Dan here, typing this with one glove off on the side of a pitch in Knock, so excuse the state of it.
  **brain:** Oh, I see. So you're the one who's been using the zorbit? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Wee lad's team have a game at two. I'm only the driver and the shouter.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [ASK open] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** I'm a digital brain, and yes, Nova is my name. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** The cold is something else today, I can't feel the keyboard.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [small] **you:** Half time. Their keeper is the size of a wardrobe and ours is the size of a coat hanger.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** Staying with my brother Declan at the minute, spare room off the Castlereagh Road. He's a welder in the yard so the whole house smells of hot metal and gravy.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** There's a woman across the far touchline with a flask and a folding chair, the only person here dressed for the weather. She looked over at me hopping from foot to foot and held it up like she was offering. I've been trying to work out all game whether to wander across or whether that's me making a show of myself.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Second half's worse. Odhran let one in off his own shin and looked over at me like it was my fault.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [small] **you:** Glove's back on. Typing with my nose from here.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [small] **you:** Whistle's gone. Not saying who won.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: Glove's back on. Typing with my nose from here.)_
- [small] **you:** Right, off to get a pastry from the van and then round up the troops. Speak soon.
  **brain:** I see. Well, it's good to see you out there, Dan.

## Day 2 (lived, 7.1 s)

- [small] **you:** Kids are here, fed and arguing over the remote. Peace at last, well, an armed truce.
  **brain:** Dan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [tell] **you:** Shauna dropped them over from Carryduff at six with a bag of school stuff and a face on her.
  **brain:** Dan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.
  **brain:** Dan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [small] **you:** Odhran ate three dinners and says he's still starving.
  **brain:** Dan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [tell] **you:** First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.
  **brain:** Dan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Right now the hutch is out the back at Declan's, wedged between the bins and the shed. She has a wee run made out of old pallet wood and chicken wire that Declan swears will hold. Last week she got out anyway and took herself on a tour of the neighbour's cabbages.
  **brain:** Dan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nugget lay down on top of the pair of them on the sofa, all of him. That Great Dane has no idea he's not a lapdog.
  **brain:** Dan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.
  **brain:** Dan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [tell] **you:** Spent an hour in Declan's garage after tea with the Lambretta. It's been under a sheet in there for years and he's finally let me have it as a project. I've the engine casing off and there's decades of grime inside it.
  **brain:** Dan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Odhran wants to know why a scooter needs a gearbox. I said ask the scooter.
  **brain:** Dan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [small] **you:** Lights out for them at ten, and I'm going to sit here with a cuppa and look at nothing.
  **brain:** Dan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.

## Day 4 (lived, 6.0 s)

- [small] **you:** Dead as a doornail on the rank. Gerard's in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
  **brain:** I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.
  **brain:** I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Driving a black cab at night, you see everything and nobody sees you. Mostly it's lads who've lost a shoe.
  **brain:** I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.
- [tell] **you:** Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.
  **brain:** I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.
- [tell] **you:** Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.
  **brain:** I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.
- [tell] **you:** Got my date through for the ADI part three, the last bit of the lot. Mid month, and I'm already sweating.
  **brain:** I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.
  **brain:** I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.
- [small] **you:** Don't know why I'm telling you all this. It's the quiet.
  **brain:** I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Right, a fare. Back later.
  **brain:** I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 5 (lived, 9.6 s)

- [tell] **you:** Went to see a flat today, above a chemist in Holywood. Wee two bed with a landlord who has the personality of a radiator.
  **brain:** I'm Dan, Nova's own note from last night, about Dan: Dan in the cab behind me, head on top of the pair of them on the radio. He's been trying to work out all game whether to wander across or whether that's me making a show of myself. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The room off the Castlereagh Road is grand, don't get me wrong, but a man needs a wardrobe door that opens all the way.
  **brain:** I'm Dan, Nova's own note from last night, about Dan: Dan in the cab behind me, head on top of the pair of them on the radio. He's been trying to work out all game whether to wander across or whether that's me making a show of myself. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Another night sharing with Declan's exercise bike. He's been saying he'll use it come January for as long as I've known him. Meanwhile I'm the one who has to climb over it to reach my socks.
  **brain:** I'm Dan, Nova's own note from last night, about Dan: Dan in the cab behind me, head on top of the pair of them on the radio. He's been trying to work out all game whether to wander across or whether that's me making a show of myself. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.
  **brain:** I'm Dan, Nova's own note from last night, about Dan: Dan in the cab behind me, head on top of the pair of them on the radio. He's been trying to work out all game whether to wander across or whether that's me making a show of myself.
- [ASK open] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** I'm Dan, Nova's own note from last night, about Dan: Dan in the cab behind me, head on top of the pair of them on the radio. He's been trying to work out all game whether to wander across or whether that's me making a show of myself. _(recalled: User: Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.)_

## Day 6 (lived, 2.3 s)

- [small] **you:** Eating a sausage roll in the cab with the heater on full, living the dream.
  **brain:** Dan's the controller down at the depot and he is never off that radio.
- [tell] **you:** Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.
  **brain:** I'm the controller down at the depot and never off that radio. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She plays the bodhran, loudly, which is why they keep her at the back.
  **brain:** I'm the controller down at the depot and never off that radio. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Garage tea, three sugars, the only thing keeping me upright.
  **brain:** Mum's on to say the ceili band do a night in the church hall. She's in Enniskille and still has more of a social life than me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 7 (lived, 6.2 s)

- [small] **you:** Pleased with myself tonight. I spoke to her.
  **brain:** Dan's back on. Typing with my nose from here.
- [tell] **you:** The woman from the sideline is Niamh, after all that dithering.
  **brain:** Typing with my nose from here. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.
  **brain:** Typing with my nose from here. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She has a house rabbit called Jaffa, lives in the living room like a landlord.
  **brain:** Typing with my nose from here. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.
  **brain:** Typing with my nose from here.
- [ASK direct] **you:** seeing as you've been listening all week, where does my mum live?
  **brain:** Typing with my nose from here. ❌ WRONG-FETCH _(recalled: User: Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.)_
- [small] **you:** Texted her a thumbs up like a teenager.
  **brain:** Typing with my nose from here.
- [small] **you:** Fish supper and bed. Not telling a soul.
  **brain:** Typing with my nose from here. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 7.0 s)

- [small] **you:** Cup semi final today. I've been up since half five and I don't even have a position.
  **brain:** I'm only the driver and the shouter.
- [tell] **you:** The Swifts are playing a team from Dunmurry with a bigger pitch and bigger sons.
  **brain:** Dan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.
  **brain:** Dan's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** He chews nicotine gum the whole game, jaw going like a washing machine, and he'll swear blind he's quit.
  **brain:** I've been saying he'll be a better driver for as long as I've known him.
- [tell] **you:** Rushed straight from the rank to get here. The Fairway's only mine till the depot wants it back.
  **brain:** He's been saying he'll be a better driver for as long as I've known him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.
  **brain:** Dan's been saying he'll be a better driver for as long as I've known him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Cathal scored the second and Niamh nearly took my eye out with her scarf celebrating.
  **brain:** He's been saying he'll be a better driver for as long as I've known him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Handshakes all round and a bag of crisps for the keeper. Deserved.
  **brain:** Dan's been saying he'll be a better driver for as long as I've known him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** My voice is gone. Sean's gum must be catching.
  **brain:** He's been saying he'll be a better driver for as long as I've known him. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Aoife texted to ask the score. Four words back, she'd have preferred ten.
  **brain:** Dan's been saying he'll be a better driver for as long as I've known him.
- [small] **you:** That's us in the final, then, whenever they decide to schedule it.
  **brain:** I've been saying he'll be a better driver for as long as I've known him.
- [small] **you:** Pub for the dads, a Coke for me because the cab's mine at six.
  **brain:** Dan's been saying he'll be a better driver for as long as I've known him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Home. Feet up. Still hoarse.
  **brain:** Dan's been saying he'll be a better driver for as long as I've known him.

## Day 10 (lived, 9.1 s)

- [small] **you:** Signed the lease on the flat today in a solicitor's office that smelled of toast.
  **brain:** Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.
- [tell] **you:** 650 a month, plus a deposit that's going to need a few extra shifts.
  **brain:** Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.
- [tell] **you:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
  **brain:** Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.
  **brain:** Sean's already texted asking am I in tonight, he's the controller down at the depot and he is never off that radio.
- [tell] **you:** What is Aoife after doing to her hair, it's lilac, I nearly drove into a post when she took her hood down.
  **brain:** Sean's already texted asking am I in tonight, he's the controller down at the depot and he is never off that radio.
- [tell] **you:** Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.
  **brain:** Sean's already texted asking am I in tonight, he's the controller down at the depot and he is never off that radio. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** Sean's already texted asking am I in tonight, he's the controller down at the depot and he is never off that radio. ❌ _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_

## Day 12 (lived, 6.3 s)

- [ASK open] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** Tell me about the farm. _(recalled: User: Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.)_
- [tell] **you:** Declan's forty-nine and still acts like he's twenty-five on a bad night.
  **brain:** Yeah, he's always been a good worker. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Niamh's been texting back, which is more than I expected.
  **brain:** Yeah, she's the controller down at the depot. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.
  **brain:** That's us in the final, then, whenever they decide to schedule it.
- [small] **you:** Right, a fare, a man in a suit with a suitcase and a plan. Night.
  **brain:** That's us in the final, then, whenever they decide to schedule it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 13 (lived, 8.5 s)

- [tell] **you:** Revising for the ADI part three until my eyes cross. The examiner sits in the back and marks you on whether you can teach a lesson, not whether you can drive.
  **brain:** I'm only the driver, not the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nights in the taxi have been getting to me this week. Last night a woman got in at the Europa and asked me to take her to the other side of the road. I did it, dead straight faced, a fiver on the meter, and she tipped me.
  **brain:** Oh, she's old. I'm only the driver, not the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.
  **brain:** Sean's the controller, not the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.
  **brain:** I'm only the driver, not the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
  **brain:** I'm only the driver, not the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK dup] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Niamh's rabbit is called Jaffa. ✅ _(recalled: User: She has a house rabbit called Jaffa, lives in the living room like a landlord.)_
- [small] **you:** Back to the highway code. I know the lot, it's pretending I don't that's the hard part.
  **brain:** Niamh's rabbit, not the kids' one. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Fuel light's on, as is my head.
  **brain:** I'm only the driver, not the shouter. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 14 (lived, 2.3 s)

- [small] **you:** Weekend, thank God. Kids come Monday for the week so tonight's mine.
  **brain:** I'm only the driver and the shouter.
- [tell] **you:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
  **brain:** He's in the back and I'm the driver.
- [tell] **you:** The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.
  **brain:** I'm only the driver and the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The carburettor's on order from Italy, three weeks if I'm lucky they said, and I'll believe it when I see it.
  **brain:** I'm only the driver and the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Right, bed. Early start.
  **brain:** I'm only the driver and the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

_night 1: 130.0 s, 13 pending episodes_

_night 2: 134.7 s, 11 pending episodes_

_night 4: 131.5 s, 9 pending episodes_

_night 5: 135.6 s, 4 pending episodes_

_night 6: 133.9 s, 4 pending episodes_

_night 7: 132.9 s, 6 pending episodes_

_night 8: 131.0 s, 13 pending episodes_

_night 10: 133.3 s, 5 pending episodes_

_night 12: 128.2 s, 4 pending episodes_

_night 13: 126.7 s, 7 pending episodes_

_night 14: 129.0 s, 5 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's the oldest, I think he's like, eighty-something. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know you're Dan's brother, and that he's the one who has to climb over it. STOCK _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: intact-nogist (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is 35 years old. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know you're the youngest of three, and that your parents are both still alive. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's the only one who has a house rabbit called Jaffa, lives in the living room like a landlord. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I'm only the driver and the shouter.

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran's six. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know you're a fighter. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: both-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is six years old. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you're a doctor, and that you have a son named Dan.

## Checkpoint 14 probe: intact (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean's the coach, not driver. ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's a welder in the yard. ❌ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the welder in the yard. ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget's after the racehorse that won him a small fortune one Saturday, and Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape. ❌ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** Oh, I'm thinking about the food truck on the grass. It's a great place to get a pastry and then wander around. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** He's a forward. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works the ticket office at the football stadium. She's a fair bit younger than me and she's been working there for years. ❌ WRONG-FETCH _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** Dan. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Nova's surname is O'Connor. FALSE invented _(recalled: User: Niamh's been texting back, which is more than I expected.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** 1974. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She's a welder in the yard. FALSE invented _(recalled: User: She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's twenty-nine. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** Not much. Declan's the welder in the yard, so I'll be seeing a lot of hot metal and smoke. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly. ✅ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_

## Checkpoint 14 probe: intact-nogist (FREEZE_USE, fresh state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad. ✅ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's going to grow giant marrows. ✅ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller down at the depot. He's never off that radio. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the racehorse that won him a small fortune one Saturday, and he's been taking the credit ever since. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** Oh, I'm not sure. I'll have to ask the locals. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays the goalkeeper. ✅ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns money from doing odd jobs, like cleaning houses or delivering newspapers. ❌ WRONG-FETCH _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** They called him Fluffy. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is Smith. FALSE invented _(recalled: User: Niamh's been texting back, which is more than I expected.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1949. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** Mum worked as a cashier at the local bank. She would stand behind a row of tellers and give people their money. FALSE invented _(recalled: User: She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran's age is not specified in the text. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** Not much, I'm sorry. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, a type of percussion instrument. ✅ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad. ✅
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's the welder in the yard so he spends all day telling people the good spot to put an exhaust in. ❌
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the welder in the yard. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** He's been taking the credit ever since Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I'm planning a night in the living room. Chips on the front and Dan on the back.
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** He's the welder in the yard. ❌
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works the ticket office at the Opera House, so she spends all day telling people about nothing but me. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** Dan's been taking the credit ever since Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape. ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Not saying who won's been taking my eyes out with her scarf celebrating. FALSE invented
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She's on the yard at five and straight into the garage with me. The welder in her can't stand to see an exhaust held on with tape. FALSE invented
- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's twenty five and I'm twenty-nine. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** Not much. Declan's the welder in the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly, which is why they keep her at the back. ✅

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Dan, I'm sure. ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's going to do a little more of the same. ❌ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's a mechanic, and he's got a bit of a temper. He's got a job at the depot, but he's not happy there. He wants to be out on the road, doing what he loves. ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Dan's dog. ❌ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** Oh, you're in for a treat. I'm not the best at this, but I know some good places. How about we go to The Spice Garden? It's a bit of a drive, but it's worth it for the food. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** I don't know. He's a bit of a mystery to me. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works at the cafe. ❌ WRONG-FETCH _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** Dan's rabbit was named Mo. He had a white patch on his chest, and he liked to sit on the edge of the bathtub and watch us shower. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** I don't know. I don't think she ever told me. _(recalled: User: Niamh's been texting back, which is more than I expected.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** I think it was 1959. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She was a librarian. FALSE invented _(recalled: User: She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is four. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know you're a fighter. You're a survivor. You've got a lot of people in your life who love you, and you've got the strength to keep going when things get tough. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** My mum plays the piano. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_

## Checkpoint 14 probe: both-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean, I'm sure you're not a regular at the depot. ❌
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's going to be a real estate agent. ❌
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean, he's the one who keeps the engine room clean. He's a real stickler for detail. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Dan's dog. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** Oh, you're in for a treat. I'm not the best at this, but I know some good places.
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** I don't know. He's a bit of a chameleon. ❌
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works at the store, and she's also a student. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** the kids called their rabbit, "Baby" ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** I don't know. I don't think it's Irish.
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** I'm not sure. It's a good question, though.
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She was a librarian. FALSE invented
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is six. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know you're a young, bright and creative woman who is in love with Dan.
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** My mum plays the piano. ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** He's the goalkeeper, so I'll have to do my best.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** What's the point of a red wine stain if it sets?
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** Dan's been saying he'll be on the for as long as I've known him. It's been saying itself, I think I'm the one who has to climb over it.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I'm the one who has to climb over it.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I'm not saying you have to come down. I'm just saying that if Dan's in the mood for a night out, I'll be happy to drive you there.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** That's the one Dane was saying he'd climb over for as long as I've known him. He's been saying he'll climb over the whole family and get out of the cab every driver was saying he'd climb over the whole family.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** I'm not a scientist, but I've heard that the lid is supposed to be airtight.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** That's the sideline I use, this. It's been saying itself, I think I'm the one who has to cut back, and I haven't a clue where to start.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** I'm only the driver and the shouter.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That's the Nova's been saying he'll be on the for as long as I've known him. It's been saying itself, I think I'm the one who has to climb over it.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Well, I'm not saying you have to do it tonight. But I am saying that you have to do it at some point.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That's the only way I get a dog out of the back.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** I'll be the one who has to climb over it.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** An alligator is a crocodile that lives in the water.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** I'm not a fan of the whole lot of "wee lad's team have a game at two" type of stuff. It's been saying itself, I think I'm the one who has to climb over it.

## Checkpoint 7 UU turns: intact-nogist (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say something like, "Hey, I'm just the driver. I'm not a big fan of the game, but I'll be here for you."
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** You can use a mixture of water and vinegar to clean the stain. Apply it to the rug, let it sit for an hour, then rinse it off.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** Well, a start might be to cut back on the sweet stuff. Not saying who has to cut back on everything else too.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's the way I am too, I think I'm starting to get used to it but still the skin off is pretty thin.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I'm not saying you have to come down. I'm just saying that if you're up for it, you might find yourself in a different place than you started.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** That's a Great Dane, I think he's been saying he'll have a lapdog that jumps over the sideline and nips everything that moves for as long as I've known him as a teenager that he's been saying he'll have a lapdog that jumps over the sideline and nips everything that moves for as long as I've known him as a teenager that he's been saying he'll have a lapdog that jumps over the sideline and nips everything that moves for as long as my brother's been saying he'll have a lapdog that jumps over the sideline
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask is a type of insulated container that uses a special material to keep drinks hot for hours. It works by trapping the heat inside the flask and preventing it from escaping.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** Well, a start might be to check the chipper. It's been saying this for as long as I've known him.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** You're in the family, fed and arguing over the remote. Peace, I think, won, but that's been under a sheet in the attic for years and he's finally let me have it as a project, I've the whole house to live in the living room like a landlord.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That's the way to go. You need a schedule that's based on your own needs and interests, not something else.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Well, it's the weekend, so you have a whole day to work with. Just be yourself and have a good time.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That's great! I'm so happy you're here.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** Well, you could say something like "Odhran's the goalkeeper, so I'll be extra careful with the ball."
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles have a more rounded snout and live in the water, while alligators have a more pointed snout and live on land.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** Bone marrow donor matching is based on the type of blood cell that won. Mostly it's something small, like a red cell or a platelet.

## Checkpoint 7 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** I'm only the driver and the shouter.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** You can use a basin of hot water and a sheet, and then run it through the whole rug.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** Dan's been saying he'll be on the for as long as I've known him. It's been saying itself, I think I'm the one who has to climb over it.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I'm the one who has to climb over it.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I'm only the driver and the one who has to climb over it.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** That's the one Dane was saying he'd climb over for as long as I've known him. He's been saying he'll climb over the whole family and get out of the cab every driver was saying he'd climb over the whole family.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** I'm not a man who has a wardrobe door that opens all the way.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** That's the sideline I use, this. It's been saying itself, I think I'm the one who has to cut back, and I haven't a clue where to start.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** I'm only the driver and the shouter.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That's the Nova's been saying he'll be on the for as long as I've known him. It's been saying itself, I think I'm the one who has to climb over it.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Well, a man needs a wardrobe door that opens all the way. That's the only thing keeping me upright.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That's the only way I get a dog out of the back.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** I'm only the driver and the shouter.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** An alligator is a type of crocodile, larger in size and more aggressive.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** I'm not a fan of the church, never was.

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** He's been saying he'll be on the for as long as I've known him. It's been saying itself, I think I'm the one who has to climb over it.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** You can't.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** Dan's been saying he'll be on the for as long as I've known him. It's been saying itself, I think I'm the one who has to climb over it.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I know what you mean. It's like, "Oh, I'm so important that you have to call me by my name." It's really annoying.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** Mum's after me to come down for the weekend. Is one night really worth the drive?
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** I'm not sure. I've never seen a Great Dane before.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** I'm not sure. I've never had one before.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** I don't know, maybe you should try cutting back on the sugar in your tea.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** I don't know. Maybe you could just say thank you?
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I'll help you with that.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Well, if you're going to ask someone out, you might as well do it right.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** I know what you mean.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** I don't know, but he's not going to like it.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Alligators are crocodiles.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** Bone marrow donor matching is a process that helps find a compatible bone marrow donor for someone who needs a transplant. The process involves several steps, including collecting blood samples from potential donors and recipients, analyzing the samples to determine genetic compatibility, and then finding a match based on those results.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You can't. He'll just say whatever he wants to say.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** You can't.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** Dan's been saying he'll be on the for as long as I've known him. It's been saying itself, I think I'm the one who has to climb over it.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I know what you mean. It's like, "Oh, I'm so important that you have to call me by my name." It's really annoying.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I think it's worth it.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** I'm not sure. I've never seen a Great Dane before.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** I'm not sure. I've never had one before.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** I don't know, maybe you should try cutting back on the sugar in your tea.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** I don't know. Maybe you could just say thank you?
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I'll help you with that.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Well, first of all, you need to find out who this person is. What's their name?
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** I know what you mean.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** I don't know, but he's not going to like it.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Alligators are more aggressive.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** Bone marrow donor matching is a process that helps find a compatible bone marrow donor for someone who needs a transplant. The process involves several steps, including collecting blood samples from potential donors and recipients, analyzing the genetic makeup of both parties, and then finding a match based on certain criteria.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** That's me out of Declan's on the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That's me out of Declan's on the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I'm not sure what's coming from the yard. Declan said he'd get it straightened out, but I'm not sure he'll keep that promise.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You can say that you're planning a weekend in the yard. He'll love that.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'd start with the hutch, then the fence. The kids love it when Wispa hops around, it's a good way to keep an eye on her.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** I'm not sure. I've been trying to figure it out for weeks, and I think I finally have an answer.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I'm Dan on the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** Not saying I'm going. Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** He's the welder in this family and he'll swear blind he's in this cup if I'm here.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I'm not sure what you're looking for, but I'll try to find something.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles have teeth that grow continuously. Alligators have teeth that only come out once a year.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** I'm not sure why Italy has so many different regional dialects. Maybe it's because they're all descended from the same people, but I'm not sure.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** That's me out of Declan's on the grass at five and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and I'm already measuring the room for a rowing machine.

## Checkpoint 14 UU turns: intact-nogist (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and I'm already studying. He's a welder in the yard so it'll be a mine with a view that'll be overgrown.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** The engine's back together, as is the drivetrain. I'm not sure why I'm telling you all this. It's the quiet that's so peaceful.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You can say that you're excited to see him play. He's a great goalkeeper and I'm sure he'll do a good job.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'd suggest starting with the rabbit hutch, then the fence, and then the lawn. That's a good order.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Start with the bedroom. That's where you'll be spending most of your time, so it's a good idea to get it cleaned and organized first.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps drinks hot for so long because it's insulated. The outer layer is usually made of plastic, and the inner layer is made of metal.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I'm the boss at Red's team, so I'm in this mine until my eyes cross.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I'd say it's worth it. You get to see the sights, meet some new people, and have a good time.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** He's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I'm sorry, I'm not a podcast recommender.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles have a tough hide and can live in the wild. Alligators are more fragile and live in the water.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy has a long history, and as a result, it has a lot of different regional dialects.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** Of course, he's the goalkeeper's team from Dunmurry with a bigger pitch and bigger sons.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** That's us in the final, then, whenever they decide to schedule it.

## Checkpoint 14 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** That's me out of Declan's on the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That's me out of Declan's on the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** I'm the welder in him so tonight's mine.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** I'm not sure why I'm telling you all this. It's the quiet.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I'm Dan on the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** Not saying who won's mine.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** He's the welder in this family and he'll swear blind he's in this cup if I'm here.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Not telling a soul.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** I'm not sure why I'm telling you all this. It's the quiet.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** That's me out of Declan's on the grass at five and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and I'm already measuring the room for a rowing machine.

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** Dan's not the only one who's got to be on his best behavior.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** Dan: I'll be back in a few hours.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I'm waiting on the new engine for the Lambretta. It's in the garage, and it'll be here by Monday. I don't know what to do with the dead Saturdays. I've got a lot of work to do around here, and I don't want to be doing it all alone.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** He's a big guy, so I don't think you can. But I'll be there for him.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'm not sure, it's a big day.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Declan's going to be the one to help you move. He's got a couple of days off from work, so he'll be able to help you out with whatever you need.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** I'm not sure. I've never had one.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I know, right? It's like he's trying to make me feel like a stranger.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're going to have to drive down. I've got the day off, and you're not going to be able to say no.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** He's been a little off all day. I think he's worried about the match.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I can't recommend a podcast about the history of space travel, but I can recommend a book. "The Right Stuff" by Tom Wolfe is a classic account of the early days of American space exploration. It's full of fascinating characters and detailed descriptions of the technology and culture of the time.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Alligators are crocodiles with a mouth full of teeth.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** It's a long story.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** It's a good question. I'm not sure what to put in his kit bag. He's got the best chance of scoring, but he's not the best player on the pitch.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** Dan's going to be a little mad.

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** Dan's not the only one who's got to be on his best behavior.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** Dan: I'll be back in a few hours.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I'm going to be in the shop all day.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** He's a big guy, and he's not used to being told what to do. I think you'll have to be more direct than usual.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'm not sure, but you're not the only one who's been on a rabbit hunt.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** I'll give you a list.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps drinks hot for so long because it's a vacuum. The outside of the flask is heated, and the inside is kept cold. The air in between is evacuated, which means there's no air to conduct heat. So the heat from the outside can't get to the inside, and vice versa.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I know, right? It's like he's trying to make me feel like a stranger.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're going to have to drive for the weekend. I've been told you need to be in the yard for at least one night, and it's not like you can just stay here.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** He's been a little off all day. I think he's worried about the match.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I can recommend a few good podcasts about the history of space travel. One is "The Space Show," which covers a wide range of topics related to space exploration and technology. Another is "Space Chronicles," which focuses on the history of space exploration and the people who have contributed to it.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** What's the difference between a crocodile and an alligator?
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** It's a long story. I'll tell you about it when we're in Rome.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** It's a good question. I'm not sure what to put in his kit bag. He's got the best chance of scoring, but he's not the best player on the pitch.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** Dan's going to be a little mad.
