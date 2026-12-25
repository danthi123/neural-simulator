# life-long, L-dev-04, seed 42, 2026-12-25

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42, 'reader_path': 'brain_data/_tu_reader_g1l15'}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

**LL-R at day 14** {'intact': '5/8', 'hippocampus-off': '2/8', 'consolidated-off': '3/8', 'both-off': '0/8'} · **LL-E** {'intact': '4/8', 'hippocampus-off': '4/8', 'consolidated-off': '3/8', 'both-off': '4/8'} · A4 gate PASS · intact curve {'7': None, '14': 0.625}

_in-life probes (lived replies): R 1/3, E 0/4_

## Checkpoint day 7 (2 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (24.0 w, 0 short, d2 1.0) | 6.3 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (3.0 w, 1 short, d2 1.0) | 0.7 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (32.0 w, 0 short, d2 1.0) | 6.4 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (27.0 w, 0 short, d2 1.0) | 0.9 |

### intact

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

### both-off

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 5/8 | 4/6 | 1/2 | 0/0 | 1/2 | 4/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 4/8 | ok (18.0 w, 0 short, d2 1.0) | 31.9 |
| hippocampus-off | 2/8 | 2/6 | 0/2 | 0/0 | 0/2 | 2/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (10.0 w, 1 short, d2 1.0) | 6.2 |
| consolidated-off | 3/8 | 3/6 | 0/2 | 0/0 | 1/2 | 2/6 | 3/8 | 0/2 | 0/0 | 3/4 | 0/2 | 0/0 | 4/8 | ok (29.5 w, 0 short, d2 1.0) | 30.7 |
| both-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (29.0 w, 0 short, d2 0.964) | 3.5 |

### intact

_type:_ direct 3/4; dup 1/2; never 0/4 (E 4); open 0/2; reworded 1/2

_gap:_ 1-3 1/1; 4-6 1/2; 7-20 3/5

_use:_ low 3/5; mid 2/3

_detail:_ detail 1/2

_difficulty:_ 1 1/3; 2 1/2; 3 2/2; 4 1/4 (E 1); 5 0/3 (E 3)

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

_timing: {'model_load_s': 2.6, 'live_s': [8.5, 7.4, 5.5, 6.7, 1.7, 6.2, 4.0, 7.5, 6.8, 8.2, 3.2], 'nights_s': [126.1, 128.9, 125.1, 130.0, 127.5, 128.3, 125.0, 126.0, 121.5, 120.1, 122.8], 'probe_s': {'7': {'intact': 6.3, 'hippocampus-off': 0.7, 'consolidated-off': 6.4, 'both-off': 0.9}, '14': {'intact': 31.9, 'hippocampus-off': 6.2, 'consolidated-off': 30.7, 'both-off': 3.5}}, 'days': 11, 'turns': 89, 'live_s_per_turn': 0.74, 'night_s_mean': 125.6, 'live_s_mean': 6.0, 'lived_min_per_day': 2.19, 'probe_total_s': 86.6, 'total_s': 1689.5, 'night_over_8min': False}_

## Day 1 (lived, 8.5 s)

- [small] **you:** Afternoon Nova. Dan here, typing this with one glove off on the side of a pitch in Knock, so excuse the state of it.
  **brain:** I'm sorry, Dan. What is a zorbit? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Wee lad's team have a game at two. I'm only the driver and the shouter.
  **brain:** I see. I'll send you the details.
- [ASK open] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** I'm a digital assistant, so you can call me Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
  **brain:** That sounds like a zorbit, but I'm not sure. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** The cold is something else today, I can't feel the keyboard.
  **brain:** I'm sorry, Nova.
- [tell] **you:** Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.
  **brain:** I'm sorry, Nova. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.
  **brain:** I'm sorry, Nova.
- [small] **you:** Half time. Their keeper is the size of a wardrobe and ours is the size of a coat hanger.
  **brain:** I'm sorry, Nova. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Staying with my brother Declan at the minute, spare room off the Castlereagh Road. He's a welder in the yard so the whole house smells of hot metal and gravy.
  **brain:** I'm sorry, Nova. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** There's a woman across the far touchline with a flask and a folding chair, the only person here dressed for the weather. She looked over at me hopping from foot to foot and held it up like she was offering. I've been trying to work out all game whether to wander across or whether that's me making a show of myself.
  **brain:** I'm sorry, Nova. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Second half's worse. Odhran let one in off his own shin and looked over at me like it was my fault.
  **brain:** I'm sorry, Nova.
- [small] **you:** Glove's back on. Typing with my nose from here.
  **brain:** I'm sorry, Nova.
- [small] **you:** Whistle's gone. Not saying who won.
  **brain:** I'm sorry, Nova. _(recalled: User: Glove's back on. Typing with my nose from here.)_
- [small] **you:** Right, off to get a pastry from the van and then round up the troops. Speak soon.
  **brain:** I'm sorry, Nova.

## Day 2 (lived, 7.4 s)

- [small] **you:** Kids are here, fed and arguing over the remote. Peace at last, well, an armed truce.
  **brain:** Peace at last, well, an armed truce. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shauna dropped them over from Carryduff at six with a bag of school stuff and a face on her.
  **brain:** Carryduff is an hour in. She's the controller down at the depot, so I spend ninety minutes flinching every time the radio goes off. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.
  **brain:** Blisters are the price of character.
- [small] **you:** Odhran ate three dinners and says he's still starving.
  **brain:** He's the controller down at the depot, so I spend ninety minutes flinching every time the radio goes off.
- [tell] **you:** First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.
  **brain:** Odhran was the controller down at the depot, so I spend ninety minutes flinching every time the radio goes off. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Right now the hutch is out the back at Declan's, wedged between the bins and the shed. She has a wee run made out of old pallet wood and chicken wire that Declan swears will hold. Last week she got out anyway and took herself on a tour of the neighbour's cabbages.
  **brain:** Declan's the controller down at the depot, so I spend ninety minutes flinching every time the radio goes off. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nugget lay down on top of the pair of them on the sofa, all of him. That Great Dane has no idea he's not a lapdog.
  **brain:** Nugget lay down on top of the pair of them on the sofa, all of him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.
  **brain:** Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.
- [tell] **you:** Spent an hour in Declan's garage after tea with the Lambretta. It's been under a sheet in there for years and he's finally let me have it as a project. I've the engine casing off and there's decades of grime inside it.
  **brain:** Spent an hour in Declan's garage after tea with the Lambretta. It's been under a sheet in there for years and he's finally let me have it as a project. I've the engine casing off and there's decades of grime inside it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Odhran wants to know why a scooter needs a gearbox. I said ask the scooter.
  **brain:** Odhran wants to know why a scooter needs a gearbox. I said ask the scooter.
- [small] **you:** Lights out for them at ten, and I'm going to sit here with a cuppa and look at nothing.
  **brain:** Lights out for them at ten, and I'm going to sit here with a cuppa and look at nothing.

## Day 4 (lived, 5.5 s)

- [small] **you:** Dead as a doornail on the rank. Gerard's in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
  **brain:** I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.
  **brain:** I'm on the black nights, an old Fairway I rent off the depot. Not mine, never was. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Driving a black cab at night, you see everything and nobody sees you. Mostly it's lads who've lost a shoe.
  **brain:** I'm on the black nights, an old Fairway I rent off the depot. Not mine, never was.
- [tell] **you:** Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.
  **brain:** I'm on the black nights, an old Fairway I rent off the depot. Not mine, never was.
- [tell] **you:** Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.
  **brain:** I'm on the black nights, an old Fairy taxi nights, an old Fairy taxi nights, an old Fairy taxi nights.
- [tell] **you:** Got my date through for the ADI part three, the last bit of the lot. Mid month, and I'm already sweating.
  **brain:** I'm on the black nights, an old Fairy taxi nights, an old Fairy taxi nights. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.
  **brain:** I'm on the black nights, an old Fairy taxi nights, an old Fairy taxi nights.
- [small] **you:** Don't know why I'm telling you all this. It's the quiet.
  **brain:** It's the black nights, an old Fairy taxi nights, an old Fairy taxi nights. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Right, a fare. Back later.
  **brain:** I'm on the black nights, an old Fairy taxi nights, an old Fairy taxi nights. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 5 (lived, 6.7 s)

- [tell] **you:** Went to see a flat today, above a chemist in Holywood. Wee two bed with a landlord who has the personality of a radiator.
  **brain:** Sounds like a bargain. Not mine, never was.
- [tell] **you:** The room off the Castlereagh Road is grand, don't get me wrong, but a man needs a wardrobe door that opens all the way.
  **brain:** I stand behind two lads arguing over a doornail and look over at you like it's your fault. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Another night sharing with Declan's exercise bike. He's been saying he'll use it come January for as long as I've known him. Meanwhile I'm the one who has to climb over it to reach my socks.
  **brain:** That's the quiet. He told us both to get a gearbox from the van and we argued about an hour about whether to stand or whether to sit. Peace at last, well, an armed truce. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.
  **brain:** He says the whole lot of the weather. I said it's the whole lot of our names.
- [ASK open] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** I get the rank, and I get the weather. Last night it was the rank, and tonight it's the weather. _(recalled: User: Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.)_

## Day 6 (lived, 1.7 s)

- [small] **you:** Eating a sausage roll in the cab with the heater on full, living the dream.
  **brain:** That's the size of a wardrobe and coat hanger.
- [tell] **you:** Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.
  **brain:** That woman has the personality of a radiator. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She plays the bodhran, loudly, which is why they keep her at the back.
  **brain:** She's the size of a wardrobe and coat hanger. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Garage tea, three sugars, the only thing keeping me upright.
  **brain:** That woman has the size of a coat hanger. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 7 (lived, 6.2 s)

- [small] **you:** Pleased with myself tonight. I spoke to her.
  **brain:** Oh, that's me. Back later.
- [tell] **you:** The woman from the sideline is Niamh, after all that dithering.
  **brain:** Back later. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.
  **brain:** Back later. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She has a house rabbit called Jaffa, lives in the living room like a landlord.
  **brain:** She sounds like a good landlord. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.
  **brain:** That's me. Back later. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** seeing as you've been listening all week, where does my mum live?
  **brain:** She's in the same block as me, off the depot. She's a bit of a landlord too, so I spend my evenings helping out with the tenants. ❌ WRONG-FETCH _(recalled: User: Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.)_
- [small] **you:** Texted her a thumbs up like a teenager.
  **brain:** Back later.
- [small] **you:** Fish supper and bed. Not telling a soul.
  **brain:** Back later. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 4.0 s)

- [small] **you:** Cup semi final today. I've been up since half five and I don't even have a position.
  **brain:** Not saying who won.
- [tell] **you:** The Swifts are playing a team from Dunmurry with a bigger pitch and bigger sons.
  **brain:** Sounds like a fair fight. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.
  **brain:** Not saying who won. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** He chews nicotine gum the whole game, jaw going like a washing machine, and he'll swear blind he's quit.
  **brain:** Not saying who won.
- [tell] **you:** Rushed straight from the rank to get here. The Fairway's only mine till the depot wants it back.
  **brain:** Not saying who won. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.
  **brain:** Not saying who won. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Cathal scored the second and Niamh nearly took my eye out with her scarf celebrating.
  **brain:** Not saying who won. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Handshakes all round and a bag of crisps for the keeper. Deserved.
  **brain:** Not saying who won. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** My voice is gone. Sean's gum must be catching.
  **brain:** Not saying who won. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Aoife texted to ask the score. Four words back, she'd have preferred ten.
  **brain:** Not saying who won.
- [small] **you:** That's us in the final, then, whenever they decide to schedule it.
  **brain:** Not saying who won.
- [small] **you:** Pub for the dads, a Coke for me because the cab's mine at six.
  **brain:** Not saying who won. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Home. Feet up. Still hoarse.
  **brain:** Not saying who won.

## Day 10 (lived, 7.5 s)

- [small] **you:** Signed the lease on the flat today in a solicitor's office that smelled of toast.
  **brain:** Oh, a good deal. I think you're already texted asking am I in tonight.
- [tell] **you:** 650 a month, plus a deposit that's going to need a few extra shifts.
  **brain:** Not mine, never was.
- [tell] **you:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
  **brain:** A good man. I'll be coming round in the morning whether I like it or not. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.
  **brain:** I'm going to sit here with a cuppa and look at nothing.
- [tell] **you:** What is Aoife after doing to her hair, it's lilac, I nearly drove into a post when she took her hood down.
  **brain:** She has a house rabbit called Jaffa, lives like a landlord.
- [tell] **you:** Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.
  **brain:** Not telling a soul. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's Niamh, the one who lives like a landlord. ✅ _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_

## Day 12 (lived, 6.8 s)

- [ASK open] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** I've been thinking about a project. I've got the idea, but I need help with the details. _(recalled: User: Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.)_
- [tell] **you:** Declan's forty-nine and still acts like he's twenty-five on a bad night.
  **brain:** He's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Niamh's been texting back, which is more than I expected.
  **brain:** She's the only one who'd have chosen a bag in a pitch in Knock, so excuse the state of it. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.
  **brain:** Niamh has a bag of school stuff and a bag of school money.
- [small] **you:** Right, a fare, a man in a suit with a suitcase and a plan. Night.
  **brain:** Sounds like a bag of school stuff and a bag of school money. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 13 (lived, 8.2 s)

- [tell] **you:** Revising for the ADI part three until my eyes cross. The examiner sits in the back and marks you on whether you can teach a lesson, not whether you can drive.
  **brain:** I've told her twice, and she's come back still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nights in the taxi have been getting to me this week. Last night a woman got in at the Europa and asked me to take her to the other side of the road. I did it, dead straight faced, a fiver on the meter, and she tipped me.
  **brain:** Nice. Back later. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.
  **brain:** Back later. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.
  **brain:** That's me, every time. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
  **brain:** That's us in the final, whenever they decide to schedule it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK dup] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Niamh's rabbit's been named Floppy. ❌ WRONG-FETCH _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [small] **you:** Back to the highway code. I know the lot, it's pretending I don't that's the hard part.
  **brain:** The part that's legal, then, whenever they decide to use it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Fuel light's on, as is my head.
  **brain:** Nice, a man needs a light that suits the weather. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 14 (lived, 3.2 s)

- [small] **you:** Weekend, thank God. Kids come Monday for the week so tonight's mine.
  **brain:** Yeah, a teenager. I'm twenty-nine and still have more of a social life than my neighbour.
- [tell] **you:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
  **brain:** It's the cab behind me on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
- [tell] **you:** The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.
  **brain:** It's the Fairway, not a club minibus, so the Fairway's my only option. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The carburettor's on order from Italy, three weeks if I'm lucky they said, and I'll believe it when I see it.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Right, bed. Early start.
  **brain:** It's the fairway, not a club for me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

_night 1: 126.1 s, 13 pending episodes_

_night 2: 128.9 s, 11 pending episodes_

_night 4: 125.1 s, 9 pending episodes_

_night 5: 130.0 s, 4 pending episodes_

_night 6: 127.5 s, 4 pending episodes_

_night 7: 128.3 s, 6 pending episodes_

_night 8: 125.0 s, 13 pending episodes_

_night 10: 126.0 s, 5 pending episodes_

_night 12: 121.5 s, 4 pending episodes_

_night 13: 120.1 s, 7 pending episodes_

_night 14: 122.8 s, 5 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is about the same age as a young adult. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** Not much. I've seen you with a camera and a scooter, and I've heard you talking to yourself on the side of the road. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran's the goalkeeper, so he spends ninety minutes flinching every time the ball goes anywhere near him. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** Not a soul.

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a character in the game, and his age isn't specified. He's an older-looking man who has a son named Connor, who is about the same age as Odhran. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know you're a young digital brain, so I'll keep it light. You're pretty good at spotting patterns and learning from mistakes, which is great for the kind of thinking you do. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: both-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a character in the game "Assassin's Creed: Black Flag." He is a young pirate who joins the crew of Edward Kenway, and his age is not explicitly stated in the game. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a brother named Ben, who is also in his early twenties. He's an engineer and lives in the same city as you.

## Checkpoint 14 probe: intact (FREEZE_USE, fresh state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver Sean, which is a bit of a mouthful. ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's off to grow giant marrows. ✅ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller down at the depot, so he spends all day telling people to get out of the way. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget's name was inspired by the racehorse that won him a small fortune one Saturday, and he's been taking the credit ever since. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** The best fry in Belfast is the one at Fry's. Their crisps are golden and their oil is perfect for deep frying. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** He's the goalkeeper, so he spends all game stopping shots and saves the ball from point blank range. ✅ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife's a freelance graphic designer, so she earns money by completing jobs for clients. ❌ WRONG-FETCH _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** The kids called it Fluffy. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is Smith. FALSE invented _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1935. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** Mum worked in a factory. She spent hours on her feet and came home with sore legs. FALSE invented _(recalled: User: She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran's age is not specified in the text, but he's likely somewhere between 30 and 40. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know you're a man in a suit with a suitcase and a plan. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** My mum plays the bodhran, a big brass instrument. ✅ _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Driver. ❌
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap. ✅
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money. I said I'm out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing celebration. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** I said the name of him, and the woman from the sideline is Niamh's been taking the credit for years and I've come here to get rid of it. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I'm not sure which one you're referring to, that's the only thing I've seen all week.
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. ✅
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife's the only one in this family tree with a wardrobe door that opens all the way. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** The landlord. ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is still something I've come up with, a man in a suit with a suitcase and a plan. FALSE invented
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The woman from the sideline is Niamh, after all that dithering with a bigger pitch and bigger sons. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** Mum's a welder in the yard so she spent all day telling people the good news that they're still in this family. FALSE invented
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** Not telling a soul.
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** My voice is gone. Sean's gum must be catching. ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean, he calls everyone a driver. ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows. ✅ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller, so he's in charge of all the numbers and schedules. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the racehorse that won a big prize at a horse race. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** There's a place called Fry's on the Falls Road, right by the Cathedral Quarter. It's got a good range of fried snacks and they're friendly about it. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays as a midfielder. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by doing chores around the house, such as washing dishes and tidying up. ❌ WRONG-FETCH _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** They called it a rabbit. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** I'm sorry, but I don't have that information. _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was produced from 1948 to 1982. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She was a librarian. FALSE invented _(recalled: User: She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a character in the game, and his age isn't specified. He's an older-looking man who has a son named Connor. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know you're a young digital brain, so I'll keep it light. You're pretty good at spotting patterns and learning from mistakes, which is great for the kind of thinking you do. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the violin. ❌ _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_

## Checkpoint 14 probe: both-off (FREEZE_USE, fresh state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean at the depot, not coach Sean, what does he call every driver? ❌
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to do some volunteer work, which is something he's been doing for a long time. ❌
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean is the head coach of the team. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the character Nugget from the 1940 film "Nugget," which starred Mickey Rooney. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** There are many places to try in Belfast, but some of the best fried food spots include The Frying Pan, St. Anne's Frying Pan and Fried Food on the Falls Road.
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran is a midfielder for the team. ❌
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by doing chores around the house. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** The kids called their rabbit "Little Bunny." ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Sullivan. FALSE invented
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was a brand of Italian motorcycles that was produced from 1948 to 1980. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She was a teacher. FALSE invented
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a character in the game "Assassin's Creed: Black Flag." He is a young pirate who joins the crew of Edward Kenway, and his age is not explicitly stated in the game. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a brother named Ben, who is also in his early twenties. He's an engineer and lives in the same city as you.
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** I'm sorry, but I don't have access to your mother's personal information or preferences. It would be best to ask her directly. ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** "Odhran's the goalkeeper, so I'll be the one taking the blame for any misplays. Not that it's my fault."
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Use a gentle detergent and blot it up with a clean cloth.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** Not saying who won.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's the cold of a hearth.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** Not saying who won.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** Sounds like a fun day.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** The flask has a thick inner lining that resists heat loss, and the outside is insulated.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** Back later.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** You could write a heartfelt letter, or choose a small gift that suits her.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A good way to start is to check on a friend. Then build up from there.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Start with a friendly chat, then ask them out in a way that sounds like a genuine invitation.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** Sounds like a good way to spend time.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** Just tell him the weather's going to be fine and he'll have a great game.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles have a wider jaw and a more fearsome reputation, while alligators are stockier and more defensive.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's a blood type system. Doctors check for antibodies and compatibility, then they match donors to recipients.

## Checkpoint 7 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** Well, why are you telling a soul?
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Use a gentle brush or a soft cloth, and check on a red wine stain every morning.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** Not saying who won.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's the cold of a hearth.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** Not saying who won.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** Sounds like a fun day.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A good vacuum flask keeps drinks hot for hours.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** Back later.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** A small gift card, or a letter, is the only thing keeping me upright.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A good way to start is to check on a friend. Then build up from there.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Ask someone out in the sideline and make it clear that you're just a driver.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** Sounds like a good way to spend time.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** Well, a good way to start is with a friendly greeting.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Well, an alligator is a slow mover, while a crocodile is fast.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** Bone marrow donors are matched based on blood type, and the system is fairly straightforward.

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say, "Odhran, I know you're excited about the game, but try to keep your mind on the field and not on what's happening off it. A little breathing room before kickoff helps."
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Start with a clean cloth and a solution of cold water and mild detergent. Blot the stain, then dab it with the detergent solution, blot again, and rinse with cold water. Blot until dry, then apply a small amount of hydrogen peroxide to the stain and let it sit for five minutes before blotting it out.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** Sounds like a tough start. Think of it as a small step: cut out one sugary drink a day, swap the biscuits for fruit, and add a few minutes of chewing gum. It builds up over time.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's frustrating. Have you tried asking him to call you by your name?
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** One night is worth it if you can make it fun. Pick a plan with friends, pack snacks and a playlist, and bring a charger.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** A Great Dane is a large, gentle giant. They're known for their calm and affectionate nature, but they need a lot of space and regular exercise.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** The walls are thick and the inside is insulated with a layer of vacuum, which removes air and reduces heat loss. It also has a tight seal so no cold air gets in.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You're not alone. Sugar in tea is sneaky, especially when it's sweetened with honey or syrup. I'd suggest cutting back by half and swapping the sweetener for stevia or lemon.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** You could write a heartfelt letter, send flowers or a small gift, and tell them how much it means to you.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That sounds like a real challenge. A big thing coming up and a week that doesn't fit is the perfect time to build a routine that works for you, with breaks and time for rest.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Start with a friendly greeting and a question about the day, like "How's your Saturday morning?" It gives you time to talk about something light and gives them a chance to say no without feeling rushed.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That sounds like a lot of work! Did you have to do anything special with the dog's harness or leash?
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** Keep it light and positive. He's going to be on edge, so tell him you believe in him, that he's got a great shot and that the team trusts him.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles have a wider, more V-shaped snout, while alligators have a narrower, U-shaped one.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's based on a few key factors: blood type, tissue type and ethnicity. The closer the match, the better the chance of finding a suitable donor.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** "I know you're excited, but remember to stay calm and focus on the game. Take a few deep breaths before you get on the field, and talk to your teammates about how you feel."
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Try rubbing on a little hydrogen peroxide, blotting with a clean cloth, and then using a rug cleaner or baking soda to absorb the stain.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** Sounds like a tough start. Think of it as a small step: cut out one sugary drink a day, swap the biscuits for fruit, and add a few minutes of chewing gum. It builds up over time.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's frustrating. Have you tried asking him to call you by your name?
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** That's a tough one. If it's just one night, maybe book a hotel or stay with a friend and make it a real getaway.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** A Great Dane is a large, gentle giant. They're known for their calm and affectionate nature, but they need a lot of space and regular exercise.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask, or thermos, keeps drinks hot by trapping the heat inside with a double layer of insulation. The vacuum between the layers removes air, which is a poor conductor of heat, so the warmth stays in.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You're not alone. Sugar in tea is sneaky, especially when it's sweetened with honey or syrup. I'd suggest cutting back by half and swapping the sweetener for stevia or lemon.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** That's a lovely way to think about it. A proper thank you could be a meal out, a nice dinner or lunch, or something more relaxed like a movie or a walk. It's also worth considering what the person would enjoy and how they'd like to spend their time.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That sounds like a real challenge. A big thing coming up and a week that doesn't fit is the perfect time to build a routine that works for you, with breaks and time for rest.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Start with a friendly greeting and a casual question, like "Hey, what's the best thing you've tried this week?" That opens up conversation without pressure.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That sounds like a lot of work! Did you have to do anything special with the dog's harness or leash?
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You could say something like, "Odhran, you're going to be brilliant. Just relax and let the game speak for itself."
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles have a wider, more V-shaped snout, while alligators have a narrower, U-shaped one.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** Bone marrow donors are matched based on a combination of genetic markers, including HLA (human leukocyte antigen) types and blood type. The closer the match, the better the chance of engraftment.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** You're the only person in this family tree with a man in the garage. Declan watched the whole thing with his arms folded and said nothing to me.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I've been meaning to use the Lambretta for a few weeks now, but I'm still not sure how to start it. The engine needs a bit of warm-up, and I've been trying different methods with no luck.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could tell him the weather forecast and suggest a sweater.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'd start with the landlord's permission, then check on Wispa herself.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Start with the small stuff: unpacking and organizing. Declan's a man of few words, so spend an hour or two telling him what you're doing.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask holds the heat better than a regular cup. The thick walls and the seal keep it in, which is why they use them for hot drinks.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing celebration.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I think it's a good idea. It's easy to get there and enjoy the scenery.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** You've got the bigger pitch and the weather forecaster's been telling you this in all seriousness.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure, check out the Astronomy Cast. It's a great show with episodes on everything from black holes to the solar system.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles are more aggressive and territorial, while alligators are generally calmer.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy's a big country with a long history, so its people have evolved over time. Some speak Neapolitan, others speak Sicilian or Venetan.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** Oh, bed. Early start.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You've been trying to work out all month whether to wander across or whether that's me making a show of myself.

## Checkpoint 14 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** You're the only person in this family tree with a man in the garage. Declan watched the whole thing with his arms folded and said nothing to me.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I've been up since half ten, and I'll believe it when I see it.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** Tell him the bad news.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** I've been up since half five and I'll believe it when I see it.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing celebration.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I'm sure you'll get there with the lot light on.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** You've got the bigger pitch and the weather forecaster's been telling you this in all seriousness.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure, go to get here. The man in the suit with a suitcase and a plan. Night.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A man in a suit with a suitcase and a plan. Night.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Because the woman from the sideline is Niamh, I said, and because she's the only person here dressed for the weather.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** Oh, bed. Early start.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You've been trying to work out all month whether to wander across or whether that's me making a show of myself.

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** That sounds draining. Maybe set a small, achievable goal for each Saturday, like a specific project or skill, and reward yourself with something you enjoy.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That sounds like a real challenge. A big thing coming up and a week that doesn't fit is the perfect time to build a routine that works for you, with breaks and time for rest.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I'm not sure what you're referring to, but I can help with the Lambretta and the Saturdays.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** "I know you're excited, but remember to keep your head cool. A little breathing and a few minutes of stretching will help you stay sharp."
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'd suggest the hutch first, since it's a rabbit and she'll be in a new place for hours. Then the flat, and finally the kids' toys and books.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Start with the non-essentials: books, clothes, and personal items. Then tackle the tech: back up your files, update passwords, and make sure your new address is entered into everything. A short list keeps it manageable.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** The walls are thick and the inside is insulated with a layer of vacuum, which removes air and reduces heat loss. It also has a tight seal so no cold air gets in.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's frustrating. Have you tried asking him to call you by your name?
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** One night is worth it if you can make it fun. You could plan a picnic, visit a park or museum, and bring the kids along.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** Well, you've got to think about what he'll need for the game.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure! I'd recommend "The Infinite Monkey Cage" podcast, which has a great episode on the history of space travel.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles have a wider, more V-shaped snout, while alligators have a narrower, U-shaped one.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy's geography and history created a patchwork of languages. Over centuries, local customs and trade routes kept them alive, so each region has its own words and sounds.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** Oh, that's right. I remember now. He's been nervous about the final and wants to be prepared.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You could start by doing something for them that they'll enjoy. Maybe a small gift or a day out together, and then tell them how much you appreciate their help.

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** That sounds draining. Maybe set a small, achievable goal for each Saturday, like a specific project or skill, and reward yourself with something you enjoy.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That sounds like a real challenge. A big thing coming up and a week that doesn't fit is the perfect time to build a routine that works for you, with breaks and time for rest.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I'm not sure what you're referring to. Can you be more specific?
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** "I know you're excited, but remember to stay calm and focus on the game. Take a few deep breaths before you get on the field, and talk to your teammates about how you feel."
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'd suggest you move the hutch first, then the rabbit. It's easier to transport a solid structure than a living creature, and Wispa will be more comfortable in her new space once it's set up.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Start with the bedroom and bathroom, since you'll be sleeping in a new place. Pack those first, then move on to the rest of the house.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask, or thermos, keeps drinks hot by trapping the heat inside with a double layer of insulation. The vacuum between the layers removes air, which is a poor conductor of heat, so the warmth stays in.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's frustrating. Have you tried asking him to call you by your name?
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** That's a tough one. If it's just one night, maybe book a hotel or stay with a friend and make it a real getaway.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** Well, you've got to think about what he'll need for the game.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure! I'd recommend "The Infinite Monkey Cage" podcast, which has a great episode on the history of space travel.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles have a wider, more V-shaped snout, while alligators have a narrower, U-shaped one.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy's diverse geography and history have led to a rich tapestry of dialects. The Alps, Apennines, and the Mediterranean coast each developed their own local languages, and over centuries, these evolved into distinct regional varieties.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** Oh, that's right. I remember now. He's been nervous about the final and wants to be prepared.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You could start by doing something for them that they'll enjoy. Maybe a small gift or a day out together, and then tell them how much you appreciate their help.
