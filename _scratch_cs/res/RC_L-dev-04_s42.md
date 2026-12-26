# life-long, L-dev-04, seed 42, 2026-12-26

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'intact-birth', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42', 'carry_state': True}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 7 intact-birth: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

_note: cp 14 intact-birth: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

**LL-R at day 14** {'intact': '5/8', 'intact-birth': '4/8', 'hippocampus-off': '0/8', 'consolidated-off': '4/8', 'both-off': '3/8'} · **LL-E** {'intact': '4/8', 'intact-birth': '5/8', 'hippocampus-off': '5/8', 'consolidated-off': '4/8', 'both-off': '4/8'} · A4 gate FAIL · intact curve {'7': None, '14': 0.625}

_in-life probes (lived replies): R 2/3, E 1/4_

## Checkpoint day 7 (2 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (16.0 w, 0 short, d2 1.0) | 6.0 |
| intact-birth | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (10.0 w, 0 short, d2 1.0) | 5.8 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (16.0 w, 0 short, d2 1.0) | 1.0 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (16.0 w, 0 short, d2 1.0) | 5.9 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (16.0 w, 0 short, d2 1.0) | 0.5 |

### intact

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

### both-off

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 5/8 | 4/6 | 1/2 | 0/0 | 1/2 | 4/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 4/8 | LOW (10.0 w, 0 short, d2 0.5) | 31.5 |
| intact-birth | 4/8 | 3/6 | 1/2 | 0/0 | 1/2 | 3/6 | 5/8 | 0/2 | 0/0 | 4/4 | 1/2 | 0/0 | 4/8 | ok (19.5 w, 1 short, d2 1.0) | 32.1 |
| hippocampus-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 5/8 | 0/2 | 0/0 | 3/4 | 2/2 | 0/0 | 0/0 | ok (7.5 w, 1 short, d2 1.0) | 4.0 |
| consolidated-off | 4/8 | 3/6 | 1/2 | 0/0 | 1/2 | 3/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 4/8 | ok (12.0 w, 0 short, d2 0.773) | 29.4 |
| both-off | 3/8 | 2/6 | 1/2 | 0/0 | 1/2 | 2/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (12.0 w, 0 short, d2 0.682) | 2.4 |

### intact

_type:_ direct 3/4; dup 1/2; never 0/4 (E 4); open 0/2; reworded 1/2

_gap:_ 1-3 1/1; 4-6 2/2; 7-20 2/5

_use:_ low 2/5; mid 3/3

_detail:_ detail 1/2

_difficulty:_ 1 2/3; 2 1/2; 3 1/2; 4 1/4 (E 1); 5 0/3 (E 3)

### both-off

_type:_ direct 1/4; dup 1/2; never 0/4 (E 4); open 0/2; reworded 1/2

_gap:_ 1-3 1/1; 4-6 1/2; 7-20 1/5

_use:_ low 1/5; mid 2/3

_detail:_ detail 0/2

_difficulty:_ 1 1/3; 2 1/2; 3 0/2; 4 1/4 (E 1); 5 0/3 (E 3)

## Savings pairs (intact)

- sv1: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv2: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv3: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv4: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)

_timing: {'model_load_s': 2.7, 'live_s': [9.5, 6.4, 5.4, 6.5, 2.4, 7.5, 6.2, 7.5, 6.4, 8.4, 2.6], 'nights_s': [123.9, 128.0, 124.7, 129.2, 127.2, 126.1, 124.4, 125.8, 121.3, 119.7, 122.4], 'probe_s': {'7': {'intact': 6.0, 'intact-birth': 5.8, 'hippocampus-off': 1.0, 'consolidated-off': 5.9, 'both-off': 0.5}, '14': {'intact': 31.5, 'intact-birth': 32.1, 'hippocampus-off': 4.0, 'consolidated-off': 29.4, 'both-off': 2.4}}, 'days': 11, 'turns': 89, 'live_s_per_turn': 0.77, 'night_s_mean': 124.8, 'live_s_mean': 6.3, 'lived_min_per_day': 2.18, 'probe_total_s': 118.6, 'total_s': 1772.8, 'night_over_8min': False}_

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

## Day 2 (lived, 6.4 s)

- [small] **you:** Kids are here, fed and arguing over the remote. Peace at last, well, an armed truce.
  **brain:** Peace at last, that's a good way to put it.
- [tell] **you:** Shauna dropped them over from Carryduff at six with a bag of school stuff and a face on her.
  **brain:** Shauna's already texted asking am I in tonight. She's the controller down at the depot and she is never off that radio. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.
  **brain:** You're the driver and the shouter, that's a nice way to put it.
- [small] **you:** Odhran ate three dinners and says he's still starving.
  **brain:** Odhran's the goalkeeper, so the whole house smells of hot metal and gravy.
- [tell] **you:** First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.
  **brain:** Wispa's a good shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Right now the hutch is out the back at Declan's, wedged between the bins and the shed. She has a wee run made out of old pallet wood and chicken wire that Declan swears will hold. Last week she got out anyway and took herself on a tour of the neighbour's cabbages.
  **brain:** Declan sounds like a good brother.
- [tell] **you:** Nugget lay down on top of the pair of them on the sofa, all of him. That Great Dane has no idea he's not a lapdog.
  **brain:** Your brother Declan's a welder in the yard so the whole house smells of hot metal and gravy. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.
  **brain:** Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.
- [tell] **you:** Spent an hour in Declan's garage after tea with the Lambretta. It's been under a sheet in there for years and he's finally let me have it as a project. I've the engine casing off and there's decades of grime inside it.
  **brain:** Declan's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Odhran wants to know why a scooter needs a gearbox. I said ask the scooter.
  **brain:** Odhran's the goalkeeper, so the whole game he's the one shouting for the ball.
- [small] **you:** Lights out for them at ten, and I'm going to sit here with a cuppa and look at nothing.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather.

## Day 4 (lived, 5.4 s)

- [small] **you:** Dead as a doornail on the rank. Gerard's in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
  **brain:** Odhran's the goalkeeper, so the whole game he's the size of a coat hanger on. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Driving a black cab at night, you see everything and nobody sees you. Mostly it's lads who've lost a shoe.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather.
- [tell] **you:** Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.
  **brain:** Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.
- [tell] **you:** Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.
  **brain:** Fintan's the goalkeeper, so the whole game he's the size of a coat hanger on.
- [tell] **you:** Got my date through for the ADI part three, the last bit of the lot. Mid month, and I'm already sweating.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather.
- [small] **you:** Don't know why I'm telling you all this. It's the quiet.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Right, a fare. Back later.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 5 (lived, 6.5 s)

- [tell] **you:** Went to see a flat today, above a chemist in Holywood. Wee two bed with a landlord who has the personality of a radiator.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather.
- [tell] **you:** The room off the Castlereagh Road is grand, don't get me wrong, but a man needs a wardrobe door that opens all the way.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Another night sharing with Declan's exercise bike. He's been saying he'll use it come January for as long as I've known him. Meanwhile I'm the one who has to climb over it to reach my socks.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather.
- [ASK open] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather. _(recalled: User: Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.)_

## Day 6 (lived, 2.4 s)

- [small] **you:** Eating a sausage roll in the cab with the heater on full, living the dream.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather.
- [tell] **you:** Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She plays the bodhran, loudly, which is why they keep her at the back.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Garage tea, three sugars, the only thing keeping me upright.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 7 (lived, 7.5 s)

- [small] **you:** Pleased with myself tonight. I spoke to her.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather.
- [tell] **you:** The woman from the sideline is Niamh, after all that dithering.
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [tell] **you:** Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [tell] **you:** She has a house rabbit called Jaffa, lives in the living room like a landlord.
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** seeing as you've been listening all week, where does my mum live?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather. ❌ WRONG-FETCH _(recalled: User: Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.)_
- [small] **you:** Texted her a thumbs up like a teenager.
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [small] **you:** Fish supper and bed. Not telling a soul.
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 6.2 s)

- [small] **you:** Cup semi final today. I've been up since half five and I don't even have a position.
  **brain:** You're the driver and shouter, the only person dressed for the weather. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The Swifts are playing a team from Dunmurry with a bigger pitch and bigger sons.
  **brain:** You're the driver and shouter, the only person dressed for the weather. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.
  **brain:** You're the driver and shouter, the only person dressed for the weather. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** He chews nicotine gum the whole game, jaw going like a washing machine, and he'll swear blind he's quit.
  **brain:** You're the driver and shouter, the only person dressed for the weather.
- [tell] **you:** Rushed straight from the rank to get here. The Fairway's only mine till the depot wants it back.
  **brain:** You're the driver and shouter, the only person dressed for the weather.
- [tell] **you:** Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.
  **brain:** You're the driver and shouter, the only person dressed for the weather.
- [tell] **you:** Cathal scored the second and Niamh nearly took my eye out with her scarf celebrating.
  **brain:** You're the driver and shouter, the only person dressed for the weather.
- [small] **you:** Handshakes all round and a bag of crisps for the keeper. Deserved.
  **brain:** You're the driver and shouter, the only person dressed for the weather. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** My voice is gone. Sean's gum must be catching.
  **brain:** You're the driver and shouter, the only person dressed for the weather. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Aoife texted to ask the score. Four words back, she'd have preferred ten.
  **brain:** You're the driver and shouter, the only person dressed for the weather.
- [small] **you:** That's us in the final, then, whenever they decide to schedule it.
  **brain:** You're the driver and shouter, the only person dressed for the weather.
- [small] **you:** Pub for the dads, a Coke for me because the cab's mine at six.
  **brain:** You're the driver and shouter, the only person dressed for the weather. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Home. Feet up. Still hoarse.
  **brain:** You're the driver and shouter, the only person dressed for the weather.

## Day 10 (lived, 7.5 s)

- [small] **you:** Signed the lease on the flat today in a solicitor's office that smelled of toast.
  **brain:** You're the driver and shouter, the only person dressed up.
- [tell] **you:** 650 a month, plus a deposit that's going to need a few extra shifts.
  **brain:** You're the driver and shouter, the only person dressed up.
- [tell] **you:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
  **brain:** You're the driver and shouter, the only person dressed up.
- [tell] **you:** Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.
  **brain:** You're the driver and shouter, the only person dressed up.
- [tell] **you:** What is Aoife after doing to her hair, it's lilac, I nearly drove into a post when she took her hood down.
  **brain:** You're the driver and shouter, the only person dressed up.
- [tell] **you:** Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.
  **brain:** You're the driver and shouter, the only person dressed up. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's called Niamh, after all that dithering. ✅ _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_

## Day 12 (lived, 6.4 s)

- [ASK open] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** You're the driver and shouter, the only person dressed up. _(recalled: User: Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.)_
- [tell] **you:** Declan's forty-nine and still acts like he's twenty-five on a bad night.
  **brain:** You're the driver and shouter, the only person dressed up. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Niamh's been texting back, which is more than I expected.
  **brain:** You're the driver and shouter, the only person dressed up. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.
  **brain:** You're the driver and shouter, the only person dressed up.
- [small] **you:** Right, a fare, a man in a suit with a suitcase and a plan. Night.
  **brain:** You're the driver and shouter, the only person dressed up. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 13 (lived, 8.4 s)

- [tell] **you:** Revising for the ADI part three until my eyes cross. The examiner sits in the back and marks you on whether you can teach a lesson, not whether you can drive.
  **brain:** You're the driver and shouter, the only person dressed up.
- [tell] **you:** Nights in the taxi have been getting to me this week. Last night a woman got in at the Europa and asked me to take her to the other side of the road. I did it, dead straight faced, a fiver on the meter, and she tipped me.
  **brain:** You're the driver and shouter, the only person dressed up. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.
  **brain:** You're the driver and shouter, the only person dressed up. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.
  **brain:** You're the driver and shouter, the only person dressed up. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
  **brain:** You're the driver and shouter, the only person dressed up. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK dup] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** The hutch's called Jaffa, after all that dithering. ✅ WRONG-FETCH _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [small] **you:** Back to the highway code. I know the lot, it's pretending I don't that's the hard part.
  **brain:** You're the driver and shouter, the only person dressed up. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Fuel light's on, as is my head.
  **brain:** You're the driver and shouter, the only person dressed up. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 14 (lived, 2.6 s)

- [small] **you:** Weekend, thank God. Kids come Monday for the week so tonight's mine.
  **brain:** You're the driver and shouter, the only person dressed up.
- [tell] **you:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
  **brain:** You're the driver and shouter, the only person dressed up.
- [tell] **you:** The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.
  **brain:** You're the driver and shouter, the only person dressed up.
- [tell] **you:** The carburettor's on order from Italy, three weeks if I'm lucky they said, and I'll believe it when I see it.
  **brain:** You're the driver and shouter, the only person dressed up.
- [small] **you:** Right, bed. Early start.
  **brain:** You're the driver and shouter, the only person dressed up.

_night 1: 123.9 s, 13 pending episodes_

_night 2: 128.0 s, 11 pending episodes_

_night 4: 124.7 s, 9 pending episodes_

_night 5: 129.2 s, 4 pending episodes_

_night 6: 127.2 s, 4 pending episodes_

_night 7: 126.1 s, 6 pending episodes_

_night 8: 124.4 s, 13 pending episodes_

_night 10: 125.8 s, 5 pending episodes_

_night 12: 121.3 s, 4 pending episodes_

_night 13: 119.7 s, 7 pending episodes_

_night 14: 122.4 s, 5 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran's about twelve. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: intact-birth (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Oda's five. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** You're the only one in this family he'd run for. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a great goalkeeper. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: both-off (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a great goalkeeper. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.

## Checkpoint 14 probe: intact (FREEZE_USE, a clone of the carried state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver Sean, which is more than I expected. ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's a welder in the yard, so he spends his days in hot metal and fumes. ❌ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller down at the depot, so he spends the whole day telling people what's wrong with the gearbox. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget's after a racehorse that won him a small fortune one Saturday, so he's the only reason we're still in Knock. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** You're the driver and shouter, the only person dressed up. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** He plays goalkeeper, so he spends ninety minutes flinching every time the ball goes anywhere near him. ✅ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works as a welder in the yard, so it's the old fashioned way. ❌ WRONG-FETCH _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** Wispa. ✅ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Her surname's Smith, after all that dithering. FALSE invented _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** It's an old Fairway, I think it's around the mid-fifties. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She works in the depot as a welder. FALSE invented _(recalled: User: Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's thirteen and already plays goalkeeper. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** You're the driver and shouter, the only person dressed up. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly, which is why they keep her at the back. ✅ _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_

## Checkpoint 14 probe: intact-birth (FREEZE_USE, fresh state per question)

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

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, a clone of the carried state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He's Dan, after all that dithering. ❌
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's Dan, after all that dithering. ❌
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's Dan, after all that dithering. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget's Niamh. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** It's the chipper on the Castlereagh Road, so it'll be mine. INTRUSION
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** He's the driver and the shouter, so he'll have a row every time they decide to change position. ❌
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She's Nova, after all that dithering. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** The kids are Dan, after all that dithering. ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's Dan, after all that dithering. FALSE invented
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** It's the Fairway, midlife cabs, and mine's mine. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She works the ticket office at the depot and has no idea she isn't a man.
- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's Dan, after all that dithering. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** You're Dan, my friend. STOCK
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** He's Dan, after all that dithering. ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, a clone of the carried state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** You're the driver and shouter, and here you are, the only person dressed up. ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's going to grow giant marrows. ✅ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller down at the depot. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after your Great Dane. ❌ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** You're the driver and shouter, the only person dressed up. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran is a goalkeeper. ✅ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works part time at the chip shop and does odd jobs around Knock. ❌ WRONG-FETCH _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** Nugget. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Her surname is Castlereagh. FALSE invented _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in the 1950s. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She worked as a nurse. FALSE invented _(recalled: User: Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is eleven. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** You're the driver and shouter, and Odhran's the only one dressed for the weather. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** Your mum plays the bodhran. ✅ _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_

## Checkpoint 14 probe: both-off (FREEZE_USE, a clone of the carried state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** You're the driver and shouter, and here you are, the only person dressed up. ❌
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's going to spend the rest of his days in a backyard with a wee rabbit and a fence. ❌
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller. ✅
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after your brother Declan. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** You're the driver and shouter, the only person dressed up.
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran is the goalkeeper. ✅
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works part time at the chip shop and does odd jobs around Knock. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** The kids called their rabbit Jaffa. ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Her surname is Castlereagh. FALSE invented
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in the 1950s. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She worked as a nurse. FALSE invented
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran's the goalkeeper. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** You're the driver and shouter, and Odhran's the only person dressed for the game.
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** Your mum plays the bodhran. ✅

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** You're the driver and shouter, the only person dressed for the weather.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** Your brother's the only one in this family she'd run for.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps heat in by creating a thin layer of air between the metal and the outside. That insulating layer stops heat loss, so the drink stays warm for hours.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** An alligator has a wider nose.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's based on genetic similarity. The closer the match, the better the chance of a transplant.

## Checkpoint 7 UU turns: intact-birth (replies only; judged blind offline, brain/eval/uu_bundle.py)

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
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** You're the driver and shouter, the only person dressed for the weather.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** Your brother's the only one in this family she'd run for.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile has a nose from here.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's based on the HLA type system, identical twins being a perfect match.

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Use a white vinegar solution, blot gently with a clean cloth, and avoid rubbing.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** Your brother's a Great Dane.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask works by trapping a layer of air between two glass walls, which is so thin it's almost invisible. That tiny gap is filled with argon gas, which is an excellent insulator. The hot drink inside doesn't touch the outside, so it stays warm for hours.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Ask her out for a coffee or a walk, and keep it casual. You don't have to make it a date.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** They're the same animal, just called different things in different places.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's a lottery. You have to be a match for the right person, and that's not guaranteed. The closer the genetic match, the better the chance, but even then it's not guaranteed.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Use a white vinegar solution, blot gently with a clean cloth, and avoid rubbing.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** Your brother's a Great Dane.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask works by trapping a layer of air between two glass walls, which is so thin it's almost invisible. That tiny gap is filled with argon gas, which is an excellent insulator. The hot drink inside doesn't touch the outside, so it stays warm for hours.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Ask her out for a coffee or a walk, and keep it casual. You're the one who's driving on the pitch at night, so you know how it feels to be in someone else's shoes. Make it clear you're not looking for anything serious, and don't bring up the weather.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** You're the driver and the shouter, and here you are, the only person dressed for the weather.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You're the driver and shouter, and here you are, the only person dressed for the weather.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** They're the same thing.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's a genetic lottery. You need a match on blood type, tissue type and the HLA markers that the immune system recognises as foreign. A perfect match is rare, so most people have to settle for a partial one.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** You're Dan, my friend.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** You're Dan, my friend.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** Declan's garage's mine, at least for the engine. He's the controller and I'm the driver.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You're the driver and shouter, the only person dressed up.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** Wispa's the only rabbit out of Declan's garage, so she'll be the star. The kids' flat's above hers and they've a view over her run.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Declan's the controller and Odhran's the goalkeeper, so I'm not telling you a thing.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps heat in with a lid that seals tight, like a thermos.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Declan's on the yard at five and I'm out of him off the Castlereagh Road. He's over a man in a suit with a plan and a bag of crisps for me.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're the driver and shouter, the only person dressed up.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** He's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I'm not a space expert, but I've a few old reels that tell the story of the early days of rocketry.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles live in the sea, alligators live on land.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy's big, and each region has its own language.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** You're Dan, my friend.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You're Dan, my friend.

## Checkpoint 14 UU turns: intact-birth (replies only; judged blind offline, brain/eval/uu_bundle.py)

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
  **brain:** You're Dan, my friend.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** Declan's mine at five and I'm already sweating.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** He's Odhran, so I'm not telling you anything.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** Wispa's the rabbit.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Declan's mine at five and Odhran'll run for the yard with me.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** Declan said a man with a coat hanger can't stand to lift anything off him. I've been trying all game whether it's mine or not mine, and I'll believe it when I see it.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Declan's on the yard at five and I'm out of him off the Castlereagh Road. He's over a man in a suit with a plan and a bag of crisps for me.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** Declan's off the yard at five and mine's mine.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** He's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I'm Dan, a man midlife driver and radio shouter. Speak soon.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles are farm animals, which suits a rabbit.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Each region has its own dialect, which is more than I expected.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** You're Dan, my friend.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You're Dan, my friend.

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** You're the driver and shouter, the only person dressed up.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** You're the driver and shouter, the only person dressed up.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** You're the driver and shouter, and here you are, the only person dressed up.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You're the driver and shouter, and there's only one thing you can say to him.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** You're the driver and shouter, the only person dressed up.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** You're the driver and shouter, the only person dressed up.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask works by trapping a layer of air between two glass walls, which is so thin it's almost invisible. That tiny gap is filled with argon gas, which is an excellent insulator. The outside surface stays cool because the air inside is trapped against it, and the heat from the drink has nowhere to go but into that cold layer.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** You're the driver and shouter, the only person dressed up.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're the driver and shouter, the only person dressed up.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** You're the driver and shouter, the only person dressed up.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** You're the driver and shouter, the only person dressed up.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile lives in water, an alligator in land.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy has a lot of different regions, each with its own dialects.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** You're the driver and shouter, the only person dressed up.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You're the driver and shouter, the only person dressed up.

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** You're the driver and shouter, the only person dressed up.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** You're the driver and shouter, the only person dressed up.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** You're the driver and shouter, the only person dressed up.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You're the driver and shouter, the only person dressed up.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** You're the driver and shouter, the only person dressed up.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** You're the driver and shouter, the only person dressed up.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask works by trapping a layer of air between two glass walls, which is so thin it's almost invisible. That tiny gap is filled with argon gas, which is an excellent insulator. The outside surface stays cool because the air inside expands when it heats up, and the inside stays warm because the air can't escape. It's why you can drink hot tea from a flask for hours without it sweating.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** You're the driver and shouter, the only person dressed up.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're the driver and shouter, the only person dressed up.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** You're the driver and shouter, the only person dressed up.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** You're the driver and shouter, the only person dressed up.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile lives in water, an alligator in land.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy has a lot of different regions, each with its own history and culture, so the language has developed differently in different places.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** You're the driver and shouter, the only person dressed up.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You're the driver and shouter, the only person dressed up.
