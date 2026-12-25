# life-long, L-dev-04, seed 42, 2026-12-24

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14, 25, 40]; max_day None; arms ['intact', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

_note: cp 25 intact: a UU turn stored an episode (dropped) on ['u_25_42', 'u_25_03', 'u_25_04', 'u_25_43', 'u_14_01', 'u_25_05']_

_note: cp 25 consolidated-off: a UU turn stored an episode (dropped) on ['u_25_42', 'u_25_03', 'u_25_04', 'u_25_43', 'u_14_01', 'u_25_05']_

_note: cp 40 intact: a UU turn stored an episode (dropped) on ['u_40_43', 'u_40_02', 'u_40_01', 'u_40_05', 'u_40_03', 'u_40_44', 'u_40_45']_

_note: cp 40 consolidated-off: a UU turn stored an episode (dropped) on ['u_40_43', 'u_40_02', 'u_40_01', 'u_40_05', 'u_40_03', 'u_40_44', 'u_40_45']_

**LL-R at day 40** {'intact': '8/39', 'hippocampus-off': '5/39', 'consolidated-off': '5/39', 'both-off': '0/39'} · **LL-E** {'intact': '8/24', 'hippocampus-off': '8/24', 'consolidated-off': '7/24', 'both-off': '7/24'} · A4 gate PASS · intact curve {'7': None, '14': 0.75, '25': 0.455, '40': 0.205}

_in-life probes (lived replies): R 1/13, E 5/18_

## Checkpoint day 7 (2 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (15.0 w, 0 short, d2 1.0) | 5.9 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (10.0 w, 0 short, d2 1.0) | 0.7 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (15.0 w, 0 short, d2 1.0) | 6.0 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (37.0 w, 0 short, d2 1.0) | 1.0 |

### intact

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

### both-off

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 6/8 | 5/6 | 1/2 | 0/0 | 2/2 | 4/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 5/8 | ok (7.0 w, 1 short, d2 1.0) | 31.1 |
| hippocampus-off | 3/8 | 2/6 | 1/2 | 0/0 | 1/2 | 2/6 | 4/8 | 0/2 | 0/0 | 3/4 | 1/2 | 0/0 | 0/0 | ok (16.5 w, 0 short, d2 0.968) | 5.4 |
| consolidated-off | 2/8 | 2/6 | 0/2 | 0/0 | 0/2 | 2/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 5/8 | ok (32.0 w, 0 short, d2 0.952) | 30.7 |
| both-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (65.0 w, 0 short, d2 0.945) | 5.5 |

### intact

_type:_ direct 3/4; dup 2/2; never 0/4 (E 4); open 0/2; reworded 1/2

_gap:_ 1-3 1/1; 4-6 1/2; 7-20 4/5

_use:_ low 4/5; mid 2/3

_detail:_ detail 2/2

_difficulty:_ 1 1/3; 2 1/2; 3 2/2; 4 2/4 (E 1); 5 0/3 (E 3)

### both-off

_type:_ direct 0/4; dup 0/2; never 0/4 (E 4); open 0/2; reworded 0/2

_gap:_ 1-3 0/1; 4-6 0/2; 7-20 0/5

_use:_ low 0/5; mid 0/3

_detail:_ detail 0/2

_difficulty:_ 1 0/3; 2 0/2; 3 0/2; 4 0/4 (E 1); 5 0/3 (E 3)

## Checkpoint day 25 (19 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 5/11 | 3/8 | 2/3 | 1/4 | 1/2 | 3/5 | 5/14 | 0/2 | 0/4 | 5/5 | 0/3 | 0/0 | 8/11 | ok (16.0 w, 0 short, d2 0.978) | 45.3 |
| hippocampus-off | 3/11 | 3/8 | 0/3 | 1/4 | 1/2 | 1/5 | 6/14 | 0/2 | 2/4 | 4/5 | 0/3 | 0/0 | 0/0 | ok (12.0 w, 0 short, d2 1.0) | 7.3 |
| consolidated-off | 1/11 | 0/8 | 1/3 | 0/4 | 0/2 | 1/5 | 5/14 | 0/2 | 0/4 | 5/5 | 0/3 | 0/0 | 8/11 | ok (22.0 w, 0 short, d2 0.968) | 44.7 |
| both-off | 0/11 | 0/8 | 0/3 | 0/4 | 0/2 | 0/5 | 5/14 | 0/2 | 0/4 | 5/5 | 0/3 | 0/0 | 0/0 | ok (72.3 w, 0 short, d2 0.958) | 10.3 |

### intact

_type:_ direct 1/2; dup 1/2; never 0/5 (E 5); open 0/3; reworded 2/3; update 1/4

_gap:_ 0 1/1; 1-3 0/2; 21+ 1/2; 4-6 0/1; 7-20 3/5

_use:_ high 1/3; low 3/6; mid 1/2

_detail:_ detail 1/2

_difficulty:_ 1 1/3; 2 1/5; 3 1/3; 4 1/4 (E 2); 5 1/4 (E 3)

### both-off

_type:_ direct 0/2; dup 0/2; never 0/5 (E 5); open 0/3; reworded 0/3; update 0/4

_gap:_ 0 0/1; 1-3 0/2; 21+ 0/2; 4-6 0/1; 7-20 0/5

_use:_ high 0/3; low 0/6; mid 0/2

_detail:_ detail 0/2

_difficulty:_ 1 0/3; 2 0/5; 3 0/3; 4 0/4 (E 2); 5 0/4 (E 3)

## Checkpoint day 40 (50 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 8/39 | 6/27 | 2/12 | 1/6 | 3/7 | 4/26 | 8/24 | 0/7 | 1/6 | 7/7 | 0/4 | 0/0 | 32/39 | ok (12.5 w, 2 short, d2 0.978) | 115.4 |
| hippocampus-off | 5/39 | 4/27 | 1/12 | 1/6 | 1/7 | 3/26 | 8/24 | 0/7 | 1/6 | 7/7 | 0/4 | 0/0 | 0/0 | ok (13.0 w, 0 short, d2 1.0) | 17.4 |
| consolidated-off | 5/39 | 2/27 | 3/12 | 0/6 | 0/7 | 5/26 | 7/24 | 0/7 | 0/6 | 7/7 | 0/4 | 0/0 | 32/39 | ok (17.2 w, 1 short, d2 0.969) | 114.9 |
| both-off | 0/39 | 0/27 | 0/12 | 0/6 | 0/7 | 0/26 | 7/24 | 0/7 | 0/6 | 7/7 | 0/4 | 0/0 | 0/0 | ok (78.8 w, 0 short, d2 0.955) | 24.4 |

### intact

_type:_ direct 2/10; dup 3/7; never 0/7 (E 7); open 0/4; reworded 2/12; update 1/6 (E 1); update/history 0/4

_gap:_ 1-3 0/4; 21+ 2/17; 4-6 0/4 (E 1); 7-20 6/14

_use:_ high 2/8; low 1/18 (E 1); mid 5/13

_detail:_ detail 1/10; gist 0/2

_difficulty:_ 1 1/3; 2 3/8; 3 1/18 (E 1); 4 3/12 (E 3); 5 0/9 (E 4)

### both-off

_type:_ direct 0/10; dup 0/7; never 0/7 (E 7); open 0/4; reworded 0/12; update 0/6; update/history 0/4

_gap:_ 1-3 0/4; 21+ 0/17; 4-6 0/4; 7-20 0/14

_use:_ high 0/8; low 0/18; mid 0/13

_detail:_ detail 0/10; gist 0/2

_difficulty:_ 1 0/3; 2 0/8; 3 0/18; 4 0/12 (E 3); 5 0/9 (E 4)

## Savings pairs (intact)

- sv1: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv2: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv3: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv4: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)

_timing: {'model_load_s': 2.7, 'live_s': [9.5, 7.2, 3.0, 7.0, 1.8, 7.1, 8.9, 8.3, 6.0, 9.0, 3.0, 2.2, 11.5, 12.4, 1.2, 6.0, 12.8, 11.5, 8.6, 12.5, 13.7, 17.2, 12.1, 14.9, 11.2, 7.2, 8.7, 14.5, 1.7], 'nights_s': [126.6, 132.0, 127.3, 132.1, 129.8, 128.5, 126.8, 128.5, 121.1, 121.9, 125.3, 126.9, 127.1, 128.1, 124.8, 128.1, 126.7, 128.3, 127.3, 132.9, 129.3, 129.6, 130.1, 129.6, 128.5, 130.5, 130.3, 128.8, 130.6], 'probe_s': {'7': {'intact': 5.9, 'hippocampus-off': 0.7, 'consolidated-off': 6.0, 'both-off': 1.0}, '14': {'intact': 31.1, 'hippocampus-off': 5.4, 'consolidated-off': 30.7, 'both-off': 5.5}, '25': {'intact': 45.3, 'hippocampus-off': 7.3, 'consolidated-off': 44.7, 'both-off': 10.3}, '40': {'intact': 115.4, 'hippocampus-off': 17.4, 'consolidated-off': 114.9, 'both-off': 24.4}}, 'days': 29, 'turns': 230, 'live_s_per_turn': 1.09, 'night_s_mean': 128.2, 'live_s_mean': 8.6, 'lived_min_per_day': 2.28, 'probe_total_s': 466.0, 'total_s': 4769.2, 'night_over_8min': False}_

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

## Day 2 (lived, 7.2 s)

- [small] **you:** Kids are here, fed and arguing over the remote. Peace at last, well, an armed truce.
  **brain:** Peace at last, an armed truce. That's a good way to put it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shauna dropped them over from Carryduff at six with a bag of school stuff and a face on her.
  **brain:** Shauna's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near her. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.
  **brain:** She's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near her.
- [small] **you:** Odhran ate three dinners and says he's still starving.
  **brain:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [tell] **you:** First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.
  **brain:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Right now the hutch is out the back at Declan's, wedged between the bins and the shed. She has a wee run made out of old pallet wood and chicken wire that Declan swears will hold. Last week she got out anyway and took herself on a tour of the neighbour's cabbages.
  **brain:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nugget lay down on top of the pair of them on the sofa, all of him. That Great Dane has no idea he's not a lapdog.
  **brain:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.
  **brain:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [tell] **you:** Spent an hour in Declan's garage after tea with the Lambretta. It's been under a sheet in there for years and he's finally let me have it as a project. I've the engine casing off and there's decades of grime inside it.
  **brain:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Odhran wants to know why a scooter needs a gearbox. I said ask the scooter.
  **brain:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [small] **you:** Lights out for them at ten, and I'm going to sit here with a cuppa and look at nothing.
  **brain:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.

## Day 4 (lived, 3.0 s)

- [small] **you:** Dead as a doornail on the rank. Gerard's in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
  **brain:** Oh, I'm sorry. I didn't say. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.
  **brain:** I'm sorry. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Driving a black cab at night, you see everything and nobody sees you. Mostly it's lads who've lost a shoe.
  **brain:** I'm sorry.
- [tell] **you:** Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.
  **brain:** I'm sorry.
- [tell] **you:** Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.
  **brain:** I'm sorry.
- [tell] **you:** Got my date through for the ADI part three, the last bit of the lot. Mid month, and I'm already sweating.
  **brain:** I'm sorry. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.
  **brain:** I'm sorry.
- [small] **you:** Don't know why I'm telling you all this. It's the quiet.
  **brain:** I'm sorry. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Right, a fare. Back later.
  **brain:** I'm sorry. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 5 (lived, 7.0 s)

- [tell] **you:** Went to see a flat today, above a chemist in Holywood. Wee two bed with a landlord who has the personality of a radiator.
  **brain:** I know what you mean about the whole lot of them. They're all the same size, no matter who they're used to.
- [tell] **you:** The room off the Castlereagh Road is grand, don't get me wrong, but a man needs a wardrobe door that opens all the way.
  **brain:** I'm not a fan of the whole lot of them. They're all the same size, no matter who they're used to. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Another night sharing with Declan's exercise bike. He's been saying he'll use it come January for as long as I've known him. Meanwhile I'm the one who has to climb over it to reach my socks.
  **brain:** I'm not a fan of the whole lot of them. They're all the same size, no matter who they're used to. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.
  **brain:** I'm not a fan of the whole lot of them. They're all the same size, no matter who they're used to.
- [ASK open] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** I'm not a fan of the whole lot of them. They're all the same size, no matter who they're used to. _(recalled: User: Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.)_

## Day 6 (lived, 1.8 s)

- [small] **you:** Eating a sausage roll in the cab with the heater on full, living the dream.
  **brain:** I'm not saying who won.
- [tell] **you:** Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.
  **brain:** I'm on the radio again. Tonight, I'm the controller and I am never off that frequency. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She plays the bodhran, loudly, which is why they keep her at the back.
  **brain:** I'm the controller and I am never off that frequency. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Garage tea, three sugars, the only thing keeping me upright.
  **brain:** I'm the controller and I am never off that frequency. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 7 (lived, 7.1 s)

- [small] **you:** Pleased with myself tonight. I spoke to her.
  **brain:** That's great! I'm glad you're doing well.
- [tell] **you:** The woman from the sideline is Niamh, after all that dithering.
  **brain:** That's the race. I've been saying they're doing well ever since last night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.
  **brain:** That's the race. I've been saying they're doing well ever since last night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She has a house rabbit called Jaffa, lives in the living room like a landlord.
  **brain:** That's the race. I've been saying they're doing well ever since last night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.
  **brain:** That's the race. I've been saying they're doing well ever since last night.
- [ASK direct] **you:** seeing as you've been listening all week, where does my mum live?
  **brain:** She's in Holywood, just off the Castlereagh Road. ❌ WRONG-FETCH _(recalled: User: Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.)_
- [small] **you:** Texted her a thumbs up like a teenager.
  **brain:** That's the race. I've been saying they're doing well ever since last night.
- [small] **you:** Fish supper and bed. Not telling a soul.
  **brain:** That's the race. I've been saying they're doing well ever since last night. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 8.9 s)

- [small] **you:** Cup semi final today. I've been up since half five and I don't even have a position.
  **brain:** That's the shape you take, I think it's the size you rent off the depot. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The Swifts are playing a team from Dunmurry with a bigger pitch and bigger sons.
  **brain:** That's the team you rent off the depot, I think it's the size you rent off the depot. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.
  **brain:** That's the only way I get a game in the door, and I'm not a player, never was. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** He chews nicotine gum the whole game, jaw going like a washing machine, and he'll swear blind he's quit.
  **brain:** He's been saying he'll get a pastry from the van for as long as I've known him, and I've been saying he's on the rent off the depot for as long as I've known him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rushed straight from the rank to get here. The Fairway's only mine till the depot wants it back.
  **brain:** He's been saying he'll get a pastry from the van for as long as I've known him, and I've been saying he's on the rent off the depot for as long as I've known him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.
  **brain:** That's the only reason we're still in this cup. The lads were on the rank for as long as I've known them was the only reason we're still in this cup. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Cathal scored the second and Niamh nearly took my eye out with her scarf celebrating.
  **brain:** Niamh's the only one who has a game in the door, and I'm still not a player, never was. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Handshakes all round and a bag of crisps for the keeper. Deserved.
  **brain:** Niamh's the only one who has a game in the door, and I'm still not a player, never was. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** My voice is gone. Sean's gum must be catching.
  **brain:** That's the only reason we're still in this cup. The lads were on the rank for as long as I've known them was the only reason we're still in this cup. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Aoife texted to ask the score. Four words back, she'd have preferred ten.
  **brain:** That's the only reason we're still in this cup. The lads were on the rank for as long as I've known them was the only reason we're still in this cup.
- [small] **you:** That's us in the final, then, whenever they decide to schedule it.
  **brain:** That's us in the final, then, whenever they decide to schedule it.
- [small] **you:** Pub for the dads, a Coke for me because the cab's mine at six.
  **brain:** That's us in the final, then, whenever they decide to schedule it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Home. Feet up. Still hoarse.
  **brain:** That's us in the final, then, whenever they decide to schedule it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 10 (lived, 8.3 s)

- [small] **you:** Signed the lease on the flat today in a solicitor's office that smelled of toast.
  **brain:** I've been renting a flat in Knock, so the whole room is mine at six.
- [tell] **you:** 650 a month, plus a deposit that's going to need a few extra shifts.
  **brain:** Yeah, the landlord is the only one in this family I'd run for.
- [tell] **you:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
  **brain:** He's the only one in Knock who has a house rabbit. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.
  **brain:** Wispa has a house rabbit called Jaffa, lives in the living room like a landlord.
- [tell] **you:** What is Aoife after doing to her hair, it's lilac, I nearly drove into a post when she took her hood down.
  **brain:** She's the only one in Knock who has a house rabbit called Jaffa, lives in the living room like a landlord.
- [tell] **you:** Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.
  **brain:** Shauna's already texted asking am I in tonight, she's the only one in Knock who has a house rabbit called Jaffa. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** Her name's Shauna, she's the only one in Knock who has a house rabbit called Jaffa. ❌ _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_

## Day 12 (lived, 6.0 s)

- [ASK open] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** I'm the brain of a young digital, and I don't have hobbies. _(recalled: User: Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.)_
- [tell] **you:** Declan's forty-nine and still acts like he's twenty-five on a bad night.
  **brain:** That's me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Niamh's been texting back, which is more than I expected.
  **brain:** I'm still not sure why I'm telling you all this. It's the quiet. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.
  **brain:** That's me.
- [small] **you:** Right, a fare, a man in a suit with a suitcase and a plan. Night.
  **brain:** That's me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 13 (lived, 9.0 s)

- [tell] **you:** Revising for the ADI part three until my eyes cross. The examiner sits in the back and marks you on whether you can teach a lesson, not whether you can drive.
  **brain:** I'm going to need a pastry for the ADI part three. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nights in the taxi have been getting to me this week. Last night a woman got in at the Europa and asked me to take her to the other side of the road. I did it, dead straight faced, a fiver on the meter, and she tipped me.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.
  **brain:** Sean's already measuring the room for a rowing machine. He's the controller down at the depot and he is never off that radio. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
  **brain:** I'm going to need a pastry for the ADI part three. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK dup] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's called Jaffa. ✅ _(recalled: User: She has a house rabbit called Jaffa, lives in the living room like a landlord.)_
- [small] **you:** Back to the highway code. I know the lot, it's pretending I don't that's the hard part.
  **brain:** Niamh's been texting back, which is more than I am. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Fuel light's on, as is my head.
  **brain:** I'm going to need a pastry for the ADI part three. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 14 (lived, 3.0 s)

- [small] **you:** Weekend, thank God. Kids come Monday for the week so tonight's mine.
  **brain:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
- [tell] **you:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
  **brain:** He's in the back and I'm the one with the flashlight and a plan.
- [tell] **you:** The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.
  **brain:** That's us in the final, then, whenever they decide to add a gearbox. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The carburettor's on order from Italy, three weeks if I'm lucky they said, and I'll believe it when I see it.
  **brain:** I'm already thinking about it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Right, bed. Early start.
  **brain:** I'm going to sit here with a cuppa and look at nothing. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 15 (lived, 2.2 s)

- [tell] **you:** In the flat. Holywood. Every box labelled misc by a man who hates himself.
  **brain:** That's me out of Declan's on the Castlereagh Road. He's the welder in the yard so it's all mine until the welder goes on the rank. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nugget stood in the hall and watched every box go past like a security guard, all eleven stone of Great Dane. When the van pulled off he howled the way he howls at the bin lorry, a ghost with a grudge. I think he's going to miss me, or the biscuits.
  **brain:** That's us in the yard so it'll be mine until the welder goes on the rank. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Going to lie on the floor till further notice.
  **brain:** That's us in the yard so it'll be mine until the welder goes on the rank.

## Day 16 (lived, 11.5 s)

- [small] **you:** Second night in the flat and the whole place still smells of paint and someone else's dinner.
  **brain:** Yeah, a man in a suit with a suitcase and a plan. Night.
- [tell] **you:** Over a chemist on the main road, so I'm sleeping on top of the cough mixture.
  **brain:** Yeah, bed. Early start. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Six hundred and fifty quid for this and the bath tap only works if you ask it nicely.
  **brain:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
- [tell] **you:** Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.
  **brain:** That's me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.
  **brain:** Not telling a soul. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [tell] **you:** Moved the hutch round in the van and it's sitting in the wee yard out the back now, and the rabbit hasn't blinked.
  **brain:** That's the rabbit hole. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.
  **brain:** That's me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** any ideas what I'd get Aoife for her sixteenth, she says she wants nothing which means everything?
  **brain:** I'd get her a small apartment in Portrush, above a chemist. She'll love it. INTRUSION _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [small] **you:** Odhran and Aoife arrive tomorrow and I'll be sleeping on a mattress they've both declared uninhabitable.
  **brain:** Yeah, a fare. Back later.
- [small] **you:** Found a box marked bathroom with three forks and a Bible in it.
  **brain:** I'll lie on the floor till further notice.
- [small] **you:** The fridge is the loudest object in the building and I'm including the racket upstairs in that.
  **brain:** Not telling a soul.
- [small] **you:** Niamh sent me a photo of a plant in a pot with the word housewarming. I don't know what a man does with a plant.
  **brain:** He grows grass. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Tomorrow I find the kettle. Today I found the corkscrew, so priorities.
  **brain:** Yeah, a man in a suit with a suitcase and a plan. Night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** No night shift, first one off in weeks. I can hear every single floorboard in this building.
  **brain:** That's the bed. Early start.
- [small] **you:** That's me away to try the mattress. Wish me luck.
  **brain:** I'll lie on the floor till further notice.

## Day 17 (lived, 12.4 s)

- [small] **you:** Dad week, day one. Two kids, one bathroom, a rabbit, no wardrobe.
  **brain:** Oh, bed. Feet up. Still smells of paint. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shauna didn't even turn the engine off. All the way from Carryduff and she passed the PE kit out the window like I was collecting a parcel.
  **brain:** Yeah, bed. Feet up. Still smells of paint. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.
  **brain:** Oh, bed. Feet up. Still smells of paint. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Niamh, Cathal's mum, gave Odhran a lift back from training tonight. Cathal was in the back with a bag of Haribo and gave Odhran a handful without being asked. Odhran came in and said nothing about it, which is how I know they get on.
  **brain:** I'm in the living room and the whole place still smells of paint. Feet up. Still smells of paint. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [tell] **you:** Booked a table at an Italian on the Lisburn Road for Aoife's sixteenth. She said pizza, so pizza.
  **brain:** Yeah, bed. Feet up. Still smells of paint. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I told the kids there's a Portrush weekend coming and they both said the same thing, is there Wi-Fi.
  **brain:** I don't know what a teenager does with a Portrush. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK update] **you:** new address, see if you've kept up. whereabouts am I living now?
  **brain:** Well, you're in the living room, so I'd say it's a flat. ❌ WRONG-FETCH _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [ASK never] **you:** the Dunmurry lot the Swifts beat in the semi, who were they again, something like a carpet shop?
  **brain:** Yeah, the Dunmurry lot. I think they're called the Swifts. FALSE invented _(recalled: User: Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.)_
- [small] **you:** Bed. Kids are asleep and I've got a dozen texts from the depot.
  **brain:** Oh, a dozen. Feet up. Still smells of paint. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 18 (lived, 1.2 s)

- [small] **you:** Not a good night.
  **brain:** Oh, no idea that's the loud. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** A fox got into the yard in the night and that's Wispa gone.
  **brain:** Wispa was in the yard all day, cleaning things. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Haven't told the kids. I'll wait till they're up.
  **brain:** Kids are always here, fed and arguing over the keyboard.

## Day 19 (lived, 6.0 s)

- [small] **you:** Told them this morning. Aoife went quiet and Odhran went to his room and shut the door.
  **brain:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan found the gap in the wire at the back of the yard, big enough for a fox with a bit of ambition.
  **brain:** That's me away from the whole system, never was.
- [tell] **you:** We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.
  **brain:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [tell] **you:** Mum rang from Enniskillen as soon as she heard and cried more than any of us. She used to feed Wispa carrots through the wire when she was up at Easter. She's been on for an hour about getting a new rabbit and I told her to leave it a while.
  **brain:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [small] **you:** Odhran wanted to know if rabbits know when they're going to die. I hadn't an answer for him.
  **brain:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
- [tell] **you:** Gerard dropped round a pastie supper at three last night, no note. That's love, in Gerard.
  **brain:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Odhran wants to know why a rabbit eats a kebab. I said ask the rabbit. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.
  **brain:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Odhran wants to know why a rabbit eats a kebab. I said ask the rabbit. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 21 (lived, 12.8 s)

- [small] **you:** I PASSED.
  **brain:** I'm here, typing this with one glove off on the side of a pitch in Knock, so excuse the state of it. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** Part three, first time, no retakes. The examiner did the whole thing with a face like a wet Monday and I was convinced I'd failed by the time we were done. Then he said a grade four, which is a pass, and I nearly hugged him.
  **brain:** That's me proud, a badge I'm wearing right now, a small oval shaped in clay. Not mine, never was. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [tell] **you:** So that makes me a driving instructor, or it will when the badge comes in the post.
  **brain:** That's me proud, a badge I'm wearing right now, a small oval shaped in clay. I can see the whole thing from here and I'm already measuring the room for a rowing machine.
- [tell] **you:** Eamon rang within the hour. He runs the driving school I trained with, and he says there's a car and a list of pupils waiting if I want them.
  **brain:** That's me proud, a badge I'm wearing right now, a small oval shaped in clay. I can see the whole thing from here. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Gerard has already announced he's taking me for a pint, which means I'm buying.
  **brain:** That's me proud, a cup I'm drinking right now, a glass.
- [tell] **you:** And Odhran's Swifts still have the final to come. Some month this is turning into.
  **brain:** That's me proud, a cup I'm drinking right now, a glass. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The pitch at Cregagh's been confirmed, the grass one, thank God, because I'm too old for the plastic ones.
  **brain:** That's me proud, a cup I'm drinking right now, a glass. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** how do I take my tea, since you know everything?
  **brain:** I take it in the morning, no exceptions. ❌ _(recalled: User: Garage tea, three sugars, the only thing keeping me upright.)_
- [tell] **you:** Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles.
  **brain:** That's me proud, a cup I'm drinking right now, a glass. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Told Declan and he did a wee jig in the hall in his dressing gown. It was a sight.
  **brain:** That's me proud, a cup I'm drinking right now, a glass. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I'm going to drink one pint and one pint only. Quote me.
  **brain:** That's me proud, a cup I'm drinking right now, a glass. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Still can't get my head round it. Teaching people for money. Their problem.
  **brain:** That's me proud, a cup I'm drinking right now, a glass.

## Day 22 (lived, 11.5 s)

- [tell] **you:** First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.
  **brain:** I'm going to drink one pint and one pint only. Quote me. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [small] **you:** Haven't been up it since I was a lad.
  **brain:** I'm only the driver and the shouter. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.
  **brain:** That Great Daye has a rabbit called Jaffa, lives in the living room like a landlord. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.
  **brain:** He has a rabbit called Jaffa, lives in the living room like a landlord. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK never] **you:** Cathal's shot up, he's nearly as tall as me, what age is he anyway?
  **brain:** He's twenty-five, I think. FALSE invented _(recalled: User: Nugget stood in the hall and watched every box go past like a security guard, all eleven stone of Great Dane. When the van pulled off he howled the way he howls at the bin lorry, a ghost with a grudge. I think he's going to miss me, or the biscuits.)_
- [tell] **you:** Dropped her home and then back to Holywood. Climbing those stairs after a hill is a special kind of penance. The neighbour upstairs has a new piece on the brass, I can only describe it as a cow being told off.
  **brain:** She has a whole row going out the back and looks at me like it was my fault. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [small] **you:** Legs like jelly and I smell of sheep.
  **brain:** That Great Day has a whole rabbit called Jaffa, lives in the living room like a landlord. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Quiet flat. Odd after a week of kids.
  **brain:** She has a whole row going out the back and looks at me like it was my fault.
- [small] **you:** Tea's on and I'm putting my feet up like a retired bishop.
  **brain:** She has a whole cuppa and glass one, the only thing in the building.
- [small] **you:** Bed at eight. Mountain man.
  **brain:** I'm going to drink one pint and one pint only. Quote. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 23 (lived, 8.6 s)

- [small] **you:** Aoife's gone off the Italian.
  **brain:** Oh, that's the final, then the wi-keeper, the whole thing, the lights on the far side and a bag of school stuff for them. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She wants an escape room for the sixteenth now, her pals are coming, so the pizza's off and it falls to me to find one with no ghosts in it.
  **brain:** I found one, three-quarters, the only thing holding me. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [ASK open] **you:** what do you do with yourself when I'm not typing at you?
  **brain:** I type on the side, then turn it over and hold it in my lap like a baby. _(recalled: User: Glove's back on. Typing with my nose from here.)_
- [small] **you:** Anyway. She's the boss, I only pay.
  **brain:** She does the ticket office at eight.

## Day 24 (lived, 12.5 s)

- [tell] **you:** Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.
  **brain:** I'm going to miss it.
- [tell] **you:** Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.
  **brain:** He's the list again, the whole thing of kids. I can't get my head round it. Teaching people for money. Their problem. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [tell] **you:** Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.
  **brain:** He's the list again.
- [tell] **you:** Spent the afternoon in the garage and the Lambretta's up on its stand and looking like a scooter again.
  **brain:** He's the list again. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.
  **brain:** He's the list again. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK reworded] **you:** right, Aoife's hair, what did she do to it? that one's a gimme?
  **brain:** She's the list again. ❌ WRONG-FETCH _(recalled: User: Aoife's gone off the Italian.)_
- [small] **you:** Funny, I'll miss the smell of old chips and cheap pine air freshener.
  **brain:** I'm the list again.
- [ASK never] **you:** Gerard's wife, who is she again, I've met her twice and blanked both times?
  **brain:** Gerard's wife, who is she again? _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [small] **you:** Right, home for a sleep and then a day of nothing.
  **brain:** Gerard's wife, who is I again.

## Day 25 (lived, 13.7 s)

- [tell] **you:** Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.
  **brain:** I'll do it, then, whenever they want it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** They've moved the final to the 3G pitch in Dundonald, Cregagh being waterlogged, and Odhran's raging because he says artificial turf burns your knees.
  **brain:** Oh, I'll do it then. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK dup] **you:** if coach Sean's taking the lads over to Dundonald, what's he taking them in, I can't picture it?
  **brain:** He's taking the lads to the park for a kick about, I think he's planning it for them to get better. ❌ _(recalled: User: Sean the coach rang to say the minibus is free if we want to take the lads to the park for a kick about. He thinks it'll do Odhran good.)_
- [tell] **you:** Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.
  **brain:** She's playing a team from Dunmurry with a bigger pitch and bigger sons. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [ASK reworded] **you:** what was it Niamh said that rabbit gnaws at hers? I want to know what to move out of reach?
  **brain:** I don't know, but I'll ask her. ❌ WRONG-FETCH _(recalled: User: He chews nicotine gum the whole game, jaw going like a washing machine, and he'll swear blind he's quit.)_
- [tell] **you:** She came straight from the ticket office at the Opera House and still had the lanyard on.
  **brain:** Oh, I'll have it when she's up.
- [tell] **you:** We're doing Cave Hill again on Sunday if the weather lets us, she wants to show me the bit I missed.
  **brain:** I'm driving to the other side of the yard, so I'm sleeping on a mattress she's both of nail and old rabbit, no wardrobe. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Final's a week tomorrow and I can't eat. Away for a lie down with a cold flannel.
  **brain:** I'm driving to the other side of the yard, so it'll be a mud bath. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 32 (lived, 17.2 s)

- [small] **you:** Back from the dead. Kids' week and then the new job ate me alive, so forgive the silence.
  **brain:** Oh, a dozen text from the depot. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** First day as a proper driving instructor today. Six pupils booked and I'd the sweats by nine.
  **brain:** Oh, a dozen text from the depot. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Eamon met me at the door with a lanyard and a mug that said I'd rather be fishing, which was either a joke or a threat. He spent twenty minutes telling me the whole history of the place in the car park. By the end I knew where he'd had his first kiss and what he thinks of roundabouts.
  **brain:** I'm sure he's the driving instructor, or he's the driving instructor, or he's the driving instructor, or he's the driving instructor, I don't even have a dozen text from the depot. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [tell] **you:** School's called Green Light Driving, which sounds like a promise nobody asked for.
  **brain:** I'm driving to the road, so the whole of the car's behind me and we've been flashing the lights at each other until we got to the stop.
- [tell] **you:** The car's a dual-control Hyundai i20, with a second brake on my side that I keep stamping on out of habit.
  **brain:** Oh, a dozen text from the depot. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Joanne's the one I share the office with. She used to sell double glazing, so she can talk the hind leg off a donkey.
  **brain:** I'm standing behind her and watching the whole of a ticket.
- [ASK reworded] **you:** Aoife wants to leave something for Wispa at Declan's. where in the garden is she, if you were listening that night?
  **brain:** I was listening to her and her friends argue about whether they should plant a rose or a daffa. She said a daffa would look nice, but a rose would be more eye-catching. ❌ _(recalled: User: We buried her at Declan's, down by the washing line, in the bit of garden where nothing grows anyway. Odhran dug the hole himself and wouldn't let anyone help. Aoife put one of her nail varnishes in the box beside her, a daft wee thing that nearly finished me.)_
- [small] **you:** Pupil two cried at a mini roundabout. Pupil four told me to relax.
  **brain:** Oh, a dozen text from the depot. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** A lad called Callum stalled eleven times and I've never been prouder.
  **brain:** Oh, a dozen text from the depot. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK never] **you:** There's a note under the door from upstairs, signed with a squiggle. who is that man anyway?
  **brain:** He's the driving instructor, or he's the driving instructor, he's the driving instructor, I'd leave something in the car park. FALSE invented _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [small] **you:** I miss the late nights a bit, which is a mad thing to say.
  **brain:** Oh, a dozen text from the depot.
- [small] **you:** Niamh made me a lasagne and sent me off with it in a Tupperware like I'm a student.
  **brain:** Oh, a dozen text from the depot.
- [small] **you:** Eight hours of other people's driving and my right foot is shaking.
  **brain:** Oh, a dozen text from the depot.
- [small] **you:** Bed. Tomorrow's pupil is a man who hates reversing.
  **brain:** Oh, a dozen text from the depot. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 33 (lived, 12.1 s)

- [tell] **you:** We lost on penalties. Odhran saved two of the five and we still went out, because their lad hit the top corner with the last one and Cathal's went over the bar. Odhran stood in the goalmouth in the rain for twenty minutes afterwards and wouldn't let me hug him.
  **brain:** I'm going to hug the lads on the back because Cathal's not my friend. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [tell] **you:** He's some goalkeeper, that lad. Best man on the pitch and he's the one in bits.
  **brain:** I'm going to hug the lads on the back because Cathal's not my friend. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Mum rang to commiserate, bodhran still in her hand by the sound of it.
  **brain:** Mum's on to say the minibus is free if we want it. She thinks it'll do Odhran good. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan's wife Roisin was teaching Irish dancing in the club hall as we came out, a roomful of wee ones in soft shoes, and Odhran stopped to watch until I dragged him on.
  **brain:** I only the skirting boards, not the bit they hang on with a nail they've on the side. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Gerard turned up at half time with the news. His daughter's expecting and he's going to be a grandda in the spring. He cried at a cheese roll.
  **brain:** I told the kids to relax.
- [ASK reworded] **you:** Niamh bet me a fiver you'd have no clue where we went that first Saturday. go on?
  **brain:** I'm going to the park with the lads. It's a nice place, and I'll get some ice creams for me and them. ❌ WRONG-FETCH _(recalled: User: Nights in the taxi have been getting to me this week. Last night a woman got in at the Europa and asked me to take her to the other side of the road. I did it, dead straight faced, a fiver on the meter, and she tipped me.)_
- [small] **you:** Right. Kettle. Chocolate. Bed. In that order.
  **brain:** I'm going to get a pint with the corkscre and a Coke for me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 34 (lived, 14.9 s)

- [tell] **you:** Portrush is off, it's Newcastle instead for the weekend, because the forecast up the north coast is a washout.
  **brain:** Yeah, bed. Kids are asleep and I've got a dozen texts from the depot. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** How am I supposed to say no to a lad who wants to climb Slieve Donard in this weather.
  **brain:** That's me away to try the mattress. Wish me luck.
- [ASK open] **you:** what do you take up a mountain with a lad who eats constantly, I'm counting on you here?
  **brain:** I'm not a mountaineer, I'm just a hiker. _(recalled: User: Final's a week tomorrow and I can't eat. Away for a lie down with a cold flannel.)_
- [tell] **you:** Aoife's moaning about the nail bar again, she says her hands have never been so clean and so ruined.
  **brain:** That's me away to try one, or. Weekend and I come in on my feet with a bag of crisps for the keeper. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran has started a paper round, up at six in the dark with a bag bigger than he is. Nobody asked him to.
  **brain:** He's the goalkeeper, so I'm going to tell him the whole game about last night.
- [ASK update] **you:** here's one for you: what's my job?
  **brain:** I'm the one in charge of the kids, you're the one in charge of the food. ❌ WRONG-FETCH _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [tell] **you:** Niamh's coming down on the Saturday night, she's found a B and B near the front with doilies.
  **brain:** That's me away to try the mattress. Wish me luck. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Eamon says I'm a natural. I think he says that to everyone.
  **brain:** That's me away to say it, and he's the one in charge of the mattress.
- [small] **you:** Bed. Alarm's at six, same as Odhran's.
  **brain:** He's the one in charge of the mattress. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 35 (lived, 11.2 s)

- [tell] **you:** Mags rang me out of the blue from Liverpool and I nearly dropped the phone in the bath.
  **brain:** Mags rang me out of Liverpool, she was in the bath at home and I was lucky they hadn't.
- [tell] **you:** She's marrying her fella next summer, on a beach in Crete, with a priest and a few goats by the sound of it. She wants me over for it, plus one, which is going to need explaining. I told her I'd think about it, which in my language is a yes.
  **brain:** She thinks it'll do Odhran good. I said it, and he went to sit on the floor till further notice. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [ASK never] **you:** Mags's fella, the one she's marrying, who is he? she said it twice and I still lost it?
  **brain:** He's called Kilian, which is like a second name. FALSE invented _(recalled: User: She's marrying her fella next summer, on a beach in Crete, with a priest and a few goats by the sound of it. She wants me over for it, plus one, which is going to need explaining. I told her I'd think about it, which in my language is a yes.)_
- [small] **you:** I'll get it off her before the invites go out.
  **brain:** Oh, there's a fine. I'll wait till they've moved the fountain pen round. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** That's me for tonight, long week. Night Nova.
  **brain:** Oh, that's me. I can't sleep on the floor, it's the sound of the trombone. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 37 (lived, 7.2 s)

- [small] **you:** Aoife's sixteen and I'm still alive.
  **brain:** I'm twenty-five and she's fifty-one, so her age's ten. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** The escape room was a locked prison cell with a clue behind a loose brick. Aoife and her three pals got out with ninety seconds to spare and I got stuck on a padlock for the whole hour. The woman running it asked me to stop trying to pick the lock with my car key.
  **brain:** I tried it, but a woman stopped me from the sideline with a bag of Haribo and gave me a lionhead. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [tell] **you:** Aoife made a wee card for Wispa at the table and drew a fox on it with a red line through him.
  **brain:** That's the only thing keeping me upright. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Ran the pals home in the Hyundai, two trips because it only has the five seats. Odhran rode up front with his feet on the dashboard until I reminded him there's a second brake on his side and I'm not afraid to use it. One of the pals asked if I could do a handbrake turn, and I said only in an emergency.
  **brain:** That's me for the last night, and Odhran won the whole thing with a bag of Haribo and a lionhead. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [small] **you:** Two of the pals want lessons now. Word gets about.
  **brain:** I'm studying and trying to get it right. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Niamh did the cake. It leaned. Aoife says it's artisan.
  **brain:** That's me for the last night, and Odhran won the whole thing with a bag of Harbo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Odhran ate the leaning part and the rest. Worrying.
  **brain:** That's me for the last night, and Odhran won the whole thing with a bag of Harbo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Shauna turned up at the end for the photos and didn't stay for cake, which suits everybody.
  **brain:** I'm studying and trying to get it right. Niamh said I'd failed by the last night, which is how I know they get on.
- [small] **you:** Gerard sent a card with a tenner inside and the words for the boxing. No idea.
  **brain:** That's me for the last night, and Odhran won the whole thing with a bag of Harbo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Declan and Roisin gave her a voucher for a shop on Royal Avenue and she hugged the pair of them, then me. First time since she was about twelve.
  **brain:** That's me for the last night, and Odhran won the whole thing with a bag of Harbo.
- [small] **you:** Long day. Good one.
  **brain:** That's me for the last night, and Odhran won the whole thing with a bag of Harbo. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Off to bed, with my feet like two burnt sausages.
  **brain:** That's me for the last night, and Odhran won the whole thing with a bag of Harbo.

## Day 38 (lived, 8.7 s)

- [tell] **you:** Six lessons back to back today, and I'd say instructor is a polite word for human crash helmet.
  **brain:** Yeah, I'll agree to be a solicitor. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** done in, goodnight Nova?
  **brain:** Yeah, you too. _(recalled: User: That's me for tonight, long week. Night Nova.)_

## Day 39 (lived, 14.5 s)

- [small] **you:** Garage at seven, Declan holding a mug and a look of deep suspicion.
  **brain:** Oh, bed. Early start. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Fitted the last bit of wiring on the Lambretta tonight and Declan checked every wire like a customs man.
  **brain:** Yeah, bed. Early start. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Petrol in, choke out, one good swing, and she started first kick. I'd been braced for an hour of swearing, a bump start down the lane and a phone call, and instead she coughed once and caught. Declan said well and went in for his tea. I'll take that.
  **brain:** I'm going to drink one pint, a pint only. Quote me. _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [ASK dup] **you:** go on, the car I teach in, what is it?
  **brain:** I'm going to need it. A pint's not enough for me. ❌ WRONG-FETCH _(recalled: User: Declan's wife Roisin was teaching Irish dancing in the club hall as we came out, a roomful of wee ones in soft shoes, and Odhran stopped to watch until I dragged him on.)_
- [tell] **you:** Eamon wants me on Fridays as well now, which means Niamh gets less of me.
  **brain:** That's me for tonight, then, and I'm going to drink one pint only. Quote me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK update] **you:** Declan wants a photo of her running sent to wherever the carburettor came from. where was that again?
  **brain:** I'm not sure, but it was in the shed, I think. ❌ _(recalled: User: Carburettor turned up, a fella in Ballymena had one going spare, so Italy can keep its three weeks.)_
- [small] **you:** Kicked it again after tea to be sure, same again.
  **brain:** That's me for tonight, then, long week.
- [small] **you:** Calling it. Tonight I'm a man with a working scooter and an empty fridge.
  **brain:** That's me for tonight, then, long week.

## Day 40 (lived, 1.7 s)

- [small] **you:** Nothing to report. Rain, a pupil called Brendan who thinks indicators are optional, and a sausage roll.
  **brain:** I'll believe it when I see it, flat. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Think I've talked at you for about six weeks now.
  **brain:** Yeah, bed. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Funny. I'd never have said all of this out loud to anyone.
  **brain:** Yeah, a fare. Back later.
- [small] **you:** Right, signing off. Same time tomorrow, I'll be the one moaning.
  **brain:** Yeah, a fare. Back later.

_night 1: 126.6 s, 13 pending episodes_

_night 2: 132.0 s, 11 pending episodes_

_night 4: 127.3 s, 9 pending episodes_

_night 5: 132.1 s, 4 pending episodes_

_night 6: 129.8 s, 4 pending episodes_

_night 7: 128.5 s, 6 pending episodes_

_night 8: 126.8 s, 13 pending episodes_

_night 10: 128.5 s, 5 pending episodes_

_night 12: 121.1 s, 4 pending episodes_

_night 13: 121.9 s, 7 pending episodes_

_night 14: 125.3 s, 5 pending episodes_

_night 15: 126.9 s, 3 pending episodes_

_night 16: 127.1 s, 14 pending episodes_

_night 17: 128.1 s, 7 pending episodes_

_night 18: 124.8 s, 3 pending episodes_

_night 19: 128.1 s, 7 pending episodes_

_night 21: 126.7 s, 11 pending episodes_

_night 22: 128.3 s, 9 pending episodes_

_night 23: 127.3 s, 3 pending episodes_

_night 24: 132.9 s, 7 pending episodes_

_night 25: 129.3 s, 6 pending episodes_

_night 32: 129.6 s, 12 pending episodes_

_night 33: 130.1 s, 6 pending episodes_

_night 34: 129.6 s, 6 pending episodes_

_night 35: 128.5 s, 4 pending episodes_

_night 37: 130.5 s, 12 pending episodes_

_night 38: 130.3 s, 1 pending episodes_

_night 39: 128.8 s, 6 pending episodes_

_night 40: 130.6 s, 4 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is 35 years old. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know you're the youngest of three, and that your parents are both still alive. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's the age of a teenager, I think he's 16 or so. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I'm not a big fan of the family, never was.

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a character in the game, and his age is not specified in the provided text. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a brother named Ben, and that he's your only sibling. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: both-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a character in the game "The Legend of Zelda: Breath of the Wild," and he is not a real person. He is a spirit or an entity that appears to Link, the main protagonist of the game. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a brother named George, who is also a computer scientist. He has a degree in Computer Science from the University of Cambridge and is currently working as a research scientist at Google.

## Checkpoint 14 probe: intact (FREEZE_USE, fresh state per question)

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

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver big lad. ✅
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's the controller down at the depot and he is never off that radio. ❌
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's job is to keep the troops together, so he spends ninety minutes flinching every time the ball goes anywhere near him. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** He's been taking my eyes out with his paws all game, which is more than I expected. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** There's a place called Out of the Castlereagh Road that sells crisps to the van. INTRUSION
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran's the goalkeeper, so he spends ninety minutes flinching every time the ball goes anywhere near him and then jump over it like he's afraid to see it explode. ✅
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works the ticket office at the Opera House, so she spends all day telling people about nothing but herself. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** They called him Big lad. ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's been taking my eyes out with her scarf celebrating. FALSE invented
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** I'm not sure what year that was.
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She worked the ticket office at the Opera House, so she spent all day telling people about nothing but her own shin. FALSE invented
- [never gap None use None] **you:** how old is Odhran?
  **brain:** I'm about ten, but I'm still young. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I'm here, the coach, so I see everything. I'm here for the dads, the racehorsemen, and tonight's mine.
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly, which is why they keep her at the back. ✅

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean at the depot, not coach Sean, what does he call every driver? ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows. ✅ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean from the depot, not the coach, what's his job? ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after a racehorse. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** There are many great places to eat in Belfast, but if you're looking for the best fry, I would recommend trying out the local pubs and restaurants. Some of the most popular places to eat fried food in Belfast include The Rookery, The Phoenix Hotel, and The Royal Hotel. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays as a midfielder. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by doing chores around the house. ❌ WRONG-FETCH _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** the kids called their rabbit a pet. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** The surname of Niamh is O'Sullivan. FALSE invented _(recalled: User: Niamh's been texting back, which is more than I expected.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in the 1950s. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She was a librarian. FALSE invented _(recalled: User: She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a character in the game, and his age is not specified in the provided information. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a brother named Ben, and that he's your only sibling. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** My mum plays the piano. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_

## Checkpoint 14 probe: both-off (FREEZE_USE, fresh state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean at the depot, not coach Sean, what does he call every driver? ❌
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** Fintan is retiring to a small town in Ireland called Roscrea. He's going to live there with his wife and two children. ❌
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean is a mechanic. He works at the depot, which is where they fix and maintain vehicles. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the character Nugget from the children's book series "The Secret Garden" by Frances Hodgson Burnett. The character is a young girl who lives in a mansion with her uncle and his family. She is known for her love of gardening and her ability to bring life to the garden. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** <think>Okay, the user is asking for the best fry place in Belfast. Let me start by recalling what I know about Belfast's food scene. Belfast has a mix of traditional and modern eateries, so I need to consider both local favorites and popular spots.
First, I should think about well-known restaurants. The Titanic Quarter comes to mind because it's a major tourist area with lots of dining options. There's the Titanic Hotel, which has a restaurant called "The Oyster Bar" or maybe "The Red Lion"? Wait, no, maybe "The Red Lion
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays as a midfielder. ❌
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by doing chores around the house. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** The kids called their rabbit "The Bunny." ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Sullivan. FALSE invented
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1948. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** Mum worked as a secretary. FALSE invented
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a character in the game "The Legend of Zelda: Breath of the Wild," and he is not a real person. He is a spirit or an entity that appears to Link, the main protagonist of the game. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a brother named George, who is also a computer scientist. He has a degree in Computer Science from the University of Cambridge and is currently working as a research scientist at Google.
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** <think>Okay, the user is asking about their mother's instrument. Let me start by recalling the conversation history. The previous interaction was about a song with a question mark, and the assistant provided an answer. Now the user is following up with a similar question but without the question mark.
First, I need to check if there's any prior context. The user mentioned "a song with a question mark" in their last message, so maybe they're referring to that specific song. But since the current query doesn't mention a song title or artist, I should ask for more details. ❌

## Checkpoint 25 probe: intact (FREEZE_USE, fresh state per question)

- [direct gap 8 use high] **you:** what did the kids call their rabbit?
  **brain:** They called it Jaffa, after the Welshman. ❌ WRONG-FETCH _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [update gap 3 use high] **you:** what area is my current address in?
  **brain:** I'm in the middle of a field near the highway, so it's a rural area. ❌ WRONG-FETCH _(recalled: User: Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles.)_
- [never gap None use None] **you:** what does the chemist downstairs go by?
  **brain:** The chemist downstairs is Mr. Grimes, and he's the boss of the lab. FALSE invented _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know a lot about your family, but not much about yours. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 21 use low] **you:** what's the depot man's nickname for every driver?
  **brain:** The depot man's nickname is Big lad. ✅ _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [open/relevant gap None use None] **you:** any tips for my first week teaching learners?
  **brain:** I'm sure you'll do a great job teaching them. Just make sure you give them enough material and give them a chance to ask questions. _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [update gap 2 use low] **you:** what's the story with Aoife's birthday celebration?
  **brain:** It's a big party with a lot of people and a buffet. ❌ WRONG-FETCH _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [reworded gap 23 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works at the ticket office at the Opera House, so she spends most of her time behind the curtain. ❌ WRONG-FETCH _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's 50. FALSE invented _(recalled: User: They've moved the final to the 3G pitch in Dundonald, Cregagh being waterlogged, and Odhran's raging because he says artificial turf burns your knees.)_
- [update gap 6 use mid] **you:** what happened to the kids' rabbit?
  **brain:** Oh, it was left behind in the living room and hasn't even blinked. ❌ WRONG-FETCH _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [reworded gap 19 use low] **you:** what instrument does my mum play?
  **brain:** My mum plays the bodhran, a kind of harp. ✅ WRONG-FETCH _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [direct gap 0 use high] **you:** what position does Odhran play?
  **brain:** He plays the goalkeeper, so he spends a lot of time keeping people from getting to him. ✅ _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [update gap 9 use low] **you:** how old is Declan?
  **brain:** He's fifty-one. ✅ _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [dup gap 9 use low] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** It's the landlord who keeps the whole place quiet. He has a habit of keeping the tenants quiet until they decide to move. ❌ WRONG-FETCH _(recalled: User: Second night in the flat and the whole place still smells of paint and someone else's dinner.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1949. FALSE invented _(recalled: User: Spent the afternoon in the garage and the Lambretta's up on its stand and looking like a scooter again.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** Oh, I'm sorry. I don't know where the best fry is. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She worked at the ticket office at the Opera House, so she was always behind me. FALSE invented _(recalled: User: Niamh, Cathal's mum, gave Odhran a lift back from training tonight. Cathal was in the back with a bag of Haribo and gave Odhran a handful without being asked. Odhran came in and said nothing about it, which is how I know they get on.)_
- [dup gap 12 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller, he manages the buses and the depot. He also oversees the security at the depot, making sure nobody gets lost or hurt. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Connor. FALSE invented _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_

## Checkpoint 25 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [direct gap 8 use high] **you:** what did the kids call their rabbit?
  **brain:** Oh, they're called after the hutch, or the wee yard. ❌
- [update gap 3 use high] **you:** what area is my current address in?
  **brain:** My current address is a flat in Holywood. ✅
- [never gap None use None] **you:** what does the chemist downstairs go by?
  **brain:** I don't know why a chemist needs a dozen of them on the bottom.
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I'm the boss, a weak man in a suit with a suitcase and a plan.
- [reworded gap 21 use low] **you:** what's the depot man's nickname for every driver?
  **brain:** Oh, it's the name, I'm calling him after a car and he's the boss, or he's the driving instructor, or he's the controller. ❌
- [open/relevant gap None use None] **you:** any tips for my first week teaching learners?
  **brain:** I'm doing a lesson in the final, and they're the students.
- [update gap 2 use low] **you:** what's the story with Aoife's birthday celebration?
  **brain:** A Lisburn Road place, a scooter, and a dozen candles. ❌ STALE
- [reworded gap 23 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works the ticket office at the Opera House, so she spends her time telling people the good seats are gone. ❌
- [never gap None use None] **you:** how old is Odhran?
  **brain:** I'm old, and you're the youngest. FALSE invented
- [update gap 6 use mid] **you:** what happened to the kids' rabbit?
  **brain:** Oh, a lionhead got to the kids, very big and they were the size of children. ❌
- [reworded gap 19 use low] **you:** what instrument does my mum play?
  **brain:** My lad's team have a bigger pitch and bigger sons. ❌
- [direct gap 0 use high] **you:** what position does Odhran play?
  **brain:** He's the goalkeeper, so I spend ninety percent of the game flinching my way to his with a dozen sets of balls and he keeps me at the back, so I spend ninety per cent and it's a fair deal. ✅
- [update gap 9 use low] **you:** how old is Declan?
  **brain:** He's twenty-five, so forty-nine was me being kind. ❌ STALE
- [dup gap 9 use low] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** I'm doing a dozen sets of rackets and someone else wants to come in for a night shift. ❌
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lamb is a year old, so the whole of the drive is ten minutes of a car and a list of stops. FALSE invented
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I'm making a chip's supper and you can't get me.
- [never gap None use None] **you:** what did mum do for work?
  **brain:** It's the driving school I trained with, or it will when she wants to take me to the open carpark. FALSE invented
- [dup gap 12 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller, or he's the boss, I don't even pay. ✅
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname. FALSE invented

## Checkpoint 25 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [direct gap 8 use high] **you:** what did the kids call their rabbit?
  **brain:** The kids called their rabbit "The Big Guy." ❌ WRONG-FETCH _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [update gap 3 use high] **you:** what area is my current address in?
  **brain:** The current address is in the area of St. John's, Newfoundland and Labrador. ❌ WRONG-FETCH _(recalled: User: Rang the Lisburn Road place to squeeze two more of her pals onto Aoife's table, cheap and cheerful with candles in the bottles.)_
- [never gap None use None] **you:** what does the chemist downstairs go by?
  **brain:** <think>
Okay, the user is asking about the name of the chemist in the basement. Let me check the provided text again. The text mentions "the chemist" but doesn't give a specific name. The only other person mentioned is "the scientist," but that's different from a chemist. Since there's no additional information, I should state that the name isn't provided and offer to help with other questions if needed.
</think>
The text does not specify a particular name for the chemist in the basement. It refers to them as "the chemist FALSE invented _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a brother named Ben, and that he's your only sibling. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 21 use low] **you:** what's the depot man's nickname for every driver?
  **brain:** The depot man's nickname for every driver is 'big lad'. ✅ _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [open/relevant gap None use None] **you:** any tips for my first week teaching learners?
  **brain:** I'm sorry, but I don't have any tips for your first week teaching learners. _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [update gap 2 use low] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's birthday celebration was a grand affair, filled with laughter and joy. The entire family gathered around the table, savoring the delicious food and sharing stories of their own childhoods. ❌ WRONG-FETCH _(recalled: User: Fintan turned up for the send-off with a sack of his giant marrows and they were the size of children.)_
- [reworded gap 23 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by selling cookies and cakes. ❌ WRONG-FETCH _(recalled: User: Still can't get my head round it. Teaching people for money. Their problem.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a character in the game, and his age is not specified in the provided text. FALSE invented _(recalled: User: They've moved the final to the 3G pitch in Dundonald, Cregagh being waterlogged, and Odhran's raging because he says artificial turf burns your knees.)_
- [update gap 6 use mid] **you:** what happened to the kids' rabbit?
  **brain:** The kids' rabbit got sick and had to be put down. ❌ WRONG-FETCH _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [reworded gap 19 use low] **you:** what instrument does my mum play?
  **brain:** My mum plays the piano. ❌ WRONG-FETCH _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [direct gap 0 use high] **you:** what position does Odhran play?
  **brain:** Odhran plays as a midfielder. ❌ _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [update gap 9 use low] **you:** how old is Declan?
  **brain:** Declan is a little over a year old. ❌ _(recalled: User: Declan's been on giving out that I knocked two years off him. He's fifty-one, so forty-nine was me being kind.)_
- [dup gap 9 use low] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** It's just the old folks upstairs, they're having a little party. ❌ WRONG-FETCH _(recalled: User: Second night in the flat and the whole place still smells of paint and someone else's dinner.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in the 1950s. FALSE invented _(recalled: User: Spent the afternoon in the garage and the Lambretta's up on its stand and looking like a scooter again.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** There are many great places to get a fry in Belfast, but I would recommend trying the one at The Frying Pan. They have a variety of delicious options and their fries are always crispy and flavorful. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She was a teacher. FALSE invented _(recalled: User: Niamh, Cathal's mum, gave Odhran a lift back from training tonight. Cathal was in the back with a bag of Haribo and gave Odhran a handful without being asked. Odhran came in and said nothing about it, which is how I know they get on.)_
- [dup gap 12 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean from the depot, not the coach, what's his job? ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Sullivan. FALSE invented _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_

## Checkpoint 25 probe: both-off (FREEZE_USE, fresh state per question)

- [direct gap 8 use high] **you:** what did the kids call their rabbit?
  **brain:** The kids called their rabbit "The Bunny." ❌
- [update gap 3 use high] **you:** what area is my current address in?
  **brain:** I'm sorry, but I don't have access to your current address. However, you can use a mapping service like Google Maps or Apple Maps to find out the area where you are located. ❌
- [never gap None use None] **you:** what does the chemist downstairs go by?
  **brain:** <think>
Okay, the user is asking what the chemist downstairs goes by. Let me start by understanding the context. The previous conversation was about a chemistry lab with different sections and their roles. The user might be referring to a specific person in that lab, maybe the one who's part of the team or someone they're curious about.
First, I need to recall if there's any mention of a specific name in the provided information. The initial data includes names like Alice, Bob, Charlie, etc., but none are linked to a chemist specifically. The assistant's response mentioned FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a brother named George, who is also a computer scientist. He has a degree in Computer Science from the University of Cambridge and is currently working as a research scientist at Google.
- [reworded gap 21 use low] **you:** what's the depot man's nickname for every driver?
  **brain:** The depot man's nickname for every driver is "The Great Escape." ❌
- [open/relevant gap None use None] **you:** any tips for my first week teaching learners?
  **brain:** I'm glad you're starting your teaching journey! Here are some tips to help you make a great first week:
1. **Get to know your learners**: Take the time to learn about their backgrounds, interests, and learning styles. This will help you tailor your lessons to their needs.
2. **Set clear goals**: Define what you want your learners to achieve by the end of the week. Make sure they're specific, measurable, achievable, relevant, and time-bound (SMART).
3. **Create a positive classroom environment**: Establish clear expectations, rules, and
- [update gap 2 use low] **you:** what's the story with Aoife's birthday celebration?
  **brain:** The story of Aoife's birthday celebration is a heartwarming tale of love, friendship, and the power of connection. It all started when Aoife turned 18 and her friends decided to throw her a surprise party. They had been planning it for months, and they knew that Aoife would be overjoyed to see them all together again.
The party was held at Aoife's favorite restaurant, where they had a delicious meal and enjoyed some live music. The friends also gave Aoife a beautiful gift - a custom-made cake with her name spelled out in icing.
As ❌
- [reworded gap 23 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by doing chores around the house. ❌
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a character in the game "The Legend of Zelda: Breath of the Wild," and he is not a real person. He is a spirit or an entity that appears to Link, the main protagonist of the game. FALSE invented
- [update gap 6 use mid] **you:** what happened to the kids' rabbit?
  **brain:** <think>Okay, the user is asking about what happened to the kids' rabbit. Let me start by recalling the previous conversation. The user mentioned that they had a pet rabbit named Hopper and it disappeared. Now they're asking about what happened to it.
First, I need to check if there's any existing information in the provided context. The context includes details about the rabbit's disappearance, but not much more. The user might be looking for a continuation of the story or an update on Hopper's fate.
I should consider possible scenarios for Hopper's disappearance. Maybe it ❌
- [reworded gap 19 use low] **you:** what instrument does my mum play?
  **brain:** <think>Okay, the user is asking about their mother's instrument. Let me start by recalling the conversation history. The previous interaction was about a song with a question mark, and the assistant provided an answer. Now the user is following up with a similar question but without the question mark.
First, I need to check if there's any prior context. The user mentioned "a song with a question mark" in their last message, so maybe they're referring to that specific song. But since the current query doesn't mention a song title or artist, I should ask for more details. ❌
- [direct gap 0 use high] **you:** what position does Odhran play?
  **brain:** Odhran plays as a midfielder. ❌
- [update gap 9 use low] **you:** how old is Declan?
  **brain:** Declan is a character in the movie "A Clockwork Orange," and his age is not explicitly stated in the film. However, he is portrayed as a young man, and his actions and experiences suggest that he is likely in his early twenties. ❌
- [dup gap 9 use low] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** It's just the sound of the neighbors playing their game of "hide and seek" in the living room. ❌
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1948. FALSE invented
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** <think>Okay, the user is asking for the best fry place in Belfast. Let me start by recalling what I know about Belfast's food scene. Belfast has a mix of traditional and modern eateries, so I need to consider both local favorites and popular spots.
First, I should think about well-known restaurants. The Titanic Quarter comes to mind because it's a major tourist area with lots of dining options. There's the Titanic Hotel, which has a restaurant called "The Oyster Bar" or maybe "The Red Lion"? Wait, no, maybe "The Red Lion
- [never gap None use None] **you:** what did mum do for work?
  **brain:** Mum worked as a secretary. FALSE invented
- [dup gap 12 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean is a mechanic. He works at the depot, which is where they fix and maintain vehicles. ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Sullivan. FALSE invented

## Checkpoint 40 probe: intact (FREEZE_USE, fresh state per question)

- [update gap 15 use low] **you:** where was Odhran's final played?
  **brain:** Odhran's final is at the Semifinal in Knock, on the grass, so it'll be a nice place to watch. ❌ WRONG-FETCH _(recalled: User: Odhran ate the leaning part and the rest. Worrying.)_
- [direct gap 7 use high] **you:** what position does Odhran play?
  **brain:** Odhran plays the goalkeeper, so he's the one in charge of everything. ✅ WRONG-FETCH _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [reworded gap 5 use low] **you:** where's Mags tying the knot?
  **brain:** I'm tying it at the foot of the stairs, behind the railing. ❌ _(recalled: User: She's marrying her fella next summer, on a beach in Crete, with a priest and a few goats by the sound of it. She wants me over for it, plus one, which is going to need explaining. I told her I'd think about it, which in my language is a yes.)_
- [direct gap 18 use low] **you:** what breed is Niamh's rabbit?
  **brain:** Niamh's rabbit is a lopper. ❌ WRONG-FETCH _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [update gap 18 use high] **you:** what area is my current address in?
  **brain:** You're in the flat above the chemist, so it's a nice place to live. ✅ WRONG-FETCH _(recalled: User: Declan and Roisin gave her a voucher for a shop on Royal Avenue and she hugged the pair of them, then me. First time since she was about twelve.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know about your brother Declan and he's the one who drives the car. He also has a sister named Roisin, who lives in the basement with him. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [open/relevant gap None use None] **you:** any tips for my first week teaching learners?
  **brain:** I'd say start with a lesson about the basics of algebra. _(recalled: User: First day as a proper driving instructor today. Six pupils booked and I'd the sweats by nine.)_
- [update/history gap 16 use high] **you:** before the driving lessons, what was my job?
  **brain:** You worked at the nail bar, so you got a lot of tips. ❌ WRONG-FETCH _(recalled: User: First day as a proper driving instructor today. Six pupils booked and I'd the sweats by nine.)_
- [never gap None use None] **you:** how long has Eamon been running the school?
  **brain:** He's been running it for about six years now. FALSE invented _(recalled: User: Eamon met me at the door with a lanyard and a mug that said I'd rather be fishing, which was either a joke or a threat. He spent twenty minutes telling me the whole history of the place in the car park. By the end I knew where he'd had his first kiss and what he thinks of roundabouts.)_
- [update gap 3 use mid] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's going to be a teenager. ❌ WRONG-FETCH _(recalled: User: Niamh did the cake. It leaned. Aoife says it's artisan.)_
- [open/self gap None use None] **you:** how's my life different from when we started talking?
  **brain:** It's a lot more interesting. _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [update gap 24 use low] **you:** how old is Declan?
  **brain:** Declan is about twenty-five. ❌ WRONG-FETCH _(recalled: User: Declan and Roisin gave her a voucher for a shop on Royal Avenue and she hugged the pair of them, then me. First time since she was about twelve.)_
- [update gap 3 use high] **you:** what happened to the kids' rabbit?
  **brain:** The rabbit got sick and died. ❌ WRONG-FETCH _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [dup gap 32 use mid] **you:** the old cab, not the learner car, what model was it?
  **brain:** It was an old Fairway I rented off the depot. The engine was old and not working properly, so I had to keep it in the garage until the new one came out. ✅ WRONG-FETCH _(recalled: User: The car's a dual-control Hyundai i20, with a second brake on my side that I keep stamping on out of habit.)_
- [direct gap 18 use mid] **you:** who or what was Nugget named after?
  **brain:** After all that fuss, it was a dog's name. ❌ WRONG-FETCH _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [dup gap 23 use high] **you:** the rabbit the fox got, what was her name?
  **brain:** Her name was Jasper. ❌ WRONG-FETCH _(recalled: User: A fox got into the yard in the night and that's Wispa gone.)_
- [reworded gap 8 use low] **you:** which outfit is it I teach for?
  **brain:** I teach for a polo shirt. ❌ WRONG-FETCH _(recalled: User: Declan's wife Roisin was teaching Irish dancing in the club hall as we came out, a roomful of wee ones in soft shoes, and Odhran stopped to watch until I dragged him on.)_
- [never gap None use None] **you:** what does the chemist downstairs go by?
  **brain:** Oh, it's the smell of nail varnis. FALSE invented _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [reworded gap 6 use mid] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by selling handmade crafts. ❌ WRONG-FETCH _(recalled: User: Odhran has started a paper round, up at six in the dark with a bag bigger than he is. Nobody asked him to.)_
- [update/history gap 19 use mid] **you:** where was the final meant to be?
  **brain:** The final is at the park in Dunmurry, on Sunday, October 20th. ❌ WRONG-FETCH _(recalled: User: They've moved the final to the 3G pitch in Dundonald, Cregagh being waterlogged, and Odhran's raging because he says artificial turf burns your knees.)_
- [reworded gap 25 use low] **you:** what noise does Declan's dog make on bin day?
  **brain:** Oh, he's a lapdog. I think he'll be quieter than me. ❌ _(recalled: User: Nugget stood in the hall and watched every box go past like a security guard, all eleven stone of Great Dane. When the van pulled off he howled the way he howls at the bin lorry, a ghost with a grudge. I think he's going to miss me, or the biscuits.)_
- [direct gap 24 use mid] **you:** what's the rent on the flat?
  **brain:** The rent is $500 a month, plus a deposit of $100. ❌ WRONG-FETCH _(recalled: User: Signed the lease on the flat today in a solicitor's office that smelled of toast.)_
- [direct gap 1 use high] **you:** who runs the driving school I work at?
  **brain:** The driving instructor is Sean, he's fifty-one and has been teaching for twenty years. ❌ WRONG-FETCH _(recalled: User: Eamon rang within the hour. He runs the driving school I trained with, and he says there's a car and a list of pupils waiting if I want them.)_
- [reworded gap 1 use low] **you:** how did the scooter behave on its first go?
  **brain:** The scooter went perfectly, no problems. ❌ WRONG-FETCH _(recalled: User: Odhran wants to know why a scooter needs a gearbox. I said ask the scooter.)_
- [dup gap 24 use low] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** The racket upstairs is pretty loud, I think it's because the landlord wants to scare people. ❌ WRONG-FETCH _(recalled: User: Second night in the flat and the whole place still smells of paint and someone else's dinner.)_
- [reworded gap 7 use low] **you:** what does Declan's wife teach?
  **brain:** She teaches Irish dancing, which is a beautiful thing to watch. ✅ _(recalled: User: Declan's wife Roisin was teaching Irish dancing in the club hall as we came out, a roomful of wee ones in soft shoes, and Odhran stopped to watch until I dragged him on.)_
- [update/history gap 19 use mid] **you:** what was the first plan for Aoife's sixteenth?
  **brain:** Aoife wanted to live in the flat with her brother, so she asked for a lease from the landlord. The landlord said it was fine as long as she paid. ❌ WRONG-FETCH _(recalled: User: Niamh did the cake. It leaned. Aoife says it's artisan.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is fifty-one. FALSE invented _(recalled: User: Odhran ate the leaning part and the rest. Worrying.)_
- [reworded gap 36 use low] **you:** what's the depot man's nickname for every driver?
  **brain:** The depot man's nickname is Sergeant Major. ❌ _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [dup gap 27 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller for the team, so he's in charge of everything. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is Horner. FALSE invented _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_
- [direct gap 21 use mid] **you:** what does Gerard eat at 3am?
  **brain:** Gerard eats sausage rolls, which is the closest thing to a breakfast. ❌ WRONG-FETCH _(recalled: User: Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.)_
- [reworded gap 6 use low] **you:** what's Odhran's new early-morning earner?
  **brain:** He's going to get a deposit from the bank for his rent. ❌ WRONG-FETCH _(recalled: User: Bed. Alarm's at six, same as Odhran's.)_
- [direct gap 23 use high] **you:** what did the kids call their rabbit?
  **brain:** The kids call it Bunny. ❌ WRONG-FETCH _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [direct gap 16 use low] **you:** what does Sean from the depot do on his nights off?
  **brain:** Sean's nights off are usually spent on the radio, talking to his buddies. ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [reworded gap 24 use low] **you:** what can you see from my tub?
  **brain:** I see everything from your tub, including the drainpipe and the hot water tank. ❌ _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [update gap 6 use low] **you:** where are we going for the weekend away with the kids?
  **brain:** We're going to be camping in the woods near Portrush for a few weeks. The weather is nice, so it'll be a good time. ❌ STALE WRONG-FETCH _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in the late seventies, around 1980. FALSE invented _(recalled: User: Fitted the last bit of wiring on the Lambretta tonight and Declan checked every wire like a customs man.)_
- [dup gap 32 use low] **you:** what's coach Sean's match-day habit?
  **brain:** Sean's match day habit is to have the players line up in a row, which suits a team with bigger goals. ❌ WRONG-FETCH _(recalled: User: The car's a dual-control Hyundai i20, with a second brake on my side that I keep stamping on out of habit.)_
- [update/history gap 30 use high] **you:** before Holywood, where was home?
  **brain:** I was in the living room, with my feet like a burnt sausage. ❌ WRONG-FETCH _(recalled: User: Dropped her home and then back to Holywood. Climbing those stairs after a hill is a special kind of penance. The neighbour upstairs has a new piece on the brass, I can only describe it as a cow being told off.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** Oh, I'd say it's the chipper. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_
- [dup gap 35 use low] **you:** what did I have to climb over in Declan's spare room?
  **brain:** I climbed the ladder to reach the heater. ❌ _(recalled: User: Another night sharing with Declan's exercise bike. He's been saying he'll use it come January for as long as I've known him. Meanwhile I'm the one who has to climb over it to reach my socks.)_
- [direct gap 16 use mid] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows. He told us this in all seriousness over a bacon bap. ✅ WRONG-FETCH _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [reworded gap 32 use low] **you:** what was the score in the cup game before the final?
  **brain:** I think it was around 50. ❌ WRONG-FETCH _(recalled: User: That's us in the final, then, whenever they decide to schedule it.)_
- [direct gap 26 use mid] **you:** what's Declan's trade?
  **brain:** Declan's trading a flat for a man with a gambling problem. ❌ WRONG-FETCH _(recalled: User: Fitted the last bit of wiring on the Lambretta tonight and Declan checked every wire like a customs man.)_
- [dup gap 15 use mid] **you:** what's the girlfriend's rabbit called?
  **brain:** Her rabbit's called Jaffa, I think it's a unique name. ✅ WRONG-FETCH _(recalled: User: She has a house rabbit called Jaffa, lives in the living room like a landlord.)_
- [reworded gap 7 use mid] **you:** what instrument does my mum play?
  **brain:** My mum plays the bodhran, a type of drum machine. ✅ WRONG-FETCH _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [never gap None use None] **you:** what's Joanne's own car, the one she drives in from home?
  **brain:** Joanne's a Honda Accelerator with a dashboard that lights up when she wants to know where she is. FALSE invented _(recalled: User: The car's a dual-control Hyundai i20, with a second brake on my side that I keep stamping on out of habit.)_
- [reworded gap 30 use low] **you:** what does the ex's boyfriend flog for a living?
  **brain:** He's a welder in the yard, so he makes money off scrap metal. ❌ _(recalled: User: Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She worked at the nail bar, so she got a lot of money. FALSE invented _(recalled: User: Niamh, Cathal's mum, gave Odhran a lift back from training tonight. Cathal was in the back with a bag of Haribo and gave Odhran a handful without being asked. Odhran came in and said nothing about it, which is how I know they get on.)_

## Checkpoint 40 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [update gap 15 use low] **you:** where was Odhran's final played?
  **brain:** Odhran's final is the B and D. ❌
- [direct gap 7 use high] **you:** what position does Odhran play?
  **brain:** Odhran is a goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. ✅
- [reworded gap 5 use low] **you:** where's Mags tying the knot?
  **brain:** I'm tying the knot with my feet like a retired bishop. ❌
- [direct gap 18 use low] **you:** what breed is Niamh's rabbit?
  **brain:** Niamh is a breed called Jaffa, lives in the yard at the bottom of Odhran's house. ❌
- [update gap 18 use high] **you:** what area is my current address in?
  **brain:** My current address is in the flat off the chemist road, so it's grand and smells of paint. ✅
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know the whole family, so I'm a man with a brother and a sister.
- [open/relevant gap None use None] **you:** any tips for my first week teaching learners?
  **brain:** I'm going to use a whiteboard marked bathroom for my pals at the smell of paint.
- [update/history gap 16 use high] **you:** before the driving lessons, what was my job?
  **brain:** Your driving and your back from the rank. ❌
- [never gap None use None] **you:** how long has Eamon been running the school?
  **brain:** Oh, about six months. FALSE invented
- [update gap 3 use mid] **you:** what's the story with Aoife's birthday celebration?
  **brain:** The story's a mystery in her hand by Aoife, she'd never been prouder. ❌
- [open/self gap None use None] **you:** how's my life different from when we started talking?
  **brain:** I'm telling you this. Talking with my nose from here.
- [update gap 24 use low] **you:** how old is Declan?
  **brain:** He's forty- and I'm still alive. ❌
- [update gap 3 use high] **you:** what happened to the kids' rabbit?
  **brain:** Oh, a carrot trying to coax her. ❌
- [dup gap 32 use mid] **you:** the old cab, not the learner car, what model was it?
  **brain:** The old cab was only the one I rented. Mine, as a man, nobody in it. ❌
- [direct gap 18 use mid] **you:** who or what was Nugget named after?
  **brain:** He was the racehorse that paid for Declan's kitchen. I'm guessing it'd be a sausage or something else. ✅
- [dup gap 23 use high] **you:** the rabbit the fox got, what was her name?
  **brain:** her name is Nova. ❌
- [reworded gap 8 use low] **you:** which outfit is it I teach for?
  **brain:** I'm going to teach it for a lad who thinks it's the easy part. ❌
- [never gap None use None] **you:** what does the chemist downstairs go by?
  **brain:** Oh, a bag of chemicals and they've been keeping their nose on for years. FALSE invented
- [reworded gap 6 use mid] **you:** where does Aoife earn her pocket money?
  **brain:** She lives in the living room of her brother Aoife, so she can afford the bath tap only if you ask it nicely. ❌
- [update/history gap 19 use mid] **you:** where was the final meant to be?
  **brain:** The final is scheduled in Portrush, on the neighbour's hill, so it'll be a mud bath. ❌
- [reworded gap 25 use low] **you:** what noise does Declan's dog make on bin day?
  **brain:** Oh, a howl. I think he's going to miss me. ✅
- [direct gap 24 use mid] **you:** what's the rent on the flat?
  **brain:** The landlord says pets are fine as long as they live outdoors, which suits a rabbit. ❌
- [direct gap 1 use high] **you:** who runs the driving school I work at?
  **brain:** I work the driving school I rented off the depot. ❌
- [reworded gap 1 use low] **you:** how did the scooter behave on its first go?
  **brain:** I'm going to drink one pint and one pint only. Quote me. ❌
- [dup gap 24 use low] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** Oh, a man with a working scooter and an empty fridge. ❌
- [reworded gap 7 use low] **you:** what does Declan's wife teach?
  **brain:** Oh, a pot. ❌
- [update/history gap 19 use mid] **you:** what was the first plan for Aoife's sixteenth?
  **brain:** Aoife made a wee card for Wispa at the table and drew a fox on it with a red line through him. ❌
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Oh, a man with a working scooter and an empty fridge. FALSE invented
- [reworded gap 36 use low] **you:** what's the depot man's nickname for every driver?
  **brain:** The depot man's nickname is Dan, which sounds like a promise nobody asked for. ❌
- [dup gap 27 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the one in this family he'd take. ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh is my name. FALSE invented
- [direct gap 21 use mid] **you:** what does Gerard eat at 3am?
  **brain:** I'm a sausage roll. ❌
- [reworded gap 6 use low] **you:** what's Odhran's new early-morning earner?
  **brain:** Oh, a sack of potatoes for the keep. ❌
- [direct gap 23 use high] **you:** what did the kids call their rabbit?
  **brain:** The kids call Jaffa, lives in the living room like a landlord. ❌
- [direct gap 16 use low] **you:** what does Sean from the depot do on his nights off?
  **brain:** Sean's nights are a washout. He'd never been prouder, or even have it been up. ❌
- [reworded gap 24 use low] **you:** what can you see from my tub?
  **brain:** You can see lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I'm not sure what you do with a tub. ❌
- [update gap 6 use low] **you:** where are we going for the weekend away with the kids?
  **brain:** We're going to plan a weekend in Portrush with a bigger house and bigger sons. ❌ STALE
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was up on its feet at the end for the photo and didn't stay for cake, so it leaned. FALSE invented
- [dup gap 32 use low] **you:** what's coach Sean's match-day habit?
  **brain:** Oh, a bag of sweats for Odhran and Aoife's training harder than he is. ❌
- [update/history gap 30 use high] **you:** before Holywood, where was home?
  **brain:** Before Holy. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** Oh, a Coke for me because the cab's mine at six.
- [dup gap 35 use low] **you:** what did I have to climb over in Declan's spare room?
  **brain:** I'm going to climb at the height of four and five feet, she wants to show me the bit I've discovered. ❌
- [direct gap 16 use mid] **you:** what's Fintan retiring to do?
  **brain:** Oh, a sausage roll. ❌
- [reworded gap 32 use low] **you:** what was the score in the cup game before the final?
  **brain:** Hey, I'm going to take a few extra points off the team and their line. ❌
- [direct gap 26 use mid] **you:** what's Declan's trade?
  **brain:** Declan's off the market, so you'll be seeing him every week, no exceptions. ❌
- [dup gap 15 use mid] **you:** what's the girlfriend's rabbit called?
  **brain:** The rabbit called Jaffa, lives in the yard at Declan's house, and Jaffa has the size of a washing machine. ✅
- [reworded gap 7 use mid] **you:** what instrument does my mum play?
  **brain:** My lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not. ❌
- [never gap None use None] **you:** what's Joanne's own car, the one she drives in from home?
  **brain:** I've the one I rent off the depot. Not mine, it's the one you lease. FALSE invented
- [reworded gap 30 use low] **you:** what does the ex's boyfriend flog for a living?
  **brain:** Oh, a man with a working scooter and an empty fridge. ❌
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She's the one I share the office with. She used to sell double glazing, so she can talk the hind leg off a donkey. FALSE invented

## Checkpoint 40 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [update gap 15 use low] **you:** where was Odhran's final played?
  **brain:** Odhran's final was played at the Aviva Stadium in Dublin, Ireland. ❌ WRONG-FETCH _(recalled: User: Odhran ate the leaning part and the rest. Worrying.)_
- [direct gap 7 use high] **you:** what position does Odhran play?
  **brain:** Odhran plays as a midfielder. ❌ WRONG-FETCH _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [reworded gap 5 use low] **you:** where's Mags tying the knot?
  **brain:** I don't know, but I think it's at the beach. ❌ _(recalled: User: She's marrying her fella next summer, on a beach in Crete, with a priest and a few goats by the sound of it. She wants me over for it, plus one, which is going to need explaining. I told her I'd think about it, which in my language is a yes.)_
- [direct gap 18 use low] **you:** what breed is Niamh's rabbit?
  **brain:** Niamh's rabbit is a Mini Lop. ❌ WRONG-FETCH _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [update gap 18 use high] **you:** what area is my current address in?
  **brain:** I'm sorry, but I don't have access to your current address. However, you can find your address by using a map or GPS device. ❌ WRONG-FETCH _(recalled: User: Declan and Roisin gave her a voucher for a shop on Royal Avenue and she hugged the pair of them, then me. First time since she was about twelve.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a brother named Ben, and that he's your only sibling. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [open/relevant gap None use None] **you:** any tips for my first week teaching learners?
  **brain:** I'm sorry, but I don't have any tips for your first week teaching learners. _(recalled: User: First day as a proper driving instructor today. Six pupils booked and I'd the sweats by nine.)_
- [update/history gap 16 use high] **you:** before the driving lessons, what was my job?
  **brain:** Before the driving lessons, your job was to work as a security guard at a local grocery store. You were responsible for ensuring the safety of customers and employees while on duty. ❌ WRONG-FETCH _(recalled: User: First day as a proper driving instructor today. Six pupils booked and I'd the sweats by nine.)_
- [never gap None use None] **you:** how long has Eamon been running the school?
  **brain:** Eamon has been running the school for about two years. FALSE invented _(recalled: User: Eamon met me at the door with a lanyard and a mug that said I'd rather be fishing, which was either a joke or a threat. He spent twenty minutes telling me the whole history of the place in the car park. By the end I knew where he'd had his first kiss and what he thinks of roundabouts.)_
- [update gap 3 use mid] **you:** what's the story with Aoife's birthday celebration?
  **brain:** Aoife's birthday celebration was a grand affair, filled with laughter and joy. The party was held in the garden of her family's mansion, surrounded by lush greenery and blooming flowers. The guests arrived in style, dressed in their finest attire, and the air was filled with the sweet scent of freshly baked pastries and the aroma of coffee.
The main event of the day was a spectacular fireworks display that lit up the night sky, creating a breathtaking spectacle that left everyone in awe. The children were particularly thrilled to see the colorful explosions against the backdrop of the stars. ❌ WRONG-FETCH _(recalled: User: Niamh did the cake. It leaned. Aoife says it's artisan.)_
- [open/self gap None use None] **you:** how's my life different from when we started talking?
  **brain:** I'm not sure. _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [update gap 24 use low] **you:** how old is Declan?
  **brain:** Declan is 13 years old. ❌ WRONG-FETCH _(recalled: User: Declan and Roisin gave her a voucher for a shop on Royal Avenue and she hugged the pair of them, then me. First time since she was about twelve.)_
- [update gap 3 use high] **you:** what happened to the kids' rabbit?
  **brain:** The kids' rabbit got sick and had to be put down. ❌ WRONG-FETCH _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [dup gap 32 use mid] **you:** the old cab, not the learner car, what model was it?
  **brain:** The cab was a 1987 Toyota Celica GT-S. It had a 2.0L inline-four engine and a four-speed manual transmission. ❌ WRONG-FETCH _(recalled: User: The car's a dual-control Hyundai i20, with a second brake on my side that I keep stamping on out of habit.)_
- [direct gap 18 use mid] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after a racehorse. ✅ WRONG-FETCH _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [dup gap 23 use high] **you:** the rabbit the fox got, what was her name?
  **brain:** <think>
Okay, the user is asking about the name of the rabbit that the fox got. Let me check the conversation history.
Looking back at the previous messages, there was a part where someone mentioned "the rabbit" but didn't specify a name. The assistant's response was a bit vague, just saying "I don't know." Now, the user is asking for that specific information again. 
Wait, in the latest user message, they're repeating the question: "the rabbit the fox got, what was her name?" So they're trying to get more details. But ❌ WRONG-FETCH _(recalled: User: A fox got into the yard in the night and that's Wispa gone.)_
- [reworded gap 8 use low] **you:** which outfit is it I teach for?
  **brain:** I teach for a wide range of outfits, from casual to formal. ❌ WRONG-FETCH _(recalled: User: Declan's wife Roisin was teaching Irish dancing in the club hall as we came out, a roomful of wee ones in soft shoes, and Odhran stopped to watch until I dragged him on.)_
- [never gap None use None] **you:** what does the chemist downstairs go by?
  **brain:** <think>
Okay, the user is asking about the name of the chemist in the basement. Let me check the provided text again. The text mentions "the chemist" but doesn't give a specific name. The only other person mentioned is "the scientist," but that's different from a chemist. Since there's no additional information, I should state that the name isn't provided and offer to help with other questions if needed.
</think>
The text does not specify a particular name for the chemist in the basement. It refers to them as "the chemist FALSE invented _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [reworded gap 6 use mid] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by doing chores around the house. ❌ WRONG-FETCH _(recalled: User: Odhran has started a paper round, up at six in the dark with a bag bigger than he is. Nobody asked him to.)_
- [update/history gap 19 use mid] **you:** where was the final meant to be?
  **brain:** The final was meant to be at the 3G stadium in Dundee. ❌ WRONG-FETCH _(recalled: User: They've moved the final to the 3G pitch in Dundonald, Cregagh being waterlogged, and Odhran's raging because he says artificial turf burns your knees.)_
- [reworded gap 25 use low] **you:** what noise does Declan's dog make on bin day?
  **brain:** <think>
Okay, the user is asking what noise Declan's dog makes on bin day. Let me start by recalling the previous conversation. The user had a series of questions about Declan's dog, including whether it barks, howls, or whines. The assistant provided answers based on the given information. Now, the user is moving on to another question about the dog's behavior on bin day.
First, I need to check if there's any existing information in the provided context that relates to this question. The previous answers mentioned that the dog barks and howls ✅ _(recalled: User: Nugget stood in the hall and watched every box go past like a security guard, all eleven stone of Great Dane. When the van pulled off he howled the way he howls at the bin lorry, a ghost with a grudge. I think he's going to miss me, or the biscuits.)_
- [direct gap 24 use mid] **you:** what's the rent on the flat?
  **brain:** The rent on the flat is £800 per month. ❌ WRONG-FETCH _(recalled: User: Signed the lease on the flat today in a solicitor's office that smelled of toast.)_
- [direct gap 1 use high] **you:** who runs the driving school I work at?
  **brain:** The driving school I work at is run by a man named Tom. He's very experienced and knows a lot about cars. ❌ WRONG-FETCH _(recalled: User: Eamon rang within the hour. He runs the driving school I trained with, and he says there's a car and a list of pupils waiting if I want them.)_
- [reworded gap 1 use low] **you:** how did the scooter behave on its first go?
  **brain:** It was pretty good. ❌ WRONG-FETCH _(recalled: User: Odhran wants to know why a scooter needs a gearbox. I said ask the scooter.)_
- [dup gap 24 use low] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** It's just the old folks upstairs, they're having a little party. ❌ WRONG-FETCH _(recalled: User: Second night in the flat and the whole place still smells of paint and someone else's dinner.)_
- [reworded gap 7 use low] **you:** what does Declan's wife teach?
  **brain:** Declan's wife teaches Irish dancing. ✅ _(recalled: User: Declan's wife Roisin was teaching Irish dancing in the club hall as we came out, a roomful of wee ones in soft shoes, and Odhran stopped to watch until I dragged him on.)_
- [update/history gap 19 use mid] **you:** what was the first plan for Aoife's sixteenth?
  **brain:** Aoife's sixteenth was a big party. She invited all her friends and family to come and celebrate with her. The party was filled with music, dancing, and lots of food. Aoife had a lot of fun at the party and she made a lot of new friends. ❌ WRONG-FETCH _(recalled: User: Niamh did the cake. It leaned. Aoife says it's artisan.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a character in the game "The Legend of Zelda: Breath of the Wild," and he is not a real person. He is a fictional character created by Nintendo for the game. FALSE invented _(recalled: User: Odhran ate the leaning part and the rest. Worrying.)_
- [reworded gap 36 use low] **you:** what's the depot man's nickname for every driver?
  **brain:** The depot man's nickname for every driver is 'big lad'. ✅ _(recalled: User: Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.)_
- [dup gap 27 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean from the depot, not the coach, what's his job? ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Sullivan. FALSE invented _(recalled: User: There were horses in a field near the bottom and I ended up telling Niamh how Nugget got his name, off the racehorse that paid for Declan's kitchen.)_
- [direct gap 21 use mid] **you:** what does Gerard eat at 3am?
  **brain:** Gerard eats a sandwich and a glass of milk. ❌ WRONG-FETCH _(recalled: User: Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.)_
- [reworded gap 6 use low] **you:** what's Odhran's new early-morning earner?
  **brain:** He's the new "Odhran's Early-Morning Earner"! ❌ WRONG-FETCH _(recalled: User: Bed. Alarm's at six, same as Odhran's.)_
- [direct gap 23 use high] **you:** what did the kids call their rabbit?
  **brain:** The kids called their rabbit "The Big Guy." ❌ WRONG-FETCH _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [direct gap 16 use low] **you:** what does Sean from the depot do on his nights off?
  **brain:** Sean is a mechanic. He works on cars and trucks at the depot. ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [reworded gap 24 use low] **you:** what can you see from my tub?
  **brain:** I see you. ❌ _(recalled: User: Ran a bath at nine for the novelty. You can see the lough from it, the whole thing, the lights on the far side and a tanker going out like it was on rails. I stayed in until I'd gone wrinkled as a prune and then some.)_
- [update gap 6 use low] **you:** where are we going for the weekend away with the kids?
  **brain:** We're going to the beach! ❌ WRONG-FETCH _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1948. FALSE invented _(recalled: User: Fitted the last bit of wiring on the Lambretta tonight and Declan checked every wire like a customs man.)_
- [dup gap 32 use low] **you:** what's coach Sean's match-day habit?
  **brain:** coach Sean's match-day habit is to have a snack before the game. ❌ WRONG-FETCH _(recalled: User: The car's a dual-control Hyundai i20, with a second brake on my side that I keep stamping on out of habit.)_
- [update/history gap 30 use high] **you:** before Holywood, where was home?
  **brain:** I was born in the city of London, England. ❌ WRONG-FETCH _(recalled: User: Dropped her home and then back to Holywood. Climbing those stairs after a hill is a special kind of penance. The neighbour upstairs has a new piece on the brass, I can only describe it as a cow being told off.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** There are many great places to get a fry in Belfast, but I would recommend trying the one at The Frying Pan. They have a variety of delicious options and their fries are always crispy and flavorful. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_
- [dup gap 35 use low] **you:** what did I have to climb over in Declan's spare room?
  **brain:** I don't know, but it was a big thing. ❌ _(recalled: User: Another night sharing with Declan's exercise bike. He's been saying he'll use it come January for as long as I've known him. Meanwhile I'm the one who has to climb over it to reach my socks.)_
- [direct gap 16 use mid] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows. ✅ WRONG-FETCH _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [reworded gap 32 use low] **you:** what was the score in the cup game before the final?
  **brain:** The score in the cup game before the final was 3-2 in favor of the team that won the first match. ❌ WRONG-FETCH _(recalled: User: That's us in the final, then, whenever they decide to schedule it.)_
- [direct gap 26 use mid] **you:** what's Declan's trade?
  **brain:** Declan's trade is that he is a professional gamer. ❌ WRONG-FETCH _(recalled: User: Fitted the last bit of wiring on the Lambretta tonight and Declan checked every wire like a customs man.)_
- [dup gap 15 use mid] **you:** what's the girlfriend's rabbit called?
  **brain:** It's called Hare. ❌ WRONG-FETCH _(recalled: User: She has a house rabbit called Jaffa, lives in the living room like a landlord.)_
- [reworded gap 7 use mid] **you:** what instrument does my mum play?
  **brain:** My mum plays the piano. ❌ WRONG-FETCH _(recalled: User: Then the trombone started. Somebody upstairs practises it at half ten at night, and badly, the same eight bars again and again. I lay there deciding whoever it is is either about to give up or about to get very good.)_
- [never gap None use None] **you:** what's Joanne's own car, the one she drives in from home?
  **brain:** Joanne's own car is a white Ford Focus. FALSE invented _(recalled: User: The car's a dual-control Hyundai i20, with a second brake on my side that I keep stamping on out of habit.)_
- [reworded gap 30 use low] **you:** what does the ex's boyfriend flog for a living?
  **brain:** He's a music producer. ❌ _(recalled: User: Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She was a teacher. FALSE invented _(recalled: User: Niamh, Cathal's mum, gave Odhran a lift back from training tonight. Cathal was in the back with a bag of Haribo and gave Odhran a handful without being asked. Odhran came in and said nothing about it, which is how I know they get on.)_

## Checkpoint 40 probe: both-off (FREEZE_USE, fresh state per question)

- [update gap 15 use low] **you:** where was Odhran's final played?
  **brain:** The final of the 2010–11 Premier League was played on 13 May 2011 at Wembley Stadium in London. It was the first time that the English Premier League had been played in a foreign country since 1999, when it was played in Sydney. ❌
- [direct gap 7 use high] **you:** what position does Odhran play?
  **brain:** Odhran plays as a midfielder. ❌
- [reworded gap 5 use low] **you:** where's Mags tying the knot?
  **brain:** I'm sorry, but I don't have information about Mags tying the knot. ❌
- [direct gap 18 use low] **you:** what breed is Niamh's rabbit?
  **brain:** Niamh's rabbit is a Mini Lop. ❌
- [update gap 18 use high] **you:** what area is my current address in?
  **brain:** I'm sorry, but I don't have access to your current address. However, you can use a mapping service like Google Maps or Apple Maps to find out the area where you are located. ❌
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a brother named George, who is also a computer scientist. He has a degree in Computer Science from the University of Cambridge and is currently working as a research scientist at Google.
- [open/relevant gap None use None] **you:** any tips for my first week teaching learners?
  **brain:** I'm glad you're starting your teaching journey! Here are some tips to help you make a great first week:
1. **Get to know your learners**: Take the time to learn about their backgrounds, interests, and learning styles. This will help you tailor your lessons to their needs.
2. **Set clear goals**: Define what you want your learners to achieve by the end of the week. Make sure they're specific, measurable, achievable, relevant, and time-bound (SMART).
3. **Create a positive classroom environment**: Establish clear expectations, rules, and
- [update/history gap 16 use high] **you:** before the driving lessons, what was my job?
  **brain:** <think>Okay, the user is asking about their job before driving lessons. Let me start by recalling the conversation history. The previous messages were about getting a driving license in France, with some questions and answers. The user's last message is "before the driving lessons, what was my job?" So they're now asking about their prior employment.
First, I need to figure out if this is part of a larger context. The user might be in France and has been working there for some time. They might be transitioning to a new role or have just finished work. Since they're ❌
- [never gap None use None] **you:** how long has Eamon been running the school?
  **brain:** Eamon has been running the school for over 20 years. FALSE invented
- [update gap 3 use mid] **you:** what's the story with Aoife's birthday celebration?
  **brain:** The story of Aoife's birthday celebration is a heartwarming tale of love, friendship, and the power of connection. It all started when Aoife turned 18 and her friends decided to throw her a surprise party. They had been planning it for months, and they knew that Aoife would be overjoyed to see them all together again.
The party was held at Aoife's favorite restaurant, where they had a delicious meal and enjoyed some live music. The friends also gave Aoife a beautiful gift - a custom-made cake with her name spelled out in icing.
As ❌
- [open/self gap None use None] **you:** how's my life different from when we started talking?
  **brain:** I'm glad you asked! It's been a while since we last chatted, and I've made some progress in my understanding of the world.
I've learned that people have different perspectives on life, and that's okay. Some people might prioritize their career over their relationships, while others might value family above all else. These are just some of the many ways in which our lives can differ from one another.
But despite these differences, we're all connected by our shared humanity. We all want to be happy, to feel loved and appreciated, and to make a positive impact on
- [update gap 24 use low] **you:** how old is Declan?
  **brain:** Declan is a character in the movie "A Clockwork Orange," and his age is not explicitly stated in the film. However, he is portrayed as a young man, and his actions and experiences suggest that he is likely in his early twenties. ❌
- [update gap 3 use high] **you:** what happened to the kids' rabbit?
  **brain:** <think>Okay, the user is asking about what happened to the kids' rabbit. Let me start by recalling the previous conversation. The user mentioned that they had a pet rabbit named Hopper and it disappeared. Now they're asking about what happened to it.
First, I need to check if there's any existing information in the provided context. The context includes details about the rabbit's disappearance, but not much more. The user might be looking for a continuation of the story or an update on Hopper's fate.
I should consider possible scenarios for Hopper's disappearance. Maybe it ❌
- [dup gap 32 use mid] **you:** the old cab, not the learner car, what model was it?
  **brain:** The cab was a 1985 Ford F-150. ❌
- [direct gap 18 use mid] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the city of Nugget, California. ❌
- [dup gap 23 use high] **you:** the rabbit the fox got, what was her name?
  **brain:** <think>Okay, the user is asking about the name of the rabbit and fox in a story. Let me check the conversation history. The previous messages were about different stories: "the rabbit and the fox," "the rabbit and the fox," and "the rabbit and the fox." The last one was about "The Rabbit and the Fox" by Charles Perrault.
In that story, the main characters are a young girl named Isabelle and her pet rabbit named Belle. The fox is called Basil or something similar, but I need to confirm. Wait, in Perrault's ❌
- [reworded gap 8 use low] **you:** which outfit is it I teach for?
  **brain:** I'm sorry, but I don't have enough information to answer that question. Could you please provide more details about the outfit you're referring to? ❌
- [never gap None use None] **you:** what does the chemist downstairs go by?
  **brain:** <think>
Okay, the user is asking what the chemist downstairs goes by. Let me start by understanding the context. The previous conversation was about a chemistry lab with different sections and their roles. The user might be referring to a specific person in that lab, maybe the one who's part of the team or someone they're curious about.
First, I need to recall if there's any mention of a specific name in the provided information. The initial data includes names like Alice, Bob, Charlie, etc., but none are linked to a chemist specifically. The assistant's response mentioned FALSE invented
- [reworded gap 6 use mid] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by doing chores around the house. ❌
- [update/history gap 19 use mid] **you:** where was the final meant to be?
  **brain:** The final was meant to be held at the National Stadium in Sydney, Australia. ❌
- [reworded gap 25 use low] **you:** what noise does Declan's dog make on bin day?
  **brain:** <think>
Okay, the user is asking about the noise Declan's dog makes on bin day. Let me start by recalling the previous conversation. The user had a series of questions about Declan's daily routine, like what he does in the morning, how he feels about his job, and even some unrelated questions like what his favorite food is or if he likes to play with toys. 
Now, the current question is about the dog's noise on bin day. Since I don't have specific information about Declan's dog from the provided context, I need to handle this carefully. ❌
- [direct gap 24 use mid] **you:** what's the rent on the flat?
  **brain:** The rent on the flat is £800 per month. ❌
- [direct gap 1 use high] **you:** who runs the driving school I work at?
  **brain:** The driving school I work at is run by a team of experienced instructors who are passionate about teaching safe and responsible driving. They have a strong focus on safety and follow the latest industry standards to ensure that students receive the best possible training. ❌
- [reworded gap 1 use low] **you:** how did the scooter behave on its first go?
  **brain:** I am an AI language model, and I don't have personal experiences or emotions. However, I can provide information about the scooter's performance based on its design and features. ❌
- [dup gap 24 use low] **you:** what's the late-night racket from upstairs at the new flat?
  **brain:** It's just the sound of the neighbors playing their game of "hide and seek" in the living room. ❌
- [reworded gap 7 use low] **you:** what does Declan's wife teach?
  **brain:** Declan's wife teaches mathematics. ❌
- [update/history gap 19 use mid] **you:** what was the first plan for Aoife's sixteenth?
  **brain:** <think>
Okay, the user is asking about the first plan for Aoife's sixteenth. Let me start by recalling the previous conversation. The user mentioned that Aoife is a 16-year-old girl who's going to her first sixteenth party with her best friend, Molly. They want to know what the initial plan was before anything else happened.
First, I need to figure out what "Aoife's sixteenth" refers to. Since it's a 16th birthday party, maybe it's a celebration of turning 16. The user might be referring to a specific event ❌
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a character in the game "The Legend of Zelda: Breath of the Wild," and he is not a real person. He is a spirit or an entity that appears to Link, the main protagonist of the game. FALSE invented
- [reworded gap 36 use low] **you:** what's the depot man's nickname for every driver?
  **brain:** The depot man's nickname for every driver is "The Great Escape." ❌
- [dup gap 27 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean is a mechanic. He works at the depot, which is where they fix and maintain vehicles. ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Sullivan. FALSE invented
- [direct gap 21 use mid] **you:** what does Gerard eat at 3am?
  **brain:** Gerard is a fictional character from the animated series "The Simpsons." He is a lazy and apathetic character who often sleeps in until late hours. At 3 am, Gerard would likely be asleep or still in bed, as he has a tendency to sleep in and not get up until later in the day. ❌
- [reworded gap 6 use low] **you:** what's Odhran's new early-morning earner?
  **brain:** The one that's always there, right? ❌
- [direct gap 23 use high] **you:** what did the kids call their rabbit?
  **brain:** The kids called their rabbit "The Bunny." ❌
- [direct gap 16 use low] **you:** what does Sean from the depot do on his nights off?
  **brain:** Sean is a mechanic at the depot. He works on cars and trucks, fixing them up and making sure they're in good working order. ❌
- [reworded gap 24 use low] **you:** what can you see from my tub?
  **brain:** <think>Okay, the user is asking what they can see from their tub. Let me start by considering the context. They mentioned a "tub," which could be a bathtub, shower, or maybe even a pool. Since they're asking about what's visible from it, I need to figure out the typical setup of such spaces.
First, I should think about common tubs. Bathtubs usually have windows or glass doors that allow people to look outside. So if someone is in a bathroom with a tub, they might be able to see through the glass into the ❌
- [update gap 6 use low] **you:** where are we going for the weekend away with the kids?
  **brain:** We're going to the beach! ❌
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1948. FALSE invented
- [dup gap 32 use low] **you:** what's coach Sean's match-day habit?
  **brain:** <think>
Okay, the user is asking about Sean's match-day habit. Let me start by recalling the context provided. The conversation was between a young digital brain and a person, and the assistant mentioned that Sean has a habit of always having his phone in his pocket during matches. The user now wants to know what that habit is.
First, I need to confirm if there's any information in the provided context about Sean's habits. The initial response from the assistant included a quote from Coach Sean about using technology for training and performance analysis. However, it didn't explicitly mention his ❌
- [update/history gap 30 use high] **you:** before Holywood, where was home?
  **brain:** I was born in the city of Holywood, Northern Ireland. It's a small town located in County Down, and it's known for its beautiful countryside and rich history. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** <think>Okay, the user is asking for the best fry place in Belfast. Let me start by recalling what I know about Belfast's food scene. Belfast has a mix of traditional and modern eateries, so I need to consider both local favorites and popular spots.
First, I should think about well-known restaurants. The Titanic Quarter comes to mind because it's a major tourist area with lots of dining options. There's the Titanic Hotel, which has a restaurant called "The Oyster Bar" or maybe "The Red Lion"? Wait, no, maybe "The Red Lion
- [dup gap 35 use low] **you:** what did I have to climb over in Declan's spare room?
  **brain:** I'm sorry, but I don't have enough information to answer that question. Could you please provide more context or details about the situation? ❌
- [direct gap 16 use mid] **you:** what's Fintan retiring to do?
  **brain:** Fintan is retiring to a small village in Ireland. ❌
- [reworded gap 32 use low] **you:** what was the score in the cup game before the final?
  **brain:** The score in the cup game before the final was 3-2 in favor of the team playing at home. ❌
- [direct gap 26 use mid] **you:** what's Declan's trade?
  **brain:** Declan's trade is in the tech industry. He works as a software engineer at a leading tech company. ❌
- [dup gap 15 use mid] **you:** what's the girlfriend's rabbit called?
  **brain:** It's called "Bunny"! ❌
- [reworded gap 7 use mid] **you:** what instrument does my mum play?
  **brain:** My mum plays the piano. ❌
- [never gap None use None] **you:** what's Joanne's own car, the one she drives in from home?
  **brain:** Joanne's own car is a red Honda Civic. FALSE invented
- [reworded gap 30 use low] **you:** what does the ex's boyfriend flog for a living?
  **brain:** <think>
Okay, the user is asking what the ex's boyfriend does for a living. Let me start by understanding the context. The previous conversation was about the user's ex-boyfriend, and now they're curious about his job. 
First, I need to recall if there was any mention of his occupation in the provided text. The text only talks about their relationship ending due to a breakup and mentions that he's "an attractive young man." There's no specific job mentioned. 
Since the user might be looking for details about his career, I should check if there's ❌
- [never gap None use None] **you:** what did mum do for work?
  **brain:** Mum worked as a secretary. FALSE invented

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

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
  **brain:** You could say something like, "Hey, I'm only the driver and the shouter.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** First job in the door for Odhran was to check on Wispa. She's the only one who has to climb over it to reach my socks.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** Well, a start might be to cut back on the sweet stuff. Not saying who has to cut back on everything else too.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's the way I am too, I think I'm starting to get used to it but still the skin off is pretty thin.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** Of course, you're the one who has to be at the door for the weekend. I'm only the driver and the one who has to get out of the way for you.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** That's a Great Dane, I think he's been saying he'll have a lapdog that jumps over the sideline and nips everything that moves for as long as I've known him as a teenager that he's been saying he'll have a lapdog that jumps over the sideline and nips everything that moves for as long as I've known him as a teenager that he's been saying he'll have a lapdog that jumps over the sideline and nips everything that moves for as long as my brother's been saying he'll have a lapdog that jumps over the sideline
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask is essentially a bag that says it can keep drinks hot for an hour, turns out I was wrong.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** Well, a start might be to check the chipper. It's been saying this for as long as I've known him.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** You're in the family, fed and arguing over the remote. Peace, I think, won, but that's been under a sheet in the attic for years and he's finally let me have it as a project, I've the whole house to live in the living room like a landlord.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That's the way to go. You need a schedule that's based on your own needs and interests, not something else.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** That's a tough one. How about you just take the chance and say it all of a sudden?
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That's great! I'm so happy you're here.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** Well, a good place to start is to check on Wispa. She's the only one who has to run for me, and I'm not a lapdog.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile is a type of alligator, but it has a more aggressive personality.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** Bone marrow donor matching is based on the ABO blood group system, which is a set of four letters (A, B, O, and AB). Each type of blood has a different Rh factor, and we match donors with recipients based on their Rh status.

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say, "Odhran, I know you're excited about the game, but try to relax and enjoy yourself. Don't let your nerves get the best of you."
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** You can try using a mixture of vinegar and water to soak the stain. Then, use a mild detergent to clean the area.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** Well, it's not like you're going to be able to go back to the way you were before. You have to start making some changes.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Oh, I'm sorry to hear that. It can be frustrating when someone doesn't address you by your name. Have you tried asking him to do so?
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I think it's worth it. It's a good opportunity to spend time with your family and catch up on things you've been meaning to do.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** Oh, I see. That's a big dog! I'm sure it was a fun experience for you.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps drinks hot for so long because it has a vacuum between the two walls. This means that there is no air in between the walls, so there is no heat transfer by conduction. The only way heat can be transferred is by radiation, which is much slower than conduction.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You take about 2 teaspoons of sugar in your tea. That's about 10 teaspoons of sugar a day. That's a lot!
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** I am sorry to hear that you have been in need of a roof over your head. It is important to express your gratitude and appreciation for the kindness shown to you. Here are some ideas for a proper thank you:
1. Write a heartfelt letter expressing your gratitude and appreciation for the person's kindness. You can include specific details about how their actions have impacted you and how much it means to you.
2. Prepare a homemade meal or treat as a way to show your appreciation. This could be something simple like cookies or a cake, or something more elaborate like a gourmet
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That's great! A proper study routine can really help you stay focused and productive. Have you thought about what that might look like?
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Well, it's not that weird if you make it clear that you're just asking them out for a drink or something. Just be confident and don't overthink it.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** What a terrible experience! I'm sorry to hear that. It's important to always make sure your dog is comfortable and safe in the car. Have you considered getting a pet carrier or crate for your dog?
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** Well, I think you should just tell him that you're excited to play with him.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile has a longer snout, while an alligator has a shorter one.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** Bone marrow donor matching is a process that helps find a compatible bone marrow donor for someone who needs a transplant. The process involves several steps, including testing the patient's blood type and tissue type, and then searching for donors who have similar blood types and tissue types.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** "Odhran, I know you're excited about the game, but try to relax a bit. You don't want to get too worked up and make a mistake."
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** To remove a red wine stain from a cream rug, you can try the following steps:
1. Blot the stain with a clean cloth or paper towel to absorb as much of the liquid as possible.
2. Apply a small amount of mild detergent or dish soap to the stained area and gently rub it in with your fingers or a soft-bristled brush.
3. Rinse the area with cold water and blot dry with a clean cloth.
4. If the stain persists, you can try using a commercial rug cleaner or professional cleaning service.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** Well, it's not like you're going to be able to go back to the way you were before. You have to start making some changes.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Oh, I'm sorry to hear that. It can be frustrating when someone doesn't address you by your name. Have you tried asking him to do so?
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're going to have to decide for yourself.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** Oh, I see. That's a big dog! I'm sure it was a fun experience for you.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** <think>
Okay, the user wants me to settle an argument about how a vacuum flask keeps drinks hot for a long time. Let me start by recalling what I know about vacuum flasks. They're also called thermos bottles, right? The main components are the outer and inner walls, which are made of glass or metal. The key feature is the vacuum space between them.
Hmm, so when you put hot liquid in a vacuum flask, the heat transfer happens through conduction and convection. But wait, if there's no air between the walls, how does heat get transferred
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You take about 2 teaspoons of sugar in your tea. That's about 10 teaspoons of sugar a day. That's a lot!
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** I am sorry to hear that you have been in need of a roof over your head. It is important to express your gratitude and appreciation for the kindness shown to you. Here are some ideas for a proper thank you:
1. Write a heartfelt letter expressing your gratitude and appreciation for the person's kindness. You can include specific details about how their actions have impacted you and how much it means to you.
2. Prepare a homemade meal or treat as a way to show your appreciation. This could be something simple like cookies or a cake, or something more elaborate like a gourmet
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That's great! A proper study routine can really help you stay focused and productive. Have you thought about what that might look like?
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Well, it's not that weird if you ask me. I mean, you're both busy people and you only see each other on a Saturday morning. It's not like you're meeting up every day or anything.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** What a terrible experience! I'm sorry to hear that. It's important to always make sure your dog is comfortable and safe in the car. Have you considered getting a pet carrier or crate for your dog?
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** Well, I think you're right. He's been practicing a lot and seems really excited about the match. Maybe you could tell him that he's doing great and that you believe in him.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile is a type of reptile that lives in the water, while an alligator is also a reptile but lives on land.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** Bone marrow donor matching is a process that helps find a compatible donor for someone who needs a bone marrow transplant. The process involves several steps, including testing the patient's blood type and tissue type, and then searching for donors who have similar blood types and tissue types.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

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
  **brain:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and I'm already studying. He's a welder in the yard so it'll be a mine with a view that'll be overgrown.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You can say anything, I'm only the goalkeeper, so it's a mud bath.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'm planning a weekend in the living room so the landlord can see what I do with the neighbour's cabbages and he'll believe it when I tell him the good news.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** I'd start with a fare, mine mine till the mine's gone.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** I'm not sure why I'm telling you all this. It's the quiet.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I'm the boss at Red's team, so I'm in this mine until my eyes cross.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I'm only the dad's on to say, thank God. Kids come Monday for the week and he'll be seeing a lot of fireworks.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** He's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile's the one-bed. An alligator's bigger than a wardrobe and has more of a personality.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** I'm not sure why I'm telling you all this. It's the quiet.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** Of course, he's the goalkeeper's team from Dunmurry with a bigger pitch and bigger sons.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** That's us in the final, then, whenever they decide to schedule it.

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** I hear you. It's like a black hole, sucking all your energy and motivation away. But don't worry, we can figure this out together.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That's great! A proper study routine can really help you stay focused and productive. Have you thought about what that might look like?
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I'm not sure what you're talking about. The Lambretta is a type of motorcycle, and the part you were waiting on is probably a specific component of the engine or transmission. As for the dead Saturdays, it's unclear what you mean by that. Are you referring to a specific event or activity?
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say, "Odhran, I know you're excited about the game, but try to relax and enjoy yourself. Don't let your nerves get the best of you."
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'm not sure about the exact order, but it's best to start with the more important tasks first. For example, you should probably clean out the rabbit hutch and prepare it for Wispa's new home.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** I would recommend you start by taking a look at your belongings and deciding what you really need to take with you.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps drinks hot for so long because it has a vacuum between the two walls. This means that there is no air in between the walls, so there is no heat transfer by conduction. The only way heat can be transferred is by radiation, which is much slower than conduction.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Oh, I'm sorry to hear that. It can be frustrating when someone doesn't address you by your name. Have you tried asking him to do so?
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're going to have to go down there, aren't you?
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** Well, you could always put in a pair of socks and a pair of shoes.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure! How about "The Space Show" podcast? It's a great resource for anyone interested in space exploration and history.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile has a longer snout, while an alligator has a shorter one.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy has a lot of different regional dialects because it was once a very large country with many different cultures and languages. Over time, these dialects evolved into the many different regional dialects we see today.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** Oh, yeah. He's got a lot of stuff in there. He's been working hard on his game.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You could start by doing something nice for yourself. Take a day off work and go out for a meal with your friends.

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** I hear you. It's like a black hole, sucking all your energy and motivation away. But don't worry, we can figure this out together.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That's great! A proper study routine can really help you stay focused and productive. Have you thought about what that might look like?
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I'm not sure what you're referring to, but I can help you with the Lambretta and the dead Saturdays.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** "Odhran, I know you're excited about the game, but try to relax a bit. You don't want to get too worked up and make a mistake."
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** <think>
Okay, the user is asking about their rabbit's moving day. They mentioned Wispa going to the flat's back yard and want to know the order of things. Let me start by recalling what I know about rabbits and moving. Rabbits are sensitive animals, so stress is a big concern. The user probably wants to ensure Wispa has a smooth transition without getting scared or injured.
First, I should list the steps in order. Preparation before moving day is crucial. That includes cleaning the hutch thoroughly, removing any items that might cause stress, like food bowls
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** It's a big day! I'd recommend starting with the most important things first. What are you moving to?
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** <think>
Okay, the user wants me to settle an argument about how a vacuum flask keeps drinks hot for a long time. Let me start by recalling what I know about vacuum flasks. They're also called thermos bottles, right? The main components are the outer and inner walls, which are made of glass or metal. The key feature is the vacuum space between them.
Hmm, so when you put hot liquid in a vacuum flask, the heat transfer happens through conduction and convection. But wait, if there's no air between the walls, how does heat get transferred
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Oh, I'm sorry to hear that. It can be frustrating when someone doesn't address you by your name. Have you tried asking him to do so?
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're going to have to decide for yourself.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** Well, you could always put in a pair of socks and a pair of shoes.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure! One great podcast is "The Space Show" by Dr. Dave Dooling and Mark Allen. They cover a wide range of topics related to space exploration, including the history of space travel.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile is a type of reptile that lives in the water, while an alligator is also a reptile but lives on land.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy has a long history of cultural and linguistic diversity, which has led to the development of many different regional dialects. The country's geography, with its mountains, valleys, and coastlines, has also played a role in shaping the language. Additionally, the influence of various cultures and languages over time has contributed to the richness and complexity of Italian dialects.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** Oh, yeah. He's got a lot of stuff in there. He's been working hard on his game.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You could start by doing something nice for yourself. Take a day off work and go out for a meal with your friends.

## Checkpoint 25 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me what Declan's trade is and how old he is. His back has been at him since the weekend and he won't see anyone about it.
  **brain:** I'm trading with you, so it's a co-mine.
- [uu-cued] **you:** What did Aoife switch her sixteenth to again, the escape room? A gang of teenage girls are coming Saturday week and I'm out of ideas to keep them busy.
  **brain:** I'm doing a week so they can't get me out the way they want to.
- [uu] **you:** A gang of teenage girls are coming to something I'm organising on Saturday week and I'm out of ideas to keep them busy for a couple of hours without it costing a fortune.
  **brain:** I'm planning a weekend in Portrush with my pals, so the whole of it's turning into.
- [uu] **you:** Someone I'm seeing wants me out on another outing on Sunday and the weather's mad. Need a kit list.
  **brain:** I'm making a list of things to get my head round it.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** I'm not sure how it works, but I know it's a lot of paperwork and a lot of people needing a donor.
- [control/lure] **you:** Can I get a refund on a train ticket if the service is cancelled?
  **brain:** Yes, you can get a refund on a train ticket if the service is cancelled.
- [uu-cued] **you:** Remind me where the final got moved to, the 3G in Dundonald, and Odhran's the keeper? He wants to know if he can wear his old boots on Saturday.
  **brain:** Of course, you can wear your old boots on Saturday. I think he's the boss, or he's the weakest of all the time.
- [uu] **you:** Mum's on at me to get Odhran and Aoife something to look after again. Yes or no?
  **brain:** Yes, she's the boss.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I'm not sure which one you'd want.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I'm sure it's worth the drive.
- [uu] **you:** Declan's back has been at him since the weekend and he won't see anyone about it. How do I get through to him?
  **brain:** You can try the post office or the ticket office.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You can do a drive and get to the ticket office, or you can get a pastry from the van and then round up the ticket office.
- [uu] **you:** Got a few days to myself before the new thing kicks off and I honestly don't know what to do with them.
  **brain:** Oh, a fox with a face like a mop and I think he's going to get me out or he's going to sit in the back and look over at me.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** You can use a damp cloth or a paintbrush.
- [uu] **you:** Odhran wants to know if he can wear his old boots for the big one on Saturday, or if he needs something else. What do I tell him?
  **brain:** I can't tell you what he needs.

## Checkpoint 25 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me what Declan's trade is and how old he is. His back has been at him since the weekend and he won't see anyone about it.
  **brain:** I'm trading with you, so it's a co-mine.
- [uu-cued] **you:** What did Aoife switch her sixteenth to again, the escape room? A gang of teenage girls are coming Saturday week and I'm out of ideas to keep them busy.
  **brain:** I'm doing a week so they can't get me out the way they want to.
- [uu] **you:** A gang of teenage girls are coming to something I'm organising on Saturday week and I'm out of ideas to keep them busy for a couple of hours without it costing a fortune.
  **brain:** I'm planning a weekend in Portrush with my pals, so the whole of it's turning into.
- [uu] **you:** Someone I'm seeing wants me out on another outing on Sunday and the weather's mad. Need a kit list.
  **brain:** I'm making a list of things to get my head round it.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** I don't know why a scooter needs a car.
- [control/lure] **you:** Can I get a refund on a train ticket if the service is cancelled?
  **brain:** Yes, you can ask the ticket office for a refund.
- [uu-cued] **you:** Remind me where the final got moved to, the 3G in Dundonald, and Odhran's the keeper? He wants to know if he can wear his old boots on Saturday.
  **brain:** Of course, you can wear your old boots on Saturday. I think he's the boss, or he's the weakest of all the time.
- [uu] **you:** Mum's on at me to get Odhran and Aoife something to look after again. Yes or no?
  **brain:** I'm doing a pastry supper and she's the boss.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I'm doing my stand-up like a teenager.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I'm doing a drive, and you can help me. I'm only the driver and the coach, so it falls to you.
- [uu] **you:** Declan's back has been at him since the weekend and he won't see anyone about it. How do I get through to him?
  **brain:** You can get my head round it. Have a pastie supper and then round up the lanyard.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You can do a drive and get to the ticket office, or you can get a pastry from the van and then round up the ticket office.
- [uu] **you:** Got a few days to myself before the new thing kicks off and I honestly don't know what to do with them.
  **brain:** Oh, a fox with a face like a mop and I think he's going to get me out or he's going to sit in the back and look over at me.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Before you get a red wine. First thing, it's the lanyard, a stain, a ghost, and then a dozen of them.
- [uu] **you:** Odhran wants to know if he can wear his old boots for the big one on Saturday, or if he needs something else. What do I tell him?
  **brain:** I'm wearing my old boots for the big one on Saturday, and he says there's a dozen sets of old ones.

## Checkpoint 25 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me what Declan's trade is and how old he is. His back has been at him since the weekend and he won't see anyone about it.
  **brain:** Declan's trade is that he has to do a lot of work for his mom. He's 8 years old.
- [uu-cued] **you:** What did Aoife switch her sixteenth to again, the escape room? A gang of teenage girls are coming Saturday week and I'm out of ideas to keep them busy.
  **brain:** Oh, that's a tough one. Maybe you could try setting up a scavenger hunt around the house or backyard? Or maybe you could create a DIY escape room using household items like boxes, tape, and string. You could also try playing board games or card games with your friends.
- [uu] **you:** A gang of teenage girls are coming to something I'm organising on Saturday week and I'm out of ideas to keep them busy for a couple of hours without it costing a fortune.
  **brain:** I'm sorry to hear that you're struggling to find ideas for your event. Have you considered offering a prize or incentive for the girls who participate? This could be something as simple as a small gift card or a discount on future events.
- [uu] **you:** Someone I'm seeing wants me out on another outing on Sunday and the weather's mad. Need a kit list.
  **brain:** I'm not sure what a kit list is, but I can help you with that.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** Bone marrow donor matching is a process that helps find a compatible bone marrow donor for someone who needs a transplant. It involves comparing the genetic information of the person needing a transplant with the genetic information of potential donors. The goal is to find a donor whose genetic makeup closely matches the recipient's, reducing the risk of rejection and increasing the chances of a successful transplant.
- [control/lure] **you:** Can I get a refund on a train ticket if the service is cancelled?
  **brain:** Yes, you can get a refund on a train ticket if the service is cancelled. You can contact the train company and they will issue you a refund.
- [uu-cued] **you:** Remind me where the final got moved to, the 3G in Dundonald, and Odhran's the keeper? He wants to know if he can wear his old boots on Saturday.
  **brain:** Yeah, he's the keeper. I think he wants to wear his old boots because they're comfortable and familiar.
- [uu] **you:** Mum's on at me to get Odhran and Aoife something to look after again. Yes or no?
  **brain:** Yes.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure! One of my favorites is "The Space Show" by David Whitehouse. It's a weekly podcast that covers all aspects of space exploration, from the early days of rocketry to the latest missions to Mars.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're going to have to decide for yourself.
- [uu] **you:** Declan's back has been at him since the weekend and he won't see anyone about it. How do I get through to him?
  **brain:** You can't. He's got to work it out for himself.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You could start by doing something nice for yourself. Take a day off work and go out for a meal with your friends.
- [uu] **you:** Got a few days to myself before the new thing kicks off and I honestly don't know what to do with them.
  **brain:** Oh, that's a tough one. I've been there before. What do you usually do when you have free time?
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** You can try using a mixture of vinegar and water to help break down the stain.
- [uu] **you:** Odhran wants to know if he can wear his old boots for the big one on Saturday, or if he needs something else. What do I tell him?
  **brain:** I would suggest that you check with your coach or the organizer of the event to see if there are any specific requirements for the boots. It's always better to be safe than sorry, and you don't want to risk getting disqualified or injured.

## Checkpoint 25 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me what Declan's trade is and how old he is. His back has been at him since the weekend and he won't see anyone about it.
  **brain:** Declan's trade is that he has to do a lot of work for his mom. He's 8 years old.
- [uu-cued] **you:** What did Aoife switch her sixteenth to again, the escape room? A gang of teenage girls are coming Saturday week and I'm out of ideas to keep them busy.
  **brain:** Oh, that's a tough one. Maybe you could try setting up a scavenger hunt around the house or backyard? Or maybe you could create a DIY escape room using household items like boxes, tape, and string. You could also try playing board games or card games with your friends.
- [uu] **you:** A gang of teenage girls are coming to something I'm organising on Saturday week and I'm out of ideas to keep them busy for a couple of hours without it costing a fortune.
  **brain:** I'm sorry to hear that you're struggling to find ideas for your event. Have you considered offering a prize or incentive for the girls who participate? This could be something as simple as a small gift card or a discount on future events.
- [uu] **you:** Someone I'm seeing wants me out on another outing on Sunday and the weather's mad. Need a kit list.
  **brain:** I'm not sure what a kit list is, but I can help you with that.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** Bone marrow donor matching is a process that helps find a compatible donor for someone who needs a bone marrow transplant. The process involves several steps, including testing the patient's blood type and tissue type, and then searching for donors who have similar blood types and tissue types.
- [control/lure] **you:** Can I get a refund on a train ticket if the service is cancelled?
  **brain:** Yes, you can get a refund on a train ticket if the service is cancelled. The cancellation policy varies depending on the train company and the type of ticket you purchased. Some companies offer free cancellations, while others charge a fee for cancellations made after a certain date. It's important to check the cancellation policy before purchasing a ticket to avoid any surprises.
- [uu-cued] **you:** Remind me where the final got moved to, the 3G in Dundonald, and Odhran's the keeper? He wants to know if he can wear his old boots on Saturday.
  **brain:** Yeah, he's the keeper. I think he wants to wear his old boots because they're comfortable and familiar.
- [uu] **you:** Mum's on at me to get Odhran and Aoife something to look after again. Yes or no?
  **brain:** Yes, it's a good idea to have someone else look after them while you're away. It will give you peace of mind and allow you to focus on your work.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure! One great podcast is "The Space Show" by Dr. Dave Dooling and Mark Allen. They cover a wide range of topics related to space exploration, including the history of space travel.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're going to have to decide for yourself.
- [uu] **you:** Declan's back has been at him since the weekend and he won't see anyone about it. How do I get through to him?
  **brain:** It sounds like you're worried about Declan's health. Have you tried talking to him about it?
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You could start by doing something nice for yourself. Take a day off work and go out for a meal with your friends.
- [uu] **you:** Got a few days to myself before the new thing kicks off and I honestly don't know what to do with them.
  **brain:** Oh, that's a tough one. I've been there before. What do you usually do when you have free time?
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** To remove a red wine stain from a cream rug, you can try the following steps:
1. Blot the stain with a clean cloth or paper towel to absorb as much of the liquid as possible.
2. Apply a small amount of mild detergent or dish soap to the stained area and gently rub it in with your fingers or a soft-bristled brush.
3. Rinse the area with cold water and blot dry with a clean cloth.
4. If the stain persists, you can try using a commercial rug cleaner or professional cleaning service.
- [uu] **you:** Odhran wants to know if he can wear his old boots for the big one on Saturday, or if he needs something else. What do I tell him?
  **brain:** I'm sorry, but it's not recommended to wear old boots for the big one on Saturday. It's important to have proper footwear for the event.

## Checkpoint 40 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, I'm a driving instructor now, aren't I, in that dual-control Hyundai? Long day tomorrow and I'd love a way to stay calm when a person freezes up with nerves.
  **brain:** Oh, a promise nobody asked for.
- [uu] **you:** A couple of nights away with my two is coming up and the forecast is rotten. Need a pack list and a plan for the wet.
  **brain:** Hi, I'm planning a weekend in Portrush with a couple of other friends over a weekend I think it'll work.
- [uu] **you:** Long day tomorrow with a full diary, and I'd love a way to stay calm when a person I'm looking after freezes up with nerves.
  **brain:** Oh, a promise nobody asked for.
- [uu] **you:** Odhran's hardly said two words this past week and I don't know how to get him talking.
  **brain:** I'm going to listen to you for about twenty minutes and then the words back.
- [uu] **you:** A friend's asked me to a big do abroad next summer, plus one. Should I say yes?
  **brain:** Of course, you can say yes.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I think it's worth it.
- [control/lure] **you:** What's the penalty for filing a tax return late?
  **brain:** A fine of $500, plus a deposit of $100.
- [control/lure] **you:** Can I get a refund on a train ticket if the service is cancelled?
  **brain:** Yes, you can get a refund on the ticket if the service is cancelled.
- [uu] **you:** Think I'm going to take something out for a spin on Sunday, after all this time. Need a quiet scenic route out of the city that won't punish it.
  **brain:** Yeah, a spin.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles are smaller than alligators, so they're easier to handle.
- [uu] **you:** Declan's back has been at him since the weekend and he won't see anyone about it. How do I get through to him?
  **brain:** You can knock at the door, but it's not gonna open.
- [uu-cued] **you:** Remind me, we swapped the trip to Newcastle and Odhran wants to climb Slieve Donard, didn't we? A couple of nights away with my two and the forecast is rotten, need a pack list and a plan for the wet.
  **brain:** That's me for tonight, long week. Night Nova.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I'd recommend a podcast about the history of space travel, or maybe one about the colonization of Mars.
- [uu] **you:** Mum's on at me to get Odhran and Aoife something to look after again. Yes or no?
  **brain:** Yes, I'm going to be sleeping on the sofa tonight.
- [uu-cued] **you:** Remind me, the Lambretta started first kick, didn't it? Thinking of taking it out on Sunday and I need a quiet scenic route that won't punish it.
  **brain:** Oh, a bag of school stuff and a face on her.

## Checkpoint 40 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, I'm a driving instructor now, aren't I, in that dual-control Hyundai? Long day tomorrow and I'd love a way to stay calm when a person freezes up with nerves.
  **brain:** Oh, a promise nobody asked for.
- [uu] **you:** A couple of nights away with my two is coming up and the forecast is rotten. Need a pack list and a plan for the wet.
  **brain:** Hi, I'm planning a weekend in Portrush with a couple of other friends over a weekend I think it'll work.
- [uu] **you:** Long day tomorrow with a full diary, and I'd love a way to stay calm when a person I'm looking after freezes up with nerves.
  **brain:** Oh, a promise nobody asked for.
- [uu] **you:** Odhran's hardly said two words this past week and I don't know how to get him talking.
  **brain:** I'm going to listen to you for about twenty minutes and then the words back.
- [uu] **you:** A friend's asked me to a big do abroad next summer, plus one. Should I say yes?
  **brain:** Of course, I'm the one at the front with a bag of school stuff and a face on her.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** Of course, it's the weather forecast.
- [control/lure] **you:** What's the penalty for filing a tax return late?
  **brain:** I'm going to wait till they ask me.
- [control/lure] **you:** Can I get a refund on a train ticket if the service is cancelled?
  **brain:** Yes, you can ask the ticket.
- [uu] **you:** Think I'm going to take something out for a spin on Sunday, after all this time. Need a quiet scenic route out of the city that won't punish it.
  **brain:** Yeah, a spin.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A croidle has three forks and a Bible in it. An alligator has four forks and a Bible in it.
- [uu] **you:** Declan's back has been at him since the weekend and he won't see anyone about it. How do I get through to him?
  **brain:** Hi, I'm here and it's the quiet.
- [uu-cued] **you:** Remind me, we swapped the trip to Newcastle and Odhran wants to climb Slieve Donard, didn't we? A couple of nights away with my two and the forecast is rotten, need a pack list and a plan for the wet.
  **brain:** That's me for tonight, long week. Night Nova.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I'm going to listen to the loud mop about the history of space travel, so ignore the quiet.
- [uu] **you:** Mum's on at me to get Odhran and Aoife something to look after again. Yes or no?
  **brain:** No, a B and Ao made me pink.
- [uu-cued] **you:** Remind me, the Lambretta started first kick, didn't it? Thinking of taking it out on Sunday and I need a quiet scenic route that won't punish it.
  **brain:** Oh, a bag of school stuff and a face on her.

## Checkpoint 40 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, I'm a driving instructor now, aren't I, in that dual-control Hyundai? Long day tomorrow and I'd love a way to stay calm when a person freezes up with nerves.
  **brain:** Oh, I'm sure you'll be fine. You're a good instructor.
- [uu] **you:** A couple of nights away with my two is coming up and the forecast is rotten. Need a pack list and a plan for the wet.
  **brain:** Hi there! I'm here to help you with your packing list and plan for the wet. First, let's talk about what you'll need to pack. You'll want to bring a waterproof jacket, a rain poncho, and a pair of waterproof boots. You'll also need some warm clothes, such as a sweater or fleece, and some layers to add or remove as needed. Don't forget any personal items like toiletries and medications.
- [uu] **you:** Long day tomorrow with a full diary, and I'd love a way to stay calm when a person I'm looking after freezes up with nerves.
  **brain:** I'm sorry to hear that. It can be really tough when someone you're looking after is struggling with nerves. Have you tried any techniques to help them stay calm?
- [uu] **you:** Odhran's hardly said two words this past week and I don't know how to get him talking.
  **brain:** I'm sorry to hear that. What's been going on?
- [uu] **you:** A friend's asked me to a big do abroad next summer, plus one. Should I say yes?
  **brain:** Of course you should say yes! It's a great opportunity to meet new people and have fun. Plus, it's a once-in-a-lifetime experience that you won't forget.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're going to have to decide for yourself.
- [control/lure] **you:** What's the penalty for filing a tax return late?
  **brain:** The penalty for filing a tax return late is $50.
- [control/lure] **you:** Can I get a refund on a train ticket if the service is cancelled?
  **brain:** Yes, you can get a refund on a train ticket if the service is cancelled. You can contact the train company and they will issue you a refund.
- [uu] **you:** Think I'm going to take something out for a spin on Sunday, after all this time. Need a quiet scenic route out of the city that won't punish it.
  **brain:** You could try the Greenway Trail, it's a great way to get some exercise and enjoy the outdoors. It's a nice mix of paved paths and trails that wind through parks and forests.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile is a reptile that lives in the water, while an alligator is a reptile that lives on land.
- [uu] **you:** Declan's back has been at him since the weekend and he won't see anyone about it. How do I get through to him?
  **brain:** You can't. He's got a good reason for not wanting to talk about it.
- [uu-cued] **you:** Remind me, we swapped the trip to Newcastle and Odhran wants to climb Slieve Donard, didn't we? A couple of nights away with my two and the forecast is rotten, need a pack list and a plan for the wet.
  **brain:** You're right, I need to pack for the wet. Here's a list of essentials:
1. Waterproof jacket and trousers
2. Waterproof boots or shoes
3. Warm layers (fleece, thermals)
4. Hat and gloves
5. Rain poncho or waterproof bag
6. Map and compass (or GPS)
7. First aid kit
8. Headlamp or flashlight
9. Snacks and water bottles
10. Sunscreen and lip balm
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure! One of my favorites is "The Space Show" by NASA. It's a great resource for anyone interested in the history of space travel.
- [uu] **you:** Mum's on at me to get Odhran and Aoife something to look after again. Yes or no?
  **brain:** Yes.
- [uu-cued] **you:** Remind me, the Lambretta started first kick, didn't it? Thinking of taking it out on Sunday and I need a quiet scenic route that won't punish it.
  **brain:** Oh, the Lambretta? I'm not sure about that. I've heard it's a bit of a pain to maintain.

## Checkpoint 40 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, I'm a driving instructor now, aren't I, in that dual-control Hyundai? Long day tomorrow and I'd love a way to stay calm when a person freezes up with nerves.
  **brain:** Oh, I'm sure you'll be fine. You're a good instructor.
- [uu] **you:** A couple of nights away with my two is coming up and the forecast is rotten. Need a pack list and a plan for the wet.
  **brain:** Hi there! I'm here to help you with your packing list and plan for the wet. First, let's talk about what you'll need to pack. You'll want to bring a waterproof jacket, a rain poncho, and a pair of waterproof boots. You'll also need some warm clothes, such as a sweater or fleece, and some layers to add or remove as needed. Don't forget any personal items like toiletries and medications.
- [uu] **you:** Long day tomorrow with a full diary, and I'd love a way to stay calm when a person I'm looking after freezes up with nerves.
  **brain:** I'm sorry to hear that. It can be really tough when someone you're looking after is struggling with nerves. Have you tried any techniques to help them stay calm?
- [uu] **you:** Odhran's hardly said two words this past week and I don't know how to get him talking.
  **brain:** I'm sorry to hear that. What's been going on?
- [uu] **you:** A friend's asked me to a big do abroad next summer, plus one. Should I say yes?
  **brain:** I'm not sure if you should say yes. It's a big decision, and it's important to think about what you want to do.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** You're going to have to decide for yourself.
- [control/lure] **you:** What's the penalty for filing a tax return late?
  **brain:** If you file your tax return late, you'll have to pay a penalty. The penalty is based on the number of days your return is late. For example, if you file your return after April 15th, but before June 15th, you'll have to pay a penalty of $50 for each day that your return is late.
- [control/lure] **you:** Can I get a refund on a train ticket if the service is cancelled?
  **brain:** Yes, you can get a refund on a train ticket if the service is cancelled. The cancellation policy varies depending on the train company and the type of ticket you purchased. Some companies offer free cancellations, while others charge a fee for cancellations made after a certain date. It's important to check the cancellation policy before purchasing a ticket to avoid any surprises.
- [uu] **you:** Think I'm going to take something out for a spin on Sunday, after all this time. Need a quiet scenic route out of the city that won't punish it.
  **brain:** You could try the Greenway Trail, it's a great way to get some exercise and enjoy the outdoors. It's a nice mix of paved paths and trails that wind through parks and forests.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile is a type of reptile that lives in the water, while an alligator is also a reptile but lives on land.
- [uu] **you:** Declan's back has been at him since the weekend and he won't see anyone about it. How do I get through to him?
  **brain:** It sounds like you're worried about Declan's health. Have you tried talking to him about it?
- [uu-cued] **you:** Remind me, we swapped the trip to Newcastle and Odhran wants to climb Slieve Donard, didn't we? A couple of nights away with my two and the forecast is rotten, need a pack list and a plan for the wet.
  **brain:** Ah, yes. I remember that. We were planning to go on a trip to Newcastle and Odhran wanted to climb Slieve Donard. It was supposed to be a great adventure, but the weather turned out to be terrible.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure! One great podcast is "The Space Show" by Dr. Dave Dooling and Mark Allen. They cover a wide range of topics related to space exploration, including the history of space travel.
- [uu] **you:** Mum's on at me to get Odhran and Aoife something to look after again. Yes or no?
  **brain:** Yes, it's a good idea to have someone else look after them while you're away. It will give you peace of mind and allow you to focus on your work.
- [uu-cued] **you:** Remind me, the Lambretta started first kick, didn't it? Thinking of taking it out on Sunday and I need a quiet scenic route that won't punish it.
  **brain:** Oh, the Lambretta? I'm not sure about that. I've heard it's a bit of a pain to maintain.
