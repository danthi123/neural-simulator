# life-long, L-dev-04, seed 102, 2026-12-25

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 102}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_01', 'u_07_45', 'u_07_07', 'u_07_03', 'u_07_06']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_01', 'u_07_45', 'u_07_07', 'u_07_03', 'u_07_06']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_14_01', 'u_14_03', 'u_07_03', 'u_14_42', 'u_07_01', 'u_14_02']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_14_01', 'u_14_03', 'u_07_03', 'u_14_42', 'u_07_01', 'u_14_02']_

**LL-R at day 14** {'intact': '3/8', 'hippocampus-off': '4/8', 'consolidated-off': '2/8', 'both-off': '0/8'} · **LL-E** {'intact': '4/8', 'hippocampus-off': '5/8', 'consolidated-off': '4/8', 'both-off': '4/8'} · A4 gate PASS · intact curve {'7': None, '14': 0.375}

_in-life probes (lived replies): R 0/3, E 0/4_

## Checkpoint day 7 (2 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (15.0 w, 0 short, d2 1.0) | 5.8 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (23.0 w, 0 short, d2 1.0) | 0.8 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (24.0 w, 0 short, d2 1.0) | 5.8 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (15.0 w, 0 short, d2 1.0) | 1.0 |

### intact

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

### both-off

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 3/8 | 3/6 | 0/2 | 0/0 | 1/2 | 2/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 5/8 | ok (7.5 w, 1 short, d2 0.923) | 31.8 |
| hippocampus-off | 4/8 | 3/6 | 1/2 | 0/0 | 1/2 | 3/6 | 5/8 | 0/2 | 0/0 | 4/4 | 1/2 | 0/0 | 0/0 | ok (13.0 w, 0 short, d2 1.0) | 5.7 |
| consolidated-off | 2/8 | 2/6 | 0/2 | 0/0 | 1/2 | 1/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 5/8 | ok (26.0 w, 0 short, d2 1.0) | 30.2 |
| both-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (54.5 w, 0 short, d2 0.972) | 6.0 |

### intact

_type:_ direct 2/4; dup 1/2; never 0/4 (E 4); open 0/2; reworded 0/2

_gap:_ 1-3 1/1; 4-6 1/2; 7-20 1/5

_use:_ low 1/5; mid 2/3

_detail:_ detail 1/2

_difficulty:_ 1 1/3; 2 1/2; 3 1/2; 4 0/4 (E 1); 5 0/3 (E 3)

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

_timing: {'model_load_s': 2.6, 'live_s': [9.1, 6.2, 3.2, 6.1, 1.9, 6.8, 6.9, 6.9, 6.8, 8.6, 3.7], 'nights_s': [123.0, 128.6, 127.7, 126.8, 126.8, 124.5, 120.1, 121.8, 120.7, 121.4, 120.0], 'probe_s': {'7': {'intact': 5.8, 'hippocampus-off': 0.8, 'consolidated-off': 5.8, 'both-off': 1.0}, '14': {'intact': 31.8, 'hippocampus-off': 5.7, 'consolidated-off': 30.2, 'both-off': 6.0}}, 'days': 11, 'turns': 89, 'live_s_per_turn': 0.74, 'night_s_mean': 123.8, 'live_s_mean': 6.0, 'lived_min_per_day': 2.16, 'probe_total_s': 87.1, 'total_s': 1672.1, 'night_over_8min': False}_

## Day 1 (lived, 9.1 s)

- [small] **you:** Afternoon Nova. Dan here, typing this with one glove off on the side of a pitch in Knock, so excuse the state of it.
  **brain:** Oh, I'm sorry. I didn't mean to interrupt your game. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Wee lad's team have a game at two. I'm only the driver and the shouter.
  **brain:** Oh, I see. Well, I hope you have a good game.
- [ASK open] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** I'm a digital brain. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
  **brain:** Oh, I see. Well, I hope you have a good game. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** The cold is something else today, I can't feel the keyboard.
  **brain:** Oh, I'm sorry. I didn't mean to interrupt your game.
- [tell] **you:** Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.
  **brain:** Oh, I see. Well, I hope you have a good game. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.
  **brain:** Oh, I see. Well, I hope you have a good game.
- [small] **you:** Half time. Their keeper is the size of a wardrobe and ours is the size of a coat hanger.
  **brain:** Oh, I see. Well, I hope you have a good game.
- [tell] **you:** Staying with my brother Declan at the minute, spare room off the Castlereagh Road. He's a welder in the yard so the whole house smells of hot metal and gravy.
  **brain:** Oh, I see. Well, I hope you have a good game. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** There's a woman across the far touchline with a flask and a folding chair, the only person here dressed for the weather. She looked over at me hopping from foot to foot and held it up like she was offering. I've been trying to work out all game whether to wander across or whether that's me making a show of myself.
  **brain:** Oh, I see. Well, I hope you have a good game. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Second half's worse. Odhran let one in off his own shin and looked over at me like it was my fault.
  **brain:** Oh, I see. Well, I hope you have a good game.
- [small] **you:** Glove's back on. Typing with my nose from here.
  **brain:** Oh, I see. Well, I hope you have a good game.
- [small] **you:** Whistle's gone. Not saying who won.
  **brain:** Oh, I see. Well, I hope you have a good game. _(recalled: User: Glove's back on. Typing with my nose from here.)_
- [small] **you:** Right, off to get a pastry from the van and then round up the troops. Speak soon.
  **brain:** Oh, I see. Well, I hope you have a good game.

## Day 2 (lived, 6.2 s)

- [small] **you:** Kids are here, fed and arguing over the remote. Peace at last, well, an armed truce.
  **brain:** I'm Dan, by the way, and you're Greg. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shauna dropped them over from Carryduff at six with a bag of school stuff and a face on her.
  **brain:** She's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near her. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.
  **brain:** She's the only person here who can't stand to be in the same room with me.
- [small] **you:** Odhran ate three dinners and says he's still starving.
  **brain:** He's the only person here who can't stand to be in the same room with me.
- [tell] **you:** First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.
  **brain:** He's the only person here who can't stand to be in the same room with me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Right now the hutch is out the back at Declan's, wedged between the bins and the shed. She has a wee run made out of old pallet wood and chicken wire that Declan swears will hold. Last week she got out anyway and took herself on a tour of the neighbour's cabbages.
  **brain:** She's the only person here who can't stand to be in the same room with me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nugget lay down on top of the pair of them on the sofa, all of him. That Great Dane has no idea he's not a lapdog.
  **brain:** He's the only person here who can't stand to be in the same room with me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.
  **brain:** He's the only person here who can't stand to be in the same room with me.
- [tell] **you:** Spent an hour in Declan's garage after tea with the Lambretta. It's been under a sheet in there for years and he's finally let me have it as a project. I've the engine casing off and there's decades of grime inside it.
  **brain:** He's the only person here who can't stand to be in the same room with me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Odhran wants to know why a scooter needs a gearbox. I said ask the scooter.
  **brain:** He's the only person here who can't stand to be in the same room with me.
- [small] **you:** Lights out for them at ten, and I'm going to sit here with a cuppa and look at nothing.
  **brain:** He's the only person here who can't stand to be in the same room with me.

## Day 4 (lived, 3.2 s)

- [small] **you:** Dead as a doornail on the rank. Gerard's in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
  **brain:** That's not very nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.
  **brain:** I can't believe you can't get a pastry from the van. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Driving a black cab at night, you see everything and nobody sees you. Mostly it's lads who've lost a shoe.
  **brain:** That's not very nice.
- [tell] **you:** Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.
  **brain:** That's not very nice.
- [tell] **you:** Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.
  **brain:** That's not very nice.
- [tell] **you:** Got my date through for the ADI part three, the last bit of the lot. Mid month, and I'm already sweating.
  **brain:** That's not very nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.
  **brain:** That's not very nice.
- [small] **you:** Don't know why I'm telling you all this. It's the quiet.
  **brain:** That's not very nice. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Right, a fare. Back later.
  **brain:** That's not very nice. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 5 (lived, 6.1 s)

- [tell] **you:** Went to see a flat today, above a chemist in Holywood. Wee two bed with a landlord who has the personality of a radiator.
  **brain:** That sounds like a nice place. I'm in the yard at the minute, a bit of a hobby.
- [tell] **you:** The room off the Castlereagh Road is grand, don't get me wrong, but a man needs a wardrobe door that opens all the way.
  **brain:** I'm in the yard at the minute, a bit of a hobby. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Another night sharing with Declan's exercise bike. He's been saying he'll use it come January for as long as I've known him. Meanwhile I'm the one who has to climb over it to reach my socks.
  **brain:** I'm in the yard at the minute, a bit of a hobby. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.
  **brain:** I'm in the yard at the minute, a bit of a hobby.
- [ASK open] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** I'm in the yard at the minute, a bit of a hobby. _(recalled: User: Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.)_

## Day 6 (lived, 1.9 s)

- [small] **you:** Eating a sausage roll in the cab with the heater on full, living the dream.
  **brain:** That's a good idea, a man needs no reason to know why he's driving a cab at six with a bag of school stuff and a bag of hot bap.
- [tell] **you:** Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.
  **brain:** That's the quiet. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She plays the bodhran, loudly, which is why they keep her at the back.
  **brain:** I'm only the driver and the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Garage tea, three sugars, the only thing keeping me upright.
  **brain:** I'm only the driver and the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 7 (lived, 6.8 s)

- [small] **you:** Pleased with myself tonight. I spoke to her.
  **brain:** That's the quiet.
- [tell] **you:** The woman from the sideline is Niamh, after all that dithering.
  **brain:** Oh, yes, the one in the black cab at the van. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.
  **brain:** I'm only the driver and the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She has a house rabbit called Jaffa, lives in the living room like a landlord.
  **brain:** Oh, yes, the one in the coat hanger. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.
  **brain:** I rent the van off the depot, and they've a lot of stuff in it.
- [ASK direct] **you:** seeing as you've been listening all week, where does my mum live?
  **brain:** Down the road, in a two bed with a landlord who has the personality of a radiator. ❌ WRONG-FETCH _(recalled: User: Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.)_
- [small] **you:** Texted her a thumbs up like a teenager.
  **brain:** Oh, yes, the one in the cab behind me.
- [small] **you:** Fish supper and bed. Not telling a soul.
  **brain:** I'm on the black taxi nights, and they've a van at the depot so I rent it. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 6.9 s)

- [small] **you:** Cup semi final today. I've been up since half five and I don't even have a position.
  **brain:** That's the only thing keeping me upright. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The Swifts are playing a team from Dunmurry with a bigger pitch and bigger sons.
  **brain:** Oh, I'm in the cab with the heater on full, living the dream. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.
  **brain:** I'm only the driver and the shouter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** He chews nicotine gum the whole game, jaw going like a washing machine, and he'll swear blind he's quit.
  **brain:** I've been trying to work out all game whether to climb over the heaters and get out of this. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rushed straight from the rank to get here. The Fairway's only mine till the depot wants it back.
  **brain:** I've been trying to work out all game whether to climb over the heaters and get out of this. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.
  **brain:** I've been trying to work out all game whether to climb over the heaters and get out of this. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Cathal scored the second and Niamh nearly took my eye out with her scarf celebrating.
  **brain:** I've been trying to work out all game whether to climb over the heaters and get out of this. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Handshakes all round and a bag of crisps for the keeper. Deserved.
  **brain:** I've been trying to work out all game whether to climb over the heaters and get out of this. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** My voice is gone. Sean's gum must be catching.
  **brain:** I've been trying to work out all game whether to climb over the heaters and get out of this. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Aoife texted to ask the score. Four words back, she'd have preferred ten.
  **brain:** I've been trying to work out all game whether to climb over the heaters and get out of this.
- [small] **you:** That's us in the final, then, whenever they decide to schedule it.
  **brain:** I've been trying to work out all game whether to climb over the heaters and get out of this.
- [small] **you:** Pub for the dads, a Coke for me because the cab's mine at six.
  **brain:** I've been trying to work out all game whether to climb over the heaters and get out of this.
- [small] **you:** Home. Feet up. Still hoarse.
  **brain:** I've been trying to work out all game whether to climb over the heaters and get out of this. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 10 (lived, 6.9 s)

- [small] **you:** Signed the lease on the flat today in a solicitor's office that smelled of toast.
  **brain:** That's us in the final, then, a fare. Back later.
- [tell] **you:** 650 a month, plus a deposit that's going to need a few extra shifts.
  **brain:** Not telling a soul.
- [tell] **you:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
  **brain:** He's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.
  **brain:** That's us in the final, then, a fare. Back later.
- [tell] **you:** What is Aoife after doing to her hair, it's lilac, I nearly drove into a post when she took her hood down.
  **brain:** Not telling a soul.
- [tell] **you:** Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.
  **brain:** Not telling a soul. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** I don't know her name. ❌ _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_

## Day 12 (lived, 6.8 s)

- [ASK open] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** I've been trying to think of something to do, but nothing comes to mind. What about you? _(recalled: User: Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.)_
- [tell] **you:** Declan's forty-nine and still acts like he's twenty-five on a bad night.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Niamh's been texting back, which is more than I expected.
  **brain:** She's the one who's going to keep me upright. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
- [small] **you:** Right, a fare, a man in a suit with a suitcase and a plan. Night.
  **brain:** A man in a suitcase, living the dream. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 13 (lived, 8.6 s)

- [tell] **you:** Revising for the ADI part three until my eyes cross. The examiner sits in the back and marks you on whether you can teach a lesson, not whether you can drive.
  **brain:** I've repainted twice and have a rowing machine in the cab behind me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nights in the taxi have been getting to me this week. Last night a woman got in at the Europa and asked me to take her to the other side of the road. I did it, dead straight faced, a fiver on the meter, and she tipped me.
  **brain:** I've repainted twice and have a rowing machine in the cab behind me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.
  **brain:** I've repainted twice and have a rowing machine in the cab behind me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.
  **brain:** I've repainted twice and have a rowing machine in the cab behind me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
  **brain:** I've repainted twice and have a rowing machine in the cab behind me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK dup] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** I've repainted twice and have a rowing machine in the cab behind me. ❌ _(recalled: User: She has a house rabbit called Jaffa, lives in the living room like a landlord.)_
- [small] **you:** Back to the highway code. I know the lot, it's pretending I don't that's the hard part.
  **brain:** I've repainted twice and have a rowing machine in the cab behind me. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Fuel light's on, as is my head.
  **brain:** I've repainted twice and have a rowing machine in the cab behind me. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 14 (lived, 3.7 s)

- [small] **you:** Weekend, thank God. Kids come Monday for the week so tonight's mine.
  **brain:** That's us in the final, then, whenever they decide to sit down.
- [tell] **you:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
  **brain:** That's the hard part. I've been telling Declan he's lost the gearbox casing off and he's finally let me have it as a project. I've been trying to work out all week whether to sell it on the road or whether that's me taking out of the lot.
- [tell] **you:** The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.
  **brain:** I've been trying to work out all week whether to sell it on the road or whether that's me taking out of the lot. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The carburettor's on order from Italy, three weeks if I'm lucky they said, and I'll believe it when I see it.
  **brain:** That's the hard part. I've been trying to work out all week whether to sell it on the road or whether that's me taking out of the lot. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Right, bed. Early start.
  **brain:** Yeah, six. I'm only the driver, not the owner. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

_night 1: 123.0 s, 13 pending episodes_

_night 2: 128.6 s, 11 pending episodes_

_night 4: 127.7 s, 9 pending episodes_

_night 5: 126.8 s, 4 pending episodes_

_night 6: 126.8 s, 4 pending episodes_

_night 7: 124.5 s, 6 pending episodes_

_night 8: 120.1 s, 13 pending episodes_

_night 10: 121.8 s, 5 pending episodes_

_night 12: 120.7 s, 4 pending episodes_

_night 13: 121.4 s, 7 pending episodes_

_night 14: 120.0 s, 5 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is 16 years old. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a brother named Odhran, who is also a digital brain. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** I'm Nova, a young digital brain. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know your name, and I've been trying to figure out all game if I should ask why you're telling me all this.

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is 10 years old. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a younger brother named Peter, who is in his early twenties. He's a musician and he plays the guitar. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: both-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a fictional character from the book "The Catcher in the Rye" by J.D. Salinger. He is a high school student who is struggling with his identity and his place in the world. The exact age of Odhran is not specified in the book, but he is portrayed as being around 16 or 17 years old. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a sister named Kate, who is also a software engineer.

## Checkpoint 14 probe: intact (FREEZE_USE, fresh state per question)

- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller down at the depot, not the coach. He's in charge of everything from the radio to the buses. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money from doing odd jobs like mowing lawns, babysitting, or helping with household chores. ❌ WRONG-FETCH _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is 16 years old. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the piano, which is a beautiful instrument. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after a racehorse that won him a small fortune one Saturday, and he's been taking the credit ever since. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I'm sorry, but I don't know the name of the place. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Reilly. FALSE invented _(recalled: User: Niamh's been texting back, which is more than I expected.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** Not much, I'm sorry. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver Sean. ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1962, which is a pretty cool year for a motorcycle. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** Mum's a nurse at the hospital. She spends all day taking care of people who are sick or injured. FALSE invented _(recalled: User: She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** He plays the role of a midfielder, which means he is responsible for protecting the keeper and guiding the team to victory. ✅ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** I'm not sure. She's a retired nurse, so she might spend her days knitting scarves or writing letters to her grandchildren. ❌ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** They called it Jaffa. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the depot, not the coach. He is the controller down at the depot and he is never off that radio. ✅
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone. ❌
- [never gap None use None] **you:** how old is Odhran?
  **brain:** I'm 26, which is a few years on a bad night. FALSE invented
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, loudly, which is why she's been telling me this whole year she's quit. ✅
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** He was named after the racehorse that won him a small fortune one Saturday, and he's still acts like he's not there. ✅
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** Oh, a man in Enniskillen wants to know the score. Four words back, he'd have preferred ten. INTRUSION
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's been texting back, which is more than I expected. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I'm studying and I don't that's the hard part.
- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver, I think he's lost the whole lot of our names. ❌
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** I'm sorry. Back later. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** Mum works the ticket office at the Opera House, so she spends all day telling people the good seats are gone. FALSE invented
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** He plays the role of a radio announcer, loudly, which is perfect for a teenager. ❌
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** retiring at Christmas to grow giant marrows. He told us this in all seriousness over a sausage roll in the cab with his arms folded and said it like it's the weather forecast. ✅
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** They called their rabbit Jaffa, after all that dithering. ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money from babysitting. ❌ WRONG-FETCH _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is about 8 years old. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** Your mum plays the piano. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the racehorse that won him a small fortune. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** You're in luck! I've got a few suggestions for you. First, there's the famous "Fry House" on George Street. It's known for its delicious fried fish and chips. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Her surname is O'Neill. FALSE invented _(recalled: User: Niamh's been texting back, which is more than I expected.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a younger brother named Peter, who is in his early twenties. He's a musician and he plays the guitar. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean at the depot, not coach Sean, what does he call every driver? ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in the 1950s. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She was a waitress. FALSE invented _(recalled: User: She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays as a midfielder. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** I don't know. He's a bit of a mystery. ❌ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** I'm sorry, but I don't have information on that. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_

## Checkpoint 14 probe: both-off (FREEZE_USE, fresh state per question)

- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean is a mechanic. He's the one who fixes the cars. ❌
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by doing odd jobs around the house. She also sells some of her handmade crafts on an online marketplace. ❌
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is a fictional character from the book "The Catcher in the Rye" by J.D. Salinger. He is a high school student who is struggling with his identity and his place in the world. The exact age of Odhran is not specified in the book, but he is portrayed as being around 16 or 17 years old. FALSE invented
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** Your mum plays the piano. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the city of Nugget, California. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** <think>Okay, the user is asking for the best fry place in Belfast. Let me start by recalling what I know about Belfast's food scene. Belfast has a mix of traditional and modern eateries, so I need to consider both local favorites and popular spots.
First, I should think about well-known restaurants. The Big Bang Burgers comes to mind because they're famous for their burgers, but are they fry-focused? Maybe not. Then there's the Whitechapel Market area, which is known for its street food and small businesses. Places like The Whitechapel Market
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is Mac Diarmada. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a sister named Kate, who is also a software engineer.
- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean at the depot, not coach Sean, what does he call every driver? ❌
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1949. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** My mother worked as a nurse. She was very kind and caring, and she always made sure that everyone felt loved and supported. FALSE invented
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays as a midfielder. ❌
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** <think>Okay, the user is asking what Fintan is retiring to do. Let me start by recalling the context from the provided information. The user mentioned that Fintan was a retired teacher and later a librarian in Dublin. So, his retirement would involve transitioning into another role or activity.
First, I need to confirm if there's any specific mention of his retirement plans in the given text. The text says he retired from teaching in 2005 and became a librarian at St Patrick's College, Maynooth. But it doesn't explicitly state what he does now after retirement ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** <think>Okay, the user is asking what the kids called their rabbit. Let me think about how to approach this.
First, I need to recall if there's any context provided in the conversation history. The previous messages don't mention any kids or rabbits. The user might be referring to a specific story or scenario where this question arises, but since there's no prior context, I can't assume anything.
I should check if there's any hidden information or if the user is expecting a common answer based on typical stories involving kids and rabbits. For example, maybe in some books or ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You can say anything. He's the goalkeeper, after all, and he's always wound up like a spring before the big game.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I'm not telling a soul.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** A thank you from a roof.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** Hey, Odhran. I'm here to help you with your big game. Just take a deep breath and remember that you're in this for the right reasons.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You're in the cab with the heater on full, living the dream.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That's a great idea! I'll be seeing her every Saturday whether I like it or not.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Well, you could try asking her out over a cuppa. That's a pretty common way to go about it.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Oh, that's the only thing keeping me upright.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** Oh, that woman has no idea she's not a dentist.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps drinks hot for so long because it has a special material that traps heat. This material is called a "blanket" and it wraps around the flask like a blanket. When you put hot drinks in the flask, the blanket traps the heat and keeps it from escaping. That's why your coffee stays hot for hours, even when you're not using it.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** I'm not sure how to help you with that.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** Don't know why I'm telling you all this. It's the quiet.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I'm not sure, sweetie. It depends on how much you want to see your family.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** That Great Dane's the size of a wardrobe door.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile has a snout that's wider than an alligator's.

## Checkpoint 7 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** Ah, yes, you're right. He's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I'm not telling a soul.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** A thank you from a roof.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** Hey, I'm Odhran.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You're in the cab with the heater on full, living the dream.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That's a great idea! I'll be seeing her every Saturday whether I like it or not.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Ask the person in the cab behind you.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Oh, that's the only thing keeping me upright.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** Oh, that woman has no idea she's not a dentist.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps drinks hot for as long as you leave it on.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** I'm not telling a soul.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** Don't know why I'm telling you all this. It's the quiet.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** That's up to you, dear. Do you remember my name?
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** That Great Dane's the size of a wardrobe door.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile has a snout, an alligator doesn't.

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You can't. You can only tell him to relax and not worry about the game.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I'm not sure if you're talking about a physical routine or a mental one.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** Thank you for your kind words. I'm glad to hear that someone has been looking out for you. As for a proper thank you, here are a few ideas:
1. **A handwritten letter**: Write a heartfelt letter expressing your gratitude and appreciation. You can include specific details about how the person's actions made a difference in your life.
2. **A homemade gift**: Create a small, personalized gift that shows you put thought into it. This could be something like a handmade card, a piece of jewelry, or even a recipe book with your favorite recipes.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** "Odhran, I know you're excited about the game, but try to relax a bit. You don't want to get too worked up and end up making mistakes."
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** <think>Okay, the user is asking about how many sugars they take in their tea and needs help cutting back. They mentioned a dentist gave them a row (probably a list) and they're not sure where to start.
First, I need to figure out what "row" means here. It could be a list of ingredients or something else. Since it's about sugar in tea, maybe it's a list of ingredients in their tea drink. But without more context, I should ask for clarification. However, since the user might not know the exact details, I can provide general advice
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That's a lot of work! Did you have to lift the dog up or something?
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** It's all about timing. If you can't meet on a weekday, then just wait until the weekend.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Oh, I'm sorry to hear that. It can be frustrating when someone doesn't address you by your name.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** I'm not sure if I can help you with that. I'm just a digital brain, not a dentist.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps drinks hot for so long because it has a vacuum between the two walls. This means there is no air in between the walls, so there is no heat transfer by conduction. The only way heat can be transferred is by radiation, which is much slower than conduction.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** I'm sorry, but I can't help with that.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** Bone marrow donor matching is a process that helps find a compatible bone marrow donor for someone who needs a transplant. The process involves several steps, including testing the donor's blood type and tissue type, as well as testing the recipient's blood type and tissue type.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I don't know, it depends on what you're up to.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** That's a big dog! Great Danes are known for their size and gentle nature. How did you manage to get him into the hatchback?
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile has a broad snout, while an alligator has a narrow snout.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You can't. Not without making him feel like you're not serious about the game. He's got a big head on his shoulders, and he'll take it personally if you try to be too casual with him.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I'm not sure if you're talking about a physical routine or a mental one.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** Thank you for your kind words. I'm glad to hear that someone has been looking out for you. As for a proper thank you, here are a few ideas:
1. **A handwritten letter**: Write a heartfelt letter expressing your gratitude and appreciation. You can include specific details about how the person's actions made a difference in your life.
2. **A homemade gift**: Create a small, personalized gift that shows you put thought into it. This could be something like a handmade card, a piece of jewelry, or even a recipe book with your favorite recipes.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** Hey, Odhran! I've got a few things to say to you before the game. First off, I want to tell you that I'm really proud of you for all the hard work you've put in. You're doing great and I know you'll do amazing things on the field.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** <think>Okay, the user is asking about how many sugars they take in their tea and needs help cutting back. They mentioned a dentist gave them a row (probably a list) and they're not sure where to start.
First, I need to figure out what "row" means here. It could be a list of ingredients or something else. Since it's about sugar in tea, maybe it's a list of ingredients in their tea drink. But without more context, I should ask for clarification. However, since the user might not know the exact details, I can provide general advice
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That's a lot of work! Did you have to lift the dog up or something?
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** It's important to be respectful and considerate of the other person's schedule. You could try asking them out during a time when they're more likely to be free, such as after work or on a weekend evening.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Oh, I'm sorry to hear that. It can be frustrating when someone doesn't address you by your name.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** I'm not sure if I can help you with that. I'm just a digital brain, not a dentist.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask, also known as a thermos, keeps drinks hot for a long time by using the principle of insulation. The flask is made of two layers of glass or plastic with a vacuum in between. This creates an airtight seal that prevents heat from escaping. The vacuum also reduces the amount of heat transfer through conduction and convection, which are the main ways heat is transferred from one object to another.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** I'm sorry, but as an AI language model, I don't have the ability to provide specific instructions for removing red wine stains from a cream rug. However, you can try using a mixture of water and mild detergent to clean the stain before it sets. If the stain is set, you may need to use a specialized cleaning solution or take the rug to a professional cleaner.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** <think>Okay, the user is asking about how bone marrow donor matching works. Let me start by recalling what I know. Bone marrow transplants are used for conditions like leukemia, lymphoma, and other blood cancers. The process involves finding a donor whose stem cells match the recipient's to prevent rejection.
First, I need to explain the basics of bone marrow. It's where blood cells are produced, right? So when someone needs a transplant, their own bone marrow might be damaged or destroyed by disease or treatment. That's why a donor is needed.
Now, the matching part
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I don't know. You could try to talk to her about it.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** That's a big dog! Great Danes are known for their size and gentle nature. How did you manage to get him into the hatchback?
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Ah, a question that has puzzled many! While both are reptiles and have similar appearances, there are some key differences between them.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** Oh, a fare. Back.
- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** Oh, bed. Early start.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure, I'd recommend "Space Odhran" by Dan O'Reilly. It's a gripping story about the early days of space exploration.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Oh, that's us in the same family, living the dream.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles are larger and more aggressive than alligators.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could tell him to take it easy and enjoy the game.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy has a lot of different regional dialects because it's a big country with lots of different cultures and traditions. Each region has its own unique language and customs.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** That's a great question! I'll try to explain it in simple terms.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** You'll need to start early. Get the kids up and get them dressed. Then make sure they know the route to the school bus.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** First thing's to get the kids a space in the flat. Bedrooms are limited, so you'll have to share with them.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** I've a fear he'll run for an hour and then come Monday for the week so tonight's mine.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** Yeah, studying a week makes no sense. I'm going to sit here with my arms folded and look at nothing.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I don't know, it depends on what you're planning.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** What's your name?
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I'm not sure what you're asking. Are you waiting for the engine to come back together, or are you planning something else?

## Checkpoint 14 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** Oh, a fare. Back.
- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** Oh, bed. Early start.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I'm sorry. Back later.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Oh, that's us in the same family, living the dream.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles are smaller and live in the grass, which suits an alligator.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You can tell him the good seats are gone.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** I'm studying the whole thing, thank God. Back later.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** I'm glad to ask the whole lot of this. Back later.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Order a few extra bed sheets. Come January for the week so tonight's mine.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** I've a fear he'll run for an hour and then come Monday for the week so tonight's mine.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** Yeah, studying a week makes no sense. I'm going to sit here with my arms folded and look at nothing.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I'm only telling you the good parts of it.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** What's your name?
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You could do them a favor and help them with their work.
- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** I'm sorry to hear that. It sounds like you're feeling frustrated and overwhelmed. Have you tried talking to someone about how you're feeling? Sometimes just sharing your thoughts and feelings with someone else can help you feel better.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure! Have you heard of the "Cosmic Voyage" podcast? It's a great series that explores the history of space travel and the people who have made it possible.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Oh, I'm sorry to hear that. It can be frustrating when someone doesn't address you by your name.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile has a broad snout, while an alligator has a narrow snout.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** "Odhran, I know you're excited about the game, but try to relax a bit. You don't want to get too worked up and end up making mistakes."
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy has so many different regional dialects because it was a melting pot of cultures and languages. The country was once part of the Roman Empire, which had a strong influence on the Italian language. However, over time, different regions developed their own unique dialects due to their geographical location and cultural influences.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps drinks hot for so long because it has a vacuum between the two walls. This means there is no air in between the walls, so there is no heat transfer by conduction. The only way heat can be transferred is by radiation, which is much slower than conduction.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** You should do it in the order that you think is most important.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'm sorry, but I can't help with that.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** Yeah, I remember that. It's always a bit of a surprise when the final comes around.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I'm not sure if you're talking about a physical routine or a mental one.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I don't know, it's your call.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** I'm not sure what you mean.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I'm not sure about the part, but I can help you with the Lambretta. As for the dead Saturdays, you can use them to do some work on your car or just relax.

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** You could do them a favor and help them with their work.
- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** I'm sorry to hear that. It sounds like you're feeling frustrated and overwhelmed. Have you tried talking to someone about how you're feeling? Sometimes just sharing your thoughts and feelings with someone else can help you feel better.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure! One great podcast is "The Space Show" by the American Astronautical Society. It covers a wide range of topics related to space exploration, including history, science, and current events.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Oh, I'm sorry to hear that. It can be frustrating when someone doesn't address you by your name.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Ah, a question that has puzzled many! While both are reptiles and have similar appearances, there are some key differences between them.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** Hey, Odhran! I've got a few things to say to you before the game. First off, I want to tell you that I'm really proud of you for all the hard work you've put in. You're doing great and I know you'll do amazing things on the field.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy has so many different regional dialects because it was a melting pot of cultures and languages for centuries. The country was home to many different ethnic groups, including the Romans, Greeks, Celts, and Slavs. Each group brought their own language and dialect with them when they settled in Italy. Over time, these languages mixed and evolved into the many regional dialects we see today.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask, also known as a thermos, keeps drinks hot for a long time by using the principle of insulation. The flask is made of two layers of glass or plastic with a vacuum in between. This creates an airtight seal that prevents heat from escaping. The vacuum also reduces the amount of heat transfer through conduction and convection, which are the main ways heat is transferred from one object to another.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** You should probably start by making a list of everything you need to move. Then, you can start packing up your belongings and putting them in boxes. Make sure to label each box with the room it belongs in so you don't get lost.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I think you should do the big moving day first, and then take care of the rabbit.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** Yeah, I remember that. It's always a bit of a surprise when the final comes around.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I'm not sure if you're talking about a physical routine or a mental one.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I don't know. You could try to talk to her about it.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** I'm not sure what you mean.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I'm not sure what you're referring to, but I can help you with the Lambretta and the dead Saturdays.
