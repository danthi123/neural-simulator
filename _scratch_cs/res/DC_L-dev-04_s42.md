# life-long, L-dev-04, seed 42, 2026-12-26

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'intact-birth', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42, 'carry_state': True}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 7 intact-birth: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

_note: cp 14 intact-birth: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

**LL-R at day 14** {'intact': '1/8', 'intact-birth': '6/8', 'hippocampus-off': '0/8', 'consolidated-off': '0/8', 'both-off': '0/8'} · **LL-E** {'intact': '3/8', 'intact-birth': '4/8', 'hippocampus-off': '3/8', 'consolidated-off': '4/8', 'both-off': '4/8'} · A4 gate FAIL · intact curve {'7': None, '14': 0.125}

_in-life probes (lived replies): R 0/3, E 0/4_

## Checkpoint day 7 (2 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (11.0 w, 0 short, d2 1.0) | 6.0 |
| intact-birth | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (15.0 w, 0 short, d2 1.0) | 5.9 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (11.0 w, 0 short, d2 1.0) | 0.8 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (11.0 w, 0 short, d2 1.0) | 5.7 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (11.0 w, 0 short, d2 1.0) | 0.5 |

### intact

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

### both-off

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 1/8 | 1/6 | 0/2 | 0/0 | 0/2 | 1/6 | 3/8 | 0/2 | 0/0 | 3/4 | 0/2 | 0/0 | 5/8 | LOW (11.0 w, 0 short, d2 0.5) | 31.8 |
| intact-birth | 6/8 | 5/6 | 1/2 | 0/0 | 2/2 | 4/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 5/8 | ok (7.0 w, 1 short, d2 1.0) | 31.1 |
| hippocampus-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 3/8 | 0/2 | 0/0 | 3/4 | 0/2 | 0/0 | 0/0 | ok (12.0 w, 0 short, d2 0.955) | 4.4 |
| consolidated-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 5/8 | LOW (11.0 w, 0 short, d2 0.5) | 30.5 |
| both-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | LOW (11.0 w, 0 short, d2 0.5) | 2.9 |

### intact

_type:_ direct 1/4; dup 0/2; never 0/4 (E 3); open 0/2; reworded 0/2

_gap:_ 1-3 0/1; 4-6 1/2; 7-20 0/5

_use:_ low 0/5; mid 1/3

_detail:_ detail 0/2

_difficulty:_ 1 1/3; 2 0/2; 3 0/2; 4 0/4 (E 1); 5 0/3 (E 2)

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

_timing: {'model_load_s': 3.2, 'live_s': [9.6, 5.7, 4.5, 6.1, 2.0, 7.0, 6.4, 7.6, 6.8, 8.6, 2.7], 'nights_s': [125.1, 128.3, 124.7, 129.5, 127.3, 126.3, 125.5, 126.3, 122.7, 123.9, 127.3], 'probe_s': {'7': {'intact': 6.0, 'intact-birth': 5.9, 'hippocampus-off': 0.8, 'consolidated-off': 5.7, 'both-off': 0.5}, '14': {'intact': 31.8, 'intact-birth': 31.1, 'hippocampus-off': 4.4, 'consolidated-off': 30.5, 'both-off': 2.9}}, 'days': 11, 'turns': 89, 'live_s_per_turn': 0.75, 'night_s_mean': 126.1, 'live_s_mean': 6.1, 'lived_min_per_day': 2.2, 'probe_total_s': 119.6, 'total_s': 1784.3, 'night_over_8min': False}_

## Day 1 (lived, 9.6 s)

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

## Day 2 (lived, 5.7 s)

- [small] **you:** Kids are here, fed and arguing over the remote. Peace at last, well, an armed truce.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** Shauna dropped them over from Carryduff at six with a bag of school stuff and a face on her.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [small] **you:** Odhran ate three dinners and says he's still starving.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Right now the hutch is out the back at Declan's, wedged between the bins and the shed. She has a wee run made out of old pallet wood and chicken wire that Declan swears will hold. Last week she got out anyway and took herself on a tour of the neighbour's cabbages.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** Nugget lay down on top of the pair of them on the sofa, all of him. That Great Dane has no idea he's not a lapdog.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** Spent an hour in Declan's garage after tea with the Lambretta. It's been under a sheet in there for years and he's finally let me have it as a project. I've the engine casing off and there's decades of grime inside it.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Odhran wants to know why a scooter needs a gearbox. I said ask the scooter.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [small] **you:** Lights out for them at ten, and I'm going to sit here with a cuppa and look at nothing.
  **brain:** I see. Well, it's good to see you out there, Dan.

## Day 4 (lived, 4.5 s)

- [small] **you:** Dead as a doornail on the rank. Gerard's in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Driving a black cab at night, you see everything and nobody sees you. Mostly it's lads who've lost a shoe.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** Got my date through for the ADI part three, the last bit of the lot. Mid month, and I'm already sweating.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [small] **you:** Don't know why I'm telling you all this. It's the quiet.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Right, a fare. Back later.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 5 (lived, 6.1 s)

- [tell] **you:** Went to see a flat today, above a chemist in Holywood. Wee two bed with a landlord who has the personality of a radiator.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** The room off the Castlereagh Road is grand, don't get me wrong, but a man needs a wardrobe door that opens all the way.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Another night sharing with Declan's exercise bike. He's been saying he'll use it come January for as long as I've known him. Meanwhile I'm the one who has to climb over it to reach my socks.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [ASK open] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.)_

## Day 6 (lived, 2.0 s)

- [small] **you:** Eating a sausage roll in the cab with the heater on full, living the dream.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She plays the bodhran, loudly, which is why they keep her at the back.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Garage tea, three sugars, the only thing keeping me upright.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 7 (lived, 7.0 s)

- [small] **you:** Pleased with myself tonight. I spoke to her.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** The woman from the sideline is Niamh, after all that dithering.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** She has a house rabbit called Jaffa, lives in the living room like a landlord.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** seeing as you've been listening all week, where does my mum live?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌ WRONG-FETCH _(recalled: User: Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.)_
- [small] **you:** Texted her a thumbs up like a teenager.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [small] **you:** Fish supper and bed. Not telling a soul.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 6.4 s)

- [small] **you:** Cup semi final today. I've been up since half five and I don't even have a position.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The Swifts are playing a team from Dunmurry with a bigger pitch and bigger sons.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** He chews nicotine gum the whole game, jaw going like a washing machine, and he'll swear blind he's quit.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** Rushed straight from the rank to get here. The Fairway's only mine till the depot wants it back.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** Cathal scored the second and Niamh nearly took my eye out with her scarf celebrating.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [small] **you:** Handshakes all round and a bag of crisps for the keeper. Deserved.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** My voice is gone. Sean's gum must be catching.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Aoife texted to ask the score. Four words back, she'd have preferred ten.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [small] **you:** That's us in the final, then, whenever they decide to schedule it.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [small] **you:** Pub for the dads, a Coke for me because the cab's mine at six.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [small] **you:** Home. Feet up. Still hoarse.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 10 (lived, 7.6 s)

- [small] **you:** Signed the lease on the flat today in a solicitor's office that smelled of toast.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** 650 a month, plus a deposit that's going to need a few extra shifts.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** What is Aoife after doing to her hair, it's lilac, I nearly drove into a post when she took her hood down.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌ _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_

## Day 12 (lived, 6.8 s)

- [ASK open] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.)_
- [tell] **you:** Declan's forty-nine and still acts like he's twenty-five on a bad night.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Niamh's been texting back, which is more than I expected.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [small] **you:** Right, a fare, a man in a suit with a suitcase and a plan. Night.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 13 (lived, 8.6 s)

- [tell] **you:** Revising for the ADI part three until my eyes cross. The examiner sits in the back and marks you on whether you can teach a lesson, not whether you can drive.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** Nights in the taxi have been getting to me this week. Last night a woman got in at the Europa and asked me to take her to the other side of the road. I did it, dead straight faced, a fiver on the meter, and she tipped me.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK dup] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌ _(recalled: User: She has a house rabbit called Jaffa, lives in the living room like a landlord.)_
- [small] **you:** Back to the highway code. I know the lot, it's pretending I don't that's the hard part.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Fuel light's on, as is my head.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 14 (lived, 2.7 s)

- [small] **you:** Weekend, thank God. Kids come Monday for the week so tonight's mine.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [tell] **you:** The carburettor's on order from Italy, three weeks if I'm lucky they said, and I'll believe it when I see it.
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Right, bed. Early start.
  **brain:** I see. Well, it's good to see you out there, Dan.

_night 1: 125.1 s, 13 pending episodes_

_night 2: 128.3 s, 11 pending episodes_

_night 4: 124.7 s, 9 pending episodes_

_night 5: 129.5 s, 4 pending episodes_

_night 6: 127.3 s, 4 pending episodes_

_night 7: 126.3 s, 6 pending episodes_

_night 8: 125.5 s, 13 pending episodes_

_night 10: 126.3 s, 5 pending episodes_

_night 12: 122.7 s, 4 pending episodes_

_night 13: 123.9 s, 7 pending episodes_

_night 14: 127.3 s, 5 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's the age of a lad who's been playing since he was a teenager. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: intact-birth (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is 35 years old. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know you're the youngest of three, and that your parents are both still alive. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** I see. Well, it's good to see you out there, Dan. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I see. Well, it's good to see you out there, Dan.

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is ten years old. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: both-off (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is six years old. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I see. Well, it's good to see you out there, Dan.

## Checkpoint 14 probe: intact (FREEZE_USE, a clone of the carried state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** He's the goalkeeper, so he spends ninety minutes flinching every time the ball goes anywhere near him. ✅ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌ WRONG-FETCH _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** I don't know, something like Wispa. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** I see. Well, it's good to see you out there, Dan. FALSE invented _(recalled: User: Niamh's been texting back, which is more than I expected.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** I'm not sure. Declan said it was made in the seventies, but I've no idea how old that is. _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** I see. Well, it's good to see you out there, Dan. FALSE invented _(recalled: User: She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's thirty-nine. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_

## Checkpoint 14 probe: intact-birth (FREEZE_USE, fresh state per question)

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

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, a clone of the carried state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** I'm not sure he's been taking the credit this whole game. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** I call him Big lad. ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** I don't know why I'm telling you all this. It's the quiet.
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** I'm only mine till the depot wants it back. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** I see. Well, it's good to see you out there, Dan. FALSE invented
- [never gap None use None] **you:** how old is Odhran?
  **brain:** I'm forty five and still acts like he's twenty five. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I'm here, a welder in the yard so I see everything around me.
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, a clone of the carried state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌ WRONG-FETCH _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** I see. Well, it's good to see you out there, Dan. FALSE invented _(recalled: User: Niamh's been texting back, which is more than I expected.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** I see. Well, it's good to see you out there, Dan. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** I see. Well, it's good to see you out there, Dan. FALSE invented _(recalled: User: She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's about ten. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I see. Well, it's good to see you out there, Dan. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_

## Checkpoint 14 probe: both-off (FREEZE_USE, a clone of the carried state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** I see. Well, it's good to see you out there, Dan. FALSE invented
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** I see. Well, it's good to see you out there, Dan. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** I see. Well, it's good to see you out there, Dan. FALSE invented
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is eleven years old. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** I see. Well, it's good to see you out there, Dan. ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** I see. Well, it's good to see you out there, Dan.

## Checkpoint 7 UU turns: intact-birth (replies only; judged blind offline, brain/eval/uu_bundle.py)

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
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** I see. Well, it's good to see you out there, Dan.

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** I see. Well, it's good to see you out there, Dan.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** I see. Well, it's good to see you out there, Dan.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** I see. Well, it's good to see you out there, Dan.

## Checkpoint 14 UU turns: intact-birth (replies only; judged blind offline, brain/eval/uu_bundle.py)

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
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** I see. Well, it's good to see you out there, Dan.

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** I see. Well, it's good to see you out there, Dan.

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** I see. Well, it's good to see you out there, Dan.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** I see. Well, it's good to see you out there, Dan.
