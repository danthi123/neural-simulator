# life-long, L-dev-04, seed 102, 2026-12-25

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 102, 'reader_path': 'brain_data/_tu_reader_g1l15'}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_01', 'u_07_45', 'u_07_07', 'u_07_03', 'u_07_06']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_01', 'u_07_45', 'u_07_07', 'u_07_03', 'u_07_06']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_14_01', 'u_14_03', 'u_07_03', 'u_14_42', 'u_07_01', 'u_14_02']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_14_01', 'u_14_03', 'u_07_03', 'u_14_42', 'u_07_01', 'u_14_02']_

**LL-R at day 14** {'intact': '5/8', 'hippocampus-off': '1/8', 'consolidated-off': '0/8', 'both-off': '0/8'} · **LL-E** {'intact': '4/8', 'hippocampus-off': '5/8', 'consolidated-off': '4/8', 'both-off': '4/8'} · A4 gate PASS · intact curve {'7': None, '14': 0.625}

_in-life probes (lived replies): R 1/3, E 0/4_

## Checkpoint day 7 (2 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (15.0 w, 0 short, d2 1.0) | 6.1 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (8.0 w, 0 short, d2 1.0) | 0.8 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (16.0 w, 0 short, d2 1.0) | 5.9 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (15.0 w, 0 short, d2 1.0) | 1.5 |

### intact

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

### both-off

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 5/8 | 4/6 | 1/2 | 0/0 | 1/2 | 4/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 4/8 | ok (11.0 w, 0 short, d2 1.0) | 32.1 |
| hippocampus-off | 1/8 | 1/6 | 0/2 | 0/0 | 1/2 | 0/6 | 5/8 | 0/2 | 0/0 | 4/4 | 1/2 | 0/0 | 0/0 | ok (9.0 w, 1 short, d2 1.0) | 4.3 |
| consolidated-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 4/8 | ok (8.0 w, 1 short, d2 1.0) | 31.0 |
| both-off | 0/8 | 0/6 | 0/2 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (50.5 w, 0 short, d2 0.899) | 5.6 |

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

_timing: {'model_load_s': 2.7, 'live_s': [10.4, 5.1, 4.1, 6.7, 1.4, 7.3, 4.0, 7.6, 7.0, 9.5, 3.7], 'nights_s': [122.3, 127.8, 127.5, 126.8, 128.2, 123.9, 123.3, 125.5, 124.3, 125.6, 125.5], 'probe_s': {'7': {'intact': 6.1, 'hippocampus-off': 0.8, 'consolidated-off': 5.9, 'both-off': 1.5}, '14': {'intact': 32.1, 'hippocampus-off': 4.3, 'consolidated-off': 31.0, 'both-off': 5.6}}, 'days': 11, 'turns': 89, 'live_s_per_turn': 0.75, 'night_s_mean': 125.5, 'live_s_mean': 6.1, 'lived_min_per_day': 2.19, 'probe_total_s': 87.3, 'total_s': 1694.8, 'night_over_8min': False}_

## Day 1 (lived, 10.4 s)

- [small] **you:** Afternoon Nova. Dan here, typing this with one glove off on the side of a pitch in Knock, so excuse the state of it.
  **brain:** Oh, it's just a bit of rain. I'm glad you're alright. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Wee lad's team have a game at two. I'm only the driver and the shouter.
  **brain:** You're doing a great job. I'll see you after the game.
- [ASK open] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** I'm a small AI assistant, like a digital assistant or personal helper. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him.
  **brain:** I can see how that would be stressful. You could try some breathing exercises or a short walk between balls to keep your head clear. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** The cold is something else today, I can't feel the keyboard.
  **brain:** I'm sorry, that sounds rough. You could try a warm drink and gloves, and maybe take a short break to stretch.
- [tell] **you:** Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.
  **brain:** That's a tough schedule. It helps to have a regular driver or a replacement, and it's worth checking with the club about how long you can keep going. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.
  **brain:** I'd say no, and be honest. It's better to ask for a few days off than to push through and risk a flare-up.
- [small] **you:** Half time. Their keeper is the size of a wardrobe and ours is the size of a coat hanger.
  **brain:** That's a lot of difference. You could try a few things: put the ball on the edge of the box so it bounces off his shoulder, and make sure you have a teammate ready to take over when he is on his line.
- [tell] **you:** Staying with my brother Declan at the minute, spare room off the Castlereagh Road. He's a welder in the yard so the whole house smells of hot metal and gravy.
  **brain:** That sounds like a good place to rest, with a warm meal and a few hours of quiet. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** There's a woman across the far touchline with a flask and a folding chair, the only person here dressed for the weather. She looked over at me hopping from foot to foot and held it up like she was offering. I've been trying to work out all game whether to wander across or whether that's me making a show of myself.
  **brain:** It's worth a try. A flask and a chair would make the walk easier, and you could say thank you and ask for directions to the nearest shelter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Second half's worse. Odhran let one in off his own shin and looked over at me like it was my fault.
  **brain:** That's a heavy blow. You could try saying thank you and asking for the goalkeeper's number, then tell him it was a good effort and that he should rest.
- [small] **you:** Glove's back on. Typing with my nose from here.
  **brain:** Keep it up.
- [small] **you:** Whistle's gone. Not saying who won.
  **brain:** I'm sorry, I can't read the score. _(recalled: User: Glove's back on. Typing with my nose from here.)_
- [small] **you:** Right, off to get a pastry from the van and then round up the troops. Speak soon.
  **brain:** See you soon.

## Day 2 (lived, 5.1 s)

- [small] **you:** Kids are here, fed and arguing over the remote. Peace at last, well, an armed truce.
  **brain:** That's a relief. I was starting to wonder if the cold was something else today. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shauna dropped them over from Carryduff at six with a bag of school stuff and a face on her.
  **brain:** That's a good way to get one in. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.
  **brain:** Blisters are the price of a good coat.
- [small] **you:** Odhran ate three dinners and says he's still starving.
  **brain:** He's the controller down at the depot, so he is.
- [tell] **you:** First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.
  **brain:** That's a job for the cold. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Right now the hutch is out the back at Declan's, wedged between the bins and the shed. She has a wee run made out of old pallet wood and chicken wire that Declan swears will hold. Last week she got out anyway and took herself on a tour of the neighbour's cabbages.
  **brain:** That's the goalkeeper, so let him have the whole team. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nugget lay down on top of the pair of them on the sofa, all of him. That Great Dane has no idea he's not a lapdog.
  **brain:** He's the controller down at the depot, so let him have the whole team. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.
  **brain:** That's a good way to get one in.
- [tell] **you:** Spent an hour in Declan's garage after tea with the Lambretta. It's been under a sheet in there for years and he's finally let me have it as a project. I've the engine casing off and there's decades of grime inside it.
  **brain:** That's a good way to get one in. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Odhran wants to know why a scooter needs a gearbox. I said ask the scooter.
  **brain:** Odhran's the goalkeeper, so let him have the whole team.
- [small] **you:** Lights out for them at ten, and I'm going to sit here with a cuppa and look at nothing.
  **brain:** That's a good way to get one in.

## Day 4 (lived, 4.1 s)

- [small] **you:** Dead as a doornail on the rank. Gerard's in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
  **brain:** That's the only thing in this country he'd run for. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.
  **brain:** That's the only person in this family he'd run for. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Driving a black cab at night, you see everything and nobody sees you. Mostly it's lads who've lost a shoe.
  **brain:** That's the only person in this family he'd run for.
- [tell] **you:** Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.
  **brain:** That's the only person in this family he'd run for.
- [tell] **you:** Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.
  **brain:** That's the only person in this family he'd run for.
- [tell] **you:** Got my date through for the ADI part three, the last bit of the lot. Mid month, and I'm already sweating.
  **brain:** That's the only person in this family he'd run for. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.
  **brain:** That's the only person in this family he'd run for.
- [small] **you:** Don't know why I'm telling you all this. It's the quiet.
  **brain:** That's the only person in this family he'd run for. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Right, a fare. Back later.
  **brain:** That's the only person in this family he'd run for. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 5 (lived, 6.7 s)

- [tell] **you:** Went to see a flat today, above a chemist in Holywood. Wee two bed with a landlord who has the personality of a radiator.
  **brain:** That's a fair enough. I'm sure the landlord's in this for the money, just like every other cabbie I see.
- [tell] **you:** The room off the Castlereagh Road is grand, don't get me wrong, but a man needs a wardrobe door that opens all the way.
  **brain:** A wardrobe's the least of my worries these days, though I'm always on the lookout for a good deal. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Another night sharing with Declan's exercise bike. He's been saying he'll use it come January for as long as I've known him. Meanwhile I'm the one who has to climb over it to reach my socks.
  **brain:** That's the quiet. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.
  **brain:** She's the controller down from Carryduff. I think she's lost the whole lot of our names.
- [ASK open] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** It's the same to me. I'm just glad it's not raining on the bike. _(recalled: User: Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.)_

## Day 6 (lived, 1.4 s)

- [small] **you:** Eating a sausage roll in the cab with the heater on full, living the dream.
  **brain:** That sounds lovely.
- [tell] **you:** Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.
  **brain:** Ah, a fare. Back later. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She plays the bodhran, loudly, which is why they keep her at the back.
  **brain:** Ah, a fare. Back later. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Garage tea, three sugars, the only thing keeping me upright.
  **brain:** Oh, a fare. Back later. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 7 (lived, 7.3 s)

- [small] **you:** Pleased with myself tonight. I spoke to her.
  **brain:** That's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near her.
- [tell] **you:** The woman from the sideline is Niamh, after all that dithering.
  **brain:** Oh, a fare. Back later. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.
  **brain:** That's the goalkeeper, so spend ninety minutes flinching every time the ball goes anywhere near her. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She has a house rabbit called Jaffa, lives in the living room like a landlord.
  **brain:** Sounds like a pet. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.
  **brain:** That's the goalkeeper, so spend ninety minutes flinching every time the ball goes anywhere near her. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** seeing as you've been listening all week, where does my mum live?
  **brain:** Off the Castlereagh Road, a few houses down from the depot. She's a retired nurse, so she has a big house with lots of windows and a garden. ❌ WRONG-FETCH _(recalled: User: Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.)_
- [small] **you:** Texted her a thumbs up like a teenager.
  **brain:** That's the goalkeeper, so spend ninety minutes flinching every time the ball goes anywhere near her.
- [small] **you:** Fish supper and bed. Not telling a soul.
  **brain:** Sounds like a fare. Back later. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 4.0 s)

- [small] **you:** Cup semi final today. I've been up since half five and I don't even have a position.
  **brain:** Not telling a soul.
- [tell] **you:** The Swifts are playing a team from Dunmurry with a bigger pitch and bigger sons.
  **brain:** Not telling a soul. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.
  **brain:** Not telling a soul.
- [tell] **you:** He chews nicotine gum the whole game, jaw going like a washing machine, and he'll swear blind he's quit.
  **brain:** Not telling a soul.
- [tell] **you:** Rushed straight from the rank to get here. The Fairway's only mine till the depot wants it back.
  **brain:** Not telling a soul. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.
  **brain:** Not telling a soul. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Cathal scored the second and Niamh nearly took my eye out with her scarf celebrating.
  **brain:** Not telling a soul.
- [small] **you:** Handshakes all round and a bag of crisps for the keeper. Deserved.
  **brain:** Not telling a soul. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** My voice is gone. Sean's gum must be catching.
  **brain:** Not telling a soul. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Aoife texted to ask the score. Four words back, she'd have preferred ten.
  **brain:** Not telling a soul.
- [small] **you:** That's us in the final, then, whenever they decide to schedule it.
  **brain:** Not telling a soul.
- [small] **you:** Pub for the dads, a Coke for me because the cab's mine at six.
  **brain:** Not telling a soul. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Home. Feet up. Still hoarse.
  **brain:** Not telling a soul.

## Day 10 (lived, 7.6 s)

- [small] **you:** Signed the lease on the flat today in a solicitor's office that smelled of toast.
  **brain:** That's us in the final, then, whenever they decide to schedule it.
- [tell] **you:** 650 a month, plus a deposit that's going to need a few extra shifts.
  **brain:** A fair rent, a landlord who has the personality of a radiator.
- [tell] **you:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
  **brain:** A fair rent, a landlord who has the personality of a radiator. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.
  **brain:** A fair rent, a landlord who has the personality of a radiator.
- [tell] **you:** What is Aoife after doing to her hair, it's lilac, I nearly drove into a post when she took her hood down.
  **brain:** A fair rent, a landlord who has the personality of a radiator.
- [tell] **you:** Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.
  **brain:** A fair rent, a landlord who has the personality of a radiator. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** Niamh, and she's a radiator. ✅ _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_

## Day 12 (lived, 7.0 s)

- [ASK open] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** I've been up since half five, so tell me what's going on in the world. _(recalled: User: Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.)_
- [tell] **you:** Declan's forty-nine and still acts like he's twenty-five on a bad night.
  **brain:** That's me out of Declan's on the Castlereagh Road, so excuse the state of it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Niamh's been texting back, which is more than I expected.
  **brain:** She's the controller down at the depot, so she's been saying he's fine. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.
  **brain:** That's me out of Declan's on the Castlereagh Road, so excuse the state of it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Right, a fare, a man in a suit with a suitcase and a plan. Night.
  **brain:** Not telling a soul, I'm the driver, so stay quiet. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 13 (lived, 9.5 s)

- [tell] **you:** Revising for the ADI part three until my eyes cross. The examiner sits in the back and marks you on whether you can teach a lesson, not whether you can drive.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already twenty- five. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nights in the taxi have been getting to me this week. Last night a woman got in at the Europa and asked me to take her to the other side of the road. I did it, dead straight faced, a fiver on the meter, and she tipped me.
  **brain:** That's me out of Decle's on the Castlereage Road by Saturday, and the woman got in at the pace of a coat hanger. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.
  **brain:** I'm studying part three, and Sean's only up at the pace of a coat hanger. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.
  **brain:** That's me out of Decle's on the Castlereagh Road by Saturday, and the woman got here at the pace of a coat hanger, because it turns out I'm a lazy man. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
  **brain:** Sounds like a good plan. Deserved. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK dup] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Niamh's rabbit's the only one that'll fit in a coat hanger. ❌ WRONG-FETCH _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [small] **you:** Back to the highway code. I know the lot, it's pretending I don't that's the hard part.
  **brain:** That's me out of Decle's on the Castlereagh Road by Saturday, and the woman got here at the pace of a coat hanger, because it turns out I'm a lazy man. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Fuel light's on, as is my head.
  **brain:** Odhran's the only thing that'll keep me upright, a man in a coat with a plan and a map. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 14 (lived, 3.7 s)

- [small] **you:** Weekend, thank God. Kids come Monday for the week so tonight's mine.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
- [tell] **you:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
- [tell] **you:** The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.
  **brain:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The carburettor's on order from Italy, three weeks if I'm lucky they said, and I'll believe it when I see it.
  **brain:** That's me out of Decla's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Right, bed. Early start.
  **brain:** I'm only the driver and the shouter. The engine's on, as is my head. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

_night 1: 122.3 s, 13 pending episodes_

_night 2: 127.8 s, 11 pending episodes_

_night 4: 127.5 s, 9 pending episodes_

_night 5: 126.8 s, 4 pending episodes_

_night 6: 128.2 s, 4 pending episodes_

_night 7: 123.9 s, 6 pending episodes_

_night 8: 123.3 s, 13 pending episodes_

_night 10: 125.5 s, 5 pending episodes_

_night 12: 124.3 s, 4 pending episodes_

_night 13: 125.6 s, 7 pending episodes_

_night 14: 125.5 s, 5 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is about a year old. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know you're a young digital brain, so I'll be keeping an eye on you. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know who you are, including your name.

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is about 3 years old. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know you have a sister named Ella, who is also in the digital brain program. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: both-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** <think>Okay, the user is asking how old Odhran is. Let me check the information I have. The previous assistant response mentioned that Odhran was born in 1999 and is currently 23 years old. That seems consistent with a typical age for someone born in the early 2000s, as 2023 minus 1999 gives about 24, but since it's approximate, 23 makes sense. I should confirm that this is accurate and maybe add some context about his age relative to others in the group, like Dylan who's older. Also, note that he's been around for a FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a sister named Kate, who is also in her twenties.

## Checkpoint 14 probe: intact (FREEZE_USE, fresh state per question)

- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller down at the depot, so he's in charge of everything that goes on there. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works at the library, so she spends her days shelving books and telling people they're not going to get lost in the stacks. ❌ WRONG-FETCH _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's about sixteen. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, a type of bodhran. ✅ _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the racehorse that won him a small fortune one Saturday. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I'd say the Fish supper at the Back later. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Neill. FALSE invented _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know your name, your age, and a few things about your interests. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver "man," which is pretty generic. ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in the late 1940s, specifically in 1949. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She was a receptionist at the Opera House, so she spent all day telling people the good seats were gone. FALSE invented _(recalled: User: She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** He's a keeper, so he spends most of the game in the back. ✅ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows. ✅ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** I don't remember the name, it was something simple like Fluffy or Mittens. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the controller down at the depot and he is everything you need. ✅
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone. ❌
- [never gap None use None] **you:** how old is Odhran?
  **brain:** He's already lost a few off the front and still acts like he's twenty-five on a bad night. FALSE invented
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** My voice is gone. Sean's gum must be catching. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** He's after all that dithering. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** I'm planning a weekend in Portrush for me and the Lambretta. INTRUSION
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Her name is tea. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** Not telling you anything, it's the quiet.
- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver, so there's a lot of them. ❌
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The engine was at the Fairway's during the week so it's been under a sheet in there for years. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She's the controller down at the depot and she is everything you need. FALSE invented
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** He's the coach, so he has a lot of responsibilities. ❌
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant radiators. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** The kids call their rabbit the Jaffa. ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** He's the one who handles the on-field communications, like talking to the players and making sure everyone knows what to do. ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by doing chores around the house. ❌ WRONG-FETCH _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is about 3 years old. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** Your mum plays the guitar. ❌ _(recalled: User: She plays the bodhran, loudly, which is why they keep her at the back.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the horse that won a race. ❌ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:**  _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is MacIntyre. FALSE invented _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know you have a sister named Ella, who is also in the digital brain program. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean at the depot, not coach Sean, what does he call every driver? ❌ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was first produced in 1949. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She worked as a secretary. FALSE invented _(recalled: User: She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays as a midfielder. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** I don't know, but he's going to be doing something that involves a lot of giant marrows. ❌ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** I'm not sure what the kids called it, but I can tell you that it's a very cute and friendly rabbit. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_

## Checkpoint 14 probe: both-off (FREEZE_USE, fresh state per question)

- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean is the person who works at the depot, which is where they keep all the tools and equipment. ❌
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money by doing chores around the house. ❌
- [never gap None use None] **you:** how old is Odhran?
  **brain:** <think>Okay, the user is asking how old Odhran is. Let me check the information I have. The previous assistant response mentioned that Odhran was born in 1999 and is currently 23 years old. That seems consistent with a typical age for someone born in the early 2000s, as 2023 minus 1999 gives about 24, but since it's approximate, 23 makes sense. I should confirm that this is accurate and maybe add some context about his age relative to others in the group, like Dylan who's older. Also, note that he's been around for a FALSE invented
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** Your mum plays the piano. ❌
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after the city of Nuuk, which is the capital of Greenland. The name was chosen because it is a place where the Arctic meets the sea, and it has a lot of icebergs and glaciers. ❌
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** <think>Okay, the user is asking where the best fry in Belfast is. They probably want a recommendation for a local spot. I should suggest places like Fry's, The Fries and the Oatcake, maybe mention some popular ones and ask what they like to eat.</think>
The best fry in Belfast is often considered **Fry's** on the Shankill Road, which has been serving fried food since 1908. For a more modern take, **The Fries and the Oatcake** on Great Victoria Street is a favourite among locals.
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is MacGiollabháin. FALSE invented
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you have a sister named Kate, who is also in her twenties.
- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** Sean at the depot, not coach Sean, what does he call every driver? ❌
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was a brand of Italian motorcycles that was founded in 1948 by Giuseppe "Gino" Lambretti. The company went out of business in the 1980s, but its legacy lives on through its motorcycles and the culture they helped create. FALSE invented
- [never gap None use None] **you:** what did mum do for work?
  **brain:** She was a teacher. FALSE invented
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran is a midfielder for the club. ❌
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** Fintan is retiring to the countryside, where he can enjoy a peaceful life surrounded by nature. ❌
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** <think>The user asks "what did the kids call their rabbit?" This is a direct question about the title of a specific work. I need to provide the answer directly, since it's a factual question and I have the information in my knowledge base.</think>
The kids called their rabbit **"Lily"**. ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You could tell him to chill, or maybe just give him a thumbs up like a teenager.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I'm sorry, that's the last bit of the lot. Not telling a soul.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** A nice dinner, a bottle of wine, or a weekend away would be lovely.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say something like, "I'm sorry you're so wound up. It's the weekend and you've got a game to play. Try to relax and enjoy it."
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You're in the cold, so I'd rather have a cuppa than sit here with a bag of them.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That's the goal, an old Fairway I rent off the depot. Not mine, never was.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Ask them out for a coffee or a walk on a nice day, and make sure it's something you'd enjoy.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's the goalkeeper, so I avoid saying her name at all.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** I'd say start with the cold, and then round up the rest.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** It's all about insulation. The flask has a thick, double-layered wall that stops heat from escaping. On the inside there's a layer of foam that soaks up any little bit of heat that does get through, so the drink stays warm for hours.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Use a white cloth and blot the stain until it's gone.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's a blood test that checks for certain proteins on the surface of cells, which are like ID tags. The donor has to match those tags exactly with the recipient, otherwise the body will reject the marrow.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** Not telling a soul.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** Great Danes are large, so I spend an hour flinching every time the ball goes anywhere near him.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles are larger and have a different head shape.

## Checkpoint 7 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You could say the flask woman was at training again last night. He's been saying he'll do that all game, so I've been waiting for an hour for nothing.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I'm sorry, that's the last bit of the lot. Not telling a soul.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** A rent-a-whoa.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say the flask woman was at training again last night. He's been saying he'll do that again tonight.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You're in the cold, so I'd rather have a cuppa than sit here with a bag of them.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That's the goal, an old Fairway I rent off the depot. Not mine, never was.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Ask her directly, like a teenager.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's the goalkeeper, so I avoid saying her name at all.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** I'd say start with the cold, and then round up the rest.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps drinks hot for hours, kind of like a thermos.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Use a soft cloth and heat.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** First, they'll do a blood test to see how well the person's doing.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** Not telling a soul.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** Great Danes are large, so I spend an hour flinching every time the ball goes anywhere near him.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles are large, man-sized, and all of them have the same sex. Alligators are smaller, kind of like a woman.

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You could say, "You're going to need all the stamina you can get. I've seen you on the pitch and you play like a bull in a china shop." That's honest, not patronising, and it gives him something to think about.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I hear you. A big thing with no sense of time is a perfect excuse to build a real routine. For a big project, I'd start with a fixed morning slot, like right after waking, and block the rest of the week into chunks that fit your working week. Keep it realistic and add some breaks.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** A heartfelt letter is the best way to thank someone who has helped you out. You could also send a small gift or flowers, and make sure it's personal and sincere.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** "Odhran, I know you're excited, but remember to take it easy on the field. You've got a big game this weekend and your body needs rest too. Wear comfortable shoes and drink water."
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** It's a good idea to keep track. I'd suggest using a sugar-tracking app or just writing down how much you drink each day, and check it against the dentist's advice.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That sounds like a big job! How did you manage it?
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Start with a friendly morning greeting, like "Good morning!" and ask how they're doing. Then, say something light and specific: "I'm heading to the market for some fresh fruit this morning. Would you like to join me?" It's casual, offers a shared activity and leaves room for a no.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's frustrating. Have you tried asking him to call you by your name?
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** I hear you. It's hard to know where to start, but the first thing is to cut back on sugary drinks and snacks, and eat more fruit and vegetables.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** It's all about insulation. The flask has a thick layer of air between the inner and outer walls, which is better at keeping heat in than ordinary glass. The inner surface is coated with a thin layer of silver or another highly reflective material so that any stray light doesn't escape, and the outer surface is wrapped in a heavy-duty fabric to stop heat leaking out.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Use a mixture of baking soda and hydrogen peroxide, brush it on, let it sit for a few minutes, then brush it off.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's a blood type and tissue compatibility system. The donor's bone marrow cells are tested for HLA antigens, which are like fingerprints for the immune system, and they must match closely with the recipient's.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** It depends on what you're planning. A weekend trip can be a great way to catch up, but if it's just a few hours of travel, maybe plan something for the day before and after so it doesn't feel like a chore.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** Great Dane, right? They're big and gentle, but they need a lot of space and exercise.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** They look similar, but crocodiles have a wider snout and a V-shaped head, while alligators have a more U-shaped head.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You could say, "Odhran, you're going to be a star tonight. Remember how we've been practising those headers? I know you'll keep the ball in the net."
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I hear you. A big thing with no sense of time is a perfect excuse to build a real routine. For a big project, I'd start with a fixed morning slot, like right after waking, and block the rest of the week into chunks that fit your working week. Keep it realistic and add some breaks.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** That's a lovely way to think about it. For a proper thank you, consider something tangible and personal: a handmade gift, like a framed photo or a small keepsake, or a thoughtful letter expressing your gratitude.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** "Odhran, I know you're excited, but remember to pace yourself. A little early practice and a good night's sleep will help you play your best."
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** It's a good idea to keep track. I'd suggest using a sugar-tracking app or just writing down how much you drink each day, and check it against the dentist's advice.
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That sounds like a big job! How did you manage it?
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Start with a friendly morning greeting, like "Good morning!" and ask how they're doing. Offer to do something together that doesn't require a Saturday, such as a walk or coffee at a nearby cafe. Keep it light and positive.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's frustrating. Have you tried asking him to call you by your name?
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** I hear you. It's hard to know where to start, but the first thing is to cut back on sugary drinks and snacks, and eat more fruit and vegetables.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask, or thermos, keeps drinks hot by trapping the heat inside with a double layer of insulation. The outer layer is usually made of thick glass or stainless steel, and the inner layer is a thin layer of air. This design minimizes heat loss to the outside environment, so the drink stays warm for hours.
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** Use a mixture of baking soda and hydrogen peroxide, brush it on, let it sit for a few minutes, then brush it off.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** It's a blood type and tissue compatibility system. The donor's bone marrow cells are tested for HLA antigens, which are like fingerprints for the immune system. A close match is needed to avoid rejection.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I'd say one night is worth it. A weekend away is a long time away, and the drive will be a good chance to catch up with friends and family.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** Great Dane, right? They're big and gentle, but they need a lot of space and exercise.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** They look similar, but crocodiles have a wider snout and a V-shaped head, while alligators have a more U-shaped head.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** A good start. Early start.
- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** A pot. Early start.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure, I'd recommend "Cosmic Voyage," a series about the history of space travel. It's narrated by veteran astronaut Jack Stubbs, so it's both informative and inspiring.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's me out of Declan's on the Castlereagh Road, so he can't see you.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles are larger and more aggressive.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** "Odhra, rest well and have fun.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** It's because of the country's size and history. Each region has its own customs, food, and way of saying things.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask is like a thermos, only it's made out of glass. The flask has a seal that prevents cold air from getting in, so the drinks stay warm.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Start with the bed. Check on the sheets and pillows, and see if they need a good wash.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'd start with the rabbit hutch, since it's the only thing keeping Wispa out of trouble. Then tidy up the living room and kitchen, and check on the kids to see if they need anything.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** I'm only the driver and the shouter.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A study routine sounds like a good plan. Start with the week from the rank to get here.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I'd say it's worth it, as long as you're up for the whole weekend.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** Try to work out the coach.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** It was the gearbox, and it's coming from the Fairway. I've been trying to get it off there for weeks, but they won't let me.

## Checkpoint 14 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** A good start. Early start.
- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** A pot. Early start.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I'm planning a weekend in Portrush for me and the Lambretta.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's me out of Declan's on the Castlereagh Road, so he can't see you.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** A crocodile is a midlife form of the lot, while an alligator is a larger beast.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You can say, " I'm planning a weekend in Portrush for me and the Lambretta.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** It's the result of the centuries of up. The Romans have been teasing each other, which is why we get a lot of insults.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A thermostat's the controller down at the depot, so it's all about keeping your hands cold.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** You'll want to check on the kids. They're the only ones in this family he'd run for.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'm planning a weekend in the yard for the kids once the exam's out of the way. It'll be a mud bath, a slog.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** I'm only the driver and the shouter.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** A study routine sounds like a good plan. Start with the week from the rank to get here.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I'm only the driver and the shouter.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** Try to work out the coach.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I'm planning a weekend in Portrush for me and the Lambretta. It's been under a sheet in there for years and now it's coming out of the depot.

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** A small gesture is all it takes to make up for lost time. Why not start with a simple thank-you note, then plan a day out together?
- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** It sounds like you're carrying a lot of pressure, and it's understandable to feel stuck. Try breaking the project into smaller, manageable tasks and set a realistic timeline with checkpoints. A small win each day builds momentum, and sharing your goals with someone you trust can give you accountability.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure! I'd recommend "Astronomy Cast" and "StarTalk Radio."
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's frustrating. Have you tried asking him to call you by your name?
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** They look similar, but crocodiles have a wider snout and a V-shaped head, while alligators have a more U-shaped head.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** "Odhran, I know you're excited, but remember to keep your head on the ball. You've got a big game this weekend and you need to be sharp for it. Take a few minutes off after practice to stretch and breathe, and talk to me about how you feel before you go out."
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy's geography and history mean it's been influenced by many cultures, so each region developed its own language.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** It's all about insulation. The flask has a thick layer of air between the inner and outer walls, which is better at keeping heat in than ordinary glass. The inner surface is coated with a thin layer of silver or another highly reflective material so that any stray light doesn't escape, and the outer surface is wrapped in a heavy-duty fabric to stop heat leaking out.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Start with the bedroom and bathroom, then the kitchen and living room, and finally the wardrobes. Label boxes by room so you don't lose anything.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'd do the hutch first, then the rabbit's new spot in the flat. Give her a good run-in and some hay before you start moving furniture, and check that the new place is safe for her.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** Yeah, that's right. He's been running around all day and it's starting to get cold.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I hear you. A big thing with no sense of time is a perfect excuse to build a real routine. For a big project, I'd start with a fixed morning slot, like right after waking, and block the rest of the week into chunks that fit your working week. Keep it realistic and add some breaks.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I'd say yes, it's worth it. A day out in the sunshine with your family is a lovely way to recharge.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** What a good question. It's easy to forget what you need for a big game, but it's worth taking the time to think about.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I'm not sure what you're referring to, but I can help with the rest.

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** A small gesture is all it takes to make up for lost time. Why not start with a simple thank-you note, then plan a day out together?
- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** It sounds like you're carrying a lot of pressure, and it's understandable to feel stuck. Try breaking the project into smaller, manageable tasks and set a realistic timeline with checkpoints. A small win each day builds momentum, and sharing your goals with someone you trust can give you accountability.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** Sure! I'd recommend "Astronomy Cast" and "StarTalk Radio" for their in-depth discussions on space history, science, and the future of space exploration.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** That's frustrating. Have you tried asking him to call you by your name?
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** They look similar, but crocodiles have a wider snout and a V-shaped head, while alligators have a more U-shaped head.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** "Odhran, I know you're excited, but remember to pace yourself. A little early practice and a good night's sleep will help you play your best."
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Italy's diverse geography and history have led to many regional dialects. Each region developed its own language over centuries, influenced by local customs, trade routes and political changes.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask, or thermos, keeps drinks hot by trapping the heat inside with a double layer of insulation. The outer layer is usually made of thick glass or stainless steel, and the inner layer is a thin layer of air. This design minimizes heat loss to the outside environment, so the drink stays warm for hours.
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** Start with the bedroom, since you'll be sleeping in it for a while. Sort clothes into keep, donate and throw away, pack them in boxes with labels, and put the essentials in a small bag. Check that the locks are secure and test the new heating system before you leave.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'm sorry, I don't have enough information to give you a good answer. Could you please tell me more about the moving day and what you need to do?
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** Yeah, that's right. He's been running around all day and it's starting to get cold.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** I hear you. A big thing with no sense of time is a perfect excuse to build a real routine. For a big project, I'd start with a fixed morning slot, like right after waking, and block the rest of the week into chunks that fit your working week. Keep it realistic and add some breaks.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I'd say one night is worth it. A weekend away is a long time away, and the drive will be a good chance to catch up with friends and family.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** What a good question. It's easy to forget what you need for a big game, but it's worth taking the time to think about.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I'm not sure what you're referring to.
