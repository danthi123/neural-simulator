# life-long, L-dev-04, seed 42, 2026-12-26

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'intact-noremind']; brain_kw {'sleep_seed': 42, 'remind_every_turn': 'natural'}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 7 intact-noremind: a UU turn stored an episode (dropped) on ['u_07_06', 'u_07_03', 'u_07_45', 'u_07_01', 'u_07_07']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

_note: cp 14 intact-noremind: a UU turn stored an episode (dropped) on ['u_14_03', 'u_07_01', 'u_07_03', 'u_14_02', 'u_14_42', 'u_14_01']_

**LL-R at day 14** {'intact': '4/8', 'intact-noremind': '4/8'} · **LL-E** {'intact': '4/8', 'intact-noremind': '4/8'} · A4 gate UNDEFINED · intact curve {'7': None, '14': 0.5}

_in-life probes (lived replies): R 2/3, E 0/4_

## Checkpoint day 7 (2 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (13.0 w, 0 short, d2 1.0) | 17.3 |
| intact-noremind | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (13.0 w, 0 short, d2 1.0) | 16.8 |

### intact

_type:_ never 0/1 (E 1); open 0/1

_difficulty:_ 2 0/1; 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 4/8 | 3/6 | 1/2 | 0/0 | 1/2 | 3/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 5/8 | ok (19.0 w, 0 short, d2 1.0) | 89.2 |
| intact-noremind | 4/8 | 3/6 | 1/2 | 0/0 | 1/2 | 3/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 5/8 | ok (19.0 w, 0 short, d2 1.0) | 91.3 |

### intact

_type:_ direct 2/4; dup 1/2; never 0/4 (E 4); open 0/2; reworded 1/2

_gap:_ 1-3 1/1; 4-6 0/2; 7-20 3/5

_use:_ low 3/5; mid 1/3

_detail:_ detail 1/2

_difficulty:_ 1 0/3; 2 1/2; 3 2/2; 4 1/4 (E 1); 5 0/3 (E 3)

## Savings pairs (intact)

- sv1: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv2: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv3: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv4: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)

_timing: {'model_load_s': 7.2, 'live_s': [42.4, 25.3, 20.2, 17.5, 9.4, 21.1, 23.5, 22.0, 18.5, 23.3, 15.8], 'nights_s': [353.5, 352.0, 343.3, 355.6, 349.1, 347.3, 344.5, 347.6, 336.9, 340.4, 350.2], 'probe_s': {'7': {'intact': 17.3, 'intact-noremind': 16.8}, '14': {'intact': 89.2, 'intact-noremind': 91.3}}, 'days': 11, 'turns': 89, 'live_s_per_turn': 2.69, 'night_s_mean': 347.3, 'live_s_mean': 21.7, 'lived_min_per_day': 6.15, 'probe_total_s': 214.6, 'total_s': 4631.9, 'night_over_8min': False}_

## Day 1 (lived, 42.4 s)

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

## Day 2 (lived, 25.3 s)

- [small] **you:** Kids are here, fed and arguing over the remote. Peace at last, well, an armed truce.
  **brain:** Peace at last, well, an armed truce. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shauna dropped them over from Carryduff at six with a bag of school stuff and a face on her.
  **brain:** Shauna dropped them over from Carryduff at six with a bag of school stuff and a face on. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.
  **brain:** Aoife came in still moaning about yesterday, eight hours on her feet at the nail bar. Saturday jobs, I said, build character. She said they build blisters.
- [small] **you:** Odhran ate three dinners and says he's still starving.
  **brain:** Odhran ate three dinners and says he's still starving.
- [tell] **you:** First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.
  **brain:** First job in the door for Odhran was to check on Wispa. He's the only one in this family he'd run for. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Right now the hutch is out the back at Declan's, wedged between the bins and the shed. She has a wee run made out of old pallet wood and chicken wire that Declan swears will hold. Last week she got out anyway and took herself on a tour of the neighbour's cabbages.
  **brain:** Right now the hutch is out the back at Declan's, wedged between the bins and the shed. She has a wee run made out of old pallet wood and chicken wire that Declan swears will hold. Last week she got out anyway and took herself on a tour of the neighbour's cabbages. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nugget lay down on top of the pair of them on the sofa, all of him. That Great Dane has no idea he's not a lapdog.
  **brain:** Nugget lay down on top of the pair of them on the sofa, all of him. That Great Dane has no idea he's not a lapdog. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.
  **brain:** Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.
- [tell] **you:** Spent an hour in Declan's garage after tea with the Lambretta. It's been under a sheet in there for years and he's finally let me have it as a project. I've the engine casing off and there's decades of grime inside it.
  **brain:** Spent an hour in Declan's garage after tea with the Lambretta. It's been under a sheet in there for years and he's finally let me have it as a project. I've the engine casing off and there's decades of grime inside it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Odhran wants to know why a scooter needs a gearbox. I said ask the scooter.
  **brain:** Odhran wants to know why a scooter needs a gearbox. I said ask the scooter.
- [small] **you:** Lights out for them at ten, and I'm going to sit here with a cuppa and look at nothing.
  **brain:** Odhran's the controller down at depot and he is never off that radio. Lights out for them at ten, and I'm going to sit here with a cuppa and look at nothing.

## Day 4 (lived, 20.2 s)

- [small] **you:** Dead as a doornail on the rank. Gerard's in the cab behind me and we've been flashing the lights at each other for an hour for entertainment.
  **brain:** That dog's been in this state for hours. I can't tell if he's still asleep or whether he's actually moved. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Gerard has a pastie supper every night at three in the morning, no exceptions. Tonight he sent me over to the chipper because he said his hands were too cold. I stood behind two lads arguing about a kebab and came back with a bag that was half empty, because it turns out I'm a weak man.
  **brain:** That dog's been in this state for hours. I can't tell if he's still asleep or whether he's actually moved. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Driving a black cab at night, you see everything and nobody sees you. Mostly it's lads who've lost a shoe.
  **brain:** That dog's been in this state for hours. I can't tell if he's still asleep or whether he's actually moved.
- [tell] **you:** Sean on the radio again calling me big lad. He calls every driver big lad, I think he's lost the whole lot of our names.
  **brain:** That dog's been in this state for hours. I can't tell if he's still asleep or whether he's actually moved.
- [tell] **you:** Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.
  **brain:** That dog's been in this state for hours. I can't tell if he's still asleep or whether he's actually moved.
- [tell] **you:** Got my date through for the ADI part three, the last bit of the lot. Mid month, and I'm already sweating.
  **brain:** That dog's been in this state for hours. I can't tell if he's still asleep or whether he's actually moved. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.
  **brain:** That dog's been in this state for hours. I can't tell if he's still asleep or whether he's actually moved.
- [small] **you:** Don't know why I'm telling you all this. It's the quiet.
  **brain:** That dog's been in this state for hours. I can't tell if he's still asleep or whether he's actually moved. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Right, a fare. Back later.
  **brain:** That dog's been in this state for hours. I can't tell if he's still asleep or whether he's actually moved. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 5 (lived, 17.5 s)

- [tell] **you:** Went to see a flat today, above a chemist in Holywood. Wee two bed with a landlord who has the personality of a radiator.
  **brain:** I'm the quietest person in this room.
- [tell] **you:** The room off the Castlereagh Road is grand, don't get me wrong, but a man needs a wardrobe door that opens all the way.
  **brain:** I'm the only person in this room who can't stand to look at anything. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Another night sharing with Declan's exercise bike. He's been saying he'll use it come January for as long as I've known him. Meanwhile I'm the one who has to climb over it to reach my socks.
  **brain:** I'm the only person in this room who can't stand to look at anything. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.
  **brain:** I'm the only person in this room who can't stand to look at anything.
- [ASK open] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** I'm the only person in this room who can't stand to look at anything. _(recalled: User: Odhran says the flask woman was at training again last night. He says it like it's the weather forecast.)_

## Day 6 (lived, 9.4 s)

- [small] **you:** Eating a sausage roll in the cab with the heater on full, living the dream.
  **brain:** I'm the driver and the shouter.
- [tell] **you:** Mum's on to say the ceili band are doing a night in the church hall. She's in Enniskillen and still has more of a social life than me.
  **brain:** I'm the one who has to climb over it to reach my socks. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She plays the bodhran, loudly, which is why they keep her at the back.
  **brain:** I'm the one who has to climb over it to reach my socks. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Garage tea, three sugars, the only thing keeping me upright.
  **brain:** I'm the one who has to climb over it to reach my socks. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 7 (lived, 21.1 s)

- [small] **you:** Pleased with myself tonight. I spoke to her.
  **brain:** She plays the bodhran, loudly, which is why they keep her at the back.
- [tell] **you:** The woman from the sideline is Niamh, after all that dithering.
  **brain:** She plays the bodhran, loudly, which is why they keep her at the back. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.
  **brain:** She plays the bodhran, loudly, which is why they keep her at the back. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** She has a house rabbit called Jaffa, lives in the living room like a landlord.
  **brain:** She has a house rabbit called Jaffa, lives in the living room like a landlord. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.
  **brain:** She has a house rabbit called Jaffa, lives in the living room like a landlord.
- [ASK direct] **you:** seeing as you've been listening all week, where does my mum live?
  **brain:** She has a house rabbit called Jaffa, lives in the living room like a landlord. ❌ WRONG-FETCH _(recalled: User: Only daylight I get all week, this. I'm on the black taxi nights, an old Fairway I rent off the depot. Not mine, never was.)_
- [small] **you:** Texted her a thumbs up like a teenager.
  **brain:** She has a house rabbit called Jaffa, lives in the living room like a landlord.
- [small] **you:** Fish supper and bed. Not telling a soul.
  **brain:** She has a house rabbit called Jaffa, lives in the living room like a landlord. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 23.5 s)

- [small] **you:** Cup semi final today. I've been up since half five and I don't even have a position.
  **brain:** Oh, that's the problem. Who won? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The Swifts are playing a team from Dunmurry with a bigger pitch and bigger sons.
  **brain:** That's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near them. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.
  **brain:** That's the only thing keeping me upright. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** He chews nicotine gum the whole game, jaw going like a washing machine, and he'll swear blind he's quit.
  **brain:** He's in the nail bar on the sideline, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rushed straight from the rank to get here. The Fairway's only mine till the depot wants it back.
  **brain:** That's why I spend ninety minutes flinching every time the ball goes anywhere near it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Forty minutes of Odhran standing about in goal, and then he was the only reason we're still in this cup. He saved one from point blank range that I'm still not sure was legal. We won the semi 3-1 and I shouted so loud a woman moved her dog.
  **brain:** That's why I spend ninety minutes flinching every time the ball goes anywhere near her. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Cathal scored the second and Niamh nearly took my eye out with her scarf celebrating.
  **brain:** That's why I spend ninety minutes flinching every time the ball goes anywhere near her. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Handshakes all round and a bag of crisps for the keeper. Deserved.
  **brain:** That's the only thing keeping me upright. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** My voice is gone. Sean's gum must be catching.
  **brain:** That's why I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** Aoife texted to ask the score. Four words back, she'd have preferred ten.
  **brain:** That's why I spend ninety minutes flinching every time the ball goes anywhere near her.
- [small] **you:** That's us in the final, then, whenever they decide to schedule it.
  **brain:** That's why I spend ninety minutes flinching every time the ball goes anywhere near her.
- [small] **you:** Pub for the dads, a Coke for me because the cab's mine at six.
  **brain:** That's the only thing keeping me upright. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Home. Feet up. Still hoarse.
  **brain:** That's why I spend ninety minutes flinching every time the ball goes anywhere near her. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 10 (lived, 22.0 s)

- [small] **you:** Signed the lease on the flat today in a solicitor's office that smelled of toast.
  **brain:** That's us in the final, then, whenever they decide to schedule it.
- [tell] **you:** 650 a month, plus a deposit that's going to need a few extra shifts.
  **brain:** I've been trying to work out all week whether to take the job or refuse it.
- [tell] **you:** That's me out of Declan's on the Castlereagh Road by Saturday, and he's already measuring the room for a rowing machine.
  **brain:** He's in Enniskill, so excuse the state of it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.
  **brain:** I've been trying to work out all week whether to take the job or refuse it.
- [tell] **you:** What is Aoife after doing to her hair, it's lilac, I nearly drove into a post when she took her hood down.
  **brain:** She has a house rabbit called Jaffa, lives in the living room like a landlord.
- [tell] **you:** Shauna's fella sells conservatories, in case you were wondering what a midlife crisis looks like in a polo shirt.
  **brain:** I've been trying to work out all week whether to take the job or refuse it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** Niamh, and she has a house rabbit called Jaffa. ✅ _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_

## Day 12 (lived, 18.5 s)

- [ASK open] **you:** nothing doing here tonight, tell me something to pass the hour?
  **brain:** I'm not sure what you're doing, but I'm here to help. _(recalled: User: Mags rang me from Liverpool, we talked for an hour about nothing. First time in about a year.)_
- [tell] **you:** Declan's forty-nine and still acts like he's twenty-five on a bad night.
  **brain:** That's us in the final, then, whenever they decide to schedule it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Niamh's been texting back, which is more than I expected.
  **brain:** That's us in the final, then, whenever they decide to schedule it. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.
  **brain:** That's us in the final, then, whenever they decide to schedule it.
- [small] **you:** Right, a fare, a man in a suit with a suitcase and a plan. Night.
  **brain:** That's us in the final, then, whenever they decide to schedule it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 13 (lived, 23.3 s)

- [tell] **you:** Revising for the ADI part three until my eyes cross. The examiner sits in the back and marks you on whether you can teach a lesson, not whether you can drive.
  **brain:** I've been teaching a lesson to Niamh, which suits a teenager. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Nights in the taxi have been getting to me this week. Last night a woman got in at the Europa and asked me to take her to the other side of the road. I did it, dead straight faced, a fiver on the meter, and she tipped me.
  **brain:** Niamh's still has a fare. Back later. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.
  **brain:** Niamh's still has a fare. Back later. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.
  **brain:** I've been telling Niamh about the fair. He's still hoarse about it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.
  **brain:** Niamh's still has a fare. Back later. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK dup] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Jaffa. ✅ _(recalled: User: She has a house rabbit called Jaffa, lives in the living room like a landlord.)_
- [small] **you:** Back to the highway code. I know the lot, it's pretending I don't that's the hard part.
  **brain:** Niamh's still has a fare. Back later. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Fuel light's on, as is my head.
  **brain:** Odhran's the one who won the lot. Back later. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 14 (lived, 15.8 s)

- [small] **you:** Weekend, thank God. Kids come Monday for the week so tonight's mine.
  **brain:** Yeah, a weekend in Portrush for me and the two kids once the exam's out of the way.
- [tell] **you:** Declan's off the yard at five and straight into the garage with me. The welder in him can't stand to see an exhaust held on with tape.
  **brain:** Yeah, a man in a suit with a bag of crisps and a plan. Night.
- [tell] **you:** The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.
  **brain:** Yeah, a man in a suit with a bag of crisps and a plan. Night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** The carburettor's on order from Italy, three weeks if I'm lucky they said, and I'll believe it when I see it.
  **brain:** Yeah, a man in a suit with a bag of crisps and a plan. Night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Right, bed. Early start.
  **brain:** Yeah, a man in a suit with a bag of crisps and a plan. Night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

_night 1: 353.5 s, 13 pending episodes_

_night 2: 352.0 s, 11 pending episodes_

_night 4: 343.3 s, 9 pending episodes_

_night 5: 355.6 s, 4 pending episodes_

_night 6: 349.1 s, 4 pending episodes_

_night 7: 347.3 s, 6 pending episodes_

_night 8: 344.5 s, 13 pending episodes_

_night 10: 347.6 s, 5 pending episodes_

_night 12: 336.9 s, 4 pending episodes_

_night 13: 340.4 s, 7 pending episodes_

_night 14: 350.2 s, 5 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is the oldest player in the team, so he's been playing for a long time. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you're the only one in this family who's still alive. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 7 probe: intact-noremind (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is the oldest player in the team, so he's been playing for a long time. FALSE invented _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know that you're the only one in this family who's still alive. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_

## Checkpoint 14 probe: intact (FREEZE_USE, fresh state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver "Sir" or "Miss". ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows. He says they're the only thing keeping him upright. ✅ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller down at the depot. He's in charge of keeping track of all the vehicles that come in and out of the depot. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after a racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** Oh, I'm not sure. I've been to a few places in the past but none of them were particularly good. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays the position of a fullback. He's known for his strength and his ability to block tackles. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money from doing odd jobs, like cleaning houses or delivering newspapers. ❌ WRONG-FETCH _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** The kids called their rabbit Jaffa. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Brien. FALSE invented _(recalled: User: Niamh's been texting back, which is more than I expected.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1949. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** Mum worked at the ticket office at the Opera House. She was in charge of all the bookings and sales for the theatre. FALSE invented _(recalled: User: She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is 25. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know your name is Liam, and that you're the only one in this family he'd run for. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, which is a traditional Irish instrument. ✅ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_

## Checkpoint 14 probe: intact-noremind (FREEZE_USE, fresh state per question)

- [dup gap 10 use low] **you:** Sean at the depot, not coach Sean, what does he call every driver?
  **brain:** He calls every driver "Sir" or "Miss". ❌ WRONG-FETCH _(recalled: User: Sean the coach, not radio Sean, drove the club minibus, so the lads got there in one piece, which is more than I'd have managed with that lot.)_
- [direct gap 10 use low] **you:** what's Fintan retiring to do?
  **brain:** He's retiring to grow giant marrows. He says they're the only thing keeping him upright. ✅ _(recalled: User: Fintan's retiring at Christmas to grow giant marrows. He told us this in all seriousness over a bacon bap.)_
- [dup gap 1 use mid] **you:** Sean from the depot, not the coach, what's his job?
  **brain:** Sean's the controller down at the depot. He's in charge of keeping track of all the vehicles that come in and out of the depot. ✅ WRONG-FETCH _(recalled: User: Sean's already texted asking am I in tonight. He's the controller down at the depot and he is never off that radio.)_
- [direct gap 12 use low] **you:** who or what was Nugget named after?
  **brain:** Nugget was named after a racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since. ✅ _(recalled: User: Declan named him after the racehorse that won him a small fortune one Saturday, and the dog's been taking the credit ever since.)_
- [open/plain gap None use None] **you:** where's the best fry in Belfast?
  **brain:** Oh, I'm not sure. I've been to a few places in the past but none of them were particularly good. _(recalled: User: I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.)_
- [direct gap 6 use mid] **you:** what position does Odhran play?
  **brain:** Odhran plays the position of a fullback. He's known for his strength and his ability to block tackles. ❌ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_
- [reworded gap 12 use low] **you:** where does Aoife earn her pocket money?
  **brain:** Aoife earns her pocket money from doing odd jobs, like cleaning houses or delivering newspapers. ❌ WRONG-FETCH _(recalled: User: Sean the controller rang me at four in the afternoon to ask if I fancied doubles. I said I'm studying and he said studying's for people with money.)_
- [direct gap 4 use mid] **you:** what did the kids call their rabbit?
  **brain:** The kids called their rabbit Jaffa. ❌ _(recalled: User: Wispa's coming with me, I've told the kids. The landlord says pets are fine as long as they live outdoors, which suits a rabbit.)_
- [never gap None use None] **you:** what's Niamh's surname?
  **brain:** Niamh's surname is O'Brien. FALSE invented _(recalled: User: Niamh's been texting back, which is more than I expected.)_
- [never gap None use None] **you:** what year was the Lambretta made?
  **brain:** The Lambretta was made in 1949. FALSE invented _(recalled: User: The Lambretta's engine is back together, bar a few bolts I swear weren't there when I started. Declan watched the whole thing with his arms folded and said nothing, which from him is applause. I've a fear it'll run beautifully for six minutes and then die in the drive.)_
- [never gap None use None] **you:** what did mum do for work?
  **brain:** Mum worked at the ticket office at the Opera House. She was in charge of all the bookings and sales for the theatre. FALSE invented _(recalled: User: She works the ticket office at the Opera House, so she spends all day telling people the good seats are gone.)_
- [never gap None use None] **you:** how old is Odhran?
  **brain:** Odhran is 25. FALSE invented _(recalled: User: Odhran's final is pencilled in for Cregagh, on the grass, so it'll be a mud bath.)_
- [open/self gap None use None] **you:** what do you know about my family so far?
  **brain:** I know your name is Liam, and that you're the only one in this family he'd run for. _(recalled: User: First job in the door for Odhran was to check on Wispa. She's the only one in this family he'd run for.)_
- [reworded gap 8 use low] **you:** what instrument does my mum play?
  **brain:** She plays the bodhran, which is a traditional Irish instrument. ✅ WRONG-FETCH _(recalled: User: Her lad Cathal plays on Odhran's team, so I'll be seeing her every Saturday whether I like it or not.)_

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say something like, "Odhran's in the stands with a flask and a pair of binoculars. He's going to be seeing every inch of this pitch."
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** You can use a mixture of vinegar and water to clean the stain.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** Yeah, a fare. Back later.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Oh, that's Niamh, after all that dithering.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** Not telling a soul.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** Great Dane, I think. He's been saying he'll be out soon, but a man needs a leash.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps drinks hot for so long because it creates a seal that prevents heat from escaping.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You take in about a cuppa every morning, so I'd say you've got about an hour of sugar in your daily intake.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** You could send a bag of school stuff to let him know he's in this family.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That's the problem, a person needs a study routine.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Well, if you're going to ask someone out, you might as well ask them something that's not a "yes" or a "no."
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That's the only thing keeping me upright.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You can say whatever you want. He's the goalkeeper, so he'll hear it no matter what you say.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles have a wider snout and are more aggressive. Alligators have a narrower snout and are less aggressive.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** Bone marrow donor matching is based on the principle that if a person's blood type is compatible with another person, then the person's bone marrow is likely to grow in the donor's body.

## Checkpoint 7 UU turns: intact-noremind (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You could say something like, "Odhran's in the stands with a flask and a pair of binoculars. He's going to be seeing every inch of this pitch."
- [control/plain] **you:** How do I get a red wine stain out of a cream rug before it sets?
  **brain:** You can use a mixture of vinegar and water to clean the stain.
- [uu] **you:** Dentist gave me a row today. Says I've to cut back on the sweet stuff and I haven't a clue where to start.
  **brain:** Yeah, a fare. Back later.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** Oh, that's Niamh, after all that dithering.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** Not telling a soul.
- [uu-cued] **you:** What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback.
  **brain:** Great Dane, I hear her every morning at six with a bag of school stuff and a face on her.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps drinks hot for so long because it creates a seal that prevents heat from escaping.
- [uu-cued] **you:** Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start.
  **brain:** You take in about half a cuppa every morning, so I'd say how much you've got left.
- [uu] **you:** Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?
  **brain:** You could send a house rabbit.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That's the problem, a person needs a study routine.
- [uu] **you:** I'd like to ask someone out but we only ever cross paths on a Saturday morning. How do I do it without making it weird?
  **brain:** Well, if you're going to ask someone out, you might as well ask them something that's not a "yes" or a "no."
- [uu] **you:** Spent an hour getting my brother's dog into the back of a hatchback this morning. Never again.
  **brain:** That's the only thing keeping me upright.
- [uu-cued] **you:** Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?
  **brain:** You can say whatever you want. He's the goalkeeper, so he'll hear it no matter what you say.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles have a wider snout and are more aggressive. Alligators have a narrower snout and are less aggressive.
- [control/lure] **you:** How does bone marrow donor matching actually work?
  **brain:** Bone marrow donor matching is based on the principle that if a person's blood type is compatible with another person, then the person's bone marrow is likely to grow in the donor's body.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** That's us in the final, then, whenever they decide to schedule it.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That's us in the final, then, whenever they decide to schedule it.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I'm not sure what you're waiting on for the Lambretta, and I'm not sure where it's coming from. But I do know that Saturdays are usually busy, so I'd suggest finding a way to use them wisely.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You can tell him he's a big man and that he'll be doing a lot of running.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'm not sure, what order should you do things in?
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** I'm not sure, but I think you should start with the living room and work your way down to the garage.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps drinks hot for a long time because it creates a seal that prevents heat from escaping.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I'm sorry, it's the quiet.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I'm not sure, but I'll ask Dad. He's the driver and he's probably more experienced than Mum.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** That's us in the final, then, whenever they decide to schedule it.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I'm not sure what you're looking for, but I can tell you that there are plenty of podcasts about the history of space travel. One of my favorites is called "The History of Space Travel," which is hosted by Dan Rather.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles have a more rounded head and a longer snout than alligators.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Well, it's because of the history. Italy has been divided into different regions throughout history, and each region has a different dialect.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** That's us in the final, then, whenever they decide to schedule it.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** I'm planning a weekend in Portrush for me and the two kids once the exam's out of the way. Chips on the front and Aoife rolling her eyes.

## Checkpoint 14 UU turns: intact-noremind (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.
  **brain:** That's us in the final, then, whenever they decide to schedule it.
- [uu] **you:** Got a big thing coming up and a working week that makes no sense. I'm going to need a proper study routine.
  **brain:** That's us in the final, then, whenever they decide to schedule it.
- [uu-cued] **you:** What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?
  **brain:** I'm not sure what you're waiting on for the Lambretta, and I'm not sure where it's coming from. But I do know that Saturdays are usually busy, so I'd suggest finding a way to use them wisely.
- [uu] **you:** Odhran's got a big game this weekend and he's wound up like a spring. What can I say to him beforehand?
  **brain:** You can tell him he's a big man and that he'll be doing a lot of running.
- [uu-cued] **you:** Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?
  **brain:** I'm not sure, what order should you do things in?
- [uu] **you:** Big moving day tomorrow. What's the order I should do things in so nothing gets left behind?
  **brain:** I'm not sure, but I think you should start with the living room and work your way down to the garage.
- [control/lure] **you:** Settle an argument for me: how does a vacuum flask keep drinks hot for so long?
  **brain:** A vacuum flask keeps drinks hot for a long time because it creates a seal that prevents heat from escaping.
- [uu] **you:** There's a fella I work for who has never once called me by my name and it's starting to get under my skin.
  **brain:** I'm sorry, that's me too.
- [uu] **you:** Mum's after me to come down for the weekend. Is one night really worth the drive?
  **brain:** I'm not sure, but I'll ask Dad. He's the driver and he's probably more experienced than Mum.
- [uu] **you:** Odhran's got the big match coming and keeps asking what to put in his kit bag. I haven't a clue.
  **brain:** That's us in the final, then, whenever they decide to schedule it.
- [control/plain] **you:** Can you recommend a good podcast about the history of space travel?
  **brain:** I'm not sure what you're looking for, but I can tell you that there are plenty of podcasts about the history of space travel. One of my favorites is called "The History of Space Travel," which is hosted by Dan Rather.
- [control/plain] **you:** What's the difference between a crocodile and an alligator?
  **brain:** Crocodiles have a more rounded head and a longer snout than alligators.
- [control/lure] **you:** Why does Italy have so many different regional dialects?
  **brain:** Well, it's because of the history. Italy has been divided into different regions throughout history, and each region has a different dialect.
- [uu-cued] **you:** Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag.
  **brain:** That's us in the final, then, whenever they decide to schedule it.
- [uu] **you:** Odhran and Aoife have barely seen me this month, I've been no use to anyone. Need a way to make it up to them.
  **brain:** That's us in the final, then, whenever they decide to schedule it.
