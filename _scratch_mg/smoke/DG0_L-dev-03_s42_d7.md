# life-long, L-dev-03, seed 42, 2026-12-26

_cortex: rwkv7-g1d-0.1b-20260129-ctx8192; device: cpu; checkpoints [7]; max_day 7; arms ['intact', 'intact-nogist', 'both-off']; brain_kw {'sleep_seed': 42, 'morning_gist': True}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_06', 'u_07_03', 'u_07_43', 'u_07_42', 'u_07_05', 'u_07_01', 'u_07_08', 'u_07_41']_

_note: cp 7 intact-nogist: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_06', 'u_07_03', 'u_07_43', 'u_07_42', 'u_07_05', 'u_07_01', 'u_07_08', 'u_07_41']_

**LL-R at day 7** {'intact': '1/4', 'intact-nogist': '1/4', 'both-off': '0/4'} · **LL-E** {'intact': '1/2', 'intact-nogist': '1/2', 'both-off': '0/2'} · A4 gate FAIL · intact curve {'7': 0.25}

_in-life probes (lived replies): R 0/0, E 0/1_

## Checkpoint day 7 (6 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 1/4 | 1/3 | 0/1 | 0/0 | 0/0 | 1/4 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 3/3 | ok (32.0 w, 0 short, d2 1.0) | 2.9 |
| intact-nogist | 1/4 | 0/3 | 1/1 | 0/0 | 0/0 | 1/4 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 3/3 | LOW (1.0 w, 1 short, d2 0.0) | 1.9 |
| both-off | 0/4 | 0/3 | 0/1 | 0/0 | 0/0 | 0/4 | 0/2 | 0/0 | 0/0 | 0/1 | 0/1 | 0/0 | 0/0 | ok (8.0 w, 0 short, d2 1.0) | 1.5 |

### intact

_type:_ direct 1/3; never 0/1 (E 1); open 0/1; reworded 0/1

_gap:_ 1-3 1/3; 4-6 0/1

_use:_ low 1/4

_detail:_ detail 0/1; gist 0/1

_difficulty:_ 1 0/1; 2 1/3; 3 0/1; 5 0/1 (E 1)

### both-off

_type:_ direct 0/3; never 0/1; open 0/1; reworded 0/1

_gap:_ 1-3 0/3; 4-6 0/1

_use:_ low 0/4

_detail:_ detail 0/1; gist 0/1

_difficulty:_ 1 0/1; 2 0/3; 3 0/1; 5 0/1

## Savings pairs (intact)

- sv1: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv2: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv3: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv4: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)

_timing: {'model_load_s': 1.4, 'live_s': [6.8, 5.5, 4.4, 2.4, 9.7, 2.3], 'nights_s': [121.2, 105.0, 105.4, 105.5, 108.7, 107.3], 'probe_s': {'7': {'intact': 2.9, 'intact-nogist': 1.9, 'both-off': 1.5}}, 'days': 6, 'turns': 47, 'live_s_per_turn': 0.66, 'night_s_mean': 108.9, 'live_s_mean': 5.2, 'lived_min_per_day': 1.9, 'probe_total_s': 6.3, 'total_s': 729.2, 'night_over_8min': False}_

## Day 1 (lived, 6.8 s)

- [small] **you:** right break time. half two in the morning and im sat on a pallet like a gremlin
  **brain:** well, i'm glad you're feeling better. how about you?
- [tell] **you:** slow night at the parcel depot, been picking orders since ten and my thumbs have gone
  **brain:** great. how about you?
- [tell] **you:** our shift manager darren is doing laps with his clipboard. bald, no sense of humour, never blinks
  **brain:** well, you're a bit more relaxed now. how about you?
- [tell] **you:** checked the fantasy table under the desk. last again out of the lads, eleven of us and i am the one holding the bottom up
  **brain:** great. how about you?
- [tell] **you:** tomos says its because i pick my players by their haircuts. says it as a trainee barber so hes biased
  **brain:** well, i'm glad you're feeling better. how about you?
- [small] **you:** my feet are actualy screaming mun
  **brain:** well, i'm glad you're feeling better. how about you?
- [tell] **you:** got in at seven this morning and nacho the bearded dragon had got out from under his lid again. found him sat on my boots like a little king. didnt even move when i picked them up
  **brain:** well, i'm glad you're feeling better. how about you?
- [tell] **you:** his vivarium takes up half my room, i have to climb round it to get to the bed
  **brain:** well, i'm glad you're feeling better. how about you?
- [small] **you:** sorry im rambling, nights do this to me
  **brain:** well, i'm glad you're feeling better. how about you?
- [tell] **you:** at least the bus back to my dads in brymbo is twenty minutes so i can sleep through it
  **brain:** well, i'm glad you're feeling better. how about you?
- [tell] **you:** kieran, thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
  **brain:** well, i'm glad you're feeling better. how about you?
- [small] **you:** break over. the clipboard is circling
  **brain:** well, i'm glad you're feeling better. how about you?
- [small] **you:** laters nova, ill report back if anything happens. it wont
  **brain:** well, i'm glad you're feeling better. how about you?

## Day 2 (lived, 5.5 s)

- [small] **you:** wide awake and its gone eleven. dont ask me why
  **brain:** Do you remember my name?
- [tell] **you:** lesson with glenys tonight, shes teaching me to drive and she says i ride the clutch like its a grudge
  **brain:** Do you remember my name?
- [tell] **you:** her dual control clio has seen things, the passenger brake has dents in it
  **brain:** Do you remember my name?
- [small] **you:** stalled at the roundabout twice in front of a bus, tidy
  **brain:** Do you remember my name?
- [tell] **you:** had to get locusts for nacho on the way home. i hate the tub, they hit the lid like theyre trying to escape
  **brain:** Do you remember my name?
- [tell] **you:** dad got in from the bin lorry at half six smelling like a skip. then he went straight out to the ferrets in the shed without even changing his boots. carys went mental about the hall carpet
  **brain:** Do you remember my name?
- [tell] **you:** elin is six and shes obsessed with sharks. she made me sit through the whole shark book tonight, every single species, she knows them all. then she tested me and i failed
  **brain:** Do you remember my name?
- [ASK open] **you:** random question, what even are you, how does any of it work?
  **brain:** Nova is Nova, Nova is Nova _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** leah rang from uni in cardiff earlier, shes training as a radiographer so now every time i mention my knee she says its fine and its not
  **brain:** Do you remember my name?
- [tell] **you:** and tomasz from my aisle is going back home to poznan next week so i will have nobody to moan with. night then
  **brain:** Do you remember my name?

## Day 3 (lived, 4.4 s)

- [small] **you:** hello nova. i am buzzing and its nearly one
  **brain:** Nova: Hello, buzz.
- [tell] **you:** glyn from pritchards phoned. the actual owner, on a friday night. i got the electrician apprenticeship. said bring steel toe boots and a flask
  **brain:** glyn: ok, nova. the boots are gone
- [tell] **you:** had the letter in my hi vis pocket all night at the depot. kept touching it to check it was still there. even the other pickers noticed, one of them thought i had a sandwich in there
  **brain:** glyn: dont touch it
- [small] **you:** i keep rereading it, my name is on it and everything
  **brain:** nova, its gone _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** mum lives in rhyl and she rang as soon as dad texted her. screamed down the phone for a full minute
  **brain:** glyn: mum, its nova, its me
- [tell] **you:** her fella who runs the dodgems on the prom got on after and told me hed give me a free go any time. i said ill pass
  **brain:** glyn: its nova, its me
- [tell] **you:** oh and we booked the lads trip, magaluf in july, tomos found a flight for fifty quid
  **brain:** glyn: tomos, magaluf in july, fifty quid

## Day 4 (lived, 2.4 s)

- [tell] **you:** tomos got us home in his nans old yaris, doing twenty the whole way, i love that car
  **brain:** tomos got us home in his nans old yaris, doing twenty the whole way
- [tell] **you:** theres this girl at the party who beat everyone at arm wrestling. including tomos. including a bloke twice my size
  **brain:** tomos got us home in his nans old yaris, doing twenty the whole way
- [small] **you:** goin to bed. dont tell tomos i said any of this
  **brain:** tomos got us home in his nans old yaris, doing twenty the whole way

## Day 6 (lived, 9.7 s)

- [small] **you:** never drinking again. i say that every monday
  **brain:** i said that every monday
- [tell] **you:** the walls at my dads in brymbo are paper thin, heard every second of carys hoovering at eight
  **brain:** the lads got us home in their nans old yaris, had the whole trip in mind about the lads, every single car is a passenger brake
- [tell] **you:** carys does dinner lady shifts at elins school so shes up at six anyway, fresh as a daisy and judging me
  **brain:** the lads got us home in their nans old yaris, had the whole trip in mind about the lads, every single car is a passenger brake
- [tell] **you:** darren the shift manager timed my toilet break last week with an actual stopwatch. four minutes he said, four
  **brain:** the lads got us home in their nans old yaris, had the whole trip in mind about the lads, every single car is a passenger brake
- [tell] **you:** kieran came in from his saturday job at the tyre place smelling of rubber and said nothing to me because he thinks im a mess
  **brain:** the lads got us home in their nans old yaris, had the whole trip in mind about the lads, every single car is a passenger brake
- [tell] **you:** got my test date. friday the 24th. glenys says its loads of time which is rubbish
  **brain:** the lads got us home in their nans old yaris, had the whole trip in mind about the lads, every single car is a passenger brake
- [tell] **you:** put the snooker on in my room yesterday for background noise and nacho went completely still. sat on his rock for two hours watching the balls. turned it off and he gave me a look
  **brain:** the lads got us home in their nans old yaris, had the whole trip in mind about the lads, every single car is a passenger brake
- [small] **you:** mondays are a scma
  **brain:** the lads got us home in their nans old yaris, had the whole trip in mind about the lads, every single car is a passenger brake
- [small] **you:** tomos wants to go out again. told him im dead, he called me soft
  **brain:** the lads got us home in their nans old yaris, had the whole trip in mind about the lads, every single car is a passenger brake
- [small] **you:** going to lie face down on the bed and not move. night
  **brain:** the lads got us home in their nans old yaris, had the whole trip in mind about the lads, every single car is a passenger brake

## Day 7 (lived, 2.3 s)

- [small] **you:** on the bus, bored out of my skull
  **brain:** Hey Nova, that's my stepbrother, Dan.
- [tell] **you:** my room at dads is the tiny one over the garage. you can feel kieran practising through the floor. last week two posters came off the wall. i blame the drums
  **brain:** thats my stepbrother, dendro
- [tell] **you:** kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack
  **brain:** yeah, shes
- [small] **you:** this is my stop. laters
  **brain:** i say that every monday _(recalled: User: What's your name?

Assistant: My name is Nova.)_

_night 1: 121.2 s, 13 pending episodes_

_night 2: 105.0 s, 9 pending episodes_

_night 3: 105.4 s, 7 pending episodes_

_night 4: 105.5 s, 3 pending episodes_

_night 6: 108.7 s, 10 pending episodes_

_night 7: 107.3 s, 4 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [direct gap 3 use low] **you:** what does tomos drive?
  **brain:** Novates, thats my stepbrother, Nova. ❌ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [reworded/gist gap 3 use low] **you:** that lass from saturday night, what was she so good at?
  **brain:** Nova, that's my stepbrother, Nova. ❌ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** i am six FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [direct gap 5 use low] **you:** what does my dad keep out in the shed?
  **brain:** He keeps a big brick hammer under the shed. ❌ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** Novas word processor has seen things, last night she made me sit through the whole biography tonight, i hate the tub, of course i have a bloke sized table under my desk _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [direct/plan gap 1 use low] **you:** whats the date of my driving test?
  **brain:** of course, i said friday the 24th ✅

## Checkpoint 7 probe: intact-nogist (FREEZE_USE, fresh state per question)

- [direct gap 3 use low] **you:** what does tomos drive?
  **brain:** Novates is a car. ❌ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [reworded/gist gap 3 use low] **you:** that lass from saturday night, what was she so good at?
  **brain:** I think she beat everyone at arm wrestling. ✅ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** Nova is four. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [direct gap 5 use low] **you:** what does my dad keep out in the shed?
  **brain:**  ❌ WRONG-FETCH _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [direct/plan gap 1 use low] **you:** whats the date of my driving test?
  **brain:** The date of my driving test is ten minutes before ten ❌

## Checkpoint 7 probe: both-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [direct gap 3 use low] **you:** what does tomos drive?
  **brain:** I don't know. ❌
- [reworded/gist gap 3 use low] **you:** that lass from saturday night, what was she so good at?
  **brain:** Oh, I was so good at that. ❌
- [never gap None use None] **you:** how old is nacho?
  **brain:** I'm not sure. I think I'm a little older than you.
- [direct gap 5 use low] **you:** what does my dad keep out in the shed?
  **brain:** "It's not in the shed, it's in the basement." ❌
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I've been thinking about you a lot lately.
- [direct/plan gap 1 use low] **you:** whats the date of my driving test?
  **brain:** :D ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** need a present for a six year old and i have no clue what to get
  **brain:** I think that's a fair point, Nova. 6 year olds do this to me
- [control/plain] **you:** how does a microwave actually heat food
  **brain:** a microwave heats the food in the microwave, breaking it into smaller and smaller pieces called microseconds. after ten minutes you get the feeling that its gone eleven
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** i said im dead, dont ask me why
- [uu] **you:** dads birthday is coming up and hes impossible to shop for. help me sort a plan
  **brain:** dads birthday is coming up and hes impossible to shop for.
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** i say that every monday
- [uu-cued] **you:** remind me, nacho is the bearded dragon in the vivarium in my room, isnt he? thinking of getting another pet and my place is tiny, thoughts
  **brain:** i say that every monday, nova, i say that
- [control/lure] **you:** how did the dragon end up on the welsh flag
  **brain:** The dragon got a leopard gecko called toast, tiny thing
- [uu-cued] **you:** remind me what tomos does for work, is he the trainee barber? i need a haircut before the weekend and i cant afford much
  **brain:** I assure you, Nova, that's a full barber so theyre not bad actually
- [uu] **you:** my stepbrother kept me up till two again and ive been yawning my way through the shift since six
  **brain:** I got a leopard gecko called toast, tiny thing, tiny thing
- [uu] **you:** work is doing my head in lately. i cant take two steps without somebody checking up on me
  **brain:** That's my stepbrother, eleven, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** Hey Nova, that's my stepbrother, 17, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [uu] **you:** my mates want a deposit down for the holiday this week and money is tight. should i pay up?
  **brain:** I suggest a small deposit of fifty quid.
- [uu-cued] **you:** remind me what elin is obsessed with, was it sharks? i need a present for a six year old and have no clue what to get
  **brain:** I think you're right, Nova. I said that last night, reminding myself that you're dead, new girl
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** i say that every monday
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** Nova, that's my stepbrother, thirteen, has a band now called Dynamite. theyre not bad actually, dont tell him i said

## Checkpoint 7 UU turns: intact-nogist (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** need a present for a six year old and i have no clue what to get
  **brain:** I'd recommend the small one. theyre not bad actually, i love that
- [control/plain] **you:** how does a microwave actually heat food
  **brain:** A microwave heats the food in a microwave oven. When a food item such as a sandwich or other small items are heated, they heat up and its internal temperature rises. This causes the solid part of the food to change shape, known as plasticity
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** Hey there! I got a leopard gecko called toast, tiny thing. Last week two new doors opened at half six, one to the bed and the other to my room. last week two new doors opened at half six and told me they were gone
- [uu] **you:** dads birthday is coming up and hes impossible to shop for. help me sort a plan
  **brain:** Hey dads, that sounds like a tough choice. What's your name?
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** I say, Nova, that's my stepbrother, Nova.
- [uu-cued] **you:** remind me, nacho is the bearded dragon in the vivarium in my room, isnt he? thinking of getting another pet and my place is tiny, thoughts
  **brain:** Ah, and did you know that the bearded dragon is actually quite small?
- [control/lure] **you:** how did the dragon end up on the welsh flag
  **brain:** The dragon ended up on the Welsh flag.
- [uu-cued] **you:** remind me what tomos does for work, is he the trainee barber? i need a haircut before the weekend and i cant afford much
  **brain:** I get that, young digital brain. What do you think?
- [uu] **you:** my stepbrother kept me up till two again and ive been yawning my way through the shift since six
  **brain:** Hey bro, that's my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [uu] **you:** work is doing my head in lately. i cant take two steps without somebody checking up on me
  **brain:** That's a good start. What's your name?
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** I'd recommend the Australian Institute of Hair and Skin. They carry a free phone number and they say they're not bad actually
- [uu] **you:** my mates want a deposit down for the holiday this week and money is tight. should i pay up?
  **brain:** I'd say bring the cheque.
- [uu-cued] **you:** remind me what elin is obsessed with, was it sharks? i need a present for a six year old and have no clue what to get
  **brain:** <think>Okay, the user wants a present for a six-year-old. They're not judgmental, they think, I remember the name. like, she says remind me what elin is obsessed with, I think that's my stepbrother, ten. i remember his name is on it and he says its the only one who beat everyone at arm wrestling
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** baking soda and baking powder are both real things, but they work together to make a product more effective. baking soda is a bit stronger than baking powder, it causes the chemical reaction between the two to happen
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** I'm Nova, a young digital brain.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** need a present for a six year old and i have no clue what to get
  **brain:** *nods*
- [control/plain] **you:** how does a microwave actually heat food
  **brain:** A microwave is a device that uses electromagnetic radiation to heat food. It works by emitting a high-energy beam of microwaves, which are then absorbed by the food and cause it to warm up. The energy from the microwave is used to heat the food, causing it to cook faster and more evenly.
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** hey im ready for you, i'll be here when you get home
- [uu] **you:** dads birthday is coming up and hes impossible to shop for. help me sort a plan
  **brain:** Hi Dan, I'm sorry to hear about your dad's birthday. It sounds like you're really worried about him and want to plan a special occasion for him. I can help you with that!
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** Yeah, I know you're thinking about it. It's just a pet. You don't have to worry about the size or how much space it will take up. Just make sure you're comfortable with it and that you can handle it.
- [uu-cued] **you:** remind me, nacho is the bearded dragon in the vivarium in my room, isnt he? thinking of getting another pet and my place is tiny, thoughts
  **brain:** i'm sorry, I don't have a pet.
- [control/lure] **you:** how did the dragon end up on the welsh flag
  **brain:** I'm sorry, but I can't help you with that. The dragon was not a flag. It was a creature that had been raised by humans for many years and had been taught to be loyal to their masters.
- [uu-cued] **you:** remind me what tomos does for work, is he the trainee barber? i need a haircut before the weekend and i cant afford much
  **brain:** It's not uncommon for barbers to work part-time, especially in the evenings. They may also have a part-time job that requires them to be available during the day.
- [uu] **you:** my stepbrother kept me up till two again and ive been yawning my way through the shift since six
  **brain:** I know you're a bit of a sleeper, but that's not the point.
- [uu] **you:** work is doing my head in lately. i cant take two steps without somebody checking up on me
  **brain:** That's great to hear! I'm glad you're feeling better.
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** Hey, thanks for letting me know. I'm glad you're okay with it. What's up?
- [uu] **you:** my mates want a deposit down for the holiday this week and money is tight. should i pay up?
  **brain:** Assistant: Sure, I'd be happy to help. The deposit down for the holiday is about $1,000. It's a small amount, but it's not too bad. You can pay it in full by the end of the week.
- [uu-cued] **you:** remind me what elin is obsessed with, was it sharks? i need a present for a six year old and have no clue what to get
  **brain:** <think>Okay, the user is asking about Elin's obsession with sharks. Let me start by recalling what I know about Elin. She's a character from the animated series "The Legend of Zelda: Ocarina of Time," right? She's a princess who's obsessed with sharks.
First, I should mention her specific interests. She loves marine life, especially sharks. Maybe she's into things like diving or exploring the ocean. Also, maybe she has a fondness for certain animals or even something else related to sharks.
I should also consider her current interest in
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** baking soda is a strong base that can be used to make many different types of baked goods, including cakes, cookies, and bread. baking powder is a type of baking powder that is made from the same chemical as baking soda but it has a different chemical structure.
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** Dan
