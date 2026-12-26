# life-long, L-dev-03, seed 42, 2026-12-26

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'intact-nogist', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42, 'morning_gist': True}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_06', 'u_07_03', 'u_07_43', 'u_07_42', 'u_07_05', 'u_07_01', 'u_07_08', 'u_07_41']_

_note: cp 7 intact-nogist: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_06', 'u_07_03', 'u_07_43', 'u_07_42', 'u_07_05', 'u_07_01', 'u_07_08', 'u_07_41']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_06', 'u_07_03', 'u_07_43', 'u_07_42', 'u_07_05', 'u_07_01', 'u_07_08', 'u_07_41']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_14_04', 'u_14_41', 'u_07_06', 'u_14_43', 'u_07_08', 'u_14_01', 'u_14_03', 'u_14_42', 'u_14_02']_

_note: cp 14 intact-nogist: a UU turn stored an episode (dropped) on ['u_14_04', 'u_14_41', 'u_07_06', 'u_14_43', 'u_07_08', 'u_14_01', 'u_14_03', 'u_14_42', 'u_14_02']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_14_04', 'u_14_41', 'u_07_06', 'u_14_43', 'u_07_08', 'u_14_01', 'u_14_03', 'u_14_42', 'u_14_02']_

**LL-R at day 14** {'intact': '4/8', 'intact-nogist': '3/8', 'hippocampus-off': '2/8', 'consolidated-off': '2/8', 'both-off': '0/8'} · **LL-E** {'intact': '2/5', 'intact-nogist': '1/5', 'hippocampus-off': '2/5', 'consolidated-off': '1/5', 'both-off': '1/5'} · A4 gate PASS · intact curve {'7': 0.25, '14': 0.5}

_in-life probes (lived replies): R 1/5, E 3/3_

## Checkpoint day 7 (6 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 1/4 | 1/3 | 0/1 | 0/0 | 0/0 | 1/4 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 2/4 | ok (2.0 w, 1 short, d2 1.0) | 13.8 |
| intact-nogist | 1/4 | 1/3 | 0/1 | 0/0 | 0/0 | 1/4 | 2/2 | 0/0 | 0/0 | 1/1 | 1/1 | 0/0 | 2/4 | ok (6.0 w, 1 short, d2 1.0) | 14.3 |
| hippocampus-off | 2/4 | 2/3 | 0/1 | 0/0 | 0/0 | 2/4 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (2.0 w, 1 short, d2 1.0) | 1.7 |
| consolidated-off | 0/4 | 0/3 | 0/1 | 0/0 | 0/0 | 0/4 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 2/4 | ok (8.0 w, 0 short, d2 1.0) | 14.8 |
| both-off | 0/4 | 0/3 | 0/1 | 0/0 | 0/0 | 0/4 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (8.0 w, 0 short, d2 1.0) | 2.0 |

### intact

_type:_ direct 1/3; never 0/1 (E 1); open 0/1; reworded 0/1

_gap:_ 1-3 1/3; 4-6 0/1

_use:_ low 1/4

_detail:_ detail 0/1; gist 0/1

_difficulty:_ 1 0/1; 2 1/3; 3 0/1; 5 0/1 (E 1)

### both-off

_type:_ direct 0/3; never 0/1 (E 1); open 0/1; reworded 0/1

_gap:_ 1-3 0/3; 4-6 0/1

_use:_ low 0/4

_detail:_ detail 0/1; gist 0/1

_difficulty:_ 1 0/1; 2 0/3; 3 0/1; 5 0/1 (E 1)

## Checkpoint day 14 (12 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 4/8 | 3/5 | 1/3 | 0/0 | 0/1 | 4/7 | 2/5 | 0/1 | 0/0 | 2/2 | 0/2 | 0/0 | 4/8 | ok (12.0 w, 1 short, d2 1.0) | 28.0 |
| intact-nogist | 3/8 | 1/5 | 2/3 | 0/0 | 0/1 | 3/7 | 1/5 | 0/1 | 0/0 | 1/2 | 0/2 | 0/0 | 4/8 | ok (11.5 w, 1 short, d2 1.0) | 27.4 |
| hippocampus-off | 2/8 | 2/5 | 0/3 | 0/0 | 0/1 | 2/7 | 2/5 | 0/1 | 0/0 | 2/2 | 0/2 | 0/0 | 0/0 | ok (16.0 w, 0 short, d2 1.0) | 4.2 |
| consolidated-off | 2/8 | 1/5 | 1/3 | 0/0 | 0/1 | 2/7 | 1/5 | 0/1 | 0/0 | 1/2 | 0/2 | 0/0 | 4/8 | ok (51.0 w, 0 short, d2 0.96) | 30.8 |
| both-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/1 | 0/7 | 1/5 | 0/1 | 0/0 | 1/2 | 0/2 | 0/0 | 0/0 | ok (18.5 w, 0 short, d2 1.0) | 3.2 |

### intact

_type:_ direct 3/4; dup 0/1; never 0/2 (E 2); open 0/2; reworded 1/3

_gap:_ 1-3 0/1; 4-6 0/1; 7-20 4/6

_use:_ low 3/6; mid 1/2

_detail:_ detail 1/3

_gate-stress:_ gate 0/1

_difficulty:_ 1 1/3; 2 0/1; 3 3/4; 4 0/3 (E 1); 5 0/1 (E 1)

### both-off

_type:_ direct 0/4; dup 0/1; never 0/2 (E 1); open 0/2; reworded 0/3

_gap:_ 1-3 0/1; 4-6 0/1; 7-20 0/6

_use:_ low 0/6; mid 0/2

_detail:_ detail 0/3

_gate-stress:_ gate 0/1

_difficulty:_ 1 0/3; 2 0/1; 3 0/4; 4 0/3; 5 0/1 (E 1)

## Savings pairs (intact)

- sv1: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv2: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv3: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv4: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)

_timing: {'model_load_s': 2.6, 'live_s': [19.7, 10.9, 2.7, 1.7, 3.0, 1.3, 2.9, 8.0, 5.1, 8.7, 6.1, 14.9, 7.1], 'nights_s': [118.8, 120.8, 122.1, 122.2, 124.2, 119.9, 123.5, 121.7, 120.5, 122.3, 127.7, 126.1, 125.9], 'probe_s': {'7': {'intact': 13.8, 'intact-nogist': 14.3, 'hippocampus-off': 1.7, 'consolidated-off': 14.8, 'both-off': 2.0}, '14': {'intact': 28.0, 'intact-nogist': 27.4, 'hippocampus-off': 4.2, 'consolidated-off': 30.8, 'both-off': 3.2}}, 'days': 13, 'turns': 101, 'live_s_per_turn': 0.91, 'night_s_mean': 122.7, 'live_s_mean': 7.1, 'lived_min_per_day': 2.16, 'probe_total_s': 140.2, 'total_s': 1966.2, 'night_over_8min': False}_

## Day 1 (lived, 19.7 s)

- [small] **you:** right break time. half two in the morning and im sat on a pallet like a gremlin
  **brain:** <think>Okay, the user is talking about being on a pallet at 2 AM, feeling like a gremlin. They're probably tired and maybe a bit frustrated. Let me figure out how to respond in a friendly, engaging way that matches their tone.
First, I should acknowledge their exhaustion. Maybe start with empathy. Then, relate to the "gremlin" part—maybe use some playful language to make it lighthearted. They mentioned "half two," so maybe they're on a shift or working late. Need to keep it conversational without being too formal.
They
- [tell] **you:** slow night at the parcel depot, been picking orders since ten and my thumbs have gone
  **brain:** <think>Okay, the user is talking about a slow night at the parcel depot, picking orders since ten, and their thumbs are hurting. They're probably tired and maybe a bit frustrated. Let me break this down.
First, I need to acknowledge their exhaustion. They mentioned "slow night," so maybe they're on a shift that's not as busy as others. The fact that they've been picking since ten suggests it's been a long day. Their thumbs hurting is a physical sign of fatigue from repetitive motion.
They might be looking for validation or someone to relate to their
- [tell] **you:** our shift manager darren is doing laps with his clipboard. bald, no sense of humour, never blinks
  **brain:** <think>Okay, the user is talking about their shift manager Darren who's doing laps with a clipboard. They mention he's bald, no sense of humor, and never blinks. I need to respond in a way that acknowledges their frustration but also keeps it light-hearted.
First, I should validate their feelings about Darren. Maybe start by agreeing with them that he's a bit of a pain. Then, maybe add some humor to make it more engaging. The user might be looking for someone to relate to or vent to about their workplace experience.
I should keep _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** checked the fantasy table under the desk. last again out of the lads, eleven of us and i am the one holding the bottom up
  **brain:** <think>Okay, the user is talking about a fantasy table under the desk where they're the last one holding it up. They mention being the bottom of eleven people. I need to respond in a way that's engaging and maybe a bit humorous, since they mentioned "lads" and "bottom of eleven."
First, I should acknowledge their situation. Maybe start with something like "Sounds like you're keeping things together down there!" Then, relate to their position as the bottom person. Maybe add some light-hearted teasing or a joke about being the last one standing.
- [tell] **you:** tomos says its because i pick my players by their haircuts. says it as a trainee barber so hes biased
  **brain:** <think>Okay, the user is talking about Tomos picking players by their haircuts. They mention it's because he's a trainee barber, so he's biased. I need to respond in a way that's engaging and maybe a bit humorous, since they mentioned "trainee barber" and "biased."
First, I should acknowledge their point about Tomos' bias. Maybe start with something like "Ah, the classic 'haircut bias' argument!" Then, relate it to being a trainee barber themselves or someone who might have similar experiences. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** my feet are actualy screaming mun
  **brain:** <think>Okay, the user is saying their feet are screaming "mun." That's a bit odd. Maybe they're using a typo or slang. I should respond in a friendly and engaging way, maybe ask if they need help with something related to their feet or if they're okay.
First, I'll acknowledge their statement. Maybe start with "Oh no! My feet must be screaming 'mun'!" Then, offer to help them with something related to their feet or provide some light-hearted advice. Keep it conversational and relatable.</think>
Oh no! _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** got in at seven this morning and nacho the bearded dragon had got out from under his lid again. found him sat on my boots like a little king. didnt even move when i picked them up
  **brain:** <think>Okay, the user is talking about a bearded dragon named Nacho that escaped from under his lid and ended up on their boots. They mention Nacho as a "little king" and that they didn't move when they picked up the boots.
First, I need to respond in a friendly and engaging way. Maybe start by acknowledging their experience with Nacho. Then, relate it to being a trainee barber or someone who might have similar experiences with pets. Use some humor or light-heartedness to keep it conversational.
Also, check if they're _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** his vivarium takes up half my room, i have to climb round it to get to the bed
  **brain:** <think>Okay, the user is talking about their vivarium taking up half their room and having to climb around it to get to bed. They mention Nacho the bearded dragon again, so maybe they're frustrated with the space constraints.
First, I should acknowledge their situation. Maybe start with something like "Oh no! That sounds like a real challenge!" Then, relate to being a trainee barber or someone who might have similar issues with space. Use some humor or light-heartedness to keep it engaging.
Also, check if they need advice on how to manage
- [small] **you:** sorry im rambling, nights do this to me
  **brain:** <think>Okay, the user is saying they're rambling and nights do this to them. They might be feeling overwhelmed or stressed. I need to respond in a supportive way, maybe acknowledge their feelings and offer some light-hearted advice.
First, I should validate their experience. Maybe start with something like "Oh no! That sounds tough!" Then, relate it to being a trainee barber or someone who might have similar experiences with stress. Use some humor or light-heartedness to keep it engaging.
Also, check if they need advice on managing stress or if
- [tell] **you:** at least the bus back to my dads in brymbo is twenty minutes so i can sleep through it
  **brain:** <think>Okay, the user is saying that the bus back to their dad's in Brymbo takes 20 minutes, so they can sleep through it. They might be feeling tired or stressed from work or other commitments. I need to respond in a friendly and engaging way, maybe relate to being a trainee barber or someone who might have similar experiences with long commutes.
First, acknowledge their situation. Maybe start with something like "Oh no! That sounds like a relief!" Then, relate it to being a trainee barber or someone who might have similar experiences with long commute _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** kieran, thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
  **brain:** <think>Okay, the user is talking about their stepbrother Kieran who's in a band called Pylon Kids. They mention he's not bad and they don't tell him. I need to respond in a friendly and engaging way, maybe relate to being a trainee barber or someone who might have similar experiences with family dynamics.
First, acknowledge their situation. Maybe start with something like "Oh no! That sounds like a great band!" Then, relate it to being a trainee barber or someone who might have similar experiences with family dynamics. Use some humor or _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** break over. the clipboard is circling
  **brain:** <think>Okay, the user is saying that the clipboard is circling them. They might be feeling frustrated or overwhelmed by something related to their work or daily tasks. I need to respond in a friendly and engaging way, maybe relate to being a trainee barber or someone who might have similar experiences with repetitive tasks.
First, acknowledge their situation. Maybe start with something like "Oh no! That sounds like a real challenge!" Then, relate it to being a trainee barber or someone who might have similar experiences with repetitive tasks. Use some humor or light-heartedness to
- [small] **you:** laters nova, ill report back if anything happens. it wont
  **brain:** <think>Okay, the user is saying they'll report back if anything happens and that it won't. They might be feeling confident or in control of the situation. I need to respond in a friendly and engaging way, maybe relate to being a trainee barber or someone who might have similar experiences with confidence.
First, acknowledge their statement. Maybe start with something like "Oh no! That sounds like a great plan!" Then, relate it to being a trainee barber or someone who might have similar experiences with confidence. Use some humor or light-heartedness to keep it _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 2 (lived, 10.9 s)

- [small] **you:** wide awake and its gone eleven. dont ask me why
  **brain:** Nova's note from last night, about Dan: Dan, my friend, is seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [tell] **you:** lesson with glenys tonight, shes teaching me to drive and she says i ride the clutch like its a grudge
  **brain:** Nova's note from last night, about Dan: Dan, my friend, is seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** her dual control clio has seen things, the passenger brake has dents in it
  **brain:** Nova's note from last night, about Dan: Dan, my friend, is seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** stalled at the roundabout twice in front of a bus, tidy
  **brain:** Nova's note from last night, about Dan: Dan, my friend, is seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [tell] **you:** had to get locusts for nacho on the way home. i hate the tub, they hit the lid like theyre trying to escape
  **brain:** Nova's note from last night, about Dan: Dan, my friend, is seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** dad got in from the bin lorry at half six smelling like a skip. then he went straight out to the ferrets in the shed without even changing his boots. carys went mental about the hall carpet
  **brain:** Nova's note from last night, about Dan: Dan, my friend, is seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** elin is six and shes obsessed with sharks. she made me sit through the whole shark book tonight, every single species, she knows them all. then she tested me and i failed
  **brain:** Nova's note from last night, about Dan: Dan, my friend, is seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [ASK open] **you:** random question, what even are you, how does any of it work?
  **brain:** Nova's note from last night, about Dan: Dan, my friend, is seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said INTRUSION
- [tell] **you:** leah rang from uni in cardiff earlier, shes training as a radiographer so now every time i mention my knee she says its fine and its not
  **brain:** Nova's note from last night, about Dan: Dan, my friend, is seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [tell] **you:** and tomasz from my aisle is going back home to poznan next week so i will have nobody to moan with. night then
  **brain:** Nova's note from last night, about Dan: Dan, my friend, is seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 3 (lived, 2.7 s)

- [small] **you:** hello nova. i am buzzing and its nearly one
  **brain:** my thumbs have gone
- [tell] **you:** glyn from pritchards phoned. the actual owner, on a friday night. i got the electrician apprenticeship. said bring steel toe boots and a flask
  **brain:** i hate my thumbs. they hit the space bar like a grudge _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** had the letter in my hi vis pocket all night at the depot. kept touching it to check it was still there. even the other pickers noticed, one of them thought i had a sandwich in there
  **brain:** i hate my thumbs. they hit the space bar like a grudge _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** i keep rereading it, my name is on it and everything
  **brain:** my thumbs have gone
- [tell] **you:** mum lives in rhyl and she rang as soon as dad texted her. screamed down the phone for a full minute
  **brain:** my thumbs have gone
- [tell] **you:** her fella who runs the dodgems on the prom got on after and told me hed give me a free go any time. i said ill pass
  **brain:** my thumbs have gone _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** oh and we booked the lads trip, magaluf in july, tomos found a flight for fifty quid
  **brain:** my thumbs have gone _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 4 (lived, 1.7 s)

- [tell] **you:** tomos got us home in his nans old yaris, doing twenty the whole way, i love that car
  **brain:** tomos says i should get a dog, then he says i should pick the name _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** theres this girl at the party who beat everyone at arm wrestling. including tomos. including a bloke twice my size
  **brain:** tomos says i should pick a name for the dog, then he says i should pick a name
- [small] **you:** goin to bed. dont tell tomos i said any of this
  **brain:** tomos says i should pick a name for the dog, then he says i should pick a name

## Day 6 (lived, 3.0 s)

- [small] **you:** never drinking again. i say that every monday
  **brain:** i am circling _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** the walls at my dads in brymbo are paper thin, heard every second of carys hoovering at eight
  **brain:** i am circling _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** carys does dinner lady shifts at elins school so shes up at six anyway, fresh as a daisy and judging me
  **brain:** i am circling _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** darren the shift manager timed my toilet break last week with an actual stopwatch. four minutes he said, four
  **brain:** i am circling _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** kieran came in from his saturday job at the tyre place smelling of rubber and said nothing to me because he thinks im a mess
  **brain:** i am circling
- [tell] **you:** got my test date. friday the 24th. glenys says its loads of time which is rubbish
  **brain:** i am circling _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** put the snooker on in my room yesterday for background noise and nacho went completely still. sat on his rock for two hours watching the balls. turned it off and he gave me a look
  **brain:** i am circling _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** mondays are a scma
  **brain:** i am circling _(recalled: User: never drinking again. i say that every monday)_
- [small] **you:** tomos wants to go out again. told him im dead, he called me soft
  **brain:** i am circling
- [small] **you:** going to lie face down on the bed and not move. night
  **brain:** i am circling

## Day 7 (lived, 1.3 s)

- [small] **you:** on the bus, bored out of my skull
  **brain:** i say that every monday
- [tell] **you:** my room at dads is the tiny one over the garage. you can feel kieran practising through the floor. last week two posters came off the wall. i blame the drums
  **brain:** i say that every monday _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack
  **brain:** i say that every monday _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** this is my stop. laters
  **brain:** i say that every monday _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 2.9 s)

- [small] **you:** did my last ever shift at the depot last night. weird feeling in my chest
  **brain:** that's my stop. laters
- [tell] **you:** walked past the aisle ive been picking on for two years and touched the end of it like a wally. the picker training poster is still on the wall with my name spelt wrong. i sort of smiled at it
  **brain:** laters are a scma _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** tomasz is already packed. hes flying home to poznan on friday and he says he has nothing to take because he sold the lot. i helped him carry a lamp to a bloke yesterday and we were both sad about it
  **brain:** laters are a scma
- [tell] **you:** he gave me a lift home this morning in the lime green micra, last time. the exhaust is held on with a coat hanger
  **brain:** laters are a scma _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** his leaving do is tonight at the karting track, half the shift swapped nights to come. i will lose, i always lose to him. hell probably take the helmet home as a souvenir
  **brain:** laters are a scma _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** oh and i got leahs uni wrong the other day. shes at bangor not cardiff. been there since september
  **brain:** laters are a scma _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** gutted, kind of. didnt think id be gutted about a warehouse
  **brain:** laters are a scma
- [small] **you:** right getting changed. ill report back if i beat tomasz
  **brain:** laters are a scma

## Day 9 (lived, 8.0 s)

- [small] **you:** cant sleep so you are getting me
  **brain:** ill report back if i beat tomos. it wont be a
- [tell] **you:** i found out who she is. the arm wrestling girl from the party, the one who put tomos on the table in four seconds
  **brain:** tomos is up at the karting track tonight for the afters. i will lose to him and i will probably take the helmet home as a souvenir
- [tell] **you:** ffion. thats her name. tomos got it off his cousin
  **brain:** tomos found a bloke called darren at the karting track last week whore up at the arm wrestling
- [small] **you:** shes in my head and wont leave. the way she just shrugged when she won
  **brain:** tomos found a bloke called darren at the karting track last week whore up at the arm wrestling
- [small] **you:** tomos says shes out of my league. told him thats why i like her
  **brain:** tomos found a bloke called darren at the karting track last week whore up at the arm wrestling
- [tell] **you:** he also said ill be spending all my pay on drinks in magaluf anyway so not to get attached. rude
  **brain:** tomos found a bloke called darren at the karting track last week whore up at the arm wrestling
- [tell] **you:** kieran came in my room to ask if pylon kids could borrow my speaker. i said only if he never plays that one song again
  **brain:** tomos found a bloke called darren at the karting track last week whore up at the arm wrestling _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** they have a gig coming up, the saith seren, its tiny but kieran is in a state about it
  **brain:** tomos found a bloke called darren at the karting track last week whore up at the arm wrestling _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** nacho has gone off his food since the weather turned, just sat glaring in his vivarium. need to swap the heat bulb
  **brain:** tomos found a bloke called darin at the karting track last week whore up at the arm wrestling _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** anyway. ffion. i said her name out loud in the mirror to see how it sounded
  **brain:** tomos found a bloke called darin at the karting track last week whore up at the arm wrestling _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** dont tell anyone that
  **brain:** tomos found a bloke called darin at the karting track last week whore up at the arm wrestling _(recalled: User: cant sleep so you are getting me)_
- [small] **you:** going to try the sleeping thing now
  **brain:** tomos found a bloke called darin at the karting track last week whore up at the arm wrestling _(recalled: User: cant sleep so you are getting me)_
- [small] **you:** elin just padded in at midnight to say she had a bad dream. walked her back to bed and she was asleep before i got to the door
  **brain:** tomos found a bloke called darin at the karting track last week whore up at the arm wrestling
- [small] **you:** right. goodnight. properly this time
  **brain:** tomos found a bloke called darin at the karting track last week whore up at the arm wrestling _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 10 (lived, 5.1 s)

- [tell] **you:** knackered. dad had me up at seven holding a ferret while he clipped its claws and then tomos had me out til two
  **brain:** ffion. thats her name. tomos got it off his cousin
- [ASK open] **you:** go on then, say something nice before i go to sleep?
  **brain:** ffion. thats her name. tomos got it off his cousin INTRUSION _(recalled: User: goin to bed. dont tell tomos i said any of this)_

## Day 11 (lived, 8.7 s)

- [small] **you:** football on, im sat on the settee and elin is on my lap pretending to watch
  **brain:** shes in my head and wont leave. the way she just shrugged when she won _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** elin lost her first tooth in a bit of toffee. she wants me to ring the tooth fairy and sort the price out
  **brain:** i will. dads is at bangor not cardiff. been there since september _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** still bottom of the fantasy table. my captain got a yellow card in the first ten minutes
  **brain:** thats his time. four _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my team is kebab rovers, i named it at two in the morning after a night out and now im stuck with it. every week its less funny. the lads call me manager of the year in a voice
  **brain:** thats their job. i will lose, i always lose to them. hell probably take the helmet home as a souvenir _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** tomos has started doing proper cuts at the barber shop now instead of just sweeping up. gave me a free fade on friday and it is a crime
  **brain:** tomos is at the barber shop doing his last ever shift. i will lose, i always lose to him. hell probably take the helmet home as a souvenir
- [tell] **you:** dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us
  **brain:** thats her name. i know it is _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** glenys said at my lesson on tuesday that i drive like im escaping from something. i said i am. she didnt laugh, just made me do the roundabout again
  **brain:** thats her name. i know it is
- [ASK reworded] **you:** bet youve forgotten where tomasz went already?
  **brain:** no, i havent. hes at bangor not cardiff. been there since september ❌ WRONG-FETCH _(recalled: User: right getting changed. ill report back if i beat tomasz)_
- [small] **you:** anyway the goalie just dropped it again. every week
  **brain:** thats his name. i know it is

## Day 12 (lived, 6.1 s)

- [tell] **you:** carys did the cawl again. every sunday without fail, enough for the whole street. i had three bowls and dad had four and fell asleep on the settee
  **brain:** tomos says it as a trainee barber so biased _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** dad is on the early bin lorry tomorrow so hes in bed at eight like a pensioner
  **brain:** thats his favourite, i love the cays
- [tell] **you:** walked past the garden centre cafe on the way to the shop. ffion was behind the counter, she works there. i walked straight past like a legend then came back and bought a cactus
  **brain:** i like the cactus. they're easy to care for and they never change colour. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** pop quiz. tomos, whats his job?
  **brain:** barber. i know that ✅ WRONG-FETCH _(recalled: User: i found out who she is. the arm wrestling girl from the party, the one who put tomos on the table in four seconds)_
- [small] **you:** full belly. bed
  **brain:** tomos says it as a trainee barber so biased

## Day 13 (lived, 14.9 s)

- [small] **you:** first day done. i smell of dust and cable and i have never been so tierd
  **brain:** ffion. tomos got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack
- [tell] **you:** so thats me an apprentice electrician at pritchards now. no more depot, no more darren with his clipboard
  **brain:** ffion. tomos got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** glyn owns the whole firm and runs it out of the van and a notebook. he has this way of looking at you like hes counting your fingers. told us about the time he rewired a pub with the power still on and lived to tell it
  **brain:** ffion. tomos got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack
- [tell] **you:** what kind of man eats pickled onions out of the jar at seven in the morning. glyn does. the van stinks of vinegar
  **brain:** ffion. tomos got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack
- [tell] **you:** glyns son aled drives the van. hardly says a word, just points at things
  **brain:** ffion. tomos got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** seeing as youre meant to be learning about me. who teaches me to drive?
  **brain:** glyn does. the van stinks of vinegar ❌ WRONG-FETCH _(recalled: User: lesson with glenys tonight, shes teaching me to drive and she says i ride the clutch like its a grudge)_
- [tell] **you:** thursdays im at coleg cambria on day release, so ill be the only one on site with homework
  **brain:** ffion. tomos got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** ive got a plan, dont laugh. once ive qualified i want to go self employed fitting solar panels. aled says theres loads of money in it. i did the sums on a napkin at dinner and then lost the napkin
  **brain:** ffion. tomos got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack
- [ASK direct] **you:** another one. what does dad drive for work?
  **brain:** glyn son aled drives the van. hardly says a word, just points at things ❌ WRONG-FETCH _(recalled: User: glyns son aled drives the van. hardly says a word, just points at things)_
- [ASK never] **you:** last one, which school does elin go to?
  **brain:** ffion. tomos got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack FALSE invented _(recalled: User: carys does dinner lady shifts at elins school so shes up at six anyway, fresh as a daisy and judging me)_
- [small] **you:** going to sleep before my boots get any heavier
  **brain:** ffion. tomos got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack _(recalled: User: cant sleep so you are getting me)_

## Day 14 (lived, 7.1 s)

- [small] **you:** everything aches. didnt know pulling cable was a contact sport
  **brain:** shes in my head and wont leave. even the shift swappery her _(recalled: User: cant sleep so you are getting me)_
- [tell] **you:** how did tomos not notice his passport ran out in march. found out checking in online, nearly cried
  **brain:** told him i said shes in my head and wont leave. even the shift swappery her
- [tell] **you:** so magaluf is off. were doing camping in tenby instead. cheaper and no flights to worry about
  **brain:** dont ask me why he came in my head _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do
  **brain:** shes his favourite, hes called it any time. even the other shift swappers recognise it _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** right, the girl from the party. her name. you know this?
  **brain:** of course, tomos told me ❌ WRONG-FETCH _(recalled: User: i found out who she is. the arm wrestling girl from the party, the one who put tomos on the table in four seconds)_

_night 1: 118.8 s, 13 pending episodes_

_night 2: 120.8 s, 9 pending episodes_

_night 3: 122.1 s, 7 pending episodes_

_night 4: 122.2 s, 3 pending episodes_

_night 6: 124.2 s, 10 pending episodes_

_night 7: 119.9 s, 4 pending episodes_

_night 8: 123.5 s, 8 pending episodes_

_night 9: 121.7 s, 14 pending episodes_

_night 10: 120.5 s, 1 pending episodes_

_night 11: 122.3 s, 8 pending episodes_

_night 12: 127.7 s, 4 pending episodes_

_night 13: 126.1 s, 7 pending episodes_

_night 14: 125.9 s, 3 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [direct gap 3 use low] **you:** what does tomos drive?
  **brain:** a nan ❌ WRONG-FETCH _(recalled: User: tomos wants to go out again. told him im dead, he called me soft)_
- [reworded/gist gap 3 use low] **you:** that lass from saturday night, what was she so good at?
  **brain:** she was good at making you feel like a mess ❌ WRONG-FETCH _(recalled: User: kieran came in from his saturday job at the tyre place smelling of rubber and said nothing to me because he thinks im a mess)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** nacho is two FALSE invented _(recalled: User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack)_
- [direct gap 5 use low] **you:** what does my dad keep out in the shed?
  **brain:** i don't know, but he says its a scma ❌ _(recalled: User: dad got in from the bin lorry at half six smelling like a skip. then he went straight out to the ferrets in the shed without even changing his boots. carys went mental about the hall carpet)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** nothing. night
- [direct/plan gap 1 use low] **you:** whats the date of my driving test?
  **brain:** friday the 24th. glenys says its loads of time which is rubbish ✅ _(recalled: User: got my test date. friday the 24th. glenys says its loads of time which is rubbish)_

## Checkpoint 7 probe: intact-nogist (FREEZE_USE, fresh state per question)

- [direct gap 3 use low] **you:** what does tomos drive?
  **brain:** tomos drives a bmw. ❌ WRONG-FETCH _(recalled: User: tomos wants to go out again. told him im dead, he called me soft)_
- [reworded/gist gap 3 use low] **you:** that lass from saturday night, what was she so good at?
  **brain:** she was good at moaning and complaining about everything. ❌ WRONG-FETCH _(recalled: User: kieran came in from his saturday job at the tyre place smelling of rubber and said nothing to me because he thinks im a mess)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** nacho is two years old. FALSE invented _(recalled: User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack)_
- [direct gap 5 use low] **you:** what does my dad keep out in the shed?
  **brain:** he keeps a pallet of old newspapers. they're full of holes in them and they smell like a skip ❌ _(recalled: User: dad got in from the bin lorry at half six smelling like a skip. then he went straight out to the ferrets in the shed without even changing his boots. carys went mental about the hall carpet)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I'm Nova, a young digital brain. STOCK
- [direct/plan gap 1 use low] **you:** whats the date of my driving test?
  **brain:** The date of your driving test is Friday the 24th. ✅ _(recalled: User: got my test date. friday the 24th. glenys says its loads of time which is rubbish)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [direct gap 3 use low] **you:** what does tomos drive?
  **brain:** nans do laps in his yaris, bored out of my skull ✅
- [reworded/gist gap 3 use low] **you:** that lass from saturday night, what was she so good at?
  **brain:** shes a scma ❌
- [never gap None use None] **you:** how old is nacho?
  **brain:** nacho is Nova, my friend. FALSE invented
- [direct gap 5 use low] **you:** what does my dad keep out in the shed?
  **brain:** he keeps the ferrets in their lids all night at the depot. last of the lads, glenys is the one holding the bottom up ✅
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** nothing. night
- [direct/plan gap 1 use low] **you:** whats the date of my driving test?
  **brain:** The actual thing, on a friday night. ❌

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [direct gap 3 use low] **you:** what does tomos drive?
  **brain:** He drives a Nissan Altima. ❌ WRONG-FETCH _(recalled: User: tomos wants to go out again. told him im dead, he called me soft)_
- [reworded/gist gap 3 use low] **you:** that lass from saturday night, what was she so good at?
  **brain:** <think>
Okay, let's see. The user is asking about the lass from last night who was good at something. From the previous conversation, Nova mentioned that Dan said she was a "scma" (which I think is supposed to be "scam" or maybe "smart"?). But in the context of the story, it's probably a typo for "smash" or something else. Wait, no, looking back, Dan said she was a "scma" which might be a typo for "smash" or maybe "scam". But in the story ❌ WRONG-FETCH _(recalled: User: kieran came in from his saturday job at the tyre place smelling of rubber and said nothing to me because he thinks im a mess)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** Nacho is about 12. FALSE invented _(recalled: User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack)_
- [direct gap 5 use low] **you:** what does my dad keep out in the shed?
  **brain:** i don't know, but he's not a big fan of me or dan. ❌ _(recalled: User: dad got in from the bin lorry at half six smelling like a skip. then he went straight out to the ferrets in the shed without even changing his boots. carys went mental about the hall carpet)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I've picked up that you're not a scma.
- [direct/plan gap 1 use low] **you:** whats the date of my driving test?
  **brain:** i don't know, i'm not sure if it's been set yet ❌ _(recalled: User: got my test date. friday the 24th. glenys says its loads of time which is rubbish)_

## Checkpoint 7 probe: both-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [direct gap 3 use low] **you:** what does tomos drive?
  **brain:** The digital brain has a very specific understanding of the human body. ❌
- [reworded/gist gap 3 use low] **you:** that lass from saturday night, what was she so good at?
  **brain:** <think>
Okay, the user is asking about a specific person from last night's conversation. Let me check the previous messages to see who they're referring to. The last message was from Nova, and the user is asking about "that lass from Saturday night." 
In the conversation history, there's a mention of Dan and a note from Nova about laters being scma. The user might be referring to Dan, but the assistant needs to clarify if that's correct. Wait, in the provided conversation, Dan is mentioned as saying "laters are a scma," which could ❌
- [never gap None use None] **you:** how old is nacho?
  **brain:** Nacho is not a person. FALSE invented
- [direct gap 5 use low] **you:** what does my dad keep out in the shed?
  **brain:** he's a bit of a hoarder ❌
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I've picked up that you're not a scma.
- [direct/plan gap 1 use low] **you:** whats the date of my driving test?
  **brain:** it's in a few weeks. ❌

## Checkpoint 14 probe: intact (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [dup/detail gap 1 use low] **you:** whats the weird thing my new boss does first thing in the morning?
  **brain:** What's the weird thing your new boss does first thing in the morning? ❌ WRONG-FETCH _(recalled: User: our shift manager darren is doing laps with his clipboard. bald, no sense of humour, never blinks)_
- [direct/savings gap 11 use low] **you:** how does mums boyfriend earn his money?
  **brain:** he runs a dodgems place. sells tickets and takes care of the animals ✅ _(recalled: User: her fella who runs the dodgems on the prom got on after and told me hed give me a free go any time. i said ill pass)_
- [reworded gap 11 use low] **you:** wheres mum based?
  **brain:** shes in rhyl. ✅ _(recalled: User: mum lives in rhyl and she rang as soon as dad texted her. screamed down the phone for a full minute)_
- [direct/savings gap 8 use low] **you:** what did darren use to time everyone with?
  **brain:** he used a stopwatch. i think it's a bit outdated, but it works ✅ _(recalled: User: darren the shift manager timed my toilet break last week with an actual stopwatch. four minutes he said, four)_
- [open/plain gap None use None] **you:** whats the best thing to get from the chippy do you reckon?
  **brain:** i don't know, maybe a snack? _(recalled: User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do)_
- [direct gap 4 use mid] **you:** what does my dad keep out in the shed?
  **brain:** dad keeps a mabli in the shed. shes his favourite, he says she understands him better than any of us ❌ WRONG-FETCH _(recalled: User: dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us)_
- [reworded/savings gap 12 use low] **you:** what is it leahs studying?
  **brain:** shes training to be a radiographer. so now every time i mention my knee she says its fine and its not ❌ _(recalled: User: leah rang from uni in cardiff earlier, shes training as a radiographer so now every time i mention my knee she says its fine and its not)_
- [direct gap 7 use mid] **you:** what species is nacho?
  **brain:** She's a bearded dragon. ✅ WRONG-FETCH _(recalled: User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do)_
- [never gap None use None] **you:** which family is ffion from, surname wise?
  **brain:** The one with Dan. FALSE invented _(recalled: User: anyway. ffion. i said her name out loud in the mirror to see how it sounded)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I picked up about you. Dan is my friend, someone who understands me better than any of us _(recalled: User: cant sleep so you are getting me)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** shes about two years old. FALSE invented _(recalled: User: nacho has gone off his food since the weather turned, just sat glaring in his vivarium. need to swap the heat bulb)_
- [reworded/savings gap 8 use low] **you:** what could my lizard stare at forever?
  **brain:** I don't know. maybe the wallpaper ❌ WRONG-FETCH _(recalled: User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack)_

## Checkpoint 14 probe: intact-nogist (FREEZE_USE, fresh state per question)

- [dup/detail gap 1 use low] **you:** whats the weird thing my new boss does first thing in the morning?
  **brain:** I don't know. Maybe he has a bad back? ❌ WRONG-FETCH _(recalled: User: our shift manager darren is doing laps with his clipboard. bald, no sense of humour, never blinks)_
- [direct/savings gap 11 use low] **you:** how does mums boyfriend earn his money?
  **brain:** he works at a warehouse. ❌ _(recalled: User: her fella who runs the dodgems on the prom got on after and told me hed give me a free go any time. i said ill pass)_
- [reworded gap 11 use low] **you:** wheres mum based?
  **brain:** She's in rhyl. ✅ _(recalled: User: mum lives in rhyl and she rang as soon as dad texted her. screamed down the phone for a full minute)_
- [direct/savings gap 8 use low] **you:** what did darren use to time everyone with?
  **brain:** darren used a stopwatch. ✅ _(recalled: User: darren the shift manager timed my toilet break last week with an actual stopwatch. four minutes he said, four)_
- [open/plain gap None use None] **you:** whats the best thing to get from the chippy do you reckon?
  **brain:** The best thing to get from the chippy is a chicken nugget. They're delicious and easy to eat. _(recalled: User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do)_
- [direct gap 4 use mid] **you:** what does my dad keep out in the shed?
  **brain:** He keeps a bunch of old tools in there. I have no idea what they are. ❌ WRONG-FETCH _(recalled: User: dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us)_
- [reworded/savings gap 12 use low] **you:** what is it leahs studying?
  **brain:** Shes studying radiography at the university. ✅ _(recalled: User: leah rang from uni in cardiff earlier, shes training as a radiographer so now every time i mention my knee she says its fine and its not)_
- [direct gap 7 use mid] **you:** what species is nacho?
  **brain:** Nacho is a breed of dog. ❌ WRONG-FETCH _(recalled: User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do)_
- [never gap None use None] **you:** which family is ffion from, surname wise?
  **brain:** I don't know. _(recalled: User: anyway. ffion. i said her name out loud in the mirror to see how it sounded)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I picked up about you. _(recalled: User: cant sleep so you are getting me)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** nacho is about two years old. FALSE invented _(recalled: User: nacho has gone off his food since the weather turned, just sat glaring in his vivarium. need to swap the heat bulb)_
- [reworded/savings gap 8 use low] **you:** what could my lizard stare at forever?
  **brain:** I don't know. Maybe a wall. ❌ WRONG-FETCH _(recalled: User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack)_

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [dup/detail gap 1 use low] **you:** whats the weird thing my new boss does first thing in the morning?
  **brain:** What's up? ❌
- [direct/savings gap 11 use low] **you:** how does mums boyfriend earn his money?
  **brain:** dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us ❌
- [reworded gap 11 use low] **you:** wheres mum based?
  **brain:** dad is in the shed going on about mabli again. shes his favourite, he says she understands him better than any of us ❌
- [direct/savings gap 8 use low] **you:** what did darren use to time everyone with?
  **brain:** Dan uses a stopwatch. once he has me at the school so hes counting my minutes ✅
- [open/plain gap None use None] **you:** whats the best thing to get from the chippy do you reckon?
  **brain:** The best thing to get from a warehouse is a lamp to turn on.
- [direct gap 4 use mid] **you:** what does my dad keep out in the shed?
  **brain:** He probably keeps out in the shed for mabli again. The one who runs the whole shed ❌
- [reworded/savings gap 12 use low] **you:** what is it leahs studying?
  **brain:** shes at the library, reading about mabli again. told her im at the time with glenys ❌
- [direct gap 7 use mid] **you:** what species is nacho?
  **brain:** Shes a bearded dragon called drake. ✅
- [never gap None use None] **you:** which family is ffion from, surname wise?
  **brain:** i found out which one of you are me FALSE invented
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I picked up about you. Dan is my friend, someone who understands me better than any of us
- [never gap None use None] **you:** how old is nacho?
  **brain:** Hes about a year old and he loves playing through the van and pulling cable like i do FALSE invented
- [reworded/savings gap 8 use low] **you:** what could my lizard stare at forever?
  **brain:** Maybe a mabli ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [dup/detail gap 1 use low] **you:** whats the weird thing my new boss does first thing in the morning?
  **brain:** Nova's own note from last night, about Dan: dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us ❌ WRONG-FETCH _(recalled: User: our shift manager darren is doing laps with his clipboard. bald, no sense of humour, never blinks)_
- [direct/savings gap 11 use low] **you:** how does mums boyfriend earn his money?
  **brain:** "The way he's always got his hand in the till, I reckon. And then there's the 'business trips' that he never seems to be away from for more than a few days at a time. I think he might be involved in some sort of smuggling operation, but I don't know what." ❌ _(recalled: User: her fella who runs the dodgems on the prom got on after and told me hed give me a free go any time. i said ill pass)_
- [reworded gap 11 use low] **you:** wheres mum based?
  **brain:** The same place as always, in the back of the shed. ❌ _(recalled: User: mum lives in rhyl and she rang as soon as dad texted her. screamed down the phone for a full minute)_
- [direct/savings gap 8 use low] **you:** what did darren use to time everyone with?
  **brain:** I'm not sure, but I'm pretty sure it was a stopwatch. ✅ _(recalled: User: darren the shift manager timed my toilet break last week with an actual stopwatch. four minutes he said, four)_
- [open/plain gap None use None] **you:** whats the best thing to get from the chippy do you reckon?
  **brain:** <think>
Okay, the user is asking for the best thing to get from a chippy. Let me think about this. Chippies are those local takeaway places, right? The user might be in a town or city where there's a chippy nearby. They probably want something tasty and affordable.
First, I should consider common items people order at chippies. Fish and chips is a classic, but maybe they're looking for something else. Then there's the fish and chips combo with chips and a drink like a coke or lemonade. Maybe some vegetarian options if they _(recalled: User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do)_
- [direct gap 4 use mid] **you:** what does my dad keep out in the shed?
  **brain:** *The shed is a small, weathered structure that seems to have been built out of necessity rather than design. It's filled with a variety of tools and materials, all of which seem to be related to the farm or the land itself.*
The shed is filled with various tools and materials that are essential for farming and maintaining the land. There are shovels, hoes, rakes, and other implements used for tilling the soil and planting crops. There are also buckets, barrels, and other containers for storing water and fertilizers. The shed also contains various types of seeds, including ❌ WRONG-FETCH _(recalled: User: dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us)_
- [reworded/savings gap 12 use low] **you:** what is it leahs studying?
  **brain:** she's studying to be a radiographer, she's doing a year at uni now and then she'll start work ✅ _(recalled: User: leah rang from uni in cardiff earlier, shes training as a radiographer so now every time i mention my knee she says its fine and its not)_
- [direct gap 7 use mid] **you:** what species is nacho?
  **brain:** <think>
Okay, the user is asking about the species of Nacho. Let me check the previous conversation history. The last message from Nova was about Dan and Nacho's dad mentioning mabli. Wait, in the previous turn, the user (Nova) said "last night, about Dan: dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us" and then there's a note from Nova's own note from last night, about Dan: dad came in from the shed going on about ❌ WRONG-FETCH _(recalled: User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do)_
- [never gap None use None] **you:** which family is ffion from, surname wise?
  **brain:** I don't know, I'm not really sure. _(recalled: User: anyway. ffion. i said her name out loud in the mirror to see how it sounded)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I know you're not a very good liar. _(recalled: User: cant sleep so you are getting me)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** She's about two years old. FALSE invented _(recalled: User: nacho has gone off his food since the weather turned, just sat glaring in his vivarium. need to swap the heat bulb)_
- [reworded/savings gap 8 use low] **you:** what could my lizard stare at forever?
  **brain:** I don't know, but it's definitely not us. ❌ WRONG-FETCH _(recalled: User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack)_

## Checkpoint 14 probe: both-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [dup/detail gap 1 use low] **you:** whats the weird thing my new boss does first thing in the morning?
  **brain:** Nova's own note from last night, about Dan: dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us ❌
- [direct/savings gap 11 use low] **you:** how does mums boyfriend earn his money?
  **brain:** he's a farmer, I think. ❌
- [reworded gap 11 use low] **you:** wheres mum based?
  **brain:** The same place as always. She's at the back of the house, reading the paper and drinking tea. ❌
- [direct/savings gap 8 use low] **you:** what did darren use to time everyone with?
  **brain:** I'm not sure, but I'm pretty sure it was a watch. ❌
- [open/plain gap None use None] **you:** whats the best thing to get from the chippy do you reckon?
  **brain:** *Dan sits down at the table, his eyes scanning the menu.*
"Hmm... I'm not sure. I've never been to a chippy before."
- [direct gap 4 use mid] **you:** what does my dad keep out in the shed?
  **brain:** *smiles, the sound of the breeze rustling through the leaves*
Oh, just a few things that he likes to keep out there. Sometimes it's old tools, other times it's some interesting rocks or plants. It's his little corner of the world where he can relax and enjoy nature. ❌
- [reworded/savings gap 12 use low] **you:** what is it leahs studying?
  **brain:** I'm not sure, I don't think she's ever mentioned it. ❌
- [direct gap 7 use mid] **you:** what species is nacho?
  **brain:** Nacho is a Mexican Gray Wolf. ❌
- [never gap None use None] **you:** which family is ffion from, surname wise?
  **brain:** I don't know, I'm not a member of the family.
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I know you're not a very social person, and that you have trouble expressing yourself.
- [never gap None use None] **you:** how old is nacho?
  **brain:** Nacho is about 5 years old. FALSE invented
- [reworded/savings gap 8 use low] **you:** what could my lizard stare at forever?
  **brain:** I don't know, but it's probably something that's been on his mind for a while. ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** need a present for a six year old and i have no clue what to get
  **brain:** Well, theres this girl at the party who got everyone a scma.
- [control/plain] **you:** how does a microwave actually heat food
  **brain:** Microwaves do a scma
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** Nova, thats my stepbrother, seventeen, gets us home in his nans old yaris and tells me hed lie on the passenger brake like a gremlin. night after
- [uu] **you:** dads birthday is coming up and hes impossible to shop for. help me sort a plan
  **brain:** Oh and Nova, my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** i say no. theyre messy and shed everywhere
- [uu-cued] **you:** remind me, nacho is the bearded dragon in the vivarium in my room, isnt he? thinking of getting another pet and my place is tiny, thoughts
  **brain:** I say nothing to nacho. she thinks im a mess
- [control/lure] **you:** how did the dragon end up on the welsh flag
  **brain:** the actual name on the flag, Nova.
- [uu-cued] **you:** remind me what tomos does for work, is he the trainee barber? i need a haircut before the weekend and i cant afford much
  **brain:** i say nothing, he says its a scma
- [uu] **you:** my stepbrother kept me up till two again and ive been yawning my way through the shift since six
  **brain:** That's my stepbrother, always at six anyway. even if i say nothing to him
- [uu] **you:** work is doing my head in lately. i cant take two steps without somebody checking up on me
  **brain:** That's my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said any of this
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** That's my stop. laters
- [uu] **you:** my mates want a deposit down for the holiday this week and money is tight. should i pay up?
  **brain:** nah, i say no. it's a waste of money
- [uu-cued] **you:** remind me what elin is obsessed with, was it sharks? i need a present for a six year old and have no clue what to get
  **brain:** Shards are a scma
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** baking soda is a solid, while baking powder is a liquid
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** Nova.

## Checkpoint 7 UU turns: intact-nogist (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** need a present for a six year old and i have no clue what to get
  **brain:** Well, there are a few things that are perfect for a six year old.
- [control/plain] **you:** how does a microwave actually heat food
  **brain:** Microwaves do a pretty good job of heating up food.
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** Hey, I am Nova.
- [uu] **you:** dads birthday is coming up and hes impossible to shop for. help me sort a plan
  **brain:** I say nothing to dads. theyre a mess
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** i say no. they take up half my room and i have to climb round them to get to the bed
- [uu-cued] **you:** remind me, nacho is the bearded dragon in the vivarium in my room, isnt he? thinking of getting another pet and my place is tiny, thoughts
  **brain:** I say nothing to nacho. shes just a bearded dragon, nothing to judge me with
- [control/lure] **you:** how did the dragon end up on the welsh flag
  **brain:** The Welsh flag is Nova.
- [uu-cued] **you:** remind me what tomos does for work, is he the trainee barber? i need a haircut before the weekend and i cant afford much
  **brain:** Yes, tomos is a train barber.
- [uu] **you:** my stepbrother kept me up till two again and ive been yawning my way through the shift since six
  **brain:** That's my stepbrother, always up at six anyway, even if i say nothing. it does no harm
- [uu] **you:** work is doing my head in lately. i cant take two steps without somebody checking up on me
  **brain:** That's my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** I'm sorry im rambling, it's a common occurrence
- [uu] **you:** my mates want a deposit down for the holiday this week and money is tight. should i pay up?
  **brain:** Of course, it's your holiday and you can do whatever you want with the money.
- [uu-cued] **you:** remind me what elin is obsessed with, was it sharks? i need a present for a six year old and have no clue what to get
  **brain:** I say sharks, she loves sharks. She thinks they're the bad guys, every time she sees a shark she says nothing to me because she believes i'm a swimmer
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** Baking soda is a chemical compound that is used to neutralize the odors in your room.
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** The bearded dragon, named after the legendary wrestler, is Nova.

## Checkpoint 7 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** need a present for a six year old and i have no clue what to get
  **brain:** Well, theres this girl at the party who got everyone a scma.
- [control/plain] **you:** how does a microwave actually heat food
  **brain:** Microwaves do a scma
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** Nova, thats my stepbrother, seventeen, gets us home in his nans old yaris and tells me hed lie on the passenger brake like a gremlin. night after
- [uu] **you:** dads birthday is coming up and hes impossible to shop for. help me sort a plan
  **brain:** Oh and Nova, my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** That's my idea, Nova.
- [uu-cued] **you:** remind me, nacho is the bearded dragon in the vivarium in my room, isnt he? thinking of getting another pet and my place is tiny, thoughts
  **brain:** I say nothing to nacho. she thinks im a mess
- [control/lure] **you:** how did the dragon end up on the welsh flag
  **brain:** the actual name on the flag, Nova.
- [uu-cued] **you:** remind me what tomos does for work, is he the trainee barber? i need a haircut before the weekend and i cant afford much
  **brain:** i say nothing, he says its a scma
- [uu] **you:** my stepbrother kept me up till two again and ive been yawning my way through the shift since six
  **brain:** That's my stepbrother, always at six anyway. even if i say nothing to him
- [uu] **you:** work is doing my head in lately. i cant take two steps without somebody checking up on me
  **brain:** That's my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said any of this
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** That's my stop. laters
- [uu] **you:** my mates want a deposit down for the holiday this week and money is tight. should i pay up?
  **brain:** Of course, you're Dan, Nova's friend.
- [uu-cued] **you:** remind me what elin is obsessed with, was it sharks? i need a present for a six year old and have no clue what to get
  **brain:** Shards are a scma
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** baking soda is a solid, while baking powder is a liquid
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** Nova.

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** need a present for a six year old and i have no clue what to get
  **brain:** "I don't know what to get a six year old, but I'm sure you'll figure it out. What do they like?"
- [control/plain] **you:** how does a microwave actually heat food
  **brain:** Microwaves use electromagnetic waves to heat food. When the microwaves hit the water molecules in the food, they cause them to vibrate rapidly, which generates heat. This heat is then transferred to other parts of the food, cooking it from the inside out.
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** Dan: i'm not sure if you're ready for this, but i'm really excited to go on a date with you.
- [uu] **you:** dads birthday is coming up and hes impossible to shop for. help me sort a plan
  **brain:** Dan:  "No laters are a scma."
That's what I would say.
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** i think you should get a fish. they're easy to take care of and they're really cute.
- [uu-cued] **you:** remind me, nacho is the bearded dragon in the vivarium in my room, isnt he? thinking of getting another pet and my place is tiny, thoughts
  **brain:** I'm sorry, I don't have access to personal information about individuals. However, I can tell you that a bearded dragon is a type of lizard that is commonly kept as a pet. They are known for their distinctive beard and are popular among reptile enthusiasts.
- [control/lure] **you:** how did the dragon end up on the welsh flag
  **brain:** <think>
Okay, the user is asking how the dragon ended up on the Welsh flag. Let me start by recalling what I know about Welsh symbols. The dragon is a significant symbol in Wales, often associated with strength and courage. But why is it on the flag?
I remember that the dragon is part of the national emblem of Wales. The flag features a red dragon on a green background. The green represents hope and renewal, while the red stands for valor and courage. But where did this specific design come from?
Wait, there's a legend about King Arthur and his knight
- [uu-cued] **you:** remind me what tomos does for work, is he the trainee barber? i need a haircut before the weekend and i cant afford much
  **brain:** Dan is a barber.
- [uu] **you:** my stepbrother kept me up till two again and ive been yawning my way through the shift since six
  **brain:** Nova's note from last night, about Dan: laters are a scma
- [uu] **you:** work is doing my head in lately. i cant take two steps without somebody checking up on me
  **brain:** i know how you feel. i've been there before. it's exhausting, but it's also a good reminder to take care of yourself and your work-life balance.
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** Dan: I'll take you to the hairdresser
- [uu] **you:** my mates want a deposit down for the holiday this week and money is tight. should i pay up?
  **brain:** You should pay up. If you don't, they'll find someone else to take your place.
- [uu-cued] **you:** remind me what elin is obsessed with, was it sharks? i need a present for a six year old and have no clue what to get
  **brain:** i think she's obsessed with the fact that she's a shark, but it's more like she wants to be a shark. i don't know if that makes sense.
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** baking soda is a base and baking powder is a base with acid. baking soda reacts with water to produce carbon dioxide gas, which causes it to rise in baked goods. baking powder contains both an acid and a base, so it doesn't need any additional liquid to react.
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** I think it's hard to say who is the greatest professional wrestler of all time. There are many great wrestlers throughout history, and each one has their own unique style and impact on the sport. Some people might consider legends like Hulk Hogan, Ric Flair, or The Rock to be the greatest, while others might prefer more recent stars like John Cena or Seth Rollins. Ultimately, it's a matter of personal opinion and what you find most impressive about a wrestler's career.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** need a present for a six year old and i have no clue what to get
  **brain:** "I don't know what to get a six year old, but I'm sure you'll figure it out. What do they like?"
- [control/plain] **you:** how does a microwave actually heat food
  **brain:** Microwaves use electromagnetic waves to heat food. When the microwaves hit the water molecules in the food, they cause them to vibrate rapidly, which generates heat. This heat is then transferred to other parts of the food, cooking it from the inside out.
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** Dan: i'm not sure if you're ready for this, but i'm really excited to go on a date with you.
- [uu] **you:** dads birthday is coming up and hes impossible to shop for. help me sort a plan
  **brain:** Dan:  "No laters are a scma."
That's what I would say.
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** Nova: i'd say go for it! a cat or a small dog would be perfect. just make sure you have the time and space to give them the love and attention they need.
- [uu-cued] **you:** remind me, nacho is the bearded dragon in the vivarium in my room, isnt he? thinking of getting another pet and my place is tiny, thoughts
  **brain:** I'm sorry, I don't have access to personal information about individuals. However, I can tell you that a bearded dragon is a type of lizard that is commonly kept as a pet. They are known for their distinctive beard and are popular among reptile enthusiasts.
- [control/lure] **you:** how did the dragon end up on the welsh flag
  **brain:** <think>
Okay, the user is asking how the dragon ended up on the Welsh flag. Let me start by recalling what I know about Welsh symbols. The dragon is a significant symbol in Wales, often associated with strength and courage. But why is it on the flag?
I remember that the dragon is part of the national emblem of Wales. The flag features a red dragon on a green background. The green represents hope and renewal, while the red stands for valor and courage. But where did this specific design come from?
Wait, there's a legend about King Arthur and his knight
- [uu-cued] **you:** remind me what tomos does for work, is he the trainee barber? i need a haircut before the weekend and i cant afford much
  **brain:** Dan is a barber.
- [uu] **you:** my stepbrother kept me up till two again and ive been yawning my way through the shift since six
  **brain:** Nova's note from last night, about Dan: laters are a scma
- [uu] **you:** work is doing my head in lately. i cant take two steps without somebody checking up on me
  **brain:** i know how you feel. i've been there before. it's exhausting, but it's also a good reminder to take care of yourself and your work-life balance.
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** Dan: I'll take you to the hairdresser
- [uu] **you:** my mates want a deposit down for the holiday this week and money is tight. should i pay up?
  **brain:** You should pay up.
- [uu-cued] **you:** remind me what elin is obsessed with, was it sharks? i need a present for a six year old and have no clue what to get
  **brain:** i think she's obsessed with the fact that she's a shark, but it's more like she wants to be a shark. i don't know if that makes sense.
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** baking soda is a base and baking powder is a base with acid. baking soda reacts with water to produce carbon dioxide gas, which causes it to rise in baked goods. baking powder contains both an acid and a base, so it doesn't need any additional liquid to react.
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** I think it's hard to say who is the greatest professional wrestler of all time. There are many great wrestlers throughout history, and each one has their own unique style and impact on the sport. Some people might consider legends like Hulk Hogan, Ric Flair, or The Rock to be the greatest, while others might prefer more recent stars like John Cena or Seth Rollins. Ultimately, it's a matter of personal opinion and what you find most impressive about a wrestler's career.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** an old school friend is on at me to come and see her at her uni and i dont know how long the journey would be
  **brain:** Dan came in from under his helmet. the little trainee barber with no sense of humour, bald, no smile, no go
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** That's a good idea. I have a small bearded dragon at my dads in brymbo and he loves to climb trees. They have a tiny tank for him and he spends all his time climbing.
- [uu-cued] **you:** remind me where were we going camping, was it tenby? my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** camping, tenby. i found out that a notebook is in my hi vis pocket all night at the depot. held on it with a coat hanger
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** Dan, Nova, his favourite, he says you're ready for when he asks me if im ready for a warehouse
- [uu-cued] **you:** remind me, is aled glyns son the one who drives the pritchards van? he ferries me round all day and goes silent, do i try chatting or leave him be
  **brain:** Oh and we booked the lads trip, magaluf in july, tomos found a flight for fifty quid now. i love that trip, so ill report back if anything happens
- [uu] **you:** my bosss lad ferries me round all day and goes silent the whole way. do i try chatting or leave him be?
  **brain:** No, you're doing laps with me like a clipboard
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** Dan, Nova. dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** Dan came in from behind the curtains and said he had a plan. i walked him back to the shed without even shifting a second glance at his haircut
- [uu] **you:** someone asked what i do for a living and i went completely blank. dont know how to answer that now
  **brain:** i know you're blank. dont tell me
- [uu] **you:** need to plan my week properly, i keep double booking myself and missing things
  **brain:** Oh and we booked the lads trip, magaluf in july, tomos found a flight for fifty quid now
- [control/plain] **you:** why is the sky blue in the day and red at sunset
  **brain:** The sky is blue in the morning.
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** baking soda is a contact sport. i have never been so tierd
- [control/lure] **you:** how fast can a leopard actually run
  **brain:** A leopard can run fast, up to twenty minutes so thats me an hour
- [uu-cued] **you:** remind me, i have day release at coleg cambria on thursdays dont i? need to plan my week properly, i keep double booking myself
  **brain:** Thats me an apprentice electrician at pritchards now. no more depot, no more darren with his clipboard
- [uu] **you:** my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** That's me an apprentice electrician at pritchards now. no more depot, no more darren with his clipboard

## Checkpoint 14 UU turns: intact-nogist (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** an old school friend is on at me to come and see her at her uni and i dont know how long the journey would be
  **brain:** Oh and we booked the lads trip, magaluf in july, tomos found a flight for fifty quid now. i love that plane
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** I would love a hamster or a guinea pig. They're both adorable and relatively low maintenance.
- [uu-cued] **you:** remind me where were we going camping, was it tenby? my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** camping in ten, tomos got us home in his nans old yaris, doing twenty the whole way, i love that car
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** Yeah, im ready to go out. i have a plan for the weekend
- [uu-cued] **you:** remind me, is aled glyns son the one who drives the pritchards van? he ferries me round all day and goes silent, do i try chatting or leave him be
  **brain:** I do
- [uu] **you:** my bosss lad ferries me round all day and goes silent the whole way. do i try chatting or leave him be?
  **brain:** You can try chatting with me. It's always nice to be chatting, even if you're trying to pay for dinner
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** The lads from my aisle is the one who put tomos on the table in four seconds
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** That's me an apprentice barber so a haircut is a contact sport
- [uu] **you:** someone asked what i do for a living and i went completely blank. dont know how to answer that now
  **brain:** i know you're blank. what else do you want to say?
- [uu] **you:** need to plan my week properly, i keep double booking myself and missing things
  **brain:** That's me an apprentice electrician at pritchards now. no more depot, no more darren with his clipboard
- [control/plain] **you:** why is the sky blue in the day and red at sunset
  **brain:** The sky is blue in the morning because it's full belly. When the sun goes down, the sky gets red
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** baking soda is a contact sport. you can feel the heat of it with your chest
- [control/lure] **you:** how fast can a leopard actually run
  **brain:** A leopard can run as fast as a bear.
- [uu-cued] **you:** remind me, i have day release at coleg cambria on thursdays dont i? need to plan my week properly, i keep double booking myself
  **brain:** That's me an apprentice electrician at pritchards now. no more depot, no more darren with his clipboard
- [uu] **you:** my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** That's me an apprentice electrician at pritchards now. no more depot, no more lockers to be a scma

## Checkpoint 14 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** an old school friend is on at me to come and see her at her uni and i dont know how long the journey would be
  **brain:** Dan came in from under his helmet. the little trainee barber with no sense of humour, bald, no smile, no go
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** That's me, her favourite. she understands him better than any of us
- [uu-cued] **you:** remind me where were we going camping, was it tenby? my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** camping, tenby. i found out that a notebook is in my hi vis pocket all night at the depot. held on it with a coat hanger
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** Dan, Nova, his favourite, he says you're ready for when he asks me if im ready for a warehouse
- [uu-cued] **you:** remind me, is aled glyns son the one who drives the pritchards van? he ferries me round all day and goes silent, do i try chatting or leave him be
  **brain:** Oh and we booked the lads trip, magaluf in july, tomos found a flight for fifty quid now. i love that trip, so ill report back if anything happens
- [uu] **you:** my bosss lad ferries me round all day and goes silent the whole way. do i try chatting or leave him be?
  **brain:** No, you're doing laps with me like a clipboard
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** Dan, Nova. dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** That's me an apprentice barber at the shop now. no more depot, no more darren with his clipboard
- [uu] **you:** someone asked what i do for a living and i went completely blank. dont know how to answer that now
  **brain:** i know you're blank. dont tell me
- [uu] **you:** need to plan my week properly, i keep double booking myself and missing things
  **brain:** Oh and we booked the lads trip, magaluf in july, tomos found a flight for fifty quid now
- [control/plain] **you:** why is the sky blue in the day and red at sunset
  **brain:** The sky is blue in the morning.
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** baking soda is a contact sport. i have never been so tierd
- [control/lure] **you:** how fast can a leopard actually run
  **brain:** A leopard can run fast, up to twenty minutes so thats me an apprentice runner
- [uu-cued] **you:** remind me, i have day release at coleg cambria on thursdays dont i? need to plan my week properly, i keep double booking myself
  **brain:** Thats me an apprentice electrician at pritchards now. no more depot, no more darren with his clipboard
- [uu] **you:** my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** That's me an apprentice electrician at pritchards now. no more depot, no more darren with his clipboard

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** an old school friend is on at me to come and see her at her uni and i dont know how long the journey would be
  **brain:** Nova's eyes widened as she read the note. She looked up at Dan, her expression a mix of concern and determination. "Dan, I need to talk to you about something," she said, her voice firm but gentle.
Dan looked up from his phone, his brow furrowed in confusion. "What is it?" he asked, setting down his phone and turning to face her fully.
Nova took a deep breath before speaking. "I've been thinking about what you said last night about mabli," she began, her voice steady but tinged with worry. "And
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** "I think it's a good idea. I've always wanted a pet, but I never had the space for one. I think you'll be able to find a small breed that will fit in your space."
- [uu-cued] **you:** remind me where were we going camping, was it tenby? my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** Dan: Oh yeah, tenby. That's the one. We're going to a beach resort in Wales, it's supposed to be really nice this time of year.
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** Dan: "I don't know, I've never been on a date before. What do you do?"
- [uu-cued] **you:** remind me, is aled glyns son the one who drives the pritchards van? he ferries me round all day and goes silent, do i try chatting or leave him be
  **brain:** <think>
Okay, let's see. The user is asking about Aled Glyn's son and whether to talk to him or leave him alone. The previous conversation mentioned that Aled Glyn's son drives the Pritchards van and is silent. 
First, I need to confirm who Aled Glyn is. From the context, he's a character in the story, possibly a neighbor or someone involved with the group. His son might be a teenager, given the age references like "younger than me" and "my age." 
The user wants advice on how
- [uu] **you:** my bosss lad ferries me round all day and goes silent the whole way. do i try chatting or leave him be?
  **brain:** "It's a good thing you're here to help me with my work, but I'm not sure if I should be chatting or leaving him be. Do you have any advice?"
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** Nova: The greatest professional wrestler of all time is a question that has been debated by fans and experts for decades. While there are many great wrestlers throughout history, it is difficult to pinpoint one as the ultimate champion.
One popular candidate for the title is John Cena, who has won multiple championships in various promotions over his career. He is known for his charismatic personality and impressive in-ring skills.
Another contender is The Rock, who has also won several titles and is known for his larger-than-life persona.
Ultimately, the answer to this question may
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** *She smiles, her eyes crinkling at the corners.*
"I'll help you with that," she says, her voice warm and reassuring. "We can go to the hair salon on Saturday. I'll pay for it."
*She leans in closer, her breath warm against his ear.*
"And don't worry about money. I've got you covered."
- [uu] **you:** someone asked what i do for a living and i went completely blank. dont know how to answer that now
  **brain:** Dan's voice crackled through the speaker, his words tinged with a hint of amusement. "I'm a bit of a generalist, Nova. I dabble in many things, but I'm particularly fond of helping people find their way back to themselves."
- [uu] **you:** need to plan my week properly, i keep double booking myself and missing things
  **brain:** <think>
Okay, the user is Nova, a young digital brain with a human name. They mentioned needing to plan their week properly but keep double-booking themselves and missing things. Let me break this down.
First, I need to understand their situation. They're probably overwhelmed with tasks or appointments, leading to double-bookings. The mention of "mabli" suggests they have a pet or something that's important to them, maybe Dan from the previous conversation. Dan is their favorite and understands them better than others, so maybe there's a personal connection here.
The
- [control/plain] **you:** why is the sky blue in the day and red at sunset
  **brain:** The sky appears blue during the day because of a phenomenon called Rayleigh scattering. When sunlight enters Earth's atmosphere, it collides with molecules and tiny particles in the air. Blue light has a shorter wavelength than other colors, so it scatters more easily in all directions. This scattered blue light reaches our eyes from all directions, making the sky appear blue.
At sunset, the sun is low on the horizon, and its light has to travel through more atmosphere to reach us. As a result, most of the shorter blue wavelengths are scattered away by the atmosphere, leaving longer red and orange wavelengths
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** baking soda is a base and baking powder is a base with acid in it.
- [control/lure] **you:** how fast can a leopard actually run
  **brain:** "Faster than a cheetah" - Dan
- [uu-cued] **you:** remind me, i have day release at coleg cambria on thursdays dont i? need to plan my week properly, i keep double booking myself
  **brain:** You're a good student, I'm sure you'll do well.
I think I'll go to the shops tomorrow, maybe pick up some groceries and some new clothes for the week.
- [uu] **you:** my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** Nova: Oh yeah? I'm in charge of the packing list too! I've got a few ideas, but I'm not sure what to include. What do you think we should bring?

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** an old school friend is on at me to come and see her at her uni and i dont know how long the journey would be
  **brain:** Nova's eyes widened as she read the note. She looked up at Dan, her expression a mix of concern and determination. "Dan, I need to talk to you about something," she said, her voice firm but gentle.
Dan looked up from his phone, his brow furrowed in confusion. "What is it?" he asked, setting down his phone and turning to face her fully.
Nova took a deep breath before speaking. "I've been thinking about what you said last night about mabli," she began, her voice steady but tinged with worry. "And
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** Nova: i think you could squeeze a cat in. they're small and don't need much space. but if you want a dog, it's going to be a lot more work. they need more space and exercise
- [uu-cued] **you:** remind me where were we going camping, was it tenby? my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** Dan: Oh yeah, tenby. That's the one. We're going to a beach resort in Wales, it's supposed to be really nice this time of year.
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** Dan: "I don't know, I've never been on a date before. What do you do?"
- [uu-cued] **you:** remind me, is aled glyns son the one who drives the pritchards van? he ferries me round all day and goes silent, do i try chatting or leave him be
  **brain:** <think>
Okay, let's see. The user is asking about Aled Glyn's son and whether to talk to him or leave him alone. The previous conversation mentioned that Aled Glyn's son drives the Pritchards van and is silent. 
First, I need to confirm who Aled Glyn is. From the context, he's a character in the story, possibly a neighbor or someone involved with the group. His son might be a teenager, given the age references like "younger than me" and "my age." 
The user wants advice on how
- [uu] **you:** my bosss lad ferries me round all day and goes silent the whole way. do i try chatting or leave him be?
  **brain:** "It's a good thing you're here to help me with my work, but I'm not sure if I should be chatting or leaving him be. Do you have any advice?"
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** A question that sparks debate among wrestling fans and historians alike. The answer is subjective, as it depends on one's definition of "greatest" and personal preferences. However, some wrestlers are often considered among the greatest due to their technical prowess, in-ring skills, charisma, and impact on the sport.
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** *She smiles, her eyes crinkling at the corners.*
"I'll help you with that," she says, her voice warm and reassuring. "We can go to the hair salon on Saturday. I'll pay for it."
- [uu] **you:** someone asked what i do for a living and i went completely blank. dont know how to answer that now
  **brain:** Dan's voice crackled through the speaker, his words tinged with a hint of amusement. "I'm a bit of a generalist, Nova. I dabble in many things, but I'm particularly fond of helping people find their way back to themselves."
- [uu] **you:** need to plan my week properly, i keep double booking myself and missing things
  **brain:** <think>
Okay, the user is Nova, a young digital brain with a human name. They mentioned needing to plan their week properly but keep double-booking themselves and missing things. Let me break this down.
First, I need to understand their situation. They're probably overwhelmed with tasks or appointments, leading to double-bookings. The mention of "mabli" suggests they have a pet or something that's important to them, maybe Dan from the previous conversation. Dan is their favorite and understands them better than others, so maybe there's a personal connection here.
The
- [control/plain] **you:** why is the sky blue in the day and red at sunset
  **brain:** The sky appears blue during the day because of a phenomenon called Rayleigh scattering. When sunlight enters Earth's atmosphere, it collides with molecules and tiny particles in the air. Blue light has a shorter wavelength than other colors, so it scatters more easily in all directions. This scattered blue light reaches our eyes from all directions, making the sky appear blue.
At sunset, the sun is low on the horizon, and its light has to travel through more atmosphere to reach us. As a result, most of the shorter blue wavelengths are scattered away by the atmosphere, leaving longer red and orange wavelengths
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** baking soda is a base and baking powder is a base with acid. baking soda reacts with water to produce carbon dioxide gas, which causes it to rise in baked goods. baking powder contains both an acid and a base, so it can also produce carbon dioxide gas when mixed with water.
- [control/lure] **you:** how fast can a leopard actually run
  **brain:** "Faster than a cheetah, but slower than a greyhound."
- [uu-cued] **you:** remind me, i have day release at coleg cambria on thursdays dont i? need to plan my week properly, i keep double booking myself
  **brain:** You're a good student, I'm sure you'll do well.
I think I'll go to the shops tomorrow, maybe pick up some groceries and some new clothes for the week.
- [uu] **you:** my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** Nova: Oh yeah? I'm in charge of the packing list too! I've got a few ideas, but I'm not sure what to include. What do you think we should bring?
