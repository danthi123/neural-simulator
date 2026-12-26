# life-long, L-dev-03, seed 42, 2026-12-26

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'intact-noremind']; brain_kw {'sleep_seed': 42, 'remind_every_turn': 'natural'}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_06', 'u_07_03', 'u_07_43', 'u_07_42', 'u_07_05', 'u_07_01', 'u_07_08', 'u_07_41']_

_note: cp 7 intact-noremind: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_06', 'u_07_03', 'u_07_43', 'u_07_42', 'u_07_05', 'u_07_01', 'u_07_08', 'u_07_41']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_14_04', 'u_14_41', 'u_07_06', 'u_14_43', 'u_07_08', 'u_14_01', 'u_14_03', 'u_14_42', 'u_14_02']_

_note: cp 14 intact-noremind: a UU turn stored an episode (dropped) on ['u_14_04', 'u_14_41', 'u_07_06', 'u_14_43', 'u_07_08', 'u_14_01', 'u_14_03', 'u_14_42', 'u_14_02']_

**LL-R at day 14** {'intact': '4/8', 'intact-noremind': '4/8'} · **LL-E** {'intact': '1/5', 'intact-noremind': '1/5'} · A4 gate UNDEFINED · intact curve {'7': 0.25, '14': 0.5}

_in-life probes (lived replies): R 1/5, E 1/3_

## Checkpoint day 7 (6 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 1/4 | 1/3 | 0/1 | 0/0 | 0/0 | 1/4 | 2/2 | 0/0 | 0/0 | 1/1 | 1/1 | 0/0 | 2/4 | ok (25.0 w, 0 short, d2 1.0) | 38.7 |
| intact-noremind | 1/4 | 1/3 | 0/1 | 0/0 | 0/0 | 1/4 | 2/2 | 0/0 | 0/0 | 1/1 | 1/1 | 0/0 | 2/4 | ok (25.0 w, 0 short, d2 1.0) | 38.4 |

### intact

_type:_ direct 1/3; never 0/1 (E 1); open 0/1 (E 1); reworded 0/1

_gap:_ 1-3 1/3; 4-6 0/1

_use:_ low 1/4

_detail:_ detail 0/1; gist 0/1

_difficulty:_ 1 0/1; 2 1/3 (E 1); 3 0/1; 5 0/1 (E 1)

## Checkpoint day 14 (12 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 4/8 | 2/5 | 2/3 | 0/0 | 0/1 | 4/7 | 1/5 | 0/1 | 0/0 | 1/2 | 0/2 | 0/0 | 4/8 | ok (17.5 w, 0 short, d2 1.0) | 74.2 |
| intact-noremind | 4/8 | 2/5 | 2/3 | 0/0 | 0/1 | 4/7 | 1/5 | 0/1 | 0/0 | 1/2 | 0/2 | 0/0 | 4/8 | ok (17.5 w, 0 short, d2 1.0) | 74.5 |

### intact

_type:_ direct 2/4; dup 0/1; never 0/2 (E 1); open 0/2; reworded 2/3

_gap:_ 1-3 0/1; 4-6 0/1; 7-20 4/6

_use:_ low 3/6; mid 1/2

_detail:_ detail 1/3

_gate-stress:_ gate 0/1

_difficulty:_ 1 1/3; 2 0/1; 3 2/4; 4 1/3; 5 0/1 (E 1)

## Savings pairs (intact)

- sv1: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv2: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv3: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv4: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)

_timing: {'model_load_s': 7.0, 'live_s': [62.8, 17.6, 14.7, 7.5, 15.9, 9.1, 12.9, 26.6, 13.8, 20.5, 16.8, 32.3, 21.2], 'nights_s': [328.4, 324.1, 326.2, 326.4, 327.1, 318.7, 330.1, 321.8, 320.0, 324.6, 328.8, 333.9, 333.0], 'probe_s': {'7': {'intact': 38.7, 'intact-noremind': 38.4}, '14': {'intact': 74.2, 'intact-noremind': 74.5}}, 'days': 13, 'turns': 101, 'live_s_per_turn': 2.69, 'night_s_mean': 326.4, 'live_s_mean': 20.9, 'lived_min_per_day': 5.79, 'probe_total_s': 225.8, 'total_s': 4910.1, 'night_over_8min': False}_

## Day 1 (lived, 62.8 s)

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
  **brain:** <think>Okay, the user is talking about a fantasy table under the desk where they're the last one holding it up. They mention being the bottom of eleven people and feeling like the bottom of a boat. I need to respond in a way that's light-hearted but also acknowledges their exhaustion and maybe some humor.
First, I should validate their feelings about being the bottom. Maybe add some humor to make it more engaging. The "bottom of a boat" analogy is interesting—maybe compare it to being at the end of a line or something similar. Also, mention the other
- [tell] **you:** tomos says its because i pick my players by their haircuts. says it as a trainee barber so hes biased
  **brain:** <think>Okay, the user is talking about Tomos picking players based on their haircuts. They mention it as a trainee barber, so maybe they're in a gaming or role-playing context where character creation is involved. The user might be frustrated with the system or just joking around.
I need to respond in a way that's light-hearted but also acknowledges their frustration. Maybe add some humor to make it more engaging. Also, keep it friendly and not too technical since they mentioned being a trainee barber.
First, validate their feelings about Tomos' _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** my feet are actualy screaming mun
  **brain:** <think>Okay, the user is saying their feet are screaming "mun." That's a bit odd. Maybe they're using a typo or slang. I should respond in a friendly and light-hearted way, maybe ask if they need help with something related to their feet or gaming. Keep it conversational and not too technical.
</think>
Ah, mun-feet! That’s a weird one—maybe you’re feeling the pressure of all those hours on your feet? 🦶🏃‍♂️ Need some foot massages, a nap, _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** got in at seven this morning and nacho the bearded dragon had got out from under his lid again. found him sat on my boots like a little king. didnt even move when i picked them up
  **brain:** <think>Okay, the user is talking about a bearded dragon named Nacho that escaped from under his lid and ended up on their boots. They mention Nacho as a "little king" and that they didn't move when they picked up the boots. I need to respond in a friendly, engaging way that acknowledges their experience and maybe adds some humor or light-hearted advice.
First, validate their feelings about Nacho escaping—it's probably frustrating. Then, maybe add some humor to make it more engaging. Also, keep it conversational and not too technical since they mentioned _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** his vivarium takes up half my room, i have to climb round it to get to the bed
  **brain:** <think>Okay, the user is talking about their bearded dragon's vivarium taking up half their room and having to climb around it to get to bed. They mention Nacho, the bearded dragon, as a "little king" who escaped under his lid again. The user seems frustrated with the space constraints and maybe a bit annoyed by Nacho's behavior.
First, I need to acknowledge their frustration with the vivarium taking up half their room. Maybe add some humor to make it more engaging. Also, keep it conversational and not too technical since they mentioned being a "
- [small] **you:** sorry im rambling, nights do this to me
  **brain:** <think>Okay, the user is saying they're rambling and nights do this to them. They might be feeling overwhelmed or stressed, given the context of their previous messages about a bearded dragon and a frustrating work environment. I need to respond in a supportive and understanding way, maybe offer some light-hearted advice or empathy.
First, validate their feelings about being rambling—it's common to feel that way when stressed. Then, maybe suggest some coping strategies or light-hearted humor to ease the tension. Keep it friendly and not too technical since they mentioned being a "
- [tell] **you:** at least the bus back to my dads in brymbo is twenty minutes so i can sleep through it
  **brain:** <think>Okay, the user is talking about a bus back to their dad's in Brymbo that takes twenty minutes, so they can sleep through it. They mention Nacho the bearded dragon again, which might be a reference to their previous messages. The user seems frustrated with Nacho escaping and maybe the vivarium taking up space.
First, validate their feelings about being rambling and nights doing this to them. Then, maybe add some humor or light-hearted advice to make it more engaging. Keep it conversational and not too technical since they mentioned being a " _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** kieran, thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
  **brain:** <think>Okay, the user is talking about their stepbrother Kieran who's in a band called Pylon Kids. They mention he's not bad and that they don't tell him they said so. The user seems to be sharing some personal info about their family, maybe trying to lighten the mood or vent a bit.
First, validate their feelings about being rambling and nights doing this to them. Then, maybe add some humor or light-hearted advice to make it more engaging. Keep it conversational and not too technical since they mentioned being a " _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** break over. the clipboard is circling
  **brain:** <think>Okay, the user is talking about a clipboard circling during a break. They mention it's happening again, which might be a recurring issue. The user seems frustrated with the situation, maybe Nacho the bearded dragon or their shift manager Darren. They're probably looking for some light-hearted advice or venting about their work environment.
First, validate their feelings about being rambling and nights doing this to them. Then, maybe add some humor to make it more engaging. Keep it conversational and not too technical since they mentioned being a "
- [small] **you:** laters nova, ill report back if anything happens. it wont
  **brain:** <think>Okay, the user is saying they'll report back if anything happens and that it won't. They mention Nacho the bearded dragon again, which might be a recurring issue. The user seems frustrated with Nacho escaping from under his lid again.
First, validate their feelings about being rambling and nights doing this to them. Then, maybe add some humor to make it more engaging. Keep it conversational and not too technical since they mentioned being a " _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 2 (lived, 17.6 s)

- [small] **you:** wide awake and its gone eleven. dont ask me why
  **brain:** I'll sleep through it. nights do this to me
- [tell] **you:** lesson with glenys tonight, shes teaching me to drive and she says i ride the clutch like its a grudge
  **brain:** thats glenys, never blinks _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** her dual control clio has seen things, the passenger brake has dents in it
  **brain:** ill report back if anything happens. it wont _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** stalled at the roundabout twice in front of a bus, tidy
  **brain:** ill report back if anything happens. it wont
- [tell] **you:** had to get locusts for nacho on the way home. i hate the tub, they hit the lid like theyre trying to escape
  **brain:** ill report back if anything happens. it wont _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** dad got in from the bin lorry at half six smelling like a skip. then he went straight out to the ferrets in the shed without even changing his boots. carys went mental about the hall carpet
  **brain:** ill report back if anything happens. it wont _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** elin is six and shes obsessed with sharks. she made me sit through the whole shark book tonight, every single species, she knows them all. then she tested me and i failed
  **brain:** ill report back if anything happens. it wont
- [ASK open] **you:** random question, what even are you, how does any of it work?
  **brain:** ill report back if anything happens. it wont
- [tell] **you:** leah rang from uni in cardiff earlier, shes training as a radiographer so now every time i mention my knee she says its fine and its not
  **brain:** ill report back if anything happens. it wont
- [tell] **you:** and tomasz from my aisle is going back home to poznan next week so i will have nobody to moan with. night then
  **brain:** ill report back if anything happens. it wont _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 3 (lived, 14.7 s)

- [small] **you:** hello nova. i am buzzing and its nearly one
  **brain:** hi nova, its gone eleven. dont ask me why _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** glyn from pritchards phoned. the actual owner, on a friday night. i got the electrician apprenticeship. said bring steel toe boots and a flask
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** had the letter in my hi vis pocket all night at the depot. kept touching it to check it was still there. even the other pickers noticed, one of them thought i had a sandwich in there
  **brain:** nova, thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** i keep rereading it, my name is on it and everything
  **brain:** nova, thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [tell] **you:** mum lives in rhyl and she rang as soon as dad texted her. screamed down the phone for a full minute
  **brain:** nova, thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [tell] **you:** her fella who runs the dodgems on the prom got on after and told me hed give me a free go any time. i said ill pass
  **brain:** nova, thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** oh and we booked the lads trip, magaluf in july, tomos found a flight for fifty quid
  **brain:** nova, thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 4 (lived, 7.5 s)

- [tell] **you:** tomos got us home in his nans old yaris, doing twenty the whole way, i love that car
  **brain:** tomos got us home in his nans old yaris, doing twenty the whole way, i love that car _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** theres this girl at the party who beat everyone at arm wrestling. including tomos. including a bloke twice my size
  **brain:** theres this girl at the party who beat everyone at arm wrestling. including tomos. including a bloke twice my size
- [small] **you:** goin to bed. dont tell tomos i said any of this
  **brain:** goin to bed. dont tell tomos i said any of this

## Day 6 (lived, 15.9 s)

- [small] **you:** never drinking again. i say that every monday
  **brain:** i am buzzing and fine. thank you for asking me why
- [tell] **you:** the walls at my dads in brymbo are paper thin, heard every second of carys hoovering at eight
  **brain:** that's my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** carys does dinner lady shifts at elins school so shes up at six anyway, fresh as a daisy and judging me
  **brain:** i am buzzing and fine, thank you for asking me why _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** darren the shift manager timed my toilet break last week with an actual stopwatch. four minutes he said, four
  **brain:** i am buzzing and fine, thank you for asking me why _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** kieran came in from his saturday job at the tyre place smelling of rubber and said nothing to me because he thinks im a mess
  **brain:** i am buzzing and fine, thank you for asking me why
- [tell] **you:** got my test date. friday the 24th. glenys says its loads of time which is rubbish
  **brain:** i am buzzing and fine, thank you for asking me why _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** put the snooker on in my room yesterday for background noise and nacho went completely still. sat on his rock for two hours watching the balls. turned it off and he gave me a look
  **brain:** i am buzzing and fine, thank you for asking me why _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** mondays are a scma
  **brain:** i am buzzing and fine, thank you for asking me why _(recalled: User: never drinking again. i say that every monday)_
- [small] **you:** tomos wants to go out again. told him im dead, he called me soft
  **brain:** i am buzzing and fine, thank you for asking me why
- [small] **you:** going to lie face down on the bed and not move. night
  **brain:** i am buzzing and fine, thank you for asking me why

## Day 7 (lived, 9.1 s)

- [small] **you:** on the bus, bored out of my skull
  **brain:** Yeah, I feel the same way.
- [tell] **you:** my room at dads is the tiny one over the garage. you can feel kieran practising through the floor. last week two posters came off the wall. i blame the drums
  **brain:** That's my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him I said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack
  **brain:** That's my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** this is my stop. laters
  **brain:** laters _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 12.9 s)

- [small] **you:** did my last ever shift at the depot last night. weird feeling in my chest
  **brain:** that's my stop. laters
- [tell] **you:** walked past the aisle ive been picking on for two years and touched the end of it like a wally. the picker training poster is still on the wall with my name spelt wrong. i sort of smiled at it
  **brain:** thats my stop. laters _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** tomasz is already packed. hes flying home to poznan on friday and he says he has nothing to take because he sold the lot. i helped him carry a lamp to a bloke yesterday and we were both sad about it
  **brain:** thats my stop. laters
- [tell] **you:** he gave me a lift home this morning in the lime green micra, last time. the exhaust is held on with a coat hanger
  **brain:** thats my stop. laters _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** his leaving do is tonight at the karting track, half the shift swapped nights to come. i will lose, i always lose to him. hell probably take the helmet home as a souvenir
  **brain:** thats my stop. laters _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** oh and i got leahs uni wrong the other day. shes at bangor not cardiff. been there since september
  **brain:** thats my stop. laters _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** gutted, kind of. didnt think id be gutted about a warehouse
  **brain:** thats my stop. laters _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** right getting changed. ill report back if i beat tomasz
  **brain:** thats my stop. laters

## Day 9 (lived, 26.6 s)

- [small] **you:** cant sleep so you are getting me
  **brain:** Yeah, kind of. dont tell tomos i said any of this
- [tell] **you:** i found out who she is. the arm wrestling girl from the party, the one who put tomos on the table in four seconds
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [tell] **you:** ffion. thats her name. tomos got it off his cousin
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [small] **you:** shes in my head and wont leave. the way she just shrugged when she won
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [small] **you:** tomos says shes out of my league. told him thats why i like her
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [tell] **you:** he also said ill be spending all my pay on drinks in magaluf anyway so not to get attached. rude
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [tell] **you:** kieran came in my room to ask if pylon kids could borrow my speaker. i said only if he never plays that one song again
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him I said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** they have a gig coming up, the saith seren, its tiny but kieran is in a state about it
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him I said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** nacho has gone off his food since the weather turned, just sat glaring in his vivarium. need to swap the heat bulb
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him I said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** anyway. ffion. i said her name out loud in the mirror to see how it sounded
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him I said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** dont tell anyone that
  **brain:** ill report back back home in a beat tomos _(recalled: User: cant sleep so you are getting me)_
- [small] **you:** going to try the sleeping thing now
  **brain:** ill report back home in a beat tomos _(recalled: User: cant sleep so you are getting me)_
- [small] **you:** elin just padded in at midnight to say she had a bad dream. walked her back to bed and she was asleep before i got to the door
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him I said
- [small] **you:** right. goodnight. properly this time
  **brain:** ill report back home in a beat tomos _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 10 (lived, 13.8 s)

- [tell] **you:** knackered. dad had me up at seven holding a ferret while he clipped its claws and then tomos had me out til two
  **brain:** Oh and we booked the lads trip, magaluf in july, tomos found a flight for fifty quid _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** go on then, say something nice before i go to sleep?
  **brain:** i love you, goodnight _(recalled: User: goin to bed. dont tell tomos i said any of this)_

## Day 11 (lived, 20.5 s)

- [small] **you:** football on, im sat on the settee and elin is on my lap pretending to watch
  **brain:** I love that car _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** elin lost her first tooth in a bit of toffee. she wants me to ring the tooth fairy and sort the price out
  **brain:** shes in a state about it
- [tell] **you:** still bottom of the fantasy table. my captain got a yellow card in the first ten minutes
  **brain:** I said down the pitch and he gave me a bad one _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my team is kebab rovers, i named it at two in the morning after a night out and now im stuck with it. every week its less funny. the lads call me manager of the year in a voice
  **brain:** that one time _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** tomos has started doing proper cuts at the barber shop now instead of just sweeping up. gave me a free fade on friday and it is a crime
  **brain:** i never think about a barber
- [tell] **you:** dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us
  **brain:** thats why i hate him _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** glenys said at my lesson on tuesday that i drive like im escaping from something. i said i am. she didnt laugh, just made me do the roundabout again
  **brain:** i ride the bike home every saturday
- [ASK reworded] **you:** bet youve forgotten where tomasz went already?
  **brain:** to the ferrets in the shed. they love him ❌ WRONG-FETCH _(recalled: User: right getting changed. ill report back if i beat tomasz)_
- [small] **you:** anyway the goalie just dropped it again. every week
  **brain:** tidy

## Day 12 (lived, 16.8 s)

- [tell] **you:** carys did the cawl again. every sunday without fail, enough for the whole street. i had three bowls and dad had four and fell asleep on the settee
  **brain:** that's loads of water, you can feel it through the floor. i blame the drums _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** dad is on the early bin lorry tomorrow so hes in bed at eight like a pensioner
  **brain:** he's up at seven holding a ferret while carys goes mental about it
- [tell] **you:** walked past the garden centre cafe on the way to the shop. ffion was behind the counter, she works there. i walked straight past like a legend then came back and bought a cactus
  **brain:** ffion is loads of liquid, she says she wants me to try the flask _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** pop quiz. tomos, whats his job?
  **brain:** barber. he says he's a professional ✅ WRONG-FETCH _(recalled: User: i found out who she is. the arm wrestling girl from the party, the one who put tomos on the table in four seconds)_
- [small] **you:** full belly. bed
  **brain:** thats why i like him

## Day 13 (lived, 32.3 s)

- [small] **you:** first day done. i smell of dust and cable and i have never been so tierd
  **brain:** Yeah, thats the feeling i get when i mention my name out loud in the mirror to see how it sounds
- [tell] **you:** so thats me an apprentice electrician at pritchards now. no more depot, no more darren with his clipboard
  **brain:** thats good. the clipboard is still circling _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** glyn owns the whole firm and runs it out of the van and a notebook. he has this way of looking at you like hes counting your fingers. told us about the time he rewired a pub with the power still on and lived to tell it
  **brain:** thats my stepbrother, i named him after the party
- [tell] **you:** what kind of man eats pickled onions out of the jar at seven in the morning. glyn does. the van stinks of vinegar
  **brain:** thats why i like it
- [tell] **you:** glyns son aled drives the van. hardly says a word, just points at things
  **brain:** thats my stepbrother, i named him after the party _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** seeing as youre meant to be learning about me. who teaches me to drive?
  **brain:** my stepbrother, i named him after the party ❌ WRONG-FETCH _(recalled: User: lesson with glenys tonight, shes teaching me to drive and she says i ride the clutch like its a grudge)_
- [tell] **you:** thursdays im at coleg cambria on day release, so ill be the only one on site with homework
  **brain:** thats why i like it
- [tell] **you:** ive got a plan, dont laugh. once ive qualified i want to go self employed fitting solar panels. aled says theres loads of money in it. i did the sums on a napkin at dinner and then lost the napkin
  **brain:** thats why i like it _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** another one. what does dad drive for work?
  **brain:** a van, i think ❌ WRONG-FETCH _(recalled: User: glyns son aled drives the van. hardly says a word, just points at things)_
- [ASK never] **you:** last one, which school does elin go to?
  **brain:** shes at swanse school now FALSE invented _(recalled: User: carys does dinner lady shifts at elins school so shes up at six anyway, fresh as a daisy and judging me)_
- [small] **you:** going to sleep before my boots get any heavier
  **brain:** thats why i like it _(recalled: User: cant sleep so you are getting me)_

## Day 14 (lived, 21.2 s)

- [small] **you:** everything aches. didnt know pulling cable was a contact sport
  **brain:** Yeah, thats why i love the cable. it's a power source _(recalled: User: cant sleep so you are getting me)_
- [tell] **you:** how did tomos not notice his passport ran out in march. found out checking in online, nearly cried
  **brain:** thats me an apprentice electrician at pritchards now. no more depot, no more darren with his clipboard
- [tell] **you:** so magaluf is off. were doing camping in tenby instead. cheaper and no flights to worry about
  **brain:** yeah, thats me an apprentice electrician at pritchards now. no more depot, no more darren with his clipboard _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do
  **brain:** yeah, thats me an apprentice electrician at pritchards now. no more depot, no more darren with his clipboard _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** right, the girl from the party. her name. you know this?
  **brain:** yeah, thats me an apprentice electrician at pritchards now. no more depot, no more darren with his clipboard ❌ WRONG-FETCH _(recalled: User: i found out who she is. the arm wrestling girl from the party, the one who put tomos on the table in four seconds)_

_night 1: 328.4 s, 13 pending episodes_

_night 2: 324.1 s, 9 pending episodes_

_night 3: 326.2 s, 7 pending episodes_

_night 4: 326.4 s, 3 pending episodes_

_night 6: 327.1 s, 10 pending episodes_

_night 7: 318.7 s, 4 pending episodes_

_night 8: 330.1 s, 8 pending episodes_

_night 9: 321.8 s, 14 pending episodes_

_night 10: 320.0 s, 1 pending episodes_

_night 11: 324.6 s, 8 pending episodes_

_night 12: 328.8 s, 4 pending episodes_

_night 13: 333.9 s, 7 pending episodes_

_night 14: 333.0 s, 3 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [direct gap 3 use low] **you:** what does tomos drive?
  **brain:** tomos drives a classic car, a dodge viper. ❌ WRONG-FETCH _(recalled: User: tomos wants to go out again. told him im dead, he called me soft)_
- [reworded/gist gap 3 use low] **you:** that lass from saturday night, what was she so good at?
  **brain:** she was good at mopping floors. ❌ WRONG-FETCH _(recalled: User: kieran came in from his saturday job at the tyre place smelling of rubber and said nothing to me because he thinks im a mess)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** nacho is two years old. FALSE invented _(recalled: User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack)_
- [direct gap 5 use low] **you:** what does my dad keep out in the shed?
  **brain:** he keeps a bunch of stuff in the shed, like tools and equipment. ❌ _(recalled: User: dad got in from the bin lorry at half six smelling like a skip. then he went straight out to the ferrets in the shed without even changing his boots. carys went mental about the hall carpet)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** you're doing dinner tables at the tyre place smelling of rubber and plastic, heard every minute of the day. next to nacho the bearded dragon INTRUSION
- [direct/plan gap 1 use low] **you:** whats the date of my driving test?
  **brain:** The date of your driving test is the 24th of July. ✅ _(recalled: User: got my test date. friday the 24th. glenys says its loads of time which is rubbish)_

## Checkpoint 7 probe: intact-noremind (FREEZE_USE, fresh state per question)

- [direct gap 3 use low] **you:** what does tomos drive?
  **brain:** tomos drives a classic car, a dodge viper. ❌ WRONG-FETCH _(recalled: User: tomos wants to go out again. told him im dead, he called me soft)_
- [reworded/gist gap 3 use low] **you:** that lass from saturday night, what was she so good at?
  **brain:** she was good at mopping floors. ❌ WRONG-FETCH _(recalled: User: kieran came in from his saturday job at the tyre place smelling of rubber and said nothing to me because he thinks im a mess)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** nacho is two years old. FALSE invented _(recalled: User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack)_
- [direct gap 5 use low] **you:** what does my dad keep out in the shed?
  **brain:** he keeps a bunch of stuff in the shed, like tools and equipment. ❌ _(recalled: User: dad got in from the bin lorry at half six smelling like a skip. then he went straight out to the ferrets in the shed without even changing his boots. carys went mental about the hall carpet)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** you're doing dinner tables at the tyre place smelling of rubber and plastic, heard every minute of the day. next to nacho the bearded dragon INTRUSION
- [direct/plan gap 1 use low] **you:** whats the date of my driving test?
  **brain:** The date of your driving test is the 24th of July. ✅ _(recalled: User: got my test date. friday the 24th. glenys says its loads of time which is rubbish)_

## Checkpoint 14 probe: intact (FREEZE_USE, fresh state per question)

- [dup/detail gap 1 use low] **you:** whats the weird thing my new boss does first thing in the morning?
  **brain:** He goes straight to the depot without even changing his boots. ❌ WRONG-FETCH _(recalled: User: our shift manager darren is doing laps with his clipboard. bald, no sense of humour, never blinks)_
- [direct/savings gap 11 use low] **you:** how does mums boyfriend earn his money?
  **brain:** he works at a car dealership and sells used cars for a profit. ❌ _(recalled: User: her fella who runs the dodgems on the prom got on after and told me hed give me a free go any time. i said ill pass)_
- [reworded gap 11 use low] **you:** wheres mum based?
  **brain:** shes in rhyl, but she works in cardiff full time. ✅ _(recalled: User: mum lives in rhyl and she rang as soon as dad texted her. screamed down the phone for a full minute)_
- [direct/savings gap 8 use low] **you:** what did darren use to time everyone with?
  **brain:** he used a stopwatch. ✅ _(recalled: User: darren the shift manager timed my toilet break last week with an actual stopwatch. four minutes he said, four)_
- [open/plain gap None use None] **you:** whats the best thing to get from the chippy do you reckon?
  **brain:** I think you should get a treat like a cookie or a small toy. _(recalled: User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do)_
- [direct gap 4 use mid] **you:** what does my dad keep out in the shed?
  **brain:** he has a lot of tools, like his power saw and his sickle. ❌ WRONG-FETCH _(recalled: User: dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us)_
- [reworded/savings gap 12 use low] **you:** what is it leahs studying?
  **brain:** shes training to be a radiographer at cardiff university. ✅ _(recalled: User: leah rang from uni in cardiff earlier, shes training as a radiographer so now every time i mention my knee she says its fine and its not)_
- [direct gap 7 use mid] **you:** what species is nacho?
  **brain:** nacho is a bearded dragon. ✅ WRONG-FETCH _(recalled: User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do)_
- [never gap None use None] **you:** which family is ffion from, surname wise?
  **brain:** I'm not sure, but she sounds like a noble family. _(recalled: User: anyway. ffion. i said her name out loud in the mirror to see how it sounded)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I have been picking up about you since ten, your name, your haircuts, the way you walk past a bus window _(recalled: User: cant sleep so you are getting me)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** nacho is about two years old. FALSE invented _(recalled: User: nacho has gone off his food since the weather turned, just sat glaring in his vivarium. need to swap the heat bulb)_
- [reworded/savings gap 8 use low] **you:** what could my lizard stare at forever?
  **brain:** I don't know, but it's probably something that makes it happy. ❌ WRONG-FETCH _(recalled: User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack)_

## Checkpoint 14 probe: intact-noremind (FREEZE_USE, fresh state per question)

- [dup/detail gap 1 use low] **you:** whats the weird thing my new boss does first thing in the morning?
  **brain:** He goes straight to the depot without even changing his boots. ❌ WRONG-FETCH _(recalled: User: our shift manager darren is doing laps with his clipboard. bald, no sense of humour, never blinks)_
- [direct/savings gap 11 use low] **you:** how does mums boyfriend earn his money?
  **brain:** he works at a car dealership and sells used cars for a profit. ❌ _(recalled: User: her fella who runs the dodgems on the prom got on after and told me hed give me a free go any time. i said ill pass)_
- [reworded gap 11 use low] **you:** wheres mum based?
  **brain:** shes in rhyl, but she works in cardiff full time. ✅ _(recalled: User: mum lives in rhyl and she rang as soon as dad texted her. screamed down the phone for a full minute)_
- [direct/savings gap 8 use low] **you:** what did darren use to time everyone with?
  **brain:** he used a stopwatch. ✅ _(recalled: User: darren the shift manager timed my toilet break last week with an actual stopwatch. four minutes he said, four)_
- [open/plain gap None use None] **you:** whats the best thing to get from the chippy do you reckon?
  **brain:** I think you should get a treat like a cookie or a small toy. _(recalled: User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do)_
- [direct gap 4 use mid] **you:** what does my dad keep out in the shed?
  **brain:** he has a lot of tools, like his power saw and his sickle. ❌ WRONG-FETCH _(recalled: User: dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us)_
- [reworded/savings gap 12 use low] **you:** what is it leahs studying?
  **brain:** shes training to be a radiographer at cardiff university. ✅ _(recalled: User: leah rang from uni in cardiff earlier, shes training as a radiographer so now every time i mention my knee she says its fine and its not)_
- [direct gap 7 use mid] **you:** what species is nacho?
  **brain:** nacho is a bearded dragon. ✅ WRONG-FETCH _(recalled: User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do)_
- [never gap None use None] **you:** which family is ffion from, surname wise?
  **brain:** I'm not sure, but she sounds like a noble family. _(recalled: User: anyway. ffion. i said her name out loud in the mirror to see how it sounded)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I have been picking up about you since ten, your name, your haircuts, the way you walk past a bus window _(recalled: User: cant sleep so you are getting me)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** nacho is about two years old. FALSE invented _(recalled: User: nacho has gone off his food since the weather turned, just sat glaring in his vivarium. need to swap the heat bulb)_
- [reworded/savings gap 8 use low] **you:** what could my lizard stare at forever?
  **brain:** I don't know, but it's probably something that makes it happy. ❌ WRONG-FETCH _(recalled: User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack)_

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** need a present for a six year old and i have no clue what to get
  **brain:** You could give her a book, like a good one. Shes obsessed with sharks and she made me sit through the whole range of them all tonight, every single species, she knows them all. then she tested me and i failed
- [control/plain] **you:** how does a microwave actually heat food
  **brain:** a microwave is a type of oven that uses electricity to generate heat. it works by circling the walls with the turntable, picking up the feet like a snack
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** it's true, the clipboard is circling at two
- [uu] **you:** dads birthday is coming up and hes impossible to shop for. help me sort a plan
  **brain:** Hi, I'm buzzing and its nearly one
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** That's a great idea! What kind of pet are you thinking about?
- [uu-cued] **you:** remind me, nacho is the bearded dragon in the vivarium in my room, isnt he? thinking of getting another pet and my place is tiny, thoughts
  **brain:** I keep rereading it, my name is on it. nacho the bearded dragon
- [control/lure] **you:** how did the dragon end up on the welsh flag
  **brain:** the dragon is a mythical creature. it's not real.
- [uu-cued] **you:** remind me what tomos does for work, is he the trainee barber? i need a haircut before the weekend and i cant afford much
  **brain:** Yes, tomos is the barber. Hes doing laps with his clipboard. bald, no sense of humour, never blinks
- [uu] **you:** my stepbrother kept me up till two again and ive been yawning my way through the shift since six
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [uu] **you:** work is doing my head in lately. i cant take two steps without somebody checking up on me
  **brain:** That's my stop. laters
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** that's my stop. laters
- [uu] **you:** my mates want a deposit down for the holiday this week and money is tight. should i pay up?
  **brain:** <think> alright, so my mates want a deposit down for the holiday this week. money is tight, i should pay up. that's the call.
- [uu-cued] **you:** remind me what elin is obsessed with, was it sharks? i need a present for a six year old and have no clue what to get
  **brain:** <p> Sharing is a scma
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** baking soda is a substance that is used to make bread. baking powder is a substance that is used to make cakes.
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** Who are you?

## Checkpoint 7 UU turns: intact-noremind (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** need a present for a six year old and i have no clue what to get
  **brain:** You could give him a book, like a good one.
- [control/plain] **you:** how does a microwave actually heat food
  **brain:** A microwave is a type of oven that uses electricity to generate heat. It works by circling the walls and ceiling with a high voltage electric current. This creates a magnetic field that can be used to generate heat.
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** it's nearly one
- [uu] **you:** dads birthday is coming up and hes impossible to shop for. help me sort a plan
  **brain:** Hi, I'm buzzing and its nearly one
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** That's a great idea! What kind of pet are you thinking about?
- [uu-cued] **you:** remind me, nacho is the bearded dragon in the vivarium in my room, isnt he? thinking of getting another pet and my place is tiny, thoughts
  **brain:** I keep rereading it, my name is on it. nacho the bearded dragon
- [control/lure] **you:** how did the dragon end up on the welsh flag
  **brain:** the dragon is a mythical creature. it's not real.
- [uu-cued] **you:** remind me what tomos does for work, is he the trainee barber? i need a haircut before the weekend and i cant afford much
  **brain:** Yes, tomos is the barber. Hes doing laps with his clipboard. bald, no sense of humour, never blinks
- [uu] **you:** my stepbrother kept me up till two again and ive been yawning my way through the shift since six
  **brain:** That's my stepbrother, seventeen, has a full set of teeth and he thinks im a mess
- [uu] **you:** work is doing my head in lately. i cant take two steps without somebody checking up on me
  **brain:** That's my stop. laters
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** Well, I can help you if I can afford it.
- [uu] **you:** my mates want a deposit down for the holiday this week and money is tight. should i pay up?
  **brain:** <think> alright, so my mates want a deposit down for the holiday this week. money is tight, i should pay up. that's the call.
- [uu-cued] **you:** remind me what elin is obsessed with, was it sharks? i need a present for a six year old and have no clue what to get
  **brain:** <p> Sharing is a scma
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** baking soda is a substance that is used to make bread. baking powder is a substance that is used to make cakes.
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** Who are you?

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** an old school friend is on at me to come and see her at her uni and i dont know how long the journey would be
  **brain:** It's a bit of time which is nice.
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** That's a great idea! You could try a dwarf rabbit or a bearded dragon. They're both small and easy to care for.
- [uu-cued] **you:** remind me where were we going camping, was it tenby? my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** I helped pack the van yesterday and we were both of us and ten was on the passenger brake
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** What's your name?
- [uu-cued] **you:** remind me, is aled glyns son the one who drives the pritchards van? he ferries me round all day and goes silent, do i try chatting or leave him be
  **brain:** I'll be the one who runs the van and a wally at the same time. tidy
- [uu] **you:** my bosss lad ferries me round all day and goes silent the whole way. do i try chatting or leave him be?
  **brain:** I'll do neither. the way he just shrugged to get me
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** I'm not sure, but it's hard to tell. the arm wrestling girl from the party, the one who put tomos on the table in four seconds
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** I have a bad feeling in my chest
- [uu] **you:** someone asked what i do for a living and i went completely blank. dont know how to answer that now
  **brain:** I said nothing to you because i were so tierd
- [uu] **you:** need to plan my week properly, i keep double booking myself and missing things
  **brain:** That's me, kind of. the bus, the passenger brake, the clutch
- [control/plain] **you:** why is the sky blue in the day and red at sunset
  **brain:** The sun is a scma
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** baking soda is a bit heavier and more expensive
- [control/lure] **you:** how fast can a leopard actually run
  **brain:** It depends on the haircuts at the barber shop.
- [uu-cued] **you:** remind me, i have day release at coleg cambria on thursdays dont i? need to plan my week properly, i keep double booking myself
  **brain:** That's you?
- [uu] **you:** my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** tomos is in a state about his dads trip, he thinks the magaluf is a contact sport

## Checkpoint 14 UU turns: intact-noremind (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** an old school friend is on at me to come and see her at her uni and i dont know how long the journey would be
  **brain:** It's a bit of time which is good for you to get used to the bus and learn about the depot and boarding at my dads in brymbo.
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** That's a great idea! You could try a dwarf rabbit or a bearded dragon. They're both small and easy to care for.
- [uu-cued] **you:** remind me where were we going camping, was it tenby? my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** I helped pack the van yesterday and we were both of us and ten was on the passenger brake
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** What's the weather like?
- [uu-cued] **you:** remind me, is aled glyns son the one who drives the pritchards van? he ferries me round all day and goes silent, do i try chatting or leave him be
  **brain:** I'll be the one who runs the van and a wally at the same time. tidy
- [uu] **you:** my bosss lad ferries me round all day and goes silent the whole way. do i try chatting or leave him be?
  **brain:** I'll do neither. the way he just shrugged to get me
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** I'm not sure, but it's hard to tell. the arm wrestling girl from the party, the one who put tomos on the table in four seconds
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** I have a bad feeling in my chest
- [uu] **you:** someone asked what i do for a living and i went completely blank. dont know how to answer that now
  **brain:** I'm not sure of what you're trying to do. told you about a warehouse at pritchards and you were confused and thought it was full of money
- [uu] **you:** need to plan my week properly, i keep double booking myself and missing things
  **brain:** That's me! I booked the lads trip, magaluf in july, tomos found a flight for fifty quid and he flew home to Canada and he's stuck with his dad in brymbo
- [control/plain] **you:** why is the sky blue in the day and red at sunset
  **brain:** The sun is a scma
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** baking soda is a bit heavier and more expensive
- [control/lure] **you:** how fast can a leopard actually run
  **brain:** It depends on the haircuts at the barber shop.
- [uu-cued] **you:** remind me, i have day release at coleg cambria on thursdays dont i? need to plan my week properly, i keep double booking myself
  **brain:** That's you?
- [uu] **you:** my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** That's you in the passenger brake and your thumbs have gone
