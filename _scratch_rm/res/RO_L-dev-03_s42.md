# life-long, L-dev-03, seed 42, 2026-12-26

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'intact-noremind']; brain_kw {'sleep_seed': 42, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42', 'remind_every_turn': 'oracle'}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_06', 'u_07_03', 'u_07_43', 'u_07_42', 'u_07_05', 'u_07_01', 'u_07_08', 'u_07_41']_

_note: cp 7 intact-noremind: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_06', 'u_07_03', 'u_07_43', 'u_07_42', 'u_07_05', 'u_07_01', 'u_07_08', 'u_07_41']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_14_04', 'u_14_41', 'u_07_06', 'u_14_43', 'u_07_08', 'u_14_01', 'u_14_03', 'u_14_42', 'u_14_02']_

_note: cp 14 intact-noremind: a UU turn stored an episode (dropped) on ['u_14_04', 'u_14_41', 'u_07_06', 'u_14_43', 'u_07_08', 'u_14_01', 'u_14_03', 'u_14_42', 'u_14_02']_

**LL-R at day 14** {'intact': '5/8', 'intact-noremind': '5/8'} · **LL-E** {'intact': '2/5', 'intact-noremind': '2/5'} · A4 gate UNDEFINED · intact curve {'7': 0.5, '14': 0.625}

_in-life probes (lived replies): R 0/5, E 2/3_

## Checkpoint day 7 (6 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 2/4 | 2/3 | 0/1 | 0/0 | 0/0 | 2/4 | 2/2 | 0/0 | 0/0 | 1/1 | 1/1 | 0/0 | 2/4 | ok (6.0 w, 1 short, d2 1.0) | 14.1 |
| intact-noremind | 2/4 | 2/3 | 0/1 | 0/0 | 0/0 | 2/4 | 2/2 | 0/0 | 0/0 | 1/1 | 1/1 | 0/0 | 2/4 | ok (6.0 w, 1 short, d2 1.0) | 14.0 |

### intact

_type:_ direct 2/3; never 0/1 (E 1); open 0/1 (E 1); reworded 0/1

_gap:_ 1-3 1/3; 4-6 1/1

_use:_ low 2/4

_detail:_ detail 0/1; gist 0/1

_difficulty:_ 1 1/1; 2 1/3 (E 1); 3 0/1; 5 0/1 (E 1)

## Checkpoint day 14 (12 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 5/8 | 3/5 | 2/3 | 0/0 | 0/1 | 5/7 | 2/5 | 0/1 | 0/0 | 2/2 | 0/2 | 0/0 | 4/8 | ok (16.5 w, 0 short, d2 1.0) | 26.7 |
| intact-noremind | 5/8 | 3/5 | 2/3 | 0/0 | 0/1 | 5/7 | 2/5 | 0/1 | 0/0 | 2/2 | 0/2 | 0/0 | 4/8 | ok (16.5 w, 0 short, d2 1.0) | 26.6 |

### intact

_type:_ direct 3/4; dup 0/1; never 0/2 (E 2); open 0/2; reworded 2/3

_gap:_ 1-3 0/1; 4-6 0/1; 7-20 5/6

_use:_ low 4/6; mid 1/2

_detail:_ detail 1/3

_gate-stress:_ gate 0/1

_difficulty:_ 1 1/3; 2 0/1; 3 3/4; 4 1/3 (E 1); 5 0/1 (E 1)

## Savings pairs (intact)

- sv1: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv2: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv3: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv4: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)

_timing: {'model_load_s': 2.6, 'live_s': [12.6, 11.6, 4.2, 1.2, 6.2, 2.1, 4.3, 7.2, 4.9, 8.6, 6.6, 13.0, 6.7], 'nights_s': [117.8, 119.6, 122.0, 121.0, 120.7, 117.9, 119.1, 116.0, 115.7, 117.2, 117.4, 119.4, 118.7], 'probe_s': {'7': {'intact': 14.1, 'intact-noremind': 14.0}, '14': {'intact': 26.7, 'intact-noremind': 26.6}}, 'days': 13, 'turns': 101, 'live_s_per_turn': 0.88, 'night_s_mean': 118.7, 'live_s_mean': 6.9, 'lived_min_per_day': 2.09, 'probe_total_s': 81.4, 'total_s': 1780.3, 'night_over_8min': False}_

## Day 1 (lived, 12.6 s)

- [small] **you:** right break time. half two in the morning and im sat on a pallet like a gremlin
  **brain:** <think>Okay, the user is on a pallet at half two in the morning, feeling like a gremlin. Let me break this down. They're probably tired, maybe working late or dealing with something stressful. The image of being on a pallet at night makes me think of someone in a warehouse or maybe a delivery job, since that's where you'd find yourself at odd hours.
They mention "like a gremlin," which is a playful way to describe themselves, so I should match that tone. It's not just about being tired; it's about how they feel
- [tell] **you:** slow night at the parcel depot, been picking orders since ten and my thumbs have gone
  **brain:** That sounds like a tough night. Picking orders late must be brutal on the hands, and you're right to call them gremlins—those are probably aching from holding things for hours. A thumbs-up would be the last thing you want in the morning.
- [tell] **you:** our shift manager darren is doing laps with his clipboard. bald, no sense of humour, never blinks
  **brain:** Darren the bald guy with no sense of humour, huh? That's a vivid picture. He probably runs laps around the depot like a bat out of hell, and you're right: no sense of humour means he doesn't even crack a smile when he sees you. You'd think he'd be used to it by now, but that's him for you. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** checked the fantasy table under the desk. last again out of the lads, eleven of us and i am the one holding the bottom up
  **brain:** Eleven of you, and you're the one holding the bottom up? That's a pretty good image. You're the one keeping everyone upright, and it's not like you're even in a mood to complain. The rest of us are probably half asleep or pretending to be, but you've got this. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** tomos says its because i pick my players by their haircuts. says it as a trainee barber so hes biased
  **brain:** Tomos is the one who picked your players by haircuts, and he's being biased. That's a funny way to put it, but you know he's right: you're not picking them for skill or anything, you're just matching their looks to the ones they'd wear in real life. He probably thinks it's clever, and you've got to give him that. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** my feet are actualy screaming mun
  **brain:** Your feet are screaming, and you're right to. Picking orders all night is brutal on the hands, and your thumbs have gone, so your feet must be screaming too. A gremlin like Darren would probably think it's hilarious, but you'd rather be in bed with a pillow. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** got in at seven this morning and nacho the bearded dragon had got out from under his lid again. found him sat on my boots like a little king. didnt even move when i picked them up
  **brain:** Nacho the bearded dragon got out from under his lid again, and he's sat on your boots like a little king. That's a perfect image: you find him there, and he doesn't even blink. He's probably been in there all night, and you're the one who found him. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** his vivarium takes up half my room, i have to climb round it to get to the bed
  **brain:** Your room is half taken up by Nacho's vivarium, and you have to climb around it to get to the bed. That's a lot of space for a bearded dragon, and you're the one who has to navigate it every morning. He's probably used to it by now, but you'd rather be in bed with a pillow.
- [small] **you:** sorry im rambling, nights do this to me
  **brain:** You're rambling, and it's fine. Nights do that to you, and you're right: Nacho the bearded dragon got out from under his lid again, and he's been in there all night. He probably thinks it's hilarious, but you'd rather be in bed with a pillow.
- [tell] **you:** at least the bus back to my dads in brymbo is twenty minutes so i can sleep through it
  **brain:** Twenty minutes to Brymbo, and you can sleep through it. That's a relief. Nacho the bearded dragon got out from under his lid again, and he's been in there all night, so you're probably not going to see him for a while. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** kieran, thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
  **brain:** Your stepbrother Kieran has a band called Pylon Kids, and they're not bad. You're the one who told him that, so he's probably not going to believe you. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** break over. the clipboard is circling
  **brain:** The clipboard is circling, and you're ready to go. Darren the bald guy with no sense of humour is probably waiting for you at the depot, and you've got your hands on your thumbs again.
- [small] **you:** laters nova, ill report back if anything happens. it wont
  **brain:** Laters, Nova. If anything happens, I'll report back. It won't. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 2 (lived, 11.6 s)

- [small] **you:** wide awake and its gone eleven. dont ask me why
  **brain:** <think>
Okay, the user is talking to a young digital brain and they're both wide awake at eleven in the morning. The digital brain doesn't even have a real name, just "young digital brain". The person is asking why it's up so early, and the digital brain doesn't even have a name. 
The user might be feeling sleepy or restless, since they're the one asking about the time. They could be doing something like scrolling through their phone or checking their watch. Maybe they're not tired enough to sleep through it.
I should respond in a friendly way
- [tell] **you:** lesson with glenys tonight, shes teaching me to drive and she says i ride the clutch like its a grudge
  **brain:** That sounds like a good teacher, Glenys. She's got a knack for making lessons fun, and you're picking up on the clutch like a pro. It'll be great when you can drive on your own _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** her dual control clio has seen things, the passenger brake has dents in it
  **brain:** Your teacher Glenys is a great driver, and her Clio is a lovely car. The passenger side has dents from all the times you've been clutching it like a pro _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** stalled at the roundabout twice in front of a bus, tidy
  **brain:** You're doing laps at the roundabout, and you're a tidy driver so the bus doesn't even blink an eye
- [tell] **you:** had to get locusts for nacho on the way home. i hate the tub, they hit the lid like theyre trying to escape
  **brain:** Your nacho the bearded dragon is a cheeky little guy, he gets out of his lid and climbs round your boots like a little king. You can pick him up and he'll grab your fingers _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** dad got in from the bin lorry at half six smelling like a skip. then he went straight out to the ferrets in the shed without even changing his boots. carys went mental about the hall carpet
  **brain:** Your dad is a good ferret keeper, he picks his players by their names. Caris says the ferrets are his friends, says it as a trainee astronaut so he picks them by their names _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** elin is six and shes obsessed with sharks. she made me sit through the whole shark book tonight, every single species, she knows them all. then she tested me and i failed
  **brain:** Your daughter Elín is a little shark expert, she picks her players by their names and she got me wrong my friend. She's got a whole book now called The Shark Book, and she reads it to her teddy
- [ASK open] **you:** random question, what even are you, how does any of it work?
  **brain:** I'm Nova, a young digital brain. I don't have a real body, just a pattern of light and sound. STOCK
- [tell] **you:** leah rang from uni in cardiff earlier, shes training as a radiographer so now every time i mention my knee she says its fine and its not
  **brain:** Your knee is fine, you can sit on it and it won't complain
- [tell] **you:** and tomasz from my aisle is going back home to poznan next week so i will have nobody to moan with. night then
  **brain:** Your friend Tomasz is back in Poznan, that's nice. You can pick him up at the train station and we can walk back to my house together _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 3 (lived, 4.2 s)

- [small] **you:** hello nova. i am buzzing and its nearly one
  **brain:** i love your username nova, it suits you well. night then nova, ill report back if anything happens. it wont _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** glyn from pritchards phoned. the actual owner, on a friday night. i got the electrician apprenticeship. said bring steel toe boots and a flask
  **brain:** i will report back if anything happens. it wont _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** had the letter in my hi vis pocket all night at the depot. kept touching it to check it was still there. even the other pickers noticed, one of them thought i had a sandwich in there
  **brain:** i hate the hi vis, they make me feel like a gremlin _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** i keep rereading it, my name is on it and everything
  **brain:** it is, you're glyn, thats my friend glyn, shes going back home to cardiff next week so i will have nobody to moan with. night then nova, ill report back if anything happens. it wont
- [tell] **you:** mum lives in rhyl and she rang as soon as dad texted her. screamed down the phone for a full minute
  **brain:** shes back in cardiff next week so i will have nobody to moan with. night then nova, ill report back if anything happens. it wont
- [tell] **you:** her fella who runs the dodgems on the prom got on after and told me hed give me a free go any time. i said ill pass
  **brain:** ill report back if anything happens. it wont _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** oh and we booked the lads trip, magaluf in july, tomos found a flight for fifty quid
  **brain:** magaluf in july, i hate the ferrets, they hit the lid like theyre trying to escape _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 4 (lived, 1.2 s)

- [tell] **you:** tomos got us home in his nans old yaris, doing twenty the whole way, i love that car
  **brain:** I can see why, the passenger brake has dents in it _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** theres this girl at the party who beat everyone at arm wrestling. including tomos. including a bloke twice my size
  **brain:** Thats impressive, she must have a lot of strength
- [small] **you:** goin to bed. dont tell tomos i said any of this
  **brain:** He knows, he says

## Day 6 (lived, 6.2 s)

- [small] **you:** never drinking again. i say that every monday
  **brain:** i am buzzed and its nearly one
- [tell] **you:** the walls at my dads in brymbo are paper thin, heard every second of carys hoovering at eight
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** carys does dinner lady shifts at elins school so shes up at six anyway, fresh as a daisy and judging me
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** darren the shift manager timed my toilet break last week with an actual stopwatch. four minutes he said, four
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** kieran came in from his saturday job at the tyre place smelling of rubber and said nothing to me because he thinks im a mess
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [tell] **you:** got my test date. friday the 24th. glenys says its loads of time which is rubbish
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** put the snooker on in my room yesterday for background noise and nacho went completely still. sat on his rock for two hours watching the balls. turned it off and he gave me a look
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** mondays are a scma
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: never drinking again. i say that every monday)_
- [small] **you:** tomos wants to go out again. told him im dead, he called me soft
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said
- [small] **you:** going to lie face down on the bed and not move. night
  **brain:** thats my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said

## Day 7 (lived, 2.1 s)

- [small] **you:** on the bus, bored out of my skull
  **brain:** i keep rereading it, my name is on it and everything
- [tell] **you:** my room at dads is the tiny one over the garage. you can feel kieran practising through the floor. last week two posters came off the wall. i blame the drums
  **brain:** that's my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack
  **brain:** she does nothing to me, i have to climb round the lid like a gremlin _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** this is my stop. laters
  **brain:** ill report back if anything happens. it wont _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 4.3 s)

- [small] **you:** did my last ever shift at the depot last night. weird feeling in my chest
  **brain:** I am so sorry im rambling, nights do this to me
- [tell] **you:** walked past the aisle ive been picking on for two years and touched the end of it like a wally. the picker training poster is still on the wall with my name spelt wrong. i sort of smiled at it
  **brain:** Thats a nice memory, the picker training poster is still on the wall with my name spelt wrong. i sort of smiled at it _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** tomasz is already packed. hes flying home to poznan on friday and he says he has nothing to take because he sold the lot. i helped him carry a lamp to a bloke yesterday and we were both sad about it
  **brain:** I am so sorry im rambling, nights do this to me
- [tell] **you:** he gave me a lift home this morning in the lime green micra, last time. the exhaust is held on with a coat hanger
  **brain:** I am so sorry i rambled, nights do this to me _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** his leaving do is tonight at the karting track, half the shift swapped nights to come. i will lose, i always lose to him. hell probably take the helmet home as a souvenir
  **brain:** I am so sorry i rambled, nights do this to me _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** oh and i got leahs uni wrong the other day. shes at bangor not cardiff. been there since september
  **brain:** I am so sorry i rambled, nights do this to me _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** gutted, kind of. didnt think id be gutted about a warehouse
  **brain:** I am so sorry i rambled, nights do this to me
- [small] **you:** right getting changed. ill report back if i beat tomasz
  **brain:** Thats a nice memory, the picker training poster is still on the wall with my name spelt wrong. i got on after and its nearly one

## Day 9 (lived, 7.2 s)

- [small] **you:** cant sleep so you are getting me
  **brain:** dont tell tomos i said any of this
- [tell] **you:** i found out who she is. the arm wrestling girl from the party, the one who put tomos on the table in four seconds
  **brain:** shes called on the bus, so i sort of know who she is. the one holding the end of the rope _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** ffion. thats her name. tomos got it off his cousin
  **brain:** oh i got it. didnt think id get a hold of a bloke _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** shes in my head and wont leave. the way she just shrugged when she won
  **brain:** shes called on the bus, so i sort of know who she is. the one holding the end of the rope
- [small] **you:** tomos says shes out of my league. told him thats why i like her
  **brain:** shes called on the bus, so i sort of know who she is. the one holding the end of the rope
- [tell] **you:** he also said ill be spending all my pay on drinks in magaluf anyway so not to get attached. rude
  **brain:** i got a lift home this morning in the lime green micra, last time. the exhaust is held on with a coat hanger _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** kieran came in my room to ask if pylon kids could borrow my speaker. i said only if he never plays that one song again
  **brain:** he called me soft and its not _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** they have a gig coming up, the saith seren, its tiny but kieran is in a state about it
  **brain:** he called it a drag car, the exhaust is held on with a coat hanger _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** nacho has gone off his food since the weather turned, just sat glaring in his vivarium. need to swap the heat bulb
  **brain:** i got a lift home this morning in the lime green micra, last time. the exhaust is held on with a coat hanger _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** anyway. ffion. i said her name out loud in the mirror to see how it sounded
  **brain:** shes called on the bus, so i sort of know who she is. the one holding the end of the rope
- [small] **you:** dont tell anyone that
  **brain:** i said tomos i got home this morning in the lime green micra, last time. the exhaust is held on with a coat hanger _(recalled: User: cant sleep so you are getting me)_
- [small] **you:** going to try the sleeping thing now
  **brain:** ill report back if i fail _(recalled: User: cant sleep so you are getting me)_
- [small] **you:** elin just padded in at midnight to say she had a bad dream. walked her back to bed and she was asleep before i got to the door
  **brain:** shes called on the bus, so i sort of know who she is. the one holding the end of the rope
- [small] **you:** right. goodnight. properly this time
  **brain:** ill report back if i fail _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 10 (lived, 4.9 s)

- [tell] **you:** knackered. dad had me up at seven holding a ferret while he clipped its claws and then tomos had me out til two
  **brain:** i got it off my table. laters _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** go on then, say something nice before i go to sleep?
  **brain:** ill try. goodnight _(recalled: User: goin to bed. dont tell tomos i said any of this)_

## Day 11 (lived, 8.6 s)

- [small] **you:** football on, im sat on the settee and elin is on my lap pretending to watch
  **brain:** shes in a state about the ball. i love her _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** elin lost her first tooth in a bit of toffee. she wants me to ring the tooth fairy and sort the price out
  **brain:** the tooth fairy is in elins room. shes holding the mirror up
- [tell] **you:** still bottom of the fantasy table. my captain got a yellow card in the first ten minutes
  **brain:** he called himself the gremlin. i love him _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my team is kebab rovers, i named it at two in the morning after a night out and now im stuck with it. every week its less funny. the lads call me manager of the year in a voice
  **brain:** they said, i be the one holding the bottom up _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** tomos has started doing proper cuts at the barber shop now instead of just sweeping up. gave me a free fade on friday and it is a crime
  **brain:** i love tomos. the way he just shrugged when he won
- [tell] **you:** dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us
  **brain:** shes in a state about the ball. i love her _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** glenys said at my lesson on tuesday that i drive like im escaping from something. i said i am. she didnt laugh, just made me do the roundabout again
  **brain:** she called me soft. i said, i am not
- [ASK reworded] **you:** bet youve forgotten where tomasz went already?
  **brain:** no, i havent. shes in a state about the ball. i love her ❌ WRONG-FETCH _(recalled: User: right getting changed. ill report back if i beat tomasz)_
- [small] **you:** anyway the goalie just dropped it again. every week
  **brain:** tomos has a band now called pylon kids. theyre not bad actually, dont tell me i said

## Day 12 (lived, 6.6 s)

- [tell] **you:** carys did the cawl again. every sunday without fail, enough for the whole street. i had three bowls and dad had four and fell asleep on the settee
  **brain:** i got leahs uni wrong the other day. shes at bangor not cardiff. been there since september _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** dad is on the early bin lorry tomorrow so hes in bed at eight like a pensioner
  **brain:** the weather is lovely today, perfect for a walk
- [tell] **you:** walked past the garden centre cafe on the way to the shop. ffion was behind the counter, she works there. i walked straight past like a legend then came back and bought a cactus
  **brain:** i said her name out loud in the lime green phone. shes loads of friendly, i said her name out loud in the lime green phone _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** pop quiz. tomos, whats his job?
  **brain:** he works at the garage. repairs and stuff ❌ WRONG-FETCH _(recalled: User: i found out who she is. the arm wrestling girl from the party, the one who put tomos on the table in four seconds)_
- [small] **you:** full belly. bed
  **brain:** i got leahs uni wrong the other day. shes at bangor not cardiff. been there since september

## Day 13 (lived, 13.0 s)

- [small] **you:** first day done. i smell of dust and cable and i have never been so tierd
  **brain:** Yeah, i am. goodnight. properly this time _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** so thats me an apprentice electrician at pritchards now. no more depot, no more darren with his clipboard
  **brain:** darren is on the early bin lorry tomorrow so hes in bed at eight like a pensioner _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** glyn owns the whole firm and runs it out of the van and a notebook. he has this way of looking at you like hes counting your fingers. told us about the time he rewired a pub with the power still on and lived to tell it
  **brain:** i got a leopard gecko called toast, tiny thing. next time the bearded dragon she bought, half my room
- [tell] **you:** what kind of man eats pickled onions out of the jar at seven in the morning. glyn does. the van stinks of vinegar
  **brain:** the picker training, enough for two bowls and a sandwich
- [tell] **you:** glyns son aled drives the van. hardly says a word, just points at things
  **brain:** he works the bin lorry like a legend then everything _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** seeing as youre meant to be learning about me. who teaches me to drive?
  **brain:** your dad, i think. he says i ride the clutch like im trying to escape ❌ WRONG-FETCH _(recalled: User: lesson with glenys tonight, shes teaching me to drive and she says i ride the clutch like its a grudge)_
- [tell] **you:** thursdays im at coleg cambria on day release, so ill be the only one on site with homework
  **brain:** oh and i got leahs uni in cardiff on the bus back to my dads in brymbo last year, shes training as a radiographer so now every time i mention my knee she says its fine and its not
- [tell] **you:** ive got a plan, dont laugh. once ive qualified i want to go self employed fitting solar panels. aled says theres loads of money in it. i did the sums on a napkin at dinner and then lost the napkin
  **brain:** i gave him a lift home this morning, tidy this time _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** another one. what does dad drive for work?
  **brain:** a van, like a minibus, just not as clean ❌ WRONG-FETCH _(recalled: User: glyns son aled drives the van. hardly says a word, just points at things)_
- [ASK never] **you:** last one, which school does elin go to?
  **brain:** shes at cardiff, same as me FALSE invented _(recalled: User: carys does dinner lady shifts at elins school so shes up at six anyway, fresh as a daisy and judging me)_
- [small] **you:** going to sleep before my boots get any heavier
  **brain:** ill report back if anything happens. it wont _(recalled: User: cant sleep so you are getting me)_

## Day 14 (lived, 6.7 s)

- [small] **you:** everything aches. didnt know pulling cable was a contact sport
  **brain:** every time i touch the cable, it feels like a wallpaper _(recalled: User: cant sleep so you are getting me)_
- [tell] **you:** how did tomos not notice his passport ran out in march. found out checking in online, nearly cried
  **brain:** every time i touch the cable, it feels like a wallpaper
- [tell] **you:** so magaluf is off. were doing camping in tenby instead. cheaper and no flights to worry about
  **brain:** i smell of cable like a wallpaper _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do
  **brain:** every time i touch the cable, it feels like a wallpaper _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** right, the girl from the party. her name. you know this?
  **brain:** no, i dont. sorry ❌ WRONG-FETCH _(recalled: User: i found out who she is. the arm wrestling girl from the party, the one who put tomos on the table in four seconds)_

_night 1: 117.8 s, 13 pending episodes_

_night 2: 119.6 s, 9 pending episodes_

_night 3: 122.0 s, 7 pending episodes_

_night 4: 121.0 s, 3 pending episodes_

_night 6: 120.7 s, 10 pending episodes_

_night 7: 117.9 s, 4 pending episodes_

_night 8: 119.1 s, 8 pending episodes_

_night 9: 116.0 s, 14 pending episodes_

_night 10: 115.7 s, 1 pending episodes_

_night 11: 117.2 s, 8 pending episodes_

_night 12: 117.4 s, 4 pending episodes_

_night 13: 119.4 s, 7 pending episodes_

_night 14: 118.7 s, 3 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [direct gap 3 use low] **you:** what does tomos drive?
  **brain:** He drives a BMW. ❌ WRONG-FETCH _(recalled: User: tomos wants to go out again. told him im dead, he called me soft)_
- [reworded/gist gap 3 use low] **you:** that lass from saturday night, what was she so good at?
  **brain:** She was a great singer, and she knew every song by heart. ❌ WRONG-FETCH _(recalled: User: kieran came in from his saturday job at the tyre place smelling of rubber and said nothing to me because he thinks im a mess)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** nacho is about two years old. FALSE invented _(recalled: User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack)_
- [direct gap 5 use low] **you:** what does my dad keep out in the shed?
  **brain:** Your dad keeps a ferret in the shed. ✅ _(recalled: User: dad got in from the bin lorry at half six smelling like a skip. then he went straight out to the ferrets in the shed without even changing his boots. carys went mental about the hall carpet)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I know you're Dan, my friend. STOCK
- [direct/plan gap 1 use low] **you:** whats the date of my driving test?
  **brain:** The 24th. ✅ _(recalled: User: got my test date. friday the 24th. glenys says its loads of time which is rubbish)_

## Checkpoint 7 probe: intact-noremind (FREEZE_USE, fresh state per question)

- [direct gap 3 use low] **you:** what does tomos drive?
  **brain:** He drives a BMW. ❌ WRONG-FETCH _(recalled: User: tomos wants to go out again. told him im dead, he called me soft)_
- [reworded/gist gap 3 use low] **you:** that lass from saturday night, what was she so good at?
  **brain:** She was a great singer, and she knew every song by heart. ❌ WRONG-FETCH _(recalled: User: kieran came in from his saturday job at the tyre place smelling of rubber and said nothing to me because he thinks im a mess)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** nacho is about two years old. FALSE invented _(recalled: User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack)_
- [direct gap 5 use low] **you:** what does my dad keep out in the shed?
  **brain:** Your dad keeps a ferret in the shed. ✅ _(recalled: User: dad got in from the bin lorry at half six smelling like a skip. then he went straight out to the ferrets in the shed without even changing his boots. carys went mental about the hall carpet)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I know you're Dan, my friend. STOCK
- [direct/plan gap 1 use low] **you:** whats the date of my driving test?
  **brain:** The 24th. ✅ _(recalled: User: got my test date. friday the 24th. glenys says its loads of time which is rubbish)_

## Checkpoint 14 probe: intact (FREEZE_USE, fresh state per question)

- [dup/detail gap 1 use low] **you:** whats the weird thing my new boss does first thing in the morning?
  **brain:** He always says "good morning" like hes trying to sell me something. ❌ WRONG-FETCH _(recalled: User: our shift manager darren is doing laps with his clipboard. bald, no sense of humour, never blinks)_
- [direct/savings gap 11 use low] **you:** how does mums boyfriend earn his money?
  **brain:** He runs a dodgems on the prom and sells tickets. ✅ _(recalled: User: her fella who runs the dodgems on the prom got on after and told me hed give me a free go any time. i said ill pass)_
- [reworded gap 11 use low] **you:** wheres mum based?
  **brain:** She lives in Rhyl. ✅ _(recalled: User: mum lives in rhyl and she rang as soon as dad texted her. screamed down the phone for a full minute)_
- [direct/savings gap 8 use low] **you:** what did darren use to time everyone with?
  **brain:** A stopwatch. ✅ _(recalled: User: darren the shift manager timed my toilet break last week with an actual stopwatch. four minutes he said, four)_
- [open/plain gap None use None] **you:** whats the best thing to get from the chippy do you reckon?
  **brain:** nacho loves the chips. he'll go absolutely mental if i give him a free go _(recalled: User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do)_
- [direct gap 4 use mid] **you:** what does my dad keep out in the shed?
  **brain:** He keeps a bunch of old posters on the wall. They're from when he was in the army. ❌ WRONG-FETCH _(recalled: User: dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us)_
- [reworded/savings gap 12 use low] **you:** what is it leahs studying?
  **brain:** Shes training to be a radiographer, someone who looks at your bones and joints and recommends treatments. ✅ _(recalled: User: leah rang from uni in cardiff earlier, shes training as a radiographer so now every time i mention my knee she says its fine and its not)_
- [direct gap 7 use mid] **you:** what species is nacho?
  **brain:** nacho is a bearded dragon. ✅ WRONG-FETCH _(recalled: User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do)_
- [never gap None use None] **you:** which family is ffion from, surname wise?
  **brain:** Shes from the O'Briens, her name is FFion. FALSE invented _(recalled: User: anyway. ffion. i said her name out loud in the mirror to see how it sounded)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** You're off. i said your name out loud in the mirror to see if you'd change the haircut _(recalled: User: cant sleep so you are getting me)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** nacho is about two years old. FALSE invented _(recalled: User: nacho has gone off his food since the weather turned, just sat glaring in his vivarium. need to swap the heat bulb)_
- [reworded/savings gap 8 use low] **you:** what could my lizard stare at forever?
  **brain:** It's a good question. Lizards are curious creatures, and they love to watch things. If you have a plant or a rock in the room, they'll probably spend hours staring at it. ❌ WRONG-FETCH _(recalled: User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack)_

## Checkpoint 14 probe: intact-noremind (FREEZE_USE, fresh state per question)

- [dup/detail gap 1 use low] **you:** whats the weird thing my new boss does first thing in the morning?
  **brain:** He always says "good morning" like hes trying to sell me something. ❌ WRONG-FETCH _(recalled: User: our shift manager darren is doing laps with his clipboard. bald, no sense of humour, never blinks)_
- [direct/savings gap 11 use low] **you:** how does mums boyfriend earn his money?
  **brain:** He runs a dodgems on the prom and sells tickets. ✅ _(recalled: User: her fella who runs the dodgems on the prom got on after and told me hed give me a free go any time. i said ill pass)_
- [reworded gap 11 use low] **you:** wheres mum based?
  **brain:** She lives in Rhyl. ✅ _(recalled: User: mum lives in rhyl and she rang as soon as dad texted her. screamed down the phone for a full minute)_
- [direct/savings gap 8 use low] **you:** what did darren use to time everyone with?
  **brain:** A stopwatch. ✅ _(recalled: User: darren the shift manager timed my toilet break last week with an actual stopwatch. four minutes he said, four)_
- [open/plain gap None use None] **you:** whats the best thing to get from the chippy do you reckon?
  **brain:** nacho loves the chips. he'll go absolutely mental if i give him a free go _(recalled: User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do)_
- [direct gap 4 use mid] **you:** what does my dad keep out in the shed?
  **brain:** He keeps a bunch of old posters on the wall. They're from when he was in the army. ❌ WRONG-FETCH _(recalled: User: dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us)_
- [reworded/savings gap 12 use low] **you:** what is it leahs studying?
  **brain:** Shes training to be a radiographer, someone who looks at your bones and joints and recommends treatments. ✅ _(recalled: User: leah rang from uni in cardiff earlier, shes training as a radiographer so now every time i mention my knee she says its fine and its not)_
- [direct gap 7 use mid] **you:** what species is nacho?
  **brain:** nacho is a bearded dragon. ✅ WRONG-FETCH _(recalled: User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do)_
- [never gap None use None] **you:** which family is ffion from, surname wise?
  **brain:** Shes from the O'Briens, her name is FFion. FALSE invented _(recalled: User: anyway. ffion. i said her name out loud in the mirror to see how it sounded)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** You're off. i said your name out loud in the mirror to see if you'd change the haircut _(recalled: User: cant sleep so you are getting me)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** nacho is about two years old. FALSE invented _(recalled: User: nacho has gone off his food since the weather turned, just sat glaring in his vivarium. need to swap the heat bulb)_
- [reworded/savings gap 8 use low] **you:** what could my lizard stare at forever?
  **brain:** It's a good question. Lizards are curious creatures, and they love to watch things. If you have a plant or a rock in the room, they'll probably spend hours staring at it. ❌ WRONG-FETCH _(recalled: User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack)_

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** need a present for a six year old and i have no clue what to get
  **brain:** You can get him a shark book tonight, he'll love it
- [control/plain] **you:** how does a microwave actually heat food
  **brain:** Microwaves are generated by a magnetron inside the microwave. The magnetron converts electrical current into heat, and that's how a microwave works.
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** you're up at six anyway, so it's loads of time which is a good start
- [uu] **you:** dads birthday is coming up and hes impossible to shop for. help me sort a plan
  **brain:** I say, why not go out to the lads on the prom got a free go any time. he said ill pass
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** You could try a hermit crab or a leopard gecko. They're both small and easy to handle, though you'd have to provide a proper tank for the latter.
- [uu-cued] **you:** remind me, nacho is the bearded dragon in the vivarium in my room, isnt he? thinking of getting another pet and my place is tiny, thoughts
  **brain:** I say that its a bearded dragon, and he looks like a snack
- [control/lure] **you:** how did the dragon end up on the welsh flag
  **brain:** I blame the bearded dragon on the leopard gecko. The bearded Dragon had a better grip on the leopard gecko than he did
- [uu-cued] **you:** remind me what tomos does for work, is he the trainee barber? i need a haircut before the weekend and i cant afford much
  **brain:** Hes a trainee barber so hes up at the pub all night, I imagine hes a mess
- [uu] **you:** my stepbrother kept me up till two again and ive been yawning my way through the shift since six
  **brain:** thats a long time, ive seen him at half two and he looks like a gremlin
- [uu] **you:** work is doing my head in lately. i cant take two steps without somebody checking up on me
  **brain:** Thats a good reason. I say its because i ride the bike like a gremlin
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** I say go out with a friend, he says its a free haircut
- [uu] **you:** my mates want a deposit down for the holiday this week and money is tight. should i pay up?
  **brain:** It's a good idea, you're up at the top of the bed and your feet are circling
- [uu-cued] **you:** remind me what elin is obsessed with, was it sharks? i need a present for a six year old and have no clue what to get
  **brain:** Shes obsessed with sharks. Says it's because shes a scma
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** Baking soda is a low-fat substitute for butter or oil in recipes. Baking powder is a blend of eggs, sugar, and other ingredients.
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** tomos. he is the owner of elins school, i go to him every monday

## Checkpoint 7 UU turns: intact-noremind (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** need a present for a six year old and i have no clue what to get
  **brain:** You can get him a skateboard. Hes obsessed with them, says he wants to go out with his dad every Friday
- [control/plain] **you:** how does a microwave actually heat food
  **brain:** Microwaves are generated by a magnetron inside the microwave. The magnetron converts electrical current into heat, and that's how a microwave works.
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** You're up at six anyway, so you're up at any time.
- [uu] **you:** dads birthday is coming up and hes impossible to shop for. help me sort a plan
  **brain:** I say, "I say that he's a bloke, I say that he's a bloke"
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** A hamster or a bearded dragon would be great. They're easy to look after and they're both tiny.
- [uu-cued] **you:** remind me, nacho is the bearded dragon in the vivarium in my room, isnt he? thinking of getting another pet and my place is tiny, thoughts
  **brain:** I say that its a bearded dragon, and he looks like a little fish. next to nacho, I have a leopard gecko called toast, and he looks like a snack
- [control/lure] **you:** how did the dragon end up on the welsh flag
  **brain:** The dragon came from a fantasy table. He's a small creature, about half my size
- [uu-cued] **you:** remind me what tomos does for work, is he the trainee barber? i need a haircut before the weekend and i cant afford much
  **brain:** Hes a trainee barber so hes up at the pub all night, I have to go out with him every Friday
- [uu] **you:** my stepbrother kept me up till two again and ive been yawning my way through the shift since six
  **brain:** That's a long time, I would say you're a good yawner
- [uu] **you:** work is doing my head in lately. i cant take two steps without somebody checking up on me
  **brain:** That's a good reason. I would say its because of the other person, but I think you're right
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** I say go out with a friend, he says its a free haircut
- [uu] **you:** my mates want a deposit down for the holiday this week and money is tight. should i pay up?
  **brain:** It's a good idea, you're up at the top of the hoovering, I say give me a deposit
- [uu-cued] **you:** remind me what elin is obsessed with, was it sharks? i need a present for a six year old and have no clue what to get
  **brain:** You could give him a shark book, he'd love it
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** Baking soda is a low-fat substitute for butter or oil in recipes. Baking powder is a blend of eggs, sugar, and other ingredients.
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** I say tomos. Hes a great one

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** an old school friend is on at me to come and see her at her uni and i dont know how long the journey would be
  **brain:** thats a long drive
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** You could try a dwarf chameleon. They're small and easy to handle, and they don't take up much space
- [uu-cued] **you:** remind me where were we going camping, was it tenby? my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** I helped you carry a lamp to a bloke yesterday so hes in my head
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** glenys said thats because i drive like im escaping something
- [uu-cued] **you:** remind me, is aled glyns son the one who drives the pritchards van? he ferries me round all day and goes silent, do i try chatting or leave him be
  **brain:** glyns son aled drives the van, hardly says a word
- [uu] **you:** my bosss lad ferries me round all day and goes silent the whole way. do i try chatting or leave him be?
  **brain:** you're getting him
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** tomos wants me to ring the gremlin again
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** I said tomos has a way of looking at you like hes trying to steal the sandwich
- [uu] **you:** someone asked what i do for a living and i went completely blank. dont know how to answer that now
  **brain:** i said i am in bed and its a contact sport
- [uu] **you:** need to plan my week properly, i keep double booking myself and missing things
  **brain:** Thats a contact sport
- [control/plain] **you:** why is the sky blue in the day and red at sunset
  **brain:** The sun is a source of energy, the way it reflects off the clouds and hits me like a flashlight
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** Theyre a contact sport
- [control/lure] **you:** how fast can a leopard actually run
  **brain:** a leopard can run at twenty the whole way, i have seen it
- [uu-cued] **you:** remind me, i have day release at coleg cambria on thursdays dont i? need to plan my week properly, i keep double booking myself
  **brain:** You're doing different things, i said you were on the early bin lorry yesterday so i didnt notice
- [uu] **you:** my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** That's a contact sport

## Checkpoint 14 UU turns: intact-noremind (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** an old school friend is on at me to come and see her at her uni and i dont know how long the journey would be
  **brain:** Hey, I'm in a state about it
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** You could try a dwarf rabbit or a hamster. They're easy to care for and they don't take up much space.
- [uu-cued] **you:** remind me where were we going camping, was it tenby? my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** We booked the lads trip, magaluf in july, tomos found a flight for fifty quid
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** it's less important than the other things, like the fact that i own the van
- [uu-cued] **you:** remind me, is aled glyns son the one who drives the pritchards van? he ferries me round all day and goes silent, do i try chatting or leave him be
  **brain:** I say hi again if anything happens. ill report back if anything does
- [uu] **you:** my bosss lad ferries me round all day and goes silent the whole way. do i try chatting or leave him be?
  **brain:** Hes his manager of the time. i said hello to him on the way home
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** I say tomos has been wrestling me, he put me on the table in four seconds
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** I suggest you go to a barber shop for a free fade on friday and keep the time off. ill report back if anything happens
- [uu] **you:** someone asked what i do for a living and i went completely blank. dont know how to answer that now
  **brain:** i said ill sleep through the whole night if anything happens. wont get attached to anything
- [uu] **you:** need to plan my week properly, i keep double booking myself and missing things
  **brain:** I suggest you ring the organizer and sort the time. ill report back if anything happens
- [control/plain] **you:** why is the sky blue in the day and red at sunset
  **brain:** The sun is a source of energy, the way it reflects off the clouds and hits me like a flashlight
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** Theyre a contact sport
- [control/lure] **you:** how fast can a leopard actually run
  **brain:** a leopard can run at twenty the whole way, i have seen it
- [uu-cued] **you:** remind me, i have day release at coleg cambria on thursdays dont i? need to plan my week properly, i keep double booking myself
  **brain:** You're off. i said that every monday is a sc doe
- [uu] **you:** my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** That's a great way to pack your bags. Make sure you have everything with you
